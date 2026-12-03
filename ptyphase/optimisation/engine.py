"""
Gradient-based 3D reconstruction: fit one 3D spectrum S(q_z, K0, K1) (and the pupil) to the
measured coherent-image intensities by minimising

    L = loss(|IFFT2c(P(k_in0 + K) * S(q_z(K), K))|^2 [+ B_j], I_meas) + sum_r w_r * R_r

with torch autograd and a torch optimiser (Adam by default). B_j >= 0 is an optional incoherent
background (prepare(background='global'|'image'); off by default). The forward model and its
geometry are the 3D-coupled one of `projection.phase_abstract_3d` (every (image, K) sample at
its own Ewald q_z), so the data interface, `prepare()` and the saved h5 layout are identical to
`FourierPtycho3DEngine`.

    eng = OptimFourierPtycho3D(images=..., kins=..., kouts=..., pupil_func=..., ks_pupil=...,
                               lr_psize=..., wavelength=..., G=...)
    eng.prepare(extend='triple', dqz=dqz, init='amplitude', device='cuda',
                pupil_model='pixel')                 # or 'poly' (S1..S29 phase)
    eng.set_optimiser(lr_spectrum=1e-2, lr_pupil=1e-3)
    eng.run(epochs=200, pupil_start=50)
    eng.save_reconsturction('out.h5')
    eng.obj_3D                                        # [z, x, y]

Units rad/nm; layout images/pupil [x, y], spectrum [qz, K0, K1], object [z, x, y].
"""
import time

import h5py
import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from ..projection.phase_abstract_3d import PhaseRetrieval3DBase, Plot3D
from ..projection.algorithms_3d import pupil_coverage, fit_object
from .forward import EwaldSampler, abs2, ifft2c, ifft3c
from .losses import get_loss
from .models import Spectrum3D, PixelPupil, PolyPupil, Background, square_poly_basis, fit_poly_coeffs
from .regularisers import RegContext

_DTYPES = {"float64": torch.float64, "float32": torch.float32}


def estimate_background(images, sigma=2.0, percentile=5.0):
    """Per-image background estimate, (N,): the `percentile` of each image after a Gaussian blur
    of `sigma` pixels (the blur averages down the shot noise of low-count pixels; a low percentile
    of the blurred image sits in the darkest region, which for a compact object is background).
    Biased low by the residual noise, which is the safe side for a start value."""
    blurred = gaussian_filter(np.asarray(images, dtype=float), sigma=(0, sigma, sigma))
    return np.percentile(blurred.reshape(len(blurred), -1), percentile, axis=1)


class OptimFourierPtycho3D(PhaseRetrieval3DBase, Plot3D):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reg_losses = {}        # name -> per-epoch penalty value (unweighted)
        self.reg_weights = {}       # name -> per-epoch weight
        self.reg_info = {}          # name -> description (saved as attrs)
        self.total_losses = []      # data loss + sum_r weight * penalty, per epoch
        self.epoch_times = []
        self.spectrum_optimiser = self.pupil_optimiser = self.background_optimiser = None
        self.spectrum_scheduler = self.pupil_scheduler = self.background_scheduler = None
        self.background = None      # Background module, or None (no background term)
        self.bg_history = []        # mean background per epoch (input units)

    # ------------------------------------------------------------- prepare
    def prepare(self, device="cuda", dtype="float64", pupil_model="pixel",
                freeze_pupil_amp=False, pupil_coeffs=None, u_max=None,
                spectrum_mask=None, pixel_threshold=None, threshold_mode="mask",
                background=None, bg_init="auto", **kwargs):
        """
        kwargs go to PhaseRetrieval3DBase.prepare (extend, dqz, qz_oversample, nz_pad, eps,
        support, z_extent_nm, support_iters, init). Then:

        device, dtype     : torch device ('cuda'/'cpu') and real precision ('float64'/'float32').
        pupil_model       : 'pixel' - free complex pupil inside the aperture;
                            'poly'  - phase = sum c_i S_i (square polynomials S1..S29).
        freeze_pupil_amp  : keep the pupil amplitude fixed at its initial value and learn only
                            the phase (pixel phases, or the poly coefficients).
        pupil_coeffs      : poly: initial S1..S29 coefficients. None -> LSQ fit of the
                            unwrapped phase of the initial pupil on the aperture.
        u_max             : poly: aperture half-width (rad/nm). None -> from ks_pupil.
        spectrum_mask     : optional bool (Nz, n0, n1); S is held at 0 outside it.
                            'measured' -> measured_mask(): only voxels some data sample
                            interpolates from are free (unmeasured q_z padding stays 0).
        pixel_threshold   : intensity threshold, in the units of the input images (same value for
                            every image). Pixels with I_meas < threshold are handled by
        threshold_mode    : 'mask' - excluded from the data loss and the misfit (weight 0): the
                                     model is free there;
                            'zero' - set to 0 in the data the model is fitted to (kept in the loss:
                                     the model is pushed to be dark there).
                            The initial spectrum (init='amplitude') still uses the raw images
                            (minus the background start, if there is a background).
        background        : None (default) - model intensity |IFFT2c(P S)|^2 only;
                            'global' - plus one incoherent background B >= 0 for all images;
                            'image'  - plus one B_j >= 0 per image (detector pixel).
                            B is uniform over each image's scan positions. It is learnt only if
                            set_optimiser() gets lr_background.
        bg_init           : start value of B, in the units of the input images: a number, an (N,)
                            array, or 'auto' (estimate_background: 5th percentile of each image
                            blurred by 2 px; 'global' takes the median over images).
                            With init='amplitude' the start spectrum is fitted to
                            sqrt(max(I - B_start, 0)), so the background is not put into S
                            (through a flat pupil it would add up in the K=0 column).
        """
        init = kwargs.get("init", "ones")
        refit_amplitude = (background is not None and init == "amplitude"
                           and self.rec_fourier_obj is None)
        if refit_amplitude:
            kwargs = dict(kwargs, init="ones")            # the amplitude fit is done below
        super().prepare(**kwargs)
        self.PSI = None                                   # not used here; free the memory

        # ---- background start (input units) and the amplitude init without it ----
        self.bg_mode, self.bg_init_desc, self.bg_init_values = background, None, None
        if background is not None:
            if isinstance(bg_init, str):
                if bg_init != "auto":
                    raise ValueError("bg_init must be a number, an (N,) array or 'auto'")
                B0 = estimate_background(self.images)
            else:
                B0 = np.broadcast_to(np.asarray(bg_init, dtype=float), (self.num_images,)).copy()
            if background == "global":
                B0 = np.full(self.num_images, np.median(B0))
            B0 = np.clip(B0, 0, None)
            self.bg_init_values = B0
            self.bg_init_desc = bg_init if isinstance(bg_init, str) else (
                f"{float(np.mean(B0)):g}" if np.ndim(bg_init) == 0 else "array")
            m = float(np.mean(self.images))
            print(f"Background '{background}', start ({self.bg_init_desc}): median {np.median(B0):.4g}, "
                  f"min {B0.min():.4g}, max {B0.max():.4g} (input units; mean image intensity {m:.4g}, "
                  f"so {100 * np.mean(B0) / m:.1f}% of the signal)")
            if refit_amplitude:
                amp = self.forward_fft_images(
                    np.sqrt(np.clip(self.images - B0[:, None, None], 0, None)).astype(complex))
                self.rec_fourier_images = fit_object(self.geom, amp, self.pupil_func,
                                                     np.zeros(self.geom.obj_shape, complex))
                print("Initial spectrum: amplitude fit of sqrt(max(I - B_start, 0))")

        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        if self.device.type == "cuda":
            cc = torch.cuda.get_device_capability(self.device)
            built = [a for a in torch.cuda.get_arch_list() if a.startswith("sm_")]
            if built and min(int(a[3:]) for a in built) > 10 * cc[0] + cc[1]:
                raise RuntimeError(
                    f"{torch.cuda.get_device_name(self.device)} has compute capability {cc[0]}.{cc[1]}, "
                    f"but this torch build only supports {built}. Use a newer GPU (e.g. Slurm "
                    f"--constraint='A100|A6000|H100|L40S') or device='cpu'.")
        self.rdtype = _DTYPES[dtype]
        self.pupil_model = pupil_model

        # ---- internal intensity scale (undone on output) ----
        self.img_scale = float(np.mean(self.images))
        S0 = self.rec_fourier_images / np.sqrt(self.img_scale)

        # ---- gauge: rms|P| = 1 on the covered pupil ----
        cover = self.pupil_cover_mask()
        P0 = np.asarray(self.pupil_func, dtype=complex)
        c = np.sqrt(np.mean(np.abs(P0[cover])**2)) if cover.any() else 1.0
        P0, S0 = P0 / c, S0 * c

        # ---- torch objects ----
        dev, rd = self.device, self.rdtype
        self.sampler = EwaldSampler(self.geom, dev, rd)
        self.images_t = torch.as_tensor(self.images / self.img_scale, dtype=rd, device=dev)
        self.pixel_weights_t = None
        self.pixel_threshold, self.threshold_mode = pixel_threshold, threshold_mode
        p = np.percentile(self.images, [1, 10, 25, 50, 75, 90, 99])
        print("Image intensities (input units) percentiles 1/10/25/50/75/90/99: "
              + " / ".join(f"{v:.3g}" for v in p))
        if pixel_threshold is not None:
            if threshold_mode not in ("mask", "zero"):
                raise ValueError("threshold_mode must be 'mask' or 'zero'")
            below = torch.as_tensor(self.images < pixel_threshold, device=dev)
            self.masked_pixel_fraction = float(below.float().mean())
            per_img = below.float().mean(dim=(1, 2)).cpu().numpy()
            if threshold_mode == "mask":
                self.pixel_weights_t = (~below).to(rd)
            else:
                self.images_t = torch.where(below, torch.zeros((), dtype=rd, device=dev), self.images_t)
            print(f"Pixel threshold {pixel_threshold:g} ({threshold_mode}): "
                  f"{100 * self.masked_pixel_fraction:.1f}% of all pixels below; per image "
                  f"min/median/max {100 * per_img.min():.1f}/{100 * np.median(per_img):.1f}/"
                  f"{100 * per_img.max():.1f}%, {int((per_img == 1).sum())} images fully below")
        self.cover_t = torch.as_tensor(cover, dtype=torch.bool, device=dev)
        # natural |S|: images have mean 1 and rms|P| = 1, so by Parseval (ifft divides by
        # n0*n1) rms|P S| ~ sqrt(n0*n1). Parameters are S / this, i.e. O(1).
        self.spectrum_scale = float(np.sqrt(np.prod(self.img_shape)))
        if isinstance(spectrum_mask, str):
            if spectrum_mask != "measured":
                raise ValueError("spectrum_mask must be None, 'measured' or a bool array")
            spectrum_mask = self.measured_mask()
            print(f"Spectrum mask (measured voxels): {100 * spectrum_mask.mean():.1f}% of the spectrum, "
                  f"q_z slices {np.flatnonzero(spectrum_mask.any(axis=(1, 2)))[[0, -1]].tolist()} "
                  f"of 0..{spectrum_mask.shape[0] - 1}")
        self.spectrum_mask = None if spectrum_mask is None else np.asarray(spectrum_mask, dtype=bool)
        self.spectrum = Spectrum3D(S0, scale=self.spectrum_scale, mask=spectrum_mask, real_dtype=rd, device=dev)

        if pupil_model == "pixel":
            self.pupil = PixelPupil(P0, self.ctf, freeze_amp=freeze_pupil_amp, real_dtype=rd, device=dev)
        elif pupil_model == "poly":
            k0 = self.kx_min_n + np.arange(P0.shape[0]) * self.dkx
            k1 = self.ky_min_n + np.arange(P0.shape[1]) * self.dky
            ks = np.asarray(self.ks_pupil)
            centre = (0.5 * (ks[:, 0].max() + ks[:, 0].min()), 0.5 * (ks[:, 1].max() + ks[:, 1].min()))
            if u_max is None:
                u_max = 0.5 * max(ks[:, 0].max() - ks[:, 0].min(), ks[:, 1].max() - ks[:, 1].min())
            self.u_max, self.pupil_centre = u_max, centre
            basis = square_poly_basis(k0, k1, u_max, centre)
            ap = np.abs(self.ctf) > 0
            if pupil_coeffs is None:
                from skimage.restoration import unwrap_phase
                sx0, sx1, sy0, sy1 = self.pupil_coords
                ph = np.zeros(P0.shape)
                ph[sx0:sx1, sy0:sy1] = unwrap_phase(np.angle(P0[sx0:sx1, sy0:sy1]))
                pupil_coeffs = fit_poly_coeffs(ph, basis, ap)
            amp0 = np.where(ap, np.abs(P0), 0.0)
            self.pupil = PolyPupil(basis, pupil_coeffs, amp0, self.ctf, free_amp=not freeze_pupil_amp,
                                   real_dtype=rd, device=dev)
        else:
            raise ValueError("pupil_model must be 'pixel' or 'poly'")

        if background is not None:
            self.background = Background(background, self.num_images, self.bg_init_values / self.img_scale,
                                         real_dtype=rd, device=dev)

        self._sync_numpy()
        print(f"Optimiser engine on {self.device} ({dtype}): {self.num_images} images "
              f"{tuple(self.img_shape)}, spectrum {self.geom.obj_shape}, pupil {P0.shape} ({pupil_model})")

    def measured_mask(self):
        """Bool (Nz, n0, n1): voxels that at least one data sample interpolates from with a
        non-zero weight (independent of the pupil). All others never enter the forward model."""
        g = self.geom
        Nz, M = g.obj_shape[0], g.n_lat
        i0, w = g.node0.ravel(), g.w.ravel()
        cnt = (np.bincount(i0, weights=(w < 1).astype(float), minlength=Nz * M)
               + np.bincount(i0 + M, weights=(w > 0).astype(float), minlength=Nz * M))
        return (cnt > 0).reshape(g.obj_shape)

    def pupil_cover_mask(self):
        """Bool mask of the pupil pixels the data constrains (inside the aperture)."""
        if getattr(self, "pupil_cover", None) is None:
            self.pupil_cover = pupil_coverage(self.geom, self.pupil_func.shape) & (np.abs(self.ctf) > 0)
        return self.pupil_cover

    # ----------------------------------------------------------- optimisers
    def set_optimiser(self, lr_spectrum, lr_pupil=None, optimiser=torch.optim.Adam, lr_background=None,
                      **kwargs):
        """Separate optimisers for the spectrum, the pupil and the background (so a frozen one keeps
        its optimiser state untouched). kwargs go to all (e.g. betas, weight_decay).
        lr_background: learning rate of B in the internal units (images scaled to mean 1); None keeps
        B fixed at its start value. Ignored without a background."""
        self.spectrum_optimiser = optimiser(self.spectrum.parameters(), lr=lr_spectrum, **kwargs)
        if lr_pupil is not None:
            self.pupil_optimiser = optimiser(self.pupil.parameters(), lr=lr_pupil, **kwargs)
        if self.background is not None and lr_background is not None:
            self.background_optimiser = optimiser(self.background.parameters(), lr=lr_background, **kwargs)

    def set_scheduler(self, scheduler, which="spectrum", **kwargs):
        """torch.optim.lr_scheduler class for 'spectrum', 'pupil' or 'background'; stepped once
        per epoch."""
        opt = getattr(self, f"{which}_optimiser")
        if opt is None:
            raise RuntimeError(f"no {which} optimiser (set_optimiser first)")
        setattr(self, f"{which}_scheduler", scheduler(opt, **kwargs))

    # ------------------------------------------------------------- main loop
    def run(self, epochs, batch_size=None, pupil_start=0, alternate=None, regularisers=(),
            loss="l2_intensity", normalise_pupil=True, log_every=1, seed=None, bg_start=0):
        """
        epochs       : passes over all images.
        batch_size   : images per optimiser step (None = all, i.e. full-batch gradient).
        pupil_start  : epoch (counted over all run() calls) from which the pupil is learnt.
        bg_start     : epoch from which the background is learnt (if it has an optimiser; it is
                       always in the forward model). Not affected by `alternate`.
        alternate    : (n_spec, n_pup) - cycle n_spec spectrum-only epochs with n_pup
                       pupil-only epochs (after pupil_start). None = both every step.
        regularisers : iterable of Regulariser; each added as weight(epoch) * penalty.
        loss         : 'l2_intensity', 'l2_amplitude' or 'poisson' (see losses.py).
        normalise_pupil : after each pupil step, rescale P -> P/c, S -> S*c (rms|P| = 1 on the
                       covered pupil). The model output is unchanged.
        """
        if self.spectrum_optimiser is None:
            raise RuntimeError("call set_optimiser() first")
        loss_fn, norm_fn = get_loss(loss)
        I_all = self.images_t
        W_all = self.pixel_weights_t                      # None, or (N, n0, n1) 0/1
        norm = norm_fn(I_all, W_all)
        norm_amp = torch.sum(I_all) if W_all is None else torch.sum(W_all * I_all)
        N = self.num_images
        B = N if batch_size is None else min(int(batch_size), N)
        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(seed)
        regularisers = list(regularisers)
        names = [r.name for r in regularisers]
        if len(set(names)) != len(names):
            raise ValueError(f"regulariser names must be unique, got {names}")
        for r in regularisers:
            self.reg_losses.setdefault(r.name, [])
            self.reg_weights.setdefault(r.name, [])
            if hasattr(r, "setup"):
                r.setup(self)
            self.reg_info[r.name] = r.describe() if hasattr(r, "describe") else r.name
            print(f"Regulariser {self.reg_info[r.name]}")
        self._regularisers = regularisers

        for _ in range(epochs):
            ep = self.iters_passed
            t0 = time.time()
            for r in regularisers:
                if hasattr(r, "on_epoch"):
                    r.on_epoch(ep, self)        # e.g. shrinkwrap
            learn_pupil = self.pupil_optimiser is not None and ep >= pupil_start
            do_spec, do_pup = True, learn_pupil
            if learn_pupil and alternate is not None:
                n_s, n_p = alternate
                do_spec = ((ep - pupil_start) % (n_s + n_p)) < n_s
                do_pup = not do_spec
            for p in self.spectrum.parameters():
                p.requires_grad_(do_spec)
            for p in self.pupil.parameters():
                p.requires_grad_(do_pup)
            do_bg = self.background_optimiser is not None and ep >= bg_start
            if self.background is not None:
                for p in self.background.parameters():
                    p.requires_grad_(do_bg)

            order = torch.randperm(N, generator=gen) if B < N else torch.arange(N)
            ep_loss, ep_misfit, ep_total = 0.0, 0.0, 0.0
            ep_regs = {r.name: 0.0 for r in regularisers}
            weights = {r.name: float(r.weight_at(ep)) for r in regularisers}
            # weighted terms first: they must build obj with grad before it is cached
            active = [r for r in regularisers if weights[r.name]]
            tracked = [r for r in regularisers if not weights[r.name]]

            for b0 in range(0, N, B):
                idx = order[b0:b0 + B].to(self.device)
                frac = len(idx) / N
                if do_spec:
                    self.spectrum_optimiser.zero_grad(set_to_none=True)
                if do_pup:
                    self.pupil_optimiser.zero_grad(set_to_none=True)
                if do_bg:
                    self.background_optimiser.zero_grad(set_to_none=True)

                S = self.spectrum()
                P = self.pupil()
                I_pred = abs2(ifft2c(self.sampler.fields(S, P, idx)))
                if self.background is not None:
                    I_pred = I_pred + self.background(idx)
                I_meas = I_all[idx]
                W = None if W_all is None else W_all[idx]
                total = loss_fn(I_pred, I_meas, norm, W)
                ep_loss += total.item()

                if regularisers:
                    ctx = RegContext(S, P)
                    for r in active:
                        pen = r.penalty(ctx)
                        total = total + frac * weights[r.name] * pen
                        ep_regs[r.name] += frac * pen.item()
                    with torch.no_grad():                  # weight 0: value tracked only
                        for r in tracked:
                            ep_regs[r.name] += frac * r.penalty(ctx).item()
                ep_total += total.item()

                with torch.no_grad():
                    r2 = (torch.sqrt(I_pred) - torch.sqrt(I_meas))**2
                    ep_misfit += ((torch.sum(r2) if W is None else torch.sum(W * r2)) / norm_amp).item()

                if not torch.isfinite(total):
                    raise FloatingPointError(f"non-finite loss at epoch {ep}")
                total.backward()

                if do_spec:
                    self.spectrum_optimiser.step()
                if do_pup:
                    self.pupil_optimiser.step()
                    if normalise_pupil:
                        self._normalise_gauge()
                if do_bg:
                    self.background_optimiser.step()
                    self.background.clamp_()

            if do_spec and self.spectrum_scheduler is not None:
                self.spectrum_scheduler.step()
            if do_pup and self.pupil_scheduler is not None:
                self.pupil_scheduler.step()
            if do_bg and self.background_scheduler is not None:
                self.background_scheduler.step()

            self.losses.append(ep_loss)
            self.total_losses.append(ep_total)
            self.data_misfits.append(ep_misfit)
            if self.background is not None:
                self.bg_history.append(float(self.background.B.detach().mean()) * self.img_scale)
            for r in regularisers:
                self.reg_losses[r.name].append(ep_regs[r.name])
                self.reg_weights[r.name].append(weights[r.name])
            self.epoch_times.append(time.time() - t0)
            self.iters_passed += 1

            if log_every and (ep % log_every == 0):
                regs = "".join(f", {k} = {v:.4e} (w {weights[k]:.2e})" for k, v in ep_regs.items())
                tot = f", total = {ep_total:.4e}" if regularisers else ""
                what = ("S+P" if do_spec and do_pup else "S" if do_spec else "P") + ("+B" if do_bg else "")
                bg = f", B mean = {self.bg_history[-1]:.4g}" if self.background is not None else ""
                print(f"Epoch {ep} [{what}]: loss = {ep_loss:.4e}{tot}, data misfit = {ep_misfit:.4e}"
                      f"{regs}{bg} ({self.epoch_times[-1]:.2f} s)")

        self._sync_numpy()

    @torch.no_grad()
    def _normalise_gauge(self):
        P = self.pupil()
        c = torch.sqrt(torch.mean(abs2(P[self.cover_t]))).item()
        if np.isfinite(c) and c > 0:
            self.pupil.scale_(c)
            self.spectrum.scale_(c)

    # ------------------------------------------------------------- results
    @torch.no_grad()
    def _sync_numpy(self):
        """Copy the current model to the numpy attributes used by plotting and saving,
        in the units of the input images."""
        S = self.spectrum().cpu().numpy() * np.sqrt(self.img_scale)
        self.rec_fourier_images = S
        self.pupil_func = self.pupil().cpu().numpy()
        self.obj_3D = self.inverse_fft_3d(S)
        self.rec_obj_images = self.obj_3D
        self.background_values = (None if self.background is None
                                  else self.background.per_image().cpu().numpy() * self.img_scale)

    @torch.no_grad()
    def current_object(self):
        """Current 3D object [z, x, y] (internal scale), numpy."""
        return ifft3c(self.spectrum()).cpu().numpy()

    @torch.no_grad()
    def predict_intensities(self, idx=None):
        """Model intensities in the input-image units, (N or B, n0, n1) numpy, including the
        background if there is one."""
        I = self.sampler.intensities(self.spectrum(), self.pupil(), idx)
        if self.background is not None:
            I = I + self.background(idx)
        return I.cpu().numpy() * self.img_scale

    def save_reconsturction(self, file_path, metadata={}):
        metadata = dict(metadata, engine="OptimFourierPtycho3D", pupil_model=self.pupil_model,
                        image_scale=self.img_scale,
                        pixel_threshold=str(getattr(self, "pixel_threshold", None)),
                        threshold_mode=str(getattr(self, "threshold_mode", None)),
                        masked_pixel_fraction=getattr(self, "masked_pixel_fraction", 0.0),
                        background=str(getattr(self, "bg_mode", None)),
                        bg_init=str(getattr(self, "bg_init_desc", None)),
                        bg_learnt=self.background_optimiser is not None)
        super().save_reconsturction(file_path, metadata)
        with h5py.File(file_path, "a") as h5f:
            losses = h5f["Losses"]
            losses["main_loss_values"].attrs["note"] = "data loss per epoch (normalised, see losses.py)"
            losses.create_dataset("epoch_times_s", data=np.array(self.epoch_times))
            losses.create_dataset("total_loss_values", data=np.array(self.total_losses))
            losses["total_loss_values"].attrs["note"] = "data loss + sum_r weight_r * reg_r, per epoch"
            for name, vals in self.reg_losses.items():
                d = losses.create_dataset(f"reg_{name}", data=np.array(vals))
                d.attrs["note"] = "unweighted penalty per epoch (also tracked while its weight is 0)"
                d.attrs["regulariser"] = self.reg_info.get(name, name)
                losses.create_dataset(f"reg_{name}_weight", data=np.array(self.reg_weights[name]))
            if getattr(self, "spectrum_mask", None) is not None:
                ds = h5f["Reconstructed_data"].create_dataset("Spectrum_mask", data=self.spectrum_mask,
                                                              compression="gzip")
                ds.attrs["note"] = "S held at 0 outside (q_z, Kx, Ky)"
            if self.background is not None:
                g = h5f["Reconstructed_data"]
                ds = g.create_dataset("Background", data=self.background_values)
                ds.attrs["note"] = ("incoherent background per image, input-image units: model "
                                    "I_j = |IFFT2c(P S)|^2 + B_j; engine image order (streaks concatenated)")
                ds.attrs["mode"] = self.bg_mode
                g.create_dataset("Background_init", data=self.bg_init_values)
                g["Background_init"].attrs["source"] = str(self.bg_init_desc)
                d = losses.create_dataset("background_mean", data=np.array(self.bg_history))
                d.attrs["note"] = "mean background over images per epoch, input-image units"
            for r in getattr(self, "_regularisers", []):
                for key, arr in (r.save_arrays().items() if hasattr(r, "save_arrays") else []):
                    if arr is not None:
                        ds = h5f["Reconstructed_data"].create_dataset(key, data=arr, compression="gzip")
                        ds.attrs["regulariser"] = self.reg_info.get(r.name, r.name)
                        if hasattr(r, "n_updates"):
                            ds.attrs["shrinkwrap_updates"] = r.n_updates
            if self.pupil_model == "poly":
                g = h5f["Reconstructed_data"]
                g.create_dataset("Pupil_poly_coeffs", data=self.pupil.coeffs.detach().cpu().numpy())
                g["Pupil_poly_coeffs"].attrs["note"] = ("S1..S29 square-polynomial phase coefficients (rad); "
                                                       "x = (k0-c0)/u_max/sqrt2, y = (k1-c1)/u_max/sqrt2")
                g["Pupil_poly_coeffs"].attrs["u_max_rad_nm_inv"] = self.u_max
                g["Pupil_poly_coeffs"].attrs["centre_rad_nm_inv"] = self.pupil_centre
