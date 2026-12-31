# -*- coding: utf-8 -*-
"""Shared 2D Gaussian sub-pixel position refinement, WCS conversion, and plot overlays.

Provides robust local elliptical (or circular) 2D Gaussian fitting with a constant
background offset, strict sanity-check validation, WCS propagation of centroid
positions and 1-sigma covariance uncertainties, extraction-coordinate resolution,
and consistent diagnostic plot overlays for both ``fastducc`` transient searches
and ``lotrun_periodicity`` periodicity searches.

Coordinate convention
---------------------
All pixel coordinates ``(x, y)`` follow the 0-based NumPy ``[y, x]`` image convention
(``origin=0`` in ``astropy.wcs.WCS.all_pix2world`` / ``pixel_to_world``), where the
centre of the lower-left pixel is ``(0.0, 0.0)`` and FITS 1-based ``CRPIX`` maps to
0-based ``CRPIX - 1``. Position angles ``pos_fit_pa_deg`` are measured astronomically
East of North in ``[0, 180)`` degrees.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.wcs import WCS
from scipy.optimize import least_squares

logger = logging.getLogger("fastducc.position_fit")

FWHM_FACTOR: float = 2.0 * math.sqrt(2.0 * math.log(2.0))

DEFAULT_FIT_RADIUS_PIX: int = 6
DEFAULT_MIN_VALID_PIXELS: int = 12
DEFAULT_MAX_OFFSET_PIX: float = 3.0
DEFAULT_MIN_SIGMA_PIX: float = 0.4
DEFAULT_MAX_SIGMA_PIX: float = 6.0
DEFAULT_MAX_AXIS_RATIO: float = 10.0
DEFAULT_MAX_RHO: float = 0.95
DEFAULT_MIN_AMP_SNR: float = 3.0
DEFAULT_MAX_POS_ERR_PIX: float = 3.0
DEFAULT_DS_POS_MATCH_TOL_ARCSEC: float = 0.05

POS_FIT_META_FIELDS: Tuple[str, ...] = (
    "ra_fit_deg",
    "dec_fit_deg",
    "ra_fit_err_arcsec",
    "dec_fit_err_arcsec",
    "pos_fit_offset_arcsec",
    "pos_fit_x_pix",
    "pos_fit_y_pix",
    "pos_fit_fwhm_maj_arcsec",
    "pos_fit_fwhm_min_arcsec",
    "pos_fit_pa_deg",
    "pos_fit_amp",
    "pos_fit_bg",
    "pos_fit_ok",
    "pos_fit_status",
)

DS_POS_META_FIELDS: Tuple[str, ...] = (
    "ds_ra_deg",
    "ds_dec_deg",
    "ds_pos_source",
)

ALL_POS_REFINE_FIELDS: Tuple[str, ...] = POS_FIT_META_FIELDS + DS_POS_META_FIELDS


@dataclass(frozen=True)
class PositionFitResult:
    """Result of a 2D Gaussian sub-pixel position fit on an exemplar cutout."""

    pos_fit_ok: bool
    pos_fit_status: str
    ra_det_deg: float = float("nan")
    dec_det_deg: float = float("nan")
    ra_fit_deg: float = float("nan")
    dec_fit_deg: float = float("nan")
    ra_fit_err_arcsec: float = float("nan")
    dec_fit_err_arcsec: float = float("nan")
    pos_fit_offset_arcsec: float = float("nan")
    pos_fit_x_pix: float = float("nan")
    pos_fit_y_pix: float = float("nan")
    pos_fit_x_err_pix: float = float("nan")
    pos_fit_y_err_pix: float = float("nan")
    pos_fit_fwhm_maj_arcsec: float = float("nan")
    pos_fit_fwhm_min_arcsec: float = float("nan")
    pos_fit_pa_deg: float = float("nan")
    pos_fit_fwhm_maj_pix: float = float("nan")
    pos_fit_fwhm_min_pix: float = float("nan")
    pos_fit_theta_deg: float = float("nan")
    pos_fit_amp: float = float("nan")
    pos_fit_bg: float = float("nan")
    n_valid_pixels: int = 0

    def to_metadata_dict(self) -> Dict[str, Any]:
        """Return the canonical scalar metadata dictionary for HDF5 and table storage."""
        return {
            "ra_fit_deg": float(self.ra_fit_deg),
            "dec_fit_deg": float(self.dec_fit_deg),
            "ra_fit_err_arcsec": float(self.ra_fit_err_arcsec),
            "dec_fit_err_arcsec": float(self.dec_fit_err_arcsec),
            "pos_fit_offset_arcsec": float(self.pos_fit_offset_arcsec),
            "pos_fit_x_pix": float(self.pos_fit_x_pix),
            "pos_fit_y_pix": float(self.pos_fit_y_pix),
            "pos_fit_fwhm_maj_arcsec": float(self.pos_fit_fwhm_maj_arcsec),
            "pos_fit_fwhm_min_arcsec": float(self.pos_fit_fwhm_min_arcsec),
            "pos_fit_pa_deg": float(self.pos_fit_pa_deg),
            "pos_fit_amp": float(self.pos_fit_amp),
            "pos_fit_bg": float(self.pos_fit_bg),
            "pos_fit_ok": bool(self.pos_fit_ok),
            "pos_fit_status": str(self.pos_fit_status),
        }


def _failed_result(
    status: str,
    *,
    ra_det_deg: float = float("nan"),
    dec_det_deg: float = float("nan"),
    n_valid_pixels: int = 0,
    amp: float = float("nan"),
    bg: float = float("nan"),
    x_fit: float = float("nan"),
    y_fit: float = float("nan"),
) -> PositionFitResult:
    """Build a failed :class:`PositionFitResult` with NaN refined coordinates."""
    return PositionFitResult(
        pos_fit_ok=False,
        pos_fit_status=str(status),
        ra_det_deg=float(ra_det_deg),
        dec_det_deg=float(dec_det_deg),
        pos_fit_x_pix=float(x_fit),
        pos_fit_y_pix=float(y_fit),
        pos_fit_amp=float(amp),
        pos_fit_bg=float(bg),
        n_valid_pixels=int(n_valid_pixels),
    )


def sky_sep_arcsec(ra1_deg: float, dec1_deg: float, ra2_deg: float, dec2_deg: float) -> float:
    """Great-circle angular separation in arcseconds via the haversine formula."""
    if not (
        math.isfinite(ra1_deg)
        and math.isfinite(dec1_deg)
        and math.isfinite(ra2_deg)
        and math.isfinite(dec2_deg)
    ):
        return float("nan")
    r1 = math.radians(ra1_deg)
    d1 = math.radians(dec1_deg)
    r2 = math.radians(ra2_deg)
    d2 = math.radians(dec2_deg)
    dra = r1 - r2
    ddec = d1 - d2
    a = math.sin(0.5 * ddec) ** 2 + math.cos(d1) * math.cos(d2) * math.sin(0.5 * dra) ** 2
    a = min(1.0, max(0.0, a))
    return math.degrees(2.0 * math.asin(math.sqrt(a))) * 3600.0


def _wrap_delta_ra_deg(dra_deg: float) -> float:
    """Wrap an RA difference into ``[-180, 180)`` degrees."""
    return ((dra_deg + 180.0) % 360.0) - 180.0


def local_wcs_jacobian_arcsec(
    cutout_wcs: WCS,
    x_pix: float,
    y_pix: float,
    *,
    eps_pix: float = 1e-3,
) -> Tuple[np.ndarray, float, float]:
    """Compute local pixel-to-(East, North) Jacobian [arcsec/pix] at 0-based ``(x_pix, y_pix)``.

    Returns ``(M, ra_deg, dec_deg)`` where ``M`` is a ``(2, 2)`` matrix mapping a
    pixel displacement ``(dx, dy)`` to tangent-plane ``(dEast_arcsec, dNorth_arcsec)``.
    """
    w_cel = cutout_wcs.celestial
    pts_x = np.array([x_pix, x_pix + eps_pix, x_pix - eps_pix, x_pix, x_pix], dtype=np.float64)
    pts_y = np.array([y_pix, y_pix, y_pix, y_pix + eps_pix, y_pix - eps_pix], dtype=np.float64)
    ra_arr, dec_arr = w_cel.all_pix2world(pts_x, pts_y, 0)
    ra0 = float(ra_arr[0]) % 360.0
    dec0 = float(dec_arr[0])
    cos_dec = math.cos(math.radians(dec0))

    d_east_dx = _wrap_delta_ra_deg(float(ra_arr[1]) - float(ra_arr[2])) / (2.0 * eps_pix) * cos_dec * 3600.0
    d_north_dx = (float(dec_arr[1]) - float(dec_arr[2])) / (2.0 * eps_pix) * 3600.0
    d_east_dy = _wrap_delta_ra_deg(float(ra_arr[3]) - float(ra_arr[4])) / (2.0 * eps_pix) * cos_dec * 3600.0
    d_north_dy = (float(dec_arr[3]) - float(dec_arr[4])) / (2.0 * eps_pix) * 3600.0

    mat = np.array(
        [
            [d_east_dx, d_east_dy],
            [d_north_dx, d_north_dy],
        ],
        dtype=np.float64,
    )
    return mat, ra0, dec0


def _eigendecompose_2x2_sym(c_xx: float, c_xy: float, c_yy: float) -> Tuple[float, float, float]:
    """Return ``(lam_maj, lam_min, theta_rad)`` for a 2x2 symmetric matrix.

    ``theta_rad`` is the angle of the major eigenvector measured counter-clockwise
    from the first axis in ``[-pi/2, pi/2]``.
    """
    tr = c_xx + c_yy
    diff = c_xx - c_yy
    rad = math.hypot(diff, 2.0 * c_xy)
    lam_maj = 0.5 * (tr + rad)
    lam_min = 0.5 * (tr - rad)
    theta_rad = 0.5 * math.atan2(2.0 * c_xy, diff)
    return lam_maj, lam_min, theta_rad


def _eval_elliptical_res_and_jac(
    p: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Residuals and analytic Jacobian for ``G(x, y) = B + A * exp(-Q)`` (elliptical)."""
    amp, xc, yc, sx, sy, rho, bg = p
    dx = x - xc
    dy = y - yc
    u_v = dx / sx
    v_v = dy / sy
    c = 1.0 - rho * rho
    q = 0.5 * (u_v * u_v - 2.0 * rho * u_v * v_v + v_v * v_v) / c
    q_clip = np.clip(q, 0.0, 500.0)
    e = np.exp(-q_clip)
    res = bg + amp * e - z

    ae = amp * e
    inv_c = 1.0 / c
    u_m_rv = u_v - rho * v_v
    v_m_ru = v_v - rho * u_v

    jac = np.empty((x.size, 7), dtype=np.float64)
    jac[:, 0] = e
    jac[:, 1] = ae * (u_m_rv * inv_c / sx)
    jac[:, 2] = ae * (v_m_ru * inv_c / sy)
    jac[:, 3] = ae * (u_v * u_m_rv * inv_c / sx)
    jac[:, 4] = ae * (v_v * v_m_ru * inv_c / sy)
    jac[:, 5] = ae * ((u_v * v_v - 2.0 * rho * q) * inv_c)
    jac[:, 6] = 1.0
    return res, jac


def _eval_circular_res_and_jac(
    p: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Residuals and analytic Jacobian for ``G(x, y) = B + A * exp(-r^2 / (2 s^2))``."""
    amp, xc, yc, s, bg = p
    dx = x - xc
    dy = y - yc
    r2 = dx * dx + dy * dy
    inv_s2 = 1.0 / (s * s)
    q = 0.5 * r2 * inv_s2
    e = np.exp(-np.clip(q, 0.0, 500.0))
    res = bg + amp * e - z

    ae = amp * e
    jac = np.empty((x.size, 5), dtype=np.float64)
    jac[:, 0] = e
    jac[:, 1] = ae * (dx * inv_s2)
    jac[:, 2] = ae * (dy * inv_s2)
    jac[:, 3] = ae * (r2 * inv_s2 / s)
    jac[:, 4] = 1.0
    return res, jac


def fit_position_2d_gaussian(
    cutout: Optional[np.ndarray],
    cutout_wcs: Optional[WCS],
    x0: Optional[float] = None,
    y0: Optional[float] = None,
    *,
    ra_det_deg: Optional[float] = None,
    dec_det_deg: Optional[float] = None,
    circular: bool = False,
    fit_radius_pix: Optional[int] = None,
    psf_fwhm_pix: Optional[float] = None,
    min_valid_pixels: int = DEFAULT_MIN_VALID_PIXELS,
    max_offset_pix: Optional[float] = None,
    max_offset_arcsec: Optional[float] = None,
    min_sigma_pix: float = DEFAULT_MIN_SIGMA_PIX,
    max_sigma_pix: Optional[float] = None,
    max_axis_ratio: float = DEFAULT_MAX_AXIS_RATIO,
    max_rho: float = DEFAULT_MAX_RHO,
    min_amp_snr: float = DEFAULT_MIN_AMP_SNR,
    max_pos_err_pix: Optional[float] = None,
    allow_negative: bool = False,
) -> PositionFitResult:
    """Fit a 2D Gaussian + constant offset to a local window of ``cutout`` and validate it.

    Parameters
    ----------
    cutout : np.ndarray
        2D exemplar image cutout ``(Ny, Nx)``.
    cutout_wcs : astropy.wcs.WCS
        Exact 2D celestial WCS for ``cutout`` (preserving cutout ``CRPIX`` origin).
    x0, y0 : float, optional
        Initial 0-based detection pixel inside ``cutout``. Defaults to
        ``(cutout.shape[1] // 2, cutout.shape[0] // 2)`` (or projected
        ``(ra_det_deg, dec_det_deg)`` if ``x0``/``y0`` are omitted and sky coords given).
    ra_det_deg, dec_det_deg : float, optional
        Original detection celestial coordinates in degrees (used for computing
        ``pos_fit_offset_arcsec``; defaults to ``cutout_wcs.all_pix2world(x0, y0, 0)``).
    circular : bool, default False
        Fit an isotropic circular Gaussian instead of an elliptical Gaussian.
    fit_radius_pix : int, optional
        Half-width in pixels of the square fitting window around ``(x0, y0)``.
        Defaults to ``clip(round(2.5 * psf_fwhm_pix), 5, 10)`` if ``psf_fwhm_pix``
        is supplied, else :data:`DEFAULT_FIT_RADIUS_PIX` (6 pixels, 13x13 box).
    psf_fwhm_pix : float, optional
        Optional PSF FWHM in pixels used to scale the default fit box and initial width.
    min_valid_pixels : int, default 12
        Minimum number of finite pixels required inside the local fit box.
    max_offset_pix : float, optional
        Maximum allowed centroid shift from ``(x0, y0)`` in pixels (default 3.0).
    max_offset_arcsec : float, optional
        Optional maximum allowed angular offset in arcseconds.
    min_sigma_pix : float, default 0.4
        Minimum allowed Gaussian minor-axis standard deviation in pixels.
    max_sigma_pix : float, optional
        Maximum allowed Gaussian major-axis standard deviation in pixels.
    max_axis_ratio : float, default 10.0
        Maximum allowed ``sigma_maj / sigma_min`` ratio.
    max_rho : float, default 0.95
        Maximum allowed magnitude of correlation parameter ``rho``.
    min_amp_snr : float, default 3.0
        Minimum allowed amplitude significance ``|A| / sigma_A``.
    max_pos_err_pix : float, optional
        Maximum allowed 1-sigma centroid uncertainty in pixels.
    allow_negative : bool, default False
        Allow negative fitted amplitudes (for signed searches such as Stokes V).
    """
    if cutout is None or cutout_wcs is None:
        return _failed_result(
            "invalid_input",
            ra_det_deg=float(ra_det_deg) if ra_det_deg is not None else float("nan"),
            dec_det_deg=float(dec_det_deg) if dec_det_deg is not None else float("nan"),
        )

    img = np.asarray(cutout, dtype=np.float64)
    if img.ndim != 2:
        img = np.squeeze(img)
    if img.ndim != 2 or img.shape[0] < 3 or img.shape[1] < 3:
        return _failed_result("invalid_input")
    ny, nx = img.shape

    try:
        w_cel = cutout_wcs.celestial
        if w_cel.naxis != 2:
            return _failed_result("invalid_input")
    except Exception:
        return _failed_result("invalid_input")

    if x0 is None or y0 is None:
        if (
            ra_det_deg is not None
            and dec_det_deg is not None
            and math.isfinite(float(ra_det_deg))
            and math.isfinite(float(dec_det_deg))
        ):
            try:
                px_d, py_d = w_cel.all_world2pix(float(ra_det_deg), float(dec_det_deg), 0)
                x0 = float(px_d)
                y0 = float(py_d)
            except Exception:
                x0 = float(nx // 2)
                y0 = float(ny // 2)
        else:
            x0 = float(nx // 2)
            y0 = float(ny // 2)
    else:
        x0 = float(x0)
        y0 = float(y0)

    if not (math.isfinite(x0) and math.isfinite(y0)):
        return _failed_result("invalid_input")
    if x0 < -0.5 or x0 > nx - 0.5 or y0 < -0.5 or y0 > ny - 0.5:
        return _failed_result("out_of_bounds")

    try:
        ra0_wcs, dec0_wcs = w_cel.all_pix2world(x0, y0, 0)
        ra0_wcs = float(ra0_wcs) % 360.0
        dec0_wcs = float(dec0_wcs)
    except Exception:
        return _failed_result("invalid_input")

    det_ra = (
        float(ra_det_deg) % 360.0
        if (ra_det_deg is not None and math.isfinite(float(ra_det_deg)))
        else ra0_wcs
    )
    det_dec = (
        float(dec_det_deg)
        if (dec_det_deg is not None and math.isfinite(float(dec_det_deg)))
        else dec0_wcs
    )

    # Resolve local window and sanity-check thresholds
    has_psf = psf_fwhm_pix is not None and math.isfinite(float(psf_fwhm_pix)) and float(psf_fwhm_pix) > 0.0
    if fit_radius_pix is not None:
        r_box = max(2, int(fit_radius_pix))
    elif has_psf:
        r_box = int(np.clip(round(2.5 * float(psf_fwhm_pix)), 5, 10))
    else:
        r_box = DEFAULT_FIT_RADIUS_PIX

    if max_offset_pix is not None:
        eff_max_offset_pix = float(max_offset_pix)
    elif has_psf:
        eff_max_offset_pix = max(2.0, 1.5 * float(psf_fwhm_pix))
    else:
        eff_max_offset_pix = DEFAULT_MAX_OFFSET_PIX

    if max_sigma_pix is not None:
        eff_max_sigma_pix = float(max_sigma_pix)
    else:
        eff_max_sigma_pix = min(float(max(r_box, DEFAULT_MAX_SIGMA_PIX)), 0.45 * float(min(ny, nx)))

    eff_max_pos_err_pix = (
        float(max_pos_err_pix)
        if max_pos_err_pix is not None
        else max(2.0, eff_max_offset_pix, DEFAULT_MAX_POS_ERR_PIX)
    )

    ix0 = int(round(x0))
    iy0 = int(round(y0))
    x_lo = max(0, ix0 - r_box)
    x_hi = min(nx, ix0 + r_box + 1)
    y_lo = max(0, iy0 - r_box)
    y_hi = min(ny, iy0 + r_box + 1)

    sub = img[y_lo:y_hi, x_lo:x_hi]
    yy, xx = np.mgrid[y_lo:y_hi, x_lo:x_hi]
    finite = np.isfinite(sub)
    n_valid = int(np.count_nonzero(finite))
    n_params = 5 if circular else 7
    min_req = max(int(min_valid_pixels), n_params + 2)
    if n_valid < min_req:
        return _failed_result(
            "insufficient_pixels",
            ra_det_deg=det_ra,
            dec_det_deg=det_dec,
            n_valid_pixels=n_valid,
        )

    # Require at least one finite pixel in the immediate 3x3 neighbourhood of (x0, y0)
    near_centre = finite & (np.abs(xx - x0) <= 1.5) & (np.abs(yy - y0) <= 1.5)
    if not np.any(near_centre):
        return _failed_result(
            "insufficient_pixels",
            ra_det_deg=det_ra,
            dec_det_deg=det_dec,
            n_valid_pixels=n_valid,
        )

    x_v = xx[finite].astype(np.float64)
    y_v = yy[finite].astype(np.float64)
    z_v = sub[finite].astype(np.float64)

    z_ptp = float(np.max(z_v) - np.min(z_v))
    if not math.isfinite(z_ptp) or z_ptp <= 0.0:
        return _failed_result(
            "fit_failed",
            ra_det_deg=det_ra,
            dec_det_deg=det_dec,
            n_valid_pixels=n_valid,
        )

    # Estimate local background from outer ring of fit window
    dist = np.hypot(x_v - x0, y_v - y0)
    outer = dist >= max(2.0, 0.6 * float(r_box))
    bg0 = float(np.median(z_v[outer])) if np.count_nonzero(outer) >= 6 else float(np.median(z_v))

    # Estimate peak amplitude & centre near (x0, y0) so distant bright neighbours do not pull the initial guess
    core = dist <= min(2.5, float(r_box))
    if np.any(core):
        z_core = z_v[core]
        x_core = x_v[core]
        y_core = y_v[core]
    else:
        z_core, x_core, y_core = z_v, x_v, y_v

    idx_max = int(np.argmax(z_core))
    idx_min = int(np.argmin(z_core))
    pos_dev = float(z_core[idx_max] - bg0)
    neg_dev = float(z_core[idx_min] - bg0)

    if allow_negative and abs(neg_dev) > abs(pos_dev):
        amp0 = neg_dev
        x_init = float(x_core[idx_min])
        y_init = float(y_core[idx_min])
    elif (not allow_negative) and (neg_dev < 0.0) and (abs(neg_dev) > 2.0 * max(pos_dev, 0.0)):
        # Allow a genuine negative trough to converge cleanly so sanity check records negative_amplitude
        amp0 = neg_dev
        x_init = float(x_core[idx_min])
        y_init = float(y_core[idx_min])
    else:
        amp0 = pos_dev if pos_dev != 0.0 else (z_ptp * 0.5)
        x_init = float(x_core[idx_max])
        y_init = float(y_core[idx_max])

    sig0 = (float(psf_fwhm_pix) / FWHM_FACTOR) if has_psf else 1.5
    sig0 = float(np.clip(sig0, 0.6, max(1.5, 0.5 * float(r_box))))

    # Set optimiser bounds slightly wider than sanity limits so degenerate fits are detected rather than clamped
    sig_lo_opt = 0.05
    sig_hi_opt = max(12.0, 3.0 * float(r_box))
    x_lo_opt = float(x_lo) - 0.5
    x_hi_opt = float(x_hi) - 0.5
    y_lo_opt = float(y_lo) - 0.5
    y_hi_opt = float(y_hi) - 0.5

    if circular:
        p0 = np.array([amp0, x_init, y_init, sig0, bg0], dtype=np.float64)
        lb = np.array([-np.inf, x_lo_opt, y_lo_opt, sig_lo_opt, -np.inf], dtype=np.float64)
        ub = np.array([np.inf, x_hi_opt, y_hi_opt, sig_hi_opt, np.inf], dtype=np.float64)

        def _fun(p: np.ndarray) -> np.ndarray:
            return _eval_circular_res_and_jac(p, x_v, y_v, z_v)[0]

        def _jac(p: np.ndarray) -> np.ndarray:
            return _eval_circular_res_and_jac(p, x_v, y_v, z_v)[1]
    else:
        p0 = np.array([amp0, x_init, y_init, sig0, sig0, 0.0, bg0], dtype=np.float64)
        lb = np.array([-np.inf, x_lo_opt, y_lo_opt, sig_lo_opt, sig_lo_opt, -0.98, -np.inf], dtype=np.float64)
        ub = np.array([np.inf, x_hi_opt, y_hi_opt, sig_hi_opt, sig_hi_opt, 0.98, np.inf], dtype=np.float64)

        def _fun(p: np.ndarray) -> np.ndarray:
            return _eval_elliptical_res_and_jac(p, x_v, y_v, z_v)[0]

        def _jac(p: np.ndarray) -> np.ndarray:
            return _eval_elliptical_res_and_jac(p, x_v, y_v, z_v)[1]

    try:
        opt = least_squares(
            _fun,
            p0,
            jac=_jac,
            bounds=(lb, ub),
            method="trf",
            max_nfev=300,
        )
    except Exception:
        return _failed_result(
            "fit_failed",
            ra_det_deg=det_ra,
            dec_det_deg=det_dec,
            n_valid_pixels=n_valid,
        )

    if (not opt.success) or (not np.all(np.isfinite(opt.x))):
        return _failed_result(
            "fit_failed",
            ra_det_deg=det_ra,
            dec_det_deg=det_dec,
            n_valid_pixels=n_valid,
        )

    if circular:
        amp_fit, x_fit, y_fit, s_fit, bg_fit = (float(v) for v in opt.x)
        sx_fit, sy_fit, rho_fit = s_fit, s_fit, 0.0
    else:
        amp_fit, x_fit, y_fit, sx_fit, sy_fit, rho_fit, bg_fit = (float(v) for v in opt.x)

    # Sanity check 1: Amplitude sign
    if (not allow_negative and amp_fit <= 0.0) or (allow_negative and amp_fit == 0.0):
        return _failed_result(
            "negative_amplitude",
            ra_det_deg=det_ra,
            dec_det_deg=det_dec,
            n_valid_pixels=n_valid,
            amp=amp_fit,
            bg=bg_fit,
            x_fit=x_fit,
            y_fit=y_fit,
        )

    # Sanity check 2: Fitted centre inside fit window and within max offset
    in_window = (
        (float(x_lo) <= x_fit <= float(x_hi - 1))
        and (float(y_lo) <= y_fit <= float(y_hi - 1))
    )
    pix_offset = math.hypot(x_fit - x0, y_fit - y0)
    if (not in_window) or (not math.isfinite(pix_offset)) or (pix_offset > eff_max_offset_pix):
        return _failed_result(
            "out_of_bounds",
            ra_det_deg=det_ra,
            dec_det_deg=det_dec,
            n_valid_pixels=n_valid,
            amp=amp_fit,
            bg=bg_fit,
            x_fit=x_fit,
            y_fit=y_fit,
        )

    # Convert fitted sub-pixel centre via exact cutout WCS (origin=0)
    try:
        mat_en, ra_fit_deg, dec_fit_deg = local_wcs_jacobian_arcsec(w_cel, x_fit, y_fit)
    except Exception:
        return _failed_result(
            "out_of_bounds",
            ra_det_deg=det_ra,
            dec_det_deg=det_dec,
            n_valid_pixels=n_valid,
            amp=amp_fit,
            bg=bg_fit,
            x_fit=x_fit,
            y_fit=y_fit,
        )

    if not (
        math.isfinite(ra_fit_deg)
        and math.isfinite(dec_fit_deg)
        and -90.0 <= dec_fit_deg <= 90.0
        and np.all(np.isfinite(mat_en))
    ):
        return _failed_result(
            "out_of_bounds",
            ra_det_deg=det_ra,
            dec_det_deg=det_dec,
            n_valid_pixels=n_valid,
            amp=amp_fit,
            bg=bg_fit,
            x_fit=x_fit,
            y_fit=y_fit,
        )

    offset_arcsec = sky_sep_arcsec(det_ra, det_dec, ra_fit_deg, dec_fit_deg)
    if not math.isfinite(offset_arcsec):
        return _failed_result(
            "out_of_bounds",
            ra_det_deg=det_ra,
            dec_det_deg=det_dec,
            n_valid_pixels=n_valid,
            amp=amp_fit,
            bg=bg_fit,
            x_fit=x_fit,
            y_fit=y_fit,
        )
    if max_offset_arcsec is not None and offset_arcsec > float(max_offset_arcsec):
        return _failed_result(
            "out_of_bounds",
            ra_det_deg=det_ra,
            dec_det_deg=det_dec,
            n_valid_pixels=n_valid,
            amp=amp_fit,
            bg=bg_fit,
            x_fit=x_fit,
            y_fit=y_fit,
        )

    # Sanity check 3: Gaussian widths & correlation
    if abs(rho_fit) > float(max_rho):
        return _failed_result(
            "invalid_width",
            ra_det_deg=det_ra,
            dec_det_deg=det_dec,
            n_valid_pixels=n_valid,
            amp=amp_fit,
            bg=bg_fit,
            x_fit=x_fit,
            y_fit=y_fit,
        )

    sig_xx = sx_fit * sx_fit
    sig_yy = sy_fit * sy_fit
    sig_xy = rho_fit * sx_fit * sy_fit
    lam_maj_pix, lam_min_pix, theta_pix_rad = _eigendecompose_2x2_sym(sig_xx, sig_xy, sig_yy)
    if lam_min_pix <= 0.0 or lam_maj_pix <= 0.0:
        return _failed_result(
            "invalid_width",
            ra_det_deg=det_ra,
            dec_det_deg=det_dec,
            n_valid_pixels=n_valid,
            amp=amp_fit,
            bg=bg_fit,
            x_fit=x_fit,
            y_fit=y_fit,
        )
    sigma_maj_pix = math.sqrt(lam_maj_pix)
    sigma_min_pix = math.sqrt(lam_min_pix)
    if (
        not (math.isfinite(sigma_maj_pix) and math.isfinite(sigma_min_pix))
        or sigma_min_pix < float(min_sigma_pix)
        or sigma_maj_pix > eff_max_sigma_pix
        or (sigma_maj_pix / sigma_min_pix) > float(max_axis_ratio)
    ):
        return _failed_result(
            "invalid_width",
            ra_det_deg=det_ra,
            dec_det_deg=det_dec,
            n_valid_pixels=n_valid,
            amp=amp_fit,
            bg=bg_fit,
            x_fit=x_fit,
            y_fit=y_fit,
        )

    # Sanity check 4: Covariance matrix & 1-sigma uncertainties
    dof = n_valid - n_params
    if dof <= 0:
        return _failed_result(
            "invalid_covariance",
            ra_det_deg=det_ra,
            dec_det_deg=det_dec,
            n_valid_pixels=n_valid,
            amp=amp_fit,
            bg=bg_fit,
            x_fit=x_fit,
            y_fit=y_fit,
        )
    try:
        _, s_vals, vt = np.linalg.svd(opt.jac, full_matrices=False)
    except np.linalg.LinAlgError:
        return _failed_result(
            "invalid_covariance",
            ra_det_deg=det_ra,
            dec_det_deg=det_dec,
            n_valid_pixels=n_valid,
            amp=amp_fit,
            bg=bg_fit,
            x_fit=x_fit,
            y_fit=y_fit,
        )
    if (
        s_vals.size != n_params
        or not np.all(np.isfinite(s_vals))
        or s_vals[0] <= 0.0
        or s_vals[-1] <= 1e-10 * s_vals[0]
    ):
        return _failed_result(
            "invalid_covariance",
            ra_det_deg=det_ra,
            dec_det_deg=det_dec,
            n_valid_pixels=n_valid,
            amp=amp_fit,
            bg=bg_fit,
            x_fit=x_fit,
            y_fit=y_fit,
        )

    res_var = float(np.sum(opt.fun * opt.fun)) / float(dof)
    if (not math.isfinite(res_var)) or res_var <= 0.0:
        return _failed_result(
            "invalid_covariance",
            ra_det_deg=det_ra,
            dec_det_deg=det_dec,
            n_valid_pixels=n_valid,
            amp=amp_fit,
            bg=bg_fit,
            x_fit=x_fit,
            y_fit=y_fit,
        )

    cov = ((vt.T / (s_vals * s_vals)) @ vt) * res_var
    if not np.all(np.isfinite(cov)):
        return _failed_result(
            "invalid_covariance",
            ra_det_deg=det_ra,
            dec_det_deg=det_dec,
            n_valid_pixels=n_valid,
            amp=amp_fit,
            bg=bg_fit,
            x_fit=x_fit,
            y_fit=y_fit,
        )

    var_amp = float(cov[0, 0])
    var_x = float(cov[1, 1])
    var_y = float(cov[2, 2])
    if var_amp <= 0.0 or var_x <= 0.0 or var_y <= 0.0:
        return _failed_result(
            "invalid_covariance",
            ra_det_deg=det_ra,
            dec_det_deg=det_dec,
            n_valid_pixels=n_valid,
            amp=amp_fit,
            bg=bg_fit,
            x_fit=x_fit,
            y_fit=y_fit,
        )

    sigma_amp = math.sqrt(var_amp)
    sigma_x_pix = math.sqrt(var_x)
    sigma_y_pix = math.sqrt(var_y)
    if max(sigma_x_pix, sigma_y_pix) > eff_max_pos_err_pix:
        return _failed_result(
            "invalid_covariance",
            ra_det_deg=det_ra,
            dec_det_deg=det_dec,
            n_valid_pixels=n_valid,
            amp=amp_fit,
            bg=bg_fit,
            x_fit=x_fit,
            y_fit=y_fit,
        )

    # Propagate centroid pixel covariance to on-sky (East, North) arcsecond uncertainties
    cov_xy = cov[1:3, 1:3]
    cov_en = mat_en @ cov_xy @ mat_en.T
    if not np.all(np.isfinite(cov_en)) or cov_en[0, 0] <= 0.0 or cov_en[1, 1] <= 0.0:
        return _failed_result(
            "invalid_covariance",
            ra_det_deg=det_ra,
            dec_det_deg=det_dec,
            n_valid_pixels=n_valid,
            amp=amp_fit,
            bg=bg_fit,
            x_fit=x_fit,
            y_fit=y_fit,
        )
    ra_err_arcsec = math.sqrt(float(cov_en[0, 0]))
    dec_err_arcsec = math.sqrt(float(cov_en[1, 1]))

    # Sanity check 5: Fitted peak amplitude significance
    amp_snr = abs(amp_fit) / sigma_amp
    if (not math.isfinite(amp_snr)) or amp_snr < float(min_amp_snr):
        return _failed_result(
            "low_significance",
            ra_det_deg=det_ra,
            dec_det_deg=det_dec,
            n_valid_pixels=n_valid,
            amp=amp_fit,
            bg=bg_fit,
            x_fit=x_fit,
            y_fit=y_fit,
        )

    # Propagate Gaussian shape covariance to sky (East, North) arcsec FWHM and PA (East of North)
    shape_xy = np.array([[sig_xx, sig_xy], [sig_xy, sig_yy]], dtype=np.float64)
    shape_en = mat_en @ shape_xy @ mat_en.T
    lam_maj_sky, lam_min_sky, theta_en_rad = _eigendecompose_2x2_sym(
        float(shape_en[0, 0]),
        float(shape_en[0, 1]),
        float(shape_en[1, 1]),
    )
    if lam_maj_sky <= 0.0 or lam_min_sky <= 0.0:
        return _failed_result(
            "invalid_width",
            ra_det_deg=det_ra,
            dec_det_deg=det_dec,
            n_valid_pixels=n_valid,
            amp=amp_fit,
            bg=bg_fit,
            x_fit=x_fit,
            y_fit=y_fit,
        )

    fwhm_maj_arcsec = FWHM_FACTOR * math.sqrt(lam_maj_sky)
    fwhm_min_arcsec = FWHM_FACTOR * math.sqrt(lam_min_sky)
    # Eigenvector in (East, North) is (cos(theta_en), sin(theta_en)); PA is East of North.
    v_e = math.cos(theta_en_rad)
    v_n = math.sin(theta_en_rad)
    pa_deg = math.degrees(math.atan2(v_e, v_n)) % 180.0

    return PositionFitResult(
        pos_fit_ok=True,
        pos_fit_status="ok",
        ra_det_deg=det_ra,
        dec_det_deg=det_dec,
        ra_fit_deg=ra_fit_deg,
        dec_fit_deg=dec_fit_deg,
        ra_fit_err_arcsec=ra_err_arcsec,
        dec_fit_err_arcsec=dec_err_arcsec,
        pos_fit_offset_arcsec=offset_arcsec,
        pos_fit_x_pix=x_fit,
        pos_fit_y_pix=y_fit,
        pos_fit_x_err_pix=sigma_x_pix,
        pos_fit_y_err_pix=sigma_y_pix,
        pos_fit_fwhm_maj_arcsec=fwhm_maj_arcsec,
        pos_fit_fwhm_min_arcsec=fwhm_min_arcsec,
        pos_fit_pa_deg=pa_deg,
        pos_fit_fwhm_maj_pix=FWHM_FACTOR * sigma_maj_pix,
        pos_fit_fwhm_min_pix=FWHM_FACTOR * sigma_min_pix,
        pos_fit_theta_deg=math.degrees(theta_pix_rad) % 180.0,
        pos_fit_amp=amp_fit,
        pos_fit_bg=bg_fit,
        n_valid_pixels=n_valid,
    )


def _as_bool(val: Any) -> bool:
    """Parse a scalar boolean or string representation safely."""
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if val is None:
        return False
    s = str(val).strip().lower()
    return s in ("true", "1", "yes", "t")


def _as_float(val: Any, default: float = float("nan")) -> float:
    if val is None:
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _as_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8", errors="replace").rstrip("\x00").strip()
    s = str(val).strip()
    return "" if s.lower() in ("none", "nan", "--") else s


def extract_pos_fit_dict(obj: Any) -> Dict[str, Any]:
    """Extract normalised position-fit and dynspec-provenance fields from a dict, row, or record."""
    if isinstance(obj, PositionFitResult):
        return obj.to_metadata_dict()

    def _get(k: str, default: Any = None) -> Any:
        if isinstance(obj, Mapping):
            return obj.get(k, default)
        if hasattr(obj, "colnames"):
            return obj[k] if k in obj.colnames else default
        return getattr(obj, k, default)

    out: Dict[str, Any] = {
        "ra_fit_deg": _as_float(_get("ra_fit_deg")),
        "dec_fit_deg": _as_float(_get("dec_fit_deg")),
        "ra_fit_err_arcsec": _as_float(_get("ra_fit_err_arcsec")),
        "dec_fit_err_arcsec": _as_float(_get("dec_fit_err_arcsec")),
        "pos_fit_offset_arcsec": _as_float(_get("pos_fit_offset_arcsec")),
        "pos_fit_x_pix": _as_float(_get("pos_fit_x_pix")),
        "pos_fit_y_pix": _as_float(_get("pos_fit_y_pix")),
        "pos_fit_fwhm_maj_arcsec": _as_float(_get("pos_fit_fwhm_maj_arcsec")),
        "pos_fit_fwhm_min_arcsec": _as_float(_get("pos_fit_fwhm_min_arcsec")),
        "pos_fit_pa_deg": _as_float(_get("pos_fit_pa_deg")),
        "pos_fit_amp": _as_float(_get("pos_fit_amp")),
        "pos_fit_bg": _as_float(_get("pos_fit_bg")),
        "pos_fit_ok": _as_bool(_get("pos_fit_ok", False)),
        "pos_fit_status": _as_str(_get("pos_fit_status", "")),
        "ds_ra_deg": _as_float(_get("ds_ra_deg")),
        "ds_dec_deg": _as_float(_get("ds_dec_deg")),
        "ds_pos_source": _as_str(_get("ds_pos_source", "")),
    }
    return out


def has_populated_position_fit(obj: Any) -> bool:
    """Return True if ``obj`` already carries a recorded position-fit status."""
    pf = extract_pos_fit_dict(obj)
    return bool(pf["pos_fit_status"])


def resolve_extraction_position(
    obj: Any,
    *,
    ra_det_deg: Optional[float] = None,
    dec_det_deg: Optional[float] = None,
    label: str = "",
    logger_obj: Optional[logging.Logger] = None,
) -> Tuple[float, float, str]:
    """Return ``(ds_ra_deg, ds_dec_deg, ds_pos_source)`` for dynamic spectrum extraction.

    Always returns the refined coordinates ``(ra_fit_deg, dec_fit_deg)`` with
    ``ds_pos_source="refined"`` when ``pos_fit_ok`` is True and the fitted sky
    coordinates are finite. Otherwise logs a clear warning citing ``pos_fit_status``
    and falls back to the detection coordinates with ``ds_pos_source="detection_fallback"``.
    """
    pf = extract_pos_fit_dict(obj)
    log = logger_obj or logger

    def _get(k: str) -> Any:
        if isinstance(obj, Mapping):
            return obj.get(k)
        if hasattr(obj, "colnames"):
            return obj[k] if k in obj.colnames else None
        return getattr(obj, k, None)

    det_ra = _as_float(ra_det_deg if ra_det_deg is not None else _get("ra_deg"))
    det_dec = _as_float(dec_det_deg if dec_det_deg is not None else _get("dec_deg"))
    if not (math.isfinite(det_ra) and math.isfinite(det_dec)):
        ra_rad = _as_float(_get("ra_rad"))
        dec_rad = _as_float(_get("dec_rad"))
        if math.isfinite(ra_rad) and math.isfinite(dec_rad):
            det_ra = math.degrees(ra_rad) % 360.0
            det_dec = math.degrees(dec_rad)

    if pf["pos_fit_ok"] and math.isfinite(pf["ra_fit_deg"]) and math.isfinite(pf["dec_fit_deg"]):
        return float(pf["ra_fit_deg"]) % 360.0, float(pf["dec_fit_deg"]), "refined"

    status = pf["pos_fit_status"] or "not_fitted"
    cand_lbl = label or _as_str(_get("srcname")) or _as_str(_get("cand_id")) or "<candidate>"
    log.warning(
        "Position refinement unavailable for %s (pos_fit_status=%s); falling back to detection position "
        "(RA=%.6f, Dec=%.6f).",
        cand_lbl,
        status,
        det_ra,
        det_dec,
    )
    return det_ra, det_dec, "detection_fallback"


def dynspec_position_matches(
    cached_ra_deg: Any,
    cached_dec_deg: Any,
    cached_source: Any,
    target_ra_deg: float,
    target_dec_deg: float,
    target_source: str,
    *,
    tol_arcsec: float = DEFAULT_DS_POS_MATCH_TOL_ARCSEC,
) -> bool:
    """Return True iff a cached dynamic spectrum matches the required extraction position.

    When ``target_source == "refined"``, the cached dynamic spectrum MUST explicitly
    record ``ds_pos_source == "refined"`` and match ``(target_ra_deg, target_dec_deg)``
    within ``tol_arcsec``; otherwise it is treated as stale and must be re-extracted.
    """
    c_ra = _as_float(cached_ra_deg)
    c_dec = _as_float(cached_dec_deg)
    c_src = _as_str(cached_source)

    if not (math.isfinite(target_ra_deg) and math.isfinite(target_dec_deg)):
        return False

    if target_source == "refined":
        if c_src != "refined":
            return False
        if not (math.isfinite(c_ra) and math.isfinite(c_dec)):
            return False
        return sky_sep_arcsec(c_ra, c_dec, target_ra_deg, target_dec_deg) <= float(tol_arcsec)

    # Detection fallback: accept if cached coordinates match within tolerance (or legacy cache matches detection)
    if math.isfinite(c_ra) and math.isfinite(c_dec):
        return sky_sep_arcsec(c_ra, c_dec, target_ra_deg, target_dec_deg) <= float(tol_arcsec)
    return True


def _ellipse_pixel_params_from_sky(
    wcs_obj: WCS,
    ra_fit_deg: float,
    dec_fit_deg: float,
    fwhm_maj_arcsec: float,
    fwhm_min_arcsec: float,
    pa_deg: float,
) -> Optional[Tuple[float, float, float, float, float]]:
    """Convert sky FWHM ellipse (maj, min [arcsec], PA East of North) into pixel coordinates."""
    if not (
        math.isfinite(ra_fit_deg)
        and math.isfinite(dec_fit_deg)
        and math.isfinite(fwhm_maj_arcsec)
        and math.isfinite(fwhm_min_arcsec)
        and math.isfinite(pa_deg)
        and fwhm_maj_arcsec > 0.0
        and fwhm_min_arcsec > 0.0
    ):
        return None
    try:
        w_cel = wcs_obj.celestial
        xf, yf = w_cel.all_world2pix(ra_fit_deg, dec_fit_deg, 0)
        xf, yf = float(xf), float(yf)
        if not (math.isfinite(xf) and math.isfinite(yf)):
            return None
        mat_en, _, _ = local_wcs_jacobian_arcsec(w_cel, xf, yf)
        inv_m = np.linalg.inv(mat_en)
    except Exception:
        return None

    pa_rad = math.radians(pa_deg)
    # Unit vectors along major and minor axes in (East, North)
    e_maj = np.array([math.sin(pa_rad), math.cos(pa_rad)], dtype=np.float64)
    e_min = np.array([math.cos(pa_rad), -math.sin(pa_rad)], dtype=np.float64)
    r_maj = 0.5 * fwhm_maj_arcsec
    r_min = 0.5 * fwhm_min_arcsec
    shape_en = (r_maj * r_maj) * np.outer(e_maj, e_maj) + (r_min * r_min) * np.outer(e_min, e_min)
    shape_pix = inv_m @ shape_en @ inv_m.T
    lam_maj, lam_min, theta_rad = _eigendecompose_2x2_sym(
        float(shape_pix[0, 0]),
        float(shape_pix[0, 1]),
        float(shape_pix[1, 1]),
    )
    if lam_maj <= 0.0 or lam_min <= 0.0:
        return None
    width_pix = 2.0 * math.sqrt(lam_maj)
    height_pix = 2.0 * math.sqrt(lam_min)
    angle_deg = math.degrees(theta_rad)
    return xf, yf, width_pix, height_pix, angle_deg


def overlay_position_markers(
    ax: Any,
    *,
    cutout_wcs: Optional[WCS] = None,
    det_x: Optional[float] = None,
    det_y: Optional[float] = None,
    ra_det_deg: Optional[float] = None,
    dec_det_deg: Optional[float] = None,
    pos_fit: Optional[Any] = None,
    draw_detection_reticle: bool = True,
    show_legend: bool = True,
) -> None:
    """Overlay Detection and Refined position markers plus fitted FWHM ellipse on an axis.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target image axis (pixel coordinate frame, ``origin="lower"``).
    cutout_wcs : astropy.wcs.WCS, optional
        WCS of the image displayed in ``ax``.
    det_x, det_y : float, optional
        Detection marker pixel coordinates in ``ax`` (fallback if WCS projection is unavailable).
    ra_det_deg, dec_det_deg : float, optional
        Detection celestial coordinates in degrees.
    pos_fit : PositionFitResult or mapping, optional
        Position-fit result or candidate metadata dict containing ``pos_fit_*`` fields.
    draw_detection_reticle : bool, default True
        Whether to draw the detection reticle marker (set False if already drawn by caller).
    show_legend : bool, default True
        Display a compact legend when a refined position is overlaid.
    """
    from matplotlib.patches import Ellipse
    from fastducc.candidate_tools.utils import reticle

    # Resolve detection marker pixel coordinates
    dx_p, dy_p = det_x, det_y
    if (
        cutout_wcs is not None
        and ra_det_deg is not None
        and dec_det_deg is not None
        and math.isfinite(float(ra_det_deg))
        and math.isfinite(float(dec_det_deg))
    ):
        try:
            wx, wy = cutout_wcs.celestial.all_world2pix(float(ra_det_deg), float(dec_det_deg), 0)
            if math.isfinite(float(wx)) and math.isfinite(float(wy)):
                dx_p, dy_p = float(wx), float(wy)
        except Exception:
            pass

    handles = []
    if draw_detection_reticle and dx_p is not None and dy_p is not None and math.isfinite(float(dx_p)) and math.isfinite(float(dy_p)):
        ax.plot([dx_p], [dy_p], marker=reticle(which="rt"), ms=39, mec="black", mew=3.0, mfc="none", zorder=6)
        (h_det,) = ax.plot(
            [dx_p],
            [dy_p],
            marker=reticle(which="rt"),
            ms=36,
            mec="white",
            mew=1.5,
            mfc="none",
            linestyle="none",
            zorder=7,
            label="Detection",
        )
        handles.append(h_det)

    if pos_fit is None:
        return

    pf = extract_pos_fit_dict(pos_fit)
    if not pf["pos_fit_ok"]:
        return

    rf_x: Optional[float] = None
    rf_y: Optional[float] = None
    if cutout_wcs is not None and math.isfinite(pf["ra_fit_deg"]) and math.isfinite(pf["dec_fit_deg"]):
        try:
            wx, wy = cutout_wcs.celestial.all_world2pix(pf["ra_fit_deg"], pf["dec_fit_deg"], 0)
            if math.isfinite(float(wx)) and math.isfinite(float(wy)):
                rf_x, rf_y = float(wx), float(wy)
        except Exception:
            pass
    if (rf_x is None or rf_y is None) and math.isfinite(pf["pos_fit_x_pix"]) and math.isfinite(pf["pos_fit_y_pix"]):
        rf_x, rf_y = float(pf["pos_fit_x_pix"]), float(pf["pos_fit_y_pix"])

    if rf_x is None or rf_y is None:
        return

    # Distinct refined marker: cyan '+' with dark outline
    ax.plot([rf_x], [rf_y], marker="+", ms=12, mec="black", mew=3.0, mfc="none", linestyle="none", zorder=8)
    (h_ref,) = ax.plot(
        [rf_x],
        [rf_y],
        marker="+",
        ms=11,
        mec="#00e5ff",
        mew=1.8,
        mfc="none",
        linestyle="none",
        zorder=9,
        label="Refined (2D Gauss)",
    )
    handles.append(h_ref)

    # Fitted Gaussian FWHM ellipse
    ell_params = None
    if cutout_wcs is not None:
        ell_params = _ellipse_pixel_params_from_sky(
            cutout_wcs,
            pf["ra_fit_deg"],
            pf["dec_fit_deg"],
            pf["pos_fit_fwhm_maj_arcsec"],
            pf["pos_fit_fwhm_min_arcsec"],
            pf["pos_fit_pa_deg"],
        )
    if ell_params is not None:
        ex, ey, w_pix, h_pix, ang_deg = ell_params
        ell_bg = Ellipse(
            (ex, ey),
            width=w_pix,
            height=h_pix,
            angle=ang_deg,
            edgecolor="black",
            facecolor="none",
            linestyle="--",
            linewidth=2.2,
            zorder=7,
        )
        ell_fg = Ellipse(
            (ex, ey),
            width=w_pix,
            height=h_pix,
            angle=ang_deg,
            edgecolor="#00e5ff",
            facecolor="none",
            linestyle="--",
            linewidth=1.3,
            zorder=8,
            label="FWHM",
        )
        ax.add_patch(ell_bg)
        ax.add_patch(ell_fg)
        handles.append(ell_fg)

    if show_legend and handles:
        ax.legend(
            handles=handles,
            loc="lower left",
            fontsize=7.2,
            frameon=True,
            facecolor="black",
            edgecolor="#888888",
            framealpha=0.65,
            labelcolor="white",
            handlelength=1.4,
            borderpad=0.3,
        )


def _format_hms_dms(ra_deg: float, dec_deg: float) -> str:
    """Format decimal degrees to compact sexagesimal ``HH:MM:SS.ss ±DD:MM:SS.s``."""
    if not (math.isfinite(ra_deg) and math.isfinite(dec_deg)):
        return "N/A"
    sc = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    ra_s = sc.ra.to_string(unit=u.hourangle, sep=":", precision=2, pad=True)
    dec_s = sc.dec.to_string(unit=u.deg, sep=":", precision=1, alwayssign=True, pad=True)
    return f"{ra_s} {dec_s}"


def format_position_summary_lines(
    meta: Any,
    *,
    ra_det_deg: Optional[float] = None,
    dec_det_deg: Optional[float] = None,
    ra_det_str: Optional[str] = None,
    dec_det_str: Optional[str] = None,
    compact: bool = False,
) -> List[str]:
    """Build standardised Detection and Refined position annotation lines for summary plots."""
    pf = extract_pos_fit_dict(meta)

    def _get(k: str) -> Any:
        if isinstance(meta, Mapping):
            return meta.get(k)
        if hasattr(meta, "colnames"):
            return meta[k] if k in meta.colnames else None
        return getattr(meta, k, None)

    if ra_det_str and dec_det_str:
        det_disp = f"{str(ra_det_str).strip()} {str(dec_det_str).strip()}"
    else:
        r_d = _as_float(ra_det_deg if ra_det_deg is not None else _get("ra_deg"))
        d_d = _as_float(dec_det_deg if dec_det_deg is not None else _get("dec_deg"))
        if math.isfinite(r_d) and math.isfinite(d_d):
            det_disp = _format_hms_dms(r_d, d_d)
        else:
            rh = _as_str(_get("ra_hms"))
            dd = _as_str(_get("dec_dms"))
            det_disp = f"{rh} {dd}".strip() or "N/A"

    lines: List[str] = [f"Det. Pos (J2000): {det_disp}"]
    if pf["pos_fit_ok"] and math.isfinite(pf["ra_fit_deg"]) and math.isfinite(pf["dec_fit_deg"]):
        ref_disp = _format_hms_dms(pf["ra_fit_deg"], pf["dec_fit_deg"])
        off_s = f"{pf['pos_fit_offset_arcsec']:.2f}\"" if math.isfinite(pf["pos_fit_offset_arcsec"]) else "N/A"
        err_s = (
            f"{pf['ra_fit_err_arcsec']:.2f}\"x{pf['dec_fit_err_arcsec']:.2f}\""
            if (math.isfinite(pf["ra_fit_err_arcsec"]) and math.isfinite(pf["dec_fit_err_arcsec"]))
            else "N/A"
        )
        if compact:
            lines.append(f"Ref. Pos (J2000): {ref_disp} (d={off_s}, err={err_s})")
        else:
            lines.append(f"Ref. Pos (J2000): {ref_disp}")
            fwhm_tok = ""
            if math.isfinite(pf["pos_fit_fwhm_maj_arcsec"]) and math.isfinite(pf["pos_fit_fwhm_min_arcsec"]):
                fwhm_tok = f" | FWHM {pf['pos_fit_fwhm_maj_arcsec']:.1f}\"x{pf['pos_fit_fwhm_min_arcsec']:.1f}\""
            lines.append(f"Pos. Fit: d={off_s}, 1sig={err_s}{fwhm_tok}")
    elif pf["pos_fit_status"]:
        lines.append(f"Ref. Pos: FAILED ({pf['pos_fit_status']})")
    else:
        lines.append("Ref. Pos: N/A (not fitted)")

    if pf["ds_pos_source"]:
        lines.append(f"DS Pos Source: {pf['ds_pos_source']}")
    return lines


__all__ = [
    "FWHM_FACTOR",
    "DEFAULT_FIT_RADIUS_PIX",
    "DEFAULT_MIN_VALID_PIXELS",
    "DEFAULT_MAX_OFFSET_PIX",
    "DEFAULT_MIN_SIGMA_PIX",
    "DEFAULT_MAX_SIGMA_PIX",
    "DEFAULT_MAX_AXIS_RATIO",
    "DEFAULT_MAX_RHO",
    "DEFAULT_MIN_AMP_SNR",
    "DEFAULT_MAX_POS_ERR_PIX",
    "DEFAULT_DS_POS_MATCH_TOL_ARCSEC",
    "POS_FIT_META_FIELDS",
    "DS_POS_META_FIELDS",
    "ALL_POS_REFINE_FIELDS",
    "PositionFitResult",
    "sky_sep_arcsec",
    "local_wcs_jacobian_arcsec",
    "fit_position_2d_gaussian",
    "extract_pos_fit_dict",
    "has_populated_position_fit",
    "resolve_extraction_position",
    "dynspec_position_matches",
    "overlay_position_markers",
    "format_position_summary_lines",
]
