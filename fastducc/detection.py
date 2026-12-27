from typing import Iterable, Tuple, List, Dict, Any, Optional
import numpy as np

from fastducc import kernels

def boxcar_search_time(
    times: np.ndarray,
    cube: np.ndarray,  # (T, Ny, Nx)
    widths: Iterable[float],
    *,
    widths_in_seconds: bool = False,
    threshold_sigma: float = 5.0,
    return_snr_cubes: bool = False,
    keep_top_k: Optional[int] = None,
    valid_mask: Optional[np.ndarray] = None,
    subtract_mean_per_pixel: bool = False,
    std_mode: str = "spatial_per_window",  # "spatial_per_window" | "temporal_per_pixel"
    spatial_estimator: str = "mad",  # "mad" | "clipped_rms"
    clip_sigma: float = 3.0,
    use_local_threshold: bool = True,
    local_window_size: int = 64,
    dm: float = 0.0,
    detect_negative: bool = False,
) -> Tuple[List[Dict[str, Any]], Optional[Dict[int, np.ndarray]]]:
    """
    Numba-accelerated SNR computations.
    """
    if cube.ndim != 3:
        raise ValueError("cube must be (T, Ny, Nx)")
    T, Ny, Nx = cube.shape
    if times.shape[0] != T:
        raise ValueError("times length must match cube time axis")

    # Mask
    if valid_mask is None:
        valid_mask = np.ones((Ny, Nx), dtype=bool)
    elif valid_mask.shape != (Ny, Nx):
        raise ValueError("valid_mask must be shape (Ny, Nx)")

    # High-pass in time per pixel over valid samples only (optional)
    data = cube.astype(np.float64, copy=False)
    invalid_pix = (cube == 0.0) | (~np.isfinite(cube))
    if subtract_mean_per_pixel:
        valid_pix = ~invalid_pix
        valid_cnt = np.maximum(np.sum(valid_pix, axis=0, keepdims=True), 1)
        mean_map = np.sum(np.where(valid_pix, data, 0.0), axis=0, keepdims=True) / valid_cnt
        data = np.where(invalid_pix, 0.0, data - mean_map)
    else:
        data = np.where(invalid_pix, 0.0, data)

    # Convert widths
    dt = float(np.median(np.diff(times))) if len(times) > 1 else 1.0
    widths_samples: List[int] = []
    if widths_in_seconds:
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Invalid dt; cannot convert seconds to samples.")
        for w_sec in widths:
            widths_samples.append(max(1, int(round(w_sec / dt))))
    else:
        for w in widths:
            widths_samples.append(max(1, int(w)))

    detections: List[Dict[str, Any]] = []
    snr_cubes: Optional[Dict[int, np.ndarray]] = {} if return_snr_cubes else None

    # cumulative sums for fast windowed sums
    csum = np.zeros((T + 1, Ny, Nx), dtype=np.float64)
    csum[1:] = np.cumsum(data, axis=0)
    # Only needed for temporal std mode
    csum2 = np.zeros((T + 1, Ny, Nx), dtype=np.float64)
    csum2[1:] = np.cumsum(data * data, axis=0)

    mask3 = valid_mask[None, :, :]  # broadcast helper

    # Precompute all-zero frames and per-pixel validity cumulative sums for O(1) window gating
    is_zero_frame = np.all(cube == 0.0, axis=(1, 2))
    zero_frame_csum = np.zeros(T + 1, dtype=np.int32)
    zero_frame_csum[1:] = np.cumsum(is_zero_frame, dtype=np.int32)
    invalid_pix_csum = np.zeros((T + 1, Ny, Nx), dtype=np.int32)
    invalid_pix_csum[1:] = np.cumsum(invalid_pix, axis=0, dtype=np.int32)

    for w in widths_samples:
        if w > T:
            continue

        if std_mode == "spatial_per_window":
            S = kernels._moving_sum_from_csum(csum, w)  # (T_eff, Ny, Nx)
            T_eff = S.shape[0]

            snr = np.empty_like(S)
            if use_local_threshold:
                for t0 in range(T_eff):
                    t1 = t0 + w
                    if (zero_frame_csum[t1] - zero_frame_csum[t0]) > 0:
                        snr[t0, :, :] = 0.0
                        continue
                    mu_loc, sigma_loc = kernels._local_mean_std_2d(
                        S[t0], valid_mask=valid_mask, window_size=local_window_size
                    )
                    snr[t0, :, :] = (S[t0, :, :] - mu_loc) / sigma_loc
                    invalid_in_win = (invalid_pix_csum[t1] - invalid_pix_csum[t0]) > 0
                    snr[t0, invalid_in_win] = 0.0
            else:
                # Compute a spatial sigma per time window
                if spatial_estimator == "mad":
                    sigma_w = kernels._mad_std_2d_per_time(S, valid_mask)  # (T_eff,)
                elif spatial_estimator == "clipped_rms":
                    sigma_w = kernels._clipped_rms_2d_per_time(S, valid_mask, clip_sigma)
                else:
                    raise ValueError(f"Unknown spatial_estimator='{spatial_estimator}'")

                # SNR: S / sigma_w[t]
                for t0 in range(T_eff):
                    t1 = t0 + w
                    if (zero_frame_csum[t1] - zero_frame_csum[t0]) > 0:
                        snr[t0, :, :] = 0.0
                        continue
                    s = sigma_w[t0]
                    if s <= 0 or not np.isfinite(s):
                        s = 1.0
                    snr[t0, :, :] = S[t0, :, :] / s
                    invalid_in_win = (invalid_pix_csum[t1] - invalid_pix_csum[t0]) > 0
                    snr[t0, invalid_in_win] = 0.0

        elif std_mode == "temporal_per_pixel":
            snr = kernels._temporal_std_snr(data, csum, csum2, w)  # (T_eff, Ny, Nx)
            T_eff = snr.shape[0]
            for t0 in range(T_eff):
                t1 = t0 + w
                if (zero_frame_csum[t1] - zero_frame_csum[t0]) > 0:
                    snr[t0, :, :] = 0.0
                else:
                    invalid_in_win = (invalid_pix_csum[t1] - invalid_pix_csum[t0]) > 0
                    snr[t0, invalid_in_win] = 0.0
        else:
            raise ValueError(f"Unknown std_mode='{std_mode}'")

        # apply valid mask (additional gating)
        snr = np.where(mask3, snr, 0.0)

        # optionally export SNR cube
        if return_snr_cubes:
            snr_cubes[w] = snr.astype(np.float32, copy=False)

        # threshold (two-sided |SNR| for signed polarisations such as Stokes V)
        score = np.abs(snr) if detect_negative else snr
        hits = np.where(score >= threshold_sigma)
        t0_idx, ys, xs = hits
        if t0_idx.size == 0:
            continue

        # time centres for window [t0, t0+w)
        centers = times[t0_idx + (w // 2)]

        # Top-K per width
        if keep_top_k is not None and t0_idx.size > keep_top_k:
            order = np.argsort(score[t0_idx, ys, xs])[::-1]
            sel = order[:keep_top_k]
            t0_idx, ys, xs, centers = t0_idx[sel], ys[sel], xs[sel], centers[sel]

        # pack detections
        for i in range(t0_idx.size):
            t0 = int(t0_idx[i])
            t1 = t0 + w  # exclusive, safe: t1 <= T
            time_start = float(times[t0]) - 0.5 * dt
            time_end = float(times[t1 - 1]) + 0.5 * dt
            duration = time_end - time_start

            center_idx  = t0 + (w // 2)
            time_center = 0.5 * (time_start + time_end)
            raw_snr = float(snr[t0, ys[i], xs[i]])

            det = {
                "time_start": time_start,
                "time_end": time_end,
                "time_center": float(time_center),
                "duration": float(duration),
                "t0_idx": t0,
                "t1_idx_excl": t1,
                "center_idx": int(center_idx),
                "y": int(ys[i]),
                "x": int(xs[i]),
                "width_samples": int(w),
                "dm": float(dm),
                "snr": float(abs(raw_snr)) if detect_negative else raw_snr,
                # value_sum is useful only for spatial_per_window
                "value_sum": raw_snr if std_mode != "spatial_per_window" else float(
                    kernels._moving_sum_from_csum(csum, w)[t0, ys[i], xs[i]]
                ),
            }
            if detect_negative:
                det["signed_snr"] = raw_snr
                det["pol_sign"] = 1 if raw_snr >= 0.0 else -1

            from fastducc.filters import is_zero_flux_candidate
            if is_zero_flux_candidate(det, cube):
                continue

            detections.append(det)

    return detections, snr_cubes


def variance_search_welford(
    std_map: np.ndarray,                      # (Ny, Nx) final (or partial) Welford std map
    *,
    threshold_sigma: float = 5.0,
    return_snr_image: bool = False,           # renamed for clarity
    keep_top_k: Optional[int] = None,
    valid_mask: Optional[np.ndarray] = None,  # (Ny, Nx) True=valid
    spatial_estimator: str = "clipped_rms",   # "mad" | "clipped_rms"
    clip_sigma: float = 3.0,
    subtract_mean_of_std_map: bool = True,    # if True, SNR = (std - mean(std)) / sigma
    use_local_threshold: bool = True,
    local_window_size: int = 64,
    dm: float = 0.0,
) -> Tuple[List[Dict[str, Any]], Optional[np.ndarray]]:
    """
    Detect variability from a precomputed per-pixel standard deviation map (Welford result).
    """
    # --- validate inputs ---
    if std_map.ndim != 2:
        raise ValueError("std_map must be (Ny, Nx)")
    Ny, Nx = std_map.shape

    if valid_mask is None:
        valid_mask = np.ones((Ny, Nx), dtype=bool)
    elif valid_mask.shape != (Ny, Nx):
        raise ValueError("valid_mask must be shape (Ny, Nx)")

    # --- robust spatial sigma for std_map ---
    std_map64 = std_map.astype(np.float64, copy=False)
    if use_local_threshold:
        mu_local, sigma_local = kernels._local_mean_std_2d(
            std_map64, valid_mask=valid_mask, window_size=local_window_size
        )
        if subtract_mean_of_std_map:
            snr = (std_map64 - mu_local) / sigma_local
        else:
            snr = std_map64 / sigma_local
    else:
        if spatial_estimator == "mad":
            spatial_sigma = kernels._mad_sigma_2d(std_map64, valid_mask.astype(np.bool_, copy=False))
        elif spatial_estimator == "clipped_rms":
            spatial_sigma = kernels._clipped_rms_sigma_2d(std_map64, valid_mask.astype(np.bool_, copy=False),
                                                   clip_sigma=clip_sigma)
        else:
            raise ValueError(f"Unknown spatial_estimator='{spatial_estimator}'")

        if (not np.isfinite(spatial_sigma)) or (spatial_sigma <= 0.0):
            spatial_sigma = 1.0

        if subtract_mean_of_std_map:
            mu = np.nanmean(std_map64)
            snr = (std_map64 - mu) / spatial_sigma
        else:
            snr = std_map64 / spatial_sigma

    # --- gate invalid pixels ---
    snr = np.where(valid_mask, snr, 0.0)

    # --- threshold ---
    ys, xs = np.where(snr >= threshold_sigma)
    if ys.size == 0:
        detections: List[Dict[str, Any]] = []
        snr_out = snr.astype(np.float32, copy=False) if return_snr_image else None
        return detections, snr_out

    # --- optional Top-K by descending SNR ---
    snr_vals = snr[ys, xs]
    order = np.argsort(snr_vals)[::-1]
    if (keep_top_k is not None) and (ys.size > keep_top_k):
        order = order[:keep_top_k]
    ys = ys[order]
    xs = xs[order]
    snr_vals = snr_vals[order]

    # --- pack detections with boxcar-style keys for downstream API compatibility ---
    detections: List[Dict[str, Any]] = []
    for y, x, s in zip(ys, xs, snr_vals):
        det = {
            "y": int(y),
            "x": int(x),
            "dm": float(dm),
            "snr": float(s),
            "std": float(std_map64[y, x]),
            # placeholders to satisfy downstream code
            "time_start": 0,
            "time_end": 99999,
            "time_center": 9999,
            "duration": 999,
            "center_idx": 9999,
            "width_samples": 999,
        }
        detections.append(det)

    snr_out = snr.astype(np.float32, copy=False) if return_snr_image else None
    return detections, snr_out



def _ensure_cube_order(cube: np.ndarray) -> Tuple[np.ndarray, bool]:
    """
    Ensure (Ny,Nx,Nf) order. If input is (Nf,Ny,Nx), transpose to (Ny,Nx,Nf).
    Returns (cube_ynxnf, transposed_flag).
    """
    if cube.ndim != 3:
        raise ValueError("periodicity cube must be 3-D")
    if cube.shape[0] < 8 and cube.shape[1] >= 8 and cube.shape[2] >= 8:
        return np.transpose(cube, (1, 2, 0)), True
    return cube, False

def _harmonic_sum_cube(
    pow_cube_ynxnf: np.ndarray,
    nharm: int,
    f_hz: Optional[np.ndarray] = None,
) -> List[np.ndarray]:
    """
    Stretch-and-add harmonic summing:
      S_h(y,x,k) = sum_{m=1..h} P(y,x, idx(m * f_k))
    When ``f_hz`` starts above 0 Hz, harmonic bins are mapped onto nearest
    frequency bins rather than assuming DC-anchored index multiplication.
    Returns list [S_1, ..., S_nharm], each shaped (Ny,Nx,Nk_h).
    """
    Ny, Nx, Nf = pow_cube_ynxnf.shape
    out = []
    P = pow_cube_ynxnf.astype(np.float64, copy=False)   # keep numeric stability
    dc_anchored = f_hz is None or Nf == 0 or abs(float(f_hz[0])) < 1e-12

    if dc_anchored:
        for h in range(1, nharm + 1):
            Nk = Nf // h
            if Nk <= 1:
                out.append(np.zeros((Ny, Nx, 0), dtype=np.float64))
                continue
            accum = np.zeros((Ny, Nx, Nk), dtype=np.float64)
            idx_base = np.arange(Nk, dtype=np.int64)
            for m in range(1, h + 1):
                accum += P[:, :, m * idx_base]
            out.append(accum)
        return out

    freqs = np.asarray(f_hz, dtype=np.float64)
    df = float(np.median(np.diff(freqs))) if Nf > 1 else 0.0
    tol = 0.51 * df if df > 0.0 else 0.0
    f_max = float(freqs[-1])
    for h in range(1, nharm + 1):
        if h == 1:
            out.append(P.copy())
            continue
        Nk = int(np.sum(h * freqs <= f_max + tol))
        if Nk <= 1:
            out.append(np.zeros((Ny, Nx, 0), dtype=np.float64))
            continue
        accum = np.zeros((Ny, Nx, Nk), dtype=np.float64)
        base_f = freqs[:Nk]
        for m in range(1, h + 1):
            target = m * base_f
            hi = np.clip(np.searchsorted(freqs, target, side="left"), 0, Nf - 1)
            lo = np.clip(hi - 1, 0, Nf - 1)
            choose_lo = np.abs(freqs[lo] - target) <= np.abs(freqs[hi] - target)
            idx_m = np.where(choose_lo, lo, hi)
            valid = np.abs(freqs[idx_m] - target) <= tol
            if np.all(valid):
                accum += P[:, :, idx_m]
            elif np.any(valid):
                accum[:, :, valid] += P[:, :, idx_m[valid]]
        out.append(accum)
    return out


def detect_periodicity_spatial_snr(
    cube_pow: np.ndarray,         # (Ny,Nx,Nf) or (Nf,Ny,Nx)
    f_hz: np.ndarray,             # (Nf,)
    *,
    threshold_sigma: float = 7.0,
    nharm: int = 2,
    spatial_estimator: str = "clipped_rms",   # "mad" | "clipped_rms"
    clip_sigma: float = 3.0,
    valid_mask: Optional[np.ndarray] = None,  # (Ny,Nx) True=valid
    keep_top_k: Optional[int] = None,
    use_local_threshold: bool = True,
    local_window_size: int = 64,
    nms_radius: int = 10,
    sidelobe_nms_radius: Optional[int] = None,
    sidelobe_freq_tol_bins: int = 2,
) -> Tuple[List[Dict[str, Any]], Dict[str, np.ndarray]]:
    """
    Spatial S/N peak finding on (l,m,f) spin-frequency cubes with harmonic summing.

    Output rows include:
      y,x,snr,f_hz,period_s,nharm_used,algo='periodicity'
    """
    if nharm < 1:
        nharm = 1

    # 1) Ensure order (Ny,Nx,Nf)
    cube_yx, _ = _ensure_cube_order(cube_pow)
    Ny, Nx, Nf = cube_yx.shape
    if f_hz.shape[0] != Nf:
        raise ValueError("f_hz length must match cube frequency axis")

    # 2) Valid mask
    if valid_mask is None:
        valid_mask = np.ones((Ny, Nx), dtype=bool)
    elif valid_mask.shape != (Ny, Nx):
        raise ValueError("valid_mask must be shape (Ny, Nx)")

    # 3) Harmonic-summed stacks
    Hcubes = _harmonic_sum_cube(cube_yx, nharm, f_hz=f_hz)

    rows: List[Dict[str, Any]] = []

    # 4) For each harmonic and fundamental bin, compute spatial σ via existing kernels
    for h, H in enumerate(Hcubes, start=1):
        if H.size == 0:
            continue
        Nk = H.shape[2]
        for k in range(Nk):
            img = H[:, :, k].astype(np.float64, copy=False)
            mask = valid_mask.astype(np.bool_, copy=False)

            if use_local_threshold:
                mu_loc, sigma_loc = kernels._local_mean_std_2d(
                    img, valid_mask=mask, window_size=local_window_size
                )
                snr_map = (img - mu_loc) / sigma_loc
            else:
                if spatial_estimator == "mad":
                    sigma = kernels._mad_sigma_2d(img, mask)
                elif spatial_estimator == "clipped_rms":
                    sigma = kernels._clipped_rms_sigma_2d(img, mask, clip_sigma=float(clip_sigma))
                else:
                    raise ValueError(f"Unknown spatial_estimator='{spatial_estimator}'")

                if not np.isfinite(sigma) or sigma <= 0.0:
                    sigma = 1.0

                med = float(np.nanmedian(img[mask])) if np.any(mask) else 0.0
                if not np.isfinite(med):
                    med = 0.0
                snr_map = (img - med) / sigma
            ys, xs = np.where((snr_map >= threshold_sigma) & mask)
            if ys.size == 0:
                continue

            f0 = float(f_hz[k])
            if not (np.isfinite(f0) and f0 > 0.0):
                continue
            P0 = 1.0 / f0

            snr_vals = snr_map[ys, xs]
            for y, x, s in zip(ys, xs, snr_vals):
                rows.append({
                    "y": int(y),
                    "x": int(x),
                    "snr": float(s),
                    "f_hz": f0,
                    "period_s": float(P0),
                    "nharm_used": int(h),
                    "k_idx": int(k),
                    "algo": "periodicity",
                })

    # 5) Spatial + frequency-matched PSF sidelobe NMS and Top-K cap
    from fastducc.filters import nms_periodicity_candidates

    df_hz = float(np.median(np.diff(f_hz))) if Nf > 1 else None
    kmin_est = int(round(float(f_hz[0]) / df_hz)) if (df_hz is not None and df_hz > 0.0 and Nf > 0) else 0
    rows = nms_periodicity_candidates(
        rows,
        nms_radius=int(nms_radius),
        sidelobe_nms_radius=sidelobe_nms_radius,
        sidelobe_freq_tol_bins=int(sidelobe_freq_tol_bins),
        df_hz=df_hz,
        kmin=max(0, kmin_est),
        max_harm=max(nharm, 8),
        keep_top_k=keep_top_k,
    )

    return rows, {}



