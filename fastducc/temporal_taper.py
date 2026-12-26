# -*- coding: utf-8 -*-
"""
Temporal tapering and windowing for scan gaps and ragged UV-cell tracks.

Provides CPU (NumPy/Numba) and CUDA (CuPy) implementations for:
  - Detecting contiguous scan segments from observation timestamps.
  - Applying smooth temporal windows (Tukey, Hann, Blackman-Harris, Kaiser)
    either globally per scan (``mode='scan'``) or per contiguous UV-cell
    sub-track (``mode='cell'``).
  - RMS (L2) weight normalisation so the white-noise power floor and
    chi^2 / FAR detection statistics remain unbiased.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    import cupy as cp

    HAS_CUPY = True
except ImportError:
    cp = None  # type: ignore[assignment]
    HAS_CUPY = False

try:
    import numba as nb

    HAS_NUMBA = True
except ImportError:
    nb = None  # type: ignore[assignment]
    HAS_NUMBA = False

VALID_TAPER_WINDOWS = ("none", "tukey", "hann", "blackman_harris", "kaiser")
VALID_TAPER_MODES = ("scan", "cell")

_WINDOW_CODES = {
    "none": 0,
    "tukey": 1,
    "hann": 2,
    "blackman_harris": 3,
    "kaiser": 4,
}

def normalise_taper_window(window: Optional[str]) -> str:
    """Validate and canonicalise a temporal taper window name."""
    if window is None:
        return "none"
    w = str(window).strip().lower().replace("-", "_")
    if w in ("", "none", "boxcar", "rect", "rectangular"):
        return "none"
    if w in ("hanning", "hann"):
        return "hann"
    if w in ("blackman_harris", "blackmanharris", "bh"):
        return "blackman_harris"
    if w in VALID_TAPER_WINDOWS:
        return w
    raise ValueError(
        f"Unsupported taper window {window!r}; expected one of {VALID_TAPER_WINDOWS}."
    )


def normalise_taper_mode(mode: Optional[str]) -> str:
    """Validate and canonicalise a temporal taper mode ('scan' or 'cell')."""
    if mode is None:
        return "scan"
    m = str(mode).strip().lower()
    if m in VALID_TAPER_MODES:
        return m
    raise ValueError(
        f"Unsupported taper mode {mode!r}; expected one of {VALID_TAPER_MODES}."
    )


def resolve_gap_thresh_s(gap_thresh_s: Optional[float], dt: Optional[float] = None) -> float:
    """Resolve gap threshold in seconds (defaulting to max(5.0, 10*dt) when <= 0 or None)."""
    if gap_thresh_s is not None and float(gap_thresh_s) > 0.0:
        return float(gap_thresh_s)
    if dt is not None and float(dt) > 0.0:
        return max(5.0, 10.0 * float(dt))
    return 5.0


def evaluate_window_1d(
    u: np.ndarray,
    window: str,
    *,
    alpha: float = 0.2,
    beta: float = 6.0,
) -> np.ndarray:
    """
    Evaluate a symmetric temporal taper window on normalised coordinates ``u`` in [0, 1].
    """
    win = normalise_taper_window(window)
    u_arr = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)

    if win == "none":
        return np.ones_like(u_arr, dtype=np.float64)

    if win == "tukey":
        a = float(alpha)
        if a <= 0.0:
            return np.ones_like(u_arr, dtype=np.float64)
        if a >= 1.0:
            return 0.5 * (1.0 - np.cos(2.0 * math.pi * u_arr))
        w = np.ones_like(u_arr, dtype=np.float64)
        half_a = 0.5 * a
        left = u_arr < half_a
        right = u_arr > (1.0 - half_a)
        w[left] = 0.5 * (1.0 - np.cos(2.0 * math.pi * u_arr[left] / a))
        w[right] = 0.5 * (1.0 - np.cos(2.0 * math.pi * (1.0 - u_arr[right]) / a))
        return w

    if win == "hann":
        return 0.5 * (1.0 - np.cos(2.0 * math.pi * u_arr))

    if win == "blackman_harris":
        p = 2.0 * math.pi * u_arr
        return (
            0.35875
            - 0.48829 * np.cos(p)
            + 0.14128 * np.cos(2.0 * p)
            - 0.01168 * np.cos(3.0 * p)
        )

    if win == "kaiser":
        b = max(0.0, float(beta))
        z = 2.0 * u_arr - 1.0
        arg = np.maximum(0.0, 1.0 - z * z)
        return np.i0(b * np.sqrt(arg)) / float(np.i0(b))

    raise ValueError(f"Unsupported taper window {window!r}.")


def _segments_from_sorted_unique_times(
    t_unique: np.ndarray,
    gap_thresh_s: float,
    min_samples: int,
) -> np.ndarray:
    """Extract contiguous ``(t_start, t_end)`` segments from sorted unique timestamps."""
    if t_unique.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if t_unique.size == 1:
        return np.array([[float(t_unique[0]), float(t_unique[0])]], dtype=np.float64)

    breaks = np.flatnonzero(np.diff(t_unique) > float(gap_thresh_s))
    starts = np.concatenate([[0], breaks + 1])
    ends = np.concatenate([breaks, [t_unique.size - 1]])
    lengths = ends - starts + 1

    keep = lengths >= max(1, int(min_samples))
    if not np.any(keep):
        # Never discard all data on tiny synthetic inputs
        keep = lengths >= 1

    segs = np.column_stack([t_unique[starts[keep]], t_unique[ends[keep]]]).astype(np.float64)
    return segs


def detect_scan_segments_cpu(
    vis_times: np.ndarray,
    *,
    gap_thresh_s: float = 5.0,
    dt: Optional[float] = None,
    min_samples: int = 16,
) -> np.ndarray:
    """
    Detect contiguous global scan segments ``(n_scans, 2)`` of ``[t_start, t_end]``
    from a 1D timestamp array on CPU.
    """
    t = np.asarray(vis_times, dtype=np.float64).ravel()
    if t.size == 0:
        return np.empty((0, 2), dtype=np.float64)

    eff_gap = resolve_gap_thresh_s(gap_thresh_s, dt)

    # For modest arrays, exact unique sort is fast and exact
    if t.size <= 500_000:
        t_u = np.unique(t)
        return _segments_from_sorted_unique_times(t_u, eff_gap, min_samples)

    # For large CSR arrays, use an O(N) occupancy histogram
    t_min = float(np.min(t))
    t_max = float(np.max(t))
    span = t_max - t_min
    if span <= 0.0:
        return np.array([[t_min, t_max]], dtype=np.float64)

    bin_dt = min(float(dt) if (dt is not None and dt > 0.0) else 0.1, eff_gap / 8.0)
    bin_dt = max(bin_dt, span / 2_000_000.0)
    n_bins = int(math.floor(span / bin_dt)) + 1
    occ = np.zeros(n_bins, dtype=np.bool_)
    # Process in chunks to keep temporary memory bounded
    chunk = 4_000_000
    inv_bin_dt = 1.0 / bin_dt
    for i0 in range(0, t.size, chunk):
        idx = np.floor((t[i0 : i0 + chunk] - t_min) * inv_bin_dt).astype(np.int64)
        np.clip(idx, 0, n_bins - 1, out=idx)
        occ[idx] = True

    occ_bins = np.flatnonzero(occ)
    t_centers = t_min + occ_bins.astype(np.float64) * bin_dt
    segs = _segments_from_sorted_unique_times(t_centers, eff_gap, min_samples)
    if segs.shape[0] > 0:
        segs[:, 1] = np.minimum(t_max, segs[:, 1] + bin_dt)
    return segs


def compute_scan_taper_weights(
    times: np.ndarray,
    *,
    window: str = "tukey",
    alpha: float = 0.2,
    beta: float = 6.0,
    gap_thresh_s: float = 5.0,
    dt: Optional[float] = None,
    min_samples: int = 16,
    normalise: bool = True,
    scan_segments: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Compute 1D per-scan temporal taper weights for a CPU timestamp array.

    Returns ``(weights_float32, stats_dict)``.
    """
    win = normalise_taper_window(window)
    t = np.asarray(times, dtype=np.float64).ravel()
    n = int(t.size)
    if win == "none" or n == 0:
        return np.ones(n, dtype=np.float32), {
            "window": "none",
            "mode": "scan",
            "n_segments": 0,
            "rms_weight": 1.0,
            "mean_weight": 1.0,
            "enbw": 1.0,
            "zeroed_samples": 0,
        }

    segs = (
        np.asarray(scan_segments, dtype=np.float64).reshape(-1, 2)
        if scan_segments is not None
        else detect_scan_segments_cpu(t, gap_thresh_s=gap_thresh_s, dt=dt, min_samples=min_samples)
    )
    if segs.shape[0] == 0:
        return np.ones(n, dtype=np.float32), {
            "window": win,
            "mode": "scan",
            "n_segments": 0,
            "rms_weight": 1.0,
            "mean_weight": 1.0,
            "enbw": 1.0,
            "zeroed_samples": 0,
        }

    tol = 0.5 * (float(dt) if (dt is not None and dt > 0.0) else 0.1)
    seg_starts = segs[:, 0]
    seg_ends = segs[:, 1]

    # Vectorised assignment of each timestamp to its enclosing scan segment
    idx = np.searchsorted(seg_starts - tol, t, side="right") - 1
    valid = (idx >= 0) & (idx < segs.shape[0])
    idx_safe = np.clip(idx, 0, segs.shape[0] - 1)
    valid &= t <= (seg_ends[idx_safe] + tol)

    w = np.zeros(n, dtype=np.float64)
    if np.any(valid):
        s0 = seg_starts[idx_safe[valid]]
        s1 = seg_ends[idx_safe[valid]]
        dur = s1 - s0
        u = np.where(dur > 0.0, (t[valid] - s0) / np.where(dur > 0.0, dur, 1.0), 0.5)
        w[valid] = evaluate_window_1d(u, win, alpha=alpha, beta=beta)

    mean_w = float(np.mean(w))
    rms_w = float(math.sqrt(float(np.mean(w * w))))
    zeroed = int(np.count_nonzero(w == 0.0))
    enbw = (rms_w * rms_w) / (mean_w * mean_w) if mean_w > 0.0 else float("inf")

    if normalise and rms_w > 0.0:
        w = w / rms_w

    return w.astype(np.float32), {
        "window": win,
        "mode": "scan",
        "n_segments": int(segs.shape[0]),
        "rms_weight": rms_w,
        "mean_weight": mean_w,
        "enbw": float(enbw),
        "zeroed_samples": zeroed,
    }


def apply_temporal_taper_cpu(
    vis_data: np.ndarray,
    vis_times: np.ndarray,
    local_offsets: Optional[np.ndarray] = None,
    *,
    window: str = "none",
    mode: str = "scan",
    alpha: float = 0.2,
    beta: float = 6.0,
    gap_thresh_s: float = 5.0,
    dt: Optional[float] = None,
    min_samples: int = 16,
    normalise: bool = True,
    scan_segments: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Apply temporal tapering in-place to ``vis_data`` on CPU.

    Parameters
    ----------
    vis_data : np.ndarray (NNZ,) complex64/complex128
        Ragged visibility array modified in-place.
    vis_times : np.ndarray (NNZ,) float64
        Timestamps corresponding to ``vis_data``.
    local_offsets : np.ndarray (M + 1,) uint64, optional
        CSR cell offsets (required when ``mode='cell'``).
    window : {'none', 'tukey', 'hann', 'blackman_harris', 'kaiser'}
        Temporal taper window shape.
    mode : {'scan', 'cell'}
        ``'scan'`` applies a global per-scan window; ``'cell'`` tapers each
        contiguous sub-track within each individual UV cell.
    """
    win = normalise_taper_window(window)
    tmode = normalise_taper_mode(mode)
    nnz = int(vis_data.size)
    if win == "none" or nnz == 0:
        return {
            "window": "none",
            "mode": tmode,
            "n_segments": 0,
            "rms_weight": 1.0,
            "mean_weight": 1.0,
            "enbw": 1.0,
            "zeroed_samples": 0,
        }

    if tmode == "scan":
        w, stats = compute_scan_taper_weights(
            vis_times,
            window=win,
            alpha=alpha,
            beta=beta,
            gap_thresh_s=gap_thresh_s,
            dt=dt,
            min_samples=min_samples,
            normalise=normalise,
            scan_segments=scan_segments,
        )
        vis_data *= w
        return stats

    # Per-UV-cell contiguous-track tapering
    if local_offsets is None:
        raise ValueError("local_offsets is required when taper mode is 'cell'.")

    offsets = np.asarray(local_offsets, dtype=np.uint64)
    times = np.asarray(vis_times, dtype=np.float64)
    eff_gap = resolve_gap_thresh_s(gap_thresh_s, dt)
    min_s = max(1, int(min_samples))

    w_all = np.zeros(nnz, dtype=np.float64)
    m_total = int(offsets.size) - 1
    n_tracks = 0

    for m in range(m_total):
        s = int(offsets[m])
        e = int(offsets[m + 1])
        if e <= s:
            continue
        t_m = times[s:e]
        if t_m.size == 1:
            n_tracks += 1
            if min_s <= 1:
                w_all[s] = 1.0
            continue
        br = np.flatnonzero(np.diff(t_m) > eff_gap)
        seg_starts = np.concatenate([[0], br + 1])
        seg_ends = np.concatenate([br + 1, [t_m.size]])
        n_tracks += int(seg_starts.size)
        for a, b in zip(seg_starts, seg_ends):
            seg_len = int(b - a)
            if seg_len < min_s:
                continue
            t_seg = t_m[a:b]
            dur = float(t_seg[-1] - t_seg[0])
            u = (t_seg - t_seg[0]) / dur if dur > 0.0 else np.full(seg_len, 0.5, dtype=np.float64)
            w_all[s + a : s + b] = evaluate_window_1d(u, win, alpha=alpha, beta=beta)

    mean_w = float(np.mean(w_all))
    rms_w = float(math.sqrt(float(np.mean(w_all * w_all))))
    zeroed = int(np.count_nonzero(w_all == 0.0))
    enbw = (rms_w * rms_w) / (mean_w * mean_w) if mean_w > 0.0 else float("inf")

    if normalise and rms_w > 0.0:
        w_all /= rms_w

    vis_data *= w_all.astype(np.float32)
    return {
        "window": win,
        "mode": "cell",
        "n_segments": int(n_tracks),
        "rms_weight": rms_w,
        "mean_weight": mean_w,
        "enbw": float(enbw),
        "zeroed_samples": zeroed,
    }


from fastducc.temporal_taper_cuda import (  # noqa: E402,F401
    apply_temporal_taper_gpu,
    detect_scan_segments_gpu,
)

__all__ = [
    "VALID_TAPER_WINDOWS",
    "VALID_TAPER_MODES",
    "normalise_taper_window",
    "normalise_taper_mode",
    "resolve_gap_thresh_s",
    "evaluate_window_1d",
    "detect_scan_segments_cpu",
    "detect_scan_segments_gpu",
    "compute_scan_taper_weights",
    "apply_temporal_taper_cpu",
    "apply_temporal_taper_gpu",
]
