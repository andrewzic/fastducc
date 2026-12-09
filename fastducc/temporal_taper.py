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
import threading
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

_KERNEL_LOCK = threading.Lock()
_KERNEL_CACHE: Dict[int, Dict[str, Any]] = {}

_CUDA_TAPER_SOURCE = r"""
#define TWO_PI 6.283185307179586476925286766559

__device__ __forceinline__ double _bessel_i0(double x) {
    double ax = fabs(x);
    if (ax < 3.75) {
        double y = (x / 3.75);
        y *= y;
        return 1.0 + y * (3.5156229 + y * (3.0899424 + y * (1.2067492
            + y * (0.2659732 + y * (0.0360768 + y * 0.0045813)))));
    } else {
        double y = 3.75 / ax;
        return (exp(ax) / sqrt(ax)) * (0.39894228 + y * (0.01328592
            + y * (0.00225319 + y * (-0.00157565 + y * (0.00916281
            + y * (-0.02057706 + y * (0.02635537 + y * (-0.01647633
            + y * 0.00392377))))))));
    }
}

__device__ __forceinline__ float _eval_window(
    double u,
    int win_code,
    double alpha,
    double beta,
    double inv_i0_beta
) {
    if (u < 0.0) u = 0.0;
    if (u > 1.0) u = 1.0;

    if (win_code == 0) {
        return 1.0f;
    } else if (win_code == 1) {
        // Tukey
        if (alpha <= 0.0) return 1.0f;
        if (alpha >= 1.0) {
            return (float)(0.5 * (1.0 - cos(TWO_PI * u)));
        }
        double half_a = 0.5 * alpha;
        if (u < half_a) {
            return (float)(0.5 * (1.0 - cos(TWO_PI * u / alpha)));
        } else if (u > 1.0 - half_a) {
            return (float)(0.5 * (1.0 - cos(TWO_PI * (1.0 - u) / alpha)));
        }
        return 1.0f;
    } else if (win_code == 2) {
        // Hann
        return (float)(0.5 * (1.0 - cos(TWO_PI * u)));
    } else if (win_code == 3) {
        // 4-term Blackman-Harris
        double p = TWO_PI * u;
        return (float)(
            0.35875
            - 0.48829 * cos(p)
            + 0.14128 * cos(2.0 * p)
            - 0.01168 * cos(3.0 * p)
        );
    } else if (win_code == 4) {
        // Kaiser
        double z = 2.0 * u - 1.0;
        double arg = 1.0 - z * z;
        if (arg < 0.0) arg = 0.0;
        return (float)(_bessel_i0(beta * sqrt(arg)) * inv_i0_beta);
    }
    return 1.0f;
}

extern "C" __global__ void mark_time_occupancy_kernel(
    const double* __restrict__ vis_times,
    unsigned long long nnz,
    double t_min,
    double inv_bin_dt,
    int n_bins,
    unsigned int* __restrict__ bin_counts
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long i = idx; i < nnz; i += stride) {
        double t = vis_times[i];
        int b = (int)floor((t - t_min) * inv_bin_dt);
        if (b < 0) b = 0;
        if (b >= n_bins) b = n_bins - 1;
        if (bin_counts[b] == 0u) {
            bin_counts[b] = 1u;
        }
    }
}

__device__ __forceinline__ float _eval_scan_weight(
    double t,
    const double* __restrict__ seg_starts,
    const double* __restrict__ seg_ends,
    int n_segs,
    int win_code,
    double alpha,
    double beta,
    double inv_i0_beta,
    double tol
) {
    int lo = 0;
    int hi = n_segs - 1;
    int found = -1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        double s0 = seg_starts[mid] - tol;
        double s1 = seg_ends[mid] + tol;
        if (t < s0) {
            hi = mid - 1;
        } else if (t > s1) {
            lo = mid + 1;
        } else {
            found = mid;
            break;
        }
    }
    if (found < 0) {
        return 0.0f;
    }
    double dur = seg_ends[found] - seg_starts[found];
    if (dur <= 0.0) {
        return 1.0f;
    }
    double u = (t - seg_starts[found]) / dur;
    return _eval_window(u, win_code, alpha, beta, inv_i0_beta);
}

extern "C" __global__ void scan_taper_stats_kernel(
    const double* __restrict__ vis_times,
    unsigned long long nnz,
    const double* __restrict__ seg_starts,
    const double* __restrict__ seg_ends,
    int n_segs,
    int win_code,
    double alpha,
    double beta,
    double inv_i0_beta,
    double tol,
    double* __restrict__ out_sum_w,
    double* __restrict__ out_sum_w2,
    unsigned long long* __restrict__ out_zeroed
) {
    __shared__ double s_w[256];
    __shared__ double s_w2[256];
    __shared__ unsigned long long s_z[256];

    double loc_w = 0.0;
    double loc_w2 = 0.0;
    unsigned long long loc_z = 0ULL;

    unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long i = idx; i < nnz; i += stride) {
        float w = _eval_scan_weight(
            vis_times[i], seg_starts, seg_ends, n_segs,
            win_code, alpha, beta, inv_i0_beta, tol
        );
        double wd = (double)w;
        loc_w += wd;
        loc_w2 += wd * wd;
        if (w == 0.0f) loc_z += 1ULL;
    }

    int tid = (int)threadIdx.x;
    s_w[tid] = loc_w;
    s_w2[tid] = loc_w2;
    s_z[tid] = loc_z;
    __syncthreads();

    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            s_w[tid] += s_w[tid + off];
            s_w2[tid] += s_w2[tid + off];
            s_z[tid] += s_z[tid + off];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(out_sum_w, s_w[0]);
        atomicAdd(out_sum_w2, s_w2[0]);
        atomicAdd(out_zeroed, s_z[0]);
    }
}

extern "C" __global__ void scan_taper_apply_kernel(
    float2* __restrict__ vis_data,
    const double* __restrict__ vis_times,
    unsigned long long nnz,
    const double* __restrict__ seg_starts,
    const double* __restrict__ seg_ends,
    int n_segs,
    int win_code,
    double alpha,
    double beta,
    double inv_i0_beta,
    double tol,
    float inv_rms
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long i = idx; i < nnz; i += stride) {
        float w = _eval_scan_weight(
            vis_times[i], seg_starts, seg_ends, n_segs,
            win_code, alpha, beta, inv_i0_beta, tol
        ) * inv_rms;
        float2 v = vis_data[i];
        vis_data[i] = make_float2(v.x * w, v.y * w);
    }
}

extern "C" __global__ void cell_taper_stats_kernel(
    const unsigned long long* __restrict__ offsets,
    const double* __restrict__ vis_times,
    int m_total,
    double gap_thresh_s,
    int min_samples,
    int win_code,
    double alpha,
    double beta,
    double inv_i0_beta,
    double* __restrict__ out_sum_w,
    double* __restrict__ out_sum_w2,
    unsigned long long* __restrict__ out_zeroed,
    unsigned long long* __restrict__ out_tracks
) {
    __shared__ double s_w[256];
    __shared__ double s_w2[256];
    __shared__ unsigned long long s_z[256];
    __shared__ unsigned long long s_tr[256];

    double loc_w = 0.0;
    double loc_w2 = 0.0;
    unsigned long long loc_z = 0ULL;
    unsigned long long loc_tr = 0ULL;

    int tid = (int)threadIdx.x;
    int m_idx = (int)blockIdx.x * (int)blockDim.x + tid;
    int m_stride = (int)gridDim.x * (int)blockDim.x;

    for (int m = m_idx; m < m_total; m += m_stride) {
        unsigned long long s = offsets[m];
        unsigned long long e = offsets[m + 1];
        if (e <= s) continue;

        unsigned long long seg_s = s;
        while (seg_s < e) {
            unsigned long long seg_e = seg_s + 1ULL;
            double t_prev = vis_times[seg_s];
            while (seg_e < e) {
                double t_cur = vis_times[seg_e];
                if ((t_cur - t_prev) > gap_thresh_s) break;
                t_prev = t_cur;
                seg_e += 1ULL;
            }
            unsigned long long seg_len = seg_e - seg_s;
            loc_tr += 1ULL;
            if ((int)seg_len < min_samples) {
                loc_z += seg_len;
            } else {
                double t0 = vis_times[seg_s];
                double dur = vis_times[seg_e - 1ULL] - t0;
                for (unsigned long long j = seg_s; j < seg_e; ++j) {
                    double u = (dur > 0.0) ? ((vis_times[j] - t0) / dur) : 0.5;
                    float w = _eval_window(u, win_code, alpha, beta, inv_i0_beta);
                    double wd = (double)w;
                    loc_w += wd;
                    loc_w2 += wd * wd;
                    if (w == 0.0f) loc_z += 1ULL;
                }
            }
            seg_s = seg_e;
        }
    }

    s_w[tid] = loc_w;
    s_w2[tid] = loc_w2;
    s_z[tid] = loc_z;
    s_tr[tid] = loc_tr;
    __syncthreads();

    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            s_w[tid] += s_w[tid + off];
            s_w2[tid] += s_w2[tid + off];
            s_z[tid] += s_z[tid + off];
            s_tr[tid] += s_tr[tid + off];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(out_sum_w, s_w[0]);
        atomicAdd(out_sum_w2, s_w2[0]);
        atomicAdd(out_zeroed, s_z[0]);
        atomicAdd(out_tracks, s_tr[0]);
    }
}

extern "C" __global__ void cell_taper_apply_kernel(
    const unsigned long long* __restrict__ offsets,
    float2* __restrict__ vis_data,
    const double* __restrict__ vis_times,
    int m_total,
    double gap_thresh_s,
    int min_samples,
    int win_code,
    double alpha,
    double beta,
    double inv_i0_beta,
    float inv_rms
) {
    int m_idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int m_stride = (int)gridDim.x * (int)blockDim.x;

    for (int m = m_idx; m < m_total; m += m_stride) {
        unsigned long long s = offsets[m];
        unsigned long long e = offsets[m + 1];
        if (e <= s) continue;

        unsigned long long seg_s = s;
        while (seg_s < e) {
            unsigned long long seg_e = seg_s + 1ULL;
            double t_prev = vis_times[seg_s];
            while (seg_e < e) {
                double t_cur = vis_times[seg_e];
                if ((t_cur - t_prev) > gap_thresh_s) break;
                t_prev = t_cur;
                seg_e += 1ULL;
            }
            unsigned long long seg_len = seg_e - seg_s;
            if ((int)seg_len < min_samples) {
                for (unsigned long long j = seg_s; j < seg_e; ++j) {
                    vis_data[j] = make_float2(0.0f, 0.0f);
                }
            } else {
                double t0 = vis_times[seg_s];
                double dur = vis_times[seg_e - 1ULL] - t0;
                for (unsigned long long j = seg_s; j < seg_e; ++j) {
                    double u = (dur > 0.0) ? ((vis_times[j] - t0) / dur) : 0.5;
                    float w = _eval_window(u, win_code, alpha, beta, inv_i0_beta) * inv_rms;
                    float2 v = vis_data[j];
                    vis_data[j] = make_float2(v.x * w, v.y * w);
                }
            }
            seg_s = seg_e;
        }
    }
}
"""


def _get_cuda_kernels(device_id: int) -> Dict[str, Any]:
    with _KERNEL_LOCK:
        cached = _KERNEL_CACHE.get(device_id)
        if cached is not None:
            return cached
        with cp.cuda.Device(device_id):
            mod = cp.RawModule(code=_CUDA_TAPER_SOURCE)
            kernels = {
                "mark_time_occupancy": mod.get_function("mark_time_occupancy_kernel"),
                "scan_taper_stats": mod.get_function("scan_taper_stats_kernel"),
                "scan_taper_apply": mod.get_function("scan_taper_apply_kernel"),
                "cell_taper_stats": mod.get_function("cell_taper_stats_kernel"),
                "cell_taper_apply": mod.get_function("cell_taper_apply_kernel"),
            }
            _KERNEL_CACHE[device_id] = kernels
            return kernels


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


def detect_scan_segments_gpu(
    d_vis_times: Any,
    *,
    gap_thresh_s: float = 5.0,
    dt: Optional[float] = None,
    min_samples: int = 16,
) -> np.ndarray:
    """
    Detect contiguous global scan segments ``(n_scans, 2)`` of ``[t_start, t_end]``
    from a GPU timestamp array via an O(N) CUDA occupancy bitmask.
    """
    if not HAS_CUPY or cp is None:
        raise RuntimeError("CuPy is required for detect_scan_segments_gpu.")
    nnz = int(d_vis_times.size)
    if nnz == 0:
        return np.empty((0, 2), dtype=np.float64)

    eff_gap = resolve_gap_thresh_s(gap_thresh_s, dt)
    dev_id = int(d_vis_times.device.id)
    with cp.cuda.Device(dev_id):
        t_min = float(cp.min(d_vis_times).get())
        t_max = float(cp.max(d_vis_times).get())
        span = t_max - t_min
        if span <= 0.0:
            return np.array([[t_min, t_max]], dtype=np.float64)

        bin_dt = min(float(dt) if (dt is not None and dt > 0.0) else 0.1, eff_gap / 8.0)
        bin_dt = max(bin_dt, span / 2_000_000.0)
        n_bins = int(math.floor(span / bin_dt)) + 1

        d_occ = cp.zeros(n_bins, dtype=cp.uint32)
        kernels = _get_cuda_kernels(dev_id)
        threads = 256
        blocks = min(65535, max(1, (nnz + threads - 1) // threads))
        kernels["mark_time_occupancy"](
            (blocks,),
            (threads,),
            (
                d_vis_times,
                np.uint64(nnz),
                np.float64(t_min),
                np.float64(1.0 / bin_dt),
                np.int32(n_bins),
                d_occ,
            ),
        )
        occ_h = cp.asnumpy(d_occ) > 0
        del d_occ

    occ_bins = np.flatnonzero(occ_h)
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


def apply_temporal_taper_gpu(
    d_vis_data: Any,
    d_vis_times: Any,
    d_offsets: Optional[Any] = None,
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
    Apply temporal tapering in-place to ``d_vis_data`` on GPU with zero
    large temporary allocations.
    """
    if not HAS_CUPY or cp is None:
        raise RuntimeError("CuPy is required for apply_temporal_taper_gpu.")

    win = normalise_taper_window(window)
    tmode = normalise_taper_mode(mode)
    nnz = int(d_vis_data.size)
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

    dev_id = int(d_vis_data.device.id)
    win_code = int(_WINDOW_CODES[win])
    eff_alpha = float(alpha)
    eff_beta = max(0.0, float(beta))
    inv_i0_beta = 1.0 / float(np.i0(eff_beta)) if win == "kaiser" else 1.0
    eff_gap = resolve_gap_thresh_s(gap_thresh_s, dt)
    min_s = max(1, int(min_samples))

    with cp.cuda.Device(dev_id):
        kernels = _get_cuda_kernels(dev_id)

        if tmode == "scan":
            segs = (
                np.asarray(scan_segments, dtype=np.float64).reshape(-1, 2)
                if scan_segments is not None
                else detect_scan_segments_gpu(
                    d_vis_times, gap_thresh_s=eff_gap, dt=dt, min_samples=min_s
                )
            )
            n_segs = int(segs.shape[0])
            if n_segs == 0:
                return {
                    "window": win,
                    "mode": "scan",
                    "n_segments": 0,
                    "rms_weight": 1.0,
                    "mean_weight": 1.0,
                    "enbw": 1.0,
                    "zeroed_samples": 0,
                }

            d_starts = cp.asarray(np.ascontiguousarray(segs[:, 0], dtype=np.float64))
            d_ends = cp.asarray(np.ascontiguousarray(segs[:, 1], dtype=np.float64))
            tol = 0.5 * (float(dt) if (dt is not None and dt > 0.0) else 0.1)

            d_sum_w = cp.zeros(1, dtype=cp.float64)
            d_sum_w2 = cp.zeros(1, dtype=cp.float64)
            d_zeroed = cp.zeros(1, dtype=cp.uint64)

            threads = 256
            blocks = min(65535, max(1, (nnz + threads - 1) // threads))
            kernels["scan_taper_stats"](
                (blocks,),
                (threads,),
                (
                    d_vis_times,
                    np.uint64(nnz),
                    d_starts,
                    d_ends,
                    np.int32(n_segs),
                    np.int32(win_code),
                    np.float64(eff_alpha),
                    np.float64(eff_beta),
                    np.float64(inv_i0_beta),
                    np.float64(tol),
                    d_sum_w,
                    d_sum_w2,
                    d_zeroed,
                ),
            )
            sum_w = float(d_sum_w[0].get())
            sum_w2 = float(d_sum_w2[0].get())
            zeroed = int(d_zeroed[0].get())

            mean_w = sum_w / float(nnz)
            rms_w = math.sqrt(sum_w2 / float(nnz)) if sum_w2 > 0.0 else 0.0
            enbw = (rms_w * rms_w) / (mean_w * mean_w) if mean_w > 0.0 else float("inf")
            inv_rms = (1.0 / rms_w) if (normalise and rms_w > 0.0) else 1.0

            kernels["scan_taper_apply"](
                (blocks,),
                (threads,),
                (
                    d_vis_data,
                    d_vis_times,
                    np.uint64(nnz),
                    d_starts,
                    d_ends,
                    np.int32(n_segs),
                    np.int32(win_code),
                    np.float64(eff_alpha),
                    np.float64(eff_beta),
                    np.float64(inv_i0_beta),
                    np.float64(tol),
                    np.float32(inv_rms),
                ),
            )
            return {
                "window": win,
                "mode": "scan",
                "n_segments": n_segs,
                "rms_weight": rms_w,
                "mean_weight": mean_w,
                "enbw": float(enbw),
                "zeroed_samples": zeroed,
            }

        # mode == 'cell'
        if d_offsets is None:
            raise ValueError("d_offsets is required when taper mode is 'cell'.")
        m_total = int(d_offsets.size) - 1
        if m_total <= 0:
            return {
                "window": win,
                "mode": "cell",
                "n_segments": 0,
                "rms_weight": 1.0,
                "mean_weight": 1.0,
                "enbw": 1.0,
                "zeroed_samples": 0,
            }

        d_sum_w = cp.zeros(1, dtype=cp.float64)
        d_sum_w2 = cp.zeros(1, dtype=cp.float64)
        d_zeroed = cp.zeros(1, dtype=cp.uint64)
        d_tracks = cp.zeros(1, dtype=cp.uint64)

        threads = 256
        blocks = min(65535, max(1, (m_total + threads - 1) // threads))
        kernels["cell_taper_stats"](
            (blocks,),
            (threads,),
            (
                d_offsets,
                d_vis_times,
                np.int32(m_total),
                np.float64(eff_gap),
                np.int32(min_s),
                np.int32(win_code),
                np.float64(eff_alpha),
                np.float64(eff_beta),
                np.float64(inv_i0_beta),
                d_sum_w,
                d_sum_w2,
                d_zeroed,
                d_tracks,
            ),
        )
        sum_w = float(d_sum_w[0].get())
        sum_w2 = float(d_sum_w2[0].get())
        zeroed = int(d_zeroed[0].get())
        n_tracks = int(d_tracks[0].get())

        mean_w = sum_w / float(nnz)
        rms_w = math.sqrt(sum_w2 / float(nnz)) if sum_w2 > 0.0 else 0.0
        enbw = (rms_w * rms_w) / (mean_w * mean_w) if mean_w > 0.0 else float("inf")
        inv_rms = (1.0 / rms_w) if (normalise and rms_w > 0.0) else 1.0

        kernels["cell_taper_apply"](
            (blocks,),
            (threads,),
            (
                d_offsets,
                d_vis_data,
                d_vis_times,
                np.int32(m_total),
                np.float64(eff_gap),
                np.int32(min_s),
                np.int32(win_code),
                np.float64(eff_alpha),
                np.float64(eff_beta),
                np.float64(inv_i0_beta),
                np.float32(inv_rms),
            ),
        )
        return {
            "window": win,
            "mode": "cell",
            "n_segments": n_tracks,
            "rms_weight": rms_w,
            "mean_weight": mean_w,
            "enbw": float(enbw),
            "zeroed_samples": zeroed,
        }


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
