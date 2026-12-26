# -*- coding: utf-8 -*-
"""
fastducc.gpu_raster: Fused CUDA visibility staging, brute-force channel
dedispersion, and direct-to-grid Hermitian half-plane rasterisation with a
Numba/NumPy CPU fallback.

Conforms strictly to fastducc grid, sign, and dedispersion conventions:
  - No sign inversion on MS ``(u_m, v_m)`` coordinates (matching
    ``ducc0.wgridder.vis2grid(..., flip_u=False, flip_v=False)`` and Stage 3
    ``c2r`` imaging).
  - Un-oversampled default grid geometry: ``grid_nu = npix_x``,
    ``nv = npix_y``, ``u_half = grid_nu // 2 + 1``,
    ``du = 1.0 / (grid_nu * pix_rad)``, ``dv = 1.0 / (nv * pix_rad)``.
  - Non-negative causal delays ``delays[c] >= 0`` from
    ``fastducc.dedisp.get_dm_delays(..., align_to='fmax')``.
  - Degrades gracefully when CuPy or a CUDA device is unavailable.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import cupy as cp

    _CUPY_IMPORT_ERROR: Optional[BaseException] = None
except ImportError as exc:
    cp = None  # type: ignore[assignment]
    _CUPY_IMPORT_ERROR = exc

try:
    import numba as nb

    HAS_NUMBA = True
except ImportError:
    nb = None  # type: ignore[assignment]
    HAS_NUMBA = False

from fastducc.constants import C_LIGHT
from fastducc.ducc_kernel import (  # noqa: F401
    _DUCC_KERNEL_DB_SINGLEPREC,
    _DUCC_POLY_CACHE,
    _ducc_good_size_complex,
    build_ducc_corfunc,
    build_ducc_polynomial_coeffs,
    compute_ducc_w_params,
    eval_ducc_corfunc,
    get_ducc_available_kernels,
    select_ducc_kernel_params,
)
from fastducc.raster_geometry import (  # noqa: F401
    _CUDA_KERNEL_PATH,
    _MAX_GRID_Y,
    _MODULE_CACHE,
    _MODULE_LOCK,
    _ceil_div,
    _get_module,
    _normalise_mode,
    _require_cuda,
    _resolve_corr_spec,
    _resolve_delays_and_subbands,
    _resolve_normalise_mode,
    _resolve_subband_tier1_params,
    _resolve_uv_to_m_and_m_active,
    _to_host_f64,
    _to_host_i32,
    build_uv_to_m_lookup,
    compute_raster_grid_geometry,
    compute_subband_slices,
    resolve_device,
)
from fastducc.raster_subband import (  # noqa: F401
    _dedisperse_and_rasterise_subband_numpy,
    dedisperse_active_cell_matrix,
    dedisperse_active_cell_matrix_cpu,
    dedisperse_active_cell_matrix_gpu,
    dedisperse_and_rasterise_subband,
    dedisperse_and_rasterise_subband_cpu,
    dedisperse_and_rasterise_subband_gpu,
)

logger = logging.getLogger(__name__)


def is_cuda_available() -> bool:
    """
    Check whether CuPy is importable and at least one CUDA device is accessible.

    Returns
    -------
    available : bool
        True if CUDA execution via CuPy is available, False otherwise.
    """
    if cp is None:
        logger.debug("CuPy unavailable for gpu_raster: %s", _CUPY_IMPORT_ERROR)
        return False
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except cp.cuda.runtime.CUDARuntimeError as exc:
        logger.warning("CUDA device query failed in gpu_raster: %s", exc)
        return False


# =============================================================================
# Raw Row Staging & Correlation Collapse (CPU & GPU)
# =============================================================================

def stage_ms_rows_cpu(
    bl_idx: np.ndarray,
    t_rel: np.ndarray,
    uvw_rows: np.ndarray,
    data_rows: np.ndarray,
    wgt_rows: np.ndarray,
    flag_rows: np.ndarray,
    *,
    flag_row: Optional[np.ndarray] = None,
    nbl: Optional[int] = None,
    nt_stage: Optional[int] = None,
    t_offset: int = 0,
    vis_3d: Optional[np.ndarray] = None,
    wgt_3d: Optional[np.ndarray] = None,
    uvw_3d: Optional[np.ndarray] = None,
    corr_mode: str = "average",
    basis: str = "auto",
    single_pol: str = "XX",
    average_correlations: bool = True,
    corr_index: Optional[int] = None,
    labels: Optional[List[str]] = None,
    lbl2idx: Optional[Dict[str, int]] = None,
    min_uv_distance_m: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Stage MS row buffers on CPU into ``(nbl, nchan, nt_stage)`` visibility/weight
    tensors and ``(nbl, 3, nt_stage)`` baseline UVW tensors.

    Parameters
    ----------
    bl_idx : np.ndarray (int32), shape (nrow,)
        Baseline index per MS row in ``[0, nbl)``.
    t_rel : np.ndarray (int32), shape (nrow,)
        Relative time index per MS row; written at ``t_offset + t_rel[r]``.
    uvw_rows : np.ndarray (float64), shape (nrow, 3)
        Baseline coordinates ``(u, v, w)`` in metres.
    data_rows : np.ndarray (complex64), shape (nrow, nchan, ncorr) or (nrow, nchan)
        Complex visibility data.
    wgt_rows : np.ndarray (float32), shape (nrow, nchan, ncorr), (nrow, ncorr), or (nrow, nchan)
        Channel/row weights.
    flag_rows : np.ndarray (bool or uint8), shape (nrow, nchan, ncorr) or (nrow, nchan)
        Boolean correlation flags (True/non-zero means flagged).
    flag_row : np.ndarray (bool or uint8), shape (nrow,), optional
        Row-level flag mask.
    nbl : int, optional
        Number of baselines. Inferred from ``max(bl_idx) + 1`` or ``vis_3d.shape[0]`` if omitted.
    nt_stage : int, optional
        Time length of staging tensors. Inferred from ``t_offset + max(t_rel) + 1`` or ``vis_3d.shape[2]``.
    t_offset : int
        Starting time offset inside the staging tensors.
    vis_3d, wgt_3d, uvw_3d : np.ndarray, optional
        Optional pre-allocated staging buffers of shapes ``(nbl, nchan, nt_stage)`` complex64,
        ``(nbl, nchan, nt_stage)`` float32, and ``(nbl, 3, nt_stage)`` float64.
    corr_mode, basis, single_pol, average_correlations, corr_index, labels, lbl2idx :
        Correlation collapse controls matching ``fastducc.imaging._collapse_correlations``.
    min_uv_distance_m : float, optional
        Minimum baseline UV distance in metres; shorter baselines are zero-weighted.

    Returns
    -------
    vis_3d : np.ndarray (complex64), shape (nbl, nchan, nt_stage)
    wgt_3d : np.ndarray (float32), shape (nbl, nchan, nt_stage)
    uvw_3d : np.ndarray (float64), shape (nbl, 3, nt_stage)
    """
    bl_arr = np.asarray(bl_idx, dtype=np.int32)
    tr_arr = np.asarray(t_rel, dtype=np.int32)
    uvw_arr = np.asarray(uvw_rows, dtype=np.float64)
    data_arr = np.asarray(data_rows, dtype=np.complex64)
    wgt_arr = np.asarray(wgt_rows, dtype=np.float32)
    flag_arr = np.asarray(flag_rows, dtype=bool)

    if data_arr.ndim == 2:
        data_arr = data_arr[:, :, None]
        flag_arr = flag_arr[:, :, None]
        if wgt_arr.ndim == 2:
            wgt_arr = wgt_arr[:, :, None]
        elif wgt_arr.ndim == 1:
            wgt_arr = wgt_arr[:, None]

    if data_arr.ndim != 3:
        raise ValueError(f"data_rows must be 2D or 3D; got shape {data_arr.shape}.")

    nrow, nchan, ncorr = data_arr.shape
    if wgt_arr.ndim == 2:
        wgt_arr = np.broadcast_to(wgt_arr[:, None, :], (nrow, nchan, ncorr))
    elif wgt_arr.shape != (nrow, nchan, ncorr):
        raise ValueError(f"wgt_rows shape {wgt_arr.shape} incompatible with data_rows {data_arr.shape}.")
    if flag_arr.shape != (nrow, nchan, ncorr):
        raise ValueError(f"flag_rows shape {flag_arr.shape} must match data_rows {data_arr.shape}.")

    eff_nbl = (
        int(vis_3d.shape[0])
        if vis_3d is not None
        else (int(nbl) if nbl is not None else (int(np.max(bl_arr)) + 1 if nrow > 0 else 0))
    )
    eff_nt = (
        int(vis_3d.shape[2])
        if vis_3d is not None
        else (int(nt_stage) if nt_stage is not None else (int(t_offset) + int(np.max(tr_arr)) + 1 if nrow > 0 else int(t_offset)))
    )

    if vis_3d is None:
        vis_3d = np.zeros((eff_nbl, nchan, eff_nt), dtype=np.complex64)
    else:
        if vis_3d.shape != (eff_nbl, nchan, eff_nt) or vis_3d.dtype != np.complex64 or not vis_3d.flags["C_CONTIGUOUS"]:
            raise ValueError(
                f"Pre-allocated vis_3d must be C-contiguous complex64 of shape ({eff_nbl}, {nchan}, {eff_nt}); "
                f"got shape={vis_3d.shape}, dtype={vis_3d.dtype}."
            )
    if wgt_3d is None:
        wgt_3d = np.zeros((eff_nbl, nchan, eff_nt), dtype=np.float32)
    else:
        if wgt_3d.shape != (eff_nbl, nchan, eff_nt) or wgt_3d.dtype != np.float32 or not wgt_3d.flags["C_CONTIGUOUS"]:
            raise ValueError(
                f"Pre-allocated wgt_3d must be C-contiguous float32 of shape ({eff_nbl}, {nchan}, {eff_nt}); "
                f"got shape={wgt_3d.shape}, dtype={wgt_3d.dtype}."
            )
    if uvw_3d is None:
        uvw_3d = np.zeros((eff_nbl, 3, eff_nt), dtype=np.float64)
    else:
        if uvw_3d.shape != (eff_nbl, 3, eff_nt) or uvw_3d.dtype != np.float64 or not uvw_3d.flags["C_CONTIGUOUS"]:
            raise ValueError(
                f"Pre-allocated uvw_3d must be C-contiguous float64 of shape ({eff_nbl}, 3, {eff_nt}); "
                f"got shape={uvw_3d.shape}, dtype={uvw_3d.dtype}."
            )

    if nrow == 0 or eff_nbl == 0 or nchan == 0 or eff_nt == 0:
        return vis_3d, wgt_3d, uvw_3d

    t_dst = int(t_offset) + tr_arr
    in_bounds = (bl_arr >= 0) & (bl_arr < eff_nbl) & (t_dst >= 0) & (t_dst < eff_nt)
    if not np.all(in_bounds):
        bl_arr = bl_arr[in_bounds]
        t_dst = t_dst[in_bounds]
        uvw_arr = uvw_arr[in_bounds]
        data_arr = data_arr[in_bounds]
        wgt_arr = wgt_arr[in_bounds]
        flag_arr = flag_arr[in_bounds]
        if flag_row is not None:
            flag_row = np.asarray(flag_row, dtype=bool)[in_bounds]
    elif flag_row is not None:
        flag_row = np.asarray(flag_row, dtype=bool)

    if bl_arr.size == 0:
        return vis_3d, wgt_3d, uvw_3d

    good = (~flag_arr) & (wgt_arr > 0.0) & np.isfinite(wgt_arr) & np.isfinite(data_arr.real) & np.isfinite(data_arr.imag)
    if flag_row is not None:
        good &= (~flag_row[:, None, None])

    min_uv = 0.0 if min_uv_distance_m is None else float(min_uv_distance_m)
    if min_uv > 0.0:
        u_m = uvw_arr[:, 0]
        v_m = uvw_arr[:, 1]
        uv_ok = np.isfinite(u_m) & np.isfinite(v_m) & (np.hypot(u_m, v_m) >= min_uv)
        good &= uv_ok[:, None, None]

    clean_data = np.where(good, data_arr, np.complex64(0.0 + 0.0j))
    clean_wgt = np.where(good, wgt_arr, np.float32(0.0))

    mode_id, i0, i1 = _resolve_corr_spec(
        ncorr=ncorr,
        corr_mode=corr_mode,
        basis=basis,
        single_pol=single_pol,
        average_correlations=average_correlations,
        corr_index=corr_index,
        labels=labels,
        lbl2idx=lbl2idx,
    )

    if mode_id == 0:
        vis_flat = clean_data[:, :, i0]
        wgt_flat = clean_wgt[:, :, i0]
    elif mode_id == 1:
        wsum = clean_wgt.sum(axis=2, dtype=np.float64)
        vwsum = (clean_data.astype(np.complex128) * clean_wgt.astype(np.float64)).sum(axis=2)
        with np.errstate(invalid="ignore", divide="ignore"):
            vis_flat = np.where(wsum > 0.0, vwsum / np.where(wsum > 0.0, wsum, 1.0), 0.0).astype(np.complex64)
        wgt_flat = wsum.astype(np.float32)
    elif mode_id == 2:
        v1 = clean_data[:, :, i0]
        v2 = clean_data[:, :, i1]
        w1 = clean_wgt[:, :, i0]
        w2 = clean_wgt[:, :, i1]
        p1 = w1 > 0.0
        p2 = w2 > 0.0
        both = p1 & p2
        only1 = p1 & (~p2)
        only2 = (~p1) & p2
        vis_flat = np.zeros((clean_data.shape[0], nchan), dtype=np.complex64)
        wgt_flat = np.zeros((clean_data.shape[0], nchan), dtype=np.float32)
        if np.any(both):
            vis_flat[both] = (0.5 * (v1[both] + v2[both])).astype(np.complex64)
            inv_sum = 1.0 / w1[both].astype(np.float64) + 1.0 / w2[both].astype(np.float64)
            wgt_flat[both] = np.where(inv_sum > 0.0, 4.0 / inv_sum, 0.0).astype(np.float32)
            bad_both = both & (wgt_flat <= 0.0)
            if np.any(bad_both):
                vis_flat[bad_both] = 0.0
        if np.any(only1):
            vis_flat[only1] = v1[only1]
            wgt_flat[only1] = w1[only1]
        if np.any(only2):
            vis_flat[only2] = v2[only2]
            wgt_flat[only2] = w2[only2]
    elif mode_id in (3, 4):
        v1 = clean_data[:, :, i0]
        v2 = clean_data[:, :, i1]
        w1 = clean_wgt[:, :, i0]
        w2 = clean_wgt[:, :, i1]
        both = (w1 > 0.0) & (w2 > 0.0)
        vis_flat = np.zeros((clean_data.shape[0], nchan), dtype=np.complex64)
        wgt_flat = np.zeros((clean_data.shape[0], nchan), dtype=np.float32)
        if np.any(both):
            if mode_id == 3:
                vis_flat[both] = ((-0.5j) * (v1[both] - v2[both])).astype(np.complex64)
            else:
                vis_flat[both] = (0.5 * (v1[both] - v2[both])).astype(np.complex64)
            inv_sum = 1.0 / w1[both].astype(np.float64) + 1.0 / w2[both].astype(np.float64)
            wgt_flat[both] = np.where(inv_sum > 0.0, 4.0 / inv_sum, 0.0).astype(np.float32)
            bad_both = both & (wgt_flat <= 0.0)
            if np.any(bad_both):
                vis_flat[bad_both] = 0.0
    else:
        raise ValueError(f"Unsupported resolved corr_mode_id={mode_id}.")

    vis_3d[bl_arr, :, t_dst] = vis_flat
    wgt_3d[bl_arr, :, t_dst] = wgt_flat
    uvw_3d[bl_arr, :, t_dst] = uvw_arr
    return vis_3d, wgt_3d, uvw_3d


def stage_ms_rows_gpu(
    bl_idx: Any,
    t_rel: Any,
    uvw_rows: Any,
    data_rows: Any,
    wgt_rows: Any,
    flag_rows: Any,
    *,
    flag_row: Optional[Any] = None,
    nbl: Optional[int] = None,
    nt_stage: Optional[int] = None,
    t_offset: int = 0,
    vis_3d: Optional[Any] = None,
    wgt_3d: Optional[Any] = None,
    uvw_3d: Optional[Any] = None,
    corr_mode: str = "average",
    basis: str = "auto",
    single_pol: str = "XX",
    average_correlations: bool = True,
    corr_index: Optional[int] = None,
    labels: Optional[List[str]] = None,
    lbl2idx: Optional[Dict[str, int]] = None,
    min_uv_distance_m: Optional[float] = None,
    return_host: bool = False,
) -> Tuple[Any, Any, Any]:
    """
    Stage streamed MS row buffers on CUDA via ``stage_ms_rows_kernel``.

    Inputs may reside on host (NumPy) or device (CuPy). Returns staged tensors on
    GPU by default (``return_host=False``) for zero-copy chaining into
    :func:`dedisperse_and_rasterise_chunk_gpu`.
    """
    _require_cuda()
    d_bl = cp.ascontiguousarray(cp.asarray(bl_idx), dtype=cp.int32)
    d_tr = cp.ascontiguousarray(cp.asarray(t_rel), dtype=cp.int32)
    d_uvw = cp.ascontiguousarray(cp.asarray(uvw_rows), dtype=cp.float64)
    d_data = cp.ascontiguousarray(cp.asarray(data_rows), dtype=cp.complex64)
    d_wgt = cp.ascontiguousarray(cp.asarray(wgt_rows), dtype=cp.float32)
    d_flag = cp.ascontiguousarray(cp.asarray(flag_rows), dtype=cp.uint8)

    if d_data.ndim == 2:
        d_data = d_data[:, :, None]
        d_flag = d_flag[:, :, None]
        if d_wgt.ndim == 2:
            d_wgt = d_wgt[:, :, None]
        elif d_wgt.ndim == 1:
            d_wgt = d_wgt[:, None]

    if d_data.ndim != 3:
        raise ValueError(f"data_rows must be 2D or 3D; got shape {d_data.shape}.")

    nrow, nchan, ncorr = (int(d_data.shape[0]), int(d_data.shape[1]), int(d_data.shape[2]))
    if d_wgt.ndim == 2 and d_wgt.shape == (nrow, ncorr):
        wgt_is_spectrum = 0
    elif d_wgt.ndim == 3 and d_wgt.shape == (nrow, nchan, ncorr):
        wgt_is_spectrum = 1
    else:
        raise ValueError(f"wgt_rows shape {d_wgt.shape} incompatible with data_rows {d_data.shape}.")

    if d_flag.shape != (nrow, nchan, ncorr):
        raise ValueError(f"flag_rows shape {d_flag.shape} must match data_rows {d_data.shape}.")
    if d_uvw.shape != (nrow, 3):
        raise ValueError(f"uvw_rows must have shape ({nrow}, 3); got {d_uvw.shape}.")
    if d_bl.shape != (nrow,) or d_tr.shape != (nrow,):
        raise ValueError("bl_idx and t_rel must be 1D arrays of length nrow.")

    d_flag_row_ptr: Any = 0
    if flag_row is not None:
        d_flag_row = cp.ascontiguousarray(cp.asarray(flag_row), dtype=cp.uint8)
        if d_flag_row.shape != (nrow,):
            raise ValueError(f"flag_row must have shape ({nrow},); got {d_flag_row.shape}.")
        d_flag_row_ptr = d_flag_row

    eff_nbl = (
        int(vis_3d.shape[0])
        if vis_3d is not None
        else (int(nbl) if nbl is not None else (int(cp.max(d_bl).item()) + 1 if nrow > 0 else 0))
    )
    eff_nt = (
        int(vis_3d.shape[2])
        if vis_3d is not None
        else (int(nt_stage) if nt_stage is not None else (int(t_offset) + int(cp.max(d_tr).item()) + 1 if nrow > 0 else int(t_offset)))
    )

    if vis_3d is None:
        d_vis_3d = cp.zeros((eff_nbl, nchan, eff_nt), dtype=cp.complex64)
    else:
        if not isinstance(vis_3d, cp.ndarray) or vis_3d.shape != (eff_nbl, nchan, eff_nt) or vis_3d.dtype != cp.complex64 or not vis_3d.flags.c_contiguous:
            raise ValueError(
                f"Pre-allocated vis_3d must be a C-contiguous cupy.complex64 array of shape ({eff_nbl}, {nchan}, {eff_nt})."
            )
        d_vis_3d = vis_3d

    if wgt_3d is None:
        d_wgt_3d = cp.zeros((eff_nbl, nchan, eff_nt), dtype=cp.float32)
    else:
        if not isinstance(wgt_3d, cp.ndarray) or wgt_3d.shape != (eff_nbl, nchan, eff_nt) or wgt_3d.dtype != cp.float32 or not wgt_3d.flags.c_contiguous:
            raise ValueError(
                f"Pre-allocated wgt_3d must be a C-contiguous cupy.float32 array of shape ({eff_nbl}, {nchan}, {eff_nt})."
            )
        d_wgt_3d = wgt_3d

    if uvw_3d is None:
        d_uvw_3d = cp.zeros((eff_nbl, 3, eff_nt), dtype=cp.float64)
    else:
        if not isinstance(uvw_3d, cp.ndarray) or uvw_3d.shape != (eff_nbl, 3, eff_nt) or uvw_3d.dtype != cp.float64 or not uvw_3d.flags.c_contiguous:
            raise ValueError(
                f"Pre-allocated uvw_3d must be a C-contiguous cupy.float64 array of shape ({eff_nbl}, 3, {eff_nt})."
            )
        d_uvw_3d = uvw_3d

    if nrow > 0 and eff_nbl > 0 and nchan > 0 and eff_nt > 0:
        mode_id, i0, i1 = _resolve_corr_spec(
            ncorr=ncorr,
            corr_mode=corr_mode,
            basis=basis,
            single_pol=single_pol,
            average_correlations=average_correlations,
            corr_index=corr_index,
            labels=labels,
            lbl2idx=lbl2idx,
        )
        min_uv = 0.0 if min_uv_distance_m is None else float(min_uv_distance_m)
        mod = _get_module()
        kernel = mod.get_function("stage_ms_rows_kernel")
        gx = _ceil_div(nrow, 8)
        gy = min(_MAX_GRID_Y, _ceil_div(nchan, 32))
        kernel(
            (gx, gy, 1),
            (32, 8, 1),
            (
                d_bl,
                d_tr,
                d_uvw,
                d_data,
                d_wgt,
                d_flag,
                d_flag_row_ptr,
                d_vis_3d,
                d_wgt_3d,
                d_uvw_3d,
                np.int32(nrow),
                np.int32(eff_nbl),
                np.int32(nchan),
                np.int32(ncorr),
                np.int32(eff_nt),
                np.int32(t_offset),
                np.int32(wgt_is_spectrum),
                np.int32(mode_id),
                np.int32(i0),
                np.int32(i1),
                np.float64(min_uv),
            ),
        )

    if return_host:
        return cp.asnumpy(d_vis_3d), cp.asnumpy(d_wgt_3d), cp.asnumpy(d_uvw_3d)
    return d_vis_3d, d_wgt_3d, d_uvw_3d


def stage_ms_rows(
    bl_idx: Any,
    t_rel: Any,
    uvw_rows: Any,
    data_rows: Any,
    wgt_rows: Any,
    flag_rows: Any,
    *,
    device: str = "auto",
    return_host: bool = False,
    **kwargs: Any,
) -> Tuple[Any, Any, Any]:
    """
    Dispatch MS row staging and correlation collapse to CUDA or CPU.

    Parameters
    ----------
    device : {'auto', 'cuda', 'cpu'}
        Target execution backend.
    return_host : bool
        When running on CUDA, copy staged tensors back to host NumPy arrays if True.
    **kwargs :
        Forwarded to :func:`stage_ms_rows_gpu` or :func:`stage_ms_rows_cpu`.
    """
    eff_dev = resolve_device(device)
    if eff_dev == "cuda":
        return stage_ms_rows_gpu(
            bl_idx, t_rel, uvw_rows, data_rows, wgt_rows, flag_rows,
            return_host=return_host, **kwargs
        )
    return stage_ms_rows_cpu(
        bl_idx, t_rel, uvw_rows, data_rows, wgt_rows, flag_rows, **kwargs
    )


# =============================================================================
# CPU Dedispersion + Rasterisation Fallbacks (Numba & Pure NumPy)
# =============================================================================

if HAS_NUMBA:
    @nb.njit(inline="always", fastmath=False)
    def _accum_cell_numba(
        t: int,
        nt_out: int,
        nv: int,
        u_half: int,
        cu: int,
        cv: int,
        r_f32: np.float32,
        i_f32: np.float32,
        w_f32: np.float32,
        uv_to_m: np.ndarray,
        has_uv_to_m: bool,
        sparse_output: bool,
        out_re: np.ndarray,
        out_im: np.ndarray,
        out_w: np.ndarray,
    ) -> None:
        if has_uv_to_m:
            m_idx = int(uv_to_m[cv, cu])
            if m_idx < 0:
                return
            if sparse_output:
                idx = m_idx * nt_out + t
            else:
                idx = (t * nv + cv) * u_half + cu
        else:
            idx = (t * nv + cv) * u_half + cu
        out_re[idx] += r_f32
        out_im[idx] += i_f32
        out_w[idx] += w_f32

    @nb.njit(inline="always", fastmath=False)
    def _splat_sample_numba(
        t: int,
        nt_out: int,
        nv: int,
        u_half: int,
        u_f: float,
        v_f: float,
        r_f32: np.float32,
        i_f32: np.float32,
        w_f32: np.float32,
        mode_id: int,
        uv_to_m: np.ndarray,
        has_uv_to_m: bool,
        sparse_output: bool,
        out_re: np.ndarray,
        out_im: np.ndarray,
        out_w: np.ndarray,
    ) -> None:
        if mode_id == 0:
            u_cell = np.int64(np.rint(u_f))
            v_cell = np.int64(np.rint(v_f))
            if u_cell < 0:
                u_cell = -u_cell
                v_cell = -v_cell
                i_f32 = -i_f32
            if 0 <= u_cell < u_half:
                v_idx = ((v_cell % nv) + nv) % nv
                _accum_cell_numba(
                    t, nt_out, nv, u_half, int(u_cell), int(v_idx),
                    r_f32, i_f32, w_f32, uv_to_m, has_uv_to_m, sparse_output,
                    out_re, out_im, out_w,
                )
            return

        if u_f < 0.0:
            u_f = -u_f
            v_f = -v_f
            i_f32 = -i_f32
        u0 = np.int64(math.floor(u_f))
        v0 = np.int64(math.floor(v_f))
        if 0 <= u0 < u_half:
            au = np.float32(u_f - float(u0))
            av = np.float32(v_f - float(v0))
            c00 = np.float32((np.float32(1.0) - au) * (np.float32(1.0) - av))
            c10 = np.float32(au * (np.float32(1.0) - av))
            c01 = np.float32((np.float32(1.0) - au) * av)
            c11 = np.float32(au * av)
            v0w = ((v0 % nv) + nv) % nv
            v1w = v0w + 1 if v0w + 1 < nv else 0
            for du_off in range(2):
                cu = u0 + du_off
                if cu >= u_half:
                    continue
                for dv_off in range(2):
                    cv = v0w if dv_off == 0 else v1w
                    cw = (c00 if dv_off == 0 else c01) if du_off == 0 else (c10 if dv_off == 0 else c11)
                    if cw <= np.float32(0.0):
                        continue
                    _accum_cell_numba(
                        t, nt_out, nv, u_half, int(cu), int(cv),
                        np.float32(r_f32 * cw), np.float32(i_f32 * cw), np.float32(w_f32 * cw),
                        uv_to_m, has_uv_to_m, sparse_output,
                        out_re, out_im, out_w,
                    )

    @nb.njit(inline="always", fastmath=False)
    def _splat_wgridder_sample_numba(
        t: int,
        nt_out: int,
        grid_nu: int,
        nv: int,
        u_half: int,
        u_lam: float,
        v_lam: float,
        w_lam: float,
        r_f32: np.float32,
        i_f32: np.float32,
        w_f32: np.float32,
        pixsize_x: float,
        pixsize_y: float,
        supp: int,
        deg: int,
        poly_coeffs: np.ndarray,
        lshift: float,
        mshift: float,
        nshift: float,
        do_shift: bool,
        uv_to_m: np.ndarray,
        has_uv_to_m: bool,
        sparse_output: bool,
        out_re: np.ndarray,
        out_im: np.ndarray,
        out_w: np.ndarray,
        ku: np.ndarray,
        kv: np.ndarray,
    ) -> None:
        imflip = np.float32(1.0)
        if w_lam < 0.0:
            u_lam = -u_lam
            v_lam = -v_lam
            w_lam = -w_lam
            imflip = np.float32(-1.0)
        if do_shift:
            tmp = float(imflip) * (u_lam * lshift + v_lam * mshift + w_lam * nshift)
            ang = np.float32(2.0 * math.pi) * np.float32(tmp - math.floor(tmp))
            c = np.float32(math.cos(float(ang)))
            s = np.float32(math.sin(float(ang)))
            nvr = np.float32(r_f32 * c - i_f32 * s)
            nvi = np.float32(r_f32 * s + i_f32 * c)
            r_f32 = nvr
            i_f32 = nvi
        i_f32 = np.float32(i_f32 * imflip)

        ushift = float(supp) * (-0.5) + 1.0 + float(grid_nu)
        vshift = float(supp) * (-0.5) + 1.0 + float(nv)
        maxiu0 = (grid_nu + supp) - ((supp + 1) // 2)
        maxiv0 = (nv + supp) - ((supp + 1) // 2)

        u = u_lam * pixsize_x
        u = (u - math.floor(u)) * float(grid_nu)
        iu0 = int(u + ushift) - grid_nu
        if iu0 > maxiu0:
            iu0 = maxiu0
        ufrac = np.float32(u - float(iu0))

        v = v_lam * pixsize_y
        v = (v - math.floor(v)) * float(nv)
        iv0 = int(v + vshift) - nv
        if iv0 > maxiv0:
            iv0 = maxiv0
        vfrac = np.float32(v - float(iv0))

        x0 = np.float32(-2.0) * ufrac + np.float32(supp - 1)
        y0 = np.float32(-2.0) * vfrac + np.float32(supp - 1)
        x2 = np.float32(x0 * x0)
        y2 = np.float32(y0 * y0)
        lim = (supp + 1) >> 1

        for i in range(lim):
            tx = poly_coeffs[i, 0]
            tx2 = poly_coeffs[i, 1]
            ty = poly_coeffs[i, 0]
            ty2 = poly_coeffs[i, 1]
            for j in range(2, deg, 2):
                c_even = poly_coeffs[i, j]
                c_odd = poly_coeffs[i, j + 1]
                tx = np.float32(tx * x2 + c_even)
                ty = np.float32(ty * y2 + c_even)
                tx2 = np.float32(tx2 * x2 + c_odd)
                ty2 = np.float32(ty2 * y2 + c_odd)
            px = np.float32(tx * x0)
            py = np.float32(ty * y0)
            ku[i] = np.float32(tx2 + px)
            kv[i] = np.float32(ty2 + py)
            ku[supp - 1 - i] = np.float32(tx2 - px)
            kv[supp - 1 - i] = np.float32(ty2 - py)

        for cu in range(supp):
            iu = iu0 + cu
            if iu < 0:
                iu += grid_nu
            elif iu >= grid_nu:
                iu -= grid_nu
            xu = 0 if iu == 0 else (grid_nu - iu)
            do_pos = iu < u_half
            do_neg = xu < u_half
            if not (do_pos or do_neg):
                continue

            ku_val = np.float32(0.5) * ku[cu]
            vr_u = np.float32(r_f32 * ku_val)
            vi_u = np.float32(i_f32 * ku_val)
            w_u = np.float32(w_f32 * ku_val)

            for cv in range(supp):
                iv = iv0 + cv
                if iv < 0:
                    iv += nv
                elif iv >= nv:
                    iv -= nv
                kv_val = kv[cv]
                kw = np.float32(w_u * kv_val)
                if kw <= np.float32(0.0):
                    continue
                re_tap = np.float32(vr_u * kv_val)
                im_tap = np.float32(vi_u * kv_val)

                if do_pos:
                    _accum_cell_numba(
                        t, nt_out, nv, u_half, iu, iv,
                        re_tap, im_tap, kw,
                        uv_to_m, has_uv_to_m, sparse_output,
                        out_re, out_im, out_w,
                    )
                if do_neg:
                    xv = 0 if iv == 0 else (nv - iv)
                    _accum_cell_numba(
                        t, nt_out, nv, u_half, xu, xv,
                        re_tap, np.float32(-im_tap), kw,
                        uv_to_m, has_uv_to_m, sparse_output,
                        out_re, out_im, out_w,
                    )

    @nb.njit(parallel=True, fastmath=False)
    def _rasterise_numba_kernel(
        vis_3d: np.ndarray,
        wgt_3d: np.ndarray,
        uvw_3d: np.ndarray,
        delays: np.ndarray,
        sub_offsets: np.ndarray,
        sub_freqs_hz: np.ndarray,
        sub_delays: np.ndarray,
        uv_to_m: np.ndarray,
        has_uv_to_m: bool,
        sparse_output: bool,
        m_active: int,
        nt_out: int,
        grid_nu: int,
        nv: int,
        u_half: int,
        du: float,
        dv: float,
        pixsize_x: float,
        pixsize_y: float,
        min_uv_distance_m: float,
        min_valid_channels: int,
        collapse_channels: bool,
        exact_uvw: bool,
        mode_id: int,
        supp: int,
        deg: int,
        poly_coeffs: np.ndarray,
        lshift: float,
        mshift: float,
        nshift: float,
        do_shift: bool,
        flip_u: bool,
        flip_v: bool,
        flip_w: bool,
        use_snapshot_norm: bool,
        norm_div_mode: int,
        uv_threshold: float,
        out_re: np.ndarray,
        out_im: np.ndarray,
        out_w: np.ndarray,
    ) -> None:
        nbl, nchan, nt_in = vis_3d.shape
        nsub_eff = len(sub_freqs_hz)
        req_chans = min(min_valid_channels, nchan) if min_valid_channels > 0 else 1
        thr_sq = np.float32(uv_threshold * uv_threshold) if uv_threshold > 0.0 else np.float32(0.0)
        is_collapsed = collapse_channels and (nsub_eff == 1)
        mean_freq_over_c = sub_freqs_hz[0] / C_LIGHT
        spatial = nv * u_half
        su = -1.0 if flip_u else 1.0
        sv = -1.0 if flip_v else 1.0
        sw = -1.0 if flip_w else 1.0

        for t_u in nb.prange(nt_out):
            t = np.int64(t_u)
            ku_buf = np.empty(8, dtype=np.float32)
            kv_buf = np.empty(8, dtype=np.float32)
            # 1. Track raw and dedispersed valid channels for snapshot t
            raw_cnt = 0
            dedisp_cnt = 0
            for c in range(nchan):
                d = int(delays[c])
                t_src = t + d

                raw_ok = False
                for bl in range(nbl):
                    w = wgt_3d[bl, c, t]
                    if w > 0.0 and math.isfinite(w):
                        vr = vis_3d[bl, c, t].real
                        vi = vis_3d[bl, c, t].imag
                        if math.isfinite(vr) and math.isfinite(vi):
                            if min_uv_distance_m <= 0.0:
                                raw_ok = True
                                break
                            um = uvw_3d[bl, 0, t]
                            vm = uvw_3d[bl, 1, t]
                            if math.isfinite(um) and math.isfinite(vm) and math.hypot(um, vm) >= min_uv_distance_m:
                                raw_ok = True
                                break
                if raw_ok:
                    raw_cnt += 1

                dedisp_ok = False
                if 0 <= t_src < nt_in:
                    if d == 0:
                        dedisp_ok = raw_ok
                    else:
                        for bl in range(nbl):
                            w = wgt_3d[bl, c, t_src]
                            if w > 0.0 and math.isfinite(w):
                                vr = vis_3d[bl, c, t_src].real
                                vi = vis_3d[bl, c, t_src].imag
                                if math.isfinite(vr) and math.isfinite(vi):
                                    if min_uv_distance_m <= 0.0:
                                        dedisp_ok = True
                                        break
                                    um = uvw_3d[bl, 0, t_src]
                                    vm = uvw_3d[bl, 1, t_src]
                                    if math.isfinite(um) and math.isfinite(vm) and math.hypot(um, vm) >= min_uv_distance_m:
                                        dedisp_ok = True
                                        break
                if dedisp_ok:
                    dedisp_cnt += 1

            if nchan <= 0:
                continue
            if collapse_channels:
                if raw_cnt < req_chans or dedisp_cnt < 1:
                    continue
            else:
                if dedisp_cnt < req_chans:
                    continue

            snap_wmax = np.float32(0.0)
            snap_wsum = 0.0
            snap_nvalid = 0

            # 2. Dedisperse, reduce in subbands, and splat onto half-plane grid
            for bl in range(nbl):
                if is_collapsed:
                    sum_re = 0.0
                    sum_im = 0.0
                    sum_w = 0.0
                    for c in range(nchan):
                        d = int(delays[c])
                        t_src = t + d
                        if t_src < 0 or t_src >= nt_in:
                            continue
                        w = wgt_3d[bl, c, t_src]
                        if w <= 0.0 or not math.isfinite(w):
                            continue
                        vr = vis_3d[bl, c, t_src].real
                        vi = vis_3d[bl, c, t_src].imag
                        if not (math.isfinite(vr) and math.isfinite(vi)):
                            continue
                        if min_uv_distance_m > 0.0:
                            u_s = uvw_3d[bl, 0, t_src]
                            v_s = uvw_3d[bl, 1, t_src]
                            if not (math.isfinite(u_s) and math.isfinite(v_s) and math.hypot(u_s, v_s) >= min_uv_distance_m):
                                continue
                        wd = float(w)
                        sum_re += float(vr) * wd
                        sum_im += float(vi) * wd
                        sum_w += wd

                    if sum_w <= 0.0:
                        continue

                    wf = np.float32(sum_w)
                    snap_nvalid += 1
                    snap_wsum += float(wf)
                    if wf > snap_wmax:
                        snap_wmax = wf

                    u_m_t = uvw_3d[bl, 0, t]
                    v_m_t = uvw_3d[bl, 1, t]
                    if mode_id == 2:
                        w_m_t = uvw_3d[bl, 2, t]
                        u_lam = (u_m_t * su) * mean_freq_over_c
                        v_lam = (v_m_t * sv) * mean_freq_over_c
                        w_lam = (w_m_t * sw) * mean_freq_over_c
                        if not (math.isfinite(u_lam) and math.isfinite(v_lam) and math.isfinite(w_lam)):
                            continue
                        _splat_wgridder_sample_numba(
                            t, nt_out, grid_nu, nv, u_half,
                            u_lam, v_lam, w_lam,
                            np.float32(sum_re), np.float32(sum_im), wf,
                            pixsize_x, pixsize_y, supp, deg, poly_coeffs,
                            lshift, mshift, nshift, do_shift,
                            uv_to_m, has_uv_to_m, sparse_output,
                            out_re, out_im, out_w, ku_buf, kv_buf,
                        )
                    else:
                        u_f = ((u_m_t * su) * mean_freq_over_c) / du
                        v_f = ((v_m_t * sv) * mean_freq_over_c) / dv
                        if not (math.isfinite(u_f) and math.isfinite(v_f)) or abs(u_f) > 1.0e15 or abs(v_f) > 1.0e15:
                            continue
                        _splat_sample_numba(
                            t, nt_out, nv, u_half, u_f, v_f,
                            np.float32(sum_re), np.float32(sum_im), wf,
                            mode_id, uv_to_m, has_uv_to_m, sparse_output,
                            out_re, out_im, out_w,
                        )
                else:
                    for s in range(nsub_eff):
                        c0 = int(sub_offsets[s])
                        c1 = int(sub_offsets[s + 1])
                        sum_re = 0.0
                        sum_im = 0.0
                        sum_w = 0.0
                        for c in range(c0, c1):
                            d = int(delays[c])
                            t_src = t + d
                            if t_src < 0 or t_src >= nt_in:
                                continue
                            w = wgt_3d[bl, c, t_src]
                            if w <= 0.0 or not math.isfinite(w):
                                continue
                            vr = vis_3d[bl, c, t_src].real
                            vi = vis_3d[bl, c, t_src].imag
                            if not (math.isfinite(vr) and math.isfinite(vi)):
                                continue
                            if min_uv_distance_m > 0.0:
                                u_s = uvw_3d[bl, 0, t_src]
                                v_s = uvw_3d[bl, 1, t_src]
                                if not (math.isfinite(u_s) and math.isfinite(v_s) and math.hypot(u_s, v_s) >= min_uv_distance_m):
                                    continue
                            wd = float(w)
                            sum_re += float(vr) * wd
                            sum_im += float(vi) * wd
                            sum_w += wd

                        if sum_w <= 0.0:
                            continue

                        wf = np.float32(sum_w)
                        snap_nvalid += 1
                        snap_wsum += float(wf)
                        if wf > snap_wmax:
                            snap_wmax = wf

                        if exact_uvw:
                            ts = t + int(sub_delays[s])
                            t_uvw = 0 if ts < 0 else (nt_in - 1 if ts >= nt_in else ts)
                        else:
                            t_uvw = t

                        u_m = uvw_3d[bl, 0, t_uvw]
                        v_m = uvw_3d[bl, 1, t_uvw]
                        freq_over_c = sub_freqs_hz[s] / C_LIGHT
                        if mode_id == 2:
                            w_m = uvw_3d[bl, 2, t_uvw]
                            u_lam = (u_m * su) * freq_over_c
                            v_lam = (v_m * sv) * freq_over_c
                            w_lam = (w_m * sw) * freq_over_c
                            if not (math.isfinite(u_lam) and math.isfinite(v_lam) and math.isfinite(w_lam)):
                                continue
                            _splat_wgridder_sample_numba(
                                t, nt_out, grid_nu, nv, u_half,
                                u_lam, v_lam, w_lam,
                                np.float32(sum_re), np.float32(sum_im), wf,
                                pixsize_x, pixsize_y, supp, deg, poly_coeffs,
                                lshift, mshift, nshift, do_shift,
                                uv_to_m, has_uv_to_m, sparse_output,
                                out_re, out_im, out_w, ku_buf, kv_buf,
                            )
                        else:
                            u_f = ((u_m * su) * freq_over_c) / du
                            v_f = ((v_m * sv) * freq_over_c) / dv
                            if not (math.isfinite(u_f) and math.isfinite(v_f)) or abs(u_f) > 1.0e15 or abs(v_f) > 1.0e15:
                                continue
                            _splat_sample_numba(
                                t, nt_out, nv, u_half, u_f, v_f,
                                np.float32(sum_re), np.float32(sum_im), wf,
                                mode_id, uv_to_m, has_uv_to_m, sparse_output,
                                out_re, out_im, out_w,
                            )

            # 3. Normalise and threshold snapshot t
            snap_inv = np.float32(0.0)
            if use_snapshot_norm and snap_wmax > 0.0 and snap_nvalid > 0:
                if norm_div_mode == 1:
                    denom = snap_wsum
                elif norm_div_mode == 2:
                    nsub_norm = 1 if is_collapsed else max(1, nsub_eff)
                    nbl_eff = max(1.0, float(snap_nvalid) / float(nsub_norm))
                    denom = float(snap_wmax) * nbl_eff
                else:
                    denom = float(snap_wmax)
                snap_inv = np.float32(1.0 / denom)

            if sparse_output:
                for m_idx in range(m_active):
                    idx = m_idx * nt_out + t
                    w = out_w[idx]
                    if w > 0.0 and math.isfinite(w):
                        inv_w = snap_inv if use_snapshot_norm else (np.float32(1.0) / w)
                        rx = np.float32(out_re[idx] * inv_w)
                        ry = np.float32(out_im[idx] * inv_w)
                        if math.isfinite(rx) and math.isfinite(ry) and (thr_sq <= 0.0 or (rx * rx + ry * ry) > thr_sq):
                            out_re[idx] = rx
                            out_im[idx] = ry
                        else:
                            out_re[idx] = np.float32(0.0)
                            out_im[idx] = np.float32(0.0)
                    else:
                        out_re[idx] = np.float32(0.0)
                        out_im[idx] = np.float32(0.0)
            else:
                base_t = t * spatial
                for off in range(spatial):
                    idx = base_t + off
                    w = out_w[idx]
                    if w > 0.0 and math.isfinite(w):
                        inv_w = snap_inv if use_snapshot_norm else (np.float32(1.0) / w)
                        rx = np.float32(out_re[idx] * inv_w)
                        ry = np.float32(out_im[idx] * inv_w)
                        if math.isfinite(rx) and math.isfinite(ry) and (thr_sq <= 0.0 or (rx * rx + ry * ry) > thr_sq):
                            out_re[idx] = rx
                            out_im[idx] = ry
                        else:
                            out_re[idx] = np.float32(0.0)
                            out_im[idx] = np.float32(0.0)
                    else:
                        out_re[idx] = np.float32(0.0)
                        out_im[idx] = np.float32(0.0)


def _dedisperse_and_rasterise_numpy(
    vis_3d: np.ndarray,
    wgt_3d: np.ndarray,
    uvw_3d: np.ndarray,
    delays: np.ndarray,
    sub_offsets: np.ndarray,
    sub_freqs_hz: np.ndarray,
    sub_delays: np.ndarray,
    uv_to_m: Optional[np.ndarray],
    m_active: int,
    sparse_output: bool,
    nt_out: int,
    grid_nu: int,
    nv: int,
    u_half: int,
    du: float,
    dv: float,
    pixsize_x: float,
    pixsize_y: float,
    min_uv_distance_m: float,
    min_valid_channels: int,
    collapse_channels: bool,
    exact_uvw: bool,
    mode_id: int,
    supp: int,
    deg: int,
    poly_coeffs: np.ndarray,
    lshift: float,
    mshift: float,
    nshift: float,
    do_shift: bool,
    flip_u: bool,
    flip_v: bool,
    flip_w: bool,
    use_snapshot_norm: bool,
    norm_div_mode: int,
    uv_threshold: float,
) -> np.ndarray:
    """Pure vectorised NumPy CPU implementation used when Numba is unavailable."""
    nbl, nchan, nt_in = vis_3d.shape
    nsub_eff = int(len(sub_freqs_hz))
    out_shape = (m_active, nt_out) if sparse_output else (nt_out, nv, u_half)
    if nt_out == 0 or nbl == 0 or nchan == 0 or (sparse_output and m_active == 0):
        return np.zeros(out_shape, dtype=np.complex64)

    valid_w = (wgt_3d > 0.0) & np.isfinite(wgt_3d) & np.isfinite(vis_3d.real) & np.isfinite(vis_3d.imag)
    if min_uv_distance_m > 0.0:
        uv_ok = (
            np.isfinite(uvw_3d[:, 0, :])
            & np.isfinite(uvw_3d[:, 1, :])
            & (np.hypot(uvw_3d[:, 0, :], uvw_3d[:, 1, :]) >= min_uv_distance_m)
        )
        valid_w &= uv_ok[:, None, :]

    wgt_eff = np.where(valid_w, wgt_3d, np.float32(0.0))
    vis_eff = np.where(valid_w, vis_3d, np.complex64(0.0 + 0.0j))

    raw_valid_chans = np.count_nonzero(np.any(wgt_eff[:, :, :nt_out] > 0.0, axis=0), axis=0)
    req_chans = min(min_valid_channels, nchan) if min_valid_channels > 0 else 1

    # Dedisperse visibility and weight streams onto [0, nt_out)
    t_grid = np.arange(nt_out, dtype=np.int64)
    vis_dedisp = np.zeros((nbl, nchan, nt_out), dtype=np.complex64)
    wgt_dedisp = np.zeros((nbl, nchan, nt_out), dtype=np.float32)
    for c in range(nchan):
        t_src = t_grid + int(delays[c])
        ok_t = (t_src >= 0) & (t_src < nt_in)
        if np.any(ok_t):
            vis_dedisp[:, c, ok_t] = vis_eff[:, c, t_src[ok_t]]
            wgt_dedisp[:, c, ok_t] = wgt_eff[:, c, t_src[ok_t]]

    dedisp_valid_chans = np.count_nonzero(np.any(wgt_dedisp > 0.0, axis=0), axis=0)
    if collapse_channels:
        snap_valid = (raw_valid_chans >= req_chans) & (dedisp_valid_chans >= 1)
    else:
        snap_valid = dedisp_valid_chans >= req_chans

    if not np.any(snap_valid):
        return np.zeros(out_shape, dtype=np.complex64)

    # Subband reduction
    is_collapsed = collapse_channels and (nsub_eff == 1)
    vw_sub = np.empty((nbl, nsub_eff, nt_out), dtype=np.complex64)
    w_sub = np.empty((nbl, nsub_eff, nt_out), dtype=np.float32)
    u_m_sub = np.empty((nbl, nsub_eff, nt_out), dtype=np.float64)
    v_m_sub = np.empty((nbl, nsub_eff, nt_out), dtype=np.float64)
    w_m_sub = np.empty((nbl, nsub_eff, nt_out), dtype=np.float64)

    for s in range(nsub_eff):
        c0 = int(sub_offsets[s])
        c1 = int(sub_offsets[s + 1])
        w_slice = wgt_dedisp[:, c0:c1, :].astype(np.float64)
        v_slice = vis_dedisp[:, c0:c1, :].astype(np.complex128)
        w_sub[:, s, :] = np.sum(w_slice, axis=1).astype(np.float32)
        vw_sub[:, s, :] = np.sum(v_slice * w_slice, axis=1).astype(np.complex64)

        if (not is_collapsed) and exact_uvw:
            ts = np.clip(t_grid + int(sub_delays[s]), 0, nt_in - 1)
            u_m_sub[:, s, :] = uvw_3d[:, 0, ts]
            v_m_sub[:, s, :] = uvw_3d[:, 1, ts]
            w_m_sub[:, s, :] = uvw_3d[:, 2, ts]
        else:
            u_m_sub[:, s, :] = uvw_3d[:, 0, :nt_out]
            v_m_sub[:, s, :] = uvw_3d[:, 1, :nt_out]
            w_m_sub[:, s, :] = uvw_3d[:, 2, :nt_out]

    snap_inv_arr = np.zeros(nt_out, dtype=np.float32)
    if use_snapshot_norm:
        nsub_norm = 1 if is_collapsed else max(1, nsub_eff)
        for t_i in range(nt_out):
            if not snap_valid[t_i]:
                continue
            w_t = w_sub[:, :, t_i]
            nval = int(np.count_nonzero(w_t > 0.0))
            if nval > 0:
                wmax = float(np.max(w_t))
                if wmax > 0.0:
                    if norm_div_mode == 1:
                        denom = float(np.sum(w_t[w_t > 0.0], dtype=np.float64))
                    elif norm_div_mode == 2:
                        nbl_eff = max(1.0, float(nval) / float(nsub_norm))
                        denom = wmax * nbl_eff
                    else:
                        denom = wmax
                    snap_inv_arr[t_i] = np.float32(1.0 / denom)

    freq_over_c = sub_freqs_hz[None, :, None] / C_LIGHT
    su = -1.0 if flip_u else 1.0
    sv = -1.0 if flip_v else 1.0
    sw = -1.0 if flip_w else 1.0

    u_lam_all = (u_m_sub * su) * freq_over_c
    v_lam_all = (v_m_sub * sv) * freq_over_c
    w_lam_all = (w_m_sub * sw) * freq_over_c
    u_f = u_lam_all / du
    v_f = v_lam_all / dv

    if mode_id == 2:
        valid = (
            (w_sub > 0.0)
            & snap_valid[None, None, :]
            & np.isfinite(u_lam_all)
            & np.isfinite(v_lam_all)
            & np.isfinite(w_lam_all)
        )
    else:
        valid = (
            (w_sub > 0.0)
            & snap_valid[None, None, :]
            & np.isfinite(u_f)
            & np.isfinite(v_f)
            & (np.abs(u_f) <= 1.0e15)
            & (np.abs(v_f) <= 1.0e15)
        )
    if not np.any(valid):
        return np.zeros(out_shape, dtype=np.complex64)

    t_idx_grid = np.broadcast_to(t_grid[None, None, :], (nbl, nsub_eff, nt_out))
    t_sel = t_idx_grid[valid]
    re_sel = vw_sub.real[valid]
    im_sel = vw_sub.imag[valid]
    w_sel = w_sub[valid]

    n_bins = int(np.prod(out_shape))
    accum_re = np.zeros(n_bins, dtype=np.float32)
    accum_im = np.zeros(n_bins, dtype=np.float32)
    accum_w = np.zeros(n_bins, dtype=np.float32)

    def _accumulate_bins(cu: np.ndarray, cv: np.ndarray, r_arr: np.ndarray, i_arr: np.ndarray, w_arr: np.ndarray, t_arr: np.ndarray) -> None:
        mask = (cu >= 0) & (cu < u_half) & (w_arr > 0.0)
        if not np.any(mask):
            return
        cu = cu[mask]
        cv = cv[mask]
        r_arr = r_arr[mask]
        i_arr = i_arr[mask]
        w_arr = w_arr[mask]
        t_arr = t_arr[mask]

        if uv_to_m is not None:
            m_arr = uv_to_m[cv, cu]
            m_ok = m_arr >= 0
            if not np.any(m_ok):
                return
            cu = cu[m_ok]
            cv = cv[m_ok]
            m_arr = m_arr[m_ok]
            r_arr = r_arr[m_ok]
            i_arr = i_arr[m_ok]
            w_arr = w_arr[m_ok]
            t_arr = t_arr[m_ok]
            if sparse_output:
                flat_bin = m_arr.astype(np.int64) * nt_out + t_arr
            else:
                flat_bin = (t_arr * nv + cv) * u_half + cu
        else:
            flat_bin = (t_arr * nv + cv) * u_half + cu

        accum_re[:] += np.bincount(flat_bin, weights=r_arr, minlength=n_bins).astype(np.float32)
        accum_im[:] += np.bincount(flat_bin, weights=i_arr, minlength=n_bins).astype(np.float32)
        accum_w[:] += np.bincount(flat_bin, weights=w_arr, minlength=n_bins).astype(np.float32)

    if mode_id == 0:
        u_sel = u_f[valid]
        v_sel = v_f[valid]
        u_cell = np.round(u_sel).astype(np.int64)
        v_cell = np.round(v_sel).astype(np.int64)
        flip = u_cell < 0
        u_cell = np.where(flip, -u_cell, u_cell)
        v_cell = np.where(flip, -v_cell, v_cell)
        im_use = np.where(flip, -im_sel, im_sel)
        v_idx = np.mod(v_cell, nv)
        _accumulate_bins(u_cell, v_idx, re_sel, im_use, w_sel, t_sel)
    elif mode_id == 1:
        u_sel = u_f[valid]
        v_sel = v_f[valid]
        flip = u_sel < 0.0
        uf = np.where(flip, -u_sel, u_sel)
        vf = np.where(flip, -v_sel, v_sel)
        im_use = np.where(flip, -im_sel, im_sel)

        u0 = np.floor(uf).astype(np.int64)
        v0 = np.floor(vf).astype(np.int64)
        au = (uf - u0.astype(np.float64)).astype(np.float32)
        av = (vf - v0.astype(np.float64)).astype(np.float32)

        v0w = np.mod(v0, nv)
        v1w = np.where(v0w + 1 < nv, v0w + 1, 0)
        corners = (
            (u0, v0w, (np.float32(1.0) - au) * (np.float32(1.0) - av)),
            (u0 + 1, v0w, au * (np.float32(1.0) - av)),
            (u0, v1w, (np.float32(1.0) - au) * av),
            (u0 + 1, v1w, au * av),
        )
        for cu, cv, cw in corners:
            _accumulate_bins(cu, cv, re_sel * cw, im_use * cw, w_sel * cw, t_sel)
    else:
        u_lam = u_lam_all[valid].copy()
        v_lam = v_lam_all[valid].copy()
        w_lam = w_lam_all[valid].copy()
        imflip = np.where(w_lam < 0.0, np.float32(-1.0), np.float32(1.0))
        neg_w = w_lam < 0.0
        u_lam = np.where(neg_w, -u_lam, u_lam)
        v_lam = np.where(neg_w, -v_lam, v_lam)
        w_lam = np.where(neg_w, -w_lam, w_lam)

        vr_arr = re_sel.astype(np.float32, copy=True)
        vi_arr = im_sel.astype(np.float32, copy=True)
        if do_shift:
            tmp = imflip.astype(np.float64) * (u_lam * lshift + v_lam * mshift + w_lam * nshift)
            ang = (2.0 * math.pi * (tmp - np.floor(tmp))).astype(np.float32)
            c_ang = np.cos(ang).astype(np.float32)
            s_ang = np.sin(ang).astype(np.float32)
            nvr = (vr_arr * c_ang - vi_arr * s_ang).astype(np.float32)
            nvi = (vr_arr * s_ang + vi_arr * c_ang).astype(np.float32)
            vr_arr = nvr
            vi_arr = nvi
        vi_arr = (vi_arr * imflip).astype(np.float32)

        ushift = float(supp) * (-0.5) + 1.0 + float(grid_nu)
        vshift = float(supp) * (-0.5) + 1.0 + float(nv)
        maxiu0 = (grid_nu + supp) - ((supp + 1) // 2)
        maxiv0 = (nv + supp) - ((supp + 1) // 2)

        u_sc = u_lam * pixsize_x
        u_sc = (u_sc - np.floor(u_sc)) * float(grid_nu)
        iu0 = np.minimum((u_sc + ushift).astype(np.int64) - grid_nu, maxiu0)
        ufrac = (u_sc - iu0.astype(np.float64)).astype(np.float32)

        v_sc = v_lam * pixsize_y
        v_sc = (v_sc - np.floor(v_sc)) * float(nv)
        iv0 = np.minimum((v_sc + vshift).astype(np.int64) - nv, maxiv0)
        vfrac = (v_sc - iv0.astype(np.float64)).astype(np.float32)

        x0 = np.float32(-2.0) * ufrac + np.float32(supp - 1)
        y0 = np.float32(-2.0) * vfrac + np.float32(supp - 1)
        x2 = (x0 * x0).astype(np.float32)
        y2 = (y0 * y0).astype(np.float32)
        lim = (supp + 1) >> 1

        n_pts = len(ufrac)
        ku_all = np.empty((supp, n_pts), dtype=np.float32)
        kv_all = np.empty((supp, n_pts), dtype=np.float32)
        for i in range(lim):
            tx = np.full(n_pts, poly_coeffs[i, 0], dtype=np.float32)
            tx2 = np.full(n_pts, poly_coeffs[i, 1], dtype=np.float32)
            ty = np.full(n_pts, poly_coeffs[i, 0], dtype=np.float32)
            ty2 = np.full(n_pts, poly_coeffs[i, 1], dtype=np.float32)
            for j in range(2, deg, 2):
                c_even = poly_coeffs[i, j]
                c_odd = poly_coeffs[i, j + 1]
                tx = (tx * x2 + c_even).astype(np.float32)
                ty = (ty * y2 + c_even).astype(np.float32)
                tx2 = (tx2 * x2 + c_odd).astype(np.float32)
                ty2 = (ty2 * y2 + c_odd).astype(np.float32)
            px = (tx * x0).astype(np.float32)
            py = (ty * y0).astype(np.float32)
            ku_all[i] = tx2 + px
            kv_all[i] = ty2 + py
            ku_all[supp - 1 - i] = tx2 - px
            kv_all[supp - 1 - i] = ty2 - py

        for cu_off in range(supp):
            iu = np.mod(iu0 + cu_off, grid_nu)
            xu = np.where(iu == 0, 0, grid_nu - iu)
            ku_val = np.float32(0.5) * ku_all[cu_off]
            vr_u = (vr_arr * ku_val).astype(np.float32)
            vi_u = (vi_arr * ku_val).astype(np.float32)
            w_u = (w_sel * ku_val).astype(np.float32)
            for cv_off in range(supp):
                iv = np.mod(iv0 + cv_off, nv)
                xv = np.where(iv == 0, 0, nv - iv)
                kv_val = kv_all[cv_off]
                kw = (w_u * kv_val).astype(np.float32)
                re_tap = (vr_u * kv_val).astype(np.float32)
                im_tap = (vi_u * kv_val).astype(np.float32)
                _accumulate_bins(iu, iv, re_tap, im_tap, kw, t_sel)
                _accumulate_bins(xu, xv, re_tap, -im_tap, kw, t_sel)

    out_re = accum_re.reshape(out_shape)
    out_im = accum_im.reshape(out_shape)
    out_w = accum_w.reshape(out_shape)

    pos_w = (out_w > 0.0) & np.isfinite(out_w)
    if use_snapshot_norm:
        if sparse_output:
            inv_w = np.where(pos_w, snap_inv_arr[None, :], np.float32(0.0))
        else:
            inv_w = np.where(pos_w, snap_inv_arr[:, None, None], np.float32(0.0))
    else:
        inv_w = np.where(pos_w, np.float32(1.0) / np.where(pos_w, out_w, np.float32(1.0)), np.float32(0.0))
    norm_re = out_re * inv_w
    norm_im = out_im * inv_w
    valid_out = pos_w & (inv_w > 0.0) & np.isfinite(norm_re) & np.isfinite(norm_im)
    if uv_threshold > 0.0:
        thr_sq = np.float32(uv_threshold * uv_threshold)
        valid_out &= (norm_re * norm_re + norm_im * norm_im) > thr_sq

    out = np.zeros(out_shape, dtype=np.complex64)
    out.real[valid_out] = norm_re[valid_out]
    out.imag[valid_out] = norm_im[valid_out]
    return out


def _dedisperse_and_wgridder_3d_cpu(
    vis_arr: np.ndarray,
    wgt_arr: np.ndarray,
    uvw_arr: np.ndarray,
    delays_host: np.ndarray,
    sub_offsets: np.ndarray,
    sub_freqs_host: np.ndarray,
    sub_delays_host: np.ndarray,
    uv_to_m_arr: Optional[np.ndarray],
    m_val: int,
    return_sparse: bool,
    eff_nt_out: int,
    eff_grid_nu: int,
    eff_nv: int,
    u_half: int,
    npix_x: int,
    npix_y: int,
    pixsize_x: float,
    pixsize_y: float,
    min_uv: float,
    min_valid_channels: int,
    collapse_channels: bool,
    exact_uvw: bool,
    supp: int,
    deg: int,
    ofactor: float,
    beta_param: float,
    e0: float,
    poly_coeffs: np.ndarray,
    lshift: float,
    mshift: float,
    nm1min: float,
    nm1max: float,
    nshift: float,
    do_shift: bool,
    flip_u: bool,
    flip_v: bool,
    flip_w: bool,
    divide_by_n: bool,
    use_snapshot_norm: bool,
    uv_threshold: float,
) -> np.ndarray:
    """
    Full 3D DUCC w-stacking CPU implementation matching ``ducc0.wgridder.vis2grid(..., do_wgridding=True)``
    to ``< 1e-6`` relative error.
    """
    nbl, nchan, nt_in = vis_arr.shape
    nsub_eff = int(len(sub_freqs_host))
    out_shape = (m_val, eff_nt_out) if return_sparse else (eff_nt_out, eff_nv, u_half)
    out = np.zeros(out_shape, dtype=np.complex64)
    if eff_nt_out == 0 or nbl == 0 or nchan == 0 or (return_sparse and m_val == 0):
        return out

    valid_w = (wgt_arr > 0.0) & np.isfinite(wgt_arr) & np.isfinite(vis_arr.real) & np.isfinite(vis_arr.imag)
    if min_uv > 0.0:
        uv_ok = (
            np.isfinite(uvw_arr[:, 0, :])
            & np.isfinite(uvw_arr[:, 1, :])
            & (np.hypot(uvw_arr[:, 0, :], uvw_arr[:, 1, :]) >= min_uv)
        )
        valid_w &= uv_ok[:, None, :]

    wgt_eff = np.where(valid_w, wgt_arr, np.float32(0.0))
    vis_eff = np.where(valid_w, vis_arr, np.complex64(0.0 + 0.0j))

    raw_valid_chans = np.count_nonzero(np.any(wgt_eff[:, :, :eff_nt_out] > 0.0, axis=0), axis=0)
    req_chans = min(min_valid_channels, nchan) if min_valid_channels > 0 else 1

    t_grid = np.arange(eff_nt_out, dtype=np.int64)
    vis_dedisp = np.zeros((nbl, nchan, eff_nt_out), dtype=np.complex64)
    wgt_dedisp = np.zeros((nbl, nchan, eff_nt_out), dtype=np.float32)
    for c in range(nchan):
        t_src = t_grid + int(delays_host[c])
        ok_t = (t_src >= 0) & (t_src < nt_in)
        if np.any(ok_t):
            vis_dedisp[:, c, ok_t] = vis_eff[:, c, t_src[ok_t]]
            wgt_dedisp[:, c, ok_t] = wgt_eff[:, c, t_src[ok_t]]

    dedisp_valid_chans = np.count_nonzero(np.any(wgt_dedisp > 0.0, axis=0), axis=0)
    if collapse_channels:
        snap_valid = (raw_valid_chans >= req_chans) & (dedisp_valid_chans >= 1)
    else:
        snap_valid = dedisp_valid_chans >= req_chans

    is_collapsed = collapse_channels and (nsub_eff == 1)
    su = -1.0 if flip_u else 1.0
    sv = -1.0 if flip_v else 1.0
    sw = -1.0 if flip_w else 1.0
    dw = 0.5 / float(ofactor) / max(abs(nm1max + nshift), abs(nm1min + nshift))
    xdw = 1.0 / dw

    cor_x, cor_wgtpsi = build_ducc_corfunc(supp, beta_param, e0)
    hnx = int(npix_x) // 2
    hny = int(npix_y) // 2
    ix_arr = np.arange(eff_grid_nu, dtype=np.int64)
    jx_arr = np.arange(eff_nv, dtype=np.int64)
    kx_arr = np.clip(np.where(ix_arr <= eff_grid_nu // 2, ix_arr, ix_arr - eff_grid_nu), -hnx, hnx)
    ky_arr = np.clip(np.where(jx_arr <= eff_nv // 2, jx_arr, jx_arr - eff_nv), -hny, hny)
    x_coord = lshift + kx_arr.astype(np.float64) * pixsize_x
    y_coord = mshift + ky_arr.astype(np.float64) * pixsize_y
    xsq = x_coord[:, None] ** 2
    ysq = y_coord[None, :] ** 2
    tmp_nm1 = 1.0 - xsq - ysq
    nm1_grid = np.where(
        tmp_nm1 >= 0.0,
        (-xsq - ysq) / (np.sqrt(np.maximum(tmp_nm1, 0.0)) + 1.0),
        -np.sqrt(np.maximum(-tmp_nm1, 0.0)) - 1.0,
    )
    cor_vals = eval_ducc_corfunc((nm1_grid + nshift) * dw, cor_x, cor_wgtpsi)
    if divide_by_n:
        cor_vals = np.where(tmp_nm1 >= 0.0, cor_vals / (nm1_grid + 1.0), 0.0)
    tfct_grid = (cor_vals / (float(eff_grid_nu) * float(eff_nv))).astype(np.float32)

    ushift = float(supp) * (-0.5) + 1.0 + float(eff_grid_nu)
    vshift = float(supp) * (-0.5) + 1.0 + float(eff_nv)
    maxiu0 = (eff_grid_nu + supp) - ((supp + 1) // 2)
    maxiv0 = (eff_nv + supp) - ((supp + 1) // 2)
    lim = (supp + 1) >> 1
    half_supp = supp >> 1
    hsupp = (supp + 1) // 2
    lmax = abs(lshift) + 0.5 * float(npix_x) * pixsize_x
    mmax = abs(mshift) + 0.5 * float(npix_y) * pixsize_y
    thr_sq = np.float32(uv_threshold * uv_threshold) if uv_threshold > 0.0 else np.float32(0.0)
    freq_over_c = sub_freqs_host / C_LIGHT

    for t in range(eff_nt_out):
        if not snap_valid[t]:
            continue

        vw_sub = np.empty((nbl, nsub_eff), dtype=np.complex64)
        w_sub = np.empty((nbl, nsub_eff), dtype=np.float32)
        u_m_sub = np.empty((nbl, nsub_eff), dtype=np.float64)
        v_m_sub = np.empty((nbl, nsub_eff), dtype=np.float64)
        w_m_sub = np.empty((nbl, nsub_eff), dtype=np.float64)

        for s in range(nsub_eff):
            c0 = int(sub_offsets[s])
            c1 = int(sub_offsets[s + 1])
            w_slice = wgt_dedisp[:, c0:c1, t].astype(np.float64)
            v_slice = vis_dedisp[:, c0:c1, t].astype(np.complex128)
            w_sub[:, s] = np.sum(w_slice, axis=1).astype(np.float32)
            vw_sub[:, s] = np.sum(v_slice * w_slice, axis=1).astype(np.complex64)
            if (not is_collapsed) and exact_uvw:
                ts = min(max(0, t + int(sub_delays_host[s])), nt_in - 1)
            else:
                ts = t
            u_m_sub[:, s] = uvw_arr[:, 0, ts]
            v_m_sub[:, s] = uvw_arr[:, 1, ts]
            w_m_sub[:, s] = uvw_arr[:, 2, ts]

        wmax = float(np.max(w_sub)) if w_sub.size > 0 else 0.0
        if wmax <= 0.0:
            continue
        wgt_norm = (w_sub / wmax).astype(np.float32)
        wgt_sum = float(np.sum(wgt_norm, dtype=np.float64))
        if wgt_sum <= 0.0:
            continue

        vis_scaled = (vw_sub / np.float32(wmax)).astype(np.complex64)
        mask = (wgt_norm > 0.0) & ((vis_scaled.real != 0.0) | (vis_scaled.imag != 0.0))
        if not np.any(mask):
            continue

        u_lam = ((u_m_sub * su) * freq_over_c[None, :])[mask]
        v_lam = ((v_m_sub * sv) * freq_over_c[None, :])[mask]
        w_lam = ((w_m_sub * sw) * freq_over_c[None, :])[mask]
        v_sel = vis_scaled[mask]

        imflip = np.where(w_lam < 0.0, np.float32(-1.0), np.float32(1.0))
        neg_w = w_lam < 0.0
        u_lam = np.where(neg_w, -u_lam, u_lam)
        v_lam = np.where(neg_w, -v_lam, v_lam)
        w_lam = np.where(neg_w, -w_lam, w_lam)

        wmin_d = float(np.min(w_lam))
        wmax_d = float(np.max(w_lam))
        nplanes = int((wmax_d - wmin_d) / dw + supp)
        wmin = (wmin_d + wmax_d) * 0.5 - 0.5 * (nplanes - 1) * dw
        wshift = dw - (0.5 * supp * dw) - wmin

        vr = v_sel.real.astype(np.float32, copy=True)
        vi = v_sel.imag.astype(np.float32, copy=True)
        if do_shift:
            tmp = imflip.astype(np.float64) * (u_lam * lshift + v_lam * mshift + w_lam * nshift)
            ang = (2.0 * math.pi * (tmp - np.floor(tmp))).astype(np.float32)
            c_ang = np.cos(ang).astype(np.float32)
            s_ang = np.sin(ang).astype(np.float32)
            nvr = (vr * c_ang - vi * s_ang).astype(np.float32)
            nvi = (vr * s_ang + vi * c_ang).astype(np.float32)
            vr = nvr
            vi = nvi
        vi = (vi * imflip).astype(np.float32)

        u_sc = u_lam * pixsize_x
        u_sc = (u_sc - np.floor(u_sc)) * float(eff_grid_nu)
        iu0 = np.minimum((u_sc + ushift).astype(np.int64) - eff_grid_nu, maxiu0)
        ufrac = (u_sc - iu0.astype(np.float64)).astype(np.float32)

        v_sc = v_lam * pixsize_y
        v_sc = (v_sc - np.floor(v_sc)) * float(eff_nv)
        iv0 = np.minimum((v_sc + vshift).astype(np.int64) - eff_nv, maxiv0)
        vfrac = (v_sc - iv0.astype(np.float64)).astype(np.float32)

        minplane = np.maximum(0, ((w_lam + wshift) * xdw).astype(np.int64))

        x0 = np.float32(-2.0) * ufrac + np.float32(supp - 1)
        y0 = np.float32(-2.0) * vfrac + np.float32(supp - 1)
        x2 = (x0 * x0).astype(np.float32)
        y2 = (y0 * y0).astype(np.float32)
        n_pts = len(ufrac)
        ku_base = np.empty((supp, n_pts), dtype=np.float32)
        kv_base = np.empty((supp, n_pts), dtype=np.float32)
        for i in range(lim):
            tx = np.full(n_pts, poly_coeffs[i, 0], dtype=np.float32)
            tx2 = np.full(n_pts, poly_coeffs[i, 1], dtype=np.float32)
            ty = np.full(n_pts, poly_coeffs[i, 0], dtype=np.float32)
            ty2 = np.full(n_pts, poly_coeffs[i, 1], dtype=np.float32)
            for j in range(2, deg, 2):
                c_even = poly_coeffs[i, j]
                c_odd = poly_coeffs[i, j + 1]
                tx = (tx * x2 + c_even).astype(np.float32)
                ty = (ty * y2 + c_even).astype(np.float32)
                tx2 = (tx2 * x2 + c_odd).astype(np.float32)
                ty2 = (ty2 * y2 + c_odd).astype(np.float32)
            px = (tx * x0).astype(np.float32)
            py = (ty * y0).astype(np.float32)
            ku_base[i] = tx2 + px
            kv_base[i] = ty2 + py
            ku_base[supp - 1 - i] = tx2 - px
            kv_base[supp - 1 - i] = ty2 - py

        rgrid = np.zeros((eff_grid_nu, eff_nv), dtype=np.float32)
        for p0 in range(nplanes):
            w0 = wmin + p0 * dw
            hit = (minplane <= p0) & ((minplane + supp) > p0)
            if not np.any(hit):
                continue
            nth = (p0 - minplane[hit]).astype(np.int64)
            z_in = (xdw * (w0 - w_lam[hit])).astype(np.float32)
            z0 = (z_in - nth.astype(np.float32)) * np.float32(2.0) + np.float32(supp - 1)
            flip_z = nth >= lim
            nth_eff = np.where(flip_z, supp - 1 - nth, nth)
            z0 = np.where(flip_z, -z0, z0)
            z2 = (z0 * z0).astype(np.float32)
            tz = poly_coeffs[nth_eff, 0].copy()
            tz2 = poly_coeffs[nth_eff, 1].copy()
            for j in range(2, deg, 2):
                tz = (tz * z2 + poly_coeffs[nth_eff, j]).astype(np.float32)
                tz2 = (tz2 * z2 + poly_coeffs[nth_eff, j + 1]).astype(np.float32)
            kw = (tz * z0 + tz2).astype(np.float32)

            plane_grid = np.zeros((eff_grid_nu, eff_nv), dtype=np.complex64)
            iu0_h = iu0[hit]
            iv0_h = iv0[hit]
            vr_h = (vr[hit] * kw).astype(np.float32)
            vi_h = (vi[hit] * kw).astype(np.float32)
            ku_h = ku_base[:, hit]
            kv_h = kv_base[:, hit]

            for cu_off in range(supp):
                iu = np.mod(iu0_h + cu_off, eff_grid_nu)
                vr_u = (vr_h * ku_h[cu_off]).astype(np.float32)
                vi_u = (vi_h * ku_h[cu_off]).astype(np.float32)
                for cv_off in range(supp):
                    iv = np.mod(iv0_h + cv_off, eff_nv)
                    kv_c = kv_h[cv_off]
                    np.add.at(plane_grid.real, (iu, iv), (vr_u * kv_c).astype(np.float32))
                    np.add.at(plane_grid.imag, (iu, iv), (vi_u * kv_c).astype(np.float32))

            img_c = np.fft.ifft2(plane_grid) * (eff_grid_nu * eff_nv)
            img_c = img_c.astype(np.complex64)
            phs = -w0 * (nm1_grid + nshift)
            ang = (2.0 * math.pi * (phs - np.floor(phs))).astype(np.float32)
            ang = np.where(tmp_nm1 > 0.0, ang, np.float32(0.0))
            c_scr = np.cos(ang).astype(np.float32)
            s_scr = np.sin(ang).astype(np.float32)
            rgrid += img_c.real * c_scr - img_c.imag * s_scr

        rgrid *= tfct_grid
        F = np.fft.fft2(rgrid).astype(np.complex64)
        fht = (F.real - F.imag).astype(np.float32)

        seed = np.zeros((eff_grid_nu, eff_nv), dtype=np.uint8)
        uc = np.mod(iu0 + half_supp, eff_grid_nu)
        vc = np.mod(iv0 + half_supp, eff_nv)
        xuc = np.where(uc == 0, 0, eff_grid_nu - uc)
        xvc = np.where(vc == 0, 0, eff_nv - vc)
        seed[uc, vc] = 1
        seed[xuc, xvc] = 1

        du_f = min(eff_grid_nu // 2, int(math.ceil(wmax_d * lmax * eff_grid_nu * pixsize_x)) + hsupp + 3)
        dv_f = min(eff_nv // 2, int(math.ceil(wmax_d * mmax * eff_nv * pixsize_y)) + hsupp + 3)
        tmp_mask = np.zeros((eff_grid_nu, eff_nv), dtype=np.uint8)
        for dv_i in range(-dv_f, dv_f + 1):
            tmp_mask |= np.roll(seed, dv_i, axis=1)
        dilated = np.zeros((eff_grid_nu, eff_nv), dtype=np.uint8)
        for du_i in range(-du_f, du_f + 1):
            dilated |= np.roll(tmp_mask, du_i, axis=0)
        fht[dilated == 0] = 0.0

        u_idx_hp = np.arange(u_half, dtype=np.int64)
        xu_hp = np.where(u_idx_hp == 0, 0, eff_grid_nu - u_idx_hp)
        v_idx_hp = np.arange(eff_nv, dtype=np.int64)
        xv_hp = np.where(v_idx_hp == 0, 0, eff_nv - v_idx_hp)

        a = fht[u_idx_hp[:, None], v_idx_hp[None, :]]
        b = fht[xu_hp[:, None], xv_hp[None, :]]
        snap_scale = np.float32(1.0 / wgt_sum) if (use_snapshot_norm and divide_by_n) else np.float32(1.0)
        hp_u_v = np.empty((u_half, eff_nv), dtype=np.complex64)
        hp_u_v.real = 0.5 * (a + b) * snap_scale
        hp_u_v.imag = 0.5 * (b - a) * snap_scale
        hp_v_u = hp_u_v.T  # (nv, u_half)

        if thr_sq > 0.0:
            keep = (hp_v_u.real * hp_v_u.real + hp_v_u.imag * hp_v_u.imag) > thr_sq
            hp_v_u = np.where(keep, hp_v_u, np.complex64(0.0 + 0.0j))

        if return_sparse and uv_to_m_arr is not None:
            active_mask = uv_to_m_arr >= 0
            m_ids = uv_to_m_arr[active_mask]
            out[m_ids, t] = hp_v_u[active_mask]
        elif uv_to_m_arr is not None:
            out[t] = np.where(uv_to_m_arr >= 0, hp_v_u, np.complex64(0.0 + 0.0j))
        else:
            out[t] = hp_v_u

    return out


def _dedisperse_and_wgridder_3d_gpu(
    d_vis: Any,
    d_wgt: Any,
    d_uvw: Any,
    d_delays: Any,
    d_raw_valid: Any,
    d_dedisp_valid: Any,
    sub_offsets_host: np.ndarray,
    sub_freqs_host: np.ndarray,
    sub_delays_host: np.ndarray,
    d_uv_to_m: Optional[Any],
    m_val: int,
    return_sparse: bool,
    eff_nt_out: int,
    eff_grid_nu: int,
    eff_nv: int,
    u_half: int,
    npix_x: int,
    npix_y: int,
    pixsize_x: float,
    pixsize_y: float,
    min_uv: float,
    min_valid_channels: int,
    collapse_channels: bool,
    exact_uvw: bool,
    supp: int,
    deg: int,
    ofactor: float,
    beta_param: float,
    e0: float,
    d_poly_coeffs: Any,
    lshift: float,
    mshift: float,
    nm1min: float,
    nm1max: float,
    nshift: float,
    do_shift: bool,
    flip_u: bool,
    flip_v: bool,
    flip_w: bool,
    divide_by_n: bool,
    use_snapshot_norm: bool,
    uv_threshold: float,
    return_dirty: bool = False,
    d_cfu: Optional[Any] = None,
    d_cfv: Optional[Any] = None,
) -> Any:
    """
    Batched DUCC w-gridding CUDA implementation matching
    ``ducc0.wgridder.vis2grid(..., do_wgridding=True)`` (and ``vis2dirty`` when
    ``return_dirty=True``) to ``< 1e-5`` relative error without Python per-timestamp
    or per-channel loops.
    """
    nbl, nchan, nt_in = (int(d_vis.shape[0]), int(d_vis.shape[1]), int(d_vis.shape[2]))
    nsub_eff = int(len(sub_freqs_host))
    if return_dirty:
        d_out = cp.zeros((eff_nt_out, int(npix_y), int(npix_x)), dtype=cp.float32)
    else:
        out_shape = (m_val, eff_nt_out) if return_sparse else (eff_nt_out, eff_nv, u_half)
        d_out = cp.zeros(out_shape, dtype=cp.complex64)
    if eff_nt_out == 0 or nbl == 0 or nchan == 0 or ((not return_dirty) and return_sparse and m_val == 0):
        return d_out

    mod = _get_module()
    meta_kernel = mod.get_function("compute_w3d_batch_meta_kernel")
    splat_batch_kernel = mod.get_function("dedisperse_and_wgridder_3d_batch_splat_kernel")
    wscreen_corr_kernel = mod.get_function("ducc_wscreen_and_corr_batch_kernel")
    dilate_v_batch_kernel = mod.get_function("ducc_fresnel_dilate_v_batch_kernel")
    extract_hp_batch_kernel = mod.get_function("ducc_extract_hp_batch_kernel")

    cor_x_host, cor_wgtpsi_host = build_ducc_corfunc(supp, beta_param, e0)
    d_cor_x = cp.asarray(cor_x_host, dtype=cp.float64)
    d_cor_wgtpsi = cp.asarray(cor_wgtpsi_host, dtype=cp.float64)
    n_cor = int(len(cor_x_host))

    dw = 0.5 / float(ofactor) / max(abs(nm1max + nshift), abs(nm1min + nshift))
    xdw = 1.0 / dw
    hsupp = (supp + 1) // 2
    lmax = abs(lshift) + 0.5 * float(npix_x) * pixsize_x
    mmax = abs(mshift) + 0.5 * float(npix_y) * pixsize_y

    d_sub_offsets = cp.asarray(sub_offsets_host, dtype=cp.int32)
    d_sub_freqs = cp.asarray(sub_freqs_host, dtype=cp.float64)
    d_sub_delays = cp.asarray(sub_delays_host, dtype=cp.int32)

    # 1. Compute per-snapshot wmax, normalised weight sum, and |w_lam| extrema across the full chunk in one launch
    d_wmax = cp.empty(eff_nt_out, dtype=cp.float32)
    d_wsum_norm = cp.empty(eff_nt_out, dtype=cp.float32)
    d_wmin_abs = cp.empty(eff_nt_out, dtype=cp.float64)
    d_wmax_abs = cp.empty(eff_nt_out, dtype=cp.float64)
    meta_kernel(
        (eff_nt_out, 1, 1),
        (256, 1, 1),
        (
            d_vis,
            d_wgt,
            d_uvw,
            d_delays,
            d_sub_offsets,
            d_sub_freqs,
            d_sub_delays,
            d_raw_valid,
            d_dedisp_valid,
            d_wmax,
            d_wsum_norm,
            d_wmin_abs,
            d_wmax_abs,
            np.int32(0),
            np.int32(eff_nt_out),
            np.int32(nbl),
            np.int32(nchan),
            np.int32(nsub_eff),
            np.int32(nt_in),
            np.float64(min_uv),
            np.int32(min_valid_channels),
            np.int32(1 if collapse_channels else 0),
            np.int32(1 if exact_uvw else 0),
            np.int32(1 if flip_w else 0),
        ),
    )

    wmax_host = cp.asnumpy(d_wmax)
    wsum_norm_host = cp.asnumpy(d_wsum_norm)
    wmin_host = cp.asnumpy(d_wmin_abs)
    wmax_abs_host = cp.asnumpy(d_wmax_abs)

    # Size batch_nt dynamically from available VRAM (~25% free VRAM capped at 2.0 GB)
    valid_snaps = (wmax_host > 0.0) & (wsum_norm_host > 0.0) & (wmax_abs_host >= 0.0)
    if not np.any(valid_snaps):
        return d_out

    # Estimate typical nplanes from global chunk w-span for buffer sizing
    global_w_span = float(np.max(wmax_abs_host[valid_snaps]) - np.min(wmin_host[valid_snaps]))
    est_nplanes = max(int(supp), int(global_w_span / dw + supp) + 1)
    plane_bytes = int(eff_grid_nu) * int(eff_nv) * 8
    per_snap_bytes = max(1, (est_nplanes * 2 + 2) * plane_bytes)
    try:
        free_vram, _ = cp.cuda.Device().mem_info
        vram_budget = min(2 * 1024**3, max(256 * 1024**2, int(free_vram * 0.25)))
    except Exception:
        vram_budget = 1024**3
    max_batch_nt = max(1, min(64, int(eff_nt_out), int(vram_budget // per_snap_bytes)))

    gx_splat = _ceil_div(nsub_eff, 32)
    gy_splat = min(_MAX_GRID_Y, _ceil_div(nbl, 8))
    gx_grid = _ceil_div(eff_nv, 32)
    gy_grid = _ceil_div(eff_grid_nu, 8)
    gx_hp = _ceil_div(u_half, 32)
    gy_hp = _ceil_div(eff_nv, 8)

    d_uv_to_m_ptr: Any = d_uv_to_m if d_uv_to_m is not None else 0
    sparse_flag = np.int32(1 if return_sparse else 0)
    d_cfu_ptr: Any = d_cfu if d_cfu is not None else 0
    d_cfv_ptr: Any = d_cfv if d_cfv is not None else 0

    # Reusable per-batch buffers (allocated/grown on demand)
    d_plane_buf = None
    d_rgrid_buf = None
    d_seed_buf = None
    d_tmp_mask_buf = None

    for t0 in range(0, eff_nt_out, max_batch_nt):
        b_nt = min(max_batch_nt, eff_nt_out - t0)
        b_valid = valid_snaps[t0 : t0 + b_nt]
        if not np.any(b_valid):
            continue

        wmin_d = float(np.min(wmin_host[t0 : t0 + b_nt][b_valid]))
        wmax_d = float(np.max(wmax_abs_host[t0 : t0 + b_nt][b_valid]))
        nplanes = max(int(supp), int((wmax_d - wmin_d) / dw + supp))
        wmin = (wmin_d + wmax_d) * 0.5 - 0.5 * (nplanes - 1) * dw
        wshift = dw - (0.5 * supp * dw) - wmin

        req_plane_elems = b_nt * nplanes * eff_grid_nu * eff_nv
        if d_plane_buf is None or d_plane_buf.size < req_plane_elems:
            d_plane_buf = cp.empty(req_plane_elems, dtype=cp.complex64)
        d_plane_grid = d_plane_buf[:req_plane_elems].reshape((b_nt, nplanes, eff_grid_nu, eff_nv))
        d_plane_grid.fill(0)

        need_fresnel = not return_dirty
        if need_fresnel:
            req_grid_elems = b_nt * eff_grid_nu * eff_nv
            if d_rgrid_buf is None or d_rgrid_buf.size < req_grid_elems:
                d_rgrid_buf = cp.empty(req_grid_elems, dtype=cp.float32)
                d_seed_buf = cp.empty(req_grid_elems, dtype=cp.uint8)
                d_tmp_mask_buf = cp.empty(req_grid_elems, dtype=cp.uint8)
            d_rgrid = d_rgrid_buf[:req_grid_elems].reshape((b_nt, eff_nv, eff_grid_nu))
            d_seed = d_seed_buf[:req_grid_elems].reshape((b_nt, eff_grid_nu, eff_nv))
            d_tmp_mask = d_tmp_mask_buf[:req_grid_elems].reshape((b_nt, eff_grid_nu, eff_nv))
            d_seed.fill(0)
            d_seed_ptr: Any = d_seed
            d_rgrid_ptr: Any = d_rgrid
            d_dirty_ptr: Any = 0
        else:
            d_rgrid = None
            d_seed = None
            d_tmp_mask = None
            d_seed_ptr = 0
            d_rgrid_ptr = 0
            d_dirty_ptr = d_out

        # 2. Batched (u, v, w) w-gridding splatting across all b_nt snapshots and all supp w-planes
        splat_batch_kernel(
            (gx_splat, gy_splat, b_nt),
            (32, 8, 1),
            (
                d_vis,
                d_wgt,
                d_uvw,
                d_delays,
                d_sub_offsets,
                d_sub_freqs,
                d_sub_delays,
                d_wmax[t0 : t0 + b_nt],
                d_poly_coeffs,
                d_plane_grid,
                d_seed_ptr,
                np.int32(t0),
                np.int32(b_nt),
                np.int32(nbl),
                np.int32(nchan),
                np.int32(nsub_eff),
                np.int32(nt_in),
                np.int32(nplanes),
                np.int32(eff_grid_nu),
                np.int32(eff_nv),
                np.float64(pixsize_x),
                np.float64(pixsize_y),
                np.float64(min_uv),
                np.int32(1 if collapse_channels else 0),
                np.int32(1 if exact_uvw else 0),
                np.int32(supp),
                np.int32(deg),
                np.float64(lshift),
                np.float64(mshift),
                np.float64(nshift),
                np.int32(1 if do_shift else 0),
                np.int32(1 if flip_u else 0),
                np.int32(1 if flip_v else 0),
                np.int32(1 if flip_w else 0),
                np.float64(wmin),
                np.float64(dw),
                np.float64(xdw),
                np.float64(wshift),
            ),
        )

        # 3. Batched 2D backward FFT across (b_nt * nplanes) planes (cuFFT)
        d_plane_ifft = cp.ascontiguousarray(
            cp.fft.ifft2(d_plane_grid, axes=(-2, -1)), dtype=cp.complex64
        )

        # 4. Fused batched w-screen accumulation + 1/(cor_w * n) correction
        wscreen_corr_kernel(
            (gx_grid, gy_grid, b_nt),
            (32, 8, 1),
            (
                d_plane_ifft,
                d_wsum_norm[t0 : t0 + b_nt],
                d_cor_x,
                d_cor_wgtpsi,
                d_cfu_ptr,
                d_cfv_ptr,
                d_rgrid_ptr,
                d_dirty_ptr,
                np.int32(t0),
                np.int32(b_nt),
                np.int32(eff_nt_out),
                np.int32(nplanes),
                np.int32(n_cor),
                np.int32(eff_grid_nu),
                np.int32(eff_nv),
                np.int32(npix_x),
                np.int32(npix_y),
                np.float64(pixsize_x),
                np.float64(pixsize_y),
                np.float64(lshift),
                np.float64(mshift),
                np.float64(nshift),
                np.float64(wmin),
                np.float64(dw),
                np.int32(1 if divide_by_n else 0),
                np.int32(1 if use_snapshot_norm else 0),
            ),
        )
        del d_plane_ifft

        if return_dirty:
            continue

        # 5. Batched 2D real-to-complex forward FFT -> Hermitian half-plane (b_nt, nv, u_half)
        d_rfft_hp = cp.ascontiguousarray(
            cp.fft.rfft2(d_rgrid, axes=(-2, -1)), dtype=cp.complex64
        )

        # 6. Batched Fresnel mask dilation & half-plane / sparse extraction
        du_f = min(eff_grid_nu // 2, int(math.ceil(wmax_d * lmax * eff_grid_nu * pixsize_x)) + hsupp + 3)
        dv_f = min(eff_nv // 2, int(math.ceil(wmax_d * mmax * eff_nv * pixsize_y)) + hsupp + 3)
        dilate_v_batch_kernel(
            (gx_grid, gy_grid, b_nt),
            (32, 8, 1),
            (
                d_seed,
                d_tmp_mask,
                np.int32(b_nt),
                np.int32(eff_grid_nu),
                np.int32(eff_nv),
                np.int32(dv_f),
            ),
        )
        extract_hp_batch_kernel(
            (gx_hp, gy_hp, b_nt),
            (32, 8, 1),
            (
                d_rfft_hp,
                d_tmp_mask,
                d_uv_to_m_ptr,
                d_out,
                np.int32(t0),
                np.int32(b_nt),
                np.int32(eff_nt_out),
                np.int32(eff_grid_nu),
                np.int32(eff_nv),
                np.int32(u_half),
                np.int32(du_f),
                np.float32(uv_threshold),
                sparse_flag,
            ),
        )
        del d_rfft_hp

    return d_out


def dedisperse_and_rasterise_chunk_cpu(
    vis_3d: np.ndarray,
    wgt_3d: np.ndarray,
    uvw_3d: np.ndarray,
    freqs_hz: np.ndarray,
    delays: Optional[np.ndarray] = None,
    *,
    nt_out: Optional[int] = None,
    dm: float = 0.0,
    dt: Optional[float] = None,
    align_to: str = "fmax",
    collapse_channels: bool = False,
    nsubbands: int = 1,
    exact_uvw: bool = True,
    npix_x: int = 384,
    npix_y: int = 384,
    pixsize_arcsec: Optional[float] = None,
    pix_rad: Optional[float] = None,
    grid_nu: Optional[int] = None,
    nv: Optional[int] = None,
    mode: str = "nearest",
    epsilon: float = 1e-5,
    do_wgridding: bool = True,
    sigma_min: float = 1.1,
    sigma_max: float = 2.6,
    center_x: float = 0.0,
    center_y: float = 0.0,
    allow_nshift: bool = True,
    apply_w_phase: bool = True,
    flip_u: bool = False,
    flip_v: bool = True,
    flip_w: bool = False,
    divide_by_n: bool = True,
    normalise_mode: Optional[str] = None,
    oversample: Optional[bool] = None,
    supp: Optional[int] = None,
    min_valid_channels: int = 24,
    min_uv_distance_m: Optional[float] = None,
    uv_threshold: float = 0.0,
    uv_to_m: Optional[np.ndarray] = None,
    m_active: Optional[int] = None,
    return_sparse: bool = False,
    flat_indices: Optional[np.ndarray] = None,
    use_numba: bool = True,
) -> np.ndarray:
    """
    CPU fallback for fused visibility dedispersion and direct-to-grid Hermitian
    half-plane rasterisation (supporting ``mode="nearest"``/``"pillbox"``,
    ``mode="bilinear"``, and ``mode="wgridder"``).

    Mathematical operations, rounding (IEEE-754 half-to-even), Hermitian folding,
    DUCC piecewise Chebyshev polynomial evaluation, $w$-phase preconditioning,
    subband reduction, valid-channel tracking, and weight normalisation match
    :func:`dedisperse_and_rasterise_chunk_gpu` to within ``< 1e-6`` relative error.
    """
    vis_arr = np.ascontiguousarray(vis_3d, dtype=np.complex64)
    wgt_arr = np.ascontiguousarray(wgt_3d, dtype=np.float32)
    uvw_arr = np.ascontiguousarray(uvw_3d, dtype=np.float64)

    if vis_arr.ndim != 3:
        raise ValueError(f"vis_3d must be 3D (nbl, nchan, nt_in); got shape {vis_arr.shape}.")
    nbl, nchan, nt_in = vis_arr.shape
    if wgt_arr.shape != vis_arr.shape:
        raise ValueError(f"wgt_3d shape {wgt_arr.shape} must match vis_3d {vis_arr.shape}.")
    if uvw_arr.shape != (nbl, 3, nt_in):
        raise ValueError(f"uvw_3d shape {uvw_arr.shape} must match ({nbl}, 3, {nt_in}).")

    eff_nt_out = nt_in if nt_out is None else int(nt_out)
    if eff_nt_out < 0 or eff_nt_out > nt_in:
        raise ValueError(f"nt_out ({eff_nt_out}) must satisfy 0 <= nt_out <= nt_in ({nt_in}).")

    mode_id = _normalise_mode(mode)
    geom = compute_raster_grid_geometry(
        npix_x=npix_x,
        npix_y=npix_y,
        pix_rad=pix_rad,
        pixsize_arcsec=pixsize_arcsec,
        grid_nu=grid_nu,
        nv=nv,
        mode=mode,
        epsilon=epsilon,
        do_wgridding=do_wgridding,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        oversample=oversample,
    )
    eff_grid_nu = int(geom["grid_nu"])
    eff_nv = int(geom["nv"])
    u_half = int(geom["u_half"])
    eff_pix_rad = float(geom["pix_rad"])
    du = float(geom["du"])
    dv = float(geom["dv"])

    _, delays_host, sub_offsets, sub_freqs_host, sub_delays_host, _ = _resolve_delays_and_subbands(
        freqs_hz=freqs_hz,
        delays=delays,
        dm=dm,
        dt=dt,
        align_to=align_to,
        collapse_channels=collapse_channels,
        nsubbands=nsubbands,
    )
    min_uv = 0.0 if min_uv_distance_m is None else float(min_uv_distance_m)
    thr = float(uv_threshold)

    uv_to_m_arr, m_val = _resolve_uv_to_m_and_m_active(
        uv_to_m=uv_to_m,
        flat_indices=flat_indices,
        nv=eff_nv,
        u_half=u_half,
        m_active=m_active,
        return_sparse=return_sparse,
        target_device="cpu",
    )

    out_shape = (m_val, eff_nt_out) if return_sparse else (eff_nt_out, eff_nv, u_half)
    if eff_nt_out == 0 or nbl == 0 or nchan == 0 or (return_sparse and m_val == 0):
        return np.zeros(out_shape, dtype=np.complex64)

    use_snapshot_norm, norm_div_mode = _resolve_normalise_mode(mode_id, normalise_mode)
    eff_norm_div_mode = int(norm_div_mode) if bool(divide_by_n) else 0
    eff_divide_by_n = bool(divide_by_n) and (eff_norm_div_mode != 0)

    if mode_id == 2:
        kpar = select_ducc_kernel_params(
            epsilon=float(epsilon),
            do_wgridding=bool(do_wgridding),
            sigma_min=float(sigma_min),
            sigma_max=float(sigma_max),
            supp=supp,
        )
        eff_supp = int(kpar["W"])
        eff_deg = int(kpar["deg"])
        eff_ofactor = float(kpar["ofactor"])
        eff_beta = float(kpar["beta"])
        eff_e0 = float(kpar["e0"])
        poly_coeffs = build_ducc_polynomial_coeffs(eff_supp, eff_beta, eff_e0)
        wpar = compute_ducc_w_params(
            npix_x=int(npix_x),
            npix_y=int(npix_y),
            pixsize_x=eff_pix_rad,
            pixsize_y=eff_pix_rad,
            center_x=float(center_x),
            center_y=float(center_y),
            allow_nshift=bool(allow_nshift),
            apply_w_phase=bool(apply_w_phase),
            do_wgridding=bool(do_wgridding),
        )
        lshift = float(wpar["lshift"])
        mshift = float(wpar["mshift"])
        nm1min = float(wpar["nm1min"])
        nm1max = float(wpar["nm1max"])
        nshift = float(wpar["nshift"])
        do_shift = bool(wpar["do_shift"])

        if do_wgridding:
            return _dedisperse_and_wgridder_3d_cpu(
                vis_arr=vis_arr,
                wgt_arr=wgt_arr,
                uvw_arr=uvw_arr,
                delays_host=delays_host,
                sub_offsets=sub_offsets,
                sub_freqs_host=sub_freqs_host,
                sub_delays_host=sub_delays_host,
                uv_to_m_arr=uv_to_m_arr,
                m_val=m_val,
                return_sparse=bool(return_sparse),
                eff_nt_out=eff_nt_out,
                eff_grid_nu=eff_grid_nu,
                eff_nv=eff_nv,
                u_half=u_half,
                npix_x=int(npix_x),
                npix_y=int(npix_y),
                pixsize_x=eff_pix_rad,
                pixsize_y=eff_pix_rad,
                min_uv=min_uv,
                min_valid_channels=int(min_valid_channels),
                collapse_channels=bool(collapse_channels),
                exact_uvw=bool(exact_uvw),
                supp=eff_supp,
                deg=eff_deg,
                ofactor=eff_ofactor,
                beta_param=eff_beta,
                e0=eff_e0,
                poly_coeffs=poly_coeffs,
                lshift=lshift,
                mshift=mshift,
                nm1min=nm1min,
                nm1max=nm1max,
                nshift=nshift,
                do_shift=do_shift,
                flip_u=bool(flip_u),
                flip_v=bool(flip_v),
                flip_w=bool(flip_w),
                divide_by_n=eff_divide_by_n,
                use_snapshot_norm=use_snapshot_norm,
                uv_threshold=thr,
            )
    else:
        eff_supp = 4
        eff_deg = 7
        poly_coeffs = np.zeros((2, 8), dtype=np.float32)
        lshift = 0.0
        mshift = 0.0
        nshift = 0.0
        do_shift = False

    if use_numba and HAS_NUMBA:
        n_total = int(np.prod(out_shape))
        out_re_flat = np.zeros(n_total, dtype=np.float32)
        out_im_flat = np.zeros(n_total, dtype=np.float32)
        out_w_flat = np.zeros(n_total, dtype=np.float32)
        has_lookup = uv_to_m_arr is not None
        dummy_lookup = np.empty((1, 1), dtype=np.int32) if not has_lookup else uv_to_m_arr

        _rasterise_numba_kernel(
            vis_arr,
            wgt_arr,
            uvw_arr,
            delays_host,
            sub_offsets,
            sub_freqs_host,
            sub_delays_host,
            dummy_lookup,
            has_lookup,
            bool(return_sparse),
            m_val,
            eff_nt_out,
            eff_grid_nu,
            eff_nv,
            u_half,
            du,
            dv,
            eff_pix_rad,
            eff_pix_rad,
            min_uv,
            int(min_valid_channels),
            bool(collapse_channels),
            bool(exact_uvw),
            mode_id,
            eff_supp,
            eff_deg,
            poly_coeffs,
            lshift,
            mshift,
            nshift,
            do_shift,
            bool(flip_u),
            bool(flip_v),
            bool(flip_w),
            use_snapshot_norm,
            eff_norm_div_mode,
            thr,
            out_re_flat,
            out_im_flat,
            out_w_flat,
        )
        out = np.empty(out_shape, dtype=np.complex64)
        out.real[:] = out_re_flat.reshape(out_shape)
        out.imag[:] = out_im_flat.reshape(out_shape)
        return out

    return _dedisperse_and_rasterise_numpy(
        vis_3d=vis_arr,
        wgt_3d=wgt_arr,
        uvw_3d=uvw_arr,
        delays=delays_host,
        sub_offsets=sub_offsets,
        sub_freqs_hz=sub_freqs_host,
        sub_delays=sub_delays_host,
        uv_to_m=uv_to_m_arr,
        m_active=m_val,
        sparse_output=bool(return_sparse),
        nt_out=eff_nt_out,
        grid_nu=eff_grid_nu,
        nv=eff_nv,
        u_half=u_half,
        du=du,
        dv=dv,
        pixsize_x=eff_pix_rad,
        pixsize_y=eff_pix_rad,
        min_uv_distance_m=min_uv,
        min_valid_channels=int(min_valid_channels),
        collapse_channels=bool(collapse_channels),
        exact_uvw=bool(exact_uvw),
        mode_id=mode_id,
        supp=eff_supp,
        deg=eff_deg,
        poly_coeffs=poly_coeffs,
        lshift=lshift,
        mshift=mshift,
        nshift=nshift,
        do_shift=do_shift,
        flip_u=bool(flip_u),
        flip_v=bool(flip_v),
        flip_w=bool(flip_w),
        use_snapshot_norm=use_snapshot_norm,
        norm_div_mode=eff_norm_div_mode,
        uv_threshold=thr,
    )


# =============================================================================
# GPU Dedispersion + Rasterisation Engine
# =============================================================================

def dedisperse_and_rasterise_chunk_gpu(
    vis_3d: Any,
    wgt_3d: Any,
    uvw_3d: Any,
    freqs_hz: Any,
    delays: Optional[Any] = None,
    *,
    nt_out: Optional[int] = None,
    dm: float = 0.0,
    dt: Optional[float] = None,
    align_to: str = "fmax",
    collapse_channels: bool = False,
    nsubbands: int = 1,
    exact_uvw: bool = True,
    npix_x: int = 384,
    npix_y: int = 384,
    pixsize_arcsec: Optional[float] = None,
    pix_rad: Optional[float] = None,
    grid_nu: Optional[int] = None,
    nv: Optional[int] = None,
    mode: str = "nearest",
    epsilon: float = 1e-5,
    do_wgridding: bool = True,
    sigma_min: float = 1.1,
    sigma_max: float = 2.6,
    center_x: float = 0.0,
    center_y: float = 0.0,
    allow_nshift: bool = True,
    apply_w_phase: bool = True,
    flip_u: bool = False,
    flip_v: bool = True,
    flip_w: bool = False,
    divide_by_n: bool = True,
    normalise_mode: Optional[str] = None,
    oversample: Optional[bool] = None,
    supp: Optional[int] = None,
    min_valid_channels: int = 24,
    min_uv_distance_m: Optional[float] = None,
    uv_threshold: float = 0.0,
    uv_to_m: Optional[Any] = None,
    m_active: Optional[int] = None,
    return_sparse: bool = False,
    flat_indices: Optional[Any] = None,
    return_host: bool = True,
    return_dirty: bool = False,
    d_cfu: Optional[Any] = None,
    d_cfv: Optional[Any] = None,
) -> Any:
    """
    CUDA-accelerated fused visibility dedispersion and direct-to-grid Hermitian
    half-plane rasterisation (supporting ``mode="nearest"``/``"pillbox"``,
    ``mode="bilinear"``, and ``mode="wgridder"``).

    Inputs may be NumPy arrays or CuPy device arrays. Output is returned either
    as a dense ``(nt_out, nv, u_half)`` ``complex64`` grid (ready for
    ``fastducc.ragged_gpu.pack_uv_chunk_to_ragged_gpu``) or, when
    ``return_sparse=True``, as a compact ``(M, nt_out)`` ``complex64`` matrix
    (ready for ``fastducc.ragged_gpu.pack_chunk_to_ragged_gpu``).
    """
    _require_cuda()
    d_vis = cp.ascontiguousarray(cp.asarray(vis_3d), dtype=cp.complex64)
    d_wgt = cp.ascontiguousarray(cp.asarray(wgt_3d), dtype=cp.float32)
    d_uvw = cp.ascontiguousarray(cp.asarray(uvw_3d), dtype=cp.float64)

    if d_vis.ndim != 3:
        raise ValueError(f"vis_3d must be 3D (nbl, nchan, nt_in); got shape {d_vis.shape}.")
    nbl, nchan, nt_in = (int(d_vis.shape[0]), int(d_vis.shape[1]), int(d_vis.shape[2]))
    if d_wgt.shape != d_vis.shape:
        raise ValueError(f"wgt_3d shape {d_wgt.shape} must match vis_3d {d_vis.shape}.")
    if d_uvw.shape != (nbl, 3, nt_in):
        raise ValueError(f"uvw_3d shape {d_uvw.shape} must match ({nbl}, 3, {nt_in}).")

    eff_nt_out = nt_in if nt_out is None else int(nt_out)
    if eff_nt_out < 0 or eff_nt_out > nt_in:
        raise ValueError(f"nt_out ({eff_nt_out}) must satisfy 0 <= nt_out <= nt_in ({nt_in}).")

    mode_id = _normalise_mode(mode)
    geom = compute_raster_grid_geometry(
        npix_x=npix_x,
        npix_y=npix_y,
        pix_rad=pix_rad,
        pixsize_arcsec=pixsize_arcsec,
        grid_nu=grid_nu,
        nv=nv,
        mode=mode,
        epsilon=epsilon,
        do_wgridding=do_wgridding,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        oversample=oversample,
    )
    eff_grid_nu = int(geom["grid_nu"])
    eff_nv = int(geom["nv"])
    u_half = int(geom["u_half"])
    eff_pix_rad = float(geom["pix_rad"])
    du = float(geom["du"])
    dv = float(geom["dv"])

    _, delays_host, sub_offsets_host, sub_freqs_host, sub_delays_host, nsub_eff = _resolve_delays_and_subbands(
        freqs_hz=freqs_hz,
        delays=delays,
        dm=dm,
        dt=dt,
        align_to=align_to,
        collapse_channels=collapse_channels,
        nsubbands=nsubbands,
    )
    min_uv = 0.0 if min_uv_distance_m is None else float(min_uv_distance_m)
    thr = float(uv_threshold)

    d_uv_to_m, m_val = _resolve_uv_to_m_and_m_active(
        uv_to_m=uv_to_m,
        flat_indices=flat_indices,
        nv=eff_nv,
        u_half=u_half,
        m_active=m_active,
        return_sparse=return_sparse,
        target_device="cuda",
    )

    out_shape = (m_val, eff_nt_out) if return_sparse else (eff_nt_out, eff_nv, u_half)
    if eff_nt_out == 0 or nbl == 0 or nchan == 0 or (return_sparse and m_val == 0):
        if return_host:
            return np.zeros(out_shape, dtype=np.complex64)
        return cp.zeros(out_shape, dtype=cp.complex64)

    d_delays = cp.asarray(delays_host, dtype=cp.int32)
    d_raw_valid = cp.zeros(eff_nt_out, dtype=cp.int32)
    d_dedisp_valid = cp.zeros(eff_nt_out, dtype=cp.int32)

    mod = _get_module()
    valid_kernel = mod.get_function("compute_valid_channels_kernel")
    gy_valid = min(_MAX_GRID_Y, _ceil_div(nchan, 8))
    valid_kernel(
        (eff_nt_out, gy_valid, 1),
        (32, 8, 1),
        (
            d_vis,
            d_wgt,
            d_uvw,
            d_delays,
            d_raw_valid,
            d_dedisp_valid,
            np.int32(nbl),
            np.int32(nchan),
            np.int32(nt_in),
            np.int32(eff_nt_out),
            np.float64(min_uv),
        ),
    )

    use_snapshot_norm, norm_div_mode = _resolve_normalise_mode(mode_id, normalise_mode)
    eff_norm_div_mode = int(norm_div_mode) if bool(divide_by_n) else 0
    eff_divide_by_n = bool(divide_by_n) and (eff_norm_div_mode != 0)

    if mode_id == 2:
        kpar = select_ducc_kernel_params(
            epsilon=float(epsilon),
            do_wgridding=bool(do_wgridding),
            sigma_min=float(sigma_min),
            sigma_max=float(sigma_max),
            supp=supp,
        )
        eff_supp = int(kpar["W"])
        eff_deg = int(kpar["deg"])
        eff_ofactor = float(kpar["ofactor"])
        eff_beta = float(kpar["beta"])
        eff_e0 = float(kpar["e0"])
        poly_coeffs_host = build_ducc_polynomial_coeffs(eff_supp, eff_beta, eff_e0)
        d_poly_coeffs = cp.asarray(poly_coeffs_host, dtype=cp.float32)

        wpar = compute_ducc_w_params(
            npix_x=int(npix_x),
            npix_y=int(npix_y),
            pixsize_x=eff_pix_rad,
            pixsize_y=eff_pix_rad,
            center_x=float(center_x),
            center_y=float(center_y),
            allow_nshift=bool(allow_nshift),
            apply_w_phase=bool(apply_w_phase),
            do_wgridding=bool(do_wgridding),
        )
        lshift = float(wpar["lshift"])
        mshift = float(wpar["mshift"])
        nm1min = float(wpar["nm1min"])
        nm1max = float(wpar["nm1max"])
        nshift = float(wpar["nshift"])
        do_shift = bool(wpar["do_shift"])

        if do_wgridding:
            d_out = _dedisperse_and_wgridder_3d_gpu(
                d_vis=d_vis,
                d_wgt=d_wgt,
                d_uvw=d_uvw,
                d_delays=d_delays,
                d_raw_valid=d_raw_valid,
                d_dedisp_valid=d_dedisp_valid,
                sub_offsets_host=sub_offsets_host,
                sub_freqs_host=sub_freqs_host,
                sub_delays_host=sub_delays_host,
                d_uv_to_m=d_uv_to_m,
                m_val=m_val,
                return_sparse=bool(return_sparse),
                eff_nt_out=eff_nt_out,
                eff_grid_nu=eff_grid_nu,
                eff_nv=eff_nv,
                u_half=u_half,
                npix_x=int(npix_x),
                npix_y=int(npix_y),
                pixsize_x=eff_pix_rad,
                pixsize_y=eff_pix_rad,
                min_uv=min_uv,
                min_valid_channels=int(min_valid_channels),
                collapse_channels=bool(collapse_channels),
                exact_uvw=bool(exact_uvw),
                supp=eff_supp,
                deg=eff_deg,
                ofactor=eff_ofactor,
                beta_param=eff_beta,
                e0=eff_e0,
                d_poly_coeffs=d_poly_coeffs,
                lshift=lshift,
                mshift=mshift,
                nm1min=nm1min,
                nm1max=nm1max,
                nshift=nshift,
                do_shift=do_shift,
                flip_u=bool(flip_u),
                flip_v=bool(flip_v),
                flip_w=bool(flip_w),
                divide_by_n=eff_divide_by_n,
                use_snapshot_norm=use_snapshot_norm,
                uv_threshold=thr,
                return_dirty=bool(return_dirty),
                d_cfu=d_cfu,
                d_cfv=d_cfv,
            )
            if return_host:
                return cp.asnumpy(d_out)
            return d_out

    d_grid_vis = cp.zeros(out_shape, dtype=cp.complex64)
    d_grid_wgt = cp.zeros(out_shape, dtype=cp.float32)

    d_uv_to_m_ptr: Any = d_uv_to_m if d_uv_to_m is not None else 0
    sparse_flag = np.int32(1 if return_sparse else 0)
    gx_raster = _ceil_div(eff_nt_out, 32)
    gy_raster = min(_MAX_GRID_Y, _ceil_div(nbl, 8))
    d_sub_offsets = cp.asarray(sub_offsets_host, dtype=cp.int32)

    if mode_id == 2:
        if collapse_channels and nsub_eff == 1:
            wg_collapsed_kernel = mod.get_function("dedisperse_and_wgridder_collapsed_kernel")
            wg_collapsed_kernel(
                (gx_raster, gy_raster, 1),
                (32, 8, 1),
                (
                    d_vis,
                    d_wgt,
                    d_uvw,
                    d_delays,
                    d_raw_valid,
                    d_dedisp_valid,
                    d_uv_to_m_ptr,
                    d_poly_coeffs,
                    d_grid_vis,
                    d_grid_wgt,
                    np.int32(nbl),
                    np.int32(nchan),
                    np.int32(nt_in),
                    np.int32(eff_nt_out),
                    np.int32(eff_grid_nu),
                    np.int32(eff_nv),
                    np.int32(u_half),
                    np.float64(eff_pix_rad),
                    np.float64(eff_pix_rad),
                    np.float64(sub_freqs_host[0]),
                    np.float64(min_uv),
                    np.int32(min_valid_channels),
                    np.int32(eff_supp),
                    np.int32(eff_deg),
                    np.float64(lshift),
                    np.float64(mshift),
                    np.float64(nshift),
                    np.int32(1 if do_shift else 0),
                    np.int32(1 if flip_u else 0),
                    np.int32(1 if flip_v else 0),
                    np.int32(1 if flip_w else 0),
                    sparse_flag,
                ),
            )
        else:
            d_sub_freqs = cp.asarray(sub_freqs_host, dtype=cp.float64)
            d_sub_delays = cp.asarray(sub_delays_host, dtype=cp.int32)
            wg_subband_kernel = mod.get_function("dedisperse_and_wgridder_subband_kernel")
            wg_subband_kernel(
                (gx_raster, gy_raster, 1),
                (32, 8, 1),
                (
                    d_vis,
                    d_wgt,
                    d_uvw,
                    d_delays,
                    d_sub_offsets,
                    d_sub_freqs,
                    d_sub_delays,
                    d_raw_valid,
                    d_dedisp_valid,
                    d_uv_to_m_ptr,
                    d_poly_coeffs,
                    d_grid_vis,
                    d_grid_wgt,
                    np.int32(nbl),
                    np.int32(nchan),
                    np.int32(nsub_eff),
                    np.int32(nt_in),
                    np.int32(eff_nt_out),
                    np.int32(eff_grid_nu),
                    np.int32(eff_nv),
                    np.int32(u_half),
                    np.float64(eff_pix_rad),
                    np.float64(eff_pix_rad),
                    np.float64(min_uv),
                    np.int32(min_valid_channels),
                    np.int32(1 if collapse_channels else 0),
                    np.int32(1 if exact_uvw else 0),
                    np.int32(eff_supp),
                    np.int32(eff_deg),
                    np.float64(lshift),
                    np.float64(mshift),
                    np.float64(nshift),
                    np.int32(1 if do_shift else 0),
                    np.int32(1 if flip_u else 0),
                    np.int32(1 if flip_v else 0),
                    np.int32(1 if flip_w else 0),
                    sparse_flag,
                ),
            )
    else:
        if collapse_channels and nsub_eff == 1:
            collapsed_kernel = mod.get_function("dedisperse_and_rasterise_collapsed_kernel")
            collapsed_kernel(
                (gx_raster, gy_raster, 1),
                (32, 8, 1),
                (
                    d_vis,
                    d_wgt,
                    d_uvw,
                    d_delays,
                    d_raw_valid,
                    d_dedisp_valid,
                    d_uv_to_m_ptr,
                    d_grid_vis,
                    d_grid_wgt,
                    np.int32(nbl),
                    np.int32(nchan),
                    np.int32(nt_in),
                    np.int32(eff_nt_out),
                    np.int32(eff_nv),
                    np.int32(u_half),
                    np.float64(du),
                    np.float64(dv),
                    np.float64(sub_freqs_host[0]),
                    np.float64(min_uv),
                    np.int32(min_valid_channels),
                    np.int32(mode_id),
                    sparse_flag,
                    np.int32(1 if flip_u else 0),
                    np.int32(1 if flip_v else 0),
                ),
            )
        else:
            d_sub_freqs = cp.asarray(sub_freqs_host, dtype=cp.float64)
            d_sub_delays = cp.asarray(sub_delays_host, dtype=cp.int32)
            subband_kernel = mod.get_function("dedisperse_and_rasterise_subband_kernel")
            subband_kernel(
                (gx_raster, gy_raster, 1),
                (32, 8, 1),
                (
                    d_vis,
                    d_wgt,
                    d_uvw,
                    d_delays,
                    d_sub_offsets,
                    d_sub_freqs,
                    d_sub_delays,
                    d_raw_valid,
                    d_dedisp_valid,
                    d_uv_to_m_ptr,
                    d_grid_vis,
                    d_grid_wgt,
                    np.int32(nbl),
                    np.int32(nchan),
                    np.int32(nsub_eff),
                    np.int32(nt_in),
                    np.int32(eff_nt_out),
                    np.int32(eff_nv),
                    np.int32(u_half),
                    np.float64(du),
                    np.float64(dv),
                    np.float64(min_uv),
                    np.int32(min_valid_channels),
                    np.int32(1 if collapse_channels else 0),
                    np.int32(1 if exact_uvw else 0),
                    np.int32(mode_id),
                    sparse_flag,
                    np.int32(1 if flip_u else 0),
                    np.int32(1 if flip_v else 0),
                ),
            )

    if use_snapshot_norm:
        d_snap_inv = cp.zeros(eff_nt_out, dtype=cp.float32)
        snap_norm_kernel = mod.get_function("compute_snapshot_vis2grid_norm_kernel")
        snap_norm_kernel(
            (eff_nt_out, 1, 1),
            (32, 8, 1),
            (
                d_vis,
                d_wgt,
                d_uvw,
                d_delays,
                d_sub_offsets,
                d_raw_valid,
                d_dedisp_valid,
                d_snap_inv,
                np.int32(nbl),
                np.int32(nchan),
                np.int32(nsub_eff),
                np.int32(nt_in),
                np.int32(eff_nt_out),
                np.float64(min_uv),
                np.int32(min_valid_channels),
                np.int32(1 if collapse_channels else 0),
                np.int32(eff_norm_div_mode),
            ),
        )
        if return_sparse:
            norm_sparse_snap = mod.get_function("normalise_sparse_grid_snapshot_kernel")
            gy_norm = min(_MAX_GRID_Y, _ceil_div(m_val, 8))
            norm_sparse_snap(
                (gx_raster, gy_norm, 1),
                (32, 8, 1),
                (
                    d_grid_vis,
                    d_grid_wgt,
                    d_snap_inv,
                    d_raw_valid,
                    d_dedisp_valid,
                    d_grid_vis,
                    np.int32(m_val),
                    np.int32(eff_nt_out),
                    np.int32(nchan),
                    np.int32(1 if collapse_channels else 0),
                    np.int32(min_valid_channels),
                    np.float32(thr),
                ),
            )
        else:
            norm_snap_kernel = mod.get_function("normalise_raster_grid_snapshot_kernel")
            spatial = eff_nv * u_half
            gx_norm = _ceil_div(spatial, 32)
            gy_norm = min(_MAX_GRID_Y, _ceil_div(eff_nt_out, 8))
            norm_snap_kernel(
                (gx_norm, gy_norm, 1),
                (32, 8, 1),
                (
                    d_grid_vis,
                    d_grid_wgt,
                    d_snap_inv,
                    d_raw_valid,
                    d_dedisp_valid,
                    d_grid_vis,
                    np.int32(eff_nt_out),
                    np.int32(eff_nv),
                    np.int32(u_half),
                    np.int32(nchan),
                    np.int32(1 if collapse_channels else 0),
                    np.int32(min_valid_channels),
                    np.float32(thr),
                ),
            )
    else:
        if return_sparse:
            norm_sparse_kernel = mod.get_function("normalise_sparse_grid_kernel")
            gy_norm = min(_MAX_GRID_Y, _ceil_div(m_val, 8))
            norm_sparse_kernel(
                (gx_raster, gy_norm, 1),
                (32, 8, 1),
                (
                    d_grid_vis,
                    d_grid_wgt,
                    d_raw_valid,
                    d_dedisp_valid,
                    d_grid_vis,
                    np.int32(m_val),
                    np.int32(eff_nt_out),
                    np.int32(nchan),
                    np.int32(1 if collapse_channels else 0),
                    np.int32(min_valid_channels),
                    np.float32(thr),
                ),
            )
        else:
            norm_kernel = mod.get_function("normalise_raster_grid_kernel")
            spatial = eff_nv * u_half
            gx_norm = _ceil_div(spatial, 32)
            gy_norm = min(_MAX_GRID_Y, _ceil_div(eff_nt_out, 8))
            norm_kernel(
                (gx_norm, gy_norm, 1),
                (32, 8, 1),
                (
                    d_grid_vis,
                    d_grid_wgt,
                    d_raw_valid,
                    d_dedisp_valid,
                    d_grid_vis,
                    np.int32(eff_nt_out),
                    np.int32(eff_nv),
                    np.int32(u_half),
                    np.int32(nchan),
                    np.int32(1 if collapse_channels else 0),
                    np.int32(min_valid_channels),
                    np.float32(thr),
                ),
            )

    del d_grid_wgt
    if return_host:
        return cp.asnumpy(d_grid_vis)
    return d_grid_vis


def dedisperse_and_rasterise_chunk(
    vis_3d: Any,
    wgt_3d: Any,
    uvw_3d: Any,
    freqs_hz: Any,
    delays: Optional[Any] = None,
    *,
    device: str = "auto",
    mode: str = "wgridder",
    return_host: bool = True,
    **kwargs: Any,
) -> Any:
    """
    Unified dispatcher for fused visibility dedispersion and direct-to-grid
    Hermitian half-plane rasterisation on CUDA or CPU.

    Parameters
    ----------
    vis_3d : array_like (complex64), shape (nbl, nchan, nt_in)
    wgt_3d : array_like (float32), shape (nbl, nchan, nt_in)
    uvw_3d : array_like (float64), shape (nbl, 3, nt_in)
    freqs_hz : array_like (float64), shape (nchan,)
    delays : array_like (int32), shape (nchan,), optional
    device : {'auto', 'cuda', 'cpu'}
        Execution backend selector.
    mode : {'nearest', 'bilinear'}
        Splatting mode.
    return_host : bool
        When running on CUDA, return a host NumPy array if True or a CuPy device
        array if False.
    **kwargs :
        Additional keyword arguments forwarded to the backend implementation.
    """
    eff_dev = resolve_device(device)
    if eff_dev == "cuda":
        kwargs.pop("use_numba", None)
        return dedisperse_and_rasterise_chunk_gpu(
            vis_3d,
            wgt_3d,
            uvw_3d,
            freqs_hz,
            delays=delays,
            mode=mode,
            return_host=return_host,
            **kwargs,
        )
    return dedisperse_and_rasterise_chunk_cpu(
        vis_3d,
        wgt_3d,
        uvw_3d,
        freqs_hz,
        delays=delays,
        mode=mode,
        **kwargs,
    )


def dedisperse_and_rasterise_rows(
    bl_idx: Any,
    t_rel: Any,
    uvw_rows: Any,
    data_rows: Any,
    wgt_rows: Any,
    flag_rows: Any,
    freqs_hz: Any,
    delays: Optional[Any] = None,
    *,
    flag_row: Optional[Any] = None,
    nbl: Optional[int] = None,
    nt_in: Optional[int] = None,
    nt_out: Optional[int] = None,
    corr_mode: str = "average",
    basis: str = "auto",
    single_pol: str = "XX",
    average_correlations: bool = True,
    corr_index: Optional[int] = None,
    labels: Optional[List[str]] = None,
    lbl2idx: Optional[Dict[str, int]] = None,
    min_uv_distance_m: Optional[float] = None,
    device: str = "auto",
    mode: str = "nearest",
    return_host: bool = True,
    **kwargs: Any,
) -> Any:
    """
    Direct row-streamed helper: stage raw MS row buffers ``(nrow, nchan[, ncorr])``
    onto device/host 3D tensors with correlation collapse and immediately execute
    dedispersion + direct-to-grid rasterisation.

    Parameters
    ----------
    bl_idx, t_rel, uvw_rows, data_rows, wgt_rows, flag_rows, flag_row :
        Streamed MS row buffers (see :func:`stage_ms_rows_cpu`).
    freqs_hz : array_like (float64), shape (nchan,)
        Channel frequencies in Hz.
    delays : array_like (int32), shape (nchan,), optional
        Non-negative channel dispersion delays in samples.
    nbl : int, optional
        Total number of baselines in the staging tensor.
    nt_in : int, optional
        Total time depth of the staging tensor (defaults to ``max(t_rel) + 1``).
    nt_out : int, optional
        Output snapshot count ``<= nt_in`` (defaults to ``nt_in``).
    device : {'auto', 'cuda', 'cpu'}
        Execution backend selector.
    mode : {'nearest', 'bilinear'}
        Splatting mode.
    return_host : bool
        For CUDA execution, copy final output to host if True.
    **kwargs :
        Forwarded to :func:`dedisperse_and_rasterise_chunk`.
    """
    eff_dev = resolve_device(device)
    vis_3d, wgt_3d, uvw_3d = stage_ms_rows(
        bl_idx=bl_idx,
        t_rel=t_rel,
        uvw_rows=uvw_rows,
        data_rows=data_rows,
        wgt_rows=wgt_rows,
        flag_rows=flag_rows,
        flag_row=flag_row,
        nbl=nbl,
        nt_stage=nt_in,
        t_offset=0,
        corr_mode=corr_mode,
        basis=basis,
        single_pol=single_pol,
        average_correlations=average_correlations,
        corr_index=corr_index,
        labels=labels,
        lbl2idx=lbl2idx,
        min_uv_distance_m=min_uv_distance_m,
        device=eff_dev,
        return_host=False,
    )
    return dedisperse_and_rasterise_chunk(
        vis_3d=vis_3d,
        wgt_3d=wgt_3d,
        uvw_3d=uvw_3d,
        freqs_hz=freqs_hz,
        delays=delays,
        nt_out=nt_out,
        min_uv_distance_m=min_uv_distance_m,
        device=eff_dev,
        mode=mode,
        return_host=return_host,
        **kwargs,
    )


def dedisperse_rasterise_to_ragged(
    vis_3d: Any,
    wgt_3d: Any,
    uvw_3d: Any,
    freqs_hz: Any,
    t_chunk: Any,
    flat_indices: Optional[Any] = None,
    delays: Optional[Any] = None,
    *,
    uv_to_m: Optional[Any] = None,
    uv_threshold: float = 1e-4,
    use_sparse_buffer: bool = True,
    device: str = "auto",
    mode: str = "nearest",
    return_host: bool = True,
    **kwargs: Any,
) -> Tuple[Any, Any, Any, Any]:
    """
    End-to-end fused visibility dedispersion, direct-to-grid rasterisation,
    normalisation, and ragged CSR fragment packing.

    On CUDA, retains intermediate arrays exclusively on GPU so no large dense
    UV chunk traverses PCIe.

    Parameters
    ----------
    vis_3d, wgt_3d, uvw_3d, freqs_hz, delays :
        Visibility chunk inputs (see :func:`dedisperse_and_rasterise_chunk`).
    t_chunk : array_like (float64), shape (nt_out,)
        Output snapshot timestamps relative to observation start.
    flat_indices : array_like (int64), shape (M,)
        Linear spatial indices ``v * u_half + u`` for active UV cells.
    uv_to_m : array_like (int32), shape (nv, u_half), optional
        Pre-built active-cell lookup table; constructed from ``flat_indices`` if omitted.
    uv_threshold : float
        Amplitude cutoff ``|V| > uv_threshold`` for both normalisation and CSR packing.
    use_sparse_buffer : bool
        If True, rasterise directly into a compact ``(M, nt_out)`` buffer instead
        of allocating a dense ``(nt_out, nv, u_half)`` cube.
    device : {'auto', 'cuda', 'cpu'}
        Execution backend selector.
    mode : {'nearest', 'bilinear'}
        Splatting mode.
    return_host : bool
        Copy final CSR fragment arrays back to host NumPy arrays if True.
    **kwargs :
        Additional keyword arguments forwarded to :func:`dedisperse_and_rasterise_chunk`.

    Returns
    -------
    cell_indices : np.ndarray or cupy.ndarray (uint32)
    cell_counts : np.ndarray or cupy.ndarray (uint16)
    vis_data : np.ndarray or cupy.ndarray (complex64)
    vis_times : np.ndarray or cupy.ndarray (float64)
    """
    eff_dev = resolve_device(device)
    nt_out_req = kwargs.get("nt_out")
    if nt_out_req is None:
        nt_out_req = int(vis_3d.shape[2])

    t_arr = np.asarray(cp.asnumpy(t_chunk) if (cp is not None and isinstance(t_chunk, cp.ndarray)) else t_chunk, dtype=np.float64)
    if t_arr.ndim != 1 or int(t_arr.shape[0]) != int(nt_out_req):
        raise ValueError(f"t_chunk must be 1D of length nt_out ({nt_out_req}); got shape {t_arr.shape}.")
    if (not use_sparse_buffer) and flat_indices is None:
        raise ValueError("flat_indices is required when use_sparse_buffer=False.")

    raster_out = dedisperse_and_rasterise_chunk(
        vis_3d=vis_3d,
        wgt_3d=wgt_3d,
        uvw_3d=uvw_3d,
        freqs_hz=freqs_hz,
        delays=delays,
        device=eff_dev,
        mode=mode,
        uv_threshold=float(uv_threshold),
        uv_to_m=uv_to_m,
        flat_indices=flat_indices,
        return_sparse=bool(use_sparse_buffer),
        return_host=False,
        **kwargs,
    )

    if eff_dev == "cuda":
        if use_sparse_buffer:
            from fastducc.ragged_gpu import pack_chunk_to_ragged_gpu

            return pack_chunk_to_ragged_gpu(
                raster_out,
                t_chunk,
                threshold=float(uv_threshold),
                return_host=return_host,
            )
        from fastducc.ragged_gpu import pack_uv_chunk_to_ragged_gpu

        return pack_uv_chunk_to_ragged_gpu(
            raster_out,
            flat_indices,
            t_chunk,
            threshold=float(uv_threshold),
            return_host=return_host,
        )

    from fastducc.ragged import pack_chunk_to_ragged_csr

    if use_sparse_buffer:
        dga_sub = raster_out
    else:
        flat_idx_np = np.asarray(flat_indices, dtype=np.int64)
        dga_sub = np.ascontiguousarray(raster_out.reshape(int(nt_out_req), -1)[:, flat_idx_np].T, dtype=np.complex64)
    return pack_chunk_to_ragged_csr(
        dga_sub,
        t_arr,
        threshold=float(uv_threshold),
        device="cpu",
    )


__all__ = [
    "HAS_NUMBA",
    "is_cuda_available",
    "resolve_device",
    "compute_raster_grid_geometry",
    "compute_subband_slices",
    "build_uv_to_m_lookup",
    "get_ducc_available_kernels",
    "select_ducc_kernel_params",
    "build_ducc_polynomial_coeffs",
    "build_ducc_corfunc",
    "eval_ducc_corfunc",
    "compute_ducc_w_params",
    "stage_ms_rows_cpu",
    "stage_ms_rows_gpu",
    "stage_ms_rows",
    "dedisperse_and_rasterise_chunk_cpu",
    "dedisperse_and_rasterise_chunk_gpu",
    "dedisperse_and_rasterise_chunk",
    "dedisperse_and_rasterise_subband_cpu",
    "dedisperse_and_rasterise_subband_gpu",
    "dedisperse_and_rasterise_subband",
    "dedisperse_active_cell_matrix_cpu",
    "dedisperse_active_cell_matrix_gpu",
    "dedisperse_active_cell_matrix",
    "dedisperse_and_rasterise_rows",
    "dedisperse_rasterise_to_ragged",
]
