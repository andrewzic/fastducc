# -*- coding: utf-8 -*-
"""
Shared CUDA module cache, raster grid geometry, subband slicing, correlation
resolution, delay validation, and active-UV lookup helpers for ``fastducc``.
"""

from __future__ import annotations

import logging
import math
import os
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import cupy as cp

    _CUPY_IMPORT_ERROR: Optional[BaseException] = None
except ImportError as exc:
    cp = None  # type: ignore[assignment]
    _CUPY_IMPORT_ERROR = exc

from fastducc.dedisp import get_dm_delays
from fastducc.ducc_kernel import _ducc_good_size_complex, select_ducc_kernel_params

logger = logging.getLogger(__name__)

_CUDA_KERNEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "cuda",
    "streaming_dedisp_grid.cu",
)
_MODULE_CACHE: Dict[int, Any] = {}
_MODULE_LOCK = threading.Lock()
_MAX_GRID_Y = 65535


def _require_cuda() -> None:
    """Raise RuntimeError if CuPy or a CUDA device is unavailable (preserving active device)."""
    if cp is None:
        raise RuntimeError(
            f"CuPy is required for CUDA rasterisation, but failed to import: {_CUPY_IMPORT_ERROR}"
        )
    try:
        n_dev = int(cp.cuda.runtime.getDeviceCount())
    except cp.cuda.runtime.CUDARuntimeError as exc:
        raise RuntimeError(f"CUDA device query failed: {exc}") from exc
    if n_dev <= 0:
        raise RuntimeError("CUDA rasterisation requested, but no CUDA devices were detected.")


def resolve_device(device: str = "auto") -> str:
    """Resolve compute backend selector ``device`` into ``'cuda'`` or ``'cpu'``."""
    from fastducc.gpu_utils import resolve_device as _resolve_device

    return _resolve_device(device, context="gpu_raster")


def _ceil_div(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // int(b)


def _get_module() -> Any:
    """Lazily compile and cache the CUDA RawModule for the active CUDA device."""
    _require_cuda()
    dev_id = int(cp.cuda.Device().id)
    with _MODULE_LOCK:
        mod = _MODULE_CACHE.get(dev_id)
        if mod is None:
            if not os.path.exists(_CUDA_KERNEL_PATH):
                raise FileNotFoundError(
                    f"CUDA kernel source file not found at '{_CUDA_KERNEL_PATH}'."
                )
            with open(_CUDA_KERNEL_PATH, "r", encoding="utf-8") as fh:
                src = fh.read()
            mod = cp.RawModule(code=src, options=("--std=c++17",))
            _MODULE_CACHE[dev_id] = mod
        return mod


def compute_raster_grid_geometry(
    npix_x: int = 384,
    npix_y: int = 384,
    pix_rad: Optional[float] = None,
    pixsize_arcsec: Optional[float] = None,
    grid_nu: Optional[int] = None,
    nv: Optional[int] = None,
    mode: str = "nearest",
    epsilon: float = 1e-5,
    do_wgridding: bool = True,
    sigma_min: float = 1.1,
    sigma_max: float = 2.6,
    oversample: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Compute Hermitian half-plane direct rasterisation grid dimensions and cell spacings.

    Mathematical definition:
        - For ``mode="nearest"`` (``"pillbox"``) and ``mode="bilinear"`` (or when
          ``oversample=False``):
            grid_nu = npix_x (unless overridden)
            nv      = npix_y (unless overridden)
        - For ``mode="wgridder"`` when ``grid_nu is None`` and ``nv is None`` and
          ``oversample`` is True (the default for ``mode="wgridder"``):
            grid_nu, nv = 2 * good_size_complex(int(npix * ofactor * 0.5) + 1)
            matching ``ducc0.wgridder.vis2grid``.
        u_half  = grid_nu // 2 + 1
        pix_rad = pixsize_arcsec / 206265.0 (unless passed explicitly)
        du      = 1.0 / (grid_nu * pix_rad)  [wavelengths per u cell]
        dv      = 1.0 / (nv * pix_rad)       [wavelengths per v cell]
    """
    if pix_rad is not None:
        eff_pix_rad = float(pix_rad)
    else:
        arcsec = 22.0 if pixsize_arcsec is None else float(pixsize_arcsec)
        eff_pix_rad = arcsec / 206265.0

    if not math.isfinite(eff_pix_rad) or eff_pix_rad <= 0.0:
        raise ValueError(f"pix_rad must be finite and positive; got {eff_pix_rad}.")

    mode_str = str(mode).strip().lower()
    use_oversample = (mode_str in ("wgridder", "ducc_wgridder")) if oversample is None else bool(oversample)

    if use_oversample and (grid_nu is None or nv is None):
        kpar = select_ducc_kernel_params(
            epsilon=float(epsilon),
            do_wgridding=bool(do_wgridding),
            sigma_min=float(sigma_min),
            sigma_max=float(sigma_max),
        )
        ofactor = float(kpar["ofactor"])
        auto_nu = max(16, 2 * _ducc_good_size_complex(int(int(npix_x) * ofactor * 0.5) + 1))
        auto_nv = max(16, 2 * _ducc_good_size_complex(int(int(npix_y) * ofactor * 0.5) + 1))
        eff_nu = int(auto_nu if grid_nu is None else grid_nu)
        eff_nv = int(auto_nv if nv is None else nv)
    else:
        eff_nu = int(npix_x if grid_nu is None else grid_nu)
        eff_nv = int(npix_y if nv is None else nv)

    if eff_nu <= 0 or eff_nv <= 0:
        raise ValueError(f"Grid dimensions must be positive; got grid_nu={eff_nu}, nv={eff_nv}.")

    u_half = eff_nu // 2 + 1
    du = 1.0 / (float(eff_nu) * eff_pix_rad)
    dv = 1.0 / (float(eff_nv) * eff_pix_rad)
    return {
        "grid_nu": eff_nu,
        "nv": eff_nv,
        "u_half": u_half,
        "pix_rad": eff_pix_rad,
        "du": du,
        "dv": dv,
    }


def compute_subband_slices(
    nchan: int,
    collapse_channels: bool = False,
    nsubbands: int = 1,
) -> Tuple[np.ndarray, int]:
    """
    Compute channel index boundaries matching ``np.array_split(np.arange(nchan), nsub_eff)``.

    Regimes:
      - ``collapse_channels=True`` and ``nsubbands <= 1``: ``nsub_eff = 1`` (full collapse).
      - ``collapse_channels=True`` and ``nsubbands > 1``: ``nsub_eff = min(nsubbands, nchan)``.
      - ``collapse_channels=False`` and (``nsubbands <= 1`` or ``nsubbands >= nchan``):
        ``nsub_eff = nchan`` (per-channel).
      - ``collapse_channels=False`` and ``1 < nsubbands < nchan``: ``nsub_eff = nsubbands``.

    Parameters
    ----------
    nchan : int
        Total number of frequency channels.
    collapse_channels : bool
        Whether channel collapsing is enabled.
    nsubbands : int
        Requested number of subbands.

    Returns
    -------
    sub_offsets : np.ndarray (int32)
        Monotonic channel boundaries of shape ``(nsub_eff + 1,)``.
    nsub_eff : int
        Effective number of subbands.
    """
    nchan_int = int(nchan)
    if nchan_int <= 0:
        return np.zeros(1, dtype=np.int32), 0

    nsub_req = int(nsubbands)
    if collapse_channels:
        nsub_eff = 1 if nsub_req <= 1 else min(nsub_req, nchan_int)
    else:
        nsub_eff = nchan_int if (nsub_req <= 1 or nsub_req >= nchan_int) else nsub_req

    q, r = divmod(nchan_int, nsub_eff)
    sizes = np.empty(nsub_eff, dtype=np.int32)
    sizes[:r] = q + 1
    sizes[r:] = q
    offsets = np.zeros(nsub_eff + 1, dtype=np.int32)
    offsets[1:] = np.cumsum(sizes, dtype=np.int32)
    return offsets, nsub_eff


def build_uv_to_m_lookup(
    nv: int,
    u_half: int,
    flat_indices: Optional[Any] = None,
    uv_indices: Optional[Any] = None,
    device: str = "cpu",
) -> Any:
    """
    Construct a 2D ``(nv, u_half)`` ``int32`` active-cell lookup table ``uv_to_m``.

    Maps active grid coordinates ``(v, u)`` to dense sparse-row indices
    ``0 .. M - 1`` and marks inactive cells with ``-1``.

    Parameters
    ----------
    nv : int
        Number of grid cells along the v axis.
    u_half : int
        Number of Hermitian half-plane cells along the u axis.
    flat_indices : array_like, optional
        1D array of linear indices ``v * u_half + u`` of shape ``(M,)``.
    uv_indices : array_like, optional
        2D array of ``[v, u]`` integer coordinates of shape ``(M, 2)``.
    device : {'cpu', 'cuda', 'auto'}
        Target array placement.

    Returns
    -------
    uv_to_m : np.ndarray or cupy.ndarray (int32)
        Lookup table of shape ``(nv, u_half)``.
    """
    nv_i = int(nv)
    uh_i = int(u_half)
    if nv_i <= 0 or uh_i <= 0:
        raise ValueError(f"nv and u_half must be positive; got nv={nv_i}, u_half={uh_i}.")
    if flat_indices is None and uv_indices is None:
        raise ValueError("Either flat_indices or uv_indices must be provided to build_uv_to_m_lookup.")

    eff_dev = resolve_device(device)
    table_cpu = np.full((nv_i, uh_i), -1, dtype=np.int32)

    if flat_indices is not None:
        f_idx = np.asarray(cp.asnumpy(flat_indices) if (cp is not None and isinstance(flat_indices, cp.ndarray)) else flat_indices, dtype=np.int64).ravel()
        spatial = nv_i * uh_i
        if f_idx.size > 0 and (np.any(f_idx < 0) or np.any(f_idx >= spatial)):
            raise ValueError(f"flat_indices contains out-of-bounds indices for spatial plane ({nv_i}, {uh_i}).")
        table_cpu.ravel()[f_idx] = np.arange(f_idx.size, dtype=np.int32)
    else:
        uv_arr = np.asarray(cp.asnumpy(uv_indices) if (cp is not None and isinstance(uv_indices, cp.ndarray)) else uv_indices, dtype=np.int64)
        if uv_arr.ndim != 2 or uv_arr.shape[1] != 2:
            raise ValueError(f"uv_indices must have shape (M, 2); got {uv_arr.shape}.")
        if uv_arr.shape[0] > 0:
            v_arr = uv_arr[:, 0]
            u_arr = uv_arr[:, 1]
            if np.any(v_arr < 0) or np.any(v_arr >= nv_i) or np.any(u_arr < 0) or np.any(u_arr >= uh_i):
                raise ValueError(f"uv_indices contains coordinates outside (nv={nv_i}, u_half={uh_i}).")
            table_cpu[v_arr, u_arr] = np.arange(uv_arr.shape[0], dtype=np.int32)

    if eff_dev == "cuda":
        return cp.asarray(table_cpu, dtype=cp.int32)
    return table_cpu


def _normalise_mode(mode: str) -> int:
    m = str(mode).strip().lower()
    if m in ("nearest", "pillbox"):
        return 0
    if m == "bilinear":
        return 1
    if m in ("wgridder", "ducc_wgridder"):
        return 2
    raise ValueError(
        f"Unsupported rasterisation mode='{mode}'; expected 'nearest' ('pillbox'), 'bilinear', or 'wgridder'."
    )


def _resolve_corr_spec(
    ncorr: int,
    corr_mode: str,
    basis: str,
    single_pol: str,
    average_correlations: bool,
    corr_index: Optional[int],
    labels: Optional[List[str]],
    lbl2idx: Optional[Dict[str, int]],
) -> Tuple[int, int, int]:
    """
    Resolve correlation collapse configuration to ``(corr_mode_id, idx_0, idx_1)``
    matching ``fastducc.imaging._collapse_correlations``.
    """
    mode = str(corr_mode).strip()
    if mode == "average":
        if average_correlations:
            return 1, 0, -1
        ci = 0 if corr_index is None else int(corr_index)
        if ci < 0 or ci >= ncorr:
            raise ValueError(f"corr_index={ci} out of bounds for ncorr={ncorr}.")
        return 0, ci, -1

    if mode == "single":
        if lbl2idx is not None:
            if single_pol not in lbl2idx:
                raise ValueError(
                    f"Requested single_pol='{single_pol}' not present in MS correlations: {labels}"
                )
            ci = int(lbl2idx[single_pol])
        else:
            ci = 0 if corr_index is None else int(corr_index)
        if ci < 0 or ci >= ncorr:
            raise ValueError(f"Correlation index {ci} out of bounds for ncorr={ncorr}.")
        return 0, ci, -1

    if mode == "stokesI":
        if lbl2idx is not None:
            have_linear = ("XX" in lbl2idx) and ("YY" in lbl2idx)
            have_circular = ("RR" in lbl2idx) and ("LL" in lbl2idx)
            use_linear = False
            if basis == "linear":
                if not have_linear:
                    raise ValueError("basis='linear' requested but XX/YY not found in MS correlations")
                use_linear = True
            elif basis == "circular":
                if not have_circular:
                    raise ValueError("basis='circular' requested but RR/LL not found in MS correlations")
            else:
                if have_linear:
                    use_linear = True
                elif not have_circular:
                    raise ValueError("Cannot form Stokes I: XX/YY or RR/LL not present in MS correlations")
            i1, i2 = (lbl2idx["XX"], lbl2idx["YY"]) if use_linear else (lbl2idx["RR"], lbl2idx["LL"])
        else:
            if ncorr < 2:
                raise ValueError(f"Cannot form Stokes I with ncorr={ncorr} without parallel-hand correlations.")
            i1, i2 = (0, 3) if ncorr >= 4 else (0, 1)
        return 2, int(i1), int(i2)

    if mode == "stokesV":
        if lbl2idx is not None:
            have_linear = ("XY" in lbl2idx) and ("YX" in lbl2idx)
            have_circular = ("RR" in lbl2idx) and ("LL" in lbl2idx)
            use_linear = False
            if basis == "linear":
                if not have_linear:
                    raise ValueError("basis='linear' requested for stokesV but XY/YX not found in MS correlations")
                use_linear = True
            elif basis == "circular":
                if not have_circular:
                    raise ValueError("basis='circular' requested for stokesV but RR/LL not found in MS correlations")
            else:
                if have_linear:
                    use_linear = True
                elif not have_circular:
                    raise ValueError("Cannot form Stokes V: XY/YX or RR/LL not present in MS correlations")
            if use_linear:
                return 3, int(lbl2idx["XY"]), int(lbl2idx["YX"])
            return 4, int(lbl2idx["RR"]), int(lbl2idx["LL"])
        if ncorr < 2:
            raise ValueError(f"Cannot form Stokes V with ncorr={ncorr} without dual/full correlations.")
        if basis == "circular":
            i1, i2 = (0, 3) if ncorr >= 4 else (0, 1)
            return 4, int(i1), int(i2)
        if ncorr < 4:
            raise ValueError(f"Cannot form linear Stokes V with ncorr={ncorr}; XY/YX require full-Stokes correlations.")
        return 3, 1, 2

    raise ValueError(f"Unknown corr_mode='{corr_mode}'. Use 'average', 'stokesI', 'stokesV', or 'single'.")


def _to_host_f64(arr: Any) -> np.ndarray:
    if cp is not None and isinstance(arr, cp.ndarray):
        return cp.asnumpy(arr).astype(np.float64, copy=False)
    return np.asarray(arr, dtype=np.float64)


def _to_host_i32(arr: Any) -> np.ndarray:
    if cp is not None and isinstance(arr, cp.ndarray):
        return cp.asnumpy(arr).astype(np.int32, copy=False)
    return np.asarray(arr, dtype=np.int32)


def _resolve_delays_and_subbands(
    freqs_hz: Any,
    delays: Optional[Any],
    dm: float,
    dt: Optional[float],
    align_to: str,
    collapse_channels: bool,
    nsubbands: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Validate frequencies and channel delays, and compute subband partitions,
    subband mean frequencies (Hz), and representative subband delays (samples).
    """
    freqs_host = np.ascontiguousarray(_to_host_f64(freqs_hz), dtype=np.float64)
    if freqs_host.ndim != 1:
        raise ValueError(f"freqs_hz must be 1D; got shape {freqs_host.shape}.")
    nchan = int(freqs_host.shape[0])

    if delays is None:
        if float(dm) != 0.0:
            if dt is None or float(dt) <= 0.0:
                raise ValueError("dt > 0 must be provided when dm != 0.0 and delays is None.")
            delays_host = get_dm_delays(freqs_host, float(dm), float(dt), align_to=align_to).astype(np.int32)
        else:
            delays_host = np.zeros(nchan, dtype=np.int32)
    else:
        delays_host = np.ascontiguousarray(_to_host_i32(delays), dtype=np.int32)
        if delays_host.ndim != 1 or int(delays_host.shape[0]) != nchan:
            raise ValueError(
                f"delays length ({delays_host.shape}) must match freqs_hz length ({nchan})."
            )

    sub_offsets, nsub_eff = compute_subband_slices(
        nchan=nchan,
        collapse_channels=collapse_channels,
        nsubbands=nsubbands,
    )
    sub_freqs_host = np.empty(nsub_eff, dtype=np.float64)
    sub_delays_host = np.empty(nsub_eff, dtype=np.int32)
    for s in range(nsub_eff):
        c0 = int(sub_offsets[s])
        c1 = int(sub_offsets[s + 1])
        sub_freqs_host[s] = float(np.mean(freqs_host[c0:c1]))
        if c1 - c0 == 1:
            sub_delays_host[s] = delays_host[c0]
        else:
            sub_delays_host[s] = np.int32(np.rint(np.mean(delays_host[c0:c1])))

    return freqs_host, delays_host, sub_offsets, sub_freqs_host, sub_delays_host, nsub_eff


def _resolve_uv_to_m_and_m_active(
    uv_to_m: Optional[Any],
    flat_indices: Optional[Any],
    nv: int,
    u_half: int,
    m_active: Optional[int],
    return_sparse: bool,
    target_device: str,
) -> Tuple[Optional[Any], int]:
    """Normalise optional ``uv_to_m`` lookup table and infer active cell count M."""
    if uv_to_m is None and flat_indices is not None:
        uv_to_m = build_uv_to_m_lookup(
            nv=nv,
            u_half=u_half,
            flat_indices=flat_indices,
            device=target_device,
        )
        if m_active is None:
            m_active = int(len(flat_indices))

    if return_sparse and uv_to_m is None:
        raise ValueError("return_sparse=True requires either uv_to_m or flat_indices.")

    if uv_to_m is None:
        return None, 0

    if target_device == "cuda":
        arr = cp.ascontiguousarray(cp.asarray(uv_to_m), dtype=cp.int32)
    else:
        arr = np.ascontiguousarray(
            cp.asnumpy(uv_to_m) if (cp is not None and isinstance(uv_to_m, cp.ndarray)) else uv_to_m,
            dtype=np.int32,
        )

    if arr.shape != (nv, u_half):
        raise ValueError(f"uv_to_m must have shape ({nv}, {u_half}); got {arr.shape}.")

    if m_active is None:
        if arr.size == 0:
            m_val = 0
        else:
            max_id = int(arr.max().item() if target_device == "cuda" else np.max(arr))
            m_val = max(0, max_id + 1)
    else:
        m_val = int(m_active)
        if m_val < 0:
            raise ValueError(f"m_active must be >= 0; got {m_val}.")

    return arr, m_val


def _resolve_normalise_mode(mode_id: int, normalise_mode: Optional[str]) -> Tuple[bool, int]:
    r"""
    Resolve weight normalisation mode into ``(use_snapshot_norm, norm_div_mode)``.
    - For ``nearest`` (``mode_id=0``) and ``bilinear`` (``mode_id=1``), ``"auto"`` uses
      per-cell weight normalisation (``use_snapshot_norm=False``).
    - For ``wgridder`` (``mode_id=2``), ``"auto"`` uses DUCC ``vis2grid`` / ``vis2dirty``
      per-snapshot natural weighting across all ``(baseline, channel/bin)`` pairs
      (``use_snapshot_norm=True, norm_div_mode=1``, ``denom = sum(wgt)``).
      This preserves the exact DUCC polynomial kernel shape $k_u(\delta u) k_v(\delta v)$,
      matches ``ducc0.wgridder.vis2grid(..., divide_by_n=True)``, and keeps gridded UV
      amplitudes invariant to frequency binning (``nsub_eff``).
    - Pass ``normalise_mode="baseline"`` for legacy per-baseline normalisation
      (``denom = wgt_max * nbl_eff``).
    """
    if normalise_mode is None or str(normalise_mode).strip().lower() == "auto":
        if mode_id == 2:
            return True, 1
        return False, 0
    nm = str(normalise_mode).strip().lower()
    if nm in ("cell", "uniform"):
        return False, 0
    if nm in ("baseline", "subband"):
        return True, 2
    if nm in ("vis2grid", "vis2dirty", "snapshot", "natural"):
        return True, 1
    if nm in ("wmax", "unnormalised", "none"):
        return True, 0
    raise ValueError(
        f"Unsupported normalise_mode='{normalise_mode}'; expected 'auto', 'vis2grid', 'vis2dirty', 'baseline', 'cell', or 'wmax'."
    )


def _resolve_subband_tier1_params(
    freqs_hz: Any,
    intra_delays: Optional[Any],
    n_subbands: int,
    dm_coarse: float,
    dt: Optional[float],
    align_to: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Resolve subband slices, subband mean frequencies, and causal intra-subband delays."""
    from fastducc.dedisp import DedispersionPlan

    freqs_host = np.ascontiguousarray(_to_host_f64(freqs_hz), dtype=np.float64)
    if freqs_host.ndim != 1:
        raise ValueError(f"freqs_hz must be 1D; got shape {freqs_host.shape}.")
    nchan = int(freqs_host.shape[0])
    sub_offsets, nsub_eff = compute_subband_slices(
        nchan=nchan, collapse_channels=True, nsubbands=max(1, int(n_subbands))
    )

    if intra_delays is None:
        if float(dm_coarse) != 0.0:
            if dt is None or float(dt) <= 0.0:
                raise ValueError("dt > 0 must be provided when dm_coarse != 0.0 and intra_delays is None.")
            plan = DedispersionPlan(
                freqs_hz=freqs_host,
                tsamp_s=float(dt),
                dm_min=float(dm_coarse),
                dm_max=float(dm_coarse),
                dedisp_mode="subbanded",
                n_subbands=nsub_eff,
            )
            delays_host = plan.get_intra_delays(float(dm_coarse), align_to=align_to).astype(np.int32)
        else:
            delays_host = np.zeros(nchan, dtype=np.int32)
    else:
        delays_host = np.ascontiguousarray(_to_host_i32(intra_delays), dtype=np.int32)
        if delays_host.ndim != 1 or int(delays_host.shape[0]) != nchan:
            raise ValueError(
                f"intra_delays length ({delays_host.shape}) must match freqs_hz length ({nchan})."
            )

    sub_freqs_host = np.empty(nsub_eff, dtype=np.float64)
    sub_delays_host = np.empty(nsub_eff, dtype=np.int32)
    for s in range(nsub_eff):
        c0 = int(sub_offsets[s])
        c1 = int(sub_offsets[s + 1])
        sub_freqs_host[s] = float(np.mean(freqs_host[c0:c1]))
        sub_delays_host[s] = (
            delays_host[c0] if (c1 - c0 == 1) else np.int32(np.rint(np.mean(delays_host[c0:c1])))
        )
    return freqs_host, delays_host, sub_offsets, sub_freqs_host, sub_delays_host, nsub_eff


__all__ = [
    "_CUDA_KERNEL_PATH",
    "_MODULE_CACHE",
    "_MODULE_LOCK",
    "_MAX_GRID_Y",
    "_ceil_div",
    "_require_cuda",
    "resolve_device",
    "_get_module",
    "compute_raster_grid_geometry",
    "compute_subband_slices",
    "build_uv_to_m_lookup",
    "_normalise_mode",
    "_resolve_corr_spec",
    "_to_host_f64",
    "_to_host_i32",
    "_resolve_delays_and_subbands",
    "_resolve_uv_to_m_and_m_active",
    "_resolve_normalise_mode",
    "_resolve_subband_tier1_params",
]
