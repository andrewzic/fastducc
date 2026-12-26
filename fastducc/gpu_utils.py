# -*- coding: utf-8 -*-
"""
Shared CUDA/CuPy availability probing, device selection, and transfer helpers.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

_CUPY_IMPORT_ERROR: Optional[BaseException] = None
try:
    import cupy as cp

    HAS_CUPY = True
except Exception as exc:  # pragma: no cover - optional GPU dependency
    cp = None  # type: ignore[assignment]
    HAS_CUPY = False
    _CUPY_IMPORT_ERROR = exc


def is_cuda_available() -> bool:
    """Return True if CuPy is importable and at least one CUDA device is accessible."""
    if not HAS_CUPY or cp is None:
        return False
    try:
        if int(cp.cuda.runtime.getDeviceCount()) <= 0:
            return False
        _ = cp.cuda.Device(0).compute_capability
        return True
    except Exception:
        return False


def require_cupy(device_id: int = 0) -> None:
    """Verify CuPy and CUDA device availability and activate ``device_id``."""
    if not HAS_CUPY or cp is None:
        raise RuntimeError(
            "CuPy is unavailable; GPU acceleration requires a working CuPy/CUDA installation."
        ) from _CUPY_IMPORT_ERROR
    try:
        n_dev = int(cp.cuda.runtime.getDeviceCount())
    except Exception as exc:
        raise RuntimeError(f"CUDA device query failed: {exc}") from exc
    if n_dev <= 0:
        raise RuntimeError("CUDA execution requested, but no CUDA devices were detected.")
    try:
        cp.cuda.Device(int(device_id)).use()
    except Exception as exc:
        raise RuntimeError(f"Failed to activate CUDA device {device_id}: {exc}") from exc


require_cuda = require_cupy


def resolve_device(device: str = "auto", *, context: str = "fastducc") -> str:
    """Resolve compute backend selector ``device`` into ``'cuda'`` or ``'cpu'``."""
    mode = str("auto" if device is None else device).strip().lower()
    if mode == "cpu":
        return "cpu"
    if mode == "cuda":
        require_cupy(0)
        try:
            _ = cp.cuda.Device(0).compute_capability
        except Exception as exc:
            raise RuntimeError(f"CUDA device 0 probe failed: {exc}") from exc
        return "cuda"
    if mode == "auto":
        if is_cuda_available():
            return "cuda"
        logger.debug("%s(device='auto') falling back to CPU: CUDA/CuPy unavailable.", context)
        return "cpu"
    raise ValueError(f"Unsupported device='{device}'; expected 'auto', 'cuda', or 'cpu'.")


def infer_device_id(*arrays: Any) -> int:
    """Return the CUDA device ID of the first CuPy array argument, or 0."""
    if HAS_CUPY and cp is not None:
        for arr in arrays:
            if isinstance(arr, cp.ndarray):
                return int(arr.device.id)
    return 0


def as_device_array(
    arr: Any,
    target_device_id: int,
    *,
    dtype: Optional[Any] = None,
    contiguous: bool = False,
) -> Any:
    """Return a CuPy array resident on ``target_device_id``, copying across devices if needed."""
    dev_id = int(target_device_id)
    if isinstance(arr, cp.ndarray) and int(arr.device.id) != dev_id:
        with cp.cuda.Device(int(arr.device.id)):
            host_copy = cp.asnumpy(arr)
        with cp.cuda.Device(dev_id):
            out = cp.asarray(host_copy, dtype=dtype)
            return cp.ascontiguousarray(out) if contiguous and not out.flags.c_contiguous else out
    with cp.cuda.Device(dev_id):
        out = cp.asarray(arr, dtype=dtype)
        if contiguous and not out.flags.c_contiguous:
            out = cp.ascontiguousarray(out)
        return out


_infer_device_id = infer_device_id
_as_device_array = as_device_array

__all__ = [
    "HAS_CUPY",
    "cp",
    "_CUPY_IMPORT_ERROR",
    "is_cuda_available",
    "require_cupy",
    "require_cuda",
    "resolve_device",
    "infer_device_id",
    "as_device_array",
    "_infer_device_id",
    "_as_device_array",
]
