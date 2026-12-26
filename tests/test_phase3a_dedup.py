"""Tests for Phase 3A engine helper consolidation and temporal_taper_cuda split."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from fastducc import gpu_c2r, gpu_nufft, gpu_raster, gpu_utils, ragged, temporal_taper, temporal_taper_cuda


def test_gpu_utils_shared_helpers() -> None:
    """resolve_device and infer_device_id behave consistently across fastducc modules."""
    assert gpu_utils.resolve_device("cpu") == "cpu"
    assert gpu_nufft.resolve_device("cpu") == "cpu"
    assert gpu_raster.resolve_device("cpu") == "cpu"
    assert gpu_utils.infer_device_id(np.zeros(4)) == 0
    with pytest.raises(ValueError, match="Unsupported device"):
        gpu_utils.resolve_device("tpu")
    with pytest.raises(ValueError, match="Unsupported device"):
        gpu_nufft.resolve_device("tpu")
    with pytest.raises(ValueError, match="Unsupported device"):
        gpu_raster.resolve_device("tpu")


def test_gpu_c2r_public_aliases() -> None:
    """gpu_c2r exposes get_c2r_plan and resolve_halfplane_dims for cross-repo reuse."""
    assert gpu_c2r.get_c2r_plan is gpu_c2r._get_c2r_plan
    assert gpu_c2r.resolve_halfplane_dims(64, None) == (64, 33)
    assert gpu_c2r.resolve_halfplane_dims(64, 33) == (64, 33)


def test_ragged_store_close(tmp_path: Path) -> None:
    """RaggedDGAStore.close() cleanly closes underlying memmaps."""
    np.array([0, 2], dtype=np.uint64).tofile(tmp_path / "cell_offsets.bin")
    np.array([[1, 2]], dtype=np.int32).tofile(tmp_path / "cell_uv.bin")
    np.array([1.0 + 0j, 2.0 + 0j], dtype=np.complex64).tofile(tmp_path / "vis_data.bin")
    np.array([0.0, 0.1], dtype=np.float64).tofile(tmp_path / "vis_times.bin")
    (tmp_path / "attrs.json").write_text(json.dumps({"m_total": 1, "nnz_total": 2}), encoding="utf-8")

    store = ragged.RaggedDGAStore.open(str(tmp_path), mode="r")
    assert store.m_total == 1 and store.nnz == 2
    store.close()
    # Second close must be a safe no-op
    store.close()


def test_temporal_taper_cuda_reexports() -> None:
    """temporal_taper re-exports GPU API directly from temporal_taper_cuda."""
    assert temporal_taper.detect_scan_segments_gpu is temporal_taper_cuda.detect_scan_segments_gpu
    assert temporal_taper.apply_temporal_taper_gpu is temporal_taper_cuda.apply_temporal_taper_gpu
