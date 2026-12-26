"""Tests for Phase 3B modular decomposition of fastducc.gpu_raster."""

from __future__ import annotations

from pathlib import Path

from fastducc import ducc_kernel, gpu_raster, raster_geometry, raster_subband

PKG_ROOT = Path(__file__).resolve().parent.parent / "fastducc"


def test_gpu_raster_reexports_identity() -> None:
    """gpu_raster re-exports moved symbols from ducc_kernel, raster_geometry, and raster_subband."""
    assert gpu_raster.get_ducc_available_kernels is ducc_kernel.get_ducc_available_kernels
    assert gpu_raster.select_ducc_kernel_params is ducc_kernel.select_ducc_kernel_params
    assert gpu_raster.build_ducc_polynomial_coeffs is ducc_kernel.build_ducc_polynomial_coeffs
    assert gpu_raster.compute_ducc_w_params is ducc_kernel.compute_ducc_w_params
    assert gpu_raster._MODULE_CACHE is raster_geometry._MODULE_CACHE
    assert gpu_raster.compute_raster_grid_geometry is raster_geometry.compute_raster_grid_geometry
    assert gpu_raster.compute_subband_slices is raster_geometry.compute_subband_slices
    assert gpu_raster.build_uv_to_m_lookup is raster_geometry.build_uv_to_m_lookup
    assert gpu_raster.resolve_device is raster_geometry.resolve_device
    assert gpu_raster.dedisperse_and_rasterise_subband is raster_subband.dedisperse_and_rasterise_subband
    assert gpu_raster.dedisperse_active_cell_matrix is raster_subband.dedisperse_active_cell_matrix


def test_gpu_raster_monolith_reduced() -> None:
    """gpu_raster.py was reduced substantially from its 5,757-line monolith."""
    n_lines = len((PKG_ROOT / "gpu_raster.py").read_text(encoding="utf-8").splitlines())
    assert n_lines < 3500
    for name in ("ducc_kernel.py", "raster_geometry.py", "raster_subband.py"):
        assert (PKG_ROOT / name).is_file()
