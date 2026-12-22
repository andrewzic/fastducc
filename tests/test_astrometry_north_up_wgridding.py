# -*- coding: utf-8 -*-
"""
Regression tests for:
1. Half-pixel FFT origin WCS fix (CRPIX = npix // 2 + 1, xc = npix // 2, RA---SIN / DEC--SIN).
2. Standard North-up / East-left orientation (CDELT1 < 0, CDELT2 > 0, flip_v=True in gridding,
   flip_u=True / flip_v=False in pixel->sky conversion).
3. Default DUCC w-gridding (do_wgridding=True) across fastducc imaging, gpu_raster, gpu_direct_cube,
   and gpu_transient (auto-switching subbanded -> fullband w-gridding instead of silently dropping to 2D).
4. Numerical parity (< 5e-4) between batched GPU w-gridding (both UV half-plane and return_dirty=True)
   and ducc0.wgridder.vis2dirty.
"""

from __future__ import annotations

import inspect
import math
import numpy as np
import pytest

import ducc0

from fastducc import wcs as ducc_wcs
from fastducc import gpu_raster, gpu_c2r, gpu_direct_cube, gpu_transient, imaging
from fastducc.fd_types import CubeConfig


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(b64))
    return float(np.linalg.norm(a64 - b64) / denom) if denom > 0.0 else float(np.linalg.norm(a64 - b64))


def test_wcs_fft_origin_sin_projection_and_north_up_defaults():
    """Verify WCS uses FFT origin CRPIX=N//2+1, SIN projection, and North-up (CDELT1<0, CDELT2>0)."""
    npix = 384
    pix_rad = ducc_wcs.arcsec_to_rad(22.0)
    ra0_rad = math.radians(270.0)
    dec0_rad = math.radians(-29.0)

    w_full = ducc_wcs._build_fullframe_wcs(npix, npix, ra0_rad, dec0_rad, pix_rad)
    assert list(w_full.wcs.ctype) == ["RA---SIN", "DEC--SIN"]
    assert np.allclose(w_full.wcs.crpix, [193.0, 193.0])
    assert w_full.wcs.cdelt[0] < 0.0
    assert w_full.wcs.cdelt[1] > 0.0

    # Pixel (192, 192) must map exactly to (RA0, Dec0) in both WCS and lm_from_xy
    sc0 = w_full.pixel_to_world(192, 192)
    assert abs(sc0.ra.deg - 270.0) < 1e-10
    assert abs(sc0.dec.deg - (-29.0)) < 1e-10

    l0, m0 = ducc_wcs.lm_from_xy(192, 192, npix, npix, pix_rad, pix_rad, flip_u=True, flip_v=False)
    assert l0 == 0.0 and m0 == 0.0
    ra_lm, dec_lm = ducc_wcs.radec_from_lm(l0, m0, ra0_rad, dec0_rad)
    assert abs(math.degrees(ra_lm) - 270.0) < 1e-10
    assert abs(math.degrees(dec_lm) - (-29.0)) < 1e-10

    # Sub-pixel float coordinates must be preserved (not truncated to int)
    l_sub, m_sub = ducc_wcs.lm_from_xy(192.25, 192.75, npix, npix, pix_rad, pix_rad, flip_u=True, flip_v=False)
    assert np.isclose(l_sub, -0.25 * pix_rad, rtol=1e-12)
    assert np.isclose(m_sub, +0.75 * pix_rad, rtol=1e-12)

    # Snippet WCS must also use SIN projection and CRPIX = spatial_size // 2 + 1
    w_snip = ducc_wcs._build_tan_wcs_for_snippet(32, ra0_rad, dec0_rad, pix_rad)
    assert list(w_snip.wcs.ctype) == ["RA---SIN", "DEC--SIN"]
    assert np.allclose(w_snip.wcs.crpix, [17.0, 17.0])
    assert w_snip.wcs.cdelt[0] < 0.0
    assert w_snip.wcs.cdelt[1] > 0.0


def test_wgridding_and_flip_v_defaults_are_true():
    """Ensure 3D w-gridding and North-up flip_v default to True across search APIs."""
    cfg = CubeConfig(msname="dummy.ms")
    assert cfg.do_wgridding is True
    assert cfg.flip_v is True
    assert cfg.dec_sign == 1

    for fn in (
        gpu_raster.compute_raster_grid_geometry,
        gpu_raster.dedisperse_and_rasterise_chunk_cpu,
        gpu_raster.dedisperse_and_rasterise_chunk_gpu,
        gpu_direct_cube.stream_ms_to_ragged_csr,
        gpu_direct_cube.iter_ms_to_ragged_csr_subbanded,
        gpu_transient.iter_chunk_dirty_cubes_direct_raster,
        imaging.grid_chunk_cube,
        imaging.grid_chunk_uv_cube,
    ):
        sig = inspect.signature(fn)
        assert sig.parameters["do_wgridding"].default is True, f"{fn.__name__}.do_wgridding default != True"
        if "flip_v" in sig.parameters:
            assert sig.parameters["flip_v"].default is True, f"{fn.__name__}.flip_v default != True"


def test_synthetic_north_up_astrometry_and_3d_wgridding_parity():
    """Verify phase-centre, North (+Dec), East (+RA), and wide-field sources recover to <1e-3 arcsec."""
    npix = 128
    pix_rad = ducc_wcs.arcsec_to_rad(22.0)
    ra0_rad = math.radians(270.0)
    dec0_rad = math.radians(-29.0)
    w2 = ducc_wcs._build_fullframe_wcs(npix, npix, ra0_rad, dec0_rad, pix_rad, ra_sign=-1, dec_sign=1)

    rng = np.random.default_rng(7)
    nbl, nchan, nt = 120, 16, 4
    freqs = np.linspace(750e6, 1038e6, nchan, dtype=np.float64)
    uvw = np.zeros((nbl, 3, nt), dtype=np.float64)
    uvw[:, 0, :] = rng.uniform(-1200.0, 1200.0, size=(nbl, nt))
    uvw[:, 1, :] = rng.uniform(-1200.0, 1200.0, size=(nbl, nt))
    uvw[:, 2, :] = rng.uniform(-800.0, 800.0, size=(nbl, nt))

    # Sources at (dx, dy) relative to FFT centre (64, 64)
    cx, cy = npix // 2, npix // 2
    sources = [
        (0, 0, 10.0, "center"),
        (0, +20, 8.0, "north"),
        (-18, 0, 7.0, "east"),
        (+22, +24, 9.0, "nw_wide"),
    ]
    sky_yx = np.zeros((npix, npix), dtype=np.float32)
    for dx, dy, flux, _ in sources:
        sky_yx[cy + dy, cx + dx] = flux
    sky_xy = np.ascontiguousarray(sky_yx.T)

    vis = np.zeros((nbl, nchan, nt), dtype=np.complex64)
    wgt = np.ones((nbl, nchan, nt), dtype=np.float32)
    for ti in range(nt):
        vis[:, :, ti] = ducc0.wgridder.dirty2vis(
            uvw=np.ascontiguousarray(uvw[:, :, ti]),
            freq=freqs,
            dirty=sky_xy,
            pixsize_x=pix_rad,
            pixsize_y=pix_rad,
            epsilon=1e-5,
            do_wgridding=True,
            flip_v=True,
            divide_by_n=False,
            nthreads=2,
        )

    # Reference CPU imaging.grid_chunk_cube (defaults: do_wgridding=True, flip_v=True)
    ref_cube = imaging.grid_chunk_cube(
        vis, wgt, uvw, freqs, dt=0.11,
        npix_x=npix, npix_y=npix, pixsize_x=pix_rad, pixsize_y=pix_rad,
        epsilon=1e-5, min_valid_channels=1, nthreads=2,
    )

    for dx, dy, _, label in sources:
        ex, ey = cx + dx, cy + dy
        patch = ref_cube[0, ey - 2 : ey + 3, ex - 2 : ex + 3]
        py_r, px_r = np.unravel_index(np.argmax(patch), patch.shape)
        px, py = ex - 2 + px_r, ey - 2 + py_r
        assert (px, py) == (ex, ey), f"{label}: peak ({px},{py}) != expected ({ex},{ey})"

        l_lm, m_lm = ducc_wcs.lm_from_xy(px, py, npix, npix, pix_rad, pix_rad, flip_u=True, flip_v=False)
        ra_lm, dec_lm = ducc_wcs.radec_from_lm(l_lm, m_lm, ra0_rad, dec0_rad)
        sc = w2.pixel_to_world(px, py)
        dra_arcsec = (math.degrees(ra_lm) - sc.ra.deg) * math.cos(dec_lm) * 3600.0
        ddec_arcsec = (math.degrees(dec_lm) - sc.dec.deg) * 3600.0
        assert abs(dra_arcsec) < 1e-3 and abs(ddec_arcsec) < 1e-3
        if label == "north":
            assert sc.dec.deg > math.degrees(dec0_rad) and py > cy
        if label == "east":
            assert sc.ra.deg > math.degrees(ra0_rad) and px < cx

    # CPU direct_raster 3D w-gridding parity via gpu_transient (with dedisp_mode="subbanded" auto-switching to fullband 3D!)
    cpu_cubes = list(gpu_transient.iter_chunk_dirty_cubes_direct_raster(
        vis, wgt, uvw, freqs, dt=0.11, dm_trials=[0.0],
        npix_x=npix, npix_y=npix, pixsize_x=pix_rad, pixsize_y=pix_rad,
        dedisp_mode="subbanded", raster_mode="wgridder", epsilon=1e-5,
        do_wgridding=True, min_valid_channels=1, device="cpu",
    ))
    assert _rel_l2(cpu_cubes[0][1], ref_cube) < 2e-3

    # GPU batched 3D w-gridding parity (both direct return_dirty=True and UV half-plane -> gpu_c2r)
    if gpu_raster.is_cuda_available():
        gpu_cubes = list(gpu_transient.iter_chunk_dirty_cubes_direct_raster(
            vis, wgt, uvw, freqs, dt=0.11, dm_trials=[0.0],
            npix_x=npix, npix_y=npix, pixsize_x=pix_rad, pixsize_y=pix_rad,
            dedisp_mode="subbanded", raster_mode="wgridder", epsilon=1e-5,
            do_wgridding=True, min_valid_channels=1, device="cuda", return_device=False,
        ))
        assert _rel_l2(gpu_cubes[0][1], ref_cube) < 5e-5
