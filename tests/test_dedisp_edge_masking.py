# -*- coding: utf-8 -*-
"""
Unit tests for chunk-boundary, dedispersion-edge, and partial-bandwidth
validity masking across CPU and GPU transient search paths.
"""

from __future__ import annotations

import numpy as np
import pytest

from fastducc import dedisp, detection, gpu_raster, gpu_transient, imaging, kernels
from fastducc.constants import C_LIGHT, K_DM


def _make_askap_geometry(
    *,
    n_ant: int = 8,
    n_chan: int = 64,
    n_time: int = 128,
    dt: float = 0.1106,
    seed: int = 7,
):
    rng = np.random.default_rng(seed)
    ant_xyz = rng.uniform(-600.0, 600.0, size=(n_ant, 3))
    ant_xyz[:, 2] *= 0.05
    bl_pairs = [(i, j) for i in range(n_ant) for j in range(i + 1, n_ant)]
    nbl = len(bl_pairs)
    freqs_hz = np.linspace(744.0e6, 1031.0e6, n_chan, dtype=np.float64)

    uvw_3d = np.zeros((nbl, 3, n_time), dtype=np.float64)
    angles = np.linspace(0.0, 0.02, n_time)
    ca, sa = np.cos(angles), np.sin(angles)
    for b, (i, j) in enumerate(bl_pairs):
        base = ant_xyz[j] - ant_xyz[i]
        uvw_3d[b, 0, :] = base[0] * ca - base[1] * sa
        uvw_3d[b, 1, :] = base[0] * sa + base[1] * ca
        uvw_3d[b, 2, :] = base[2]
    return freqs_hz, uvw_3d, dt


def test_valid_time_mask_edges_and_flagged_gaps():
    """
    Verify exact geometric edge masking at scan ends and bandwidth-fraction
    masking across leading flagged blocks and permanent RFI channels.
    """
    nbl, nchan, nt = 4, 288, 256
    dt = 0.1106
    freqs_hz = np.linspace(744.0e6, 1031.0e6, nchan, dtype=np.float64)
    wgt_3d = np.ones((nbl, nchan, nt), dtype=np.float32)

    # 1. Clean scan-end boundary at DM=0, 500, 1000
    for dm in (0.0, 500.0, 1000.0):
        delays = dedisp.get_dm_delays(freqs_hz, dm, dt, align_to="fmax")
        max_d = int(np.max(delays))
        valid_t = dedisp.compute_dedisp_valid_time_mask(
            wgt_3d, delays, min_valid_channels=24, min_valid_bw_frac=0.9
        )
        assert valid_t.shape == (nt,)
        assert np.all(valid_t[: nt - max_d])
        if max_d > 0:
            assert not np.any(valid_t[nt - max_d :])

    # 2. Leading flagged block [0..60) + 15% permanently flagged RFI channels at DM=1000
    wgt_flagged = np.ones((nbl, nchan, nt), dtype=np.float32)
    wgt_flagged[:, :40, :] = 0.0  # ~14% permanently flagged channels
    wgt_flagged[:, :, :60] = 0.0  # leading flagged scan-start block
    delays_1000 = dedisp.get_dm_delays(freqs_hz, 1000.0, dt, align_to="fmax")
    max_d_active = int(np.max(delays_1000[40:]))
    valid_flagged = dedisp.compute_dedisp_valid_time_mask(
        wgt_flagged, delays_1000, min_valid_channels=24, min_valid_bw_frac=0.9
    )
    # Leading partial-bandwidth ramp must be masked before full-band recovery near t=60
    assert not np.any(valid_flagged[:55])
    # Interior must remain valid despite 14% permanent RFI flagging
    assert np.all(valid_flagged[60 : nt - max_d_active])
    # Tail edge must be strictly masked
    assert not np.any(valid_flagged[nt - max_d_active :])


def test_pure_noise_scan_edges_no_false_positives_cpu():
    """
    Pure Gaussian noise across 16 subbands with DM=0, 500, 1000 and both a
    leading flagged block and a no-halo scan end must produce zero edge-elevated
    variance and zero edge boxcar false positives on both direct_raster and wgridder.
    """
    rng = np.random.default_rng(1234)
    n_chan, n_time = 64, 128
    npix = 32
    pix_rad = np.deg2rad(60.0 / 3600.0)
    freqs_hz, uvw_3d, dt = _make_askap_geometry(
        n_ant=8, n_chan=n_chan, n_time=n_time, dt=0.1106, seed=11
    )
    nbl = uvw_3d.shape[0]
    vis_3d = (
        rng.standard_normal((nbl, n_chan, n_time))
        + 1j * rng.standard_normal((nbl, n_chan, n_time))
    ).astype(np.complex64)
    wgt_3d = np.ones((nbl, n_chan, n_time), dtype=np.float32)
    # Leading flagged block simulating scan-start flags
    wgt_3d[:, :, :24] = 0.0
    vis_3d[:, :, :24] = 0.0
    times = np.arange(n_time, dtype=np.float64) * dt

    dm_trials = [0.0, 500.0, 1000.0]

    # Direct-raster subbanded (CPU)
    for dm_val, cube in gpu_transient.iter_chunk_dirty_cubes_direct_raster(
        vis_3d=vis_3d,
        wgt_3d=wgt_3d,
        uvw_3d=uvw_3d,
        chan_freq=freqs_hz,
        dt=dt,
        dm_trials=dm_trials,
        npix_x=npix,
        npix_y=npix,
        pixsize_x=pix_rad,
        pixsize_y=pix_rad,
        dedisp_mode="subbanded",
        nsubbands=16,
        raster_mode="wgridder",
        epsilon=1e-5,
        do_wgridding=False,
        min_valid_channels=8,
        device="cpu",
        nthreads=1,
    ):
        plan = dedisp.DedispersionPlan(
            freqs_hz, dt, dm_min=0.0, dm_max=1000.0, dedisp_mode="subbanded", n_subbands=16
        )
        max_d = int(np.max(plan.get_inter_delays(dm_val, align_to="fmax")))
        if max_d > 0:
            # Tail frames must be strictly zeroed
            assert np.all(cube[n_time - max_d :] == 0.0)
        # Leading flagged edge must not leak low-subband partial frames
        assert np.all(cube[:20] == 0.0)

        dets, _ = detection.boxcar_search_time(
            times,
            cube,
            widths=[1, 2, 4, 8],
            threshold_sigma=6.5,
            subtract_mean_per_pixel=True,
            std_mode="spatial_per_window",
            use_local_threshold=False,
            dm=dm_val,
        )
        # No detection may overlap the masked edges
        for d in dets:
            assert d["t0_idx"] >= 20
            if max_d > 0:
                assert d["t1_idx_excl"] <= n_time - max_d

        # Welford count must exclude all zeroed edge frames
        c_arr = np.zeros((npix, npix), dtype=np.int64)
        m_arr = np.zeros((npix, npix), dtype=np.float64)
        M2_arr = np.zeros((npix, npix), dtype=np.float64)
        ema = np.full((npix, npix), np.nan, dtype=np.float64)
        alphas = np.zeros(n_time, dtype=np.float64)
        kernels.welford_update_cube(c_arr, m_arr, M2_arr, ema, cube, alphas, do_highpass=False)
        n_nonzero_frames = int(np.sum(np.any(cube != 0.0, axis=(1, 2))))
        assert int(np.max(c_arr)) <= n_nonzero_frames

    # CPU wgridder (imaging.grid_chunk_cube) at DM=1000
    cube_wg = imaging.grid_chunk_cube(
        vis_3d=vis_3d,
        wgt_3d=wgt_3d,
        uvw_3d=uvw_3d,
        chan_freq=freqs_hz,
        dt=dt,
        dm=1000.0,
        npix_x=npix,
        npix_y=npix,
        pixsize_x=pix_rad,
        pixsize_y=pix_rad,
        epsilon=1e-5,
        do_wgridding=False,
        nthreads=1,
        min_valid_channels=8,
    )
    max_d_1000 = int(np.max(dedisp.get_dm_delays(freqs_hz, 1000.0, dt, align_to="fmax")))
    assert np.all(cube_wg[n_time - max_d_1000 :] == 0.0)
    assert np.all(cube_wg[:20] == 0.0)


def test_dispersed_pulse_strictly_inside_valid_interior_recovered():
    """
    Inject a dispersed point-source pulse strictly inside the valid interior
    (right near the right-hand dedispersion boundary) and verify full recovery
    without off-by-one shift or sensitivity loss.
    """
    n_chan, n_time = 64, 128
    npix = 48
    pix_rad = np.deg2rad(60.0 / 3600.0)
    freqs_hz, uvw_3d, dt = _make_askap_geometry(
        n_ant=8, n_chan=n_chan, n_time=n_time, dt=0.1106, seed=21
    )
    nbl = uvw_3d.shape[0]
    true_dm = 500.0
    delays = dedisp.get_dm_delays(freqs_hz, true_dm, dt, align_to="fmax")
    max_d = int(np.max(delays))
    # Place pulse 2 samples inside the valid right-hand boundary
    pulse_t0 = n_time - 1 - max_d - 2
    assert pulse_t0 + max_d < n_time

    rng = np.random.default_rng(55)
    vis_3d = (
        0.05 * (rng.standard_normal((nbl, n_chan, n_time)) + 1j * rng.standard_normal((nbl, n_chan, n_time)))
    ).astype(np.complex64)
    wgt_3d = np.ones((nbl, n_chan, n_time), dtype=np.float32)

    l_rad = np.deg2rad(0.12)
    m_rad = np.deg2rad(-0.08)
    n_m1 = np.sqrt(max(0.0, 1.0 - l_rad * l_rad - m_rad * m_rad)) - 1.0
    for c in range(n_chan):
        t_arr = pulse_t0 + int(delays[c])
        lam = C_LIGHT / freqs_hz[c]
        phase = -2.0j * np.pi * (
            uvw_3d[:, 0, t_arr] * l_rad + uvw_3d[:, 1, t_arr] * m_rad + uvw_3d[:, 2, t_arr] * n_m1
        ) / lam
        vis_3d[:, c, t_arr] += (5.0 * np.exp(phase)).astype(np.complex64)

    cubes = dict(
        gpu_transient.iter_chunk_dirty_cubes_direct_raster(
            vis_3d=vis_3d,
            wgt_3d=wgt_3d,
            uvw_3d=uvw_3d,
            chan_freq=freqs_hz,
            dt=dt,
            dm_trials=[0.0, true_dm],
            npix_x=npix,
            npix_y=npix,
            pixsize_x=pix_rad,
            pixsize_y=pix_rad,
            dedisp_mode="subbanded",
            nsubbands=16,
            raster_mode="wgridder",
            epsilon=1e-5,
            do_wgridding=False,
            min_valid_channels=8,
            device="cpu",
            nthreads=1,
        )
    )
    cube_dm = cubes[true_dm]
    t_peak, _, _ = np.unravel_index(int(np.argmax(cube_dm)), cube_dm.shape)
    assert abs(int(t_peak) - pulse_t0) <= 1
    assert float(np.max(cube_dm)) > 2.5 * float(np.max(cubes[0.0]))
    # Tail beyond valid interior is strictly zero
    assert np.all(cube_dm[n_time - max_d :] == 0.0)


def test_boxcar_mean_subtraction_ignores_zero_frames():
    """
    Verify CPU boxcar search excludes zero-padded frames from per-pixel mean
    subtraction and rejects any window straddling a zero frame.
    """
    rng = np.random.default_rng(77)
    T, Ny, Nx = 64, 32, 32
    times = np.arange(T, dtype=np.float64) * 0.11
    # Constant DC offset + small noise on valid frames, zero on leading/trailing edges
    cube = (10.0 + 0.1 * rng.standard_normal((T, Ny, Nx))).astype(np.float32)
    cube[:16] = 0.0
    cube[48:] = 0.0

    dets, snr_cubes = detection.boxcar_search_time(
        times,
        cube,
        widths=[1, 4, 8],
        threshold_sigma=6.0,
        return_snr_cubes=True,
        subtract_mean_per_pixel=True,
        std_mode="spatial_per_window",
        use_local_threshold=False,
    )
    assert len(dets) == 0
    for w, sc in snr_cubes.items():
        # Any window overlapping [:16] or [48:] must have SNR == 0
        assert np.all(sc[:16] == 0.0)
        assert np.all(sc[48 - w + 1 :] == 0.0)


@pytest.mark.skipif(not gpu_raster.is_cuda_available(), reason="CUDA device unavailable")
def test_gpu_edge_masking_and_boxcar_welford():
    """
    Verify GPU subbanded dedispersion, boxcar search, and Welford variance
    strictly mask chunk/scan edges and leading flagged blocks with zero edge
    false positives while recovering an interior dispersed pulse.
    """
    import cupy as cp
    from fastducc import gpu_detection

    rng = np.random.default_rng(2026)
    n_chan, n_time = 64, 128
    npix = 48
    pix_rad = np.deg2rad(60.0 / 3600.0)
    freqs_hz, uvw_3d, dt = _make_askap_geometry(
        n_ant=8, n_chan=n_chan, n_time=n_time, dt=0.1106, seed=31
    )
    nbl = uvw_3d.shape[0]
    vis_3d = (
        rng.standard_normal((nbl, n_chan, n_time))
        + 1j * rng.standard_normal((nbl, n_chan, n_time))
    ).astype(np.complex64)
    wgt_3d = np.ones((nbl, n_chan, n_time), dtype=np.float32)
    wgt_3d[:, :, :24] = 0.0
    vis_3d[:, :, :24] = 0.0
    times = np.arange(n_time, dtype=np.float64) * dt

    for dm_val, d_cube in gpu_transient.iter_chunk_dirty_cubes_direct_raster(
        vis_3d=vis_3d,
        wgt_3d=wgt_3d,
        uvw_3d=uvw_3d,
        chan_freq=freqs_hz,
        dt=dt,
        dm_trials=[0.0, 500.0, 1000.0],
        npix_x=npix,
        npix_y=npix,
        pixsize_x=pix_rad,
        pixsize_y=pix_rad,
        dedisp_mode="subbanded",
        nsubbands=16,
        raster_mode="wgridder",
        epsilon=1e-5,
        do_wgridding=False,
        min_valid_channels=8,
        device="cuda",
        return_device=True,
    ):
        cube_h = cp.asnumpy(d_cube)
        plan = dedisp.DedispersionPlan(
            freqs_hz, dt, dm_min=0.0, dm_max=1000.0, dedisp_mode="subbanded", n_subbands=16
        )
        max_d = int(np.max(plan.get_inter_delays(dm_val, align_to="fmax")))
        if max_d > 0:
            assert np.all(cube_h[n_time - max_d :] == 0.0)
        assert np.all(cube_h[:20] == 0.0)

        dets_by_w = gpu_detection.boxcar_search_and_nms_gpu(
            times=times,
            d_cube=d_cube,
            widths=[1, 2, 4, 8],
            threshold_sigma=6.5,
            subtract_mean_per_pixel=True,
            use_local_threshold=False,
            dm=dm_val,
        )
        for dets in dets_by_w.values():
            for d in dets:
                assert d["t0_idx"] >= 20
                if max_d > 0:
                    assert d["t1_idx_excl"] <= n_time - max_d

        c_gpu, _, _, _ = gpu_detection.welford_update_cube_gpu(
            d_cube, times, var_highpass_cutoff_sec=30.0
        )
        n_nonzero = int(np.sum(np.any(cube_h != 0.0, axis=(1, 2))))
        assert int(np.max(c_gpu)) <= n_nonzero
