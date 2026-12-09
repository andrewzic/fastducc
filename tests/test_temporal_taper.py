# -*- coding: utf-8 -*-
"""Unit tests for fastducc.temporal_taper."""

from __future__ import annotations

import math
import numpy as np
import pytest

from fastducc.temporal_taper import (
    HAS_CUPY,
    apply_temporal_taper_cpu,
    apply_temporal_taper_gpu,
    compute_scan_taper_weights,
    detect_scan_segments_cpu,
    detect_scan_segments_gpu,
    evaluate_window_1d,
    normalise_taper_mode,
    normalise_taper_window,
)


def _has_cuda_device() -> bool:
    if not HAS_CUPY:
        return False
    try:
        import cupy as cp

        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def test_window_validation_and_shapes():
    assert normalise_taper_window(None) == "none"
    assert normalise_taper_window("boxcar") == "none"
    assert normalise_taper_window("Blackman-Harris") == "blackman_harris"
    assert normalise_taper_mode("SCAN") == "scan"
    assert normalise_taper_mode("cell") == "cell"

    with pytest.raises(ValueError):
        normalise_taper_window("bogus_window")
    with pytest.raises(ValueError):
        normalise_taper_mode("bogus_mode")

    u = np.linspace(0.0, 1.0, 201)
    for win in ("none", "tukey", "hann", "blackman_harris", "kaiser"):
        w = evaluate_window_1d(u, win, alpha=0.2, beta=6.0)
        assert w.shape == u.shape
        assert np.all(np.isfinite(w))
        assert np.all(w >= -1e-12)
        # Symmetry
        np.testing.assert_allclose(w, w[::-1], atol=1e-12)
        # Peak at midpoint == 1.0
        assert math.isclose(float(w[100]), 1.0, rel_tol=1e-6, abs_tol=1e-6)

    # Tukey(alpha=1.0) == Hann
    np.testing.assert_allclose(
        evaluate_window_1d(u, "tukey", alpha=1.0),
        evaluate_window_1d(u, "hann"),
        atol=1e-12,
    )
    # Hann endpoints are zero
    w_hann = evaluate_window_1d(u, "hann")
    assert abs(w_hann[0]) < 1e-12 and abs(w_hann[-1]) < 1e-12


def test_scan_segment_detection_and_straggler_filtering():
    dt = 0.1
    # 3 main scans of 100 s separated by 90 s gaps, plus a 5-sample straggler
    s0 = np.arange(0, 1000) * dt
    straggler = 107.0 + np.arange(5) * dt
    s1 = 190.0 + np.arange(0, 1000) * dt
    s2 = 380.0 + np.arange(0, 500) * dt
    times = np.concatenate([s0, straggler, s1, s2])

    segs = detect_scan_segments_cpu(times, gap_thresh_s=5.0, dt=dt, min_samples=16)
    assert segs.shape == (3, 2)
    np.testing.assert_allclose(segs[0], [0.0, 99.9], atol=0.15)
    np.testing.assert_allclose(segs[1], [190.0, 289.9], atol=0.15)
    np.testing.assert_allclose(segs[2], [380.0, 429.9], atol=0.15)

    w, stats = compute_scan_taper_weights(
        times, window="tukey", alpha=0.2, gap_thresh_s=5.0, dt=dt, min_samples=16, normalise=True
    )
    assert stats["n_segments"] == 3
    # Straggler samples should be zeroed
    assert np.all(w[1000:1005] == 0.0)
    # RMS weight after normalisation must be 1.0
    assert math.isclose(float(np.sqrt(np.mean(w.astype(np.float64) ** 2))), 1.0, rel_tol=1e-5)


def test_white_noise_floor_unbiased_across_windows():
    rng = np.random.default_rng(2026)
    dt = 0.1
    # Two 200-sample scans with a 30 s gap
    t = np.concatenate([np.arange(200) * dt, 50.0 + np.arange(200) * dt])
    n_cells = 128
    vis_times = np.tile(t, n_cells)
    offsets = np.arange(n_cells + 1, dtype=np.uint64) * t.size
    base_vis = (rng.standard_normal(vis_times.size) + 1j * rng.standard_normal(vis_times.size)).astype(
        np.complex64
    )

    # Expected white-noise power per sample: E[|v|^2] = 2.0
    base_power = float(np.mean(np.abs(base_vis) ** 2))

    for win in ("tukey", "hann", "blackman_harris", "kaiser"):
        for mode in ("scan", "cell"):
            vis = base_vis.copy()
            stats = apply_temporal_taper_cpu(
                vis,
                vis_times,
                local_offsets=offsets,
                window=win,
                mode=mode,
                alpha=0.2,
                beta=6.0,
                gap_thresh_s=5.0,
                dt=dt,
                min_samples=16,
                normalise=True,
            )
            tapered_power = float(np.mean(np.abs(vis) ** 2))
            assert abs(tapered_power - base_power) / base_power < 0.03, (
                f"Noise floor biased for {win}/{mode}: {tapered_power} vs {base_power}"
            )
            assert stats["enbw"] >= 1.0


def test_scan_taper_suppresses_f_minus_2_sidelobes():
    dt = 0.2
    # 4 scans of 400 s separated by 100 s gaps
    scans = [k * 500.0 + np.arange(2000) * dt for k in range(4)]
    t = np.concatenate(scans)
    dc_sig = np.ones(t.size, dtype=np.complex64)

    # Evaluate power spectrum on a grid from 0.01 to 0.2 Hz
    freqs = np.linspace(0.01, 0.20, 400)
    phase = np.exp(-2j * np.pi * freqs[:, None] * t[None, :])

    p_box = np.abs(phase @ dc_sig) ** 2
    p_box /= np.abs(np.sum(dc_sig)) ** 2

    sig_tukey = dc_sig.copy()
    apply_temporal_taper_cpu(sig_tukey, t, window="tukey", mode="scan", alpha=0.2, gap_thresh_s=5.0, dt=dt)
    p_tukey = np.abs(phase @ sig_tukey) ** 2
    p_tukey /= np.abs(np.sum(sig_tukey)) ** 2

    sig_hann = dc_sig.copy()
    apply_temporal_taper_cpu(sig_hann, t, window="hann", mode="scan", gap_thresh_s=5.0, dt=dt)
    p_hann = np.abs(phase @ sig_hann) ** 2
    p_hann /= np.abs(np.sum(sig_hann)) ** 2

    # High-frequency sidelobes (0.05..0.20 Hz) should be strongly suppressed
    hi = freqs >= 0.05
    assert np.median(p_tukey[hi]) < 0.05 * np.median(p_box[hi])
    assert np.median(p_hann[hi]) < 0.01 * np.median(p_box[hi])


def test_cell_taper_handles_independent_subtracks():
    dt = 0.1
    # Cell 0: one long track (100 samples)
    t0 = np.arange(100) * dt
    # Cell 1: one 40-sample track, gap, 5-sample straggler, gap, 40-sample track
    t1 = np.concatenate([np.arange(40) * dt, 20.0 + np.arange(5) * dt, 40.0 + np.arange(40) * dt])
    vis_times = np.concatenate([t0, t1])
    offsets = np.array([0, t0.size, t0.size + t1.size], dtype=np.uint64)
    vis = np.ones(vis_times.size, dtype=np.complex64)

    stats = apply_temporal_taper_cpu(
        vis,
        vis_times,
        local_offsets=offsets,
        window="hann",
        mode="cell",
        gap_thresh_s=5.0,
        dt=dt,
        min_samples=16,
        normalise=True,
    )
    assert stats["n_segments"] == 4
    # Straggler in Cell 1 (indices 100+40 .. 100+45) must be zeroed
    assert np.all(vis[140:145] == 0.0)
    # Endpoints of each retained track must be zero under Hann
    assert abs(vis[0]) < 1e-6 and abs(vis[99]) < 1e-6
    assert abs(vis[100]) < 1e-6 and abs(vis[139]) < 1e-6
    assert abs(vis[145]) < 1e-6 and abs(vis[184]) < 1e-6
    # RMS weight == 1.0
    assert math.isclose(float(np.sqrt(np.mean(np.abs(vis) ** 2))), 1.0, rel_tol=1e-5)


@pytest.mark.skipif(not _has_cuda_device(), reason="CUDA GPU not available")
def test_gpu_cpu_taper_parity():
    import cupy as cp

    rng = np.random.default_rng(7)
    dt = 0.1
    t_cell0 = np.concatenate([np.arange(150) * dt, 40.0 + np.arange(150) * dt])
    t_cell1 = np.concatenate([5.0 + np.arange(80) * dt, 45.0 + np.arange(6) * dt, 60.0 + np.arange(90) * dt])
    vis_times = np.concatenate([t_cell0, t_cell1])
    offsets = np.array([0, t_cell0.size, vis_times.size], dtype=np.uint64)
    base_vis = (rng.standard_normal(vis_times.size) + 1j * rng.standard_normal(vis_times.size)).astype(
        np.complex64
    )

    segs_cpu = detect_scan_segments_cpu(vis_times, gap_thresh_s=5.0, dt=dt, min_samples=16)
    segs_gpu = detect_scan_segments_gpu(cp.asarray(vis_times), gap_thresh_s=5.0, dt=dt, min_samples=16)
    assert segs_cpu.shape == segs_gpu.shape
    np.testing.assert_allclose(segs_gpu, segs_cpu, atol=0.2)

    for win in ("tukey", "hann", "blackman_harris", "kaiser"):
        for mode in ("scan", "cell"):
            v_cpu = base_vis.copy()
            s_cpu = apply_temporal_taper_cpu(
                v_cpu,
                vis_times,
                local_offsets=offsets,
                window=win,
                mode=mode,
                alpha=0.2,
                beta=6.0,
                gap_thresh_s=5.0,
                dt=dt,
                min_samples=16,
                normalise=True,
                scan_segments=segs_cpu if mode == "scan" else None,
            )

            d_vis = cp.asarray(base_vis.copy())
            s_gpu = apply_temporal_taper_gpu(
                d_vis,
                cp.asarray(vis_times),
                d_offsets=cp.asarray(offsets),
                window=win,
                mode=mode,
                alpha=0.2,
                beta=6.0,
                gap_thresh_s=5.0,
                dt=dt,
                min_samples=16,
                normalise=True,
                scan_segments=segs_cpu if mode == "scan" else None,
            )
            np.testing.assert_allclose(cp.asnumpy(d_vis), v_cpu, rtol=1e-4, atol=1e-5)
            assert math.isclose(s_gpu["rms_weight"], s_cpu["rms_weight"], rel_tol=1e-4)
            assert math.isclose(s_gpu["enbw"], s_cpu["enbw"], rel_tol=1e-4)
