import numpy as np

from fastducc import detection, filters


def test_nms_periodicity_candidates_suppresses_local_and_distant_psf_sidelobes():
    df = 1.0 / 7200.0
    k0 = 6122
    f0 = k0 * df

    rows = [
        # Main pulsar peak
        {"y": 133, "x": 163, "snr": 81.7, "f_hz": f0, "k_idx": k0},
        # Inner sidelobe within nms_radius=10
        {"y": 137, "x": 161, "snr": 10.9, "f_hz": f0 * 1.01, "k_idx": k0 + 60},
        # Distant PSF sidelobes at exact same spin frequency (r=13..73 px)
        {"y": 141, "x": 173, "snr": 15.1, "f_hz": f0, "k_idx": k0},
        {"y": 124, "x": 152, "snr": 12.6, "f_hz": f0, "k_idx": k0},
        {"y": 154, "x": 181, "snr": 7.6, "f_hz": (k0 + 1) * df, "k_idx": k0 + 1},
        {"y": 206, "x": 163, "snr": 7.5, "f_hz": f0, "k_idx": k0},
        # Distant PSF sidelobe triggering at exact 2nd harmonic
        {"y": 148, "x": 163, "snr": 9.0, "f_hz": (2 * k0) * df, "k_idx": 2 * k0},
        # Independent pulsar at a different spin frequency (must survive)
        {"y": 220, "x": 200, "snr": 14.2, "f_hz": 1.3721, "k_idx": int(round(1.3721 / df))},
        # Independent pulsar even within nms_radius=10 at an unrelated frequency (must survive)
        {"y": 135, "x": 165, "snr": 11.5, "f_hz": 0.5123, "k_idx": int(round(0.5123 / df))},
    ]

    kept = filters.nms_periodicity_candidates(
        rows,
        nms_radius=10,
        sidelobe_nms_radius=None,
        sidelobe_freq_tol_bins=2,
        df_hz=df,
        kmin=0,
        max_harm=8,
    )

    assert len(kept) == 3
    assert [(r["y"], r["x"]) for r in kept] == [(133, 163), (220, 200), (135, 165)]


def test_nms_periodicity_candidates_sidelobe_radius_control():
    df = 1.0 / 7200.0
    k0 = 6122
    f0 = k0 * df

    rows = [
        {"y": 100, "x": 100, "snr": 50.0, "f_hz": f0, "k_idx": k0},
        {"y": 100, "x": 120, "snr": 12.0, "f_hz": f0, "k_idx": k0},  # r = 20 px
        {"y": 100, "x": 150, "snr": 9.0, "f_hz": f0, "k_idx": k0},   # r = 50 px
    ]

    # Disabled Tier 2 (sidelobe_nms_radius=0): only Tier 1 (nms_radius=10) applies
    kept_disabled = filters.nms_periodicity_candidates(
        rows, nms_radius=10, sidelobe_nms_radius=0, df_hz=df, kmin=0
    )
    assert len(kept_disabled) == 3

    # Bounded Tier 2 (sidelobe_nms_radius=30): suppresses r=20, keeps r=50
    kept_bounded = filters.nms_periodicity_candidates(
        rows, nms_radius=10, sidelobe_nms_radius=30, df_hz=df, kmin=0
    )
    assert [(r["y"], r["x"]) for r in kept_bounded] == [(100, 100), (100, 150)]


def test_detect_periodicity_spatial_snr_applies_nms():
    rng = np.random.default_rng(42)
    ny, nx, nf = 64, 64, 40
    df = 0.01
    f_hz = np.arange(1, nf + 1, dtype=np.float64) * df
    cube = rng.exponential(scale=1.0, size=(ny, nx, nf)).astype(np.float32)

    # Inject bright pulsar at (30, 30), k=10 and PSF sidelobe at (30, 50), k=10
    cube[30, 30, 10] = 80.0
    cube[30, 50, 10] = 25.0
    # Inject independent pulsar at (15, 15), k=27
    cube[15, 15, 27] = 35.0

    dets, _ = detection.detect_periodicity_spatial_snr(
        cube,
        f_hz,
        threshold_sigma=7.0,
        nharm=1,
        use_local_threshold=False,
        nms_radius=10,
        sidelobe_nms_radius=None,
    )
    coords = [(d["y"], d["x"]) for d in dets]
    assert (30, 30) in coords
    assert (15, 15) in coords
    assert (30, 50) not in coords
