"""Tests for /pdmp/<idx>/ schema v2.0 extension and atomic attachment helper."""

from __future__ import annotations

import math

import h5py
import numpy as np
import pytest
from astropy.wcs import WCS

from fastducc.candidate_store import (
    CandidateHDF5Writer,
    attach_pdmp_to_candidate_h5,
    open_candidates,
)


def _make_wcs(ra0: float = 180.0, dec0: float = -30.0, npix: int = 128) -> WCS:
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---SIN", "DEC--SIN"]
    w.wcs.cunit = ["deg", "deg"]
    w.wcs.crpix = [npix / 2.0 + 1.0, npix / 2.0 + 1.0]
    w.wcs.crval = [ra0, dec0]
    w.wcs.cdelt = [-22.0 / 3600.0, 22.0 / 3600.0]
    return w


def _create_sample_store(path):
    wcs = _make_wcs()
    with CandidateHDF5Writer(
        path,
        method="nufft",
        cutout_size=16,
        npix_x=128,
        npix_y=128,
        wcs_full=wcs,
        sbid="SB82418",
        field="FIELD_A",
        is_consolidated=True,
    ) as w:
        for i in range(3):
            w.append_candidate(
                {
                    "cand_idx": i + 1,
                    "srcname": f"cand_{i:02d}",
                    "beam": "beam00",
                    "snr": 15.0 - i,
                    "dm": 25.0 + i,
                    "period_s": 0.5 + 0.1 * i,
                    "x": 64,
                    "y": 64,
                    "ra_deg": 180.0,
                    "dec_deg": -30.0,
                },
                cutout=np.ones((16, 16), dtype=np.float32) * (i + 1),
            )


def test_attach_pdmp_round_trip(tmp_path):
    h5_path = tmp_path / "FIELD_A.SB82418_obs_nufft_consolidated_candidates.h5"
    _create_sample_store(h5_path)

    # Before attachment, .pdmp is None for all records
    with open_candidates(h5_path) as store:
        assert store[0].pdmp is None
        assert store[1].pdmp is None
        assert store[2].pdmp is None

    rng = np.random.default_rng(42)
    payload_0 = {
        # Refinement scalars
        "best_p": 0.5001234,
        "err_p": 1.2e-6,
        "best_dm": 25.4,
        "err_dm": 0.35,
        "p_ref": 0.5,
        "dm_ref": 25.0,
        "best_snr": 18.7,
        "best_pdot": 0.0,
        "w50_ms": 12.3,
        "w10_ms": 28.1,
        "duty_cycle": 0.0246,
        "nbins": 64,
        "pdmp_rms": 0.42,
        "best_pulse_width_bins": 3,
        # Vetting scalars (including None, NaN, bool, str, int, float)
        "verdict": "LIKELY_ASTRO",
        "morphology_score": 0.91,
        "gini": 0.18,
        "modulation_index": 0.31,
        "n_active_subbands": 28,
        "dm_contrast": 3.4,
        "radon_snr_peak": 16.2,
        "vertical_coherence": 2.9,
        "freq_vertical_coherence": 2.5,
        "temporal_occupancy": 0.85,
        "is_broadband": True,
        "has_dm_coherence": True,
        "is_time_persistent": True,
        "snr_ratio": None,
        "has_snr_coherence": False,
        # Arrays
        "subint_vs_phase": rng.normal(size=(16, 64)).astype(np.float32),
        "subband_vs_phase": rng.normal(size=(16, 64)).astype(np.float32),
        "subint_times": np.linspace(0.0, 600.0, 16, dtype=np.float64),
        "sub_freqs": np.linspace(800.0, 1088.0, 16, dtype=np.float64),
        "sub_mask": np.array([True] * 14 + [False, False], dtype=bool),
        "best_profile": rng.normal(size=(64,)).astype(np.float32),
        "snr_map": rng.normal(size=(11, 11)).astype(np.float32),
        "dp_grid": np.linspace(-1e-4, 1e-4, 11, dtype=np.float64),
        "ddm_grid": np.linspace(-5.0, 5.0, 11, dtype=np.float64),
        "active_energies_sorted": np.array([], dtype=np.float32),
        "radon_butterfly": rng.normal(size=(9, 64)).astype(np.float32),
        "radon_ddm_grid": np.linspace(-10.0, 10.0, 9, dtype=np.float64),
        "radon_profile": rng.normal(size=(9,)).astype(np.float32),
        "hough_angles_deg": np.linspace(-90.0, 90.0, 37, dtype=np.float64),
        "hough_profile": rng.normal(size=(37,)).astype(np.float32),
        "hough_freq_profile": rng.normal(size=(37,)).astype(np.float32),
    }
    payload_2 = {
        "best_p": 0.7001,
        "best_snr": float("nan"),
        "verdict": "RFI",
        "is_broadband": False,
        "best_profile": np.zeros(32, dtype=np.float32),
    }

    attach_pdmp_to_candidate_h5(h5_path, {0: payload_0, 2: payload_2})

    # No leftover temporary files
    leftover = [p for p in tmp_path.iterdir() if ".tmp." in p.name]
    assert leftover == []

    # Verify LZF compression on non-empty datasets
    with h5py.File(h5_path, "r") as f:
        assert "pdmp" in f
        assert f["pdmp"]["0"]["subint_vs_phase"].compression == "lzf"
        assert f["pdmp"]["0"]["sub_mask"].dtype == np.bool_
        assert f["pdmp"]["0"]["active_energies_sorted"].shape == (0,)

    # Verify lazy read-back via CandidateStore
    with open_candidates(h5_path) as store:
        assert store[1].pdmp is None

        p0 = store[0].pdmp
        assert p0 is not None
        assert p0["verdict"] == "LIKELY_ASTRO"
        assert p0["nbins"] == 64 and isinstance(p0["nbins"], int)
        assert p0["is_broadband"] is True
        assert p0["has_snr_coherence"] is False
        assert p0["snr_ratio"] is None
        assert math.isclose(p0["best_p"], 0.5001234, rel_tol=1e-9)
        assert np.allclose(p0["subint_vs_phase"], payload_0["subint_vs_phase"])
        assert np.allclose(p0["dp_grid"], payload_0["dp_grid"])
        assert np.array_equal(p0["sub_mask"], payload_0["sub_mask"])
        assert p0["active_energies_sorted"].shape == (0,)

        p2 = store[2].pdmp
        assert p2 is not None
        assert p2["verdict"] == "RFI"
        assert p2["is_broadband"] is False
        assert math.isnan(p2["best_snr"])
        assert np.array_equal(p2["best_profile"], payload_2["best_profile"])


def test_attach_pdmp_invalid_index_preserves_original(tmp_path):
    h5_path = tmp_path / "FIELD_A.SB82418_obs_nufft_consolidated_candidates.h5"
    _create_sample_store(h5_path)

    with pytest.raises(IndexError):
        attach_pdmp_to_candidate_h5(h5_path, {99: {"best_p": 1.0}})

    leftover = [p for p in tmp_path.iterdir() if ".tmp." in p.name]
    assert leftover == []
    with open_candidates(h5_path) as store:
        assert store.n_candidates == 3
        assert store[0].pdmp is None
