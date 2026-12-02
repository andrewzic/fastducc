"""Unit tests for metadata validation of explicit h5_index lookups in CandidateStore."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from fastducc.candidate_store import CandidateHDF5Writer, CandidateStore


def _make_meta(srcname: str, beam: str, dm: float, period_s: float, snr: float, x: int, y: int) -> dict:
    return {
        "srcname": srcname,
        "beam": beam,
        "dm": dm,
        "period_s": period_s,
        "f_hz": 1.0 / period_s,
        "snr": snr,
        "x": x,
        "y": y,
    }


def _make_arrays(n_freq: int = 32, cut: int = 8) -> dict:
    return {
        "cut_on": np.ones((cut, cut), dtype=np.float32),
        "cut_off": np.zeros((cut, cut), dtype=np.float32),
        "spec_1d": np.ones(n_freq, dtype=np.float32),
    }


def test_find_candidate_index_validates_stale_h5_index(tmp_path: Path) -> None:
    """Stale h5_index pointing to a different candidate must fall back to predicate matching."""
    h5_path = tmp_path / "test_nufft_candidates.h5"
    freqs = np.linspace(0.1, 2.5, 32, dtype=np.float64)
    with CandidateHDF5Writer(
        h5_path,
        method="nufft",
        freqs_hz=freqs,
        cutout_size=8,
        sbid="SB82436",
        has_off_cutout=True,
    ) as w:
        w.append_batch(
            [
                _make_meta("J184226.1-040018.6", "beam06", 230.90, 1.839673, 90.9, 100, 100),
                _make_meta("J184533.8-043443.8", "beam06", 230.90, 0.486725, 25.7, 183, 267),
            ],
            [_make_arrays(), _make_arrays()],
        )

    with CandidateStore(h5_path) as st:
        # Stale h5_index=0 actually holds J1842-0359 (P=1.84s); lookup for J1845-0434 (P=0.487s)
        # must reject index 0 and resolve index 1.
        idx = st.find_candidate_index(
            h5_index=0,
            srcname="J184534.1-043444.4",
            beam="beam06",
            dm=230.90,
            period_s=0.486725,
        )
        assert idx == 1

        # Valid h5_index=1 matching metadata is accepted directly.
        idx_ok = st.find_candidate_index(
            h5_index=1,
            srcname="J184534.1-043444.4",
            beam="beam06",
            dm=230.90,
            period_s=0.486725,
        )
        assert idx_ok == 1

        # Stale h5_index=0 for a candidate not present at all must return None (not index 0).
        idx_missing = st.find_candidate_index(
            h5_index=0,
            srcname="J173145.4-234457.1",
            beam="beam03",
            dm=0.0,
            period_s=0.760658,
        )
        assert idx_missing is None
