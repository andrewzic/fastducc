# -*- coding: utf-8 -*-
"""Unit and integration tests for embedding full-observation dynamic spectra into consolidated HDF5s."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import h5py
import numpy as np
import pytest

from fastducc.candidate_store import (
    CandidateHDF5Writer,
    DynamicSpectrum,
    attach_dynspecs_to_candidate_h5,
    consolidate_candidate_h5,
    enrich_consolidated_h5_with_dynspecs,
    open_candidates,
)


def _write_trial_h5(path: Path, beam: str, dm: float, srcname: str, ra_deg: float, dec_deg: float) -> Path:
    with CandidateHDF5Writer(
        path,
        method="nufft",
        freqs_hz=np.linspace(0.1, 10.0, 64, dtype=np.float64),
        cutout_size=16,
        beam=beam,
        dm=dm,
        sbid="SB99999",
        field="TEST_FIELD",
    ) as writer:
        writer.append_batch(
            [
                {
                    "cand_idx": 0,
                    "srcname": srcname,
                    "beam": beam,
                    "dm": dm,
                    "snr": 12.5,
                    "period_s": 1.2345,
                    "f_hz": 1.0 / 1.2345,
                    "ra_deg": ra_deg,
                    "dec_deg": dec_deg,
                    "x": 100,
                    "y": 120,
                }
            ],
            [
                {
                    "cut_on": np.ones((16, 16), dtype=np.float32),
                    "cut_off": np.zeros((16, 16), dtype=np.float32),
                    "spec_1d": np.linspace(0.0, 10.0, 64, dtype=np.float32),
                }
            ],
        )
    return path


def test_attach_dynspecs_and_preserve_on_reconsolidation(tmp_path: Path) -> None:
    trial_b0 = _write_trial_h5(
        tmp_path / "test_nufft_beam00_dm010.00_candidates.h5",
        beam="beam00",
        dm=10.0,
        srcname="J180000-290000",
        ra_deg=270.0,
        dec_deg=-29.0,
    )
    trial_b1 = _write_trial_h5(
        tmp_path / "test_nufft_beam01_dm025.00_candidates.h5",
        beam="beam01",
        dm=25.0,
        srcname="J180500-291000",
        ra_deg=271.25,
        dec_deg=-29.1667,
    )

    exemplars = [
        {"srcname": "J180000-290000", "beam": "beam00", "dm": 10.0, "period_s": 1.2345, "x": 100, "y": 120},
        {"srcname": "J180500-291000", "beam": "beam01", "dm": 25.0, "period_s": 1.2345, "x": 100, "y": 120},
    ]

    cons_h5 = tmp_path / "TEST_FIELD.SB99999_obs_nufft_consolidated_candidates.h5"
    _, matched = consolidate_candidate_h5([trial_b0, trial_b1], exemplars, cons_h5, method="nufft")
    assert len(matched) == 2

    # Initially no /dynspecs/ present
    with open_candidates(cons_h5) as store:
        assert store[0].dynspec is None
        assert store[1].dynspec is None

    rng = np.random.default_rng(42)
    nt, nf = 120, 48
    ds0 = DynamicSpectrum(
        data=rng.standard_normal((nt, nf)).astype(np.float32),
        time=np.arange(nt, dtype=np.float64) * 0.1,
        freq=np.linspace(800.0, 1088.0, nf, dtype=np.float64),
        time_raw=5.2e9 + np.arange(nt, dtype=np.float64) * 0.1,
    )
    ds1 = {
        "data": rng.standard_normal((nt, nf)).astype(np.float32),
        "time": np.arange(nt, dtype=np.float64) * 0.1,
        "freq": np.linspace(800.0, 1088.0, nf, dtype=np.float64),
        "time_raw": 5.2e9 + np.arange(nt, dtype=np.float64) * 0.1,
    }

    attach_dynspecs_to_candidate_h5(cons_h5, {0: ds0, 1: ds1})

    # Verify schema dtypes, LZF compression, and CandidateStore.dynspec readback
    with h5py.File(cons_h5, "r") as hf:
        assert hf["dynspecs/0/data"].dtype == np.float32
        assert hf["dynspecs/0/data"].compression == "lzf"
        assert hf["dynspecs/0/time"].dtype == np.float64
        assert hf["dynspecs/0/freq"].dtype == np.float64
        assert hf["dynspecs/0/time_raw"].dtype == np.float64

    with open_candidates(cons_h5) as store:
        got0 = store[0].dynspec
        got1 = store[1].dynspec
        assert got0 is not None and got1 is not None
        np.testing.assert_allclose(got0.data, ds0.data)
        np.testing.assert_allclose(got0.time, ds0.time)
        np.testing.assert_allclose(got0.freq, ds0.freq)
        assert got0.time_raw is not None
        np.testing.assert_allclose(got0.time_raw, ds0.time_raw)
        np.testing.assert_allclose(got1.data, ds1["data"])

    # Attach a synthetic /pdmp/0/ group and verify re-consolidation preserves both /dynspecs/ and /pdmp/
    with h5py.File(cons_h5, "r+") as hf:
        pgrp = hf.require_group("pdmp").create_group("0")
        pgrp.create_dataset("profile", data=np.linspace(0.0, 1.0, 32, dtype=np.float32))
        pgrp.attrs["pdmp_snr"] = 18.4

    _, matched_re = consolidate_candidate_h5([trial_b0, trial_b1], exemplars, cons_h5, method="nufft")
    assert len(matched_re) == 2

    with open_candidates(cons_h5) as store:
        got0_after = store[0].dynspec
        got1_after = store[1].dynspec
        assert got0_after is not None and got1_after is not None
        np.testing.assert_allclose(got0_after.data, ds0.data)
        np.testing.assert_allclose(got1_after.data, ds1["data"])

    with h5py.File(cons_h5, "r") as hf:
        assert "pdmp/0/profile" in hf
        assert float(hf["pdmp/0"].attrs["pdmp_snr"]) == pytest.approx(18.4)


def test_enrich_consolidated_h5_groups_by_beam(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trial_b0 = _write_trial_h5(
        tmp_path / "test_nufft_beam00_dm010.00_candidates.h5",
        beam="beam00",
        dm=10.0,
        srcname="J180000-290000",
        ra_deg=270.0,
        dec_deg=-29.0,
    )
    cons_h5 = tmp_path / "TEST_FIELD.SB99999_obs_nufft_consolidated_candidates.h5"
    exemplars = [{"srcname": "J180000-290000", "beam": "beam00", "dm": 10.0, "period_s": 1.2345, "x": 100, "y": 120}]
    consolidate_candidate_h5([trial_b0], exemplars, cons_h5, method="nufft")

    ms_dir = tmp_path / "native_combined" / "cracoData.TEST.SB99999.beam00.uvsub.ms"
    ms_dir.mkdir(parents=True)

    calls: List[Dict[str, Any]] = []

    def _fake_extract(ms_path: Any, targets: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Dict[str, Any]]:
        calls.append({"ms_path": Path(ms_path), "targets": targets})
        out: Dict[str, Dict[str, Any]] = {}
        for t in targets:
            out[t["id"]] = {
                "data": np.full((64, 32), 2.5, dtype=np.float32),
                "time": np.arange(64, dtype=np.float64) * 0.1,
                "freq": np.linspace(800.0, 1088.0, 32, dtype=np.float64),
                "time_raw": 5.2e9 + np.arange(64, dtype=np.float64) * 0.1,
            }
        return out

    monkeypatch.setattr("fastducc.dynspec.extract_phased_dynamic_spectra_from_ms", _fake_extract)

    summary = enrich_consolidated_h5_with_dynspecs(cons_h5, obs_root=tmp_path)
    assert summary["n_embedded"] == 1
    assert summary["n_missing_ms"] == 0
    assert len(calls) == 1
    assert calls[0]["ms_path"] == ms_dir.resolve()

    with open_candidates(cons_h5) as store:
        ds = store[0].dynspec
        assert ds is not None
        assert ds.data.shape == (64, 32)
        np.testing.assert_allclose(ds.data, 2.5)
