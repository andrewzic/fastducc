"""Unit tests for the standalone fastducc.dynspec Python API and CLI entry point."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.table import Table

from fastducc import cli, dynspec


def _make_fake_spec(cand_id: str = "SRC0", ra_deg: float = 270.4393, dec_deg: float = -29.3478, nt: int = 32, nchan: int = 16) -> Dict[str, Any]:
    times_raw = 5278348900.0 + np.arange(nt, dtype=np.float64) * 0.1
    freqs_mhz = np.linspace(800.0, 1088.0, nchan, dtype=np.float64)
    rng = np.random.default_rng(123)
    data = rng.normal(0.0, 0.05, size=(nt, nchan)).astype(np.float32)
    data[nt // 2, :] += 5.0
    sc = SkyCoord(ra_deg, dec_deg, unit="deg")
    ra_str, dec_str = sc.to_string("hmsdms").split()
    return {
        "data": data,
        "time": times_raw - times_raw[0],
        "time_raw": times_raw,
        "time_mjd": times_raw / 86400.0,
        "freq": freqs_mhz,
        "ra_str": ra_str,
        "dec_str": dec_str,
        "ra_deg": ra_deg,
        "dec_deg": dec_deg,
        "telescope": "ASKAP",
        "pol": "Stokes I",
        "cand_id": cand_id,
        "min_uv_distance_m": 200.0,
    }


def test_parse_skycoord_formats():
    sc_deg = dynspec.parse_skycoord(270.439323, -29.347798)
    assert math.isclose(sc_deg.ra.deg, 270.439323, abs_tol=1e-6)
    assert math.isclose(sc_deg.dec.deg, -29.347798, abs_tol=1e-6)

    sc_num_str = dynspec.parse_skycoord("270.439323", "-29.347798")
    assert math.isclose(sc_num_str.ra.deg, sc_deg.ra.deg, abs_tol=1e-6)

    sc_sex = dynspec.parse_skycoord("18:01:45.4", "-29:20:52.1")
    assert math.isclose(sc_sex.ra.deg, 270.439167, abs_tol=1e-3)
    assert math.isclose(sc_sex.dec.deg, -29.347806, abs_tol=1e-3)

    sc_comb = dynspec.parse_skycoord("18h01m45.4s -29d20m52.1s")
    assert math.isclose(sc_comb.separation(sc_sex).arcsec, 0.0, abs_tol=1e-3)

    sc_obj = dynspec.parse_skycoord(sc_deg)
    assert sc_obj is sc_deg

    with pytest.raises(ValueError):
        dynspec.parse_skycoord("not_a_two_token_coord")
    with pytest.raises(ValueError):
        dynspec.parse_skycoord(sc_deg, -29.0)


def test_normalise_time_range():
    t0, t1 = dynspec._normalise_time_range(time_range=(61091.9, 61092.0))
    assert math.isclose(t0, 61091.9 * 86400.0)
    assert math.isclose(t1, 61092.0 * 86400.0)

    tc = 5278348912.85
    w0, w1 = dynspec._normalise_time_range(t_center=tc, t_window_s=60.0)
    assert math.isclose(w0, tc - 30.0)
    assert math.isclose(w1, tc + 30.0)

    with pytest.raises(ValueError):
        dynspec._normalise_time_range(time_range=(10.0, 5.0))
    with pytest.raises(ValueError):
        dynspec._normalise_time_range(time_range=(1.0, 2.0), t_center=1.5, t_window_s=10.0)
    with pytest.raises(ValueError):
        dynspec._normalise_time_range(t_center=tc, t_window_s=0.0)


def test_load_targets_from_catalogue_formats_and_filters(tmp_path):
    # Minimal standalone user CSV with ra/dec (no beam column, sexagesimal supported)
    user_csv = tmp_path / "sources.csv"
    user_csv.write_text(
        "name,ra,dec,dm,snr\n"
        "J180145.4-292052.1,18:01:45.4,-29:20:52.1,115.45,12.6\n"
        "SRC_B,272.2917,-31.1898,153.94,11.3\n"
        "SRC_LOW,275.0,-27.0,0.0,5.0\n",
        encoding="utf-8",
    )

    rows = dynspec.load_targets_from_catalogue(user_csv, min_snr=8.0)
    assert [r["srcname"] for r in rows] == ["J180145.4-292052.1", "SRC_B"]
    assert all(not r["has_beam"] for r in rows)
    assert math.isclose(rows[0]["ra_deg"], 270.439167, abs_tol=1e-3)
    assert math.isclose(rows[0]["dm"], 115.45, abs_tol=1e-5)

    # Filter by source_id and max_cands
    one = dynspec.load_targets_from_catalogue(user_csv, source_id="SRC_B")
    assert len(one) == 1 and one[0]["srcname"] == "SRC_B"

    top1 = dynspec.load_targets_from_catalogue(user_csv, max_cands=1)
    assert len(top1) == 1 and top1[0]["srcname"] == "J180145.4-292052.1"

    # Astropy Table with custom column names and beam filter
    tbl = Table({
        "my_id": ["A", "B"],
        "my_ra": [270.4393, 275.8255],
        "my_dec": [-29.3478, -27.4439],
        "my_beam": ["beam13", "beam20"],
    })
    b13 = dynspec.load_targets_from_catalogue(
        tbl,
        ra_col="my_ra",
        dec_col="my_dec",
        id_col="my_id",
        beam_col="my_beam",
        beam="13",
    )
    assert len(b13) == 1
    assert b13[0]["srcname"] == "A"
    assert b13[0]["beam_name"] == "beam13"
    assert b13[0]["has_beam"] is True


def test_discover_obs_catalogue_native_combined(tmp_path):
    cand_dir = tmp_path / "SB82418" / "native_combined" / "candidates"
    cand_dir.mkdir(parents=True)
    cat = cand_dir / "cracoData.SB82418_native_combined_boxcar_super_summary.vot"
    cat.write_text("<VOTABLE/>", encoding="utf-8")

    found = dynspec.discover_obs_catalogue(
        tmp_path / "SB82418",
        "SB82418",
        kind="boxcar",
        sbid_subdir="native_combined",
    )
    assert found == cat


def test_extract_dynamic_spectrum_api_and_hdf5_roundtrip(tmp_path, monkeypatch):
    ms_dir = tmp_path / "beam13.uvsub.ms"
    ms_dir.mkdir()
    captured: Dict[str, Any] = {}

    def fake_extract(ms_path, targets, **kwargs):
        captured["ms_path"] = ms_path
        captured["targets"] = targets
        captured["kwargs"] = kwargs
        t = targets[0]
        spec = _make_fake_spec(cand_id=t["id"], ra_deg=t["ra_deg"], dec_deg=t["dec_deg"])
        # Inject one bad RFI channel to test rfi_mad_thresh
        spec["data"][:, 4] *= 500.0
        return {t["id"]: spec}

    monkeypatch.setattr(dynspec, "extract_phased_dynamic_spectra_from_ms", fake_extract)

    out_ds = tmp_path / "out" / "J1801.ds"
    res = dynspec.extract_dynamic_spectrum(
        ms_path=ms_dir,
        ra="18:01:45.4",
        dec="-29:20:52.1",
        cand_id="J180145.4-292052.1",
        dm=115.45,
        t_center=5278348912.85,
        t_window_s=60.0,
        rfi_mad_thresh=3.0,
        dedisperse=True,
        out_path=out_ds,
        verbose=False,
    )

    assert captured["kwargs"]["time_range"] == (5278348912.85 - 30.0, 5278348912.85 + 30.0)
    assert res["path"] == out_ds.resolve()
    assert out_ds.is_file()
    assert res["dedispersed"] is True
    assert bool(res["chan_mask"][4]) is True

    loaded = dynspec.load_dynamic_spectrum_hdf5(out_ds)
    assert loaded["data"].shape == res["data"].shape
    assert loaded["cand_id"] == "J180145.4-292052.1"
    assert math.isclose(float(loaded["attrs"]["dm"]), 115.45, abs_tol=1e-5)
    assert bool(loaded["attrs"]["dedispersed"]) is True


def test_extract_catalogue_from_ms_batching_dedup_and_exists(tmp_path, monkeypatch):
    ms_dir = tmp_path / "beam13.uvsub.ms"
    ms_dir.mkdir()
    out_dir = tmp_path / "ds_out"

    cat_csv = tmp_path / "cat.csv"
    cat_csv.write_text(
        "srcname,ra_deg,dec_deg,dm\n"
        "SRC1,270.4393,-29.3478,115.45\n"
        "SRC2,270.4393,-29.3478,115.45\n"
        "SRC3,270.5000,-29.4000,50.0\n",
        encoding="utf-8",
    )

    calls: List[List[Dict[str, Any]]] = []

    def fake_extract(ms_path, targets, **kwargs):
        calls.append(list(targets))
        return {
            t["id"]: _make_fake_spec(cand_id=t["id"], ra_deg=t["ra_deg"], dec_deg=t["dec_deg"])
            for t in targets
        }

    monkeypatch.setattr(dynspec, "extract_phased_dynamic_spectra_from_ms", fake_extract)

    res = dynspec.extract_catalogue_from_ms(
        ms_path=ms_dir,
        catalogue=cat_csv,
        out_dir=out_dir,
        max_batch_cands=2,
        verbose=False,
    )
    assert set(res.keys()) == {"SRC1", "SRC2", "SRC3"}
    # Batch 1 had SRC1+SRC2 at identical coordinates -> deduplicated to 1 target; Batch 2 had SRC3 -> 1 target
    assert len(calls) == 2
    assert len(calls[0]) == 1
    assert len(calls[1]) == 1
    assert all((out_dir / f"{k}.ds").is_file() for k in ("SRC1", "SRC2", "SRC3"))

    # Second run with overwrite=False should not re-stream MS
    calls.clear()
    res2 = dynspec.extract_catalogue_from_ms(
        ms_path=ms_dir,
        catalogue=cat_csv,
        out_dir=out_dir,
        overwrite=False,
        verbose=False,
    )
    assert len(calls) == 0
    assert all(v["status"] == "EXISTS" for v in res2.values())


def test_time_range_skips_chunks_in_streaming_engine(tmp_path, monkeypatch):
    """Verify time_range skips out-of-window chunks without reading visibilities."""
    ms_dir = tmp_path / "synthetic.ms"
    ms_dir.mkdir()

    nbl = 4
    nt_total = 12
    nchan = 4
    times_unique = 5278348900.0 + np.arange(nt_total, dtype=np.float64) * 1.0
    all_times = np.repeat(times_unique, nbl)
    nrows = len(all_times)

    read_data_chunks: List[int] = []

    class FakeTable:
        def __init__(self, path: str, readonly: bool = True):
            self.path = path

        def close(self):
            pass

        def nrows(self):
            return nrows

        def colnames(self):
            return ["TIME", "UVW", "DATA", "FLAG", "WEIGHT"]

        def getcell(self, col: str, row: int):
            if col == "CHAN_FREQ":
                return np.linspace(800e6, 900e6, nchan, dtype=np.float64)
            if col == "CORR_TYPE":
                return np.array([9, 12], dtype=np.int32)
            raise KeyError(col)

        def getcol(self, col: str, startrow: int = 0, nrow: int = -1):
            if col == "PHASE_DIR":
                return np.array([[[math.radians(270.0), math.radians(-29.0)]]], dtype=np.float64)
            if col == "TIME":
                return all_times
            n = nrows - startrow if nrow < 0 else nrow
            if col == "UVW":
                uvw = np.zeros((n, 3), dtype=np.float64)
                uvw[:, 0] = 500.0
                return uvw
            if col == "DATA":
                read_data_chunks.append(startrow)
                return np.ones((n, nchan, 2), dtype=np.complex64) * 2.5
            if col == "FLAG":
                return np.zeros((n, nchan, 2), dtype=bool)
            if col == "WEIGHT":
                return np.ones((n, 2), dtype=np.float32)
            raise KeyError(col)

    monkeypatch.setattr(dynspec, "table", FakeTable)

    # Window selects only timestamps 4..7 (rows 16..31); chunk_rows=8 -> chunks 0,1,4,5 should be skipped
    specs = dynspec.extract_phased_dynamic_spectra_from_ms(
        ms_path=ms_dir,
        targets=[{"id": "SRC0", "ra_deg": 270.0, "dec_deg": -29.0}],
        chunk_rows=8,
        pol="I",
        min_uv_distance_m=0.0,
        time_range=(times_unique[4], times_unique[7]),
        verbose=False,
    )
    assert read_data_chunks == [16, 24]
    spec = specs["SRC0"]
    assert spec["data"].shape == (4, nchan)
    assert np.allclose(spec["data"], 2.5, atol=1e-5)
    assert np.allclose(spec["time_raw"], times_unique[4:8])


def test_cli_dispatch_modes(tmp_path, monkeypatch):
    ms_dir = tmp_path / "beam13.uvsub.ms"
    ms_dir.mkdir()
    cat_csv = tmp_path / "cat.csv"
    cat_csv.write_text("srcname,ra_deg,dec_deg\nSRC1,270.4393,-29.3478\n", encoding="utf-8")

    # Mode 1: Single MS + catalogue
    called: Dict[str, Any] = {}

    def fake_cat_from_ms(**kwargs):
        called["mode"] = "single_ms_cat"
        called["kwargs"] = kwargs
        return {"SRC1": {"status": "OK"}}

    monkeypatch.setattr(dynspec, "extract_catalogue_from_ms", fake_cat_from_ms)
    rc = dynspec.main(["--ms", str(ms_dir), "--catalogue", str(cat_csv), "-o", str(tmp_path / "out")])
    assert rc == 0
    assert called["mode"] == "single_ms_cat"

    # Mode 2: Multi-beam observation batch (no --ms)
    def fake_batch(**kwargs):
        called["mode"] = "obs_batch"
        called["kwargs"] = kwargs
        return {"completed": 1, "ok": 1, "failed": 0}

    monkeypatch.setattr(dynspec, "batch_extract_catalogue", fake_batch)
    rc = cli.main(["dynspec", "--catalogue", str(cat_csv), "--ms-dir", str(tmp_path), "--dry-run"])
    assert rc == 0
    assert called["mode"] == "obs_batch"
    assert called["kwargs"]["dry_run"] is True

    # Mode 3: Single MS + single source via --coord
    def fake_single(**kwargs):
        called["mode"] = "single_src"
        called["kwargs"] = kwargs
        return {"path": tmp_path / "one.ds"}

    monkeypatch.setattr(dynspec, "extract_dynamic_spectrum", fake_single)
    rc = dynspec.main([
        "--ms", str(ms_dir),
        "--coord", "18:01:45.4 -29:20:52.1",
        "--cand-id", "J1801",
        "--dm", "115.45",
        "--no-update-summary-plots",
        "-o", str(tmp_path / "one.ds"),
    ])
    assert rc == 0
    assert called["mode"] == "single_src"
    assert called["kwargs"]["cand_id"] == "J1801"
    assert math.isclose(called["kwargs"]["dm"], 115.45)

    # Error when neither --ms nor --catalogue/--sbid provided
    assert dynspec.main([]) == 1
