# -*- coding: utf-8 -*-
"""Unit and integration tests for 2D Gaussian sub-pixel position refinement in fastducc."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from fastducc import core, dynspec, wcs as ducc_wcs
from fastducc.candidate_store import (
    CandidateHDF5Writer,
    DynamicSpectrum,
    _build_cutout_wcs,
    attach_dynspecs_to_candidate_h5,
    consolidate_candidate_h5,
    enrich_consolidated_h5_with_dynspecs,
    open_candidates,
)
from fastducc.candidate_tools.aggregation import aggregate_beam_candidate_tables
from fastducc.candidate_tools.position_fit import (
    ALL_POS_REFINE_FIELDS,
    FWHM_FACTOR,
    fit_position_2d_gaussian,
    resolve_extraction_position,
    sky_sep_arcsec,
)
from fastducc.candidate_tools.tables import (
    candidates_to_astropy_table,
    candidates_to_astropy_table_periodicity,
)


def _make_elliptical_gaussian(
    shape: tuple[int, int],
    *,
    amp: float,
    x_true: float,
    y_true: float,
    sigma_maj: float,
    sigma_min: float,
    theta_deg: float,
    bg: float,
    noise_sigma: float = 0.0,
    seed: int = 42,
) -> np.ndarray:
    """Synthesise a 2D elliptical Gaussian (major axis rotated ``theta_deg`` CCW from +x)."""
    ny, nx = shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    th = math.radians(theta_deg)
    dx = xx - x_true
    dy = yy - y_true
    u = dx * math.cos(th) + dy * math.sin(th)
    v = -dx * math.sin(th) + dy * math.cos(th)
    img = bg + amp * np.exp(-0.5 * ((u / sigma_maj) ** 2 + (v / sigma_min) ** 2))
    if noise_sigma > 0.0:
        rng = np.random.default_rng(seed)
        img = img + rng.normal(0.0, noise_sigma, size=shape)
    return img.astype(np.float64)


def _make_test_wcs(npix: int = 128, pix_arcsec: float = 20.0, ra0_deg: float = 210.25, dec0_deg: float = -35.5):
    return ducc_wcs._build_fullframe_wcs(
        npix_x=npix,
        npix_y=npix,
        ra0_rad=math.radians(ra0_deg),
        dec0_rad=math.radians(dec0_deg),
        pixscale_rad=ducc_wcs.arcsec_to_rad(pix_arcsec),
        ra_sign=-1,
        dec_sign=1,
        radesys="ICRS",
        equinox=None,
    )


def test_elliptical_gaussian_subpixel_and_wcs_origin_accuracy():
    """Recover known sub-pixel offset, elliptical shape, PA, and exact origin=0 WCS coordinates."""
    npix = 128
    pix_arcsec = 20.0
    x_det_full, y_det_full = 73, 52
    cut_size = 32
    half = cut_size // 2

    w_full = _make_test_wcs(npix=npix, pix_arcsec=pix_arcsec)
    w_cut = _build_cutout_wcs(w_full, x0=x_det_full, y0=y_det_full, cutout_size=cut_size)

    # Verify exact origin=0 / CRPIX alignment between full-frame and cutout WCS
    ra_det_full, dec_det_full = w_full.all_pix2world(x_det_full, y_det_full, 0)
    ra_det_cut, dec_det_cut = w_cut.all_pix2world(half, half, 0)
    assert sky_sep_arcsec(float(ra_det_full), float(dec_det_full), float(ra_det_cut), float(dec_det_cut)) < 1e-6

    dx_true, dy_true = 0.37, -0.44
    x_true_cut = half + dx_true
    y_true_cut = half + dy_true
    sig_maj = 2.4
    sig_min = 1.5
    # Major axis 30 deg CCW from +x; with ra_sign=-1 (East left), +x is West, +y is North,
    # so 30 deg CCW from West is 120 deg East of North (or equivalently 60 deg W of N -> PA = 120 deg).
    theta_pix_deg = 30.0
    cut = _make_elliptical_gaussian(
        (cut_size, cut_size),
        amp=12.0,
        x_true=x_true_cut,
        y_true=y_true_cut,
        sigma_maj=sig_maj,
        sigma_min=sig_min,
        theta_deg=theta_pix_deg,
        bg=0.85,
        noise_sigma=0.25,
        seed=123,
    )

    res = fit_position_2d_gaussian(
        cut,
        w_cut,
        x0=float(half),
        y0=float(half),
        ra_det_deg=float(ra_det_full),
        dec_det_deg=float(dec_det_full),
    )

    assert res.pos_fit_ok is True
    assert res.pos_fit_status == "ok"
    assert abs(res.pos_fit_x_pix - x_true_cut) < 3.0 * res.pos_fit_x_err_pix
    assert abs(res.pos_fit_y_pix - y_true_cut) < 3.0 * res.pos_fit_y_err_pix
    assert abs(res.pos_fit_x_pix - x_true_cut) < 0.08
    assert abs(res.pos_fit_y_pix - y_true_cut) < 0.08

    # Compare against exact full-frame WCS at sub-pixel (x_det_full + dx_true, y_det_full + dy_true)
    ra_true_full, dec_true_full = w_full.all_pix2world(x_det_full + dx_true, y_det_full + dy_true, 0)
    sep_truth = sky_sep_arcsec(res.ra_fit_deg, res.dec_fit_deg, float(ra_true_full), float(dec_true_full))
    err_comb = math.hypot(res.ra_fit_err_arcsec, res.dec_fit_err_arcsec)
    assert sep_truth < 3.0 * err_comb
    assert sep_truth < 2.0

    # Check FWHM and PA recovery
    assert abs(res.pos_fit_fwhm_maj_arcsec - sig_maj * FWHM_FACTOR * pix_arcsec) < 3.0
    assert abs(res.pos_fit_fwhm_min_arcsec - sig_min * FWHM_FACTOR * pix_arcsec) < 3.0
    pa_expected = 120.0
    pa_diff = abs(((res.pos_fit_pa_deg - pa_expected + 90.0) % 180.0) - 90.0)
    assert pa_diff < 5.0

    # Check offset from detection matches truth
    expected_offset = math.hypot(dx_true, dy_true) * pix_arcsec
    assert abs(res.pos_fit_offset_arcsec - expected_offset) < 2.0


def test_masked_nan_pixels_in_cutout():
    """NaN pixels inside the fit window are excluded cleanly without corrupting recovery."""
    w_full = _make_test_wcs()
    w_cut = _build_cutout_wcs(w_full, x0=64, y0=64, cutout_size=32)
    x_true, y_true = 16.3, 15.7
    cut = _make_elliptical_gaussian(
        (32, 32),
        amp=15.0,
        x_true=x_true,
        y_true=y_true,
        sigma_maj=2.0,
        sigma_min=1.6,
        theta_deg=15.0,
        bg=0.5,
        noise_sigma=0.2,
        seed=7,
    )
    # Mask a strip and scattered NaNs inside the local fit box
    cut[10:14, 18:21] = np.nan
    cut[18, 13] = np.nan
    cut[12, 12] = np.inf

    res = fit_position_2d_gaussian(cut, w_cut, x0=16.0, y0=16.0)
    assert res.pos_fit_ok is True
    assert res.pos_fit_status == "ok"
    assert abs(res.pos_fit_x_pix - x_true) < 0.1
    assert abs(res.pos_fit_y_pix - y_true) < 0.1


def test_sanity_check_rejections():
    """All pathological cutout inputs must fail cleanly with descriptive pos_fit_status."""
    w_full = _make_test_wcs()
    w_cut = _build_cutout_wcs(w_full, x0=64, y0=64, cutout_size=32)

    # 1. Too few valid pixels
    mostly_nan = np.full((32, 32), np.nan, dtype=np.float64)
    mostly_nan[15:18, 15:18] = 1.0  # 9 pixels < default min_valid_pixels (12)
    r_few = fit_position_2d_gaussian(mostly_nan, w_cut, x0=16.0, y0=16.0)
    assert not r_few.pos_fit_ok
    assert r_few.pos_fit_status == "insufficient_pixels"

    # 2. Pure flat noise
    rng = np.random.default_rng(99)
    flat_noise = rng.normal(0.0, 1.0, size=(32, 32))
    r_noise = fit_position_2d_gaussian(flat_noise, w_cut, x0=16.0, y0=16.0)
    assert not r_noise.pos_fit_ok
    assert r_noise.pos_fit_status in (
        "fit_failed",
        "negative_amplitude",
        "out_of_bounds",
        "invalid_width",
        "invalid_covariance",
        "low_significance",
    )

    # 3. Peak outside max offset
    off_src = _make_elliptical_gaussian(
        (32, 32),
        amp=20.0,
        x_true=21.2,
        y_true=16.0,
        sigma_maj=1.5,
        sigma_min=1.5,
        theta_deg=0.0,
        bg=0.1,
        noise_sigma=0.2,
        seed=11,
    )
    r_oob = fit_position_2d_gaussian(off_src, w_cut, x0=16.0, y0=16.0, max_offset_pix=2.0)
    assert not r_oob.pos_fit_ok
    assert r_oob.pos_fit_status in ("out_of_bounds", "low_significance", "invalid_width", "invalid_covariance")

    # 4. Negative amplitude rejected in standard mode, accepted when allow_negative=True
    neg_src = _make_elliptical_gaussian(
        (32, 32),
        amp=-14.0,
        x_true=16.25,
        y_true=15.8,
        sigma_maj=1.8,
        sigma_min=1.5,
        theta_deg=20.0,
        bg=0.2,
        noise_sigma=0.2,
        seed=13,
    )
    r_neg = fit_position_2d_gaussian(neg_src, w_cut, x0=16.0, y0=16.0, allow_negative=False)
    assert not r_neg.pos_fit_ok
    assert r_neg.pos_fit_status == "negative_amplitude"

    r_neg_ok = fit_position_2d_gaussian(neg_src, w_cut, x0=16.0, y0=16.0, allow_negative=True)
    assert r_neg_ok.pos_fit_ok is True
    assert r_neg_ok.pos_fit_status == "ok"
    assert abs(r_neg_ok.pos_fit_x_pix - 16.25) < 0.1

    # 5. Collapsed width (single-pixel delta spike)
    spike = rng.normal(0.0, 0.05, size=(32, 32))
    spike[16, 16] = 50.0
    r_spike = fit_position_2d_gaussian(spike, w_cut, x0=16.0, y0=16.0)
    assert not r_spike.pos_fit_ok
    assert r_spike.pos_fit_status in ("invalid_width", "invalid_covariance", "fit_failed")

    # 6. Blown-up width (very broad Gaussian exceeding max_sigma_pix)
    broad = _make_elliptical_gaussian(
        (32, 32),
        amp=10.0,
        x_true=16.0,
        y_true=16.0,
        sigma_maj=12.0,
        sigma_min=11.0,
        theta_deg=0.0,
        bg=1.0,
        noise_sigma=0.05,
        seed=17,
    )
    r_broad = fit_position_2d_gaussian(broad, w_cut, x0=16.0, y0=16.0, max_sigma_pix=4.0)
    assert not r_broad.pos_fit_ok
    assert r_broad.pos_fit_status == "invalid_width"

    # 7. Bad covariance (all valid pixels lie on a 1D horizontal line -> singular Jacobian in y)
    strip_img = np.full((32, 32), np.nan, dtype=np.float64)
    xs_line = np.arange(10, 23, dtype=np.float64)  # 13 valid pixels (>= 12)
    strip_img[16, 10:23] = 0.5 + 10.0 * np.exp(-0.5 * ((xs_line - 16.2) / 1.8) ** 2) + rng.normal(0.0, 0.1, size=13)
    r_badcov = fit_position_2d_gaussian(strip_img, w_cut, x0=16.0, y0=16.0)
    assert not r_badcov.pos_fit_ok
    assert r_badcov.pos_fit_status == "invalid_covariance"


def test_boxcar_and_variance_dispatch_and_csv_columns(tmp_path):
    """Verify boxcar width-W frame and variance std map each dispatch to the fitter and populate CSVs."""
    npix = 64
    w_full = _make_test_wcs(npix=npix, pix_arcsec=20.0)
    x_det, y_det = 32, 32
    ra_det, dec_det = w_full.all_pix2world(x_det, y_det, 0)
    ra_det = float(ra_det) % 360.0
    dec_det = float(dec_det)

    # Boxcar cube (T=10, Ny=64, Nx=64): signal present only in winning W=4 window [3:7] at sub-pixel (32.4, 31.6)
    rng = np.random.default_rng(21)
    cube = rng.normal(0.0, 0.15, size=(10, npix, npix)).astype(np.float32)
    burst = _make_elliptical_gaussian(
        (npix, npix),
        amp=8.0,
        x_true=32.4,
        y_true=31.6,
        sigma_maj=1.8,
        sigma_min=1.5,
        theta_deg=25.0,
        bg=0.0,
        noise_sigma=0.0,
    ).astype(np.float32)
    cube[3:7] += burst[None, :, :]

    box_cand = {
        "srcname": "J140100.0-353000.0",
        "x": x_det,
        "y": y_det,
        "l": 0.0,
        "m": 0.0,
        "ra_rad": math.radians(ra_det),
        "dec_rad": math.radians(dec_det),
        "ra_deg": ra_det,
        "dec_deg": dec_det,
        "ra_hms": "14:01:00.0",
        "dec_dms": "-35:30:00.0",
        "dm": 15.0,
        "snr": 18.5,
        "width_samples": 4,
        "t0_idx": 3,
        "t1_idx_excl": 7,
        "center_idx": 5,
        "time_start": 5200000000.0,
        "time_end": 5200000004.0,
        "time_center": 5200000002.0,
        "duration": 4.0,
        "scan_id": "20260101000000",
        "phase_center_field": "FIELD",
        "origin_ms": "test.beam00.ms",
    }

    core._refine_candidate_positions_from_image(
        [box_cand],
        frame_getter=lambda c: core._boxcar_exemplar_frame(cube, c),
        wcs_full=w_full,
        spatial_size=32,
        allow_negative=False,
        method_label="boxcar",
    )
    assert box_cand["pos_fit_ok"] is True
    assert box_cand["pos_fit_status"] == "ok"
    assert abs(box_cand["pos_fit_x_pix"] - 16.4) < 0.08
    assert abs(box_cand["pos_fit_y_pix"] - 15.6) < 0.08
    # Original detection coordinates must remain untouched
    assert box_cand["ra_deg"] == pytest.approx(ra_det)
    assert box_cand["dec_deg"] == pytest.approx(dec_det)
    assert box_cand["pos_fit_offset_arcsec"] > 5.0

    # Variance std map with positive background baseline B=0.45 and peak A=2.5 at (31.65, 32.35)
    std_map = _make_elliptical_gaussian(
        (npix, npix),
        amp=2.5,
        x_true=31.65,
        y_true=32.35,
        sigma_maj=1.7,
        sigma_min=1.4,
        theta_deg=-15.0,
        bg=0.45,
        noise_sigma=0.04,
        seed=23,
    )
    var_cand = dict(box_cand)
    for k in ALL_POS_REFINE_FIELDS:
        var_cand.pop(k, None)

    core._refine_candidate_positions_from_image(
        [var_cand],
        image_2d=std_map,
        wcs_full=w_full,
        spatial_size=32,
        allow_negative=False,
        method_label="variance",
    )
    assert var_cand["pos_fit_ok"] is True
    assert var_cand["pos_fit_status"] == "ok"
    assert abs(var_cand["pos_fit_x_pix"] - 15.65) < 0.08
    assert abs(var_cand["pos_fit_y_pix"] - 16.35) < 0.08
    assert var_cand["pos_fit_bg"] == pytest.approx(0.45, abs=0.05)

    # Tables and aggregation preserve both detection and refined columns
    t_box = candidates_to_astropy_table([box_cand])
    for col in ("ra_deg", "dec_deg", *ALL_POS_REFINE_FIELDS):
        assert col in t_box.colnames

    per_csv = tmp_path / "FIELD.SB12345.beam00_20260101000000_boxcar_all.csv"
    t_box.write(per_csv, format="csv", overwrite=True)
    ev_tab = aggregate_beam_candidate_tables([str(per_csv)], kind="boxcar", out_dir=str(tmp_path))
    for col in ("ra_deg", "dec_deg", "ra_fit_deg", "dec_fit_deg", "pos_fit_offset_arcsec", "pos_fit_ok", "pos_fit_status", "ds_pos_source"):
        assert col in ev_tab.colnames
    assert bool(ev_tab["pos_fit_ok"][0]) is True
    assert float(ev_tab["ra_deg"][0]) == pytest.approx(ra_det)
    assert float(ev_tab["ra_fit_deg"][0]) == pytest.approx(box_cand["ra_fit_deg"])

    t_per = candidates_to_astropy_table_periodicity([{**box_cand, "f_hz": 1.0, "period_s": 1.0, "nharm_used": 1, "algo": "nufft"}])
    for col in ALL_POS_REFINE_FIELDS:
        assert col in t_per.colnames


def test_dynspec_uses_refined_position_invalidates_stale_cache_and_falls_back_loudly(tmp_path, monkeypatch, caplog):
    """Verify dynspec extraction uses refined coords, invalidates stale caches, and warns on fallback."""
    npix = 64
    w_full = _make_test_wcs(npix=npix, pix_arcsec=20.0)
    x_det, y_det = 32, 32
    ra_det, dec_det = w_full.all_pix2world(x_det, y_det, 0)
    ra_det = float(ra_det) % 360.0
    dec_det = float(dec_det)

    # Candidate 0: good 2D Gaussian shifted by (+0.4, -0.3) pix
    cut_ok = _make_elliptical_gaussian(
        (32, 32),
        amp=10.0,
        x_true=16.4,
        y_true=15.7,
        sigma_maj=1.8,
        sigma_min=1.5,
        theta_deg=10.0,
        bg=0.2,
        noise_sigma=0.1,
        seed=31,
    )
    # Candidate 1: flat noise -> sanity check must fail and fall back loudly to detection coords
    rng = np.random.default_rng(32)
    cut_bad = rng.normal(0.0, 0.5, size=(32, 32))

    # Build a trial HDF5 containing a stale unrefined dynspec for candidate 0
    trial_h5 = tmp_path / "FIELD.SB12345_boxcar_beam00_dm000.00_candidates.h5"
    stale_ds = DynamicSpectrum(
        data=np.ones((4, 8), dtype=np.float32),
        time=np.arange(4, dtype=np.float64),
        freq=np.linspace(800.0, 900.0, 8, dtype=np.float64),
        time_raw=5200000000.0 + np.arange(4, dtype=np.float64),
        ds_ra_deg=ra_det,
        ds_dec_deg=dec_det,
        ds_pos_source="detection_fallback",
    )
    with CandidateHDF5Writer(
        trial_h5,
        method="boxcar",
        cutout_size=32,
        npix_x=npix,
        npix_y=npix,
        wcs_full=w_full,
        sbid="SB12345",
        field="FIELD",
        beam="beam00",
        dm=0.0,
    ) as writer:
        writer.append_batch(
            [
                {"srcname": "CAND_OK", "x": x_det, "y": y_det, "ra_deg": ra_det, "dec_deg": dec_det, "snr": 15.0, "dm": 0.0, "beam": "beam00"},
                {"srcname": "CAND_BAD", "x": x_det, "y": y_det, "ra_deg": ra_det, "dec_deg": dec_det, "snr": 9.0, "dm": 0.0, "beam": "beam00"},
            ],
            [
                {"cut_on": cut_ok, "dynspec": stale_ds},
                {"cut_on": cut_bad},
            ],
        )

    # Consolidate: should automatically fit both exemplars AND invalidate the stale dynspec on CAND_OK
    cons_h5 = tmp_path / "FIELD.SB12345_obs_boxcar_consolidated_candidates.h5"
    ex_rows = [
        {"srcname": "CAND_OK", "beam": "beam00", "dm": 0.0, "ra_deg": ra_det, "dec_deg": dec_det, "x": x_det, "y": y_det, "products_h5": str(trial_h5), "h5_index": 0},
        {"srcname": "CAND_BAD", "beam": "beam00", "dm": 0.0, "ra_deg": ra_det, "dec_deg": dec_det, "x": x_det, "y": y_det, "products_h5": str(trial_h5), "h5_index": 1},
    ]
    with caplog.at_level(logging.WARNING):
        consolidate_candidate_h5([trial_h5], ex_rows, cons_h5, method="boxcar", sbid="SB12345", field="FIELD")

    with open_candidates(cons_h5) as st:
        rec_ok = st[0]
        rec_bad = st[1]
        assert rec_ok.pos_fit_ok is True
        assert rec_ok.pos_fit_status == "ok"
        assert rec_ok.dynspec is None  # stale detection-position dynspec was invalidated
        assert rec_bad.pos_fit_ok is False
        assert rec_bad.pos_fit_status != ""
        ra_fit_expected = rec_ok.ra_fit_deg
        dec_fit_expected = rec_ok.dec_fit_deg

    # Re-attach a stale dynspec directly to verify enrich_consolidated_h5_with_dynspecs invalidates & re-extracts it
    attach_dynspecs_to_candidate_h5(cons_h5, {0: stale_ds}, overwrite_existing=True)

    ms_dir = tmp_path / "native_combined"
    fake_ms = ms_dir / "cracoData.FIELD.SB12345.beam00.uvsub.ms"
    fake_ms.mkdir(parents=True)

    recorded_targets: list[dict] = []

    def _fake_extract(ms_path, targets, **kwargs):
        out = {}
        for t in targets:
            recorded_targets.append(dict(t))
            out[t["id"]] = {
                "data": np.full((4, 8), 2.0, dtype=np.float32),
                "time": np.arange(4, dtype=np.float64),
                "time_raw": 5200000000.0 + np.arange(4, dtype=np.float64),
                "time_mjd": (5200000000.0 + np.arange(4, dtype=np.float64)) / 86400.0,
                "freq": np.linspace(800.0, 900.0, 8, dtype=np.float64),
                "ra_str": "14h01m00s",
                "dec_str": "-35d30m00s",
                "ra_deg": float(t["ra_deg"]),
                "dec_deg": float(t["dec_deg"]),
                "telescope": "ASKAP",
                "pol": "Stokes I",
                "cand_id": t["id"],
            }
        return out

    monkeypatch.setattr(dynspec, "extract_phased_dynamic_spectra_from_ms", _fake_extract)

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        summary = enrich_consolidated_h5_with_dynspecs(cons_h5, ms_dirs=[ms_dir], overwrite_existing=False)

    assert summary["n_invalidated"] == 1
    assert summary["n_embedded"] == 2
    by_id = {t["id"]: t for t in recorded_targets}
    assert by_id["0"]["ra_deg"] == pytest.approx(ra_fit_expected, abs=1e-7)
    assert by_id["0"]["dec_deg"] == pytest.approx(dec_fit_expected, abs=1e-7)
    assert by_id["1"]["ra_deg"] == pytest.approx(ra_det, abs=1e-7)
    assert by_id["1"]["dec_deg"] == pytest.approx(dec_det, abs=1e-7)
    assert any("CAND_BAD" in rec.message and "falling back" in rec.message for rec in caplog.records)

    with open_candidates(cons_h5) as st:
        assert st[0].ds_pos_source == "refined"
        assert st[0].ds_ra_deg == pytest.approx(ra_fit_expected, abs=1e-7)
        assert st[0].dynspec.ds_pos_source == "refined"
        assert st[1].ds_pos_source == "detection_fallback"
        assert st[1].ds_ra_deg == pytest.approx(ra_det, abs=1e-7)

    # Also verify extract_catalogue_from_ms invalidates a stale .ds file on disk and uses refined position
    cat_csv = tmp_path / "cat.csv"
    Table(
        {
            "srcname": ["CAND_OK", "CAND_BAD"],
            "ra_deg": [ra_det, ra_det],
            "dec_deg": [dec_det, dec_det],
            "snr": [15.0, 9.0],
            "dm": [0.0, 0.0],
            "beam": ["beam00", "beam00"],
            "products_h5": [str(cons_h5), str(cons_h5)],
            "h5_index": [0, 1],
        }
    ).write(cat_csv, format="csv", overwrite=True)

    ds_out = tmp_path / "ds_out"
    ds_out.mkdir()
    # Pre-seed stale .ds at unrefined detection position
    dynspec.write_dynamic_spectrum_hdf5(
        {
            "data": np.ones((4, 8), dtype=np.float32),
            "time_raw": 5200000000.0 + np.arange(4, dtype=np.float64),
            "freq": np.linspace(800.0, 900.0, 8, dtype=np.float64),
            "ra_deg": ra_det,
            "dec_deg": dec_det,
            "ds_ra_deg": ra_det,
            "ds_dec_deg": dec_det,
            "ds_pos_source": "detection_fallback",
            "cand_id": "CAND_OK",
        },
        ds_out / "CAND_OK.ds",
    )

    recorded_targets.clear()
    res_cat = dynspec.extract_catalogue_from_ms(
        ms_path=fake_ms,
        catalogue=cat_csv,
        out_dir=ds_out,
        overwrite=False,
        verbose=False,
    )
    assert res_cat["CAND_OK"]["status"] == "OK"
    assert res_cat["CAND_OK"]["ds_pos_source"] == "refined"
    assert res_cat["CAND_OK"]["ds_ra_deg"] == pytest.approx(ra_fit_expected, abs=1e-7)
    assert res_cat["CAND_BAD"]["ds_pos_source"] == "detection_fallback"
    assert res_cat["CAND_BAD"]["ds_ra_deg"] == pytest.approx(ra_det, abs=1e-7)

    # Verify .ds root HDF5 attrs record refined coordinates
    with h5py.File(ds_out / "CAND_OK.ds", "r") as hf:
        assert hf.attrs["ds_pos_source"] == "refined"
        assert float(hf.attrs["ds_ra_deg"]) == pytest.approx(ra_fit_expected, abs=1e-7)
        assert float(hf.attrs["ra_det_deg"]) == pytest.approx(ra_det, abs=1e-7)

    # Smoke-test summary plot rendering with both refined and failed-fit records
    with open_candidates(cons_h5) as st:
        p_ok = st[0].plot_summary(tmp_path / "cand_ok_summary.pdf")
        p_bad = st[1].plot_summary(tmp_path / "cand_bad_summary.pdf")
        assert Path(p_ok["summary_plot"]).is_file()
        assert Path(p_bad["summary_plot"]).is_file()
