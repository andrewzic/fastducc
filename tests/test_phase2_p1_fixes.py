"""Targeted regression tests for Phase 2 P1 scientific fixes in fastducc."""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest import mock

import ducc0
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
import astropy.units as u

from fastducc import (
    candidate_store,
    cube,
    dedisp,
    detection,
    dynspec,
    filters,
    imaging,
    ragged,
    wcs as ducc_wcs,
)
from fastducc.candidate_tools import organization, snippets


def test_locking_north_up_astrometry_and_dynspec_phasing() -> None:
    """Lock ducc0.wgridder <-> imaging <-> wcs <-> dynspec conventions on an off-axis w!=0 source."""
    npix = 64
    pix_rad = ducc_wcs.arcsec_to_rad(60.0)
    ra0_rad, dec0_rad = math.radians(270.0), math.radians(-29.0)
    cx, cy = npix // 2, npix // 2
    px, py = cx - 10, cy + 12  # East (-x) and North (+y)

    l_sky, m_sky = ducc_wcs.lm_from_xy(px, py, npix, npix, pix_rad, pix_rad, flip_u=True, flip_v=False)
    ra_tgt, dec_tgt = ducc_wcs.radec_from_lm(l_sky, m_sky, ra0_rad, dec0_rad)
    assert math.degrees(ra_tgt) > 270.0
    assert math.degrees(dec_tgt) > -29.0

    sky_yx = np.zeros((npix, npix), dtype=np.float32)
    sky_yx[py, px] = 5.0
    rng = np.random.default_rng(123)
    nbl, nchan, nt = 160, 4, 2
    freqs = np.linspace(850e6, 1000e6, nchan, dtype=np.float64)
    uvw = rng.uniform(-900.0, 900.0, size=(nbl, 3, nt))
    vis = np.zeros((nbl, nchan, nt), dtype=np.complex64)
    for ti in range(nt):
        vis[:, :, ti] = ducc0.wgridder.dirty2vis(
            uvw=np.ascontiguousarray(uvw[:, :, ti]),
            freq=freqs,
            dirty=np.ascontiguousarray(sky_yx.T),
            pixsize_x=pix_rad,
            pixsize_y=pix_rad,
            epsilon=1e-6,
            do_wgridding=True,
            flip_u=False,
            flip_v=True,
            flip_w=False,
            nthreads=1,
        )
    wgt = np.ones((nbl, nchan, nt), dtype=np.float32)

    img_cube = imaging.grid_chunk_cube(
        vis, wgt, uvw, freqs, dt=0.11,
        npix_x=npix, npix_y=npix, pixsize_x=pix_rad, pixsize_y=pix_rad,
        epsilon=1e-6, min_valid_channels=1, nthreads=1,
    )
    iy, ix = np.unravel_index(np.argmax(img_cube[0]), img_cube[0].shape)
    assert (ix, iy) == (px, py)

    ds = dynspec.extract_phased_dynamic_spectra_from_chunk(
        times=np.array([5.2e9, 5.2e9 + 0.11], dtype=np.float64),
        chan_freq=freqs,
        vis_3d=vis,
        wgt_3d=wgt,
        uvw_3d=uvw,
        ra0_rad=ra0_rad,
        dec0_rad=dec0_rad,
        targets=[{"id": "src", "ra_deg": math.degrees(ra_tgt), "dec_deg": math.degrees(dec_tgt)}],
        min_uv_distance_m=0.0,
    )
    np.testing.assert_allclose(ds["src"]["data"], 5.0, rtol=1e-2, atol=2e-2)


def test_organization_search_around_sky_unequal_lengths(tmp_path: Path) -> None:
    """Component matching must unpack (idx_comp_valid, idx_cand) cleanly for unequal lengths."""
    obs_tab = Table(
        {
            "srcname": ["CAND_A", "CAND_B"],
            "ra_deg": [180.000, 181.000],
            "dec_deg": [-30.000, -31.000],
            "max_snr": [12.0, 9.0],
        }
    )
    # 5 component rows; only row 1 matches CAND_A and row 3 matches CAND_B
    comp_tab = Table(
        {
            "srcname": ["FAR_0", "COMP_FOR_A", "FAR_2", "COMP_FOR_B", "FAR_4"],
            "ra_deg": [200.0, 180.001, 210.0, 181.001, 220.0],
            "dec_deg": [-10.0, -30.001, -15.0, -31.001, -20.0],
            "snr": [5.0, 12.0, 5.0, 9.0, 5.0],
        }
    )
    comp_dir = tmp_path / "candidates"
    comp_dir.mkdir()
    comp_csv = comp_dir / "SB99999.beam00_boxcar_all.csv"
    comp_tab.write(str(comp_csv), format="csv")
    out_dir = tmp_path / "organized"

    organization.organize_candidate_outputs(
        obs_root=str(tmp_path),
        kind="boxcar",
        out_tab=obs_tab,
        out_dir=str(out_dir),
    )

    cand_a_csv = out_dir / "boxcar" / "CAND_A" / "CAND_A_full_candidate_list.csv"
    cand_b_csv = out_dir / "boxcar" / "CAND_B" / "CAND_B_full_candidate_list.csv"
    assert cand_a_csv.is_file() and cand_b_csv.is_file()
    assert list(Table.read(str(cand_a_csv), format="csv")["srcname"]) == ["COMP_FOR_A"]
    assert list(Table.read(str(cand_b_csv), format="csv")["srcname"]) == ["COMP_FOR_B"]


def test_imaging_weight_sum_normalisation_and_nan_collapse() -> None:
    """Non-uniform weights must normalise by sum(weights) and NaN visibilities must not poison collapse."""
    data = np.array([[[2.0 + 0.0j, np.nan + 0.0j]]], dtype=np.complex64)
    wgt = np.array([[[1.0, 5.0]]], dtype=np.float32)
    vis_avg, w_avg = imaging._collapse_correlations(
        data, wgt, "average", "linear", "XX", True, None, ["XX", "YY"], {"XX": 0, "YY": 1}
    )
    assert np.isfinite(vis_avg[0, 0]) and np.isclose(vis_avg[0, 0], 2.0)
    assert np.isclose(w_avg[0, 0], 1.0)

    vis_i, w_i = imaging._collapse_correlations(
        data, wgt, "stokesI", "linear", "XX", True, None, ["XX", "YY"], {"XX": 0, "YY": 1}
    )
    assert np.isfinite(vis_i[0, 0]) and np.isclose(vis_i[0, 0], 2.0)
    assert np.isclose(w_i[0, 0], 1.0)

    # Constant unit point source at phase centre with wildly varying weights must recover 1.0 Jy
    npix = 32
    pix_rad = ducc_wcs.arcsec_to_rad(60.0)
    freqs = np.array([900e6], dtype=np.float64)
    rng = np.random.default_rng(7)
    uvw = rng.uniform(-300.0, 300.0, size=(40, 3, 1))
    vis = np.full((40, 1, 1), 3.5 + 0.0j, dtype=np.complex64)
    wgt_cube = rng.uniform(0.1, 10.0, size=(40, 1, 1)).astype(np.float32)
    cube_out = imaging.grid_chunk_cube(
        vis, wgt_cube, uvw, freqs, dt=0.1,
        npix_x=npix, npix_y=npix, pixsize_x=pix_rad, pixsize_y=pix_rad,
        epsilon=1e-6, min_valid_channels=1, divide_by_n=True, nthreads=1,
    )
    np.testing.assert_allclose(cube_out[0, npix // 2, npix // 2], 3.5, rtol=1e-4, atol=1e-4)


def test_dynspec_unsorted_guard_and_pol_errors(tmp_path: Path) -> None:
    """Unsorted timestamps return one safe slice and unsupported polarisations raise ValueError."""
    unsorted = np.array([0, 2, 1, 3, 2], dtype=np.int64)
    starts, ends = dynspec._compute_disjoint_slices(unsorted, n_threads=4)
    assert list(starts) == [0] and list(ends) == [len(unsorted)]

    ds_path = tmp_path / "dualpol.ds"
    import h5py
    with h5py.File(ds_path, "w") as f:
        f.create_dataset("time", data=np.array([0.0, 0.1]))
        f.create_dataset("frequency", data=np.array([800e6, 900e6]))
        f.create_dataset("flux", data=np.ones((1, 2, 2, 2), dtype=np.complex64))
    with pytest.raises(ValueError, match="Unsupported polarisation"):
        dynspec.load_dynamic_spectrum_hdf5(ds_path, pol="XX")


def test_candidate_store_fullframe_float32(tmp_path: Path) -> None:
    """Full-frame datasets must be stored as float32 (not float16) without overflow."""
    h5_path = tmp_path / "cands.h5"
    big_frame = np.array([[100000.0, 1.23456e-5], [0.0, -75000.5]], dtype=np.float32)
    writer = candidate_store.CandidateHDF5Writer(
        str(h5_path), method="boxcar", ms_base="test_ms",
    )
    writer.append_batch(
        candidates=[{"srcname": "J0000+0000", "snr": 10.0, "dm": 0.0, "x": 0, "y": 0}],
        cand_arrays=[{"fullframe": big_frame}],
    )
    writer.finalize()

    import h5py
    with h5py.File(h5_path, "r") as f:
        ds = f["fullframes"]["0"]
        assert ds.dtype == np.float32
        np.testing.assert_allclose(ds[:], big_frame, rtol=1e-6, atol=1e-9)


def test_snippets_cumsum_nan_safe() -> None:
    """A single NaN frame must not poison subsequent boxcar-smoothed snippet frames."""
    cube_arr = np.full((10, 8, 8), 2.0, dtype=np.float32)
    cube_arr[1, 4, 4] = np.nan
    times = np.arange(10, dtype=np.float64) * 0.1
    dets = [{"y": 4, "x": 4, "center_idx": 5, "width_samples": 3, "t0_idx": 4, "t1_idx_excl": 7}]
    res = snippets.extract_candidate_snippets(times, cube_arr, dets, spatial_size=4, time_factor=6)
    sc = res[0]["snippet_cube"]
    # Later frames outside the NaN frame's window must stay finite and equal 2.0
    assert np.all(np.isfinite(sc[-3:, :, :]))
    np.testing.assert_allclose(sc[-3:, :, :], 2.0, atol=1e-5)


def test_cube_cli_sys_and_ra_wrap() -> None:
    """build_cli_cube handles argv=None and compute_cubelet_geometry wraps across RA=0/360 seam."""
    with mock.patch("sys.argv", ["fastducc-cube", "--msname", "test.ms"]):
        args = cube.build_cli_cube(None)
    assert args.msname == "test.ms"

    tgt = SkyCoord(ra=0.1 * u.deg, dec=-20.0 * u.deg, frame="icrs")
    geom = cube.compute_cubelet_geometry(
        target_coord=tgt,
        radius_arcsec=60.0,
        radius_pix=5,
        box_size_pix=10,
        ra0_rad=math.radians(359.9),
        dec0_rad=math.radians(-20.0),
        pixsize_arcsec=22.0,
        default_npix_x=64,
        default_npix_y=64,
    )
    assert geom["grid_npix_x"] < 256


def test_dedisp_align_to_fmin_coherent() -> None:
    """align_to='fmin' must return non-positive delays and coherently align a dispersed pulse."""
    freqs = np.array([800e6, 900e6, 1000e6], dtype=np.float64)
    tsamp = 0.01
    dm = 20.0
    d_fmin = dedisp.get_dm_delays(freqs, dm, tsamp, align_to="fmin")
    assert d_fmin[0] == 0
    assert d_fmin[1] < 0 and d_fmin[2] < d_fmin[1]

    plan = dedisp.DedispersionPlan(freqs_hz=freqs, tsamp_s=tsamp, dm_min=0.0, dm_max=dm)
    ded = dedisp.BruteForceDedisperser(plan, dm_pccc=dm, align_to="fmin")
    nt = 60
    t_fmin = 40
    vis = np.zeros((1, 3, nt), dtype=np.complex64)
    for ic, d in enumerate(d_fmin):
        # Pulse arrives earlier at higher frequency: t_arr = t_fmin + d (since d <= 0)
        vis[0, ic, t_fmin + int(d)] = 1.0
    out_vis, _, _ = ded.dedisperse_chunk(vis, collapse_channels=False, use_history=False)
    for ic in range(3):
        assert np.argmax(np.abs(out_vis[0, ic])) == t_fmin

    with pytest.raises(ValueError, match="use_history=True requires causal"):
        ded.dedisperse_chunk(vis, collapse_channels=False, use_history=True)


def test_detection_non_dc_harmonic_sum_and_global_baseline() -> None:
    """Harmonic summing respects f_hz[0] > 0 and global SNR subtracts positive baseline."""
    f_hz = np.arange(5, 25, dtype=np.float64) * 0.5  # starts at 2.5 Hz (not 0 Hz)
    cube_p = np.zeros((8, 8, f_hz.size), dtype=np.float64)
    cube_p[3, 4, 0] = 5.0   # 2.5 Hz (index 0)
    cube_p[3, 4, 5] = 7.0   # 5.0 Hz = 2 * 2.5 Hz (index 5)
    hc = detection._harmonic_sum_cube(cube_p, nharm=2, f_hz=f_hz)
    assert np.isclose(hc[1][3, 4, 0], 12.0)

    # Uniform positive offset (mean=100, tiny noise) must not trigger false detections
    rng = np.random.default_rng(5)
    noisy = 100.0 + rng.normal(0.0, 0.1, size=(16, 16, 4))
    dets, _ = detection.detect_periodicity_spatial_snr(
        noisy, np.array([1.0, 2.0, 3.0, 4.0]), threshold_sigma=7.0, nharm=1, use_local_threshold=False
    )
    assert dets == []


def test_ragged_cpu_uint16_overflow_guard(tmp_path: Path) -> None:
    """CPU ragged CSR packing and writing must reject counts exceeding uint16 max (65535)."""
    with pytest.raises(ValueError, match="uint16"):
        ragged.pack_chunk_to_ragged_csr(
            np.zeros((1, 65536), dtype=np.complex64),
            np.arange(65536, dtype=np.float64),
            device="cpu",
        )
    with pytest.raises(ValueError, match="uint16"):
        ragged.write_ragged_fragment(
            str(tmp_path / "bad.bin"),
            chunk_idx=0,
            cell_indices=np.array([0], dtype=np.uint32),
            cell_counts=np.array([70000], dtype=np.int64),
            vis_data=np.zeros(0, dtype=np.complex64),
            vis_times=np.zeros(0, dtype=np.float64),
        )


def test_filters_nan_safe_and_no_fabricated_flux_defaults() -> None:
    """NaN-padded cutout still classifies point source; missing flux inputs return None/NaN."""
    rng = np.random.default_rng(42)
    y, x = np.ogrid[:32, :32]
    im = np.exp(-4.0 * np.log(2.0) * ((x - 16) ** 2 + (y - 16) ** 2) / 4.0 ** 2)
    im = im + rng.normal(0.0, 0.05, im.shape)
    im[:3, :] = np.nan
    im[:, -2:] = np.nan
    res = filters.evaluate_candidate_morphology_and_flux(
        im, is_synthesis_image=True, bmaj_pix=4.0, bmin_pix=4.0
    )
    assert res["is_point_like"] is True
    assert math.isfinite(res["hp_lag1"])
    assert abs(res["fwhm_eff_pix"] - 4.0) < 0.5
    assert res["is_valid_flux"] is None
    assert math.isnan(res["on_flux_share"])
    assert math.isnan(res["on_snr"])
    assert res["passed_all"] is True
