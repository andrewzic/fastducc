"""Targeted regression tests for Phase 1 P0 correctness and safety fixes in fastducc."""

from __future__ import annotations

import inspect
import os
from pathlib import Path
from unittest import mock

import numpy as np
from astropy.io import fits
from astropy.table import Table

from fastducc import nufft_periodicity
from fastducc import ragged_gpu
from fastducc.candidate_tools import aggregation, plotting
from fastducc.dynspec import write_dynamic_spectrum_hdf5


def test_accumulate_stitched_block_matches_unblocked_dft() -> None:
    """Block phase stitching exp(-2pi i f (t0 - t_ref)) must match the full-observation DFT."""
    t_ref = 5.2e9  # MJD-scale epoch in seconds
    n_samples = 96
    dt = 0.5
    t_abs = t_ref + np.arange(n_samples, dtype=np.float64) * dt
    f0 = 0.125
    signal = np.cos(2.0 * np.pi * f0 * (t_abs - t_ref)).astype(np.complex128)

    df = 1.0 / (n_samples * dt)
    fkeep = np.arange(1, 20, dtype=np.float64) * df

    # Unblocked reference: sum_j y_j exp(-2pi i (t_j - t_ref) f_k)
    ref_dft = np.sum(
        signal[:, None] * np.exp(-1j * 2.0 * np.pi * (t_abs - t_ref)[:, None] * fkeep[None, :]),
        axis=0,
    ).astype(np.complex64)

    mm = np.zeros((1, 1, fkeep.size), dtype=np.complex64)
    block_slices = [slice(0, 32), slice(32, 61), slice(61, 96)]
    for sl in block_slices:
        tb = t_abs[sl]
        yb = signal[sl]
        t0 = float(tb[0])
        x_blk = np.sum(
            yb[:, None] * np.exp(-1j * 2.0 * np.pi * (tb - t0)[:, None] * fkeep[None, :]),
            axis=0,
        )[None, None, :].astype(np.complex64)
        nufft_periodicity._accumulate_stitched_block(mm, x_blk, fkeep, t0, t_ref, chunk_size=7)

    np.testing.assert_allclose(mm[0, 0], ref_dft, rtol=1e-4, atol=1e-4)


def test_pack_uv_chunk_to_ragged_gpu_declares_pool_kwargs() -> None:
    """pack_uv_chunk_to_ragged_gpu must declare keyword-only pool arguments matching sibling API."""
    sig_uv = inspect.signature(ragged_gpu.pack_uv_chunk_to_ragged_gpu)
    sig_2d = inspect.signature(ragged_gpu.pack_chunk_to_ragged_gpu)
    for name in ("meta_pool", "vis_pool", "times_pool"):
        assert name in sig_uv.parameters, f"missing parameter {name}"
        p_uv = sig_uv.parameters[name]
        p_2d = sig_2d.parameters[name]
        assert p_uv.kind is inspect.Parameter.KEYWORD_ONLY
        assert p_uv.default is None
        assert p_uv.kind is p_2d.kind


def test_generate_obs_variance_products_no_fabricated_lightcurve(tmp_path: Path) -> None:
    """Variance products must not fabricate *_lc_full.npz and must succeed on rerun."""
    ms_base = "test_obs"
    dm = 12.0
    dm_tag = f"_dm{dm:06.2f}"

    hdr = fits.Header()
    hdr["CRPIX1"] = 16.0
    hdr["CRPIX2"] = 16.0
    hdr["CDELT1"] = -0.001
    hdr["CDELT2"] = 0.001
    hdr["CRVAL1"] = 180.0
    hdr["CRVAL2"] = -45.0
    hdr["CTYPE1"] = "RA---TAN"
    hdr["CTYPE2"] = "DEC--TAN"
    hdr["BUNIT"] = "JY/BEAM"
    hdr["DM"] = dm
    data = np.full((32, 32), 0.05, dtype=np.float32)
    data[16, 16] = 0.50
    std_fits = tmp_path / f"{ms_base}{dm_tag}_std_map_full.fits"
    fits.writeto(std_fits, data, hdr)

    tab = Table(
        {
            "srcname": ["SRC_OBS_001"],
            "x": [16],
            "y": [16],
            "snr": [10.0],
            "ra_deg": [180.0],
            "dec_deg": [-45.0],
            "ra_hms": ["12:00:00.0"],
            "dec_dms": ["-45:00:00.0"],
            "time_center": [9999.0],
            "center_idx": [9999],
            "dm": [dm],
        }
    )
    tab.write(str(tmp_path / f"{ms_base}{dm_tag}_var_candidates.vot"), format="votable")

    generated = aggregation.generate_obs_variance_candidate_products(
        ms_base=ms_base,
        candidates_dir=str(tmp_path),
        spatial_size=10,
        dm=dm,
        std_fits_path=str(std_fits),
    )
    assert any(p.endswith("_cutout.fits") for p in generated)
    assert any(p.endswith("_summary.pdf") for p in generated)
    assert list(tmp_path.glob("*_lc_full.npz")) == []

    # Rerun with existing summary PDF must not raise UnboundLocalError
    rerun_generated = aggregation.generate_obs_variance_candidate_products(
        ms_base=ms_base,
        candidates_dir=str(tmp_path),
        spatial_size=10,
        dm=dm,
        std_fits_path=str(std_fits),
    )
    assert rerun_generated == []
    assert list(tmp_path.glob("*_lc_full.npz")) == []


def test_update_candidate_summary_with_dynspec_loose_file_no_unbound_local(tmp_path: Path) -> None:
    """Loose-file plotting path (no HDF5 candidate store) must use cand_info without crashing."""
    ds_path = tmp_path / "cand.ds"
    n_t, n_ch = 24, 16
    spec_data = {
        "data": np.ones((n_t, n_ch), dtype=np.float32) * 0.01,
        "time_raw": np.arange(n_t, dtype=np.float64) * 0.11,
        "freq": np.linspace(800e6, 1088e6, n_ch, dtype=np.float64),
        "ra_str": "12:00:00.0",
        "dec_str": "-45:00:00.0",
        "ra_deg": 180.0,
        "dec_deg": -45.0,
        "cand_id": "J120000.0-450000.0",
    }
    write_dynamic_spectrum_hdf5(spec_data, ds_path)

    summary_path = tmp_path / "LTR_test.SB99999.beam00_boxcar_cand_J120000.0-450000.0_summary.pdf"
    out_path = tmp_path / "LTR_test.SB99999.beam00_boxcar_cand_J120000.0-450000.0_summary_ds.pdf"

    result = plotting.update_candidate_summary_with_dynspec(
        summary_plot_path=summary_path,
        ds_path=ds_path,
        out_path=out_path,
        candidate_info={
            "origin_ms": "test_origin.ms",
            "srcname": "J120000.0-450000.0",
            "snr": 9.5,
            "dm": 15.0,
            "ra_deg": 180.0,
            "dec_deg": -45.0,
        },
        dedisperse_dynspec=False,
        rfi_mad_thresh=0.0,
    )
    assert Path(result).is_file()
    assert os.path.getsize(result) > 0
