# -*- coding: utf-8 -*-
"""Unit tests for fastducc chunk-level checkpointing, --resume, and --finalize-only."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from fastducc import checkpoint as fd_ckpt
from fastducc import core as fd_core
from fastducc import fastducc_run
from fastducc.fd_types import Config


class _KillAfterFirstChunk(RuntimeError):
    """Sentinel exception simulating Slurm walltime kill after chunk 0."""


def _make_fake_table():
    tbl = MagicMock()
    tbl.colnames.return_value = ["TIME_CENTROID"]
    tbl.close.return_value = None
    return tbl


def _make_synthetic_chunk_payload(ny: int = 16, nx: int = 16, n_times: int = 12, dms=(0.0, 50.0)):
    """Generate deterministic synthetic per-chunk data for 2 chunks x 2 DMs."""
    rng = np.random.default_rng(12345)
    payloads = []
    for ci in range(2):
        times = np.arange(n_times, dtype=np.float64) + ci * 100.0
        welford_by_dm = {}
        for dm in dms:
            cube = rng.normal(loc=0.0, scale=0.05, size=(n_times, ny, nx)).astype(np.float64)
            # Inject a bright variable source at (x=8, y=8)
            cube[:, 8, 8] += np.sin(np.linspace(0, 2 * np.pi, n_times)) * (0.4 + 0.01 * dm)
            c = np.full((ny, nx), n_times, dtype=np.int64)
            m = np.mean(cube, axis=0)
            M2 = np.sum((cube - m) ** 2, axis=0)
            welford_by_dm[float(dm)] = (c, m, M2)
        payloads.append((times, welford_by_dm, "20260101000000"))
    return payloads


def _make_base_argv(ms_path: Path, cand_dir: Path, dms=(0.0, 50.0), extra=()):
    return [
        "--msname", str(ms_path),
        "--candidates-dir", str(cand_dir),
        "--chunk-size", "12",
        "--npix-x", "16",
        "--npix-y", "16",
        "--pixsize-arcsec", "22.0",
        "--dm-list", *[str(d) for d in dms],
        "--engine", "wgridder",
        "--device", "cpu",
        "--parallel-mode", "serial",
        "--product-format", "legacy",
        "--enable-var-obs",
        "--enable-var-scan",
        "--disable-local-stats",
        "--var-threshold-sigma", "5.0",
        "--nms-radius", "2",
        *extra,
    ]


def _patch_ms_and_annotate():
    """Patch casacore/ms_utils/wcs annotation so tests run purely on synthetic data."""
    unique_times = np.concatenate([np.arange(12, dtype=np.float64), np.arange(12, dtype=np.float64) + 100.0])
    scan_per_time_idx = np.zeros(len(unique_times), dtype=np.int64)
    chunk_bounds = [(0, 11), (12, 23)]

    def _fake_annotate(msname, final_detections, **kwargs):
        out = []
        for det in final_detections:
            d = dict(det)
            d.setdefault("ra_rad", np.deg2rad(180.0))
            d.setdefault("dec_rad", np.deg2rad(-45.0))
            d.setdefault("ra_deg", 180.0)
            d.setdefault("dec_deg", -45.0)
            d.setdefault("ra_hms", "12:00:00.0")
            d.setdefault("dec_dms", "-45:00:00.0")
            d.setdefault("srcname", f"J120000-450000_{d['x']}_{d['y']}")
            out.append(d)
        return out

    return (
        patch.object(fastducc_run, "table", side_effect=lambda *a, **kw: _make_fake_table()),
        patch.object(fastducc_run.ms_utils, "get_phase_center", return_value=(np.deg2rad(180.0), np.deg2rad(-45.0), "FIELD")),
        patch.object(fastducc_run.ms_utils, "get_timebin", return_value=1.0),
        patch.object(fastducc_run.ms_utils, "get_unique_times", return_value=(unique_times, scan_per_time_idx)),
        patch.object(fastducc_run.ms_utils, "get_channel_lambdas", return_value=(np.ones(4), np.linspace(8e8, 1e9, 4), np.ones(4))),
        patch.object(fastducc_run.ms_utils, "get_scan_aware_chunk_bounds", return_value=(chunk_bounds, scan_per_time_idx)),
        patch.object(fastducc_run.ms_utils, "derive_scan_id", return_value="20260101000000"),
        patch.object(fd_core.ducc_wcs, "annotate_candidates_with_sky_coords", side_effect=_fake_annotate),
    )


def _write_synthetic_boxcar_csv(candidates_dir: str, ms_base: str, scan_id: str, dm: float, start: int):
    dm_tag = f"_dm{dm:06.2f}"
    path = os.path.join(candidates_dir, f"{ms_base}_scan_{scan_id}{dm_tag}_chunk_{start:06d}_boxcar_candidates.csv")
    tab = Table({
        "srcname": [f"BOX_{start}_{int(dm)}"],
        "x": [8],
        "y": [8],
        "snr": [9.5 + 0.01 * dm],
        "time_center": [float(start) + 1.0],
        "ra_deg": [180.0],
        "dec_deg": [-45.0],
        "dm": [float(dm)],
    })
    tab.write(path, format="csv", overwrite=True)


def test_cli_checkpoint_flags_parsed():
    args = fastducc_run.build_cli([
        "--msname", "dummy.ms",
        "--resume",
        "--finalize-only",
        "--keep-checkpoints",
    ])
    assert args.resume is True
    assert args.finalize_only is True
    assert args.keep_checkpoints is True

    defaults = fastducc_run.build_cli(["--msname", "dummy.ms"])
    assert defaults.resume is False
    assert defaults.finalize_only is False
    assert defaults.keep_checkpoints is False


def test_uninterrupted_vs_resume_matches(tmp_path: Path):
    """Uninterrupted 2-chunk, 2-DM run matches killed-after-chunk-1 + --resume."""
    dms = (0.0, 50.0)
    ms_path = tmp_path / "SB99999.beam08.ms"
    ms_base = "SB99999.beam08"
    payloads = _make_synthetic_chunk_payload(dms=dms)

    def _run_chunk_factory(kill_after_first: bool = False):
        calls = []

        def _fake_process_chunk(cfg, ms_base, candidates_dir, start, end, scan_id_str, chunk_times, preloaded_data=None, nt_core=None):
            ci = 0 if start == 0 else 1
            calls.append(ci)
            times, welford_by_dm, sid = payloads[ci]
            for dm in dms:
                _write_synthetic_boxcar_csv(candidates_dir, ms_base, sid, dm, start)
            if kill_after_first and ci == 1:
                raise _KillAfterFirstChunk("Simulated Slurm walltime after chunk 0")
            return times, None, welford_by_dm, sid

        return _fake_process_chunk, calls

    # --- 1) Uninterrupted run ---
    unint_dir = tmp_path / "uninterrupted"
    unint_dir.mkdir()
    fn_full, calls_full = _run_chunk_factory(kill_after_first=False)
    patches = _patch_ms_and_annotate()
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6], patches[7], \
         patch.object(fd_core, "process_chunk_task", side_effect=fn_full):
        args = fastducc_run.build_cli(_make_base_argv(ms_path, unint_dir, dms=dms))
        fastducc_run.run_pipeline(args)
    assert calls_full == [0, 1]
    assert not (unint_dir / ".checkpoints" / ms_base).exists()

    # --- 2) Killed after chunk 0, then --resume ---
    res_dir = tmp_path / "resumed"
    res_dir.mkdir()
    fn_kill, calls_kill = _run_chunk_factory(kill_after_first=True)
    patches = _patch_ms_and_annotate()
    with pytest.raises(_KillAfterFirstChunk):
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6], patches[7], \
             patch.object(fd_core, "process_chunk_task", side_effect=fn_kill):
            args = fastducc_run.build_cli(_make_base_argv(ms_path, res_dir, dms=dms))
            fastducc_run.run_pipeline(args)
    assert calls_kill == [0, 1]

    ckpt_dir = res_dir / ".checkpoints" / ms_base
    assert (ckpt_dir / "manifest.json").is_file()
    assert (ckpt_dir / "chunk_00000.done.json").is_file()
    assert not (ckpt_dir / "chunk_00001.done.json").is_file()
    for dm in dms:
        assert (ckpt_dir / f"welford_scan_20260101000000_dm{dm:06.2f}.npz").is_file()

    fn_resume, calls_resume = _run_chunk_factory(kill_after_first=False)
    patches = _patch_ms_and_annotate()
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6], patches[7], \
         patch.object(fd_core, "process_chunk_task", side_effect=fn_resume):
        args = fastducc_run.build_cli(_make_base_argv(ms_path, res_dir, dms=dms, extra=["--resume"]))
        fastducc_run.run_pipeline(args)

    # Only chunk 1 should have been re-executed
    assert calls_resume == [1]
    assert not ckpt_dir.exists()

    # Verify std_map_full.fits and consolidated candidate tables match for each DM
    for dm in dms:
        dm_tag = f"_dm{dm:06.2f}"
        f1 = unint_dir / f"{ms_base}{dm_tag}_std_map_full.fits"
        f2 = res_dir / f"{ms_base}{dm_tag}_std_map_full.fits"
        assert f1.is_file() and f2.is_file()
        d1 = fits.getdata(f1)
        d2 = fits.getdata(f2)
        np.testing.assert_allclose(d1, d2, atol=1e-6, rtol=0.0)

        for kind in ("variance_all", "boxcar_all"):
            t1 = Table.read(unint_dir / f"{ms_base}{dm_tag}_{kind}.csv", format="csv")
            t2 = Table.read(res_dir / f"{ms_base}{dm_tag}_{kind}.csv", format="csv")
            assert len(t1) == len(t2)
            assert t1.colnames == t2.colnames
            if len(t1) > 0:
                assert list(t1["srcname"]) == list(t2["srcname"])


def test_manifest_mismatch_raises_on_resume(tmp_path: Path):
    """--resume fails loudly with a clear diff when manifest parameters differ."""
    cand_dir = tmp_path / "cands"
    cand_dir.mkdir()
    ms_path = tmp_path / "SB99999.beam08.ms"
    ms_base = "SB99999.beam08"

    ckpt = fd_ckpt.CheckpointStore(str(cand_dir), ms_base)
    orig_args = fastducc_run.build_cli(_make_base_argv(ms_path, cand_dir, dms=(0.0, 50.0)))
    ckpt.write_manifest(fd_ckpt.build_manifest_from_args(orig_args, dm_trials=[0.0, 50.0]))

    bad_args = fastducc_run.build_cli(
        _make_base_argv(ms_path, cand_dir, dms=(0.0, 50.0), extra=["--resume", "--chunk-size", "24", "--npix-x", "32"])
    )
    patches = _patch_ms_and_annotate()
    with pytest.raises(ValueError, match="Checkpoint manifest mismatch") as exc_info:
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6], patches[7]:
            fastducc_run.run_pipeline(bad_args)

    msg = str(exc_info.value)
    assert "chunk_size" in msg
    assert "npix_x" in msg


def test_finalize_only_skips_completed_dm_and_passes_all_cube_none(tmp_path: Path):
    """--finalize-only loads welford_scan_*.npz, skips final_dm<DM>.done, and passes all_cube=None."""
    dms = (0.0, 50.0)
    cand_dir = tmp_path / "cands"
    cand_dir.mkdir()
    ms_path = tmp_path / "SB99999.beam08.ms"
    ms_base = "SB99999.beam08"
    payloads = _make_synthetic_chunk_payload(dms=dms)

    ckpt = fd_ckpt.CheckpointStore(str(cand_dir), ms_base)
    args = fastducc_run.build_cli(
        _make_base_argv(ms_path, cand_dir, dms=dms, extra=["--product-format", "hdf5", "--finalize-only"])
    )
    ckpt.write_manifest(fd_ckpt.build_manifest_from_args(args, dm_trials=list(dms)))

    for ci, (times, welford_by_dm, sid) in enumerate(payloads):
        ckpt.save_chunk_result(
            chunk_index=ci,
            row_start=ci * 12,
            row_end=ci * 12 + 11,
            scan_id=sid,
            times=times,
            welford_data=welford_by_dm,
            dm_trials=dms,
            welford_combine_fn=fd_core.welford_combine_aggregates,
        )

    # Mark DM=0.0 as already finalized
    ckpt.mark_final_dm_done(0.0)

    finalized_dms = []
    h5_all_cube_args = []
    real_finalise = fd_core.finalise_welford_parallel

    def _spy_finalise(cfg, agg_list, dm=None, is_resumed=False):
        finalized_dms.append((float(dm), bool(is_resumed)))
        return real_finalise(cfg, agg_list, dm=dm, is_resumed=is_resumed)

    def _spy_write_h5(**kwargs):
        h5_all_cube_args.append((kwargs["dm_val"], kwargs["all_cube"]))

    patches = _patch_ms_and_annotate()
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6], patches[7], \
         patch.object(fd_core, "process_chunk_task", side_effect=AssertionError("Chunk loop must be skipped")), \
         patch.object(fd_core, "finalise_welford_parallel", side_effect=_spy_finalise), \
         patch.object(fd_core, "_write_obs_variance_h5", side_effect=_spy_write_h5):
        fastducc_run.run_pipeline(args)

    assert finalized_dms == [(50.0, True)]
    assert h5_all_cube_args == [(50.0, None)]
    assert not (cand_dir / f"{ms_base}_dm000.00_std_map_full.fits").exists()
    assert (cand_dir / f"{ms_base}_dm050.00_std_map_full.fits").is_file()
    assert not ckpt.exists()


def test_keep_checkpoints_preserves_directory(tmp_path: Path):
    """--keep-checkpoints retains .checkpoints/<ms_base>/ after [Consolidation] succeeds."""
    dms = (0.0,)
    cand_dir = tmp_path / "cands"
    cand_dir.mkdir()
    ms_path = tmp_path / "SB99999.beam08.ms"
    ms_base = "SB99999.beam08"
    payloads = _make_synthetic_chunk_payload(dms=dms)

    def _fake_process_chunk(cfg, ms_base, candidates_dir, start, end, scan_id_str, chunk_times, preloaded_data=None, nt_core=None):
        ci = 0 if start == 0 else 1
        times, welford_by_dm, sid = payloads[ci]
        return times, None, welford_by_dm, sid

    patches = _patch_ms_and_annotate()
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6], patches[7], \
         patch.object(fd_core, "process_chunk_task", side_effect=_fake_process_chunk):
        args = fastducc_run.build_cli(_make_base_argv(ms_path, cand_dir, dms=dms, extra=["--keep-checkpoints"]))
        fastducc_run.run_pipeline(args)

    ckpt_dir = cand_dir / ".checkpoints" / ms_base
    assert ckpt_dir.is_dir()
    assert (ckpt_dir / "manifest.json").is_file()
    assert (ckpt_dir / "chunk_00000.done.json").is_file()
    assert (ckpt_dir / "chunk_00001.done.json").is_file()
    assert (ckpt_dir / "final_dm000.00.done").is_file()
    data = json.loads((ckpt_dir / "chunk_00000.done.json").read_text())
    assert data["chunk_index"] == 0
    assert data["row_start"] == 0
    assert data["row_end"] == 11
    assert data["completed_dms"] == [0.0]
