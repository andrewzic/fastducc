# -*- coding: utf-8 -*-
"""
Atomic chunk-level checkpointing and resume support for fastducc.

Checkpoint layout under ``<candidates_dir>/.checkpoints/<ms_base>/``:
  - ``manifest.json``: parameters that affect chunk compatibility
  - ``welford_scan_<scan_id>_dm<DM>.npz``: running pooled Welford
    ``(count, mean, M2)`` + concatenated ``times`` per ``(scan_id, dm)``
  - ``chunk_<index:05d>.done.json``: per-chunk completion marker
  - ``final_dm<DM>.done``: per-DM ``[Final]`` stage completion marker
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import numpy as np

logger = logging.getLogger(__name__)

CHECKPOINT_ROOT_DIRNAME = ".checkpoints"
MANIFEST_FILENAME = "manifest.json"

MANIFEST_KEYS: tuple[str, ...] = (
    "chunk_size",
    "dm_list",
    "npix_x",
    "npix_y",
    "pixsize_arcsec",
    "threshold_sigma",
    "var_threshold_sigma",
    "boxcar_widths",
    "engine",
    "min_uv_distance_m",
    "product_format",
    "enable_local_stats",
    "local_box_size",
    "corr_mode",
    "single_pol",
)


def format_dm_tag(dm: float) -> str:
    """Canonical DM string used in checkpoint filenames (matches core.py)."""
    return f"{float(dm):06.2f}"


def sanitize_scan_id(scan_id: str | None) -> str:
    """Normalize scan_id for safe use in filenames."""
    s = str(scan_id).strip() if scan_id is not None else ""
    if not s:
        return "default"
    return s.replace(os.sep, "_").replace(" ", "_")


def _normalize_manifest_value(key: str, value: Any) -> Any:
    """Normalize manifest values to deterministic JSON-serializable types."""
    if value is None:
        return None
    if key == "dm_list":
        return [round(float(x), 8) for x in value]
    if key == "boxcar_widths":
        return [int(x) for x in value]
    if key in ("chunk_size", "npix_x", "npix_y", "local_box_size"):
        return int(value)
    if key in ("pixsize_arcsec", "threshold_sigma", "var_threshold_sigma", "min_uv_distance_m"):
        return float(value)
    if key == "enable_local_stats":
        return bool(value)
    if key in ("engine", "product_format", "corr_mode", "single_pol"):
        return str(value).strip()
    return value


def build_manifest(
    *,
    chunk_size: int,
    dm_list: Sequence[float],
    npix_x: int,
    npix_y: int,
    pixsize_arcsec: float,
    threshold_sigma: float,
    var_threshold_sigma: float,
    boxcar_widths: Sequence[int],
    engine: str,
    min_uv_distance_m: float | None,
    product_format: str,
    enable_local_stats: bool,
    local_box_size: int,
    corr_mode: str,
    single_pol: str,
) -> dict[str, Any]:
    """Construct a normalized manifest dictionary for compatibility checks."""
    raw = {
        "chunk_size": chunk_size,
        "dm_list": dm_list,
        "npix_x": npix_x,
        "npix_y": npix_y,
        "pixsize_arcsec": pixsize_arcsec,
        "threshold_sigma": threshold_sigma,
        "var_threshold_sigma": var_threshold_sigma,
        "boxcar_widths": boxcar_widths,
        "engine": engine,
        "min_uv_distance_m": min_uv_distance_m,
        "product_format": product_format,
        "enable_local_stats": enable_local_stats,
        "local_box_size": local_box_size,
        "corr_mode": corr_mode,
        "single_pol": single_pol,
    }
    return {k: _normalize_manifest_value(k, raw[k]) for k in MANIFEST_KEYS}


def build_manifest_from_args(
    args: Any,
    *,
    dm_trials: Sequence[float],
    engine: str | None = None,
) -> dict[str, Any]:
    """Build manifest dict from a CLI ``argparse.Namespace`` and resolved ``dm_trials``."""
    eff_engine = engine if engine is not None else str(getattr(args, "engine", "wgridder"))
    eff_device = str(getattr(args, "device", "cpu")).strip().lower()
    if eff_device == "cuda" and str(eff_engine).strip().lower() == "wgridder":
        eff_engine = "direct_raster"
    return build_manifest(
        chunk_size=int(getattr(args, "chunk_size", 512)),
        dm_list=list(dm_trials),
        npix_x=int(getattr(args, "npix_x", 384)),
        npix_y=int(getattr(args, "npix_y", 384)),
        pixsize_arcsec=float(getattr(args, "pixsize_arcsec", 22.0)),
        threshold_sigma=float(getattr(args, "threshold_sigma", 8.0)),
        var_threshold_sigma=float(getattr(args, "var_threshold_sigma", 8.0)),
        boxcar_widths=list(getattr(args, "boxcar_widths", [])),
        engine=str(eff_engine).strip().lower(),
        min_uv_distance_m=getattr(args, "min_uv_distance_m", None),
        product_format=str(getattr(args, "product_format", "hdf5")).strip().lower(),
        enable_local_stats=bool(getattr(args, "use_local_threshold", True)),
        local_box_size=int(getattr(args, "local_box_size", 64)),
        corr_mode=str(getattr(args, "corr_mode", "single")).strip(),
        single_pol=str(getattr(args, "single_pol", "XX")).strip(),
    )


def _atomic_write_text(path: str, content: str) -> None:
    """Atomically write UTF-8 text via temp file in the same directory + ``os.replace``."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".part", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _atomic_write_json(path: str, payload: Mapping[str, Any]) -> None:
    """Atomically write JSON payload."""
    _atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _atomic_savez(path: str, **arrays: Any) -> None:
    """Atomically write a NumPy ``.npz`` archive via temp file + ``os.replace``."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".npz", dir=directory)
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez(fh, **arrays)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _values_match(key: str, expected: Any, actual: Any) -> bool:
    exp_n = _normalize_manifest_value(key, expected)
    act_n = _normalize_manifest_value(key, actual)
    if exp_n is None or act_n is None:
        return exp_n is None and act_n is None
    if isinstance(exp_n, float) and isinstance(act_n, float):
        return bool(np.isclose(exp_n, act_n, rtol=0.0, atol=1e-9))
    if key == "dm_list":
        if len(exp_n) != len(act_n):
            return False
        return all(bool(np.isclose(a, b, rtol=0.0, atol=1e-6)) for a, b in zip(exp_n, act_n))
    return exp_n == act_n


def diff_manifests(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> list[str]:
    """Return human-readable diff lines for any mismatched manifest parameters."""
    diffs: list[str] = []
    for key in MANIFEST_KEYS:
        if key not in expected:
            diffs.append(f"  - {key}: missing in checkpoint manifest (current={actual.get(key)!r})")
            continue
        if key not in actual:
            diffs.append(f"  - {key}: checkpoint={expected.get(key)!r}, missing in current config")
            continue
        if not _values_match(key, expected[key], actual[key]):
            diffs.append(f"  - {key}: checkpoint={expected[key]!r} vs current={actual[key]!r}")
    return diffs


class CheckpointStore:
    """Manages atomic chunk-level checkpoints for one ``(candidates_dir, ms_base)`` run."""

    def __init__(self, candidates_dir: str, ms_base: str) -> None:
        self.candidates_dir = os.path.abspath(candidates_dir)
        self.ms_base = str(ms_base)
        self.checkpoint_root = os.path.join(self.candidates_dir, CHECKPOINT_ROOT_DIRNAME)
        self.root_dir = os.path.join(self.checkpoint_root, self.ms_base)

    @property
    def manifest_path(self) -> str:
        return os.path.join(self.root_dir, MANIFEST_FILENAME)

    def chunk_done_path(self, chunk_index: int) -> str:
        return os.path.join(self.root_dir, f"chunk_{int(chunk_index):05d}.done.json")

    def welford_path(self, scan_id: str | None, dm: float) -> str:
        sid = sanitize_scan_id(scan_id)
        dm_tag = format_dm_tag(dm)
        return os.path.join(self.root_dir, f"welford_scan_{sid}_dm{dm_tag}.npz")

    def final_dm_marker_path(self, dm: float) -> str:
        dm_tag = format_dm_tag(dm)
        return os.path.join(self.root_dir, f"final_dm{dm_tag}.done")

    def exists(self) -> bool:
        return os.path.isdir(self.root_dir)

    def has_manifest(self) -> bool:
        return os.path.isfile(self.manifest_path)

    def write_manifest(self, manifest: Mapping[str, Any]) -> str:
        """Atomically write ``manifest.json``."""
        os.makedirs(self.root_dir, exist_ok=True)
        payload = {k: _normalize_manifest_value(k, manifest.get(k)) for k in MANIFEST_KEYS}
        _atomic_write_json(self.manifest_path, payload)
        logger.info("[Checkpoint] Wrote manifest -> %s", self.manifest_path)
        return self.manifest_path

    def load_manifest(self) -> dict[str, Any]:
        if not self.has_manifest():
            raise FileNotFoundError(
                f"Checkpoint manifest not found at '{self.manifest_path}'. "
                "Cannot resume/finalize without an existing checkpoint manifest."
            )
        with open(self.manifest_path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    def validate_manifest(self, current_manifest: Mapping[str, Any]) -> None:
        """Validate ``current_manifest`` against saved ``manifest.json``; raise ``ValueError`` on mismatch."""
        saved = self.load_manifest()
        diffs = diff_manifests(saved, current_manifest)
        if diffs:
            diff_text = "\n".join(diffs)
            raise ValueError(
                f"Checkpoint manifest mismatch at '{self.manifest_path}':\n{diff_text}\n"
                "Refusing to resume/finalize with incompatible parameters."
            )
        logger.info("[Checkpoint] Manifest validated against %s", self.manifest_path)

    def is_chunk_done(self, chunk_index: int) -> bool:
        path = self.chunk_done_path(chunk_index)
        if not os.path.isfile(path):
            return False
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            return isinstance(data, dict) and int(data.get("chunk_index", -1)) == int(chunk_index)
        except Exception as exc:
            logger.warning("[Checkpoint] Ignoring unreadable chunk marker %s: %s", path, exc)
            return False

    def fold_welford_chunk(
        self,
        *,
        chunk_index: int,
        scan_id: str | None,
        dm: float,
        times: np.ndarray | None,
        count: np.ndarray,
        mean: np.ndarray,
        M2: np.ndarray,
        welford_combine_fn: Any,
    ) -> str:
        """Atomically fold one chunk's Welford aggregate into ``welford_scan_<scan_id>_dm<DM>.npz``."""
        target = self.welford_path(scan_id, dm)
        sid_clean = sanitize_scan_id(scan_id)
        t_arr = np.asarray(times, dtype=np.float64) if times is not None else np.array([], dtype=np.float64)
        c_new = np.asarray(count, dtype=np.int64)
        m_new = np.asarray(mean, dtype=np.float64)
        M2_new = np.asarray(M2, dtype=np.float64)

        if os.path.isfile(target):
            with np.load(target, allow_pickle=False) as prev:
                prev_chunks = (
                    np.asarray(prev["chunk_indices"], dtype=np.int64)
                    if "chunk_indices" in prev.files
                    else np.array([], dtype=np.int64)
                )
                if int(chunk_index) in prev_chunks:
                    logger.info(
                        "[Checkpoint] Chunk %d already folded into %s; skipping duplicate fold.",
                        chunk_index,
                        target,
                    )
                    return target
                c_acc = np.asarray(prev["count"], dtype=np.int64)
                m_acc = np.asarray(prev["mean"], dtype=np.float64)
                M2_acc = np.asarray(prev["M2"], dtype=np.float64)
                t_prev = np.asarray(prev["times"], dtype=np.float64)
                c_out, m_out, M2_out = welford_combine_fn(c_acc, m_acc, M2_acc, c_new, m_new, M2_new)
                t_out = np.concatenate([t_prev, t_arr]) if t_prev.size > 0 else t_arr
                chunk_indices = np.append(prev_chunks, int(chunk_index))
        else:
            c_out, m_out, M2_out = c_new, m_new, M2_new
            t_out = t_arr
            chunk_indices = np.array([int(chunk_index)], dtype=np.int64)

        _atomic_savez(
            target,
            count=c_out,
            mean=m_out,
            M2=M2_out,
            times=t_out,
            scan_id=np.array(sid_clean),
            dm=np.float64(dm),
            chunk_indices=chunk_indices,
        )
        return target

    def mark_chunk_done(
        self,
        *,
        chunk_index: int,
        row_start: int,
        row_end: int,
        scan_id: str | None,
        completed_dms: Sequence[float],
    ) -> str:
        """Atomically write ``chunk_<index:05d>.done.json``."""
        payload = {
            "chunk_index": int(chunk_index),
            "row_start": int(row_start),
            "row_end": int(row_end),
            "scan_id": sanitize_scan_id(scan_id),
            "completed_dms": [float(d) for d in completed_dms],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        path = self.chunk_done_path(chunk_index)
        _atomic_write_json(path, payload)
        logger.info(
            "[Checkpoint] Marked chunk %05d done (rows %d..%d, scan %s, %d DMs) -> %s",
            chunk_index,
            row_start,
            row_end,
            payload["scan_id"],
            len(completed_dms),
            path,
        )
        return path

    def save_chunk_result(
        self,
        *,
        chunk_index: int,
        row_start: int,
        row_end: int,
        scan_id: str | None,
        times: np.ndarray | None,
        welford_data: Any,
        dm_trials: Sequence[float],
        welford_combine_fn: Any,
    ) -> str:
        """Fold all DM Welford aggregates for a completed chunk, then write its done marker."""
        completed_dms: list[float] = []
        if isinstance(welford_data, dict):
            for dm_val, agg in welford_data.items():
                if agg is None:
                    continue
                c, m, M2 = agg[0], agg[1], agg[2]
                self.fold_welford_chunk(
                    chunk_index=chunk_index,
                    scan_id=scan_id,
                    dm=float(dm_val),
                    times=times,
                    count=c,
                    mean=m,
                    M2=M2,
                    welford_combine_fn=welford_combine_fn,
                )
                completed_dms.append(float(dm_val))
        else:
            completed_dms = [float(d) for d in dm_trials]
        return self.mark_chunk_done(
            chunk_index=chunk_index,
            row_start=row_start,
            row_end=row_end,
            scan_id=scan_id,
            completed_dms=completed_dms,
        )

    def load_welford_agg_list(self, dm_trials: Sequence[float] | None = None) -> list[tuple]:
        """
        Load all ``welford_scan_*.npz`` files into ``agg_list`` items compatible with
        ``fastducc.core.finalise_welford_parallel``.
        """
        if not os.path.isdir(self.root_dir):
            return []
        files = sorted(
            os.path.join(self.root_dir, fn)
            for fn in os.listdir(self.root_dir)
            if fn.startswith("welford_scan_") and fn.endswith(".npz")
        )
        trial_list = [float(d) for d in dm_trials] if dm_trials is not None else []
        agg_list: list[tuple] = []
        for path in files:
            with np.load(path, allow_pickle=False) as data:
                c = np.asarray(data["count"], dtype=np.int64)
                m = np.asarray(data["mean"], dtype=np.float64)
                M2 = np.asarray(data["M2"], dtype=np.float64)
                t = np.asarray(data["times"], dtype=np.float64)
                raw_sid = data["scan_id"].item() if "scan_id" in data.files else "default"
                sid = str(raw_sid)
                if sid == "default":
                    sid = ""
                stored_dm = float(data["dm"].item()) if "dm" in data.files else 0.0
            dm_key = stored_dm
            for td in trial_list:
                if np.isclose(stored_dm, td, rtol=0.0, atol=1e-6):
                    dm_key = td
                    break
            agg_list.append((t, None, {dm_key: (c, m, M2)}, sid))
        logger.info("[Checkpoint] Loaded %d Welford checkpoint file(s) from %s", len(agg_list), self.root_dir)
        return agg_list

    def is_final_dm_done(self, dm: float) -> bool:
        path = self.final_dm_marker_path(dm)
        return os.path.isfile(path)

    def mark_final_dm_done(self, dm: float) -> str:
        path = self.final_dm_marker_path(dm)
        payload = {
            "dm": float(dm),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        _atomic_write_text(path, json.dumps(payload, sort_keys=True) + "\n")
        logger.info("[Checkpoint] Marked [Final] DM=%.2f done -> %s", dm, path)
        return path

    def cleanup(self) -> None:
        """Remove ``<candidates_dir>/.checkpoints/<ms_base>/`` (and empty parent ``.checkpoints/``)."""
        if os.path.isdir(self.root_dir):
            shutil.rmtree(self.root_dir)
            logger.info("[Checkpoint] Removed checkpoint directory -> %s", self.root_dir)
        try:
            if os.path.isdir(self.checkpoint_root) and not os.listdir(self.checkpoint_root):
                os.rmdir(self.checkpoint_root)
        except OSError:
            pass
