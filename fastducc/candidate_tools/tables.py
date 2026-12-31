# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import List, Dict, Any, Optional, Union, Iterable, IO
from pathlib import Path

import numpy as np
import astropy.units as u
from astropy.table import Table

from fastducc.candidate_tools.utils import _row_value_to_python
from fastducc.candidate_tools.position_fit import ALL_POS_REFINE_FIELDS


_POS_FLOAT_COLS = (
    "ra_fit_deg",
    "dec_fit_deg",
    "ra_fit_err_arcsec",
    "dec_fit_err_arcsec",
    "pos_fit_offset_arcsec",
    "pos_fit_x_pix",
    "pos_fit_y_pix",
    "pos_fit_fwhm_maj_arcsec",
    "pos_fit_fwhm_min_arcsec",
    "pos_fit_pa_deg",
    "pos_fit_amp",
    "pos_fit_bg",
    "ds_ra_deg",
    "ds_dec_deg",
)


def _attach_position_fit_columns(table: Table, rows: List[Dict[str, Any]]) -> None:
    """Attach canonical 2D Gaussian position-refinement and dynspec-provenance columns to *table*."""
    def _col(k: str, default: Any = np.nan) -> List[Any]:
        return [c.get(k, default) for c in rows]

    for col_name in _POS_FLOAT_COLS:
        vals = [
            float(v) if (v is not None and str(v).strip() not in ("", "None", "--")) else np.nan
            for v in _col(col_name, np.nan)
        ]
        table[col_name] = np.array(vals, dtype=np.float64)

    ok_vals = []
    for v in _col("pos_fit_ok", False):
        if isinstance(v, str):
            ok_vals.append(v.strip().lower() in ("true", "1", "yes", "t"))
        else:
            ok_vals.append(bool(v))
    table["pos_fit_ok"] = np.array(ok_vals, dtype=bool)
    table["pos_fit_status"] = np.array(
        [str(v).strip() if v not in (None, np.nan) and str(v).strip().lower() not in ("none", "nan", "--") else "" for v in _col("pos_fit_status", "")],
        dtype=str,
    )
    table["ds_pos_source"] = np.array(
        [str(v).strip() if v not in (None, np.nan) and str(v).strip().lower() not in ("none", "nan", "--") else "" for v in _col("ds_pos_source", "")],
        dtype=str,
    )


def candidates_to_astropy_table(annotated: List[Dict[str, Any]]) -> Table:
    """
    Convert the list of annotated candidate dicts into an Astropy Table with units.

    Expected keys per candidate dict (from annotate_candidates_with_sky_coords):
      'x','y','l','m','ra_rad','dec_rad','ra_hms','dec_dms','snr','width_samples',
      'time_start','time_end','time_center','duration','t0_idx','t1_idx_excl','center_idx','scan_id',
      'phase_center_field'

    Returns
    -------
    t : astropy.table.Table
        Table with appropriate columns and units.
    """
    if len(annotated) == 0:
        return Table(names=[
            "srcname","x","y","l","m","ra_rad","dec_rad","ra_deg","dec_deg",
            "ra_hms","dec_dms","dm","snr","width_samples",
            "time_start","time_end","time_center","duration",
            "t0_idx","t1_idx_excl","center_idx","scan_id","phase_center_field","origin_ms",
            *ALL_POS_REFINE_FIELDS,
        ], dtype=[
            str, int,int,float,float,float,float,float,float,
            "U20","U20",float,float,int,
            float,float,float,float,
            int,int,int,int,"U64","U128",
            float,float,float,float,float,float,float,float,float,float,float,float,bool,"U32",
            float,float,"U24",
        ])

    def col(key, default=np.nan):
        return [c.get(key, default) for c in annotated]

    srcname = np.array(col("srcname", default=""), dtype=str)
    xs  = np.array(col("x", default=np.int64(-1)), dtype=np.int64)
    ys  = np.array(col("y", default=np.int64(-1)), dtype=np.int64)
    ls  = np.array(col("l"), dtype=float)
    ms  = np.array(col("m"), dtype=float)
    ra_rad = np.array(col("ra_rad"), dtype=float)
    dec_rad = np.array(col("dec_rad"), dtype=float)

    ra_deg  = np.degrees(ra_rad)
    dec_deg = np.degrees(dec_rad)

    ra_hms  = np.array(col("ra_hms", default=""), dtype=str)
    dec_dms = np.array(col("dec_dms", default=""), dtype=str)

    dms          = np.array(col("dm", default=0.0), dtype=float)
    dms          = np.nan_to_num(dms, nan=0.0)
    snr          = np.array(col("snr"), dtype=float)
    width_samples= np.array(col("width_samples", default=np.int64(-1)), dtype=np.int64)

    time_start   = np.array(col("time_start"), dtype=float)
    time_end     = np.array(col("time_end"), dtype=float)
    time_center  = np.array(col("time_center"), dtype=float)
    duration     = np.array(col("duration"), dtype=float)

    t0_idx       = np.array(col("t0_idx", default=np.int64(-1)), dtype=np.int64)
    t1_idx_excl  = np.array(col("t1_idx_excl", default=np.int64(-1)), dtype=np.int64)
    scan_id      = np.array([str(s) if s not in (None, -1, "-1", np.nan) else "" for s in col("scan_id", default="")], dtype=str)
    center_idx   = np.array(col("center_idx", default=np.int64(-1)), dtype=np.int64)

    field_name   = np.array(col("phase_center_field", default=""), dtype=str)
    origin_ms    = np.array(col("origin_ms", default=""), dtype=str)

    t = Table()
    t["srcname"] = srcname
    t["x"] = xs
    t["y"] = ys
    t["l"] = ls * u.dimensionless_unscaled
    t["m"] = ms * u.dimensionless_unscaled
    t["ra_rad"]  = ra_rad * u.rad
    t["dec_rad"] = dec_rad * u.rad
    t["ra_deg"]  = ra_deg * u.deg
    t["dec_deg"] = dec_deg * u.deg
    t["ra_hms"]  = ra_hms
    t["dec_dms"] = dec_dms
    t["dm"]      = dms * (u.pc / (u.cm**3))
    t["snr"]     = snr
    t["width_samples"] = width_samples
    t["time_start"]  = time_start * u.s
    t["time_end"]    = time_end * u.s
    t["time_center"] = time_center * u.s
    t["duration"]    = duration * u.s
    t["t0_idx"]      = t0_idx
    t["t1_idx_excl"] = t1_idx_excl
    t["center_idx"]  = center_idx
    t["scan_id"]     = scan_id
    t["phase_center_field"] = field_name
    t["origin_ms"]   = origin_ms
    _attach_position_fit_columns(t, annotated)

    return t


def candidates_to_astropy_table_periodicity(annotated: List[Dict[str, Any]]) -> Table:
    """
    Convert annotated periodicity candidates into an Astropy Table.

    Expected keys:
      x,y,l,m,ra_rad,dec_rad,ra_hms,dec_dms,srcname,
      snr,f_hz,period_s,nharm_used,algo,phase_center_field
    """
    if len(annotated) == 0:
        return Table(names=[
            "srcname","x","y","l","m",
            "ra_rad","dec_rad","ra_deg","dec_deg","ra_hms","dec_dms",
            "dm","snr","f_hz","period_s","nharm_used","algo","phase_center_field",
            "spec_isolation_ratio","spec_local_contrast",
            *ALL_POS_REFINE_FIELDS,
        ])

    def col(key, default=np.nan):
        return [c.get(key, default) for c in annotated]

    xs = np.array(col("x", -1), dtype=np.int64)
    ys = np.array(col("y", -1), dtype=np.int64)
    ls = np.array(col("l"), dtype=float)
    ms = np.array(col("m"), dtype=float)
    if any(c.get("ra_rad") is not None for c in annotated):
        ra_rad = np.array(col("ra_rad"), dtype=float)
        ra_deg = np.degrees(ra_rad)
    else:
        ra_deg = np.array(col("ra_deg", 0.0), dtype=float)
        ra_rad = np.radians(ra_deg)

    if any(c.get("dec_rad") is not None for c in annotated):
        dec_rad = np.array(col("dec_rad"), dtype=float)
        dec_deg = np.degrees(dec_rad)
    else:
        dec_deg = np.array(col("dec_deg", 0.0), dtype=float)
        dec_rad = np.radians(dec_deg)
    ra_hms = np.array(col("ra_hms", ""), dtype=str)
    dec_dms = np.array(col("dec_dms", ""), dtype=str)
    srcname = np.array(col("srcname", ""), dtype=str)
    field_name = np.array(col("phase_center_field", ""), dtype=str)

    dms = np.array(col("dm", 0.0), dtype=float)
    dms = np.nan_to_num(dms, nan=0.0)
    snr = np.array(col("snr"), dtype=float)
    f_hz = np.array(col("f_hz"), dtype=float)
    period_s = np.array(col("period_s"), dtype=float)
    nharm_used = np.array(col("nharm_used", 1), dtype=np.int64)
    algo = np.array(col("algo", "periodicity"), dtype=str)

    t = Table()
    t["srcname"] = srcname
    t["x"] = xs
    t["y"] = ys
    t["l"] = ls * u.dimensionless_unscaled
    t["m"] = ms * u.dimensionless_unscaled
    t["ra_rad"] = ra_rad * u.rad
    t["dec_rad"] = dec_rad * u.rad
    t["ra_deg"] = ra_deg * u.deg
    t["dec_deg"] = dec_deg * u.deg
    t["ra_hms"] = ra_hms
    t["dec_dms"] = dec_dms
    t["dm"] = dms * (u.pc / (u.cm**3))
    t["snr"] = snr
    t["f_hz"] = f_hz * u.Hz
    t["period_s"] = period_s * u.s
    t["nharm_used"] = nharm_used
    t["algo"] = algo
    t["phase_center_field"] = field_name

    optional_cols = [
        "width_bins", "duty_cycle", "sbid", "beam", "scan",
        "downsample_factor", "plan_bins", "effective_time_res", "best_b",
        "plan_idx", "base_period_s", "row_idx", "global_row_idx",
        "range_name", "range_idx", "ranges_all",
        "range_period_min", "range_period_max", "range_bins_min", "range_bins_max",
        "cand_bins", "cand_subints",
        "cutout_fits", "fullframe_fits", "summary_plot", "profile_npz", "lightcurve_npz",
        "psrcat_match_name", "psrcat_name", "psrcat_sep_arcsec", "psrcat_period_s", "psrcat_p0", "psrcat_dm", "is_psrcat_match",
        "racs_match_name", "racs_match", "racs_source_name", "racs_sep_arcsec", "racs_flux_mjy", "racs_flux_jy",
        "n_periods", "n_non_harmonic", "frac_harmonic", "period_dispersion_ratio",
        "cont_flux_jy", "cont_rms_jy", "cont_snr",
        "continuum_association", "cand_classification", "candidate_flag",
        "is_point_like", "is_valid_flux", "morphology_verdict",
        "spec_isolation_ratio", "spec_local_contrast",
    ]
    for opt in optional_cols:
        vals = col(opt, None)
        if any(v is not None for v in vals):
            t[opt] = vals
    _attach_position_fit_columns(t, annotated)
    return t


def astropy_table_to_candidates(
    source: Union[str, Path, IO[bytes], IO[str], Table], 
    *, 
    drop_derived: bool = False, 
    subset_keys: Optional[Iterable[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Convert an Astropy Table back into a list of candidate dicts.
    This is the inverse of candidates_to_astropy_table, but may be lossy if the table was modified.
    """
    if isinstance(source, Table):
        t = source
    else:
        fmt = "votable" if str(source).lower().endswith((".vot", ".xml")) else "csv"
        t = Table.read(source, format=fmt)

    if len(t) == 0:
        return []

    colnames = list(t.colnames)

    if drop_derived:
        for k in ("ra_deg", "dec_deg"):
            if k in colnames:
                colnames.remove(k)

    if subset_keys is not None:
        subset = set(subset_keys)
        colnames = [c for c in colnames if c in subset]

    candidates: List[Dict[str, Any]] = []
    for row in t:
        d: Dict[str, Any] = {}
        for c in colnames:
            d[c] = _row_value_to_python(row[c])
        candidates.append(d)
    return candidates


def save_candidates_table(table: Table, csv_path: str, vot_path: Optional[str] = None) -> None:
    """Save the Astropy Table to CSV (``vot_path`` is accepted for API compatibility only)."""
    table.write(csv_path, format="csv", overwrite=True)


def save_periodicity_candidates_table(table: Table, csv_path: str, vot_path: Optional[str] = None) -> None:
    """Save periodicity candidates table to CSV."""
    save_candidates_table(table, csv_path, vot_path)
