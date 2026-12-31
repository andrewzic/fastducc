#!/usr/bin/env python3
"""
dynspec.py - High-Performance In-Memory Phased Visibility Streaming Dynamic Spectrum Extraction

Streams Measurement Set visibilities in row chunks via ``casacore.tables``, rotates the
phase centre to one or more sky positions ``(l, m, n)``, and accumulates weighted unflagged
visibilities in memory to form phased dynamic spectra (Stokes I or individual correlations).

Python API
----------
Single source from a Measurement Set::

    from fastducc.dynspec import extract_dynamic_spectrum

    spec = extract_dynamic_spectrum(
        ms_path="/path/to/beam13.uvsub.ms",
        ra="18:01:45.4",
        dec="-29:20:52.1",
        cand_id="J180145.4-292052.1",
        dm=115.45,
        t_center=5278348912.85,
        t_window_s=60.0,
        rfi_mad_thresh=3.0,
        dedisperse=True,
        out_path="J180145.4-292052.1.ds",
    )

Catalogue of sources from a single Measurement Set::

    from fastducc.dynspec import extract_catalogue_from_ms

    specs = extract_catalogue_from_ms(
        ms_path="/path/to/beam13.uvsub.ms",
        catalogue="sources.csv",
        beam="beam13",
        out_dir="./dynspecs",
    )

Multi-beam observation catalogue (serial, Dask-local, or Dask-SLURM)::

    from fastducc.dynspec import batch_extract_catalogue

    summary = batch_extract_catalogue(
        sbid="SB82418",
        data_root="/fred/oz451/azic/data",
        kind="boxcar",
        sbid_subdir="native_combined",
        parallel_mode="serial",
    )

Lower-level helpers for custom pipelines:
- ``extract_phased_dynamic_spectra_from_ms``: batched single-pass streaming over a target list.
- ``extract_phased_dynamic_spectra_from_chunk``: zero-I/O extraction from an in-memory chunk cube.
- ``write_dynamic_spectrum_hdf5`` / ``load_dynamic_spectrum_hdf5``: standard ``.ds`` HDF5 I/O.
- ``flag_dynspec_rfi_mad`` / ``dedisperse_dynamic_spectrum``: frequency-axis RFI flagging and dedispersion.
- ``parse_skycoord`` / ``load_targets_from_catalogue``: coordinate and catalogue normalisation.

CLI Usage
---------
Available via ``fastducc-dynspec``, ``python -m fastducc.dynspec``, or ``fastducc dynspec``::

    fastducc-dynspec --ms beam13.uvsub.ms --ra 270.4393 --dec -29.3478 --dm 115.45 -o src.ds
    fastducc-dynspec --ms beam13.uvsub.ms --catalogue sources.csv -o ./dynspecs/
    fastducc-dynspec --sbid SB82418 --data-root /fred/oz451/azic/data --kind boxcar --sbid-subdir native_combined
"""

from __future__ import annotations

import argparse
import collections
import gc
import logging
import math
import os
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

try:
    from casacore.tables import table
except ImportError:
    table = None

try:
    import numba as nb
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    nb = None

from astropy.coordinates import SkyCoord
import astropy.units as u

logger = logging.getLogger("fastducc.dynspec")

# Speed of light in m/s
C_LIGHT = 299792458.0

# Default minimum baseline UV distance in metres (matches fastducc transient search / FD_MIN_UV_DISTANCE_M)
DEFAULT_MIN_UV_DISTANCE_M: float = 200.0

_CORR_CODE_TO_NAME = {
    5: "RR", 6: "RL", 7: "LR", 8: "LL",
    9: "XX", 10: "XY", 11: "YX", 12: "YY",
}


def flag_dynspec_rfi_mad(
    data: np.ndarray,
    *,
    rfi_mad_thresh: float = 3.0,
    fill_value: float = np.nan,
) -> Tuple[np.ndarray, np.ndarray]:
    """Flag narrowband RFI channels along the frequency axis using per-channel variance MAD.

    Computes the temporal variance of each frequency channel and flags channels whose
    variance exceeds ``median + rfi_mad_thresh * 1.4826 * MAD`` across active channels
    (as well as non-finite or all-zero dead channels). Operates strictly along the
    frequency axis so genuine broadband short-duration transient bursts in time are
    preserved.

    Parameters
    ----------
    data : np.ndarray
        2D dynamic spectrum array of shape ``(Ntime, Nchan)``.
    rfi_mad_thresh : float, default 3.0
        MAD sigma threshold above median channel variance. Set ``<= 0`` to disable.
    fill_value : float, default np.nan
        Replacement value written into flagged frequency channels.

    Returns
    -------
    cleaned : np.ndarray
        Float32 copy of ``data`` with flagged frequency channels set to ``fill_value``.
    chan_mask : np.ndarray
        Boolean mask of shape ``(Nchan,)`` where ``True`` marks a flagged channel.
    """
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D dynamic spectrum (Ntime, Nchan), got shape {arr.shape}")

    cleaned = arr.copy()
    nt, nchan = cleaned.shape
    chan_mask = np.zeros(nchan, dtype=bool)
    if nt == 0 or nchan == 0 or rfi_mad_thresh is None or float(rfi_mad_thresh) <= 0.0:
        return cleaned, chan_mask

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        chan_vars = np.nanvar(cleaned.astype(np.float64, copy=False), axis=0)

    active = np.isfinite(chan_vars) & (chan_vars > 0.0)
    if not np.any(active):
        chan_mask[:] = True
        cleaned[:, chan_mask] = fill_value
        return cleaned, chan_mask

    active_vars = chan_vars[active]
    med_var = float(np.median(active_vars))
    mad_var = float(np.median(np.abs(active_vars - med_var)))
    sigma_var = 1.4826 * mad_var

    if sigma_var > 0.0:
        var_thresh = med_var + float(rfi_mad_thresh) * sigma_var
        chan_mask = (chan_vars > var_thresh) | (~active)
    else:
        chan_mask = ~active

    if np.any(chan_mask):
        cleaned[:, chan_mask] = fill_value
        logger.debug(
            "Dynamic spectrum RFI flagging: flagged %d/%d channels (rfi_mad_thresh=%.1f)",
            int(np.sum(chan_mask)),
            nchan,
            float(rfi_mad_thresh),
        )
    return cleaned, chan_mask


def dedisperse_dynamic_spectrum(
    data: np.ndarray,
    freqs: np.ndarray,
    tsamp_s: float,
    dm_pccc: float,
    *,
    align_to: str = "fmax",
    fill_value: float = np.nan,
) -> np.ndarray:
    """Incoherently dedisperse a 2D dynamic spectrum ``(Ntime, Nchan)`` to ``dm_pccc``.

    Uses :func:`fastducc.dedisp.get_dm_delays` (``align_to="fmax"`` by default) and
    pads the left and right edges of the time axis with ``fill_value`` prior to
    applying per-channel integer-sample shifts so wrapped edge samples are cleanly
    masked rather than contaminating the opposite edge.

    Parameters
    ----------
    data : np.ndarray
        2D dynamic spectrum array of shape ``(Ntime, Nchan)``.
    freqs : np.ndarray
        1D channel frequency array of shape ``(Nchan,)`` in MHz or Hz.
    tsamp_s : float
        Sampling interval in seconds.
    dm_pccc : float
        Dispersion measure in pc cm^-3.
    align_to : {'fmax', 'fmin'}, default 'fmax'
        Reference frequency alignment convention passed to ``fastducc.dedisp.get_dm_delays``.
    fill_value : float, default np.nan
        Edge padding value for out-of-bounds shifted samples.

    Returns
    -------
    np.ndarray
        Float32 dedispersed dynamic spectrum of shape ``(Ntime, Nchan)``.
    """
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D dynamic spectrum (Ntime, Nchan), got shape {arr.shape}")

    nt, nchan = arr.shape
    if (
        nt == 0
        or nchan == 0
        or dm_pccc is None
        or not np.isfinite(float(dm_pccc))
        or abs(float(dm_pccc)) <= 0.0
        or tsamp_s is None
        or not np.isfinite(float(tsamp_s))
        or float(tsamp_s) <= 0.0
    ):
        return arr.copy()

    freq_arr = np.asarray(freqs, dtype=np.float64)
    if freq_arr.shape != (nchan,):
        raise ValueError(f"freqs length ({freq_arr.size}) does not match data channel axis ({nchan})")
    freqs_hz = freq_arr * 1e6 if float(np.nanmax(freq_arr)) < 1e6 else freq_arr

    from fastducc.dedisp import get_dm_delays

    delays = get_dm_delays(freqs_hz, float(dm_pccc), float(tsamp_s), align_to=align_to)
    pad = int(np.max(np.abs(delays))) if delays.size > 0 else 0
    if pad == 0:
        return arr.copy()

    padded = np.full((nt + 2 * pad, nchan), fill_value, dtype=np.float32)
    padded[pad : pad + nt, :] = arr

    out = np.empty_like(arr, dtype=np.float32)
    for c in range(nchan):
        d = int(delays[c])
        out[:, c] = padded[pad + d : pad + d + nt, c]
    return out


# =============================================================================
# Numba JIT Kernels for Chunk Visibility Phasing and Accumulation
# =============================================================================

if HAS_NUMBA:
    @nb.njit(parallel=True, fastmath=True)
    def _accumulate_chunk_1d_weights(
        starts: np.ndarray,
        ends: np.ndarray,
        P: np.ndarray,
        data_r: np.ndarray,
        data_i: np.ndarray,
        weights: np.ndarray,
        flags: np.ndarray,
        t_idx: np.ndarray,
        freq_coeffs: np.ndarray,
        numerators: np.ndarray,
        denom: np.ndarray,
    ) -> None:
        """
        Parallel accumulation across non-overlapping time slices with 1D row weights.
        P: (B, K) geometric delays (u*l + v*m + w*(n-1)) in meters.
        data_r, data_i: (B, Nchan) real and imag parts of visibilities.
        weights: (B,) float32 weights per row.
        flags: (B, Nchan) boolean flags.
        t_idx: (B,) int32 time bin indices.
        freq_coeffs: (Nchan,) float32 array (2*pi*nu/c).
        numerators: (K, Ntime, Nchan) float32 accumulator.
        denom: (Ntime, Nchan) float32 accumulator.
        """
        n_slices = len(starts)
        K = P.shape[1]
        Nchan = len(freq_coeffs)

        for s in nb.prange(n_slices):
            r_start = starts[s]
            r_end = ends[s]
            for r in range(r_start, r_end):
                t = t_idx[r]
                w = weights[r]
                if w <= 0.0:
                    continue
                # 1. Accumulate denominator once per valid visibility
                for c in range(Nchan):
                    if not flags[r, c]:
                        denom[t, c] += w

                # 2. Accumulate phased visibilities for each target
                for k in range(K):
                    p = P[r, k]
                    for c in range(Nchan):
                        if not flags[r, c]:
                            phi = p * freq_coeffs[c]
                            # rot = exp(-i*phi) = cos(phi) - i*sin(phi)
                            # Re((dr + i*di) * (cos(phi) - i*sin(phi))) = dr*cos(phi) + di*sin(phi)
                            cos_p = np.cos(phi)
                            sin_p = np.sin(phi)
                            numerators[k, t, c] += w * (data_r[r, c] * cos_p + data_i[r, c] * sin_p)

    @nb.njit(parallel=True, fastmath=True)
    def _accumulate_chunk_2d_weights(
        starts: np.ndarray,
        ends: np.ndarray,
        P: np.ndarray,
        data_r: np.ndarray,
        data_i: np.ndarray,
        weights: np.ndarray,
        flags: np.ndarray,
        t_idx: np.ndarray,
        freq_coeffs: np.ndarray,
        numerators: np.ndarray,
        denom: np.ndarray,
    ) -> None:
        """
        Parallel accumulation across non-overlapping time slices with 2D channel weights.
        weights: (B, Nchan) float32 weights.
        """
        n_slices = len(starts)
        K = P.shape[1]
        Nchan = len(freq_coeffs)

        for s in nb.prange(n_slices):
            r_start = starts[s]
            r_end = ends[s]
            for r in range(r_start, r_end):
                t = t_idx[r]
                for c in range(Nchan):
                    if not flags[r, c]:
                        w = weights[r, c]
                        if w > 0.0:
                            denom[t, c] += w

                for k in range(K):
                    p = P[r, k]
                    for c in range(Nchan):
                        if not flags[r, c]:
                            w = weights[r, c]
                            if w > 0.0:
                                phi = p * freq_coeffs[c]
                                cos_p = np.cos(phi)
                                sin_p = np.sin(phi)
                                numerators[k, t, c] += w * (data_r[r, c] * cos_p + data_i[r, c] * sin_p)
    @nb.njit(parallel=True, fastmath=True)
    def _accumulate_chunk_cube(
        P: np.ndarray,
        vis_r: np.ndarray,
        vis_i: np.ndarray,
        wgt: np.ndarray,
        freq_coeffs: np.ndarray,
        numerators: np.ndarray,
        denom: np.ndarray,
    ) -> None:
        """
        Parallel accumulation over time bins for an in-memory chunk visibility cube.

        Parameters
        ----------
        P : (K, nbl, nt) float32 geometric delays (u*l + v*m + w*(n-1)) in metres.
        vis_r, vis_i : (nbl, nchan, nt) float32 real and imaginary visibilities.
        wgt : (nbl, nchan, nt) float32 weights (zero for flagged samples).
        freq_coeffs : (nchan,) float32 array (2*pi*nu/c).
        numerators : (K, nt, nchan) float32 accumulator.
        denom : (nt, nchan) float32 accumulator.
        """
        K = P.shape[0]
        nbl = vis_r.shape[0]
        nchan = vis_r.shape[1]
        nt = vis_r.shape[2]

        for t in nb.prange(nt):
            for c in range(nchan):
                fc = freq_coeffs[c]
                d_acc = np.float32(0.0)
                for b in range(nbl):
                    w = wgt[b, c, t]
                    if w > 0.0:
                        d_acc += w
                denom[t, c] = d_acc
                if d_acc <= 0.0:
                    continue

                for k in range(K):
                    n_acc = np.float32(0.0)
                    for b in range(nbl):
                        w = wgt[b, c, t]
                        if w > 0.0:
                            phi = P[k, b, t] * fc
                            cos_p = np.cos(phi)
                            sin_p = np.sin(phi)
                            n_acc += w * (vis_r[b, c, t] * cos_p + vis_i[b, c, t] * sin_p)
                    numerators[k, t, c] = n_acc
else:
    def _accumulate_chunk_cube(
        P, vis_r, vis_i, wgt, freq_coeffs, numerators, denom
    ):
        K = P.shape[0]
        nbl, nchan, nt = vis_r.shape
        denom[:, :] = np.sum(np.where(wgt > 0.0, wgt, 0.0), axis=0).T
        pos_wgt = np.where(wgt > 0.0, wgt, 0.0)
        for k in range(K):
            phi = P[k, :, None, :] * freq_coeffs[None, :, None]
            phased = vis_r * np.cos(phi) + vis_i * np.sin(phi)
            numerators[k, :, :] = np.sum(pos_wgt * phased, axis=0).T

    def _accumulate_chunk_1d_weights(
        starts, ends, P, data_r, data_i, weights, flags, t_idx, freq_coeffs, numerators, denom
    ):
        K = P.shape[1]
        Nchan = len(freq_coeffs)
        B = len(t_idx)
        for r in range(B):
            t = t_idx[r]
            w = weights[r]
            if w <= 0.0:
                continue
            for c in range(Nchan):
                if not flags[r, c]:
                    denom[t, c] += w
                    fc = freq_coeffs[c]
                    dr = data_r[r, c]
                    di = data_i[r, c]
                    for k in range(K):
                        phi = P[r, k] * fc
                        cos_p = math.cos(phi)
                        sin_p = math.sin(phi)
                        numerators[k, t, c] += w * (dr * cos_p + di * sin_p)

    def _accumulate_chunk_2d_weights(
        starts, ends, P, data_r, data_i, weights, flags, t_idx, freq_coeffs, numerators, denom
    ):
        K = P.shape[1]
        Nchan = len(freq_coeffs)
        B = len(t_idx)
        for r in range(B):
            t = t_idx[r]
            for c in range(Nchan):
                if not flags[r, c]:
                    w = weights[r, c]
                    if w > 0.0:
                        denom[t, c] += w
                        fc = freq_coeffs[c]
                        dr = data_r[r, c]
                        di = data_i[r, c]
                        for k in range(K):
                            phi = P[r, k] * fc
                            cos_p = math.cos(phi)
                            sin_p = math.sin(phi)
                            numerators[k, t, c] += w * (dr * cos_p + di * sin_p)


def _compute_disjoint_slices(
    t_chunk_idx: np.ndarray,
    n_threads: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Partition rows into n_threads slices such that no two slices share any timestamp bin.
    Eliminates race conditions when writing into global accumulator arrays.
    """
    B = len(t_chunk_idx)
    if B == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    if B > 1 and not np.all(t_chunk_idx[1:] >= t_chunk_idx[:-1]):
        logger.warning(
            "t_chunk_idx is not monotonically sorted; falling back to a single sequential slice "
            "to avoid concurrent write races."
        )
        return np.array([0], dtype=np.int32), np.array([B], dtype=np.int32)
    n_sl = min(max(1, n_threads), B)
    target_split = np.linspace(0, B, n_sl + 1).astype(int)
    starts = []
    ends = []
    cur = 0

    for i in range(n_sl):
        start = cur
        if i == n_sl - 1:
            end = B
        else:
            raw_end = target_split[i + 1]
            t_val = t_chunk_idx[raw_end]
            # Advance split boundary to first row with t_val + 1
            split_pos = int(np.searchsorted(t_chunk_idx, t_val + 1))
            end = min(split_pos, B)

        if end > start:
            starts.append(start)
            ends.append(end)
            cur = end

    return np.array(starts, dtype=np.int32), np.array(ends, dtype=np.int32)


# =============================================================================
# Coordinate & Time-Window Helpers
# =============================================================================

def parse_skycoord(
    ra: Union[float, int, str, SkyCoord],
    dec: Optional[Union[float, int, str]] = None,
) -> SkyCoord:
    """Parse sky coordinates from a ``SkyCoord``, decimal degrees, or sexagesimal strings.

    Parameters
    ----------
    ra : float, int, str, or SkyCoord
        Right Ascension in degrees (numeric or numeric string), sexagesimal string
        (e.g. ``'18:01:45.4'`` or ``'18h01m45.4s'``), combined coordinate string
        (when ``dec is None``), or an existing :class:`astropy.coordinates.SkyCoord`.
    dec : float, int, or str, optional
        Declination in degrees or sexagesimal string. Omit when ``ra`` is a
        ``SkyCoord`` or combined coordinate string.

    Returns
    -------
    SkyCoord
        Validated ICRS sky coordinate.
    """
    if isinstance(ra, SkyCoord):
        if dec is not None:
            raise ValueError("Do not supply dec when ra is already a SkyCoord.")
        sc = ra
    elif dec is None:
        if not isinstance(ra, str):
            raise ValueError("dec is required unless ra is a SkyCoord or combined coordinate string.")
        raw = ra.strip().replace(",", " ")
        parts = raw.split()
        if len(parts) != 2:
            raise ValueError(
                f"Expected a two-token coordinate string '<ra> <dec>', got {ra!r}"
            )
        return parse_skycoord(parts[0], parts[1])
    else:
        ra_num: Optional[float] = None
        dec_num: Optional[float] = None
        try:
            ra_num = float(ra)
            dec_num = float(dec)
        except (TypeError, ValueError):
            ra_num = None
            dec_num = None

        if ra_num is not None and dec_num is not None:
            sc = SkyCoord(ra_num, dec_num, unit=(u.deg, u.deg))
        else:
            ra_s = str(ra).strip()
            dec_s = str(dec).strip()
            if not ra_s or not dec_s:
                raise ValueError(f"Empty coordinate string: ra={ra!r}, dec={dec!r}")
            if any(ch in ra_s.lower() for ch in ("h", ":")):
                sc = SkyCoord(ra_s, dec_s, unit=(u.hourangle, u.deg))
            else:
                sc = SkyCoord(ra_s, dec_s, unit=(u.deg, u.deg))

    ra_deg = float(sc.ra.deg)
    dec_deg = float(sc.dec.deg)
    if not (math.isfinite(ra_deg) and math.isfinite(dec_deg)):
        raise ValueError(f"Non-finite coordinates: ra={ra!r}, dec={dec!r}")
    if dec_deg < -90.0 or dec_deg > 90.0:
        raise ValueError(f"Declination out of range [-90, 90]: {dec_deg}")
    return sc


def _coord_to_srcname(sc: SkyCoord) -> str:
    """Format a SkyCoord as a compact IAU-style source label (``JHHMMSS.s±DDMMSS.s``)."""
    ra_hms = sc.ra.hms
    dec_dms = sc.dec.dms
    sign = "-" if sc.dec.deg < 0 else "+"
    return (
        f"J{int(ra_hms.h):02d}{int(ra_hms.m):02d}{ra_hms.s:04.1f}"
        f"{sign}{abs(int(dec_dms.d)):02d}{abs(int(dec_dms.m)):02d}{abs(dec_dms.s):04.1f}"
    )


def _to_raw_ms_seconds(t_val: float) -> float:
    """Convert a timestamp in MJD (< 1e6) or CASA seconds (>= 1e6) to seconds since MJD 0."""
    val = float(t_val)
    if not math.isfinite(val):
        raise ValueError(f"Timestamp must be finite, got {t_val!r}")
    return val * 86400.0 if val < 1e6 else val


def _normalise_time_range(
    time_range: Optional[Tuple[float, float]] = None,
    t_center: Optional[float] = None,
    t_window_s: Optional[float] = None,
) -> Optional[Tuple[float, float]]:
    """Validate and convert an optional time window to ``(t_min_s, t_max_s)`` in CASA seconds."""
    if time_range is not None and (t_center is not None or t_window_s is not None):
        raise ValueError("Specify either time_range or (t_center, t_window_s), not both.")
    if t_center is not None:
        if t_window_s is None or float(t_window_s) <= 0.0:
            raise ValueError("t_window_s must be positive when t_center is specified.")
        tc_s = _to_raw_ms_seconds(t_center)
        half_w = 0.5 * float(t_window_s)
        return (tc_s - half_w, tc_s + half_w)
    if t_window_s is not None:
        raise ValueError("t_center must be specified when t_window_s is provided.")
    if time_range is None:
        return None
    if len(time_range) != 2:
        raise ValueError(f"time_range must be a 2-tuple (t_start, t_end), got {time_range!r}")
    t0_s = _to_raw_ms_seconds(time_range[0])
    t1_s = _to_raw_ms_seconds(time_range[1])
    if t0_s >= t1_s:
        raise ValueError(f"time_range start ({t0_s}) must be strictly less than end ({t1_s}).")
    return (t0_s, t1_s)


def _target_to_skycoord(tgt: Dict[str, Any]) -> SkyCoord:
    """Resolve a target dictionary into a validated :class:`SkyCoord`."""
    if "coord" in tgt and tgt["coord"] is not None:
        return parse_skycoord(tgt["coord"])
    if "ra_rad" in tgt and "dec_rad" in tgt:
        return parse_skycoord(math.degrees(float(tgt["ra_rad"])), math.degrees(float(tgt["dec_rad"])))
    if "ra_deg" in tgt and "dec_deg" in tgt:
        return parse_skycoord(float(tgt["ra_deg"]), float(tgt["dec_deg"]))
    if "ra" in tgt and "dec" in tgt:
        return parse_skycoord(tgt["ra"], tgt["dec"])
    raise ValueError(
        f"Target {tgt.get('id', '<unknown>')} missing coordinates "
        "(expected 'coord', ('ra_deg', 'dec_deg'), ('ra_rad', 'dec_rad'), or ('ra', 'dec'))."
    )


# =============================================================================
# Core Phased Visibility Streaming Engine
# =============================================================================

def extract_phased_dynamic_spectra_from_ms(
    ms_path: Union[str, Path],
    targets: List[Dict[str, Any]],
    chunk_rows: int = 100000,
    pol: str = "I",
    verbose: bool = True,
    n_threads: Optional[int] = None,
    datacolumn: str = "DATA",
    min_uv_distance_m: float = DEFAULT_MIN_UV_DISTANCE_M,
    time_range: Optional[Tuple[float, float]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Extract phased, baseline-averaged dynamic spectra directly from a Measurement Set in RAM
    for a list of targets (candidates) simultaneously in a single sequential streaming pass.

    Parameters
    ----------
    ms_path : str or Path
        Path to the Measurement Set.
    targets : list of dict
        Each dict must contain ``'id'`` and coordinates via ``('ra_deg', 'dec_deg')``,
        ``('ra_rad', 'dec_rad')``, ``('ra', 'dec')``, or ``'coord'`` (``SkyCoord``).
    chunk_rows : int, default 100000
        Number of MS rows to process per streaming iteration.
    pol : str, default "I"
        Polarisation to extract ("I", "XX", "YY", etc.).
    verbose : bool, default True
        Enable progress reporting.
    n_threads : int, optional
        Number of parallel worker slices (defaults to min(16, os.cpu_count())).
    datacolumn : str, default "DATA"
        Measurement Set visibility column name or alias.
    min_uv_distance_m : float, default DEFAULT_MIN_UV_DISTANCE_M
        Minimum baseline UV distance in metres (set ``0.0`` to disable).
    time_range : tuple of (float, float), optional
        Optional inclusive ``(t_start, t_end)`` window in MJD (< 1e6) or raw CASA
        seconds (>= 1e6). Chunks outside the window are skipped without reading visibilities.

    Returns
    -------
    dict
        Mapping cand_id -> dict with keys:
          - 'data': 2D float32 array (N_time, N_chan) of phased dynamic spectrum.
          - 'time': 1D float64 array of elapsed seconds from extraction start.
          - 'time_raw': 1D float64 array of raw casacore timestamps (seconds since MJD 0).
          - 'time_mjd': 1D float64 array of MJD timestamps.
          - 'freq': 1D float64 array of channel frequencies in MHz.
          - 'ra_str': Formatted RA string for barycentring.
          - 'dec_str': Formatted Dec string for barycentring.
          - 'telescope': Telescope name (default: "ASKAP").
          - 'pol': Polarisation label (e.g. "Stokes I").
          - 'cand_id': Target identifier.
    """
    if table is None:
        raise ImportError(
            "casacore.tables is required for extract_phased_dynamic_spectra_from_ms."
        )

    ms_path = Path(ms_path).resolve()
    if not ms_path.is_dir():
        raise FileNotFoundError(f"Measurement Set not found: {ms_path}")

    if not targets:
        return {}

    norm_time_range = _normalise_time_range(time_range=time_range)

    t_start = time.time()
    if verbose:
        logger.info(
            f"Starting in-memory streaming extraction for {len(targets)} candidate(s) "
            f"from {ms_path.name} (pol={pol}, chunk_rows={chunk_rows})..."
        )

    if n_threads is None:
        n_threads = min(16, max(1, os.cpu_count() or 1))

    # 1. Read Phase Centre from FIELD subtable
    field_tb = table(f"{ms_path}/FIELD", readonly=True)
    try:
        pdir = np.array(field_tb.getcol("PHASE_DIR"))
        flat_pdir = pdir.reshape(-1, 2)
        ra0 = float(flat_pdir[0, 0])
        dec0 = float(flat_pdir[0, 1])
    finally:
        field_tb.close()

    # 2. Read Channel Frequencies from SPECTRAL_WINDOW subtable
    spw_tb = table(f"{ms_path}/SPECTRAL_WINDOW", readonly=True)
    try:
        freq_hz = np.array(spw_tb.getcell("CHAN_FREQ", 0), dtype=np.float64)
    finally:
        spw_tb.close()

    nchan = len(freq_hz)
    freq_mhz = freq_hz / 1e6
    freq_coeffs = (2.0 * np.pi / C_LIGHT * freq_hz).astype(np.float32)

    # 3. Read Polarisations and determine combination weights
    pol_tb = table(f"{ms_path}/POLARIZATION", readonly=True)
    try:
        corr_types = pol_tb.getcell("CORR_TYPE", 0)
    finally:
        pol_tb.close()

    corr_labels = [_CORR_CODE_TO_NAME.get(int(c), str(c)) for c in corr_types]
    lbl2idx = {lab: i for i, lab in enumerate(corr_labels)}

    pol_req = pol.upper()
    if pol_req == "I":
        if len(corr_labels) == 1:
            pol_indices = [0]
            pol_factors = [1.0]
        elif "XX" in lbl2idx and "YY" in lbl2idx:
            pol_indices = [lbl2idx["XX"], lbl2idx["YY"]]
            pol_factors = [0.5, 0.5]
        elif "RR" in lbl2idx and "LL" in lbl2idx:
            pol_indices = [lbl2idx["RR"], lbl2idx["LL"]]
            pol_factors = [0.5, 0.5]
        else:
            raise ValueError(
                f"Cannot form Stokes I dynamic spectrum: XX/YY or RR/LL not found in MS correlations {corr_labels}"
            )
    elif pol_req == "V":
        if "XY" in lbl2idx and "YX" in lbl2idx:
            pol_indices = [lbl2idx["XY"], lbl2idx["YX"]]
            pol_factors = [-0.5j, 0.5j]
        elif "RR" in lbl2idx and "LL" in lbl2idx:
            pol_indices = [lbl2idx["RR"], lbl2idx["LL"]]
            pol_factors = [0.5, -0.5]
        else:
            raise ValueError(
                f"Cannot form Stokes V dynamic spectrum: XY/YX or RR/LL not found in MS correlations {corr_labels}"
            )
    elif pol_req in lbl2idx:
        pol_indices = [lbl2idx[pol_req]]
        pol_factors = [1.0]
    else:
        raise ValueError(
            f"Requested polarisation '{pol}' not found in MS correlations {corr_labels}"
        )

    # 4. Compute Direction Cosines (l, m, n-1) for each target
    K = len(targets)
    target_vecs = np.zeros((K, 3), dtype=np.float32)
    cand_metadata = []

    for k, tgt in enumerate(targets):
        c_id = tgt.get("id", f"cand_{k}")
        sc = _target_to_skycoord(tgt)
        ra_deg = float(sc.ra.deg)
        dec_deg = float(sc.dec.deg)
        ra_rad = float(sc.ra.rad)
        dec_rad = float(sc.dec.rad)

        l_k = np.cos(dec_rad) * np.sin(ra_rad - ra0)
        m_k = np.sin(dec_rad) * np.cos(dec0) - np.cos(dec_rad) * np.sin(dec0) * np.cos(ra_rad - ra0)
        n_k = np.sqrt(max(0.0, 1.0 - l_k**2 - m_k**2))
        target_vecs[k] = [l_k, m_k, n_k - 1.0]

        ra_str, dec_str = sc.to_string("hmsdms").split()
        cand_metadata.append({
            "id": c_id,
            "ra_deg": ra_deg,
            "dec_deg": dec_deg,
            "ra_str": ra_str,
            "dec_str": dec_str,
        })

    # 5. Open MS Main Table & Build Unique Timestamps Mapping
    tb = table(str(ms_path), readonly=True)
    try:
        nrows = tb.nrows()
        all_times = tb.getcol("TIME")
        if norm_time_range is not None:
            t_min_s, t_max_s = norm_time_range
            in_window = (all_times >= t_min_s) & (all_times <= t_max_s)
            if not np.any(in_window):
                raise ValueError(
                    f"No MS timestamps in {ms_path.name} fall within time_range "
                    f"[{t_min_s:.3f}, {t_max_s:.3f}] s "
                    f"(MS spans [{float(np.min(all_times)):.3f}, {float(np.max(all_times)):.3f}] s)."
                )
            unique_times, win_inv = np.unique(all_times[in_window], return_inverse=True)
            time_indices = np.full(nrows, -1, dtype=np.int32)
            time_indices[in_window] = win_inv.astype(np.int32)
        else:
            unique_times, time_indices = np.unique(all_times, return_inverse=True)
            time_indices = time_indices.astype(np.int32)
        ntime = len(unique_times)

        if verbose:
            dt_med = float(np.median(np.diff(unique_times))) if ntime > 1 else 0.0
            logger.info(
                f"MS contains {nrows:,} rows; extracting {ntime:,} unique timestamps "
                f"({nchan} channels, dt={dt_med:.3f}s)."
            )

        # Allocate Accumulators in RAM
        numerators = np.zeros((K, ntime, nchan), dtype=np.float32)
        denom = np.zeros((ntime, nchan), dtype=np.float32)

        # Determine data column (accept both short aliases and canonical MS column names)
        _col_aliases = {
            "DATA": "DATA",
            "CORRECTED": "CORRECTED_DATA",
            "CORRECTED_DATA": "CORRECTED_DATA",
            "MODEL": "MODEL_DATA",
            "MODEL_DATA": "MODEL_DATA",
        }
        data_col = _col_aliases.get(datacolumn.upper(), datacolumn.upper())
        if data_col not in tb.colnames():
            if "DATA" in tb.colnames():
                logger.warning(f"Requested column {datacolumn} not in MS; falling back to DATA")
                data_col = "DATA"
            else:
                raise RuntimeError(f"Column {datacolumn} not found in {ms_path}")

        # Determine weight column layout
        has_weight_spectrum = "WEIGHT_SPECTRUM" in tb.colnames()
        has_weight = "WEIGHT" in tb.colnames()

        use_1d_weights = False
        if has_weight:
            if not has_weight_spectrum:
                use_1d_weights = True
            else:
                # Fast check: verify if WEIGHT_SPECTRUM is just broadcast WEIGHT
                n_sample = min(100, nrows)
                sample_ws = tb.getcol("WEIGHT_SPECTRUM", 0, n_sample)
                sample_w = tb.getcol("WEIGHT", 0, n_sample)
                diff = sample_ws[:, :, 0] - sample_w[:, 0:1]
                if np.max(np.abs(diff)) < 1e-6:
                    use_1d_weights = True

        if verbose:
            w_mode = "1D WEIGHT" if use_1d_weights else ("WEIGHT_SPECTRUM" if has_weight_spectrum else "UNIFORM")
            logger.info(f"Using {w_mode} weighting strategy (parallel threads={n_threads}).")

        # 6. Streaming Chunk Loop
        n_chunks = (nrows + chunk_rows - 1) // chunk_rows
        for chunk_idx, row_start in enumerate(range(0, nrows, chunk_rows)):
            row_end = min(row_start + chunk_rows, nrows)
            B = row_end - row_start

            t_chunk_idx = time_indices[row_start:row_end]
            if norm_time_range is not None:
                valid_mask = t_chunk_idx >= 0
                if not np.any(valid_mask):
                    continue
                partial_chunk = not np.all(valid_mask)
            else:
                valid_mask = None
                partial_chunk = False

            uvw = tb.getcol("UVW", row_start, B)
            data_raw = tb.getcol(data_col, row_start, B)
            flag_raw = tb.getcol("FLAG", row_start, B)

            if partial_chunk and valid_mask is not None:
                t_chunk_idx = t_chunk_idx[valid_mask]
                uvw = uvw[valid_mask]
                data_raw = data_raw[valid_mask]
                flag_raw = flag_raw[valid_mask]

            # Extract / combine requested polarisations
            if len(pol_indices) == 1:
                p_idx = pol_indices[0]
                data_r = data_raw[:, :, p_idx].real.astype(np.float32)
                data_i = data_raw[:, :, p_idx].imag.astype(np.float32)
                flags = flag_raw[:, :, p_idx]
            else:
                # Combine dual pols (e.g. Stokes I = (XX + YY)/2 or Stokes V = (-i/2)*(XY - YX))
                p0, p1 = pol_indices[0], pol_indices[1]
                f0, f1 = pol_factors[0], pol_factors[1]
                if isinstance(f0, complex) or isinstance(f1, complex):
                    v_comb = f0 * data_raw[:, :, p0] + f1 * data_raw[:, :, p1]
                    data_r = v_comb.real.astype(np.float32)
                    data_i = v_comb.imag.astype(np.float32)
                else:
                    data_r = (f0 * data_raw[:, :, p0].real + f1 * data_raw[:, :, p1].real).astype(np.float32)
                    data_i = (f0 * data_raw[:, :, p0].imag + f1 * data_raw[:, :, p1].imag).astype(np.float32)
                flags = flag_raw[:, :, p0] | flag_raw[:, :, p1]

            # Apply minimum baseline UV-distance cut (matching main periodicity search)
            if min_uv_distance_m and min_uv_distance_m > 0.0:
                uv_dist2 = uvw[:, 0] ** 2 + uvw[:, 1] ** 2
                short_mask = uv_dist2 < (float(min_uv_distance_m) ** 2)
                if np.any(short_mask):
                    flags = flags | short_mask[:, np.newaxis]

            # Compute geometric dot products P = UVW @ target_vecs.T: shape (B_eff, K)
            P = (uvw @ target_vecs.T).astype(np.float32)

            # Compute non-overlapping slice partitions for multi-threaded accumulation
            starts, ends = _compute_disjoint_slices(t_chunk_idx, n_threads=n_threads)

            if use_1d_weights:
                weights_raw = tb.getcol("WEIGHT", row_start, B)
                if partial_chunk and valid_mask is not None:
                    weights_raw = weights_raw[valid_mask]
                if len(pol_indices) == 1:
                    weights = weights_raw[:, pol_indices[0]].astype(np.float32)
                else:
                    weights = (0.5 * (weights_raw[:, pol_indices[0]] + weights_raw[:, pol_indices[1]])).astype(np.float32)
                _accumulate_chunk_1d_weights(
                    starts, ends, P, data_r, data_i, weights, flags, t_chunk_idx, freq_coeffs, numerators, denom
                )
            elif has_weight_spectrum:
                ws_raw = tb.getcol("WEIGHT_SPECTRUM", row_start, B)
                if partial_chunk and valid_mask is not None:
                    ws_raw = ws_raw[valid_mask]
                if len(pol_indices) == 1:
                    weights = ws_raw[:, :, pol_indices[0]].astype(np.float32)
                else:
                    weights = (0.5 * (ws_raw[:, :, pol_indices[0]] + ws_raw[:, :, pol_indices[1]])).astype(np.float32)
                _accumulate_chunk_2d_weights(
                    starts, ends, P, data_r, data_i, weights, flags, t_chunk_idx, freq_coeffs, numerators, denom
                )
            else:
                weights = np.ones(len(t_chunk_idx), dtype=np.float32)
                _accumulate_chunk_1d_weights(
                    starts, ends, P, data_r, data_i, weights, flags, t_chunk_idx, freq_coeffs, numerators, denom
                )

            if verbose and (chunk_idx + 1) % 20 == 0:
                pct = (row_end / nrows) * 100.0
                logger.info(f"Processed chunk {chunk_idx + 1}/{n_chunks} ({pct:.1f}% rows)...")

    finally:
        tb.close()

    # 7. Form Final Dynamic Spectra for all Targets
    t_sec = unique_times - unique_times[0]
    time_mjd = unique_times / 86400.0

    results: Dict[str, Dict[str, Any]] = {}
    for k, meta in enumerate(cand_metadata):
        c_id = meta["id"]
        num_k = numerators[k]

        with np.errstate(divide="ignore", invalid="ignore"):
            spec = np.where(denom > 0.0, num_k / denom, 0.0)
        spec[~np.isfinite(spec)] = 0.0

        results[c_id] = {
            "data": spec,
            "time": t_sec,
            "time_raw": unique_times,
            "time_mjd": time_mjd,
            "freq": freq_mhz,
            "ra_str": meta["ra_str"],
            "dec_str": meta["dec_str"],
            "ra_deg": meta["ra_deg"],
            "dec_deg": meta["dec_deg"],
            "telescope": "ASKAP",
            "pol": f"Stokes {pol}",
            "cand_id": c_id,
            "min_uv_distance_m": float(min_uv_distance_m or 0.0),
        }

    t_total = time.time() - t_start
    if verbose:
        logger.info(
            f"Successfully extracted {len(results)} dynamic spectra in {t_total:.2f}s "
            f"({t_total / max(1, len(results)):.2f}s per candidate)."
        )

    return results


def extract_phased_dynamic_spectra_from_chunk(
    times: np.ndarray,
    chan_freq: np.ndarray,
    vis_3d: np.ndarray,
    wgt_3d: np.ndarray,
    uvw_3d: np.ndarray,
    ra0_rad: float,
    dec0_rad: float,
    targets: List[Dict[str, Any]],
    *,
    pol: str = "I",
    min_uv_distance_m: float = DEFAULT_MIN_UV_DISTANCE_M,
    telescope: str = "ASKAP",
) -> Dict[str, Dict[str, Any]]:
    """
    Extract phased, baseline-averaged dynamic spectra directly from an in-memory
    visibility chunk cube (already loaded by ``imaging.load_chunk_data``) with
    zero additional Measurement Set disk I/O.

    Parameters
    ----------
    times : np.ndarray
        1D float64 array of chunk timestamps (seconds since MJD 0), shape ``(nt,)``.
    chan_freq : np.ndarray
        1D float64 array of channel frequencies in Hz, shape ``(nchan,)``.
    vis_3d : np.ndarray
        Complex visibilities, shape ``(nbl, nchan, nt)``.
    wgt_3d : np.ndarray
        Real weights (zero for flagged samples), shape ``(nbl, nchan, nt)``.
    uvw_3d : np.ndarray
        Baseline UVW coordinates in metres, shape ``(nbl, 3, nt)``.
    ra0_rad, dec0_rad : float
        Phase centre RA and Dec in radians.
    targets : list of dict
        Each dict must contain ``'id'`` and either ``('ra_rad', 'dec_rad')`` or
        ``('ra_deg', 'dec_deg')``.
    pol : str, default "I"
        Polarisation label for metadata.
    min_uv_distance_m : float, default 0.0
        Optional minimum baseline UV distance in metres.
    telescope : str, default "ASKAP"
        Telescope name for metadata.

    Returns
    -------
    dict
        Mapping ``cand_id -> dict`` matching ``extract_phased_dynamic_spectra_from_ms``.
    """
    if not targets:
        return {}

    times_arr = np.asarray(times, dtype=np.float64)
    freq_hz = np.asarray(chan_freq, dtype=np.float64)
    nbl, nchan, nt = vis_3d.shape
    if len(times_arr) != nt:
        raise ValueError(f"times length ({len(times_arr)}) does not match vis_3d time axis ({nt})")
    if len(freq_hz) != nchan:
        raise ValueError(f"chan_freq length ({len(freq_hz)}) does not match vis_3d channel axis ({nchan})")

    freq_mhz = freq_hz / 1e6
    freq_coeffs = (2.0 * np.pi / C_LIGHT * freq_hz).astype(np.float32)

    K = len(targets)
    target_vecs = np.zeros((K, 3), dtype=np.float64)
    cand_metadata = []

    for k, tgt in enumerate(targets):
        c_id = tgt.get("id", f"cand_{k}")
        if "ra_rad" in tgt and "dec_rad" in tgt:
            ra_rad = float(tgt["ra_rad"])
            dec_rad = float(tgt["dec_rad"])
            ra_deg = float(np.degrees(ra_rad))
            dec_deg = float(np.degrees(dec_rad))
        else:
            ra_deg = float(tgt["ra_deg"])
            dec_deg = float(tgt["dec_deg"])
            ra_rad = float(np.radians(ra_deg))
            dec_rad = float(np.radians(dec_deg))

        l_k = math.cos(dec_rad) * math.sin(ra_rad - ra0_rad)
        m_k = math.sin(dec_rad) * math.cos(dec0_rad) - math.cos(dec_rad) * math.sin(dec0_rad) * math.cos(ra_rad - ra0_rad)
        n_k = math.sqrt(max(0.0, 1.0 - l_k * l_k - m_k * m_k))
        target_vecs[k] = [l_k, m_k, n_k - 1.0]

        sc = SkyCoord(ra_deg, dec_deg, unit="deg")
        ra_str, dec_str = sc.to_string("hmsdms").split()
        cand_metadata.append({
            "id": c_id,
            "ra_deg": ra_deg,
            "dec_deg": dec_deg,
            "ra_str": ra_str,
            "dec_str": dec_str,
        })

    # Geometric delays P[k, b, t] = u*l_k + v*m_k + w*(n_k - 1)
    P = np.einsum("kd,bdt->kbt", target_vecs, uvw_3d).astype(np.float32, copy=False)

    vis_r = np.ascontiguousarray(vis_3d.real, dtype=np.float32)
    vis_i = np.ascontiguousarray(vis_3d.imag, dtype=np.float32)
    wgt_f = np.ascontiguousarray(wgt_3d, dtype=np.float32)

    if min_uv_distance_m and min_uv_distance_m > 0.0:
        uv_dist2 = uvw_3d[:, 0, :] ** 2 + uvw_3d[:, 1, :] ** 2
        short_mask = uv_dist2 < (float(min_uv_distance_m) ** 2)
        if np.any(short_mask):
            wgt_f = np.where(short_mask[:, None, :], np.float32(0.0), wgt_f)

    numerators = np.zeros((K, nt, nchan), dtype=np.float32)
    denom = np.zeros((nt, nchan), dtype=np.float32)

    _accumulate_chunk_cube(P, vis_r, vis_i, wgt_f, freq_coeffs, numerators, denom)

    t_sec = times_arr - times_arr[0] if nt > 0 else np.array([], dtype=np.float64)
    time_mjd = times_arr / 86400.0

    results: Dict[str, Dict[str, Any]] = {}
    for k, meta in enumerate(cand_metadata):
        c_id = meta["id"]
        num_k = numerators[k]
        with np.errstate(divide="ignore", invalid="ignore"):
            spec = np.where(denom > 0.0, num_k / denom, np.float32(0.0))
        spec[~np.isfinite(spec)] = 0.0

        results[c_id] = {
            "data": spec,
            "time": t_sec,
            "time_raw": times_arr,
            "time_mjd": time_mjd,
            "freq": freq_mhz,
            "ra_str": meta["ra_str"],
            "dec_str": meta["dec_str"],
            "ra_deg": meta["ra_deg"],
            "dec_deg": meta["dec_deg"],
            "telescope": telescope,
            "pol": f"Stokes {pol}" if pol.upper() == "I" else pol,
            "cand_id": c_id,
            "min_uv_distance_m": float(min_uv_distance_m or 0.0),
        }

    return results


# =============================================================================
# HDF5 I/O Utilities for Dynamic Spectra (.ds)
# =============================================================================

def write_dynamic_spectrum_hdf5(
    spec_data: Dict[str, Any],
    out_path: Union[str, Path],
    datacolumn: str = "data",
    attrs: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Write an in-memory dynamic spectrum dictionary to a standard HDF5 (.ds) file
    compatible with dstools, pdmp_refine, and downstream transient/pulsar pipelines.

    Parameters
    ----------
    spec_data : dict
        Dynamic spectrum dictionary as returned by extract_phased_dynamic_spectra_from_ms.
    out_path : str or Path
        Output file path for the .ds HDF5 file.
    datacolumn : str, default "data"
        Data column identifier (e.g. "DATA", "CORRECTED_DATA").
    attrs : dict, optional
        Extra header attributes to record in the HDF5 root group.

    Returns
    -------
    Path
        Resolved path to the saved .ds file.
    """
    import h5py

    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    data = np.asarray(spec_data["data"], dtype=np.float32)
    time_raw = np.asarray(spec_data.get("time_raw", spec_data.get("time", [])), dtype=np.float64)
    freq_hz = np.asarray(spec_data["freq"], dtype=np.float64)
    # If freq is in MHz (< 1e5), convert to Hz
    if np.max(freq_hz) < 1e6:
        freq_hz = freq_hz * 1e6

    # Shape is (1, Ntime, Nchan, 1) to match dstools single-pol baseline-averaged format
    flux_4d = data[np.newaxis, :, :, np.newaxis].astype(np.complex64)

    with h5py.File(out_path, "w", track_order=True) as f:
        f.attrs["generator"] = "fastducc.dynspec"
        f.attrs["phasecentre"] = f"{spec_data.get('ra_str', '')} {spec_data.get('dec_str', '')}".strip()
        f.attrs["telescope"] = spec_data.get("telescope", "ASKAP")
        f.attrs["datacolumn"] = datacolumn.upper()
        f.attrs["pb_scale"] = 1.0
        f.attrs["polarisations"] = 1
        f.attrs["cand_id"] = str(spec_data.get("cand_id", ""))
        f.attrs["ra_deg"] = float(spec_data.get("ra_deg", 0.0))
        f.attrs["dec_deg"] = float(spec_data.get("dec_deg", 0.0))
        ds_ra_attr = spec_data.get("ds_ra_deg", spec_data.get("ra_deg"))
        ds_dec_attr = spec_data.get("ds_dec_deg", spec_data.get("dec_deg"))
        if ds_ra_attr is not None and math.isfinite(float(ds_ra_attr)):
            f.attrs["ds_ra_deg"] = float(ds_ra_attr)
        if ds_dec_attr is not None and math.isfinite(float(ds_dec_attr)):
            f.attrs["ds_dec_deg"] = float(ds_dec_attr)
        if spec_data.get("ds_pos_source"):
            f.attrs["ds_pos_source"] = str(spec_data["ds_pos_source"])
        if spec_data.get("ra_det_deg") is not None and math.isfinite(float(spec_data["ra_det_deg"])):
            f.attrs["ra_det_deg"] = float(spec_data["ra_det_deg"])
        if spec_data.get("dec_det_deg") is not None and math.isfinite(float(spec_data["dec_det_deg"])):
            f.attrs["dec_det_deg"] = float(spec_data["dec_det_deg"])
        if "pos_fit_ok" in spec_data:
            f.attrs["pos_fit_ok"] = bool(spec_data["pos_fit_ok"])
        if spec_data.get("pos_fit_status"):
            f.attrs["pos_fit_status"] = str(spec_data["pos_fit_status"])
        if "min_uv_distance_m" in spec_data:
            f.attrs["min_uv_distance_m"] = float(spec_data["min_uv_distance_m"])

        if attrs:
            for k, v in attrs.items():
                if k not in f.attrs:
                    f.attrs[k] = v

        f.create_dataset("time", data=time_raw)
        f.create_dataset("frequency", data=freq_hz)
        f.create_dataset("uvdist", data=np.array([0.0], dtype=np.float64))
        f.create_dataset("flux", data=flux_4d)

    return out_path


def load_dynamic_spectrum_hdf5(
    ds_path: Union[str, Path],
    pol: str = "I",
) -> Dict[str, Any]:
    """
    Load a standard .ds HDF5 dynamic spectrum file into a normalized in-memory dictionary.

    Parameters
    ----------
    ds_path : str or Path
        Path to the .ds HDF5 file.
    pol : str, default "I"
        Polarization to extract ("I", "XX", etc.).

    Returns
    -------
    dict
        Dictionary containing:
          - 'data': 2D float32 array (Ntime, Nchan)
          - 'time': 1D float64 array of elapsed seconds
          - 'time_raw': 1D float64 array of timestamps
          - 'time_mjd': 1D float64 array of MJD timestamps
          - 'freq': 1D float64 array of channel frequencies in MHz
          - 'ra_str', 'dec_str': coordinates string if recorded
          - 'attrs': dictionary of HDF5 root attributes
    """
    import h5py

    ds_path = Path(ds_path).resolve()
    if not ds_path.is_file():
        raise FileNotFoundError(f"Dynamic spectrum file not found: {ds_path}")

    with h5py.File(ds_path, "r") as f:
        attrs = dict(f.attrs)
        time_raw = np.array(f["time"][:], dtype=np.float64)
        freq_raw = np.array(f["frequency"][:], dtype=np.float64)
        freq_mhz = freq_raw / 1e6 if np.max(freq_raw) > 1e6 else freq_raw
        flux_raw = f["flux"][:]

        # Extract Stokes I or requested polarisation
        if flux_raw.ndim == 4:
            if flux_raw.shape[-1] == 1:
                data = np.real(flux_raw[0, :, :, 0])
            elif pol.upper() in ("I", "STOKES I"):
                data = 0.5 * np.real(flux_raw[0, :, :, 0] + flux_raw[0, :, :, -1])
            else:
                raise ValueError(
                    f"Unsupported polarisation '{pol}' for 4D dynamic spectrum with "
                    f"{flux_raw.shape[-1]} correlation(s); only Stokes I is supported."
                )
        elif flux_raw.ndim == 3:
            data = np.real(flux_raw[0, :, :])
        elif flux_raw.ndim == 2:
            data = np.real(flux_raw)
        else:
            data = np.real(np.squeeze(flux_raw))

        data = data.astype(np.float32)

    t_sec = time_raw - time_raw[0] if len(time_raw) > 0 else np.array([], dtype=np.float64)
    # Check if time_raw looks like MJD (e.g. ~60000) or seconds (> 1e7)
    if len(time_raw) > 0 and time_raw[0] < 1e5:
        time_mjd = time_raw
    else:
        time_mjd = time_raw / 86400.0 if len(time_raw) > 0 else np.array([], dtype=np.float64)

    phasecentre = str(attrs.get("phasecentre", ""))
    ra_str, dec_str = "", ""
    if phasecentre:
        parts = phasecentre.split()
        if len(parts) >= 2:
            ra_str, dec_str = parts[0], parts[1]

    return {
        "data": data,
        "time": t_sec,
        "time_raw": time_raw,
        "time_mjd": time_mjd,
        "freq": freq_mhz,
        "ra_str": ra_str,
        "dec_str": dec_str,
        "telescope": str(attrs.get("telescope", "ASKAP")),
        "pol": f"Stokes {pol}",
        "cand_id": str(attrs.get("cand_id", ds_path.stem)),
        "path": ds_path,
        "attrs": attrs,
    }


# =============================================================================
# Beam-Batched Catalogue Orchestration (Shared by Periodicity & Transient Pipelines)
# =============================================================================

def resolve_worker_threads(default: int = 2) -> int:
    """Resolve thread count for a Dask/Slurm worker from environment variables."""
    for env_var in ("SLURM_CPUS_PER_TASK", "NUMBA_NUM_THREADS", "OMP_NUM_THREADS"):
        val = os.environ.get(env_var, "").strip()
        if val.isdigit() and int(val) > 0:
            return int(val)
    return max(1, int(default))


def normalise_beam_name(beam_val: str) -> str:
    """Normalise a beam label (e.g. '5', 'beam5', 'beam05') to canonical 'beamNN'."""
    val = str(beam_val or "").strip()
    if not val or val == "None":
        return "beam00"
    first = val.split(",")[0].split()[0]
    digits = re.sub(r"[^0-9]", "", first)
    return f"beam{int(digits):02d}" if digits else first


def _safe_cand_name(name: str) -> str:
    """Sanitise a candidate name for filesystem paths."""
    cleaned = re.sub(r"[^A-Za-z0-9._+-]+", "_", str(name).strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned or "SRC"


def find_ms_for_beam(
    ms_dir: Union[str, Path],
    beam_name: str,
    ms_glob_template: str = "**/cracoData*%s*uvsub.ms",
) -> Optional[Path]:
    """Locate the Measurement Set corresponding to a beam under ``ms_dir``."""
    ms_root = Path(ms_dir)
    if not ms_root.is_dir():
        return None

    b_norm = normalise_beam_name(beam_name)
    digits = re.sub(r"[^0-9]", "", b_norm)

    patterns: List[str] = []
    if "%s" in ms_glob_template:
        patterns.append(ms_glob_template % b_norm)
        if digits:
            patterns.append(ms_glob_template % f"beam{int(digits)}")
            patterns.append(ms_glob_template % digits)
    else:
        patterns.append(ms_glob_template)

    patterns.extend([
        f"*{b_norm}*uvsub.ms",
        f"*{b_norm}*.ms",
    ])

    for pat in patterns:
        matches = sorted(ms_root.glob(pat))
        if matches:
            return matches[0]
        stripped = re.sub(r"^[*/]+", "", pat)
        if stripped != pat:
            matches = sorted(ms_root.glob(stripped))
            if matches:
                return matches[0]
    return None


def discover_obs_catalogue(
    sbid_dir: Union[str, Path],
    sbid: str,
    kind: str = "boxcar",
    sbid_subdir: Optional[str] = None,
) -> Path:
    """Auto-discover the observation-level candidate summary catalogue for an SBID."""
    sbid_path = Path(sbid_dir)
    cand_dir = (sbid_path / sbid_subdir / "candidates") if sbid_subdir else (sbid_path / "candidates")
    stem_pats: List[str] = [
        f"*.{sbid}_obs_{kind}_super_summary",
        f"*.{sbid}_field_{kind}_super_summary",
    ]
    if sbid_subdir:
        stem_pats.append(f"*.{sbid}_{sbid_subdir}_{kind}_super_summary")
    stem_pats.extend([
        f"*_obs_{kind}_top_candidates",
        f"*_obs_{kind}_super_summary",
        f"*_{kind}_super_summary",
    ])
    for stem_pat in stem_pats:
        for ext in ("vot", "xml", "csv"):
            matches = sorted(cand_dir.glob(f"{stem_pat}.{ext}"))
            if matches:
                return matches[0]
    raise FileNotFoundError(f"No candidate catalogue found under {cand_dir} for sbid={sbid}, kind={kind}")


def _parse_field_from_catalogue_path(cat_path: Path) -> str:
    m = re.match(
        r"^(?P<field>[^.]+)\.SB\d{5,}_(?:obs|field|native_combined)_[A-Za-z0-9_]+\.(?:vot|xml|csv)$",
        cat_path.name,
        re.IGNORECASE,
    )
    return m.group("field") if m else ""


def _extract_sbid_from_path(path: Path) -> str:
    for token in (path.name, *[p.name for p in path.parents]):
        m = re.search(r"(SB\d{5,})", token, re.IGNORECASE)
        if m:
            return m.group(1).upper()
    return ""


def _existing_ds_file_matches_position(
    ds_path: Path,
    target_ra_deg: float,
    target_dec_deg: float,
    target_source: str,
) -> bool:
    """Return True iff an existing ``.ds`` file was extracted at the required target position."""
    import h5py
    from fastducc.candidate_tools.position_fit import dynspec_position_matches

    if not ds_path.is_file() or ds_path.stat().st_size <= 0:
        return False
    try:
        with h5py.File(ds_path, "r") as f:
            c_ra = f.attrs.get("ds_ra_deg", f.attrs.get("ra_deg", float("nan")))
            c_dec = f.attrs.get("ds_dec_deg", f.attrs.get("dec_deg", float("nan")))
            c_src = f.attrs.get("ds_pos_source", "")
            if isinstance(c_src, (bytes, np.bytes_)):
                c_src = c_src.decode("utf-8", errors="replace").strip()
    except OSError:
        return False
    return dynspec_position_matches(
        c_ra,
        c_dec,
        c_src,
        target_ra_deg,
        target_dec_deg,
        target_source,
    )


def _ensure_refined_positions_for_targets(
    rows: List[Dict[str, Any]],
    *,
    fallback_h5: Optional[Path] = None,
) -> None:
    """Ensure every target row has position-fit metadata and resolved ``ds_ra_deg``/``ds_dec_deg``/``ds_pos_source``.

    When position-fit fields are not already present on a row, attempts to fit the
    exemplar cutout from ``products_h5`` / ``fallback_h5`` or ``cutout_fits``.
    Always sets ``ds_ra_deg``, ``ds_dec_deg``, and ``ds_pos_source`` (using the
    refined position whenever ``pos_fit_ok == True``, and logging a warning on fallback).
    """
    from astropy.io import fits
    from astropy.wcs import WCS
    from fastducc.candidate_store import open_candidates, update_candidate_h5_metadata
    from fastducc.candidate_tools.position_fit import (
        extract_pos_fit_dict,
        fit_position_2d_gaussian,
        has_populated_position_fit,
        resolve_extraction_position,
    )

    open_stores: Dict[Path, Any] = {}
    h5_meta_updates: Dict[Path, Dict[int, Dict[str, Any]]] = collections.defaultdict(dict)

    def _get_store(p: Path) -> Any:
        rp = p.resolve()
        if rp not in open_stores:
            open_stores[rp] = open_candidates(rp)
        return open_stores[rp]

    try:
        for row in rows:
            if not has_populated_position_fit(row):
                fitted_dict: Optional[Dict[str, Any]] = None
                # 1. Try candidate HDF5 container (row products_h5 or fallback consolidated HDF5)
                h5_cand_path: Optional[Path] = None
                raw_h5 = str(row.get("products_h5") or "").strip()
                if raw_h5 and raw_h5.lower() not in ("none", "nan", "--"):
                    hp = Path(raw_h5)
                    if hp.is_file():
                        h5_cand_path = hp.resolve()
                if h5_cand_path is None and fallback_h5 is not None and fallback_h5.is_file():
                    h5_cand_path = fallback_h5.resolve()

                if h5_cand_path is not None:
                    try:
                        store = _get_store(h5_cand_path)
                        req_hi = row.get("h5_index")
                        hi_int: Optional[int] = None
                        if req_hi is not None:
                            try:
                                _v = int(float(req_hi))
                                if _v >= 0:
                                    hi_int = _v
                            except (TypeError, ValueError):
                                hi_int = None
                        idx_found = store.find_candidate_index(
                            h5_index=hi_int if (raw_h5 and Path(raw_h5).resolve() == h5_cand_path) else None,
                            srcname=str(row.get("srcname") or "") or None,
                            beam=str(row.get("beam_name") or "") or None,
                            dm=float(row["dm"]) if (row.get("dm") is not None and math.isfinite(float(row["dm"]))) else None,
                            time_center=row.get("max_snr_time_center"),
                            width_samples=row.get("max_snr_width"),
                            ra_deg=row.get("ra_deg"),
                            dec_deg=row.get("dec_deg"),
                        )
                        if idx_found is not None:
                            rec = store[idx_found]
                            if has_populated_position_fit(rec.meta):
                                fitted_dict = extract_pos_fit_dict(rec.meta)
                            elif rec.cutout is not None and rec.cutout_wcs is not None:
                                ny, nx = rec.cutout.shape[:2]
                                pol_lbl = str(rec.meta.get("pol", "") or "").strip().upper()
                                fit_res = fit_position_2d_gaussian(
                                    rec.cutout,
                                    rec.cutout_wcs,
                                    x0=float(nx // 2),
                                    y0=float(ny // 2),
                                    ra_det_deg=float(row["ra_deg"]),
                                    dec_det_deg=float(row["dec_deg"]),
                                    allow_negative=(pol_lbl == "V" and rec.method == "boxcar"),
                                )
                                fitted_dict = fit_res.to_metadata_dict()
                                h5_meta_updates[h5_cand_path][int(idx_found)] = fitted_dict
                            row["products_h5"] = str(h5_cand_path)
                            row["h5_index"] = int(idx_found)
                    except Exception as exc:
                        logger.warning(
                            "Could not refine position from HDF5 %s for %s: %s",
                            h5_cand_path.name,
                            row.get("srcname", "<cand>"),
                            exc,
                        )

                # 2. Fallback to standalone cutout FITS if provided on the catalogue row
                if fitted_dict is None:
                    cut_f = str(row.get("cutout_fits") or "").strip()
                    if cut_f and cut_f.lower() not in ("none", "nan", "--") and Path(cut_f).is_file():
                        try:
                            with fits.open(cut_f, memmap=False) as hdul:
                                cut_data = np.squeeze(hdul[0].data)
                                cut_wcs = WCS(hdul[0].header).celestial
                            fit_res = fit_position_2d_gaussian(
                                cut_data,
                                cut_wcs,
                                ra_det_deg=float(row["ra_deg"]),
                                dec_det_deg=float(row["dec_deg"]),
                            )
                            fitted_dict = fit_res.to_metadata_dict()
                        except Exception as exc:
                            logger.warning(
                                "Could not refine position from FITS cutout %s for %s: %s",
                                cut_f,
                                row.get("srcname", "<cand>"),
                                exc,
                            )

                if fitted_dict is not None:
                    row.update(fitted_dict)
                else:
                    row.setdefault("pos_fit_ok", False)
                    row.setdefault("pos_fit_status", "no_cutout")

            ds_ra, ds_dec, ds_src = resolve_extraction_position(
                row,
                ra_det_deg=row.get("ra_deg"),
                dec_det_deg=row.get("dec_deg"),
                label=str(row.get("srcname") or row.get("id") or "<target>"),
                logger_obj=logger,
            )
            row["ds_ra_deg"] = float(ds_ra)
            row["ds_dec_deg"] = float(ds_dec)
            row["ds_pos_source"] = str(ds_src)
    finally:
        for st in open_stores.values():
            st.close()

    for h5_p, upd_map in h5_meta_updates.items():
        if upd_map:
            try:
                update_candidate_h5_metadata(h5_p, upd_map)
            except Exception as exc:
                logger.warning("Failed to persist refined positions to %s: %s", h5_p, exc)


def _update_transient_summary_plots_for_candidate(
    cand: Dict[str, Any],
    ds_file: Path,
    max_plots: int = 10,
) -> bool:
    """Locate existing transient summary plots (or cutouts) for a candidate and update them with ``ds_file``."""
    from fastducc.candidate_tools.plotting import update_candidate_summary_with_dynspec

    srcname = str(cand["srcname"])
    search_dirs: List[Path] = [
        ds_file.parent,
        ds_file.parent / "plots",
        ds_file.parent.parent / "candidates",
        ds_file.parent.parent / "plots",
    ]

    sbid_dir = None
    for parent in ds_file.parents:
        if re.match(r"^SB\d+$", parent.name):
            sbid_dir = parent
            break
    if sbid_dir is not None:
        for k in ("boxcar", "variance"):
            cand_plot_dir = sbid_dir / "candidates" / k / srcname / "plots"
            if cand_plot_dir.is_dir():
                search_dirs.append(cand_plot_dir)

    found_plots: List[Path] = []
    seen = set()
    for sdir in search_dirs:
        if not sdir.is_dir():
            continue
        matches = (
            list(sdir.glob(f"*{srcname}*_summary.pdf"))
            + list(sdir.glob(f"*cand_{srcname}*_summary.pdf"))
        )
        for p in matches:
            resolved = p.resolve()
            if resolved not in seen and resolved.is_file():
                seen.add(resolved)
                found_plots.append(resolved)

    if not found_plots:
        for sdir in search_dirs:
            if not sdir.is_dir():
                continue
            for cd in (sdir, sdir / "cutouts", sdir.parent / "cutouts"):
                if not cd.is_dir():
                    continue
                cut_matches = (
                    list(cd.glob(f"*{srcname}*cutout.fits"))
                    + list(cd.glob(f"*cand_{srcname}*cutout.fits"))
                )
                for c_file in cut_matches:
                    if c_file.is_file():
                        base_cand_dir = c_file.parent.parent if c_file.parent.name == "cutouts" else c_file.parent
                        target_plot_dir = base_cand_dir / "plots"
                        target_plot_dir.mkdir(parents=True, exist_ok=True)
                        synth_plot = target_plot_dir / c_file.name.replace("_cutout.fits", "_summary.pdf")
                        if synth_plot not in seen:
                            seen.add(synth_plot)
                            found_plots.append(synth_plot)

    if not found_plots:
        return False

    target_mjd = None
    if cand.get("max_snr_time_center") is not None:
        try:
            target_mjd = float(cand["max_snr_time_center"]) / 86400.0
        except (TypeError, ValueError):
            target_mjd = None
    target_width = cand.get("max_snr_width")
    target_scan = str(cand.get("max_snr_scan_id") or "")
    target_beam = normalise_beam_name(str(cand.get("beam_name") or ""))
    target_method = str(cand.get("method") or "")

    def _sort_key(p: Path) -> float:
        name = p.name
        score = 0.0
        if target_mjd is not None:
            mjd_m = re.search(r"MJD([\d.]+)", name)
            if mjd_m:
                try:
                    delta_sec = abs(float(mjd_m.group(1)) - target_mjd) * 86400.0
                    if delta_sec < 1.0:
                        score += 1000.0
                    elif delta_sec < 60.0:
                        score += max(0.0, 500.0 - delta_sec * 5.0)
                except ValueError:
                    pass
        w_m = re.search(r"_w(\d+)", name)
        if w_m and target_width is not None:
            file_w = int(w_m.group(1))
            score += 200.0 if file_w == int(target_width) else max(0.0, 50.0 - abs(file_w - int(target_width)))
        if target_scan and target_scan != "combined" and target_scan in name:
            score += 100.0
        if target_beam and target_beam in name:
            score += 80.0
        if target_method and target_method in name:
            score += 50.0
        return -score

    found_plots.sort(key=_sort_key)

    from fastducc.candidate_tools.position_fit import ALL_POS_REFINE_FIELDS

    ds_mtime = ds_file.stat().st_mtime if ds_file.exists() else 0.0
    cand_info = {
        "srcname": srcname,
        "snr": cand.get("snr", np.nan),
        "dm": cand.get("dm", 0.0),
        "sbid": cand.get("sbid", ""),
        "beam": target_beam,
        "scan": target_scan or "combined",
        "field": cand.get("field", ""),
        "ra_deg": cand.get("ra_deg"),
        "dec_deg": cand.get("dec_deg"),
        "width": target_width,
        "method": target_method,
    }
    for pf_key in ALL_POS_REFINE_FIELDS:
        if pf_key in cand:
            cand_info[pf_key] = cand[pf_key]

    updated_any = False
    count = 0
    for p in found_plots:
        png_p = p.with_suffix(".png")
        if png_p.is_file() and png_p.stat().st_mtime >= ds_mtime:
            continue
        try:
            update_candidate_summary_with_dynspec(p, ds_file, candidate_info=cand_info)
            updated_any = True
            count += 1
            if max_plots > 0 and count >= max_plots:
                break
        except Exception as exc:
            logger.warning("Failed to update summary plot %s with %s: %s", p, ds_file.name, exc)

    return updated_any


def _extract_beam_batch_task(task_spec: Dict[str, Any]) -> Dict[str, Any]:
    """
    Execute batched streaming dynamic spectrum extraction for one beam batch.
    Top-level picklable worker entry point for Dask and serial execution.
    """
    t0 = time.time()
    beam_name = str(task_spec["beam_name"])
    batch_index = int(task_spec["batch_index"])
    ms_file_str = task_spec.get("ms_file")
    targets_to_extract: List[Dict[str, Any]] = list(task_spec.get("targets_to_extract") or [])
    candidates: List[Dict[str, Any]] = list(task_spec.get("candidates") or [])
    cfg: Dict[str, Any] = dict(task_spec["extract_kwargs"])

    overwrite = bool(cfg.get("overwrite", False))
    dry_run = bool(cfg.get("dry_run", False))
    update_summary_plots = bool(cfg.get("update_summary_plots", True))
    datacolumn = str(cfg.get("datacolumn", "DATA"))
    pol = str(cfg.get("pol", "I"))
    chunk_rows = int(cfg.get("chunk_rows", 100000))
    min_uv_distance_m = float(cfg.get("min_uv_distance_m", 0.0) or 0.0)
    time_range = cfg.get("time_range")

    results: List[Dict[str, Any]] = []
    pending_cands: List[Dict[str, Any]] = []
    needed_target_ids = set()

    for cand in candidates:
        out_file = Path(cand["out_file"])
        if cand.get("skip_reason"):
            results.append({
                "srcname": cand["srcname"],
                "out_file": str(out_file),
                "status": "SKIPPED",
                "message": str(cand["skip_reason"]),
            })
            continue

        ds_ra_t = float(cand.get("ds_ra_deg", cand["ra_deg"]))
        ds_dec_t = float(cand.get("ds_dec_deg", cand["dec_deg"]))
        ds_src_t = str(cand.get("ds_pos_source") or ("refined" if cand.get("pos_fit_ok") else "detection_fallback"))

        if (not overwrite) and out_file.is_file() and out_file.stat().st_size > 0:
            if _existing_ds_file_matches_position(out_file, ds_ra_t, ds_dec_t, ds_src_t):
                plot_updated = False
                if update_summary_plots and not dry_run:
                    plot_updated = _update_transient_summary_plots_for_candidate(cand, out_file)
                msg = "exists" + (" (summary plot updated)" if plot_updated else "")
                results.append({
                    "srcname": cand["srcname"],
                    "out_file": str(out_file),
                    "status": "EXISTS",
                    "message": msg,
                    "ds_ra_deg": ds_ra_t,
                    "ds_dec_deg": ds_dec_t,
                    "ds_pos_source": ds_src_t,
                })
                continue
            logger.info(
                "Invalidating cached .ds %s for %s: position mismatch or unrefined cache (target source=%s); re-extracting.",
                out_file.name,
                cand["srcname"],
                ds_src_t,
            )

        pending_cands.append(cand)
        if cand.get("target_id"):
            needed_target_ids.add(cand["target_id"])

    if not pending_cands:
        return {
            "beam_name": beam_name,
            "batch_index": batch_index,
            "results": results,
            "elapsed_sec": time.time() - t0,
        }

    if dry_run:
        for cand in pending_cands:
            results.append({
                "srcname": cand["srcname"],
                "out_file": str(cand["out_file"]),
                "status": "DRY_RUN",
                "message": f"would extract from {ms_file_str}",
            })
        return {
            "beam_name": beam_name,
            "batch_index": batch_index,
            "results": results,
            "elapsed_sec": time.time() - t0,
        }

    pending_targets = [t for t in targets_to_extract if t["id"] in needed_target_ids]
    extracted_specs: Dict[str, Dict[str, Any]] = {}
    extraction_error: Optional[str] = None

    if not ms_file_str:
        extraction_error = f"Measurement Set not found for beam {beam_name}"
        logger.error("%s", extraction_error)
    elif pending_targets:
        ms_file = Path(ms_file_str)
        n_threads = resolve_worker_threads()
        logger.info(
            "Streaming extraction for %d unique position(s) in %s batch %d from %s (chunk_rows=%d, threads=%d)...",
            len(pending_targets),
            beam_name,
            batch_index,
            ms_file.name,
            chunk_rows,
            n_threads,
        )
        try:
            extracted_specs = extract_phased_dynamic_spectra_from_ms(
                ms_path=ms_file,
                targets=pending_targets,
                chunk_rows=chunk_rows,
                pol=pol,
                datacolumn=datacolumn,
                min_uv_distance_m=min_uv_distance_m,
                n_threads=n_threads,
                time_range=time_range,
                verbose=bool(cfg.get("verbose", False)),
            )
        except Exception as exc:
            extraction_error = f"{type(exc).__name__}: {exc}"
            logger.error(
                "Streaming extraction failed for %s batch %d: %s",
                beam_name,
                batch_index,
                exc,
                exc_info=True,
            )
            extracted_specs = {}

    try:
        written_files = set()
        for cand in pending_cands:
            out_file = Path(cand["out_file"])
            t_id = cand.get("target_id")
            spec_data = extracted_specs.get(t_id) if t_id else None
            if spec_data is None:
                results.append({
                    "srcname": cand["srcname"],
                    "out_file": str(out_file),
                    "status": "FAILED",
                    "message": extraction_error or f"Target {t_id} missing from extraction output",
                })
                continue

            try:
                ds_ra_c = float(cand.get("ds_ra_deg", cand["ra_deg"]))
                ds_dec_c = float(cand.get("ds_dec_deg", cand["dec_deg"]))
                ds_src_c = str(cand.get("ds_pos_source") or ("refined" if cand.get("pos_fit_ok") else "detection_fallback"))
                if out_file not in written_files:
                    spec_copy = dict(spec_data)
                    spec_copy["cand_id"] = cand["srcname"]
                    spec_copy["ds_ra_deg"] = ds_ra_c
                    spec_copy["ds_dec_deg"] = ds_dec_c
                    spec_copy["ds_pos_source"] = ds_src_c
                    spec_copy["ra_det_deg"] = float(cand["ra_deg"])
                    spec_copy["dec_det_deg"] = float(cand["dec_deg"])
                    spec_copy["pos_fit_ok"] = bool(cand.get("pos_fit_ok", False))
                    spec_copy["pos_fit_status"] = str(cand.get("pos_fit_status", ""))
                    extra_attrs = {"dm": float(cand.get("dm", 0.0))} if cand.get("dm") else {}
                    write_dynamic_spectrum_hdf5(
                        spec_data=spec_copy,
                        out_path=out_file,
                        datacolumn=datacolumn,
                        attrs=extra_attrs,
                    )
                    written_files.add(out_file)

                plot_updated = False
                if update_summary_plots:
                    plot_updated = _update_transient_summary_plots_for_candidate(cand, out_file)

                msg = "ok" + (" (summary plot updated)" if plot_updated else "")
                results.append({
                    "srcname": cand["srcname"],
                    "out_file": str(out_file),
                    "status": "OK",
                    "message": msg,
                    "ds_ra_deg": ds_ra_c,
                    "ds_dec_deg": ds_dec_c,
                    "ds_pos_source": ds_src_c,
                })
            except Exception as exc:
                logger.error("Failed writing/plotting %s: %s", out_file, exc, exc_info=True)
                results.append({
                    "srcname": cand["srcname"],
                    "out_file": str(out_file),
                    "status": "FAILED",
                    "message": f"{type(exc).__name__}: {exc}",
                })
    finally:
        extracted_specs.clear()
        gc.collect()

    return {
        "beam_name": beam_name,
        "batch_index": batch_index,
        "results": results,
        "elapsed_sec": time.time() - t0,
    }


# =============================================================================
# Standalone Single-Source & Catalogue API
# =============================================================================

def _read_catalogue_table(catalogue: Union[str, Path, Any]) -> Any:
    """Load a catalogue from a file path or return an existing Astropy Table."""
    from astropy.table import Table

    if isinstance(catalogue, Table):
        return catalogue
    cat_path = Path(catalogue).resolve()
    if not cat_path.is_file():
        raise FileNotFoundError(f"Catalogue file not found: {cat_path}")
    suffix = cat_path.suffix.lower()
    if suffix in (".vot", ".xml"):
        return Table.read(cat_path, format="votable")
    if suffix == ".ecsv":
        return Table.read(cat_path, format="ascii.ecsv")
    if suffix in (".fits", ".fit"):
        return Table.read(cat_path, format="fits")
    if suffix == ".tsv":
        return Table.read(cat_path, format="ascii.tab")
    return Table.read(cat_path, format="ascii.csv")


def load_targets_from_catalogue(
    catalogue: Union[str, Path, Any],
    *,
    ra_col: Optional[str] = None,
    dec_col: Optional[str] = None,
    id_col: Optional[str] = None,
    beam_col: Optional[str] = None,
    dm_col: Optional[str] = None,
    snr_col: Optional[str] = None,
    min_snr: Optional[float] = None,
    min_dm: Optional[float] = None,
    max_cands: Optional[int] = None,
    source_id: Optional[str] = None,
    beam: Optional[str] = None,
    default_method: str = "",
) -> List[Dict[str, Any]]:
    """Load and normalise target entries from a VOTable, CSV/ECSV/FITS file, Astropy Table, or list of dicts.

    Accepts decimal-degree or sexagesimal sky coordinates and supports common column name
    conventions across FastDUCC transient, periodicity, and standalone user catalogues.
    """
    if isinstance(catalogue, (list, tuple)):
        norm_targets: List[Dict[str, Any]] = []
        beam_filter = normalise_beam_name(beam) if beam else None
        for idx, item in enumerate(catalogue):
            if not isinstance(item, dict):
                raise TypeError(f"Catalogue sequence entries must be dicts, got {type(item).__name__}")
            sc = _target_to_skycoord(item)
            raw_id = str(item.get("id") or item.get("srcname") or item.get("name") or _coord_to_srcname(sc)).strip()
            srcname = _safe_cand_name(raw_id)
            sid = str(item.get("source_id", raw_id)).strip()
            if source_id and sid != str(source_id) and raw_id != str(source_id) and srcname != str(source_id):
                continue
            snr_val = float(item["snr"]) if item.get("snr") is not None else float("nan")
            if min_snr is not None and math.isfinite(snr_val) and snr_val < float(min_snr):
                continue
            dm_val = float(item.get("dm", 0.0) or 0.0)
            if min_dm is not None and dm_val < float(min_dm):
                continue
            b_raw = item.get("beam_name") or item.get("beam")
            b_norm = normalise_beam_name(str(b_raw)) if b_raw is not None else None
            if beam_filter and b_norm != beam_filter:
                continue
            entry = dict(item)
            entry.update({
                "id": srcname,
                "source_id": sid,
                "srcname": srcname,
                "ra_deg": float(sc.ra.deg) % 360.0,
                "dec_deg": float(sc.dec.deg),
                "snr": snr_val,
                "dm": dm_val,
                "beam_name": b_norm or "beam00",
                "has_beam": b_norm is not None,
            })
            norm_targets.append(entry)
        if any(math.isfinite(r["snr"]) for r in norm_targets):
            norm_targets.sort(key=lambda r: r["snr"] if math.isfinite(r["snr"]) else -1e9, reverse=True)
        if max_cands is not None and len(norm_targets) > int(max_cands):
            norm_targets = norm_targets[: int(max_cands)]
        return norm_targets

    tbl = _read_catalogue_table(catalogue)
    if len(tbl) == 0:
        return []

    def _resolve_col(explicit: Optional[str], *candidates: str) -> Optional[str]:
        if explicit is not None:
            if explicit not in tbl.colnames:
                raise ValueError(f"Requested column '{explicit}' not found in catalogue (available: {tbl.colnames})")
            return explicit
        return next((c for c in candidates if c in tbl.colnames), None)

    col_ra = _resolve_col(ra_col, "ra_deg", "RA_deg", "ra", "RA", "raj2000", "RAJ2000", "ra_hms", "RA_hms")
    col_dec = _resolve_col(dec_col, "dec_deg", "DEC_deg", "dec", "DEC", "dej2000", "DEJ2000", "dec_dms", "DEC_dms")
    if not (col_ra and col_dec):
        raise ValueError(
            f"Catalogue missing RA/Dec columns (available: {tbl.colnames}). "
            "Provide ra_deg/dec_deg (or ra/dec) or specify ra_col and dec_col."
        )

    col_sid = _resolve_col(None, "source_id", "id", "ID", "srcname", "source_name", "name")
    col_name = _resolve_col(id_col, "srcname", "source_name", "name", "Name", "cand_id", "source_id", "id", "ID")
    col_snr = _resolve_col(snr_col, "max_snr", "snr", "SNR", "peak_snr")
    col_beam = _resolve_col(beam_col, "max_snr_beam", "beam", "beam_name", "beams_all", "primary_beam")
    col_dm = _resolve_col(dm_col, "best_dm", "dm", "DM", "dm_all")
    col_time = _resolve_col(None, "max_snr_time_center", "time_center")
    col_width = _resolve_col(None, "max_snr_width", "width_samples")
    col_scan = _resolve_col(None, "max_snr_scan_id", "scan_id")
    col_method = _resolve_col(None, "method")

    beam_filter = normalise_beam_name(beam) if beam else None
    selected_rows: List[Dict[str, Any]] = []
    for idx, row in enumerate(tbl):
        sc = parse_skycoord(row[col_ra], row[col_dec])
        ra_deg = float(sc.ra.deg) % 360.0
        dec_deg = float(sc.dec.deg)

        raw_name = str(row[col_name]).strip() if col_name else _coord_to_srcname(sc)
        if not raw_name or raw_name in ("--", "None", "nan"):
            raw_name = f"src_{idx:04d}"
        srcname = _safe_cand_name(raw_name)
        sid = str(row[col_sid]).strip() if col_sid else raw_name

        if source_id and sid != str(source_id) and raw_name != str(source_id) and srcname != str(source_id):
            continue

        snr_val = float("nan")
        if col_snr:
            try:
                snr_val = float(str(row[col_snr]).split(",")[0])
            except (TypeError, ValueError):
                snr_val = float("nan")
        if min_snr is not None and math.isfinite(snr_val) and snr_val < float(min_snr):
            continue

        dm_val = 0.0
        if col_dm:
            try:
                dm_val = float(str(row[col_dm]).split(",")[0])
            except (TypeError, ValueError):
                dm_val = 0.0
        if min_dm is not None and dm_val < float(min_dm):
            continue

        has_beam = col_beam is not None
        beam_name = normalise_beam_name(str(row[col_beam])) if has_beam else "beam00"
        if beam_filter and beam_name != beam_filter:
            continue

        max_time = None
        if col_time:
            try:
                t_v = float(row[col_time])
                if math.isfinite(t_v):
                    max_time = t_v
            except (TypeError, ValueError):
                max_time = None

        max_width = None
        if col_width:
            try:
                max_width = int(float(row[col_width]))
            except (TypeError, ValueError):
                max_width = None

        max_scan = str(row[col_scan]).strip().split(",")[0].split()[0] if col_scan else ""
        cand_method = str(row[col_method]).strip() if col_method else default_method

        entry_row: Dict[str, Any] = {
            "id": srcname,
            "source_id": sid,
            "srcname": srcname,
            "ra_deg": ra_deg,
            "dec_deg": dec_deg,
            "snr": snr_val,
            "dm": dm_val,
            "beam_name": beam_name,
            "has_beam": has_beam,
            "max_snr_time_center": max_time,
            "max_snr_width": max_width,
            "max_snr_scan_id": max_scan,
            "method": cand_method,
        }
        from fastducc.candidate_tools.position_fit import ALL_POS_REFINE_FIELDS, extract_pos_fit_dict

        if any(k in tbl.colnames for k in ALL_POS_REFINE_FIELDS):
            entry_row.update(extract_pos_fit_dict(row))
        for aux_col in ("products_h5", "h5_index", "cutout_fits", "x", "y"):
            if aux_col in tbl.colnames:
                val = row[aux_col]
                if val is not None and not np.ma.is_masked(val):
                    s_val = str(val).strip()
                    if s_val and s_val.lower() not in ("none", "nan", "--"):
                        entry_row[aux_col] = val.item() if isinstance(val, np.generic) else val

        selected_rows.append(entry_row)

    if any(math.isfinite(r["snr"]) for r in selected_rows):
        selected_rows.sort(
            key=lambda r: r["snr"] if math.isfinite(r["snr"]) else -1e9,
            reverse=True,
        )
    if max_cands is not None and len(selected_rows) > int(max_cands):
        selected_rows = selected_rows[: int(max_cands)]
    return selected_rows


def _apply_optional_postprocessing(
    spec: Dict[str, Any],
    *,
    dm: float = 0.0,
    rfi_mad_thresh: Optional[float] = None,
    dedisperse: bool = False,
) -> Dict[str, Any]:
    """Optionally apply frequency-axis MAD RFI flagging and incoherent dedispersion."""
    out = dict(spec)
    data = np.asarray(out["data"], dtype=np.float32)

    if rfi_mad_thresh is not None and float(rfi_mad_thresh) > 0.0:
        data, chan_mask = flag_dynspec_rfi_mad(data, rfi_mad_thresh=float(rfi_mad_thresh))
        out["chan_mask"] = chan_mask
        out["rfi_mad_thresh"] = float(rfi_mad_thresh)

    if dedisperse and dm is not None and math.isfinite(float(dm)) and abs(float(dm)) > 0.0:
        times = np.asarray(out.get("time_raw", out["time"]), dtype=np.float64)
        tsamp_s = float(np.median(np.diff(times))) if times.size > 1 else 0.0
        if tsamp_s <= 0.0:
            raise ValueError("Cannot dedisperse dynamic spectrum with fewer than 2 timestamps or non-positive dt.")
        data = dedisperse_dynamic_spectrum(data, out["freq"], tsamp_s, float(dm))
        out["dedispersed"] = True
        out["dm"] = float(dm)
    else:
        out["dedispersed"] = False
        out["dm"] = float(dm or 0.0)

    out["data"] = data
    return out


def extract_dynamic_spectrum(
    ms_path: Union[str, Path],
    ra: Union[float, int, str, SkyCoord],
    dec: Optional[Union[float, int, str]] = None,
    *,
    cand_id: Optional[str] = None,
    dm: float = 0.0,
    pol: str = "I",
    datacolumn: str = "DATA",
    chunk_rows: int = 100000,
    min_uv_distance_m: float = DEFAULT_MIN_UV_DISTANCE_M,
    n_threads: Optional[int] = None,
    time_range: Optional[Tuple[float, float]] = None,
    t_center: Optional[float] = None,
    t_window_s: Optional[float] = None,
    rfi_mad_thresh: Optional[float] = None,
    dedisperse: bool = False,
    out_path: Optional[Union[str, Path]] = None,
    attrs: Optional[Dict[str, Any]] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Extract a phased dynamic spectrum for a single sky position from a Measurement Set.

    Parameters
    ----------
    ms_path : str or Path
        Path to the Measurement Set.
    ra : float, int, str, or SkyCoord
        Right Ascension (degrees or sexagesimal), combined coordinate string, or ``SkyCoord``.
    dec : float, int, or str, optional
        Declination (degrees or sexagesimal). Omit when ``ra`` is a ``SkyCoord`` or combined string.
    cand_id : str, optional
        Source identifier. Defaults to an IAU-style coordinate label (``JHHMMSS.s±DDMMSS.s``).
    dm : float, default 0.0
        Dispersion measure in pc cm^-3 (recorded in HDF5 metadata; applied if ``dedisperse=True``).
    pol : str, default "I"
        Polarisation to extract (``"I"``, ``"XX"``, ``"YY"``, ``"RR"``, ``"LL"``).
    datacolumn : str, default "DATA"
        Measurement Set visibility column name or alias.
    chunk_rows : int, default 100000
        Number of MS rows per streaming chunk.
    min_uv_distance_m : float, default DEFAULT_MIN_UV_DISTANCE_M
        Minimum baseline UV distance in metres (set ``0.0`` to disable).
    n_threads : int, optional
        Parallel worker slices for accumulation.
    time_range : tuple of (float, float), optional
        Optional inclusive ``(t_start, t_end)`` in MJD (< 1e6) or CASA seconds (>= 1e6).
    t_center : float, optional
        Optional centre timestamp in MJD (< 1e6) or CASA seconds (>= 1e6); requires ``t_window_s``.
    t_window_s : float, optional
        Full duration in seconds around ``t_center``.
    rfi_mad_thresh : float, optional
        If positive, apply frequency-axis MAD variance RFI flagging via :func:`flag_dynspec_rfi_mad`.
    dedisperse : bool, default False
        If True and ``dm != 0``, incoherently dedisperse the extracted dynamic spectrum.
    out_path : str or Path, optional
        Output ``.ds`` file path or directory. When provided, writes the HDF5 dynamic spectrum.
    attrs : dict, optional
        Additional HDF5 root attributes when writing ``out_path``.
    verbose : bool, default True
        Enable progress logging.

    Returns
    -------
    dict
        Dynamic spectrum dictionary (same schema as :func:`extract_phased_dynamic_spectra_from_ms`,
        with ``'path'`` populated if ``out_path`` is written).
    """
    sc = parse_skycoord(ra, dec)
    cid = _safe_cand_name(cand_id) if cand_id else _coord_to_srcname(sc)
    eff_time_range = _normalise_time_range(
        time_range=time_range,
        t_center=t_center,
        t_window_s=t_window_s,
    )

    targets = [{"id": cid, "ra_deg": float(sc.ra.deg) % 360.0, "dec_deg": float(sc.dec.deg)}]
    specs = extract_phased_dynamic_spectra_from_ms(
        ms_path=ms_path,
        targets=targets,
        chunk_rows=chunk_rows,
        pol=pol,
        verbose=verbose,
        n_threads=n_threads,
        datacolumn=datacolumn,
        min_uv_distance_m=min_uv_distance_m,
        time_range=eff_time_range,
    )
    spec = _apply_optional_postprocessing(
        specs[cid],
        dm=float(dm or 0.0),
        rfi_mad_thresh=rfi_mad_thresh,
        dedisperse=dedisperse,
    )

    if out_path is not None:
        out_p = Path(out_path)
        if out_p.is_dir() or str(out_path).endswith(os.sep) or str(out_path).endswith("/"):
            out_p.mkdir(parents=True, exist_ok=True)
            out_file = out_p / f"{cid}.ds"
        else:
            out_file = out_p
        extra_attrs: Dict[str, Any] = {"dm": float(dm or 0.0), "dedispersed": bool(spec["dedispersed"])}
        if rfi_mad_thresh is not None and float(rfi_mad_thresh) > 0.0:
            extra_attrs["rfi_mad_thresh"] = float(rfi_mad_thresh)
        if attrs:
            extra_attrs.update(attrs)
        saved = write_dynamic_spectrum_hdf5(
            spec_data=spec,
            out_path=out_file,
            datacolumn=datacolumn,
            attrs=extra_attrs,
        )
        spec["path"] = saved
        if verbose:
            logger.info("Saved dynamic spectrum for %s to %s", cid, saved)

    return spec


def extract_catalogue_from_ms(
    ms_path: Union[str, Path],
    catalogue: Union[str, Path, Any],
    *,
    out_dir: Optional[Union[str, Path]] = None,
    ra_col: Optional[str] = None,
    dec_col: Optional[str] = None,
    id_col: Optional[str] = None,
    beam_col: Optional[str] = None,
    dm_col: Optional[str] = None,
    snr_col: Optional[str] = None,
    min_snr: Optional[float] = None,
    min_dm: Optional[float] = None,
    max_cands: Optional[int] = None,
    source_id: Optional[str] = None,
    beam: Optional[str] = None,
    max_batch_cands: int = 10,
    pol: str = "I",
    datacolumn: str = "DATA",
    chunk_rows: int = 100000,
    min_uv_distance_m: float = DEFAULT_MIN_UV_DISTANCE_M,
    n_threads: Optional[int] = None,
    time_range: Optional[Tuple[float, float]] = None,
    t_center: Optional[float] = None,
    t_window_s: Optional[float] = None,
    rfi_mad_thresh: Optional[float] = None,
    dedisperse: bool = False,
    overwrite: bool = False,
    dry_run: bool = False,
    verbose: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Extract phased dynamic spectra for a catalogue of sources from a single Measurement Set.

    Streams the Measurement Set in batches of ``max_batch_cands`` unique sky positions per pass.
    When ``out_dir`` is provided, writes ``<out_dir>/<srcname>.ds`` for each target (skipping
    existing non-empty files unless ``overwrite=True``).
    """
    ms_file = Path(ms_path).resolve()
    if not ms_file.is_dir():
        raise FileNotFoundError(f"Measurement Set not found: {ms_file}")

    eff_time_range = _normalise_time_range(
        time_range=time_range,
        t_center=t_center,
        t_window_s=t_window_s,
    )

    rows = load_targets_from_catalogue(
        catalogue,
        ra_col=ra_col,
        dec_col=dec_col,
        id_col=id_col,
        beam_col=beam_col,
        dm_col=dm_col,
        snr_col=snr_col,
        min_snr=min_snr,
        min_dm=min_dm,
        max_cands=max_cands,
        source_id=source_id,
        beam=beam,
    )
    if not rows:
        logger.info("No targets remain after catalogue filtering; nothing to extract.")
        return {}

    fallback_h5: Optional[Path] = None
    if isinstance(catalogue, (str, Path)):
        cat_dir = Path(catalogue).resolve().parent
        h5_matches = sorted(cat_dir.glob("*_consolidated_candidates.h5"))
        if h5_matches:
            fallback_h5 = h5_matches[0]
    _ensure_refined_positions_for_targets(rows, fallback_h5=fallback_h5)

    target_out_dir = Path(out_dir).resolve() if out_dir is not None else None
    if target_out_dir is not None and not dry_run:
        target_out_dir.mkdir(parents=True, exist_ok=True)

    results: Dict[str, Dict[str, Any]] = {}
    pending_rows: List[Dict[str, Any]] = []
    for row in rows:
        cid = row["srcname"]
        ds_ra = float(row["ds_ra_deg"])
        ds_dec = float(row["ds_dec_deg"])
        ds_src = str(row["ds_pos_source"])
        if target_out_dir is not None:
            out_file = target_out_dir / f"{cid}.ds"
            if (
                (not overwrite)
                and out_file.is_file()
                and out_file.stat().st_size > 0
                and _existing_ds_file_matches_position(out_file, ds_ra, ds_dec, ds_src)
            ):
                results[cid] = {
                    "cand_id": cid,
                    "ra_deg": row["ra_deg"],
                    "dec_deg": row["dec_deg"],
                    "ds_ra_deg": ds_ra,
                    "ds_dec_deg": ds_dec,
                    "ds_pos_source": ds_src,
                    "dm": row["dm"],
                    "path": out_file,
                    "status": "EXISTS",
                }
                if verbose:
                    logger.info("[EXISTS] %s -> %s", cid, out_file)
                continue
        if dry_run:
            results[cid] = {
                "cand_id": cid,
                "ra_deg": row["ra_deg"],
                "dec_deg": row["dec_deg"],
                "ds_ra_deg": ds_ra,
                "ds_dec_deg": ds_dec,
                "ds_pos_source": ds_src,
                "dm": row["dm"],
                "path": (target_out_dir / f"{cid}.ds") if target_out_dir is not None else None,
                "status": "DRY_RUN",
            }
            if verbose:
                logger.info(
                    "[DRY_RUN] %s (ds_ra=%.5f, ds_dec=%.5f, source=%s) from %s",
                    cid,
                    ds_ra,
                    ds_dec,
                    ds_src,
                    ms_file.name,
                )
            continue
        pending_rows.append(row)

    if not pending_rows:
        return results

    batch_size = max(1, int(max_batch_cands))
    for b_start in range(0, len(pending_rows), batch_size):
        batch = pending_rows[b_start : b_start + batch_size]
        coord_map: Dict[Tuple[float, float], str] = {}
        unique_targets: List[Dict[str, Any]] = []
        row_to_tid: List[Tuple[Dict[str, Any], str]] = []
        for row in batch:
            ds_ra = float(row["ds_ra_deg"])
            ds_dec = float(row["ds_dec_deg"])
            coord_key = (round(ds_ra, 5), round(ds_dec, 5))
            if coord_key in coord_map:
                t_id = coord_map[coord_key]
            else:
                t_id = f"t{len(unique_targets)}_{row['srcname']}"
                coord_map[coord_key] = t_id
                unique_targets.append({
                    "id": t_id,
                    "ra_deg": ds_ra,
                    "dec_deg": ds_dec,
                })
            row_to_tid.append((row, t_id))

        extracted = extract_phased_dynamic_spectra_from_ms(
            ms_path=ms_file,
            targets=unique_targets,
            chunk_rows=chunk_rows,
            pol=pol,
            verbose=verbose,
            n_threads=n_threads,
            datacolumn=datacolumn,
            min_uv_distance_m=min_uv_distance_m,
            time_range=eff_time_range,
        )

        for row, t_id in row_to_tid:
            cid = row["srcname"]
            spec = _apply_optional_postprocessing(
                extracted[t_id],
                dm=float(row.get("dm", 0.0) or 0.0),
                rfi_mad_thresh=rfi_mad_thresh,
                dedisperse=dedisperse,
            )
            spec["cand_id"] = cid
            spec["status"] = "OK"
            spec["ds_ra_deg"] = float(row["ds_ra_deg"])
            spec["ds_dec_deg"] = float(row["ds_dec_deg"])
            spec["ds_pos_source"] = str(row["ds_pos_source"])
            spec["ra_det_deg"] = float(row["ra_deg"])
            spec["dec_det_deg"] = float(row["dec_deg"])
            spec["pos_fit_ok"] = bool(row.get("pos_fit_ok", False))
            spec["pos_fit_status"] = str(row.get("pos_fit_status", ""))

            if target_out_dir is not None:
                out_file = target_out_dir / f"{cid}.ds"
                extra_attrs: Dict[str, Any] = {
                    "dm": float(row.get("dm", 0.0) or 0.0),
                    "dedispersed": bool(spec["dedispersed"]),
                }
                if rfi_mad_thresh is not None and float(rfi_mad_thresh) > 0.0:
                    extra_attrs["rfi_mad_thresh"] = float(rfi_mad_thresh)
                saved = write_dynamic_spectrum_hdf5(
                    spec_data=spec,
                    out_path=out_file,
                    datacolumn=datacolumn,
                    attrs=extra_attrs,
                )
                spec["path"] = saved
                if verbose:
                    logger.info("[OK] %s -> %s", cid, saved)

            results[cid] = spec

    return results


def batch_extract_catalogue(
    *,
    catalogue_path: Optional[Union[str, Path]] = None,
    sbid: Optional[str] = None,
    data_root: Optional[Union[str, Path]] = None,
    kind: str = "boxcar",
    sbid_subdir: Optional[str] = None,
    ms_dir: Optional[Union[str, Path]] = None,
    combined_dir: str = "native_combined",
    ms_glob_template: str = "**/cracoData*%s*uvsub.ms",
    out_dir: Optional[Union[str, Path]] = None,
    ra_col: Optional[str] = None,
    dec_col: Optional[str] = None,
    id_col: Optional[str] = None,
    beam_col: Optional[str] = None,
    dm_col: Optional[str] = None,
    snr_col: Optional[str] = None,
    min_snr: Optional[float] = None,
    min_dm: Optional[float] = None,
    max_cands: Optional[int] = None,
    source_id: Optional[str] = None,
    beam: Optional[str] = None,
    max_batch_cands_per_beam: int = 10,
    chunk_rows: int = 100000,
    pol: str = "I",
    datacolumn: str = "DATA",
    min_uv_distance_m: float = DEFAULT_MIN_UV_DISTANCE_M,
    time_range: Optional[Tuple[float, float]] = None,
    t_center: Optional[float] = None,
    t_window_s: Optional[float] = None,
    overwrite: bool = False,
    dry_run: bool = False,
    update_summary_plots: bool = True,
    verbose: bool = False,
    parallel_mode: str = "serial",
    dask_scheduler_address: Optional[str] = None,
    dask_min_workers: int = 1,
    dask_max_workers: int = 48,
    dask_local_workers: int = 4,
    dask_local_mem: str = "6GB",
    dask_slurm_partition: Optional[str] = None,
    dask_slurm_account: Optional[str] = None,
    dask_slurm_cores: int = 2,
    dask_slurm_mem: str = "6GB",
    dask_slurm_walltime: str = "00:30:00",
    dask_slurm_interface: Optional[str] = None,
    dask_slurm_log_dir: Optional[str] = None,
    dask_job_name: Optional[str] = None,
    dask_target_duration: str = "1500s",
) -> Dict[str, Any]:
    """
    Extract phased dynamic spectra for a candidate catalogue in per-beam batches using
    fastducc's in-memory visibility streaming engine, with unified serial / Dask-local /
    Dask-SLURM execution matching ``lotrun_periodicity``.
    """
    mode = str(parallel_mode or "serial").strip().lower()
    if mode not in ("serial", "dask-local", "dask-slurm"):
        raise ValueError(
            f"Unsupported parallel_mode '{parallel_mode}'. Expected 'serial', 'dask-local', or 'dask-slurm'."
        )

    eff_time_range = _normalise_time_range(
        time_range=time_range,
        t_center=t_center,
        t_window_s=t_window_s,
    )

    if catalogue_path is not None:
        cat_path = Path(catalogue_path).resolve()
        sbid_dir = Path(data_root) / sbid if (data_root and sbid) else cat_path.parent.parent
    elif sbid and data_root:
        sbid_dir = (Path(data_root) / sbid).resolve()
        cat_path = discover_obs_catalogue(sbid_dir, sbid, kind=kind, sbid_subdir=sbid_subdir)
    else:
        raise ValueError("Provide either catalogue_path or both sbid and data_root.")

    if not cat_path.is_file():
        raise FileNotFoundError(f"Catalogue file not found: {cat_path}")

    sbid_lbl = sbid or _extract_sbid_from_path(cat_path)
    fieldname = _parse_field_from_catalogue_path(cat_path) or "field"

    if ms_dir is not None:
        ms_dir_path = Path(ms_dir).resolve()
    else:
        cand_ms_dirs = [sbid_dir / combined_dir, sbid_dir, cat_path.parent]
        ms_dir_path = next((d for d in cand_ms_dirs if d.is_dir() and list(d.glob("*.ms"))), sbid_dir / combined_dir)

    target_out_dir = Path(out_dir).resolve() if out_dir is not None else (ms_dir_path / "candidates")
    target_out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Reading candidate catalogue: %s", cat_path)
    selected_rows = load_targets_from_catalogue(
        cat_path,
        ra_col=ra_col,
        dec_col=dec_col,
        id_col=id_col,
        beam_col=beam_col,
        dm_col=dm_col,
        snr_col=snr_col,
        min_snr=min_snr,
        min_dm=min_dm,
        max_cands=max_cands,
        source_id=source_id,
        beam=beam,
        default_method=kind,
    )
    for row in selected_rows:
        row["field"] = fieldname
        row["sbid"] = sbid_lbl

    if not selected_rows:
        logger.info("No candidates remain after filtering; nothing to extract.")
        return {"completed": 0, "ok": 0, "exists": 0, "skipped": 0, "failed": 0, "results": []}

    # Auto-discover consolidated HDF5 container next to catalogue for on-demand position fitting
    fallback_h5_batch: Optional[Path] = None
    h5_kind_matches = sorted(cat_path.parent.glob(f"*_obs_{kind}_consolidated_candidates.h5"))
    if not h5_kind_matches:
        h5_kind_matches = sorted(cat_path.parent.glob("*_consolidated_candidates.h5"))
    if h5_kind_matches:
        fallback_h5_batch = h5_kind_matches[0]
    _ensure_refined_positions_for_targets(selected_rows, fallback_h5=fallback_h5_batch)

    beam_groups: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in selected_rows:
        beam_groups[r["beam_name"]].append(r)

    batch_size = max(1, int(max_batch_cands_per_beam))
    shared_kwargs = {
        "overwrite": overwrite,
        "dry_run": dry_run,
        "update_summary_plots": update_summary_plots,
        "datacolumn": datacolumn,
        "pol": pol,
        "chunk_rows": int(chunk_rows),
        "min_uv_distance_m": float(min_uv_distance_m or 0.0),
        "time_range": eff_time_range,
        "verbose": verbose,
    }

    batch_tasks: List[Dict[str, Any]] = []
    for beam_name in sorted(beam_groups.keys()):
        beam_rows = beam_groups[beam_name]
        ms_file = find_ms_for_beam(ms_dir_path, beam_name, ms_glob_template=ms_glob_template)
        ms_file_str = str(ms_file.resolve()) if ms_file is not None else None

        for b_idx, b_start in enumerate(range(0, len(beam_rows), batch_size)):
            chunk_rows_list = beam_rows[b_start : b_start + batch_size]
            targets_to_extract: List[Dict[str, Any]] = []
            batch_cands: List[Dict[str, Any]] = []
            coord_map: Dict[Tuple[float, float], str] = {}

            for r in chunk_rows_list:
                out_name = f"{fieldname}.{sbid_lbl}.{beam_name}.combined_cand_{r['srcname']}.ds" if sbid_lbl else f"{fieldname}.{beam_name}.combined_cand_{r['srcname']}.ds"
                out_file = target_out_dir / out_name

                ds_ra_r = float(r["ds_ra_deg"])
                ds_dec_r = float(r["ds_dec_deg"])
                coord_key = (round(ds_ra_r, 5), round(ds_dec_r, 5))
                if coord_key in coord_map:
                    t_id = coord_map[coord_key]
                else:
                    t_id = f"cand_t{len(targets_to_extract)}_{r['srcname']}"
                    coord_map[coord_key] = t_id
                    targets_to_extract.append({
                        "id": t_id,
                        "ra_deg": ds_ra_r,
                        "dec_deg": ds_dec_r,
                    })

                c_entry = dict(r)
                c_entry["out_file"] = str(out_file)
                c_entry["target_id"] = t_id
                batch_cands.append(c_entry)

            batch_tasks.append({
                "beam_name": beam_name,
                "batch_index": b_idx,
                "ms_file": ms_file_str,
                "targets_to_extract": targets_to_extract,
                "candidates": batch_cands,
                "extract_kwargs": shared_kwargs,
            })

    n_tasks = len(batch_tasks)
    logger.info(
        "Prepared %d beam-batch extraction task(s) for %d candidate(s) across %d beam(s) (mode=%s).",
        n_tasks,
        len(selected_rows),
        len(beam_groups),
        mode,
    )

    batch_outputs: List[Dict[str, Any]] = []
    if mode == "serial":
        for i_t, spec in enumerate(batch_tasks, start=1):
            logger.info(
                "[%d/%d] Extracting %s batch %d (%d candidate(s))...",
                i_t,
                n_tasks,
                spec["beam_name"],
                spec["batch_index"],
                len(spec["candidates"]),
            )
            batch_outputs.append(_extract_beam_batch_task(spec))
    else:
        from dask.distributed import as_completed
        from fastducc.dask_utils import get_dask_client

        eff_max = max(1, min(max(1, int(dask_max_workers)), n_tasks))
        eff_min = max(1, min(max(1, int(dask_min_workers)), eff_max))
        local_w = max(1, min(int(dask_local_workers), n_tasks))

        client = None
        cluster = None
        try:
            client, cluster = get_dask_client(
                parallel_mode=mode,
                scheduler_address=dask_scheduler_address,
                stage_name="dynspec",
                sbid=sbid_lbl or None,
                dask_job_name=dask_job_name,
                slurm_log_dir=dask_slurm_log_dir,
                output_dir=str(target_out_dir),
                slurm_partition=dask_slurm_partition,
                slurm_account=dask_slurm_account,
                slurm_cores_per_worker=int(dask_slurm_cores),
                slurm_mem=str(dask_slurm_mem),
                slurm_walltime=str(dask_slurm_walltime),
                slurm_interface=dask_slurm_interface,
                min_workers=eff_min,
                max_workers=eff_max,
                local_workers=local_w,
                local_memory_limit=str(dask_local_mem),
                threads_per_worker=1,
                target_duration=str(dask_target_duration),
            )
            future_to_spec = {}
            for spec in batch_tasks:
                key = f"dynspec-{spec['beam_name']}-b{spec['batch_index']:03d}"
                fut = client.submit(_extract_beam_batch_task, spec, key=key, pure=False)
                future_to_spec[fut] = spec

            n_done = 0
            for fut in as_completed(list(future_to_spec.keys())):
                n_done += 1
                spec = future_to_spec[fut]
                try:
                    out = fut.result()
                    batch_outputs.append(out)
                    logger.info(
                        "[%d/%d] Completed %s batch %d (%d candidate(s)) in %.1f s.",
                        n_done,
                        n_tasks,
                        spec["beam_name"],
                        spec["batch_index"],
                        len(out["results"]),
                        float(out.get("elapsed_sec", 0.0)),
                    )
                except Exception as exc:
                    err_msg = f"{type(exc).__name__}: {exc}"
                    logger.error(
                        "[%d/%d] Dask task failed for %s batch %d: %s",
                        n_done,
                        n_tasks,
                        spec["beam_name"],
                        spec["batch_index"],
                        exc,
                        exc_info=True,
                    )
                    batch_outputs.append({
                        "beam_name": spec["beam_name"],
                        "batch_index": spec["batch_index"],
                        "results": [
                            {
                                "srcname": c["srcname"],
                                "out_file": str(c["out_file"]),
                                "status": "FAILED",
                                "message": f"DaskTaskError: {err_msg}",
                            }
                            for c in spec["candidates"]
                        ],
                        "elapsed_sec": 0.0,
                    })
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception as exc:
                    logger.warning("Error closing Dask client: %s", exc)
            if cluster is not None:
                try:
                    cluster.close()
                except Exception as exc:
                    logger.warning("Error closing Dask cluster: %s", exc)

    all_results: List[Dict[str, Any]] = []
    counts = {"OK": 0, "EXISTS": 0, "DRY_RUN": 0, "SKIPPED": 0, "FAILED": 0}
    for out in batch_outputs:
        for item in out["results"]:
            all_results.append(item)
            st = str(item.get("status", "FAILED"))
            counts[st] = counts.get(st, 0) + 1
            logger.info("[%s] %s: %s", st, item.get("out_file", ""), item.get("message", ""))

    summary = {
        "completed": len(all_results),
        "ok": counts["OK"],
        "exists": counts["EXISTS"],
        "dry_run": counts["DRY_RUN"],
        "skipped": counts["SKIPPED"],
        "failed": counts["FAILED"],
        "results": all_results,
    }
    logger.info(
        "Extraction complete: completed=%d ok=%d exists=%d skipped=%d failed=%d",
        summary["completed"],
        summary["ok"],
        summary["exists"],
        summary["skipped"],
        summary["failed"],
    )
    return summary


# =============================================================================
# Standalone CLI Entry Point
# =============================================================================

def build_cli(
    argv: Optional[Sequence[str]] = None,
    *,
    prog: str = "fastducc-dynspec",
) -> argparse.Namespace:
    """Build and parse CLI arguments for standalone dynamic spectrum extraction."""
    p = argparse.ArgumentParser(
        prog=prog,
        description=(
            "Extract phased, baseline-averaged dynamic spectra from Measurement Set(s) to HDF5 (.ds) "
            "for a single source, a catalogue on a single MS, or a multi-beam observation catalogue."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single source (decimal degrees or sexagesimal) from one Measurement Set:
  fastducc-dynspec --ms beam13.uvsub.ms --ra 270.439323 --dec -29.347798 --cand-id J180145.4-292052.1 --dm 115.45 -o J1801.ds
  fastducc-dynspec --ms beam13.uvsub.ms --coord "18:01:45.4 -29:20:52.1" --t-center 5278348912.85 --t-window 60 -o J1801_win.ds

  # Catalogue of sources from a single Measurement Set:
  fastducc-dynspec --ms beam13.uvsub.ms --catalogue sources.csv --beam beam13 -o ./dynspecs/

  # Multi-beam observation catalogue (serial or Dask):
  fastducc-dynspec --sbid SB82418 --data-root /fred/oz451/azic/data --kind boxcar --sbid-subdir native_combined --parallel-mode serial
""",
    )

    # Single-MS / single-source options
    p.add_argument("--ms", "--msname", dest="ms", default=None,
                   help="Path to a single Measurement Set (single-source or single-MS catalogue mode)")
    p.add_argument("--out", "-o", "--outdir", dest="out", default=None,
                   help="Output .ds file path (single-source mode) or output directory")
    p.add_argument("--ra", default=None,
                   help="Right Ascension in degrees or sexagesimal (e.g. 270.4393 or 18:01:45.4)")
    p.add_argument("--dec", default=None,
                   help="Declination in degrees or sexagesimal (e.g. -29.3478 or -29:20:52.1)")
    p.add_argument("--coord", default=None,
                   help="Combined sky coordinate string '<ra> <dec>' (degrees or sexagesimal)")
    p.add_argument("--cand-id", "--name", dest="cand_id", default=None,
                   help="Source identifier (single-source mode; defaults to IAU-style coordinate label)")
    p.add_argument("--dm", type=float, default=0.0,
                   help="Dispersion measure in pc cm^-3 (default: 0.0)")

    # Catalogue / observation batch orchestration options
    p.add_argument("--catalogue", "--catalog", dest="catalogue", default=None,
                   help="Path to source/candidate catalogue (CSV, VOTable, ECSV, FITS, or TSV)")
    p.add_argument("--ra-col", default=None, help="Override catalogue RA column name")
    p.add_argument("--dec-col", default=None, help="Override catalogue Dec column name")
    p.add_argument("--id-col", default=None, help="Override catalogue source name/ID column name")
    p.add_argument("--beam-col", default=None, help="Override catalogue beam column name")
    p.add_argument("--dm-col", default=None, help="Override catalogue DM column name")
    p.add_argument("--snr-col", default=None, help="Override catalogue S/N column name")
    p.add_argument("--beam", default=None, help="Filter catalogue entries to a specific beam (e.g. beam13)")
    p.add_argument("--sbid", default=None, help="SBID for multi-beam observation batch extraction (e.g. SB82418)")
    p.add_argument("--data-root", default=None, help="Root directory holding SBIDs")
    p.add_argument("--kind", default="boxcar", help="Candidate family for catalogue auto-discovery (default: boxcar)")
    p.add_argument("--sbid-subdir", default=None, help="Optional subdirectory under <SBID> containing candidates/")
    p.add_argument("--ms-dir", default=None, help="Directory containing per-beam Measurement Sets")
    p.add_argument("--combined-dir", default="native_combined", help="Subdirectory under <SBID> for combined MS files")
    p.add_argument("--ms-glob-template", default="**/cracoData*%s*uvsub.ms", help="Glob template for beam MS discovery")
    p.add_argument("--min-snr", type=float, default=None, help="Minimum candidate S/N threshold")
    p.add_argument("--min-dm", type=float, default=None, help="Minimum candidate DM threshold (pc cm^-3)")
    p.add_argument("--max-cands", type=int, default=None, help="Maximum number of top candidates (by S/N) to extract")
    p.add_argument("--source-id", default=None, help="Restrict extraction to a single source_id or srcname")
    p.add_argument("--max-batch-cands-per-beam", "--max-cands-per-pass", dest="max_batch_cands_per_beam",
                   type=int, default=10,
                   help="Maximum targets batched per MS streaming pass (default: 10)")

    # Extraction, time-windowing, and post-processing options
    p.add_argument("--pol", default="I", help="Polarisation to extract ('I', 'XX', 'YY', 'RR', 'LL'; default: I)")
    p.add_argument("--datacolumn", default="DATA", help="MS visibility column (DATA, CORRECTED_DATA, MODEL_DATA)")
    p.add_argument("--chunk-rows", type=int, default=100000, help="Chunk size for MS streaming (default: 100000)")
    p.add_argument("--n-threads", type=int, default=None, help="Parallel worker slices for accumulation")
    p.add_argument("--min-uv-distance-m", "--minuvdist", dest="min_uv_distance_m",
                   type=float, default=DEFAULT_MIN_UV_DISTANCE_M,
                   help="Minimum baseline UV distance in metres (default: 200.0; set 0 to disable)")
    p.add_argument("--no-uv-clip", action="store_true",
                   help="Disable minimum baseline UV distance clipping (equivalent to --min-uv-distance-m 0.0)")
    p.add_argument("--time-range", nargs=2, type=float, metavar=("T_START", "T_END"), default=None,
                   help="Inclusive extraction time window in MJD (<1e6) or CASA seconds (>=1e6)")
    p.add_argument("--t-center", type=float, default=None,
                   help="Centre timestamp in MJD (<1e6) or CASA seconds (>=1e6); requires --t-window")
    p.add_argument("--t-window", type=float, default=None,
                   help="Full extraction window duration in seconds around --t-center")
    p.add_argument("--rfi-mad-thresh", type=float, default=None,
                   help="Frequency-axis MAD variance RFI flagging threshold (disabled by default)")
    p.add_argument("--dedisperse", action="store_true",
                   help="Incoherently dedisperse extracted dynamic spectra to each target's DM")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing .ds files")
    p.add_argument("--dry-run", action="store_true", help="Print planned extractions without reading visibilities")
    p.add_argument("--update-summary-plots", dest="update_summary_plots", action="store_true", default=True,
                   help="Update candidate summary plots with dynamic spectrum (default: True)")
    p.add_argument("--no-update-summary-plots", dest="update_summary_plots", action="store_false",
                   help="Disable updating candidate summary plots")

    # Dask parallelisation (multi-beam observation catalogue mode)
    p.add_argument("--parallel-mode", choices=["serial", "dask-local", "dask-slurm"], default="serial",
                   help="Execution mode for multi-beam observation extraction (default: serial)")
    p.add_argument("--dask-scheduler-address", default=None, help="Existing Dask scheduler address")
    p.add_argument("--dask-min-workers", type=int, default=1, help="Minimum Dask workers (default: 1)")
    p.add_argument("--dask-max-workers", type=int, default=48, help="Maximum Dask workers (default: 48)")
    p.add_argument("--dask-local-workers", type=int, default=4, help="Workers for dask-local mode (default: 4)")
    p.add_argument("--dask-local-mem", default="6GB", help="Memory limit per local worker (default: 6GB)")
    p.add_argument("--dask-slurm-partition", default=None, help="Slurm partition for Dask workers")
    p.add_argument("--dask-slurm-account", default=None, help="Slurm account for Dask workers")
    p.add_argument("--dask-slurm-cores", type=int, default=2, help="CPUs per Slurm Dask worker (default: 2)")
    p.add_argument("--dask-slurm-mem", default="6GB", help="Memory per Slurm Dask worker (default: 6GB)")
    p.add_argument("--dask-slurm-walltime", default="00:30:00", help="Walltime per Slurm Dask worker (default: 00:30:00)")
    p.add_argument("--dask-slurm-interface", default=None, help="Network interface for Slurm Dask workers")
    p.add_argument("--dask-slurm-log-dir", default=None, help="Log directory for Slurm Dask workers")
    p.add_argument("--dask-job-name", default=None, help="Custom Slurm job name for Dask workers")
    p.add_argument("--dask-target-duration", default="1500s", help="Adaptive scaling target duration (default: 1500s)")
    p.add_argument("-v", "--verbose", action="store_true", help="Enable verbose debug logging")
    return p.parse_args(argv)


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    prog: str = "fastducc-dynspec",
) -> int:
    """CLI entry point for standalone and batch dynamic spectrum extraction."""
    args = build_cli(argv, prog=prog)

    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.DEBUG if args.verbose else logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

    eff_min_uv = 0.0 if args.no_uv_clip else float(args.min_uv_distance_m)
    time_range = tuple(args.time_range) if args.time_range is not None else None

    # Mode 1: Single Measurement Set + Catalogue
    if args.ms and args.catalogue:
        ms_path = Path(args.ms)
        out_dir = Path(args.out) if args.out else ms_path.parent
        res = extract_catalogue_from_ms(
            ms_path=ms_path,
            catalogue=args.catalogue,
            out_dir=out_dir,
            ra_col=args.ra_col,
            dec_col=args.dec_col,
            id_col=args.id_col,
            beam_col=args.beam_col,
            dm_col=args.dm_col,
            snr_col=args.snr_col,
            min_snr=args.min_snr,
            min_dm=args.min_dm,
            max_cands=args.max_cands,
            source_id=args.source_id,
            beam=args.beam,
            max_batch_cands=args.max_batch_cands_per_beam,
            pol=args.pol,
            datacolumn=args.datacolumn,
            chunk_rows=args.chunk_rows,
            min_uv_distance_m=eff_min_uv,
            n_threads=args.n_threads,
            time_range=time_range,
            t_center=args.t_center,
            t_window_s=args.t_window,
            rfi_mad_thresh=args.rfi_mad_thresh,
            dedisperse=args.dedisperse,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
            verbose=True,
        )
        logger.info("Processed %d target(s) from %s -> %s", len(res), ms_path.name, out_dir)
        return 0

    # Mode 2: Multi-beam Observation / Catalogue Batch Orchestration (no single --ms)
    if (args.catalogue or args.sbid) and not args.ms:
        summary = batch_extract_catalogue(
            catalogue_path=args.catalogue,
            sbid=args.sbid,
            data_root=args.data_root,
            kind=args.kind,
            sbid_subdir=args.sbid_subdir,
            ms_dir=args.ms_dir,
            combined_dir=args.combined_dir,
            ms_glob_template=args.ms_glob_template,
            out_dir=args.out,
            ra_col=args.ra_col,
            dec_col=args.dec_col,
            id_col=args.id_col,
            beam_col=args.beam_col,
            dm_col=args.dm_col,
            snr_col=args.snr_col,
            min_snr=args.min_snr,
            min_dm=args.min_dm,
            max_cands=args.max_cands,
            source_id=args.source_id,
            beam=args.beam,
            max_batch_cands_per_beam=args.max_batch_cands_per_beam,
            chunk_rows=args.chunk_rows,
            pol=args.pol,
            datacolumn=args.datacolumn,
            min_uv_distance_m=eff_min_uv,
            time_range=time_range,
            t_center=args.t_center,
            t_window_s=args.t_window,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
            update_summary_plots=args.update_summary_plots,
            verbose=args.verbose,
            parallel_mode=args.parallel_mode,
            dask_scheduler_address=args.dask_scheduler_address,
            dask_min_workers=args.dask_min_workers,
            dask_max_workers=args.dask_max_workers,
            dask_local_workers=args.dask_local_workers,
            dask_local_mem=args.dask_local_mem,
            dask_slurm_partition=args.dask_slurm_partition,
            dask_slurm_account=args.dask_slurm_account,
            dask_slurm_cores=args.dask_slurm_cores,
            dask_slurm_mem=args.dask_slurm_mem,
            dask_slurm_walltime=args.dask_slurm_walltime,
            dask_slurm_interface=args.dask_slurm_interface,
            dask_slurm_log_dir=args.dask_slurm_log_dir,
            dask_job_name=args.dask_job_name,
            dask_target_duration=args.dask_target_duration,
        )
        return 0 if summary.get("failed", 0) == 0 else 1

    # Mode 3: Single Measurement Set + Single Source
    if not args.ms:
        logger.error(
            "Provide --ms with --ra/--dec (or --coord) for a single source, "
            "--ms with --catalogue for a single-MS catalogue, or --catalogue / --sbid for multi-beam batch mode."
        )
        return 1

    if args.coord is not None:
        if args.ra is not None or args.dec is not None:
            logger.error("Specify either --coord or --ra/--dec, not both.")
            return 1
        ra_arg: Any = args.coord
        dec_arg: Any = None
    elif args.ra is not None and args.dec is not None:
        ra_arg = args.ra
        dec_arg = args.dec
    else:
        logger.error("No target coordinates provided. Specify --ra and --dec, --coord, or --catalogue.")
        return 1

    ms_path = Path(args.ms)
    sc = parse_skycoord(ra_arg, dec_arg)
    cid = _safe_cand_name(args.cand_id) if args.cand_id else _coord_to_srcname(sc)
    if args.out:
        out_p = Path(args.out)
        if out_p.is_dir() or str(args.out).endswith(os.sep) or str(args.out).endswith("/"):
            out_file = out_p / f"{cid}.ds"
        else:
            out_file = out_p
    else:
        out_file = ms_path.parent / f"{cid}.ds"

    if args.dry_run:
        logger.info(
            "[DRY_RUN] Would extract %s (ra=%.6f, dec=%.6f, dm=%.2f) from %s -> %s",
            cid,
            float(sc.ra.deg),
            float(sc.dec.deg),
            float(args.dm),
            ms_path,
            out_file,
        )
        return 0

    if (not args.overwrite) and out_file.is_file() and out_file.stat().st_size > 0:
        logger.info("[EXISTS] %s already exists (use --overwrite to regenerate).", out_file)
        return 0

    spec = extract_dynamic_spectrum(
        ms_path=ms_path,
        ra=sc,
        cand_id=cid,
        dm=args.dm,
        pol=args.pol,
        datacolumn=args.datacolumn,
        chunk_rows=args.chunk_rows,
        min_uv_distance_m=eff_min_uv,
        n_threads=args.n_threads,
        time_range=time_range,
        t_center=args.t_center,
        t_window_s=args.t_window,
        rfi_mad_thresh=args.rfi_mad_thresh,
        dedisperse=args.dedisperse,
        out_path=out_file,
        verbose=True,
    )

    if args.update_summary_plots and spec.get("path"):
        from fastducc.candidate_tools.plotting import update_candidate_summary_with_dynspec

        saved_path = Path(spec["path"])
        for cand_dir in (saved_path.parent, saved_path.parent / "plots", saved_path.parent.parent / "plots"):
            if not cand_dir.is_dir():
                continue
            for plot_file in cand_dir.glob(f"*{cid}*_summary.pdf"):
                try:
                    update_candidate_summary_with_dynspec(plot_file, saved_path)
                    logger.info("Updated candidate summary plot: %s", plot_file)
                except Exception as exc:
                    logger.warning("Failed to update plot %s: %s", plot_file, exc)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
