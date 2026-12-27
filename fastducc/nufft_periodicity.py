# fastducc/nufft_periodicity.py
"""
3-D DUCC NUFFT periodicity search (u,v,t) -> (l,m,f).

- Block-wise adjoint NUFFT using ducc0.nufft (nonuniform -> uniform).
- Optional Dask Futures for parallel per-block work.
- Each worker writes complex partials X(l,m,f>=fmin) to disk with t0 (block ref. time).
- Driver phase-stitches via exp(-i 2pi f t0) and accumulates into a complex memmap.
- Writes a FITS cube of power |sum X|^2 with spatial TAN WCS (from ducc_wcs)
  and a spectral axis CTYPE3='FREQ' (Hz).
- Detection options: spatial S/N detection on the spin-frequency cube with harmonic summing.
- WCS annotation of candidates (RA/Dec + srcname) using ducc_wcs + ms_utils.get_phase_center.
- Outputs periodicity candidates catalogues (CSV + VOT).
- Outputs quicklook products: max-over-f power map, best-freq map, and optional PNG.
"""

from __future__ import annotations

import logging
import os
import math
import time
import uuid
from typing import Optional, Tuple, List, Dict
import numpy as np

try:
    from casacore.tables import table
except ImportError:
    table = None
from astropy.io import fits
from astropy.wcs import WCS
import matplotlib.pyplot as plt

try:
    from ducc0 import nufft as ducc_nufft
except ImportError:
    ducc_nufft = None

from fastducc import ms_utils
from fastducc import wcs as ducc_wcs
from fastducc import detection
from fastducc import candidates as cand_mod
from fastducc import constants
from fastducc.temporal_taper import (
    compute_scan_taper_weights,
    detect_scan_segments_cpu,
    normalise_taper_window,
)
from fastducc.wgridded_nufft import wstacked_3d_nufft_block

C = constants.c
K_DM = constants.K_DM

logger = logging.getLogger(__name__)


def next_pow2(n: int) -> int:
    return 1 << int(math.ceil(math.log2(max(1, n))))



def wrap_pi(x: np.ndarray) -> np.ndarray:
    """Map radians to [-pi,pi)."""
    return (x + math.pi) % (2.0 * math.pi) - math.pi


def _process_block_and_save(
    ms_path: str,
    row_ids_block: np.ndarray,
    spw: int,
    pol: int,
    data_col: str,
    chan_sel: Optional[Tuple[int, Optional[int]]],
    freqs_hz: np.ndarray,
    npix: int,
    dl: float,            # rad/pix (spatial)
    Nf: int,
    dt: float,
    df: float,
    fgrid: np.ndarray,    # full f-grid
    kmin: int,            # index on positive side where f>=fmin
    eps: float,
    nthreads: int,
    dm_pc_cm3: float,
    out_dir: Optional[str],
    block_id: int,
    do_wstacking: bool = True,
    supp_w: int = 4,
    w_oversampling: float = 1.5,
    min_uv_distance_m: float = 0.0,
    taper_window: str = "none",
    taper_alpha: float = 0.2,
    taper_beta: float = 6.0,
    taper_gap_thresh_s: float = 5.0,
    taper_min_samples: int = 16,
    scan_segments: Optional[np.ndarray] = None,
    taper_inv_rms: Optional[float] = None,
    corr_mode: Optional[str] = None,
    basis: str = "auto",
    single_pol: str = "XX",
) -> Dict:
    """
    Per-block worker:
      - Load rows for this block.
      - If do_wstacking=True: run Numba-accelerated wstacked_3d_nufft_block for all channels.
      - Otherwise: run coplanar 3-D NUFFT channel-by-channel.
      - Output complex partials X(l, m, f>=fmin).
    """
    with table(ms_path, readonly=True, ack=False) as T:
        colnames = set(T.colnames())
        time_col = 'TIME_CENTROID' if 'TIME_CENTROID' in colnames else 'TIME'

        min_row = int(np.min(row_ids_block))
        max_row = int(np.max(row_ids_block))
        num_rows = max_row - min_row + 1
        rel_rows = row_ids_block - min_row

        uvw_m = T.getcol('UVW', startrow=min_row, nrow=num_rows)[rel_rows]
        times = T.getcol(time_col, startrow=min_row, nrow=num_rows)[rel_rows]
        data = T.getcol(data_col, startrow=min_row, nrow=num_rows)[rel_rows]
        flags = T.getcol('FLAG', startrow=min_row, nrow=num_rows)[rel_rows]
        flag_row = T.getcol('FLAG_ROW', startrow=min_row, nrow=num_rows)[rel_rows] if 'FLAG_ROW' in colnames else None
        if corr_mode is not None:
            if 'WEIGHT_SPECTRUM' in colnames:
                wgt_raw = T.getcol('WEIGHT_SPECTRUM', startrow=min_row, nrow=num_rows)[rel_rows]
            elif 'WEIGHT' in colnames:
                w_row = T.getcol('WEIGHT', startrow=min_row, nrow=num_rows)[rel_rows]
                wgt_raw = np.broadcast_to(w_row[:, None, :], data.shape).copy()
            else:
                wgt_raw = np.ones(data.shape, dtype=np.float32)

    if corr_mode is not None:
        from fastducc import imaging as _imaging
        labels, lbl2idx = ms_utils.get_corr_label_indices(ms_path)
        if chan_sel is not None:
            s, e = chan_sel
            data = data[:, s:e, :]
            flags = flags[:, s:e, :]
            wgt_raw = wgt_raw[:, s:e, :]
        good = ~flags
        if flag_row is not None:
            good &= (~flag_row[:, None, None])
        wgt_clean = np.where(good, wgt_raw, 0.0)
        vis_2d, wgt_2d = _imaging._collapse_correlations(
            data, wgt_clean, str(corr_mode), str(basis), str(single_pol),
            True, int(pol) if int(pol) >= 0 else None, labels, lbl2idx,
        )
        vis = vis_2d.astype(np.complex64, copy=False)
        flg = wgt_2d <= 0.0
    else:
        if chan_sel is None:
            vis = data[:, :, pol].astype(np.complex64)
            flg = flags[:, :, pol].copy()
        else:
            s, e = chan_sel
            vis = data[:, s:e, pol].astype(np.complex64)
            flg = flags[:, s:e, pol].copy()
        if flag_row is not None:
            flg = flg | flag_row[:, None]

    if min_uv_distance_m > 0.0:
        uv_dist_m = np.hypot(uvw_m[:, 0], uvw_m[:, 1])
        short_mask = (uv_dist_m < min_uv_distance_m)
        flg = flg | short_mask[:, None]

    nrow_blk, nchan = vis.shape
    if nrow_blk == 0:
        raise RuntimeError("Empty block.")

    t0 = float(times[0])
    t_rel = (times - t0).astype(np.float64)

    eff_taper_win = normalise_taper_window(taper_window)
    if eff_taper_win != "none":
        w_row, _ = compute_scan_taper_weights(
            times,
            window=eff_taper_win,
            alpha=float(taper_alpha),
            beta=float(taper_beta),
            gap_thresh_s=float(taper_gap_thresh_s),
            dt=dt,
            min_samples=int(taper_min_samples),
            normalise=(taper_inv_rms is None),
            scan_segments=scan_segments,
        )
        if taper_inv_rms is not None:
            w_row = w_row * np.float32(taper_inv_rms)
        vis = vis * w_row[:, None]

    pos = (fgrid >= 0.0)
    fkeep = fgrid[pos][kmin:]
    nkeep = fkeep.size

    eps_use = max(float(eps), 1e-5)
    nu_mhz = freqs_hz * 1e-6
    tau_dm = (K_DM * dm_pc_cm3 / (nu_mhz ** 2))  # seconds (K_DM = 4.148808e3 s * MHz^2 / (pc cm^-3))

    if do_wstacking:
        X_blk_keep = wstacked_3d_nufft_block(
            uvw_m=uvw_m,
            times=t_rel,
            vis=vis,
            flags=flg,
            freqs_hz=freqs_hz,
            tau_dm=tau_dm,
            npix=npix,
            pixsize_rad=dl,
            Nf=Nf,
            dt=dt,
            df=df,
            kmin=kmin,
            nkeep=nkeep,
            supp_w=supp_w,
            ofactor=w_oversampling,
            epsilon=eps_use,
            nthreads=nthreads,
        )
    else:
        X_blk_keep = np.zeros((npix, npix, nkeep), dtype=np.complex64)
        out_buf = np.zeros((npix, npix, Nf), dtype=np.complex64)

        for ic in range(nchan):
            good = ~flg[:, ic]
            if not np.any(good):
                continue

            u_m = uvw_m[good, 0]
            v_m = uvw_m[good, 1]
            nu = float(freqs_hz[ic])
            lam = C / nu
            u = u_m / lam
            v = v_m / lam

            t_rel_dm = t_rel[good] - float(tau_dm[ic])

            omega_u = 2.0 * math.pi * u * dl
            omega_v = 2.0 * math.pi * v * dl
            omega_f = -2.0 * math.pi * t_rel_dm * df
            coord = np.stack([wrap_pi(omega_u), wrap_pi(omega_v), wrap_pi(omega_f)], axis=1).astype(np.float64)

            y = vis[good, ic]

            out_buf.fill(0.0)
            ducc_nufft.nu2u(
                points=y,
                coord=coord,
                forward=False,
                epsilon=eps_use,
                nthreads=1,
                out=out_buf,
                fft_order=True
            )

            X_blk_keep += out_buf[:, :, kmin : kmin + nkeep]
        del out_buf

    part_path = None
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        part_name = f"periodicity_block_{block_id:06d}_{uuid.uuid4().hex}.npy"
        part_path = os.path.join(out_dir, part_name)
        np.save(part_path, X_blk_keep)
        del X_blk_keep
        if 'out_buf' in locals():
            del out_buf
        import gc
        gc.collect()
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass
        return {
            "path": part_path,
            "block_id": int(block_id),
            "t0": float(t0),
            "npix": int(npix),
            "nkeep": int(nkeep),
        }

    return {
        "X": X_blk_keep,
        "path": None,
        "block_id": int(block_id),
        "t0": float(t0),
        "npix": int(npix),
        "nkeep": int(nkeep),
    }

def _process_block_helper(kw: dict) -> dict:
    import faulthandler
    faulthandler.enable()
    try:
        return _process_block_and_save(**kw)
    except Exception as e:
        import traceback
        logger.error(f"[Worker Error Block {kw.get('block_id')}] Exception: {e}")
        traceback.print_exc()
        raise e

def _accumulate_stitched_block(
    mm: np.ndarray,
    X_blk: np.ndarray,
    fkeep: np.ndarray,
    t0: float,
    t_ref: float,
    chunk_size: int = 256,
) -> None:
    """Accumulate block partial X(l, m, f) into mm with phase exp(-2pi i f (t0 - t_ref))."""
    phase = np.exp(-1j * 2.0 * np.pi * fkeep * (float(t0) - float(t_ref))).astype(np.complex64)
    for ks in range(0, X_blk.shape[2], chunk_size):
        ke = min(ks + chunk_size, X_blk.shape[2])
        mm[:, :, ks:ke] += X_blk[:, :, ks:ke] * phase[None, None, ks:ke]


def run_periodicity(args=None) -> str:
    """
    Driver for periodicity search.
    Returns path to the power cube FITS written (primary product).
    """
    if args is None:
        from fastducc.fastducc_run import build_cli_periodicity
        args = build_cli_periodicity()

    # --- prepare MS row ordering ---
    with table(args.msname, readonly=True, lockoptions='usernoread', ack=False) as T:
        colnames = set(T.colnames())
        time_col = 'TIME_CENTROID' if 'TIME_CENTROID' in colnames else 'TIME'
        all_times = T.getcol(time_col)
        row_ids_sorted = np.argsort(all_times)

    # --- global time/frequency grid for the spin axis ---
    ut = np.unique(all_times[row_ids_sorted])
    if ut.size < 2:
        raise RuntimeError("Not enough time samples for periodicity axis.")
    t_ref = float(ut[0])
    dt = float(np.median(np.diff(ut)))
    Nf = args.nfft_t if args.nfft_t is not None else next_pow2(ut.size)
    df = 1.0 / (Nf * dt)
    fgrid = np.fft.fftfreq(Nf, d=dt)
    pos = (fgrid >= 0.0)
    kmin = int(np.searchsorted(fgrid[pos], float(args.fmin), side='left'))
    fkeep = fgrid[pos][kmin:]     # Hz, f >= fmin
    nkeep = fkeep.size

    # --- spatial grid ---
    npix = int(args.npix)
    dl = ducc_wcs.arcsec_to_rad(float(args.pixscale_arcsec))

    # phase center & output paths consistent with your module
    ra0_rad, dec0_rad, used_field = ms_utils.get_phase_center(args.msname, field_name=None)
    ms_base, candidates_dir, chunk_prefix_root, all_prefix_root = ms_utils.derive_paths(args.msname)

    # block row ranges
    nrows = row_ids_sorted.size
    bounds = []
    start = 0
    while start < nrows:
        end = min(nrows - 1, start + args.block_rows - 1)
        bounds.append((start, end))
        start = end + 1

    if getattr(args, 'max_blocks', None) is not None and args.max_blocks > 0:
        bounds = bounds[:int(args.max_blocks)]

    # channel selection & SPW frequency loading
    chan_sel = None
    if args.chan_start is not None or args.chan_end is not None:
        chan_sel = (0 if args.chan_start is None else int(args.chan_start),
                    None if args.chan_end is None else int(args.chan_end))

    spw_table_path = os.path.join(args.msname, "SPECTRAL_WINDOW")
    if args.msname.endswith(".uvsub.ms"):
        with table(spw_table_path, readonly=True, ack=False) as t_check:
            is_empty = (t_check.nrows() == 0)
        if is_empty:
            alt_ms = args.msname[:-9] + ".ms"
            if os.path.exists(alt_ms):
                spw_table_path = os.path.join(alt_ms, "SPECTRAL_WINDOW")

    with table(spw_table_path, readonly=True, ack=False) as Tspw:
        freqs_full = Tspw.getcol('CHAN_FREQ')[int(args.spw)]

    if chan_sel is None:
        freqs_hz = freqs_full
    else:
        s, e = chan_sel
        freqs_hz = freqs_full[s:e]

    num_blocks = len(bounds)

    do_wstacking = getattr(args, "do_wstacking", True)
    supp_w = getattr(args, "supp_w", 4)
    w_oversampling = getattr(args, "w_oversampling", 1.5)
    min_uv_distance_m = float(getattr(args, "min_uv_distance_m", 0.0) or 0.0)
    taper_window = normalise_taper_window(getattr(args, "taper_window", "none"))
    taper_alpha = float(getattr(args, "taper_alpha", 0.2))
    taper_beta = float(getattr(args, "taper_beta", 6.0))
    taper_gap_thresh_s = float(getattr(args, "taper_gap_thresh", 5.0))
    taper_min_samples = int(getattr(args, "taper_min_samples", 16))
    scan_segments = None
    taper_inv_rms = None
    if taper_window != "none":
        scan_segments = detect_scan_segments_cpu(
            ut,
            gap_thresh_s=taper_gap_thresh_s,
            dt=dt,
            min_samples=taper_min_samples,
        )
        _, taper_stats = compute_scan_taper_weights(
            ut,
            window=taper_window,
            alpha=taper_alpha,
            beta=taper_beta,
            gap_thresh_s=taper_gap_thresh_s,
            dt=dt,
            min_samples=taper_min_samples,
            normalise=False,
            scan_segments=scan_segments,
        )
        rms_w = float(taper_stats["rms_weight"])
        taper_inv_rms = (1.0 / rms_w) if rms_w > 0.0 else 1.0
        logger.info(
            "Temporal Taper    : %s (alpha=%.2f, beta=%.2f, scans=%d, ENBW=%.3f, rms_w=%.4f)",
            taper_window,
            taper_alpha,
            taper_beta,
            taper_stats["n_segments"],
            taper_stats["enbw"],
            rms_w,
        )

    logger.info("Starting NUFFT Periodicity Search")
    logger.info(f"Target MS         : {args.msname}")
    logger.info(f"Total Rows        : {nrows}")
    logger.info(f"Unique Timestamps : {ut.size} (dt = {dt:.4f} s, total T = {ut[-1]-ut[0]:.2f} s)")
    logger.info(f"Frequency Grid   : Nf = {Nf}, df = {df:.6f} Hz")
    logger.info(f"Keeping Spin Freqs: {nkeep} bins in range [{fkeep[0]:.4f}, {fkeep[-1]:.4f}] Hz (fmin={args.fmin} Hz)")
    logger.info(f"Spatial Grid      : {npix}x{npix} @ {args.pixscale_arcsec}\" ({dl*206265:.1f}\"/pix)")
    logger.info(f"DM Search Value   : {args.dm} pc cm^-3")
    logger.info(f"W-Stacking Mode   : {do_wstacking} (supp_w={supp_w}, oversampling={w_oversampling})")
    logger.info(f"Partitioning      : {num_blocks} block(s) of ~{args.block_rows} rows (nthreads={args.nthreads})")

    t_start = time.time()

    sum_mmap_path = os.path.join(candidates_dir, args.sum_memmap)
    mm = np.memmap(sum_mmap_path, mode='w+', dtype=np.complex64, shape=(npix, npix, nkeep))
    mm[:] = 0.0

    # --- execute per-block NUFFT ---
    import shutil
    jobfs = os.environ.get('JOBFS')
    
    # Check if JOBFS is available AND has at least 10 GB free space.
    # Slurm interactive jobs without --tmp often default JOBFS to a tiny 250MB partition!
    has_enough_jobfs = False
    if jobfs and os.path.exists(jobfs):
        try:
            free_bytes = shutil.disk_usage(jobfs).free
            if free_bytes >= 10 * (1024**3):
                has_enough_jobfs = True
            else:
                logger.warning(f"[Periodicity] Notice: $JOBFS ({jobfs}) has only {free_bytes / (1024**2):.1f} MB free. Falling back to project storage on /fred.")
        except Exception:
            pass

    is_distributed = args.parallel_mode in ["dask-local", "dask-slurm"] and args.scheduler_address is not None
    
    if has_enough_jobfs and not is_distributed:
        out_partials_dir = os.path.join(jobfs, f"fastducc_partials_{uuid.uuid4().hex}")
    else:
        out_partials_dir = os.path.join(os.path.dirname(sum_mmap_path), f"partials_{uuid.uuid4().hex}")
    os.makedirs(out_partials_dir, exist_ok=True)

    if args.parallel_mode == "serial":
        workers = max(1, int(args.nthreads))
        try:
            import psutil
            total_ram_gb = psutil.virtual_memory().total / (1024**3)
            # Each worker needs ~8 GB with w-stacking (4.6GB X_blk + workspace) or ~20 GB without.
            # The main accumulation process needs ~8 GB.
            main_ram_gb = 8.0
            worker_ram_gb = 8.0 if do_wstacking else 20.0
            avail_ram = max(0.0, total_ram_gb - main_ram_gb)
            max_safe_workers = max(1, int(avail_ram / worker_ram_gb))
            if workers > max_safe_workers:
                logger.info(f"[Periodicity] Auto-scaling worker processes from {workers} to {max_safe_workers} to fit {total_ram_gb:.1f} GB RAM safely ({worker_ram_gb} GB/worker)...")
                workers = max_safe_workers
        except Exception:
            pass
        # Never spin up more workers than there are blocks — idle workers waste base memory
        workers = min(workers, num_blocks)

        if workers > 1:
            from concurrent.futures import ProcessPoolExecutor, as_completed
            tasks = []
            for i, (lo, hi) in enumerate(bounds):
                kw = dict(
                    ms_path=args.msname,
                    row_ids_block=row_ids_sorted[lo:hi + 1],
                    spw=int(args.spw),
                    pol=int(args.pol),
                    data_col=args.data_col,
                    chan_sel=chan_sel,
                    freqs_hz=freqs_hz,
                    npix=npix, dl=dl, Nf=Nf, dt=dt, df=df,
                    fgrid=fgrid, kmin=kmin,
                    eps=float(args.eps),
                    nthreads=1,
                    dm_pc_cm3=float(args.dm),
                    out_dir=out_partials_dir,
                    block_id=i,
                    do_wstacking=do_wstacking,
                    supp_w=supp_w,
                    w_oversampling=w_oversampling,
                    min_uv_distance_m=min_uv_distance_m,
                    taper_window=taper_window,
                    taper_alpha=taper_alpha,
                    taper_beta=taper_beta,
                    taper_gap_thresh_s=taper_gap_thresh_s,
                    taper_min_samples=taper_min_samples,
                    scan_segments=scan_segments,
                    taper_inv_rms=taper_inv_rms,
                    corr_mode=getattr(args, "corr_mode", None),
                    basis=getattr(args, "basis", "auto"),
                    single_pol=getattr(args, "single_pol", "XX"),
                )
                tasks.append(kw)

            import multiprocessing as mp
            ctx = mp.get_context('forkserver')
            logger.info(f"[Periodicity] Launching {workers} parallel worker processes (mp_context=forkserver) for {num_blocks} blocks...")
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as executor:
                futures = {executor.submit(_process_block_helper, kw): kw["block_id"] for kw in tasks}
                completed = 0
                for fut in as_completed(futures):
                    meta = fut.result()
                    path = meta["path"]
                    t0 = meta["t0"]
                    blk_id = meta["block_id"]
                    
                    # Load full array into RAM. Main thread only holds one 4.6GB block at a
                    # time; chunked accumulation keeps temporary arrays to ~300 MB each.
                    X_blk = np.load(path)
                    _accumulate_stitched_block(mm, X_blk, fkeep, t0, t_ref)
                    
                    # Cleanup
                    del X_blk, meta
                    if os.path.exists(path):
                        os.remove(path)
                    completed += 1
                    elapsed_tot = time.time() - t_start
                    eta_tot = (elapsed_tot / completed) * (num_blocks - completed)
                    logger.info(f"[Periodicity] Completed {completed:02d}/{num_blocks:02d} blocks (block_id={blk_id:02d}) | Elapsed: {elapsed_tot:6.1f}s | ETA: {eta_tot:6.1f}s")
        else:
            for i, (lo, hi) in enumerate(bounds):
                t_blk_0 = time.time()
                row_ids_block = row_ids_sorted[lo:hi + 1]
                meta = _process_block_and_save(
                    ms_path=args.msname,
                    row_ids_block=row_ids_block,
                    spw=int(args.spw),
                    pol=int(args.pol),
                    data_col=args.data_col,
                    chan_sel=chan_sel,
                    freqs_hz=freqs_hz,
                    npix=npix, dl=dl, Nf=Nf, dt=dt, df=df,
                    fgrid=fgrid, kmin=kmin,
                    eps=float(args.eps),
                    nthreads=1,
                    dm_pc_cm3=float(args.dm),
                    out_dir=None,
                    block_id=i,
                    do_wstacking=do_wstacking,
                    supp_w=supp_w,
                    w_oversampling=w_oversampling,
                    min_uv_distance_m=min_uv_distance_m,
                    taper_window=taper_window,
                    taper_alpha=taper_alpha,
                    taper_beta=taper_beta,
                    taper_gap_thresh_s=taper_gap_thresh_s,
                    taper_min_samples=taper_min_samples,
                    scan_segments=scan_segments,
                    taper_inv_rms=taper_inv_rms,
                    corr_mode=getattr(args, "corr_mode", None),
                    basis=getattr(args, "basis", "auto"),
                    single_pol=getattr(args, "single_pol", "XX"),
                )
                X_blk = meta["X"]
                t0 = meta["t0"]
                _accumulate_stitched_block(mm, X_blk, fkeep, t0, t_ref)
                del X_blk, meta

                dt_blk = time.time() - t_blk_0
                elapsed_tot = time.time() - t_start
                eta_tot = (elapsed_tot / (i + 1)) * (num_blocks - (i + 1))
                logger.info(f"[Periodicity] Block {i+1:02d}/{num_blocks:02d} done (rows {lo:7d}..{hi:7d}) in {dt_blk:5.2f}s | Elapsed: {elapsed_tot:6.1f}s | ETA: {eta_tot:6.1f}s")

    elif args.parallel_mode in ["dask-local", "dask-slurm"]:
        from dask.distributed import Client, LocalCluster, as_completed

        cluster = None
        if args.scheduler_address is not None:
            logger.info(f"[Periodicity] Connecting to existing Dask scheduler at {args.scheduler_address}...")
            client = Client(args.scheduler_address)
        elif args.parallel_mode == "dask-slurm":
            from fastducc.dask_utils import setup_slurm_cluster, derive_dask_job_name, resolve_dask_log_directory

            job_name = derive_dask_job_name(
                stage="nufft",
                ms_path=getattr(args, "ms", None),
                explicit_name=getattr(args, "dask_job_name", None),
            )
            log_dir = resolve_dask_log_directory(
                log_dir=getattr(args, "slurm_log_dir", None),
                output_dir=getattr(args, "out_dir", None),
                subdir="dask_workers",
            )
            max_w = args.dask_workers if args.dask_workers and args.dask_workers > 0 else max(1, num_blocks)
            cluster = setup_slurm_cluster(
                queue=args.slurm_partition,
                account=args.slurm_account,
                cores_per_worker=args.slurm_cores_per_worker,
                mem=args.slurm_mem,
                walltime=args.slurm_walltime,
                job_name=job_name,
                log_directory=log_dir,
                job_extra_directives=args.slurm_job_extra,
                interface=args.slurm_interface,
                python_path=sys.executable,
                min_workers=1,
                max_workers=max_w,
                adaptive=(args.dask_workers is None or args.dask_workers <= 0),
            )
            client = Client(cluster)
        else:
            n_workers = args.dask_workers if args.dask_workers > 0 else None
            if n_workers is None:
                try:
                    import psutil
                    total_ram_gb = psutil.virtual_memory().total / (1024**3)
                    n_workers = max(1, int((total_ram_gb - 8.0) / 20.0))
                    if args.nthreads > 0:
                        n_workers = min(int(args.nthreads), n_workers)
                except Exception:
                    n_workers = 2
            n_workers = min(n_workers, num_blocks)
            logger.info(f"[Periodicity] Launching Dask LocalCluster with {n_workers} worker processes...")
            cluster = LocalCluster(
                n_workers=n_workers,
                threads_per_worker=args.threads_per_worker,
                processes=(args.dask_scheduler == 'processes'),
                memory_limit='30GB'
            )
            client = Client(cluster)

        with client:
            futures = []
            for i, (lo, hi) in enumerate(bounds):
                row_ids_block = row_ids_sorted[lo:hi + 1]
                fut = client.submit(
                    _process_block_and_save,
                    args.msname, row_ids_block, int(args.spw), int(args.pol),
                    args.data_col, chan_sel, freqs_hz,
                    npix, dl, Nf, dt, df, fgrid, kmin,
                    float(args.eps), 1,
                    float(args.dm),
                    out_partials_dir,
                    i,
                    do_wstacking,
                    supp_w,
                    w_oversampling,
                    min_uv_distance_m,
                    taper_window,
                    taper_alpha,
                    taper_beta,
                    taper_gap_thresh_s,
                    taper_min_samples,
                    scan_segments,
                    taper_inv_rms,
                    corr_mode=getattr(args, "corr_mode", None),
                    basis=getattr(args, "basis", "auto"),
                    single_pol=getattr(args, "single_pol", "XX"),
                )
                futures.append(fut)

            completed = 0
            for fut in as_completed(futures):
                meta = fut.result()
                path = meta["path"]
                t0 = meta["t0"]
                blk_id = meta["block_id"]
                
                # Load full array into RAM. Main thread only holds one 4.6GB block at a
                # time; chunked accumulation keeps temporary arrays to ~300 MB each.
                X_blk = np.load(path)
                _accumulate_stitched_block(mm, X_blk, fkeep, t0, t_ref)
                
                # Cleanup
                del X_blk, meta
                if os.path.exists(path):
                    os.remove(path)
                completed += 1
                elapsed_tot = time.time() - t_start
                eta_tot = (elapsed_tot / completed) * (num_blocks - completed)
                logger.info(f"[Periodicity] Completed {completed:02d}/{num_blocks:02d} blocks (block_id={blk_id:02d}) | Elapsed: {elapsed_tot:6.1f}s | ETA: {eta_tot:6.1f}s")

        if cluster is not None:
            cluster.close()
    else:
        raise ValueError(f"Unknown parallel-mode: {args.parallel_mode}")

    shutil.rmtree(out_partials_dir, ignore_errors=True)
    logger.info(f"NUFFT block computations & accumulation completed in {time.time() - t_start:.2f}s.")

    t_stitch_0 = time.time()
    logger.info("Computing 3D power cube |X(l,m,f)|^2 and spatial FFTShift...")
    # power cube (fftshift spatial axes so zero-frequency is centered at (npix/2, npix/2))
    P = np.fft.fftshift((np.abs(mm) ** 2), axes=(0, 1)).astype(np.float32)
    del mm
    logger.info(f"Phase stitching and power cube construction done in {time.time() - t_stitch_0:.2f}s.")

    # --- write 3D FITS cube (power) ---
    w2 = ducc_wcs._build_fullframe_wcs(
        npix_x=npix, npix_y=npix,
        ra0_rad=ra0_rad, dec0_rad=dec0_rad,
        pixscale_rad=dl,
        ra_sign=-1, dec_sign=1,
        radesys="ICRS", equinox=None
    )
    w3 = WCS(naxis=3)
    w3.wcs.ctype[0] = w2.wcs.ctype[0]
    w3.wcs.ctype[1] = w2.wcs.ctype[1]
    w3.wcs.cunit[0] = w2.wcs.cunit[0]
    w3.wcs.cunit[1] = w2.wcs.cunit[1]
    w3.wcs.crpix[0] = w2.wcs.crpix[0]
    w3.wcs.crpix[1] = w2.wcs.crpix[1]
    w3.wcs.crval[0] = w2.wcs.crval[0]
    w3.wcs.crval[1] = w2.wcs.crval[1]
    w3.wcs.cdelt[0] = w2.wcs.cdelt[0]
    w3.wcs.cdelt[1] = w2.wcs.cdelt[1]
    w3.wcs.ctype[2] = 'FREQ'
    w3.wcs.cunit[2] = 'Hz'
    w3.wcs.crpix[2] = 1.0
    w3.wcs.crval[2] = float(fkeep[0]) if nkeep > 0 else 0.0
    w3.wcs.cdelt[2] = float(fkeep[1] - fkeep[0]) if nkeep > 1 else float(df)

    data_for_fits = np.transpose(P, (2, 1, 0)).copy()  # (freq, y, x)
    hdr = w3.to_header()
    hdu = fits.PrimaryHDU(data=data_for_fits, header=hdr)
    hdu.header['BUNIT'] = 'arb'
    hdu.header['COMMENT'] = 'Periodicity cube: |X(l,m,f)|^2'
    hdu.header['FMIN_HZ'] = float(fkeep[0]) if nkeep > 0 else 0.0
    hdu.header['DM'] = float(args.dm)

    out_cube_fits = os.path.join(candidates_dir, args.out_cube_fits)
    hdu.writeto(out_cube_fits, overwrite=True)
    logger.info(f"Wrote 3D power FITS cube -> {out_cube_fits}")

    # --- optional quicklook products ---
    if args.write_products:
        logger.info("Generating quicklook max-power & best-frequency maps...")
        # max over f
        maxpow = np.max(P, axis=2) if P.shape[2] > 0 else np.zeros((npix, npix), dtype=np.float32)
        argmax = np.argmax(P, axis=2).astype(np.int32) if P.shape[2] > 0 else np.zeros((npix, npix), dtype=np.int32)
        bestfreq = (fkeep[argmax]).astype(np.float32) if P.shape[2] > 0 else np.zeros((npix, npix), dtype=np.float32)

        hdr2 = w2.to_header()
        fits.writeto(os.path.join(candidates_dir, f"{ms_base}_periodicity_maxpow.fits"),
                     maxpow.astype(np.float32), header=hdr2, overwrite=True)
        hdrf = w2.to_header()
        hdrf['BUNIT'] = 'Hz'
        fits.writeto(os.path.join(candidates_dir, f"{ms_base}_periodicity_bestfreq.fits"),
                     bestfreq.astype(np.float32), header=hdrf, overwrite=True)

        # optional PNG
        try:
            plt.figure(figsize=(6, 5), dpi=150)
            plt.imshow(maxpow, origin='lower', cmap='inferno')
            plt.colorbar(label='max power')
            plt.title(f"{ms_base} periodicity max power")
            plt.tight_layout()
            plt.savefig(os.path.join(candidates_dir, f"{ms_base}_periodicity_maxpow.png"))
            plt.close()
        except Exception:
            pass

    # --- detection + catalogues ---
    if args.detect:
        logger.info(f"Running spatial SNR detection (threshold={args.threshold_sigma} sigma, nharm={args.nharm})...")
        dets, _ = detection.detect_periodicity_spatial_snr(
            P, fkeep,
            threshold_sigma=float(args.threshold_sigma),
            nharm=int(args.nharm),
            spatial_estimator=str(args.spatial_estimator),
            clip_sigma=float(args.clip_sigma),
            keep_top_k=(int(args.keep_top_k) if args.keep_top_k is not None else None),
            valid_mask=None,
            nms_radius=int(getattr(args, "nms_radius", 10)),
            sidelobe_nms_radius=getattr(args, "sidelobe_nms_radius", None),
            sidelobe_freq_tol_bins=int(getattr(args, "sidelobe_freq_tol_bins", 2)),
        )

        # annotate with WCS (adds l,m, ra/dec, srcname)
        annotated = ducc_wcs.annotate_candidates_with_sky_coords(
            args.msname, dets,
            npix_x=npix, npix_y=npix,
            pixsize_x=dl, pixsize_y=dl,
            flip_u=True, flip_v=False,
            field_name=None
        )

        # add phase center field for provenance (matches other tables)
        for r in annotated:
            r["phase_center_field"] = used_field

        # write candidate table
        tab = cand_mod.candidates_to_astropy_table_periodicity(annotated)

        out_csv = args.out_csv or os.path.join(candidates_dir, f"{ms_base}_periodicity_all.csv")
        out_vot = args.out_vot or os.path.join(candidates_dir, f"{ms_base}_periodicity_all.vot")
        cand_mod.save_periodicity_candidates_table(tab, out_csv, out_vot)
        logger.info(f"Detection complete: Found {len(annotated)} candidate(s). Written to {out_csv}")

    total_time = time.time() - t_start
    logger.info(f"Finished fastducc periodicity search in {total_time:.2f}s.")
    return out_cube_fits
