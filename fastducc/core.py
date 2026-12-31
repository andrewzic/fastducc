from __future__ import annotations
import logging
import os
from typing import List

import numpy as np
from astropy.io import fits

from fastducc import wcs as ducc_wcs
from fastducc.fd_types import Config
from fastducc import filters, kernels, candidates, detection, imaging, catalogues, dynspec
from fastducc.candidate_store import (
    CandidateHDF5Writer,
    DynamicSpectrum,
    Lightcurve,
    _build_cutout_wcs,
    build_trial_h5_path,
    is_valid_candidates_h5,
    lightcurve_from_dynspec,
    merge_candidate_h5,
    normalise_beam,
)
from fastducc.candidate_tools.position_fit import (
    fit_position_2d_gaussian,
    has_populated_position_fit,
    resolve_extraction_position,
)
from astropy.coordinates import SkyCoord
import astropy.units as u
import glob

logger = logging.getLogger(__name__)


def welford_combine_aggregates(
    count_a: np.ndarray,
    mean_a: np.ndarray,
    M2_a: np.ndarray,
    count_b: np.ndarray,
    mean_b: np.ndarray,
    M2_b: np.ndarray,
    include_cross_term: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Combine two Welford aggregates (array-wise) into one.
    All inputs are (Ny, Nx) arrays: count=int64, mean=float64, M2=float64.

    Parameters
    ----------
    count_a, count_b : np.ndarray
        Per-pixel sample counts.
    mean_a, mean_b : np.ndarray
        Per-pixel sample means.
    M2_a, M2_b : np.ndarray
        Per-pixel sums of squared deviations from the sample mean.
    include_cross_term : bool, default=False
        Whether to add Chan's cross-term delta^2 * (count_a * count_b / total).
        For astronomical time-chunked dirty images, within-chunk local means drift
        with sky rotation and parallactic angle; adding this cross-term injects
        between-chunk sidelobe shifts into the observation variance map.
        Setting to False computes the pooled within-chunk variance.
    """
    total = count_a + count_b
    # Where no samples, keep zeros
    mask = (count_a > 0) & (count_b > 0)

    # Prepare outputs
    mean_out = mean_a.copy()
    M2_out = M2_a.copy()
    count_out = total

    if np.any(mask):
        # delta = mean_b - mean_a
        delta = np.zeros_like(mean_a)
        delta[mask] = mean_b[mask] - mean_a[mask]
        # Weighted mean: mean_a + delta * (count_b / total)
        mean_out[mask] = mean_a[mask] + delta[mask] * (count_b[mask] / total[mask])
        if include_cross_term:
            # Full sample variance (including between-chunk mean drift)
            M2_out[mask] = (M2_a[mask] + M2_b[mask] +
                            (delta[mask] * delta[mask]) * (count_a[mask] * count_b[mask] / total[mask]))
        else:
            # Pooled within-chunk variance (rejects between-chunk mean drift and sidelobes)
            M2_out[mask] = M2_a[mask] + M2_b[mask]

    # Where only one side has samples, just take that side
    only_a = (count_a > 0) & (count_b == 0)
    mean_out[only_a] = mean_a[only_a]
    M2_out[only_a]   = M2_a[only_a]
    only_b = (count_b > 0) & (count_a == 0)
    mean_out[only_b] = mean_b[only_b]
    M2_out[only_b]   = M2_b[only_b]

    return count_out, mean_out, M2_out


def finalise_welford_parallel(
        cfg: Config,
        agg_list: List,
        dm: float | None = None,
        is_resumed: bool = False,
):
    """
    Reduce per-chunk Welford aggregates into a full-observation std-map,
    write FITS with WCS, optionally run final variance search, and
    write the consolidated variance catalogue.

    Parameters
    ----------
    cfg : Config
        Pipeline configuration (paths, WCS info, toggles, thresholds).
    agg_list : list
        Per-chunk results returned by chunk tasks. Each element can be:
        (times, cube, welford_by_dm_dict, sid) or legacy (times, cube, count, mean, M2, [sid]).
    dm : float, optional
        Trial DM to finalise. Defaults to cfg.current_dm or 0.0.

    Returns
    -------
    std_map_full : np.ndarray or None
        Final global standard deviation map, shape (Ny, Nx), float64.
    """
    dm_val = float(dm) if dm is not None else float(cfg.current_dm)
    is_search = cfg.is_dm_search or (dm_val != 0.0)
    dm_suffix = f"_dm{dm_val:06.2f}" if is_search else ""

    # --- 1) Reduce per-chunk aggregates for this dm into one global aggregate ---
    Ny, Nx = cfg.npix_y, cfg.npix_x
    count_acc = np.zeros((Ny, Nx), dtype=np.int64)
    mean_acc  = np.zeros((Ny, Nx), dtype=np.float64)
    M2_acc    = np.zeros((Ny, Nx), dtype=np.float64)

    valid_items = []
    for item in agg_list:
        times = item[0]
        cube = item[1]
        if len(item) == 4:
            # (times, cube, welford_data, sid)
            w_data = item[2]
            sid = item[3]
            if isinstance(w_data, dict):
                if dm_val in w_data:
                    c, m, M2 = w_data[dm_val]
                elif len(w_data) == 1 and dm is None:
                    c, m, M2 = next(iter(w_data.values()))
                else:
                    continue
            elif isinstance(w_data, (tuple, list)):
                c, m, M2 = w_data[0], w_data[1], w_data[2]
            else:
                continue
        elif len(item) >= 5:
            # Legacy: (times, cube, c, m, M2, [sid])
            c, m, M2 = item[2], item[3], item[4]
            sid = item[5] if len(item) > 5 else ""
        else:
            continue

        count_acc, mean_acc, M2_acc = welford_combine_aggregates(count_acc, mean_acc, M2_acc, c, m, M2)
        valid_items.append((times, cube, c, m, M2, sid))

    if not valid_items or np.sum(count_acc) == 0:
        return None

    all_times = np.concatenate([item[0] for item in valid_items if item[0] is not None and len(item[0]) > 0]) if any(item[0] is not None and len(item[0]) > 0 for item in valid_items) else np.array([])
    order = np.argsort(all_times) if len(all_times) > 0 else np.array([])
    if len(order) > 0:
        all_times = all_times[order]

    if is_resumed:
        all_cube = None
    elif cfg.save_full_var_lightcurves and any(item[1] is not None for item in valid_items):
        cubes_to_stack = [item[1] for item in valid_items if item[1] is not None]
        total_slices = sum(c.shape[0] for c in cubes_to_stack)
        all_cube = np.empty((total_slices, cfg.npix_y, cfg.npix_x), dtype=cubes_to_stack[0].dtype)
        start_ = 0
        for i in range(len(valid_items)):
            c = valid_items[i][1]
            if c is not None:
                nsub = c.shape[0]
                all_cube[start_:start_ + nsub] = c
                start_ += nsub
                # Release chunk cube reference early to reclaim memory
                valid_items[i] = (valid_items[i][0], None, *valid_items[i][2:])
        del cubes_to_stack

        if len(order) == all_cube.shape[0] and not np.array_equal(order, np.arange(len(order))):
            all_cube = all_cube[order]
    else:
        all_cube = None

    # --- 2) Finalise to full std-map ---
    std_map_full = kernels.welford_finalise_std(count_acc, M2_acc, ddof=1)

    # --- 3) Write full std-map FITS with full-frame WCS ---
    wcs_full = ducc_wcs._build_fullframe_wcs(
        npix_x=cfg.npix_x, npix_y=cfg.npix_y,
        ra0_rad=cfg.ra0_rad, dec0_rad=cfg.dec0_rad,
        pixscale_rad=cfg.pix_rad,
        ra_sign=-1, dec_sign=1, radesys="ICRS", equinox=None
    )
    hdr = wcs_full.to_header()
    hdr["BUNIT"]  = "std"
    hdr["CDELT1"] = wcs_full.wcs.cdelt[0]
    hdr["CDELT2"] = wcs_full.wcs.cdelt[1]
    hdr["PC1_1"]  = 1.0 
    hdr["PC1_2"] = 0.0
    hdr["PC2_1"]  = 0.0 
    hdr["PC2_2"] = 1.0

    scan_tag = f"_scan_{cfg.scan_id}" if cfg.scan_id else ""
    full_std_fits = os.path.join(cfg.candidates_dir, f"{cfg.ms_base}{scan_tag}{dm_suffix}_std_map_full.fits")
    hdr["DM"] = dm_val
    fits.writeto(full_std_fits, data=std_map_full.astype(np.float32), header=hdr, overwrite=True)
    logger.info(f"[Final] Wrote full std-map (DM={dm_val:.2f}) -> {full_std_fits}")

    # --- 3b) Optional per-scan variance search on aggregated Welford maps within each scan ---
    if cfg.enable_var and cfg.enable_var_scan:
        scan_groups = {}
        for item in valid_items:
            sid = item[5] if len(item) > 5 else ""
            if sid:
                if sid not in scan_groups:
                    scan_groups[sid] = []
                scan_groups[sid].append(item)

        for sid, s_items in scan_groups.items():
            c_scan = np.zeros((Ny, Nx), dtype=np.int64)
            m_scan = np.zeros((Ny, Nx), dtype=np.float64)
            M2_scan = np.zeros((Ny, Nx), dtype=np.float64)
            s_times = []
            for item in s_items:
                times, cube, c, m, M2 = item[0], item[1], item[2], item[3], item[4]
                c_scan, m_scan, M2_scan = welford_combine_aggregates(c_scan, m_scan, M2_scan, c, m, M2)
                if times is not None:
                    s_times.append(times)
            scan_times = np.concatenate(s_times) if s_times else np.array([])
            
            std_map_scan = kernels.welford_finalise_std(c_scan, M2_scan, ddof=1)
            var_scan_dets, snr_img = detection.variance_search_welford(
                std_map_scan,
                threshold_sigma=cfg.var_threshold,
                return_snr_image=True,
                keep_top_k=cfg.var_keep_k,
                valid_mask=None,
                spatial_estimator="clipped_rms",
                clip_sigma=cfg.rms_clip_sigma,
                subtract_mean_of_std_map=True,
                use_local_threshold=cfg.use_local_threshold,
                local_window_size=cfg.local_window_size,
                dm=dm_val,
            )
            if len(var_scan_dets) > 0:
                var_nms = filters.nms_snr_map_2d(
                    snr_2d=snr_img, base_detections=var_scan_dets,
                    threshold_sigma=cfg.var_threshold,
                    spatial_radius=cfg.nms_radius,
                    valid_mask=None,
                    times=scan_times, time_tag_policy="none"
                )
                annotated_var = ducc_wcs.annotate_candidates_with_sky_coords(
                    msname=cfg.msname, final_detections=var_nms,
                    npix_x=cfg.npix_x, npix_y=cfg.npix_y,
                    pixsize_x=cfg.pix_rad, pixsize_y=cfg.pix_rad,
                    flip_u=True, flip_v=False, field_name=None
                )
                for cand in annotated_var:
                    cand["scan_id"] = sid
                    cand["dm"] = dm_val
                    cand["origin_ms"] = os.path.basename(cfg.msname)

                _refine_candidate_positions_from_image(
                    annotated_var,
                    image_2d=std_map_scan,
                    wcs_full=wcs_full,
                    spatial_size=50,
                    allow_negative=False,
                    method_label="variance",
                )
                
                var_root = os.path.join(cfg.candidates_dir, f"{cfg.ms_base}_scan_{sid}{dm_suffix}_var")
                t_var = candidates.candidates_to_astropy_table(annotated_var)
                candidates.save_candidates_table(
                    t_var,
                    csv_path=f"{var_root}_candidates.csv",
                    vot_path=f"{var_root}_candidates.vot"
                )
                logger.info(f"[Final] Wrote per-scan variance candidates for scan {sid} (DM={dm_val:.2f}) -> {var_root}_candidates.csv")

    # --- 4) Optional final variance search on the full std-map ---
    if cfg.enable_var_obs and cfg.enable_var:
        var_final, snr_img = detection.variance_search_welford(
            std_map_full,
            threshold_sigma=cfg.var_threshold,
            return_snr_image=True,
            keep_top_k=cfg.var_keep_k,
            valid_mask=None,
            spatial_estimator="clipped_rms",
            clip_sigma=cfg.rms_clip_sigma,
            subtract_mean_of_std_map=True,
            use_local_threshold=cfg.use_local_threshold,
            local_window_size=cfg.local_window_size,
            dm=dm_val,
        )
        if len(var_final) > 0:

            var_nms = filters.nms_snr_map_2d(
                snr_2d=snr_img, base_detections=var_final,
                threshold_sigma=cfg.var_threshold,
                spatial_radius=cfg.nms_radius,
                valid_mask=None,
                times=all_times, time_tag_policy="none"
            )
            annotated_var = ducc_wcs.annotate_candidates_with_sky_coords(
                msname=cfg.msname, final_detections=var_nms,
                npix_x=cfg.npix_x, npix_y=cfg.npix_y,
                pixsize_x=cfg.pix_rad, pixsize_y=cfg.pix_rad,
                flip_u=True, flip_v=False, field_name=None
            )
            for cand in annotated_var:
                cand["dm"] = dm_val
                cand["origin_ms"] = os.path.basename(cfg.msname)

            _refine_candidate_positions_from_image(
                annotated_var,
                image_2d=std_map_full,
                wcs_full=wcs_full,
                spatial_size=50,
                allow_negative=False,
                method_label="variance",
            )

            var_root = f"{cfg.all_prefix_root}{scan_tag}{dm_suffix}_var"
            t_var = candidates.candidates_to_astropy_table(annotated_var)
            candidates.save_candidates_table(t_var,
                                             csv_path=f"{var_root}_candidates.csv",
                                             vot_path=f"{var_root}_candidates.vot"
                                             )
            for i, cand in enumerate(annotated_var):
                srcname = cand["srcname"]
                if getattr(cfg, "product_format", "hdf5") == "hdf5":
                    continue
                if cfg.save_full_var_lightcurves and all_cube is not None:
                    rms_full = candidates.compute_candidate_local_rms(
                        all_cube, cand, window_size=cfg.local_window_size,
                        clip_sigma=cfg.rms_clip_sigma,
                    )
                    _ = candidates.save_candidate_lightcurves(
                        times=all_times, cube=all_cube, candidate=cand,
                        out_prefix=f"{var_root}_cand_{srcname}_lc",
                        save_format="npz",
                        rms_full=rms_full,
                    )
                    candidates.save_candidate_summary(
                        all_times, all_cube, cand,
                        out_prefix=f"{var_root}_cand_{srcname}",
                        spatial_size=50,
                        center_policy="right", cmap="viridis", dpi=180,
                        npix_x=cfg.npix_x, npix_y=cfg.npix_y,
                        ra0_rad=cfg.ra0_rad, dec0_rad=cfg.dec0_rad,
                        pix_rad=cfg.pix_rad, ra_sign=-1, dec_sign=1, radesys="ICRS", equinox=None,
                        std_map=std_map_full, use_std_images=True,
                        continuum_dir=cfg.continuum_dir,
                        method="variance",
                        var_highpass_cutoff_sec=cfg.var_highpass_cutoff_sec,
                        rms_full=rms_full,
                        defer_summary_plots=getattr(cfg, "defer_summary_plots", False),
                    )
                if cfg.save_var_snippets:
                    std_snip = candidates.make_stdmap_snippet(std_map_full, cand, spatial_size=50)
                    candidates.save_candidate_snippet_products(
                        snippet_rec=std_snip,
                        out_prefix=f"{var_root}_cand_{srcname}_{i:03d}_snip",
                        pixscale_rad=cfg.pix_rad,
                        ra_rad=float(cand["ra_rad"]), dec_rad=float(cand["dec_rad"]),
                        ra_sign=-1, dec_sign=1, cmap="viridis", gif_fps=1, dpi=180
                    )

            if getattr(cfg, "product_format", "hdf5") == "hdf5":
                if is_resumed and all_cube is None:
                    logger.info(
                        "[Final] Resumed/finalize-only run (DM=%.2f): passing all_cube=None to _write_obs_variance_h5() "
                        "(raw time cube is not checkpointed).",
                        dm_val,
                    )
                _write_obs_variance_h5(
                    cfg=cfg,
                    annotated_var=annotated_var,
                    std_map_full=std_map_full,
                    all_times=all_times,
                    all_cube=None if is_resumed else all_cube,
                    dm_val=dm_val,
                    h5_path=f"{var_root}_obs_candidates.h5",
                )

            if all_cube is not None:
                del all_cube
                all_cube = None

    # Ensure all obs-level variance candidates have cutouts, fullframes, plots, and lightcurves (legacy mode only)
    if getattr(cfg, "product_format", "hdf5") != "hdf5":
        try:
            candidates.generate_obs_variance_candidate_products(
                ms_base=cfg.ms_base,
                candidates_dir=cfg.candidates_dir,
                continuum_dir=cfg.continuum_dir,
                spatial_size=50,
                dm=dm_val,
                scan_id=cfg.scan_id,
                std_fits_path=full_std_fits,
            )
        except Exception as e:
            logger.warning(f"[FinaliseWelford] Note: Obs variance products generation: {e}")

    return std_map_full


def _extract_2d_cutout(frame: np.ndarray, x: int, y: int, spatial_size: int = 50) -> np.ndarray:
    """Extract a NaN-padded 2D cutout of shape ``(spatial_size, spatial_size)`` centred on ``(x, y)``."""
    ny, nx = frame.shape
    half = spatial_size // 2
    y0_des, y1_des = y - half, y - half + spatial_size
    x0_des, x1_des = x - half, x - half + spatial_size
    y0_c, y1_c = max(0, y0_des), min(ny, y1_des)
    x0_c, x1_c = max(0, x0_des), min(nx, x1_des)
    cut = frame[y0_c:y1_c, x0_c:x1_c]
    return np.pad(
        cut,
        ((y0_c - y0_des, y1_des - y1_c), (x0_c - x0_des, x1_des - x1_c)),
        mode="constant",
        constant_values=np.nan,
    ).astype(np.float32, copy=False)


def _build_cfg_wcs_full(cfg: Config):
    return ducc_wcs._build_fullframe_wcs(
        npix_x=cfg.npix_x,
        npix_y=cfg.npix_y,
        ra0_rad=cfg.ra0_rad,
        dec0_rad=cfg.dec0_rad,
        pixscale_rad=cfg.pix_rad,
        ra_sign=-1,
        dec_sign=1,
        radesys="ICRS",
        equinox=None,
    )


def _cfg_pol_label(cfg: Config) -> str:
    """Resolve canonical polarisation label ('I', 'V', or single-pol name) from Config."""
    cm = str(getattr(cfg, "corr_mode", "single")).strip()
    if cm == "stokesV":
        return "V"
    if cm in ("stokesI", "stokes_i", "average"):
        return "I"
    return str(getattr(cfg, "single_pol", "XX"))


def _refine_candidate_positions_from_image(
    cands: list[dict],
    *,
    image_2d: np.ndarray | None = None,
    frame_getter=None,
    wcs_full=None,
    spatial_size: int = 50,
    allow_negative: bool = False,
    method_label: str = "",
) -> None:
    """Fit a local 2D Gaussian to each candidate's exemplar cutout and attach refined coordinates."""
    if not cands or wcs_full is None:
        return
    half = int(spatial_size) // 2
    for cand in cands:
        if has_populated_position_fit(cand):
            continue
        x = int(cand.get("x", -1))
        y = int(cand.get("y", -1))
        if x < 0 or y < 0:
            continue
        frame = frame_getter(cand) if frame_getter is not None else image_2d
        if frame is None:
            continue
        cut = _extract_2d_cutout(frame, x, y, spatial_size=spatial_size)
        w_cut = _build_cutout_wcs(wcs_full, x0=x, y0=y, cutout_size=spatial_size)
        ra_det = cand.get("ra_deg")
        dec_det = cand.get("dec_deg")
        if ra_det is None and "ra_rad" in cand:
            ra_det = float(np.degrees(cand["ra_rad"]))
        if dec_det is None and "dec_rad" in cand:
            dec_det = float(np.degrees(cand["dec_rad"]))
        fit_res = fit_position_2d_gaussian(
            cut,
            w_cut,
            x0=float(half),
            y0=float(half),
            ra_det_deg=ra_det,
            dec_det_deg=dec_det,
            allow_negative=allow_negative,
        )
        cand.update(fit_res.to_metadata_dict())
        if not fit_res.pos_fit_ok:
            logger.warning(
                "2D Gaussian position fit failed for %s [%s] (status=%s); will fall back to detection position.",
                cand.get("srcname", f"({x},{y})"),
                method_label or "transient",
                fit_res.pos_fit_status,
            )


def _boxcar_exemplar_frame(cube: np.ndarray, cand: dict) -> np.ndarray:
    """Return the exact winning boxcar-width 2D detection frame for *cand*."""
    n_t = cube.shape[0]
    w = max(1, int(cand.get("width_samples", 1)))
    if "t0_idx" in cand:
        t0_idx = int(cand["t0_idx"])
    else:
        cidx = int(cand.get("center_idx", 0))
        t0_idx = max(0, min(cidx - (w // 2), n_t - w))
    t_center_idx = max(0, min(t0_idx + (w // 2), n_t - 1))
    if w > 1:
        return np.mean(cube[max(0, t0_idx) : min(n_t, t0_idx + w)], axis=0)
    return cube[t_center_idx]


def _write_obs_variance_h5(
    *,
    cfg: Config,
    annotated_var: list[dict],
    std_map_full: np.ndarray,
    all_times: np.ndarray,
    all_cube: np.ndarray | None,
    dm_val: float,
    h5_path: str,
    spatial_size: int = 50,
) -> None:
    """Write observation-level variance candidates and full std-map into an HDF5 container."""
    if not annotated_var:
        return
    meta_fn = candidates.parse_candidate_filename(cfg.ms_base)
    beam_str = normalise_beam(meta_fn.get("beam", ""))
    sbid_str = str(meta_fn.get("sbid", ""))
    field_str = str(meta_fn.get("field", ""))
    wcs_full = _build_cfg_wcs_full(cfg)
    origin_ms = os.path.basename(cfg.msname)

    _refine_candidate_positions_from_image(
        annotated_var,
        image_2d=std_map_full,
        wcs_full=wcs_full,
        spatial_size=spatial_size,
        allow_negative=False,
        method_label="variance",
    )

    obs_dynspecs: dict[str, DynamicSpectrum] = {}
    if cfg.msname and os.path.exists(cfg.msname):
        targets = []
        target_pos_meta: dict[str, tuple[float, float, str]] = {}
        for cand in annotated_var:
            ds_ra, ds_dec, ds_src = resolve_extraction_position(
                cand,
                label=str(cand.get("srcname", "")),
                logger_obj=logger,
            )
            cand["ds_ra_deg"] = ds_ra
            cand["ds_dec_deg"] = ds_dec
            cand["ds_pos_source"] = ds_src
            targets.append({"id": cand["srcname"], "ra_deg": ds_ra, "dec_deg": ds_dec})
            target_pos_meta[str(cand["srcname"])] = (ds_ra, ds_dec, ds_src)
        pol_str = _cfg_pol_label(cfg)
        min_uv_m = float(getattr(cfg, "min_uv_distance_m", 0.0) or 0.0)
        raw_ds = dynspec.extract_phased_dynamic_spectra_from_ms(
            cfg.msname,
            targets,
            pol=pol_str,
            verbose=False,
            min_uv_distance_m=min_uv_m,
        )
        for cid, ds_res in raw_ds.items():
            ds_ra, ds_dec, ds_src = target_pos_meta.get(str(cid), (float("nan"), float("nan"), ""))
            obs_dynspecs[str(cid)] = DynamicSpectrum(
                data=np.asarray(ds_res["data"], dtype=np.float32),
                time=np.asarray(ds_res["time"], dtype=np.float64),
                freq=np.asarray(ds_res["freq"], dtype=np.float64),
                time_raw=np.asarray(ds_res["time_raw"], dtype=np.float64),
                ds_ra_deg=ds_ra,
                ds_dec_deg=ds_dec,
                ds_pos_source=ds_src,
            )

    cand_metas = []
    cand_arrays = []
    for cand in annotated_var:
        y = int(cand["y"])
        x = int(cand["x"])
        srcname = cand["srcname"]
        c_meta = dict(cand)
        c_meta.setdefault("beam", beam_str)
        c_meta.setdefault("sbid", sbid_str)
        c_meta.setdefault("field", field_str)
        c_meta["origin_ms"] = origin_ms
        c_meta["dm"] = float(dm_val)
        c_meta["method"] = "variance"
        c_meta.setdefault("pol", _cfg_pol_label(cfg))
        c_meta["var_highpass_cutoff_sec"] = float(cfg.var_highpass_cutoff_sec)

        arr: dict = {
            "cut_on": _extract_2d_cutout(std_map_full, x, y, spatial_size),
            "fullframe": std_map_full,
        }
        if srcname in obs_dynspecs:
            arr["dynspec"] = obs_dynspecs[srcname]
        if all_cube is not None and len(all_times) == all_cube.shape[0]:
            rms_full = candidates.compute_candidate_local_rms(
                all_cube, cand, window_size=cfg.local_window_size, clip_sigma=cfg.rms_clip_sigma
            )
            arr["lightcurve"] = Lightcurve(
                time=np.asarray(all_times, dtype=np.float64),
                flux=np.asarray(all_cube[:, y, x], dtype=np.float32),
                flux_err=np.asarray(rms_full, dtype=np.float32),
                width_samples=1,
            )
        elif srcname in obs_dynspecs:
            lc_fb = lightcurve_from_dynspec(obs_dynspecs[srcname], width_samples=1)
            if lc_fb is not None:
                arr["lightcurve"] = lc_fb
        cand_metas.append(c_meta)
        cand_arrays.append(arr)

    with CandidateHDF5Writer(
        h5_path,
        method="variance",
        cutout_size=spatial_size,
        npix_x=cfg.npix_x,
        npix_y=cfg.npix_y,
        wcs_full=wcs_full,
        ms_base=cfg.ms_base,
        sbid=sbid_str,
        field=field_str,
        beam=beam_str,
        dm=dm_val,
        has_off_cutout=False,
    ) as writer:
        h5_idxs = writer.append_batch(cand_metas, cand_arrays)
        writer.finalize(std_map=std_map_full)
    for cand, hi in zip(annotated_var, h5_idxs):
        cand["products_h5"] = str(h5_path)
        cand["h5_index"] = int(hi)


def merge_chunk_candidate_h5s(cfg: Config, dm: float | None = None) -> dict[str, str]:
    """Merge per-chunk transient HDF5 containers into one canonical HDF5 per (method, beam, DM)."""
    dm_val = float(dm) if dm is not None else float(cfg.current_dm)
    scan_tag = f"_scan_{cfg.scan_id}" if cfg.scan_id else ""
    is_search = cfg.is_dm_search or (dm_val != 0.0)
    dm_tag = f"_dm{dm_val:06.2f}" if is_search else ""

    meta_fn = candidates.parse_candidate_filename(cfg.ms_base)
    beam_str = normalise_beam(meta_fn.get("beam", ""))
    sbid_str = str(meta_fn.get("sbid", ""))
    field_str = str(meta_fn.get("field", ""))

    merged_paths: dict[str, str] = {}
    for method, pat_tok in (("boxcar", "_boxcar_candidates.h5"), ("variance", "_var*_candidates.h5")):
        if is_search:
            pattern = os.path.join(cfg.candidates_dir, f"{cfg.ms_base}*{scan_tag}*{dm_tag}*{pat_tok}")
        else:
            pattern = os.path.join(cfg.candidates_dir, f"{cfg.ms_base}*{scan_tag}*{pat_tok}")
        chunk_h5s = sorted(glob.glob(pattern))
        if not is_search:
            chunk_h5s = [p for p in chunk_h5s if "_dm" not in os.path.basename(p)]
        chunk_h5s = [p for p in chunk_h5s if is_valid_candidates_h5(p)]
        if not chunk_h5s:
            continue

        dest = build_trial_h5_path(
            cfg.candidates_dir,
            method=method,
            beam=beam_str,
            dm=dm_val,
            prefix=cfg.ms_base,
            scan_id=cfg.scan_id,
        )
        merge_candidate_h5(
            chunk_h5s,
            dest,
            method=method,
            sbid=sbid_str,
            field=field_str,
            beam=beam_str,
            dm=dm_val,
            remove_inputs=True,
        )
        merged_paths[method] = str(dest)
    return merged_paths


def consolidate_catalogues(cfg: Config):
    dm_val = float(cfg.current_dm)
    scan_tag = f"_scan_{cfg.scan_id}" if cfg.scan_id else ""
    is_search = cfg.is_dm_search or (dm_val != 0.0)
    if is_search:
        dm_tag = f"_dm{dm_val:06.2f}"
        ms_base_tag = f"{cfg.ms_base}{scan_tag}{dm_tag}"
        var_pattern = os.path.join(cfg.candidates_dir, f"{cfg.ms_base}*{scan_tag}*{dm_tag}*_var_candidates.csv")
        box_pattern = os.path.join(cfg.candidates_dir, f"{cfg.ms_base}*{scan_tag}*{dm_tag}*_chunk_*_boxcar_candidates.csv")
    else:
        ms_base_tag = f"{cfg.ms_base}{scan_tag}"
        var_pattern = os.path.join(cfg.candidates_dir, f"{cfg.ms_base}*{scan_tag}*_var_candidates.csv")
        box_pattern = os.path.join(cfg.candidates_dir, f"{cfg.ms_base}*{scan_tag}*_chunk_*_boxcar_candidates.csv")
    candidates.consolidate_chunk_catalogues(
        ms_base=ms_base_tag,
        out_dir=cfg.candidates_dir,
        var_csv_pattern=var_pattern,
        box_csv_pattern=box_pattern,
        remove_chunk_catalogues=True
    )



def _load_plot_only_candidates(
    candidates_dir: str,
    root_path: str,
    ms_base: str,
    scan_suffix: str,
    dm_suffix: str,
    search_type: str,
) -> list[dict]:
    """Load candidates for plot-only mode from VOTables."""
    vot_path = f"{root_path}_candidates.vot"
    if os.path.exists(vot_path):
        return candidates.astropy_table_to_candidates(vot_path)

    vot_path = os.path.join(candidates_dir, f"{ms_base}{scan_suffix}{dm_suffix}_{search_type}_all.vot")
    if not os.path.exists(vot_path):
        vot_path = os.path.join(candidates_dir, f"{ms_base}_{search_type}_all.vot")

    if os.path.exists(vot_path):
        return candidates.astropy_table_to_candidates(vot_path)

    logger.warning(f"No candidates found for plotting: no vot files at {root_path}_candidates.vot or {vot_path}")
    return []


def _extract_chunk_dynspecs_for_candidates(
    cfg: Config,
    times: np.ndarray,
    chan_freq: np.ndarray | None,
    vis_3d: np.ndarray | None,
    wgt_3d: np.ndarray | None,
    uvw_3d: np.ndarray | None,
    cands: list[dict],
) -> dict[str, dict]:
    """Extract phased chunk dynamic spectra on the fly for in-chunk candidates."""
    if not cands or vis_3d is None or wgt_3d is None or uvw_3d is None or chan_freq is None:
        return {}
    if len(times) == 0:
        return {}

    unique_targets: dict[str, dict] = {}
    target_pos_meta: dict[str, tuple[float, float, str]] = {}
    t_lo, t_hi = times[0], times[-1]
    for cand in cands:
        t_c = cand.get("time_center")
        if t_c is None or not (t_lo <= t_c <= t_hi):
            continue
        srcname = cand.get("srcname")
        if not srcname:
            continue
        ds_ra, ds_dec, ds_src = resolve_extraction_position(
            cand,
            label=str(srcname),
            logger_obj=logger,
        )
        if not (np.isfinite(ds_ra) and np.isfinite(ds_dec)):
            continue
        cand["ds_ra_deg"] = ds_ra
        cand["ds_dec_deg"] = ds_dec
        cand["ds_pos_source"] = ds_src
        if srcname in unique_targets:
            continue
        unique_targets[srcname] = {
            "id": srcname,
            "ra_deg": float(ds_ra),
            "dec_deg": float(ds_dec),
        }
        target_pos_meta[str(srcname)] = (float(ds_ra), float(ds_dec), str(ds_src))

    if not unique_targets:
        return {}

    pol_label = _cfg_pol_label(cfg)
    min_uv_m = (
        float(cfg.min_uv_distance_m)
        if getattr(cfg, "min_uv_distance_m", None) is not None
        else dynspec.DEFAULT_MIN_UV_DISTANCE_M
    )
    raw_specs = dynspec.extract_phased_dynamic_spectra_from_chunk(
        times=times,
        chan_freq=chan_freq,
        vis_3d=vis_3d,
        wgt_3d=wgt_3d,
        uvw_3d=uvw_3d,
        ra0_rad=cfg.ra0_rad,
        dec0_rad=cfg.dec0_rad,
        targets=list(unique_targets.values()),
        pol=pol_label,
        min_uv_distance_m=min_uv_m,
    )
    for cid, sp in raw_specs.items():
        if cid in target_pos_meta:
            ds_ra, ds_dec, ds_src = target_pos_meta[cid]
            sp["ds_ra_deg"] = ds_ra
            sp["ds_dec_deg"] = ds_dec
            sp["ds_pos_source"] = ds_src
    return raw_specs


def _export_variance_chunk_products(
    cfg: Config,
    times: np.ndarray,
    cube: np.ndarray,
    std_map_partial: np.ndarray,
    annotated_var: list[dict],
    var_root: str,
    chan_freq: np.ndarray | None = None,
    vis_3d: np.ndarray | None = None,
    wgt_3d: np.ndarray | None = None,
    uvw_3d: np.ndarray | None = None,
):
    """Generate lightcurves, cutouts, and optional snippets/plots for chunk variance candidates."""
    if not annotated_var:
        return
    wcs_full = _build_cfg_wcs_full(cfg)
    _refine_candidate_positions_from_image(
        annotated_var,
        image_2d=std_map_partial,
        wcs_full=wcs_full,
        spatial_size=50,
        allow_negative=False,
        method_label="variance",
    )
    chunk_dynspecs = (
        _extract_chunk_dynspecs_for_candidates(cfg, times, chan_freq, vis_3d, wgt_3d, uvw_3d, annotated_var)
        if cfg.save_var_lightcurves
        else {}
    )

    if getattr(cfg, "product_format", "hdf5") == "hdf5":
        meta_fn = candidates.parse_candidate_filename(cfg.ms_base)
        beam_str = normalise_beam(meta_fn.get("beam", ""))
        sbid_str = str(meta_fn.get("sbid", ""))
        field_str = str(meta_fn.get("field", ""))
        wcs_full = _build_cfg_wcs_full(cfg)
        dm_val = float(annotated_var[0].get("dm", cfg.current_dm))

        c_metas = []
        c_arrays = []
        valid_cands = []
        for cand in annotated_var:
            if not (times[0] <= cand["time_center"] <= times[-1]):
                logger.warning(
                    f"Candidate {cand.get('srcname', '')} has time_center={cand['time_center']} "
                    f"outside of chunk times [{times[0]}, {times[-1]}], skipping products."
                )
                continue
            y = int(cand["y"])
            x = int(cand["x"])
            srcname = cand["srcname"]
            c_meta = dict(cand)
            c_meta.setdefault("beam", beam_str)
            c_meta.setdefault("sbid", sbid_str)
            c_meta.setdefault("field", field_str)
            c_meta["origin_ms"] = os.path.basename(cfg.msname)
            c_meta["method"] = "variance"
            c_meta["var_highpass_cutoff_sec"] = float(cfg.var_highpass_cutoff_sec)

            arr: dict = {
                "cut_on": _extract_2d_cutout(std_map_partial, x, y, spatial_size=50),
                "fullframe": std_map_partial,
            }
            if cfg.save_var_lightcurves:
                rms_full = candidates.compute_candidate_local_rms(
                    cube, cand, window_size=cfg.local_window_size, clip_sigma=cfg.rms_clip_sigma
                )
                arr["lightcurve"] = Lightcurve(
                    time=np.asarray(times, dtype=np.float64),
                    flux=np.asarray(cube[:, y, x], dtype=np.float32),
                    flux_err=np.asarray(rms_full, dtype=np.float32),
                    width_samples=1,
                )
            if srcname in chunk_dynspecs:
                arr["dynspec"] = chunk_dynspecs[srcname]
            if cfg.save_var_snippets:
                arr["snippet"] = candidates.make_stdmap_snippet(std_map_partial, cand, spatial_size=50)
            c_metas.append(c_meta)
            c_arrays.append(arr)
            valid_cands.append(cand)

        if c_metas:
            h5_path = f"{var_root}_candidates.h5"
            with CandidateHDF5Writer(
                h5_path,
                method="variance",
                cutout_size=50,
                npix_x=cfg.npix_x,
                npix_y=cfg.npix_y,
                wcs_full=wcs_full,
                ms_base=cfg.ms_base,
                sbid=sbid_str,
                field=field_str,
                beam=beam_str,
                dm=dm_val,
                has_off_cutout=False,
            ) as writer:
                h5_idxs = writer.append_batch(c_metas, c_arrays)
            for cand, hi in zip(valid_cands, h5_idxs):
                cand["products_h5"] = h5_path
                cand["h5_index"] = int(hi)
        return

    for i, cand in enumerate(annotated_var):
        srcname = cand["srcname"]
        if cfg.save_var_lightcurves:
            if times[0] <= cand["time_center"] <= times[-1]:
                rms_full = candidates.compute_candidate_local_rms(
                    cube, cand, window_size=cfg.local_window_size,
                    clip_sigma=cfg.rms_clip_sigma,
                )
                candidates.save_candidate_lightcurves(
                    times, cube, cand,
                    out_prefix=f"{var_root}_cand_{srcname}_lc",
                    save_format="npz",
                    rms_full=rms_full,
                )
                _ = candidates.save_candidate_summary(
                    times=times, cube=cube, candidate=cand,
                    out_prefix=f"{var_root}_cand_{srcname}",
                    spatial_size=50,
                    center_policy="right", cmap="viridis", dpi=300,
                    npix_x=cfg.npix_x, npix_y=cfg.npix_y,
                    ra0_rad=cfg.ra0_rad, dec0_rad=cfg.dec0_rad,
                    pix_rad=cfg.pix_rad,
                    ra_sign=-1, dec_sign=1, radesys="ICRS", equinox=None,
                    std_map=std_map_partial, use_std_images=True,
                    continuum_dir=cfg.continuum_dir,
                    method="variance",
                    var_highpass_cutoff_sec=cfg.var_highpass_cutoff_sec,
                    rms_full=rms_full,
                    defer_summary_plots=getattr(cfg, "defer_summary_plots", False),
                    dynspec=chunk_dynspecs.get(srcname),
                )
            else:
                logger.warning(f"Candidate {srcname} has time_center={cand['time_center']} outside of chunk times [{times[0]}, {times[-1]}], skipping lightcurve and snippet products.")
        if cfg.save_var_snippets:
            std_snip = candidates.make_stdmap_snippet(std_map_partial, cand, spatial_size=50)
            candidates.save_candidate_snippet_products(
                snippet_rec=std_snip,
                out_prefix=f"{var_root}_cand_{srcname}_{i:03d}_snip",
                pixscale_rad=cfg.pix_rad,
                ra_rad=float(cand["ra_rad"]), dec_rad=float(cand["dec_rad"]),
                ra_sign=-1, dec_sign=1, cmap="viridis", gif_fps=1, dpi=180
            )


def _export_boxcar_chunk_products(
    cfg: Config,
    times: np.ndarray,
    cube: np.ndarray,
    annotated: list[dict],
    box_root: str,
    chan_freq: np.ndarray | None = None,
    vis_3d: np.ndarray | None = None,
    wgt_3d: np.ndarray | None = None,
    uvw_3d: np.ndarray | None = None,
):
    """Generate lightcurves, cutouts, and optional snippets/plots for chunk boxcar candidates."""
    if not annotated:
        return
    wcs_full = _build_cfg_wcs_full(cfg)
    allow_neg_box = bool(getattr(cfg, "detect_negative", False)) or (_cfg_pol_label(cfg) == "V")
    _refine_candidate_positions_from_image(
        annotated,
        frame_getter=lambda c: _boxcar_exemplar_frame(cube, c),
        wcs_full=wcs_full,
        spatial_size=50,
        allow_negative=allow_neg_box,
        method_label="boxcar",
    )
    chunk_dynspecs = (
        _extract_chunk_dynspecs_for_candidates(cfg, times, chan_freq, vis_3d, wgt_3d, uvw_3d, annotated)
        if cfg.save_box_lightcurves
        else {}
    )

    if getattr(cfg, "product_format", "hdf5") == "hdf5":
        meta_fn = candidates.parse_candidate_filename(cfg.ms_base)
        beam_str = normalise_beam(meta_fn.get("beam", ""))
        sbid_str = str(meta_fn.get("sbid", ""))
        field_str = str(meta_fn.get("field", ""))
        wcs_full = _build_cfg_wcs_full(cfg)
        dm_val = float(annotated[0].get("dm", cfg.current_dm))
        T = cube.shape[0]

        c_metas = []
        c_arrays = []
        valid_cands = []
        for cand in annotated:
            if not (times[0] <= cand["time_center"] <= times[-1]):
                logger.warning(
                    f"Candidate {cand.get('srcname', '')} has time_center={cand['time_center']} "
                    f"outside of chunk times [{times[0]}, {times[-1]}], skipping products."
                )
                continue
            y = int(cand["y"])
            x = int(cand["x"])
            w = max(1, int(cand.get("width_samples", 1)))
            srcname = cand["srcname"]

            if "t0_idx" in cand:
                t0_idx = int(cand["t0_idx"])
            else:
                cidx = int(cand.get("center_idx", 0))
                t0_idx = max(0, min(cidx - (w // 2), T - w))
            t_center_idx = max(0, min(t0_idx + (w // 2), T - 1))
            if w > 1:
                frame_disp = np.mean(cube[max(0, t0_idx) : min(T, t0_idx + w)], axis=0)
            else:
                frame_disp = cube[t_center_idx]

            c_meta = dict(cand)
            c_meta.setdefault("beam", beam_str)
            c_meta.setdefault("sbid", sbid_str)
            c_meta.setdefault("field", field_str)
            c_meta["origin_ms"] = os.path.basename(cfg.msname)
            c_meta["method"] = "boxcar"

            arr: dict = {
                "cut_on": _extract_2d_cutout(frame_disp, x, y, spatial_size=50),
                "fullframe": frame_disp,
            }
            if cfg.save_box_lightcurves:
                rms_full = candidates.compute_candidate_local_rms(
                    cube, cand, window_size=cfg.local_window_size, clip_sigma=cfg.rms_clip_sigma
                )
                arr["lightcurve"] = Lightcurve(
                    time=np.asarray(times, dtype=np.float64),
                    flux=np.asarray(cube[:, y, x], dtype=np.float32),
                    flux_err=np.asarray(rms_full, dtype=np.float32),
                    width_samples=w,
                )
            if srcname in chunk_dynspecs:
                arr["dynspec"] = chunk_dynspecs[srcname]
            if cfg.save_box_snippets:
                snips = candidates.extract_candidate_snippets(
                    times, cube, [cand],
                    spatial_size=50, time_factor=50,
                    pad_mode="constant", pad_value=0.0,
                    return_indices=True, center_policy="right",
                )
                if snips:
                    arr["snippet"] = snips[0]
            c_metas.append(c_meta)
            c_arrays.append(arr)
            valid_cands.append(cand)

        if c_metas:
            h5_path = f"{box_root}_candidates.h5"
            with CandidateHDF5Writer(
                h5_path,
                method="boxcar",
                cutout_size=50,
                npix_x=cfg.npix_x,
                npix_y=cfg.npix_y,
                wcs_full=wcs_full,
                ms_base=cfg.ms_base,
                sbid=sbid_str,
                field=field_str,
                beam=beam_str,
                dm=dm_val,
                has_off_cutout=False,
            ) as writer:
                h5_idxs = writer.append_batch(c_metas, c_arrays)
            for cand, hi in zip(valid_cands, h5_idxs):
                cand["products_h5"] = h5_path
                cand["h5_index"] = int(hi)
        return

    for i, cand in enumerate(annotated):
        srcname = cand["srcname"]
        w = max(1, int(cand.get("width_samples", 1)))
        if times[0] <= cand["time_center"] <= times[-1]:
            if cfg.save_box_lightcurves:
                rms_full = candidates.compute_candidate_local_rms(
                    cube, cand, window_size=cfg.local_window_size,
                    clip_sigma=cfg.rms_clip_sigma,
                )
                candidates.save_candidate_lightcurves(
                    times, cube, cand,
                    out_prefix=f"{box_root}_cand_{srcname}_w{w}_lc",
                    save_format="npz",
                    rms_full=rms_full,
                )
                _ = candidates.save_candidate_summary(
                    times=times, cube=cube, candidate=cand,
                    out_prefix=f"{box_root}_cand_{srcname}_w{w}",
                    spatial_size=50,
                    center_policy="right", cmap="viridis", dpi=180,
                    npix_x=cfg.npix_x, npix_y=cfg.npix_y,
                    ra0_rad=cfg.ra0_rad, dec0_rad=cfg.dec0_rad,
                    pix_rad=cfg.pix_rad,
                    ra_sign=-1, dec_sign=1, radesys="ICRS", equinox=None,
                    std_map=None, use_std_images=False,
                    continuum_dir=cfg.continuum_dir,
                    method="boxcar",
                    rms_full=rms_full,
                    defer_summary_plots=getattr(cfg, "defer_summary_plots", False),
                    dynspec=chunk_dynspecs.get(srcname),
                )
            if cfg.save_box_snippets:
                snippets = candidates.extract_candidate_snippets(
                    times, cube, [cand],
                    spatial_size=50, time_factor=50,
                    pad_mode="constant", pad_value=0.0,
                    return_indices=True, center_policy="right"
                )
                snip = snippets[0]
                candidates.save_candidate_snippet_products(
                    snippet_rec=snip,
                    out_prefix=f"{box_root}_cand_{srcname}_w{w}_{i:03d}_snip",
                    pixscale_rad=cfg.pix_rad,
                    ra_rad=float(cand["ra_rad"]), dec_rad=float(cand["dec_rad"]),
                    ra_sign=-1, dec_sign=1, cmap="viridis", gif_fps=6, dpi=180
                )
        else:
            logger.warning(f"Candidate {srcname} has time_center={cand['time_center']} outside of chunk times [{times[0]}, {times[-1]}], skipping lightcurve and snippet products.")


def _process_variance_chunk_dm(
    cfg: Config,
    times: np.ndarray,
    cube: Any,
    dm_val: float,
    chunk_root: str,
    scan_id_str: str,
    candidates_dir: str,
    ms_base: str,
    scan_suffix: str,
    dm_suffix: str,
    racs_coords,
    psrcat_coords,
    dm0_var_cands: list[dict],
    chan_freq: np.ndarray | None = None,
    vis_3d: np.ndarray | None = None,
    wgt_3d: np.ndarray | None = None,
    uvw_3d: np.ndarray | None = None,
    is_gpu_cube: bool = False,
    get_host_cube=None,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], list[dict]]:
    """Process variance detection and Welford accumulation for a single trial DM on a chunk."""
    Ny, Nx = cfg.npix_y, cfg.npix_x
    if is_gpu_cube:
        from fastducc import gpu_detection

        c_dm, m_dm, M2_dm, std_map_partial = gpu_detection.welford_update_cube_gpu(
            cube,
            times,
            var_highpass_cutoff_sec=cfg.var_highpass_cutoff_sec,
            ignore_nan=True,
        )
    else:
        do_highpass = cfg.var_highpass_cutoff_sec > 0
        alphas = np.zeros(len(times), dtype=np.float64)
        if do_highpass:
            valid_hp = np.isfinite(cube) & (cube != 0.0)
            valid_cnt = np.sum(valid_hp, axis=0)
            valid_sum = np.sum(np.where(valid_hp, cube.astype(np.float64, copy=False), 0.0), axis=0)
            ema_mean = np.where(valid_cnt > 0, valid_sum / np.maximum(valid_cnt, 1), np.nan)
            last_t = np.nan
            dt_median = np.median(np.diff(times)) if len(times) > 1 else 0.0
            for i, t in enumerate(times):
                if np.isnan(last_t):
                    alphas[i] = 1.0 - np.exp(-dt_median / cfg.var_highpass_cutoff_sec)
                else:
                    dt_step = max(0.0, t - last_t)
                    alphas[i] = 1.0 - np.exp(-dt_step / cfg.var_highpass_cutoff_sec)
                last_t = t
        else:
            ema_mean = np.full((Ny, Nx), np.nan, dtype=np.float64)

        c_dm = np.zeros((Ny, Nx), dtype=np.int64)
        m_dm = np.zeros((Ny, Nx), dtype=np.float64)
        M2_dm = np.zeros((Ny, Nx), dtype=np.float64)
        kernels.welford_update_cube(c_dm, m_dm, M2_dm, ema_mean, cube, alphas, do_highpass=do_highpass, ignore_nan=True)
        std_map_partial = kernels.welford_finalise_std(c_dm, M2_dm, ddof=1) if cfg.enable_var_chunk else None

    annotated_var: list[dict] = []
    if cfg.enable_var_chunk:
        var_root = chunk_root + "_var"
        if cfg.do_var_search:
            if is_gpu_cube:
                from fastducc import gpu_detection

                var_dets, snr_img = gpu_detection.variance_search_welford_gpu(
                    std_map_partial,
                    threshold_sigma=cfg.var_threshold,
                    keep_top_k=cfg.var_keep_k,
                    valid_mask=None,
                    spatial_estimator="clipped_rms",
                    clip_sigma=cfg.rms_clip_sigma,
                    subtract_mean_of_std_map=True,
                    use_local_threshold=cfg.use_local_threshold,
                    local_window_size=cfg.local_window_size,
                    dm=dm_val,
                )
            else:
                var_dets, snr_img = detection.variance_search_welford(
                    std_map_partial,
                    threshold_sigma=cfg.var_threshold,
                    return_snr_image=True,
                    keep_top_k=cfg.var_keep_k,
                    valid_mask=None,
                    spatial_estimator="clipped_rms",
                    clip_sigma=cfg.rms_clip_sigma,
                    subtract_mean_of_std_map=True,
                    use_local_threshold=cfg.use_local_threshold,
                    local_window_size=cfg.local_window_size,
                    dm=dm_val,
                )
            if len(var_dets) > 0:
                host_cube = get_host_cube() if (is_gpu_cube and get_host_cube is not None) else cube
                var_nms = filters.nms_snr_map_2d(
                    snr_2d=snr_img, base_detections=var_dets,
                    threshold_sigma=cfg.var_threshold,
                    spatial_radius=cfg.nms_radius,
                    valid_mask=None,
                    times=times, cube=host_cube, time_tag_policy="peak_absdev"
                )
                annotated_var = ducc_wcs.annotate_candidates_with_sky_coords(
                    msname=cfg.msname, final_detections=var_nms,
                    npix_x=cfg.npix_x, npix_y=cfg.npix_y,
                    pixsize_x=cfg.pix_rad, pixsize_y=cfg.pix_rad,
                    flip_u=True, flip_v=False, field_name=None
                )
                for cand in annotated_var:
                    cand["scan_id"] = scan_id_str
                    cand["dm"] = dm_val
                    cand["pol"] = _cfg_pol_label(cfg)
                    cand["origin_ms"] = os.path.basename(cfg.msname)
                    if "ra_deg" not in cand and "ra_rad" in cand:
                        cand["ra_deg"] = float(np.degrees(cand["ra_rad"]))
                    if "dec_deg" not in cand and "dec_rad" in cand:
                        cand["dec_deg"] = float(np.degrees(cand["dec_rad"]))

                # (RACS - PSRCAT) IPS AGN candidate clustering & suppression at DM > 0
                if dm_val == 0.0:
                    dm0_var_cands = [dict(c) for c in annotated_var]
                elif cfg.filter_ips_agn and len(dm0_var_cands) > 0 and (racs_coords is not None):
                    annotated_var = filters.filter_ips_agn_candidates(
                        annotated_var, dm0_var_cands, racs_coords, psrcat_coords,
                        ips_thresh=cfg.ips_snr_ratio_threshold,
                        ips_radius_arcsec=cfg.ips_match_radius_arcsec,
                    )

                _refine_candidate_positions_from_image(
                    annotated_var,
                    image_2d=std_map_partial,
                    wcs_full=_build_cfg_wcs_full(cfg),
                    spatial_size=50,
                    allow_negative=False,
                    method_label="variance",
                )

                t_var = candidates.candidates_to_astropy_table(annotated_var)
                candidates.save_candidates_table(
                    t_var,
                    csv_path=f"{var_root}_candidates.csv",
                    vot_path=f"{var_root}_candidates.vot"
                )
        elif cfg.plot_cands_only:
            annotated_var = _load_plot_only_candidates(
                candidates_dir=candidates_dir,
                root_path=var_root,
                ms_base=ms_base,
                scan_suffix=scan_suffix,
                dm_suffix=dm_suffix,
                search_type="variance",
            )

        if len(annotated_var) > 0:
            host_cube_exp = get_host_cube() if (is_gpu_cube and get_host_cube is not None) else cube
            _export_variance_chunk_products(
                cfg=cfg,
                times=times,
                cube=host_cube_exp,
                std_map_partial=std_map_partial,
                annotated_var=annotated_var,
                var_root=var_root,
                chan_freq=chan_freq,
                vis_3d=vis_3d,
                wgt_3d=wgt_3d,
                uvw_3d=uvw_3d,
            )

    return (c_dm, m_dm, M2_dm), annotated_var


def _process_boxcar_chunk_dm(
    cfg: Config,
    times: np.ndarray,
    cube: Any,
    dm_val: float,
    chunk_root: str,
    scan_id_str: str,
    candidates_dir: str,
    ms_base: str,
    scan_suffix: str,
    dm_suffix: str,
    racs_coords,
    psrcat_coords,
    dm0_box_cands: list[dict],
    chan_freq: np.ndarray | None = None,
    vis_3d: np.ndarray | None = None,
    wgt_3d: np.ndarray | None = None,
    uvw_3d: np.ndarray | None = None,
    is_gpu_cube: bool = False,
    get_host_cube=None,
    nt_core: int | None = None,
) -> list[dict]:
    """Process boxcar detection for a single trial DM on a chunk."""
    box_root = chunk_root + "_boxcar"
    annotated: list[dict] = []
    if cfg.do_boxcar_search:
        if is_gpu_cube:
            from fastducc import gpu_detection

            dets_by_w = gpu_detection.boxcar_search_and_nms_gpu(
                times=times,
                d_cube=cube,
                widths=cfg.boxcar_widths,
                threshold_sigma=cfg.boxcar_threshold,
                spatial_radius=cfg.nms_radius,
                time_radius=2,
                valid_mask=None,
                subtract_mean_per_pixel=True,
                std_mode="spatial_per_window",
                use_local_threshold=cfg.use_local_threshold,
                local_window_size=cfg.local_window_size,
                dm=dm_val,
                detect_negative=bool(getattr(cfg, "detect_negative", False)),
            )
            has_any_hits = any(len(v) > 0 for v in dets_by_w.values())
            host_cube = get_host_cube() if (has_any_hits and get_host_cube is not None) else None
            final_dets = filters.group_filter_across_widths(
                dets_by_w, times,
                spatial_radius=cfg.nms_radius,
                time_radius=8,
                policy="max_snr",
                max_per_time_group=1,
                ny_nx=(int(cube.shape[1]), int(cube.shape[2])),
                cube=host_cube,
            ) if has_any_hits else []
        else:
            dets, snr_cubes = detection.boxcar_search_time(
                times, cube,
                widths=cfg.boxcar_widths,
                widths_in_seconds=False,
                threshold_sigma=cfg.boxcar_threshold,
                return_snr_cubes=True,
                keep_top_k=50,
                std_mode="spatial_per_window",
                subtract_mean_per_pixel=True,
                use_local_threshold=cfg.use_local_threshold,
                local_window_size=cfg.local_window_size,
                dm=dm_val,
                detect_negative=bool(getattr(cfg, "detect_negative", False)),
            )
            dets_by_w = filters.nms_snr_maps_per_width(
                snr_cubes, times,
                threshold_sigma=cfg.boxcar_threshold,
                spatial_radius=cfg.nms_radius, time_radius=2, valid_mask=None,
                cube=cube,
                detect_negative=bool(getattr(cfg, "detect_negative", False)),
            )
            final_dets = filters.group_filter_across_widths(
                dets_by_w, times,
                spatial_radius=cfg.nms_radius,
                time_radius=8,
                policy="max_snr",
                max_per_time_group=1,
                ny_nx=(cube.shape[1], cube.shape[2]),
                cube=cube
            )
        if nt_core is not None and 0 < int(nt_core) < len(times):
            final_dets = [d for d in final_dets if int(d.get("t0_idx", 0)) < int(nt_core)]
        if len(final_dets) > 0:
            annotated = ducc_wcs.annotate_candidates_with_sky_coords(
                msname=cfg.msname, final_detections=final_dets,
                npix_x=cfg.npix_x, npix_y=cfg.npix_y,
                pixsize_x=cfg.pix_rad, pixsize_y=cfg.pix_rad,
                flip_u=True, flip_v=False, field_name=None
            )
            for cand in annotated:
                cand["scan_id"] = scan_id_str
                cand["dm"] = dm_val
                cand["pol"] = _cfg_pol_label(cfg)
                cand["origin_ms"] = os.path.basename(cfg.msname)
                if "ra_deg" not in cand and "ra_rad" in cand:
                    cand["ra_deg"] = float(np.degrees(cand["ra_rad"]))
                if "dec_deg" not in cand and "dec_rad" in cand:
                    cand["dec_deg"] = float(np.degrees(cand["dec_rad"]))

            # (RACS - PSRCAT) IPS AGN candidate clustering & suppression at DM > 0
            if dm_val == 0.0:
                dm0_box_cands = [dict(c) for c in annotated]
            elif cfg.filter_ips_agn and len(dm0_box_cands) > 0 and (racs_coords is not None):
                annotated = filters.filter_ips_agn_candidates(
                    annotated, dm0_box_cands, racs_coords, psrcat_coords,
                    ips_thresh=cfg.ips_snr_ratio_threshold,
                    ips_radius_arcsec=cfg.ips_match_radius_arcsec,
                )

            host_cube_fit = get_host_cube() if (is_gpu_cube and get_host_cube is not None) else cube
            if host_cube_fit is not None:
                allow_neg_box = bool(getattr(cfg, "detect_negative", False)) or (_cfg_pol_label(cfg) == "V")
                _refine_candidate_positions_from_image(
                    annotated,
                    frame_getter=lambda c: _boxcar_exemplar_frame(host_cube_fit, c),
                    wcs_full=_build_cfg_wcs_full(cfg),
                    spatial_size=50,
                    allow_negative=allow_neg_box,
                    method_label="boxcar",
                )

            t_box = candidates.candidates_to_astropy_table(annotated)
            candidates.save_candidates_table(
                t_box,
                csv_path=f"{box_root}_candidates.csv",
                vot_path=f"{box_root}_candidates.vot"
            )
    elif cfg.plot_cands_only:
        annotated = _load_plot_only_candidates(
            candidates_dir=candidates_dir,
            root_path=box_root,
            ms_base=ms_base,
            scan_suffix=scan_suffix,
            dm_suffix=dm_suffix,
            search_type="boxcar",
        )

    if len(annotated) > 0:
        host_cube_exp = get_host_cube() if (is_gpu_cube and get_host_cube is not None) else cube
        _export_boxcar_chunk_products(
            cfg=cfg,
            times=times,
            cube=host_cube_exp,
            annotated=annotated,
            box_root=box_root,
            chan_freq=chan_freq,
            vis_3d=vis_3d,
            wgt_3d=wgt_3d,
            uvw_3d=uvw_3d,
        )

    return annotated


def process_chunk_task(
    cfg: Config,
    ms_base: str,
    candidates_dir: str,
    start: int,
    end: int,
    scan_id_str: str = "",
    chunk_times: np.ndarray | None = None,
    preloaded_data: tuple | None = None,
    nt_core: int | None = None,
):
    """
    Worker task: load the chunk data from MS once (or reuse preloaded_data),
    loop over trial DMs in memory (using either CPU ducc0.wgridder or GPU/CPU
    direct half-plane rasterisation + C2R imaging), run variance and boxcar
    searches, and return per-chunk Welford aggregates.
    """
    dm_trials = cfg.dm_trials
    if not dm_trials:
        dm_trials = [float(cfg.current_dm)]

    if preloaded_data is not None:
        times, chan_freq, dt, vis_3d, wgt_3d, uvw_3d = preloaded_data
    else:
        times, chan_freq, dt, vis_3d, wgt_3d, uvw_3d = imaging.load_chunk_data(
            msname=cfg.msname, t_main=None,
            start_time_idx=start, end_time_idx=end,
            chunk_times=chunk_times,
            corr_mode=cfg.corr_mode, basis=cfg.basis, single_pol=cfg.single_pol,
            data_column=cfg.data_column,
            min_uv_distance_m=getattr(cfg, "min_uv_distance_m", None),
        )

    welford_by_dm = {}
    cube_dm0 = None
    scan_suffix = f"_scan_{scan_id_str}" if scan_id_str else ""
    eff_nt_core = (
        min(int(nt_core), len(times))
        if (nt_core is not None and int(nt_core) > 0)
        else len(times)
    )

    # Tracking candidates at DM=0 for (RACS - PSRCAT) IPS suppression
    dm0_var_cands = []
    dm0_box_cands = []
    racs_coords = None
    psrcat_coords = None
    if cfg.filter_ips_agn:
        center_c = SkyCoord(cfg.ra0_rad, cfg.dec0_rad, unit="rad", frame="icrs")
        psrcat_coords = catalogues.get_cached_psrcat_coords()
        racs_coords = catalogues.get_cached_racs_coords(center_coord=center_c, cone_radius_deg=3.0)

    # Ensure DM 0.0 is processed first if present, so Welford state is accumulated early
    sorted_dm_trials = list(dm_trials)
    if 0.0 in sorted_dm_trials:
        sorted_dm_trials.remove(0.0)
        sorted_dm_trials.insert(0, 0.0)

    engine_name = str(getattr(cfg, "engine", "wgridder")).strip().lower()
    device_name = str(getattr(cfg, "device", "cpu")).strip().lower()
    use_direct_raster = (engine_name == "direct_raster") or (device_name == "cuda")

    use_gpu_detection = False
    if use_direct_raster:
        from fastducc import gpu_raster, gpu_transient

        eff_dev = gpu_raster.resolve_device(device_name if device_name in ("cpu", "cuda", "auto") else "auto")
        use_gpu_detection = (eff_dev == "cuda")

        dm_cube_iter = gpu_transient.iter_chunk_dirty_cubes_direct_raster(
            vis_3d=vis_3d,
            wgt_3d=wgt_3d,
            uvw_3d=uvw_3d,
            chan_freq=chan_freq,
            dt=dt,
            dm_trials=sorted_dm_trials,
            npix_x=cfg.npix_x,
            npix_y=cfg.npix_y,
            pixsize_x=cfg.pix_rad,
            pixsize_y=cfg.pix_rad,
            dedisp_mode=getattr(cfg, "dedisp_mode", "subbanded"),
            nsubbands=cfg.nsubbands,
            collapse_channels=cfg.collapse_channels,
            exact_uvw=cfg.exact_uvw,
            raster_mode=getattr(cfg, "raster_mode", "wgridder"),
            epsilon=cfg.epsilon,
            do_wgridding=cfg.do_wgridding,
            min_valid_channels=cfg.min_valid_channels,
            min_uv_distance_m=getattr(cfg, "min_uv_distance_m", None),
            uv_threshold=getattr(cfg, "raster_uv_threshold", 0.0),
            pad_radius=getattr(cfg, "pad_radius", 6),
            c2r_batch_size=getattr(cfg, "c2r_batch_size", 256),
            device=eff_dev,
            nthreads=max(1, int(cfg.nthreads)) if int(cfg.nthreads) > 0 else 1,
            tolerance_samples=getattr(cfg, "dm_tol", 1.0),
            return_device=use_gpu_detection,
        )
    else:
        def _iter_wgridder_cubes():
            for dm_val in sorted_dm_trials:
                cube = imaging.grid_chunk_cube(
                    vis_3d=vis_3d,
                    wgt_3d=wgt_3d,
                    uvw_3d=uvw_3d,
                    chan_freq=chan_freq,
                    dt=dt,
                    npix_x=cfg.npix_x,
                    npix_y=cfg.npix_y,
                    pixsize_x=cfg.pix_rad,
                    pixsize_y=cfg.pix_rad,
                    epsilon=cfg.epsilon,
                    do_wgridding=cfg.do_wgridding,
                    nthreads=cfg.nthreads,
                    verbosity=cfg.verbosity,
                    dm=dm_val,
                    collapse_channels=cfg.collapse_channels,
                    nsubbands=cfg.nsubbands,
                    exact_uvw=cfg.exact_uvw,
                    min_valid_channels=cfg.min_valid_channels,
                    min_uv_distance_m=getattr(cfg, "min_uv_distance_m", None),
                )
                yield dm_val, cube

        dm_cube_iter = _iter_wgridder_cubes()

    for dm_val, cube in dm_cube_iter:

        is_search = cfg.is_dm_search or (dm_val != 0.0)
        dm_suffix = f"_dm{dm_val:06.2f}" if is_search else ""
        chunk_root = os.path.join(candidates_dir, f"{ms_base}{scan_suffix}{dm_suffix}_chunk_{start:06d}")

        host_cube_cache: list[np.ndarray | None] = [None if use_gpu_detection else cube]

        def _get_host_cube() -> np.ndarray:
            if host_cube_cache[0] is None:
                import cupy as cp

                host_cube_cache[0] = cp.asnumpy(cube)
            return host_cube_cache[0]

        # ---------------------------------------------------------------------
        # 1. Variance search: on each trial DM (if cfg.enable_var)
        #    Slice to [:eff_nt_core] so trailing chunk overlap halo is neither
        #    double-counted across chunks nor polluted by dedispersion edges.
        # ---------------------------------------------------------------------
        if cfg.enable_var:
            def _get_host_cube_core() -> np.ndarray:
                return _get_host_cube()[:eff_nt_core]

            welford_agg, var_cands = _process_variance_chunk_dm(
                cfg=cfg,
                times=times[:eff_nt_core],
                cube=cube[:eff_nt_core],
                dm_val=dm_val,
                chunk_root=chunk_root,
                scan_id_str=scan_id_str,
                candidates_dir=candidates_dir,
                ms_base=ms_base,
                scan_suffix=scan_suffix,
                dm_suffix=dm_suffix,
                racs_coords=racs_coords,
                psrcat_coords=psrcat_coords,
                dm0_var_cands=dm0_var_cands,
                chan_freq=chan_freq,
                vis_3d=vis_3d[:, :, :eff_nt_core],
                wgt_3d=wgt_3d[:, :, :eff_nt_core],
                uvw_3d=uvw_3d[:, :, :eff_nt_core],
                is_gpu_cube=use_gpu_detection,
                get_host_cube=_get_host_cube_core,
            )
            welford_by_dm[dm_val] = welford_agg
            if dm_val == 0.0:
                dm0_var_cands = var_cands

            if (dm_val == 0.0 or cube_dm0 is None) and cfg.save_full_var_lightcurves:
                cube_dm0 = _get_host_cube_core().copy()

        # ---------------------------------------------------------------------
        # 2. Boxcar search: applied to ALL DMs (if cfg.enable_boxcar)
        # ---------------------------------------------------------------------
        if cfg.enable_boxcar:
            box_cands = _process_boxcar_chunk_dm(
                cfg=cfg,
                times=times,
                cube=cube,
                dm_val=dm_val,
                chunk_root=chunk_root,
                scan_id_str=scan_id_str,
                candidates_dir=candidates_dir,
                ms_base=ms_base,
                scan_suffix=scan_suffix,
                dm_suffix=dm_suffix,
                racs_coords=racs_coords,
                psrcat_coords=psrcat_coords,
                dm0_box_cands=dm0_box_cands,
                chan_freq=chan_freq,
                vis_3d=vis_3d,
                wgt_3d=wgt_3d,
                uvw_3d=uvw_3d,
                is_gpu_cube=use_gpu_detection,
                get_host_cube=_get_host_cube,
                nt_core=eff_nt_core,
            )
            if dm_val == 0.0:
                dm0_box_cands = box_cands

        # Immediately free cube memory before next DM trial
        host_cube_cache[0] = None
        del cube

    # Free large chunk arrays
    del vis_3d, wgt_3d, uvw_3d

    if cfg.save_full_var_lightcurves:
        return times[:eff_nt_core], cube_dm0, welford_by_dm, scan_id_str
    else:
        return times[:eff_nt_core], None, welford_by_dm, scan_id_str
