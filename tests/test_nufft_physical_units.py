# -*- coding: utf-8 -*-
"""
Unit tests validating physical flux/power normalisation (Jy/beam and Jy^2 beam^-2)
across fastducc spatial gridding, temporal tapering, NUFFT synthesis, post-Stage-4
deapodisation, and HDF5/FITS metadata export.

Convention tested (``single_sided_peak``):
  For a synthetic off-centre point source at sky offset ``(l0, m0)`` with pure
  sinusoidal flux modulation ``S(t) = A * cos(2 * pi * f0 * t + phi0)`` Jy
  (``0 < f0 < f_Nyq``):
    - Recovered deapodised peak amplitude is ``A`` Jy/beam.
    - Recovered deapodised single-bin Fourier power is ``A^2`` Jy^2 beam^-2
      (corresponding to two-sided per-sideband power ``(A/2)^2 = A^2 / 4``
      and single-sided RMS/Parseval power ``A^2 / 2``).
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from fastducc import constants
from fastducc.candidate_store import CandidateHDF5Writer, materialize_candidate_products_from_h5
from fastducc.gpu_c2r import (
    NUFFT_POWER_CONVENTION,
    NUFFT_POWER_UNIT,
    compute_nufft_physical_normalisation,
)
from fastducc.gpu_nufft import is_cuda_available, run_gpu_nufft_from_store
from fastducc.gpu_raster import (
    compute_raster_grid_geometry,
    dedisperse_and_rasterise_chunk_cpu,
    dedisperse_and_rasterise_chunk_gpu,
    dedisperse_and_rasterise_subband_cpu,
    dedisperse_and_rasterise_subband_gpu,
)
from fastducc.ragged import RaggedDGAStore, pack_chunk_to_ragged_csr

_PERIODICITY_SRC = Path(__file__).resolve().parents[2] / "lotrun_periodicity_nufft_phys_units" / "src"
if _PERIODICITY_SRC.is_dir() and str(_PERIODICITY_SRC) not in sys.path:
    sys.path.insert(0, str(_PERIODICITY_SRC))

_HAS_CUDA = is_cuda_available()


def _synthesise_offcentre_sinusoid_store(
    *,
    npix: int = 32,
    dx_pix: int = 6,
    dy_pix: int = -5,
    amp_jy: float = 2.5,
    phi0: float = 0.7,
    nt: int = 128,
    dt: float = 0.25,
    k0: int = 16,
    nbl: int = 48,
    nchan: int = 4,
    weight_scale: float = 1.0,
    unequal_weights: bool = True,
    grid_nu: int | None = None,
    nv: int | None = None,
    do_wgridding: bool = False,
    noise_jy: float = 0.0,
    seed: int = 123,
    device: str = "cpu",
):
    """
    Build a synthetic multi-baseline, multi-channel interferometric dataset with
    an off-centre sinusoidally modulated point source and rasterise it into a
    ``RaggedDGAStore`` (plus expected pixel coordinates and exact ``f0``).
    """
    rng = np.random.default_rng(seed)
    pixsize_arcsec = 30.0
    pix_rad = pixsize_arcsec / 206265.0
    freqs_hz = np.linspace(800e6, 950e6, nchan, dtype=np.float64)

    # Off-centre direction cosines matching fastducc/ducc0 sign convention (flip_v=True -> -v)
    l0 = float(dx_pix) * pix_rad
    m0 = float(dy_pix) * pix_rad
    n0_m1 = math.sqrt(max(0.0, 1.0 - l0 * l0 - m0 * m0)) - 1.0

    # Baseline coordinates in metres covering moderate UV plane
    u_m = rng.uniform(-600.0, 600.0, size=(nbl, 1))
    v_m = rng.uniform(-600.0, 600.0, size=(nbl, 1))
    w_m = rng.uniform(-40.0, 40.0, size=(nbl, 1)) if do_wgridding else np.zeros((nbl, 1), dtype=np.float64)
    uvw_3d = np.broadcast_to(
        np.stack([u_m, v_m, w_m], axis=1), (nbl, 3, nt)
    ).copy()

    times = np.arange(nt, dtype=np.float64) * dt
    f0 = float(k0) / (float(nt) * dt)
    flux_t = amp_jy * np.cos(2.0 * math.pi * f0 * times + phi0)

    # Exact interferometer visibility response V(bl, c, t) = S(t) * exp(-2*pi*i * (u*l0 + v_lam*m0 + w*(n0-1)))
    # matching ducc0.wgridder.vis2dirty (which integrates with +2*pi*i).
    u_lam = u_m * (freqs_hz[None, :] / constants.c)
    v_lam = (-v_m) * (freqs_hz[None, :] / constants.c)
    w_lam = w_m * (freqs_hz[None, :] / constants.c)
    phase = -2.0 * math.pi * (u_lam * l0 + v_lam * m0 + w_lam * n0_m1)
    spatial_resp = np.exp(1j * phase).astype(np.complex64)

    vis_3d = (spatial_resp[:, :, None] * flux_t[None, None, :].astype(np.float32)).astype(np.complex64)
    if noise_jy > 0.0:
        noise = (
            rng.normal(0.0, noise_jy, size=vis_3d.shape)
            + 1j * rng.normal(0.0, noise_jy, size=vis_3d.shape)
        ).astype(np.complex64)
        vis_3d = vis_3d + noise

    if unequal_weights:
        wgt_3d = (rng.uniform(0.5, 3.0, size=(nbl, nchan, nt)) * float(weight_scale)).astype(np.float32)
    else:
        wgt_3d = np.full((nbl, nchan, nt), float(weight_scale), dtype=np.float32)

    geom = compute_raster_grid_geometry(
        npix_x=npix,
        npix_y=npix,
        pix_rad=pix_rad,
        grid_nu=grid_nu,
        nv=nv,
        mode="wgridder",
        epsilon=1e-5,
        do_wgridding=do_wgridding,
    )
    eff_grid_nu = int(geom["grid_nu"])
    eff_nv = int(geom["nv"])
    u_half = int(geom["u_half"])

    raster_kw = dict(
        vis_3d=vis_3d,
        wgt_3d=wgt_3d,
        uvw_3d=uvw_3d,
        freqs_hz=freqs_hz,
        nt_out=nt,
        dm=0.0,
        dt=dt,
        npix_x=npix,
        npix_y=npix,
        pix_rad=pix_rad,
        grid_nu=eff_grid_nu,
        nv=eff_nv,
        mode="wgridder",
        epsilon=1e-5,
        do_wgridding=do_wgridding,
        flip_v=True,
        min_valid_channels=1,
        uv_threshold=0.0,
        return_sparse=False,
    )
    if device == "cuda":
        dense_uv = dedisperse_and_rasterise_chunk_gpu(**raster_kw, return_host=True)
    else:
        dense_uv = dedisperse_and_rasterise_chunk_cpu(**raster_kw)

    # Convert dense (nt, nv, u_half) -> sparse (M_all, nt) -> RaggedDGAStore
    dense_mt = np.ascontiguousarray(dense_uv.reshape(nt, eff_nv * u_half).T)
    c_idx, c_cnt, f_vis, f_times = pack_chunk_to_ragged_csr(dense_mt, times, threshold=0.0, device="cpu")
    cell_offsets = np.zeros(c_idx.size + 1, dtype=np.uint64)
    np.cumsum(c_cnt.astype(np.uint64), out=cell_offsets[1:])
    v_coords, u_coords = np.divmod(c_idx.astype(np.int64), u_half)
    cell_uv = np.column_stack([v_coords, u_coords]).astype(np.int32)

    snap_w = np.sum(wgt_3d, axis=(0, 1), dtype=np.float64)
    attrs = {
        "format": "ragged_csr",
        "raster_mode": "wgridder",
        "do_wgridding": bool(do_wgridding),
        "epsilon": 1e-5,
        "tsamp": float(dt),
        "t0": 0.0,
        "npix_x": int(npix),
        "npix_y": int(npix),
        "nv": int(eff_nv),
        "nu": int(u_half),
        "grid_nu": int(eff_grid_nu),
        "total_planes": int(nt),
        "n_valid_times": int(nt),
        "wsum_total": float(np.sum(snap_w)),
        "wsum_mean": float(np.mean(snap_w)),
    }
    store_dict = {
        "cell_offsets": cell_offsets,
        "cell_uv": cell_uv,
        "vis_data": f_vis,
        "vis_times": f_times,
        "attrs": attrs,
    }
    return {
        "store": store_dict,
        "attrs": attrs,
        "x0": npix // 2 + dx_pix,
        "y0": npix // 2 + dy_pix,
        "f0": f0,
        "k0": k0,
        "amp_jy": amp_jy,
        "power_jy2": amp_jy * amp_jy,
        "nt": nt,
        "dt": dt,
        "npix": npix,
    }


def _make_wcs(npix: int, pixsize_arcsec: float = 30.0) -> WCS:
    w2 = WCS(naxis=2)
    w2.wcs.ctype = ["RA---SIN", "DEC--SIN"]
    w2.wcs.cunit = ["deg", "deg"]
    w2.wcs.crpix = [npix / 2.0 + 1.0, npix / 2.0 + 1.0]
    w2.wcs.crval = [180.0, -30.0]
    cdelt = pixsize_arcsec / 3600.0
    w2.wcs.cdelt = [-cdelt, cdelt]
    return w2


class TestNufftPhysicalUnitsFastducc(unittest.TestCase):
    """End-to-end physical amplitude & power normalisation tests in fastducc."""

    def _run_nufft(
        self,
        synth: dict,
        *,
        device: str = "cpu",
        taper_window: str = "none",
        nf_mult: int = 1,
        save_cube_path: str | None = None,
        extract_products: bool = True,
    ) -> dict:
        nt = synth["nt"]
        dt = synth["dt"]
        Nf = nt * int(nf_mult)
        df = 1.0 / (float(Nf) * dt)
        kmin = 2
        nkeep = Nf // 2 - kmin - 1
        fkeep = (kmin + np.arange(nkeep, dtype=np.float64)) * df
        fmin_hz = float(fkeep[0])
        fmax_hz = float(fkeep[-1])
        return run_gpu_nufft_from_store(
            synth["store"],
            Nf=Nf,
            df=df,
            kmin=kmin,
            nkeep=nkeep,
            fkeep=fkeep,
            fmin_hz=fmin_hz,
            fmax_hz=fmax_hz,
            uv_threshold=0.0,
            detrend_uv=False,
            uv_block_mad_thresh=0.0,
            threshold_sigma=4.0,
            nharm=1,
            use_local_threshold=False,
            spatial_estimator="clipped_rms",
            keep_top_k=10,
            save_cube_path=save_cube_path,
            cube_wcs=_make_wcs(synth["npix"]) if save_cube_path else None,
            extract_products=extract_products,
            cutout_size=8,
            save_fullframes=True,
            device=device,
            nthreads=1,
            inplace_preprocess=False,
            taper_window=taper_window,
            taper_mode="scan",
            taper_alpha=0.25,
            taper_min_samples=8,
        )

    def test_offcentre_sinusoid_exact_physical_amplitude_power_and_headers(self) -> None:
        """Verify exact A Jy/beam amplitude, A^2 Jy^2/beam^2 power, un-deapodised cube, and FITS headers."""
        synth = _synthesise_offcentre_sinusoid_store(
            npix=32, dx_pix=6, dy_pix=-5, amp_jy=2.5, nt=128, dt=0.25, k0=16, noise_jy=0.05
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            cube_path = os.path.join(tmpdir, "power_cube.fits")
            res = self._run_nufft(synth, device="cpu", save_cube_path=cube_path, extract_products=True)

            dets = res["detections"]
            self.assertGreater(len(dets), 0)
            top = dets[0]
            self.assertEqual((top["x"], top["y"]), (synth["x0"], synth["y0"]))
            self.assertAlmostEqual(top["f_hz"], synth["f0"], places=5)

            # Single-sided peak convention: amplitude == A, power == A^2
            self.assertAlmostEqual(top["peak_amp_jy"], synth["amp_jy"], delta=0.05)
            self.assertAlmostEqual(top["peak_power_jy2"], synth["power_jy2"], delta=0.20)
            self.assertAlmostEqual(top["harm_power_jy2"], top["peak_power_jy2"], places=5)
            self.assertEqual(top["power_unit"], NUFFT_POWER_UNIT)
            self.assertEqual(top["power_convention"], NUFFT_POWER_CONVENTION)
            # Off-centre source must have a non-trivial relative deapodisation gain (> 1)
            self.assertGreater(top["deapod_gain"], 1.05)

            # Extracted cutout, spectrum, and harmonic fullframe must match deapodised physical power
            arr0 = res["cand_arrays"][0]
            half_c = arr0["cut_on"].shape[0] // 2
            self.assertAlmostEqual(float(arr0["cut_on"][half_c, half_c]), top["peak_power_jy2"], places=4)
            self.assertAlmostEqual(float(arr0["spec_1d"][top["k_idx"]]), top["peak_power_jy2"], places=4)
            self.assertAlmostEqual(float(arr0["harm_img"][top["y"], top["x"]]), top["harm_power_jy2"], places=4)

            # Saved 3D cube must be un-deapodised (DEAPOD=False) with BUNIT='Jy2 beam-2' and metadata
            with fits.open(cube_path) as hdul:
                hdr = hdul[0].header
                cube_data = hdul[0].data
                self.assertEqual(hdr["BUNIT"], NUFFT_POWER_UNIT)
                self.assertEqual(hdr["PWRCONV"], NUFFT_POWER_CONVENTION)
                self.assertIs(hdr["DEAPOD"], False)
                self.assertEqual(int(hdr["NT_EFF"]), synth["nt"])
                self.assertAlmostEqual(float(hdr["TGAIN"]), float(synth["nt"]), places=4)
                self.assertEqual(hdr["TAPER"], "none")
                self.assertAlmostEqual(float(hdr["ENBW"]), 1.0, places=5)
                self.assertIn("SCALE", hdr)
                self.assertIn("WSUM", hdr)
                self.assertIn("SUMW", hdr)
                # Raw cube at off-centre pixel equals deapodised power / deapod_gain^2
                raw_cube_val = float(cube_data[top["k_idx"], top["y"], top["x"]])
                self.assertAlmostEqual(
                    raw_cube_val * (top["deapod_gain"] ** 2), top["peak_power_jy2"], delta=1e-3
                )

    def test_invariance_spatial_grid_padding_weights_taper_and_nf(self) -> None:
        """Recovered power must be invariant across 2x grid padding, baseline/weight scaling, tapers, and Nf."""
        base = _synthesise_offcentre_sinusoid_store(
            npix=32, dx_pix=5, dy_pix=-4, amp_jy=2.0, nt=128, dt=0.25, k0=16,
            nbl=40, nchan=4, weight_scale=1.0, noise_jy=0.0,
        )
        # (a) 2x larger padded spatial grid (nv, grid_nu)
        padded = _synthesise_offcentre_sinusoid_store(
            npix=32, dx_pix=5, dy_pix=-4, amp_jy=2.0, nt=128, dt=0.25, k0=16,
            nbl=40, nchan=4, weight_scale=1.0, grid_nu=128, nv=128, noise_jy=0.0,
        )
        # (b) 2x baselines, 2x channels, 100x weight scaling
        heavy_w = _synthesise_offcentre_sinusoid_store(
            npix=32, dx_pix=5, dy_pix=-4, amp_jy=2.0, nt=128, dt=0.25, k0=16,
            nbl=80, nchan=8, weight_scale=100.0, noise_jy=0.0,
        )

        res_base = self._run_nufft(base, device="cpu", taper_window="none", nf_mult=1)
        res_pad = self._run_nufft(padded, device="cpu", taper_window="none", nf_mult=1)
        res_w = self._run_nufft(heavy_w, device="cpu", taper_window="none", nf_mult=1)
        res_hann = self._run_nufft(base, device="cpu", taper_window="hann", nf_mult=1)
        res_tukey = self._run_nufft(base, device="cpu", taper_window="tukey", nf_mult=1)
        res_nf2 = self._run_nufft(base, device="cpu", taper_window="none", nf_mult=2)

        expected_p = 4.0  # A^2 = 2.0^2 Jy^2 beam^-2
        for label, r, nf_mult in (
            ("base", res_base, 1),
            ("2x_padded_grid", res_pad, 1),
            ("2x_bl_2x_chan_100x_wgt", res_w, 1),
            ("hann_taper", res_hann, 1),
            ("tukey_taper", res_tukey, 1),
            ("2x_Nf_padding", res_nf2, 2),
        ):
            self.assertGreater(len(r["detections"]), 0, f"No detections for {label}")
            top = r["detections"][0]
            self.assertEqual((top["x"], top["y"]), (base["x0"], base["y0"]), f"Wrong peak pixel for {label}")
            # Evaluate exact deapodised 1D power spectrum at the injected bin k0 * nf_mult (kmin=2)
            k_bin = base["k0"] * nf_mult - 2
            spec_val = float(r["cand_arrays"][0]["spec_1d"][k_bin])
            self.assertAlmostEqual(
                spec_val,
                expected_p,
                delta=0.08,
                msg=f"Power invariance failed at f0 for {label}: got {spec_val} vs {expected_p}",
            )
            self.assertAlmostEqual(
                math.sqrt(spec_val),
                2.0,
                delta=0.02,
                msg=f"Amplitude invariance failed at f0 for {label}: got {math.sqrt(spec_val)} vs 2.0",
            )
            if label not in ("hann_taper", "2x_Nf_padding"):
                self.assertAlmostEqual(top["f_hz"], base["f0"], places=5, msg=f"Wrong peak freq for {label}")
                self.assertAlmostEqual(top["peak_power_jy2"], expected_p, delta=0.08)
                self.assertAlmostEqual(top["peak_amp_jy"], 2.0, delta=0.02)

        # Verify two_sided convention yields exact 0.5x amplitude (0.25x power) relative to single_sided_peak
        n_1s = compute_nufft_physical_normalisation(
            nx=32, ny=32, nv=base["attrs"]["nv"], nu=base["attrs"]["nu"],
            vis_times=base["store"]["vis_times"], dt=base["dt"], attrs=base["attrs"],
            convention="single_sided_peak",
        )
        n_2s = compute_nufft_physical_normalisation(
            nx=32, ny=32, nv=base["attrs"]["nv"], nu=base["attrs"]["nu"],
            vis_times=base["store"]["vis_times"], dt=base["dt"], attrs=base["attrs"],
            convention="two_sided",
        )
        self.assertAlmostEqual(n_2s["scale"], 0.5 * n_1s["scale"], places=7)

    @unittest.skipUnless(_HAS_CUDA, "CUDA / CuPy unavailable on this host")
    def test_gpu_vs_cpu_physical_power_and_subband_parity(self) -> None:
        """Verify CPU vs GPU parity for physical power recovery (none & tukey taper) and subband weighting."""
        synth_cpu = _synthesise_offcentre_sinusoid_store(
            npix=32, dx_pix=6, dy_pix=-5, amp_jy=3.0, nt=128, dt=0.25, k0=16, noise_jy=0.05, device="cpu"
        )
        synth_gpu = _synthesise_offcentre_sinusoid_store(
            npix=32, dx_pix=6, dy_pix=-5, amp_jy=3.0, nt=128, dt=0.25, k0=16, noise_jy=0.05, device="cuda"
        )
        for win in ("none", "tukey"):
            r_cpu = self._run_nufft(synth_cpu, device="cpu", taper_window=win)
            r_gpu = self._run_nufft(synth_gpu, device="cuda", taper_window=win)
            t_cpu = r_cpu["detections"][0]
            t_gpu = r_gpu["detections"][0]
            self.assertEqual((t_cpu["x"], t_cpu["y"], t_cpu["k_idx"]), (t_gpu["x"], t_gpu["y"], t_gpu["k_idx"]))
            self.assertAlmostEqual(t_cpu["peak_power_jy2"], 9.0, delta=0.25)
            self.assertAlmostEqual(t_gpu["peak_power_jy2"], 9.0, delta=0.25)
            self.assertAlmostEqual(t_cpu["peak_power_jy2"], t_gpu["peak_power_jy2"], delta=0.05)
            self.assertAlmostEqual(t_cpu["snr"], t_gpu["snr"], delta=0.05)
            np.testing.assert_allclose(r_cpu["cand_arrays"][0]["cut_on"], r_gpu["cand_arrays"][0]["cut_on"], rtol=1e-2, atol=1e-2)

        # Verify CPU vs GPU Tier-1 subband rasterisation with unequal weights (snap_wsum fix)
        rng = np.random.default_rng(77)
        nbl, nchan, nt = 16, 8, 12
        vis_3d = (rng.normal(size=(nbl, nchan, nt)) + 1j * rng.normal(size=(nbl, nchan, nt))).astype(np.complex64)
        wgt_3d = rng.uniform(0.2, 5.0, size=(nbl, nchan, nt)).astype(np.float32)
        uvw_3d = rng.uniform(-300.0, 300.0, size=(nbl, 3, nt)).astype(np.float64)
        freqs_hz = np.linspace(800e6, 950e6, nchan, dtype=np.float64)
        flat_idx = np.arange(32 * 17, dtype=np.int64)
        sub_cpu = dedisperse_and_rasterise_subband_cpu(
            vis_3d, wgt_3d, uvw_3d, freqs_hz, n_subbands=2, nt_out=nt,
            npix_x=32, npix_y=32, pixsize_arcsec=30.0, grid_nu=32, nv=32,
            mode="wgridder", min_valid_channels=1, flat_indices=flat_idx, use_numba=True,
        )
        sub_np = dedisperse_and_rasterise_subband_cpu(
            vis_3d, wgt_3d, uvw_3d, freqs_hz, n_subbands=2, nt_out=nt,
            npix_x=32, npix_y=32, pixsize_arcsec=30.0, grid_nu=32, nv=32,
            mode="wgridder", min_valid_channels=1, flat_indices=flat_idx, use_numba=False,
        )
        sub_gpu = dedisperse_and_rasterise_subband_gpu(
            vis_3d, wgt_3d, uvw_3d, freqs_hz, n_subbands=2, nt_out=nt,
            npix_x=32, npix_y=32, pixsize_arcsec=30.0, grid_nu=32, nv=32,
            mode="wgridder", min_valid_channels=1, flat_indices=flat_idx, return_host=True,
        )
        np.testing.assert_allclose(sub_cpu, sub_gpu, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(sub_np, sub_gpu, rtol=1e-4, atol=1e-5)

    def test_hdf5_candidate_store_and_legacy_fits_export_units(self) -> None:
        """Verify HDF5 root attrs and exported FITS cutouts record physical units & norm metadata."""
        with tempfile.TemporaryDirectory() as tmpdir:
            h5_path = os.path.join(tmpdir, "test_nufft_candidates.h5")
            w2 = _make_wcs(32)
            freqs = np.linspace(0.5, 4.0, 16, dtype=np.float64)
            cand = {
                "srcname": "J1200-3000",
                "x": 20,
                "y": 11,
                "snr": 15.2,
                "dm": 12.5,
                "period_s": 0.5,
                "f_hz": 2.0,
                "nharm_used": 2,
                "k_idx": 6,
                "peak_power_jy2": 6.25,
                "peak_amp_jy": 2.5,
                "harm_power_jy2": 7.5,
                "deapod_gain": 1.15,
                "norm_scale": 0.0031,
                "n_valid_times": 128,
                "taper_window": "tukey",
                "taper_enbw": 1.07,
                "wsum_mean": 512.0,
                "wsum_total": 65536.0,
                "power_unit": NUFFT_POWER_UNIT,
                "power_convention": NUFFT_POWER_CONVENTION,
            }
            arr = {
                "cut_on": np.ones((8, 8), dtype=np.float32) * 6.25,
                "cut_off": np.ones((8, 8), dtype=np.float32) * 0.05,
                "spec_1d": np.ones(16, dtype=np.float32) * 0.1,
                "f_off_res": 2.5,
            }
            with CandidateHDF5Writer(
                h5_path,
                method="nufft",
                freqs_hz=freqs,
                cutout_size=8,
                npix_x=32,
                npix_y=32,
                wcs_full=w2,
                extra_attrs={"norm_scale": 0.0031, "taper_window": "tukey", "taper_enbw": 1.07},
            ) as w:
                w.append_batch([cand], [arr])

            exp_dir = os.path.join(tmpdir, "export")
            paths = materialize_candidate_products_from_h5(h5_path, 0, exp_dir)
            with fits.open(paths["cutout_fits"]) as hdul:
                hdr = hdul[0].header
                self.assertEqual(hdr["BUNIT"], NUFFT_POWER_UNIT)
                self.assertEqual(hdr["PWRCONV"], NUFFT_POWER_CONVENTION)
                self.assertIs(hdr["DEAPOD"], True)
                self.assertAlmostEqual(float(hdr["PEAKPWR"]), 6.25, places=4)
                self.assertAlmostEqual(float(hdr["PEAKAMP"]), 2.5, places=4)
                self.assertAlmostEqual(float(hdr["HARMPWR"]), 7.5, places=4)
                self.assertEqual(int(hdr["NT_EFF"]), 128)
                self.assertEqual(hdr["TAPER"], "tukey")


if __name__ == "__main__":
    unittest.main()
