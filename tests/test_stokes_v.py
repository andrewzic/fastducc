"""Unit tests for Stokes V visibility collapse, signed boxcar detection, and path isolation."""

from __future__ import annotations

import numpy as np
import pytest

from fastducc import detection, filters, gpu_raster, imaging, ms_utils


class TestStokesVCollapse:
    def test_linear_basis_sign_and_weights(self):
        # IAU linear basis: XX = I+Q, XY = U+iV, YX = U-iV, YY = I-Q
        # => V = (-i/2) * (XY - YX)
        I_val, Q_val, U_val, V_val = 5.0 + 0.0j, 1.2 + 0.3j, -0.7 + 0.4j, 2.5 - 0.8j
        data = np.zeros((2, 3, 4), dtype=np.complex128)
        data[:, :, 0] = I_val + Q_val
        data[:, :, 1] = U_val + 1j * V_val
        data[:, :, 2] = U_val - 1j * V_val
        data[:, :, 3] = I_val - Q_val
        # Negative V on row 1
        data[1, :, 1] = U_val + 1j * (-V_val)
        data[1, :, 2] = U_val - 1j * (-V_val)

        wgt = np.full((2, 3, 4), 2.0, dtype=np.float64)
        wgt[0, 1, 1] = 3.0
        wgt[0, 1, 2] = 6.0

        labels = ["XX", "XY", "YX", "YY"]
        lbl2idx = {lab: i for i, lab in enumerate(labels)}

        vis, w_out = imaging._collapse_correlations(
            data, wgt, "stokesV", "linear", "XX", True, None, labels, lbl2idx
        )
        np.testing.assert_allclose(vis[0], V_val, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(vis[1], -V_val, rtol=1e-6, atol=1e-6)
        # Equal weights w=2 => 4 / (0.5 + 0.5) = 4.0
        np.testing.assert_allclose(w_out[0, 0], 4.0)
        # Unequal weights w1=3, w2=6 => 4 / (1/3 + 1/6) = 8.0
        np.testing.assert_allclose(w_out[0, 1], 8.0)

    def test_linear_basis_nonstandard_order_and_flagging(self):
        # Reordered correlations: YY, YX, XX, XY
        labels = ["YY", "YX", "XX", "XY"]
        lbl2idx = {lab: i for i, lab in enumerate(labels)}
        data = np.zeros((1, 3, 4), dtype=np.complex128)
        data[0, :, lbl2idx["XY"]] = 1.0 + 3.0j   # U=1, V=3
        data[0, :, lbl2idx["YX"]] = 1.0 - 3.0j
        wgt = np.ones((1, 3, 4), dtype=np.float64)
        # Flag XY in chan 1, YX in chan 2 — Stokes V must zero BOTH (no single-hand fallback)
        wgt[0, 1, lbl2idx["XY"]] = 0.0
        wgt[0, 2, lbl2idx["YX"]] = 0.0

        vis, w_out = imaging._collapse_correlations(
            data, wgt, "stokesV", "auto", "XX", True, None, labels, lbl2idx
        )
        np.testing.assert_allclose(vis[0, 0], 3.0 + 0.0j)
        np.testing.assert_allclose(w_out[0, 0], 2.0)
        assert vis[0, 1] == 0.0 and w_out[0, 1] == 0.0
        assert vis[0, 2] == 0.0 and w_out[0, 2] == 0.0

    def test_circular_basis_sign_and_flagging(self):
        # IAU circular basis: RR = I + V, LL = I - V => V = 0.5 * (RR - LL)
        labels = ["RR", "RL", "LR", "LL"]
        lbl2idx = {lab: i for i, lab in enumerate(labels)}
        data = np.zeros((2, 2, 4), dtype=np.complex128)
        data[0, :, 0] = 10.0 + 2.5   # RR = I + V
        data[0, :, 3] = 10.0 - 2.5   # LL = I - V
        data[1, :, 0] = 10.0 - 1.5   # negative V = -1.5
        data[1, :, 3] = 10.0 + 1.5
        wgt = np.full((2, 2, 4), 4.0, dtype=np.float64)
        wgt[1, 1, 3] = 0.0  # LL flagged -> must zero V

        vis, w_out = imaging._collapse_correlations(
            data, wgt, "stokesV", "circular", "RR", True, None, labels, lbl2idx
        )
        np.testing.assert_allclose(vis[0], 2.5 + 0.0j)
        np.testing.assert_allclose(vis[1, 0], -1.5 + 0.0j)
        assert vis[1, 1] == 0.0 and w_out[1, 1] == 0.0
        np.testing.assert_allclose(w_out[0, 0], 8.0)

    def test_missing_correlations_raises(self):
        data = np.ones((1, 2, 2), dtype=np.complex64)
        wgt = np.ones((1, 2, 2), dtype=np.float32)
        labels = ["XX", "YY"]
        lbl2idx = {"XX": 0, "YY": 1}
        with pytest.raises(ValueError, match="Stokes V|XY/YX"):
            imaging._collapse_correlations(
                data, wgt, "stokesV", "linear", "XX", True, None, labels, lbl2idx
            )

    def test_gpu_raster_cpu_staging_matches_imaging_collapse(self):
        rng = np.random.default_rng(42)
        nrow, nchan, ncorr = 8, 4, 4
        data = (rng.standard_normal((nrow, nchan, ncorr)) + 1j * rng.standard_normal((nrow, nchan, ncorr))).astype(np.complex64)
        wgt = rng.uniform(0.5, 5.0, size=(nrow, nchan, ncorr)).astype(np.float32)
        flags = np.zeros((nrow, nchan, ncorr), dtype=bool)
        flags[2, 1, 1] = True  # single cross-hand flagged
        uvw = rng.uniform(300.0, 1000.0, size=(nrow, 3)).astype(np.float64)
        bl_idx = np.arange(nrow, dtype=np.int32)
        t_rel = np.zeros(nrow, dtype=np.int32)

        for basis, labels in (("linear", ["XX", "XY", "YX", "YY"]), ("circular", ["RR", "RL", "LR", "LL"])):
            lbl2idx = {lab: i for i, lab in enumerate(labels)}
            vis_ref, wgt_ref = imaging._collapse_correlations(
                data, np.where(~flags, wgt, 0.0), "stokesV", basis, labels[0], True, None, labels, lbl2idx
            )
            assert vis_ref.dtype == np.complex64
            assert wgt_ref.dtype == np.float32
            vis_3d, wgt_3d, _ = gpu_raster.stage_ms_rows_cpu(
                bl_idx, t_rel, uvw, data, wgt, flags,
                nbl=nrow, nt_stage=1, corr_mode="stokesV", basis=basis,
                labels=labels, lbl2idx=lbl2idx,
            )
            np.testing.assert_allclose(vis_3d[:, :, 0], vis_ref, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(wgt_3d[:, :, 0], wgt_ref, rtol=1e-5, atol=1e-6)


class TestSignedBoxcarDetection:
    def test_detects_both_positive_and_negative_bursts(self):
        rng = np.random.default_rng(123)
        T, Ny, Nx = 20, 64, 64
        times = np.arange(T, dtype=np.float64) * 10.0
        cube = rng.normal(0.0, 1.0, size=(T, Ny, Nx)).astype(np.float64)
        # Inject +15 sigma burst at (15, 20), t=5 and -18 sigma burst at (45, 40), t=12
        cube[5, 15, 20] += 15.0
        cube[12, 45, 40] -= 18.0

        # Positive-only mode catches only +V burst
        dets_pos, snr_pos = detection.boxcar_search_time(
            times, cube, widths=[1], threshold_sigma=8.0,
            return_snr_cubes=True, use_local_threshold=False, detect_negative=False,
        )
        assert len(dets_pos) == 1
        assert (dets_pos[0]["y"], dets_pos[0]["x"]) == (15, 20)

        # Signed mode catches BOTH +V and -V bursts with positive snr magnitude and signed metadata
        dets_both, snr_both = detection.boxcar_search_time(
            times, cube, widths=[1], threshold_sigma=8.0,
            return_snr_cubes=True, use_local_threshold=False, detect_negative=True,
        )
        by_xy = {(d["y"], d["x"]): d for d in dets_both}
        assert (15, 20) in by_xy and (45, 40) in by_xy
        assert by_xy[(15, 20)]["pol_sign"] == 1
        assert by_xy[(15, 20)]["signed_snr"] > 8.0
        assert by_xy[(45, 40)]["pol_sign"] == -1
        assert by_xy[(45, 40)]["signed_snr"] < -8.0
        assert by_xy[(45, 40)]["snr"] == pytest.approx(abs(by_xy[(45, 40)]["signed_snr"]))

        # NMS preserves both signs and does not corrupt subsequent frames via -inf
        nms_by_w = filters.nms_snr_maps_per_width(
            snr_both, times, threshold_sigma=8.0, spatial_radius=4, time_radius=2,
            cube=cube, detect_negative=True,
        )
        final_dets = filters.group_filter_across_widths(
            nms_by_w, times, spatial_radius=4, time_radius=4, cube=cube,
        )
        final_xy = {(d["y"], d["x"]): d for d in final_dets}
        assert (15, 20) in final_xy and (45, 40) in final_xy
        assert final_xy[(15, 20)]["pol_sign"] == 1
        assert final_xy[(45, 40)]["pol_sign"] == -1
        assert final_xy[(45, 40)]["snr"] > 8.0


def test_derive_paths_custom_candidates_dir(tmp_path):
    ms_path = tmp_path / "scienceData.SB82418.beam00.uvsub.ms"
    ms_path.mkdir()
    custom_dir = tmp_path / "candidates_stokesV"
    ms_base, cand_dir, chunk_fn, all_root = ms_utils.derive_paths(str(ms_path), candidates_dir=str(custom_dir))
    assert ms_base == "scienceData.SB82418.beam00.uvsub"
    assert cand_dir == str(custom_dir.resolve())
    assert custom_dir.is_dir()
    assert chunk_fn(0).startswith(str(custom_dir.resolve()))
    assert all_root.startswith(str(custom_dir.resolve()))
