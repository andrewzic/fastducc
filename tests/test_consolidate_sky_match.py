import numpy as np

from fastducc.candidate_store import (
    CandidateHDF5Writer,
    CandidateStore,
    consolidate_candidate_h5,
)


def _make_trial_h5(path):
    """Create a trial NUFFT HDF5 with two spatially distant candidates in the same beam/DM."""
    freqs = np.linspace(0.5, 4.5, 16, dtype=np.float32)
    with CandidateHDF5Writer(
        path,
        method="nufft",
        freqs_hz=freqs,
        cutout_size=8,
        sbid="SB82436",
        field="LTR_1840-0516",
        beam="beam06",
        dm=230.90,
    ) as w:
        c0 = {
            "srcname": "J184225.6-040014.6",
            "ra_deg": 280.6068,
            "dec_deg": -4.0041,
            "snr": 90.95,
            "dm": 230.90,
            "period_s": 1.839673,
            "f_hz": 1.0 / 1.839673,
            "beam": "beam06",
        }
        c1 = {
            "srcname": "J184533.8-043443.8",
            "ra_deg": 281.3910,
            "dec_deg": -4.5788,
            "snr": 25.72,
            "dm": 230.90,
            "period_s": 0.486725,
            "f_hz": 1.0 / 0.486725,
            "beam": "beam06",
        }
        a0 = {"cutout": np.full((8, 8), 1.0, dtype=np.float32), "spectrum": np.ones(16, dtype=np.float32)}
        a1 = {"cutout": np.full((8, 8), 2.0, dtype=np.float32), "spectrum": np.full(16, 2.0, dtype=np.float32)}
        w.append_batch([c0, c1], [a0, a1])


def test_consolidate_matches_by_sky_position_not_unrelated_high_snr(tmp_path):
    trial_h5 = tmp_path / "cracoData.LTR_1840-0516.SB82436.beam06.calG7.uvsub_nufft_dm230.90_candidates.h5"
    _make_trial_h5(trial_h5)

    # Exemplar has slightly shifted cluster-mean srcname and a stale h5_index=0
    exemplars = [
        {
            "srcname": "J184534.1-043444.4",
            "ra_deg": 281.3921,
            "dec_deg": -4.5790,
            "max_snr_beam": "beam06",
            "best_dm": 230.90,
            "period_s": 0.486725,
            "products_h5": str(trial_h5),
            "h5_index": 0,
        },
        # Exemplar at a sky location not present in trial_h5 must NOT match c0
        {
            "srcname": "J185000.0-050000.0",
            "ra_deg": 282.5000,
            "dec_deg": -5.0000,
            "max_snr_beam": "beam06",
            "best_dm": 230.90,
            "period_s": 1.839673,
        },
    ]

    dest = tmp_path / "consolidated.h5"
    _, pairs = consolidate_candidate_h5([trial_h5], exemplars, dest, method="nufft", sky_tol_arcsec=60.0)
    assert pairs == [(0, 0)]

    with CandidateStore(dest) as store:
        assert store.n_candidates == 1
        rec = store[0]
        assert abs(rec.ra_deg - 281.3910) < 1e-4
        assert abs(rec.dec_deg - (-4.5788)) < 1e-4
        assert np.allclose(rec.cutout, 2.0)
