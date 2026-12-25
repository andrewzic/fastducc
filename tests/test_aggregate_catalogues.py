from astropy.table import Table

from fastducc.candidate_tools.aggregation import aggregate_beam_candidate_tables
from fastducc.catalogues import get_psrcat_csv_path


def test_aggregate_beam_candidate_tables_annotates_super_summary(tmp_path):
    """Super summary written by aggregate_beam_candidate_tables includes PSRCAT/RACS columns."""
    csv_path = tmp_path / "LTR_1840-0516.SB82436.beam05.20260222012218_boxcar_all.csv"
    tab = Table(
        {
            "srcname": ["J184226.0-040023.5", "J184000.0-050000.0"],
            "ra_deg": [280.6085, 280.0],
            "dec_deg": [-4.0065, -5.0],
            "ra_hms": ["18:42:26.0", "18:40:00.0"],
            "dec_dms": ["-04:00:23.5", "-05:00:00.0"],
            "snr": [20.5, 12.0],
            "dm": [192.4, 50.0],
            "time_center": [5278444493.5, 5278444500.0],
            "width_samples": [2, 4],
            "beam": ["beam05", "beam05"],
            "scan_id": ["20260222012218", "20260222012218"],
        }
    )
    tab.write(str(csv_path), format="csv", overwrite=True)

    racs_path = tmp_path / "racs_test.xml"
    Table(
        {
            "Name": ["RACS-MID1 J184000.0-050000"],
            "RA": [280.0005],
            "Dec": [-5.0005],
            "Total_flux": [15.2],
        }
    ).write(str(racs_path), format="votable", overwrite=True)

    out_dir = tmp_path / "out"
    aggregate_beam_candidate_tables(
        [str(csv_path)],
        kind="boxcar",
        out_dir=str(out_dir),
        psrcat_csv_path=get_psrcat_csv_path(),
        racs_vot_path=str(racs_path),
        match_radius_arcsec=40.0,
    )

    assert list(out_dir.glob("*.vot")) == []
    super_csvs = list(out_dir.glob("*_boxcar_super_summary.csv"))
    assert len(super_csvs) == 1
    super_tab = Table.read(str(super_csvs[0]), format="csv")
    assert "psrcat_match_name" in super_tab.colnames
    assert "racs_match_name" in super_tab.colnames
    assert str(super_tab["psrcat_match_name"][0]).strip() == "J1842-0359"
    assert str(super_tab["source_catalog"][0]).strip() == "PSRCAT"
    assert str(super_tab["racs_match_name"][1]).strip() == "RACS-MID1 J184000.0-050000"
    assert str(super_tab["source_catalog"][1]).strip() == "RACS"
