import csv
import hashlib

import pytest

from dgt_stats.paths import (
    CENSUS_TABLE_YEARS,
    CENSUS_YEARS,
    DATA_DIR,
    DICTIONARY_PATH,
    MANIFEST,
    MICRODATA_YEARS,
    POPULATION_PATH,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    REPORTS_DIR,
    TABLE_CHAPTER_YEARS,
    TABLE_CHAPTERS,
    TABLE_YEARS,
    census_age_raw_path,
    census_raw_path,
    census_tables_raw_path,
    microdata_raw_path,
    tables_raw_path,
)


def _manifest_rows() -> list[dict[str, str]]:
    with MANIFEST.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_project_directories_exist() -> None:
    assert (PROJECT_ROOT / "README.md").is_file()
    assert DATA_DIR.is_dir()
    assert REPORTS_DIR.is_dir()


def test_manifest_lists_every_raw_file() -> None:
    listed = {row["path"] for row in _manifest_rows()}
    on_disk = {
        str(path.relative_to(RAW_DATA_DIR))
        for path in RAW_DATA_DIR.rglob("*")
        if path.is_file() and path.name != "manifest.csv"
    }
    assert listed == on_disk


def test_manifest_sizes_match() -> None:
    for row in _manifest_rows():
        path = RAW_DATA_DIR / row["path"]
        assert path.stat().st_size == int(row["bytes"]), row["path"]


@pytest.mark.slow
def test_manifest_checksums_match() -> None:
    for row in _manifest_rows():
        digest = hashlib.sha256((RAW_DATA_DIR / row["path"]).read_bytes()).hexdigest()
        assert digest == row["sha256"], row["path"]


def test_expected_source_files_exist() -> None:
    assert DICTIONARY_PATH.is_file()
    for year in MICRODATA_YEARS:
        assert microdata_raw_path(year).is_file(), year
    for year in CENSUS_YEARS:
        assert census_raw_path(year).is_file(), year
        assert census_age_raw_path(year).is_file(), year
    for year in CENSUS_TABLE_YEARS:
        assert census_tables_raw_path(year).is_file(), year
    assert POPULATION_PATH.is_file(), POPULATION_PATH


def test_yearly_tables_exist_for_every_year() -> None:
    for year in TABLE_YEARS:
        if year in TABLE_CHAPTER_YEARS:
            for chapter in TABLE_CHAPTERS:
                assert tables_raw_path(year, chapter).is_file(), (year, chapter)
        else:
            assert tables_raw_path(year).is_file(), year


def test_chapter_years_require_a_chapter() -> None:
    with pytest.raises(ValueError):
        tables_raw_path(2016)
    assert tables_raw_path(2014, 4).suffix == ".xls"
    assert tables_raw_path(2015, 4).suffix == ".xlsx"
    assert tables_raw_path(2024, 4) == tables_raw_path(2024)


def test_the_manifest_records_the_update_date_the_cores_file_states() -> None:
    import pandas as pd

    path = RAW_DATA_DIR / "cores" / "cores_consumos_pp.xlsx"
    stated = {
        str(pd.read_excel(path, sheet_name=sheet, header=None, nrows=5).iat[3, 0])
        for sheet in ("Gasolinas", "Gasoleos")
    }
    row = next(r for r in _manifest_rows() if r["path"] == "cores/cores_consumos_pp.xlsx")
    assert len(stated) == 1
    assert stated.pop() in row["description"]


def test_the_manifest_records_the_dates_the_road_traffic_pdf_carries() -> None:
    import re

    from dgt_stats.paths import ROAD_TRAFFIC_PATH

    data = ROAD_TRAFFIC_PATH.read_bytes()
    created = {m.decode() for m in re.findall(rb"CreationDate\s*\(D:(\d{8})", data)}
    modified = max(m.decode() for m in re.findall(rb"ModDate\s*\(D:(\d{8})", data))
    path = str(ROAD_TRAFFIC_PATH.relative_to(RAW_DATA_DIR))
    row = next(r for r in _manifest_rows() if r["path"] == path)

    def dmy(stamp: str) -> str:
        return f"{stamp[6:8]}-{stamp[4:6]}-{stamp[:4]}"

    assert len(created) == 1
    assert f"creado el {dmy(created.pop())}" in row["description"]
    assert f"por última vez el {dmy(modified)}" in row["description"]


def test_manifest_descriptions_name_only_repository_files_that_exist() -> None:
    import re

    # A repository path, not the same letters inside a URL.
    pattern = r"(?<![\w/.:-])(?:docs|scripts|src|tests)/[\w./-]*\w"
    for row in _manifest_rows():
        for named in re.findall(pattern, row["description"]):
            assert (PROJECT_ROOT / named).exists(), (row["path"], named)


def test_the_manifest_records_each_files_original_name() -> None:
    """A file filed under a new name can be traced to what was downloaded: the last part of its
    URL names the file, or ``downloaded_as`` does where the URL ends in an archive, a portal's
    download link or nothing like a file name."""
    import re
    from urllib.parse import unquote, urlsplit

    for row in _manifest_rows():
        if row["downloaded_as"]:
            continue
        name = unquote(urlsplit(row["source_url"]).path.rsplit("/", 1)[-1])
        assert re.fullmatch(r"[^/]+\.(?:xlsx?|csv|txt|pdf|html)", name, flags=re.I), row["path"]


def test_the_census_years_are_those_of_the_text_files_kept() -> None:
    from dgt_stats import io_exposure
    from dgt_stats.paths import RAW_CENSUS_DIR

    for pattern in ("censo_conductores_[0-9]*.txt", "censo_conductores_edad_*.txt"):
        kept = sorted(int(path.stem[-4:]) for path in RAW_CENSUS_DIR.glob(pattern))
        assert list(CENSUS_YEARS) == kept, pattern
    # A year's file is read once its encoding is known; until then its reader says what is missing.
    assert set(io_exposure.CENSUS_AGE_ENCODINGS) == set(CENSUS_YEARS)
    with pytest.raises(ValueError, match="census by age 1999: its text encoding is not in"):
        io_exposure.read_census_age_year(1999)


def test_the_census_tables_kept_are_the_ones_the_code_reads() -> None:
    from dgt_stats import io_exposure
    from dgt_stats.paths import CENSUS_TABLES_2025_PATH, RAW_CENSUS_DIR

    read = {*io_exposure.CENSUS_AGE_TABLE_YEARS, int(CENSUS_TABLES_2025_PATH.stem[-4:])}
    assert set(CENSUS_TABLE_YEARS) == read
    kept = {int(path.stem[-4:]) for path in RAW_CENSUS_DIR.glob("censo_tablas_*.xlsx")}
    assert kept == read


def test_the_manifest_records_dgts_stated_dates_for_its_latest_files() -> None:
    """DGT's pages state a date of last update for each file; the manifest records those of the
    latest microdata, series, statistical tables and kilometre release (read on 17 December
    2026), and the methodology page reads them from it."""
    rows = {r["path"]: r["description"] for r in _manifest_rows()}
    stated = {
        "dgt/microdata/accidentes_2024.xlsx": "last updated 2025-11-05",
        "dgt/microdata/accidentes_2025.xlsx": "last updated 2026-10-21",
        "dgt/tables/series_historicas_2025.xlsx": "last updated 2026-12-03",
        "dgt/tables/tablas_estadisticas_2025.xlsx": "last updated 2026-12-03",
    }
    for path, date in stated.items():
        assert date in rows[path], path
    releases = [path for path in rows if path.startswith("dgt/km_itv_2025/")]
    assert len(releases) == 5
    for path in releases:
        assert "release last updated 2026-12-10" in rows[path], path
        assert "tables dated 2026-12-02" in rows[path], path
    # The earlier files carry no stated date: the methodology page dates them by download.
    for path, description in rows.items():
        if path.startswith("dgt/") and path not in stated and path not in releases:
            assert "last updated" not in description, path
