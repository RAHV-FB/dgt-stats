"""Shared project paths and file-location helpers.

The data directory has four layers, each produced only from the ones before it:

``data/raw/<source>/``  source files byte for byte (and four extracts written by
                         ``scripts/fetch_ine.py`` and ``scripts/fetch_edm.py``), grouped by
                         publisher and listed with their SHA-256 in ``data/raw/manifest.csv``;
                         never edited
``data/staging/<source>/`` parsed copies with harmonised column names and types; raw values kept
``data/processed/``     validated tables at a documented unit of observation
``data/features/``      the model matrices, one row per observation, with id, target and group

Every layer but ``raw`` is rebuilt by the scripts and ignored by Git.
"""

import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
STAGING_DATA_DIR = DATA_DIR / "staging"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
FEATURES_DATA_DIR = DATA_DIR / "features"

# Raw files, grouped by the body that publishes them.
RAW_DGT_DIR = RAW_DATA_DIR / "dgt"
RAW_MICRODATA_DIR = RAW_DGT_DIR / "microdata"
RAW_TABLES_DIR = RAW_DGT_DIR / "tables"
RAW_CENSUS_DIR = RAW_DGT_DIR / "census"
RAW_REPORTS_DIR = RAW_DGT_DIR / "reports"
RAW_INE_DIR = RAW_DATA_DIR / "ine"
RAW_TRANSPORTES_DIR = RAW_DATA_DIR / "transportes"
RAW_CORES_DIR = RAW_DATA_DIR / "cores"
RAW_BARCELONA_DIR = RAW_DATA_DIR / "barcelona"
RAW_CATALONIA_DIR = RAW_DATA_DIR / "catalonia"
MANIFEST = RAW_DATA_DIR / "manifest.csv"

# The national DGT layer's staging files (formerly ``data/interim``).
DGT_STAGING_DIR = STAGING_DATA_DIR / "dgt"
STAGING_MICRODATA_DIR = DGT_STAGING_DIR / "microdata"
BARCELONA_STAGING_DIR = STAGING_DATA_DIR / "barcelona"
CATALONIA_STAGING_DIR = STAGING_DATA_DIR / "catalonia"

# The processed national crash table: one row per DGT injury crash, every year of
# ``MICRODATA_YEARS``.
DGT_PROCESSED_CRASHES = PROCESSED_DATA_DIR / "dgt_accidentes.parquet"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
# The same figures drawn for a phone's column (``plots.narrow``), which the site serves to phones.
NARROW_FIGURES_DIR = FIGURES_DIR / "narrow"
TABLES_DIR = REPORTS_DIR / "tables"


def _dated(directory: Path, pattern: str) -> list[tuple[int, Path]]:
    """The entries of ``directory`` whose whole name matches ``pattern``, a regular expression with
    one group, the year, as (year, path) pairs in year order."""
    found = ((re.fullmatch(pattern, path.name), path) for path in directory.iterdir())
    return sorted((int(match.group(1)), path) for match, path in found if match)


def _years(directory: Path, pattern: str) -> tuple[int, ...]:
    """The years the matching entries of ``directory`` name (:func:`_dated`). The kept raw files
    say which years the study covers, so a year is added by archiving its file, not by editing a
    list."""
    return tuple(year for year, _ in _dated(directory, pattern))


def _latest(directory: Path, pattern: str) -> Path:
    """The matching entry of ``directory`` with the latest year (:func:`_dated`): the current
    edition of a file whose editions replace one another."""
    found = _dated(directory, pattern)
    if not found:
        raise FileNotFoundError(f"no file matching {pattern!r} in {directory}")
    return found[-1][1]


DICTIONARY_PATH = RAW_MICRODATA_DIR / "diccionario.xlsx"
# The current edition of the yearbook series, 1993 to its year (``SERIES_YEAR``): each edition
# repeats every year.
SERIES_PATH = _latest(RAW_TABLES_DIR, r"series_historicas_(\d{4})\.xlsx")
SERIES_YEAR = _years(RAW_TABLES_DIR, r"series_historicas_(\d{4})\.xlsx")[-1]
CENSUS_TABLES_2025_PATH = RAW_CENSUS_DIR / "censo_tablas_2025.xlsx"
KM_MEAN_2022_PATH = RAW_DGT_DIR / "km_itv_2022" / "media_km_antiguedad_tipo_2022.xlsx"
POPULATION_PATH = RAW_INE_DIR / "ine_poblacion_provincias_edad_sexo.csv"
CORES_FUEL_PATH = RAW_CORES_DIR / "cores_consumos_pp.xlsx"
TOLL_TRAFFIC_PATH = RAW_TRANSPORTES_DIR / "peaje_trafico_total.xls"
# The current edition of the Ministry's road-traffic series ("Serie histórica" of the yearbook Los
# transportes y las infraestructuras, table 1.2.14), 2004 to its year.
ROAD_TRAFFIC_PATH = _latest(RAW_TRANSPORTES_DIR, r"carreteras_(\d{4})\.pdf")

# The years of DGT's crash microdata: one workbook per year.
MICRODATA_YEARS = _years(RAW_MICRODATA_DIR, r"accidentes_(\d{4})\.xlsx")
# The years of the driver census kept as text files. Each has two, its drivers by licence class
# (``census_raw_path``) and by age (``census_age_raw_path``), and the readers go over both.
CENSUS_YEARS = _years(RAW_CENSUS_DIR, r"censo_conductores_(\d{4})\.txt")
if CENSUS_YEARS != _years(RAW_CENSUS_DIR, r"censo_conductores_edad_(\d{4})\.txt"):
    raise ValueError(f"{RAW_CENSUS_DIR}: a year of the driver census lacks one of its text files")
# Years whose published census tables are kept, the ones the code reads: the class-by-age tables
# of 2014-2023 (``io_exposure.CENSUS_AGE_TABLE_YEARS``) and the 2025 tables by province and by age
# (``CENSUS_TABLES_2025_PATH``), which only check the text files. The 2024 workbook has only province
# tables and is not kept.
CENSUS_TABLE_YEARS = (*range(2014, 2024), 2025)
# Years whose statistical tables are published as one workbook per chapter (grupo_N); only the
# chapters the code reads are kept: 4 (drivers) and 6 (infractions).
TABLE_CHAPTER_YEARS = _years(RAW_TABLES_DIR / "chapters", r"(\d{4})")
TABLE_CHAPTERS = (4, 6)
# The years published as one workbook of statistical tables, from 2020.
TABLE_WORKBOOK_YEARS = _years(RAW_TABLES_DIR, r"tablas_estadisticas_(\d{4})\.xlsx")
TABLE_YEARS = tuple(sorted({*TABLE_CHAPTER_YEARS, *TABLE_WORKBOOK_YEARS}))
# DGT's kilometre releases kept, by the year each estimates (``km_itv_<year>/``). Each release is a
# separate estimation exercise (``risk_trends.KM_METHODS``).
KM_RELEASE_YEARS = _years(RAW_DGT_DIR, r"km_itv_(\d{4})")
# The editions of the EMEF working-day survey kept: one directory per year (``emef/<year>/``), with
# its respondent file, trip file and dictionary (``emef.variables`` reads each year's layout).
EMEF_YEARS = _years(RAW_DATA_DIR / "emef", r"(\d{4})")


def microdata_raw_path(year: int) -> Path:
    """Raw DGT crash workbook for one year."""
    return RAW_MICRODATA_DIR / f"accidentes_{year}.xlsx"


def microdata_staging_path(year: int) -> Path:
    """Harmonised Parquet file for one year of DGT crash microdata."""
    return STAGING_MICRODATA_DIR / f"accidentes_{year}.parquet"


def census_raw_path(year: int) -> Path:
    """Raw pipe-delimited driver census extract for one year."""
    return RAW_CENSUS_DIR / f"censo_conductores_{year}.txt"


def census_age_raw_path(year: int) -> Path:
    """Raw pipe-delimited driver census by province, sex and age band for one year."""
    return RAW_CENSUS_DIR / f"censo_conductores_edad_{year}.txt"


def census_tables_raw_path(year: int) -> Path:
    """Published driver-census tables workbook for one year (2014-2023 and 2025; the 2024 workbook
    is not kept)."""
    return RAW_CENSUS_DIR / f"censo_tablas_{year}.xlsx"


def km_raw_path(name: str, year: int) -> Path:
    """A table of DGT's kilometre release for ``year``, filed as ``km_itv_<year>/<name>_<year>``
    (``km_medios_tipo``: table 6 and the release year's fleet and kilometres by category;
    ``km_servicio``, ``km_edad_propietario``, ``km_comunidades``: by class of service, the owner's
    age and the owner's autonomous community; ``km_vehiculos_km``: table 5, vehicle-kilometres by
    category for every year the release covers)."""
    return RAW_DGT_DIR / f"km_itv_{year}" / f"{name}_{year}.xlsx"


def tables_raw_path(year: int, chapter: int | None = None) -> Path:
    """Published crash statistics workbook for one year.

    From 2020 the DGT publishes one workbook per year; 2014-2019 have one workbook per chapter
    (``grupo_4`` and ``grupo_6`` are kept), so ``chapter`` is required for those years. 2014 is the
    only year still in the legacy ``.xls`` format.
    """
    if year in TABLE_CHAPTER_YEARS:
        if chapter is None:
            raise ValueError(f"{year} tables are split by chapter; pass chapter=4 or 6")
        suffix = "xls" if year == 2014 else "xlsx"
        return RAW_TABLES_DIR / "chapters" / str(year) / f"grupo_{chapter}.{suffix}"
    return RAW_TABLES_DIR / f"tablas_estadisticas_{year}.xlsx"
