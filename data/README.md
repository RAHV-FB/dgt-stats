# Data directory

Data are organised by processing stage and, within the raw layer, by publisher. Source files are
never edited in place; every later layer is rebuilt by a script. What each dataset may be used
for, and what it may never be joined to, is in [`docs/DATA_CONTRACT.md`](../docs/DATA_CONTRACT.md).

## Layers

| Layer | Contents | Written by | In Git |
|---|---|---|---|
| `raw/<source>/` | source files byte for byte, apart from four extracts written by `scripts/fetch_ine.py` and `scripts/fetch_edm.py`, listed in `raw/manifest.csv` (path, size, SHA-256, source URL, description, date added and, where the URL does not end in it, the name a file was downloaded as) | download | yes |
| `staging/<source>/` | parsed files: harmonised column names and types, values unchanged | `scripts/ingest.py` (`staging/dgt`), `scripts/microdata.py build` (`staging/barcelona`, `staging/catalonia`) | no |
| `processed/` | validated tables at one documented unit of observation | `scripts/build_tables.py`, `scripts/microdata.py build`, `scripts/emef.py build` | no |
| `features/` | model matrices: id, target, grouping key, features and a provenance record | `scripts/microdata.py features` | no |

The raw sources:

| Folder | Publisher | Files |
|---|---|---|
| `raw/dgt/microdata/` | Dirección General de Tráfico | crash microdata 2016–2025 (one row per crash with victims) and code dictionary |
| `raw/dgt/tables/` | DGT | yearbook historical series 1993–2025 (the 2025 edition, which repeats and partly revises the earlier years); statistical tables as 2020–2025 workbooks plus the 2014–2019 chapters |
| `raw/dgt/tables/chapters/<year>/` | DGT | for 2014–2019 only the statistical tables of group 4 and group 6 |
| `raw/dgt/census/` | DGT | driver census by class and by age (text extracts 2023–2025) and published census tables 2014–2023 and 2025 (the 2024 workbook is not read, so it is not kept) |
| `raw/dgt/km_itv_2022/`, `raw/dgt/km_itv_2024/`, `raw/dgt/km_itv_2025/` | DGT | kilometre estimates from ITV inspections: the 2022 release by vehicle type and age, the 2024 release's table 6 (which the 2025 release must repeat), and the 2025 release's tables 5, 6 and 9 and its tables by class of service and owner's age |
| `raw/dgt/reports/` | DGT | the speed-factor thematic report (PDF) |
| `raw/ine/` | INE | residents by province, age and sex, and of Spain by single year of age and sex, 1 January 2002 to 1 January 2026 (extracts written by `scripts/fetch_ine.py`) |
| `raw/crtm/edm2018/` | Consorcio Regional de Transportes de Madrid (CRTM) | Madrid household travel survey 2018: respondents and car-driver trips (extracts written by `scripts/fetch_edm.py`; CRTM open-data licence, "Powered by CRTM") |
| `raw/transportes/` | Ministerio de Transportes | the road-traffic series 2004–2025 (vehicle-km by road type, table 1.2.14 of its yearbook Los transportes y las infraestructuras 2025), toll-motorway traffic, MOVILIA 2006–2007 |
| `raw/cores/` | CORES | monthly road fuel by product (CORES's legal notice requires its prior written authorisation to reproduce the file, which this project has not obtained) |
| `raw/idescat/` | Idescat | the release on the 2024 census and economic activity (employed people aged 65 and over in Catalonia) |
| `raw/catalonia/` | Servei Català de Trànsit | crashes with a death or serious injury, 2010–2023 (downloaded as `export.csv`; under its licence no one may try to reverse the anonymisation by adding data from other sources) |
| `raw/barcelona/2025/` | Ajuntament de Barcelona, Guàrdia Urbana | six crash tables for 2025 sharing `Numero_expedient` (downloaded as `download.csv` … `download(5).csv`) |
| `raw/emef/2024/emef_2024_executive_summary.pdf` | AMB, Institut Metròpoli | the EMEF 2024 executive summary: published figures that check the survey processing, the published distances the distance model is checked against, and the 2019–2024 universes and the 2024 sample, which the technical document also gives |
| `raw/emef/2025/emef_2025_executive_summary.pdf` | ATM, Institut Metròpoli, on omc.cat | the EMEF 2025 executive summary: published figures that check the 2025 processing (straight-line distances included), the 2025 sample and the dates of the 2025 fieldwork, re-calls included |
| `raw/emef/docs/` | IERMB (now Institut Metròpoli); Institut Metròpoli for the ATM | the EMEF methodology report 2003–2018 (universes, samples and sampling strata by year) and the survey's technical document of May 2026 (Table 1: every edition's universe and final sample, 2003–2025) |
| `raw/emef/<year>/` | Autoritat del Transport Metropolità (ATM), Idescat and Institut Metròpoli, published on the Observatori de la Mobilitat de Catalunya (omc.cat) | EMEF working-day mobility survey, public-use microdata 2014–2025: one trip file, one respondent file (published as `Individus` or, in 2018–2020 and 2023, `Opinió`) and one dictionary per year |

The EMEF files were downloaded from the survey's page on omc.cat and renamed
`emef_<year>_trips.csv`, `emef_<year>_persons.csv` and `emef_<year>_dictionary.xlsx`; each file of
2014–2024 is byte-identical to the file the page served on 7 October 2026, and each 2025 file, the
2025 executive summary and the technical document to a second download from omc.cat on
17 December 2026. Each original name is in `downloaded_as`. The survey's report on distances in
2021, from which the ratio of road to straight-line distance is typed, is not among them: its reuse
rights are unresolved, and its figures are the one exception to rule 1 of the data contract.

The regional files were renamed from their browser download names to names that say what they
hold; the original names are kept in the manifest's `downloaded_as` column. Each table is read
from a fixed file named in `src/dgt_stats/microdata/sources.py` and listed with its checksum in
the manifest. On reading, only the column names are normalised; every cell keeps its published
text.

## Building the layers

```bash
python scripts/ingest.py all          # raw/dgt -> staging/dgt, and the checks of DGT's files
python scripts/build_tables.py        # processed/dgt_accidentes.parquet: crashes + derived fields
python scripts/microdata.py build     # Catalonia and Barcelona: staging and processed tables
python scripts/microdata.py features  # the severity model's matrix, from the processed table
python scripts/emef.py build          # raw/emef -> processed/emef_persons and emef_trips
```

The first takes about four minutes in CI and the others under a minute each. Its checks are those of
`reports/tables/validation.csv`: DGT's files against DGT's published totals, against each other and
against the code dictionary.

The sources have separate roles ([`docs/DATA_CONTRACT.md`](../docs/DATA_CONTRACT.md)). DGT's files
are the national record, and its crash records are what the association analysis of severity is
fitted to; INE's residents are a denominator; the traffic and fuel series measure or stand in for
travel; the Catalan file is what the severity model is fitted to; the Barcelona files are the only
person-level crash records; and the EMEF and Madrid surveys give car-driving kilometres by age.
Records are never merged across sources.

| Output | Unit | Notes |
|---|---|---|
| `processed/dgt_accidentes.parquet` | one DGT crash with victims, 2016–2025 | outcome flags (fatal, serious, deaths, vulnerable road users' deaths), zone, road group, hour band, night and weekend added beside the codes |
| `processed/catalonia_severe_crashes.parquet` | one Catalan crash with a death or serious injury | surrogate `cat_crash_id`; all 58 source columns kept; parsed hour, posted speed limit only where signposted, unit-type flags |
| `processed/barcelona_accidents.parquet` | one Barcelona crash | crash table + accident type (one-to-one) + aggregated causes and person-role counts |
| `processed/barcelona_people.parquet` | one person record | raw victimisation kept; `serious_or_fatal` target with blanks and natural deaths left missing |
| `processed/barcelona_crash_*.parquet` | one crash | the mediate-cause and driver-cause aggregates on their own |
| `processed/emef_persons.parquet`, `processed/emef_trips.parquet` | one EMEF respondent; one trip | 2014–2025 harmonised across the editions, written only after every check of `emef/ingest.py` passes |
| `features/*.parquet` | one observation per model | each file has a `.json` provenance record beside it |

Existing outputs of the national layer are skipped unless `--force` is given; the microdata
staging files are rebuilt whenever a source file's SHA-256 changes. Tests that need a layer skip
themselves with a message until it has been built. In CI, where every layer has been built, such
a skip fails instead (`REQUIRE_DATA`, in `tests/conftest.py`).

## Notes on the national files

The driver-census text files use a pipe delimiter. The census-by-class files
(`censo_conductores_YYYY.txt`) carry five fields:

```text
COD_PROVINCIA | IND_SEXO | CLASE_PERMISO | DESC_ANTIG_PERMISO | NUM_CONDUCTORES
```

The 2025 file includes a UTF-8 byte-order mark, while the 2023 and 2024 files are ASCII. The
census-by-age files (`censo_conductores_edad_YYYY.txt`) carry twelve fields (`COD_PROVINCIA |
IND_SEXO | EDAD | NUM_PERMISOS | NUM_LICENCIAS | NUM_LICENCIAS_PERMISOS | NUM_PERMISOS_A …
NUM_PERMISOS_LVA`); their 2023 and 2024 files are ISO-8859-1 and the 2025 file is UTF-8 with a
byte-order mark, as encoded in `io_exposure.CENSUS_AGE_ENCODINGS`. Ingestion handles each encoding
and trims fixed-width padding from categorical values.

The files, their terms and their coding quirks are described in
[`docs/data_sources.md`](../docs/data_sources.md); the checks that run before any analysis are in
[`docs/methodology.md`](../docs/methodology.md).
