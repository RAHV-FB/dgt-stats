# Reports

Result tables and figures, all committed. Each is rebuilt from the raw files and must match the
committed copy.

## Tables (`tables/`)

| Written by | Table families |
|---|---|
| `scripts/ingest.py validate` | `validation`, `missingness_by_year` |
| `scripts/model.py` | `q3_*` (associations with crash severity) |
| `scripts/analyse.py tables` | `risk_annual_panel`, `risk_index`, `risk_frequency_severity`, `risk_dispersion`, `risk_trend_reading`, `risk_trend_reading_backtest` and `risk_km_crosscheck` (the yearly rates and how far they stand from their trends), `longrun_*`, `season_*`, `drivers_*`, `q6_*` (vehicles), `speed_*`, `q9_*`, `factor_*`, `road_class_*`, `q2_*`, `q8_*` (2006), `explore_dgt_crashes` (the crash explorer) |
| `scripts/microdata.py` | `mq_*` (data quality), `ml_recording_artefacts` and `ml_recording_levels` (whether the Catalan file's recording follows the outcome), `cat_*` and `bcn_*` (descriptive), `gen_coding_by_region` and `dgt_audit_*` (DGT's coding), `source_comparison` |
| `scripts/severity_model.py` | `sev_*` (the Catalan model and its evaluation) |
| `scripts/emef.py` | `emef_*` (car-driving distance by age) |
| `scripts/exposure_risk.py` | the `risk_*` tables on drivers: `risk_national_*`, `risk_barcelona_*`, `risk_older_*`, `risk_sex_per_km*` and the others not named above; `risk_national_ranges` holds the ranges across assumptions |

The EMEF survey's dictionaries allow an estimate to be published only if it rests on at least 20
sample observations, and a table only if at least 60% of its cells do, and require a cell that may
not be published to be marked "..". The tables built from the survey meet the first two conditions
and depart from the third: a cell the rule withholds is left empty, so that its column stays
numeric, with the count of sample observations it would rest on beside it.

## Figures (`figures/`)

One SVG per figure, a narrow variant in `narrow/`, and `captions.json` and `titles.json`, which
record the source, period and metric of each figure. They are written by
`scripts/analyse.py figures`.

## Use

The site reads these files and, for coverage years, file dates and code labels, a few tracked raw
files (the manifest, DGT's dictionary, the INE population files, the toll-motorway series and the
date in the CORES workbook); it needs none of the data layers. `scripts/build_site.py` copies the
SVGs a page shows into `site/figures/` and the tables a page links into `site/tables/`, each with a
UTF-8 byte-order mark in front so that a spreadsheet reads its accented letters; the copies here
carry none. A page that links a missing table stops the build. Neither copy is committed. Every
committed table is read by a page, a figure, the findings document or a test.

The site's downloads page (`site/downloads.html`) describes every table a page links: what one row
is, which sources it is computed from, and what each column holds, with its unit, death window and
the kind of each interval. The descriptions are in `src/dgt_stats/dictionary.py`. The build records
the tables each page and each tool's data file reads, and stops if one of them is linked by no
page, if a linked table, or a column of one, has no description, if a description names a column
the table no longer has, or if a page shows a figure without linking the tables the figure is drawn
from (`dictionary.FIGURE_TABLES`). Every table a page or a tool takes its numbers from can
therefore be downloaded, and the result behind every figure from the page that shows it.

## Reuse

The tables are not covered by the code's MIT licence. They are the study's calculations from the
sources in `data/raw/`, and each may be reused on the terms of the sources it is computed from,
which the downloads page names for every table and sets out source by source. For every table that
page names CORES as a source of: Fuente CORES (www.cores.es), last updated 14 September 2026.
