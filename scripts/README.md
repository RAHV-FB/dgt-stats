# Scripts

The command-line entry points. They run in this order, except that `analyse.py figures` runs after
`exposure_risk.py`. `fetch_ine.py`, `fetch_edm.py` and `build_fonts.py` stand outside the build. The
run times are CI's; the whole pipeline takes it about a quarter of an hour.

- `ingest.py {microdata,tables,exposure,reports,validate,all} [--years Y ...] [--force] [-v]`: DGT's
  files under `data/raw/` parsed into `data/staging/dgt/`, and the checks of them against DGT's
  published totals, each other and the code dictionary (`validation.csv`; about four minutes for
  `all`). The INE, fuel and traffic files are read from `data/raw/` by the steps that use them.
- `build_tables.py [--force]`: `data/staging/dgt/` to `data/processed/dgt_accidentes.parquet`
  (derived fields: outcome flags, zone, road group, hour band, night and weekend).
- `model.py`: the associations between recorded circumstances and crash severity in DGT's crash
  records, with their sensitivity fits, regime refits and holdout (`q3_*` tables; about four to
  five minutes).
- `analyse.py {tables,figures,all}`: the national result tables, including the crash explorer's
  table (`explore_dgt_crashes`; about a minute), and the SVG figures with their captions (under a
  minute). `tables` needs the staging and processed layers. `figures` draws the national charts
  from the same layers and reads the tables written by `ingest.py` (`missingness_by_year`),
  `model.py`, `microdata.py analyse`, `severity_model.py` and `exposure_risk.py`, so it runs after
  them.
- `microdata.py {build,quality,features,analyse,sources,all} [--force]`: the Catalan and Barcelona
  layers. `build` makes staging and processed tables from the raw files (`--force` rebuilds the
  staged ones), `quality` the data-quality checks, `features` the severity model's matrix and the
  tests of whether the Catalan file's recording follows the outcome (`ml_*`), `analyse` the
  descriptive tables, DGT's coding tables, the reconciliation of the Catalan file with DGT's counts
  and the monthly comparison of the Barcelona tables with DGT's records of the city
  (`bcn_vs_dgt_month`), and `sources` the comparison of how each source is recorded
  (`source_comparison`; the steps take under a minute together).
- `severity_model.py`: the Catalan penalised logistic model, its nested rolling-origin evaluation
  against a simple table, and the tests within Catalonia (`sev_*` tables; about three to four
  minutes).
- `emef.py {build,exposure,all}`: the EMEF survey from 2014, every edition under `data/raw/emef`,
  read and harmonised, and working-day car-driving distance by age (`emef_*` tables). Its checks
  against the published figures run as tests.
- `exposure_risk.py {barcelona,national,all}`: the exposure methods and car drivers involved
  per kilometre by driver age, with the ranges across assumptions (`risk_*` tables).
- `compare_reports.py`: after the pipeline, checks the rebuilt tables and figures against the
  committed ones: no file new or missing; in a table every number written whole in both copies
  identical, no fraction larger than a millionth in a column of whole numbers, and every other
  number within one part in a thousand; in a figure everything it prints identical and everything
  it draws within a point (CI runs it; documents are compared byte for byte).
  `--rebuilt-after FILE` also fails for every tracked generated file under `reports/` (`.csv`,
  `.svg`, `.json`) that is older than FILE, so a committed file the pipeline no longer rewrites is
  reported as "committed but not rebuilt"; CI touches FILE before the pipeline starts.
- `build_site.py`: `site/` and `docs/FINDINGS.md`, from the committed tables and figures and a few
  tracked raw files (the manifest, DGT's code dictionary, the INE population files, the
  toll-motorway series and the date in the CORES workbook).
- `fetch_ine.py [--table provinces|single_age [--from-file CSV]]`: rebuilds the committed INE
  population extracts in `data/raw/ine/`, or one of them, from an already downloaded copy if one is
  given.
- `fetch_edm.py [--from-dir DIR]`: rebuilds the committed extracts of the Madrid household travel
  survey 2018 in `data/raw/crtm/edm2018/` from the CRTM's workbooks.
- `build_fonts.py DIR`: cuts the committed font subsets (the site's Nunito Sans and the charts'
  STIX Two Text) from the open fonts in `DIR`, taken from the google/fonts repository, to the
  character set the site's stylesheet declares. Needed only to change the character set or update
  a font; it needs `fonttools` with Brotli.

Scripts are thin. Reusable logic is in `src/dgt_stats/` and covered by tests. The committed tables
were written with one BLAS thread (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and
`MKL_NUM_THREADS=1`), which fixes the order in which numbers are added; the last digits can still
differ between processors, within the limits of `compare_reports.py`.
