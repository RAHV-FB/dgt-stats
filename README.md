# Road safety in Spain

[![Checks](https://github.com/RAHV-FB/dgt-stats/actions/workflows/ci.yml/badge.svg)](https://github.com/RAHV-FB/dgt-stats/actions/workflows/ci.yml)

**Live site: <https://rahv-fb.github.io/dgt-stats/>** · [Findings](docs/FINDINGS.md) ·
[Reproduce](#reproduce) · [Methodology](docs/methodology.md)

A statistical study of road deaths and injuries in Spain, built only from published data. It asks
how road safety has changed since 1993 and how it differs between drivers, vehicles and roads once
each count of deaths or crashes is set against a measure of who could be on the road or how much
they travel. Every number is computed by the code in this repository from the files in
[`data/raw`](data/raw), a few values typed in from cited documents and the assumptions of each
analysis (see [Methodological rules](#methodological-rules)).

The numbers are in [`docs/FINDINGS.md`](docs/FINDINGS.md) and on the site, both generated from the
result tables.

## Research questions and conclusions

The questions are those of [`docs/FINDINGS.md`](docs/FINDINGS.md), in its order. No answer is
causal. The national data reconcile with the published totals of DGT, Spain's traffic authority,
nearly all exactly (question 11).

1. **How have road deaths changed since 1993?** They fell steeply until 2013 and, outside the
   pandemic years, have not been lower since; a rise is not statistically clear. A post-pandemic
   rise in risk is not established: how far deaths per tonne of fuel stand above their pre-pandemic
   trend depends on where the trend starts, projections made the same way before the pandemic were
   often as far off that many years ahead, and deaths per measured kilometre on interurban roads
   stayed within the range of their trend (the latest year's kilometres are partly estimated).
   [Long-run trends](https://rahv-fb.github.io/dgt-stats/long-run.html).
2. **Which roads are deadliest per kilometre driven?** Conventional roads, much more than motorways
   and dual carriageways (autovías). The comparison covers the interurban networks whose traffic is
   measured, so it says nothing of urban streets, roads through towns (DGT's urban crossings) and
   roads run by municipalities or other bodies.
   [Road types](https://rahv-fb.github.io/dgt-stats/long-run.html#road-types).
3. **When in the year are deaths highest?** In July, August and September, even per tonne of road
   fuel sold. Whether summer is riskier per kilometre is unknown: the monthly measures that stand in
   for traffic disagree about it.
   [Seasons](https://rahv-fb.github.io/dgt-stats/seasons.html).
4. **Did deaths fall when the 2006 points licence began?** Deaths fell around its introduction.
   Whether the fall lasted depends on the trend assumed before it. The series cannot attribute the
   fall to the licence: it is one national series with no comparison group, and the trends that fit
   it best place a fall of about as much in January 2004.
   [The 2006 points licence](https://rahv-fb.github.io/dgt-stats/policy.html).
5. **Which drivers are at higher risk?** Older car drivers are the most likely to die once in an
   injury crash (counted). Per kilometre, car drivers aged 18-29 are involved in injury crashes
   clearly more often than drivers aged 45-64. For drivers aged 30-44 and 75 and over that is only
   suggested: the lowest alternative tried has a sampling interval that reaches 1, no difference. At
   75 and over the estimate also rests on an assumed split of the older drivers' kilometres. All
   per-kilometre results rest on estimated distances. Male car drivers die more often than female
   ones per car-licence holder.
   [Drivers](https://rahv-fb.github.io/dgt-stats/drivers.html),
   [method](docs/DRIVER_AGE_EXPOSURE.md).
6. **Which vehicles are in the most fatal crashes?** Per kilometre, motorcycles, far more often than
   cars, on DGT's modelled kilometres. Per vehicle on the road, buses and heavy trucks.
   [Vehicles](https://rahv-fb.github.io/dgt-stats/vehicles.html).
7. **How do speed and the other recorded factors relate to deaths?** Crashes where the police
   recorded inappropriate speed are deadlier than others on the same kind of road, over 2016 to
   2023, the years that both DGT's speed report and its crash records cover. The association is open
   to recording bias.
   [Speed and other recorded factors](https://rahv-fb.github.io/dgt-stats/factors.html).
8. **What goes with a death in Spain's injury crashes?** The kind of crash and where it happens,
   much more than the weather or the light, in records that code some circumstances unevenly between
   regions and years.
   [Crash circumstances and fatal outcomes in Spain](https://rahv-fb.github.io/dgt-stats/severity.html).
9. **Which severe crashes in Catalonia were fatal?** More often those on interurban roads, those
   involving a heavy vehicle and, on interurban roads, head-on collisions. The Catalan file's fatal
   crashes equal DGT's crashes with a death within 24 hours in every province and year from 2016 to
   2023, the years both files cover. The severity model ranks crashes only modestly better than a
   simple table and was tested only within Catalonia.
   [Catalonia](https://rahv-fb.github.io/dgt-stats/catalonia.html),
   [Catalan crash severity model](https://rahv-fb.github.io/dgt-stats/severity-models.html),
   [`docs/SEVERITY_MODEL.md`](docs/SEVERITY_MODEL.md).
10. **Who is seriously hurt in Barcelona's crashes (2025)?** Pedestrians and motorcyclists far more
    often than car drivers, and people aged 75 and over more often than any other age group. These
    are shares of the people in crashes the city police attended, not rates per trip or kilometre.
    [Barcelona](https://rahv-fb.github.io/dgt-stats/barcelona.html).
11. **How far can the data be trusted?** As counts, well: every check against totals and codes DGT
    publishes passes, nearly all exactly and the rest to within about 1%, and so does every check
    that its yearbook series adds up (but for some cyclists from 2024) and its kilometre releases
    repeat one another. As measures of causes or of kilometres by age, only within the limits below.
    [Checks](https://rahv-fb.github.io/dgt-stats/data.html#checks),
    [coding breaks](https://rahv-fb.github.io/dgt-stats/data.html#coding-breaks).

The strength of each answer and its main limit are in [`docs/FINDINGS.md`](docs/FINDINGS.md).

Two tools let readers work with the tables: the
[driver risk comparison](https://rahv-fb.github.io/dgt-stats/driver-risk.html) and the
[crash statistics explorer](https://rahv-fb.github.io/dgt-stats/crash-explorer.html).

## Data sources

Each dataset keeps its own unit of observation and role (see
[`docs/data_sources.md`](docs/data_sources.md) and
[`docs/DATA_CONTRACT.md`](docs/DATA_CONTRACT.md)). No record is linked across sources and there is
no merged crash database.

| Data | Sources | Used for |
|---|---|---|
| **National** | DGT crash microdata, yearbook series and tables, driver census, kilometre estimates; INE residents; traffic and fuel series | trends, denominators and rates, province and year comparisons, the association analysis of crash severity |
| **Catalonia** | Servei Català de Trànsit, crashes with a death or serious injury, 2010-2023 | crash circumstances and the severity model |
| **Barcelona** | Guàrdia Urbana crash, person, vehicle and cause tables, 2025 | who is hurt, by road-user type; the city's monthly totals beside DGT's records; a separate comparison of involvement per kilometre by age |
| **Travel surveys** | EMEF working-day mobility survey of the Barcelona area, 2014-2025; Madrid household travel survey 2018; MOVILIA 2006 and 2007 | car-driving kilometres by driver age, the denominator of involvement per kilometre (the EMEF's three latest editions and Madrid's survey; MOVILIA enters only the coverage of the kilometres and the ranges across assumptions) |

## What the data cannot do

- The regional crash records carry no measure of travel, so the Catalan and Barcelona analyses
  describe severity among recorded crashes, not rates per journey or kilometre. The one exception
  is the working-day comparison of involvement per kilometre in Barcelona, which takes its
  kilometres from the EMEF.
- No crash file records vehicle speeds. The Catalan speed field is the road's posted limit.
- No national source measures kilometres by the driver's age or sex. They are estimated from two
  regional working-day surveys, the Barcelona area's (EMEF) and Madrid's (2018), whose age profiles
  are averaged and applied to Spain, so per-kilometre comparisons by age carry ranges across
  assumptions beside their sampling intervals.
- There are no person records nationally or in Catalonia. In Barcelona no key links a recorded
  cause to the driver or vehicle concerned.
- No record is linked between sources: they share no identifier.
- No result is a causal effect. A recorded factor is a police judgement or, for DGT's alcohol
  counts, a test result, not a measured cause.

## Methodological rules

- **The data define the analysis.** Every result comes from rows and columns of files under
  `data/raw`. External publications may define a variable or a method; they never supply an
  observation, a coefficient, a missing variable or a join. This is rule 1 of the
  [data contract](docs/DATA_CONTRACT.md), which gives the others.
- **One exception to this rule**, the figures of the EMEF 2021 distance report. The report is not
  archived here because its reuse rights are unresolved, so a reader has to check the figures
  against the publisher's copy: *Anàlisi de les distàncies i velocitats en la mobilitat a l'àmbit
  Sistema Integrat de Mobilitat Metropolitana de Barcelona (SIMMB)*, Institut d'Estudis Regionals i
  Metropolitans de Barcelona, October 2022 ([PDF on omc.cat][emef-2021-report], SHA-256
  `e07a445f50ba8c71fb9e871c00ae1bb12ff0c186b29c4bc45cfd5d8c77de738c`). Its mean distances of a
  driving trip, 12.9 km by road and 8.9 km in a straight line (Taula 1, p. 10), give the ratio of
  1.45 that turns the survey's straight-line distances into road kilometres. It is a ratio of 2021
  means applied to every edition. It sets the level of nearly every kilometre taken from the survey
  and hardly changes the ratios between ages. The 12.9 km mean also sets two of the variants in the
  ranges. The report's other figures (Taula 1; Gràfic 2, p. 18; p. 19; Taula 5, p. 26) only check
  the distance model.
- **Other values typed from documents** come from files archived in `data/raw`; the tests check them
  against those documents: Idescat's count of employed people aged 65 and over; the EMEF's yearly
  universes and samples, from its technical document of May 2026; the EMEF 2024 and 2025 executive
  summaries' published figures, which check the survey processing, and the 2024 summary's distances,
  which check the distance model; the EMEF's limits for publishing an estimate, from its
  dictionaries; and the 2025 fieldwork dates, which set the seasonal part of the kilometre-coverage
  ranges. Definitions are typed too: the public-holiday calendars that separate working days, the
  years in which DGT revised its estimates of the deaths after the first 24 hours (1997 and 2001),
  and the year from which it has counted them (2011).
- **Every rate names its denominator**, and the denominator is stated with what it misses.
- **The assumptions and settings of each analysis** are typed in its code too. They are choices of
  this study, not values from a document; [`docs/methodology.md`](docs/methodology.md) and the
  documents it names state the main ones.
- **The Catalan severity model is kept because it was tested.** It is compared with simple tables on
  later records it has not seen, and over all of them ranks fatal crashes better than they do. On
  roads through towns the crashes are too few to tell, and on urban streets they are too few to tell
  it from the table that also splits by heavy vehicle. The rule is this model's alone: the others
  describe trends, distances and associations, and [`docs/methodology.md`](docs/methodology.md)
  gives their checks. Negative results are reported.
- **Numbers on the site are computed** from the committed tables, and coverage years and file dates
  from the tracked raw files. Many qualitative claims are guarded by checks that stop the site build
  when the tables stop supporting them; not every sentence has such a check.

[`docs/methodology.md`](docs/methodology.md) summarises the methods. The notes on the site's
[methodology page](https://rahv-fb.github.io/dgt-stats/data.html) give each analysis in detail.

## Reproduce

```bash
git clone https://github.com/RAHV-FB/dgt-stats.git
cd dgt-stats
python -m venv .venv && source .venv/bin/activate
python -m pip install --require-hashes -r requirements.lock

# The raw files: the manifest lists every one, and each matches its checksum there
REQUIRE_DATA=1 pytest -m "slow or not slow" tests/test_paths.py

# Every data layer, table and figure, from the raw files (about a quarter of an hour in CI)
python scripts/ingest.py all          # data/raw -> data/staging/dgt, reconciliation checks (~4 min)
python scripts/build_tables.py        # data/processed/dgt_accidentes.parquet
python scripts/model.py               # associations in DGT crash records (~4-5 min)
python scripts/analyse.py tables      # national result tables, incl. the crash explorer's (~1 min)
python scripts/microdata.py build     # Catalonia and Barcelona: the five steps take under a minute
python scripts/microdata.py quality
python scripts/microdata.py features
python scripts/microdata.py analyse
python scripts/microdata.py sources
python scripts/severity_model.py      # Catalan severity model and its evaluation (~3-4 min)
python scripts/emef.py all            # EMEF survey: car-driving distance by age
python scripts/exposure_risk.py all   # involvement per km by driver age and the ranges (~1 min)
python scripts/analyse.py figures     # SVG figures and captions

# The rebuilt tables and figures against the committed ones, and every test on the rebuilt files
python scripts/compare_reports.py
REQUIRE_DATA=1 pytest -m "slow or not slow" \
  --deselect tests/test_findings.py::test_the_committed_document_is_the_build

# The pages and docs/FINDINGS.md against the committed ones. They are built from the committed
# tables, because a rebuild on another processor can differ in the last digits: the first command
# puts those back in place of yours
git checkout -- reports
python scripts/build_site.py
git status --short -- site docs/FINDINGS.md     # prints nothing when both are unchanged

# The built site in a browser (on Linux, playwright install --with-deps adds the system libraries)
python -m pip install --require-hashes -r requirements-browser.lock
python -m playwright install chromium
REQUIRE_BROWSER=1 pytest tests/test_site_browser.py tests/test_tools_browser.py
```

The block is for a POSIX shell. In PowerShell the environment is activated with
`.venv\Scripts\Activate.ps1`, and `$env:REQUIRE_DATA = "1"` sets a variable before the command that
needs it. The scripts that fit models set one BLAS thread themselves.

CI runs the same commands, the last two parts in a job of their own on a fresh checkout. It fails if
a raw file is not the one the manifest lists; if a committed document or page changes; if, in a
table, a number written whole in both copies changes, or a number in a column of whole numbers
(counts, years, codes) gains a fraction larger than a millionth; if any other number moves by more
than one part in a thousand; if a figure prints anything different or draws anything more than a
point from where it was; or if a test skips for want of a file the pipeline should have written.
`scripts/fetch_ine.py` and `scripts/fetch_edm.py` rebuild committed extracts and stand outside the
build. Details of each script are in [`scripts/README.md`](scripts/README.md).

## Layout

| Path | Contents |
|---|---|
| `src/dgt_stats/` | the package: readers, derived fields, rates, analyses, models and the site builder (`site/`) |
| `scripts/` | command-line entry points ([`scripts/README.md`](scripts/README.md)) |
| `data/raw/` | source files byte for byte, apart from four extracts written by `scripts/fetch_ine.py` and `scripts/fetch_edm.py`, listed with checksums in `data/raw/manifest.csv` ([`data/README.md`](data/README.md)) |
| `data/staging/`, `data/processed/`, `data/features/` | rebuilt layers, not committed |
| `reports/tables/`, `reports/figures/` | committed result tables and SVG figures ([`reports/README.md`](reports/README.md)) |
| `site/` | the static site, built from the committed tables and figures and a few tracked raw files |
| `docs/` | `FINDINGS.md` (generated), `methodology.md`, `data_sources.md`, `DATA_CONTRACT.md`, `DRIVER_AGE_EXPOSURE.md`, `SEVERITY_MODEL.md` |
| `tests/` | tests of the readers, the reconciliation, the analyses, these documents and the site |

## Licence and data reuse

The code is released under the [MIT licence](LICENSE), which allows commercial use. The licence
covers the code only: the code in `src/`, `scripts/` and `tests/`, and the site's scripts and
stylesheet. It does not cover the fonts (below), the data files under `data/raw/`, nor the results
the code computes from them: the result tables in `reports/tables/` (the site's CSV downloads), the
figures, and the tools' data files in `site/tools/`.

Each data file keeps the terms of the body that publishes it, listed by provider in
[`docs/data_sources.md`](docs/data_sources.md), and each file's source URL is in
`data/raw/manifest.csv`. Each result table may be reused on the terms of the sources it is computed
from. The site's [downloads page](https://rahv-fb.github.io/dgt-stats/downloads.html) names those
sources for every published table, sets out the conditions each one attaches, and says what every
column holds; it is built from `src/dgt_stats/dictionary.py`. The site build stops if a page or a
tool takes its numbers from a table that no page links, or if a linked table or column is not
described there.

- DGT's crash microdata are catalogued on datos.gob.es under its legal notice. DGT's other
  statistics carry no reuse licence of their own and are redistributed as public-sector information
  under Ley 37/2007 with the datos.gob.es conditions applied.
- INE population is CC BY 4.0.
- The Ministerio de Transportes' files are reused under its legal notice.
- CORES's legal notice allows its fuel statistics to be used if their meaning is not distorted,
  nothing suggests that CORES supports the conclusions, the date of last update is given and a
  source line in fixed words ends whatever uses them. It prohibits reproducing them without CORES's
  prior written authorisation, which this project has not obtained for the file in
  `data/raw/cores/`; the repository's owner may ask for it. The results above per tonne of road fuel
  are computed from them. Fuente CORES (www.cores.es), last updated 14 September 2026.
- The Catalan file is published on the Generalitat's open-data portal under the Llicència oberta
  d'ús d'informació - Catalunya, which allows derived works but not sublicensing: the file, and the
  data in the tables computed from it, stay under that licence. It requires data supplied anonymised
  to carry a prohibition: no one may try to reverse the anonymisation by adding data from other
  sources. The Barcelona files are on Open Data BCN under CC BY 4.0.
- The EMEF microdata and their dictionaries are on the Observatori de la Mobilitat de Catalunya.
  This project relies on the open-data clause of its legal notice, another section of which
  prohibits using or reproducing the website's contents without permission. The dictionaries allow
  an estimate to be published only if it rests on at least 20 sample observations, and a table only
  if at least 60% of its cells do, and require a cell that may not be published to be marked "..".
  Every published table built from the survey meets the first two conditions. The files depart from
  the third: a withheld cell is left empty, so that its column stays numeric, with the count of
  sample observations it would rest on beside it.
- Three documents on the survey from the same website, its methodology report 2003-2018, its
  technical document of May 2026 and its 2025 executive summary, carry no notice and name no rights
  holder. If Institut Metròpoli, which carries out the survey, kept the rights, the website's legal
  notice does not extend them to others. Whether the three may be redistributed here is therefore an
  open question, and this project has obtained no permission for them; the repository's owner may
  ask the ATM. No table reproduces them.
- The EMEF 2024 executive summary is kept unchanged under its CC BY-NC-ND 4.0 licence, and Idescat's
  census release under Idescat's legal notice.
- The Madrid household survey extracts are the CRTM's own data, reused and shared under the CRTM's
  open-data licence, which asks that the CRTM be cited as the source, saying whether the data are
  raw or processed, that "Powered by CRTM" be shown with a link to its website, and that the date of
  update and the reuse conditions be kept (the workbooks were last updated on 27 February 2020).
  The licence lets derived works that add value, such as the tables computed from the extracts,
  carry other terms.

Every published figure is an aggregate and nothing on the site identifies a person.

The fonts are not covered by the MIT licence. Nunito Sans and STIX Two Text, in
`src/dgt_stats/site/fonts` and `src/dgt_stats/fonts`, and the subsets of STIX Two Text embedded in
the SVG figures, are under the SIL Open Font License 1.1, whose text ships beside them. The font
files in those two folders are subsets of the open fonts in the google/fonts repository, cut by
`scripts/build_fonts.py`, which stands outside the build. Avenir Next is not distributed: pages ask
for it by name and use it where the reader's system has it.

## AI assistance

AI coding assistants were used during implementation, debugging, data-processing work and review.
The research questions, design, interpretation and responsibility are the author's.

---

An independent analysis by Russell Howard ([RAHV-FB](https://github.com/RAHV-FB)).

[emef-2021-report]: https://www.omc.cat/documents/662112/1025112/Informe_Dist%C3%A0ncies_EMEF21_octubre22.pdf/970a54c7-f15c-4c87-ae10-7716b3802bb0
