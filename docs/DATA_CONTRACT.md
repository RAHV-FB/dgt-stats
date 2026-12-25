# Data contract

What the project may do with each dataset: its unit of observation, its key, what it may be joined
to, and what it may never be joined to. Code that breaks a rule here is a bug. The sources, their
coverage and their reuse terms are in [`data_sources.md`](data_sources.md); the reconciliation of
the national files against the published statistics is `reports/tables/validation.csv`.

## Rules for every dataset

1. **The data define the analysis.** Every result comes from rows and columns of files under
   `data/raw`. External publications may define a variable or a method; they never supply an
   observation, a coefficient, a missing variable or a join. The assumptions and settings of each
   analysis are typed in its code. They are choices of this study, not values from a document;
   [`methodology.md`](methodology.md) and the documents it names state the main ones. The values
   typed from documents are of three kinds:
   - **One exception to this rule**, the figures of the EMEF 2021 distance report. The report is not
     archived here because its reuse rights are unresolved, so a reader has to check the figures
     against the publisher's copy: *Anàlisi de les distàncies i velocitats en la mobilitat a l'àmbit
     Sistema Integrat de Mobilitat Metropolitana de Barcelona (SIMMB)*, Institut d'Estudis Regionals
     i Metropolitans de Barcelona, October 2022 ([PDF on omc.cat][emef-2021-report], SHA-256
     `e07a445f50ba8c71fb9e871c00ae1bb12ff0c186b29c4bc45cfd5d8c77de738c`). Its mean distances of a
     driving trip, 12.9 km by road and 8.9 km in a straight line (Taula 1, p. 10), give the ratio of
     1.45 that turns the survey's straight-line distances into road kilometres. It is a ratio of
     2021 means applied to every edition. It sets the level of nearly every kilometre taken from the
     survey: the share of DGT's kilometres that the survey's working days account for
     (`risk_coverage`) and the rates per kilometre inside Barcelona (`risk_barcelona_rates`) rest on
     it, and the ratios between ages hardly do. The two variants of the ranges that bound road
     distance by speed are set to the same 12.9 km mean. The report's other figures (Taula 1; Gràfic
     2, p. 18; p. 19; Taula 5, p. 26) only check the distance model. All of them are in
     `src/dgt_stats/emef/distance.py`.
   - **Figures from documents archived in `data/raw`**, which the tests check against those
     documents (`tests/test_emef.py`; the fieldwork dates, `tests/test_exposure_risk.py`): Idescat's
     count of employed people aged 65 and over (`emef/exposure.py`); the EMEF's yearly universes and
     final samples, from Table 1 of the survey's technical document of May 2026, which the
     respondent files must reproduce (`emef/variables.py`); the EMEF 2024 and 2025 executive
     summaries' published figures, which check the survey processing (`emef/ingest.py`), and the
     2024 summary's distances, which check the distance model (`emef/distance.py`); the EMEF's
     limits for publishing an estimate, 20 sample observations to a cell and 60% of a table's cells,
     from the dictionary of every edition (`emef/publication.py`); and the 2025 fieldwork dates,
     from the 2025 summary's technical sheet, which set the seasonal part of the kilometre-coverage
     ranges (`exposure_risk/coverage.py`).
   - **Definitions**, such as the public-holiday calendars that separate working days
     (`exposure_risk/calendar.py`, `exposure_risk/national.py`) and two facts about the deaths after
     the first 24 hours (`risk_trends.py`): the years in which DGT revised the percentages of the
     people admitted to hospital by which it estimated them, 1997 and 2001, from its yearbook of
     2001, and the year from which it has counted them, 2011, from annex II of its yearbook of 2014.
     The study takes the years, not the percentages.
2. **Raw files are immutable.** `data/raw/<source>/` holds files byte for byte, apart from four
   extracts written by `scripts/fetch_ine.py` and `scripts/fetch_edm.py`, each listed in
   `data/raw/manifest.csv` with its SHA-256 (checked by `tests/test_paths.py`). Only files the
   code reads, or a published document a check compares against, are kept. Cleaning writes new
   files in `data/staging`, `data/processed` and `data/features`; nothing is edited by hand.
3. **A join needs a real key.** Records are joined only on an identifier both tables carry.
   Datasets without a shared identifier meet only at an aggregation level both really have, with
   the definitions checked. Examples are Spain by month; Spain by year, alone or by type of road,
   type of vehicle, or age band and sex; a province by year, alone or by age band and sex; road type
   and year in Catalonia; the month in Barcelona city; and age group and sex where drivers are set
   against travel surveys. The result is a comparison of aggregates, never a record-level link.
4. **A denominator must match its numerator** in population, geography, scope and period. A
   national or provincial denominator is never attached to an individual crash or person.
5. **Frequency, severity and risk are different questions.** Counts answer frequency; shares of an
   outcome among recorded crashes answer severity; a rate per unit of exposure answers risk and
   needs a matching exposure denominator. The regional crash records carry no exposure of their own.
   One comparison supplies it from outside: the drivers involved in Barcelona's working-day crashes
   per kilometre that the EMEF puts inside the city, read as ratios between ages.
6. **Recorded is not caused.** A cause flag means the police recorded that cause for the crash.
7. **Missing is not "no".** Blank, `NA`, "Sense especificar" and "not recorded" stay as their own
   states unless the source's own structure proves what they mean. The severity models make one
   exception, each naming it in its note: a state too rare to estimate a term of its own is read as
   its field's reference level or, for the Catalan crash type, as "other".

## Layers

`data/raw` holds the source files; `data/staging`, `data/processed` and `data/features` are each
produced only from the layers before it by the scripts and are not tracked (the EMEF files go from
`data/raw` to `data/processed` directly). No source's records are merged into another's and there
is no master crash database.

## National datasets

**DGT crash microdata, 2016-2025 (`dgt/microdata/`).** Unit: one road crash with at least one
victim, Spain. One workbook a year, read from its first sheet: to 2024 `ACCIDENTES_YY` beside a
description sheet (a stale copy of 2022's in 2023 and 2024); in 2025 a single sheet named `Sheet1`
with the 73 columns of 2021-2024 (72 in 2016-2019, 74 in 2020). Key: (`ANYO`, `ID_ACCIDENTE`); the
identifier is a sequence that restarts every year and carries no information of its own. Records
identical in every other column exist (urban crashes have no coordinates), so a repeated record is
not by itself a duplicate. There are no person records: no driver age, sex, alcohol, drugs or speed.
The records count victims at 30 days and at 24 hours in separate columns: results use the 30-day
counts, and the 24-hour ones serve the comparisons with the two regional sources and the checks of
DGT's totals, recording and coding.
Allowed: the code dictionary by code; aggregation to a level that rule 3 allows and comparison with
other aggregates at the same level.
Forbidden: linking a crash to a Catalan or Barcelona record by date, place or counts; reading
deaths by road-user type as vehicle involvement.

**DGT yearbook series and statistical tables (`dgt/tables/`).** Unit: published aggregate cells.
Allowed: comparison and denominators at the published aggregation and scope. Forbidden:
disaggregating to crashes or people. From 2024 the series' `Bicicletas` column leaves out cyclists
that its `TOTAL` and TABLA 2.2 count, and in 2024 the `Bicicleta` column of TABLA 4.1.1.I holds more
than TABLA 2.2 counts, so cyclists are counted from the microdata or TABLA 2.2.

**DGT driver census (`dgt/census/`).** Unit: licence holders by province, sex, licence class or age
band, year; a year's census is the stock on 31 December, so it is the denominator of that year's
crashes. The published class-by-age tables and the text files both count each driver once, so the
holders by age and sex are read from the tables to 2023 and from the text files from 2024, and a
check compares the two in 2023 and 2025 (`validate.py`). Of the 2025 tables only the drivers by
province and by age are read, to check the text files; the tables' rows by class and year of issue,
which from 2021 count a driver once for each permit held, are read in no year. Denominator for
driver outcomes of the same sex, age band and year; not for passengers or pedestrians. The text file
by class and year of issue puts each driver under one class, which is not the highest held; DGT's
specification does not say which it is, and neither that class nor that year enters a result
([`data_sources.md`](data_sources.md)).

**DGT kilometre estimates (`dgt/km_itv_2022/`, `dgt/km_itv_2024/`, `dgt/km_itv_2025/`).**
Vehicle-kilometres from ITV odometer readings, by vehicle type, class of service, autonomous
community and the registered owner's age band. Valid in aggregate, not per vehicle. The owner's age
is not the driver's, so it is never the denominator of a rate by driver age. The years come from
four separate estimation exercises, for 2022, 2023, 2024 and 2025, whose vehicle-kilometres by
category and mean kilometres tables 5 and 6 of the 2025 release set side by side: the 2023 one
followed the approach of 2022, with the models refitted and some variables changed (DGT's 2023
report, pp. 4, 11 and 12); the 2024 one used a different method; and the 2025 one followed that
method but fitted its models to the 2025 inspections, with other variables in the model of every
vehicle type but cars (DGT's 2025 report, pp. 4, 12 and 14, cited for the method). So a change from
2022 or 2023 to 2024, or from 2024 to 2025, is never read as a change in travel; only 2022 and 2023
are compared. A year's kilometres are a rate for that year (each vehicle's annualised reading at its
inspections of the year, or a model's estimate) and are paired with crashes and licence holders of
the same year, nationally, by matching vehicle categories: table 5's vehicle-kilometres of a year go
with the vehicles in that year's crashes, its tractor units summed with heavy trucks and its vans
with light trucks as the crash tables' groups require, and each such row carries its exercise's
method. The build checks that table 5 repeats the vehicle-kilometres that the releases kept here
(2022, 2024 and 2025) give for their own years, and that table 6 repeats the 2024 release's mean
kilometres (`validate.py`, `km_table_5_release` and `km_table_6_release`). One exception is allowed
and labelled: the vehicle-type ratios by year hold the 2022 fleet and kilometres fixed for the
crashes of every year from 2020, and the page that shows them says that they assume each type's
share of the fleet and of travel did not change. The owner's community is never a geography of where
crashes happen.

**INE population (`ine/`).** Residents by province, five-year age group and sex, and of Spain by
single year of age (the file's overlapping "85 y más" and "100 y más" are never summed). Allowed:
rates per resident at province-year or Spain-year. Forbidden: attaching residents to crashes or
people.

**Traffic and fuel (`transportes/`, `cores/`).** Vehicle-kilometres by type of road (table 1.2.14
of the Ministry's yearbook *Los transportes y las infraestructuras*, its 2025 edition: State,
regional and provincial interurban networks only), toll-motorway traffic, monthly road fuel, and the
MOVILIA tables. The Ministry's 2025 figures are partly estimated: the regional and provincial
networks keep their 2024 lengths (table 1.2.14, note 1), and the traffic of the administrations that
sent no counts for 2025 is extrapolated (table 1.2.15, notes 3, 4, 5 and 7), so a rate on the 2025
kilometres is published as partly estimated. The editions of 2022 to 2024 did the same for their own
last year, and later editions repeat those totals. A traffic series is a denominator only for deaths
on the network it measures. National fuel is never the rate for interurban deaths: it appears beside
the measured kilometres only as a labelled check of the fuel proxy. Toll-motorway traffic is not a
denominator for all roads. MOVILIA counts trips, not kilometres, and does not separate drivers from
passengers.

**Travel surveys (`emef/`, `crtm/edm2018/`).** Unit: a respondent and the trips made on one
reference day (EMEF: a working day in the Barcelona area, 2014-2025; EDM2018: a day from Monday to
Thursday in the Community of Madrid, 2018), with the survey's expansion weight. Allowed: weighted
kilometres, trips and shares of residents by sex and age group, with intervals from the respondents
or households. The two surveys measure driving differently: the EMEF's kilometres are road
kilometres of every trip with a stage as car driver, and Madrid's the straight-line distances of the
trips whose main mode is car driving. Only shares and ratios between ages are therefore taken from
Madrid's. Forbidden: attaching respondents to crashes or people; publishing an EMEF estimate that
rests on fewer than 20 sample observations, or a table with fewer than 60% of its cells publishable
(a profile carried to Spain with such a cell is not computed at all). The EMEF's public files group
respondents at 65 and over, and they cannot be split: their kilometres are divided at 75 only with
an external ratio, the Madrid survey's (or another split stated as an assumption), which the central
average uses to put the 65+ group on Spain's older population and on which the conditional 65-74 and
75+ figures rest. The EMEF's straight-line distance itself, given from 2025 (not a distance by
road), only checks the distance model; every edition's kilometres are estimated from its bands
alike.

## Regional crash microdata

**Catalonia, 2010-2023 (`catalonia/`).** Servei Català de Trànsit export. Unit: one crash with at
least one death or serious injury. No source key (`cat_crash_id` is a surrogate). Slight-injury
crashes are absent, so the file supports severity among serious crashes, not how often crashes
happen. `C_VELOCITAT_VIA` is the road's speed limit, not a vehicle's speed, and a limit only where
`D_LIMIT_VELOCITAT` is "Senyal velocitat". `D_TIPUS_VIA` codes motorways and dual carriageways as
such almost only in 2013-2015, so road types are compared only within those years. Severity follows
the 24-hour definition. Allowed: aggregates by province and year with the DGT microdata and INE
residents, and by year and road type beside DGT's coding of the same crashes. Forbidden: matching
any Catalan row to a Barcelona or DGT record by date, hour, coordinates, street, municipality,
injury count or any fuzzy rule.

**Barcelona 2025 (`barcelona/2025/`).** Guàrdia Urbana, six tables sharing `Numero_expedient`
(spelt `Número_expedient` in the driver-cause file; only the column name is normalised), each
holding the same set of crash ids.

The crash and accident-type tables have one row per crash and merge one-to-one. The mediate-cause
and driver-cause tables have one row per recorded cause (or one blank row) and are aggregated to
one row per crash before joining. The people table stays person-level, with crash context joined
many-to-one. The vehicle table is staged and its rows counted; nothing else reads it.

Count cells leave zero blank. A cause flag says the cause was recorded; mediate causes have no
explicit "none", so `False` means not recorded. Driver causes have no person or vehicle key and
can never be attached to either. The vehicle table has more rows than reported vehicles and no
vehicle identifier, so counting vehicles and per-vehicle rates are out of scope. Allowed: monthly
totals beside DGT's records of the city (municipality `08019`), each source under its own
definitions; the drivers in working-day crashes, by age group, over the EMEF's working-day
kilometres inside the city, read as ratios between ages (`exposure_risk/barcelona.py`). Forbidden:
any record-level link to Catalonia or the DGT microdata; any rate per resident (no municipal
population denominator is held); any person-level use of the cause tables.

## Where sources meet

The sources meet as aggregates only, and no record is matched in any of these comparisons:

- DGT's national counts and licence holders, and the denominators that other bodies publish: INE's
  residents, CORES's road fuel and the Ministry's measured traffic (deaths per resident, per tonne
  of fuel and per measured kilometre; licence holders per resident);
- the Catalan file and the DGT microdata by province and year (2016-2023; counts compared, 24-hour
  definition validated) and by year and road type (each source in its own coding);
- the Catalan file per resident of the province, from INE (a rate per resident, not risk);
- the Barcelona crash and person tables and DGT's records of the city by month (each source's own
  definitions);
- the car drivers of the Barcelona person table and the EMEF's working-day kilometres inside the
  city, by age group (ratios between ages; separate evidence, not a check of the national ratios);
- DGT's car drivers in Spain and two regional surveys' working-day kilometres, by age group and sex
  (ratios between ages and between men and women, each with a range across assumptions);
- the EMEF's working-day kilometres, carried to Spain's residents, and DGT's car kilometres of the
  year (how much of that total they account for, `risk_coverage`). Two comparisons size how much
  more Spain drives per resident than the survey's area: the trips by car or motorcycle per resident
  of Spain and of the province of Barcelona (MOVILIA 2006), and the car kilometres per resident of
  Spain and of Catalonia (DGT's, by the owner's community);
- the EMEF's kilometres by age and MOVILIA's counts by the traveller's age, of the trips by car or
  motorcycle on a weekend day against a working day (2006) and of the car journeys of over 50 km
  (2007). In the ranges alone, they give other age mixes to the kilometres that the EMEF does not
  describe.

[emef-2021-report]: https://www.omc.cat/documents/662112/1025112/Informe_Dist%C3%A0ncies_EMEF21_octubre22.pdf/970a54c7-f15c-4c87-ae10-7716b3802bb0
