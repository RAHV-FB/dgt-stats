# Methodology

How the numbers on the site are made. The results themselves are in [`FINDINGS.md`](FINDINGS.md)
and on the site. What each dataset may be used for and joined to is in
[`DATA_CONTRACT.md`](DATA_CONTRACT.md). The files, their terms and their quirks are in
[`data_sources.md`](data_sources.md).

Most of the study is descriptive analysis of official data. Each count of deaths or crashes is
divided by a denominator that could contain it, and each analysis is compared with the other ways
the same data could have been read. The regional crash records add a severity model, which is kept
only because it did better than a simple table on later records it had not seen.

Rule 1 of the [data contract](DATA_CONTRACT.md) holds throughout. **The data define the analysis.**
Every result comes from rows and columns of files under `data/raw`. External publications may define
a variable or a method; they never supply an observation, a coefficient, a missing variable or a
join.

**One exception to this rule**, the figures of the EMEF 2021 distance report. The report is not
archived here because its reuse rights are unresolved, so a reader has to check the figures against
the publisher's copy: *Anàlisi de les distàncies i velocitats en la mobilitat a l'àmbit Sistema
Integrat de Mobilitat Metropolitana de Barcelona (SIMMB)*, Institut d'Estudis Regionals i
Metropolitans de Barcelona, October 2022 ([PDF on omc.cat][emef-2021-report], SHA-256
`e07a445f50ba8c71fb9e871c00ae1bb12ff0c186b29c4bc45cfd5d8c77de738c`). Its mean distances of a driving
trip, 12.9 km by road and 8.9 km in a straight line (Taula 1, p. 10), give the ratio of 1.45 that
turns the survey's straight-line distances into road kilometres. It is a ratio of 2021 means applied
to every edition. It sets the level of nearly every kilometre taken from the survey: the share of
DGT's kilometres that the survey's working days account for (`risk_coverage`) and the rates per
kilometre inside Barcelona (`risk_barcelona_rates`) rest on it, and the ratios between ages hardly
do. The two variants of the ranges that bound road distance by speed are set to the same 12.9 km
mean. The report's other figures (Taula 1; Gràfic 2, p. 18; p. 19; Taula 5, p. 26) only check the
distance model.

The other values typed from documents come from files archived in `data/raw`, and the tests check
them against those documents: Idescat's count of employed people aged 65 and over; the EMEF's yearly
universes and samples, from Table 1 of the survey's technical document of May 2026; the EMEF 2024
and 2025 executive summaries' published figures, which check the survey processing, and the 2024
summary's distances, which check the distance model; the EMEF's limits for publishing an estimate,
from its dictionaries; and the 2025 fieldwork dates, which set the seasonal part of the
kilometre-coverage ranges. Definitions are typed too: the public-holiday calendars that separate
working days, the years in which DGT revised its estimates of the deaths after the first 24 hours,
1997 and 2001, and the year from which it has counted them, 2011.

The assumptions and settings of each analysis are typed in its code too. They are choices of this
study, not values from a document. The sections below and the documents they name state the main
ones, such as how much of a working day's driving a weekend day or holiday is taken to carry
([`DRIVER_AGE_EXPOSURE.md`](DRIVER_AGE_EXPOSURE.md)).

## Units and records

| Source | Unit | Years | Used for |
|---|---|---|---|
| DGT crash microdata | injury crash | 2016-2025 | associations with severity, the crash explorer, deaths per measured kilometre by road class |
| DGT yearbook series | year, month or province totals | 1993-2025 | long-run trends, seasons, the 2006 licence, reference totals |
| DGT yearly statistical tables | aggregate cells | 2014-2025 | vehicles involved by type, driver deaths and involvements by age and vehicle |
| DGT kilometre estimates (ITV) | fleet and mean kilometres by vehicle type and age; vehicles and kilometres by category; vehicle-kilometres by category of every exercise (table 5) | 2022, 2025 (and the 2024 release's tables as checks); table 5: 2022-2025 | vehicle rates per kilometre (2022), and the ratios to cars on each year's own kilometres (2022-2025, compared from 2022 to 2023 only); the national car-kilometre total for driver age (2025); kilometres per tonne of fuel, compared from 2022 to 2023 only (the steps to 2024 and to 2025 cross changes of method). 2022 and 2023 share an approach, though the 2023 exercise refitted the models with some variables changed |
| DGT driver census | licence holders by province, sex and age | 2014-2025 | casualties per licence holder |
| DGT speed-factor report | year, factor, road type | 2014-2023 | speed and other recorded factors |
| INE population | residents by province, age and sex | 2002-2026 | rates per resident |
| CORES road fuel | month | 1996- | traffic denominator for long-run and seasonal risk |
| Toll-motorway traffic | month | 1990- | a traffic index shown beside deaths, never a denominator |
| Ministerio de Transportes, table 1.2.14 of the yearbook *Los transportes y las infraestructuras* | year, road type | 2004-2025 | measured interurban vehicle-kilometres |
| Servei Català de Trànsit | crash with a death or serious injury | 2010-2023 | Catalonia |
| Guàrdia Urbana | crash; person record | 2025 | Barcelona |
| EMEF (Barcelona area) | respondent; trip | 2014-2025 | car-driving kilometres by driver age (2023-2025 carried to Spain) |
| EDM2018 (Madrid region) | respondent; trip | 2018 | a second profile by driver age, and the split of driving at 75 |
| MOVILIA | published tables of trips | 2006, 2007 | the coverage of the kilometres and the ranges |

The DGT crash microdata have no vehicle or person rows, so no national result is estimated at the
driver, vehicle or victim level. Where the national pages speak of drivers, they use DGT's
aggregate yearly tables, which count drivers by age, sex, vehicle and recorded infraction but
cannot be linked to crashes. Person records exist only in the Barcelona files.

Raw files are never edited. They are listed in `data/raw/manifest.csv` with a SHA-256 checksum, the
source URL where one was recorded and, where the URL does not end in it, the name the file was
downloaded as. `ingest.py` parses DGT's files into typed tables (`data/staging/dgt/`); the INE
population, CORES fuel and Ministry traffic files are read from `data/raw/` where they are used.
`build_tables.py` adds derived fields (`data/processed/`), and `model.py`, `analyse.py` and the
other scripts write the result tables. `microdata.py` builds the Catalan and Barcelona layers. The
site reads the committed result tables and figures, and a few tracked raw files for coverage years,
file dates and code labels (the manifest, DGT's dictionary, the INE population files, the
toll-motorway series and the date in the CORES workbook). Every table a page or a tool takes its
numbers from is offered as a CSV file, and the site's downloads page says what each of its columns
holds, with its unit, its death window and the kind of each interval, and on what terms it may be
reused (`src/dgt_stats/dictionary.py`); the site build stops if a page or a tool reads a table that
no page links, if a linked table or column is not described there, or if a page shows a figure
without linking the tables it is drawn from.

## Reconciliation with DGT's published totals

No summary is published until the crash microdata, the yearbook tables and the driver census agree
with DGT's own totals, exactly or within the tolerances below (`validate.py`, enforced by
`tests/test_validate.py`). The checks compare:

- crashes, deaths, hospitalised and non-hospitalised people per year with the yearbook at 30 days,
  and deaths also at 24 hours, exactly;
- each year's crashes and deaths by province and by month with that year's tables, 2020-2025,
  exactly;
- deaths by means of transport in the yearly tables with the microdata, exactly, and the vehicles
  involved to within 0.1%: the microdata hold 48 fewer than table 2.3 in 2023 and 66 fewer in 2024
  (0.04% at most), and have no vehicle rows that could show which are missing;
- driver deaths in the yearly tables with the yearbook series, in both zones, exactly;
- that the yearbook series' columns of drivers and occupants by vehicle add up to their total, or
  fall short of it by exactly the cyclists that the 2025 edition's bicycle column leaves out from
  2024, which the check records;
- that the 2025 kilometre release repeats the 2024 release's mean kilometres unchanged, and that
  its table 5 repeats each release's own vehicle-kilometres for its year (the study holds no release
  of DGT's 2023 estimates, so that year's vehicle-kilometres rest on the 2025 release alone);
- the 2025 driver census text file with the published census table, in total and by province,
  exactly, and the 2023 and 2025 ones by age band with those years' tables, to within 1% of each
  band as long as a year's two totals are equal, as they are: the same drivers fall in slightly
  different bands, by at most 0.8% of one, and neither source says why;
- the drivers in table 6.1 with those in table 4.2, to within 1.5%, and 0.5% once the drivers of a
  vehicle of unknown type are left out. From 2016 table 6.1 counts up to 1.1% fewer; at least half
  of each gap is drivers of a vehicle of unknown type, and neither table says why. The blocks of
  table 6.1 that publish a total agree exactly;
- the speed report's own crashes and deaths with the microdata restricted to its provinces, exactly;
- that every code, the missing markers 999 and 998 included, is one that the dictionary lists for
  its field, except the island code 0, which the dictionary does not list and the study admits as
  undocumented (`codes.UNDOCUMENTED_CODES`);
- that, in every year, the island field names an island only in the Balearic and Canary provinces,
  and there only one of the crash's own province.

The tests also check, on the staging layer, that each crash has one identifier per year
(`tests/test_microdata.py`).

Some inputs have no separate total to check against, so their readers check them instead. The
kilometres by category and owner's age in the 2025 estimates must add up to the same release's
published totals, the monthly traffic series must be complete, each CORES subtotal must equal the
sum of its product columns, and the Ministry's annual kilometres by road type must add up to the
published total to within 5 million vehicle-kilometres, the amount by which the published 2009 row
falls short. Smaller sources are covered by unit tests of their internal totals.

Where two publications of the same quantity differ, one is kept for as long as it exists rather
than mixing them. Licence holders by age, and the holders of a car (B) licence among them, come from
the published class-by-age tables to 2023 and the text files from 2024. In the tables of 2015-2020
each row is one combination of licence classes held, and the car-licence holders are the rows whose
combination includes B or a class that requires it; in those of 2021-2023 they are the census total
less the row of drivers without a B permit (`Sin permiso grupo B`). 24-hour and 30-day deaths are
never combined. Provisional figures are not used.

## Definitions

- **Injury crash**: a crash on a public road in which at least one person is killed or injured. In
  DGT's definition an injured person who was not in hospital for more than 24 hours counts only if
  the health services attended them. **Fatal crash**: at least one death.
- **Death**: within 30 days of the crash, DGT's definition from the yearbook. The Catalan file
  counts deaths within 24 hours, which are fewer. DGT's microdata carry both counts: every result
  from them counts deaths at 30 days, and their 24-hour columns are read only to compare them with
  the Catalan and Barcelona files and to check their totals, recording and coding. The two are never
  mixed.
- **Hospital admission**: a person injured in a crash whom the police records count as admitted
  to hospital for more than 24 hours, counted at 30 days (DGT's *heridos hospitalizados*). It is
  not the seriously injured casualty of DGT's MAIS3+ definition, a person whose most severe injury
  scores 3 or more on the Abbreviated Injury Scale, which DGT derives from the diagnoses in the
  hospital discharge records ([DGT, *Las principales cifras de la siniestralidad vial 2025*, section
  6.1][dgt-2025-figures]).
  The study uses the police count only and takes no figure from the MAIS3+ series.
- **Serious crash**: at least one death or one person admitted to hospital for more than 24 hours.
- **Zone**: interurban road, or urban street and crossing. **Road group**: motorway, dual
  carriageway, conventional road, urban street, other, from DGT's road-type code.
- **Night** means the lighting was recorded as no natural light, not a clock hour. **Weekend**
  means Saturday, Sunday and Friday from 20:00.
- **Missing states** are kept apart: not specified, not applicable, a field's explicit unknown code,
  and an empty cell. Placeholders count as not observed, such as a kilometre post of 0, 1000 or 9999
  on a road with no name, so a year that swapped an empty cell for a placeholder does not read as
  better recording. The severity models merge the states too rare to estimate a term of their own:
  the regressions on DGT's records read one held by fewer than 500 crashes as its field's reference
  level, and the Catalan model reads the few values its crashes have as not specified as the
  reference level or as "other" ([`SEVERITY_MODEL.md`](SEVERITY_MODEL.md)).

## Rates and denominators

Every rate names its denominator and what it misses.

- **Residents** (INE): a population rate, not a risk. It ignores how much people travel. The deaths
  and admissions are those of everyone hurt on Spain's roads, visitors included, while the residents
  are Spain's population.
- **Licence holders** (DGT census): counts who may drive, not who does. Drivers with a licence
  differ by age and sex in how much they drive. The drivers counted in crashes include those with a
  foreign licence or none, who are not among the licence holders.
- **Vehicles** (DGT register and ITV): the circulating fleet, every vehicle with an inspection,
  insurance, change of owner, re-registration or fine on record in the previous ten years, so it
  can include vehicles no longer driven; mean kilometres by type come from inspections. Crash
  counts include foreign vehicles and the kilometres include Spanish vehicles' driving abroad, so
  the two sides do not cover quite the same vehicles; the two partly offset, and the direction of
  the net effect is unknown.
- **Road fuel sold** (CORES): covers every road, matching deaths on all roads. It is tonnes sold,
  not kilometres. It leaves out electric and gas vehicles and mixes freight with private travel,
  so deaths per tonne are a proxy rate and are labelled so. Deaths per tonne can also move with
  the mix of vehicles, not only with risk: in Spain, dearer fuel has gone with fewer car crashes
  and more motorcycle crashes, consistent with, but not proof of, a shift from cars to motorcycles
  ([Moreno-González and Labeaga, 2027](https://doi.org/10.1016/j.aap.2026.108895), who observed
  counts of crashes, not kilometres).
- **Measured kilometres** (Ministerio de Transportes): vehicle-kilometres on the state, regional
  and provincial interurban networks only. Urban streets and some interurban roads are outside
  them. Each recent year is partly estimated in the edition that first gives it: the regional and
  provincial lengths are the year before's, and the traffic of the administrations that sent no
  counts is estimated ([`data_sources.md`](data_sources.md)).
- **Kilometres by driver age**: not measured nationally. They are estimated from travel surveys
  (see the driver paragraph below).

Death rates are split where the data allow into how often crashes happen (frequency) and how
deadly they are once they happen (severity).

## Intervals

- Counts of deaths, crashes or involved drivers are treated as Poisson with a known denominator,
  and a rate against a counted denominator carries an exact 95% (Garwood) interval. Ratios of two
  rates carry a log-normal interval. The intervals of a year's occupant deaths by vehicle type (see
  the vehicles paragraph below) and of the ratio of deaths per kilometre between road types
  (`deaths_squared_sum` in `road_class_risk`) also allow for several deaths in one crash.
- Trends use quasi-Poisson models. The dispersion is estimated from year-to-year scatter and floored
  at 1, so a series that scatters less than chance does not get an interval narrower than Poisson
  noise.
- A 95% Wilson interval goes with the fatal share in the crash explorer, the Catalan table of fatal
  shares by circumstance, the Barcelona tables of shares by group and by cause, the observed fatal
  shares that the Catalan severity model is checked against, and the table that sets the crashes
  that model describes beside all the file's (`sev_population`). Shares that only describe a
  source's records, such as how often each factor is recorded, carry no interval; the trend of a
  factor's share within a run of comparable years has its own (`factor_trends`).
- Involvement per kilometre by driver age uses survey-based kilometres. Its interval comes from
  bootstrap replicates of both surveys (EMEF respondents within strata, Madrid households) crossed
  with draws of the crash counts. As the interval of an average of two surveys it is narrower than
  either survey's own, and it says nothing of how far either region stands for Spain. The two
  surveys' replicates are paired one to one for 18-29, 30-44 and 65 and over; for 65-74 and 75 and
  over, whose split at 75 also comes from the Madrid survey, every replicate of one survey is
  crossed with every replicate of the other.
- The ends of these intervals would move with another set of replicates. Each carries a Monte Carlo
  standard error, from 200 resamples of the replicates (a pigeonhole bootstrap where the two surveys
  are crossed; the `mc_se` columns). An end is read as lying above or below 1 only when it stands at
  least three such errors from 1; otherwise the interval is said to reach 1.
- A sampling interval is not a range across assumptions. Where the denominator rests on a choice
  (how far older drivers drive, how the survey regions stand for Spain), the results carry a range
  across the alternatives beside the interval, and the text reports the range.

## The analyses

**Long-run trends** ([Long-run trends](https://rahv-fb.github.io/dgt-stats/long-run.html),
`risk_trends.py`). A segmented log-linear (joinpoint) trend is fitted to 30-day deaths, 1993-2019,
in two forms: the count, and the count with road fuel as offset (from 1996). The number of turning
points is chosen by a quasi-likelihood information criterion, taking the simplest model within two
points of the best. Segment slopes are annual percentage changes. From 2020 each measure is
projected from its last segment with a 95% prediction interval, its range. The range allows for
the scatter of the segment's years and for the uncertainty of its slope, so it widens with the
distance from 2019, but not for the trend changing course, nor for the other trends that fit the
same years about as well and diverge when projected; intervals that keep such fits widen where
extrapolating makes them diverge
([Cho, Kim and Hazlett, 2026](https://doi.org/10.1017/pan.2026.10032)). How far ahead the range
can be read is measured instead (`risk_trends.long_run_projection_backtest`): each projection is
rebuilt from the data up to every earlier year that leaves room for a turning point and read from
one year ahead to as many as the latest year lies from 2019, and the ranges of a horizon hold if
they missed no more years than chance leaves a 95% range (an exact binomial test at 5%). At one
horizon each origin reads a different year, but neighbouring origins are fitted to nearly the same
years and consecutive years depart from a trend together, so their misses are correlated and the
test is approximate. Before the pandemic the ranges held one year ahead only, so beyond that a year
outside its range is not called unusual, only given its distance from the trend, beside how often
the rebuilt projections were at least as far off at the same horizon; a year inside its range would
be inside a wider one too. The rebuilt ranges carry the scatter of their own years and were mostly
wider than the published ones, so the year read as outside its range, one year ahead, is also set
against how far the rebuilt projections strayed (`risk_trends.as_far_off`,
`risk_trends.outside_ranges`). Because the choice of last segment moves the projection, the page
shows more than one. Interurban deaths are fitted the same way from 2008 against the
vehicle-kilometres the Ministry measures on interurban roads (`risk_trends.km_trend_check`), as a
check on road fuel as a measure of traffic; that series starts too late for a backtest of its own,
and its years are read only as inside their range. Admissions to hospital per tonne of fuel are also
set against their own 2013-2019 trend continued (`risk_trends.trend_reading`), with the scatter of
the count. Rebuilt over every earlier stretch of seven years (`risk_trends.trend_reading_backtest`),
such readings' own ranges missed few years, but admissions scattered far more around those
stretches' trends than over 2013-2019, so those ranges were far wider than the published one; read
against the published ranges instead, the same years would have missed more than chance allows
beyond one year ahead. The latest year is therefore read by its distance from the trend and by how
many rebuilt readings were at least as far off at the same horizon, not against its range.
The page also compares the latest year with 2019 under each denominator, and the types of road by
deaths per measured kilometre (`road_class.py`). The measured kilometres are those of the networks
of the State, the regions and the provincial councils, so the deaths and crashes on them are found
by the road's owner code and, in the four Catalan and the three Basque provinces, also by the road's
name, in every year (`dgt_coding.on_measured_network`, whose `NAME_RULES` hold one rule for each).
The Catalan records code the owner by the outcome (over 2016-2024, two thirds of their non-fatal
interurban crashes on numbered roads as on a municipality's or another body's road, against a fifth
of the fatal ones), and in 2025 they code nearly every crash on the State's roads as another body's,
keeping the State's code almost only for crashes with a death or a hospital admission, and most
deaths on the Generalitat's C- roads as a municipality's or another body's. The Basque records code
the same road's owner differently from year to year (the N- roads to a provincial council until 2020
and to another body from 2021), and the Ministry counts the Basque provincial councils' roads with
the regional networks. The share of interurban deaths outside the measured networks leaves out the
deaths of the records with placeholders for the crash's circumstances, most of which name no road,
and the shift it makes to the comparison must agree within a percentage point with the shift
computed without the Catalan and Basque provinces, where the owner code alone decides. The road
types and that share read the crashes on Barcelona's rondes that the 2025 records code as urban as
interurban, by one rule that reads the rondes' name. Inside the city the records name 281 crashes
on the rondes in 2025, none after October, against 574 in 2024, so the unnamed ones stay in towns:
the city's crashes the study reads as interurban fall from 719 in 2024 to 412, and those in DGT's
interurban zone to 136. Any Catalan crashes on urban crossings that the same records code as
interurban cannot be picked out, and the technical notes say so. A road the records do not name
keeps its owner code, and in 2025 they name no road for more Catalan interurban crashes than in any
year before: all 16 Catalan deaths the share counts outside the networks that year are on such
roads, and were they all on numbered roads, the share would be 6.1% rather than 7.3%, which would
move the 2025 comparison 0.7% higher rather than 0.7% lower, still inside the trend's range.
Deaths on urban crossings, where the roads of these networks run through a town, are in none of the
rates per measured kilometre: 20 to 34 a year on conventional roads in 2016-2025. The Ministry does
not say whether its kilometres include those stretches. If they do, counting the deaths would raise
the ratio of conventional roads to motorways and dual carriageways by 2.4% to 3.8%
(`road_class.crossing_crashes`).

**Seasons** ([Seasons](https://rahv-fb.github.io/dgt-stats/seasons.html), `seasonality.py`). Monthly
deaths are divided by the mean month of their own year and averaged over every year from 2014 to
the last year of the yearbook series except the pandemic years 2020 and 2021 (with the 2025
edition, 2014-2019 and 2022-2025). A pooled year without all twelve months of deaths and of each
traffic series stops the analysis rather than entering as part of a year. Month effects come from
quasi-Poisson models with year effects. Their 95% intervals are for each month alone, and like the
p-values use Student's t on the model's residual degrees of freedom; p-values adjusted by Holm's
method allow for the twelve months compared, and refits leaving out one year at a time, or pooling
every year from 2011, show how far the pattern rests on the years pooled. Deaths per tonne of road
fuel show whether the summer peak survives a traffic denominator. Fuel sold is not distance, and
monthly sales also move with when fuel is bought, so the page cannot say whether summer is riskier
per kilometre. The 2020 lockdown months are compared per day with the same months of 2017-2019, with
a 95% interval for the change in deaths per tonne of fuel and the change against other baselines.

**The 2006 points licence**
([The 2006 points licence](https://rahv-fb.github.io/dgt-stats/policy.html),
`policy.py`). A segmented Poisson regression of monthly deaths on a pre-trend, month-of-year terms,
a level change at July 2006 and a slope change, fitted to January 2000 to November 2007 with
quasi-Poisson standard errors and the normal quantile (Student's t would make the intervals at most
1.6% wider); its residuals show no serial correlation, so no correction for it is made. How the
earlier trend would have continued is not known, so the model is fitted under six
forms of pre-trend: a straight line, a curve, one bend, two bends, a change of level, and a change
of level with a bend. Each is placed by QAIC on the months before the intervention only. The forms
that fit those months about as well disagree on whether the fall lasted, so the estimate is
reported under each form and as their QAIC-weighted average, whose interval allows for not knowing
which form is right, and again with the window opened in each January from 1993, where the series
begins, to 2002, the last that leaves room for every form. For the choice of trend, that interval
allows only for the spread across the six forms; Gaussian-process regression is another way to
allow for not knowing the trend, its intervals widening where a counterfactual is extrapolated
beyond the data
([Cho, Kim and Hazlett, 2026](https://doi.org/10.1017/pan.2026.10032)), and is not used here.
Calendar-matched placebos apply the same procedure on a shorter window, the 60 months before a July
and the 17 after, at July 2006 and at July of each other year whose window avoids July 2006 and the
pandemic. Deaths usually peak in summer, so the change after one July is compared with the changes
after the others. The placebos also size the intervals from the data: at Julys where no change is
known to have been made they count how often an interval excludes zero, and the spread of their
estimates sets an interval of its own. A correction such as Newey-West's is not relied on for
this: in simulated interrupted time series with autocorrelated errors, Newey-West standard errors
found a change where there was none too often and gave intervals that missed the true change too
often ([Linden, 2026](https://doi.org/10.1080/00949655.2026.2697351), for least-squares fits with a
comparison group). No causal claim is made.

**Drivers** ([Drivers](https://rahv-fb.github.io/dgt-stats/drivers.html),
`driver_risk.py`, `exposure_risk/`, `emef/`, `edm2018.py`). Three measures are kept apart. Deaths
per driver involved in an injury crash are counted from DGT's tables. Casualties per licence holder
use the census. Involvement per kilometre needs kilometres by driver age, which no national source
gives. They are estimated by sharing out DGT's national car-kilometre total with the average of two
working-day age profiles of car-driving distance, the EMEF survey's (Barcelona area, 2023-2025) and
the Madrid survey's (2018), after splitting the EMEF's 65-and-over kilometres at 75 with the Madrid
survey's ratio. The two surveys measure driving differently. The EMEF's kilometres are road
kilometres of every trip with a stage as car driver, half the trip where it used another vehicle
too. Madrid's are the straight-line distances of trips, from Monday to Thursday, whose main mode is
car driving. Each profile is divided by its own total before the two are averaged, so the
difference of scale cancels; the difference in which trips count does not.

The ranges replace that average with each survey alone, with one part of the province of Barcelona
alone, or with one or both surveys carried per licence holder; give the kilometres the surveys do
not cover other age mixes (the EMEF's weekend stays, MOVILIA 2006's weekend trips and MOVILIA 2007's
long journeys); and split the 65-and-over kilometres at 75 in other ways. These three choices are
tried in every combination. Two more are tried one at a time around the central estimate: the EMEF's
trip distances treated in other ways (`emef/exposure.py`, `trip_km_variants`: trips without a
distance band bounded at another speed, with their durations capped, unbounded or left out; the car
stage of a trip with another vehicle counted as nothing or in full; fixed midpoints of the bands;
and a road distance bounded by speed), and all the drivers of unrecorded age placed in one group.
The kilometres the surveys do not cover are weighted as at the setting of `risk_coverage` that
explains least. That setting gives the part left unexplained its largest share, 27% of DGT's car
kilometres, and the weekends and public holidays 15%, against 31% at the setting that explains most.
These shares rest on assumptions, mainly this one: a weekend day or holiday is taken to carry 60% of
a working day's driving at the first setting and 100% at the second.

A working-day comparison inside Barcelona is separate evidence about a different population and
cannot confirm or bound the national ratios. The estimates, their bootstrap intervals and the ranges
across assumptions are described in [`DRIVER_AGE_EXPOSURE.md`](DRIVER_AGE_EXPOSURE.md). The one
table of ranges is `risk_national_ranges.csv`. A range leaves out each alternative's own sampling
error; by one rule for every age group, where that of the profile giving the end nearest 1 takes the
end to 1, the direction is read as only suggested. Rates by sex are per holder of a car (B) licence
for car drivers and per holder of a licence of any class for all motor-vehicle drivers, those of
cars, taxis and ride-hailing cars, motorcycles, mopeds, quadricycles, vans, trucks, buses, tractors
and other machinery, and vehicles DGT leaves unclassified; men are compared with women both crude
and at equal age (Mantel-Haenszel over age bands). The intervals of those ratios allow for chance in
the counts only. For car drivers aged 18 and over, the ratio of involvement per licence holder
differs between the pooled years by more than that, crude and at equal age, so it is given with the
lowest and the highest year's. That range describes the three years and is narrower than a 95%
interval: one widened by their scatter, by the rule of the vehicles' ratios over several years
below, runs from 1.36 to 1.52, and from 1.42 to 1.55 at equal age. Per kilometre, the survey's
kilometres are split by sex, and the range for men against women varies only the regional profile.
Deaths once involved by age are also compared between drivers of the same sex.

**Vehicles** ([Vehicles](https://rahv-fb.github.io/dgt-stats/vehicles.html), `vehicles.py`). A 2022
cross-section. Vehicles involved in injury and fatal crashes, and occupants killed, are divided by
vehicle-kilometres from DGT's ITV estimates, for six groups: motorcycles, mopeds, cars, vans with
light trucks, heavy trucks and buses. Rates are per billion vehicle-kilometres, however many people
the vehicles carried, with exact Poisson intervals, widened for occupant deaths (below). Kilometres
by vehicle type exist for all roads only, so every rate covers all roads. The kilometres describe a
normal year imputed from inspection readings, not 2022 travel. To show how far
2022 stands for other years, each type's ratio to cars is also computed from the crash counts of
every year from 2020 to 2025 set against the 2022 fleet and kilometres (`q6_ratios_by_year.csv`),
which assumes that each type's share of travel did not change. Each year DGT estimated the
kilometres for is also set against its own: the vehicle-kilometres by type of every exercise in
table 5 of DGT's latest release, each year marked by its exercise's method
(`q6_ratios_by_exercise.csv`). A year is set against 2022 only if DGT estimated it by the 2022
approach. That leaves 2023, whose exercise refitted the models with some variables changed
([`data_sources.md`](data_sources.md)); it is set against 2022 as the ratio of the two years'
ratios, and the 2024 and 2025 rows are shown on their own. The ratios carry log-normal intervals.
Over the years together, and for the change from 2022 to 2023, the interval is widened by the square
root of the Pearson dispersion of the counts across 2020-2025 on the 2022 kilometres, floored at 1,
and uses Student's t on the dispersion's degrees of freedom, the number of years less one, so that a
change between years is read against the ratio's ordinary variation from year to year. A year's
intervals of involvement treat each vehicle as independent, although several vehicles of one type
can be in the same crash, so they understate the uncertainty. Those of a year's occupant deaths
allow for several deaths in one crash: the variance of a Poisson count is multiplied by the sum of
the squared deaths per crash over the deaths, from the crash records (the `dispersion` of
`q6_rates_2022.csv`). The ratios over the years together need no such factor, since their dispersion
between years already includes it. The ranking of the types by vehicles in fatal crashes per
kilometre is read from a test of each pair of types, not from whether their intervals overlap. Were
the two rates equal, the first type's count would be binomial given the pair's total, with its share
of the pair's kilometres as the probability; the two-sided p-values of that exact test are corrected
by Holm's method for every pair. The tests treat each vehicle as independent too, although one crash
can involve vehicles of both types.

**Speed and other recorded factors**
([Speed and other recorded factors](https://rahv-fb.github.io/dgt-stats/factors.html),
`factors.py`, `speed.py`). From DGT's speed-factor report and yearly tables: the share of crashes
with each factor recorded, the share of deaths in crashes with speed recorded, and deaths per 100
crashes with and without inappropriate speed on the same kind of road. The report covers all regions
except two. A recorded factor is a police judgement or, for alcohol, a positive test in a crash
whose drivers were all tested, and how often factors are recorded varies by year and by severity, so
these are associations open to recording bias. The report's road types are matched to the crash
records: its autovías (the site's dual carriageways) are road code 3, and its urban roads (the
site's urban streets) are the records' whole urban zone, through-town stretches and urban motorways
and autovías included. Each road type's ratio pools 2016-2023; its interval is widened by that road
type's year-to-year dispersion and uses Student's t on the dispersion's 7 degrees of freedom. The
summary across road types is a weighted summary of unequal ratios: its interval holds for that
weighting, not for any one road type. Comparing crashes only within the same hour and day of the
week, for urban and for interurban roads over 2014-2023, shows how much of those two ratios the hour
and the day carry. A factor's share is compared only within runs of years without an abrupt one-year
jump in it. The rule's thresholds are a convention, so the range of thresholds over which the runs
stay the same is published with them, and the direction of each change stated within a run of three
years or more is checked against a trend fitted to every year of the run. The trend's interval takes
the years as independent, so it is read only where the correlation between neighbouring years'
residuals is at most 0.25 (`residual_lag1` in `factor_trends`), a limit that independent years
exceed less than one time in twenty. So few years cannot show that they are independent. A change
that moves every series of a zone in the same year, each by less than the rule's threshold, such as
the 2015 step in recorded urban crashes, is not a jump in any of them.

**Crash circumstances in Spain**
([Crash circumstances and fatal outcomes in Spain](https://rahv-fb.github.io/dgt-stats/severity.html),
`features.py`, `models.py`, `scripts/model.py`). Logistic regressions on all injury crashes in the
microdata, 2016-2025, give the odds that a crash is fatal or serious, given the zone, road type,
crash type, junction, lighting, weather, surface, alignment, time of day, weekend, number of
vehicles and year. Some levels group several of DGT's codes: "other road" is road types 7, 8 and
10-14 (service and slip roads, local tracks, enclosed areas, cycle paths and tracks, and "other"),
"wet" is road surface 3 alone and "other surface" 2 and 4-8, "dark, no lighting" is lighting 5 and 6
(street lighting not lit, or none), and "1 vehicle" takes in the 85 crashes recorded with none. The
regressions are main-effects fits with a cluster-robust covariance by province, reported as odds
ratios with intervals and predicted probabilities for named crash profiles. Such a covariance is
reliable only where many provinces contribute, so a level whose crashes with the outcome come from
fewer than 20 provinces has an odds ratio and no interval, standard error or p-value, in every table
and on the page. Nor has a level whose standard error rests on fewer than five effective degrees of
freedom (Bell and McCaffrey's), which number one fewer than the provinces when each weighs the same
and fall the more a few of them carry. An interval on fewer than twelve is probably a tenth to a
third too narrow, and the page and its notes say so beside each such odds ratio that they print.
Seven tables give beside each interval its degrees of freedom (`effective_df`) and how many times as
wide one that allows for them would be (`cr2_width_ratio`): `q3_model_coefficients`,
`q3_location_contrasts`, `q3_location_sensitivity`, `q3_zone_strata`, `q3_level_ratios`,
`q3_one_vehicle_types` and `q3_adverse_conditions`. The other tables of odds ratios with intervals
follow the same rules and give neither figure. A level whose crashes all have the outcome or all
lack it has no finite odds
ratio: it is left out of the fit and its crashes count with the reference level. A level that marks
the same crashes as levels of other fields is left out too, since their terms carry those crashes.
The tables keep an empty row for both. Zone and road type are read together as one location, from
the regressions refitted with the two as one factor (a level for each combination with at least 500
crashes in place of their two terms, every other circumstance as before), so that each location
rests on its own crashes rather than on a zone term and a road-type term estimated from every
location that shares either. With main effects only, each crash type has one odds ratio for every
place, an average weighted towards interurban roads, where most deaths occur, so urban streets and
interurban roads are also fitted apart. Two crash types are compared by the ratio of their odds
ratios, with its interval from the fit's covariance (`q3_level_ratios`), never by whether their
intervals overlap: a run-off goes with a death less strongly than a pedestrian struck over all
zones, and more strongly on urban streets alone. The number of vehicles is a predictor that the type
of crash almost settles: 93% of the crashes in which a pedestrian was struck and 87% of the run-offs
have one vehicle, against 0.8% of the side or front-side collisions they are set against. A crash
type's own odds ratio therefore compares crashes that hardly ever have as many vehicles, so the page
also sets these two types with one vehicle against a side or front-side collision of two, by the sum
of the two terms (`q3_one_vehicle_types`). The regressions' checks are a holdout (fit on
2016-2022 and scored on 2023-2025: every year from the first whose Catalan junction flag the
regressions read the other way round is held out, so the regressions scored never see such a flag,
and a new year joins the years scored), refits on 2016-2022 and on 2023-2025 apart, with each odds
ratio's change between them and its interval from the two fits' covariances and the covariance
between them (each location, as above, from the periods refitted with zone and road type as one
factor), checks that stop the run when a fit has no reliable solution (a log odds ratio beyond 10
either way, terms that nearly repeat one another, or a reference level with fewer than ten crashes
with the outcome or without it), and refits without each set of records that codes fields its own
way: the Catalan provinces', the Basque Country's, and Madrid city's and Andalusia's of 2016-2018.
Without each of the last three, the odds ratio of every recorded circumstance and of every contrast
of zone and road type stays inside the full model's interval wherever there is one, in both
regressions. Of the recorded circumstances only the urban-motorway zone has none: its crashes with a
death come from 10 provinces, and those with a death or a hospitalisation from 19. It is also the
one that moves most, from 1.01 to 1.60 for a death and from 0.76 to 1.17 for a death or a
hospitalisation, without Madrid city's records of 2016-2018, which hold 64% of all the crashes the
regressions give that zone (the city's records give it to eight crashes from 2019). Three of the
nine contrasts have no interval in either regression. The one that moves most, again without Madrid
city's records of 2016-2018, is the urban motorway or dual carriageway coded autovía, from 2.95 to
5.12 for a death and from 0.85 to 1.37 for a death or a hospitalisation. Two codings of single
cities are read as recorded and tested the same way (`features.city_coding_table`): a junction flag
whose share of the city's crashes jumps from one year to the next, as Madrid's, Sevilla's and
Bilbao's do, and hour 0 where a city's records seem to give it to crashes whose hour was not
recorded. Without the crashes concerned the junction's odds ratio goes from 0.70 to 0.69 for a death
and from 0.88 to 0.87 for a death or a hospitalisation, and that of the hours from midnight to 06:59
stays at 1.45 and at 1.25. Of the levels for a missing value or a field not read, fitted but never
read as effects, those with an interval stay inside it: the weather's and the road surface's
"unknown" in both regressions and the alignment's in the one for a death or a hospitalisation. The
others have none to judge their moves by. The weather "not specified", 99.5% of whose crashes are
Madrid city's of 2016-2018, moves without those records from 0.64 to 1.71 for a death and from 1.29
to 1.05 for a death or a hospitalisation. The page notes the refit wherever most of a row's crashes
come from one of these sets. The tables name each outcome in an `outcome_label` column: "serious" is
a death or a hospitalisation within 30 days, the deaths included.

A missing value is a level of its own (one held by fewer than 500 crashes is merged into the field's
reference level), and no level may stand in for the outcome. In the four Catalan provinces' records,
road alignment off urban streets is unknown for 99.8% of the crashes without a death or a hospital
admission within 24 hours and for 31.0% of those with one (1.4% and 0.8% elsewhere); in rain the
road surface is coded dry for 67% of the crashes with such an outcome and 2% of the others (2-3% of
both elsewhere); and between 01:00 and 04:59, dark all year, the lighting is coded daylight for
21.2% of the crashes with such an outcome and 6.2% of the others (1.0% and 2.6% elsewhere). Read
there, alignment "unknown" marks the crashes without the outcome, and the crashes with a recorded
alignment are a selection of the severe ones, which inflates the location contrasts. This is the
Catalan severity model's rule (a field whose recording depends on the outcome is left out) applied
where the dependence is: the regressions do not read lighting, surface or alignment in those
records, nor the weather. (The Catalan model does read lighting and surface: the Servei Català de
Trànsit's own file codes them unreliably too, but not clearly according to the outcome.) The weather
records the same wet conditions as the surface, and read without it would carry the surface's share
of the association in those records alone; its own recording is less clearly tied to the outcome.
Rain is 0.61 times as common among those records' crashes with such an outcome as among the others,
against 0.80 in the rest of Spain. Among the provinces with at least 10 crashes in rain with such an
outcome, three of the four Catalan ones lie within the range of the others and Lleida below it, all
four below their median. Every Catalan crash takes one level, "not read", in the four fields; it is
the same for each of them, so it carries no information about which were fatal. The location
contrasts are also fitted with alignment left out, with a term for each province, with the other
missing-value levels folded into their reference, without the Catalan crashes, and with the four
fields read as recorded, which shows how far they move the contrasts. The same records code the
junction flag the wrong way round from 2023, which the regressions read the other way round (a
sensitivity fit reads it as published), and code every urban street as road type 14, "other", in
2024, which the regressions read as an urban street. They give falls the code for an overturn
(except Barcelona city's of 2016, which give most falls without a death or a hospital admission
within 24 hours code 19, other run-offs to the right), which the regressions read as a fall: in
every province and year from 2016 to 2023 the crashes so coded with a death or a hospital admission
within 24 hours match the Servei Català de Trànsit file's falls. In 2021 they count the pedestrians
struck among the vehicles: 9 of their 2,306 crashes with a pedestrian struck have one vehicle,
against 96-98% a year in their other years and 92-94% in the rest of Spain. The files do not say how
many pedestrians a crash struck, so the regressions leave the vehicle count of those crashes unread,
as a level of its own. In 2025 the records code Barcelona's ring roads, the B-10 and B-20, as urban
crossings inside the city, and nearly half of their crashes outside it as urban motorways or urban
crossings, where the earlier years code nearly all of them as on interurban roads: the regressions
read the crashes that name those roads and that the 2025 records put in an urban zone, inside the
city or outside it, as on interurban roads; inside the city the records name 281 crashes on them in
2025, none after October, against 574 in 2024, so the later crashes on them stay in towns. The same
records code fewer crashes on numbered roads as on urban crossings than any year since 2020, and no
rule can pick out the others. The regressions leave out 14 Catalan crashes of 2025 whose records
carry placeholders for the crash's circumstances (lighting, weather and surface "not specified", one
death after the first day and none within it). In the island field, which the regressions do not
read, the code 0 marks 14% of the crashes outside the island provinces in March 2025 and 26-31% a
month from April, and is read there as "not applicable"; in the island provinces it is read, as an
empty island field is, as the island not recorded. Barcelona city's records give the crash type
according to the outcome ("other crash type" is 0.6% of the crashes with a death or a hospital
admission within 24 hours and 28% of the others), so the regressions do not read the crash type
there. Outside Catalonia the same rule, applied to the crashes of each municipality, year and zone
with at least 30 crashes with a death or a hospital admission within 24 hours, finds five city-years
whose records fill the junction, the lighting, the weather or the road surface in according to the
outcome on the city's streets, with at least 150 crashes leaving the field unrecorded and a gap that
a Fisher exact test of the two shares puts beyond chance, p below 1% once corrected by Holm's method
for every field of every cell with as many crashes (50 fields of cells in 2016-2025, all the cells
the rule could name): Donostia/San Sebastián's of 2023 and 2024, and Málaga's, Santa Cruz de
Tenerife's and Vitoria-Gasteiz's of one year each. The correction keeps the chance that sampling
alone names any cell at most 1%, as the Catalan severity model's own scan of levels does; the two
counts that make a cell eligible are margins the test holds fixed, while the factor is read from the
same gap as the test, so the correction counts every eligible cell, not only those that pass the
factor. Two cells pass the factor but not the corrected test, so the regressions read them: Madrid's
street crashes of 2019 (the weather unrecorded for 1.8% of the crashes without such an outcome and
0.2% of the 530 with one; p = 0.0016, 0.06 once corrected) and Málaga's of 2019 (the road surface
unrecorded for 13.1% and for 7.0% of the 86 with one; p = 0.10). The test matters for small cells
such as Málaga's, and the correction for a large one with a small share unrecorded such as Madrid's.
The regressions do not read the fields of the five city-years: each crash of the cell takes a level
"not read (city-year)" of its own. Read as recorded, those fields move no recorded circumstance's
odds ratio by as much as 1% and leave the holdout's scores as they are to two decimals, but they
make up most of the lighting's "not specified" level, which then has an odds ratio of a death of
0.42; left unread, too few crashes remain at that level for one of its own. Outside Catalonia the
other missing-value levels sit in a few places and years (the weather "not specified" almost all in
Madrid city's records of 2016-2018; the weather and surface "unknown" mostly in the Basque Country's
and Andalusia's), and the crashes with a death leave the weather and the road surface unrecorded
less often than the others, mostly because deaths are more common on interurban roads, whose crashes
are recorded more fully. Those levels are fitted and reported but never read as an effect. These are
associations, not a prediction tool: the national microdata hold no driver, vehicle or speed fields.

The way the locations are read changed with the 2025 update. Before it, a location's log odds ratio
was the sum of its zone's term and its road type's. The refit with one factor took its place because
those two terms are estimated from other locations' crashes as well. `q3_location_contrasts` still
gives the earlier reading beside the present one, as `odds_ratio_terms`.

**Catalonia and Barcelona** ([Catalonia](https://rahv-fb.github.io/dgt-stats/catalonia.html),
[Barcelona](https://rahv-fb.github.io/dgt-stats/barcelona.html), `microdata/`,
`scripts/microdata.py`). The Catalan file holds crashes with a death or serious injury, so it
supports the frequency of serious crashes and severity among them, never the chance of a crash. Its
fatal counts equal DGT's 24-hour counts province by province and year (2016-2023), so its severity
is read on the 24-hour definition. The Barcelona files are six tables sharing a case number; they
meet DGT's records of the city only in monthly totals, each source under its own definitions
(`bcn_vs_dgt_month`), which are close over the year but not in every month. The two cause tables are
aggregated to one row per crash before any join, and the vehicle table, which has no vehicle key, is
only counted. Each table is read from a fixed file named in `microdata/sources.py` and listed with
its checksum in the manifest, and on reading only the column names are normalised. Cleaning rules
that interpret a value (blank Barcelona counts are zeros, the Catalan speed field is a code where
the generic limit applies) are checked on every build. The Catalan file codes motorways and dual
carriageways as such almost only in 2013-2015 and nearly every crash on the same roads as a crash on
a conventional road in the other years (`cat_road_type_by_year`, which sets DGT's coding of the same
crashes beside the file's, and `cat_road_type_by_road`). The file's road types are therefore
compared only within 2013-2015, and the zone, which the break does not touch, over every year. In
DGT's coding, motorways and dual carriageways are compared with conventional roads over 2016-2023 by
the ratio of their fatal shares, whose interval is widened for the scatter between years as the
pooled speed ratios' are (`cat_dgt_road_type_ratios`). Neither source has a measure of travel, so
both describe severity among recorded crashes.

**The Catalan severity model**
([Catalan crash severity model](https://rahv-fb.github.io/dgt-stats/severity-models.html),
`severity_model.py`, `scripts/severity_model.py`; described in
[`SEVERITY_MODEL.md`](SEVERITY_MODEL.md)).
A penalised logistic model of whether a Catalan severe crash was fatal. It is evaluated by nested
rolling origin: each year's penalty and specification are chosen on earlier years only. It is
compared on unseen later years with a simple table of outcome shares by crash type and place, and
its calibration and ranking (area under the curve) are reported with the table's. Within-Catalonia
tests hold out the last year, each province in turn and Barcelona city. The model has not been
tested outside Catalonia.

## Reproducibility

The pipeline, in order, is in the [README](../README.md#reproduce). It uses Python 3.11 and the
versions in `requirements.lock`, compiled with hashes from `pyproject.toml`.

- Raw inputs are immutable and manifested. The staging, processed and feature layers are built from
  them. `ingest.py`, `build_tables.py` and `microdata.py` skip work whose output already exists, so
  after a change to a reader or a raw file run them with `--force`.
- All logic is in `src/dgt_stats/` and `scripts/`. There are no notebooks.
- The fitted models run with a single BLAS thread (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`,
  `MKL_NUM_THREADS=1`), which fixes the order in which numbers are added up: one machine then writes
  the same tables every time, though processors can still differ in the last digits of a fit. Seeds
  are fixed in the modules that draw random numbers (the severity model, the survey bootstraps).
  Result tables are written with a fixed number of significant digits, which keeps most last-bit
  differences between library versions out of the committed files.
- CI rebuilds every table and figure from the raw files. In a table a number written whole in both
  copies must match exactly, and a number in a column of whole numbers (counts, years, codes) may
  not gain a fraction larger than a millionth, the size of rounding noise at zero. Every other
  number must match to within one part in a thousand: the last digits of the fitted results move
  with the processor's numerical kernels, and a fitted value can be written whole on one machine
  only because it rounded to a whole number at the digits written, so a whole number in a column
  that also holds fractions is held to the same tolerance. A figure must print exactly the same
  labels, numbers and titles, and draw the same elements, each within a point of where the committed
  copy has it. In a separate job CI builds the site and `FINDINGS.md` from the committed tables and
  requires both to match the committed copies byte for byte.
- No step writes the hand-written documents. `tests/test_docs.py` checks their layout and links, the
  README's questions against `FINDINGS.md`, the quotations of rule 1 and of the EMEF 2021 report,
  the page names, the scripts with their order and steps, the files and tables listed, and many of
  the numbers that a committed table or a constant of the code also holds. A few other tests pin
  single statements. Nothing else checks the documents' sentences against the code.
- `pytest` runs the reconciliation, the data-contract, analysis, document and site tests.
  `pytest -m slow` checks every raw file against its checksum in `data/raw/manifest.csv`; CI does so
  before the pipeline. In CI a test that skips because a layer or table is missing fails instead
  (`REQUIRE_DATA`).
- Numbers on the site and in `FINDINGS.md` are computed from the committed tables, apart from the
  coverage years and file dates the site reads from the tracked raw files. Checks in the page
  builders guard many of the qualitative claims, so a guarded sentence that the tables stop
  supporting fails the build; not every sentence has such a check.

## Limits

- DGT's national microdata are crash-level records only: no driver age, sex, alcohol, drug, speed,
  belt or helmet fields. Person-level risk and factor interactions are out of reach nationally.
- Police-recorded circumstances vary in completeness by year and by severity, and road-type coding
  changed in several years, in DGT's records and in the Catalan file, which separates motorways and
  dual carriageways almost only in 2013-2015.
- All model results are associations. The 2006 analysis describes a fall that coincides in time with
  a policy change. Its step is the largest of the Julys tried, but the largest fall over 17 months
  follows July 2004, two years before the licence.
- Vehicle-kilometres by vehicle type and age are held for 2022 only, and by type alone for
  2022-2025. DGT's kilometre estimates for 2022, 2023, 2024 and 2025 are four separate exercises:
  DGT says the 2024 one used a different method, which changed some values, and the 2025 one follows
  that method but fits its models to the 2025 inspections, with other variables in the model of
  every vehicle type but cars, whose model keeps the 2024 variables (a refit). They are not one
  series, and this study compares only 2022 with 2023: the 2023 exercise followed the approach of
  2022, though it refitted the models with some variables changed
  ([`data_sources.md`](data_sources.md)).
- No national source gives kilometres by driver age, so they are estimated here from regional
  travel surveys and carried to Spain, and the public EMEF files stop at 65 and over. Rates per
  kilometre also take distance as the measure of exposure; time behind the wheel is an alternative,
  and in one insurer's telematics records models of at-fault crash frequency performed better with
  it than with distance when detailed location data, such as the share of urban driving, were not
  available ([Guillen et al., 2026](https://doi.org/10.1111/risa.70423)).
- The regional crash records have no measure of travel. The Catalan file holds only serious crashes.
- No record is linked across sources.

[dgt-2025-figures]: https://www.dgt.es/export/sites/web-DGT/.galleries/downloads/dgt-en-cifras/publicaciones/Principales_Cifras_Siniestralidad/INF_ANUAL_2025_v2_FINAL.pdf
[emef-2021-report]: https://www.omc.cat/documents/662112/1025112/Informe_Dist%C3%A0ncies_EMEF21_octubre22.pdf/970a54c7-f15c-4c87-ae10-7716b3802bb0
