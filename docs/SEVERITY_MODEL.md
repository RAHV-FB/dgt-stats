# The Catalan severity model

A penalised logistic regression of whether a crash in Catalonia with a death or a serious injury
was fatal. Code: `src/dgt_stats/severity_model.py` (specification, selection, fitting),
`src/dgt_stats/severity_tests.py` (tests on crashes left out) and `src/dgt_stats/metrics.py`
(scores). Run with `python scripts/severity_model.py` (about three minutes in CI); it reads the
feature table written by `python scripts/microdata.py features` and writes
`reports/tables/sev_*.csv`. The results are on the site's "Catalan crash severity model" page
(`severity-models.html`); this note gives the question, the data, the model, the evaluation and the
limits.

## Question

Among crashes in which someone was killed or seriously injured, how does the share that were fatal
vary with the recorded road, conditions and crash? "Fatal" is the file's definition: someone died
within 24 hours. The file's fatal crashes equal DGT's crashes with a death within 24 hours in every
province and year of 2016-2023, the years both cover (`cat_vs_dgt_province_year`). Deaths after the
first 24 hours are commoner after urban and pedestrian crashes: in DGT's records for the four
provinces in 2016-2023, 87% of interurban crashes with a death within 30 days had one within 24
hours, against 67% on urban streets and 69% of crashes in which a pedestrian was struck. Among the
crashes with a death or serious injury within 24 hours, the interurban fatal share is 2.9 times the
urban-street share counting deaths within 24 hours and 2.5 times counting deaths within 30 days
(`cat_dgt_late_deaths`). A 30-day count would raise the fatal share of urban and pedestrian crashes
proportionally more than that of interurban ones: from 6.6% to 8.7% on urban streets and from 11.2%
to 15.1% for crashes in which a pedestrian was struck (by about a third), against 19.4% to 21.6% on
interurban roads (by about a tenth); in percentage points the rise is 2.1 on urban streets and 2.2
on interurban roads. The model is of severity given a severe crash. It cannot say how likely a crash
is, because the file holds only crashes, and its differences between scenarios are associations in
these records, not the effect of changing a road or a condition.

## Data

The Servei Català de Trànsit file of crashes with a death or serious injury, 2010-2023
(24,478 crashes, 3,093 fatal), staged and processed by `scripts/microdata.py build` and turned into
the feature table `data/features/catalonia_crash_severity.parquet` by
`scripts/microdata.py features`.

**Crashes left out.** Crashes on conventional roads whose owner network is recorded as "other"
(1,410 crashes, 3% fatal) or left blank (430 crashes, 53% fatal) are not used: 1,840 crashes in all.
The named networks have fatal shares of 13-26% (local 13%, provincial 15%, regional 21%, State 26%;
`sev_road_levels`). On conventional roads a blank owner is far commoner on fatal records and "other"
on non-fatal ones, so the field records how a crash was documented, not the road
(`ml_recording_levels`, `sev_population`). The model and its tests therefore describe 22,638 crashes
(2,822 fatal) on roads with a named owning network or of another type. With the 1,840 crashes the
overall fatal share would be 12.6% instead of 12.5%, and the interurban share 19.2% instead of
20.0%.

The choice to leave them out was made after earlier results on every year, the test years included,
had been seen. The crashes left out were 6-12% of each province's interurban crashes in 2010-2015
and 18-27% in 2016-2023. In 2016-2023 most of the blank owners in the province of Barcelona are on
fatal records, and leaving the crashes out lowers its interurban fatal share from 16.4% to 14.0%;
elsewhere it raises the share, from 21.8% to 26.8% in Girona, 20.3% to 24.3% in Lleida and 25.6% to
31.0% in Tarragona (`sev_population`, by province and period). Kept, with their network read from
the road's name (the network named most often on the file's other crashes on that road, or the
regional network where none is named), they would put the reference crash at 15.1% instead of 13.4%
and the same crash with a heavy vehicle at 31.4% instead of 26.5%, a ratio of 2.08 instead of 1.98.
Kept in the other ways tried (all on the regional network, or only one of the two groups kept), the
reference crash lies between 11.5% and 17.5% and the ratio between 1.90 and 2.16
(`sev_sensitivity`).

**Inputs.** Zone (urban street, road through a town, interurban road) and, for interurban roads,
the type of road and the owning network; crash type; lighting; weather; road surface; junction;
posted speed limit (the signposted limit, never a vehicle's speed); time of day in six bands; the
road users involved (pedestrian, bicycle, moped, motorcycle, car or van, heavy vehicle, other) and
the number of units; and province. The police's judgements of what influenced the crash, whether a
driver fled, the date and the fog and wind fields are not used.

**Road type by year.** The file codes motorways and dual carriageways as such almost only in
2013-2015. In the other years it codes crashes on the same roads as crashes on conventional roads,
which then count under their owner network (`cat_road_type_by_year`, `sev_road_levels`). Of the
fitted crashes, 203 of the 223 at the motorway level and 409 of the 490 at the dual-carriageway
level are from 2013-2015, and the test years 2016-2023 hold only 7 and 65. In the other years the
State and regional levels, the reference crash's among them, hold crashes on motorways and dual
carriageways. The motorway and dual-carriageway contrasts in `sev_contrasts` therefore describe
almost only 2013-2015 crashes, and no estimate on the model page uses them. Refitted with the
published specification and penalty and the coding of the other years applied to every year, so
that each motorway and dual-carriageway crash counts under the conventional road of its owner
network, or is left out where none is named (`sev_road_coding`), the worked examples' ratios move by
at most 0.03 and the reference crash's fatal share from 13.4% to 13.3%. The worked examples and the
reference crash do not depend on the break, so the model is not refitted with another road coding.
The check gives point estimates only: it does not select the specification again or repeat the
tests on later years.

## Model

A logistic regression with one barely penalised intercept per zone and province, an effect for each
interurban road type, and an effect for each other input, either common to all zones or allowed to
differ on urban streets and on interurban roads. Every other coefficient takes one L2 penalty.

Four choices are made on data, always from the crashes a fit is allowed to see: the penalty C (a
grid of half-decades from 0.001 to 32, extended by a half-decade while the best value is at an end,
as far as 0.0001 and 1,000; at 1,000 the fit is in effect unpenalised and the best value need not be
bracketed, as in 2017, `sev_choices.c_at_weak_limit`); whether effects are common or differ by zone;
whether roads through towns get the model's estimate or the average fatal share of such roads in
the province; and whether each province has its own intercepts. For a set of training years the
rule is to fit on all but the last two and score those two by log loss. The options it chooses
from were set after earlier, unnested results on the test years had been seen.

For the published model, fitted on 2010-2021 and scored on 2022-2023, the specification and the
through-town rule were chosen on margins within chance: by-zone effects scored a log loss of 0.3321
against 0.3334 for common ones, and on the 198 crashes on roads through towns the provincial average
scored 0.401 against 0.404 for the model, each with a paired bootstrap interval of the difference
that holds zero. Province intercepts (0.3321 against 0.3350) won by more than chance
(`sev_choices`, the margin columns).

Road users enter as flags whose terms add up. On urban streets the records reject that for heavy
vehicles: with a pedestrian, cyclist, moped or motorcycle involved, 19.8% of crashes with a lorry or
bus were fatal against 5.6% without one; between motor vehicles alone, 8.2% against 9.8%. A term for
a heavy vehicle together with such a road user improves the unpenalised fit on urban streets
(likelihood-ratio statistic 17.5 on 1 degree of freedom, p < 0.001) and less clearly on interurban
roads (4.7, p = 0.03; `sev_additivity`). The model's urban heavy-vehicle contrast therefore does not
describe crashes between cars and lorries, and `sev_contrasts` and `sev_stability` give no road-user
contrast from the urban reference crash. With the term in both zones the reference crash's
heavy-vehicle ratio would be 1.89 instead of 1.98 (`sev_sensitivity`). The term is not added to the
published model: it was found on every year, the test years included.

Intervals come from 500 refits on crashes resampled with replacement; each is
`expit(x'b +- 1.96 sqrt(x'Vx))` or its delta-method extension to a ratio of two scenarios. They are
conditional on the chosen specification and penalty: the other specification, at its own best
penalty, puts the reference crash at 10.9% and the same crash with a heavy vehicle at 21.9% (ratio
2.01; `sev_sensitivity`). Centred on coefficients the penalty shrinks, they can also cover the
model's own share less often than 95% for unusual combinations of inputs. For each row,
`sev_contrasts` counts the fitted crashes with the changed level and, of those, the ones with the
reference crash's lighting and time of day: every worked example on the site rests on at least 67
such crashes except heavy rain, hail or snow, recorded in clear daylight between 10:00 and 13:59 in
1 of 160 interurban crashes.

## Evaluation

**Nested rolling origin.** Each year 2016-2023 is predicted by a model whose four choices were
made, and whose coefficients were fitted, on the years before it. The published model is chosen
by the same rule on all years and refitted on all of them. The benchmark, set before the test, is a
table of the fatal share of each road and crash type, shrunk towards the overall share and fitted on
the same years. A second table also splits by whether a heavy vehicle was involved, the largest
contrast of any input the first table leaves out, picked after results on every year had been seen;
gradient-boosted trees on the same inputs are a third comparator. Two checks are scored beside them
(`sev_rolling_scores`, `sev_left_out_scores`): the model chosen by the same rule without the option
of province intercepts, and the crashes left out for their owner field, scored by each year's fit
with their network read from the road's name and, by a second rule, all on the regional network.

**Tests on crashes left out** (`severity_tests.py`, `sev_tests`): the last year from the years
before it; each province left out in turn (the specification without province intercepts); and
Barcelona city from the rest of Catalonia. Each sits beside the same choices fitted and
cross-validated inside the test crashes, and beside the table fitted on the training crashes. No
other source records the inputs, so there is no test outside the Catalan file.

## Results

- **Contrasts** (`sev_contrasts`, `sev_stability`, `sev_coefficients`). From a reference crash (a
  side or angle collision between two cars on a regional road, in daylight, dry, between
  junctions) a heavy vehicle involved goes with about twice the fatal share (ratio 2.0; 95%
  interval 1.7-2.2), the largest increase of any single input. Averaged over every fitted crash,
  with a heavy vehicle involved and without, the ratio is 1.97 (1.79-2.17); crashes on roads
  through towns enter it at the regression's estimate, not at the provincial average the published
  model gives them, which does not change with the vehicles involved. Under the other choices
  of `sev_sensitivity` the reference crash's ratio lies between 1.89 and 2.16. Some other contrasts
  do not keep their direction when the model is refitted on 2010-2016 and on 2017-2023 separately.
- **Ranking** (`sev_rolling_scores`, `sev_comparison`). Over the 11,611 crashes of 2016-2023 the
  ROC-AUC is 0.74, against 0.71 for the table (difference 0.021-0.040, 95% interval), ahead in
  each year. Against the table that also splits by heavy vehicle (0.72) the lead is 0.006-0.023
  and the model is ahead in six of the eight years. Within a kind of road it is lower: 0.70 on
  interurban roads, 0.66 on urban streets and 0.55 on roads through towns, where it does not beat
  the table (0.58). Gradient-boosted trees reach 0.75, a little better, but give no interval for an
  estimate.
- **Calibration** (`sev_calibration`, `sev_rolling_scores`). Pooled, the mean estimate (12.4%) is
  close to the observed share (12.3%) and the calibration slope is 1.03. By province and kind of
  road the mean estimate falls outside the observed interval in three of the twelve cells (urban
  streets in the province of Barcelona, interurban roads in Girona and in Tarragona), and on
  interurban roads in Barcelona it lies just inside the upper end of its interval (15.518% against
  12.551-15.524%). The urban miss in the province of Barcelona lies outside the city: in Barcelona
  city itself the estimates are close (8.1% against 8.5%), on the province's other urban streets
  high (7.3% against 5.9%). With the left-out crashes scored too (`sev_left_out_scores`), the
  interurban estimates fall inside the interval in Girona and Tarragona under either network rule;
  in Barcelona they fall below it with the network read from the road's name (15.0% against 16.4%,
  15.1-17.8%) and just inside it with all of them on the regional network (15.2%). Without the
  option of province intercepts, five of the twelve cells miss instead of three, at the same
  ROC-AUC.
- **Tests on crashes left out** (`sev_tests`, `sev_geography`). In every test the model ranks the
  held-out crashes above the table. Its estimate of the fatal share misses for some provinces left
  out, and fitted without Barcelona city it puts the city's fatal share too low.

## Limits

- Associations in police records between a modelled scenario and a fatal outcome among severe
  crashes. A smaller share in heavy rain or at a junction does not make those crashes safer.
- A moderate ranking: over all crashes it separates fatal from non-fatal severe crashes better than
  the table, but not sharply. On roads through towns it does not do better than the table.
- Estimates for a province or a kind of road can be off; the model has been tested only within
  Catalonia and should not be used for another place.
- The 1,840 crashes with an outcome-dependent road-owner field are excluded, so the results do
  not describe crashes on conventional roads whose owner is "other" or blank.
- The road levels follow the file's road-type coding, which separates motorways and dual
  carriageways almost only in 2013-2015: those two levels describe almost only crashes of those
  years, and the tests on later years say almost nothing about them.
- "Fatal" is a death within 24 hours; Spain's official figures count deaths within 30 days.
