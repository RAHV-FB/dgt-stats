# The Catalan severity model

A penalised logistic regression of whether a crash in Catalonia with a death or a serious injury
was fatal. Code: `src/dgt_stats/severity_model.py` (specification, selection, fitting),
`src/dgt_stats/severity_tests.py` (tests on crashes left out) and `src/dgt_stats/metrics.py`
(scores). Run with `python scripts/severity_model.py` (about three to four minutes in CI); it reads
the feature table written by `python scripts/microdata.py features` and writes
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
to 15.1% for crashes in which a pedestrian was struck (by about a third), against 19.4% to 21.7% on
interurban roads (by about a tenth); in percentage points the rise is 2.1 on urban streets and 2.2
on interurban roads. The model is of severity given a severe crash. It cannot say how likely a crash
is, because the file holds only crashes, and its differences between scenarios are associations in
these records, not the effect of changing a road or a condition.

## Data

The Servei Català de Trànsit file of crashes with a death or serious injury, 2010-2023 (24,478
crashes, 3,093 fatal), staged and processed by `scripts/microdata.py build` and turned into the
feature table `data/features/catalonia_crash_severity.parquet` by `scripts/microdata.py features`.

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
(`sev_sensitivity`). With all of them kept, by either network rule, two sets of contrasts fall below
their intervals: the ratio of a car running off the road, 1.25 (1.06-1.48) as published, is 1.04 or
1.03, and the provinces' ratios to Barcelona fall too, Girona's from 1.49 (1.33-1.68) to 1.25. With
only the blank owners kept, the provinces' ratios do so as well, with those of dawn or dusk, of
night however lit and of posted limits of 80 km/h or more, while those of the hours from 18:00 to
05:59 rise above theirs. With only the owners recorded as "other" kept, the ratio of an unlit night
alone leaves its interval, from 1.33 (1.15-1.53) to 1.64.

**Inputs.** Zone (urban street, road through a town, interurban road) and, for interurban roads, the
type of road and the owning network; crash type; lighting; weather; road surface; junction; posted
speed limit (the signposted limit, never a vehicle's speed) or, where none was posted, the generic
limit for the type of road, which most crashes carry; time of day in six bands; the road users
involved (pedestrian, bicycle, moped, motorcycle, car or van, heavy vehicle, other) and the number
of units; and province. The file counts heavy vehicles (`F_VEH_PESANTS_IMPLICADES`) without defining
them; this note and the model page read them as trucks and buses. A value the file gives as not
specified ("Sense especificar") is read as the field's reference level (daylight, fine weather, a
dry surface) or, for the crash type, as "other", and a posted limit that cannot be right as the
generic limit: 16 of the 22,638 crashes have such a value, none of them fatal, too few to estimate a
term of their own (`sev_unspecified`). Not used are the police's judgements of what influenced the
crash, whether a driver fled, the date, the fog and wind fields, the junction's type and right of
way, the road's special function, special lanes, traffic measures and direction of traffic, its
vertical alignment and roadside, and the county, municipality, road name and kilometre point.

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

**Surface and lighting by year.** The file codes both unreliably, and in ways that change from one
year to another (`sev_condition_coding`). Of its interurban crashes in rain, 2 of 134 in 2010-2011
and 462 of 503 in 2012-2023 are coded as on a dry surface. Of its crashes between 01:00 and 04:59,
dark all year, 154 of 1,027 are coded as in daylight. Of its night crashes on Barcelona city's lit
streets, none is coded as poorly lit up to 2016, 65 of 84 in 2017 and all but one since. Among the
crashes the model is fitted on, the errors do not clearly follow the outcome: since 2012 rain is
coded with a dry surface in 103 of 107 fatal interurban crashes and 352 of 380 others (Fisher's
exact test, p = 0.27), and the hours from 01:00 to 04:59 with daylight in 14 of 215 fatal crashes
and 75 of 734 others (p = 0.11). Of the 78 crashes in those hours left out for their owner field, 65
are coded as in daylight. The model therefore reads both fields, where the national regressions
leave them out of DGT's Catalan records, whose coding does follow the outcome
([methodology](methodology.md)). Refitted without them (`sev_sensitivity`), the reference crash's
fatal share goes from 13.4% to 13.8% and the worked examples' ratios move by at most 0.02.

**Residual codes by year.** On urban streets the file records another kind of vehicle in 27 crashes
in 2020 and in 75, 73 and 109 in 2021, 2022 and 2023, and the crash subtype "Altres" (other) in 2
and 3 in 2010 and 2011 and in 31-76 a year since. The model reads each as one level over all its
years, so its terms for them mix years that may use the code differently; no estimate on the model
page changes either.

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
that holds zero. Province intercepts (0.3321 against 0.3350) won by more than chance (`sev_choices`,
the margin columns).

Road users enter as flags whose terms add up. On urban streets the records reject that for heavy
vehicles: with a pedestrian, cyclist, moped or motorcycle involved, 19.8% of crashes with a truck or
bus were fatal against 5.6% without one, while in crashes of two or more vehicles with no such road
user the shares were 8.1% (4.6-14.0%) and 6.8% (5.1-9.1%), a difference within chance. A term for a
heavy vehicle together with such a road user improves the unpenalised fit on urban streets
(likelihood-ratio statistic 17.5 on 1 degree of freedom, p < 0.001) and less clearly on interurban
roads (4.7, p = 0.03; `sev_additivity`). The model's urban heavy-vehicle contrast therefore does not
describe crashes between cars and trucks, and `sev_contrasts` and `sev_stability` give no road-user
contrast from the urban reference crash. With the term in both zones the averaged heavy-vehicle
ratio would be 2.11 instead of 1.97, and the reference crash's 1.89 instead of 1.98
(`sev_sensitivity`).

A crash type has one term too, whoever collides, and that does not fit the reference crash: a
front-side collision of two cars or vans on a regional road in the province of Barcelona, between
junctions, from 10:00 to 13:59 in daylight and fine weather on a dry surface, where no limit was
posted and the generic limit for the type of road applied. The model puts such collisions too low
(Results). Two variants of `sev_sensitivity` add terms for them on interurban roads: one for
front-side collisions of two cars or vans; the other for those of two vehicles with no pedestrian,
cyclist, moped or motorcycle, with a further term for a heavy vehicle among them. With them the
reference crash's fatal share would be 18.3% or 18.2% instead of 13.4%. Neither these terms nor the
one above are added to the published model: they were found on every year, the test years included,
so no year is left to test them on.

Intervals come from 500 refits on crashes resampled with replacement (200 for each period and area
of `sev_stability`); each is `expit(x'b +- 1.96 sqrt(x'Vx))` or its delta-method extension to a
ratio of two scenarios. They are conditional on the chosen specification and penalty. The other
specification, at its own best penalty, puts the reference crash at 10.9% and the same crash with a
heavy vehicle at 21.9% (ratio 2.01); both shares lie below their intervals, 11.0-16.2% and
22.4-31.2%. It puts two worked examples' ratios outside theirs: an urban street at 0.52 times the
reference's share instead of 0.27, and a posted limit of 40-50 km/h at 0.89 times instead of 0.66
(`sev_sensitivity`). The intervals are centred on coefficients the penalty shrinks: in 300 sets of
outcomes drawn from the model itself, each refitted, the interval of the urban street's ratio held
the model's own in 264, and those of the other worked examples in 281 to 288
(`sev_interval_coverage`). Where few crashes have a circumstance the penalty holds its term near
zero, and the interval of its ratio is narrower than the records allow: a posted limit of 100-120
km/h on an urban street, which 10 of the fitted crashes had, has a ratio of 1.00 (0.90-1.12). For
each row, `sev_contrasts` and `sev_stability` count the fitted crashes with the changed
circumstance, and `sev_contrasts`, of those, the ones with the reference crash's lighting and time
of day (on a row that changes one of these, with the other): at least 67 for every worked example on
the site, whatever their crash type and road users. A change of the lighting keeps the time of day
and a change of the time of day keeps the daylight, so the rows for dawn or dusk, for night and for
22:00-05:59 pair conditions that do not occur together: they show what the model's terms do, not a
crash that can happen.

## Evaluation

**Nested rolling origin.** Each year 2016-2023 is predicted by a model whose four choices were made,
and whose coefficients were fitted, on the years before it. The published model is chosen by the
same rule on all years and refitted on all of them. The benchmark is a table of the fatal share of
each road and crash type, shrunk towards the overall share and fitted on the same years. A second
table also splits by whether a heavy vehicle was involved, picked after results on every year had
been seen; gradient-boosted trees on the same inputs, with at most 250 rounds, stopped early on a
random tenth of each year's training crashes, are a third comparator. Two checks are scored beside
them (`sev_rolling_scores`, `sev_left_out_scores`): the model chosen by the same rule without the
option of province intercepts, and the crashes left out for their owner field, scored by each year's
fit with their network read from the road's name and, by a second rule, all on the regional network.

**Tests on crashes left out** (`severity_tests.py`, `sev_tests`): the last year from the years
before it; each province left out in turn (the specification without province intercepts); and
Barcelona city from the rest of Catalonia. Each sits beside the same choices fitted and
cross-validated inside the test crashes, and beside the table fitted on the training crashes. No
other source records all the inputs (DGT's records lack the posted limit and the kinds of vehicle
involved), so there is no test outside the Catalan file.

## Results

- **Heavy vehicles** (`sev_contrasts`, `sev_sensitivity`, `sev_stability`). Averaged over every
  fitted crash, each as recorded but for the heavy vehicle, the estimated fatal share with one
  involved is 1.97 times that without one (95% interval 1.79-2.17), and between 1.88 and 2.11 times
  in the variants of `sev_sensitivity` and the refits on 2010-2016 and on 2017-2023. By kind of
  road it is 2.38 (1.99-2.85) on urban streets, 1.81 (1.64-2.00) on interurban roads and 1.60
  (1.40-1.83) on roads through towns. The urban figure holds the term that the records reject for
  crashes without a pedestrian, cyclist, moped or motorcycle (Model, above). Crashes on roads
  through towns enter the average at the regression's estimate, not at the provincial average the
  published model gives them, which does not change with the vehicles involved. Each average
  changes the heavy vehicle alone and keeps the recorded number of units, so it also reads the term
  in crashes that could not hold one more, such as those of one car: it shows what the model's terms
  do, not a crash that can happen.
- **The reference crash** (`sev_contrasts`, `sev_nearest_crashes`). The model puts it too low: of
  the 203 recorded collisions like it (front-side, of two cars or vans, between junctions on an
  interurban road, whatever the other circumstances), 32.0% were fatal (26.0-38.7%), against a mean
  estimate of 19.7% for the same crashes. That raises the ratios to it: for six of the seven worked
  examples the ratio lies above that of the recorded shares. The urban street's lies below: the
  model puts that crash too low by a larger factor, at 4.1% on average against 12.3% of 57 recorded
  (6.1-23.2%), and its ratio is 0.27, against 0.38 (0.19-0.79) from the recorded shares, a gap
  within chance. For the other worked examples the mean lies inside the recorded interval. From the
  reference crash a heavy vehicle's ratio is 1.98 (1.75-2.24), and those of a head-on collision, a
  car running off the road and a pedestrian struck lie between 1.25 and 1.50. With the terms added
  for collisions like it (Model, above), five of the seven worked examples' ratios would fall below
  their intervals: the heavy vehicle's to 1.32 or 1.70, those three to between 0.91 and 1.08 and the
  urban street's to 0.19. The averaged heavy-vehicle ratio would be 2.02 or 2.01.
- **Other contrasts** (`sev_contrasts`, `sev_stability`, `sev_coefficients`). From the reference
  crash on an urban street the model finds no clear difference within a junction (1.00, 0.86-1.16)
  or for a head-on collision (0.93, 0.68-1.26), and a higher share at a posted limit of 40-50 km/h
  than where the generic limit applied (1.54, 1.25-1.91). Refitted on 2010-2016 and on 2017-2023
  separately, some contrasts are clear of 1 in one period only, running off the road among them
  (0.96, 0.80-1.16, then 1.85, 1.46-2.33), and one, a slippery, flooded, icy or snowy surface, is
  clear of 1 on opposite sides: 0.70 (0.51-0.96), then 1.50 (1.06-2.11). The file codes the surface
  in another way from 2012 (Data, above). The rows for a road through a town hold the regression's
  estimate, in place of which the published model gives the provincial average.
- **Ranking** (`sev_rolling_scores`, `sev_comparison`). Over the 11,611 crashes of 2016-2023 the
  ROC-AUC is 0.74, against 0.71 for the table (difference 0.021-0.040, 95% interval), ahead in each
  year. Against the table that also splits by heavy vehicle (0.72) the lead is 0.006-0.023 and the
  model is ahead in six of the eight years. Within a kind of road it is lower: 0.70 on interurban
  roads and 0.66 on urban streets. On roads through towns it is 0.55, against 0.58 for the table,
  and the 748 crashes there, 86 of them fatal, are too few to tell which ranks better: the model's
  lead lies between -0.095 and 0.033. Over the table that also splits by heavy vehicle the lead
  within one kind of road is clear only on interurban roads (0.020-0.052); on urban streets it lies
  between -0.016 and 0.027 and on roads through towns between -0.085 and 0.041. Gradient-boosted
  trees reach 0.75, a little better, but give no interval for an estimate.
- **Calibration** (`sev_calibration`, `sev_rolling_scores`). Pooled, the mean estimate (12.4%) is
  close to the observed share (12.3%) and the calibration slope is 1.03 (0.96-1.10). The mean
  estimate of each tenth of the crashes lies inside the observed interval, that of the ninth only
  just (21.9% against 21.8-26.7%). Of the single years, the mean estimate falls outside the observed
  interval in 2016 only (13.0% against 9.6-12.6%). By province and kind of road it falls outside in
  three of the twelve cells (urban streets in the province of Barcelona, interurban roads in Girona
  and in Tarragona), and on interurban roads in Barcelona it lies inside its interval, at the upper
  end (15.5% against 12.6-15.5%). The urban miss in the province of Barcelona lies outside the city:
  in Barcelona city itself the estimates are close (8.1% against 8.5%), on the province's other
  urban streets high (7.3% against 5.9%). With the left-out crashes scored too
  (`sev_left_out_scores`), the interurban estimates fall inside the interval in Girona and Tarragona
  under either network rule; in Barcelona they fall below it with the network read from the road's
  name (15.0% against 16.4%, 15.1-17.8%) and just inside it with all of them on the regional network
  (15.2%). Without the option of province intercepts, five of the twelve cells miss instead of
  three, at the same ROC-AUC.
- **Tests on crashes left out** (`sev_tests`, `sev_geography`). In every test the model ranks the
  held-out crashes better than the table does. Its estimate of the fatal share misses for some
  provinces left out, and fitted without Barcelona city it puts the city's fatal share too low.
  Every fit of `sev_geography` is without province intercepts, that for the city's urban streets
  included; the city's test in `sev_tests` keeps them, as the rest of its province stays in the
  fitting.

## Limits

- Associations in police records between a modelled scenario and a fatal outcome among severe
  crashes. A smaller estimated share within a junction does not make junctions safer: they may bring
  more crashes that are less often fatal.
- A moderate ranking: over all crashes it separates fatal from non-fatal severe crashes better than
  the table, but not sharply.
- Estimates for a province or a kind of road can be off; the model has been tested only within
  Catalonia and should not be used for another place.
- The 1,840 crashes with an outcome-dependent road-owner field are excluded, so the results do
  not describe crashes on conventional roads whose owner is "other" or blank.
- The surface and lighting contrasts compare crashes as coded, and the file codes both unreliably,
  so they do not describe the conditions at the crash.
- The road levels follow the file's road-type coding, which separates motorways and dual
  carriageways almost only in 2013-2015: those two levels describe almost only crashes of those
  years, and the tests on later years say almost nothing about them.
- "Fatal" is a death within 24 hours; Spain's official figures count deaths within 30 days.
