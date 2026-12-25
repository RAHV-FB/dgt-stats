# Driver age and crashes per kilometre

This document explains how the repository estimates how often car drivers of each age are involved
in injury crashes per kilometre driven, and how far that answer can be trusted. It quotes no result
that is not in a committed table; the tables named below hold the numbers, and the drivers page of
the site prints them with their intervals.

## The question

DGT counts the car drivers involved in injury crashes and killed within 30 days, by age band and
sex. It publishes no kilometres by the age of the driver. Its only kilometre table by age is by the
age of the *registered owner* of the car, which is not the age of the driver (young people drive
cars registered to their parents, older owners' cars are partly driven by others, company cars
carry no age), so it is not used for driver age. Without kilometres the crash counts say nothing
about risk per distance, so the kilometres by age are estimated from travel surveys.

Two results do not depend on that estimate and are the firmest: how often a crash kills the driver
once the driver is involved, by age (`risk_severity_and_licences`, also between drivers of the same
sex, since more of the older drivers involved are men), and men against women per car-licence
holder and once involved (`drivers_sex_ratios`). The per-kilometre results depend on it.

## The data

**EMEF, 2014-2025.** The Enquesta de mobilitat en dia feiner is the annual survey of the
working-day mobility of residents of the Barcelona area aged 16 and over, run by the Autoritat del
Transport Metropolità (ATM) with Idescat and the Institut Metròpoli. The public files
(`data/raw/emef/<year>/`) hold, for each year, a respondent file (including respondents who made no
trip), a trip file and a dictionary. The code is `src/dgt_stats/emef/`: `variables.py` records, year
by year, which column holds each harmonised variable and what its codes mean, `ingest.py` reads and
checks the files, `distance.py` turns distance bands into road kilometres and `exposure.py`
estimates driving.

The editions are made comparable variable by variable, each checked against that year's own
dictionary and the codes present in the file; where the two disagree the file wins.

* *Weight.* `PESAIX`, the respondent expansion factor, constant over a respondent's trips; a
  weighted count of respondents is a number of residents.
* *Car driver.* A trip with at least one stage coded as car driver; a passenger stage never makes a
  trip a driving trip. Trips that combine driving with another vehicle count for half their distance
  in the central estimate, because the files do not record each stage's distance.
* *People without trips* stay in every denominator: a rate per resident divides by all residents of
  the group.
* *Age.* The published group: 16-29, 30-64 and 65 and over in every year, with 30-44 and 45-64 apart
  from 2019. No year publishes exact age or a split of 65 and over.
* *Survey area.* The editions of 2014-2018 cover the area of the ATM's integrated fare system
  (STI), extended to the Berguedà in 2017 and 2018; those since 2019 cover the province of
  Barcelona, the ATM's planning area. The estimates for Spain use the three latest editions
  (2023-2025), which share one area.
* *Distance.* A trip's straight-line distance in seven bands exists only from 2021; before 2021
  there is only duration. From 2025 the trip file also gives the straight-line distance itself, in
  metres, which is not a distance by road; the estimates do not read it, so that every edition
  from 2021 is estimated alike, and it is used to check them (below).
* *Mobility professionals,* who make many work trips a day, have only their journey to and
  from work described. Their driving at work is outside the survey's kilometres.

`ingest.validate()` runs a set of checks per year (respondent and trip counts, weights summing to
the survey universe of Table 1 of the survey's technical document, unique keys, code meanings, the
2024 renamed columns, the 2025 distance inside its band), and the readers every estimate goes
through run them first and stop if one fails. `tests/test_emef.py` asserts that they pass, that the
typed universes, samples and published figures are in the archived documents, that the published
2024 and 2025 figures of the survey are reproduced from the microdata, and that the distance model
comes within 2% of the mean straight-line distance of a driving trip in the EMEF 2021 distance
report and within 10% of the other published distances typed for the check, from that report and the
2024 executive summary, those of walking and cycling trips aside. None of this writes a table.

By the rule in the survey's dictionaries, no EMEF estimate resting on fewer than 20 sample
observations is published, and no table with fewer than 60% of its cells publishable. The
observations are respondents, respondents who drove or, in `emef_band_validation`, trips. The
dictionaries require a withheld cell to be marked ".."; the tables depart from that and leave it
empty, so that its column stays numeric, with its count beside it. A profile carried to Spain with
such a cell is not computed at all.

**EDM2018.** The Encuesta Domiciliaria de Movilidad of the Consorcio Regional de Transportes de
Madrid gives respondents with *exact* age and their trips as car drivers with distance
(`src/dgt_stats/edm2018.py`; `scripts/fetch_edm.py` extracts the public workbooks). It is used for
the split of driving between 65-74 and 75 and over, which the EMEF's public files do not give, and
as the second regional age profile of the central estimate. It measures driving differently. A
driving trip is one whose main mode is car driver, so a car stage on the way to public transport is
missed, and its distance is the straight line from origin to destination, not kilometres by road.
The interviews ask about a day from Monday to Thursday, and the few recorded distances over 1,000 km
are taken as errors and count as nothing. Only its shares and ratios between ages enter the
estimates, so the scale of a straight line cancels; the difference in which trips count as driving
does not. Madrid survey data are (c) Consorcio Regional de Transportes de Madrid, reused under its
open-data licence and used here as processed data; Powered by CRTM (<https://www.crtm.es>).

## From distance bands to kilometres

The model of `emef/distance.py` places each trip within its band. Straight-line distance is modelled
as log-normal given the trip's duration, whether the trip stays inside one municipality, whether it
leaves the survey area, whether it touches Barcelona city, the respondent's age group and the year,
fitted by maximum likelihood with interval censoring: each trip contributes the probability of its
observed band, so the model never contradicts a band. A trip's distance is the mean of the fitted
distribution truncated to its band. Before 2021 the same model gives a duration-only mean, so the
kilometres of 2014-2020 are modelled, not measured, and are not used for the estimates for Spain.

Straight-line distance becomes road distance with one typed input, the ratio of **1.45**. It comes
from the EMEF 2021 distance report, whose figures are the one exception to rule 1 of the
[data contract](DATA_CONTRACT.md), by which every result comes from files under `data/raw`. The
report is not archived here because its reuse rights are unresolved, so a reader has to check the
figures against the publisher's copy: *Anàlisi de les distàncies i velocitats en la mobilitat a
l'àmbit Sistema Integrat de Mobilitat Metropolitana de Barcelona (SIMMB)*, Institut d'Estudis
Regionals i Metropolitans de Barcelona, October 2022 ([PDF on omc.cat][emef-2021-report], SHA-256
`e07a445f50ba8c71fb9e871c00ae1bb12ff0c186b29c4bc45cfd5d8c77de738c`). The 2021 edition recorded the
coordinates of each trip's origin and destination, and the report computed from them the
straight-line distance and, with Google's Distance Matrix API, the distance by road: 8.9 km and
12.9 km for the mean driving trip (Taula 1, p. 10).

[emef-2021-report]: https://www.omc.cat/documents/662112/1025112/Informe_Dist%C3%A0ncies_EMEF21_octubre22.pdf/970a54c7-f15c-4c87-ae10-7716b3802bb0

It is a ratio of 2021 means applied to every edition. It sets the level of nearly every kilometre
taken from the survey (only the trips held to a maximum speed, below, do not follow it), and so the
share of DGT's kilometres that its working days account for (`risk_coverage`) and the rates per
kilometre inside Barcelona (`risk_barcelona_rates`); the level of the rates for Spain comes from
DGT's total instead (next section). It multiplies the kilometres of every age group almost alike, so
the ratios between ages hardly depend on it. The 12.9 km mean also sets the two variants of the
ranges that bound road distance by a door-to-door speed, 80 or 100 km/h. The report's other figures
(the straight-line means by mode in Taula 1; the daily road kilometres, by age, of the people who
made a trip, in Gràfic 2, p. 18, the text of p. 19 and Taula 5, p. 26) only check the model. All are
transcribed in `emef/distance.py`.

The 2025 trip file also gives the straight-line distance itself (`DISTANCIA`, in metres; not a
distance by road), which the model never reads, so it checks the model against a measure the model
was not fitted to (`emef_band_validation`). For car-driver trips the model's mean distance is close
to the measured one in every band under 100 km and too high in the open band over 100 km, where it
extrapolates; that band holds a few dozen trips, so over all bands the model is a little high. Each
age group's distance is within a few per cent of the measured one; carried into the ratios to
drivers aged 45-64, the differences would move them by a few per cent, far less than the ranges.

Trips without a band, and trips whose band cannot be reached in their duration at 150 km/h door to
door, take the model's mean given duration, but no more than the duration allows at 80 km/h door to
door, a long-distance average (`exposure.BAND_SPEED_LIMIT` and `exposure.UNBANDED_MAX_SPEED`; both
speeds are assumptions). A trip whose origin or destination zone is not recorded is taken to stay
within the survey area. A few long trips weigh heavily for drivers aged 65 and over, which is why
the other treatments of trip distances are tried in the ranges (three of them are reported in
`emef_sensitivity`) and why the older groups' intervals are the widest. For the trips without a
usable band, those treatments are a bound of 60 or of 100 km/h, durations capped at four hours, no
bound, and leaving the trips out.

## From the survey to Spain

The central object is the car-driver kilometres per resident, by sex and age group, on a working day
(`emef_exposure_contemporary`, 2023-2025). Each survey's kilometres per resident are applied to the
population of Spain by sex and single year of age (INE, 1 July 2025), which gives each age group's
share of the car kilometres (`risk_national_shares`). This assumes that residents of Spain of a
given age and sex drive in the same proportion to one another as the survey's residents. Neither the
province of Barcelona nor the Madrid region stands for Spain, and the two disagree most, relative to
the size of the share, at 65 and over (12.6% of the kilometres against 8.9%), so the central
estimate takes the average of the two shares. Both are also untypical of Spain's young drivers: of
Spain's 50 provinces and two autonomous cities they have the lowest car-licence holding at 18-29
relative to 45-64, each counted over the residents of those ages (`risk_licence_18_29`). Carried per
licence holder instead of per resident, the two surveys give a lower ratio at 18-29 ("per licence
holder" in `risk_national_rates`), so the transfer more likely overstates that ratio than
understates it. Until October 2026 the published estimates used the Barcelona-area profile alone;
its estimates remain in the tables (`risk_national_rates`, `risk_older_split`) and lie inside the
ranges. The shares are applied to DGT's 2025 car kilometres from inspection odometer readings, less
taxis and ride-hailing cars, whose drivers drive for a living and are in neither the survey nor the
numerator. The scale sets the level of the rates and not their central ratios; the ranges depend on
it only through the share of the total each part holds (below). DGT estimated the 2024 kilometres by
a new method, which it says changed some values, and the 2025 kilometres by refitting that method's
car model, with the same variables, filter of extreme readings and use of valid observed readings,
to the inspections of 2025, with other variables in the model of every vehicle type but cars. Its
mean per car is about 5% lower in 2024 than in 2023, a step that mixes any change in driving with
the change of method, and about 4% lower in 2025 than in 2024, a step that mixes it with the refit
to another year's inspections ([`data_sources.md`](data_sources.md)); the level of the rates, and
the share of the kilometres the survey covers, carry that uncertainty.

The numerator is DGT's count of private-car drivers involved in injury crashes in 2025 and of those
killed within 30 days, by age band (`risk_national_numerator`). Two groups are left out of every
rate: the few dozen drivers under 18, who cannot hold a car licence, and those of unrecorded age,
whose ages the ratios assume to follow the recorded mix. Many of the second group left the scene,
far more than of the drivers of recorded age, and those of recorded age who fled were younger than
the drivers involved: in 2025, 67% of them were under 45, against 54% of those involved, a
difference Fisher's exact test of those who fled against the others puts at p < 0.001 (DGT table
4.4, all vehicle types; `risk_fled_drivers`). So the ratio at 18-29 may be slightly understated on
that account; the ranges place all of them in one group in turn.

The EMEF's youngest group is 16-29 while drivers must be 18, so the group is matched to drivers aged
18-29 and the tables name it by its drivers.

## What DGT's kilometres are made of

The survey describes working days of residents in the fieldwork months. Carried to Spain, its
working days account for about half of DGT's car kilometres (`risk_coverage`). The rest is weekends
and public holidays, more driving per resident in Spain than in the province, the work trips of
people who drive for a living, and a remainder that none of these explains; the months outside the
fieldwork take a little off. `exposure_risk/coverage.py` sizes each part at two settings, the one
that explains least and the one that explains most.

Two of the parts are sized from data: the driving per resident, from MOVILIA 2006 and DGT's
kilometres by the owner's autonomous community, and the months outside the fieldwork, from fuel
sales and toll-motorway traffic. The other two rest on assumptions. A weekend day or holiday is
taken to carry 60% of a working day's driving at the first setting and 100% at the second. The
nearest evidence, which sets neither value, is MOVILIA 2006's 0.83 trips by car or motorcycle,
drivers and passengers together, on an average weekend day for each one on a working day. Of the
work trips that the survey counts but does not describe, 25% at the first setting and 50% at the
second are taken to be trips as a car driver, of the age group's mean length.

The central estimate gives all the kilometres outside the survey's working days the working-day age
mix; the ranges give the weekends and the remainder other measured age mixes. They weight the parts
only as at the setting that explains least, which gives the remainder its largest share, 27% of
DGT's car kilometres, and the weekends and public holidays 15%, against 31% at the setting that
explains most. These shares rest on the assumptions above.

## The ranges

`risk_national_ranges` holds, for each age group, the central ratio to drivers aged 45-64, its 95%
sampling interval and the lowest and highest ratio under the alternative assumptions, each computed
around the published estimate: another regional profile (each survey alone, the Barcelona area, the
Madrid survey or both carrying driving per licence holder instead of per resident, or one part of
the province alone); another age mix for weekends and holidays and for the remainder (the EMEF's
overnight weekend stays away, MOVILIA 2006's weekend trips and MOVILIA 2007's long car journeys);
another split of the 65-and-over kilometres at 75; another treatment of the EMEF's trip distances
(trips without a band bounded at another speed, capped, unbounded or left out, the car leg of
mixed-mode trips counted as nothing or in full, fixed band midpoints, or a road distance bounded by
speed; `emef/exposure.py`, `trip_km_variants`); and all the drivers of unrecorded age placed in one
age group. The first three are crossed; the last two are each tried alone, since crossing their
extremes with every other choice would compound them. The table also names what produces each end. A
range is the spread of the alternatives tried; it is not a confidence interval and not a bound, and
other choices would widen it. It also leaves out each alternative's own sampling error. One rule
reads every age group and both measures: where every alternative puts a ratio on one side of 1, the
end nearest 1 is scaled by the relative 95% sampling interval of the profile it rests on (the
regional profile its label names, or the central average; `risk_national_rates`, the same measure at
the same ages, at 65 and over for 65-74 and 75 and over), and where that takes the end to 1 the
direction is only suggested (`exposure_risk/ranges.py`, `end_reach`). The sampling interval holds
every such choice fixed; it comes from resampling respondents within strata (and households for
Madrid) crossed with Poisson error in the crash counts, and is probably too narrow because the
public files carry neither the sampling units nor the calibration of the weights. As the interval of
an equal-weight average of the two surveys it is also narrower than either survey's own, and it does
not measure how far either region stands for Spain: at 30-44 and at 65 and over the two surveys'
estimates differ by more than chance, and only the range covers that difference.

The ends of a sampling interval would move with another set of replicates, so each carries a Monte
Carlo standard error, from 200 resamples of them (the `mc_se` columns). An end is read as lying
above or below 1 only when it stands at least three such errors from 1; otherwise the interval is
said to reach 1.

What the tables show: the direction at 18-29 holds under every alternative, its lowest end staying
above 1 within the sampling error of the profile it comes from (the rest of the province alone). At
30-44 every alternative lies above the reference, but the lowest is the Madrid survey carried per
licence holder, whose own 95% sampling interval reaches 1, so the direction is only suggested. At 65
and over as a whole the range includes 1; at 65-74 the sampling interval lies above 1 but the range
includes 1, so a difference is not established; and for 75 and over, on the splits tried, the range
lies above 1 but its lower end rests on one part of the Barcelona area alone, so the direction is
only suggested (next section). Deaths per kilometre at 65 and over stay above 1 by the same rule; at
18-29 every alternative lies above 1 too, but the lowest rests on the rest of the province alone,
whose own sampling error in deaths takes it to 1, so there the direction is only suggested.

## Drivers aged 75 and over

The EMEF's public files group everyone aged 65 and over (earlier editions of the survey sampled
65-74 and 75 and over as separate strata, but no public file separates them). The split of its
65-and-over kilometres between 65-74 and 75 and over is taken from the Madrid survey's ratio of
kilometres per resident, which makes the estimate for 75 and over a *conditional* estimate: it holds
if people aged 75 and over in Spain in 2025 drive as much less than those aged 65-74 as in Madrid
in 2018. Four other splits are tried (`risk_older_split`). Madrid's kilometres per licence holder
applied to Spain's licence holders stay close to the central split, because licence holding falls
from 65-74 to 75 and over about as much in the province of Madrid as in Spain; equal kilometres per
licence holder at both ages give the lowest ratio at 75 and over and the highest at 65-74. Per
licence holder, Madrid's men aged 75 and over drive about half as far as those aged 65-74; its
women's ratio rests on about a hundred drivers aged 75 and over and its 95% interval includes 1, so
the survey cannot tell whether their driving falls at all (`risk_older_per_licence_holder`). Giving
women men's fall raises the estimate and sets the top of the range. The Madrid survey is of 2018,
and car-licence holding at 75 and over has grown faster than at 65-74 since; moving the survey's
ratio forward with that growth, as if driving per licence holder had kept the 2018 pattern, lowers
the estimate. The Madrid survey also counts only people living in households, not in care homes; if
care-home residents drive less than people of their age at home, the estimate is too low, so the top
of the range is not a limit. The range for 75 and over lies above 1 under every split and
alternative tried, but its lower end lies near 1 and comes from one combination: the profile of one
part of the Barcelona area alone (the rest of the metropolitan area), MOVILIA's weekend trips as the
age mix of both the weekends and holidays and the remainder, and equal kilometres per licence holder
at 65-74 and 75 and over (`range_min_from`). A profile of one part alone rests on a fraction of the
survey's respondents, and the range leaves out its sampling error: scaled by that part's own 95%
sampling interval at 65 and over (`risk_national_rates`), the lower end would fall below 1. So the
data only suggest that these drivers are involved more often per kilometre, by an amount that
depends on the split, which no survey here measures. What they show with no kilometres is that a
crash is far more often fatal for them.

The EMEF's respondents aged 65 and over are in work more often in 2023-2025 than the census counts
for Catalonia (`emef_employment_benchmark`); setting the share to the census lowers the 65-and-over
kilometres per resident slightly (`emef_sensitivity`).

## A separate comparison inside Barcelona

Inside Barcelona on working days, involvement per kilometre can be compared without carrying the
survey to Spain: the Guàrdia Urbana's 2025 records give the age of most of the car drivers involved
in injury crashes in the city, uninjured drivers included, and the EMEF gives the kilometres the
survey area's residents drove inside the city on a working day, over the working days of 2025
(`exposure_risk/barcelona.py`, `risk_barcelona_rates`). It is separate evidence about a different
population (the streets of one city, casualties who refused medical care counted as injured, and
drivers in the crashes whose kilometres the survey does not count), so it cannot confirm or bound
the national ratios.

The part of a trip into or out of the city that lies inside it cannot be measured. Each version of
the kilometres takes that part to be the trip's road length up to a set number of kilometres: none,
3 km, the mean length of a trip inside the city, 10 km, or the whole trip (`crossing_cap_km`). The
first and the last are extremes, since a crossing trip lies partly, and never wholly, inside the
city. They bound the residents' kilometres inside the city but not the ratios between ages: drivers
aged 45-64 make more of their city driving on crossing trips, so counting none of a crossing trip
gives the older drivers the lowest ratio and, on the three editions pooled, neither extreme gives
the highest. The methodology page tabulates the two extremes and the middle version and gives the
other two in its text. The intervals treat respondents as independent although the survey samples
them in clusters, so they are probably too narrow, and at 18-29 the version that counts only trips
inside the city rests on few respondents: 54, against 286 in each of the others
(`respondents_with_km`).

The crashes include drivers whose kilometres the survey does not count, mostly of working age, so
the older drivers' ratio is more likely biased down than up. Two variants of the count, each applied
on its own, test parts of this and of the definition of an injury crash. Leaving out the drivers
recorded as on duty raises the older drivers' ratio. It can leave out only the drivers at work whose
motive was recorded, and the police record no motive for about half of the drivers
(`motive_not_recorded_share`). It may also leave out drivers whose kilometres are counted, because
the survey records residents' trips on work errands and leaves undescribed only the trips at work of
people who drive for a living. Leaving out the crashes whose only casualties refused medical care,
which DGT's definition would not count as injury crashes, lowers the older drivers' ratio. Every 95%
interval at 65 and over, under each count and version, includes 1 or, by the three-error rule above,
reaches it, except with on-duty drivers left out and at most 10 km of each crossing trip counted,
where it lies above 1. Every interval is also probably too narrow, so the comparison cannot tell the
older drivers' rate inside the city from that of drivers aged 45-64. The kilometres of the latest
edition alone, the crashes' year, are a sensitivity (`risk_barcelona_latest_survey`): with a third
of the sample, the version that counts only trips inside the city rests at 18-29 on too few
respondents for the survey's rule, and its rate there is left empty; at 65 and over the version that
counts crossing trips in full has an interval above 1, while the other versions' intervals include 1
or reach it. In every version of the kilometres, that edition alone gives the older drivers a higher
ratio than the three editions pooled (`risk_barcelona_rates`).

## Men and women

The survey's kilometres are split by sex and carried to Spain in the same way (`risk_sex_per_km`; by
age group and under every profile, `risk_sex_per_km_by_age`). The range for men against women varies
only the regional profile, each survey also carried per licence holder; in every profile the
kilometres outside the surveys' working days keep the working-day split by sex. At 18 and over,
neither sex is shown to be involved more often per kilometre (the range spans 1), crude or at equal
age, while men are killed far more often. By age, the central estimate puts men aged 18-29 above
women per kilometre and men aged 30-64 below them, and its interval at 65 and over includes 1. At
every one of these ages the regional profiles lie on both sides of 1 (at 18-29, only Barcelona
city's lies below it).

Both surveys describe metropolitan areas. Within the Barcelona-area survey men drive a smaller share
of the car kilometres the farther from the city, and the ratio of men's involvement per kilometre to
women's rises with it; carried per licence holder instead of per resident, both surveys give a
higher ratio than the central estimate. The central estimate is therefore more likely to understate
men's involvement per kilometre than to overstate it.

Per licence holder, car drivers are counted against holders of a car (B) licence and all
motor-vehicle drivers against holders of a licence of any class (`drivers_sex_ratios`;
`drivers_sex_licence_class` compares the two denominators for car drivers). Men are involved more
often per car-licence holder; on the central estimate of the kilometres that is accounted for by
their driving further at 30-64, while at 18-29 men are also involved more often per kilometre. Men
licence holders and men involved are older than women, so every ratio at 18 and over is given crude
and at equal age (the Mantel-Haenszel ratio over age bands).

## Limitations

* The kilometres by age are estimated by transfer from two regional surveys; no national source
  measures them.
* Involvement counts every driver in a crash, whoever caused it; deaths once involved count only the
  driver's own death.
* The survey measures residents on working days; non-residents, weekends and driving at work are
  outside it and are covered only through the alternatives of the ranges.
* The survey's straight-line distances become road kilometres by one ratio of 2021 means, from a
  report that is not archived here.
* The sampling intervals are probably too narrow, and the ranges are not bounds.
* The 75-and-over estimate rests on a split taken from another region and another year; licence
  growth since 2018 points lower, and women's driving falling with age as men's does points higher.
* The two surveys come from the provinces with Spain's lowest licence holding at 18-29 relative to
  45-64, so the 18-29 ratio more likely errs high than low.
* DGT describes its kilometre totals as valid only in aggregate.
* The distance model's estimates are too high for trips over 100 km in a straight line, against the
  distance the 2025 files give (`emef_band_validation`); few trips are that long.
* Every per-kilometre result takes distance as the measure of exposure and depends on that choice.
  Time behind the wheel is an alternative: in one insurer's telematics records, models of at-fault
  crash frequency performed better with it than with distance when detailed location data, such as
  the share of urban driving, were not available
  ([Guillen et al., 2026](https://doi.org/10.1111/risa.70423)).

The ranges use CORES's road-fuel statistics, through the seasonal part of the kilometre coverage.
Fuente CORES (www.cores.es), last updated 14 September 2026.
