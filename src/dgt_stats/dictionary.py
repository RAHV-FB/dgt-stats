"""What every published result table holds, and on what terms it may be reused.

The site offers as CSV files the result tables its pages link (``site.publish_tables``), which are
all those a page or a tool takes its numbers from, with a few that hold fuller results. This
module describes each of them: what one row is, which sources it is computed from (and so whose
terms of reuse apply to it), and what every column means, with its unit or scale, the death
window where a column counts deaths, and the kind of interval where a pair of columns ends in
``_low`` and ``_high``. The same column name can mean different things in different files (a
``ratio_low`` is a sampling interval in one, a prediction interval read against a trend in
another), so every definition belongs to its table.

The site's downloads page is built from it (``site.downloads``), and the build stops if a page or a
tool reads a table no page links, if a page links a table this module does not describe, if a
column of a linked table has no definition, or if a definition names a column the table no longer
has, so the descriptions cannot drift from the files. ``FIGURE_TABLES`` names the tables each
figure is drawn from, and the build stops if a page shows a figure without linking them.
"""

from __future__ import annotations

import calendar
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from dgt_stats import (
    codes,
    crash_cells,
    dgt_coding,
    dgt_places,
    driver_risk,
    edm2018,
    factors,
    features,
    io_traffic,
    labels,
    metrics,
    models,
    policy,
    risk_trends,
    road_class,
    seasonality,
    severity_model,
    severity_tests,
    vehicles,
)
from dgt_stats.emef import exposure, publication
from dgt_stats.emef import variables as emef_variables
from dgt_stats.exposure_risk import barcelona, national
from dgt_stats.microdata import descriptive
from dgt_stats.microdata.ml import recording
from dgt_stats.paths import MICRODATA_YEARS


def _years(years: Iterable[int]) -> str:
    """Years as runs: '2014–2019 and 2022–2024'."""
    runs: list[list[int]] = []
    for year in sorted({int(y) for y in years}):
        if runs and year == runs[-1][-1] + 1:
            runs[-1].append(year)
        else:
            runs.append([year])
    parts = [f"{r[0]}–{r[-1]}" if len(r) > 1 else str(r[0]) for r in runs]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def _span(first: int, last: int) -> str:
    return f"{first}–{last}"


# --------------------------------------------------------------------------- sources and terms

# The EMEF edition the citation form is shown for: the latest the tables read.
_CITED_EMEF_YEAR = max(exposure.CONTEMPORARY_YEARS)
# Spain's law on the reuse of public-sector information, under which data that carry no licence of
# their own are reused.
REUSE_LAW = "Ley 37/2007"


@dataclass(frozen=True)
class Source:
    """A body whose data a table is computed from, and what a reuser of the table must do.

    ``unlicensed`` names, as a plural noun phrase, the part of the body's data that carries no
    licence of its own and is reused as public-sector information under ``REUSE_LAW``; it is empty
    where the body's published terms allow its data to be reused."""

    name: str
    terms: str
    link: str
    unlicensed: str = ""


SOURCES: dict[str, Source] = {
    "dgt": Source(
        "Dirección General de Tráfico (DGT)",
        "Name the Dirección General de Tráfico as the source, do not distort the meaning of the "
        "data, give the date of last update where DGT publishes one, keep the metadata and do "
        "not suggest that DGT takes part in, sponsors or supports the reuse. These are the "
        "conditions of the datos.gob.es legal notice, under which DGT's crash microdata are "
        "catalogued and which allows reuse, commercial or not, including transformation. DGT's "
        "other statistics name no licence: they are public-sector information reusable under "
        f"{REUSE_LAW}, and this study applies the same conditions to them.",
        "https://datos.gob.es/avisolegal",
        unlicensed="DGT's statistics other than its crash microdata",
    ),
    "ine": Source(
        "Instituto Nacional de Estadística (INE)",
        "Creative Commons Attribution 4.0, which allows derived works, commercial or not: cite "
        "the source as “Elaboración propia con datos extraídos del sitio web del INE: "
        "www.ine.es”, give the date of last update where the original has one, and do not "
        "suggest that INE takes part in, sponsors or supports the reuse.",
        "https://www.ine.es/aviso_legal/",
    ),
    "transportes": Source(
        "Ministerio de Transportes y Movilidad Sostenible",
        "Its legal notice allows reuse, commercial or not: cite “Origen de los datos: Ministerio "
        "de Transportes y Movilidad Sostenible”, keep the date of last update and the metadata, "
        "do not distort the content and do not suggest endorsement.",
        "https://www.transportes.gob.es/ministerio/aviso-legal",
    ),
    "cores": Source(
        "Corporación de Reservas Estratégicas de Productos Petrolíferos (CORES)",
        "CORES's legal notice allows its information to be used on these conditions: do not "
        f"distort its meaning; end whatever uses it with the words “{io_traffic.CORES_NOTICE}”, "
        "plainly visible and in the type of the text that uses it; give the date of last update "
        "where the information refers to a date; and do not suggest that CORES supports, confirms "
        "or agrees with the conclusions. The notice prohibits reproducing the information without "
        "CORES's prior written authorisation, which this study has not obtained for the copy of "
        "the file in its repository.",
        "https://www.cores.es/es/aviso-legal",
    ),
    "sct": Source(
        "Servei Català de Trànsit (Generalitat de Catalunya)",
        "The Llicència oberta d'ús d'informació - Catalunya allows reuse, distribution and "
        "transformation into derived works: do not alter the content or its meaning, cite "
        f"“{labels.SCT_CITATION}” and give the date of last update. Data supplied anonymised must "
        "carry a prohibition, which this study applies to the crash file and to the tables built "
        "from it: no one may try to reverse the anonymisation by adding data from other sources. "
        "The licence does not allow the data to be sublicensed, and this study grants no licence "
        "over them: whoever reuses a table built from them holds the data under the Llicència "
        "oberta itself.",
        "https://web.gencat.cat/ca/generalitat/dades-indicadors/dades-obertes/llicencies",
    ),
    "bcn": Source(
        "Ajuntament de Barcelona (Open Data BCN)",
        "Creative Commons Attribution 4.0, which allows derived works, commercial or not: "
        "attribute the Ajuntament de Barcelona, link the licence and say that the table was "
        "computed from its files (a change to them).",
        "https://creativecommons.org/licenses/by/4.0/",
    ),
    "emef": Source(
        "ATM, Idescat and Institut Metròpoli (EMEF survey)",
        "The survey's public-use files are on the Observatori de la Mobilitat de Catalunya. This "
        "study relies on the open-data clause of its legal notice, which allows reproduction, "
        "distribution and transformation unless a work's own licence or notice says otherwise: "
        "cite the rights holder (Consorci de l'Autoritat del Transport Metropolità de l'àrea de "
        "Barcelona) and the source, give the date of last update and do not distort the meaning. "
        "Another section of the same notice prohibits using or reproducing the website's contents "
        "without permission, and the notice does not say how the two sections fit together. "
        "Results computed from the public-use files are the user's, not official statistics, and "
        "the survey's dictionaries ask that they be cited as “ATM, Idescat i Institut Metròpoli, "
        f"{_CITED_EMEF_YEAR}. Enquesta de mobilitat en dia feiner {_CITED_EMEF_YEAR}. Autoritat "
        f"del Transport Metropolità” for the {_CITED_EMEF_YEAR} edition, and likewise for each "
        "edition used. The dictionaries allow a table made from them to publish an estimate only "
        f"if it rests on at least {publication.MIN_SAMPLE_OBSERVATIONS} sample observations, "
        f"and only if at least {publication.MIN_VALID_CELL_SHARE:.0%} of its cells do, and "
        "require a cell that may not be published to be marked “..”. The files here depart from "
        "that last rule: they leave such a cell empty, so that its column stays numeric, with the "
        "count of sample observations it would rest on beside it.",
        "https://www.omc.cat/ca/avis-legal",
    ),
    "idescat": Source(
        "Institut d'Estadística de Catalunya (Idescat)",
        "Its legal notice allows reuse if the source is quoted, as “Source: created upon the "
        "basis of Idescat's own data”, the content is not altered or denatured and the date of "
        "the latest update is given; no involvement or support by Idescat may be suggested.",
        "https://www.idescat.cat/institut/web/?lang=en",
    ),
    "crtm": Source(
        "Consorcio Regional de Transportes de Madrid (CRTM, EDM2018 survey)",
        "The CRTM's open-data licence allows reuse, commercial or not. Cite the CRTM as the "
        "source of processed data (“datos explotados”), show “Powered by CRTM” with a link to "
        "www.crtm.es on any website or app that uses them, keep the date of update and the "
        "reuse conditions, and keep the information shown up to date. Do not distort the "
        "information, do not use it to harm the public image of the CRTM or of public "
        "transport, or where it could be linked to illegal acts, and do not suggest that the "
        "CRTM takes part in or supports the reuse. The CRTM's own data are shared under the "
        "same type of licence; derived works that add value, such as these tables, may be "
        "offered under other terms.",
        "https://www.crtm.es/licencia-de-uso",
    ),
}


# --------------------------------------------------------------------------- interval kinds


@dataclass(frozen=True)
class Interval:
    """A kind of interval: its name, and how it is made or what it allows for."""

    name: str
    detail: str = ""

    def low(self, of: str) -> str:
        detail = f": {self.detail}" if self.detail else ""
        return f"Lower end of the {self.name} of {of}{detail}."

    def high(self, of: str) -> str:
        return f"Upper end of the {self.name} of {of}."


WILSON = Interval(
    "95% Wilson score interval", "it allows for chance variation of a share among the units"
)
GARWOOD = Interval(
    "exact (Garwood) 95% Poisson interval", "it allows for chance in the count alone"
)
LOG_POISSON = Interval(
    "95% log-normal interval",
    "the approximation to a ratio of two Poisson counts, which allows for chance in the counts "
    "alone",
)
# The intervals of the DGT association model's odds ratios, and the levels it gives none
# (``models.MIN_EVENT_PROVINCES``, ``models.MIN_EFFECTIVE_DF``).
CLUSTERED = Interval(
    "95% Wald interval",
    "standard errors clustered by province, reliable only over many provinces, so empty for a "
    f"level whose crashes with the outcome come from fewer than {models.MIN_EVENT_PROVINCES} "
    "provinces or whose standard error rests on fewer than "
    f"{models.MIN_EFFECTIVE_DF} effective degrees of freedom",
)
CROSSED = Interval(
    "95% sampling interval",
    "the 2.5th and 97.5th percentiles over the travel surveys' bootstrap replicates crossed with "
    f"{national.COUNT_DRAWS} gamma draws of each crash count; it allows for the sampling error of "
    "the kilometre shares and chance in the counts, not for the spread between assumptions",
)
RAO_WU = Interval(
    "95% interval",
    f"the 2.5th and 97.5th percentiles over {exposure.N_REPLICATES} Rao-Wu rescaling bootstrap "
    "replicates of the respondents within year and comarca, probably too narrow as the public "
    "files carry no sampling units",
)


def _mc_se(end: str) -> str:
    """The Monte Carlo standard error of an interval's ``end``."""
    return (
        f"Monte Carlo standard error of {end}: how far that end would move with another set of "
        f"the surveys' replicates and count draws ({national.MC_RESAMPLES} pigeonhole resamples)."
    )


def _bounds(stem: str, of: str, kind: Interval | str) -> dict[str, str]:
    """The ``stem_low`` and ``stem_high`` columns of an interval of ``of``."""
    kind = kind if isinstance(kind, Interval) else Interval(kind)
    return {f"{stem}_low": kind.low(of), f"{stem}_high": kind.high(of)}


def _empty_on(rows: str, columns: Mapping[str, str]) -> dict[str, str]:
    """``columns`` with each definition saying that ``rows`` leave the column empty."""
    return {name: f"{text.removesuffix('.')}; empty on {rows}." for name, text in columns.items()}


# --------------------------------------------------------------------------- tables


@dataclass(frozen=True)
class Table:
    """A published result table: what one row is, its sources and what each column holds."""

    about: str
    sources: tuple[str, ...]
    columns: Mapping[str, str]


# Shares of the Catalan and Barcelona tables, each with its Wilson interval.
_SHARE_COLUMNS = {
    "dataset": "The file and years the row is computed from.",
    "unit": "What is counted: a crash or a person record.",
    "outcome": "The outcome whose share is given.",
    "dimension": "The breakdown the row belongs to (zone, crash type, road user and so on).",
    "level": "The level of the breakdown: the file's own term or the English name of a group this "
    "study has translated or formed.",
    "n": "Units at this level (the denominator of the share).",
    "events": "Units at this level with the outcome (the numerator).",
    "label": "The level in English.",
    "share": "events ÷ n, the share with the outcome (0 to 1).",
    "ci_low": WILSON.low("share"),
    "ci_high": WILSON.high("share"),
    "small_n": f"True when n is below {descriptive.MIN_N}; the site does not quote such a share.",
}

# The recording audit reads no crash of the last year, on which the severity model is tested.
_BUT_LAST = "The file's last year, kept for testing the severity model, is left out."
_NA_IS_TEXT = (
    "NA is the file's own text, not a missing value: pandas reads the column as written with "
    "keep_default_na=False."
)

_CAT_DEATHS = (
    "The Catalan file records crashes with at least one death or serious injury; a fatal crash "
    "is one the file labels fatal. The file does not state its death window: its fatal crashes "
    "equal DGT's crashes with a death within 24 hours in every province and year both cover."
)

# How well a forecast of a yes/no outcome did, as the severity model's evaluation scores it.
_SCORE_COLUMNS = {
    "n": "Crashes scored.",
    "positives": "Of them, fatal crashes.",
    "prevalence": "positives ÷ n, the fatal share (0 to 1).",
    "mean_predicted": "Mean predicted probability that a crash was fatal (0 to 1).",
    "roc_auc": "Area under the ROC curve: how well the predictions rank fatal crashes above the "
    "others (0.5 is chance, 1 a perfect ranking).",
    "pr_auc": "Area under the precision-recall curve (average precision).",
    "brier": "Brier score: mean squared difference between prediction and outcome (lower is "
    "better).",
    "brier_skill": "1 − brier ÷ (prevalence × (1 − prevalence)): the Brier score's improvement "
    "on predicting the crashes' own fatal share for every crash.",
    "log_loss": "Mean log loss of the predictions (lower is better).",
    "calibration_slope": "Slope of a logistic regression of the outcome on the logit of the "
    "prediction (1 when the spread of the predictions is right).",
    **_bounds("calibration_slope", "calibration_slope", "95% Wald interval"),
    "calibration_intercept": "Intercept of that regression.",
    "calibration_in_the_large": "Intercept with the slope fixed at 1 (0 when the predictions are "
    "right on average).",
    "observed_low": WILSON.low("the observed fatal share"),
    "observed_high": WILSON.high("the observed fatal share"),
}

_SEV_DELTA = Interval(
    "95% interval", "from the delta method on the bootstrap covariance of the coefficients"
)
_SEV_SUBSET = Interval(
    "95% interval",
    "from the delta method on the bootstrap covariance of the subset's coefficients "
    f"({severity_model.N_BOOTSTRAP_STABILITY} resamples)",
)
# The one crash type whose code in the severity model's tables is another word than its name.
_SIDESWIPE = f"sideswipe: a {severity_model.CRASH_TYPES['sideswipe'].lower()}"
# The severity model's predicted fatal shares for changes of a reference crash
# (``severity_model._variants``).
_CONTRAST_COLUMNS = {
    "input": "The circumstance changed from the reference crash (road, crash type, lighting and "
    "so on; users for a road user added).",
    "level": f"The value it is changed to ({_SIDESWIPE}). A pedestrian struck brings a "
    "pedestrian, a car off the road, an object hit or a fall leaves one vehicle, and rain, hail or "
    "snow wets the surface. A change of the lighting keeps the time of day, 10:00-13:59, and a "
    "change of the time of day keeps the daylight, so the rows for dawn or dusk, for night and for "
    "22:00-05:59 pair conditions that do not occur together: they show what the model's terms do, "
    "not a crash that can happen.",
    "probability": "The model's predicted fatal share for the reference crash with that change "
    "(0 to 1). For a road through a town it is the regression's estimate, in place of which the "
    "published model gives the average fatal share of such roads in the province.",
    "base_probability": "The model's predicted fatal share for the reference crash itself.",
    "ratio": "probability ÷ base_probability: an association between two modelled crashes, "
    "not the effect of changing the circumstance.",
}
# The base of the rows that average over the crashes instead of starting from a reference crash.
_ON_AVERAGE = f"the rows whose base is {severity_model.AVERAGE_BASE}"
_AVERAGE_BASE = (
    f"or {severity_model.AVERAGE_BASE}, the rows whose probability and base_probability are the "
    "model's mean estimates over those crashes as recorded, each read with a heavy vehicle "
    "involved and with none"
)
# Why the contrasts from the urban reference crash change no road user
# (``severity_model._variants``).
_NO_URBAN_USERS = (
    "The urban reference crash has no rows for the road users involved, because on urban streets "
    "the records do not bear out adding a heavy vehicle's term to those of the other road users "
    "(sev_additivity)."
)
# How far the crashes behind a contrast bear it out.
_SEV_SUPPORT = (
    "Fitted crashes with the changed level (on the changed road, or in the base's zone), whatever "
    "their other circumstances. The penalty holds near zero the term of a level that few crashes "
    "have, so where this count is small the ratio stays near 1 and its interval is narrower than "
    "the records allow."
)
# In ``sev_contrasts`` the same average is also given within each kind of road.
_ON_AVERAGES = f"the rows whose base begins with {severity_model.AVERAGE_BASE}"

# The owners of DGT's road-owner codes, as the Basque owner table's columns name them.
_OWNERS = {
    1: "the State",
    2: "the autonomous community",
    3: "a provincial council",
    4: "a municipality",
    5: "another body",
}

# The sets of records the DGT association model is refitted without, in words.
_REGIMES = "; ".join(regime.label for regime in models.REGIMES.values())
_CITY_REGIMES = "; ".join(regime.label for regime in models.CITY_REGIMES.values())
# A crash with a death or a hospital admission within 24 hours: the counts the police have when
# they fill in the form, by which the model judges whether a field is filled in by the outcome.
_SEVERE_24H = "with a death or a hospital admission within 24 hours"
# The rows of the audit tables that the Catalan file has nothing for.
_CAT_FILE_LACKS = (
    "the rows outside the four Catalan provinces and the years the file does not cover"
)
# The Catalan severity model's rule for a field filled in according to the outcome, as the city-year
# and outcome-recording tables apply it.
_RULE = (
    f"at least {features.CELL_MIN_SHARE:.0%} of the other crashes leave the field unrecorded and "
    f"the ratio is {features.CELL_RATIO_LIMIT} or more, or 1/{features.CELL_RATIO_LIMIT} or less"
)

# The DGT association model's outcome, as a key and in words (``features.OUTCOME_LABELS``).
_OUTCOME = (
    "fatal (a death within 30 days) or serious (a death, or an admission to hospital for more "
    "than 24 hours, within 30 days)."
)
_OUTCOME_LABEL = (
    "The outcome in words: death within 30 days (fatal), or death or hospitalisation within 30 "
    "days (serious, the deaths included)."
)


def _code_runs(predictor: str, level: str) -> str:
    """DGT's codes for a level of the association model, runs written as such: "7, 8, 10–14"."""
    mapping: Mapping = features.PREDICTORS[predictor]["map"]  # type: ignore[assignment]
    codes = sorted(int(code) for code, name in mapping.items() if name == level)
    runs: list[list[int]] = []
    for code in codes:
        if runs and code == runs[-1][-1] + 1:
            runs[-1].append(code)
        else:
            runs.append([code])
    parts = [
        f"{run[0]}–{run[-1]}" if len(run) > 2 else ", ".join(str(code) for code in run)
        for run in runs
    ]
    return ", ".join(parts)


# What the model's levels that group several of DGT's codes hold.
_OTHER_ROAD = (
    f"“other road” is DGT's road types {_code_runs('road', 'other road')} (service and slip roads, "
    "local tracks, enclosed areas, cycle paths and tracks, and “other”)"
)
_LEVEL = (
    f"The predictor's level. What some of them hold: {_OTHER_ROAD}; “wet” is road surface "
    f"{_code_runs('surface', 'wet')} alone and “other surface” "
    f"{_code_runs('surface', 'other surface')} (mud or gravel, flooded, ice, snow, oil, “other”); "
    f"“dark, no lighting” is lighting {_code_runs('lighting', 'dark, no lighting')} (street "
    "lighting not lit, or none); and “1 vehicle” takes in the few crashes recorded with no vehicle."
)

# The DGT association model's odds ratios.
_ODDS_COLUMNS = {
    "outcome": _OUTCOME,
    "outcome_label": _OUTCOME_LABEL,
    "predictor": "The model's predictor.",
    "predictor_label": "The predictor in words.",
    "level": _LEVEL,
    "log_odds": "The level's coefficient: log odds ratio against the predictor's reference "
    "level, adjusted for the other predictors.",
    "se": "Standard error of log_odds, clustered by province; empty where the level has no "
    "interval.",
    "odds_ratio": "exp(log_odds): the odds of the outcome at this level against the reference "
    "level, other predictors held equal. An association, not an effect.",
    "or_low": CLUSTERED.low("odds_ratio"),
    "or_high": CLUSTERED.high("odds_ratio"),
}
# How far an interval clustered by province can be relied on (``models._effective``).
_EFFECTIVE_COLUMNS = {
    "effective_df": "The effective degrees of freedom the clustered standard error rests on (Bell "
    "and McCaffrey's): one fewer than the provinces when each weighs the same, and fewer the more "
    "a few of them carry; empty for a reference and where there is no estimate.",
    "cr2_width_ratio": "How many times as wide the interval would be on the log scale from a "
    "bias-reduced (CR2) standard error and Student's t on effective_df degrees of freedom (above "
    "1, the interval given is probably too narrow); empty for a reference and where there is no "
    "interval.",
}

# The rows a table built from the model's fits keeps for the levels a fit leaves out
# (``models.fit_severity``).
_LEFT_OUT = (
    "A level the fit leaves out keeps its row with the estimate empty: one whose crashes all have "
    "the outcome or all lack it (they count with the reference level), or one that marks the same "
    "crashes as levels of other predictors (whose estimates carry them)."
)

# The odds ratio where the table has no log odds beside it.
_ODDS_RATIO = (
    "The level's odds ratio against the predictor's reference level, other predictors held "
    "equal. An association, not an effect."
)

# Whether a refit without one set of records leaves the full model's interval (``models._within``).
_WITHIN_FULL = (
    "True when odds_ratio_without lies within the full model's interval, False when it does not or "
    "the refit does not estimate it, and empty where the full model gives no interval."
)

_LOCATION_COLUMNS = {
    "outcome": _ODDS_COLUMNS["outcome"],
    "outcome_label": _OUTCOME_LABEL,
    "zone": "Zone of the crash in the model (street, interurban road and so on).",
    "road": f"Road type in the model; {_OTHER_ROAD}.",
    "is_reference": "True for the reference location (an urban street in the street zone), "
    "whose odds ratio is 1.",
    "crashes": "Crashes at this location.",
    "observed_share": "Of them, the share with the outcome (0 to 1).",
    "events": "Crashes at this location with the outcome.",
    "provinces_with_events": "Provinces with at least one such crash: the clusters the "
    f"location's interval rests on. With fewer than {models.MIN_EVENT_PROVINCES} it has none, nor "
    f"with an effective_df below {models.MIN_EFFECTIVE_DF}.",
    "largest_province": "INE code of the province with more of the location's crashes than any "
    "other.",
    "largest_province_share": "That province's share of the location's crashes (0 to 1).",
    "log_odds": "Log odds ratio of the location against the reference: the coefficient of its "
    "own level in the model refitted with zone and road type as one factor (a level for each "
    f"combination with at least {features.MIN_LEVEL_CRASHES:,} crashes, the others pooled in one "
    "level that is fitted but not reported) in place of their two terms, every other predictor as "
    "before, so that it rests on the location's own crashes.",
    "se": "Standard error of log_odds (clustered); empty where the location has no interval.",
    "odds_ratio": "exp(log_odds): the odds of the outcome at this location against an urban "
    "street, other predictors held equal.",
    "or_low": _ODDS_COLUMNS["or_low"],
    "or_high": _ODDS_COLUMNS["or_high"],
    **_EFFECTIVE_COLUMNS,
}

# The counts and rates of the speed tables, for one row's roads and years.
_SPEED_RATES = {
    "speed_crashes": "Injury crashes with inappropriate speed recorded: officers marked a speed "
    "infraction as having influenced the crash or named inappropriate speed as a factor in it.",
    "speed_deaths": "Deaths within 30 days in those crashes.",
    "other_crashes": "Injury crashes without inappropriate speed recorded.",
    "other_deaths": "Deaths within 30 days in those crashes.",
    "share_of_crashes": "speed_crashes as a share of all injury crashes (0 to 1).",
    "share_of_deaths": "speed_deaths as a share of all deaths (0 to 1).",
    "speed_deaths_per_100": "Deaths per 100 injury crashes with speed recorded.",
    **_bounds("speed", "speed_deaths_per_100", GARWOOD),
    "other_deaths_per_100": "Deaths per 100 injury crashes without speed recorded.",
    **_bounds("other", "other_deaths_per_100", GARWOOD),
}
_SPEED_SCOPE = "DGT's speed-factor report covers Spain without Catalonia and the Basque Country."
_SPEED_ABOUT = f"{_SPEED_SCOPE} Deaths are within 30 days of the crash."
# The site labels DGT's whole urban zone "Urban streets"; the speed and factor tables say what
# else it holds.
_URBAN_ZONE = (
    "Urban is DGT's whole urban zone: streets, the stretches of interurban roads through towns, "
    "and urban motorways and dual carriageways (speed_urban_parts gives the crashes and deaths of "
    "each in the speed report's provinces)."
)
# The first year of the crash records, and so of every row that takes its totals from them.
_RECORDS_FROM = min(MICRODATA_YEARS)

_TREND_COLUMNS = {
    "observed": "Deaths within 30 days in the year.",
    "expected": "Deaths the trend expects for the year: the fitted trend up to the last fitted "
    "year, the projection after it.",
    "low": "Lower end of the trend's 95% prediction interval, in deaths.",
    "high": "Upper end of the trend's 95% prediction interval, in deaths.",
    "ratio": "observed ÷ expected.",
    "range_low": "low ÷ expected: the lower end of the prediction interval read as a ratio, to "
    "set beside ratio (not a range across assumptions).",
    "range_high": "high ÷ expected: the upper end of the prediction interval read as a ratio.",
    "outside_interval": "True when observed lies outside the prediction interval.",
}
# A long-run range is too narrow to mark a year as unusual beyond the horizon at which ranges built
# the same way held before the pandemic (longrun_series' held_horizon).
_BEYOND_HELD = (
    " Before the pandemic, ranges built this way held only as far ahead as longrun_series' "
    "held_horizon (longrun_projection_backtest), so further ahead True does not mark an unusual "
    "year."
)

_BASE = risk_trends.BASE_YEAR
_FIT_YEARS = _span(risk_trends.FIRST_YEAR, _BASE)
_FUEL_FROM = risk_trends.LONG_RUN_MEASURES["road_fuel"][2]
_KM_FIT = _span(risk_trends.KM_FIRST_YEAR, _BASE)
_DGT_YEARS = _span(min(MICRODATA_YEARS), max(MICRODATA_YEARS))
# The audit tables of DGT's coding count its records as published.
_AS_PUBLISHED = (
    "It counts DGT's records as published, the Catalan records with placeholders for the "
    "crash's circumstances among them (dgt_coding.placeholder_records), which the study's counts "
    "of crashes leave out."
)
# The tables of the association model leave them out, as the model does.
_NO_PLACEHOLDERS = (
    "The Catalan records with placeholders for the crash's circumstances "
    "(dgt_coding.placeholder_records) are left out."
)
# The road types of the group "other" (derive.ROAD_GROUP_BY_TYPE).
_OTHER_ROADS = (
    "service and slip roads, local tracks, enclosed areas, cycle paths and tracks, and roads coded "
    "other"
)
# How DGT estimated a year's kilometres (risk_trends.KM_METHODS).
_KM_METHOD = (
    "How DGT estimated that year's kilometres, from its reports; years with the same words were "
    "estimated by the same approach, the later of them with the models refitted and some "
    "variables changed."
)
_ROLLING = _span(min(severity_model.ROLLING_TEST_YEARS), max(severity_model.ROLLING_TEST_YEARS))
_EMEF_YEARS = _span(min(exposure.CONTEMPORARY_YEARS), max(exposure.CONTEMPORARY_YEARS))
_BCN_YEAR = barcelona.YEAR
_POINTS = policy.INTERVENTIONS["points_licence"]
_BREAK = f"{_POINTS.date:%B %Y}"
_POST = _POINTS.post_months
_POINTS_WINDOW = f"{_POINTS.pre_start:%B %Y} to {_POINTS.post_end:%B %Y}"
_FORMS = ", ".join(f"{key} ({spec.label.lower()})" for key, spec in policy.PRETREND_FORMS.items())
# A single fit's interval comes from its quasi-Poisson standard errors; an estimate averaged over
# the forms of pre-trend has Burnham and Anderson's unconditional standard error, which adds the
# spread between the forms to their own errors.
_POINTS_INTERVAL = Interval(
    "nominal 95% interval",
    "from the quasi-Poisson standard errors of a single fit, or, for an estimate averaged over "
    "the forms of pre-trend, from Burnham and Anderson's unconditional standard error, which adds "
    "the spread between the forms",
)
_KNOT_COLUMNS = {
    "knot1": "Month of the first bend or change of level (empty for a straight line or a curve).",
    "knot2": "Month of the second bend (two bends only; empty for the other forms).",
}
_TREND_SHAPE_COLUMNS = {
    "slope_before": "The fitted pre-trend's change per year at the start of the window "
    "(proportional).",
    "slope_after": "Its change per year in the last month before the break.",
    "level_shift": "Its change of level at the knot (proportional), for the forms with one; "
    "empty for the others.",
}
# The changes every estimate of the points licence reports, as proportional changes.
_POINTS_CHANGE_COLUMNS = {
    "post_months": "Months from the break over which mean_change is averaged; end_change is the "
    "last of them.",
    "level_change": "The change in the month of the break: exp(the level term) − 1.",
    **_bounds("level", "level_change", _POINTS_INTERVAL),
    "slope_change_annual": "The change in the trend after the break, per year: exp(12 × the "
    "monthly slope term) − 1.",
    **_bounds("slope", "slope_change_annual", _POINTS_INTERVAL),
    "mean_change": "The change averaged over the post_months months from the break.",
    **_bounds("mean", "mean_change", _POINTS_INTERVAL),
    "end_change": "The change in the last of those months.",
    **_bounds("end", "end_change", _POINTS_INTERVAL),
    "months_to_zero": "Month from the break in which the fitted change returns to zero; empty "
    "if it does not.",
}
_SCATTER = _span(*risk_trends.SCATTER_YEARS)
# The columns of the trend reading and of its backtest.
_TREND_READING_COLUMNS = {
    "outcome": "deaths_30d, hospitalised_30d or hospitalised_without_pmv_other (see risk_index).",
    "outcome_label": "The outcome in words.",
    "denominator": "count (none), residents or road_fuel.",
    "denominator_label": "The denominator and its scale in words.",
    "first_year": "First year of the trend's fit.",
    "last_year": "Last year of the trend's fit.",
    "dispersion": "The outcome's Pearson dispersion over those years, at least 1 "
    "(risk_dispersion), at which the trend's scale is fixed.",
    "df_resid": "Its residual degrees of freedom: the Student's t of the intervals.",
    "year": "Calendar year.",
    "count": "The outcome's count in the year.",
    "exposure": "Residents on 1 July (INE), or road fuel sold in tonnes (CORES); empty "
    "for the count.",
    "expected": "The count the trend expects for the year, at the year's own exposure.",
    "ratio_to_trend": "count ÷ expected.",
    "ratio_to_trend_low": "Lower end of the 95% interval of ratio_to_trend, centred on it: "
    "the trend's own uncertainty plus an ordinary year's scatter around it (dispersion ÷ "
    "expected) on the log scale, with Student's t on df_resid.",
    "ratio_to_trend_high": "Upper end of that interval.",
    "range_low": "The same spread around 1: where a year on the trend would fall (lower "
    "end). It is not a range across assumptions.",
    "range_high": "Upper end of that range.",
    "trend_annual_change": "The trend's change per year (−0.02 = −2% a year).",
}
_SEX_YEARS = _span(min(driver_risk.SEX_POOL_YEARS), max(driver_risk.SEX_POOL_YEARS))
# Whom the counts of drivers by sex and age hold (driver_risk.driver_counts_by_sex), and what the
# intervals of their rates and ratios allow for.
_SEX_COUNTED = (
    "Drivers whose sex or age is not recorded are left out; drivers with a foreign licence or none "
    "count among the drivers involved and killed. The intervals allow for chance in the counts "
    "only, not for differences between the years pooled."
)
_DRIVER_SCOPE = (
    f"motor (drivers of motor vehicles: {driver_risk.MOTOR_SCOPE}; cyclists, riders of personal "
    "mobility vehicles, and drivers of trams, trains and unknown vehicles left out) or car "
    "(private cars; taxis and ride-hailing cars left out)."
)
_PROFILE_YEARS = _years(seasonality.PROFILE_YEARS)
_LOCKDOWN_BASE = _years(seasonality.LOCKDOWN_BASELINE)
_KM_YEAR = vehicles.KM_YEAR
_RISK_YEAR = national.YEAR

# The month effects of the seasons page, for one set of pooled years.
_MONTH_EFFECT_COLUMNS = {
    "month": "Month number, 1 to 12.",
    "month_label": "Month name.",
    "rate_ratio": "The month's rate against the average month (1 = an ordinary month).",
    "low": "Lower end of the 95% interval of rate_ratio, for the month taken alone, on the "
    "overdispersed (quasi-Poisson) scale, with Student's t on df_resid.",
    "high": "Upper end of that interval.",
    "p_value": "Two-sided p-value of the month's difference from the average month, from the same "
    "Student's t as the interval.",
    "p_holm": "p_value adjusted by Holm's method for the twelve months compared under the same "
    "exposure and over the same years.",
    "dispersion": "Pearson dispersion of the model.",
    "df_resid": "Residual degrees of freedom of the model.",
    "first_year": "First year pooled.",
    "last_year": "Last year pooled.",
    "n_years": "Years pooled.",
    "years": "The years pooled.",
}


def _lockdown_columns(baseline: str) -> dict[str, str]:
    """A month of the lockdown year against the same month of ``baseline``, per day."""
    deaths_interval = Interval(
        "95% interval",
        "it allows for chance in the death counts only, quasi-Poisson with the dispersion of the "
        "month model of deaths per day and Student's t on that model's residual degrees of freedom",
    )
    per_tonne_interval = Interval(
        "95% interval",
        "it allows for chance in the death counts only, quasi-Poisson with the dispersion of the "
        "month model per tonne of road fuel and Student's t on that model's residual degrees of "
        "freedom, the fuel sold taken as fixed",
    )
    return {
        "days": "Days in the month.",
        "deaths": f"Deaths within 30 days in the month of {seasonality.LOCKDOWN_YEAR}.",
        "deaths_baseline": "The deaths within 30 days the month would have had at the mean daily "
        f"rate of the same month in {baseline}.",
        "deaths_change": "deaths ÷ deaths_baseline − 1.",
        **_bounds("deaths_change", "deaths_change", deaths_interval),
        "road_fuel_tonnes_change": "Road fuel sold per day in the month ÷ its mean per day in "
        f"the same month of {baseline} − 1.",
        "petrol_tonnes_change": "The same for petrol sold. It describes the mix of the fuel sold "
        "and divides nothing.",
        "diesel_tonnes_change": "The same for diesel sold, which also divides nothing.",
        "deaths_per_road_fuel_tonnes_change": "The change in deaths per tonne of road fuel: "
        "(1 + deaths_change) ÷ (1 + road_fuel_tonnes_change) − 1.",
        **_bounds(
            "deaths_per_road_fuel_tonnes_change",
            "deaths_per_road_fuel_tonnes_change",
            per_tonne_interval,
        ),
    }


_RISK_OUTCOMES = (
    "deaths_30d (deaths within 30 days), hospitalised_30d (people admitted to hospital for more "
    "than 24 hours, counted at 30 days), hospitalised_without_pmv_other (the same without the "
    "riders of personal mobility vehicles, which burn no road fuel and have a column of their own "
    "only from 2020, and those of other vehicles, the group most likely to have held them before) "
    "or crashes (injury crashes)."
)

TABLES: dict[str, Table] = {
    # ------------------------------------------------------------------ long-run trends
    "longrun_series": Table(
        "Deaths within 30 days each year against the pre-pandemic trend, for two measures: the "
        "count, and deaths per tonne of road fuel, whose trend is converted back into deaths. "
        f"The trend is fitted to {_FIT_YEARS} (fuel from {_FUEL_FROM}) and its last segment "
        "projected from the year after. A projected year's prediction interval allows for the "
        "scatter of the segment's years and the uncertainty of its slope, not for the trend "
        "changing course. One row per measure and year.",
        ("dgt", "cores"),
        {
            "measure": "count, or road_fuel (deaths per tonne of road fuel sold).",
            "measure_label": "The measure in words: what the trend is fitted to. The rate "
            "columns give its unit.",
            "numerator": "The deaths counted: deaths_30d, within 30 days.",
            "year": "Calendar year.",
            **_TREND_COLUMNS,
            "period": "fitted (on the trend's own years) or projected.",
            "horizon": "Years after the last fitted year: 1 for the first projected year, zero "
            "or less for the fitted years.",
            "held_horizon": "How many years ahead the measure's ranges, built the same way, held "
            "before the pandemic (longrun_projection_backtest): at every horizon up to it they "
            "missed no more years than a 95% range leaves to chance (an exact binomial test at "
            "5%, approximate because neighbouring origins are fitted to nearly the same years, "
            "so their misses are correlated). Beyond it outside_interval does not mark an "
            "unusual year: the interval assumes the trend went on, and before the pandemic trends "
            "changed course that far ahead. The rebuilt ranges carry the scatter of their own "
            "years and were mostly wider than these, so within it a year outside its range is "
            "also set against how far the rebuilt projections strayed.",
            "projection_start": "First year of the last segment, refitted on its own years and "
            "projected.",
            "projection_annual_change": "Annual change of that refitted segment (0.01 = 1% a "
            "year).",
            "projection_dispersion": "Pearson dispersion of that refit (how many times a "
            "Poisson count's variance the deaths scatter).",
            "projection_df": "Residual degrees of freedom of that refit; the prediction "
            "interval uses Student's t on them.",
            "observed_rate": "observed as a rate in rate_unit: deaths for the count, deaths per "
            "million tonnes of road fuel for road_fuel.",
            "expected_rate": "expected in the same unit.",
            "rate_unit": "The unit of observed_rate and expected_rate. The other columns are in "
            "deaths.",
        },
    ),
    "longrun_segments": Table(
        "The turning points the joinpoint search chose for each measure, and each segment's "
        f"annual change, fitted to {_FIT_YEARS} (fuel from {_FUEL_FROM}). One row per measure and "
        "segment.",
        ("dgt", "cores"),
        {
            "measure": "count, or road_fuel (deaths per tonne of road fuel sold).",
            "measure_label": "The measure in words.",
            "start": "First year of the segment.",
            "end": "Last year of the segment (the next segment starts in it).",
            "annual_change": "Fitted annual change of deaths (or of deaths per tonne) in the "
            "segment (−0.05 = −5% a year).",
            "low": "Lower end of the 95% interval of annual_change (quasi-Poisson, Student's t "
            "on the fit's residual degrees of freedom), the turning points taken as known and the "
            "years as independent.",
            "high": "Upper end of that interval.",
            "dispersion": "Pearson dispersion of the whole fit (at least 1).",
        },
    ),
    "longrun_projection_sensitivity": Table(
        f"How the reading of each year after {_BASE} moves under other reasonable projections: the "
        "main one, the last segment started a year before or after the measure's own turning point "
        "or where the other measure puts its own, and deaths within 24 hours with their own "
        "turning points. One row per measure, variant and projected year.",
        ("dgt", "cores"),
        {
            "measure": "count, or road_fuel (deaths per tonne of road fuel sold).",
            "measure_label": "The measure in words.",
            "variant": "main, start_<year> (the last segment started in that year) or deaths_24h.",
            "variant_label": "The variant in words.",
            "deaths": "The deaths counted: within 30 days, or within 24 hours.",
            "breaks": "Turning points of the joinpoint fit the variant uses.",
            "segment_start": "First year of the projected segment.",
            "annual_change": "Annual change of the projected segment.",
            **_bounds("annual_change", "annual_change (Student's t)", "95% interval"),
            "dispersion": "Pearson dispersion of the segment's refit.",
            "df": "Its residual degrees of freedom.",
            "interval_quantile": "The Student's t quantile the prediction interval uses.",
            "year": "Projected year.",
            **_TREND_COLUMNS,
            "observed": "Deaths in the year, counted as the variant counts them.",
            "outside_interval": _TREND_COLUMNS["outside_interval"] + _BEYOND_HELD,
        },
    ),
    "longrun_projection_backtest": Table(
        "How the long-run projection's ranges fared before the pandemic, for each measure: the "
        "projection rebuilt with the data up to each origin year alone (the "
        "turning points searched on those years, the last segment refitted and projected as many "
        "years ahead as longrun_series projects past the end of its fit, with the same 95% "
        "prediction interval), and each projected year's observed deaths read against it. Values "
        "are in deaths, as in longrun_series. One row per measure, origin and projected year.",
        ("dgt", "cores"),
        {
            "measure": "count, or road_fuel (deaths per tonne of road fuel sold).",
            "measure_label": "The measure in words.",
            "origin": "The last year of the data the projection is built from.",
            "breaks": "Turning points the joinpoint search chose on the years up to origin; "
            "empty where it chose none.",
            "segment_start": "First year of the last segment, refitted alone and projected.",
            "annual_change": "Annual change of that refit (0.01 = 1% a year).",
            "dispersion": "Pearson dispersion of the refit.",
            "df": "Its residual degrees of freedom; the prediction interval uses Student's t on "
            "them.",
            "year": "Projected year.",
            "horizon": "year − origin.",
            **_TREND_COLUMNS,
        },
    ),
    "longrun_efficiency": Table(
        f"The per-fuel reading of each year after {_BASE} if kilometres per tonne of fuel had grown "
        "faster than in the last pre-pandemic segment by a hypothetical extra amount a year. The "
        "gains are a grid, not estimates: no series measures kilometres per tonne on all roads. "
        "One row per hypothetical gain and year.",
        ("dgt", "cores"),
        {
            "hypothetical_extra_annual_gain": "Extra annual growth of kilometres per tonne from "
            f"{_BASE + 1} (0.01 = 1% a year); 0 is the main reading.",
            "year": "Projected year.",
            "ratio": "Deaths per implied kilometre against the trend: longrun_series' road_fuel "
            f"ratio divided by (1 + gain) to the power of the years since {_BASE}.",
            "ratio_low": "observed ÷ (the upper end of the trend's 95% prediction interval × the "
            "same factor). With ratio_high it brackets ratio, and the year lies outside the "
            "trend's range exactly when the pair excludes 1. It is the prediction interval read "
            "from the observed count: not a sampling interval of ratio, and not longrun_series' "
            "range_low, which reads the interval against the expected count.",
            "ratio_high": "observed ÷ (the lower end of that interval × the factor).",
            "outside_interval": "True when the year lies outside the trend's prediction "
            "interval under that gain." + _BEYOND_HELD,
        },
    ),
    "longrun_km_panel": Table(
        "Interurban deaths within 30 days beside the measured vehicle-kilometres of the "
        "interurban roads of the State, the regions and the provincial councils, and beside the "
        "road fuel sold in the whole of Spain, every year DGT's yearbook and the Ministry's table "
        "1.2.14 both cover. The deaths include those on interurban roads run by municipalities and "
        "other bodies, whose kilometres the Ministry does not count (longrun_km_coverage gives "
        "their share). longrun_km_check fits its trends to these figures. One row per year.",
        ("dgt", "transportes", "cores"),
        {
            "year": "Calendar year.",
            "deaths_interurban": "Interurban deaths within 30 days, from DGT's yearbook.",
            "vehicle_km": "Vehicle-kilometres on those roads in the year.",
            "road_fuel_tonnes": "Petrol and diesel for road use sold in Spain, tonnes: fuel for "
            "every road, streets included.",
            "km_per_tonne": "vehicle_km ÷ road_fuel_tonnes. It sets interurban kilometres against "
            "the fuel of every road: it shows how the two exposures diverge and is not a measure "
            "of fuel economy.",
            "deaths_per_bn_km": "deaths_interurban per billion vehicle_km.",
            "comparable": f"True from {risk_trends.KM_FIRST_YEAR}, when the Ministry's figures "
            "begin to follow a new road inventory: the kilometres of the years before are not "
            "comparable with the later ones.",
        },
    ),
    "longrun_km_check": Table(
        "Interurban deaths within 30 days against a trend fitted with measured interurban "
        "vehicle-kilometres as exposure (per_km), and, as a diagnostic of the fuel proxy, with "
        f"national road fuel (per_fuel), whose scope does not match the deaths. Fitted to "
        f"{_KM_FIT} and projected after. One row per measure and year.",
        ("dgt", "transportes", "cores"),
        {
            "measure": "per_km or per_fuel.",
            "measure_label": "The measure in words.",
            "year": "Calendar year.",
            **_TREND_COLUMNS,
            "observed": "Interurban deaths within 30 days in the year.",
            "outside_interval": _TREND_COLUMNS["outside_interval"] + " These series start too "
            "late for a backtest of their own." + _BEYOND_HELD,
            "projected": "True for a projected year.",
            "breaks": "Turning points of the joinpoint fit.",
            "last_segment_start": "First year of the fit's last segment.",
            "last_segment_annual_change": "Annual change of that segment in the joinpoint fit.",
            "projection_start": "First year of the segment refitted alone and projected.",
            "projection_annual_change": "Annual change of that refit.",
            "projection_df": "Its residual degrees of freedom (Student's t).",
        },
    ),
    "longrun_km_coverage": Table(
        "How many interurban deaths within 30 days are on roads the measured kilometres leave "
        "out: those run by municipalities and other bodies. From DGT's crash records, which "
        "record the road's owner and its name. One row per year.",
        ("dgt",),
        {
            "year": "Calendar year.",
            "deaths_microdata": "Interurban deaths in the crash records, in DGT's interurban zone.",
            "deaths_read_interurban": "Deaths on Barcelona's rondes (B-10 and B-20) that the "
            "records name and put in an urban zone in the years that code the rondes as urban "
            "roads, which the share reads as interurban, as the road-type comparison does "
            "(dgt_coding.read_as_interurban).",
            "deaths_placeholder": "Of deaths_microdata, the deaths of the Catalan records whose "
            "circumstances are placeholders, most of them with no road named "
            "(dgt_coding.placeholder_records), counted in neither of the two groups below.",
            "deaths_counted_network": "Of the others, on roads of the State, the regions and the "
            "provincial councils, whose kilometres the Ministry counts: by the owner code, and "
            "also by the road's name in the four Catalan provinces, whose records code the owner "
            "by the outcome, and in the three Basque provinces, whose records code the same "
            "road's owner differently from year to year (dgt_coding.NAME_RULES).",
            "deaths_named_in": "Of deaths_counted_network, the deaths that the road's name puts "
            "on those networks although their owner code does not: Catalan and Basque.",
            "deaths_named_in_basque": "Of deaths_named_in, the Basque ones (the rest are Catalan).",
            "deaths_municipal": "Of deaths_outside, on roads coded as run by municipalities.",
            "deaths_other_owner": "Of deaths_outside, on roads coded as other owners'.",
            "deaths_outside": "deaths_microdata + deaths_read_interurban − deaths_placeholder − "
            "deaths_counted_network: on roads the kilometres leave out, unspecified owners "
            "included.",
            "deaths_rest": "deaths_counted_network + deaths_outside outside the four Catalan and "
            "the three Basque provinces, whose owner codes change with the outcome or the year "
            "and are read by the road's name: there the owner code alone decides.",
            "deaths_outside_rest": "Of deaths_rest, those on roads the kilometres leave out.",
            "outside_share": "deaths_outside ÷ (deaths_counted_network + deaths_outside) (0 to 1).",
            "outside_share_rest": "deaths_outside_rest ÷ deaths_rest (0 to 1): the same share "
            "without the Catalan and Basque provinces.",
            "deaths_series": "DGT's yearbook count of interurban deaths, against which the "
            "records are checked.",
        },
    ),
    "risk_annual_panel": Table(
        "DGT's yearly counts of injury crashes, deaths and people admitted to hospital beside the "
        "two national denominators, residents and road fuel, every year from "
        f"{risk_trends.FIRST_YEAR}: the counts and exposures risk_index and longrun_series are "
        "computed from. One row per year.",
        ("dgt", "ine", "cores"),
        {
            "year": "Calendar year.",
            "deaths_30d": "Deaths within 30 days: counted from "
            f"{risk_trends.DEATHS_30D_COUNTED_FROM}; before then DGT estimated those after the "
            "first 24 hours as percentages of the people admitted to hospital, revised in "
            f"{_years(risk_trends.DEATHS_30D_FACTORS_REVISED)}.",
            "hospitalised_30d": "People admitted to hospital for more than 24 hours, counted "
            "at 30 days.",
            "crashes": "Injury crashes.",
            "crashes_interurban": "Of them, those on interurban roads.",
            "crashes_urban": "Of the crashes, those in towns.",
            "deaths_24h": "Deaths within 24 hours, which the police counted in every year.",
            "hospitalised_interurban": "Of hospitalised_30d, those in crashes on interurban roads.",
            "hospitalised_urban": "Of hospitalised_30d, those in crashes in towns.",
            "hospitalised_pmv": "Of hospitalised_30d, the riders of personal mobility vehicles "
            "(electric scooters and the like); empty in the years before the yearbook gives them "
            "a column.",
            "hospitalised_pmv_other": "Of hospitalised_30d, those riders and the drivers and "
            "passengers of other vehicles, the group most likely to have held them before they "
            "had a column.",
            "hospitalised_motorcycle": "Of hospitalised_30d, the drivers and passengers of "
            "motorcycles.",
            "hospitalised_without_pmv_other": "hospitalised_30d − hospitalised_pmv_other.",
            "residents": "Residents on 1 July; empty in the years before INE's series read here "
            "starts.",
            "road_fuel_tonnes": "Petrol and diesel for road use sold in Spain, tonnes; empty in "
            "the years before CORES's series starts.",
        },
    ),
    "risk_index": Table(
        "Deaths within 30 days, people admitted to hospital for more than 24 hours (counted at "
        "30 days, also without the riders of personal mobility and other vehicles) and injury "
        "crashes, each as a count, per 100,000 residents and per million "
        "tonnes of road fuel, every year from "
        f"{risk_trends.BASE_YEAR}, with the change against {risk_trends.BASE_YEAR}. One row per "
        "outcome, denominator and year. The pages judge a change by the interval that allows "
        "for an ordinary year's variation (ratio_low_yty, ratio_high_yty); the Poisson intervals "
        f"allow for chance alone. In the rows of {risk_trends.BASE_YEAR}, "
        "which compare the year with itself, the ratio and both its intervals are 1.",
        ("dgt", "ine", "cores"),
        {
            "outcome": _RISK_OUTCOMES,
            "outcome_label": "The outcome in words.",
            "denominator": "count (none), residents or road_fuel.",
            "denominator_label": "The denominator and its scale in words.",
            "year": "Calendar year.",
            "count": "The outcome's count in the year.",
            "exposure": "Residents on 1 July (INE), or road fuel sold in tonnes (CORES); empty "
            "for the count.",
            "rate": "count per 100,000 residents, or per million tonnes of road fuel; the "
            "count itself where there is no denominator.",
            **_bounds("rate_poisson", "rate", GARWOOD),
            "ratio_to_base": f"rate ÷ the rate in {risk_trends.BASE_YEAR}.",
            **_bounds("ratio_poisson", "ratio_to_base", LOG_POISSON),
            "ratio_low_yty": "Lower end of the 95% interval of ratio_to_base allowing for an "
            f"ordinary year's variation: the Poisson interval widened by the outcome's "
            f"{_SCATTER} dispersion (risk_dispersion), with Student's t. The pages read changes "
            "against this pair.",
            "ratio_high_yty": "Upper end of that interval.",
            "p_value": "Two-sided p-value of the same Student's t test of no change: below 0.05 "
            "exactly when ratio_low_yty and ratio_high_yty exclude 1.",
            "index": f"100 × ratio_to_base ({risk_trends.BASE_YEAR} = 100).",
        },
    ),
    "risk_trend_reading": Table(
        "Deaths within 30 days and people admitted to hospital (counted at 30 days, also without "
        "the riders of personal mobility and other vehicles), each as a count, per 100,000 "
        "residents and per million tonnes of road fuel, every year after "
        f"{risk_trends.SCATTER_YEARS[1]} against a log-linear Poisson trend fitted over "
        f"{_SCATTER} and continued: did "
        "the rate keep to the course it was on? Injury crashes are left out, because their "
        "rise over those years is almost all a step in recorded urban crashes. "
        "risk_trend_reading_backtest rebuilds each reading over earlier stretches, whose ranges "
        "carry each stretch's own scatter and can be far wider than these. One row per outcome, "
        "denominator and year.",
        ("dgt", "ine", "cores"),
        _TREND_READING_COLUMNS,
    ),
    "risk_trend_reading_backtest": Table(
        "How the ranges of risk_trend_reading fared before the pandemic: the same reading rebuilt "
        f"over every earlier stretch as long as {_SCATTER}, each with its own scatter factor, from "
        "the first stretch of the series (of the denominator's years, for residents and road "
        "fuel) to the last whose projected years all fall before "
        f"{risk_trends.BASE_YEAR + 1}, and read as many years ahead as risk_trend_reading's last "
        "year lies from the end of its trend. At a horizon, the ranges hold where they missed no "
        "more years than a 95% range leaves to chance (an exact binomial test at 5%, approximate "
        "because neighbouring stretches share most of their years, so their misses are "
        "correlated). Each stretch's ranges carry its own scatter, so where a stretch scattered "
        "more than the published reading's years its ranges are wider, and ranges that held "
        "here do not show that the published ones hold; ratio_to_trend can be read against the "
        "published ranges at the same horizon instead. One row per outcome, denominator, "
        "stretch and projected year.",
        ("dgt", "ine", "cores"),
        {
            **_TREND_READING_COLUMNS,
            "first_year": "First year of the stretch the trend is fitted over.",
            "last_year": "Last year of that stretch.",
            "dispersion": "The outcome's Pearson dispersion over the stretch, at least 1, at "
            "which the trend's scale is fixed.",
            "year": "Projected year.",
            "horizon": "year − last_year.",
            "outside_interval": "Whether the year's count lay outside its range: ratio_to_trend "
            "below range_low or above range_high.",
        },
    ),
    "risk_dispersion": Table(
        f"How much each annual count scattered around its trend in {_SCATTER}, against what "
        "Poisson chance alone gives. One row per outcome.",
        ("dgt",),
        {
            "outcome": _RISK_OUTCOMES,
            "outcome_label": "The outcome in words.",
            "first_year": "First year of the fit.",
            "last_year": "Last year of the fit.",
            "dispersion": "pearson_dispersion, at least 1: the factor that widens the "
            "intervals of risk_index.",
            "pearson_dispersion": "Pearson chi-square of a log-linear Poisson trend ÷ its "
            "residual degrees of freedom (2 = twice a Poisson count's variance).",
            "df_resid": "Residual degrees of freedom of the trend.",
            **_bounds("dispersion", "pearson_dispersion", "95% chi-square interval"),
            "t_quantile": "The Student's t quantile risk_index uses on df_resid.",
            "mean_count": "Mean annual count over the years.",
        },
    ),
    "risk_frequency_severity": Table(
        "Deaths per unit of road fuel split two ways, into a frequency and a severity: injury "
        "crashes per unit of fuel × deaths per crash, and people admitted to hospital per unit "
        f"of fuel × deaths per admission. Indices with {risk_trends.FREQUENCY_SEVERITY_BASE} = "
        "100. One row per year. Deaths and admissions are counted at 30 days; an admission is a "
        "stay in hospital of more than 24 hours.",
        ("dgt", "cores"),
        {
            "year": "Calendar year.",
            "crashes": "Injury crashes.",
            "deaths_30d": "Deaths within 30 days.",
            "hospitalised_30d": "People admitted to hospital for more than 24 hours, counted "
            "at 30 days.",
            "road_fuel_tonnes": "Petrol and diesel for road use sold in Spain, tonnes.",
            "crashes_per_kt_fuel": "Injury crashes per thousand tonnes of road fuel.",
            "deaths_per_100_crashes": "Deaths per 100 injury crashes.",
            "hospitalised_per_100_crashes": "Admissions per 100 injury crashes.",
            "deaths_per_mt_fuel": "Deaths per million tonnes of road fuel.",
            "hospitalised_per_kt_fuel": "Admissions per thousand tonnes of road fuel.",
            "deaths_per_100_hospitalised": "Deaths per 100 admissions.",
            "frequency_index": f"crashes_per_kt_fuel as an index "
            f"({risk_trends.FREQUENCY_SEVERITY_BASE} = 100).",
            "severity_index": "deaths_per_100_crashes as an index.",
            "deaths_per_fuel_index": "deaths_per_mt_fuel as an index; frequency_index × "
            "severity_index ÷ 100.",
            "hospitalised_per_fuel_index": "hospitalised_per_kt_fuel as an index.",
            "deaths_per_hospitalised_index": "deaths_per_100_hospitalised as an index; "
            "hospitalised_per_fuel_index × deaths_per_hospitalised_index ÷ 100 = "
            "deaths_per_fuel_index.",
        },
    ),
    "road_class_risk": Table(
        "Deaths within 30 days and injury crashes per billion vehicle-kilometres, motorways and "
        "dual carriageways against conventional roads, on the interurban networks whose "
        "kilometres the Ministry counts (State, regions, provincial councils). Interurban is DGT's zone and the "
        "2025 crashes on Barcelona's rondes it puts in towns (dgt_coding.read_as_interurban); the "
        "Catalan records of 2025 with placeholders for the crash's circumstances "
        "(dgt_coding.placeholder_records) count their deaths and no injury crash. One row per "
        "year and road class.",
        ("dgt", "transportes"),
        {
            "year": "Calendar year.",
            "road_class": "motorway (motorways, autopistas, toll or free, and dual carriageways, "
            "autovías), conventional "
            "(conventional roads with a single or a dual carriageway, and roads for motor vehicles, "
            "vías para automóviles) or other (the same networks' other kinds of "
            f"road: {_OTHER_ROADS}, with no kilometres).",
            "road_class_label": "The class in words.",
            "billion_vehicle_km": "Vehicle-kilometres on the class, billions (Ministry, table "
            "1.2.14); empty for other.",
            "deaths": "Deaths within 30 days in interurban crashes on the class's roads of those "
            "owners.",
            "deaths_squared_sum": "The sum over those records of each record's deaths squared: "
            "the variance of the death count when one crash can kill several people, which the "
            "intervals of a ratio between the classes use.",
            "injury_crashes": "Injury crashes there (the placeholder records counted as none).",
            "deaths_per_bn_km": "deaths per billion vehicle-km; empty for other.",
            "injury_crashes_per_bn_km": "injury_crashes per billion vehicle-km; empty for other.",
            "deaths_urban_crossings": "Deaths within 30 days on the class's roads of those owners "
            "where they run through a town (DGT's zone 2, urban crossings; the rondes read as "
            "interurban left out). They are not in deaths: the Ministry does not say whether its "
            "kilometres include those stretches.",
            "deaths_per_bn_km_with_crossings": "(deaths + deaths_urban_crossings) per billion "
            "vehicle-km: the rate if they do; empty for other.",
        },
    ),
    "road_class_other_roads": Table(
        "The interurban injury crashes on the networks whose kilometres the Ministry counts that "
        f"are in neither road class of road_class_risk ({_OTHER_ROADS}, "
        "which have no kilometres), by DGT road-type code and autonomous community, "
        "over the years of the kilometres, read as road_class_risk reads them. Deaths are within "
        "30 days. One row per year, road type and community.",
        ("dgt",),
        {
            "year": "Calendar year.",
            "road_type": "DGT's road-type code (TIPO_VIA).",
            "road_type_label": "The code in English (DGT's own label in Spanish).",
            "community": "Autonomous community of the crash's province.",
            "injury_crashes": "Injury crashes (the placeholder records counted as none).",
            "deaths": "Deaths within 30 days in them and in the placeholder records.",
            "deaths_numbered_road": "Of those deaths, the ones on a road whose name carries a "
            "number (N-634, BI-637, N-II and the like): a description only, which decides no "
            "crash's class or coverage.",
        },
    ),
    "road_class_owner_coding": Table(
        "How DGT's crash records code the owner of an interurban road (in DGT's interurban zone), "
        "by year, region (the four Catalan provinces, and the rest of Spain) and outcome, and how "
        "many crashes the measured networks' coverage counts, without the records with "
        "placeholders for the crash's circumstances (dgt_coding.placeholder_records). In the "
        "Catalan rows the share coded to a municipality or another body differs between fatal and "
        "other crashes. One row per year, region and outcome.",
        ("dgt",),
        {
            "year": "Calendar year.",
            "region": "Catalonia (its four provinces) or Spain outside Catalonia.",
            "fatal": "True for crashes with a death within 30 days.",
            "crashes": "Interurban injury crashes.",
            "owner_measured": "Of them, coded to the State, a region or a provincial council "
            "(owner codes 1 to 3), the networks whose kilometres the Ministry counts.",
            "owner_municipal": "Coded to a municipality (4).",
            "owner_other": "Coded to another body (5).",
            "owner_not_specified": "Coded to no owner.",
            "in_km_coverage": "Counted as on the measured networks: by the owner code, and also by "
            "the road's name in the Catalan provinces, whose records code the owner by the "
            "outcome, and in the Basque provinces, whose records code the same road's owner "
            "differently from year to year.",
        },
    ),
    "road_class_basque_owner_coding": Table(
        "How DGT's crash records code the owner of an interurban road (in DGT's interurban zone) "
        "in the three Basque provinces, by year and group of road: the same roads carry different "
        "owner codes in different years, so the measured networks' coverage reads a numbered "
        "Basque road from its name. Deaths are within 30 days. One row per year and group of road.",
        ("dgt",),
        {
            "year": "Calendar year.",
            "road_group": "The group's key: "
            + "; ".join(f"{key}, {label}" for key, label in road_class.BASQUE_ROAD_GROUPS.items())
            + ". The last is what the records say, not what the road is.",
            "road_group_label": "The group in words.",
            "crashes": "Interurban injury crashes.",
            "deaths": "Deaths within 30 days in them.",
            **{
                column: f"Of the crashes, coded to {_OWNERS[code]} (owner code {code})."
                for column, code in road_class.OWNER_COLUMNS.items()
            },
            "owner_not_specified": "Of the crashes, coded to no owner.",
            "in_km_coverage": "Crashes counted as on the measured networks: on a numbered road "
            "whatever the owner code, on a road the records do not name by the owner code.",
            "deaths_in_km_coverage": "Deaths in those crashes.",
        },
    ),
    # ------------------------------------------------------------------ seasons
    "season_profile": Table(
        "Deaths and three measures of road use by month, each as an index: every month's value "
        "divided by the mean month of its own year, times 100, then averaged over "
        f"{_PROFILE_YEARS}. Every value column is an index (the average month = 100), not a "
        "count or a quantity. One row per month.",
        ("dgt", "cores", "transportes"),
        {
            "month": "Month number, 1 to 12.",
            "month_label": "Month name.",
            "deaths_all": "Index of deaths within 30 days, all roads (average month = 100).",
            "deaths_interurban": "Index of deaths within 30 days on interurban roads.",
            "deaths_urban": "Index of deaths within 30 days on urban streets.",
            "road_fuel_tonnes": "Index of road fuel sold (petrol plus diesel).",
            "petrol_tonnes": "Index of petrol sold alone.",
            "toll_intensity": "Index of average daily traffic per kilometre on the state "
            "toll-motorway network.",
            "deaths_per_road_fuel_tonnes": "deaths_all ÷ road_fuel_tonnes × 100: 100 when a "
            "month's deaths are what its share of the year's fuel would predict.",
        },
    ),
    "season_month_effects": Table(
        "Each month's deaths against the average month, per day and per tonne of road fuel, "
        f"from quasi-Poisson models with a term for each year, pooled over {_PROFILE_YEARS}. "
        "Deaths are within 30 days. One row per exposure and month.",
        ("dgt", "cores"),
        {
            "exposure": "none (deaths per day) or road_fuel_tonnes (deaths per tonne of road "
            "fuel).",
            "exposure_label": "The exposure in words.",
            **_MONTH_EFFECT_COLUMNS,
        },
    ),
    "season_month_windows": Table(
        "Each month's deaths per tonne of road fuel against the average month, as in "
        "season_month_effects, in the published years and in other sets of years: each of "
        f"{_PROFILE_YEARS} left out in turn, and every year from "
        f"{seasonality.DEATHS_30D_COUNTED_FROM} (the first whose 30-day deaths DGT counted rather "
        f"than estimated) to {max(seasonality.PROFILE_YEARS)}, still without the pandemic years. "
        "One row per set of years and month.",
        ("dgt", "cores"),
        {
            "window": f"published ({_PROFILE_YEARS}), without_<year> (those years with one left "
            f"out) or from_{seasonality.DEATHS_30D_COUNTED_FROM}.",
            "left_out_year": "The year left out, in the without_<year> sets; empty otherwise.",
            "exposure": "road_fuel_tonnes (deaths per tonne of road fuel).",
            "exposure_label": "The exposure in words.",
            **_MONTH_EFFECT_COLUMNS,
        },
    ),
    "season_lockdown": Table(
        f"Each month of {seasonality.LOCKDOWN_YEAR} against the same month of {_LOCKDOWN_BASE}, "
        "per day, so that a February of 29 days is set against Februaries of 28: deaths within 30 "
        "days, road fuel sold and, to describe its mix, petrol and diesel sold. Changes are "
        "proportional (−0.10 = 10% lower). One row per month.",
        ("dgt", "cores"),
        {
            "month": "Month number, 1 to 12.",
            "month_label": "Month name.",
            **_lockdown_columns(_LOCKDOWN_BASE),
        },
    ),
    "season_lockdown_baselines": Table(
        f"{calendar.month_name[seasonality.LOCKDOWN_MONTH]} {seasonality.LOCKDOWN_YEAR} against "
        "every baseline of consecutive years that ends in "
        f"{seasonality.LOCKDOWN_YEAR - 1} and starts within the profile years, from "
        f"{seasonality.LOCKDOWN_YEAR - 1} alone to "
        f"{min(seasonality.PROFILE_YEARS)}–{seasonality.LOCKDOWN_YEAR - 1}, compared as in "
        "season_lockdown. One row per baseline.",
        ("dgt", "cores"),
        {
            "baseline_first": "First year of the baseline.",
            "baseline_last": "Last year of the baseline.",
            "n_years": "Years in the baseline.",
            "published": f"True for {_LOCKDOWN_BASE}, the baseline the seasons page reads.",
            "month": "Month number.",
            "month_label": "Month name.",
            **_lockdown_columns("the baseline years"),
        },
    ),
    # ------------------------------------------------------------------ the 2006 points licence
    "q8_points_series": Table(
        f"Monthly deaths within 30 days, {_POINTS_WINDOW}, around the points-based licence of "
        f"{_BREAK}, with the segmented model's fitted deaths and its projection with no change "
        "under each form of pre-trend, and both averaged over the forms with their "
        "weights. One row per month.",
        ("dgt",),
        {
            "period": "The month (its first day).",
            "deaths": "Deaths within 30 days in the month.",
            "post": f"True from {_BREAK}.",
            **{
                column: text
                for form, spec in policy.PRETREND_FORMS.items()
                for column, text in (
                    (
                        f"fitted_{form}",
                        f"Fitted deaths of the segmented model under the {form} pre-trend "
                        f"({spec.label.lower()}): a quasi-Poisson regression on that trend, "
                        "month-of-year terms and a change of level and of slope from "
                        f"{_BREAK}.",
                    ),
                    (
                        f"counterfactual_{form}",
                        "The same fit with the change left out: the deaths its pre-trend and "
                        "month terms project.",
                    ),
                )
            },
            "fitted_weighted": "The fitted series of every form averaged month by month on the log "
            "scale with the forms' weights (q8_points_pretrends).",
            "counterfactual_weighted": "The projections of every form averaged in the same way.",
        },
    ),
    "q8_points_fit": Table(
        f"The coefficients of the segmented model of monthly deaths, {_POINTS_WINDOW}, under "
        "each form of pre-trend: a quasi-Poisson regression on a constant, the "
        f"pre-trend, month-of-year terms and a change of level and of slope from {_BREAK}. One "
        "row per form and term.",
        ("dgt",),
        {
            "form": f"The form of pre-trend: {_FORMS}.",
            "term": "The model term: const; t (months since the window's first month); t2 (the "
            "curve's squared term, in years squared); t_hinge1 and t_hinge2 (the change of slope "
            "at each bend); t_shift1 (the change of level); post (the change of level from the "
            "break); post_t (the change of slope after it, per month); m2 to m12 (each month "
            "against January).",
            "estimate": "The coefficient on the log scale.",
            "se": "Its quasi-Poisson standard error: the Poisson one times the square root of the "
            "fit's Pearson dispersion, where that is above 1.",
            "low": "Lower end of its nominal 95% Wald interval on the log scale, from that "
            "standard error.",
            "high": "Upper end of that interval.",
            "label": "The term in words where it has one, otherwise the term.",
        },
    ),
    "q8_points_pretrends": Table(
        "The estimate under each form of pre-trend and under their weighted average. Each form "
        f"takes the knots that fit the months before {_BREAK} best by QAIC; its row gives that "
        f"fit to the earlier months, the segmented model under it over {_POINTS_WINDOW} and the "
        "serial correlation of the model's residuals. The last row, weighted, averages the "
        "forms with their weights; the columns that describe one fit are empty there. Changes are "
        "proportional (−0.10 = 10% fewer deaths than projected). One row per form, then the "
        "average.",
        ("dgt",),
        {
            "form": f"The form of pre-trend ({_FORMS}), or weighted for the average.",
            "label": "The form in words, with the month or months in which its trend changes.",
            **_KNOT_COLUMNS,
            "delta_qaic": f"Its QAIC on the months before {_BREAK} less the lowest QAIC of any "
            "candidate (q8_points_trend_choice).",
            "weight": "Its weight: exp(−delta_qaic ÷ 2) divided by the sum of that quantity over "
            "the forms; 1 in the weighted row.",
            **_TREND_SHAPE_COLUMNS,
            "window": "The months the segmented model is fitted to, first to last.",
            "n_months": "Number of months fitted.",
            **_POINTS_CHANGE_COLUMNS,
            "dispersion": "Pearson dispersion of the segmented fit.",
            "residual_lag1": "Lag-one autocorrelation of the segmented fit's Pearson residuals.",
            "ljung_box_min_p": "The smallest Ljung–Box p-value of those residuals over lags 1 to "
            f"{policy.LJUNG_BOX_LAGS}.",
            "durbin_watson": "Durbin–Watson statistic of those residuals (2 when they are "
            "uncorrelated).",
        },
    ),
    "q8_points_sensitivity": Table(
        f"The weighted estimate of the change from {_BREAK} under each specification of the "
        "model. Changes are proportional (−0.10 = 10% fewer deaths than projected). The "
        "specification with no slope term leaves the three slope columns empty. One row per "
        "specification.",
        ("dgt",),
        {
            "label": "The specification in words.",
            "variant": "The specification's key.",
            "family": "poisson (quasi-Poisson errors) or negative_binomial.",
            "window": "The months fitted, first to last.",
            "n_months": "Number of months fitted.",
            **_POINTS_CHANGE_COLUMNS,
            "second_break_change": f"Change at the second break, {_POINTS.second_break:%B %Y}, "
            "in the long variant only (empty in the others), averaged over the forms.",
        },
    ),
    "q8_points_trend_choice": Table(
        f"The candidate pre-trends fitted to the months before {_BREAK} alone, compared by QAIC: "
        "the best position of each form and the ten best candidates overall, best "
        "first. One row per candidate.",
        ("dgt",),
        {
            "form": f"The form of pre-trend: {_FORMS}.",
            "label": "The candidate in words, with the month or months in which its trend changes.",
            **_KNOT_COLUMNS,
            "n_parameters": "Parameters, each searched knot counted as one beyond its coefficient.",
            "deviance": "Poisson deviance of the fit.",
            "dispersion": "The one Pearson dispersion by which every candidate's log-likelihood "
            "is divided: that of the best-fitting candidate with most terms, at least 1.",
            "qaic": "Quasi-AIC (lower is better).",
            "delta_qaic": "qaic − the lowest qaic.",
            "best_of_form": "True for the best position of its form, the candidates the estimate "
            "averages.",
            "weight": "exp(−delta_qaic ÷ 2) over the sum for the best of each form; 0 for the "
            "other candidates.",
            **_TREND_SHAPE_COLUMNS,
        },
    ),
    "q8_points_calendar_placebo": Table(
        "The same estimate with its break at July of other years, when no licence came in, each "
        f"on a window of {policy.CALENDAR_PRE_MONTHS} months before the break and {_POST} from "
        f"it, and {_BREAK} refitted on the same shape; windows that hold the change or the "
        "pandemic months are left out. Each July is fitted two ways (design). Changes are "
        "proportional. One row per design and July.",
        ("dgt",),
        {
            "design": "weighted (the pre-trends chosen and weighted on the window's own "
            "earlier months, as the main estimate is) or straight (one straight pre-trend).",
            "break_date": "Month of the break.",
            "year": "Its year.",
            "level_change": "The change in the month of the break.",
            "low": _POINTS_INTERVAL.low("level_change"),
            "high": _POINTS_INTERVAL.high("level_change"),
            "mean_change": f"The change averaged over the {_POST} months from the break.",
            **_bounds("mean", "mean_change", _POINTS_INTERVAL),
            "is_true": f"True for {_BREAK}.",
            "rank": "Rank of level_change within the design, from the largest fall (1).",
            "mean_rank": "Rank of mean_change within the design, from the largest fall (1).",
            "n_fits": "Julys fitted in the design.",
        },
    ),
    "q8_points_calibration": Table(
        f"How the nominal intervals hold up at the placebo Julys, and an interval for {_BREAK} "
        "that uses the spread of the placebo estimates instead, for each design and for the "
        "change in the month of the break and the change averaged over the months after it. "
        "Neighbouring placebo windows share most of their months, so that spread is only a "
        "rough measure. One row per design and measure.",
        ("dgt",),
        {
            "design": "weighted or straight, as in q8_points_calendar_placebo.",
            "measure": f"step (the change in {_BREAK}) or mean (the change averaged over the "
            f"{_POST} months from it).",
            "year": "The true break's year.",
            "estimate": "Its change on the placebo window's shape (proportional).",
            "nominal_low": "Lower end of its nominal 95% interval.",
            "nominal_high": "Upper end of that interval.",
            "n_placebos": "Placebo Julys.",
            "n_excluding_zero": "Placebo Julys whose nominal interval excludes zero.",
            "expected_excluding_zero": "How many would if the intervals were right and nothing "
            "changed at those Julys: 5% of n_placebos.",
            "placebo_sd": "Standard deviation of the placebo estimates on the log scale.",
            "median_nominal_se": "Median standard error, on the log scale, of those same "
            "estimates.",
            "se_ratio": "placebo_sd ÷ median_nominal_se.",
            "t_quantile": "Student's t quantile on n_placebos − 1 degrees of freedom.",
            "calibrated_low": "Lower end of the 95% interval of the estimate from the placebos' "
            "spread: log(1 + estimate) − t_quantile × placebo_sd, as a proportional change.",
            "calibrated_high": "Upper end of that interval.",
        },
    ),
    "q8_points_transitions": Table(
        "The change across July in each year, with no model: deaths in the twelve months from "
        "July against the twelve before it. One row per year.",
        ("dgt",),
        {
            "year": "Calendar year.",
            "peak_month": "The month with most deaths in the year (number; the first on a tie).",
            "twelve_month_ratio": "log(deaths from July to the next June ÷ deaths in the twelve "
            "months before); empty where a month is missing.",
            "excluded": "True where the 24 months compared share a month with the pandemic "
            f"({policy.EXCLUDED_WINDOW[0]:%B %Y} to {policy.EXCLUDED_WINDOW[1]:%B %Y}); such "
            "years are left out of the ranking.",
            "rank": "Rank of twelve_month_ratio from the largest fall (1); empty for the years "
            "left out and those with a month missing.",
            "n_ranked": "Years ranked.",
        },
    ),
    "q8_points_forecast": Table(
        f"How far the {_POST} months from each July fall below a forecast from the "
        f"{policy.CALENDAR_PRE_MONTHS} months before it, a pre-trend and month-of-year terms with "
        "no intervention term, made two ways (design). One row per design and July.",
        ("dgt",),
        {
            "design": "weighted (the best of each pre-trend form chosen on those months, the "
            "forecasts averaged month by month on the log scale with their weights) or straight "
            "(one straight pre-trend).",
            "break_date": "Month of the July.",
            "year": "Its year.",
            "observed": f"Deaths within 30 days over the {_POST} months.",
            "predicted": "Deaths the forecast predicts for them.",
            "log_ratio": "log(observed ÷ predicted).",
            "is_true": f"True for {_BREAK}.",
            "rank": "Rank of log_ratio within the design, from the largest shortfall (1).",
            "n_fits": "Julys fitted in the design.",
        },
    ),
    "q8_points_window_starts": Table(
        f"The weighted estimate of the change from {_BREAK} with the fitting window opened in "
        f"January of each year from {min(policy.WINDOW_STARTS)} to {max(policy.WINDOW_STARTS)}, "
        "the pre-trends chosen and weighted again on each window's months before the break. "
        "Changes are proportional. One row per start.",
        ("dgt",),
        {
            "start_year": "The year whose January opens the window.",
            "window": "The months fitted, first to last.",
            "n_months": "Number of months fitted.",
            "best_form": "The form of pre-trend that fits that window's earlier months best.",
            "best_label": "That pre-trend in words, with the month or months in which it changes.",
            "best_knot1": "Month of its first bend or change of level (empty for a straight line "
            "or a curve).",
            "best_knot2": "Month of its second bend (two bends only; empty for the other forms).",
            **_POINTS_CHANGE_COLUMNS,
        },
    ),
    # ------------------------------------------------------------------ drivers
    "risk_national_rates": Table(
        f"Private-car drivers involved in injury crashes and killed within 30 days in Spain in "
        f"{_RISK_YEAR}, per billion kilometres driven, by age group, under each way of estimating "
        "the kilometres. No source measures kilometres by age: they are estimated from travel "
        "surveys (method). The published estimate is the average of the Barcelona-area and "
        "Madrid surveys; the others feed the ranges. One row per method and age group.",
        ("dgt", "emef", "crtm", "ine"),
        {
            "method": "How the kilometres by age are estimated: the average of the two surveys "
            "(published), a survey or part of one alone, or carried per licence holder (A: EMEF, "
            "province of Barcelona; A2: the same per licence holder; C: a part of the area, or "
            "the Madrid survey).",
            "group": "Driver age group. 18-29 pairs drivers aged 18-29 with the kilometres of "
            "residents aged 16-29.",
            "billion_km": f"The group's car-driver kilometres, billions, on DGT's {_RISK_YEAR} "
            "car total less taxis and ride-hailing cars.",
            "share_of_km": "The group's share of the kilometres (0 to 1).",
            "involved": "Drivers involved in injury crashes (DGT driver tables).",
            "involved_per_bn_km": "involved per billion km.",
            **_bounds("involved_per_bn_km", "involved_per_bn_km", CROSSED),
            "involved_ratio": "involved_per_bn_km ÷ that of drivers aged 45-64.",
            **_bounds("involved_ratio", "involved_ratio", CROSSED),
            "involved_per_bn_km_mc_se_low": _mc_se("involved_per_bn_km_low"),
            "involved_per_bn_km_mc_se_high": _mc_se("involved_per_bn_km_high"),
            "involved_ratio_mc_se_low": _mc_se("involved_ratio_low"),
            "involved_ratio_mc_se_high": _mc_se("involved_ratio_high"),
            "killed": "Drivers killed within 30 days.",
            "killed_per_bn_km": "killed per billion km.",
            **_bounds("killed_per_bn_km", "killed_per_bn_km", CROSSED),
            "killed_ratio": "killed_per_bn_km ÷ that of drivers aged 45-64.",
            **_bounds("killed_ratio", "killed_ratio", CROSSED),
            "killed_per_bn_km_mc_se_low": _mc_se("killed_per_bn_km_low"),
            "killed_per_bn_km_mc_se_high": _mc_se("killed_per_bn_km_high"),
            "killed_ratio_mc_se_low": _mc_se("killed_ratio_low"),
            "killed_ratio_mc_se_high": _mc_se("killed_ratio_high"),
            "involved_per_bn_km_allocated": "involved_per_bn_km with the drivers of unrecorded "
            "age spread across ages in proportion to those recorded.",
        },
    ),
    "risk_national_shares": Table(
        f"Each age group's share of Spain's car-driver kilometres in {_RISK_YEAR} under each way "
        "of estimating them. One row per method and age group.",
        ("emef", "crtm", "ine", "dgt"),
        {
            "method": "How the kilometres by age are estimated (as in risk_national_rates).",
            "group": "Age group: 18-29 (the kilometres of residents aged 16-29, matched to "
            "drivers aged 18-29), 30-44, 45-64 or 65+.",
            "share_of_km": "The group's share of the kilometres (0 to 1).",
            **_bounds(
                "share",
                "share_of_km",
                Interval(
                    "95% interval",
                    "the 2.5th and 97.5th percentiles over the surveys' bootstrap replicates",
                ),
            ),
        },
    ),
    "risk_national_ranges": Table(
        "For each age group, its ratio to drivers aged 45-64 per kilometre with its 95% sampling "
        "interval and, beside it, the lowest and highest ratio under the alternative assumptions "
        "tried. A range is the spread of the alternatives, not a confidence interval and not a "
        "bound. The last rows compare men with women. One row per measure and group.",
        ("dgt", "emef", "crtm", "ine", "transportes", "cores"),
        {
            "measure": "involved per km, or killed per km.",
            "group": "Age group, or men to women.",
            "ratio": "The published ratio to drivers aged 45-64 (men's rate to women's for men "
            "to women); for 65-74 and 75+ the estimate conditional on the Madrid survey's split "
            "of the 65-and-over kilometres.",
            **_bounds("ratio", "ratio", CROSSED),
            "range_min": "Lowest ratio under the alternative assumptions.",
            "range_max": "Highest ratio under the alternative assumptions.",
            "range_min_from": "The assumptions that give range_min. For men to women, whose range "
            "varies the regional profile alone, it says only that another profile gives it: "
            "risk_sex_per_km_by_age has the ratio under each profile.",
            "range_max_from": "The assumptions that give range_max; for men to women as for "
            "range_min_from.",
        },
    ),
    "risk_national_numerator": Table(
        f"Private-car drivers involved in injury crashes and killed within 30 days in Spain in "
        f"{_RISK_YEAR}, by age group (DGT, tables 4.2 and 4.1.1); taxis and ride-hailing cars "
        "left out. One row per group.",
        ("dgt",),
        {
            "group": f"Driver age group, or a row left out of every rate: {national.UNDER_18} "
            "(who cannot hold a car licence) or unknown (age not recorded).",
            "involved": "Drivers involved in injury crashes.",
            "killed": "Drivers killed within 30 days.",
            "unknown_share": "involved on the unknown row ÷ involved on that row and the four "
            "age groups from 18-29 up together (0 to 1; the same on every row).",
            "public_service_drivers_left_out": "Drivers of public-service cars (taxi and "
            "ride-hailing) involved, left out (the same on every row).",
        },
    ),
    "risk_older_split": Table(
        "The kilometres of drivers aged 65 and over divided between 65-74 and 75 and over under "
        "each of the splits tried (assumption), and each part's involvement per kilometre against "
        "drivers aged 45-64. The surveys used for Spain's profile stop at 65 and over in the "
        "Barcelona area, so every figure for 65-74 and 75+ is conditional on the split. One row "
        "per profile, split and group.",
        ("dgt", "emef", "crtm", "ine"),
        {
            "profile": "The kilometre profile: the published average of the two surveys, or "
            "the Barcelona-area survey alone.",
            "assumption": "The split of the 65-and-over kilometres.",
            "group": "65-74 or 75+.",
            "ratio_75_to_65_74_male": "Men's car-driver km per resident at 75 and over ÷ at "
            "65-74 under the split.",
            "ratio_75_to_65_74_female": "The same for women.",
            "share_of_65_plus_km": "The group's share of the 65-and-over kilometres (0 to 1).",
            "billion_km": "The group's kilometres, billions.",
            "involved": "Drivers involved in injury crashes.",
            "involved_per_bn_km": "involved per billion km.",
            "ratio_to_45_64": "involved_per_bn_km ÷ that of drivers aged 45-64.",
            **_bounds(
                "ratio",
                "ratio_to_45_64",
                Interval(
                    "joint 95% sampling interval",
                    "over both surveys' bootstrap replicates crossed, with gamma draws of the "
                    "counts",
                ),
            ),
            "mc_se_low": _mc_se("ratio_low"),
            "mc_se_high": _mc_se("ratio_high"),
        },
    ),
    "risk_severity_and_licences": Table(
        f"Measures that need no kilometres, for private-car drivers in Spain in {_RISK_YEAR}: "
        "drivers killed within 30 days per 1,000 involved in an injury crash, and drivers "
        "involved per 1,000 B-licence holders. Drivers whose age is not recorded are left out; "
        "drivers with a foreign licence or none count among those involved. One row per age group.",
        ("dgt",),
        {
            "group": "Driver age group. The rows overlap: 65+ is 65-74 and 75+ together. The "
            "ratios compare each group with drivers aged 45-64, so that group's own are 1.",
            "involved": "Drivers involved in injury crashes.",
            "killed": "Drivers killed within 30 days.",
            "killed_per_1000_involved": "killed per 1,000 involved.",
            **_bounds(
                "killed_per_1000_involved",
                "killed_per_1000_involved",
                Interval("95% interval", "from Beta draws with a Jeffreys prior"),
            ),
            "killed_per_1000_involved_mc_se_low": "Monte Carlo standard error of "
            "killed_per_1000_involved_low.",
            "killed_per_1000_involved_mc_se_high": "Monte Carlo standard error of "
            "killed_per_1000_involved_high.",
            "killed_ratio_to_45_64": "killed_per_1000_involved ÷ that of drivers aged 45-64.",
            **_bounds("killed_ratio", "killed_ratio_to_45_64", LOG_POISSON),
            "b_licence_holders": "B-licence (car) holders in the group (DGT driver census, counted on "
            "31 December).",
            "involved_per_1000_licence_holders": "involved per 1,000 B-licence holders.",
            "men_share_of_involved": "Men's share of the drivers involved in the group whose sex "
            "is recorded (0 to 1).",
            "killed_ratio_same_sex": "killed_ratio_to_45_64 between drivers of the same sex: the "
            "Mantel-Haenszel ratio over men and women, drivers involved as the exposure, drivers "
            "of unrecorded sex left out.",
            **_bounds(
                "killed_ratio_same_sex",
                "killed_ratio_same_sex",
                Interval("95% log-normal interval", "Greenland and Robins's variance"),
            ),
        },
    ),
    "risk_coverage": Table(
        f"What DGT's {_RISK_YEAR} car kilometres (less taxis and ride-hailing cars) are made of: "
        "the working days that the travel surveys describe and the other parts, each at the "
        "setting that explains least and the one that explains most, and the age mix each part "
        "carries. Two parts rest on an assumption: a weekend day or holiday is taken to carry "
        f"{national.NON_WORKING_RATIOS[0]:.0%} of a working day's driving at the first setting and "
        f"{national.NON_WORKING_RATIOS[1]:.0%} at the second, and of the work trips that the EMEF "
        f"counts but does not describe, {min(exposure.PROFESSIONAL_CAR_SHARES):.0%} and "
        f"{max(exposure.PROFESSIONAL_CAR_SHARES):.0%} are taken to be trips as a car driver. One "
        "row per part.",
        ("dgt", "emef", "ine", "transportes", "cores"),
        {
            "component": "The part of the kilometres.",
            "additive": "True for the parts that add up to DGT's total; False for the fleet "
            "facts shown beside them.",
            "bn_km_least_explained": "The part's kilometres, billions, at the setting that "
            "explains least.",
            "bn_km_most_explained": "Its kilometres at the setting that explains most (the "
            "remainder can be negative).",
            "share_least_explained": "bn_km_least_explained ÷ dgt_total_bn_km.",
            "share_most_explained": "bn_km_most_explained ÷ dgt_total_bn_km.",
            "mix": "The age mix the part's kilometres carry.",
            "mix_share_18_29": "The share of the part's kilometres driven by 16-29-year-olds "
            "under that mix (0 to 1); empty where the part has no mix or the share is withheld.",
            "mix_share_65_plus": "The same at 65 and over. Empty where the share rests on fewer "
            f"than {publication.MIN_SAMPLE_OBSERVATIONS} respondents (its count is in "
            "mix_sample_65_plus): the EMEF's rule withholds it. The survey's dictionaries "
            "require such a cell to be marked '..'; this file leaves it empty, so that the "
            "column stays numeric.",
            "mix_sample_18_29": "Respondents aged 16-29 the share rests on: who drove on the "
            "reference day, or who reported professional work trips; empty where the part has no "
            "mix.",
            "mix_sample_65_plus": "Respondents aged 65 and over the share rests on; empty where "
            "the part has no mix.",
            "dgt_total_bn_km": f"DGT's {_RISK_YEAR} car kilometres less taxis and ride-hailing "
            "cars, billions.",
        },
    ),
    "risk_barcelona_rates": Table(
        "A separate comparison inside Barcelona city on working days: car drivers involved in "
        f"crashes with a casualty recorded by the Guàrdia Urbana in {_BCN_YEAR}, per billion "
        "working-day kilometres driven inside the city by residents of the survey area (EMEF "
        f"{_EMEF_YEARS}). It is evidence about a different population from the national ratios "
        "and cannot confirm or bound them. One row per count of drivers, version of the "
        "kilometres and age group. Only the ratios to drivers aged 45-64 are read.",
        ("bcn", "emef"),
        {
            "numerator": "Which drivers are counted: taxis and ride-hailing cars are always left "
            "out; one variant also leaves out the drivers recorded as on duty, another the "
            "crashes whose only casualties refused medical care (which DGT's definition would "
            "not count), "
            "keeping the on-duty drivers.",
            "denominator": "How the part of a trip across the city boundary that lies inside the "
            "city is counted: none of it, at most 3 km, the mean road length of a trip inside "
            "the city, at most 10 km, or the whole trip.",
            "crossing_cap_km": "The most road km of a crossing trip that version counts inside "
            "the city; empty where it counts the whole trip.",
            "age4": "Driver age group (18-29 drivers against 16-29 residents' kilometres).",
            "respondents_with_km": "Survey respondents with kilometres in the group under that "
            "version; the survey's rule needs at least "
            f"{publication.MIN_SAMPLE_OBSERVATIONS} behind an estimate.",
            "drivers_involved": "Drivers involved, of recorded age, in the group.",
            "drivers_age_not_recorded": "Drivers involved whose age is not recorded, of every age "
            "together (the same on each age group's row).",
            "drivers_allocated": "drivers_involved with those of unrecorded age spread in "
            "proportion to the recorded ages.",
            "billion_km": f"Working-day kilometres inside the city in {_BCN_YEAR}, billions.",
            "rate_per_bn_km": "drivers_involved per billion km.",
            **_bounds(
                "rate",
                "rate_per_bn_km",
                Interval(
                    "95% interval",
                    "over the EMEF's bootstrap replicates crossed with gamma draws of the count",
                ),
            ),
            "rate_allocated_per_bn_km": "drivers_allocated per billion km.",
            "motive_not_recorded_share": "Share of the drivers counted in the group whose trip "
            "motive the police did not record (0 to 1).",
            "ratio_to_45_64": "rate_per_bn_km ÷ that of drivers aged 45-64.",
            **_bounds(
                "ratio",
                "ratio_to_45_64",
                Interval(
                    "95% interval",
                    "the 2.5th and 97.5th percentiles over the EMEF's bootstrap replicates crossed "
                    "with gamma draws of each count; it treats respondents as independent, "
                    "although the survey samples them in clusters, so it is probably too narrow",
                ),
            ),
            "mc_se_low": _mc_se("ratio_low"),
            "mc_se_high": _mc_se("ratio_high"),
        },
    ),
    "emef_exposure_contemporary": Table(
        "Car driving by residents of the Barcelona area on an average working day of "
        f"{_EMEF_YEARS}, by sex and age group, from the EMEF survey: who drove, trips, kilometres "
        "and minutes. A car-driver trip has at least one stage as a car driver; kilometres are "
        "estimated road distances. Totals are per average working day. An estimate on fewer than "
        f"{publication.MIN_SAMPLE_OBSERVATIONS} respondents (or respondents who drove) would be "
        "left empty under the survey's rule; none is. One row per sex and age group.",
        ("emef",),
        {
            "years": "The years pooled.",
            "sex": "all, male or female.",
            "age4": "Age group of the residents (16-29 to 65+; 16+ for all).",
            "respondents": "Respondents in the group.",
            "respondents_driving": "Of them, those who drove on the reference day.",
            "residents": "Weighted residents (the mean of the years pooled).",
            "drove": "Weighted residents who drove on the day.",
            "car_trips": "Weighted car-driver trips on the day.",
            "car_km": "Weighted car-driver kilometres on the day.",
            "share_driving": "drove ÷ residents (0 to 1).",
            **_bounds("share_driving", "share_driving", RAO_WU),
            "car_trips_per_resident": "car_trips ÷ residents.",
            **_bounds("car_trips_per_resident", "car_trips_per_resident", RAO_WU),
            "car_trips_per_driver": "car_trips ÷ drove.",
            **_bounds("car_trips_per_driver", "car_trips_per_driver", RAO_WU),
            "km_per_resident": "car_km ÷ residents.",
            **_bounds("km_per_resident", "km_per_resident", RAO_WU),
            "km_per_driver": "car_km ÷ drove.",
            **_bounds("km_per_driver", "km_per_driver", RAO_WU),
            "km_per_trip": "car_km ÷ car_trips.",
            **_bounds("km_per_trip", "km_per_trip", RAO_WU),
            "minutes_per_resident": "Car-driver minutes ÷ residents.",
            **_bounds("minutes_per_resident", "minutes_per_resident", RAO_WU),
        },
    ),
    "emef_sensitivity": Table(
        "Kilometres driven per resident, and each age group's share of them, on an average "
        "working day in the Barcelona area, under the EMEF's central treatment and with one "
        "choice changed at a time: a single survey year, the metropolitan region alone, three "
        "other treatments of trip distances, professionals' work driving added, and the "
        "respondents aged 65 and over reweighted to the census share in work. Each figure is the "
        "mean of the yearly ones, so the central row differs slightly from "
        "emef_exposure_contemporary, which divides pooled totals. An estimate on fewer than "
        f"{publication.MIN_SAMPLE_OBSERVATIONS} respondents who drove would be left empty under "
        "the survey's rule; none is. One row per choice.",
        ("emef", "idescat", "ine"),
        {
            "variant": "What the row changes: central (nothing), years, area, distance (three "
            "rows), professionals' work driving or older sample. It repeats, so choice is the "
            "row's key.",
            "choice": "The treatment in words. The central row names the years pooled, the speed "
            "that bounds the kilometres of a trip without a usable distance band (unbanded), and "
            "the half of its distance that a trip which also used another vehicle (multimodal) "
            "counts.",
            **{
                f"km_per_resident_{age}": f"Car-driver kilometres per resident aged {age} on an "
                "average working day."
                for age in emef_variables.AGE4_LABELS.values()
            },
            **{
                f"share_of_km_{age}": f"The kilometres of residents aged {age} as a share of all "
                "car-driver kilometres (0 to 1)."
                for age in emef_variables.AGE4_LABELS.values()
            },
            **{
                f"respondents_driving_{age}": f"Respondents aged {age} who drove on the reference "
                "day, on whom the row's two estimates for them rest."
                for age in emef_variables.AGE4_LABELS.values()
            },
        },
    ),
    "emef_employment_benchmark": Table(
        "The EMEF's weighted share of residents aged 65 and over in work, each year, beside the "
        "census share for Catalonia (Idescat's count of the employed, INE's residents of the four "
        "provinces). One row per year and source.",
        ("emef", "idescat", "ine"),
        {
            "year": "Survey year, or the census year.",
            "source": "EMEF (survey area), or the census for Catalonia.",
            "respondents_65_plus": "Respondents aged 65 and over (empty for the census).",
            "employed_respondents_65_plus": "Of them, those in work (empty for the census).",
            "employed_65_plus": "Weighted residents aged 65 and over in work (for the census, "
            "Idescat's count).",
            "residents_65_plus": "Weighted residents aged 65 and over (for the census, INE's "
            "residents of the four provinces).",
            "employed_share": "employed_65_plus ÷ residents_65_plus (0 to 1).",
        },
    ),
    "emef_band_validation": Table(
        "The EMEF distance model's straight-line kilometres against the straight-line distance "
        "itself, which the trip files give from "
        f"{emef_variables.STRAIGHT_LINE_FROM} (DISTANCIA, a great-circle distance in metres, "
        "not a distance by road) and the model never reads: car-driver trips whose band the "
        "model uses, by distance band and age group, weighted by PESAIX. A row on fewer than "
        f"{publication.MIN_SAMPLE_OBSERVATIONS} sample trips has its three estimates left empty "
        "under the survey's rule. One row per band and age group, with every band together and "
        "every age together.",
        ("emef",),
        {
            "years": "The survey years compared.",
            "distance_band": "The trip's straight-line distance band (DISTANCIA_ORTO_REC_R1), "
            "or all bands.",
            "age4": "Age group of the respondent (16-29 to 65+; 16+ for all).",
            "sample_trips": "Car-driver trips in the cell.",
            "measured_mean_km": "Weighted mean of DISTANCIA, km.",
            "model_mean_km": "Weighted mean of the model's straight-line distance within the "
            "trip's band given its duration and context, km.",
            "model_to_measured": "model_mean_km ÷ measured_mean_km.",
            "suppressed": "True where the cell rests on fewer than "
            f"{publication.MIN_SAMPLE_OBSERVATIONS} sample trips and its estimates are left "
            "empty.",
        },
    ),
    "drivers_sex_ratios": Table(
        f"Men's rate against women's, for drivers in {_SEX_YEARS} pooled, by age band: three "
        "measures, for drivers of motor vehicles and of private cars. Deaths are within 30 days; "
        "car drivers are counted against holders of a car (B) licence and drivers of motor "
        f"vehicles against holders of a licence of any class. {_SEX_COUNTED} One row per scope, "
        "band and measure.",
        ("dgt",),
        {
            "scope": _DRIVER_SCOPE,
            "scope_label": "The scope in words.",
            "band": "Age band key (18+ for all adults).",
            "band_label": "The age band in words.",
            "measure": "The rate compared.",
            "measure_label": "The rate whose men-to-women ratio the row gives, with the licence "
            "holders it counts against.",
            "ratio": "Men's rate ÷ women's (dimensionless).",
            "low": LOG_POISSON.low("ratio"),
            "high": "Upper end of that interval.",
            "ratio_age_adjusted": "In the 18+ rows, men against women at equal age: the "
            "Mantel-Haenszel ratio over the six age bands, each band's comparison weighted by its "
            "exposure; empty in the band rows.",
            **_bounds(
                "age_adjusted",
                "ratio_age_adjusted (empty in the band rows)",
                Interval("95% log-normal interval", "Greenland and Robins's variance"),
            ),
            **_empty_on(
                "the rows of deaths",
                {
                    "ratio_lowest_year": "The lowest of the pooled years' own ratios.",
                    "ratio_highest_year": "The highest of the pooled years' own ratios.",
                    "dispersion": "How far those ratios scatter, relative to chance in the counts "
                    "(about 1 where chance accounts for it): Cochran's Q of their logarithms ÷ df.",
                    "homogeneity_p": "p-value of that Q as a test of one ratio for every year.",
                },
            ),
            **_empty_on(
                "the rows of deaths and on the band rows",
                {
                    "age_adjusted_lowest_year": "ratio_lowest_year at equal age.",
                    "age_adjusted_highest_year": "ratio_highest_year at equal age.",
                    "age_adjusted_dispersion": "dispersion at equal age.",
                    "age_adjusted_homogeneity_p": "homogeneity_p at equal age.",
                },
            ),
            **_empty_on(
                "the rows of deaths", {"df": "Degrees of freedom of the Q: the years pooled − 1."}
            ),
        },
    ),
    "drivers_sex_rates": Table(
        f"Drivers involved in injury crashes and killed within 30 days, by sex and age band, "
        f"{_SEX_YEARS} pooled, against licence holders (licence-holder-years: car-licence "
        "holders for car drivers, holders of a licence of any class for drivers of motor "
        f"vehicles) and against drivers involved. {_SEX_COUNTED} One row per scope, sex and band.",
        ("dgt",),
        {
            "scope": _DRIVER_SCOPE,
            "scope_label": "The scope in words.",
            "sex": "male or female.",
            "band": "Age band key (18+ for all adults).",
            "driver_deaths": "Drivers killed within 30 days.",
            "drivers_involved": "Drivers involved in injury crashes.",
            "licence_holder_years": "The licence holders the scope counts against (see "
            "licence_holders), counted on 31 December of each year and summed over the years.",
            "involved_per_1000_licences": "drivers_involved per 1,000 licence-holder-years.",
            **_bounds("involved_per_1000_licences", "involved_per_1000_licences", GARWOOD),
            "deaths_per_million_licences": "driver_deaths per million licence-holder-years.",
            **_bounds("deaths_per_million_licences", "deaths_per_million_licences", GARWOOD),
            "deaths_per_1000_involved": "driver_deaths per 1,000 drivers involved.",
            **_bounds(
                "deaths_per_1000_involved",
                "deaths_per_1000_involved (the deaths treated as a Poisson count)",
                GARWOOD,
            ),
            "sex_label": "Men or Women.",
            "band_label": "The age band in words.",
            "years": "The years pooled.",
            "licence_holders": "car-licence holders (B or a class that requires it) for car "
            "drivers, licence holders of any class for drivers of motor vehicles.",
        },
    ),
    "drivers_sex_licence_class": Table(
        f"Private-car drivers, men against women per licence holder, {_SEX_YEARS} pooled, by age "
        "band and at 18 and over, counted two ways: against holders of a car (B) licence, the "
        "published measure, and against holders of a licence of any class, which adds people "
        f"whose licences are all for other vehicles. {_SEX_COUNTED} One row per denominator, band "
        "and measure.",
        ("dgt",),
        {
            "years": "The years pooled.",
            "denominator": "car-licence holders or licence holders of any class.",
            "band": "Age band key (18+ for all adults).",
            "measure": "involved_per_1000_licences or deaths_per_million_licences (deaths "
            "within 30 days).",
            "count_men": "Men drivers involved, or killed.",
            "count_women": "Women drivers involved, or killed.",
            "holder_years_men": "Men licence holders of the denominator's kind, counted on 31 "
            "December of each year and summed over the years.",
            "holder_years_women": "Women licence holders, counted and summed the same way.",
            "ratio": "Men's rate ÷ women's.",
            "low": LOG_POISSON.low("ratio"),
            "high": "Upper end of that interval.",
        },
    ),
    "risk_sex_per_km_by_age": Table(
        f"Men against women driving private cars in {_RISK_YEAR}, involved and killed per "
        "kilometre, at 18 and over and in each age group, under every kilometre profile the "
        "range spans: the published average of the two surveys, each survey alone, each "
        "carried per licence holder, and each part of the Barcelona area. Only the regional "
        "profile varies; the kilometres outside the surveys' working days keep the working-day "
        "split by sex. Drivers whose sex or age is not recorded are left out. One row per "
        "profile, measure and group.",
        ("dgt", "emef", "crtm", "ine"),
        {
            "profile": "The kilometre profile of the row.",
            "measure": "involved per km, or killed per km.",
            "group": "Driver age group, or 18+ for all drivers aged 18 and over.",
            "men": "Men drivers involved, or killed within 30 days, in the group.",
            "women": "Women drivers involved, or killed within 30 days, in the group.",
            "men_share_of_km": "Men's share of the group's kilometres under the profile (0 to 1).",
            "ratio_men_to_women": "Men's rate per km ÷ women's.",
            **_bounds("ratio", "ratio_men_to_women", CROSSED),
            "mc_se_low": _mc_se("ratio_low"),
            "mc_se_high": _mc_se("ratio_high"),
            **_empty_on(
                "the other profiles' rows",
                {
                    "range_low": "The lowest ratio of the same measure and group under the other "
                    "kilometre profiles: a range across assumptions, not a confidence interval.",
                    "range_high": "The highest ratio under the other profiles.",
                },
            ),
            **_empty_on(
                "the age groups' rows",
                {
                    "ratio_age_adjusted": "Men against women at 18 and over at equal age: the "
                    "Mantel-Haenszel ratio over the age groups, each group weighted by its "
                    "kilometres.",
                    **_bounds("age_adjusted", "ratio_age_adjusted", CROSSED),
                    "age_adjusted_mc_se_low": _mc_se("age_adjusted_low"),
                    "age_adjusted_mc_se_high": _mc_se("age_adjusted_high"),
                },
            ),
            **_empty_on(
                "every row but the published profile's 18+ rows",
                {
                    "age_adjusted_range_low": "The lowest ratio at equal age under the other "
                    "profiles: a range across assumptions, not a confidence interval.",
                    "age_adjusted_range_high": "The highest ratio at equal age under the other "
                    "profiles.",
                },
            ),
        },
    ),
    "risk_licence_18_29": Table(
        f"Car-licence holding at 18-29 against 45-64 in Spain and in each province, {_RISK_YEAR}: "
        "B-licence holders aged 18-29 over residents aged 18-29, against holders aged 45-64 over "
        "residents of those ages, both sexes. The ratio is ranked, not the holding at 18-29 "
        "alone. One row per place, from the lowest ratio.",
        ("dgt", "ine"),
        {
            "place": "Spain, or the province's INE code.",
            "name": "The place's name.",
            "prevalence_18_29": "Holders aged 18-29 ÷ residents aged 18-29 (residents counted from "
            "five-year groups: those aged 20-29 and two-fifths of those aged 15-19).",
            "prevalence_45_64": "Holders aged 45-64 ÷ residents aged 45-64.",
            "ratio_18_29_to_45_64": "prevalence_18_29 ÷ prevalence_45_64.",
            "rank": "Rank of the province's ratio from the lowest (1); empty for Spain.",
        },
    ),
    "risk_fled_drivers": Table(
        f"Drivers of every vehicle type involved in injury crashes in Spain in {_RISK_YEAR} and "
        "those who left the scene, by age band, interurban and urban roads together (DGT's "
        "yearbook table 4.4, which gives no vehicle type). One row per age band.",
        ("dgt",),
        {
            "year": "Calendar year.",
            "band": "Age band, as DGT's table gives it, or unknown for drivers whose age is not "
            "recorded.",
            "involved": "Drivers involved.",
            "fled": "Of them, drivers who left the scene.",
            "fled_share": "fled ÷ involved (0 to 1).",
            "share_of_recorded_involved": "The band's share of the drivers involved whose age "
            "is recorded; empty for unknown.",
            "share_of_recorded_fled": "The band's share of the drivers of recorded age who fled; "
            "empty for unknown.",
        },
    ),
    "risk_older_per_licence_holder": Table(
        f"By sex, the Madrid survey's ({edm2018.SURVEY_YEAR}) car-driving kilometres per licence "
        "holder at 75 and over against 65-74: its ratio of kilometres per resident divided by "
        f"the province of Madrid's ratio of DGT car-licence holders per resident ({_RISK_YEAR}), "
        "with the respondents of each age who drove on the survey day. One row per sex.",
        ("crtm", "dgt", "ine"),
        {
            "sex": "male or female.",
            "drivers_65_74": "Respondents aged 65-74 who drove a car on the survey day.",
            "drivers_75_plus": "Respondents aged 75 and over who did.",
            "ratio_per_resident": "Car-driving km per resident at 75 and over ÷ at 65-74.",
            "dgt_prevalence_ratio": "Licence holders per resident at 75 and over ÷ at 65-74, "
            "province of Madrid, DGT's census.",
            "ratio_per_dgt_holder": "ratio_per_resident ÷ dgt_prevalence_ratio: km per licence "
            "holder at 75 and over ÷ at 65-74.",
            **_bounds(
                "ratio",
                "ratio_per_dgt_holder",
                Interval(
                    "95% interval",
                    "the 2.5th and 97.5th percentiles over the survey's household bootstrap "
                    "replicates, the licence holding taken as fixed",
                ),
            ),
        },
    ),
    # ------------------------------------------------------------------ vehicles
    "q6_summary_2022": Table(
        f"Vehicles involved in injury and fatal crashes and occupants killed within 30 days in "
        f"{_KM_YEAR}, per billion vehicle-km and per 100,000 circulating vehicles, all roads. "
        "The kilometres are DGT's modelled estimates. One row per vehicle group.",
        ("dgt",),
        {
            "group": "Vehicle group key.",
            "label": "The group in words.",
            "n_vehicles": f"Circulating fleet in {_KM_YEAR} (DGT's kilometre estimates).",
            "km_per_vehicle": "Mean kilometres per vehicle in the year, rounded to whole "
            "kilometres.",
            "vehicle_km_bn": "Vehicle-kilometres, billions.",
            "injury_involvement": "Vehicles involved in injury crashes.",
            "injury_involvement_per_bn_km": "injury_involvement per billion vehicle-km.",
            "injury_involvement_per_100k_vehicles": "injury_involvement per 100,000 vehicles.",
            "fatal_involvement": "Vehicles involved in fatal crashes (a death within 30 days).",
            "fatal_involvement_per_bn_km": "fatal_involvement per billion vehicle-km.",
            "fatal_involvement_per_100k_vehicles": "fatal_involvement per 100,000 vehicles.",
            "occupant_deaths": "Drivers and passengers of the group killed within 30 days.",
            "occupant_deaths_per_bn_km": "occupant_deaths per billion vehicle-km.",
            "occupant_deaths_per_100k_vehicles": "occupant_deaths per 100,000 vehicles.",
            "occupant_deaths_per_fatal_involvement": "occupant_deaths ÷ fatal_involvement.",
            "rank_fatal_per_100k_vehicles": "Rank of fatal_involvement_per_100k_vehicles "
            "(1 = highest).",
            "rank_fatal_per_bn_km": "Rank of fatal_involvement_per_bn_km (1 = highest).",
        },
    ),
    "q6_rates_2022": Table(
        f"The {_KM_YEAR} rates of q6_summary_2022 in long form, each with its interval. The "
        "intervals cover chance in the counts only, not the uncertainty of the modelled "
        "kilometres; those of occupant deaths allow for several deaths in one crash. One row per "
        "measure and vehicle group.",
        ("dgt",),
        {
            "year": "The year of the counts and the kilometres.",
            "group": "Vehicle group key.",
            "label": "The group in words.",
            "measure": "injury_involvement, fatal_involvement or occupant_deaths.",
            "measure_label": "The measure in words.",
            "count": "The measure's count.",
            "n_vehicles": "Circulating fleet.",
            "vehicle_km": "Vehicle-kilometres.",
            "per_billion_km": "count per billion vehicle-km.",
            **_bounds(
                "per_billion_km",
                "per_billion_km (for occupant deaths, that of count ÷ dispersion, multiplied by "
                "dispersion)",
                GARWOOD,
            ),
            "per_100k_vehicles": "count per 100,000 vehicles.",
            **_bounds(
                "per_100k_vehicles",
                "per_100k_vehicles (for occupant deaths likewise)",
                GARWOOD,
            ),
            **_empty_on(
                "the rows of involvement",
                {
                    "crashes_with_occupant_killed": "Crashes that killed at least one occupant of "
                    "the group's vehicles within 30 days (DGT's crash records).",
                    "most_killed_in_one_crash": "The most of the group's occupants killed in one "
                    "crash.",
                    "dispersion": "The sum of the squared deaths per crash ÷ count: how many "
                    "times a Poisson count's variance several deaths in one crash give the count "
                    "(1 where no crash killed two).",
                },
            ),
            "denominator": "The denominators in words.",
        },
    ),
    "q6_ratios_by_year": Table(
        f"Each vehicle group's rate against cars' in every year of DGT's yearbook tables and "
        f"over all of them, with the fleet and the kilometres held at {_KM_YEAR}. One row per "
        "period, measure and group.",
        ("dgt",),
        {
            "period": "A year, or the years pooled.",
            "pooled": "True for the pooled row.",
            "group": "Vehicle group key.",
            "label": "The group in words.",
            "measure": "injury_involvement, fatal_involvement or occupant_deaths.",
            "measure_label": "The measure in words.",
            "count": "The group's count.",
            "car_count": "Cars' count.",
            "ratio_per_bn_km": "The group's rate per billion vehicle-km ÷ cars'.",
            **_bounds(
                "ratio_per_bn_km",
                "ratio_per_bn_km (where there is a dispersion widened by its square root, for a "
                "pooled row with Student's t on df)",
                LOG_POISSON,
            ),
            "ratio_per_100k_vehicles": "The group's rate per 100,000 vehicles ÷ cars'.",
            **_bounds(
                "ratio_per_100k_vehicles",
                "ratio_per_100k_vehicles (widened likewise)",
                LOG_POISSON,
            ),
            **_empty_on(
                "the single years' rows of involvement",
                {
                    "dispersion": "In a pooled row, the chi-square of the group's and cars' "
                    "counts by year ÷ its degrees of freedom, at least 1; in a single year's row "
                    "of occupant deaths, how many times that of two Poisson counts the variance "
                    "of the ratio's logarithm is, because one crash can kill several (each "
                    "type's count by its own factor, as in q6_rates_2022).",
                },
            ),
            **_empty_on(
                "the single years' rows",
                {
                    "df": "The degrees of freedom of the pooled row's chi-square, the number of "
                    "years less one, on which its interval's Student's t rests.",
                    "homogeneity_p": "p-value of that chi-square's test of one ratio for every "
                    "year.",
                },
            ),
            "denominator": "The denominators in words.",
        },
    ),
    "q6_ratios_by_exercise": Table(
        "Each vehicle group's rate per kilometre against cars' in every year DGT estimated the "
        "kilometres for, with each year's crashes set against the same year's vehicle-kilometres "
        "from table 5 of DGT's latest kilometre release, and each year marked by the method of "
        "its estimation exercise. Ratios from exercises made by different methods are not "
        "compared. One row per year, measure and group.",
        ("dgt",),
        {
            "year": "The year of the crashes and of DGT's estimation exercise for its kilometres.",
            "release": "The year of DGT's kilometre release whose table 5 gives the kilometres.",
            "method": _KM_METHOD,
            "same_approach_as_base": f"True for a year estimated by the approach of the "
            f"{_KM_YEAR} exercise, whose kilometres the main rates use; the later exercise made "
            "by that approach refitted the models and changed some of their variables.",
            "group": "Vehicle group key (heavy trucks with tractor units, vans with trucks up to "
            "3,500 kg).",
            "label": "The group in words.",
            "measure": "injury_involvement, fatal_involvement or occupant_deaths.",
            "measure_label": "The measure in words.",
            "count": "The group's count in the year.",
            "car_count": "Cars' count in the year.",
            "vehicle_km": "The group's vehicle-kilometres in the year, from table 5 (published "
            "in tens of millions).",
            "car_vehicle_km": "Cars' vehicle-kilometres in the year.",
            "ratio_per_bn_km": "The group's rate per billion vehicle-km ÷ cars'.",
            **_bounds(
                "ratio_per_bn_km",
                "ratio_per_bn_km (for occupant deaths widened as in the year's row of "
                "q6_ratios_by_year)",
                LOG_POISSON,
            ),
            **_empty_on(
                f"every row but those of a year after {_KM_YEAR} with same_approach_as_base true",
                {
                    "change_from_base": f"ratio_per_bn_km ÷ the {_KM_YEAR} row's.",
                    **_bounds(
                        "change_from_base",
                        "change_from_base",
                        Interval(
                            "95% log-normal interval",
                            "from the four counts, the kilometres taken as exact, widened by the "
                            "square root of dispersion with Student's t on df, so that it allows "
                            "for the ratio's ordinary variation from year to year as well as for "
                            "chance",
                        ),
                    ),
                    "dispersion": "The chi-square of the group's and cars' counts by year over "
                    "the yearbook years ÷ its degrees of freedom, at least 1, the ratio's "
                    f"year-to-year scatter beyond Poisson chance on the {_KM_YEAR} kilometres "
                    "(the pooled row of q6_ratios_by_year for the same group and measure).",
                    "df": "Those degrees of freedom, the number of years less one, on which the "
                    "interval's Student's t rests.",
                },
            ),
            "denominator": "The denominators in words.",
        },
    ),
    "risk_km_crosscheck": Table(
        "DGT's kilometres for each year it has estimated, from tables 5 and 6 of its latest "
        "kilometre release, beside road fuel, with each year's change from the year before. Each "
        "year is an estimation exercise of its own and DGT changed its method between some of "
        "them, so the years are not one series: a change between two methods mixes any change in "
        "travel with the change of method. One row per year.",
        ("dgt", "cores"),
        {
            "year": "Calendar year.",
            "method": _KM_METHOD,
            "comparable_with_year_before": "True where the year was estimated by the same approach "
            "as the year before (method); False for the first year.",
            "car_mean_km": "Mean annual kilometres per car (table 6).",
            "billion_km": "Vehicle-kilometres of every vehicle type together, billions (table 5).",
            "road_fuel_tonnes": "Petrol and diesel for road use sold in Spain, tonnes.",
            "car_mean_change": "car_mean_km ÷ the year before's − 1; empty for the first year.",
            "km_per_tonne_change": "Vehicle-kilometres per tonne of road fuel ÷ the year "
            "before's − 1; empty for the first year.",
        },
    ),
    "q6_vehicle_km_2022": Table(
        f"Circulating fleet and vehicle-kilometres by vehicle type in {_KM_YEAR}, with a total "
        "row. One row per type.",
        ("dgt",),
        {
            "group": "Vehicle type key, or total.",
            "label": "The type in words.",
            "n_vehicles": "Circulating fleet.",
            "vehicle_km": "Vehicle-kilometres in the year.",
            "km_per_vehicle": "vehicle_km ÷ n_vehicles, rounded to whole kilometres.",
            "fleet_share": "Share of the fleet (0 to 1, four decimals).",
            "km_share": "Share of the kilometres (0 to 1, four decimals).",
        },
    ),
    "q6_km_by_age_2022": Table(
        f"Circulating fleet, mean annual kilometres and vehicle-kilometres by vehicle type and "
        f"age of the vehicle, {_KM_YEAR}. One row per type and age band.",
        ("dgt",),
        {
            "group": "Vehicle type key.",
            "label": "The type in words.",
            "age_band": "Age of the vehicle.",
            "n_vehicles": "Circulating fleet.",
            "mean_km_year": "Mean kilometres per vehicle in the year, to two decimals as DGT "
            "publishes it.",
            "vehicle_km": "Vehicle-kilometres in the year: n_vehicles × mean_km_year.",
            "km_share_within_group": "Share of the type's kilometres (0 to 1, four decimals).",
        },
    ),
    # ------------------------------------------------------------------ speed and factors
    "speed_severity": Table(
        f"Deaths per 100 injury crashes with and without inappropriate speed recorded, by year "
        f"and road type. {_SPEED_ABOUT} The rows for all, interurban and urban roads cover every "
        f"year of the report; those for the interurban road types start in {_RECORDS_FROM} "
        "(totals_source). One row per year and road type.",
        ("dgt",),
        {
            "year": "Calendar year.",
            "road_type": "all, interurban or urban, or one of the interurban road types: motorway, "
            f"dual_carriageway or other_interurban. {_URBAN_ZONE}",
            "road_type_label": "The road type in words.",
            "totals_source": "Where all the crashes and deaths of the row's roads are counted, "
            "those without speed recorded being the rest: report (the speed report's own totals) "
            "for all, interurban and urban roads, or microdata (DGT's crash records of the same "
            f"provinces, which start in {_RECORDS_FROM}) for the interurban road types. The "
            "crashes and deaths with speed recorded are the report's on every row.",
            **_SPEED_RATES,
            "rate_ratio": "speed_deaths_per_100 ÷ other_deaths_per_100: an association open to "
            "recording bias, not the effect of speed.",
            "ratio_low": LOG_POISSON.low("rate_ratio"),
            "ratio_high": LOG_POISSON.high("rate_ratio"),
        },
    ),
    "speed_severity_pooled": Table(
        "The ratio of speed_severity with the years pooled by road type, and adjusted for road "
        f"type and year in one model. {_SPEED_ABOUT} The pooled intervals are widened by the "
        "year-to-year dispersion with Student's t; the adjusted ratio is a weighted summary of "
        "unequal road-type ratios. One row per road type and one adjusted row.",
        ("dgt",),
        {
            "year": f"The years pooled, from {_RECORDS_FROM}, the first year for which "
            "speed_severity has every road type.",
            "road_type": "urban, motorway, dual_carriageway or other_interurban; or adjusted, the "
            f"row of the model of those four together. {_URBAN_ZONE}",
            "road_type_label": "The road type in words.",
            "totals_source": "pooled (the yearly rows of speed_severity summed: the speed "
            "report's totals for urban roads, the crash records' for the interurban road types) "
            "or model (the adjusted row).",
            **_empty_on("the adjusted row", _SPEED_RATES),
            "rate_ratio": "speed_deaths_per_100 ÷ other_deaths_per_100; on the adjusted row, the "
            "ratio of the two death rates in a quasi-Poisson model of the yearly deaths with "
            "crashes as exposure and road type and year as factors, which gives every road type "
            "one ratio. An association open to recording bias, not the effect of speed.",
            "ratio_low": "Lower end of the 95% interval of rate_ratio: the log-normal Poisson "
            "interval widened by the square root of dispersion, with Student's t on df; on the "
            "adjusted row, the quasi-Poisson model's interval.",
            "ratio_high": "Upper end of that interval.",
            "dispersion": "Pearson dispersion of a Poisson model of the road type's deaths with "
            "speed and year terms, at least 1; on the adjusted row, of the common-ratio model.",
            "df": "Its residual degrees of freedom.",
            **_empty_on(
                "the pooled rows",
                {
                    "crude_ratio": "The unadjusted ratio over the four road types.",
                    "heterogeneity_lr": "Likelihood-ratio statistic for letting the ratio differ "
                    "by road type.",
                    "heterogeneity_df": "Its degrees of freedom.",
                    "heterogeneity_f": "heterogeneity_lr ÷ heterogeneity_df ÷ "
                    "dispersion_by_road_type: an F statistic.",
                    "heterogeneity_df_resid": "Residual degrees of freedom of the varying-ratio "
                    "model.",
                    "heterogeneity_p": "p-value of the F test.",
                    "dispersion_by_road_type": "Pearson dispersion of the varying-ratio model.",
                },
            ),
        },
    ),
    "speed_time_of_week": Table(
        "The speed ratio compared only between crashes on the same day of the week and hour "
        "(Mantel-Haenszel), beside the crude ratio, over the speed report's years. "
        f"{_SPEED_ABOUT} One row per zone.",
        ("dgt",),
        {
            "zone": f"interurban or urban. {_URBAN_ZONE}",
            "zone_label": "The zone in words.",
            "years": "The report's years.",
            "mix_from": "First year of the crash records whose day-and-hour mix scales the "
            "report's totals.",
            "cells": "Day-and-hour cells.",
            "speed_crashes": "Injury crashes with speed recorded.",
            "speed_deaths": "Deaths within 30 days in them.",
            "other_crashes": "Other injury crashes (scaled to the report's totals).",
            "other_deaths": "Deaths within 30 days in them.",
            "crude_ratio": "Deaths per crash with speed recorded ÷ deaths per other crash.",
            "adjusted_ratio": "The Mantel-Haenszel ratio within day-and-hour cells.",
            "change": "adjusted_ratio ÷ crude_ratio − 1.",
            "night_share_speed": "Share of crashes with speed recorded between 22:00 and 05:59.",
            "night_share_other": "The same for the other crashes.",
            "weekend_share_speed": "Share of crashes with speed recorded on Saturdays and Sundays.",
            "weekend_share_other": "The same for the other crashes.",
        },
    ),
    "speed_urban_parts": Table(
        "What the speed report's urban roads hold: injury crashes and deaths within 30 days by "
        "the crash records' zone code, in the report's provinces. One row per part.",
        ("dgt",),
        {
            "code": "DGT's zone code (ZONA).",
            "part": "The part in words.",
            "crashes": "Injury crashes.",
            "deaths": "Deaths within 30 days.",
            "deaths_per_100": "Deaths per 100 crashes.",
            "share_of_crashes": "Share of the urban crashes (0 to 1).",
            "share_of_deaths": "Share of the urban deaths (0 to 1).",
            "years": "The years counted.",
        },
    ),
    "factor_shares": Table(
        "Injury crashes with each concurrent factor recorded, and their share of all injury "
        f"crashes, by year and zone. {_SPEED_SCOPE} A change in a factor's share is compared only "
        "within a run of years with no break in comparability (segment). The report also gives "
        "drugs; that factor is left out, because every change in its share is such a break. One "
        "row per year, zone and factor.",
        ("dgt",),
        {
            "year": "Calendar year.",
            "zone": f"all, interurban or urban. {_URBAN_ZONE}",
            "factor": "The concurrent factor.",
            "crashes": "Injury crashes with the factor recorded; for alcohol, those in which "
            "every driver was tested and at least one tested positive. The other factors are the "
            "officers' judgement.",
            "all_crashes": "All injury crashes in the zone and year.",
            "share": "crashes ÷ all_crashes (0 to 1).",
            "zone_label": "The zone in words.",
            "segment": "The run of comparable years the year belongs to, numbered from 0 within "
            "each zone and factor. A new run starts where the share changes from one year to the "
            f"next by more than a factor of {factors.BREAK_RATIO}, either way, or where either of "
            f"the two years has fewer than {factors.MIN_CRASHES} crashes with the factor.",
        },
    ),
    "factor_trends": Table(
        "A log-linear trend in each factor's share within each run of comparable years "
        f"(factor_shares' segment) of at least {factors.MIN_TREND_YEARS} years. {_SPEED_SCOPE} One "
        "row per zone, factor and run.",
        ("dgt",),
        {
            "zone": f"all, interurban or urban. {_URBAN_ZONE}",
            "zone_label": "The zone in words.",
            "factor": "The concurrent factor.",
            "first_year": "First year of the run.",
            "last_year": "Last year of the run.",
            "n_years": "Years in the run.",
            "change_in_share": "Share in the last year ÷ share in the first − 1.",
            "trend_change": "Fitted change in share from the first year to the last.",
            "trend_low": "Lower end of the 95% interval of trend_change (quasi-Poisson, "
            "Student's t on df). It takes the years of the run as independent; residual_lag1 shows "
            "how far neighbouring years go together.",
            "trend_high": "Upper end of that interval.",
            "pearson_dispersion": "Pearson dispersion of the trend: the variance of the shares "
            "around it over the variance chance alone would give.",
            "dispersion": "pearson_dispersion, at least 1, used by the interval.",
            "df": "Residual degrees of freedom.",
            "residual_lag1": "Correlation between one year's residual from the trend and the "
            "next's (lag-one autocorrelation of the Pearson residuals): about −2 ÷ n_years if the "
            f"years are independent. Above {factors.MAX_RESIDUAL_LAG1} the study reads no interval "
            "for the trend; a value below it does not show that the years are independent.",
        },
    ),
    "q9_infraction_shares": Table(
        "Drivers involved in injury crashes by the speed status the police recorded (DGT "
        "yearbook table 6.1), by year and zone. One row per year and zone.",
        ("dgt",),
        {
            "year": "Calendar year.",
            "zone": f"all, interurban or urban. {_URBAN_ZONE}",
            "zone_label": "The zone in words.",
            "total": "Drivers involved.",
            "speed_infraction": "Of them, with a speed infraction recorded.",
            "too_slow": "Driving too slowly.",
            "none": "No speed infraction.",
            "unknown": "No speed status recorded.",
            "share_speed_infraction": "speed_infraction ÷ total.",
            "share_too_slow": "too_slow ÷ total.",
            "share_none": "none ÷ total.",
            "share_unknown": "unknown ÷ total.",
        },
    ),
    # ------------------------------------------------------------------ crash circumstances in Spain
    "q3_model_coefficients": Table(
        f"Odds ratios of the association model of DGT's injury crashes, {_DGT_YEARS}: a logistic "
        "regression of whether a crash was fatal, or serious, on its recorded circumstances, "
        "with standard errors clustered by province. One row per outcome, predictor and level; "
        f"the reference levels have odds ratio 1. {_LEFT_OUT}",
        ("dgt",),
        {
            **_ODDS_COLUMNS,
            "is_reference": "True for the predictor's reference level.",
            "p_value": "Two-sided p-value of log_odds (clustered); empty for a reference level and "
            "where the level has no interval.",
            **_EFFECTIVE_COLUMNS,
            "crashes": "Crashes at the level.",
            "observed_share": "Of them, the share with the outcome (0 to 1).",
            "n": "Crashes the model is fitted on.",
            "events": "Of them, crashes with the outcome.",
            "is_nuisance": "True for a level that records a missing value (not specified, "
            "unknown, not read): how the form was filled in, never an effect.",
        },
    ),
    "q3_location_contrasts": Table(
        "The odds of each outcome at each combination of zone and road type against an urban "
        "street, from the association model refitted with zone and road type as one factor: they "
        "describe one location between them, and each location is read from its own level, "
        "beside the sum of its zone and road-type coefficients in the model. Deaths and "
        "admissions are within 30 days. One row per outcome and location.",
        ("dgt",),
        {
            **_LOCATION_COLUMNS,
            "odds_ratio_terms": "The same location as the sum of its zone and road-type "
            "coefficients in the association model (exp of the sum), each estimated from every "
            "location that shares the zone or the road type: not the location's own odds ratio.",
            "or_low_terms": "Lower end of the 95% Wald interval of odds_ratio_terms, from the "
            "clustered covariance of the two coefficients; empty where the model gives either of "
            f"them no interval, or effective_df_terms is below {models.MIN_EFFECTIVE_DF}.",
            "or_high_terms": "Upper end of that interval.",
            "effective_df_terms": "effective_df for the standard error of the sum in "
            "odds_ratio_terms; empty for the reference.",
            "cr2_width_ratio_terms": "cr2_width_ratio for the interval of odds_ratio_terms; empty "
            "for the reference and where there is no interval.",
        },
    ),
    "q3_location_sensitivity": Table(
        "The location contrasts of q3_location_contrasts under other specifications of the "
        "model, each refitted with zone and road type as one factor, its locations the "
        "combinations with enough crashes among its own. One row per outcome, specification and "
        "location.",
        ("dgt",),
        {
            **_LOCATION_COLUMNS,
            "specification": "The specification's key.",
            "specification_label": "The specification in words.",
            "used": "True for the model as fitted.",
            "catalan_fields_read": "True for the specification that reads the Catalan records' "
            "outcome-dependent fields as recorded.",
            "n": "Crashes the specification is fitted on.",
        },
    ),
    "q3_zone_strata": Table(
        "The association model fitted on urban streets alone and on interurban roads alone. One "
        "row per outcome, stratum and non-reference level (year terms left out). The "
        "interurban fits leave out the crashes on Barcelona's rondes inside the city that DGT's "
        "2025 records code as urban crossings with the road type of a street, and whose zone the "
        "study reads as interurban (dgt_coding.rondes_coded_urban): the only interurban crashes "
        "with that road type, none of them with a death. "
        "Each level is set against the crashes at the levels in reference: the full model's "
        "reference level (for the road types on interurban roads, conventional roads) and any "
        f"level whose crashes count with it. {_LEFT_OUT}",
        ("dgt",),
        {
            **_ODDS_COLUMNS,
            "stratum": "street or interurban road.",
            "reference": "The levels whose crashes the odds ratio is set against, separated by "
            "semicolons: the predictor's reference level and each level the fit leaves out because "
            "its crashes all have the outcome or all lack it. Such a level's own row, empty, "
            "names it too.",
            "is_reference": "Always False: the reference levels are left out.",
            "p_value": "Two-sided p-value of log_odds (clustered); empty where the level has no "
            "interval.",
            **_EFFECTIVE_COLUMNS,
            "crashes": "Crashes of the stratum's fit at the level.",
            "is_nuisance": "True for a level that records a missing value.",
            "n": "Crashes of the stratum's fit: the stratum's crashes less those left out.",
            "events": "Of them, crashes with the outcome.",
            "share_of_events": "events ÷ all crashes with the outcome.",
        },
    ),
    "q3_adverse_conditions": Table(
        "The odds ratios of rain, a wet surface and a junction refitted under variants of the "
        "association model. One row per outcome, variant and level.",
        ("dgt",),
        {
            "outcome": _ODDS_COLUMNS["outcome"],
            "outcome_label": _OUTCOME_LABEL,
            "variant": "The variant's key.",
            "variant_label": "The variant in words.",
            "predictor": "The predictor.",
            "predictor_label": "The predictor in words.",
            "level": "The level; “wet” is DGT's road surface "
            f"{_code_runs('surface', 'wet')} alone, without flooded roads.",
            "n_crashes": "Crashes the variant is fitted on. The interurban variant leaves out "
            "the crashes that q3_zone_strata's interurban fits leave out.",
            "n_level": "Of them, at the level.",
            "odds_ratio": _ODDS_RATIO,
            "or_low": _ODDS_COLUMNS["or_low"],
            "or_high": _ODDS_COLUMNS["or_high"],
            **_EFFECTIVE_COLUMNS,
        },
    ),
    "q3_junction_sensitivity": Table(
        "The junction odds ratio with the inverted junction flag of the Catalan provinces' "
        f"records from {models.JUNCTION_RECODING_YEAR} read each way, on all years and on the "
        "years from the break. One row per outcome, treatment and fit.",
        ("dgt",),
        {
            "outcome": _ODDS_COLUMNS["outcome"],
            "outcome_label": _OUTCOME_LABEL,
            "treatment": "How the flag is read.",
            "treatment_label": "The treatment in words.",
            "used": "True for the treatment the model uses.",
            "fit": "full (every year) or from break.",
            "first_year": "First year fitted.",
            "last_year": "Last year fitted.",
            "n": "Crashes fitted.",
            "n_at_junction": "Of them, at a junction as read.",
            "recoded": "Crashes whose junction level differs from the flag as published.",
            "unrecorded": "Crashes whose junction is a missing level.",
            "share_at_junction_catalonia": "Share of the Catalan crashes at a junction.",
            "odds_ratio": "Odds ratio of a crash at a junction against away from one.",
            "or_low": _ODDS_COLUMNS["or_low"],
            "or_high": _ODDS_COLUMNS["or_high"],
        },
    ),
    "q3_period_refits": Table(
        "The association model refitted on the years before "
        f"{models.JUNCTION_RECODING_YEAR}, the first year whose Catalan junction flag the model "
        "reads the other way round, and on the years from it, on all provinces and without the "
        "four Catalan provinces, with how each odds ratio moves from the first period to the "
        "second. One row per outcome, scope, term (year terms left out) or location, and period. "
        f"{_LEFT_OUT}",
        ("dgt",),
        {
            "outcome": _OUTCOME,
            "outcome_label": _OUTCOME_LABEL,
            "period": "before (the years before the break) or from (the years from it).",
            "first_year": "First year fitted.",
            "last_year": "Last year fitted.",
            "scope": "all provinces, or outside Catalonia (the four Catalan provinces left out).",
            "predictor": "The model's predictor, or location for a zone and road type read "
            "together: each combination with at least "
            f"{features.MIN_LEVEL_CRASHES:,} crashes in each period of the scope, from the "
            "periods refitted with zone and road type entered as one factor in place of their two "
            "terms (a level for each such combination; the others pooled in one level, fitted but "
            "not reported), every other predictor as in the main-effects refits.",
            "predictor_label": "The predictor in words.",
            "level": f"{_LEVEL} For a location, its zone and its road type.",
            "is_nuisance": "True for a level that records a missing value or a field left "
            "unread: fitted, never read as an effect.",
            "n": "Crashes fitted.",
            "n_level": "Of them, at the level.",
            "share_at_level": "n_level ÷ n.",
            "share_at_level_inside": "The same share among the period's crashes in the four "
            "Catalan provinces.",
            "odds_ratio": f"{_ODDS_RATIO} For a location, against a crash on an urban street in "
            "the street zone, its own level's odds ratio in the refit with zone and road type as "
            "one factor, which rests on the location's own crashes (in the main-effects refits a "
            "location is the sum of a zone term and a road-type term, which can trade places "
            "between the two periods).",
            "or_low": CLUSTERED.low("odds_ratio"),
            "or_high": CLUSTERED.high("odds_ratio"),
            "ratio_to_before": "On the rows of the later period: odds_ratio ÷ the same level's "
            "odds ratio before the break; empty on the earlier period's rows and for a level that "
            "either fit does not estimate. On a zone or road-type row neither it nor "
            "p_value_change is read on its own: the two terms describe a location only together "
            "and can trade places between the fits, a zone term falling as the road-type terms "
            "rise; the location rows give how each location moves.",
            "ratio_to_before_low": "Lower end of the 95% Wald interval of ratio_to_before, from "
            "the two fits' covariances and the covariance between them, standard errors clustered "
            "by province; empty where the level has no interval in one of the periods.",
            "ratio_to_before_high": "Upper end of that interval.",
            "p_value_change": "Two-sided p-value of the difference of the two log odds ratios "
            "(clustered); empty where the ratio has no interval.",
        },
    ),
    "q3_regime_sensitivity": Table(
        "Every odds ratio of the association model beside the same model refitted without one "
        "set of records that codes some fields its own way (models.REGIMES: "
        f"{_REGIMES}), the Catalan provinces' records among them because they fill some fields "
        "in according to the outcome, and without two sets whose rows bear on one field alone "
        f"(models.CITY_REGIMES: {_CITY_REGIMES}), found by the rules of q3_city_junction_hour. "
        "One row per set of records, outcome, predictor and level "
        f"(year terms left out). {_LEFT_OUT}",
        ("dgt",),
        {
            "regime": "The key of the set of records left out of the refit.",
            "regime_label": "That set of records in words.",
            **{k: v for k, v in _ODDS_COLUMNS.items() if k not in ("log_odds", "se")},
            "odds_ratio": _ODDS_RATIO,
            "is_nuisance": "True for a level that records a missing value or a field left "
            "unread: fitted, never read as an effect.",
            "odds_ratio_without": "The odds ratio refitted without that set of records; empty "
            "where the refit cannot estimate the level.",
            "or_low_without": CLUSTERED.low("odds_ratio_without"),
            "or_high_without": CLUSTERED.high("odds_ratio_without"),
            "crashes": "Crashes at the level, all records.",
            "crashes_without": "Crashes at the level without that set of records.",
            "n": "Crashes of the full model.",
            "n_without": "Crashes of the refit.",
            "ratio_without_to_full": "odds_ratio_without ÷ odds_ratio; empty where either of "
            "them is.",
            "within_full_interval": _WITHIN_FULL,
        },
    ),
    "q3_regime_locations": Table(
        "The odds of each outcome at each combination of zone and road type against an urban "
        "street (as in q3_location_contrasts, zone and road type as one factor) beside the same "
        "contrasts refitted without one set of records that codes some fields its own way "
        "(models.REGIMES, as in q3_regime_sensitivity). One row per set of records, outcome and "
        "location (the reference left out).",
        ("dgt",),
        {
            "regime": "The key of the set of records left out of the refit.",
            "regime_label": "That set of records in words.",
            "outcome": _OUTCOME,
            "outcome_label": _OUTCOME_LABEL,
            "zone": _LOCATION_COLUMNS["zone"],
            "road": _LOCATION_COLUMNS["road"],
            "crashes": "Crashes at this location, all records.",
            "crashes_in_regime": "Of them, in that set of records, which the refit leaves out.",
            "odds_ratio": "The odds of the outcome at this location against an urban street in "
            "the full model refitted with zone and road type as one factor, other predictors held "
            "equal.",
            "or_low": CLUSTERED.low("odds_ratio"),
            "or_high": CLUSTERED.high("odds_ratio"),
            "odds_ratio_without": "The same refitted without that set of records; empty where "
            f"fewer than {features.MIN_LEVEL_CRASHES:,} of the location's crashes remain for a "
            "level of its own, or the refit cannot estimate it.",
            "or_low_without": CLUSTERED.low("odds_ratio_without"),
            "or_high_without": CLUSTERED.high("odds_ratio_without"),
            "ratio_without_to_full": "odds_ratio_without ÷ odds_ratio; empty where "
            "odds_ratio_without is.",
            "within_full_interval": _WITHIN_FULL,
        },
    ),
    "q3_level_ratios": Table(
        "Two crash types compared in the association model by the ratio of their odds ratios, "
        "with its interval from the fit's covariance (models.level_ratio), in the model of every "
        "zone and in each zone fitted apart: two levels are told apart by this ratio, not by "
        "whether their intervals overlap. One row per outcome, stratum and pair of levels.",
        ("dgt",),
        {
            "outcome": _OUTCOME,
            "outcome_label": _OUTCOME_LABEL,
            "stratum": "all zones (the full model), or the zone fitted apart (street or "
            "interurban road).",
            "predictor": "The model's predictor.",
            "level": "The level compared.",
            "against": "The level it is compared with.",
            "odds_ratio_level": "level's odds ratio against the predictor's reference level.",
            "odds_ratio_against": "against's odds ratio against the predictor's reference level.",
            "ratio": "odds_ratio_level ÷ odds_ratio_against: how many times the odds of the "
            "outcome at level are those at against, other predictors held equal.",
            "ratio_low": "Lower end of the 95% Wald interval of ratio, from the difference of "
            "the two log odds ratios and their covariance, standard errors clustered by province; "
            "empty where either level has no interval, or the ratio's own effective_df is below "
            f"{models.MIN_EFFECTIVE_DF}.",
            "ratio_high": "Upper end of that interval.",
            "p_value": "Two-sided p-value of the difference of the two log odds ratios "
            "(clustered); empty where the ratio has no interval.",
            **_EFFECTIVE_COLUMNS,
            "n": "Crashes the fit is fitted on. The interurban fits leave out the crashes that "
            "q3_zone_strata's entry names.",
            "events": "Of them, crashes with the outcome.",
        },
    ),
    "q3_one_vehicle_types": Table(
        "The two crash types that mostly have one vehicle, set with it against a side or "
        "front-side collision of two (models.one_vehicle_types), in the model of every zone and "
        "in each zone fitted apart. The number of vehicles is one of the model's predictors, so a "
        "crash type's own odds ratio compares crashes of as many vehicles. One row per outcome, "
        "stratum and crash type.",
        ("dgt",),
        {
            "outcome": _OUTCOME,
            "outcome_label": _OUTCOME_LABEL,
            "stratum": "all zones (the full model), or the zone fitted apart (street or "
            "interurban road).",
            "level": "The crash type.",
            "against": "The crash type it is compared with, the model's reference.",
            "crashes": "Crashes of the type in the stratum.",
            "share_one_vehicle": "Share of them recorded with one vehicle (0 to 1).",
            "share_one_vehicle_against": "The same share for the type in against (0 to 1).",
            "odds_ratio_same_vehicles": "The crash type's own odds ratio, against the type in "
            "against at the same number of vehicles, other predictors held equal.",
            "odds_ratio": "The odds ratio of the crash type with one vehicle, against the type in "
            "against with two: odds_ratio_same_vehicles × the odds ratio of one vehicle against "
            "two, other predictors held equal. An association, not an effect.",
            "or_low": "Lower end of the 95% Wald interval of odds_ratio, from the covariance of "
            "the two terms, standard errors clustered by province; empty where either term has no "
            f"interval, or the sum's own effective_df is below {models.MIN_EFFECTIVE_DF}.",
            "or_high": "Upper end of that interval.",
            **_EFFECTIVE_COLUMNS,
        },
    ),
    "q3_holdout_summary": Table(
        "The association model fitted without a year term on the years before "
        f"{models.JUNCTION_RECODING_YEAR}, the first year whose Catalan junction flag the model "
        "reads the other way round, and scored on every year from it (models.HOLDOUT_YEARS). One "
        "row per outcome.",
        ("dgt",),
        {
            "outcome": _ODDS_COLUMNS["outcome"],
            "outcome_label": _OUTCOME_LABEL,
            "train_years": "Years fitted.",
            "test_years": "Years scored.",
            "first_train_year": "First year fitted.",
            "last_train_year": "Last year fitted.",
            "first_test_year": "First year scored.",
            "last_test_year": "Last year scored.",
            "train_crashes": "Crashes fitted.",
            "test_crashes": "Crashes scored.",
            "test_events": "Of them, with the outcome.",
            "base_rate_train": "Share with the outcome in the years fitted.",
            "base_rate_test": "Share with the outcome in the years scored.",
            "mean_predicted": "Mean prediction for the years scored.",
            "brier": "Brier score (lower is better).",
            "brier_train_rate": "Brier score of predicting base_rate_train for every crash.",
            "brier_skill": "1 − brier ÷ brier_train_rate.",
            "brier_test_mean": "Brier score of predicting the scored years' own mean (an oracle "
            "shown for comparison).",
            "auc": "Area under the ROC curve.",
            "auc_recorded_only": "The same with every missing-value level folded into its "
            "reference.",
            "auc_missing_only": "The same from nothing but which fields were left unrecorded.",
            "auc_city_years_read": "The same with the fields the model leaves unread in some "
            "city-years (not_read in q3_city_year_recording) read as recorded there: the ranking "
            "those fields add, their outcome-filled recording included.",
            "levels_merged_on_training_years": "Levels too small on the years fitted, merged "
            "into their reference; empty where there are none.",
            "levels_left_out_on_training_years": "Levels the fit on those years leaves out: those "
            "whose crashes there all have the outcome or all lack it, and those that mark the same "
            "crashes as levels of other predictors.",
        },
    ),
    "q3_calibration": Table(
        "How the association model's predictions compare with what happened in the years it was "
        "scored on (the holdout of q3_holdout_summary): the crashes of those years in ten groups "
        "of equal size, by predicted probability. One row per outcome and tenth.",
        ("dgt",),
        {
            "decile": "The tenth of predicted probability, 1 (lowest) to 10 (highest).",
            "crashes": "Crashes of the years scored in the tenth.",
            "predicted": "Their mean predicted probability of the outcome (0 to 1).",
            "observed": "Their share with the outcome (0 to 1).",
            "outcome": _OUTCOME,
            "outcome_label": _OUTCOME_LABEL,
        },
    ),
    "q3_crash_type_recording": Table(
        "How each place's records give the crash type among the crashes "
        f"{_SEVERE_24H} (severe) and the others, {_DGT_YEARS}: a place is a city with at least "
        f"{features.CITY_UNIT_CRASHES:,} crashes, or a province without its cities. A crash type "
        "that a place's records give according to the outcome has its share of the severe "
        f"crashes far apart from its share of the others. {_NO_PLACEHOLDERS} One row per place and "
        "crash type.",
        ("dgt",),
        {
            "province": "INE province code.",
            "municipality": "INE code of the city; empty for a province without its cities.",
            "place": "The place in words.",
            "city": "True for a city counted apart from its province.",
            "catalan": "True for the four Catalan provinces.",
            "crash_type": "The crash type as the association model reads DGT's code (the Catalan "
            "provinces' overturn code as a fall), before any is left unread.",
            "severe": f"The place's crashes of this type {_SEVERE_24H}.",
            "other": "The place's other crashes of this type.",
            "severe_crashes": f"All the place's crashes {_SEVERE_24H}.",
            "other_crashes": "All the place's other crashes.",
        },
    ),
    "q3_city_year_recording": Table(
        "How the records of each municipality, year and zone outside the four Catalan provinces "
        "fill in the junction, lighting, weather, road surface and alignment among the crashes "
        f"{_SEVERE_24H} "
        f"(severe) and the others, {_DGT_YEARS}. A field is filled in according to the outcome "
        f"in a cell when {_RULE} (the Catalan severity model's rule). One row per cell with at "
        f"least {features.MIN_CELL_SEVERE} severe crashes, and per field.",
        ("dgt",),
        {
            "province": "INE province code.",
            "province_name": "The province.",
            "municipality": "INE municipality code as DGT records it, its code for small towns "
            "(00000), pooled by province, included; empty for the interurban crashes of the three "
            f"Basque provinces in {min(MICRODATA_YEARS)}, whose records give no municipality, so "
            "each of those cells is a whole province.",
            "city": "The city's name where the pages name it; empty otherwise.",
            "year": "Calendar year.",
            "zone": "The zone as the association model reads it (street, interurban road and so "
            "on).",
            "field": "The field's key in the model: junction, lighting, weather, surface or "
            "alignment.",
            "field_label": "The field in words.",
            "severe_crashes": f"The cell's crashes {_SEVERE_24H}.",
            "other_crashes": "The cell's other crashes.",
            "severe_unrecorded": "Of the severe crashes, those that leave the field unrecorded "
            "(unknown or not specified, never not applicable).",
            "other_unrecorded": "Of the others, those that leave it unrecorded.",
            "unrecorded": "severe_unrecorded + other_unrecorded.",
            "unrecorded_share_severe": "severe_unrecorded ÷ severe_crashes (0 to 1).",
            "unrecorded_share_other": "other_unrecorded ÷ other_crashes (0 to 1).",
            "ratio_severe_to_other": "unrecorded_share_severe ÷ unrecorded_share_other; empty "
            "where none of the other crashes leaves the field unrecorded.",
            "outcome_dependent": f"True when {_RULE}.",
            "p_value": "Two-sided p-value of a Fisher exact test of the two unrecorded shares: "
            "how often chance alone would set them as far apart in a cell of that size.",
            "p_holm": "p_value corrected by Holm's method for every row with at least "
            f"{features.MIN_CELL_UNRECORDED} crashes unrecorded, the rows the rule could name; "
            "empty for the other rows.",
            "not_read": "True where the association model leaves the field unread in the cell: "
            f"outcome_dependent, at least {features.MIN_CELL_UNRECORDED} crashes unrecorded and "
            f"p_holm below {features.CELL_ALPHA:.0%}.",
        },
    ),
    "q3_city_junction_hour": Table(
        "How the records of each municipality give the junction flag and hour 0 by year, "
        f"{_DGT_YEARS}, with the rules that find the years in which a city's records give either "
        "their own way. The association model reads both fields as recorded, and "
        "q3_regime_sensitivity gives its odds ratios without the crashes concerned. One row per "
        f"municipality and year with at least {features.CITY_YEAR_CRASHES} crashes; DGT's codes "
        "for small towns pooled by province are left out.",
        ("dgt",),
        {
            "province": "INE province code.",
            "province_name": "The province.",
            "municipality": "INE municipality code.",
            "city": "The city's name where the pages name it; empty otherwise.",
            "year": "Calendar year.",
            "crashes": "The model's crashes.",
            "at_junction": "Of them, those at a junction as the model reads the flag, the Catalan "
            "provinces' inverted years the other way round (q3_junction_coding).",
            "share_at_junction": "at_junction ÷ crashes (0 to 1).",
            "junction_change": "share_at_junction less the year before's; empty where the table "
            "has no row for that year.",
            "junction_jump": f"True where junction_change is {features.JUNCTION_JUMP} or more "
            f"either way, both years have at least {features.JUNCTION_JUMP_CRASHES} crashes and "
            "the change times the smaller year's crashes is at least "
            f"{features.JUNCTION_JUMP_MOVED}.",
            "junction_low": "True in a municipality with such a jump for the years with at least "
            f"{features.JUNCTION_JUMP_CRASHES} crashes whose share lies {features.JUNCTION_JUMP} "
            "or more below the highest of them: the crashes the refit leaves out.",
            "hour_zero": "Of the crashes, those recorded at hour 0, from midnight to 00:59.",
            "hour_zero_daylight": "Of those, coded in daylight, which no crash at that hour is.",
            "hour_filled": "True where hour_zero_daylight is at least "
            f"{features.HOUR_FILLED_CRASHES} and at least {features.HOUR_FILLED_SHARE:.0%} of the "
            "crashes: the records give hour 0 to crashes with no hour recorded. The refit leaves "
            "out the year's crashes at hour 0.",
        },
    ),
    "q3_junction_coding": Table(
        "DGT's junction flag by year, in the four Catalan provinces and in the rest of Spain, as "
        "published (the flagged_ columns) and as the association model reads it (at_junction and "
        "away_from_junction): the model takes the flag the other way round in the province-years "
        "where it reads inverted (dgt_audit_junction_coding). Each reading is set against the rest "
        "of the record, where a junction type, or a right-of-way field filled in with yes or no, "
        f"points to a junction. {_NO_PLACEHOLDERS} One row per region and year.",
        ("dgt",),
        {
            "region": "Catalonia (its four provinces) or rest of Spain.",
            "year": "Calendar year.",
            "crashes": "Injury crashes.",
            "inverted_province_years": "The region's provinces whose flag reads inverted that "
            "year.",
            "crashes_in_inverted_province_years": "The crashes of those provinces.",
            "flagged_at": "Crashes the flag places at a junction.",
            "flagged_at_with_junction_type": "Of them, those whose record gives a junction type.",
            "flagged_at_with_right_of_way": "Of flagged_at, those whose record fills in a "
            "right-of-way field.",
            "flagged_at_with_junction_fields": "Of flagged_at, those with either.",
            "flagged_away": "Crashes the flag places away from a junction.",
            "flagged_away_with_junction_type": "Of them, those whose record gives a junction type.",
            "flagged_away_with_right_of_way": "Of flagged_away, those whose record fills in a "
            "right-of-way field.",
            "flagged_away_with_junction_fields": "Of flagged_away, those with either.",
            "at_junction": "Crashes the model reads as at a junction.",
            "at_junction_with_junction_fields": "Of them, those with a junction type or a "
            "right-of-way field filled in.",
            "away_from_junction": "Crashes the model reads as away from a junction.",
            "away_with_junction_fields": "Of them, those with a junction type or a right-of-way "
            "field filled in.",
            "recoded": "Crashes whose flag the model reads the other way round.",
            "near_junction_fields": "Catalan crashes flagged away from a junction, in the "
            "province-years whose flag does not read inverted, with a junction type or a "
            "right-of-way field filled in; 0 for the rest of Spain.",
            "share_flagged_at": "flagged_at ÷ crashes (0 to 1).",
            "share_at_junction": "at_junction ÷ crashes (0 to 1).",
        },
    ),
    "q3_recording_regime": Table(
        "Where the crashes are for which the association model has no value of a field, because "
        "the record gives none or because the model leaves the field unread: their split between "
        "the four Catalan provinces and the rest of Spain, their share in each group of records "
        "the model is refitted without (q3_regime_sensitivity), and the province and year that "
        f"hold more of them than any other. {_NO_PLACEHOLDERS} One row per field and level.",
        ("dgt",),
        {
            "predictor": "The field's key in the model.",
            "predictor_label": "The field in words.",
            "level": "unknown or not specified, as the record says; not read, in the records "
            "whose field the model leaves unread as a whole (Catalonia's, for the crash type "
            "Barcelona city's, and for the vehicle count the crashes whose pedestrians it counts, "
            "pedestrians_among_vehicles in dgt_audit_detectors); not read (city-year), in the "
            "cities' years it leaves unread (q3_city_year_recording).",
            "crashes": "The model's crashes at the level.",
            "crashes_catalonia": "Of them, those in the four Catalan provinces.",
            "crashes_elsewhere": "Of the crashes, those in the rest of Spain.",
            "share_of_catalan_crashes": "crashes_catalonia as a share of the model's Catalan "
            "crashes (0 to 1).",
            "share_of_other_crashes": "crashes_elsewhere as a share of the model's other crashes "
            "(0 to 1).",
            "catalan_share_of_level": "crashes_catalonia ÷ crashes (0 to 1).",
            "catalan_share_of_all_crashes": "The Catalan provinces' share of all the model's "
            "crashes, to set beside catalan_share_of_level.",
            **{
                f"share_in_{key}": f"Share of the level's crashes in {regime.label} (0 to 1)."
                for key, regime in models.REGIMES.items()
            },
            "main_province": "INE code of the province that, in main_year, holds more of the "
            "level's crashes than any other province in one year.",
            "main_year": "That year.",
            "main_province_year_share": "Its share of the level's crashes (0 to 1).",
        },
    ),
    "q3_city_year_sensitivity": Table(
        "Every odds ratio of the association model beside the same model with the fields it "
        "leaves unread in some city-years (not_read in q3_city_year_recording) read as recorded "
        "there instead. One row per outcome and level (year terms and reference levels left "
        "out); a level that one of the two fits lacks or leaves out keeps that side empty.",
        ("dgt",),
        {
            "outcome": _OUTCOME,
            "outcome_label": _OUTCOME_LABEL,
            "predictor": "The model's predictor.",
            "predictor_label": "The predictor in words.",
            "level": _LEVEL,
            "is_nuisance": "True for a level that records a missing value or a field left "
            "unread: fitted, never read as an effect.",
            "odds_ratio": "The level's odds ratio in the model.",
            "or_low": CLUSTERED.low("odds_ratio"),
            "or_high": CLUSTERED.high("odds_ratio"),
            "odds_ratio_as_recorded": "The level's odds ratio with those fields read as recorded.",
            "or_low_as_recorded": CLUSTERED.low("odds_ratio_as_recorded"),
            "or_high_as_recorded": CLUSTERED.high("odds_ratio_as_recorded"),
            "crashes": "Crashes at the level in the model.",
            "crashes_as_recorded": "Crashes at the level with the fields read as recorded.",
            "ratio_as_recorded_to_model": "odds_ratio_as_recorded ÷ odds_ratio; empty where "
            "either of them is.",
            "within_model_interval": "True when odds_ratio_as_recorded lies within the model's "
            "interval, False when it does not or the reading as recorded lacks the level, and "
            "empty where the model gives the level no interval.",
        },
    ),
    "q3_outcome_recording": Table(
        "How each province's records fill in alignment, road surface, weather and lighting, "
        "among severe crashes (a death, or an admission to hospital for more than 24 hours, "
        f"counted at 24 hours) and the others, {_DGT_YEARS}. Counts. {_NO_PLACEHOLDERS} One row "
        "per province.",
        ("dgt",),
        {
            "province": "INE province code.",
            "province_name": "The province.",
            "catalan": "True for the four Catalan provinces.",
            "severe_crashes": "Severe crashes: with a death, or an admission to hospital for "
            "more than 24 hours, counted at 24 hours.",
            "other_crashes": "Other crashes: the rest.",
            **{
                f"{group}_{name}": text.format(group=group.capitalize())
                for group in ("severe", "other")
                for name, text in (
                    ("off_street", "{group} crashes the alignment field applies to (off streets)."),
                    ("off_street_alignment_unknown", "Of those, with alignment unknown."),
                    ("wet", "{group} crashes on a wet surface."),
                    ("rain", "{group} crashes in rain."),
                    ("rain_wet", "{group} crashes in rain on a wet surface."),
                    ("rain_dry", "{group} crashes in rain on a dry surface."),
                    ("dark_hours", "{group} crashes between 01:00 and 04:59, dark all year."),
                    ("dark_hours_daylight", "Of those, coded in daylight."),
                )
            },
        },
    ),
    "q3_road_coding": Table(
        "The road type of crashes in the street zone by year, in Catalonia and the rest of "
        "Spain: the urban-street code, code 14 ('other') and the crashes the model reads as "
        f"urban streets instead. {_NO_PLACEHOLDERS} One row per region and year.",
        ("dgt",),
        {
            "region": "Catalonia or rest of Spain.",
            "year": "Calendar year.",
            "street_crashes": "Crashes in the street zone.",
            "street_coded_urban_street": "Of them, coded as an urban street.",
            "street_coded_other": "Of street_crashes, coded 14, 'other'.",
            "recoded": "Crashes the model reads as urban streets instead.",
            "recoded_province_years": "Province-years in which it does.",
        },
    ),
    "q3_profiles": Table(
        "The association model's predicted probability of each outcome for six named crash "
        f"profiles in {models.PROFILE_YEAR}, the latest year of the records, predictors not named "
        "sitting at their reference level, and the recorded share of the crashes with the "
        "circumstances the profile names. One row per profile.",
        ("dgt",),
        {
            "profile": "The crash profile.",
            "year": "The year the probabilities are predicted in, the latest year of the records.",
            "death_within_30_days": "Predicted probability of a death within 30 days (0 to 1).",
            "death_or_hospitalisation_within_30_days": "Predicted probability of a death, or an "
            "admission to hospital for more than 24 hours, within 30 days (0 to 1).",
            "crashes": "Crashes the model is fitted on with the circumstances the profile names, "
            "whatever their others.",
            "recorded_death_within_30_days": "Share of those crashes with a death within 30 days "
            "(0 to 1).",
            "recorded_death_or_hospitalisation_within_30_days": "Share of those crashes with a "
            "death, or an admission to hospital for more than 24 hours, within 30 days (0 to 1).",
        },
    ),
    # ------------------------------------------------------------------ Catalonia
    "cat_fatal_share": Table(
        "The share of crashes with a death or serious injury in Catalonia that were fatal, by "
        f"circumstance, over the file's years. {_CAT_DEATHS} Road type is given only for the years in "
        "which the file codes motorways and dual carriageways. One row per breakdown and level.",
        ("sct",),
        dict(_SHARE_COLUMNS),
    ),
    "cat_frequency": Table(
        f"Crashes with a death or serious injury in Catalonia by year, demarcation and zone, "
        f"with fatal crashes, deaths and serious injuries. {_CAT_DEATHS} One row per year, "
        "demarcation and zone.",
        ("sct",),
        {
            "year": "Calendar year.",
            "demarcation": "Demarcation (province) of the crash.",
            "zone": "The file's zone (zona): urban (streets and roads through towns) or "
            "interurban road. cat_fatal_share's zone has three levels instead.",
            "crashes": "Crashes with a death or serious injury.",
            "fatal_crashes": "Of them, fatal.",
            "deaths": "Deaths the file records.",
            "serious_injuries": "Serious injuries the file records.",
        },
    ),
    "cat_road_type_by_year": Table(
        "Crashes with a death or serious injury in Catalonia by road type and year, as the "
        "Catalan file codes them and as DGT's records code the crashes with a death or serious "
        "injury within 24 hours in the four provinces. One row per source, year and road type.",
        ("sct", "dgt"),
        {
            "source": "Servei Català de Trànsit or DGT.",
            "year": "Calendar year.",
            "road_type": "The source's own road-type value or code group.",
            "label": "The road type in words.",
            "crashes": "Crashes.",
            "fatal_crashes": "Of them, fatal (for DGT, a death within 24 hours).",
            "file_codes_motorways": "True for a year in which the Catalan file codes motorways "
            "and dual carriageways as such.",
        },
    ),
    "cat_dgt_road_type_ratios": Table(
        "The fatal shares on motorways and on dual carriageways against the share on conventional "
        "roads, as ratios, in DGT's records for the four Catalan provinces: the DGT rows of "
        "cat_road_type_by_year, pooled over its years. The intervals are widened by the "
        "dispersion between years with Student's t, as speed_severity_pooled's are. One row per "
        "road type and reference.",
        ("dgt",),
        {
            "road_type": "motorway (toll or free) or dual carriageway.",
            "reference": "The roads it is compared with: conventional roads, or conventional roads "
            "and DGT's other codes, which are neither these types nor an urban street.",
            "years": "The years pooled.",
            "crashes": "Crashes on the road type with a death or serious injury within 24 hours.",
            "fatal_crashes": "Of them, with a death within 24 hours.",
            "fatal_share": "fatal_crashes ÷ crashes.",
            "crashes_reference": "The same crashes on the reference roads.",
            "fatal_crashes_reference": "Of them, with a death within 24 hours.",
            "fatal_share_reference": "fatal_crashes_reference ÷ crashes_reference.",
            "ratio": "fatal_share ÷ fatal_share_reference.",
            "ratio_low": "Lower end of the 95% interval of ratio: the log-normal Poisson interval "
            "widened by the square root of dispersion, with Student's t on df.",
            "ratio_high": "Upper end of that interval.",
            "dispersion": "Pearson dispersion of a Poisson model of the yearly fatal crashes, with "
            "road type and year terms and crashes as exposure, at least 1.",
            "df": "Its residual degrees of freedom.",
            "p_value": "Two-sided p-value of the same Student's t test of equal shares.",
        },
    ),
    "cat_road_type_by_road": Table(
        "The roads the Catalan file codes as motorways or dual carriageways along their length "
        "in the years that code road types, with their crashes in those years and in the other "
        "years by recorded road type. A road is listed when at least "
        f"{descriptive.WHOLE_ROAD_SHARE:.0%} of its crashes in those years are coded as on a "
        "motorway or a dual carriageway; a name the file writes in capitals and in small letters "
        "is one road. One row per road.",
        ("sct",),
        {
            "road": "The road.",
            "years_coding_road_types": "The years in which the file codes road types.",
            "coded_as": "What the file codes the road as in those years.",
            **{
                f"{name}_{period}": f"{text} {when}."
                for period, when in (
                    ("coded_years", "in the years coding road types"),
                    ("other_years", "in the other years"),
                )
                for name, text in (
                    ("crashes", "Crashes on the road"),
                    ("motorway", "Of them, coded as a motorway"),
                    ("dual_carriageway", "Coded as a dual carriageway"),
                    ("conventional", "Coded as a conventional road"),
                )
            },
        },
    ),
    "cat_vs_dgt_province_year": Table(
        "The Catalan file's crashes beside DGT's crash records for the four Catalan provinces, "
        "by province and year, over the years both cover. A reconciliation: no crash is matched. "
        "One row per province and year.",
        ("sct", "dgt"),
        {
            "year": "Calendar year.",
            "province_code": "INE province code.",
            "demarcation": "The province.",
            "cat_crashes_fatal_or_serious": "Crashes in the Catalan file.",
            "cat_crashes_fatal": "Of them, fatal.",
            "cat_crashes_fatal_repeated": "Of the fatal ones, those beyond the first of a group of "
            "rows with the same date, minute, municipality and counts of deaths, serious injuries "
            "and units involved: probably crashes recorded more than once.",
            "dgt_crashes_fatal_30d": "DGT: crashes with a death within 30 days.",
            "dgt_crashes_fatal_or_serious_30d": "DGT: crashes with a death, or an admission to "
            "hospital for more than 24 hours, counted at 30 days.",
            "dgt_crashes_fatal_24h": "DGT: crashes with a death within 24 hours.",
            "dgt_crashes_fatal_or_serious_24h": "DGT: crashes with a death, or an admission to "
            "hospital for more than 24 hours, counted at 24 hours.",
            "ratio_fatal_or_serious_30d": "cat_crashes_fatal_or_serious ÷ "
            "dgt_crashes_fatal_or_serious_30d.",
            "ratio_fatal_30d": "cat_crashes_fatal ÷ dgt_crashes_fatal_30d.",
            "ratio_fatal_24h": "cat_crashes_fatal ÷ dgt_crashes_fatal_24h.",
        },
    ),
    "cat_per_resident_province_year": Table(
        "Crashes with a death or serious injury and deaths in Catalonia per 100,000 residents of "
        f"the province (INE, 1 July), by province and year. {_CAT_DEATHS} A rate per resident, "
        "not a risk per trip or kilometre. One row per province and year.",
        ("sct", "ine"),
        {
            "year": "Calendar year.",
            "province_code": "INE province code.",
            "demarcation": "The province.",
            "crashes_fatal_or_serious": "Crashes in the Catalan file.",
            "crashes_fatal": "Of them, fatal.",
            "deaths": "Deaths the file records.",
            "population": "Residents of the province on 1 July.",
            "crashes_fatal_or_serious_per_100k_residents": "crashes_fatal_or_serious per "
            "100,000 residents.",
            "crashes_fatal_per_100k_residents": "crashes_fatal per 100,000 residents.",
            "deaths_per_100k_residents": "deaths per 100,000 residents.",
        },
    ),
    "cat_dgt_late_deaths": Table(
        "What the 24-hour definition of a fatal crash leaves out: in DGT's records for the four "
        "Catalan provinces, over the years both sources cover, the crashes with a death within 30 "
        "days that had one within 24 hours, and the fatal share of the crashes with a death or "
        "serious injury within 24 hours under each definition. One row per group.",
        ("dgt",),
        {
            "dimension": "all crashes, zone or crash type.",
            "level": "The group.",
            "years": "The years counted.",
            "crashes_fatal_30d": "Crashes with a death within 30 days.",
            "of_which_fatal_24h": "Of them, with a death within 24 hours.",
            "share_fatal_within_24h": "of_which_fatal_24h ÷ crashes_fatal_30d.",
            "crashes_fatal_or_serious_24h": "Crashes with a death or serious injury within 24 "
            "hours (the Catalan file's population).",
            "of_which_fatal_30d": "Of them, with a death within 30 days.",
            "fatal_share_24h": "of_which_fatal_24h ÷ crashes_fatal_or_serious_24h.",
            "fatal_share_30d": "of_which_fatal_30d ÷ crashes_fatal_or_serious_24h.",
        },
    ),
    "ml_recording_artefacts": Table(
        "Whether a field's placeholder in the Catalan file ('not specified' or an unexplained "
        "'NA') records a circumstance or how fully a crash was recorded: its rate among fatal and "
        f"serious crashes, by year and by place. {_BUT_LAST} One row per field and placeholder.",
        ("sct",),
        {
            "column": "The file's field.",
            "level": f"The placeholder, as the file writes it. {_NA_IS_TEXT}",
            "rows": "Crashes carrying it.",
            "rate": "rows ÷ all crashes.",
            "rate_fatal": "Its rate among fatal crashes.",
            "rate_serious": "Its rate among serious (non-fatal) crashes.",
            "ratio_fatal_to_serious": "rate_fatal ÷ rate_serious.",
            "rate_first_year": "Its rate in the first year scanned.",
            "rate_last_year": "Its rate in the last year scanned.",
            "rate_min_year": "Its lowest yearly rate.",
            "rate_max_year": "Its highest yearly rate.",
            "rate_barcelona_municipality": "Its rate in Barcelona municipality.",
            "rate_rest_of_catalonia": "Its rate in the rest of Catalonia.",
            "rate_min_demarcation": "Its lowest rate in a demarcation.",
            "rate_max_demarcation": "Its highest rate in a demarcation.",
            "structural_explanation": "The condition that explains the placeholder; empty where "
            "none does.",
            "structural_coverage": "Share of the placeholder's crashes that meet that condition; "
            "empty where there is none.",
            "verdict": "structural (the condition covers at least "
            f"{recording.STRUCTURAL_COVERAGE:.0%} of its crashes), too rare to matter (under "
            f"{recording.MIN_RATE:.0%} of crashes), outcome-dependent recording "
            f"(ratio_fatal_to_serious is {recording.RATIO_LIMIT:g} or more, or its inverse or "
            "less) or no strong outcome dependence.",
        },
    ),
    "ml_recording_levels": Table(
        f"Every level with at least {recording.LEVEL_MIN_ROWS} crashes of the fields the Catalan "
        "severity model reads: its fatal crashes against the number expected from the fatal share "
        f"of the other crashes in the same zone. {_BUT_LAST} One row per field and level.",
        ("sct",),
        {
            "column": "The file's field, or a field this study forms from it (involves_ and a "
            "kind of vehicle or person, hour_band, speed_limit_category, n_units, demarcation).",
            "level": "The level as recorded or formed; involved for the involves_ fields, whose "
            f"other crashes are not scanned. {_NA_IS_TEXT}",
            "rows": "Crashes at the level.",
            "fatal": "Of them, fatal.",
            "expected_fatal": "Fatal crashes expected from the other crashes of the same zone.",
            "ratio_to_expected": "fatal ÷ expected_fatal.",
            "p_value": "Two-sided exact Poisson p-value of the difference.",
            "verdict": "outcome-dependent recording (flagged: the ratio is "
            f"{recording.LEVEL_RATIO_LIMIT:g} or more, or its inverse or less, and the test passes "
            "after correcting for the number of levels scanned) or not flagged.",
        },
    ),
    "mq_cat_checks": Table(
        "Consistency checks of the Catalan file. One row per check.",
        ("sct",),
        {"check": "The check.", "value": "Its result: a count or a date."},
    ),
    # ------------------------------------------------------------------ Barcelona
    "bcn_person_severity_share": Table(
        f"The share of people in crashes the Guàrdia Urbana attended in Barcelona in {_BCN_YEAR} who "
        "were seriously hurt (in hospital more than 24 hours) or killed, among those whose "
        "outcome was recorded, by road user and other breakdowns. Deaths are those the force "
        "records, within or after 24 hours. One row per breakdown and level.",
        ("bcn",),
        {
            **_SHARE_COLUMNS,
            "level": f"{_SHARE_COLUMNS['level']} A field the file leaves empty has the level not "
            "recorded.",
            "n_incl_unrecorded": "n with the people whose outcome was not recorded counted in, "
            "as not seriously hurt.",
            "share_incl_unrecorded": "events ÷ n_incl_unrecorded.",
        },
    ),
    "bcn_crash_severity_share": Table(
        f"The share of crashes the Guàrdia Urbana attended in Barcelona in {_BCN_YEAR} with someone "
        "seriously hurt or killed, by crash type, recorded cause and other breakdowns. Of the "
        "causes, driver marks a driver cause and mediate a contributing factor, and pedestrian "
        "causes are a breakdown of their own; a crash can have several. One row per breakdown "
        "and level.",
        ("bcn",),
        {
            **_SHARE_COLUMNS,
            "level": f"{_SHARE_COLUMNS['level']} A field the file leaves empty has the level "
            "blank, not recorded, none recorded or none_recorded, depending on the breakdown.",
        },
    ),
    "bcn_people_by_severity": Table(
        f"Person records of the Barcelona {_BCN_YEAR} crashes by role and injury severity: counts, not "
        "rates. One row per role and severity.",
        ("bcn",),
        {
            "person_role": "driver, passenger or pedestrian.",
            "injury_severity": "fatal, serious, minor, uninjured, not_recorded (no outcome in the "
            "record) or excluded_natural_death (a natural death, left out of the shares).",
            "person_records": "Person records.",
        },
    ),
    "bcn_cause_profiles": Table(
        f"How Barcelona's {_BCN_YEAR} crashes with alcohol or speed recorded as a mediate cause differ "
        "from the others: shares of time and type. It describes recorded crashes; it does not say "
        "that the cause made them happen at night or take a given form. One row per cause, group "
        "and measure.",
        ("bcn",),
        {
            "cause": "alcohol or speed.",
            "group": "Crashes with the cause recorded, or without.",
            "measure": "The share given: night shift, weekend, a single vehicle, someone seriously "
            f"hurt or killed, or one of the group's {descriptive.PROFILE_CRASH_TYPES} most frequent "
            "crash types, with any tied for the last place. A type without a row is less frequent, "
            "not necessarily zero.",
            **{k: v for k, v in _SHARE_COLUMNS.items() if k in ("n", "events", "share")},
            "n": "Crashes in the group.",
            "events": "Of them, with the measure.",
            "ci_low": _SHARE_COLUMNS["ci_low"],
            "ci_high": _SHARE_COLUMNS["ci_high"],
            "small_n": _SHARE_COLUMNS["small_n"],
        },
    ),
    "mq_bcn_structure": Table(
        f"The structure of the six Barcelona {_BCN_YEAR} tables: rows, crash identifiers and rows per "
        "crash. One row per table.",
        ("bcn",),
        {
            "table": "The table.",
            "rows": "Rows.",
            "source_columns": "Columns as published.",
            "distinct_crash_ids": "Distinct crash identifiers.",
            "ids_not_in_crash_table": "Identifiers absent from the crash table.",
            "crashes_missing_from_table": "Crashes of the crash table absent from this table.",
            "min_rows_per_crash": "Fewest rows for a crash.",
            "max_rows_per_crash": "Most rows for a crash.",
            "crashes_with_more_than_one_row": "Crashes with more than one row.",
        },
    ),
    "mq_bcn_count_semantics": Table(
        f"How the Guàrdia Urbana's crash table for {_BCN_YEAR} counts people and vehicles: its "
        "count columns hold no explicit zero, so a blank is read as zero, and the counts are set "
        "against the person table crash by crash. The crash table counts deaths within 24 hours, "
        "so a person who died later is among its serious injuries. One row per check.",
        ("bcn",),
        {
            "check": "What is counted, in words. The columns it names are the file's: Numero_morts "
            "(deaths), Numero_lesionats_greus (serious injuries), Numero_lesionats_lleus (minor "
            "injuries), Numero_victimes (victims) and Numero_vehicles_implicats (vehicles).",
            "value": "The count, of cells, crashes, people or vehicles as the check says.",
        },
    ),
    "bcn_vs_dgt_month": Table(
        "The Guàrdia Urbana's crash and person tables for Barcelona beside DGT's crash records of "
        "the city (municipality code 08019), by month, each source under its own definitions. A "
        "comparison of totals: no crash is matched, and close totals do not show that the two "
        "hold the same crashes. One row per month.",
        ("bcn", "dgt"),
        {
            "year": "Calendar year.",
            "month": "Month of the crash (1 to 12).",
            "gu_crashes": "Crashes the Guàrdia Urbana attended, with or without a victim.",
            "gu_crashes_with_victim": "Of them, crashes with at least one victim in its crash "
            "table.",
            "dgt_crashes": "DGT's crash records in the municipality as DGT publishes them, the "
            "records with placeholders for the crash's circumstances included, which the study "
            "counts as deaths and not as crashes, as the coding audit tables count them.",
            "dgt_crashes_with_victim_24h": "Of them, records with a victim within 24 hours (a "
            "record without one counts only a death after the first day, as the records with "
            "placeholders do, so this count leaves them out).",
            "gu_victims": "Victims in the Guàrdia Urbana's crash table: deaths within 24 hours "
            "and serious and slight injuries.",
            "dgt_victims_24h": "DGT: victims counted at 24 hours (deaths, people in hospital for "
            "more than 24 hours and other injured people).",
            "gu_serious_injuries": "Seriously injured in the Guàrdia Urbana's crash table: people "
            "in hospital for more than 24 hours, with the people who died after the first 24 "
            "hours.",
            "dgt_hospitalised_24h": "DGT: people in hospital for more than 24 hours, counted at "
            "24 hours.",
            "gu_slight_injuries": "Slightly injured in the Guàrdia Urbana's crash table, people "
            "who refused medical care among them.",
            "gu_refused_care": "Person records of slightly injured people who refused medical "
            "care.",
            "gu_crashes_refused_care_only": "Crashes with a victim whose casualties in the person "
            "table all refused medical care.",
            "dgt_not_hospitalised_24h": "DGT: injured people not in hospital for more than 24 "
            "hours, counted at 24 hours; DGT's definition counts them only if the health "
            "services attended them.",
            "gu_deaths_24h": "Deaths within 24 hours in the Guàrdia Urbana's crash table.",
            "dgt_deaths_24h": "DGT: deaths within 24 hours.",
            "gu_deaths_after_24h": "Person records of people who died after the first 24 hours "
            "(the category states no upper limit); the crash table counts them among the "
            "seriously injured.",
            "dgt_deaths_30d": "DGT: deaths within 30 days.",
        },
    ),
    # ------------------------------------------------------------------ the Catalan severity model
    "sev_contrasts": Table(
        "The Catalan severity model's predicted fatal share for a reference crash, a front-side "
        "collision between two cars or vans, and for each change of it by one circumstance: on an "
        "interurban road and on an urban street; and a heavy vehicle against none, averaged over "
        "every fitted crash and over those on each kind of road. The model puts the reference crash "
        "too low (sev_nearest_crashes). "
        "Fatal is the Catalan file's label, whose counts equal DGT's crashes with a death within "
        "24 hours. Associations between modelled crashes, not effects. "
        f"{_NO_URBAN_USERS} One row per base, input and level.",
        ("sct",),
        {
            **_CONTRAST_COLUMNS,
            **_empty_on(
                _ON_AVERAGES,
                _bounds("probability", "probability", _SEV_DELTA)
                | _bounds("base_probability", "base_probability", _SEV_DELTA),
            ),
            **_bounds("ratio", "ratio", _SEV_DELTA),
            "crashes_with_level": _SEV_SUPPORT,
            "crashes_like_scenario": "Of them, those that also share the base's lighting and "
            "time of day or, on a row that changes one of these, the other; empty on "
            f"{_ON_AVERAGES}.",
            "base": f"The reference crash, interurban or urban, {_AVERAGE_BASE}. Three more rows "
            "average in the same way over the fitted crashes on urban streets, on roads through "
            "towns and on interurban roads. An average changes the heavy vehicle alone and keeps "
            "the recorded number of units, so it also reads the model's term in crashes that could "
            "not hold one more.",
        },
    ),
    "sev_nearest_crashes": Table(
        "The recorded crashes nearest the interurban reference crash of the severity model and "
        "nearest each worked example of the model page, beside the model's mean estimate for the "
        "same crashes. Nearest means the same zone, crash type, position at a junction, number of "
        "vehicles and road users, and in the row that changes it the same posted limit; the road, "
        "the province, the light, the weather, the surface and the hour vary. A mean outside the "
        "recorded interval says that the model puts such crashes too low or too high. One row per "
        "crash.",
        ("sct",),
        {
            "input": "The circumstance changed from the reference crash, or reference for that "
            "crash itself.",
            "level": "The value it is changed to, or reference.",
            "crashes": "Fitted crashes nearest the row's crash.",
            "fatal": "Of them, fatal.",
            "fatal_share": "fatal ÷ crashes.",
            **_bounds("fatal_share", "fatal_share", WILSON),
            "model_mean": "The published model's mean predicted fatal share for those crashes.",
        },
    ),
    "sev_interval_coverage": Table(
        "How often the 95% intervals of the interurban reference crash and of each worked example "
        "of the model page hold the severity model's own values: outcomes are drawn from the "
        "published model for the fitted crashes, and the model is refitted to each set with the "
        "same penalty. The penalty pulls the refitted terms towards no difference, so an interval "
        "can hold the value less often than 95%. One row per crash.",
        ("sct",),
        {
            "input": "The circumstance changed from the reference crash, or reference for that "
            "crash itself.",
            "level": "The value it is changed to, or reference.",
            "simulated_sets": "Sets of outcomes drawn and refitted.",
            "probability_coverage": "Share of the sets in which the interval of the crash's fatal "
            "share holds the published model's.",
            "ratio_coverage": "The same for its ratio to the reference crash; empty for the "
            "reference.",
            "ratio": "The published model's ratio, from which the outcomes are drawn; empty for "
            "the reference.",
            "mean_refitted_ratio": "Geometric mean of the refitted models' ratios; empty for the "
            "reference.",
        },
    ),
    "sev_sensitivity": Table(
        "The contrasts from the interurban reference crash, and a heavy vehicle's averaged over "
        "the crashes fitted, when one choice of the severity model is made otherwise, each "
        "refitted on every year. Point estimates. One row per variant, base, input and level; the "
        "variant without road surface and lighting has no row for either.",
        ("sct",),
        {
            "variant": "The choice made otherwise (published: the model as published). The terms "
            "for a front-side collision stand for the reference crash's kind of collision.",
            "specification": "common or by_zone.",
            "c": "Inverse strength of the L2 penalty (larger is weaker).",
            "crashes": "Crashes fitted.",
            "fatal": "Of them, fatal.",
            "base": f"The reference crash, interurban, {_AVERAGE_BASE}.",
            **_CONTRAST_COLUMNS,
        },
    ),
    "sev_additivity": Table(
        "Whether a heavy vehicle's term adds to the other road users' terms as the severity "
        "model assumes: fatal shares with and without a heavy vehicle, by zone, among crashes "
        "with a pedestrian, cyclist, moped or motorcycle involved, and among the others the "
        "crashes of one vehicle apart from those of two or more. One row per zone and group.",
        ("sct",),
        {
            "zone": "urban or interurban.",
            "vulnerable_user": "True for crashes with a pedestrian, cyclist, moped or motorcycle "
            "involved.",
            "units": "The number of vehicles involved: any on the rows with such a road user, one "
            "or two or more on the others.",
            "crashes_with_heavy_vehicle": "Crashes with a heavy vehicle.",
            "fatal_with_heavy_vehicle": "Of them, fatal.",
            "share_with_heavy_vehicle": "Fatal share with a heavy vehicle.",
            **_bounds("share_with_heavy_vehicle", "share_with_heavy_vehicle", WILSON),
            "crashes_without_heavy_vehicle": "Crashes without one.",
            "fatal_without_heavy_vehicle": "Of them, fatal.",
            "share_without_heavy_vehicle": "Fatal share without.",
            **_bounds("share_without_heavy_vehicle", "share_without_heavy_vehicle", WILSON),
            "ratio": "share_with_heavy_vehicle ÷ share_without_heavy_vehicle.",
            **_bounds(
                "ratio",
                "ratio",
                Interval("95% interval", "from the delta method on the ratio's logarithm"),
            ),
            "likelihood_ratio": "Likelihood-ratio statistic of a term for a heavy vehicle "
            "together with such a road user in the zone (unpenalised fits), the same on every "
            "row of a zone.",
            "p_value": "Its chi-square p-value on 1 degree of freedom.",
        },
    ),
    "sev_stability": Table(
        "Key contrasts of the severity model fitted separately on two periods and on two areas, "
        "and a heavy vehicle's averaged over the crashes fitted. The two areas have no rows for "
        "the province: such a row compares two provinces, and each area lacks the crashes of one "
        f"of them. {_NO_URBAN_USERS} One row per subset, base, input and level.",
        ("sct",),
        {
            "subset": "The period or area fitted.",
            "base": f"The reference crash, interurban or urban, {_AVERAGE_BASE}.",
            **_CONTRAST_COLUMNS,
            **_empty_on(
                _ON_AVERAGE,
                _bounds("probability", "probability", _SEV_SUBSET)
                | _bounds("base_probability", "base_probability", _SEV_SUBSET),
            ),
            "base_probability": f"{_CONTRAST_COLUMNS['base_probability']} The reference crash is "
            "in the province of Barcelona, so in the area without that province the share is not "
            "a recorded province's: it lies between those of the three provinces fitted.",
            **_bounds("ratio", "ratio", _SEV_SUBSET),
            "crashes_with_level": _SEV_SUPPORT,
            "crashes": "Crashes fitted.",
        },
    ),
    "sev_coefficients": Table(
        "The published severity model's coefficients on the log-odds scale, with bootstrap "
        f"standard errors ({severity_model.N_BOOTSTRAP} resamples of the training crashes). One "
        "row per design column.",
        ("sct",),
        {
            "column": "The design column (zone intercepts, province, road, and each input's "
            f"level, common or by zone; {_SIDESWIPE}).",
            "group": "intercept, province, road, main (common to all zones) or zone effect.",
            "coefficient": "The penalised coefficient.",
            "bootstrap_se": "Its bootstrap standard error.",
        },
    ),
    "sev_rolling_scores": Table(
        f"How the severity model and simple tables predicted each year {_ROLLING} from the years "
        "before it (nested: every choice made on the earlier years). Fatal is the Catalan file's "
        "label. One row per subset and estimator.",
        ("sct",),
        {
            "subset": "The crashes scored: all test years, a year, a zone, Barcelona city's urban "
            "streets, the other urban streets of Catalonia or of the province of Barcelona, a "
            "province, or a province and zone.",
            "estimator": "model; boosted_trees; road_x_crash_table and "
            "road_x_crash_x_heavy_table, tables of fatal shares by road and crash type (and heavy "
            "vehicle); or model_without_province_option, the model chosen without the option of "
            "province intercepts.",
            **_SCORE_COLUMNS,
        },
    ),
    "sev_left_out_scores": Table(
        "The rolling scores of the model on the fitted crashes together with the crashes left "
        "out for their road-owner field, the left-out crashes placed on a network by each of two "
        "rules. One row per rule, subset and estimator.",
        ("sct",),
        {
            "network": "How the left-out crashes are placed on a network: read from the road's "
            "name (the owner network named most often on the file's other crashes on a "
            "conventional road of the same name, the regional network where none names one), or "
            "all on the regional network.",
            "subset": "The crashes scored.",
            "estimator": "model.",
            **_SCORE_COLUMNS,
        },
    ),
    "sev_comparison": Table(
        "Paired bootstrap intervals of each estimator's scores over the test years and of its "
        "difference from the model's, on the same resampled crashes "
        f"({metrics.N_BOOT:,} resamples), and of the model's and the two tables' in each zone. "
        "The point scores are in sev_rolling_scores. One row per subset, estimator and metric.",
        ("sct",),
        {
            "subset": "The crashes scored: all test years, or a zone in those years.",
            "estimator": "The estimator.",
            "metric": "roc_auc, brier or log_loss, or its difference from the model "
            "(<metric>_minus_model).",
            "low": "Lower end of the 95% percentile bootstrap interval.",
            "high": "Upper end of that interval.",
        },
    ),
    "sev_calibration": Table(
        "Predicted against observed fatal shares in ten equal groups of crashes ranked by "
        "prediction, over the test years. One row per estimator and group.",
        ("sct",),
        {
            "estimator": "The estimator.",
            "group": "Tenth of predicted probability, 1 (lowest) to 10.",
            "n": "Crashes in the group.",
            "positives": "Of them, fatal.",
            "mean_predicted": "Mean predicted probability in the group.",
            "predicted_min": "Smallest prediction in the group (the group's lower edge), not an "
            "interval.",
            "predicted_max": "Largest prediction in the group (its upper edge).",
            "observed": "positives ÷ n.",
            "observed_low": WILSON.low("observed"),
            "observed_high": WILSON.high("observed"),
        },
    ),
    "sev_tests": Table(
        "The severity model on crashes it was not fitted on: the last year from the years "
        "before, each demarcation from the other three, and Barcelona city from the rest of "
        f"Catalonia, beside the same choices cross-validated inside the test crashes "
        f"({severity_tests.N_FOLDS} folds). One row per test.",
        ("sct",),
        {
            "experiment": "The test.",
            "evidence_level": "The kind of test: 2 temporal, scored on a later year than those "
            "fitted, or 3 geographic, scored on places left out of the fit. The numbers only put "
            "the kinds in order.",
            "train_domain": "The crashes fitted.",
            "test_domain": "The crashes scored.",
            "test_n": "Crashes scored.",
            "test_positives": "Of them, fatal.",
            "test_prevalence": "Their fatal share.",
            "mean_predicted": "Mean prediction.",
            "observed_low": WILSON.low("the observed fatal share"),
            "observed_high": "Upper end of that interval.",
            "roc_auc": "Area under the ROC curve.",
            **_bounds(
                "roc_auc",
                "roc_auc",
                Interval(
                    "95% percentile interval",
                    f"from {severity_tests.N_BOOT} bootstrap resamples of the test crashes",
                ),
            ),
            "pr_auc": "Area under the precision-recall curve (average precision).",
            **_bounds(
                "pr_auc",
                "pr_auc",
                Interval(
                    "95% percentile interval",
                    f"from {severity_tests.N_BOOT} bootstrap resamples of the test crashes",
                ),
            ),
            "calibration_in_the_large": "Intercept of a logistic regression of the outcome on the "
            "logit of the prediction with the slope fixed at 1 (0 when right on average).",
            "calibration_slope": "Calibration slope (1 when the spread is right).",
            **_bounds("calibration_slope", "calibration_slope", "95% Wald interval"),
            "table_roc_auc": "Area under the ROC curve of the table of fatal shares by road and "
            "crash type fitted on the same crashes.",
            "in_domain_cv_roc_auc": "Area under the ROC curve of the same choices "
            "cross-validated inside the test crashes.",
            "transfer_gap": "roc_auc − in_domain_cv_roc_auc.",
        },
    ),
    "sev_geography": Table(
        "The severity model and the road-by-crash-type table on places they were not fitted on: "
        "each demarcation from the other three, and Barcelona city's urban streets from the "
        "rest of Catalonia's. Every test here is fitted without province intercepts, which a "
        "demarcation left out could not have; the test of Barcelona city in sev_tests keeps them. "
        "One row per test and estimator.",
        ("sct",),
        {
            "test": "The test.",
            "estimator": "model or road_x_crash_table.",
            **_SCORE_COLUMNS,
            "specification": "The specification chosen on the training crashes.",
            "c": "The penalty chosen (inverse strength).",
            "through_town": "model or average: how roads through towns are predicted.",
        },
    ),
    "sev_population": Table(
        "The crashes the severity model describes against all the Catalan file's crashes: "
        "conventional roads whose owner is recorded as 'other' or left blank are left out, and "
        "they change the fatal share. One row per population, zone, province and period.",
        ("sct",),
        {
            "population": "The crashes counted.",
            "zone": "all zones or interurban roads.",
            "province": "A demarcation, or all.",
            "period": "The years, or all.",
            "crashes": "Crashes.",
            "fatal": "Of them, fatal.",
            "fatal_share": "fatal ÷ crashes.",
            **_bounds("fatal_share", "fatal_share", WILSON),
        },
    ),
    "sev_choices": Table(
        "What was chosen for each fit of the severity model, on which years and why: the "
        "penalty, the specification, how roads through towns are predicted and whether "
        "provinces have intercepts, each chosen by validation log loss on the last two of the "
        "years given. One row per fit.",
        ("sct",),
        {
            "fit": "The test year predicted, or published model.",
            "train_years": "Years fitted for the choice.",
            "validation_years": "Years the choice is scored on.",
            "specification": "common (effects common to all zones) or by_zone.",
            "c": "Inverse strength of the L2 penalty chosen (larger is weaker).",
            "c_bracketed": "True when the chosen c lies inside the grid tried, not at an end.",
            "c_at_weak_limit": "True when the best c is the weakest penalty allowed and the loss "
            "had stopped changing there.",
            "c_lowest_tried": "Smallest c tried.",
            "c_highest_tried": "Largest c tried.",
            "validation_log_loss_common": "Best validation log loss of the common specification.",
            "validation_log_loss_by_zone": "Best validation log loss of the by_zone specification.",
            "c_best_common": "The common specification's best c.",
            "c_best_by_zone": "The by_zone specification's best c.",
            "c_bracketed_common": "True when c_best_common lies inside the grid tried.",
            "c_bracketed_by_zone": "True when c_best_by_zone lies inside the grid tried.",
            "through_town": "model or average: how roads through towns are predicted.",
            "provinces": "True when provinces have intercepts of their own.",
            "validation_log_loss_with_provinces": "Validation log loss with province intercepts.",
            "validation_log_loss_without_provinces": "Without them.",
            "through_town_validation_crashes": "Validation crashes on roads through towns.",
            "through_town_validation_fatal": "Of them, fatal.",
            "through_town_log_loss_model": "Their log loss under the model.",
            "through_town_log_loss_average": "Under the average fatal share.",
            "validation_crashes": "Validation crashes.",
            **{
                f"{name}_margin_{end}": f"{edge} end of the 95% paired-bootstrap interval of the "
                f"rejected option's mean validation log loss minus the chosen one's ({what}); "
                "above 0 throughout, the chosen option predicted better beyond chance."
                for name, what in (
                    ("specification", "specification"),
                    ("through_town", "roads through towns"),
                    ("provinces", "province intercepts"),
                )
                for end, edge in (("low", "Lower"), ("high", "Upper"))
            },
            "test_year": "The year predicted (empty for the published model).",
        },
    ),
    "sev_road_levels": Table(
        "The severity model's fitted crashes by road level and year: the file codes motorways "
        "and dual carriageways as such in only a few years (cat_road_type_by_year). One row per "
        "road level and year.",
        ("sct",),
        {
            "road": "The road level.",
            "year": "Calendar year.",
            "crashes": "Fitted crashes.",
            "fatal": "Of them, fatal.",
        },
    ),
    "sev_road_coding": Table(
        "The published model's contrasts from the interurban reference crash, refitted with one "
        "coding of road type for every year (motorways and dual carriageways read as "
        "conventional roads, as the file codes them in most years, and left out where no owner "
        "network is named, as conventional roads are). Point estimates. One row per input and "
        "level.",
        ("sct",),
        {
            **_CONTRAST_COLUMNS,
            "crashes": "Crashes fitted, fewer than the published model's by those left out.",
            "fatal": "Of them, fatal.",
        },
    ),
    "sev_condition_coding": Table(
        "How the Catalan file codes the road surface and the lighting, two inputs of the severity "
        "model, over all its crashes: of three groups of crashes, those coded in a way that the "
        "rest of the record contradicts or that changes from one year to another. One row per "
        "check and year.",
        ("sct",),
        {
            "check": "The group of crashes and the code counted: in rain on interurban roads, on a "
            "dry surface; from 01:00 to 04:59, when it is dark all year, in daylight; and at night "
            "on Barcelona city's lit streets, with poor lighting.",
            "year": "Calendar year.",
            "crashes": "Crashes of the group.",
            "crashes_coded_so": "Of them, those with that code.",
            "fatal": "Fatal crashes of the group.",
            "fatal_coded_so": "Of them, those with that code.",
            "fitted": "Crashes of the group that the severity model is fitted on.",
            "fitted_coded_so": "Of them, those with that code.",
            "fitted_fatal": "Fatal crashes among those the model is fitted on.",
            "fitted_fatal_coded_so": "Of them, those with that code.",
        },
    ),
    "sev_unspecified": Table(
        "The crashes the severity model is fitted on whose record gives a field as not specified, "
        "or a posted limit that cannot be right, and the level of the input each is read as: too "
        "few for a term of their own. One row per input, and one for the crashes with any of them.",
        ("sct",),
        {
            "input": f"The model's input, or {severity_model.ANY_UNSPECIFIED}.",
            "recorded_as": "The file's value (Sense especificar: not specified), or posted, "
            f"implausible value; empty on the row {severity_model.ANY_UNSPECIFIED}.",
            "read_as": "The level of the input it is read as (not_recorded: no limit posted, the "
            "generic one for the type of road); empty on the row "
            f"{severity_model.ANY_UNSPECIFIED}.",
            "crashes": "Fitted crashes with the value.",
            "fatal": "Of them, fatal.",
        },
    ),
    # ------------------------------------------------------------------ sources and data
    "source_comparison": Table(
        "How each source came to exist, question by question: who records it, what a row is, "
        "what gets a row, how severity is defined and so on. One row per source and question.",
        ("dgt", "ine", "sct", "bcn"),
        {
            "source": "The source.",
            "question": "The question.",
            "answer": "The answer.",
            "basis": "measured (computed from the file), reconciled (against another source), "
            "file (read off its columns or codes) or documentation (the publisher's).",
        },
    ),
    "gen_coding_by_region": Table(
        "The road-type and junction-type codes whose use in DGT's crash records changes from one "
        f"year to another, in the four Catalan provinces and in the rest of Spain, {_DGT_YEARS}. "
        f"{_AS_PUBLISHED} One row per year and region.",
        ("dgt",),
        {
            "year": "Calendar year.",
            "region": "Catalonia (its four provinces) or Spain outside Catalonia.",
            "crashes": "Injury crashes.",
            "road_type_5_dual_carriageway": "Of them, on road type 5, a conventional road with a "
            "dual carriageway.",
            "road_type_6_single_carriageway": "Of the crashes, on road type 6, a conventional road "
            "with a single carriageway.",
            "road_type_14_other": "Of the crashes, on road type 14, 'other'.",
            "junction_type_blank": "Of the crashes, those with a blank junction type.",
            "junction_type_not_specified": "Of the crashes, those whose junction type is coded "
            "999, 'not specified'.",
        },
    ),
    "q2_other_road_by_period": Table(
        f"The injury crashes of the road group 'other' ({_OTHER_ROADS}) in the years whose records "
        f"code the four Catalan provinces' urban streets as road type {features.OTHER_ROAD_CODE}, "
        f"'other', and in the years before and after, {_DGT_YEARS}. {_AS_PUBLISHED} One row per "
        "run of consecutive years with or without that coding.",
        ("dgt",),
        {
            "period": "The years of the run.",
            "recoded": "True for the years whose records code those streets as 'other'.",
            "first_year": "First year of the run.",
            "last_year": "Last year of the run.",
            "crashes": "Injury crashes in the group.",
            "fatal_crashes": "Of them, those with a death within 30 days.",
            "street_crashes": "Of the crashes, those DGT's zone field puts on a street (ZONA 3).",
            "share_of_row": "crashes ÷ the crashes of every run (0 to 1, four decimals).",
            "street_share": "street_crashes ÷ crashes (0 to 1, four decimals).",
            "fatal_share": "fatal_crashes ÷ crashes (0 to 1, four decimals).",
        },
    ),
    "dgt_audit_recodings": Table(
        "The yearly counts behind the coding changes in DGT's crash records that the methodology "
        f"page lists, {_DGT_YEARS}: the island field, the owner codes of Catalan roads, the "
        "crashes on urban crossings, on roads the records do not name and on Barcelona's rondes "
        "(its ring roads, the B-10 and B-20), the records with placeholders, and the Basque "
        "provinces' crashes. Zones and owners are DGT's codes. The crash counts leave out the "
        "Catalan records with placeholders for the crash's circumstances "
        "(dgt_coding.placeholder_records), except crashes, which counts every record; deaths are "
        "within 30 days and count every record's, except in the two catalan_deaths_outside "
        "columns. One row per year.",
        ("dgt",),
        {
            "year": "Calendar year.",
            "crashes": "Every injury-crash record of the year, as DGT's published totals count "
            "them.",
            "mainland_crashes": "Crashes outside the island provinces (Illes Balears, Las Palmas "
            "and Santa Cruz de Tenerife).",
            "island_zero_mainland": "Of them, those whose island field holds 0, a code DGT's "
            "dictionary does not list.",
            "catalan_state_road_crashes": "Interurban crashes in the four Catalan provinces on "
            "roads named A-, AP- or N-, most of them the State's.",
            "catalan_state_road_coded_state": "Of them, those coded as on a road of the State.",
            "catalan_state_road_severe": "Of catalan_state_road_crashes, those with a death or a "
            "hospital admission, counted at 30 days.",
            "catalan_state_road_severe_coded_state": "Of catalan_state_road_severe, those coded as "
            "on a road of the State.",
            "catalan_c_road_deaths": "Interurban deaths in the Catalan provinces on the "
            "Generalitat's C- roads.",
            "catalan_c_road_deaths_regional": "Of them, on roads coded as an autonomous "
            "community's.",
            "catalan_c_road_deaths_local_other": "Of catalan_c_road_deaths, on roads coded as a "
            "municipality's or another body's.",
            "catalan_numbered_crashes": "Interurban crashes in the Catalan provinces on a numbered "
            "road of the State, the Generalitat or a provincial council, read from the road's "
            "name, the rondes inside Barcelona city left out.",
            "catalan_numbered_fatal": "Of them, those with a death within 30 days.",
            "catalan_numbered_read_in": "Of catalan_numbered_crashes, those whose owner code is "
            "not the State, a region or a provincial council, and which the study puts on their "
            "measured networks by the road's name (dgt_coding.on_measured_network).",
            "catalan_numbered_fatal_read_in": "Of catalan_numbered_read_in, those with a death "
            "within 30 days.",
            "catalan_numbered_deaths_read_in": "The deaths on the roads the study so puts on the "
            "measured networks.",
            "catalan_unnamed_fatal": "Interurban crashes in the Catalan provinces with a death "
            "within 30 days on a road the records do not name ('No inventariada').",
            "catalan_unnamed_fatal_on_networks": "Of them, those coded as on a road of the State, "
            "a region or a provincial council.",
            "catalan_unnamed_other": "The interurban crashes without such a death on roads those "
            "records do not name.",
            "catalan_unnamed_other_on_networks": "Of them, those coded as on a road of the State, "
            "a region or a provincial council.",
            "barcelona_rondes_crashes": "Crashes inside Barcelona city on a ronda the records "
            "name.",
            "barcelona_rondes_urban_crossing": "Of them, those coded as on an urban crossing "
            f"(ZONA {dgt_coding.URBAN_CROSSING_ZONE}).",
            "barcelona_urban_crossing": "All the city's crashes coded as on an urban crossing, "
            "the rondes' included.",
            "rondes_outside_crashes": "Crashes outside Barcelona city on a ronda the records name.",
            "rondes_outside_urban": "Of them, those coded as on an urban crossing or an urban "
            f"motorway or dual carriageway (ZONA {dgt_coding.URBAN_CROSSING_ZONE} or "
            f"{dgt_coding.URBAN_MOTORWAY_ZONE}).",
            "rondes_read_interurban": "Crashes on a named ronda, inside the city or outside it, "
            "that the study reads as interurban although the records put them in one of those two "
            "urban zones: those of the years that code the rondes as urban roads "
            "(dgt_coding.read_as_interurban).",
            "catalan_named_crashes": "Crashes of every zone in the Catalan provinces, outside "
            "Barcelona city, on a numbered road, the rondes left out.",
            "catalan_named_urban_crossing": "Of them, those coded as on an urban crossing.",
            "catalan_named_crossing_deaths": "The deaths in those crossings' records.",
            "rest_named_crashes": "Crashes outside Catalonia on a road whose name is letters, a "
            "hyphen and a number.",
            "rest_named_urban_crossing": "Of them, those coded as on an urban crossing.",
            "catalan_crossing_crashes": "All the crashes coded as on an urban crossing in the "
            "Catalan provinces outside Barcelona city, the rondes left out.",
            "catalan_crossing_unnamed": "Of them, those on a road the records do not name.",
            "catalan_crossings": "Every crash coded as on an urban crossing in the Catalan "
            "provinces, Barcelona city's and the rondes' included.",
            "catalan_crossing_other": "Of catalan_crossings, those whose road type is in the group "
            f"'other' ({_OTHER_ROADS}).",
            "catalan_crossing_street": "Of catalan_crossings, those whose road type is an urban "
            "street.",
            "catalan_crossing_street_rondes": "Of catalan_crossing_street, those on a named ronda "
            "inside Barcelona city.",
            "catalan_interurban_crashes": "Interurban crashes in the Catalan provinces outside "
            "Barcelona city, the rondes left out.",
            "catalan_interurban_unnamed": "Of them, those on a road the records do not name.",
            "rest_interurban_crashes": "Interurban crashes outside Catalonia.",
            "rest_interurban_unnamed": "Of them, those on a road the records do not name.",
            "catalan_deaths_outside": "The Catalan provinces' interurban deaths on roads the "
            "measured networks leave out, as longrun_km_coverage reads them, without the records "
            "with placeholders.",
            "catalan_deaths_outside_unnamed": "Of them, those on a road the records do not name.",
            "placeholder_records": "The Catalan records with placeholders for the crash's "
            "circumstances: lighting, weather and road surface all 'not specified', and a death "
            "within 30 days but none within 24 hours.",
            "placeholder_deaths": "Their deaths.",
            "placeholder_deaths_interurban": "Of placeholder_deaths, those the study reads as "
            "interurban, which longrun_km_coverage counts apart.",
            "placeholder_deaths_interurban_unnamed": "Of placeholder_deaths_interurban, those on a "
            "road the records do not name.",
            "basque_interurban_crashes": "Interurban crashes in the three Basque provinces.",
            "basque_urban_crashes": "The Basque provinces' other crashes, in DGT's urban zone.",
            "basque_deaths": "Deaths in the Basque provinces, in both zones.",
            **{
                f"basque_urban_{key}": f"Of basque_urban_crashes, those in {name}."
                for key, (_, name) in dgt_coding.BASQUE_CAPITALS.items()
            },
            "urban_crashes": "Spain's crashes in DGT's urban zone.",
            "island_crashes": "Crashes in the island provinces.",
            "island_zero_islands": "Of them, those whose island field holds 0.",
            "island_empty_islands": "Of island_crashes, those whose island field is empty.",
            "barcelona_interurban_zone": "Barcelona city's crashes that DGT puts on an interurban "
            f"road (ZONA {dgt_coding.INTERURBAN_ZONE}).",
            "barcelona_read_interurban": "Barcelona city's crashes that the study reads as "
            "interurban: those, and the rondes' in the years that code them as urban roads.",
            "barcelona_rondes_last_month": "The last month of the year (1 to 12) with a crash in "
            "barcelona_rondes_crashes.",
        },
    ),
    "dgt_audit_regional": Table(
        "The share of each circumstance field of DGT's crash records left unrecorded ('not "
        "specified', 'unknown' or blank), among the crashes it applies to, and how far the "
        f"provinces differ, {_DGT_YEARS}. {_AS_PUBLISHED} One row per field.",
        ("dgt",),
        {
            "field": "The field.",
            "applies_share": "Share of crashes the field applies to.",
            "unrecorded_share": "Share of those left unrecorded.",
            "unrecorded_share_catalonia": "The same in the four Catalan provinces.",
            "unrecorded_share_rest_of_spain": "The same in the rest of Spain.",
            "province_min": "Lowest provincial share, among the provinces with at least "
            f"{dgt_coding.MIN_PROVINCE_CRASHES:,} crashes.",
            "province_max": "Highest provincial share.",
            "province_spread": "province_max − province_min.",
            "province_max_without_inverted_junction_years": "For the junction fields, province_max "
            "without the province-years whose junction flag reads inverted; empty for the other "
            "fields.",
            "province_spread_without_inverted_junction_years": "For the junction fields, the "
            "spread without them; empty for the other fields.",
            "highest_provinces": "The three provinces with the highest shares, and any that tie "
            "with the third; only those with a share above 0, so empty where no province leaves the "
            "field unrecorded.",
            "catalan_provinces_in_top_five": "Catalan provinces among the five highest, counted only "
            "where their share is above the sixth highest.",
            "provinces_compared": "Provinces compared.",
            "comparable_across_provinces": "True when province_spread is at most "
            f"{dgt_coding.MAX_REGIONAL_SPREAD:.2f} ({dgt_coding.MAX_REGIONAL_SPREAD * 100:.0f} "
            "percentage points).",
        },
    ),
    "dgt_audit_road_breaks": Table(
        "The years in which a region's records move crashes from one road group to another "
        f"within a zone, found by a rule in DGT's crash records, {_DGT_YEARS}: in one autonomous "
        "community and zone, a road group's crashes change from one year to the next by at least "
        f"{dgt_coding.MIN_BREAK_CRASHES} and by at least "
        f"{round(100 * dgt_coding.MIN_BREAK_SHARE)}% of its crashes the year before "
        f"({dgt_coding.MIN_EMPTIED_CRASHES} are enough where it has none in one of the two years), "
        "and so do its crashes against those it would have at the share of the zone's crashes it had the year "
        "before, the same way, so that a change of the zone's total alone flags no group. Crashes "
        f"with no road type are left out. {_AS_PUBLISHED} One row per flagged group and year.",
        ("dgt",),
        {
            "community": "Autonomous community of the crash's province.",
            "zone": "interurban or urban (DGT's zone field).",
            "year": "The year of the move (the later of the two years compared).",
            "road_group": "The road group that changed: motorway, dual_carriageway, "
            "conventional, urban_street or other, from DGT's road-type code as the crash "
            "explorer groups it.",
            "before": "The group's injury crashes in the community and zone the year before.",
            "after": "Its injury crashes that year.",
            "partner": "The group of the same zone that takes or gives at least half of the "
            "crashes moved by the roads named; where there is none, the one whose crashes moved "
            "most the other way or, where none did, whose share of the zone's crashes did.",
            "partner_before": "The partner's injury crashes the year before.",
            "partner_after": "Its injury crashes that year.",
            "zone_before": "All the zone's injury crashes in the community the year before.",
            "zone_after": "All of them that year.",
            "roads": "The numbered roads recoded with the group, each with its crashes in the group "
            f"the year before and that year: those with at least {dgt_coding.MIN_ROAD_CRASHES} "
            "crashes more, or fewer, in it, and a share of the road's own crashes that moves by at "
            f"least {100 * dgt_coding.MIN_BREAK_SHARE:.0f} points the same way; empty where the "
            "rule finds none.",
        },
    ),
    "dgt_audit_town_coverage": Table(
        "The crashes in towns that DGT's records hold of each larger municipality, by year and "
        f"month, {_DGT_YEARS}, with the years and months in which they hold far fewer than usual: a "
        "change in the crashes the records cover, not in a town's safety. The municipalities are "
        f"those with at least {dgt_places.COVERED_CRASHES} crashes in towns in some year or "
        f"{dgt_places.MONTHLY_CRASHES} over all the years. {_NO_PLACEHOLDERS} One row per "
        "municipality and year.",
        ("dgt",),
        {
            "municipality": "INE municipality code.",
            "name": "The municipality.",
            "community": "Its autonomous community.",
            "year": "Calendar year.",
            "crashes": "The municipality's injury crashes in DGT's urban zone.",
            "severe_crashes": f"Of them, those {_SEVERE_24H}.",
            "admitted": "The people in the municipality's crashes admitted to hospital, counted at "
            "30 days.",
            "community_crashes": "All the community's injury crashes in DGT's urban zone, in every "
            "municipality.",
            "low_year": "True where crashes is under a third of the municipality's largest year, in "
            f"a municipality with at least {dgt_places.COVERED_CRASHES} in that year.",
            "thin_months": "The year's months with under a quarter of the median of the twelve "
            f"months around them, where that median is at least {dgt_places.THIN_MEDIAN} and the "
            f"municipality has at least {dgt_places.MONTHLY_CRASHES} crashes over all the years. "
            f"The months of the {dgt_places.LOCKDOWN[0][0]} lockdown, "
            f"{calendar.month_name[dgt_places.LOCKDOWN[0][1]]} to "
            f"{calendar.month_name[dgt_places.LOCKDOWN[-1][1]]}, are not read.",
            **{
                f"month_{month}": f"Of crashes, those in {calendar.month_name[month]}."
                for month in range(1, 13)
            },
        },
    ),
    "dgt_audit_town_admissions": Table(
        "The people admitted to hospital after the crashes DGT's records hold of each larger city, "
        f"by year and month, {_DGT_YEARS}, with the years in which those admitted per crash fall "
        "by more than a third while the crashes hold. The cities are those with two consecutive "
        f"years of at least {dgt_places.ADMISSION_CRASHES} crashes and at least "
        f"{dgt_places.ADMISSION_PEOPLE} people admitted in the first. {_NO_PLACEHOLDERS} One row "
        "per city and year.",
        ("dgt",),
        {
            "municipality": "INE municipality code.",
            "name": "The city.",
            "community": "Its autonomous community.",
            "year": "Calendar year.",
            "crashes": "The city's injury crashes, in every zone.",
            "admitted": "The people admitted to hospital for more than 24 hours after them, counted "
            "at 30 days.",
            "admitted_per_100_crashes": "100 × admitted ÷ crashes.",
            "compared": "True where the year is compared with the one before: both have at least "
            f"{dgt_places.ADMISSION_CRASHES} crashes, and the one before at least "
            f"{dgt_places.ADMISSION_PEOPLE} people admitted.",
            "ratio": "The people admitted per crash that year over those of the year before; empty "
            "where the two are not compared.",
            "p_value": "How often chance would give so few people admitted, had their number per "
            "crash stayed the same (one-sided binomial test of the year's part of the two years' "
            "people against its part of their crashes); empty where the two are not compared.",
            "step": "True where ratio is below two thirds, crashes is at least "
            f"{dgt_places.CRASHES_HELD:.0%} of the year before, and p_value is below "
            f"{dgt_places.STEP_LEVEL:.0%} divided by the number of pairs of years compared.",
            **{
                f"month_{month}": f"Of admitted, those of {calendar.month_name[month]}'s crashes."
                for month in range(1, 13)
            },
        },
    ),
    "dgt_audit_code_jumps": Table(
        "The jumps in the codes of DGT's crash records, found by one rule read on every coded "
        f"field, province and municipality, {_DGT_YEARS}: the share of a place's crashes given one "
        f"code changes by at least {100 * dgt_places.JUMP_SHARE:.0f} percentage points from one "
        f"year to the next, and by at least {dgt_places.JUMP_CRASHES} crashes at the smaller of the "
        "two years' totals. A jump shows a change in how a field is filled in or in which crashes "
        f"the records cover, unless something real changed. {_AS_PUBLISHED} One row per place, "
        "field, code and year.",
        ("dgt",),
        {
            "level": "province or municipality. A province's rows count its municipalities' "
            "crashes too, so a city's jump can appear at both levels.",
            "place": "INE code of the province (two digits) or of the municipality (five).",
            "name": "The province or the municipality.",
            "community": "Its autonomous community.",
            "year": "The later of the two years compared.",
            "field": "DGT's field. The right-of-way flags count as one field, "
            f"{dgt_places.RIGHT_OF_WAY}, by the flag that moves most.",
            "code": f"DGT's code, or {dgt_places.EMPTY_CODE} for an empty cell.",
            "crashes_before": "The place's records the year before.",
            "crashes": "The place's records that year.",
            "with_code_before": "Of crashes_before, those with the code.",
            "with_code": "Of crashes, those with the code.",
            "share_before": "with_code_before ÷ crashes_before (0 to 1).",
            "share": "with_code ÷ crashes (0 to 1).",
            "moved": "The change between the two shares in crashes, at the smaller of the two "
            "years' totals.",
        },
    ),
    "dgt_audit_detectors": Table(
        "The counts behind the rules that find DGT's coding changes, read on every province and "
        f"year of the crash records, {_DGT_YEARS}: the urban streets coded as road type "
        f"{features.OTHER_ROAD_CODE} ('other'), the roads named A-, AP- or N- coded off the "
        "networks whose kilometres the Ministry counts, the crashes on numbered roads so coded "
        "(a region's one-year recoding of its roads' owner), the records with placeholders for "
        "the crash's circumstances, counted in every province, the restricted-visibility codes that "
        "say nothing of the visibility, the island code 0, and the vehicles of the crashes with a "
        "pedestrian struck. "
        "Interurban is DGT's zone and the 2025 crashes on Barcelona's rondes it puts in towns; "
        "the records with placeholders count only in their own columns, so that crashes and "
        "placeholder_records add up to DGT's records. The junction flag's rule is in "
        "dgt_audit_junction_coding. One row per province and year.",
        ("dgt",),
        {
            "province": "INE province code.",
            "province_name": "The province.",
            "community": "Autonomous community of the province.",
            "year": "Calendar year.",
            "crashes": "Injury crashes: DGT's records less placeholder_records.",
            "street_crashes": "Of them, in the street zone (ZONA 3).",
            "street_coded_other": f"Of those, coded road type {features.OTHER_ROAD_CODE}, 'other'.",
            "street_read_as_street": "Of those, the ones the association analysis reads as urban "
            f"streets: in a province-year whose street crashes carry code "
            f"{features.OTHER_ROAD_CODE} more than "
            f"{features.STREETS_CODED_OTHER_SHARE:.0%} of the time (features.streets_coded_other).",
            "street_owner_not_specified": "Of street_crashes, those whose road's owner is not "
            "specified.",
            "state_road_crashes": "Interurban crashes on roads named A-, AP- or N-.",
            "state_road_coded_state": "Of them, coded as the State's road.",
            "state_road_coded_off": "Of state_road_crashes, coded off the measured networks: a "
            "municipality's, another body's or no stated owner's road.",
            "state_road_on_networks": "Of state_road_crashes, those the road-owner rule puts on "
            "the measured networks, by the owner code or by the road's name "
            "(dgt_coding.on_measured_network).",
            "numbered_crashes": "Interurban crashes on a road whose name carries a number: letters, "
            "sometimes a hyphen and a second group of letters, an optional hyphen and a number in "
            "Arabic numerals (N-634, RM-D14, CV103), or letters, a hyphen and a Roman numeral "
            "(N-II) (dgt_coding.NUMBERED_NAME).",
            "numbered_coded_off": "Of them, coded off the measured networks.",
            "numbered_deaths_outside": "Deaths within 30 days of the numbered_crashes the "
            "road-owner rule leaves off the measured networks.",
            "placeholder_records": "Records with lighting, weather and road surface 'not "
            "specified' and a death after the first day but none within it, counted in every "
            "province (dgt_coding.placeholder_pattern). The study counts those of the Catalan "
            "provinces as deaths and not as crashes (dgt_coding.placeholder_records), and the "
            "build stops if one appears outside them.",
            "placeholder_single": "Of them, with one victim, one death and one vehicle.",
            "island_zero": "Of the crashes, those whose island field carries the code 0, which "
            "DGT's dictionary does not list.",
            "island_empty": "Of the crashes, those whose island field is empty.",
            "visibility_other": "Of the crashes, those whose restricted visibility is “other "
            f"restrictions” (code {codes.UNKNOWN_BY_OTHER_CODE[dgt_coding.VISIBILITY]}).",
            "visibility_unknown": "Of the crashes, those whose restricted visibility is unknown "
            f"(code {codes.EXPLICIT_UNKNOWN[dgt_coding.VISIBILITY]}).",
            "visibility_not_specified": "Of the crashes, those whose restricted visibility is not "
            "specified.",
            "visibility_other_unknown": "True for a province-year whose “other restrictions” are "
            f"counted as unknown: more than {codes.OTHER_CODE_SHARE:.0%} of its crashes carry that "
            "code (codes.coded_unknown_otherwise).",
            "pedestrian_crashes": "Of the crashes, those with a pedestrian struck.",
            "pedestrian_one_vehicle": "Of them, those recorded with one vehicle.",
            "name_rule": "True where a rule of dgt_coding.NAME_RULES reads the province's "
            "records, so that a crash on a numbered road is on the measured networks by its name "
            "(the four Catalan and the three Basque provinces).",
            "streets_coded_other": "True for a province-year whose street crashes the association "
            "analysis reads as urban streets (street_read_as_street above 0).",
            "state_roads_coded_other": "True for a province-year whose records code more than "
            f"{dgt_coding.STATE_ROADS_OFF_SHARE:.0%} of its state_road_crashes off the measured "
            "networks.",
            "pedestrians_among_vehicles": "True for a province-year in which fewer than "
            f"{features.PEDESTRIAN_ONE_VEHICLE_SHARE:.0%} of the crashes with a pedestrian struck "
            "have one vehicle: its records count the pedestrians among the vehicles, and the "
            "association analysis leaves the vehicle count of those crashes unread.",
        },
    ),
    "dgt_audit_junction_coding": Table(
        "How DGT's records use the junction flag, by province and year, beside the Catalan "
        f"file's coding of the same crashes. {_AS_PUBLISHED} One row per province and year.",
        ("dgt", "sct"),
        {
            "province": "INE province code.",
            "province_name": "The province.",
            "year": "Calendar year.",
            "catalan": "True for the four Catalan provinces.",
            "crashes": "Crashes.",
            "at_junction": "Crashes the flag places at a junction.",
            "at_junction_type_not_specified": "Of them, with the junction type not specified.",
            "away_from_junction": "Crashes the flag places away from a junction.",
            "away_with_junction_type": "Of them, carrying a junction type.",
            "severe_crashes": f"Crashes {_SEVERE_24H}.",
            "severe_at_junction": "Of them, at a junction.",
            "junction_flag_inverted": "True when most crashes away from a junction carry a "
            "junction type: the flag reads the wrong way round.",
            **_empty_on(
                _CAT_FILE_LACKS,
                {
                    "cat_file_severe_crashes": "The province's crashes in the Servei Català de "
                    "Trànsit's file, which holds those with a death or a serious injury.",
                    "cat_file_within_junction": "Of them, inside a junction.",
                    "cat_file_near_junction": "Of cat_file_severe_crashes, within 50 m of a "
                    "junction.",
                    "cat_file_between_junctions": "Of cat_file_severe_crashes, between junctions.",
                },
            ),
        },
    ),
    "dgt_audit_presence_coding": Table(
        "How often DGT's records give fog and strong wind as present, by province and year: the "
        "fields record a condition only when present, so a blank reads as absent. "
        f"{_AS_PUBLISHED} One row per province and year.",
        ("dgt", "sct"),
        {
            "province": "INE province code.",
            "province_name": "The province.",
            "year": "Calendar year.",
            "catalan": "True for the four Catalan provinces.",
            "crashes": "Crashes.",
            "CONDICION_NIEBLA_recorded": "Crashes with fog recorded.",
            "CONDICION_VIENTO_recorded": "Crashes with strong wind recorded.",
            "severe_crashes": f"Crashes {_SEVERE_24H}.",
            "severe_CONDICION_NIEBLA_recorded": "Of them, with fog recorded.",
            "CONDICION_NIEBLA_share": "CONDICION_NIEBLA_recorded ÷ crashes.",
            "CONDICION_NIEBLA_coding_break": "True when the share is above "
            f"{dgt_coding.MAX_PRESENCE_SHARE:.0%}, too high for a field that records fog only "
            "when there was some: the province-year codes it otherwise.",
            "CONDICION_VIENTO_share": "CONDICION_VIENTO_recorded ÷ crashes.",
            "CONDICION_VIENTO_coding_break": "True when that share is above "
            f"{dgt_coding.MAX_PRESENCE_SHARE:.0%}.",
            **_empty_on(
                _CAT_FILE_LACKS,
                {
                    "cat_file_severe_crashes": "The province's crashes in the Servei Català de "
                    "Trànsit's file, which holds those with a death or a serious injury.",
                    "cat_file_fog": "Of them, with fog recorded.",
                },
            ),
        },
    ),
    "dgt_audit_place_coding": Table(
        f"DGT's crash records by place and year, {_DGT_YEARS}: each crash-type code as DGT "
        "publishes it, the urban-motorway zone and some missing-value codes, in the places whose "
        "records code them their own way and in the rest of Spain. A crash belongs to the first "
        f"place in the list that holds it. {_AS_PUBLISHED} One row per place and year.",
        ("dgt",),
        {
            "place": "The place: " + ", ".join(name for name, _, _ in dgt_coding.PLACES) + ".",
            "year": "Calendar year.",
            "crashes": "Injury crashes.",
            **{
                f"code_{code}": f"Crashes with DGT's crash-type code {code}: {label.lower()}."
                for code, label in (
                    (int(key), value) for key, value in labels.ENGLISH["TIPO_ACCIDENTE"].items()
                )
                if code in dgt_coding.CRASH_TYPE_CODES
            },
            "zone_4": f"Crashes in zone {dgt_coding.URBAN_MOTORWAY_ZONE}, an urban motorway or "
            "dual carriageway.",
            **{
                name: f"Crashes coded {code} in {column}."
                for column, code, name in dgt_coding.PLACE_MISSING_CODES
            },
        },
    ),
    "dgt_audit_fall_coding": Table(
        f"The four Catalan provinces' crash-type codes {dgt_coding.OVERTURN_CODE} (overturn on "
        f"the carriageway) and {dgt_coding.FALL_CODE} (fall) in DGT's records, by province and "
        "year, beside the falls on the road in the Servei Català de Trànsit's file, which holds "
        f"the crashes {_SEVERE_24H}. {_AS_PUBLISHED} One row per province and year.",
        ("dgt", "sct"),
        {
            "province": "INE province code.",
            "province_name": "The province.",
            "year": "Calendar year.",
            "crashes": "The province's injury crashes in DGT's records.",
            "code_9": "Of the crashes, coded 9, an overturn on the carriageway.",
            "code_10": "Of the crashes, coded 10, a fall.",
            "severe_crashes": f"Of the crashes, those {_SEVERE_24H}.",
            "severe_code_9": "Of severe_crashes, coded 9.",
            "severe_code_10": "Of severe_crashes, coded 10.",
            "cat_file_severe_crashes": "The province's crashes in the Servei Català de Trànsit's "
            "file; empty in the years it does not cover.",
            "cat_file_falls": "Of them, falls on the road (subtype “Caiguda en la via”); empty "
            "in the years the file does not cover.",
            "falls_match": "True where severe_code_9 equals cat_file_falls; empty in the years "
            "the file does not cover.",
        },
    ),
    "dgt_audit_city_coding": Table(
        "Barcelona city's crashes in DGT's records by year: those coded 9 (overturn on the "
        "carriageway), 19 (another run-off to the right) and 20 (other crash type), each also "
        f"among the crashes {_SEVERE_24H}, beside the city's crashes and falls in the Servei "
        "Català de Trànsit's file, and its crashes in the dark on streets with artificial light, "
        f"by lighting code. {_AS_PUBLISHED} One row per year.",
        ("dgt", "sct"),
        {
            "year": "Calendar year.",
            "crashes": "The city's injury crashes.",
            "severe_crashes": f"Of them, {_SEVERE_24H}.",
            **{
                column: text
                for code, kind in (
                    (9, "an overturn on the carriageway"),
                    (19, "another run-off to the right"),
                    (20, "other crash type"),
                )
                for column, text in (
                    (f"code_{code}", f"Of the crashes, coded {code}, {kind}."),
                    (f"severe_code_{code}", f"Of those coded {code}, {_SEVERE_24H}."),
                )
            },
            "dark_lit": "Of the crashes, those in the dark coded as with the street lights on "
            f"(lighting code {dgt_coding.DARK_LIT}).",
            "dark_not_lit": "Of the crashes, those in the dark coded as with the street lights not "
            f"on (lighting code {dgt_coding.DARK_NOT_LIT}).",
            "dark_lit_months": "The months from January in which the first code outnumbers the "
            "second (0 to 12).",
            "spain_dark_not_lit": "All of Spain's crashes with the second code, the city's "
            "included.",
            "cat_file_severe_crashes": "The city's crashes in the Servei Català de Trànsit's "
            "file; empty in the years it does not cover.",
            "cat_file_falls": "Of them, falls on the road (subtype “Caiguda en la via”); empty "
            "in the years the file does not cover.",
            "falls_match": "True where severe_code_9 equals cat_file_falls; empty in the years "
            "the file does not cover.",
        },
    ),
    "dgt_audit_outcome_recording": Table(
        "Each field's unrecorded share among the crashes with a death within 30 days and the "
        "others, in the four Catalan provinces' records and the rest of Spain's, over all zones "
        f"and within the urban streets and the interurban roads, {_DGT_YEARS}, counting only the "
        f"crashes the field applies to. {_AS_PUBLISHED} One row per field, region and zone.",
        ("dgt",),
        {
            "field": "DGT's field (column).",
            "field_group": "The field, with the right-of-way flags counted as one (PRIORI_*).",
            "region": "Catalonia or rest of Spain.",
            "zone": "The crashes compared: " + ", ".join(dgt_coding.OUTCOME_ZONES) + ".",
            "fatal_crashes": "Crashes with a death within 30 days that the field applies to.",
            "other_crashes": "The other crashes it applies to.",
            "unrecorded_share_fatal": "Share of fatal_crashes that leave the field unrecorded "
            "(not specified, unknown or blank; 0 to 1); empty where the field applies to no "
            "crash.",
            "unrecorded_share_not_fatal": "Share of other_crashes that leave it unrecorded; empty "
            "where the field applies to no crash.",
            "ratio_fatal_to_not_fatal": "unrecorded_share_fatal ÷ unrecorded_share_not_fatal; "
            "empty where no other crash leaves the field unrecorded.",
            "outcome_dependent": f"True when at least {dgt_coding.OUTCOME_MIN_SHARE:.0%} of the "
            "other crashes leave the field unrecorded and the ratio is "
            f"{dgt_coding.OUTCOME_RATIO_LIMIT} or more, or 1/{dgt_coding.OUTCOME_RATIO_LIMIT} or "
            "less (the Catalan severity model's rule).",
        },
    ),
    "validation": Table(
        "The checks on the data. Most compare DGT's crash records, yearbook tables and driver "
        "census with totals DGT publishes, or the codes of the crash records with DGT's "
        "dictionary and its provinces (island_code: in every year, crashes whose island field "
        "names an island outside the Balearic and Canary provinces, or one of another province). "
        "The others ask whether the yearbook series adds up (series_road_users: its columns for "
        "each kind of driver and occupant against its total) and whether the kilometre releases "
        "repeat one another (km_table_6_release: the mean kilometres in table 6 of an earlier "
        "release against the latest release's; km_table_5_release: each release's own "
        "vehicle-kilometres for its year against table 5 of the latest release). One row per "
        "check, year and unit.",
        ("dgt",),
        {
            "check": "The check. series_road_users asks whether the yearbook series adds up, and "
            "km_table_6_release and km_table_5_release whether the kilometre releases repeat one "
            "another. Of the others, driver_deaths, table_6_1_drivers, census_age and "
            "census_2025 compare DGT's tables of drivers with one another, code_domain and "
            "island_code the crash records' codes with DGT's dictionary and provinces, and the "
            "rest the crash records with DGT's published totals.",
            "year": "The year checked (empty for a check of every year).",
            "unit": "What is compared: a count, a count in one part (crashes:01 is January's "
            "crashes, crashes:madrid Madrid's), the field whose codes are checked, the provinces "
            "whose island codes are checked (mainland or island provinces), one total of the "
            "yearbook series (drivers:deaths_30d:all), one vehicle category's mean kilometres in "
            "two releases (car:2024 against 2025) or one category's vehicle-kilometres, or their "
            "total, in a year's own release and in the latest release's table 5 (car:2024 release "
            "against 2025).",
            "expected": "The published value; for series_road_users the series' total, for "
            "km_table_6_release the earlier release's value, for km_table_5_release the year's "
            "own release's vehicle-kilometres in tens of millions.",
            "actual": "The value computed from the records; for series_road_users the sum of "
            "the series' columns, for km_table_6_release the latest release's value, for "
            "km_table_5_release table 5's value, which must equal the expected one rounded to "
            "table 5's decimal (a total, to within that rounding in every category).",
            "passed": "True when the check passed. census_age, table_6_1_drivers and "
            "table_2_3_vehicles pass within the tolerance the note gives; every other check of a "
            "published total or a code passes only when the two values are equal.",
            "note": "The tolerance or a remark: for series_road_users, the cyclists the "
            "series' bicycle column leaves out, which a year's shortfall must equal to pass; for "
            "island_code, the crashes with no island named, by the code 0 and by an empty cell.",
        },
    ),
    "missingness_by_year": Table(
        "The share of each field of DGT's crash records that is empty, not specified, not "
        "applicable, unknown or observed, by year. The island field's code 0 is not applicable "
        "outside the Balearic and Canary provinces and, like an empty cell there, not specified "
        "inside them; a road 'No inventariada' is not applicable but on an interurban road coded "
        "to the State, a region or a provincial council, where it is not specified; a kilometre "
        f"post of {codes.blank_posts()} is not specified on a road 'No inventariada'; and the "
        "restricted-visibility code for “other restrictions” "
        f"({codes.UNKNOWN_BY_OTHER_CODE[dgt_coding.VISIBILITY]}) is unknown in a province-year that "
        f"gives it to more than {codes.OTHER_CODE_SHARE:.0%} of its crashes (codes.status, "
        "validate.missingness_profile). Each share is rounded to four decimals on its own, so a "
        f"row's five shares need not add up to exactly 1. {_AS_PUBLISHED} One row per year and "
        "field.",
        ("dgt",),
        {
            "year": "Calendar year.",
            "column": "The field.",
            "rows": "DGT's records in the year.",
            "share_empty": "Share left blank (0 to 1, four decimals).",
            "share_not_specified": "Share coded not specified (0 to 1, four decimals).",
            "share_not_applicable": "Share coded not applicable (0 to 1, four decimals).",
            "share_unknown": "Share coded unknown (0 to 1, four decimals).",
            "share_observed": "The rest: a recorded value (0 to 1, four decimals).",
        },
    ),
    # ------------------------------------------------------------------ the crash explorer
    crash_cells.NAME: Table(
        "DGT's injury crashes counted by year, autonomous community, road type and crash type, "
        "with the deaths within 30 days by road user. Only cells with a recorded crash have a "
        "row; a record without a road or crash type counts under 'Not recorded'. The Catalan "
        "records of 2025 with placeholders for the crash's circumstances "
        "(dgt_coding.placeholder_records) count their deaths and no crash. One row per cell.",
        ("dgt",),
        {
            "year": "Calendar year.",
            "community": "Autonomous community of the province of the crash.",
            "road_type": "Road type group, from DGT's road-type code: Motorways (codes 1 and 2), "
            "Dual carriageways (autovías, code 3), Conventional roads (codes 4 to 6: roads for "
            "motor vehicles, and conventional roads with a dual or a single carriageway), Urban "
            "streets (9), Other roads (service and slip roads, "
            "tracks, enclosed areas, cycle paths and roads coded other), or Not recorded.",
            "crash_type": "Crash type, from DGT's crash-type code: the run-off-road codes "
            f"{min(crash_cells.RUN_OFF_CODES)} to {max(crash_cells.RUN_OFF_CODES)} as one, and in the "
            "four Catalan provinces, whose records never use the code for a fall "
            f"({dgt_coding.FALL_CODE}), the code for an overturn on the carriageway "
            f"({features.CATALAN_FALL_CODE}) as a fall (features.crash_type_codes). Barcelona city's "
            f"records of {min(MICRODATA_YEARS)} give most falls without a death or a hospital "
            f"admission within 24 hours code {dgt_coding.RUN_OFF_RIGHT_OTHER_CODE}, which counts as "
            "a run-off.",
            "injury_crashes": "Injury crashes (the placeholder records counted as none).",
            "fatal_crashes": "Of them, with a death within 30 days.",
            "deaths_30d": "Deaths within 30 days.",
            **{
                column: f"Deaths within 30 days: {label.lower()}."
                for column, (label, _) in crash_cells.ROAD_USERS.items()
            },
            "deaths_other": "Deaths within 30 days: others and not specified, among them the "
            "riders of personal mobility vehicles, whom DGT counts apart only from 2020.",
            crash_cells.PLACEHOLDER_DEATHS: "Of deaths_30d, those of the Catalan records with "
            "placeholders for the crash's circumstances (dgt_coding.placeholder_records), one a "
            "record, counted in the road user's column too; the records count as no crash and no "
            "fatal crash.",
        },
    ),
}

# The Barcelona working-day rates on the latest EMEF edition alone, a sensitivity of the pooled
# table: its columns, with the edition and the cells the survey's rule leaves empty.
TABLES["risk_barcelona_latest_survey"] = Table(
    "The separate comparison inside Barcelona city on working days (risk_barcelona_rates), with "
    "the kilometres of the latest EMEF edition alone, the crashes' year, instead of the editions "
    f"of {_EMEF_YEARS} pooled: about a third of the sample, so kilometres that rest on fewer than "
    f"{publication.MIN_SAMPLE_OBSERVATIONS} respondents are left empty, with their rate and every "
    "ratio it enters. Taxis and ride-hailing cars left out. One row per version of the kilometres "
    "and age group.",
    ("bcn", "emef"),
    {
        "survey_year": "The EMEF edition whose kilometres are used.",
        **TABLES["risk_barcelona_rates"].columns,
        "numerator": "Which drivers are counted: the central count, taxis and ride-hailing cars "
        "left out.",
        "suppressed": "True where the kilometres and the rate, or the ratio alone, are left empty "
        "under the survey's rule.",
    },
)


# The tables each figure is drawn from, its caption's numbers included. A page that shows a figure
# must link every one of them.
FIGURE_TABLES: dict[str, tuple[str, ...]] = {
    "l1_trend_projection": ("longrun_series",),
    "l4_km_against_fuel": ("longrun_km_check", "longrun_km_coverage", "longrun_series"),
    "m1_season_profile": ("season_profile", "season_month_effects"),
    "m2_month_effects": ("season_month_effects",),
    "m3_lockdown": ("season_lockdown",),
    "a3_sex_ratios": ("drivers_sex_ratios", "drivers_sex_rates"),
    "dr1_involved_per_km": (
        "risk_national_rates",
        "risk_national_ranges",
        "risk_older_split",
        "risk_severity_and_licences",
    ),
    "dr2_killed_per_involved": ("risk_severity_and_licences",),
    "v1_per_vehicle_vs_per_km": ("q6_rates_2022",),
    "f1_speed_severity": ("speed_severity_pooled", "factor_shares"),
    "f2_factor_shares": ("factor_shares",),
    "s1_forest_fatal": (
        "q3_model_coefficients",
        "q3_city_year_recording",
        "q3_regime_sensitivity",
    ),
    "p1_points_series": ("q8_points_series", "q8_points_pretrends"),
    "p2_july_placebos": ("q8_points_calendar_placebo",),
    "cat1_fatal_by_road": ("cat_fatal_share",),
    "cat2_fatal_by_speed_limit": ("cat_fatal_share",),
    "cat3_fatal_by_unit": ("cat_fatal_share",),
    "cat4_fatal_by_crash_type": ("cat_fatal_share",),
    "bcn1_severity_by_road_user": ("bcn_person_severity_share",),
    "bcn2_severity_by_age": ("bcn_person_severity_share",),
    "bcn4_crash_severity_by_type": ("bcn_crash_severity_share", "bcn_person_severity_share"),
    "sev1_predicted_observed": ("sev_calibration", "sev_rolling_scores"),
    "sev2_held_out": ("sev_tests",),
    "d1_missingness": ("missingness_by_year",),
}


# --------------------------------------------------------------------------- checks


def undescribed_columns(name: str, columns: Iterable[str]) -> list[str]:
    """The columns of table ``name`` the dictionary does not define."""
    defined = TABLES[name].columns
    return [column for column in columns if column not in defined]


def stale_columns(name: str, columns: Iterable[str]) -> list[str]:
    """The definitions of table ``name`` that name a column the table no longer has."""
    present = set(columns)
    return [column for column in TABLES[name].columns if column not in present]


def problems(columns_by_table: Mapping[str, Iterable[str]]) -> list[str]:
    """Every way the dictionary and the published tables disagree: a linked table with no
    entry, an entry for a table no page links, a column without a definition, a definition of a
    column that is gone, or a source that has no terms."""
    found = []
    linked = set(columns_by_table)
    for name in sorted(linked - set(TABLES)):
        found.append(f"{name}: linked but not described")
    for name in sorted(set(TABLES) - linked):
        found.append(f"{name}: described but linked by no page")
    for name in sorted(linked & set(TABLES)):
        columns = list(columns_by_table[name])
        for column in undescribed_columns(name, columns):
            found.append(f"{name}.{column}: no definition")
        for column in stale_columns(name, columns):
            found.append(f"{name}.{column}: defined but not in the table")
        for source in TABLES[name].sources:
            if source not in SOURCES:
                found.append(f"{name}: unknown source {source}")
    return found
