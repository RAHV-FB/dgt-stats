"""The build stops when a table no longer supports what the two tools say, or what the drivers page
reads from the ranges per kilometre that both it and the driver risk comparison print.

Each case changes a result table in memory, as a revised source could change it, and expects the
section that reads it to stop, naming the claim. ``PER_KM`` holds the drivers page's checks on the
ends of its ranges per kilometre, on the sampling error behind them, on the two surveys, on the
splits at 75 and on the setting at which the ranges weight the parts of DGT's kilometres;
``BY_AGE`` those of the page and of the driver risk comparison on men against women per kilometre
at every age; ``PER_LICENCE`` those on men against women per licence holder, year by year;
``DRIVER_RISK`` the comparison's others; ``EXPLORER`` those of the crash statistics explorer. The
checks on what the pages say in their summaries and headings are in ``test_site_guards.py``.
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd
import pytest
from table_changes import Case, TableChange, last, names, set_rows, why_stopped

from dgt_stats import crash_cells, dgt_coding, features
from dgt_stats.exposure_risk import national, ranges
from dgt_stats.paths import TABLES_DIR
from dgt_stats.site import drivers, tool_crashes, tool_driver_risk
from dgt_stats.site.components import read_table


def _span(measure: str, group: str, column: str, value: object) -> TableChange:
    """A range per kilometre across the alternative assumptions."""
    return set_rows("risk_national_ranges", {"measure": measure, "group": group}, column, value)


def _profile(profile: str, group: str, column: str, value: object) -> TableChange:
    """What one regional profile gives on its own."""
    rows = {"method": ranges.PROFILE_METHODS[profile], "group": group}
    return set_rows("risk_national_rates", rows, column, value)


def _part(component: str, column: str, value: float) -> TableChange:
    """A part of DGT's car kilometres, at one of the two settings."""
    return set_rows("risk_coverage", {"component": component}, column, value)


def _once_involved(group: str, column: str, value: object) -> TableChange:
    """Deaths once involved, by age."""
    return set_rows("risk_severity_and_licences", {"group": group}, column, value)


def _split(profile: str, assumption: str, ratio: float) -> TableChange:
    """The ratio at 75 and over under one split of the 65-and-over kilometres."""
    rows = {"profile": profile, "assumption": assumption, "group": "75+"}
    return set_rows("risk_older_split", rows, "ratio_to_45_64", ratio)


#: The parts of the Barcelona area whose profiles give the ranges' lower ends.
PROVINCE = "Rest of the province alone"
REGION = "Rest of the metropolitan region (RMB) alone"

_CLEAR_OF_MONTE_CARLO = (
    "every range end read as holding, and that of deaths per km at 18-29, stands clear of 1 by "
    "its Monte Carlo error"
)
_ONE_PROFILE = (
    "the lowest alternative at 30-44 is one profile alone, whose own sampling interval reaches 1"
)
_SURVEYS = "the average's sampling interval is narrower than either survey's; at 30-44 and 65 and"
_LEAST_EXPLAINED = "the setting that explains least gives the remainder its larger share"
_DEATHS_PER_KM = (
    "deaths per km hold above 45-64 at 65 and over under every alternative, and are only "
    "suggested above it at 18-29"
)

PER_KM: list[Case] = [
    # The ranges weight the parts as at the setting that explains least: the one that leaves the
    # most unexplained and gives the weekends and holidays least.
    (
        drivers._facts,
        [_part("remainder (not explained)", "share_most_explained", 0.28)],
        _LEAST_EXPLAINED,
    ),
    (
        drivers._facts,
        [_part("non-working days", "share_least_explained", 0.32)],
        _LEAST_EXPLAINED,
    ),
    # An end is read as holding, or as taken to 1, only where its simulation error cannot turn the
    # reading: the ends at 18-29, for involvement and for deaths, and the deaths at 65 and over.
    (
        drivers._facts,
        [_profile(PROVINCE, "18-29", "involved_ratio_mc_se_low", 1.0)],
        _CLEAR_OF_MONTE_CARLO,
    ),
    (
        drivers._facts,
        [_profile(PROVINCE, "18-29", "killed_ratio_mc_se_low", 1.0)],
        _CLEAR_OF_MONTE_CARLO,
    ),
    (
        drivers._facts,
        [_profile(REGION, "65+", "killed_ratio_mc_se_low", 1.0)],
        _CLEAR_OF_MONTE_CARLO,
    ),
    # At 30-44 the page gives the sampling interval of the profile behind the lowest alternative, so
    # that alternative must be the profile alone, as the rates give it.
    (
        drivers._facts,
        [
            _span(
                "involved per km",
                "30-44",
                "range_min_from",
                f"{ranges.MADRID_LICENCE_PROFILE}; weekends and holidays: MOVILIA weekend trips",
            )
        ],
        _ONE_PROFILE,
    ),
    (
        drivers._facts,
        [_span("involved per km", "30-44", "range_min", lambda row: 1.001 * row.range_min)],
        _ONE_PROFILE,
    ),
    # At 65 and over taken together the estimate lies above 1 and its range on both sides.
    (
        drivers._facts,
        [_profile(ranges.CENTRAL_PROFILE, "65+", "involved_ratio", 0.98)],
        "the range for 65 and over includes 1 although the estimate is above it",
    ),
    # The two surveys: the average's interval is the narrowest, the surveys differ by more than
    # chance at 30-44 and at 65 and over, and the range holds both.
    (
        drivers._facts,
        [_profile(ranges.CENTRAL_PROFILE, "18-29", "involved_ratio_high", 4.0)],
        _SURVEYS,
    ),
    (
        drivers._facts,
        [_profile(ranges.BARCELONA_PROFILE, "65+", "involved_ratio", 1.6)],
        _SURVEYS,
    ),
    (
        drivers._facts,
        [_profile(ranges.BARCELONA_PROFILE, "18-29", "involved_ratio", 3.6)],
        _SURVEYS,
    ),
    (drivers._facts, [_span("involved per km", "65+", "range_max", 1.6)], _SURVEYS),
    # Deaths per kilometre, by the rule of the drivers involved.
    (drivers._facts, [_span("killed per km", "18-29", "range_min", 0.95)], _DEATHS_PER_KM),
    (
        drivers._facts,
        [_profile(PROVINCE, "18-29", "killed_ratio_low", lambda r: 0.99 * r.killed_ratio)],
        _DEATHS_PER_KM,
    ),
    (
        drivers._facts,
        [_profile(REGION, "65+", "killed_ratio_low", lambda r: 0.40 * r.killed_ratio)],
        _DEATHS_PER_KM,
    ),
    # Deaths per kilometre at 65 and over: most of the excess comes from the deaths once involved,
    # as their ratio is above every one of involvement.
    (
        drivers._facts,
        [_span("involved per km", "65+", "range_max", 2.3)],
        "at 65 and over the ratio of deaths once involved is above that of involvement per km",
    ),
    (
        drivers._facts,
        [_once_involved("65+", "killed_ratio_to_45_64", 2.0)],
        "at 65 and over the ratio of deaths per km is that of involvement per km times that of",
    ),
    # The splits of the 65-and-over kilometres at 75.
    (
        drivers._facts,
        [_split(national.CENTRAL_METHOD, national.LICENCE_SPLIT, 2.8)],
        "Madrid's kilometres per licence holder applied to Spain's licence holders change the",
    ),
    (
        drivers._facts,
        [
            set_rows(
                "risk_older_per_licence_holder", {"sex": "female"}, "dgt_prevalence_ratio", 0.35
            )
        ],
        "licence holding falls from 65-74 to 75 and over about as much in the province of Madrid",
    ),
    (
        drivers._facts,
        [_split(national.BARCELONA_METHOD, national.EQUAL_SPLIT, 2.1)],
        "equal kilometres per licence holder at 65-74 and at 75 and over give the lowest ratio at",
    ),
    # The two surveys' shares of the kilometres.
    (
        drivers._facts,
        [
            set_rows(
                "risk_national_shares",
                {"method": national.MADRID_METHOD, "group": "65+"},
                "share_of_km",
                0.12,
            )
        ],
        "relative to the size of the share, the two surveys' shares of the kilometres differ most",
    ),
]


def _sexes(group: str, column: str, value: object) -> TableChange:
    rows = {"profile": national.CENTRAL_METHOD, "measure": "involved per km", "group": group}
    return set_rows("risk_sex_per_km_by_age", rows, column, value)


def _sex_ratio(band: str, column: str, value: object) -> TableChange:
    rows = {"scope": "car", "band": band, "measure": "deaths_per_million_licences"}
    return set_rows("drivers_sex_ratios", rows, column, value)


def _every_profile_below_1(group: str, highest: float) -> list[TableChange]:
    """Men involved less often per km than women under every regional profile, up to ``highest``
    times: the profiles' own ratios and the range that spans them."""
    rows = {
        "measure": "involved per km",
        "group": group,
        "ratio_men_to_women": lambda ratios: ratios > highest,
    }
    return [
        set_rows("risk_sex_per_km_by_age", rows, "ratio_men_to_women", highest),
        _sexes(group, "range_high", highest),
    ]


#: Men against women per kilometre, by age: a statement about every age reads all four.
BY_AGE: list[Case] = [
    (
        drivers._facts,
        [_sexes("65+", "ratio_low", 1.02)],
        "per km men are involved less often than per licence holder; on the central estimate men",
    ),
    (
        drivers._facts,
        _every_profile_below_1("65+", 0.95),
        "at every age the range across the regional profiles includes 1 for men against women",
    ),
    (
        tool_driver_risk.driver_data,
        [_sexes("65+", "ratio_high", 0.99)],
        "the interval of men against women at 65 and over includes 1 on the central estimate",
    ),
    (
        tool_driver_risk.driver_data,
        _every_profile_below_1("65+", 0.95),
        "every age's range across the regional profiles includes 1 for men against women",
    ),
]


def _involved(scope: str, band: str, column: str, value: object) -> TableChange:
    """Men against women involved per licence holder, whose pooled years the page gives apart."""
    rows = {"scope": scope, "band": band, "measure": "involved_per_1000_licences"}
    return set_rows("drivers_sex_ratios", rows, column, value)


_EACH_YEAR = "men are involved more often than women per licence holder in each of the pooled years"
_NARROWER = "the lowest and the highest year's ratios of men's involvement per licence holder to"
_FAR_MORE = "men are killed far more often than women per car-licence holder: both intervals"
PER_LICENCE: list[Case] = [
    (drivers._facts, [_sex_ratio("18+", "low", 1.9)], _FAR_MORE),
    (drivers._facts, [_sex_ratio("18+", "age_adjusted_low", 1.9)], _FAR_MORE),
    (drivers._facts, [_involved("car", "65-74", "ratio_lowest_year", 0.99)], _EACH_YEAR),
    (drivers._facts, [_involved("car", "18+", "age_adjusted_lowest_year", 0.99)], _EACH_YEAR),
    (drivers._facts, [_involved("car", "18+", "ratio_highest_year", 1.43)], _EACH_YEAR),
    (drivers._facts, [_involved("car", "18+", "age_adjusted_highest_year", 1.47)], _EACH_YEAR),
    (drivers._facts, [_involved("car", "18+", "homogeneity_p", 0.2)], _EACH_YEAR),
    (drivers._facts, [_involved("car", "18+", "dispersion", 1.0)], _NARROWER),
    (drivers._facts, [_involved("car", "18+", "age_adjusted_dispersion", 1.0)], _NARROWER),
    (
        drivers._facts,
        [_involved("motor", "18+", "ratio_lowest_year", 1.45)],
        "across all motor-vehicle drivers the gaps between men and women per licence holder are",
    ),
]


DRIVER_RISK: list[Case] = [
    # Each interval per kilometre is read with the Monte Carlo errors of its own simulation.
    (
        tool_driver_risk.driver_data,
        [_span("involved per km", "18-29", "ratio_low", 2.4)],
        "the sampling interval of 18–29 (involved per km) in the ranges is the one its Monte",
    ),
    (
        tool_driver_risk.driver_data,
        [
            set_rows(
                "risk_older_split",
                {
                    "profile": national.CENTRAL_METHOD,
                    "assumption": national.REFERENCE_SPLIT,
                    "group": "75+",
                },
                "ratio_high",
                3.3,
            )
        ],
        "the sampling interval of 75 and over (involved per km) in the ranges is the one its",
    ),
    # The counts and ratios of the observed measures are those of the tables the tool links.
    (
        tool_driver_risk.driver_data,
        [_once_involved("18-29", "killed_ratio_high", 1.5)],
        "the ratios of deaths once involved to drivers aged 45-64, and their intervals, are those",
    ),
    (
        tool_driver_risk.driver_data,
        [_once_involved("65+", "killed", lambda row: row.killed + 1)],
        "the events of 65+ are the sum of those of 65-74, 75+",
    ),
    (
        tool_driver_risk.driver_data,
        [_once_involved("65+", "involved", lambda row: row.involved + 1)],
        "the exposures of 65+ are the sum of those of 65-74, 75+",
    ),
    # Men and women.
    (
        tool_driver_risk.driver_data,
        [_sex_ratio("18-24", "ratio_age_adjusted", 1.5)],
        "men and women are compared at equal age at 18 and over, where the ages are together",
    ),
    (
        tool_driver_risk.driver_data,
        [_sex_ratio(national.ADULT, "ratio_age_adjusted", lambda row: row.ratio)],
        "the different ages of men and women at 18 and over move each ratio of men to women",
    ),
    (
        tool_driver_risk.driver_data,
        [_sexes("30-44", "ratio_high", 1.1)],
        "men aged 18-29 lie above women and men aged 30-64 below them on the central estimate",
    ),
]


def _explorer_notes() -> None:
    """The parts of the explorer's page that read tables of their own."""
    tool_crashes._check_city_years()
    tool_crashes._city_overturns(read_table("dgt_audit_city_coding"), [2016])
    tool_crashes._placeholder_crashes(read_table(crash_cells.NAME))


FALL = crash_cells.CRASH_TYPE_BY_CODE[dgt_coding.FALL_CODE]
OVERTURN = crash_cells.CRASH_TYPE_BY_CODE[dgt_coding.OVERTURN_CODE]


def _cells(community: str, kind: str, column: str, value: object) -> TableChange:
    """One group of the explorer's crashes: a region's of one type on conventional roads."""
    rows = {
        "year": last,
        "community": community,
        "road_type": "Conventional roads",
        "crash_type": kind,
    }
    return set_rows(crash_cells.NAME, rows, column, value)


def _place(place: str, year: int, column: str, value: object) -> TableChange:
    return set_rows("dgt_audit_place_coding", {"place": place, "year": year}, column, value)


def _city(year: int, column: str, value: object) -> TableChange:
    return set_rows("dgt_audit_city_coding", {"year": year}, column, value)


def _one_more(column: str) -> Callable[[pd.DataFrame], pd.Series]:
    return lambda rows: rows[column] + 1


EXPLORER: list[Case] = [
    # The falls and overturns the explorer counts are those DGT's records code, the Catalan ones
    # read as falls.
    (
        tool_crashes.data_files,
        [_cells("Catalonia", FALL, "injury_crashes", _one_more("injury_crashes"))],
        "the explorer counts as falls the crashes the four Catalan provinces' records code as an",
    ),
    (
        tool_crashes.data_files,
        [_cells("Andalusia", OVERTURN, "injury_crashes", _one_more("injury_crashes"))],
        "elsewhere the explorer's falls and overturns are DGT's codes as published",
    ),
    # Barcelona city's records.
    (
        tool_crashes.data_files,
        [_city(2017, "crashes", _one_more("crashes"))],
        "the city table holds Barcelona city's crashes of the place table",
    ),
    (
        tool_crashes.data_files,
        [_place("Barcelona city", 2017, "code_4", 2000)],
        "Barcelona city's records move most of their rear-end collisions and other run-offs to",
    ),
    (
        _explorer_notes,
        [_city(2016, "severe_code_9", 12)],
        "in each year in which Barcelona city's records give the falls by the outcome, the crashes",
    ),
    # The city-years whose records fill a field in by the outcome, which the analysis leaves unread.
    (
        _explorer_notes,
        [
            set_rows(
                "q3_city_year_recording",
                {"field": lambda field: field.notna()},
                "not_read",
                False,
            )
        ],
        "some city-years outside Catalonia fill a field in according to the outcome on their",
    ),
    # The records with placeholders for the crash's circumstances: deaths, and no crashes.
    (
        tool_crashes.data_files,
        [
            set_rows(
                "dgt_audit_recodings",
                {"year": last},
                "placeholder_deaths",
                _one_more("placeholder_deaths"),
            )
        ],
        "each record with placeholders for the crash's circumstances holds one death",
    ),
    (
        tool_crashes.data_files,
        [
            set_rows(
                crash_cells.NAME,
                {
                    "road_type": "Motorways",
                    crash_cells.PLACEHOLDER_DEATHS: lambda deaths: deaths > 0,
                },
                "community",
                "Andalusia",
            )
        ],
        "the explorer's table holds those deaths, each year, in one region's cells",
    ),
    # The notes on the latest records' changes link to the data page, which sets out one year's.
    (
        tool_crashes.data_files,
        [
            set_rows(
                "dgt_audit_recodings",
                {"year": lambda year: year == year.max() - 1},
                "rondes_read_interurban",
                1,
            )
        ],
        "the data page sets out the changes of every year the notes link to",
    ),
    (
        _explorer_notes,
        [set_rows("risk_annual_panel", {"year": last}, "deaths_30d", _one_more("deaths_30d"))],
        "the explorer's crashes each year are DGT's published crashes less the placeholder records",
    ),
]

CASES = [*PER_KM, *BY_AGE, *PER_LICENCE, *DRIVER_RISK, *EXPLORER]
pytestmark = pytest.mark.skipif(
    not all(
        (TABLES_DIR / f"{table}.csv").exists() for _, changes, _ in CASES for table, _ in changes
    ),
    reason="result tables not generated",
)


@pytest.mark.parametrize("section, changes, claim", CASES, ids=names(CASES))
def test_a_claim_stops_its_page_when_its_table_no_longer_holds_it(
    mutate: Callable, section: Callable[[], object], changes: list[TableChange], claim: str
) -> None:
    assert claim in why_stopped(mutate, section, changes)


def test_the_unchanged_tables_stop_nothing() -> None:
    drivers._facts()
    tool_driver_risk.driver_data()
    tool_crashes.data_files()
    _explorer_notes()


def test_the_explorer_counts_by_no_field_that_some_records_fill_in_by_the_outcome(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The code sets the columns of the explorer's table: a field that the analysis leaves unread in
    # some city-years cannot become one of them unnoticed.
    unread = features.city_years_not_read(read_table("q3_city_year_recording"))
    field = next(name for fields in unread.fields for name in fields)
    source = str(features.PREDICTORS[field]["source"])
    monkeypatch.setattr(crash_cells, "COLUMNS", [*crash_cells.COLUMNS, source])
    with pytest.raises(ValueError, match="the explorer's table counts crashes by none of those"):
        tool_crashes._check_city_years()
