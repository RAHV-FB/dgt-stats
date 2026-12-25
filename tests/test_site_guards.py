"""The build stops when a result table no longer supports a statement the page checks against it.

Each test changes one result table in memory, as the page reads it (the ``mutate`` fixture of
tests/conftest.py), and builds the section that describes it: either the section's check stops the
build, or the sentence follows the table. No file is written. The first tests are on the methodology
page's sentences on the checks on the data, the rates and their denominators, the speed report, the
long-run trends, the drivers of unrecorded age, the fields the missing-values figure leaves out and
Barcelona's records against DGT's, and on the sources page's on unrecorded fields in DGT's records.

``HEADLINES`` then holds what the analysis pages say in their summaries and headings and what the
home page says: a case names the page's section, the changes to its tables and the claim that no
longer holds. The claims that ``docs/FINDINGS.md`` makes too are in ``test_findings_guards.py``, and
those of the tools and of the ranges per kilometre in ``test_tool_guards.py``. Every other check of
a page is a statement in its body or its technical notes.
"""

from __future__ import annotations

import html
import re
from collections.abc import Callable
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from table_changes import Case, TableChange, last, names, set_rows, why_stopped

from dgt_stats import dgt_coding, risk_trends, severity_model, summaries
from dgt_stats.exposure_risk import national
from dgt_stats.paths import FIGURES_DIR, TABLES_DIR
from dgt_stats.seasonality import PANDEMIC_YEARS
from dgt_stats.site import (
    components,
    data,
    drivers,
    factors,
    long_run,
    models,
    overview,
    policy,
    regional,
    seasons,
    severity,
    sources,
    vehicles,
)

NEEDED = (
    "validation",
    "speed_severity",
    "longrun_segments",
    "longrun_series",
    "longrun_projection_backtest",
    "longrun_km_check",
    "longrun_km_panel",
    "risk_trend_reading_backtest",
    "risk_national_numerator",
    "risk_coverage",
    "q6_rates_2022",
    "q6_ratios_by_exercise",
    "dgt_audit_regional",
    "dgt_audit_junction_coding",
    "missingness_by_year",
    "ml_recording_artefacts",
    "ml_recording_levels",
    "mq_bcn_count_semantics",
    "source_comparison",
)

pytestmark = pytest.mark.skipif(
    not (FIGURES_DIR / "captions.json").exists()
    or not all((TABLES_DIR / f"{name}.csv").exists() for name in NEEDED)
    or not summaries.model_tables_present(),
    reason="run the pipeline first (`python scripts/analyse.py all` and the steps before it)",
)

Change = Callable[[pd.DataFrame], pd.DataFrame]


@pytest.fixture(scope="module")
def captions() -> dict[str, str]:
    return components.read_captions()


def _text(page: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", page)).split())


def _table(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES_DIR / f"{name}.csv")


def test_the_speed_report_is_reconciled_only_in_the_years_both_sources_cover(
    mutate: Callable[[str, Change], None], captions: dict[str, str]
) -> None:
    validation = _table("validation")
    scope = validation[validation.check == "speed_report_scope"]
    first, last = int(scope.year.min()), int(scope.year.max())
    notes = _text(factors.technical_notes(captions))
    assert (
        f"reproduce the report's totals exactly in every year both cover, {first} to {last}, "
        "the years of the comparison by road type"
    ) in notes
    # The report records five factors; the drug series is the one left out.
    assert "each of five factors recorded" in notes and "The drug series is left out" in notes
    # The factor shares start before the crash records, so their first year is not one checked.
    assert int(_table("factor_shares").year.min()) < first
    # Without the reconciliation of the first two years, the sentence no longer holds.
    mutate(
        "validation",
        lambda v: v[~((v.check == "speed_report_scope") & v.year.isin([first, first + 1]))],
    )
    with pytest.raises(ValueError, match="reproduce the report's totals"):
        factors.technical_notes(captions)


def test_a_failed_year_of_the_speed_report_check_stops_the_build(
    mutate: Callable[[str, Change], None], captions: dict[str, str]
) -> None:
    def fail_one(v: pd.DataFrame) -> pd.DataFrame:
        row = v.index[v.check == "speed_report_scope"][0]
        v.loc[row, "passed"] = False
        return v

    mutate("validation", fail_one)
    with pytest.raises(ValueError, match="reproduce the report's totals"):
        factors.technical_notes(captions)


def test_the_checks_on_the_data_give_each_checks_own_years(
    mutate: Callable[[str, Change], None],
) -> None:
    validation = _table("validation")

    def years(check: str) -> str:
        return data._runs(validation[validation.check == check].year)

    text = _text(data._checks())
    yearly = "The records' crashes, victims and deaths per year are compared with the yearbook"
    assert f"{yearly} ({years('row_count')})" in text
    assert f"by province and by month for {years('table_1_1_province')}" in text
    assert f"the total of vehicles involved for {years('table_2_2_deaths')}" in text
    assert f"the crashes and deaths of its provinces for {years('speed_report_scope')}" in text
    assert "by year, province, month and vehicle type" not in text
    # Checked by month in another year than by province, the one phrase no longer fits both.
    mutate(
        "validation",
        lambda v: v.assign(year=v.year.where(v.check != "table_3_1_month", v.year - 1)),
    )
    with pytest.raises(ValueError, match="by province and by month in the same years"):
        data._checks()


def _apart(check: str, by: float) -> TableChange:
    """One row of a check passes although its figure is ``by`` above the published one."""

    def change(validation: pd.DataFrame) -> pd.DataFrame:
        row = validation.index[validation.check == check][0]
        validation.loc[row, "actual"] = validation.loc[row, "expected"] + by
        return validation

    return "validation", change


def _jump(community: str, code: int) -> Change:
    """The scan of every code with one more jump: in a crash type of a region's records."""

    def change(jumps: pd.DataFrame) -> pd.DataFrame:
        row = jumps.iloc[[0]].assign(
            community=community, field="TIPO_ACCIDENTE", code=str(code), name="a town"
        )
        return pd.concat([jumps, row], ignore_index=True)

    return change


CHECKS: list[Case] = [
    # A gap inside a tolerance passes the check, so the statements read the figures themselves.
    (
        data._checks,
        [_apart("table_1_1_province", 1)],
        "no row of the others against DGT's published totals and codes",
    ),
    (
        data._checks,
        [("validation", lambda v: v.assign(passed=v.index > 0))],
        "every check passes",
    ),
    # Without one of the four families the sentence would still name it, beside a lower count.
    (
        data._checks,
        [("validation", lambda v: v[v.check != "driver_deaths"])],
        "the driver census and the yearbook's driver tables have checks of their own",
    ),
    (
        data._checks,
        [("risk_km_crosscheck", lambda k: k[k.year != 2023])],
        "table 5 gives one year whose own release the study does not hold",
    ),
    (
        data._checks,
        [("validation", lambda v: v[v.check != "census_2025"])],
        "the driver census and the yearbook's driver tables have checks of their own",
    ),
    # A break said to be found by no rule is in none of their tables, the scan of every code's
    # among them: a jump in a Catalan or a Basque crash type would make the sentence false.
    (
        data._checks,
        [("dgt_audit_code_jumps", _jump("Catalonia", dgt_coding.OVERTURN_CODE))],
        "the scan of every code lists no jump in the Catalan records' crash types",
    ),
    (
        data._checks,
        [("dgt_audit_code_jumps", _jump("Basque Country", dgt_coding.FALL_CODE))],
        "the codes for falls, obstacles, run-offs and overturns in the Basque records",
    ),
    (
        sources._audit,
        [_apart("victim_total", 1)],
        "the crash records equal DGT's published crashes, victims and deaths in every check",
    ),
    (
        sources._audit,
        [_apart("table_2_3_vehicles", 1)],
        "fall short of its published vehicles involved in some years",
    ),
]


@pytest.mark.parametrize(("section", "changes", "claim"), CHECKS, ids=names(CHECKS))
def test_the_statements_on_the_checks_stop_when_the_figures_change(
    mutate: Callable[[str, Change], None],
    section: Callable[[], object],
    changes: list[TableChange],
    claim: str,
) -> None:
    assert claim in why_stopped(mutate, section, changes)


def test_the_rates_name_only_the_denominators_the_pages_use(
    mutate: Callable[[str, Change], None],
) -> None:
    text = _text(data._rates())
    assert "rates per registered vehicle" not in text and "Per registered vehicle" not in text
    assert "Per vehicle on the road" in text
    # Interurban deaths per measured kilometre count pedestrians and cyclists too.
    assert "counted against residents and road fuel only" not in text
    assert "per kilometre measured on interurban roads count their deaths" in text
    # The definition describes the vehicles page's rates; without them the build stops.
    mutate("q6_rates_2022", lambda r: r[r.measure != "occupant_deaths"])
    with pytest.raises(ValueError, match="rates per vehicle"):
        data._rates()


def test_the_rates_say_of_each_count_what_its_scatter_shows(
    mutate: Callable[[str, Change], None],
) -> None:
    """Admissions and injury crashes vary around their trend more than chance allows, by the whole
    interval of each factor; deaths by an estimate whose interval includes chance alone. A table
    that says otherwise of any of the three stops the build."""
    table = _table("risk_dispersion").set_index("outcome")
    deaths = table.loc["deaths_30d"]
    assert table.loc[["hospitalised_30d", "crashes"], "dispersion_low"].min() > 1
    assert deaths.dispersion_low <= 1 < deaths.dispersion
    text = _text(data._rates())
    assert (
        "Spain's yearly counts of people admitted to hospital and of injury crashes vary around "
        "their trend more than Poisson chance allows. The variance of deaths is an estimated "
        f"{deaths.dispersion:.1f} times what chance alone gives, but the 95% interval of that "
        f"estimate ({deaths.dispersion_low:.1f}–{deaths.dispersion_high:.1f}) includes chance "
        "alone."
    ) in text
    assert "counts scatter around their trend more than" not in text
    more = "admissions and injury crashes scatter more than Poisson chance allows"
    unclear = "deaths scatter by an estimate above Poisson chance whose interval includes chance"
    for outcome, column, value, claim in (
        ("hospitalised_30d", "dispersion_low", 0.9, more),
        ("crashes", "dispersion_low", 0.9, more),
        ("deaths_30d", "dispersion_low", 1.2, unclear),
        ("deaths_30d", "dispersion", 1.01, unclear),
    ):
        rows = set_rows("risk_dispersion", {"outcome": outcome}, column, value)
        assert claim in why_stopped(mutate, data._rates, [rows]), (outcome, column)


def test_the_rates_name_the_intervals_that_are_not_plainly_poisson(
    mutate: Callable[[str, Change], None],
) -> None:
    assert (
        "treat counts as Poisson with a known denominator, except those of a year's occupant "
        "deaths by vehicle type and of the comparison by road type, which also allow for several "
        "deaths in one crash"
    ) in _text(data._rates())
    # Were no crash to kill two occupants of one type, or were involvement widened too, the
    # sentence would name the wrong exception.
    mutate(
        "q6_rates_2022", lambda r: r.assign(dispersion=r.dispersion.where(r.dispersion.isna(), 1))
    )
    with pytest.raises(ValueError, match="allow for several deaths in one crash"):
        data._rates()
    mutate("q6_rates_2022", lambda r: r.assign(dispersion=1.5))
    with pytest.raises(ValueError, match="allow for several deaths in one crash"):
        data._rates()


def test_the_rates_name_the_road_types_only_while_their_deaths_are_counted_by_crash(
    mutate: Callable[[str, Change], None],
) -> None:
    # Were no crash to kill two people, the comparison would be plainly Poisson.
    mutate("road_class_risk", lambda r: r.assign(deaths_squared_sum=r.deaths))
    with pytest.raises(ValueError, match="the comparison by road type allows for several deaths"):
        data._rates()


def test_the_seasons_page_counts_the_refits_that_lose_a_month(
    mutate: Callable[[str, Change], None], captions: dict[str, str]
) -> None:
    """With August's adjusted p-value below 0.05 in both refits that pass it, the sentence names
    February alone; with no month passing it, the clause goes."""
    page = _text(seasons.page_seasons(captions))
    assert "in five of the ten refits and August's in two." in page

    def clear(months: tuple[int, ...]) -> Change:
        def change(table: pd.DataFrame) -> pd.DataFrame:
            rows = table.month.isin(months) & table.left_out_year.notna()
            return table.assign(p_holm=table.p_holm.where(~rows, 0.01))

        return change

    mutate("season_month_windows", clear((8,)))
    page = _text(seasons.page_seasons(captions))
    assert "adjusted p-value passes 0.05 in five of the ten refits." in page
    mutate("season_month_windows", clear((2, 8)))
    page = _text(seasons.page_seasons(captions))
    assert "of all five stay on their side of the average month." in page


def test_the_kilometres_called_estimated_are_those_the_editions_estimated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The page says the kilometres of the last two years, and of the year the two ratios stand
    furthest above their trends, are partly estimated; one of them measured stops the build."""
    monkeypatch.setattr(long_run.io_traffic, "ROAD_TRAFFIC_ESTIMATED_YEARS", (2025,))
    with pytest.raises(ValueError, match="the years whose kilometres the page calls partly"):
        long_run._facts()


def test_the_vehicles_page_sets_only_a_year_of_the_same_approach_against_the_first(
    mutate: Callable[[str, Change], None],
) -> None:
    assert vehicles._facts().later == [2023]
    # Were 2023 marked as made by another method, no later year would share the first one's
    # approach, and the sentences that set it against 2022 would not hold: the build stops.
    mutate("q6_ratios_by_exercise", lambda t: t.assign(same_approach_as_base=t.year == 2022))
    with pytest.raises(ValueError, match="the one later year made by its approach"):
        vehicles._facts()


def test_the_vehicles_page_says_the_counts_cannot_tell_2023_from_2022_only_if_so(
    mutate: Callable[[str, Change], None],
) -> None:
    # A 2023 motorcycle ratio clearly below 2022's would make "cannot tell from chance" false.
    def clear_fall(table: pd.DataFrame) -> pd.DataFrame:
        rows = (table.year == 2023) & (table.group == "motorcycle")
        return table.assign(change_from_base_high=table.change_from_base_high.where(~rows, 0.95))

    mutate("q6_ratios_by_exercise", clear_fall)
    with pytest.raises(ValueError, match="cannot be told"):
        vehicles._facts()


def test_the_vehicles_page_says_neither_change_stands_out_only_if_so(
    mutate: Callable[[str, Change], None],
) -> None:
    # A 2023 heavy-truck ratio clearly below 2022's, even against an ordinary year's variation,
    # would make "neither change can be told apart from that variation" false.
    def clear_fall(table: pd.DataFrame) -> pd.DataFrame:
        rows = (table.year == 2023) & (table.group == "heavy_truck")
        return table.assign(change_from_base_high=table.change_from_base_high.where(~rows, 0.95))

    mutate("q6_ratios_by_exercise", clear_fall)
    with pytest.raises(ValueError, match="nor can heavy trucks'"):
        vehicles._facts()


def test_the_vehicles_page_reads_a_change_against_an_ordinary_year_only_if_so(
    mutate: Callable[[str, Change], None],
) -> None:
    # Were the change's interval the Poisson one from the four counts, as before, it would not
    # allow for the ratio's ordinary variation from year to year, as the page says it does.
    def poisson(table: pd.DataFrame) -> pd.DataFrame:
        base = table[table.year == 2022].set_index(["group", "measure"])
        rows = table.change_from_base.notna()
        counts = table[rows].join(
            base[["count", "car_count"]], on=["group", "measure"], rsuffix="_0"
        )
        half = risk_trends.NORMAL_QUANTILE * np.sqrt(
            1 / counts["count"] + 1 / counts.car_count + 1 / counts.count_0 + 1 / counts.car_count_0
        )
        out = table.copy()
        out.loc[rows, "change_from_base_low"] = counts.change_from_base * np.exp(-half)
        out.loc[rows, "change_from_base_high"] = counts.change_from_base * np.exp(half)
        return out

    mutate("q6_ratios_by_exercise", poisson)
    with pytest.raises(ValueError, match="read against the ratio's ordinary variation"):
        vehicles._facts()


def test_the_build_claims_only_the_checks_it_makes() -> None:
    text = _text(data._reproduce())
    assert "checks many of its statements against them" in text
    assert "no longer supports a sentence that describes it" not in text


def test_the_unrecorded_age_shares_follow_the_involved_and_the_killed(
    mutate: Callable[[str, Change], None], captions: dict[str, str]
) -> None:
    numerator = _table("risk_national_numerator").set_index("group")
    known = numerator.loc[list(drivers.GROUPS)]

    def share(column: str, unknown: float) -> str:
        return components._fmt_pct(unknown / (known[column].sum() + unknown))

    killed = float(numerator.loc["unknown", "killed"])
    involved = share("involved", float(numerator.loc["unknown", "involved"]))
    notes = _text(drivers.technical_notes(captions))
    # The death rates the share applies to are those per kilometre: leaving the drivers out of
    # both counts changes the deaths per 1,000 involved by another amount.
    assert (
        f"They are {involved} of the drivers involved and {share('killed', killed)} of those "
        f"killed, and leaving them out lowers each rate of involvement by about {involved} and "
        f"of deaths per kilometre by about {share('killed', killed)}."
    ) in notes
    assert "each death rate" not in notes
    # With forty killed drivers of unrecorded age, the death rates' share is theirs.
    more = 40.0
    mutate(
        "risk_national_numerator",
        lambda n: n.assign(killed=n.killed.where(n.group != "unknown", more)),
    )
    notes = _text(drivers.technical_notes(captions))
    assert f"{share('killed', more)} of those killed" in notes
    assert f"of deaths per kilometre by about {share('killed', more)}" in notes


def test_the_first_long_run_segments_are_each_measures_own(
    mutate: Callable[[str, Change], None], captions: dict[str, str]
) -> None:
    segments = _table("longrun_segments")
    count = segments[segments.measure == "count"].iloc[0]
    fuel = segments[segments.measure == "road_fuel"].iloc[0]
    notes = _text(long_run.technical_notes(captions))
    assert (
        f"The count falls {components._fmt_pct(-count.annual_change)} a year to "
        f"{int(count.end)} and deaths per tonne of fuel "
        f"{components._fmt_pct(-fuel.annual_change)} a year from {int(fuel.start)} to "
        f"{int(fuel.end)}"
    ) in notes
    assert "fall slowly" not in notes
    # The kilometre drift after the fit is a yearly rate too.
    assert re.search(r"grew [\d.]+% a year over \d{4}–\d{4} and [\d.]+% a year over", notes)
    # A first segment that falls faster than the next stops the build.
    first_fuel = segments.index[segments.measure == "road_fuel"][0]
    mutate(
        "longrun_segments",
        lambda s: s.assign(annual_change=s.annual_change.where(s.index != first_fuel, -0.2)),
    )
    with pytest.raises(ValueError, match="first segment is a slower fall"):
        long_run.technical_notes(captions)


def test_the_projection_is_read_against_its_range_only_as_far_ahead_as_ranges_held(
    mutate: Callable[[str, Change], None], captions: dict[str, str]
) -> None:
    """The long-run page calls a projected year outside its range unusual only one year ahead, the
    one horizon at which ranges built the same way held before the pandemic, and its notes give the
    same rule. Tables in which the ranges held further ahead, or the per-fuel years outside their
    range fell within that horizon, stop the build instead of printing that reading."""
    page = _text(long_run.page_long_run(captions))
    assert (
        "So beyond one year ahead a year outside its range is not called unusual, only given its "
        "distance from the trend; a year inside it would be inside a wider range too." in page
    )
    assert (
        "They held one year ahead for both measures and no further, so beyond that a year outside "
        "its range is not called unusual, only given its distance from the trend"
    ) in _text(long_run.technical_notes(captions))
    mutate("longrun_series", lambda s: s.assign(held_horizon=6))
    with pytest.raises(ValueError, match="held one year ahead and not two"):
        long_run.page_long_run(captions)
    # A backtest whose ranges missed no year two years ahead holds there too.
    mutate("longrun_series", lambda s: s)
    mutate(
        "longrun_projection_backtest",
        lambda b: b.assign(outside_interval=b.outside_interval & (b.horizon != 2)),
    )
    with pytest.raises(ValueError, match="held one year ahead and not two"):
        long_run.page_long_run(captions)


def test_admissions_are_read_against_their_trend_by_the_gap_not_the_range(
    mutate: Callable[[str, Change], None], captions: dict[str, str]
) -> None:
    """The page reads admissions per tonne of fuel against their trend by the size of the gap and
    by how many trends fitted the same way to earlier stretches were at least as far off as far
    ahead, because the rebuilt readings' ranges, which held, were far wider than the published
    ones, which would have missed more years than chance allows. A backtest in which no rebuilt
    reading was as far off, or whose stretches scattered no more than the published reading's
    years, stops the build instead of printing that reading."""
    notes = _text(long_run.technical_notes(captions))
    assert "So the backtest does not show that the published ranges hold six years ahead" in notes
    page = _text(long_run.page_long_run(captions))
    assert "so these gaps do not by themselves show a change after the pandemic" in page

    def close_to_trend(backtest: pd.DataFrame) -> pd.DataFrame:
        backtest = backtest.copy()
        rows = (backtest.denominator == "road_fuel") & (backtest.horizon == backtest.horizon.max())
        backtest.loc[rows, "ratio_to_trend"] = 1.0
        return backtest

    mutate("risk_trend_reading_backtest", close_to_trend)
    with pytest.raises(ValueError, match="were at least as far off their trend"):
        long_run.page_long_run(captions)

    def scatter_less(backtest: pd.DataFrame) -> pd.DataFrame:
        return backtest.assign(dispersion=1.0)

    mutate("risk_trend_reading_backtest", scatter_less)
    with pytest.raises(ValueError, match="admissions scattered far more around every earlier"):
        long_run.page_long_run(captions)


def test_the_one_year_read_against_its_range_was_further_off_than_any_rebuilt_projection(
    mutate: Callable[[str, Change], None], captions: dict[str, str]
) -> None:
    """The rebuilt projections' ranges were mostly wider than the published ones, so the one year
    the page reads against its range must also have left a larger gap than any projection rebuilt
    before the pandemic as far ahead. A backtest with a gap as large stops the build."""
    page = _text(long_run.page_long_run(captions))
    assert (
        "The gap of the count in 2020 was larger than any of the 15 projections rebuilt before "
        "2020 left one year ahead." in page
    )

    def as_far_off(backtest: pd.DataFrame) -> pd.DataFrame:
        backtest = backtest.copy()
        first = backtest.index[(backtest.measure == "count") & (backtest.horizon == 1)][0]
        backtest.loc[first, "ratio"] = 0.5
        return backtest

    mutate("longrun_projection_backtest", as_far_off)
    with pytest.raises(ValueError, match="further from the trend than every rebuilt projection"):
        long_run.page_long_run(captions)


def test_the_fuel_check_says_from_when_both_ratios_stand_above_their_trends(
    mutate: Callable[[str, Change], None], captions: dict[str, str]
) -> None:
    """Over national road fuel the same interurban deaths stand higher relative to their trend
    than per measured kilometre from one year, but both stand above their trends only from a later
    one: in the first of those years both are below. The notes' sentence takes both years from the
    table, and a table in which both stand above their trends from the first year, or in which one
    falls below its trend after the fuel ratio's highest year, stops the build."""
    notes = _text(long_run.technical_notes(captions))
    assert "in every year from 2021, and both stand above their trends from 2022 (" in notes

    def set_ratios(ratios: dict[tuple[str, int], float]) -> Change:
        def change(check: pd.DataFrame) -> pd.DataFrame:
            check = check.copy()
            for (measure, year), value in ratios.items():
                check.loc[(check.measure == measure) & (check.year == year), "ratio"] = value
            return check

        return change

    # Per measured kilometre below its trend in 2022 as well: both stand above theirs from 2023.
    mutate("longrun_km_check", set_ratios({("per_fuel", 2022): 1.02, ("per_km", 2022): 0.99}))
    notes = _text(long_run.technical_notes(captions))
    assert "in every year from 2021, and both stand above their trends from 2023 (" in notes
    # Both above their trends from the first year the fuel ratio is the higher.
    mutate("longrun_km_check", set_ratios({("per_fuel", 2021): 1.03, ("per_km", 2021): 1.01}))
    with pytest.raises(ValueError, match="both stand above their trends in every year"):
        long_run.page_long_run(captions)
    # Per measured kilometre below its trend after the fuel ratio's highest year.
    mutate("longrun_km_check", set_ratios({("per_km", 2024): 0.99}))
    with pytest.raises(ValueError, match="both stand above their trends in every year"):
        long_run.page_long_run(captions)


def test_the_growth_in_kilometres_per_tonne_is_also_given_to_the_year_before_the_last(
    mutate: Callable[[str, Change], None], captions: dict[str, str]
) -> None:
    """Against 2019 the page sets the yearly growth in kilometres per tonne of fuel that would
    bring the admissions rise within ordinary variation beside the growth on the measured
    interurban roads, to the last year and to the year before, both on partly estimated
    kilometres. The second growth is read from the table, and a table in which kilometres per tonne
    grew to that year by less than the first stops the build. Where the two growths print alike,
    the page gives the figure once."""
    page = _text(long_run.page_long_run(captions))
    assert (
        "hardly changed over 2013–2019. From 2019 they grew 1.1% a year, both to 2024 and to 2025, "
        "on kilometres that are partly estimated in both years." in page
    )
    panel = _table("longrun_km_panel").set_index("year")

    def grown(rate: float) -> Change:
        def change(table: pd.DataFrame) -> pd.DataFrame:
            table = table.copy()
            value = float(panel.loc[2019, "km_per_tonne"]) * (1 + rate) ** 5
            table.loc[table.year == 2024, "km_per_tonne"] = value
            return table

        return change

    mutate("longrun_km_panel", grown(0.009))
    page = _text(long_run.page_long_run(captions))
    assert "From 2019 they grew 0.9% a year to 2024, and 1.1% a year to 2025, on" in page
    mutate("longrun_km_panel", grown(0.003))
    with pytest.raises(ValueError, match="to the last year and to the year before it"):
        long_run.page_long_run(captions)


def test_the_right_of_way_shares_describe_the_crashes_the_fields_apply_to(
    mutate: Callable[[str, Change], None], captions: dict[str, str]
) -> None:
    text = _text(sources._audit())
    assert "Among crashes recorded at a junction" not in text
    assert "Among the crashes the right-of-way fields apply to" in text
    assert "and to one away from a junction only where a value is recorded" in text
    # The methodology page gives the same rule where it says why the missing-values figure leaves
    # the junction fields out: in its text, the figure's caption and the figure's alt text.
    records = html.unescape(data._records(captions))
    caption = captions["d1_missingness"]
    rule = "the first two away from one only where a value is recorded"
    for where in (records, caption):
        assert "apply only at a junction" not in where
        assert rule in " ".join(where.split())
    assert "The junction type, the right-of-way flags and the crossing road are not drawn." in (
        records
    )
    # A caption that still confines the fields to junctions stops the build.
    stale = caption.replace(
        "apply at a junction, and the first two away from one only where a value is recorded",
        "apply only at a junction",
    )
    assert stale != caption
    with pytest.raises(ValueError, match="its caption says where they apply"):
        data._records({**captions, "d1_missingness": stale})
    # The fields apply to more crashes than those not flagged away from a junction: away from
    # one, those with a value recorded. Fields that applied only at a junction would apply to
    # exactly those crashes (the few with no flag keep their fields, so a bound at the junction
    # crashes alone would miss it), and both pages' checks stop the build.
    junctions = _table("dgt_audit_junction_coding")
    at_junction = float(junctions.at_junction.sum() / junctions.crashes.sum())
    not_away = 1 - float(junctions.away_from_junction.sum() / junctions.crashes.sum())
    assert at_junction < not_away
    regional_audit = _table("dgt_audit_regional").set_index("field")
    assert (regional_audit.loc[["NUDO_INFO", "PRIORI_NORMA"]].applies_share > not_away).all()
    mutate(
        "dgt_audit_regional",
        lambda r: r.assign(
            applies_share=r.applies_share.where(
                ~r.field.str.startswith(("PRIORI_", "NUDO_INFO")), not_away
            )
        ),
    )
    with pytest.raises(ValueError, match="away from one, only where a value is recorded"):
        sources._audit()
    with pytest.raises(ValueError, match="away from one, only where a value is recorded"):
        data._records(captions)


def test_the_source_comparison_counts_the_right_of_way_flags_as_one_field() -> None:
    regional_audit = _table("dgt_audit_regional")
    priority = regional_audit.field.str.startswith("PRIORI_")
    fields = int((~priority).sum()) + 1
    uneven = int((~regional_audit[~priority].comparable_across_provinces).sum()) + 1
    shares = pd.concat(
        [
            regional_audit[~priority].unrecorded_share,
            pd.Series([regional_audit[priority].unrecorded_share.max()]),
        ]
    )
    answers = _table("source_comparison").set_index(["source", "question"]).answer
    missing = answers.loc[("DGT crash microdata", "missing and not specified")]
    assert (
        f"over {fields} circumstance fields (the {int(priority.sum())} right-of-way flags "
        f"counted as one) {shares.median():.1%}"
    ) in missing
    assert f"{uneven} fields vary by more than 10 points between provinces" in missing
    # The sources page counts them the same way.
    page = _text(sources._audit())
    assert f"Of the {fields} fields examined" in page
    assert f"{sources._words(uneven)} have an unrecorded share" in page
    # The documentation rows agree with the sources table.
    never = answers.loc[("DGT and INE published aggregates", "never used for")]
    assert "per-km rates by driver age" not in never
    assert "only the car-kilometre total is used" in never
    catalan = answers.loc[("Catalonia, Servei Català de Trànsit", "used for")]
    assert "fatal shares by circumstance" in catalan and "per resident by province" in catalan


def test_the_coverage_table_pairs_each_parts_kilometres_and_share() -> None:
    f = drivers._facts()
    table = drivers._coverage_table(f)
    total = float(f.parts.dgt_total_bn_km.iloc[0])
    rows = re.findall(r"<tr><th[^>]*>(.*?)</th><td[^>]*>(.*?)</td><td[^>]*>(.*?)</td></tr>", table)
    assert len(rows) == len(drivers.COVERAGE_LABELS)

    def values(cell: str) -> list[float]:
        return [float(v) for v in re.findall(r"-?[\d.]+", cell.replace("\u2212", "-"))]

    for label, km, share in rows:
        km_values, share_values = values(km), values(share)
        assert len(km_values) == len(share_values), label
        # Each share is its own kilometres over the total, in the same position.
        for km_value, share_value in zip(km_values, share_values, strict=True):
            assert abs(100 * km_value / total - share_value) <= 1, (label, km, share)


def test_the_catalonia_notes_have_no_doubled_article(captions: dict[str, str]) -> None:
    notes = _text(regional._catalonia_notes(captions))
    assert "repository's the" not in notes
    assert "the consistency checks on the file are in the downloads of that page" in notes


def _month_row(frame: pd.DataFrame, month: int) -> pd.Series:
    return frame.month.eq(month)


def test_the_barcelona_comparison_names_the_month_the_table_sets_apart(
    mutate: Callable[[str, Change], None],
) -> None:
    import calendar

    months = _table("bcn_vs_dgt_month")
    gap = (months.gu_crashes_with_victim - months.dgt_crashes_with_victim_24h).abs()
    apart = int(months.month[(gap / months.dgt_crashes_with_victim_24h).idxmax()])
    # Another month takes its gap, and it the other month's: the sentence follows the month the
    # table now sets apart.
    other = 1 if apart != 1 else 2

    def move(frame: pd.DataFrame) -> pd.DataFrame:
        gaps = frame.gu_crashes_with_victim - frame.dgt_crashes_with_victim_24h
        first, second = _month_row(frame, apart), _month_row(frame, other)
        frame.loc[first, "gu_crashes_with_victim"] = (
            frame.loc[first, "dgt_crashes_with_victim_24h"] + gaps[second].iloc[0]
        )
        frame.loc[second, "gu_crashes_with_victim"] = (
            frame.loc[second, "dgt_crashes_with_victim_24h"] + gaps[first].iloc[0]
        )
        return frame

    mutate("bcn_vs_dgt_month", move)
    notes = _text(regional._barcelona_dgt_notes())
    assert f"except in {calendar.month_name[other]}, when the force recorded" in notes


def test_the_barcelona_comparison_stops_when_no_month_or_two_months_stand_apart(
    mutate: Callable[[str, Change], None],
) -> None:
    def close_every_month(frame: pd.DataFrame) -> pd.DataFrame:
        frame["gu_crashes_with_victim"] = frame.dgt_crashes_with_victim_24h
        return frame

    mutate("bcn_vs_dgt_month", close_every_month)
    with pytest.raises(ValueError, match="in one month only"):
        regional._barcelona_dgt_facts()

    def two_months_apart(frame: pd.DataFrame) -> pd.DataFrame:
        frame["gu_crashes_with_victim"] = (frame.dgt_crashes_with_victim_24h * 1.2).round()
        return frame

    mutate("bcn_vs_dgt_month", two_months_apart)
    with pytest.raises(ValueError, match="in one month only"):
        regional._barcelona_dgt_facts()


def test_the_slight_injuries_sentence_needs_dgt_s_count_near_the_force_s(
    mutate: Callable[[str, Change], None],
) -> None:
    # Were DGT's records of the city short of the people who refused medical care, the sentence
    # that DGT's records hold about as many slightly injured people would no longer hold.
    def short_of_refusals(frame: pd.DataFrame) -> pd.DataFrame:
        frame["dgt_not_hospitalised_24h"] = frame.gu_slight_injuries - frame.gu_refused_care
        return frame

    mutate("bcn_vs_dgt_month", short_of_refusals)
    with pytest.raises(ValueError, match="about as many injured people not in hospital"):
        regional._barcelona_dgt_facts()


# What the pages say in their summaries and headings, and what the home page says: each case is a
# section, the changes to its tables and the claim that fails.


def _refit(measure: str, variant: str, column: str, value: object) -> TableChange:
    """The last year of a projection fitted another way."""
    rows = {"measure": measure, "variant": variant, "year": last}
    return set_rows("longrun_projection_sensitivity", rows, column, value)


def _by_year(year: int, column: str, value: int) -> TableChange:
    return set_rows("risk_annual_panel", {"year": year}, column, value)


LONG_RUN: list[Case] = [
    # Deaths fell steeply from 2003 to 2013 and, outside the pandemic years, have not been lower
    # since.
    (
        long_run._facts,
        [_by_year(2003, "deaths_30d", 3500)],
        "most of the count's fall to the plateau came in the steep segment",
    ),
    (
        long_run._facts,
        [set_rows("longrun_segments", {"measure": "count", "start": 2013}, "low", 0.001)],
        "plateau flat as a count",
    ),
    (
        long_run._facts,
        [
            set_rows(
                "longrun_series",
                {"measure": "count", "year": last},
                "observed",
                lambda row: row.observed + 1,
            )
        ],
        "the table's counts are the annual counts",
    ),
    (
        long_run._facts,
        [_refit("count", "deaths_24h", "breaks", "2003")],
        "the count on deaths within 24 hours: same turning points",
    ),
    (
        long_run._facts,
        [_by_year(2016, "deaths_30d", 1650)],
        "outside the pandemic years no year since the count's last turning point has had fewer",
    ),
    (
        long_run._facts,
        [_by_year(1993, "deaths_30d", 5500)],
        "deaths fell by about three quarters from the first year to the count's last turning point",
    ),
    # Per tonne of fuel the last two years lie above the trend, and how far depends on where the
    # trend starts and on the kilometres a tonne stands for.
    (
        long_run._facts,
        [set_rows("longrun_segments", {"measure": "road_fuel", "start": 2011}, "high", 0.001)],
        "per fuel last segment falls",
    ),
    (
        long_run._facts,
        [_refit("road_fuel", "deaths_24h", "ratio", 0.99)],
        "per fuel on deaths within 24 hours: same turning points, last two years above the trend",
    ),
    (
        long_run._facts,
        [_refit("road_fuel", "start_2012", "ratio", 0.99)],
        "per fuel above trend in the last two years with the last segment a year either side",
    ),
    (
        long_run._facts,
        [
            _refit("road_fuel", start, "ratio", 1.12)
            for start in ("start_2010", "start_2012", "start_2013")
        ],
        "the per-fuel gaps of the last two years depend on where the trend starts",
    ),
    # "Usually", in the lead, holds for each of the last two years. With two of the twelve
    # projections read five years ahead moved onto their trend, 17 of the 24 readings are still as
    # far off, but only 7 of the 12 five years ahead.
    (
        long_run._facts,
        [
            set_rows(
                "longrun_projection_backtest",
                {
                    "measure": "road_fuel",
                    "horizon": 5,
                    "origin": lambda origin: origin.isin([2003, 2004]),
                },
                "ratio",
                1.0,
            )
        ],
        "the rebuilt per-fuel projections were usually as far off as each of the last two years",
    ),
    (
        long_run._facts,
        [
            set_rows(
                "longrun_projection_backtest", {"measure": "road_fuel"}, "outside_interval", False
            )
        ],
        "the per-fuel projection's ranges missed far more pre-pandemic readings at the last two "
        "years' horizons than a 95% range would",
    ),
    (
        long_run._facts,
        [set_rows("longrun_series", {"measure": "road_fuel", "year": last}, "ratio", 1.005)],
        "the measured roads' faster growth in km per tonne would close part of the last",
    ),
    (
        long_run._facts,
        [set_rows("longrun_km_panel", {"year": last}, "km_per_tonne", 1e3)],
        "interurban km per tonne grew, and faster after the fit than before",
    ),
    (
        long_run._facts,
        [_by_year(2020, "road_fuel_tonnes", 10**8)],
        "deaths and road fuel sales were both below their pre-pandemic level in both pandemic",
    ),
    # Fuel sales rose from 2020 to 2021 and stayed below those of 2019, which is what the page says.
    (
        long_run._facts,
        [_by_year(2021, "road_fuel_tonnes", 29_400_000)],
        "deaths and road fuel sales were both below their pre-pandemic level in both pandemic",
    ),
    (
        long_run._facts,
        [set_rows("longrun_series", {"measure": "count", "year": last}, "outside_interval", True)],
        "count below its range in the first pandemic year, the one year read against it, below "
        "the trend outside its range in the second, and inside its range from then on",
    ),
    # Per measured kilometre deaths stayed within their trend's range.
    (
        long_run._facts,
        [set_rows("longrun_km_check", {"measure": "per_km", "year": 2020}, "ratio", 1.2)],
        "per km on trend in the first pandemic year while kilometres fell",
    ),
    (
        long_run._facts,
        [
            set_rows(
                "longrun_km_check",
                {"measure": "per_km", "year": last},
                "range_low",
                lambda row: 0.9999 * row.ratio,
            )
        ],
        "counting only deaths on the measured roads keeps the last year inside its range",
    ),
    (
        long_run._facts,
        [
            set_rows(
                "risk_km_crosscheck",
                {"year": lambda year: year > 0},
                "comparable_with_year_before",
                False,
            )
        ],
        "DGT's kilometres have one step within one approach and one across a change of method",
    ),
    # The summary calls the last year's kilometres partly estimated, as the Ministry's current
    # edition does those of its own year.
    (
        long_run._facts,
        [("longrun_km_panel", lambda table: table[table.year < table.year.max()])],
        "the current edition of the measured kilometres ends in its own year",
    ),
    # Against 2019, deaths changed by less than an ordinary year's variation, either way.
    (
        long_run._facts,
        [
            set_rows(
                "risk_index",
                {"year": last, "outcome": "deaths_30d", "denominator": "count"},
                "ratio_high_yty",
                1.3,
            )
        ],
        "an ordinary year moves deaths about the same either way",
    ),
    (
        long_run._facts,
        [
            set_rows(
                "risk_index",
                {"year": last, "outcome": "deaths_30d", "denominator": "road_fuel"},
                "ratio_low_yty",
                1.01,
            )
        ],
        "per fuel within ordinary variation of its own base year",
    ),
    (
        long_run._facts,
        [set_rows("risk_dispersion", {"outcome": "deaths_30d"}, "dispersion_low", 1.2)],
        "admissions scatter more than Poisson chance allows, and deaths by an estimate above it "
        "whose interval includes chance alone",
    ),
    (
        long_run._facts,
        [set_rows("risk_dispersion", {"outcome": "hospitalised_30d"}, "dispersion_low", 0.9)],
        "admissions scatter more than Poisson chance allows, and deaths by an estimate above it "
        "whose interval includes chance alone",
    ),
    (
        long_run._facts,
        [
            set_rows(
                "risk_index",
                {"year": last, "outcome": "deaths_30d", "denominator": "road_fuel"},
                "ratio_low_yty",
                0.95,
            )
        ],
        "every interval of a change since the base year is wider than chance alone would make it",
    ),
    (
        long_run._facts,
        [_by_year(2025, "hospitalised_urban", 0)],
        "most of the extra admissions were on urban streets",
    ),
    # A step in one city's records is part of the fall in admissions, and of an ordinary year's
    # variation: without it the rise per resident is at the edge of that variation.
    (
        long_run._facts,
        [set_rows("risk_dispersion", {"outcome": "hospitalised_30d"}, "dispersion", 5.0)],
        "a step in one city's records is part of the yearly fall in the people admitted and of "
        "the scatter around it",
    ),
    (
        long_run._facts,
        [
            set_rows(
                "risk_index",
                {"year": last, "outcome": "hospitalised_30d", "denominator": "residents"},
                "ratio_to_base",
                1.2,
            )
        ],
        "the rise in the people admitted per resident is within ordinary variation as published, "
        "and at its edge without that step",
    ),
    # Conventional roads have several times the deaths per vehicle-kilometre of motorways.
    (
        long_run._facts,
        [
            set_rows(
                "road_class_risk",
                {"year": last, "road_class": "conventional"},
                "injury_crashes_per_bn_km",
                60.0,
            )
        ],
        "conventional roads have more crashes per km, more of them deadly, crashes the larger",
    ),
    # The deaths where the measured networks run through a town, in neither rate.
    (
        long_run._facts,
        [set_rows("road_class_risk", {"road_class": "motorway"}, "deaths_urban_crossings", 12.0)],
        "deaths on urban crossings lie almost all on conventional roads",
    ),
    (
        long_run._facts,
        [
            set_rows(
                "road_class_risk",
                {"year": last, "road_class": "conventional"},
                "deaths_per_bn_km_with_crossings",
                lambda row: 1.2 * row.deaths_per_bn_km,
            )
        ],
        "deaths on urban crossings lie almost all on conventional roads, and counting them would "
        "raise the road-type ratio a little in every year",
    ),
]


def _month(exposure: str, month: int, column: str, value: float) -> TableChange:
    rows = {"exposure": exposure, "month": month}
    return set_rows("season_month_effects", rows, column, value)


def _index(month: int, column: str, value: float) -> TableChange:
    return set_rows("season_profile", {"month": month}, column, value)


SEASONS: list[Case] = [
    # Deaths peak in summer, also per tonne of fuel.
    (
        seasons._facts,
        [_month("none", 9, "rate_ratio", 1.15)],
        "deaths are highest in July and next in August",
    ),
    (
        seasons._facts,
        [_month("road_fuel_tonnes", 8, "low", 0.99)],
        "July and August above the average month per tonne of fuel",
    ),
    (
        seasons._facts,
        [_month("road_fuel_tonnes", 7, "rate_ratio", 1.3)],
        "the summer excess smaller per tonne than",
    ),
    (
        seasons._facts,
        [_index(8, "road_fuel_tonnes", 99.0)],
        "more road fuel is sold in July and August than in the average month",
    ),
    (
        seasons._facts,
        [_index(7, "road_fuel_tonnes", 125.0)],
        "deaths above road fuel sold in July and August on the index",
    ),
    (
        seasons._facts,
        [
            set_rows(
                "season_month_windows",
                {"window": "without_2019", "exposure": "road_fuel_tonnes", "month": 7},
                "low",
                0.99,
            )
        ],
        "no month set apart but those loses its side when a pooled year is left out",
    ),
    # Some of the shortfalls, and none of the excesses, are unclear for the twelve comparisons.
    (
        seasons._facts,
        [
            set_rows(
                "season_month_effects",
                {"exposure": "road_fuel_tonnes", "month": lambda month: month.between(2, 5)},
                "p_holm",
                0.01,
            )
        ],
        "some of the shortfalls per tonne of fuel, and no excess, are unclear for the twelve",
    ),
    (
        seasons._facts,
        [_month("road_fuel_tonnes", 9, "p_holm", 0.06)],
        "some of the shortfalls per tonne of fuel, and no excess, are unclear for the twelve",
    ),
    (
        seasons._facts,
        [
            set_rows(
                "season_month_effects",
                {"exposure": "road_fuel_tonnes", "month": lambda month: month.between(2, 5)},
                "high",
                1.01,
            )
        ],
        "months below the average month per tonne of fuel",
    ),
    # The measures of traffic disagree about February, July and August.
    (
        seasons._facts,
        [_index(8, "toll_intensity", 125.0)],
        "road fuel sold peaks in July, petrol and toll traffic in August",
    ),
    (
        seasons._facts,
        [_index(2, "toll_intensity", 100.0)],
        "February's shortfall per tonne: barely there against petrol, gone against toll",
    ),
    (
        seasons._facts,
        [_index(8, "petrol_tonnes", 119.0)],
        "August's excess per tonne of fuel is gone against petrol sold",
    ),
    (
        seasons._facts,
        [_index(8, "toll_intensity", 113.0)],
        "August's excess per tonne of fuel is a shortfall against toll traffic",
    ),
    (
        seasons._facts,
        [_index(9, "toll_intensity", 115.0)],
        "the summer months the lead calls disputed are the months above the average month",
    ),
    (
        seasons._facts,
        [_index(5, "toll_intensity", lambda may: may.deaths_all / 0.9)],
        "against toll traffic, and no other measure, May and September keep their side by less",
    ),
    (
        seasons._facts,
        [_index(3, "toll_intensity", 100.0)],
        "toll traffic alone disagrees about March and July",
    ),
    (
        seasons._facts,
        [_index(7, "toll_intensity", 120.0)],
        "deaths above toll traffic in neither summer month",
    ),
    # The notes: the index of deaths and the per-day model differ by the length of the month, most
    # in February, and per tonne of fuel they agree.
    (
        seasons._facts,
        [_month("none", 2, "rate_ratio", 0.85)],
        "the index of deaths is furthest from the per-day model in February and 1 to 2 points off",
    ),
    (
        seasons._facts,
        [_month("none", 10, "rate_ratio", lambda october: october.rate_ratio + 0.05)],
        "the index of deaths is furthest from the per-day model in February and 1 to 2 points off",
    ),
    (
        seasons._facts,
        [_month("none", 10, "rate_ratio", lambda october: october.rate_ratio + 0.005)],
        "divided by the length of the month, the index of deaths is within 1 point of the per-day",
    ),
    (
        seasons._facts,
        [_month("road_fuel_tonnes", 10, "rate_ratio", lambda october: october.rate_ratio + 0.02)],
        "per tonne of fuel the index and the model agree to within 1 point",
    ),
    # What a tonne of fuel stood for changed in the lockdown, and whether deaths per kilometre
    # fell cannot be told, on any baseline.
    (
        seasons._facts,
        [set_rows("season_lockdown", {"month": 4}, "diesel_tonnes_change", -0.7)],
        "diesel fell less than road fuel, and road fuel less than petrol, in April",
    ),
    (
        seasons._facts,
        [
            set_rows(
                "season_lockdown_baselines",
                {"published": False},
                "deaths_per_road_fuel_tonnes_change",
                0.1,
            )
        ],
        "every other baseline gives a fall per tonne, each interval including no change",
    ),
]


def _july(year: int, column: str, value: float) -> TableChange:
    rows = {"design": "weighted", "year": year}
    return set_rows("q8_points_calendar_placebo", rows, column, value)


def _calibrated(measure: str, column: str, value: float) -> TableChange:
    rows = {"design": "weighted", "measure": measure}
    return set_rows("q8_points_calibration", rows, column, value)


POINTS: list[Case] = [
    # Deaths fell around the change under every trend tried, and from every window start.
    (
        policy._facts,
        [set_rows("q8_points_transitions", {"year": 2006}, "twelve_month_ratio", 0.01)],
        "deaths fell across the July of the change",
    ),
    (
        policy._facts,
        [set_rows("q8_points_pretrends", {"form": "shift_bend"}, "level_shift", 0.05)],
        "both best forms drop",
    ),
    (
        policy._facts,
        [set_rows("q8_points_window_starts", {"start_year": 1995}, "level_change", 0.01)],
        "every window start gives a step down",
    ),
    (
        policy._facts,
        [_calibrated("step", "calibrated_high", 0.01)],
        "the calibrated step interval lies below zero",
    ),
    # Whether the fall lasted is open.
    (
        policy._facts,
        [_calibrated("mean", "calibrated_high", -0.01)],
        "the calibrated 17-month interval includes no change",
    ),
    (
        policy._facts,
        [set_rows("q8_points_pretrends", {"form": "bend"}, "delta_qaic", 8.0)],
        "a form under which the fall wears off is within seven QAIC points",
    ),
    # How sure the step is: under two of the six trends its interval includes zero.
    (
        policy._facts,
        [set_rows("q8_points_pretrends", {"form": "two_bends"}, "level_high", 0.01)],
        "the step's interval includes zero under the bend and the curve and under no other trend",
    ),
    (
        policy._facts,
        [set_rows("q8_points_pretrends", {"form": "curve"}, "level_high", -0.01)],
        "the step's interval includes zero under the bend and the curve and under no other trend",
    ),
    (
        policy._facts,
        [set_rows("q8_points_pretrends", {"form": "bend"}, "delta_qaic", 0.5)],
        "the bend fits less well than the best two forms",
    ),
    # July 2006 has the largest step of the Julys, but not the largest 17-month fall: the ranks
    # and the estimates both say so.
    (
        policy._facts,
        [_july(2016, "level_change", -0.12)],
        "the true July has the largest step of the July placebos",
    ),
    (
        policy._facts,
        [_july(2016, "mean_change", -0.085)],
        "the true July's 17-month fall is the second largest",
    ),
    (
        policy._facts,
        [_july(2006, "mean_rank", 1)],
        "the true July's 17-month fall is the second largest",
    ),
    # Falls and rises as large follow other Julys, named with their signs.
    (
        policy._facts,
        [_july(2016, "mean_change", -0.05)],
        "other Julys were followed by 17-month falls and rises as large or nearly so",
    ),
    (
        policy._facts,
        [_july(2014, "mean_change", 0.05)],
        "other Julys were followed by 17-month falls and rises as large or nearly so",
    ),
    (
        policy._facts,
        [_july(2016, "high", -0.01)],
        "of the other Julys' steps, only the next largest has an interval that excludes zero",
    ),
    (
        policy._facts,
        [_july(2004, "high", 0.01)],
        "of the other Julys' steps, only the next largest has an interval that excludes zero",
    ),
    (
        policy._facts,
        [_calibrated("step", "n_excluding_zero", 2)],
        "of the other Julys' steps, only the next largest has an interval that excludes zero",
    ),
    *[
        (
            policy._facts,
            [change],
            "of the other Julys' 17-month averages, the intervals of the largest fall and of the "
            "two largest rises exclude zero, and no other",
        )
        for change in (
            _july(2016, "mean_high", -0.01),
            _july(2014, "mean_low", -0.01),
            _july(2002, "mean_low", 0.001),
            _calibrated("mean", "n_excluding_zero", 2),
        )
    ],
    (
        policy._facts,
        [_calibrated("mean", "expected_excluding_zero", 1.4)],
        "as many intervals are expected to exclude zero by chance for the step as for the average",
    ),
    (policy._facts, [_july(2006, "level_change", -0.9)], "its step is"),
    (
        policy._facts,
        [_july(2006, "n_fits", 25)],
        "rank 1 of the July placebos falls short of conventional significance",
    ),
]


def _to_cars(group: str, measure: str, period: str, column: str, value: float) -> TableChange:
    rows = {"group": group, "measure": measure, "period": period}
    return set_rows("q6_ratios_by_year", rows, column, value)


def _all_years(group: str, measure: str, column: str, value: object) -> TableChange:
    rows = {"group": group, "measure": measure, "pooled": True}
    return set_rows("q6_ratios_by_year", rows, column, value)


def _own_kilometres(group: str, year: int, column: str, value: float) -> TableChange:
    """A ratio to cars of involvement in fatal crashes on that year's own kilometres."""
    rows = {"group": group, "measure": "fatal_involvement", "year": year}
    return set_rows("q6_ratios_by_exercise", rows, column, value)


def _vehicle(group: str, column: str, value: object) -> TableChange:
    return set_rows("q6_summary_2022", {"group": group}, column, value)


def _killed(group: str, column: str, value: object) -> TableChange:
    rows = {"group": group, "measure": "occupant_deaths"}
    return set_rows("q6_rates_2022", rows, column, value)


# The buses' kilometres, and the rate and the ratio to cars over them, were each kilometre counted
# once for every one of ten people aboard.
TEN_ABOARD: dict[str, TableChange] = {
    "kilometres": _killed("bus", "vehicle_km", lambda rows: rows.vehicle_km * 10),
    "rate": _killed("bus", "per_billion_km", lambda rows: rows.per_billion_km / 10),
    "ratio": _all_years(
        "bus", "occupant_deaths", "ratio_per_bn_km", lambda rows: rows.ratio_per_bn_km / 10
    ),
}


VEHICLES: list[Case] = [
    # The summary gives a heavy truck's weight from the table's label.
    (
        vehicles._facts,
        [_vehicle("heavy_truck", "label", "Heavy trucks")],
        "the heavy-truck label names its weight class",
    ),
    # Heavy trucks against cars: per vehicle and per kilometre, the year compared the highest.
    (
        vehicles._facts,
        [_vehicle("heavy_truck", "fatal_involvement_per_100k_vehicles", 5.0)],
        "heavy trucks exceed cars both ways, by less per kilometre",
    ),
    (
        vehicles._facts,
        [_vehicle("heavy_truck", "km_per_vehicle", 9000.0)],
        "a heavy truck is driven further than a car",
    ),
    (
        vehicles._facts,
        [_to_cars("heavy_truck", "fatal_involvement", "2021", "ratio_per_bn_km", 9.0)],
        "the year compared here gave heavy trucks their highest ratios to cars",
    ),
    (
        vehicles._facts,
        [_to_cars("heavy_truck", "fatal_involvement", "2021", "ratio_per_100k_vehicles", 12.0)],
        "the year compared here gave heavy trucks their highest ratios to cars",
    ),
    (
        vehicles._facts,
        [_all_years("heavy_truck", "fatal_involvement", "ratio_per_100k_vehicles", 10.9)],
        "heavy trucks' ratios to cars are higher in the year compared here than pooled",
    ),
    # The heavy truck's fatal share against a car's: higher in another year, higher over the years
    # together, and over them not twice a car's.
    *(
        (
            vehicles._facts,
            [change],
            "the heavy truck's fatal share against a car's is highest in the year compared here",
        )
        for change in (
            _to_cars("heavy_truck", "injury_involvement", "2021", "ratio_per_bn_km", 0.1),
            _all_years("heavy_truck", "injury_involvement", "ratio_per_bn_km", 0.3),
            _all_years("heavy_truck", "injury_involvement", "ratio_per_bn_km", 1.2),
        )
    ),
    (
        vehicles._facts,
        [_all_years("heavy_truck", "fatal_involvement", "ratio_per_bn_km_low", 0.99)],
        "pooled over the years, heavy trucks still exceed cars both ways",
    ),
    (
        vehicles._facts,
        [_all_years("heavy_truck", "occupant_deaths", "ratio_per_bn_km_high", 1.1)],
        "heavy trucks' own occupants killed per km: below cars' over the years",
    ),
    # Occupants killed: the note on the buses' few crashes, and what a year's intervals allow for.
    (
        vehicles._facts,
        [_killed("bus", "most_killed_in_one_crash", 6)],
        "more than half the bus occupants killed in the year compared here died in one crash",
    ),
    (
        vehicles._facts,
        [_killed("moped", "most_killed_in_one_crash", 20)],
        "more than half the bus occupants killed in the year compared here died in one crash",
    ),
    # The deaths are over the vehicles' kilometres, not over those their occupants travelled.
    # Counted per person in both tables alike, only the fleet's kilometres tell them apart.
    (
        vehicles._facts,
        list(TEN_ABOARD.values()),
        "are per kilometre driven by the vehicles, the fleet times its mean",
    ),
    (
        vehicles._facts,
        [TEN_ABOARD["rate"]],
        "are per kilometre driven by the vehicles, the fleet times its mean",
    ),
    (
        vehicles._facts,
        [TEN_ABOARD["ratio"]],
        "are per kilometre driven by the vehicles, the fleet times its mean",
    ),
    (
        vehicles._facts,
        [_all_years("bus", "occupant_deaths", "ratio_per_bn_km_high", 0.99)],
        "cannot put buses and cars in order",
    ),
    (
        vehicles._facts,
        [_to_cars("bus", "occupant_deaths", "2022", "dispersion", 1.0)],
        "those of occupant deaths are widened for the crashes that killed several",
    ),
    (
        vehicles._facts,
        [_to_cars("bus", "fatal_involvement", "2022", "ratio_per_bn_km_high", 9.0)],
        "a year's intervals of involvement take each vehicle as independent",
    ),
    # Motorcycles: driven less, so further ahead per kilometre; less so on another method's.
    (
        vehicles._facts,
        [_vehicle("motorcycle", "km_per_vehicle", 90000.0)],
        "a motorcycle is driven less than a car, and its ratio rises per kilometre",
    ),
    (
        vehicles._facts,
        [_own_kilometres("motorcycle", 2025, "ratio_per_bn_km", 11.0)],
        "the exercises made by another method give motorcycles more kilometres per car kilometre",
    ),
    # The heading of that section gives the lowest and the highest of the four years' ratios.
    (
        vehicles._facts,
        [
            _own_kilometres("motorcycle", year, "ratio_per_bn_km", 9.6 + (year == 2022) / 2)
            for year in (2022, 2023, 2024, 2025)
        ],
        "are two different whole numbers",
    ),
    (
        vehicles._facts,
        [
            set_rows(
                "q6_km_by_age_2022",
                {"group": "bus", "age_band": lambda band: ~band.str.startswith(("15", "20"))},
                column,
                0,
            )
            for column in ("n_vehicles", "vehicle_km")
        ],
        "mopeds have the oldest fleet and the largest share of kilometres in old vehicles",
    ),
]


def _speed(road_type: str, column: str, value: object) -> TableChange:
    return set_rows("speed_severity_pooled", {"road_type": road_type}, column, value)


def _trend(zone: str, factor: str, column: str, value: float) -> TableChange:
    return set_rows("factor_trends", {"zone": zone, "factor": factor}, column, value)


def _share_recorded(zone: str, factor: str, year: int, share: float) -> TableChange:
    return set_rows("factor_shares", {"zone": zone, "factor": factor, "year": year}, "share", share)


FACTORS: list[Case] = [
    # More deaths per crash where speed is recorded; a weighted summary of about two.
    (
        factors._facts,
        [_speed("adjusted", "ratio_low", 0.9)],
        "the adjusted ratio's interval excludes no difference",
    ),
    (
        factors._facts,
        [_speed("adjusted", "crude_ratio", 1.5)],
        "the adjusted ratio is above one and below the crude one",
    ),
    (factors._facts, [_speed("adjusted", "rate_ratio", 1.7)], "the adjusted ratio is about two"),
    (
        factors._facts,
        [_speed("adjusted", "heterogeneity_p", 0.01)],
        "the road-type ratios differ by more than chance",
    ),
    # Recorded alcohol rose; interurban recorded speed was flat, then fell (the findings' cases).
    (
        factors._facts,
        [
            set_rows(
                "factor_shares",
                {"zone": "interurban", "factor": "Alcohol"},
                "share",
                lambda rows: 0.08 * 0.99 ** (rows.year - rows.year.min()),
            )
        ],
        "recorded alcohol rose on interurban roads across the whole series",
    ),
    (
        factors._facts,
        [
            set_rows(
                "factor_shares",
                {"zone": "urban", "factor": "Alcohol", "segment": 1},
                "share",
                lambda rows: 0.03 * 0.99 ** (rows.year - rows.year.min()),
            )
        ],
        "urban alcohol rose after its break",
    ),
    # Interurban alcohol's two largest rises fall in the years a series on urban streets broke.
    (
        factors._facts,
        [_share_recorded("interurban", "Alcohol", 2020, 0.0855)],
        "interurban alcohol's two largest one-year rises came in the years a series on urban",
    ),
    # The figure's description: manoeuvres level off, over every year after their largest rise.
    (
        factors._facts,
        [_share_recorded("interurban", "Illegal manoeuvres", 2020, 0.31)],
        "interurban manoeuvres level off after their largest rise",
    ),
    # Each stated change goes the way of its run's trend, whether or not an interval is read.
    (
        factors._facts,
        [_trend("interurban", "Illegal manoeuvres", "trend_change", -0.1)],
        "every rise the page states is that of the run's trend",
    ),
    (
        factors._facts,
        [_trend("urban", "Illegal manoeuvres", "trend_change", 0.1)],
        "every fall the page states is that of the run's trend",
    ),
    # Urban distraction fell in the step year too; with 2016 in the same run it would have a trend.
    (
        factors._facts,
        [
            set_rows(
                "factor_shares",
                {"zone": "urban", "factor": "Distraction or inattention", "year": 2016},
                "share",
                0.19,
            )
        ],
        "the urban falls of that year in a run long enough for a trend are among them",
    ),
    # No interval is read where neighbouring years go together, and nowhere else is one withheld.
    *(
        (
            factors._facts,
            [_trend(zone, factor, "residual_lag1", lag1)],
            "of those trends, neighbouring years go together in illegal manoeuvres on both kinds "
            "of road and in interurban speed, and in no other",
        )
        for zone, factor, lag1 in (
            ("interurban", "Alcohol", 0.3),
            ("interurban", "Inappropriate speed", 0.1),
        )
    ),
    *(
        (
            factors._facts,
            [_trend(zone, factor, column, value)],
            "every other rise's interval lies wholly above zero, every other fall's wholly below",
        )
        for zone, factor, column, value in (
            ("interurban", "Alcohol", "trend_low", -0.1),
            ("urban", "Inappropriate speed", "trend_high", 0.1),
        )
    ),
    # The margin that makes the four readings hold were the years to go together.
    (
        factors._facts,
        [_trend("all", "Inappropriate speed", "trend_low", -0.45)],
        "each of those intervals would still exclude zero at twice the width",
    ),
    (
        factors._facts,
        [_trend("urban", "Alcohol", "pearson_dispersion", 1.5)],
        "the shares vary around their trends by more than chance",
    ),
    # The page says the crash series shows no jump where the driver tables' speed status does.
    (
        factors._facts,
        [
            set_rows(
                "factor_shares",
                {
                    "zone": "urban",
                    "factor": "Inappropriate speed",
                    "year": lambda year: year < 2016,
                },
                "share",
                lambda rows: rows.share * 0.7,
            ),
            _trend("urban", "Inappropriate speed", "first_year", 2016),
        ],
        "the crash series with speed recorded has no break",
    ),
    # The driver tables cannot show a trend in speeding: the share of drivers with no speed status
    # jumps in the year of the urban breaks, to about half, and stays there.
    (
        factors._facts,
        [
            set_rows(
                "q9_infraction_shares",
                {"zone": "all"},
                "share_unknown",
                lambda rows: rows.share_unknown.where(rows.year < 2018, 0.2),
            )
        ],
        "the unknown speed status jumps and stays near half",
    ),
    (
        factors._facts,
        [set_rows("q9_infraction_shares", {"zone": "all", "year": 2016}, "share_unknown", 0.2)],
        "the driver tables' unknown speed status jumps in the year of the urban breaks",
    ),
]


def _term(predictor: str, level: str, column: str, value: float) -> TableChange:
    rows = {"outcome": "fatal", "predictor": predictor, "level": level}
    return set_rows("q3_model_coefficients", rows, column, value)


def _place(zone: str, column: str, value: float, **more: object) -> TableChange:
    rows = {"outcome": "fatal", "zone": zone, **more}
    return set_rows("q3_location_contrasts", rows, column, value)


def _adverse(variant: str, level: str, column: str, value: float) -> TableChange:
    rows = {"outcome": "fatal", "variant": variant, "level": level}
    return set_rows("q3_adverse_conditions", rows, column, value)


def _regime(regime: str, level: str, column: str, value: object) -> TableChange:
    rows = {"outcome": "fatal", "regime": regime, "level": level}
    return set_rows("q3_regime_sensitivity", rows, column, value)


def _as_recorded_first(frame: pd.DataFrame) -> pd.DataFrame:
    """The location contrasts with the rows that read the Catalan fields as recorded on top."""
    recorded = frame.catalan_fields_read.astype(bool)
    return pd.concat([frame[recorded], frame[~recorded]], ignore_index=True)


SEVERITY: list[Case] = [
    # Crash type and location go most strongly with a death, far more than weather or light: an
    # unlit road as far from 1 as half the conventional road's interval, above 1 or below it.
    *(
        (
            severity._facts,
            [_term("lighting", "dark, no lighting", column, value)],
            "the two crash types and the place in the lead go with a death far more strongly than "
            "any weather, road surface or light",
        )
        for column, value in (("or_high", 2.2), ("or_low", 0.45))
    ),
    (
        severity._facts,
        [_term("junction", "at a junction", "odds_ratio", 0.11)],
        "outside zone and road type the two strongest terms are the same two crash types",
    ),
    # The notes name the last row of their table as the one that reads the Catalan fields.
    (
        severity._facts,
        [("q3_location_sensitivity", _as_recorded_first)],
        "the last specification the notes' table shows reads the Catalan fields as recorded, and "
        "no other does",
    ),
    # Which records hold the crashes of the two zones that move most without them.
    (
        severity._facts,
        [_regime("catalonia", "urban crossing", "crashes_without", lambda r: 7 * r.crashes // 10)],
        "the largest move without Catalonia is the urban-crossing zone, most of whose crashes are "
        "Catalan",
    ),
    (
        severity._facts,
        [
            _regime(
                "madrid_city_2016_2018",
                "urban motorway or dual carriageway",
                "crashes_without",
                lambda rows: rows.crashes_without + 1,
            )
        ],
        "Madrid city's records give the urban-motorway zone in their early years and almost never "
        "after, and hold most of its crashes",
    ),
    (
        severity._facts,
        [_place("urban crossing", "or_low", 0.9)],
        "a conventional road through a town goes with higher odds than an urban street",
    ),
    (
        severity._facts,
        [
            set_rows(
                "q3_location_sensitivity",
                {
                    "outcome": "fatal",
                    "specification": "missing_folded",
                    "zone": "interurban road",
                    "road": "conventional",
                },
                "odds_ratio",
                20.0,
            )
        ],
        "the other specifications that keep the outcome out agree on the conventional interurban",
    ),
    (
        severity._facts,
        [
            set_rows(
                "q3_zone_strata",
                {
                    "outcome": "fatal",
                    "stratum": "street",
                    "predictor": "crash_type",
                    "level": "head-on collision",
                },
                "or_high",
                9.0,
            )
        ],
        "on urban streets a head-on collision goes with a death less strongly than on interurban",
    ),
    (
        severity._facts,
        [set_rows("q3_level_ratios", {"stratum": "street"}, "ratio_low", 0.95)],
        "on urban streets alone a run-off goes with a death more strongly than a pedestrian",
    ),
    (
        severity._facts,
        [
            set_rows(
                "q3_level_ratios", {"stratum": "all zones", "outcome": "fatal"}, "ratio_high", 1.05
            )
        ],
        "over all zones a pedestrian struck goes with a death more strongly than a run-off",
    ),
    # Lower odds of a death on wet roads and at junctions, the Catalan flag read the other way.
    (
        severity._facts,
        [
            set_rows(
                "dgt_audit_junction_coding",
                {"catalan": True, "year": last},
                "junction_flag_inverted",
                False,
            )
        ],
        "the junction flag is no longer inverted in the Catalan provinces alone, from one year to",
    ),
    (
        severity._facts,
        [_term("junction", "at a junction", "or_high", 1.05)],
        "a junction goes with lower odds of a death",
    ),
    (
        severity._facts,
        [_adverse("full", "wet", "or_high", 1.05)],
        "a wet surface goes with lower odds of a death in the full model",
    ),
    (
        severity._facts,
        [_adverse("street", "at a junction", "or_high", 1.05)],
        "the junction association is present in every variant",
    ),
    (
        severity._facts,
        [_adverse("street", "wet", "or_high", 1.05)],
        "the wet-surface odds ratio is below 1 in every variant that has it",
    ),
    (
        severity._facts,
        [
            set_rows(
                "q3_junction_coding",
                {"region": "Catalonia", "year": 2019},
                "share_flagged_at",
                0.6,
            )
        ],
        "as published, the Catalan share coded at a junction jumps at the break",
    ),
    (
        severity._facts,
        [
            set_rows(
                "q3_junction_coding",
                {"region": "Catalonia", "year": last},
                "share_at_junction",
                0.7,
            )
        ],
        "corrected, the Catalan share at a junction is close to the rest of Spain's",
    ),
    (
        severity._facts,
        [
            set_rows(
                "q3_junction_sensitivity",
                {"outcome": "fatal", "treatment": "flip", "fit": "full"},
                "recoded",
                1,
            )
        ],
        "the model reads the flag the other way round in the inverted years alone",
    ),
    (
        severity._facts,
        [
            set_rows(
                "q3_junction_sensitivity",
                {"outcome": "fatal", "treatment": "as published", "fit": "full"},
                "odds_ratio",
                0.5,
            )
        ],
        "the flag as published gives the odds ratio closest to 1",
    ),
    (
        severity._facts,
        [set_rows("q3_calibration", {"decile": last, "outcome": "fatal"}, "observed", 0.5)],
        "overall and in the top tenth the fitted probabilities of both regressions are close",
    ),
]


def _catalan(dimension: str, label: str, column: str, value: float) -> TableChange:
    rows = {"dimension": dimension, "label": label}
    return set_rows("cat_fatal_share", rows, column, value)


CATALONIA: list[Case] = [
    # The province with the next lowest share of pedestrian crashes with one vehicle: every year low.
    (
        data._coding_breaks,
        [
            set_rows(
                "dgt_audit_detectors",
                {"province_name": "Sevilla", "year": 2016},
                "pedestrian_one_vehicle",
                lambda rows: rows.pedestrian_crashes,
            )
        ],
        "the province with the next lowest share has fewer such crashes with one vehicle in every",
    ),
    # The fatal share by zone, vehicle, light and junction.
    (
        regional._catalonia_facts,
        [_catalan("zone", "urban street", "share", 0.03)],
        "interurban crashes are almost three times as often fatal as urban ones",
    ),
    (
        regional._catalonia_facts,
        [_catalan("unit type involved", "pedestrian", "share", 0.9)],
        "crashes involving a heavy vehicle have the highest fatal share of any vehicle",
    ),
    (
        regional._catalonia_facts,
        [_catalan("unit type involved", "motorcycle", "ci_high", 0.9)],
        "crashes involving a motorcycle are less often fatal than average",
    ),
    (
        regional._catalonia_facts,
        [_catalan("lighting", "night, no street lighting", "share", 0.1)],
        "unlit night crashes are the most often fatal",
    ),
    # Most head-on collisions are on interurban roads, whose zone the crash type's share follows.
    (
        regional._catalonia_facts,
        [_catalan("head-on collision, by zone", "interurban road, head-on collision", "n", 1_500)],
        "most head-on collisions are on interurban roads, and on urban streets a test finds them",
    ),
    # The lighting's two street classes trade Barcelona city's streets from one year on, and
    # without them the order holds.
    (
        regional._catalonia_facts,
        [
            set_rows(
                "sev_condition_coding",
                {"check": severity_model.CITY_CODED_POOR},
                "crashes_coded_so",
                0,
            )
        ],
        "from one year on the file codes nearly every night crash on Barcelona city's lit streets",
    ),
    (
        regional._catalonia_facts,
        [_catalan("lighting", "night, adequate street lighting", "events", 900)],
        "without those streets adequately lit night crashes are still the least often fatal",
    ),
    (
        regional._catalonia_facts,
        [_catalan("intersection", "inside a junction", "ci_high", 0.3)],
        "crashes away from a junction are more often fatal than crashes inside one",
    ),
    # It rises with the posted speed limit up to a limit.
    (
        regional._catalonia_facts,
        [_catalan("posted speed limit", "posted 120 km/h", "events", 100)],
        "the fatal share is level, within chance, from one posted limit up",
    ),
    (
        regional._catalonia_facts,
        [_catalan("posted speed limit", "posted 60 km/h", "ci_high", 0.5)],
        "below that limit the fatal share rises with the limit",
    ),
    (
        regional._catalonia_facts,
        [_catalan("speed limit", "posted 10-30 km/h", "share", 0.3)],
        "the band of the figure that holds the limit below the level",
    ),
    # Fewest crashes in one year inside the period, most per resident in one province.
    (
        regional._catalonia_facts,
        [set_rows("cat_frequency", {"year": 2010, "zone": "urban"}, "crashes", 0)],
        "the yearly count falls to its lowest inside the period",
    ),
    (
        regional._catalonia_facts,
        [
            set_rows(
                "cat_per_resident_province_year",
                {"year": 2015, "demarcation": "Barcelona"},
                "crashes_fatal_or_serious_per_100k_residents",
                1e3,
            )
        ],
        "the same province has the highest rate per resident in every year",
    ),
    # What a 30-day count would change is taken from DGT's records of the years compared.
    (
        regional._catalonia_facts,
        [set_rows("cat_dgt_late_deaths", {"level": "urban street"}, "years", "2016-2025")],
        "the fatal shares under both definitions come from DGT's records of the years in which",
    ),
]


def _barcelona(table: str, dimension: str, level: str, column: str, value: object) -> TableChange:
    rows = {"dimension": dimension, "level": level}
    return set_rows(f"bcn_{table}_severity_share", rows, column, value)


def _trade_numbers(people: pd.DataFrame) -> pd.DataFrame:
    """The car drivers' and the motorcyclists' numbers of people, one for the other: the total,
    which the page checks against the records, stays the same."""
    road_users = people[people.dimension == "road user"].reset_index().set_index("level")
    car, motorcycle = (road_users["index"][f"{kind} driver"] for kind in ("car", "motorcycle"))
    people.loc[[car, motorcycle], "n"] = people.loc[[motorcycle, car], "n"].to_numpy()
    return people


BARCELONA: list[Case] = [
    # The shares are of the people whose outcome the police recorded.
    (
        regional._barcelona_facts,
        [_barcelona("person", "road user", "motorcycle driver", "n", lambda row: row.n + 1)],
        "the person shares leave out only people with no recorded outcome and natural deaths",
    ),
    (
        regional._barcelona_facts,
        [_barcelona("person", "road user", "motorcycle driver", "share", 0.9)],
        "pedestrians have the highest share of any road user",
    ),
    (
        regional._barcelona_facts,
        [("bcn_person_severity_share", _trade_numbers)],
        "car drivers are the largest group of road users in the person records",
    ),
    # The riders are set against car drivers, and motorcyclists, by a test of the numbers: the
    # moped riders' share is left as it was.
    (
        regional._barcelona_facts,
        [_barcelona("person", "road user", "moped driver", "events", 0)],
        "vehicle riders are more often seriously hurt than car drivers, by a test of each",
    ),
    (
        regional._barcelona_facts,
        [
            _barcelona("person", "road user", "personal mobility vehicle driver", "events", 31),
            _barcelona(
                "person",
                "road user",
                "personal mobility vehicle driver",
                "share",
                lambda row: row.events / row.n,
            ),
        ],
        "no test puts the share of cyclists, moped riders or personal mobility vehicle riders above",
    ),
    # A crash has one pedestrian cause at most, so the crashes with one can be counted.
    (
        regional._barcelona_facts,
        [_barcelona("crash", "pedestrian cause", "none recorded", "n", lambda row: row.n + 1)],
        "one contributing-factor and one pedestrian-cause status",
    ),
    (
        regional._barcelona_facts,
        [_barcelona("crash", "crash type", "head-on collision", "share", 0.5)],
        "among crash types with enough crashes, a pedestrian struck has the highest share",
    ),
    (
        regional._barcelona_facts,
        [_barcelona("crash", "crash type", "rear-end collision", "ci_high", 0.5)],
        "rear-end collisions are less often serious than the average crash",
    ),
]


def _scores(subset: object, column: str, value: float) -> TableChange:
    rows = {"subset": subset, "estimator": "model"}
    return set_rows("sev_rolling_scores", rows, column, value)


def _heavy_vehicle(base: str, column: str, value: float) -> TableChange:
    rows = {"input": "users", "level": "heavy_vehicle", "base": base}
    return set_rows("sev_contrasts", rows, column, value)


def _heavy_table(zone: str, column: str, value: float) -> TableChange:
    rows = {
        "subset": f"zone: {zone}",
        "estimator": "road_x_crash_x_heavy_table",
        "metric": "roc_auc_minus_model",
    }
    return set_rows("sev_comparison", rows, column, value)


def _sensitivity(variant: object, level: str, value: float, base: str = "interurban"):
    rows = {"variant": variant, "level": level, "base": base}
    return set_rows("sev_sensitivity", rows, "ratio", value)


def _nearest(level: str, column: str, value: float) -> TableChange:
    return set_rows("sev_nearest_crashes", {"level": level}, column, value)


def _additivity(zone: str, vulnerable: bool, units: str, column: str, value: float) -> TableChange:
    rows = {"zone": zone, "vulnerable_user": vulnerable, "units": units}
    return set_rows("sev_additivity", rows, column, value)


def _coding(check: str, column: str, value: object) -> TableChange:
    return set_rows("sev_condition_coding", {"check": check}, column, value)


def _owners(population: str, column: str, value: object, **more: object) -> TableChange:
    """The crashes left out for their owner field, or a province's of one period."""
    rows = {"population": population, "province": "all", "period": "all", **more}
    return set_rows("sev_population", rows, column, value)


CATALAN_MODEL: list[Case] = [
    # A heavy vehicle goes with about twice the fatal share, averaged over the crashes.
    (
        models._facts,
        [_heavy_vehicle(severity_model.AVERAGE_BASE, "ratio", 2.4)],
        "averaged over every fitted crash, a heavy vehicle goes with about twice the estimate",
    ),
    # The same average on each kind of road: its order, and clear of 1 on every one.
    *(
        (
            models._facts,
            [_heavy_vehicle(severity_model.AVERAGE_ZONE_BASES[zone], column, value)],
            "averaged over one kind of road, a heavy vehicle goes with a clearly higher estimate on",
        )
        for zone, column, value in (
            ("urban", "ratio", 1.7),
            ("interurban", "ratio_low", 0.9),
            ("through_town", "ratio_low", 0.9),
        )
    ),
    (
        models._facts,
        [
            _sensitivity(
                lambda variant: variant != "published",
                "heavy_vehicle",
                3.0,
                severity_model.AVERAGE_BASE,
            )
        ],
        "in every variant and in both periods' refits a heavy vehicle goes with about twice",
    ),
    (
        models._facts,
        [_sensitivity("published", "heavy_vehicle", 3.0)],
        "the sensitivity table starts from the published model",
    ),
    # The worked examples beside the crashes recorded like them, and what moves them.
    (
        models._facts,
        [_sensitivity(severity_model.OTHER_SPECIFICATION, "head_on", 3.0)],
        "under the other specification the ratios of a posted limit",
    ),
    (
        models._facts,
        [
            set_rows(
                "sev_sensitivity",
                {"variant": severity_model.OTHER_SPECIFICATION, "base": "interurban"},
                "base_probability",
                0.12,
            )
        ],
        "under the other specification the reference crash's share lies below its interval",
    ),
    (
        models._facts,
        [_sensitivity(models.KEPT_BY_NAME, "run_off_road", 1.2)],
        "with the left-out crashes kept by their road's name, the ratio of a car running off",
    ),
    (
        models._facts,
        [_nearest("head_on", "model_mean", 0.5)],
        "the model's mean lies outside the recorded interval for the crashes nearest the reference",
    ),
    (
        models._facts,
        [_nearest("reference", "model_mean", 0.32)],
        "the model's mean lies outside the recorded interval for the crashes nearest the reference",
    ),
    (
        models._facts,
        [_nearest("head_on", "fatal", 200)],
        "in the records, head-on collisions and single cars running off the road were less often",
    ),
    # Every ratio lies above that of the recorded shares but the urban street's: another below it,
    # the urban street's above it or below it beyond chance, and the reference put lower still.
    *(
        (
            models._facts,
            [_nearest(*change)],
            "every worked example's ratio lies above that of the recorded shares but the urban",
        )
        for change in (
            ("40_50", "fatal", 4),
            ("urban_street", "fatal", 3),
            ("urban_street", "fatal", 20),
            ("reference", "model_mean", 0.1),
        )
    ),
    # The five ratios that fall below their intervals with either set of terms: one that stays
    # inside, a sixth that leaves its own, and an urban street's that would print two figures.
    *(
        (
            models._facts,
            [_sensitivity(*change)],
            "with a term for collisions like the reference, the ratios of a head-on collision",
        )
        for change in (
            (severity_model.WITH_FRONT_SIDE_CARS, "pedestrian_struck", 1.4),
            (severity_model.WITH_FRONT_SIDE_CARS, "urban_street", 0.25),
            (severity_model.WITH_FRONT_SIDE_VEHICLES, "urban_street", 0.18),
            (severity_model.WITH_FRONT_SIDE_VEHICLES, "junction", 0.4),
        )
    ),
    (
        models._facts,
        [
            _sensitivity(
                severity_model.WITH_FRONT_SIDE_CARS,
                "heavy_vehicle",
                2.2,
                severity_model.AVERAGE_BASE,
            )
        ],
        "with such a term the ratio averaged over every fitted crash moves by less than a twentieth",
    ),
    (
        models._facts,
        [set_rows("sev_contrasts", {"level": "junction", "base": "urban"}, "ratio_low", 1.05)],
        "on an urban street the model finds no clear difference within a junction",
    ),
    (
        models._facts,
        [
            set_rows(
                "sev_stability",
                {"input": "users", "level": "heavy_vehicle", "subset": "2010-2016"},
                "ratio_low",
                0.9,
            )
        ],
        "of the worked examples, only running off the road is clear in one period alone",
    ),
    # A heavy vehicle beside the other road users, on urban streets.
    (
        models._facts,
        [_additivity("urban", True, "any", "ratio_low", 1.5)],
        "on urban streets a heavy vehicle goes with a far higher fatal share where a pedestrian",
    ),
    (
        models._facts,
        [_additivity("urban", False, "two or more", "ratio_low", 1.1)],
        "in urban crashes of two or more vehicles without such a road user, the fatal shares with",
    ),
    # How the file codes the inputs.
    (
        models._facts,
        [_coding(severity_model.RAIN_CODED_DRY, "fitted_coded_so", 0)],
        "from one year on the file codes most crashes in rain on interurban roads as on a dry",
    ),
    (
        models._facts,
        [_coding(severity_model.NIGHT_CODED_DAY, "fitted_fatal_coded_so", 0)],
        "neither rain coded as a dry surface nor the night coded as daylight is commoner or rarer",
    ),
    (
        models._facts,
        [_sensitivity(severity_model.WITHOUT_SURFACE_AND_LIGHTING, "junction", 0.9)],
        "without the road surface and the lighting, and with one road coding for every year, the",
    ),
    (
        models._facts,
        [set_rows("sev_road_coding", {"level": "heavy_vehicle"}, "ratio", 1.5)],
        "without the road surface and the lighting, and with one road coding for every year, the",
    ),
    (
        models._facts,
        [set_rows("sev_unspecified", {"input": severity_model.ANY_UNSPECIFIED}, "fatal", 1)],
        "hardly any fitted crash has a value read as a reference level",
    ),
    # On roads through towns, too few crashes to tell which ranks better.
    (
        models._facts,
        [
            set_rows(
                "sev_comparison",
                {"subset": "zone: through_town", "metric": "roc_auc_minus_model"},
                "low",
                0.01,
            )
        ],
        "on roads through towns the crashes are too few to tell whether the model or the table",
    ),
    # Over the table that also splits by heavy vehicle, a clear lead on interurban roads alone.
    *(
        (
            models._facts,
            [_heavy_table(zone, "high", value)],
            "within a kind of road the model ranks crashes better than the table that also splits by",
        )
        for zone, value in (("urban", -0.001), ("interurban", 0.001))
    ),
    # It matched the overall share and ranks crashes better than a table, but only moderately.
    (
        models._facts,
        [
            set_rows(
                "sev_rolling_scores",
                {
                    "subset": "2016-2023",
                    "estimator": lambda name: name.isin(["model", "model_without_province_option"]),
                },
                "roc_auc",
                0.85,
            )
        ],
        "the model ranks crashes only moderately well",
    ),
    (
        models._facts,
        [_scores("2016-2023", "mean_predicted", 0.2)],
        "the pooled estimates are calibrated on the nested test, within the project's rule",
    ),
    (
        models._facts,
        [_scores(lambda subset: subset.str.contains("-"), "calibration_slope", 0.7)],
        "the pooled estimates are calibrated on the nested test, within the project's rule",
    ),
    # Best of every zone it was scored on, the roads through towns among them.
    *(
        (
            models._facts,
            [_scores(zone, "roc_auc", score)],
            "the model ranks interurban crashes best, urban ones less well",
        )
        for zone, score in (("zone: interurban", 0.6), ("zone: through_town", 0.72))
    ),
    (
        models._facts,
        [
            set_rows(
                "sev_comparison",
                {
                    "subset": "2016-2023",
                    "estimator": "road_x_crash_table",
                    "metric": "roc_auc_minus_model",
                },
                "low",
                -0.06,
            )
        ],
        "the model's lead over the table is modest, below 0.05 in ROC-AUC even at the far end of "
        "its interval",
    ),
    # What the owner field says of the crashes left out: far commoner in the later years in every
    # province, a blank on fatal records and "other" on the rest.
    (
        models._facts,
        [_owners(models.EXCLUDED, "crashes", 125, province="Tarragona", period="2016-2023")],
        "the left-out crashes became far commoner in the test years, at least one and a half times "
        "as common in every province",
    ),
    *(
        (
            models._facts,
            [_owners(f"excluded: owner {owner}", "fatal", fatal)],
            "a blank owner is far commoner on fatal records and an owner recorded as other on "
            "non-fatal ones, each at least twice as common",
        )
        for owner, fatal in (("blank", 40), ("recorded as other", 231))
    ),
    # An estimate said to lie outside its interval is not printed at the interval's end.
    (
        models._facts,
        [
            _scores(
                "urban streets in the province of Barcelona outside the city",
                "observed_high",
                lambda rows: rows.mean_predicted - 1e-6,
            )
        ],
        "the estimates that lie outside their interval are printed apart from its ends",
    ),
    (
        models._facts,
        [_scores("zone: interurban", "roc_auc", 0.9)],
        "the pooled score is above every zone's",
    ),
    (
        models._facts,
        [set_rows("sev_calibration", {"estimator": "model", "group": last}, "positives", 1)],
        "the model separates the extremes better",
    ),
    (
        models._facts,
        [
            set_rows(
                "sev_comparison",
                {
                    "subset": "2016-2023",
                    "estimator": "boosted_trees",
                    "metric": "roc_auc_minus_model",
                },
                "high",
                0.05,
            )
        ],
        "the trees rank no more than slightly better",
    ),
    (
        models._facts,
        [
            set_rows(
                "sev_tests",
                {"experiment": lambda experiment: experiment.str.startswith("temporal")},
                "roc_auc",
                0.5,
            )
        ],
        "in every held-out test the model ranks the held-out crashes above the table",
    ),
    # The estimates matched the later years overall, but not in every province. Without a miss, the
    # check on what the left-out crashes explain of the misses fails first.
    (
        models._facts,
        [
            _scores(lambda subset: subset.str.contains(":"), "observed_low", 0.0),
            _scores(lambda subset: subset.str.contains(":"), "observed_high", 1.0),
        ],
        "with the left-out crashes scored under either network rule, the interurban misses fall",
    ),
]


def _per_km_18_29(table: str, column: str, value: float) -> TableChange:
    rows = {"group": "18-29"}
    if table == "risk_national_rates":
        rows["method"] = national.CENTRAL_METHOD
    else:
        rows["measure"] = "involved per km"
    return set_rows(table, rows, column, value)


def _once_involved(column: str, value: float) -> TableChange:
    return set_rows("risk_severity_and_licences", {"group": "75+"}, column, value)


HOME: list[Case] = [
    # Road deaths.
    (
        overview._deaths,
        [_by_year(2013, "deaths_30d", 2500)],
        "deaths fell by about three quarters to the steep fall's end",
    ),
    (
        overview._deaths,
        [set_rows("longrun_segments", {"measure": "count", "start": 2003}, "end", 2012)],
        "the steepest segment of the count ends where the last starts",
    ),
    (
        overview._deaths,
        [set_rows("longrun_segments", {"measure": "count", "start": 2003}, "high", 0.001)],
        "the count fell in the steepest segment",
    ),
    (
        overview._deaths,
        [_by_year(2025, "deaths_30d", 1500)],
        "outside the pandemic years no year since the steep fall ended has had fewer deaths, and "
        "the last year had more",
    ),
    # A single ordinary year in between with fewer deaths stops it too.
    (
        overview._deaths,
        [_by_year(2016, "deaths_30d", 1650)],
        "outside the pandemic years no year since the steep fall ended has had fewer deaths",
    ),
    (
        overview._deaths,
        [
            set_rows(
                "longrun_projection_sensitivity",
                {"measure": "count", "variant": "main"},
                "annual_change_low",
                0.002,
            )
        ],
        "the last segment refitted alone rises without a clear trend",
    ),
    # A refit that reached into the pandemic would not be the trend before it.
    (
        overview._deaths,
        [
            (
                "longrun_projection_sensitivity",
                lambda t: t[
                    ~(t.measure.eq("count") & t.variant.eq("main")) | t.year.gt(min(PANDEMIC_YEARS))
                ],
            )
        ],
        "the years refitted alone end before the pandemic",
    ),
    (
        overview._deaths,
        [set_rows("risk_frequency_severity", {"year": 2025}, "deaths_per_fuel_index", 101.0)],
        "deaths per tonne of road fuel fell, against their first year, to the last year of the",
    ),
    (
        overview._deaths,
        [("risk_frequency_severity", lambda t: t[t.year < 2025])],
        "deaths per tonne of road fuel fell, against their first year, to the last year of the",
    ),
    # Drivers.
    (
        overview._drivers,
        [_per_km_18_29("risk_national_rates", "involved_ratio_low", 1.9)],
        "the youngest drivers are involved more per km on every assumption",
    ),
    (
        overview._drivers,
        [_per_km_18_29("risk_national_ranges", "range_min", 1.1)],
        "the youngest drivers are involved more per km on every assumption",
    ),
    (
        overview._drivers,
        [_once_involved("killed_ratio_low", 1.9)],
        "drivers aged 75 and over die far more often once involved, clearly",
    ),
    (
        overview._drivers,
        [_once_involved("killed_ratio_same_sex_low", 1.9)],
        "and between drivers of the same sex",
    ),
    # Recorded speed.
    (
        overview._speed,
        [_speed("adjusted", "ratio_low", 0.9)],
        "more deaths per crash where speed is recorded, clearly",
    ),
    (
        overview._speed,
        [_speed("adjusted", "year", "2016-2022")],
        "the pooled ratios and the adjusted one cover the same years",
    ),
    (
        overview._speed,
        [_speed("motorway", "ratio_low", 0.9)],
        "every road type has more deaths per crash where speed is recorded",
    ),
    (
        overview._speed,
        [_speed("dual_carriageway", "ratio_low", 1.01)],
        "clearly on all but dual carriageways, whose interval reaches below one",
    ),
    (
        overview._speed,
        [_speed("other_interurban", "rate_ratio", 9.0)],
        "the lowest ratio is on dual carriageways and the highest on urban streets",
    ),
    (
        overview._speed,
        [_speed("adjusted", "rate_ratio", 1.0)],
        "the adjusted ratio lies between the road-type ratios",
    ),
    # Heavy vehicles in Catalonia.
    (
        overview._heavy_vehicles,
        [_heavy_vehicle(severity_model.AVERAGE_BASE, "ratio_low", 1.4)],
        "averaged over every fitted crash, a heavy vehicle goes with about twice the fatal share",
    ),
    (
        overview._heavy_vehicles,
        [_heavy_vehicle(severity_model.AVERAGE_BASE, "ratio", 2.4)],
        "averaged over every fitted crash, a heavy vehicle goes with about twice the fatal share",
    ),
]


def _audited(fields: object, column: str, value: object) -> TableChange:
    return set_rows("dgt_audit_regional", {"field": fields}, column, value)


def _some_single_carriageways(coding: pd.DataFrame) -> pd.DataFrame:
    """The Catalan records of a year before the switch with a tenth as many conventional roads
    coded as single carriageways as with a dual carriageway."""
    row = coding.region.eq("Catalonia") & coding.year.eq(coding.year.min())
    tenth = (0.1 * coding.road_type_5_dual_carriageway).round().astype(int)
    coding.loc[row, "road_type_6_single_carriageway"] = tenth[row]
    return coding


def _mostly_dual_carriageways(coding: pd.DataFrame) -> pd.DataFrame:
    """The rest of Spain's records of one year coding more of the conventional roads with a dual
    carriageway than as single carriageways."""
    row = coding.region.ne("Catalonia") & coding.year.eq(coding.year.min())
    coding.loc[row, "road_type_5_dual_carriageway"] = coding.road_type_6_single_carriageway + 1
    return coding


SOURCES: list[Case] = [
    # Provinces record some fields unevenly.
    (
        sources._audit,
        [_audited(lambda field: field.str.len() > 0, "comparable_across_provinces", False)],
        "some fields are recorded alike and some are not",
    ),
    (
        sources._audit,
        [
            _audited(
                lambda field: field.str.startswith("PRIORI_"), "comparable_across_provinces", True
            )
        ],
        "the right-of-way fields are not recorded alike across provinces",
    ),
    (
        sources._audit,
        [
            _audited(
                lambda field: field.str.startswith("PRIORI_"),
                "province_max_without_inverted_junction_years",
                0.0,
            )
        ],
        "without the inverted years the right-of-way fields are still recorded unevenly",
    ),
    # The towns covered move the crashes in towns of several regions.
    (
        sources._audit,
        [("dgt_audit_town_coverage", lambda towns: towns.assign(low_year=False))],
        "enough to move the crashes in towns of several regions",
    ),
    # Until the switch the Catalan records code almost every conventional road as one with a dual
    # carriageway, and the rest of Spain's most as single carriageways.
    (
        sources._audit,
        [("gen_coding_by_region", _some_single_carriageways)],
        "the Catalan records code almost every conventional road as one with a dual carriageway",
    ),
    (
        sources._audit,
        [("gen_coding_by_region", _mostly_dual_carriageways)],
        "the rest of Spain's records code most as single carriageways",
    ),
]

# How the Servei Català de Trànsit's file codes the road surface and the lighting, the last item of
# the methodology page's first list of coding breaks.
CONDITION_BREAK: list[Case] = [
    (
        data._condition_break,
        [_coding(severity_model.RAIN_CODED_DRY, "crashes_coded_so", 0)],
        "from one year on the Catalan file codes most interurban crashes in rain as on a dry",
    ),
    (
        data._condition_break,
        [_coding(severity_model.RAIN_CODED_DRY, "crashes_coded_so", lambda rows: rows.crashes)],
        "from one year on the Catalan file codes most interurban crashes in rain as on a dry",
    ),
    (
        data._condition_break,
        [_coding(severity_model.CITY_CODED_POOR, "crashes_coded_so", 0)],
        "from one year on it codes nearly every night crash on Barcelona city's lit streets as",
    ),
    (
        data._condition_break,
        [
            set_rows(
                "sev_condition_coding",
                {"check": severity_model.CITY_CODED_POOR, "year": last},
                "crashes_coded_so",
                0,
            )
        ],
        "from one year on it codes nearly every night crash on Barcelona city's lit streets as",
    ),
    (
        data._condition_break,
        [
            set_rows(
                "sev_condition_coding",
                {"check": severity_model.NIGHT_CODED_DAY, "year": last},
                "crashes_coded_so",
                0,
            )
        ],
        "in every year it codes some crashes between 01:00 and 04:59 as in daylight",
    ),
]

HEADLINES = [
    *LONG_RUN,
    *SEASONS,
    *POINTS,
    *VEHICLES,
    *FACTORS,
    *SEVERITY,
    *CATALONIA,
    *BARCELONA,
    *CATALAN_MODEL,
    *HOME,
    *SOURCES,
    *CONDITION_BREAK,
]


@pytest.mark.skipif(
    not all(
        (TABLES_DIR / f"{table}.csv").exists()
        for _, changes, _ in HEADLINES
        for table, _ in changes
    ),
    reason="run the pipeline first (`python scripts/analyse.py all` and the steps before it)",
)
@pytest.mark.parametrize("section, changes, claim", HEADLINES, ids=names(HEADLINES))
def test_a_headline_claim_stops_its_page_when_its_table_no_longer_holds_it(
    mutate: Callable[[str, Change], None],
    section: Callable[[], object],
    changes: list[TableChange],
    claim: str,
) -> None:
    assert claim in why_stopped(mutate, section, changes)


def test_the_home_page_calls_only_the_first_year_s_deaths_an_estimate(monkeypatch) -> None:
    # The first year's deaths after the first 24 hours were estimated by DGT, and the sentence says
    # so of that year alone: the count at the end of the steep fall is a count.
    claim = "the first year's deaths are DGT's estimate and the steep fall's end is counted"
    first = int(_table("risk_annual_panel").year.min())
    count = _table("longrun_segments").query("measure == 'count'")
    steep_end = int(count.loc[count.annual_change.idxmin(), "end"])
    assert first < overview.DEATHS_30D_COUNTED_FROM <= steep_end
    for counted_from in (first, steep_end + 1):
        monkeypatch.setattr(overview, "DEATHS_30D_COUNTED_FROM", counted_from)
        with pytest.raises(ValueError, match=claim):
            overview._deaths()


def test_the_home_page_checks_the_motorcycles_ratio_it_prints(monkeypatch) -> None:
    # The vehicles page's own check, on every year, stops the build before the home page's: the
    # home page reads that page's facts, so its check is driven through them.
    f = vehicles._facts()
    monkeypatch.setattr(
        overview, "_vehicle_facts", lambda: SimpleNamespace(**{**vars(f), "bike_per_km": 4.9})
    )
    with pytest.raises(ValueError, match="motorcycles are in fatal crashes far more often per km"):
        overview._vehicles()
