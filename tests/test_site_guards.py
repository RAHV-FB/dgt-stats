"""The build stops when a result table no longer supports a statement the page checks against it.

Each test changes one result table in memory, as the page reads it, and builds the section that
describes it: either the section's check stops the build, or the sentence follows the table. No
file is written. The sentences are the methodology page's on the checks on the data, the rates and
their denominators, the speed report, the long-run trends, the drivers of unrecorded age, the
fields the missing-values figure leaves out and Barcelona's records against DGT's, and the sources
page's on unrecorded fields in DGT's records.
"""

from __future__ import annotations

import html
import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dgt_stats import risk_trends, summaries
from dgt_stats.paths import FIGURES_DIR, TABLES_DIR
from dgt_stats.site import (
    components,
    data,
    drivers,
    factors,
    long_run,
    regional,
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


@pytest.fixture
def mutate(monkeypatch: pytest.MonkeyPatch) -> Callable[[str, Change], None]:
    """Change a result table as the pages read it, in memory only."""
    original = pd.read_csv
    changes: dict[str, Change] = {}

    def read_csv(path: object, *args: object, **kwargs: object) -> pd.DataFrame:
        frame = original(path, *args, **kwargs)
        name = Path(path).stem if isinstance(path, (str, Path)) else ""
        return changes[name](frame.copy()) if name in changes else frame

    monkeypatch.setattr(pd, "read_csv", read_csv)
    return changes.__setitem__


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
    assert f"deaths per year with the yearbook ({years('row_count')})" in text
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
    """The long-run page reads a projected year as outside its range only one year ahead, the one
    horizon at which ranges built the same way held before the pandemic. Tables in which the ranges
    held further ahead, or the per-fuel years outside their range fell within that horizon, stop
    the build instead of printing that reading."""
    page = _text(long_run.page_long_run(captions))
    assert "So a year is read against its range only one year ahead" in page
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
    assert "a gap larger than any of the 15 projections rebuilt before 2020 left one year" in page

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
    one: in the first of those years both are below. The sentence takes both years from the table,
    and a table in which both stand above their trends from the first year, or in which one falls
    below its trend after the fuel ratio's highest year, stops the build."""
    page = _text(long_run.page_long_run(captions))
    assert "in every year from 2021, and both stand above their trends from 2022:" in page

    def set_ratios(ratios: dict[tuple[str, int], float]) -> Change:
        def change(check: pd.DataFrame) -> pd.DataFrame:
            check = check.copy()
            for (measure, year), value in ratios.items():
                check.loc[(check.measure == measure) & (check.year == year), "ratio"] = value
            return check

        return change

    # Per measured kilometre below its trend in 2022 as well: both stand above theirs from 2023.
    mutate("longrun_km_check", set_ratios({("per_fuel", 2022): 1.02, ("per_km", 2022): 0.99}))
    page = _text(long_run.page_long_run(captions))
    assert "in every year from 2021, and both stand above their trends from 2023:" in page
    # Both above their trends from the first year the fuel ratio is the higher.
    mutate("longrun_km_check", set_ratios({("per_fuel", 2021): 1.03, ("per_km", 2021): 1.01}))
    with pytest.raises(ValueError, match="both stand above their trends in every year"):
        long_run.page_long_run(captions)
    # Per measured kilometre below its trend after the fuel ratio's highest year.
    mutate("longrun_km_check", set_ratios({("per_km", 2024): 0.99}))
    with pytest.raises(ValueError, match="both stand above their trends in every year"):
        long_run.page_long_run(captions)


def test_the_growth_in_kilometres_per_tonne_is_also_given_before_the_estimated_year(
    mutate: Callable[[str, Change], None], captions: dict[str, str]
) -> None:
    """Against 2019 the page sets the yearly growth in kilometres per tonne of fuel that would
    bring the admissions rise within ordinary variation beside the growth on the measured
    interurban roads, to the last year and to the year before, leaving out the last year's partly
    estimated kilometres. The second growth is read from the table, and a table in which
    kilometres per tonne grew to that year by less than the first stops the build. Where the two
    growths print alike, the page gives the figure once."""
    page = _text(long_run.page_long_run(captions))
    assert (
        "hardly changed over 2013–2019. From 2019 they grew 1.1% a year, both to 2024 and to 2025, "
        "whose kilometres are partly estimated." in page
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
    assert "From 2019 they grew 0.9% a year to 2024, and 1.1% a year to 2025, whose" in page
    mutate("longrun_km_panel", grown(0.003))
    with pytest.raises(ValueError, match="to the last year and to the year before its partly"):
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
