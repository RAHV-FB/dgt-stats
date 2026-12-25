"""The interactive tools' data: each value published for the browser is the result table's value,
recomputed here independently from the committed tables."""

import math

import pandas as pd
import pytest

from dgt_stats import edm2018
from dgt_stats.emef import exposure
from dgt_stats.exposure_risk import national
from dgt_stats.exposure_risk.ranges import part_alone, span_text
from dgt_stats.paths import TABLES_DIR
from dgt_stats.site import numbers as site_numbers
from dgt_stats.site import tool_driver_risk

Z = 1.959964


def _table(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES_DIR / f"{name}.csv")


# --------------------------------------------------------------------------- driver risk


@pytest.fixture(scope="module")
def drivers() -> dict:
    return tool_driver_risk.driver_data()


# What each per-km group entry carries: the estimate and its interval as numbers, the range
# across the alternative assumptions, the three printed as the drivers page prints them, and the
# sentences that say what they establish.
PER_KM_KEYS = {
    "label",
    "value",
    "low",
    "high",
    "range_low",
    "range_high",
    "ratio",
    "interval",
    "range",
    "verdict",
    "sentence",
    "detail",
    "conditional",
}


def test_per_km_estimates_are_the_central_rates_with_their_ranges(drivers: dict) -> None:
    # One estimate per age group, the average of the Barcelona and Madrid profiles, with its 95%
    # sampling interval and its range under the other assumptions, as the drivers page prints
    # them; the tool offers no choice of assumptions.
    rates = _table("risk_national_rates")
    assert "km_total" not in rates.columns
    rates = rates[rates.method == national.CENTRAL_METHOD].set_index("group")
    ranges = _table("risk_national_ranges")
    for measure_id, column, name in (
        ("involved_per_km", "involved_ratio", "involved per km"),
        ("killed_per_km", "killed_ratio", "killed per km"),
    ):
        measure = next(m for m in drivers["age"] if m["id"] == measure_id)
        spans = ranges[ranges.measure == name].set_index("group")
        for group in ("18-29", "30-44", "65+"):
            shown = measure["groups"][group]
            assert shown["value"] == pytest.approx(rates.loc[group, column])
            assert (shown["low"], shown["high"]) == pytest.approx(
                (rates.loc[group, f"{column}_low"], rates.loc[group, f"{column}_high"])
            )
            assert set(shown) == PER_KM_KEYS
            row = spans.loc[group]
            assert (shown["range_low"], shown["range_high"]) == pytest.approx(
                (row.range_min, row.range_max)
            )
            assert shown["ratio"] == f"{row.ratio:.1f}"
            assert shown["interval"] == span_text(row.ratio_low, row.ratio_high)
            assert shown["range"] == span_text(row.range_min, row.range_max)
            assert f"{shown['ratio']} times" in shown["sentence"]
            assert f"95% sampling interval {shown['interval']}" in shown["detail"]
            assert f"range under other assumptions {shown['range']}" in shown["detail"]
            assert not shown["conditional"]
        assert measure["groups"]["45-64"]["low"] is None
        assert "range_low" not in measure["groups"]["45-64"]
    young = next(m for m in drivers["age"] if m["id"] == "involved_per_km")["groups"]["18-29"]
    # 2.6327 on the crashes and kilometres of 2025 with the EMEF 2023-2025 (2.6133 with
    # 2022-2024, 2.6745 on the crashes and kilometres of 2024), printed to one decimal as the
    # drivers page prints it.
    assert f"{young['value']:.2f}" == "2.63"
    assert young["ratio"] == "2.6" and young["interval"] == "2.4–2.8"
    # Drivers aged 18-29 are above the 45-64 rate under every assumption, as the drivers page
    # says, and the sentence states the ratio plainly. At 30-44 every alternative lies above it
    # too, but the lowest alternative's own sampling error takes it to 1, so the sentence says
    # the direction is only suggested (``test_the_older_estimates_follow_the_madrid_split``).
    groups = next(m for m in drivers["age"] if m["id"] == "involved_per_km")["groups"]
    shown = groups["18-29"]
    assert shown["verdict"] == tool_driver_risk.HIGHER
    assert shown["sentence"] == (
        f"Per kilometre driven, drivers aged {shown['label']} were involved in injury crashes "
        f"{shown['ratio']} times as often as drivers aged 45–64."
    )
    assert "under every assumption tested" in shown["detail"]
    assert groups["30-44"]["verdict"] == tool_driver_risk.SUGGESTED_HIGHER
    assert "under every assumption tested, but the lowest" in groups["30-44"]["detail"]


def test_what_a_ratio_per_km_establishes() -> None:
    # A ratio cannot be told apart from 1 when its sampling interval includes 1 or reaches it: an
    # end within three Monte Carlo errors of 1 may lie on either side of it. It is higher or lower
    # when the interval, clear of 1, and the range lie on one side of 1; otherwise, the interval
    # excluding 1 and the range not, the difference is not established.
    verdict = tool_driver_risk.verdict
    indistinct, unsettled = tool_driver_risk.INDISTINCT, tool_driver_risk.UNSETTLED

    def row(low: float, high: float, range_min: float, range_max: float) -> pd.Series:
        return pd.Series(
            {"ratio_low": low, "ratio_high": high, "range_min": range_min, "range_max": range_max}
        )

    assert verdict(row(0.90, 1.24, 0.65, 1.65), 0.005, 0.006) == indistinct
    assert verdict(row(0.90, 1.24, 1.05, 1.65), 0.005, 0.006) == indistinct
    assert verdict(row(2.48, 2.86, 1.48, 3.63), 0.011, 0.014) == tool_driver_risk.HIGHER
    assert verdict(row(0.52, 0.81, 0.40, 0.95), 0.004, 0.005) == tool_driver_risk.LOWER
    assert verdict(row(1.96, 3.04, 0.95, 3.10), 0.025, 0.044) == unsettled
    assert verdict(row(0.70, 0.90, 0.60, 1.20), 0.004, 0.005) == unsettled
    # 65-74 against 45-64 as it stood on the EMEF 2022-2024: its lower end, 0.996, lies 0.74
    # errors below 1, so it reaches 1 on either side of it, and a range above 1 changes nothing.
    assert verdict(row(0.996, 1.242, 0.65, 1.65), 0.0054, 0.0062) == indistinct
    assert verdict(row(1.004, 1.242, 0.65, 1.65), 0.0054, 0.0062) == indistinct
    assert verdict(row(1.004, 1.242, 1.002, 1.65), 0.0054, 0.0062) == indistinct
    assert verdict(row(0.80, 0.996, 0.70, 0.999), 0.004, 0.0054) == indistinct
    # Three errors clear of 1 or more, the end lies where it is printed.
    assert verdict(row(1.017, 1.242, 0.65, 1.65), 0.0054, 0.0062) == unsettled
    assert verdict(row(1.017, 1.242, 1.002, 1.65), 0.0054, 0.0062) == tool_driver_risk.HIGHER
    # A range on one side of 1 whose end nearest 1 is taken to 1 by the sampling error of the
    # profile it comes from, whichever profile that is, only suggests the direction; the flag
    # changes nothing where the interval reaches 1 or the range includes it.
    suggested = tool_driver_risk.SUGGESTED_HIGHER
    assert verdict(row(2.08, 3.19, 1.11, 3.45), 0.02, 0.04, True) == suggested
    assert (
        verdict(row(0.52, 0.81, 0.40, 0.95), 0.004, 0.005, True) == tool_driver_risk.SUGGESTED_LOWER
    )
    assert verdict(row(1.017, 1.242, 0.65, 1.65), 0.0054, 0.0062, True) == unsettled
    assert verdict(row(0.90, 1.24, 1.05, 1.65), 0.005, 0.006, True) == indistinct


def test_each_per_km_interval_is_read_with_its_monte_carlo_errors(drivers: dict) -> None:
    # Recomputed from the tables: an interval said to include 1 has both ends at least three Monte
    # Carlo errors from 1, on either side; one said to reach 1 has an end nearer than that; and an
    # interval read as lying above or below 1 has its nearer end that far clear of it.
    rates = _table("risk_national_rates")
    rates = rates[rates.method == national.CENTRAL_METHOD].set_index("group")
    split = _table("risk_older_split")
    split = split[
        (split.profile == national.CENTRAL_METHOD) & (split.assumption == national.REFERENCE_SPLIT)
    ].set_index("group")
    margin = 3
    readings = []
    for measure_id, column in (
        ("involved_per_km", "involved_ratio"),
        ("killed_per_km", "killed_ratio"),
    ):
        measure = next(m for m in drivers["age"] if m["id"] == measure_id)
        for group, shown in measure["groups"].items():
            if group == "45-64":
                continue
            if group in ("65-74", "75+"):
                source, prefix, error = split.loc[group], "ratio", "mc_se"
            else:
                source, prefix, error = rates.loc[group], column, f"{column}_mc_se"
            low, high = float(source[f"{prefix}_low"]), float(source[f"{prefix}_high"])
            assert (shown["low"], shown["high"]) == pytest.approx((low, high))
            gaps = (
                abs(low - 1) / float(source[f"{error}_low"]),
                abs(high - 1) / float(source[f"{error}_high"]),
            )
            sampling = f"95% sampling interval {shown['interval']}"
            if shown["verdict"] == tool_driver_risk.INDISTINCT:
                clear = low < 1 < high and min(gaps) >= margin
                assert (
                    f"{sampling}, which {'includes' if clear else 'reaches'} 1" in shown["detail"]
                )
                readings.append((measure_id, group, "includes" if clear else "reaches"))
            else:
                assert (low > 1 and gaps[0] >= margin) or (high < 1 and gaps[1] >= margin), group
                assert f"{sampling};" in shown["detail"]
                readings.append((measure_id, group, "clear"))
    # 65-74's lower end lies more than three errors above 1 on the EMEF 2023-2025 (it lay within
    # them on 2022-2024): its interval lies above 1, so its range decides what is established, as
    # the drivers page says; deaths per km at 30-44 have an interval that plainly includes 1.
    assert ("involved_per_km", "65-74", "clear") in readings
    assert ("killed_per_km", "30-44", "includes") in readings


def test_the_older_estimates_follow_the_madrid_split_and_say_so(drivers: dict) -> None:
    split = _table("risk_older_split")
    split = split[
        (split.profile == national.CENTRAL_METHOD) & (split.assumption == national.REFERENCE_SPLIT)
    ].set_index("group")
    ranges = _table("risk_national_ranges")
    spans = ranges[ranges.measure == "involved per km"].set_index("group")
    measure = next(m for m in drivers["age"] if m["id"] == "involved_per_km")
    for group in ("65-74", "75+"):
        shown = measure["groups"][group]
        assert set(shown) == PER_KM_KEYS
        assert shown["value"] == pytest.approx(split.loc[group, "ratio_to_45_64"])
        assert (shown["low"], shown["high"]) == pytest.approx(
            (split.loc[group, "ratio_low"], split.loc[group, "ratio_high"])
        )
        row = spans.loc[group]
        assert (shown["range_low"], shown["range_high"]) == pytest.approx(
            (row.range_min, row.range_max)
        )
        # A range end that one decimal would print as 1.0 gets two, as on the drivers page.
        assert shown["range"] == span_text(row.range_min, row.range_max)
        # Both rest on the Madrid split, and the comparison prints its condition beside them.
        assert shown["conditional"]
    condition = measure["condition"]
    assert "hold only if" in condition and "Madrid" in condition
    # The Madrid split is a ratio of kilometres per resident, so the condition is about people of
    # those ages; per licence holder it would be another split, one of the alternatives.
    assert "people aged 75 and over" in condition and "drivers aged 75" not in condition
    assert f"in Spain in {national.YEAR}" in condition
    assert f"as in Madrid in {edm2018.SURVEY_YEAR}" in condition
    assert "public files group everyone aged 65 and over" in condition
    # As on the drivers page: for 65-74 a difference from 45-64 is not established, its interval
    # lying above 1 but its range including 1; at 75 and over every alternative lies above the
    # 45-64 rate, but the lowest rests on one part of the Barcelona area alone, whose own
    # sampling error takes it to 1, so the direction is only suggested and the amount not
    # established, and the sentence and the detail say so.
    middle, oldest = measure["groups"]["65-74"], measure["groups"]["75+"]
    assert middle["verdict"] == tool_driver_risk.UNSETTLED
    assert "is not established" in middle["sentence"]
    assert f"{middle['range']}, which includes 1" in middle["detail"]
    assert spans.loc["75+", "range_min"] > 1
    numbers = site_numbers._driver_numbers()
    end = site_numbers.end_reach(numbers, "75+")
    assert end["crosses"] and spans.loc["75+", "range_min_from"].startswith(end["profile"])
    assert end["profile"] in {part_alone(area) for area in exposure.AREAS}
    assert oldest["verdict"] == tool_driver_risk.SUGGESTED_HIGHER
    assert oldest["sentence"] == (
        "Per kilometre driven, the data only suggest that drivers aged 75 and over were "
        "involved in injury crashes more often than drivers aged 45–64, by an amount not "
        f"established: the estimate is {oldest['ratio']} times the 45–64 rate."
    )
    assert oldest["detail"].endswith(
        f"range under other assumptions {oldest['range']}, above the 45–64 rate under every "
        "assumption tested, but the lowest comes from one part of the Barcelona area alone, "
        "whose own sampling error, left out of the range, takes it to 1."
    )
    assert oldest["ratio"] == "2.6" and oldest["interval"] == "2.1–3.2"
    # One rule for every age group: at 30-44 every alternative lies above the 45-64 rate too, but
    # the lowest is the whole Madrid survey carried per licence holder, whose own interval
    # reaches 1, so its direction is only suggested as well, and its detail names that profile.
    thirties = measure["groups"]["30-44"]
    end = site_numbers.end_reach(numbers, "30-44")
    assert end["crosses"] and end["profile"] == spans.loc["30-44", "range_min_from"]
    assert thirties["verdict"] == tool_driver_risk.SUGGESTED_HIGHER
    assert thirties["sentence"] == (
        "Per kilometre driven, the data only suggest that drivers aged 30–44 were involved in "
        "injury crashes more often than drivers aged 45–64, by an amount not established: the "
        f"estimate is {thirties['ratio']} times the 45–64 rate."
    )
    assert thirties["detail"].endswith(
        f"range under other assumptions {thirties['range']}, above the 45–64 rate under every "
        "assumption tested, but the lowest comes from the Madrid survey carried per licence "
        "holder, whose own sampling error, left out of the range, takes it to 1."
    )
    assert not thirties["conditional"]
    # The same rule reads deaths per km with each profile's own interval of deaths. At 18-29 every
    # alternative lies above the 45-64 rate, but the lowest rests on one part of the Barcelona
    # area alone, whose own interval of deaths takes it to 1, though its interval of involvement
    # would not: the direction is only suggested, with no size, in the tool's words.
    killed = next(m for m in drivers["age"] if m["id"] == "killed_per_km")
    end = site_numbers.end_reach(numbers, "18-29", "killed per km")
    assert end["crosses"] and end["profile"] in {part_alone(area) for area in exposure.AREAS}
    young = killed["groups"]["18-29"]
    assert young["range_low"] > 1 and young["verdict"] == tool_driver_risk.SUGGESTED_HIGHER
    assert young["sentence"] == (
        "Per kilometre driven, the data only suggest that drivers aged 18–29 were killed more "
        "often than drivers aged 45–64, by an amount not established: the estimate is 2.2 times "
        "the 45–64 rate."
    )
    assert young["detail"] == (
        "18–29: 95% sampling interval 1.7–2.8; range under other assumptions 1.3–2.7, above the "
        "45–64 rate under every assumption tested, but the lowest comes from one part of the "
        "Barcelona area alone, whose own sampling error, left out of the range, takes it to 1."
    )
    # No other group's range end is taken to 1 by its profile's own sampling error: 18-29
    # involved, and 65 and over killed, keep their verdicts.
    for measure_id, group in (("involved_per_km", "18-29"), ("killed_per_km", "65+")):
        shown = next(m for m in drivers["age"] if m["id"] == measure_id)["groups"][group]
        assert shown["verdict"] == tool_driver_risk.HIGHER, (measure_id, group)
    # A higher figure that rests on no condition keeps the plain sentence.
    young = measure["groups"]["18-29"]
    assert young["verdict"] == tool_driver_risk.HIGHER and not young["conditional"]
    assert "not established" not in young["sentence"]
    # Deaths per km have no split: no condition.
    assert "condition" not in killed and not set(killed["groups"]) & {"65-74", "75+"}


def test_observed_driver_rates_and_their_ratios(drivers: dict) -> None:
    severity = _table("risk_severity_and_licences").set_index("group")
    measures = {m["id"]: m for m in drivers["age"]}
    killed = measures["killed_per_involved"]
    for group, row in severity.iterrows():
        assert killed["groups"][group]["value"] == pytest.approx(row.killed_per_1000_involved)
        rate = measures["involved_per_licence"]["groups"][group]
        assert rate["value"] == pytest.approx(row.involved / row.b_licence_holders * 1000)
        low, high = rate["ci"]
        assert low < rate["value"] < high
    # The ratio of 75 and over to 45-64 deaths once involved, with the interval of a ratio of two
    # Poisson counts of deaths, computed here from the counts.
    a, b = severity.loc["75+"], severity.loc["45-64"]
    se = math.sqrt(1 / a.killed + 1 / b.killed)
    value = a.killed_per_1000_involved / b.killed_per_1000_involved
    shown = killed["pairs"]["75+|45-64"]
    assert shown == pytest.approx(
        [value, value * math.exp(-Z * se), value * math.exp(Z * se)], rel=1e-6
    )
    # Every ratio to 45-64 and its interval are those of the table the tool links, which the
    # drivers page prints: a reader sees one interval for one ratio.
    for group, row in severity.drop(index="45-64").iterrows():
        published = [row.killed_ratio_to_45_64, row.killed_ratio_low, row.killed_ratio_high]
        shown = killed["pairs"][f"{group}|45-64"]
        assert [f"{v:.2f}" for v in shown] == [f"{v:.2f}" for v in published], group
    assert f"{killed['groups']['75+']['value']:.1f}" == "15.1"
    assert f"{killed['groups']['45-64']['value']:.1f}" == "4.6"


def test_a_group_and_its_parts_share_their_drivers(drivers: dict) -> None:
    # 65 and over is 65-74 and 75 and over together: a ratio of 65 and over to one of its parts
    # takes the drivers they share into account (the delta method over the parts), so its
    # interval is narrower than two separate groups' would be. Two separate groups keep the usual
    # formulas.
    severity = _table("risk_severity_and_licences").set_index("group")
    measures = {m["id"]: m for m in drivers["age"]}
    assert drivers["parts"] == {"65+": ["65-74", "75+"]}
    whole, part, other = severity.loc["65+"], severity.loc["65-74"], severity.loc["75+"]
    for column in ("involved", "killed", "b_licence_holders"):
        assert whole[column] == part[column] + other[column], column

    def interval(value: float, se: float) -> list[float]:
        return [value, value * math.exp(-Z * se), value * math.exp(Z * se)]

    # Per licence holder, Poisson counts: Var(log r) = 1/x_part - 1/x_whole.
    value = (whole.involved / whole.b_licence_holders) / (part.involved / part.b_licence_holders)
    se = math.sqrt(1 / part.involved - 1 / whole.involved)
    shown = measures["involved_per_licence"]["pairs"]["65+|65-74"]
    assert shown == pytest.approx(interval(value, se), rel=1e-6)
    # Deaths once involved, Poisson counts too, the same in the counts of deaths; from the two
    # parts, (1/x_whole - 1/x_part)^2 x_part + (1/x_whole)^2 x_other.
    variance = (1 / whole.killed - 1 / part.killed) ** 2 * part.killed
    variance += (1 / whole.killed) ** 2 * other.killed
    assert variance == pytest.approx(1 / part.killed - 1 / whole.killed)
    value = whole.killed_per_1000_involved / part.killed_per_1000_involved
    shown = measures["killed_per_involved"]["pairs"]["65+|65-74"]
    assert shown == pytest.approx(interval(value, math.sqrt(variance)), rel=1e-6)
    # The other way round, the same interval inverted.
    back = measures["killed_per_involved"]["pairs"]["65-74|65+"]
    assert back == pytest.approx([1 / shown[0], 1 / shown[2], 1 / shown[1]], rel=1e-9)
    # Separate groups: 1/x_a + 1/x_b for counts over licence holders.
    a, b = severity.loc["18-29"], severity.loc["65+"]
    value = (a.involved / a.b_licence_holders) / (b.involved / b.b_licence_holders)
    se = math.sqrt(1 / a.involved + 1 / b.involved)
    assert measures["involved_per_licence"]["pairs"]["18-29|65+"] == pytest.approx(
        interval(value, se), rel=1e-6
    )


def test_men_and_women_come_from_the_sex_tables(drivers: dict) -> None:
    ratios = _table("drivers_sex_ratios")
    ratios = ratios[ratios.scope == "car"].set_index(["band", "measure"])
    observed = drivers["sex"]["observed"]["killed_per_involved"]
    for band, shown in observed.items():
        row = ratios.loc[(band, "deaths_per_1000_involved")]
        assert shown["ratio"] == pytest.approx([row.ratio, row.low, row.high])
    # Per car-licence holder in both views: the age view's B-licence holders of the latest year,
    # and the sex view's car-licence holders of the pooled years.
    labels = {m["id"]: m["scale"] for m in drivers["age"] if "scale" in m}
    assert labels["involved_per_licence"] == "per 1,000 car-licence holders"
    assert labels["killed_per_licence"] == "per million car-licence holders"
    rates = _table("drivers_sex_rates")
    assert set(rates[rates.scope == "car"].licence_holders) == {"car-licence holders"}
    # At 18 and over, and only there, the ratio stands at equal age beside the crude one, which the
    # tool says is crude.
    for measure_id, column in (
        ("involved_per_licence", "involved_per_1000_licences"),
        ("killed_per_licence", "deaths_per_million_licences"),
        ("killed_per_involved", "deaths_per_1000_involved"),
    ):
        by_band = drivers["sex"]["observed"][measure_id]
        assert [band for band, shown in by_band.items() if "equal_age" in shown] == ["18+"]
        row = ratios.loc[("18+", column)]
        spread = f"95% interval {row.age_adjusted_low:.2f}–{row.age_adjusted_high:.2f}"
        if row.age_adjusted_homogeneity_p < 0.05:
            spread = (
                f"{row.age_adjusted_lowest_year:.2f} to {row.age_adjusted_highest_year:.2f} in "
                "the three years"
            )
        assert by_band["18+"]["equal_age"] == (
            "This ratio is crude: it also reflects the different ages of men and women. At equal "
            f"age it is {row.ratio_age_adjusted:.2f} ({spread})."
        )
        # Where the pooled years' ratios differ by more than chance in the counts, and only there,
        # the lowest and the highest year stand in place of the interval, as on the drivers page.
        assert {band: shown.get("years_apart") for band, shown in by_band.items()} == {
            band: (
                f"{own.ratio_lowest_year:.2f} to {own.ratio_highest_year:.2f} in the three years"
                if own.homogeneity_p < 0.05
                else None
            )
            for band in by_band
            for own in [ratios.loc[(band, column)]]
        }
    involved = drivers["sex"]["observed"]["involved_per_licence"]
    assert involved["18+"]["years_apart"] == "1.41 to 1.47 in the three years"
    assert "(1.46 to 1.51 in the three years)" in involved["18+"]["equal_age"]
    assert {band for band, shown in involved.items() if "years_apart" in shown} == {"18+", "35-54"}
    assert "At equal age it is 2.26 (95% interval 1.98–2.59)" in observed["18+"]["equal_age"]


def test_men_against_women_per_km_are_read_by_the_rule_of_the_ages(drivers: dict) -> None:
    # Each ratio at 18 and over, crude and at equal age, with its 95% sampling interval and its
    # range across the regional profiles, from the central rows of the table by age; the published
    # summary of the drivers page holds the same crude ratio and range.
    per_km = _table("risk_sex_per_km").set_index("measure")
    by_age = _table("risk_sex_per_km_by_age")
    central = by_age[by_age.profile == national.CENTRAL_METHOD].set_index(["measure", "group"])
    views = drivers["sex"]["per_km"]
    for measure_id, measure in (
        ("involved_per_km", "involved per km"),
        ("killed_per_km", "killed per km"),
    ):
        rows = {row["label"]: row for row in views[measure_id]["rows"]}
        adult = central.loc[(measure, national.ADULT)]
        crude, equal = rows["18 and over"], rows["18 and over, at equal age"]
        assert crude["ratio"] == pytest.approx(per_km.loc[measure].ratio_men_to_women)
        assert [crude[k] for k in ("low", "high", "range_low", "range_high")] == pytest.approx(
            [adult.ratio_low, adult.ratio_high, adult.range_low, adult.range_high]
        )
        assert equal["ratio"] == pytest.approx(adult.ratio_age_adjusted)
        assert [equal[k] for k in ("low", "high", "range_low", "range_high")] == pytest.approx(
            [
                adult.age_adjusted_low,
                adult.age_adjusted_high,
                adult.age_adjusted_range_low,
                adult.age_adjusted_range_high,
            ]
        )
        # What the tool prints of them is what the text says: both ratios are in the detail, and
        # the crude one is said to be crude.
        detail = views[measure_id]["detail"]
        assert detail.startswith(
            f"95% sampling interval {crude['interval']}; range across the regional profiles "
            f"{crude['range']}, "
        )
        assert "This ratio is crude" in detail
        assert (
            f"At equal age it is {equal['shown']} (95% sampling interval {equal['interval']}"
            in (detail)
        )
        assert f"; range {equal['range']}, " in detail
        assert f"{crude['shown']} times" in views[measure_id]["sentence"]
    # Involvement per km is not established either way: the interval lies below 1 but the range
    # includes it. At equal age the interval's upper end lies within Monte Carlo error of 1, so it
    # only reaches 1.
    involved, killed = views["involved_per_km"], views["killed_per_km"]
    assert [row["verdict"] for row in involved["rows"][:2]] == [
        tool_driver_risk.UNSETTLED,
        tool_driver_risk.INDISTINCT,
    ]
    assert involved["sentence"] == (
        "Per kilometre driven, whether men were involved in injury crashes less often than women "
        "is not established: the estimate for men is 0.93 times women's rate."
    )
    assert "0.65–1.12, which includes 1." in involved["detail"]
    assert (
        "(95% sampling interval 0.91–1.00, which reaches 1; range 0.68–1.12, which includes 1)"
        in (involved["detail"])
    )
    # Men are killed more often under every profile, crude and at equal age.
    assert {row["verdict"] for row in killed["rows"]} == {tool_driver_risk.HIGHER}
    assert (
        killed["sentence"] == "Per kilometre driven, men were killed 2.4 times as often as women."
    )
    assert killed["detail"].count("above 1 under every profile") == 2
    # The chart draws the ratios the text states and no other: by age for involvement, where the
    # central estimate puts men above women at 18-29 and below them at 30-44 and 45-64, its
    # interval at 65 and over includes 1 and so does every age's range; none by age for deaths.
    assert "by_age" not in killed and len(killed["rows"]) == 2
    ages = {row["label"]: row for row in involved["rows"][2:]}
    labels = dict(zip(ages, tool_driver_risk.PROFILE_GROUPS, strict=True))
    assert list(labels) == ["18–29", "30–44", "45–64", "65 and over"]
    # Every age the table holds, so that "every age" leaves none out.
    held = by_age[(by_age.measure == "involved per km") & (by_age.group != national.ADULT)]
    assert set(labels.values()) == set(held.group)
    for label, group in labels.items():
        shown, row = ages[label], central.loc[("involved per km", group)]
        assert shown["ratio"] == pytest.approx(row.ratio_men_to_women)
        assert (shown["range_low"], shown["range_high"]) == pytest.approx(
            (row.range_low, row.range_high)
        )
        assert shown["range_low"] < 1 < shown["range_high"], group
        for part in ("shown", "interval", "range"):
            assert shown[part] in involved["by_age"], (group, part)
    assert ages["18–29"]["low"] > 1 and ages["30–44"]["high"] < 1 and ages["45–64"]["high"] < 1
    older = ages["65 and over"]
    assert older["low"] < 1 < older["high"]
    assert (
        f"At 65 and over it is {older['shown']} times, with an interval that includes 1 "
        f"({older['interval']}). Every age's range across the regional profiles includes 1: "
        f"{ages['18–29']['range']} at 18–29, {ages['30–44']['range']} at 30–44, "
        f"{ages['45–64']['range']} at 45–64 and {older['range']} at 65 and over."
    ) in involved["by_age"]


def test_a_ratio_of_men_to_women_can_be_only_suggested() -> None:
    # The rule of the age groups: every regional profile puts men killed per km above women at
    # 18-29 and 45-64, but the lowest profile's own interval takes it to 1, so there the tool
    # would say the data only suggest it; at 30-44 the lowest holds. No page states these, which
    # is why the chart leaves them out.
    by_age = _table("risk_sex_per_km_by_age")
    readings = {
        group: tool_driver_risk.sex_ratio(by_age, "killed_per_km", group)["verdict"]
        for group in ("18-29", "30-44", "45-64", "65+", "18+")
    }
    assert readings == {
        "18-29": tool_driver_risk.SUGGESTED_HIGHER,
        "30-44": tool_driver_risk.HIGHER,
        "45-64": tool_driver_risk.SUGGESTED_HIGHER,
        "65+": tool_driver_risk.INDISTINCT,
        "18+": tool_driver_risk.HIGHER,
    }
    shown = tool_driver_risk.sex_ratio(by_age, "killed_per_km", "45-64")
    assert tool_driver_risk._sex_sentence(shown, "were killed") == (
        "Per kilometre driven, the data only suggest that men were killed more often than women, "
        f"by an amount not established: the estimate for men is {shown['shown']} times women's "
        "rate."
    )
    assert tool_driver_risk._sex_detail(shown).endswith(
        "above 1 under every profile, but the lowest comes from one part of the Barcelona area "
        "alone, whose own sampling error, left out of the range, takes it to 1"
    )
