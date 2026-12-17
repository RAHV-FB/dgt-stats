"""The interactive tools' data: each value published for the browser is the result table's value,
recomputed here independently from the committed tables."""

import math

import pandas as pd
import pytest

from dgt_stats.exposure_risk import national
from dgt_stats.paths import TABLES_DIR
from dgt_stats.site import tool_driver_risk


def _table(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES_DIR / f"{name}.csv")


# --------------------------------------------------------------------------- driver risk


@pytest.fixture(scope="module")
def drivers() -> dict:
    return tool_driver_risk.driver_data()


def test_per_km_estimates_are_the_central_rates(drivers: dict) -> None:
    # One estimate per age group, the average of the Barcelona and Madrid profiles, with its 95%
    # sampling interval; the tool offers no choice of assumptions and quotes no range.
    rates = _table("risk_national_rates")
    assert "km_total" not in rates.columns
    rates = rates[rates.method == national.CENTRAL_METHOD].set_index("group")
    for measure_id, column in (
        ("involved_per_km", "involved_ratio"),
        ("killed_per_km", "killed_ratio"),
    ):
        measure = next(m for m in drivers["age"] if m["id"] == measure_id)
        for group in ("18-29", "30-44", "65+"):
            shown = measure["groups"][group]
            assert shown["value"] == pytest.approx(rates.loc[group, column])
            assert (shown["low"], shown["high"]) == pytest.approx(
                (rates.loc[group, f"{column}_low"], rates.loc[group, f"{column}_high"])
            )
            assert set(shown) == {"label", "value", "low", "high", "interval"}
        assert measure["groups"]["45-64"]["low"] is None
    young = next(m for m in drivers["age"] if m["id"] == "involved_per_km")["groups"]["18-29"]
    assert f"{young['value']:.2f}" == "2.68" and young["interval"] == "2.5–2.9"


def test_the_older_estimates_follow_the_madrid_split(drivers: dict) -> None:
    split = _table("risk_older_split")
    split = split[
        (split.profile == national.CENTRAL_METHOD) & (split.assumption == national.REFERENCE_SPLIT)
    ].set_index("group")
    measure = next(m for m in drivers["age"] if m["id"] == "involved_per_km")
    for group in ("65-74", "75+"):
        shown = measure["groups"][group]
        assert shown["value"] == pytest.approx(split.loc[group, "ratio_to_45_64"])
        assert (shown["low"], shown["high"]) == pytest.approx(
            (split.loc[group, "ratio_low"], split.loc[group, "ratio_high"])
        )
    oldest = measure["groups"]["75+"]
    assert f"{oldest['value']:.2f}" == "2.43" and oldest["interval"] == "2.0–3.0"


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
    # The ratio of 75 and over to 45-64 deaths once involved, with Katz's interval for a ratio
    # of two proportions, computed here from the counts.
    a, b = severity.loc["75+"], severity.loc["45-64"]
    se = math.sqrt(1 / a.killed - 1 / a.involved + 1 / b.killed - 1 / b.involved)
    value = a.killed_per_1000_involved / b.killed_per_1000_involved
    shown = killed["pairs"]["75+|45-64"]
    assert shown == pytest.approx(
        [value, value * math.exp(-1.959964 * se), value * math.exp(1.959964 * se)], rel=1e-6
    )
    assert f"{killed['groups']['75+']['value']:.1f}" == "15.9"
    assert f"{killed['groups']['45-64']['value']:.1f}" == "4.6"


def test_men_and_women_come_from_the_sex_tables(drivers: dict) -> None:
    ratios = _table("drivers_sex_ratios")
    ratios = ratios[ratios.scope == "car"].set_index(["band", "measure"])
    observed = drivers["sex"]["observed"]["killed_per_involved"]
    for band, shown in observed.items():
        row = ratios.loc[(band, "deaths_per_1000_involved")]
        assert shown["ratio"] == pytest.approx([row.ratio, row.low, row.high])
    # Per car-licence holder in both views: the age view's B-licence holders of 2024, and the
    # sex view's car-licence holders of 2022-2024.
    labels = {m["id"]: m["scale"] for m in drivers["age"] if "scale" in m}
    assert labels["involved_per_licence"] == "per 1,000 car-licence holders"
    assert labels["killed_per_licence"] == "per million car-licence holders"
    rates = _table("drivers_sex_rates")
    assert set(rates[rates.scope == "car"].licence_holders) == {"car-licence holders"}
    # Per km: the ratio at 18 and over with its interval and the range across the regional
    # profiles, and the ratio in each age group, from the central rows of the table by age.
    per_km = _table("risk_sex_per_km").set_index("measure")
    shown = drivers["sex"]["per_km"]["involved_per_km"]
    row = per_km.loc["involved per km"]
    assert shown["ratio"] == pytest.approx(row.ratio_men_to_women)
    assert shown["range"] == f"{row.range_low:.2f}–{row.range_high:.2f}"
    assert (shown["range_low"], shown["range_high"]) == pytest.approx(
        (row.range_low, row.range_high)
    )
    by_age = _table("risk_sex_per_km_by_age")
    by_age = by_age[
        (by_age.profile == national.CENTRAL_METHOD) & (by_age.measure == "involved per km")
    ].set_index("group")
    assert set(shown["groups"]) == {"18-29", "30-44", "45-64", "65+"}
    for group, values in shown["groups"].items():
        assert values["ratio"] == pytest.approx(by_age.loc[group, "ratio_men_to_women"])
        assert values["range_low"] == pytest.approx(by_age.loc[group, "range_low"])
    # Men aged 18-29 are the exception the tool names beside the ratio at 18 and over; at 30-44
    # and 45-64 the ranges include 1.
    young = shown["groups"]["18-29"]
    assert f"men aged 18–29 were involved {young['shown']} times" in shown["by_age"]
    assert young["interval"] in shown["by_age"] and young["range"] in shown["by_age"]
    for group in ("30-44", "45-64"):
        assert shown["groups"][group]["range"] in shown["by_age"], group
    assert "include 1" in shown["by_age"]
    killed = drivers["sex"]["per_km"]["killed_per_km"]
    assert "by_age" not in killed
    # Each headline says what its ratio establishes: involvement per km is not established either
    # way, since the range includes 1, while men are killed more often under every profile.
    for values, measure in ((shown, "involved per km"), (killed, "killed per km")):
        row = per_km.loc[measure]
        reading = tool_driver_risk.sex_reading(row)
        assert reading == (
            tool_driver_risk.SEX_UNSETTLED
            if row.range_low < 1 < row.range_high
            else tool_driver_risk.SEX_HIGHER
        )
    assert "is not established" in shown["sentence"] and "which includes 1" in shown["detail"]
    assert f"the estimate for men is {shown['shown']} times women's rate" in shown["sentence"]
    assert killed["sentence"] == (
        f"Per kilometre driven, men were killed {killed['shown']} times as often as women."
    )
    assert "above 1 under every profile" in killed["detail"]
