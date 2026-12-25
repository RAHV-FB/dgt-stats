"""What the pages, the captions and the menu say follows the tables, and stops the build when a
table no longer supports it.

Each case of the first tests changes one result table in memory, as the page reads it (the
``mutate`` fixture of tests/conftest.py), until one statement no longer holds, and names the claim
that must stop the build. The statements are those that rank shares or rates, and are read by a
test of the two against each other and never by whether their intervals overlap; those that give a
range over several fits; and those whose wording rests on a size. The other tests hold the text to
its sources: the ordinals, the languages of the names quoted, the years in the menu and in the
home page's list, and the length of every page's summary.
"""

from __future__ import annotations

import html
import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dgt_stats import figures, io_traffic, labels, policy, risk_trends, summaries
from dgt_stats.exposure_risk import national
from dgt_stats.microdata.common import wilson
from dgt_stats.paths import DGT_PROCESSED_CRASHES, FIGURES_DIR, PROCESSED_DATA_DIR, TABLES_DIR
from dgt_stats.severity_model import AVERAGE_BASE, CITY_CODED_POOR, WORKED_EXAMPLES
from dgt_stats.site import (
    PAGE_BUILDERS,
    components,
    downloads,
    drivers,
    factors,
    long_run,
    models,
    overview,
    regional,
    seasons,
    severity,
    sources,
    tool_crashes,
    vehicles,
)
from dgt_stats.site import policy as policy_page

NEEDED = (
    "cat_dgt_road_type_ratios",
    "cat_fatal_share",
    "cat_frequency",
    "cat_road_type_by_year",
    "dgt_audit_recodings",
    "emef_exposure_contemporary",
    "q3_location_contrasts",
    "q6_rates_2022",
    "q6_ratios_by_exercise",
    "q6_summary_2022",
    "q8_points_calendar_placebo",
    "risk_dispersion",
    "season_month_effects",
    "sev_calibration",
    "sev_choices",
    "sev_condition_coding",
    "sev_contrasts",
    "sev_interval_coverage",
    "sev_sensitivity",
    "sev_stability",
    "speed_severity_pooled",
)

CITY_CRASHES = PROCESSED_DATA_DIR / "barcelona_accidents.parquet"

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


@pytest.fixture(scope="module")
def pages(captions: dict[str, str]) -> dict[str, str]:
    """Every page of the site, built from the committed tables."""
    built = {slug: build(captions) for slug, build in PAGE_BUILDERS.items()}
    built["downloads"] = downloads.page_downloads(built)
    return built


def _text(page: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", page)).split())


def _table(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES_DIR / f"{name}.csv")


def _set(rows: dict[str, object], column: str, value: object) -> Change:
    """Give ``column`` the value (or what a function makes of the old one) in the rows whose
    columns hold ``rows``; the rows must exist."""

    def change(table: pd.DataFrame) -> pd.DataFrame:
        chosen = pd.Series(True, index=table.index)
        for key, wanted in rows.items():
            chosen &= table[key] == wanted
        assert chosen.any(), rows
        table.loc[chosen, column] = value(table.loc[chosen, column]) if callable(value) else value
        return table

    return change


def _fatal(dimension: str, label: str, events: int) -> Change:
    """Give one row of the Catalan fatal shares another number of fatal crashes, with the share
    and the interval that follow from it."""

    def change(table: pd.DataFrame) -> pd.DataFrame:
        chosen = (table.dimension == dimension) & (table.label == label)
        assert chosen.sum() == 1, (dimension, label)
        crashes = int(table.loc[chosen, "n"].iloc[0])
        low, high = wilson(pd.Series([events]), pd.Series([crashes]))
        table.loc[chosen, "events"] = events
        table.loc[chosen, ["share", "ci_low", "ci_high"]] = events / crashes, low[0], high[0]
        return table

    return change


def _all(*changes: Change) -> Change:
    def change(table: pd.DataFrame) -> pd.DataFrame:
        for one in changes:
            table = one(table)
        return table

    return change


ROAD, KIND, LIGHT = "road type", "crash subtype", "lighting"
LATER_MOTORCYCLES = {"group": "motorcycle", "measure": "fatal_involvement"}

# The page, the table changed, how, and the claim that must stop the build.
CASES: dict[str, tuple[Callable[[dict[str, str]], str], str, Change, str]] = {
    # Catalonia: the fatal shares are ranked by Fisher's exact test, not by their intervals.
    "dual carriageways told apart from conventional roads": (
        regional.page_catalonia,
        "cat_fatal_share",
        # The motorways' share stays the highest, and told apart only from the urban streets'.
        _all(
            _fatal(ROAD, "dual carriageway", 90),
            _fatal(ROAD, "motorway", 45),
            _fatal(ROAD, "rural track", 17),
        ),
        "a test cannot tell the fatal shares on dual carriageways and on conventional roads apart",
    ),
    "motorways told apart from conventional roads": (
        regional.page_catalonia,
        "cat_fatal_share",
        _fatal(ROAD, "motorway", 60),
        "a test tells the motorway share apart from the urban streets' alone",
    ),
    "DGT's other roads spread over the years": (
        regional.page_catalonia,
        "cat_road_type_by_year",
        _set({"source": "DGT", "year": 2023, "label": "other"}, "crashes", 40),
        "DGT's records code most of their 'other' roads' crashes in one year",
    ),
    "the motorways' ratio reaching 1 with DGT's other roads counted": (
        regional.page_catalonia,
        "cat_dgt_road_type_ratios",
        _set({"road_type": "motorway", "reference": "conventional or other road"}, "ratio_low", 1),
        "crashes on motorways were more often fatal than crashes on conventional roads",
    ),
    "dual carriageways told apart in DGT's coding": (
        regional.page_catalonia,
        "cat_dgt_road_type_ratios",
        _set({"road_type": "dual carriageway"}, "ratio_low", 1.01),
        "allowing for that it cannot be told from the share on conventional roads",
    ),
    "dual carriageways' share steady between years": (
        regional.page_catalonia,
        "cat_dgt_road_type_ratios",
        _set({"road_type": "dual carriageway"}, "dispersion", 1),
        "the fatal share on dual carriageways scatters between years",
    ),
    "pedestrians told apart on roads through towns": (
        regional.page_catalonia,
        "cat_fatal_share",
        _fatal("pedestrian involved, by zone", "through-town road, pedestrian involved", 70),
        "on roads through towns a test cannot tell the fatal share of crashes involving a",
    ),
    "pedestrians not told apart on urban streets": (
        regional.page_catalonia,
        "cat_fatal_share",
        _fatal("pedestrian involved, by zone", "urban street, pedestrian involved", 290),
        "within each of the two largest zones, interurban roads and urban streets, a test finds",
    ),
    "head-on collisions no less often fatal than others on urban streets": (
        regional.page_catalonia,
        "cat_fatal_share",
        _fatal("head-on collision, by zone", "urban street, head-on collision", 27),
        "on urban streets a test finds them less often fatal than the other crashes",
    ),
    "lit nights not told apart from clear daylight on urban streets": (
        regional.page_catalonia,
        "cat_fatal_share",
        _fatal("lighting, by zone", "urban street, night, adequate street lighting", 135),
        "most crashes under adequate street lighting are on urban streets, where a test finds",
    ),
    "through-town roads not told apart from urban streets": (
        regional.page_catalonia,
        "cat_fatal_share",
        _fatal("zone", "through-town road", 88),
        "through-town roads in between and told apart from both by a test",
    ),
    "a second vehicle about as often fatal as a heavy one": (
        regional.page_catalonia,
        "cat_fatal_share",
        _fatal("unit type involved", "other unit", 180),
        "the highest fatal share of any vehicle, by a test against each",
    ),
    "a second type of crash about as often fatal as head-on": (
        regional.page_catalonia,
        "cat_fatal_share",
        _fatal(KIND, "other run-off-road", 690),
        "the most often fatal type of crash, by a test against each other type",
    ),
    "unlit nights not told apart from overcast days": (
        regional.page_catalonia,
        "cat_fatal_share",
        _fatal(LIGHT, "daylight, overcast", 240),
        "the most often fatal of any lighting condition, by a test against each",
    ),
    "lit nights told apart from too few conditions": (
        regional.page_catalonia,
        "cat_fatal_share",
        _all(
            _fatal(LIGHT, "dawn or dusk", 118),
            _fatal(LIGHT, "daylight, overcast", 95),
        ),
        "a test tells them apart from most other lighting conditions",
    ),
    # Hospital admissions since 2019.
    "the rise in admissions gone without the towns the records hold only partly": (
        long_run.page_long_run,
        "dgt_audit_town_coverage",
        _set({"name": "Alicante", "year": 2025}, "admitted", 900),
        "without them the rise per tonne is smaller and still beyond ordinary variation",
    ),
    # The severity model.
    "a tenth of the crashes outside its interval": (
        models.page_severity_models,
        "sev_calibration",
        _set({"estimator": "model", "group": 5}, "mean_predicted", 0.5),
        "in every tenth of the crashes, the model's and the table's predictions lie inside",
    ),
    "a heavy vehicle's averaged ratio in the earlier years far from two": (
        models.page_severity_models,
        "sev_stability",
        _set({"subset": "2010-2016", "base": AVERAGE_BASE}, "ratio", 1.6),
        "in every variant and in both periods' refits a heavy vehicle goes with about twice",
    ),
    "a worked example the model puts too high or too low, and the page does not name": (
        models.page_severity_models,
        "sev_nearest_crashes",
        _set({"input": "users", "level": "heavy_vehicle"}, "model_mean", 0.2),
        "the model's mean lies outside the recorded interval for the crashes nearest the reference "
        "and the urban street, below it, and for no other row of the table",
    ),
    "a head-on collision clearly less often fatal from an urban street too": (
        models.page_severity_models,
        "sev_contrasts",
        _set({"base": "urban", "level": "head_on"}, "ratio_high", 0.98),
        "on an urban street the model finds no clear difference within a junction or for a head-on",
    ),
    "an urban street's interval that holds the model's ratio as often as the others": (
        models.page_severity_models,
        "sev_interval_coverage",
        _set({"level": "urban_street"}, "ratio_coverage", 0.95),
        "its interval holds the model's own less often than 95%, while those of the others",
    ),
    "a published choice that predicted worse": (
        models.page_severity_models,
        "sev_choices",
        lambda table: table.assign(
            validation_log_loss_with_provinces=table.validation_log_loss_without_provinces,
            validation_log_loss_without_provinces=table.validation_log_loss_with_provinces,
        ),
        "each of the published model's choices predicted the validation years better",
    ),
    "running off the road clear in the earlier years too": (
        models.page_severity_models,
        "sev_stability",
        _set(
            {"subset": "2010-2016", "base": "interurban", "level": "run_off_road"},
            "ratio_low",
            1.05,
        ),
        "of the worked examples, only running off the road is clear in one period alone, the later",
    ),
    # Vehicles: the figure's alternative text says both leaders per vehicle rank lower per km.
    "heavy trucks no lower per kilometre": (
        vehicles.page_vehicles,
        "q6_summary_2022",
        _set({"group": "heavy_truck"}, "fatal_involvement_per_bn_km", 30.0),
        "buses and heavy trucks lead per vehicle, and each ranks lower per kilometre",
    ),
    # The limit of the vehicles section in docs/FINDINGS.md gives the motorcycles' ratio on the
    # kilometres DGT estimated by another method, as lower and still large.
    "motorcycles as far ahead on a later year's other kilometres": (
        vehicles.page_vehicles,
        "q6_ratios_by_exercise",
        _set({**LATER_MOTORCYCLES, "year": 2025}, "ratio_per_bn_km", 10.2),
        "motorcycles' ratio to cars is lower than in the year compared here, and still far above",
    ),
    "motorcycles not far ahead on a later year's other kilometres": (
        vehicles.page_vehicles,
        "q6_ratios_by_exercise",
        _set({**LATER_MOTORCYCLES, "year": 2024}, "ratio_per_bn_km_low", 4.9),
        "motorcycles' ratio to cars is lower than in the year compared here, and still far above",
    ),
    # Seasons: the lead names every month whose deaths per day are clearly above the average.
    "September per day not clear of the average month": (
        seasons.page_seasons,
        "season_month_effects",
        _set({"exposure": "none", "month": 9}, "low", 0.99),
        "per day the months whose intervals lie above the average month are July, August and "
        "September, as per tonne of fuel",
    ),
    "October per day clear of the average month too": (
        seasons.page_seasons,
        "season_month_effects",
        _set({"exposure": "none", "month": 10}, "low", 1.01),
        "per day the months whose intervals lie above the average month are July, August and "
        "September, as per tonne of fuel",
    ),
    # The points licence: the placebo July nearest the true one.
    "no other July with a step near the true one's": (
        policy_page.page_policy,
        "q8_points_calendar_placebo",
        _set({"design": "weighted", "is_true": False}, "level_change", lambda old: old * 0.9),
        "its step is at least seven tenths of the true July's",
    ),
    # The long run: the rise a comparison of two years would find four times in five.
    "the printed rise found less often than the page says": (
        long_run.page_long_run,
        "risk_dispersion",
        _set({"outcome": "deaths_30d"}, "df_resid", 2),
        "a real rise of the size printed would be found as often as the page says",
    ),
    "as many Catalan crashes on urban crossings as before": (
        long_run.page_long_run,
        "dgt_audit_recodings",
        lambda table: table.assign(
            catalan_named_urban_crossing=table.catalan_named_urban_crossing.where(
                table.year < table.year.max(), (0.12 * table.catalan_named_crashes).round()
            )
        ),
        "the Catalan records code far fewer crashes on numbered roads as on urban crossings",
    ),
    # The sentence sets the last year against every year of a span that ends the year before.
    "as few Catalan crashes on urban crossings in the year before": (
        long_run.page_long_run,
        "dgt_audit_recodings",
        lambda table: table.assign(
            catalan_named_urban_crossing=table.catalan_named_urban_crossing.where(
                table.year != table.year.max() - 1, (0.05 * table.catalan_named_crashes).round()
            )
        ),
        "the Catalan records code far fewer crashes on numbered roads as on urban crossings",
    ),
    "the ring roads' crashes coded as urban in a year before the last too": (
        long_run.page_long_run,
        "dgt_audit_recodings",
        _set({"year": 2021}, "rondes_outside_urban", 60),
        "the years before code nearly all the crashes on the rondes as on interurban roads",
    ),
    # Drivers: exposure by time would give other ratios.
    "the same minutes per kilometre at every age": (
        drivers.page_drivers,
        "emef_exposure_contemporary",
        lambda table: table.assign(minutes_per_resident=1.5 * table.km_per_resident),
        "the minutes driven per kilometre differ by age and sex",
    ),
    # The national records: the heading sets location beside the crash type, above all else.
    "a conventional road's interval no clearer than the next term's": (
        severity.page_severity,
        "q3_location_contrasts",
        _set(
            {"outcome": "fatal", "zone": "interurban road", "road": "conventional"}, "or_low", 2.5
        ),
        "has an interval that reaches as far from 1 as the conventional interurban contrast's begins",
    ),
    # Factors: the heading names dual carriageways as the one road type that is not clear.
    "speed's ratio clear on dual carriageways too": (
        factors.page_factors,
        "speed_severity_pooled",
        _set({"road_type": "dual_carriageway"}, "ratio_low", 1.01),
        "the intervals lie above one on every road type but dual carriageways",
    ),
}


@pytest.mark.parametrize("case", CASES)
def test_a_statement_its_table_no_longer_supports_stops_the_build(
    case: str, mutate: Callable[[str, Change], None], captions: dict[str, str]
) -> None:
    page, table, change, claim = CASES[case]
    page(captions)
    mutate(table, change)
    with pytest.raises(ValueError, match=re.escape(claim)):
        page(captions)


def test_catalonia_names_the_lighting_it_cannot_tell_from_the_lowest(
    mutate: Callable[[str, Change], None], captions: dict[str, str]
) -> None:
    """The lowest fatal share is that of crashes under adequate street lighting, and the page says
    which other shares a test cannot tell it apart from; with none left, it says no more."""
    page = _text(regional.page_catalonia(captions))
    assert (
        "crashes on roads without street lighting were fatal in 28.1% of cases, the highest share "
        "of any lighting condition, and those under adequate street lighting in 9.8%, the lowest, "
        "though these numbers cannot tell that share apart from that of crashes in clear daylight "
        "(11.0%)."
    ) in page
    mutate("cat_fatal_share", _fatal(LIGHT, "daylight, clear", 2_100))
    page = _text(regional.page_catalonia(captions))
    assert "under adequate street lighting in 9.8%, the lowest. From 2017 the file codes" in page


def test_catalonia_says_how_the_citys_lit_streets_are_coded(captions: dict[str, str]) -> None:
    """The file codes Barcelona city's lit streets as adequately lit to 2016 and nearly always as
    inadequately lit since, so the page gives the two shares without them, from the counts by
    year and the shares of all the crashes."""
    shares = _table("cat_fatal_share")
    light = shares[shares.dimension == LIGHT].set_index("label")
    coding = _table("sev_condition_coding").set_index("check")
    city = coding.loc[CITY_CODED_POOR].set_index("year")
    assert (city.loc[:2016].crashes_coded_so == 0).all()
    assert city.loc[2017:].crashes_coded_so.sum() > 0.95 * city.loc[2017:].crashes.sum()
    lit, poor = (light.loc[f"night, {kind} street lighting"] for kind in ("adequate", "inadequate"))
    poor_fatal, poor_crashes = city.fatal_coded_so.sum(), city.crashes_coded_so.sum()
    elsewhere = [
        100
        * (lit.events - city.fatal.sum() + poor_fatal)
        / (lit.n - city.crashes.sum() + poor_crashes),
        100 * (poor.events - poor_fatal) / (poor.n - poor_crashes),
    ]
    page = _text(regional.page_catalonia(captions))
    assert (
        "From 2017 the file codes nearly all night crashes on Barcelona city's lit streets as under "
        "inadequate lighting, and none before ( coding breaks ); without those streets the shares "
        f"are {elsewhere[0]:.1f}% under adequate lighting, still the lowest, and "
        f"{elsewhere[1]:.1f}% rather than {100 * poor.share:.1f}% under inadequate lighting."
    ) in page


@pytest.mark.parametrize(
    ("estimate", "digits", "printed", "place"),
    [
        (0.1400, 1, "14.0%", "inside it"),
        (0.1240, 1, "12.4%", "below it"),
        (0.1590, 1, "15.9%", "above it"),
        # One decimal would print the estimate at an end of the interval, two do not.
        (0.1548, 2, "15.48%", "just inside it"),
        (0.1554, 2, "15.54%", "above it"),
        # Two decimals would print it there as well: one is enough, and the words say where it is.
        (0.15518, 1, "15.5%", "at its upper end"),
        (0.12553, 1, "12.6%", "at its lower end"),
    ],
)
def test_an_estimate_at_an_end_of_its_interval_is_said_to_lie_there(
    estimate: float, digits: int, printed: str, place: str
) -> None:
    row = pd.Series(
        {
            "mean_predicted": estimate,
            "prevalence": 0.13971,
            "observed_low": 0.12551,
            "observed_high": 0.15524,
        }
    )
    assert models._digits(row) == digits
    assert models._estimate_text(row).startswith(f"{printed} estimated and ")
    assert models._position(row) == place
    at_end = place.startswith("at its")
    words = (
        place.replace("its", "the interval's") if at_end else place.replace("it", "the interval")
    )
    assert models._position(row, "the interval") == words


@pytest.mark.skipif(
    not DGT_PROCESSED_CRASHES.exists() or not CITY_CRASHES.exists(),
    reason="run `python scripts/ingest.py` and `python scripts/microdata.py build` first",
)
def test_no_other_crash_record_holds_every_input_of_the_catalan_model(
    captions: dict[str, str],
) -> None:
    """Why the model is tested only within Catalonia. DGT's records hold no posted limit, and of the
    vehicles involved their number and, by kind, only the deaths; those of Barcelona's police hold
    neither the limit nor the light."""
    import pyarrow.parquet as pq

    dgt = pq.read_schema(DGT_PROCESSED_CRASHES).names
    assert not [name for name in dgt if re.search("VELOC|LIMIT", name.upper())]
    by_kind = [name for name in dgt if name.startswith("TOT_")]
    assert by_kind and all(name.endswith(("_MU24H", "_MU30DF")) for name in by_kind)
    assert [name for name in dgt if "VEHIC" in name.upper()] == ["TOTAL_VEHICULOS"]
    city = " ".join(pq.read_schema(CITY_CRASHES).names).lower()
    assert not re.search("veloc|limit|llum|il.?lumin|lighting", city)
    page = _text(models.page_severity_models(captions))
    assert (
        "No other source records all the model's inputs (the records of DGT, Spain's traffic "
        "authority, lack the posted limit and the kinds of vehicle involved), so it has been tested "
        "only on crashes from the same file"
    ) in page
    assert (
        "No other source records all the inputs of the Catalan severity model (DGT's records lack "
        "the posted limit and the kinds of vehicle involved), so it is tested only within the "
        "Catalan file"
    ) in _text(sources.page_sources(captions))


def test_the_model_page_gives_both_periods_and_its_notes_both_log_losses(
    captions: dict[str, str],
) -> None:
    """The one ratio of the worked examples that is clear in one period only is given with both
    intervals. Of the two forms the model could have taken, the page says that the other predicted
    less well by no more than chance, and the notes give both log losses."""
    page = _text(models.page_severity_models(captions))
    stability = _table("sev_stability").set_index(["base", "input", "level", "subset"])
    stability = stability.sort_index()

    def by_period(kind: str, level: str) -> tuple[str, str]:
        rows = stability.loc[("interurban", kind, level)]
        first, second = (
            f"{row.ratio:.2f} ({row.ratio_low:.2f}–{row.ratio_high:.2f})"
            for row in (rows.loc["2010-2016"], rows.loc["2017-2023"])
        )
        return first, second

    run_off = by_period("crash_type", "run_off_road")
    assert (
        "Refitted separately on 2010–2016 and on 2017–2023, six of the seven ratios in the table "
        "keep an interval on the same side of 1. That of a car running off the road is clear only "
        f"in the later years, at {run_off[0]} and then {run_off[1]}." in page
    )
    clear = {
        (kind, level): [
            1 if row.ratio_low > 1 else -1 if row.ratio_high < 1 else 0
            for row in stability.loc[("interurban", kind, level)]
            .loc[["2010-2016", "2017-2023"]]
            .itertuples()
        ]
        for kind, level in WORKED_EXAMPLES
    }
    assert clear.pop(("crash_type", "run_off_road")) == [0, 1]
    assert all(first == second != 0 for first, second in clear.values()), clear
    assert "reversed direction" not in page
    published = _table("sev_choices").iloc[-1]
    common, by_zone = published.validation_log_loss_common, published.validation_log_loss_by_zone
    better, worse = sorted((common, by_zone))
    years = published.validation_years.replace("-", "–")
    assert (
        f"predicted {years}, the years used to choose between the two, slightly less well, a "
        "difference within chance. It puts the reference crash at" in page
    )
    assert "about as well" not in page
    assert "log loss" not in page
    notes = _text(models.technical_notes(captions))
    assert f"(log loss {better:.4f} against {worse:.4f}, a difference within chance)" in notes


@pytest.mark.parametrize(
    ("low", "high", "wording"),
    [
        (0.002, 0.014, "a little better"),
        (-0.001, 0.014, "neither better nor worse beyond chance"),
        (-0.020, -0.004, "a little worse"),
    ],
)
def test_the_notes_word_the_trees_ranking_as_its_interval_does(
    low: float,
    high: float,
    wording: str,
    mutate: Callable[[str, Change], None],
    captions: dict[str, str],
) -> None:
    """Better or worse only where the interval of the trees' lead over the model excludes zero."""
    lead = {"subset": "2016-2023", "estimator": "boosted_trees", "metric": "roc_auc_minus_model"}
    mutate(
        "sev_comparison",
        lambda table: _set(lead, "high", high)(_set(lead, "low", low)(table)),
    )
    notes = _text(models.technical_notes(captions))
    assert f"gradient-boosted trees, ranked crashes {wording} (0.75)" in notes
    assert "about as well" not in notes


def test_the_vehicles_figure_is_described_in_the_order_of_its_rates(
    captions: dict[str, str],
) -> None:
    page = vehicles.page_vehicles(captions)
    alt = html.unescape(re.search(r'alt="(Slope chart[^"]*)"', page).group(1)).replace("\xa0", " ")
    rates = _table("q6_summary_2022")

    def ranking(column: str) -> list[str]:
        return [str(label).lower() for label in rates.sort_values(column, ascending=False).label]

    first, second = ranking("fatal_involvement_per_100k_vehicles")[:2]
    per_km = ranking("fatal_involvement_per_bn_km")
    assert f"Slope chart of {'six' if len(rates) == 6 else len(rates)} vehicle types" in alt
    assert f"{first.capitalize()} and {second} rank first and second per vehicle but lower" in alt
    assert f"the order from the top is {', '.join(per_km[:-1])}, then {per_km[-1]}." in alt


def _ranking(**counts: tuple[int, float]) -> pd.DataFrame:
    """Vehicle types with their crashes and kilometres, from the highest rate down."""
    rows = [
        {"label": label.replace("_", " ").capitalize(), "count": count, "vehicle_km": km}
        for label, (count, km) in counts.items()
    ]
    table = pd.DataFrame(rows)
    return table.iloc[(-table["count"] / table.vehicle_km).argsort(kind="stable")]


def test_the_order_of_two_rates_is_read_from_their_ratio() -> None:
    """Two rates whose own intervals overlap can still be told apart: 100 and 140 crashes over the
    same kilometres (81-122 and 118-165) give a ratio of 1.40 (1.08-1.81), p = 0.01."""
    apart = _ranking(vans=(140, 1.0), cars=(100, 1.0))
    assert figures._not_told_apart(apart) == []
    close = _ranking(vans=(120, 1.0), cars=(100, 1.0), buses=(10, 1.0))
    assert figures._not_told_apart(close) == [("vans", "cars")]
    # The few mopeds are told apart from neither neighbour, and the neighbours from each other.
    few = _ranking(vans=(140, 1.0), mopeds=(6, 0.05), cars=(100, 1.0))
    assert figures._not_told_apart(few) == [("vans", "mopeds"), ("mopeds", "cars")]
    # Every pair is tested, not neighbours alone: vans and mopeds are two ranks apart.
    far = _ranking(vans=(140, 1.0), cars=(100, 1.0), mopeds=(4, 0.05))
    assert figures._not_told_apart(far) == [("vans", "mopeds"), ("cars", "mopeds")]


def test_the_order_of_two_rates_allows_for_every_pair_compared() -> None:
    """The caption makes one statement of all the pairs, so each is corrected for the others: 135
    and 100 crashes over the same kilometres differ on their own (p = 0.03), and no longer beside
    two more pairs left open (0.08)."""
    alone = _ranking(vans=(135, 1.0), cars=(100, 1.0))
    assert figures._not_told_apart(alone) == []
    beside_open_pairs = _ranking(vans=(135, 1.0), cars=(100, 1.0), mopeds=(4, 0.05))
    assert figures._not_told_apart(beside_open_pairs) == [
        ("vans", "cars"),
        ("vans", "mopeds"),
        ("cars", "mopeds"),
    ]
    # Holm's method corrects for the pairs not yet told apart, so two clear ones cost nothing.
    beside_clear_pairs = _ranking(vans=(135, 1.0), cars=(100, 1.0), buses=(10, 1.0))
    assert figures._not_told_apart(beside_clear_pairs) == []


def test_the_vehicles_caption_names_the_pairs_it_cannot_tell_apart(tmp_path: Path) -> None:
    written: dict[str, str] = {}
    rates = _table("q6_rates_2022")

    def summary(name: str) -> pd.DataFrame:
        return rates.copy() if name == "q6_rates_2022" else summaries.SUMMARIES[name]()

    figures._vehicle_figures(tmp_path, written, summary)
    caption = written["v1_per_vehicle_vs_per_km"]
    assert caption == components.read_captions()["v1_per_vehicle_vs_per_km"]
    plain = caption.replace("\xa0", " ")
    assert (
        "Per kilometre the crash counts tell each type apart from every type ranked below it "
        "(exact tests at the 5% level that take each vehicle as independent, corrected by Holm's "
        "method for the 15 pairs), except mopeds from buses, buses from trucks over 3,500 kg, and "
        "vans and trucks up to 3,500 kg from cars (counts and intervals by type in the rates "
        "table)." in plain
    )
    assert "overlap" not in plain and "Only motorcycles" not in plain
    # The rates of another year than the kilometres' release, or a first type its count does not
    # tell apart from every other, stop the caption.
    motorcycles = rates.group == "motorcycle"
    rates.loc[motorcycles, "count"] //= 100
    rates.loc[motorcycles, "vehicle_km"] /= 100
    with pytest.raises(ValueError, match="no longer tell the first type per kilometre apart"):
        figures._vehicle_figures(tmp_path, {}, summary)
    rates["year"] += 1
    with pytest.raises(ValueError, match="do not rest on the release it cites"):
        figures._vehicle_figures(tmp_path, {}, summary)


def test_the_vehicles_page_ranks_mopeds_and_buses_by_their_estimates_alone(
    pages: dict[str, str],
) -> None:
    """The counts settle neither the order of the two nor that of buses and heavy trucks, so the
    page gives them the next highest estimates and says no more of their place."""
    rates = _table("q6_summary_2022").set_index("group")
    ranked = rates.sort_values("fatal_involvement_per_bn_km", ascending=False)
    assert set(ranked.index[1:3]) == {"moped", "bus"}
    counts = rates.fatal_involvement
    page = _text(pages["vehicles"])
    assert (
        "Mopeds and buses have the next highest estimates, but these rest on few vehicles in fatal "
        f"crashes ({counts['moped']} and {counts['bus']}): the rate for "
    ) in page
    assert ", so their order is not established." in page


def test_the_drivers_notes_say_when_an_interval_end_is_read(captions: dict[str, str]) -> None:
    from dgt_stats.site.numbers import MC_MARGIN, REACHES, side_of_one

    notes = _text(drivers.technical_notes(captions))
    assert MC_MARGIN == 3
    assert (
        "An end is read as above or below 1 only when it stands at least three Monte Carlo errors "
        "(the resampling's own) from 1." in notes
    )
    # As the pages read it: an end 2.9 errors above 1 reaches it.
    assert side_of_one(1.029, 1.4, 0.01, 0.01) == REACHES


def test_the_ordinals_read_as_english() -> None:
    said = {n: components._ordinal(n) for n in (1, 2, 3, 6, 7, 10, 11, 12, 13, 20, 21, 22, 23)}
    assert list(said.values()) == [
        "first", "second", "third", "sixth", "7th", "10th", "11th", "12th", "13th", "20th", "21st",
        "22nd", "23rd",
    ]  # fmt: skip
    assert [components._ordinal(n) for n in (101, 111, 112, 113, 121)] == [
        "101st",
        "111th",
        "112th",
        "113th",
        "121st",
    ]


def test_the_names_quoted_in_another_language_are_marked_with_theirs(
    pages: dict[str, str],
) -> None:
    """The yearbook's table is cited by its Spanish name and the EMEF survey by its authors as its
    dictionaries ask, in Catalan; each run of both languages is marked once."""
    traffic = components.mark_languages(components.esc(figures.ROAD_TRAFFIC_SOURCE))
    assert f'<span lang="es">{labels.ROAD_TRAFFIC_TABLE}</span>' in traffic
    page = pages["downloads"]
    cited = "ATM, Idescat i Institut Metròpoli"
    assert f'<span lang="ca">{cited}</span>' in page
    assert page.count(cited) == page.count(f'<span lang="ca">{cited}</span>')
    runs = (*components.SPANISH_RUNS, *components.CATALAN_RUNS)
    assert len(set(runs)) == len(runs)


def test_the_years_in_the_menu_and_the_list_of_pages_come_from_their_sources() -> None:
    licence = policy.INTERVENTIONS["points_licence"].date
    assert dict(components.ALL_PAGES)["policy"] == f"The {licence.year} points licence"
    questions = overview._page_questions()
    assert set(questions) == {slug for slug, _ in components.ALL_PAGES if slug != "index"}
    assert f"licence of {licence:%B %Y}," in questions["policy"]
    # The page does not say whether the licence changed deaths, so neither does its line.
    assert "cannot be attributed to it" in questions["policy"]
    assert "Whether" not in questions["policy"]
    years = _table("cat_frequency").year
    assert f"in Catalonia, {years.min()}–{years.max()}." in questions["catalonia"]
    first = _table("longrun_series").year.min()
    assert f"since {first} and since 2019" in questions["long-run"]
    # The months are read by their share of deaths, not by how deadly they are.
    assert "deadliest" not in questions["seasons"]


# The most words a page's opening summary holds.
SUMMARY_WORDS = 90
# The tools open with what they do, without a summary.
WITHOUT_SUMMARY = {"driver-risk", "crash-explorer"}


def test_every_page_opens_with_a_summary_of_ninety_words_at_most(pages: dict[str, str]) -> None:
    assert set(pages) == {slug for slug, _ in components.ALL_PAGES}
    lengths = {}
    for slug, page in pages.items():
        found = re.findall(r'<p class="summary">(.*?)</p>', page, re.S)
        assert len(found) == (0 if slug in WITHOUT_SUMMARY else 1), slug
        for text in found:
            lengths[slug] = len(_text(text).split())
    too_long = {slug: words for slug, words in lengths.items() if words > SUMMARY_WORDS}
    assert not too_long


def test_the_policy_page_gives_the_estimated_deaths_among_its_limits(
    pages: dict[str, str],
) -> None:
    """DGT counted deaths within 30 days only after the window closed, so every one the page reads
    is an estimate."""
    licence = policy.INTERVENTIONS["points_licence"]
    assert licence.post_end.year < risk_trends.DEATHS_30D_COUNTED_FROM
    limits = re.findall(r'<aside class="limit".*?</aside>', pages["policy"], re.S)
    (limit,) = [
        text
        for text in map(_text, limits)
        if "DGT, Spain's traffic authority, estimated the deaths" in text
    ]
    assert f"window, {licence.pre_start:%B %Y} to {licence.post_end:%B %Y}," in limit
    assert f"it has counted them only since {risk_trends.DEATHS_30D_COUNTED_FROM}." in limit


def test_the_drivers_page_names_its_exposure_as_distance(pages: dict[str, str]) -> None:
    assert (
        "Exposure here is distance: per hour at the wheel the ratios would differ, as the minutes "
        "driven per kilometre, estimated from the Barcelona-area survey, differ by age and sex."
    ) in _text(pages["drivers"])


def test_the_factors_page_ranks_the_road_types_by_their_estimated_ratios(
    pages: dict[str, str],
) -> None:
    ratios = _table("speed_severity_pooled").set_index("road_type").rate_ratio.drop("adjusted")
    assert (ratios.idxmax(), ratios.idxmin()) == ("urban", "dual_carriageway")
    page = _text(pages["factors"])
    number = re.findall(r'id="figure-([^"]+)"', pages["factors"]).index("f1_speed_severity") + 1
    assert (
        f"The estimated ratio (Figure {number} and the table above) was largest on urban "
        "streets, where" in page
    )
    assert ", and smallest on dual carriageways, where it is not clearly above one (" in page


def test_the_home_page_lists_what_the_crash_explorer_shows(pages: dict[str, str]) -> None:
    counts = dict(tool_crashes.OUTCOMES)
    assert counts["deaths"].startswith("Deaths ")
    *others, last = [label.lower() for _, label in tool_crashes.BREAKDOWNS]
    # The list of tools at the top and the list of pages say it in the same words.
    said = (
        f"Crash statistics explorer Spain's recorded {counts['crashes'].lower()}, "
        f"{counts['fatal'].lower()} and deaths by {', '.join(others)} and {last}."
    )
    assert _text(pages["index"]).count(said) == 2


def test_the_severity_figure_is_described_by_its_groups_and_their_intervals(
    pages: dict[str, str],
) -> None:
    groups = _table("sev_calibration")
    drawn = groups[groups.estimator.isin(("model", "road_x_crash_table"))]
    assert drawn.mean_predicted.between(drawn.observed_low, drawn.observed_high).all()
    alt = re.search(r'alt="(Dot chart of the observed share[^"]*)"', pages["severity-models"])
    text = html.unescape(alt.group(1))
    assert "; every group's prediction lies within the 95% interval of the share observed" in text
    # The one the interval holds by less than a tenth of a point is named, with its numbers.
    model = groups[groups.estimator == "model"]
    margin = np.minimum(
        model.mean_predicted - model.observed_low, model.observed_high - model.mean_predicted
    )
    near = model.loc[margin.idxmin()]
    assert (margin < 0.001).sum() == 1
    assert text.endswith(
        f" observed, that of the model's {near.group:.0f}th group just inside it "
        f"({100 * near.mean_predicted:.1f}% estimated and {100 * near.observed:.1f}% observed, "
        f"{100 * near.observed_low:.1f}–{100 * near.observed_high:.1f}%)."
    )


def test_the_speed_figure_cites_each_source_for_the_years_it_reads(tmp_path: Path) -> None:
    """DGT's report, which counts the crashes with a factor recorded, starts before the years the
    comparison pools; the crash records, which give the totals by road type, run on after them."""
    written: dict[str, str] = {}
    figures._factor_figures(tmp_path, written, _table)
    caption = written["f1_speed_severity"]
    assert caption == components.read_captions()["f1_speed_severity"]
    (pooled,) = _table("speed_severity_pooled").year.unique()
    counted = _table("factor_shares").year
    assert (
        f" Source: DGT, {labels.SPEED_REPORT_NAME} {counted.min()}–{counted.max()}; "
        f"DGT, {labels.MICRODATA_NAME} {pooled.replace('-', '–')}. n = " in caption
    )


def test_a_source_line_cites_the_yearly_tables_of_the_years_shown(
    captions: dict[str, str],
) -> None:
    """DGT publishes its statistical tables and its driver census a year at a time, and a figure
    cites those of the years its data cover, not every one the study holds."""
    (pooled,) = _table("drivers_sex_rates").years.unique()
    (compared,) = _table("q6_rates_2022").year.unique()
    latest = str(national.YEAR)
    years = {
        "a3_sex_ratios": str(pooled).replace("-", "–"),
        "dr1_involved_per_km": latest,
        "dr2_killed_per_involved": latest,
        "v1_per_vehicle_vs_per_km": str(compared),
    }
    for title, cited_by in {
        labels.TABLES_NAME: set(years),
        labels.CENSUS_NAME: {"a3_sex_ratios", "dr1_involved_per_km"},
    }.items():
        cited = {
            name: re.findall(rf"DGT, {re.escape(title)} ([\d–]+)", caption)
            for name, caption in captions.items()
            if title in caption
        }
        assert cited == {name: [years[name]] for name in cited_by}, title


def test_the_road_traffic_table_is_cited_by_the_number_its_reader_looks_for() -> None:
    """The file writes its title in capitals, the captions in running text."""
    assert io_traffic.ROAD_TRAFFIC_TABLE == labels.ROAD_TRAFFIC_TABLE.upper()
