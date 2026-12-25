import contextlib
import json
import re
import xml.etree.ElementTree as ElementTree
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.dates
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from dgt_stats import figures, plots, policy, seasonality, summaries
from dgt_stats.microdata import charts as microdata_charts
from dgt_stats.paths import TABLES_DIR

# build_all writes these from the summary tables plus missingness_by_year.csv; the Q3 ones need
# the model tables.
EXPECTED_FIGURES = {
    "l1_trend_projection",
    "l4_km_against_fuel",
    "m1_season_profile",
    "m2_month_effects",
    "m3_lockdown",
    "a3_sex_ratios",
    "f1_speed_severity",
    "f2_factor_shares",
    "v1_per_vehicle_vs_per_km",
    "p1_points_series",
    "p2_july_placebos",
    "d1_missingness",
}
EXPECTED_MODEL_FIGURES = {
    "s1_forest_fatal",
}
# The driver-age figures, drawn from the committed risk tables (scripts/exposure_risk.py).
EXPECTED_DRIVER_FIGURES = (
    {"dr1_involved_per_km", "dr2_killed_per_involved"}
    if (TABLES_DIR / "risk_national_rates.csv").exists()
    else set()
)
# The severity model's predicted-against-observed figure, drawn when its table is committed.
EXPECTED_SEVERITY_MODEL_FIGURES = (
    {"sev1_predicted_observed"} if (TABLES_DIR / "sev_calibration.csv").exists() else set()
)
_TABLES_PRESENT = all(
    (TABLES_DIR / f"{name}.csv").exists() for name in (*summaries.SUMMARIES, "missingness_by_year")
)


def _svg_ok(path: Path) -> None:
    assert path.exists() and path.suffix == ".svg"
    text = path.read_text(encoding="utf-8")
    assert "<svg" in text and len(text) > 1_000
    assert "dc:date" not in text  # no date stamp, so an unchanged figure does not churn on rebuild


def test_bar_shares_and_heatmap(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {"year": [2023, 2023, 2024, 2024], "group": ["a", "b", "a", "b"], "v": [1, 3, 2, 2]}
    )
    _svg_ok(plots.bar_shares(frame, "year", "group", "v", tmp_path / "bars.svg", "Bars"))
    matrix = pd.DataFrame([[0.1, 0.2], [0.3, 0.4]], index=["r1", "r2"], columns=["c1", "c2"])
    _svg_ok(plots.heatmap(matrix, tmp_path / "heat.svg", "Heat", percent=True))


def test_missingness_heatmap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    drawn = _capture_axes(monkeypatch)
    matrix = pd.DataFrame(
        [[1.0, 0.97], [0.9, 0.8], [0.5, None]], index=["A", "B", "C"], columns=[2016, 2017]
    )
    _svg_ok(plots.missingness_heatmap(matrix, tmp_path / "miss.svg", "Missing"))
    heat, bar = drawn[0]
    # The rows keep the matrix's order, the first at the top.
    assert [label.get_text() for label in heat.get_yticklabels()] == ["A", "B", "C"]
    # A binned scale with every band's edges labelled, 0% included.
    labels = [label.get_text() for label in bar.get_yticklabels()]
    assert labels == ["0%", "20%", "50%", "80%", "95%", "100%"]
    image = heat.get_images()[0]
    colours = {tuple(image.cmap(image.norm(v))) for v in (0.96, 1.0)}
    assert len(colours) == 1  # 96% and 100% fall in the same band
    assert image.cmap(image.norm(0.94)) != image.cmap(image.norm(0.96))


def _profile(rows: list[tuple[str, dict[str, float]]]) -> pd.DataFrame:
    """A missing-values table (``missingness_by_year``) for one year from per-field shares."""
    records = []
    for column, shares in rows:
        record = {"year": 2020, "column": column, "rows": 1000}
        for state in ("empty", "not_specified", "not_applicable", "unknown"):
            record[f"share_{state}"] = shares.get(state, 0.0)
        record["share_observed"] = 1 - sum(shares.values())
        records.append(record)
    return pd.DataFrame(records)


def test_the_missing_values_chart_leaves_not_applicable_out() -> None:
    from dgt_stats import codes

    profile = _profile(
        [
            ("DIA_SEMANA", {}),
            # The dictionary defines the island's empty cell as "No aplica".
            ("ISLA", {"empty": 0.9, "not_specified": 0.02}),
            # 998: left out of the denominator.
            ("ACERA", {"not_applicable": 0.8, "not_specified": 0.05}),
            # A presence field: every crash is recorded, a blank being the recorded "no".
            ("CONDICION_NIEBLA", {"empty": 0.9}),
            # The junction type, the right-of-way flags and the crossing road are not drawn.
            ("NUDO_INFO", {"empty": 0.6}),
            ("CARRETERA_CRUCE", {"empty": 0.97}),
            *[(column, {"not_specified": 0.6}) for column in codes.PRIORI_COLUMNS],
        ]
    )
    shown = figures.recorded_where_applicable(profile)[2020]
    names = figures.MISSINGNESS_FIELDS
    assert shown[names["ACERA"]] == pytest.approx(0.75)
    assert shown[names["ISLA"]] == pytest.approx(0.08 / 0.1)
    assert shown[names["CONDICION_NIEBLA"]] == pytest.approx(1.0)
    assert len(shown) == 4
    assert not any("_" in label for label in shown.index)
    # Most completely recorded first.
    assert list(shown) == sorted(shown, reverse=True)
    # A field without an English name stops the build.
    with pytest.raises(ValueError):
        figures.recorded_where_applicable(_profile([("NEW_FIELD", {})]))


def test_the_missing_values_chart_reads_fog_and_wind_as_always_recorded() -> None:
    profile_path = TABLES_DIR / "missingness_by_year.csv"
    if not profile_path.exists():
        pytest.skip("the missing-values table is not built")
    shown = figures.recorded_where_applicable(pd.read_csv(profile_path))
    names = figures.MISSINGNESS_FIELDS
    assert (shown.loc[[names["CONDICION_NIEBLA"], names["CONDICION_VIENTO"]]] == 1).all().all()
    assert not any(label.startswith(("Right of way", "Junction type")) for label in shown.index)


def test_caption_format() -> None:
    text = plots.caption("DGT", "2016–2024", "30-day deaths", 875_013)
    assert text == "Source: DGT. Period: 2016–2024. Definition: 30-day deaths. n = 875,013."
    text = plots.caption("DGT", "2016–2024", "30-day deaths", "15,441 deaths")
    assert text.endswith("n = 15,441 deaths.")


def test_percent_ticks_keep_the_decimals_they_need() -> None:
    assert [plots._percent_text(v) for v in (0, 0.025, 0.05, 0.075, 0.2)] == [
        "0%",
        "2.5%",
        "5%",
        "7.5%",
        "20%",
    ]
    assert plots._percent_text(0.05, decimals=1) == "5.0%"
    # Negative ticks carry a true minus sign, as the site's text does.
    assert [plots._percent_text(v, signed=True) for v in (-0.05, 0.0, 0.1)] == [
        "\u22125%",
        "0%",
        "+10%",
    ]
    assert plots._tick(-1500) == "\u22121,500" and plots._tick(-0.25) == "\u22120.25"


def test_series_styles_differ_beyond_colour() -> None:
    styles = [plots._series_style(i) for i in range(len(plots.CATEGORICAL))]
    assert len({(s["linestyle"], s.get("marker")) for s in styles}) == len(styles)


def test_dot_interval(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {"name": list("abcdef"), "v": [1, 3, 2, 5, 4, 6], "lo": [0.5] * 6, "hi": [7] * 6}
    )
    out = plots.dot_interval(
        frame,
        "name",
        "v",
        "lo",
        "hi",
        tmp_path / "dots.svg",
        "Dots",
        reference=3.5,
        reference_label="Spain",
    )
    _svg_ok(out)


def test_dot_interval_draws_a_range_behind_each_interval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A range across alternative assumptions is a broad light band behind the row's interval,
    # taken into the axis; a conditional estimate is a hollow dot; the legend names what is drawn.
    drawn = _capture_axes(monkeypatch)
    frame = pd.DataFrame(
        {
            "name": ["young", "reference", "old"],
            "v": [2.7, 1.0, 2.4],
            "lo": [2.5, 1.0, 2.0],
            "hi": [2.9, 1.0, 3.0],
            "rlo": [1.5, float("nan"), 0.6],
            "rhi": [3.6, float("nan"), 3.1],
            "kind": ["focal", "reference", "conditional"],
        }
    )
    out = plots.dot_interval(
        frame,
        "name",
        "v",
        "lo",
        "hi",
        tmp_path / "bands.svg",
        "Bands",
        reference=1.0,
        reference_row="reference",
        keep_order=True,
        log=True,
        style="kind",
        range_low="rlo",
        range_high="rhi",
        legend={"focal": "Estimate", "conditional": "Conditional", "range": "Range"},
    )
    _svg_ok(out)
    axis = drawn[0][0]
    bands = [
        c for c in axis.collections if list(c.get_linewidths()) == [plots.RANGE_BAND["linewidth"]]
    ]
    assert len(bands) == 2  # the reference row has no range
    low, high = axis.get_xlim()
    assert low < 0.6 and high > 3.6
    # The range is read against the denser ticks: 0.75, 1.5 and 3 between the doublings.
    assert {0.75, 1.5, 3.0} <= {round(t, 2) for t in axis.get_xticks()}
    hollow = [line for line in axis.lines if line.get_markerfacecolor() == plots.SURFACE]
    assert len(hollow) == 2  # the conditional estimate and the reference
    legend = axis.get_legend()
    assert [t.get_text() for t in legend.get_texts()] == ["Estimate", "Conditional", "Range"]


def test_dot_interval_can_keep_its_ticks_on_whole_numbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Deaths per 1,000 involved run from about 3 to 20: whole-number ticks, no needless decimals.
    drawn = _capture_axes(monkeypatch)
    frame = pd.DataFrame(
        {"name": list("abc"), "v": [4.1, 8.5, 15.9], "lo": [3.3, 6.5, 12.6], "hi": [5.1, 10.8, 20]}
    )
    plots.dot_interval(
        frame, "name", "v", "lo", "hi", tmp_path / "w.svg", "W", keep_order=True, integer_ticks=True
    )
    axis = drawn[0][0]
    axis.figure.canvas.draw()
    labels = [label.get_text() for label in axis.get_xticklabels() if label.get_text()]
    assert labels and all("." not in label for label in labels), labels


def test_ratio_charts_can_use_a_log_axis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Ratios on a log axis, so a halving and a doubling look the same size; the axes are
    # captured as each chart is saved.
    drawn = []
    save = plots.save

    def keep(fig, path):
        drawn.append([axis for axis in fig.axes])
        return save(fig, path)

    monkeypatch.setattr(plots, "save", keep)
    ratios = pd.DataFrame(
        {
            "name": ["a", "b", "c"],
            "v": [1.2, 1.9, 5.9],
            "lo": [1.0, 1.3, 5.1],
            "hi": [1.5, 2.8, 6.9],
        }
    )
    out = plots.dot_interval(
        ratios, "name", "v", "lo", "hi", tmp_path / "log.svg", "Log", reference=1.0, log=True
    )
    _svg_ok(out)
    axis = drawn[-1][0]
    assert axis.get_xscale() == "log"
    assert list(axis.get_xticks()) == [1.0, 2.0, 4.0]
    left, right = axis.get_xlim()
    assert left < 1.0 and right > 6.9
    odds = ratios.assign(
        panel=["p", "p", "q"], v=[0.6, 0.8, 0.7], lo=[0.5, 0.7, 0.6], hi=[0.7, 0.9, 1.1]
    )
    out = plots.dot_interval_panels(
        odds,
        "panel",
        "name",
        "v",
        "lo",
        "hi",
        tmp_path / "logpanels.svg",
        "Log panels",
        reference=1.0,
        from_zero=False,
        shared=True,
        log=True,
    )
    _svg_ok(out)
    for axis in drawn[-1]:
        if axis.get_xticks().size:
            assert axis.get_xscale() == "log"
            # Fewer than three doublings in range, so the ticks add 0.75 between them.
            assert list(axis.get_xticks()) == [0.5, 0.75, 1.0]


def test_charts_embed_the_glyphs_of_their_serif(tmp_path: Path) -> None:
    import base64
    import io

    from fontTools.ttLib import TTFont

    frame = pd.DataFrame(
        {
            "label": ["Línea à", "B (n=2)", "C"],
            "group": ["Heading one", "Heading one", "Heading two"],
            "v": [0.2, 0.4, 0.3],
            "lo": [0.1, 0.3, 0.2],
            "hi": [0.3, 0.5, 0.4],
        }
    )
    paths = [tmp_path / "first.svg", tmp_path / "second.svg"]
    for path in paths:
        plots.dot_interval(frame, "label", "v", "lo", "hi", path, "Dots", group="group")
    text = paths[0].read_text(encoding="utf-8")
    # The same chart twice is the same bytes: the embedded subsets carry no timestamp.
    assert text == paths[1].read_text(encoding="utf-8")
    # Text is set in the serif with a fallback, and both weights in use are embedded.
    assert "font-family: 'STIX Two Text', 'Times New Roman', serif" in text
    faces = dict(re.findall(r"font-weight:(\d+);src:url\(data:font/woff;base64,([^)]+)\)", text))
    assert set(faces) == {"400", "600"}
    # Each subset holds the characters the chart writes in that weight, accents included.
    regular = TTFont(io.BytesIO(base64.b64decode(faces["400"])))
    assert {ord(c) for c in "Línea à(n=2)"} <= set(regular.getBestCmap())
    heading = TTFont(io.BytesIO(base64.b64decode(faces["600"])))
    assert {ord(c) for c in "Heading one"} <= set(heading.getBestCmap())


def test_the_chart_fonts_hold_the_character_set_the_stylesheet_declares() -> None:
    """scripts/build_fonts.py cuts the committed subsets to ``style.UNICODE_RANGE``: each chart
    font holds every character of it that STIX Two Text has, and nothing else. The text font has
    no ≈, ≠, ≤ or ≥, so a range changed without re-cutting the fonts fails here."""
    from fontTools import subset
    from fontTools.ttLib import TTFont

    from dgt_stats.site.style import UNICODE_RANGE

    declared = set(subset.parse_unicodes(UNICODE_RANGE))
    for path in plots.CHART_FONT_FILES.values():
        held = set(TTFont(path).getBestCmap())
        assert held <= declared, path.name
        assert declared - held == {ord(c) for c in "≈≠≤≥"}, path.name


def test_forest_and_calibration(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "predictor": ["Zone", "Zone", "Zone", "Lighting", "Lighting"],
            "level": ["street", "interurban", "crossing", "daylight", "dark"],
            "odds_ratio": [1.0, 2.5, 1.3, 1.0, 1.8],
            "or_low": [1.0, 2.2, 1.0, 1.0, 1.6],
            "or_high": [1.0, 2.9, 1.7, 1.0, 2.0],
            "is_reference": [True, False, False, True, False],
        }
    )
    out = plots.forest(
        frame,
        "predictor",
        "level",
        "odds_ratio",
        "or_low",
        "or_high",
        tmp_path / "forest.svg",
        "Forest",
        reference_flag="is_reference",
    )
    _svg_ok(out)
    text = out.read_text(encoding="utf-8")
    assert "interurban" in text and "Lighting" in text
    # A level with no odds ratio (no crash of the outcome) is left out, not drawn as an empty row.
    separated = pd.concat(
        [
            frame,
            pd.DataFrame(
                [
                    {
                        "predictor": "Lighting",
                        "level": "not specified",
                        "odds_ratio": float("nan"),
                        "or_low": float("nan"),
                        "or_high": float("nan"),
                        "is_reference": False,
                    }
                ]
            ),
        ]
    )
    out = plots.forest(
        separated,
        "predictor",
        "level",
        "odds_ratio",
        "or_low",
        "or_high",
        tmp_path / "forest_separated.svg",
        "Forest",
        reference_flag="is_reference",
    )
    _svg_ok(out)
    assert "not specified" not in out.read_text(encoding="utf-8")
    cal = pd.DataFrame(
        {
            "outcome": ["fatal"] * 3 + ["serious"] * 3,
            "predicted": [0.005, 0.02, 0.08, 0.03, 0.1, 0.3],
            "observed": [0.006, 0.019, 0.085, 0.028, 0.11, 0.29],
        }
    )
    _svg_ok(plots.calibration(cal, "predicted", "observed", tmp_path / "cal.svg", "Cal", "outcome"))


def test_a_level_without_an_interval_is_drawn_as_its_marker_and_labelled_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drawn = _capture_axes(monkeypatch)
    # A marker alone looks like an interval too narrow to see, so the row's label says it has none;
    # a reference level never has one, and says nothing.
    frame = pd.DataFrame(
        {
            "predictor": ["Zone"] * 3,
            "level": ["street", "interurban", "crossing"],
            "odds_ratio": [1.0, 2.5, 1.3],
            "or_low": [float("nan"), 2.2, float("nan")],
            "or_high": [float("nan"), 2.9, float("nan")],
            "is_reference": [True, False, False],
        }
    )
    out = plots.forest(
        frame,
        "predictor",
        "level",
        "odds_ratio",
        "or_low",
        "or_high",
        tmp_path / "forest.svg",
        "Forest",
        reference_flag="is_reference",
    )
    _svg_ok(out)
    paths = re.findall(r'\bd="([^"]*)"', out.read_text(encoding="utf-8"))
    assert paths and not any("nan" in path.lower() for path in paths)
    axis = drawn[0][0]
    labels = [label.get_text().strip() for label in axis.get_yticklabels()]
    assert labels == ["Zone", "street", "interurban", "crossing (no interval)"]
    # One marker a row at its odds ratio, and a whisker only on the row with an interval.
    markers = [line.get_xdata()[0] for line in axis.get_lines() if line.get_marker() != "None"]
    assert markers == [1.0, 2.5, 1.3]
    whiskers = [segment[:, 0].tolist() for c in axis.collections for segment in c.get_segments()]
    assert whiskers == [[1.0, 1.0], [2.2, 2.9], [1.3, 1.3]]


def test_dot_interval_panels_and_slope(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "panel": ["p", "p", "p", "q", "q", "q"],
            "name": ["a", "b", "c"] * 2,
            "v": [1, 3, 2, 10, 30, 20],
            "lo": [0.5, 2, 1, 5, 20, 10],
            "hi": [2, 4, 3, 15, 40, 30],
        }
    )
    out = plots.dot_interval_panels(
        frame,
        "panel",
        "name",
        "v",
        "lo",
        "hi",
        tmp_path / "panels.svg",
        "Panels",
        order=["b", "c", "a"],
        xlabel="per unit",
    )
    _svg_ok(out)
    ranks = pd.DataFrame({"name": list("abc"), "left": [1.0, 2.0, 3.0], "right": [3.0, 1.0, 2.0]})
    out = plots.slope(
        ranks, "name", "left", "right", tmp_path / "slope.svg", "Slope", "Left", "Right"
    )
    _svg_ok(out)


def test_intervention_and_placebo_dots(tmp_path: Path) -> None:
    periods = pd.date_range("2005-01-01", "2007-12-01", freq="MS")
    frame = pd.DataFrame(
        {
            "period": list(periods) * 2,
            "group": ["a"] * len(periods) + ["b"] * len(periods),
            "deaths": list(range(36)) * 2,
            "fitted": list(range(36)) * 2,
            "counterfactual": [v + 3 for v in range(36)] * 2,
        }
    )
    out = plots.intervention(
        frame,
        "period",
        "deaths",
        "fitted",
        "counterfactual",
        tmp_path / "its.svg",
        "ITS",
        pd.Timestamp("2006-07-01"),
        "July 2006",
        facet="group",
        shaded=[(pd.Timestamp("2007-06-01"), pd.Timestamp("2007-12-01"), "later")],
    )
    _svg_ok(out)
    out = plots.intervention(
        frame[frame.group == "a"],
        "period",
        "deaths",
        "fitted",
        "counterfactual",
        tmp_path / "its_single.svg",
        "ITS",
        pd.Timestamp("2006-07-01"),
        "July 2006",
    )
    _svg_ok(out)
    placebo = pd.DataFrame(
        {
            "label": ["Jan", "Feb", "Mar"],
            "v": [-0.1, 0.02, 0.05],
            "lo": [-0.2, -0.05, -0.01],
            "hi": [0.0, 0.09, 0.11],
            "is_true": [True, False, False],
        }
    )
    out = plots.dot_interval(
        placebo,
        "label",
        "v",
        "lo",
        "hi",
        tmp_path / "placebo.svg",
        "Placebo",
        percent=True,
        reference=0,
        highlight="is_true",
        keep_order=True,
    )
    _svg_ok(out)


def test_intervention_enlarges_the_months_after_the_break(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drawn = _capture_axes(monkeypatch)
    periods = pd.date_range("2000-01-01", "2007-11-01", freq="MS")
    frame = pd.DataFrame(
        {
            "period": periods,
            "deaths": [400 + (i % 12) * 10 for i in range(len(periods))],
            "fitted": [400.0] * len(periods),
            "cf": [410.0] * len(periods),
            "alt": [420.0] * len(periods),
        }
    )
    names = {"observed": "Observed deaths", "fitted": "Fitted model", "counterfactual": "Main"}
    for narrow in (False, True):
        with plots.narrow() if narrow else contextlib.nullcontext():
            _svg_ok(
                plots.intervention(
                    frame,
                    "period",
                    "deaths",
                    "fitted",
                    "cf",
                    tmp_path / f"zoom_{narrow}.svg",
                    "Zoom",
                    pd.Timestamp("2006-07-01"),
                    "1 July 2006",
                    alternative=("alt", "Straight"),
                    names=names,
                    zero_based=False,
                    zoom_from=pd.Timestamp("2005-01-01"),
                )
            )
    for axes in drawn:
        overview, zoom = axes[:2]
        # The value axes start near the data, not at zero.
        assert overview.get_ylim()[0] > 300 and zoom.get_ylim()[0] > 300
        # The second panel holds the enlarged months only.
        left, right = zoom.get_xlim()
        assert matplotlib.dates.num2date(left).year == 2004
        assert matplotlib.dates.num2date(right) < matplotlib.dates.num2date(overview.get_xlim()[1])
        # One name for each line, as given.
        legend = axes[0].figure.legends or [axes[1].get_legend()]
        texts = [text.get_text().replace("\n", " ") for text in legend[0].get_texts()]
        assert texts == ["Observed deaths", "Fitted model", "Main", "Straight"]
    with pytest.raises(ValueError):
        plots.intervention(
            frame.assign(group="a"),
            "period",
            "deaths",
            "fitted",
            "cf",
            tmp_path / "bad.svg",
            "Bad",
            pd.Timestamp("2006-07-01"),
            "July",
            facet="group",
            zoom_from=pd.Timestamp("2005-01-01"),
        )


def test_hidden_bar_series_count_in_the_total_but_are_not_drawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drawn = _capture_axes(monkeypatch)
    frame = pd.DataFrame({"year": [2023] * 3, "status": ["a", "b", "rare"], "drivers": [50, 49, 1]})
    plots.bar_shares(
        frame,
        "year",
        "status",
        "drivers",
        tmp_path / "bars.svg",
        "Bars",
        order=["a", "b"],
        hidden=("rare",),
    )
    axis = drawn[0][0]
    assert [text.get_text() for text in axis.get_legend().get_texts()] == ["a", "b"]
    tops = [patch.get_y() + patch.get_height() for patch in axis.patches]
    assert max(tops) == pytest.approx(0.99)


def test_dot_rows_without_a_value_are_notes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drawn = _capture_axes(monkeypatch)
    frame = pd.DataFrame(
        {
            "label": ["2004", "2005: left out", "2006"],
            "v": [0.01, None, -0.1],
            "lo": [-0.02, None, -0.15],
            "hi": [0.04, None, -0.05],
            "is_true": [False, False, True],
        }
    )
    plots.dot_interval(
        frame,
        "label",
        "v",
        "lo",
        "hi",
        tmp_path / "notes.svg",
        "Notes",
        percent=True,
        reference=0.0,
        highlight="is_true",
        keep_order=True,
    )
    axis = drawn[0][0]
    assert [label.get_text() for label in axis.get_yticklabels()] == [
        "2004",
        "2005: left out",
        "2006",
    ]
    # Two markers, none at the note's row.
    points = [
        (x, y)
        for line in axis.get_lines()
        if line.get_marker() not in (None, "None", "")
        for x, y in zip(line.get_xdata(), line.get_ydata())
    ]
    assert len(points) == 2 and all(y != 1 for _, y in points)


def test_breaks_are_marked_and_a_series_that_always_breaks_is_unjoined(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drawn = _capture_axes(monkeypatch)
    years = list(range(2014, 2020))
    frame = pd.DataFrame(
        {
            "factor": ["A"] * 12,
            "zone": ["x"] * 6 + ["y"] * 6,
            "year": years * 2,
            "share": [0.1] * 12,
            # x breaks once, after 2016; y breaks at every year.
            "segment": [0, 0, 0, 1, 1, 1] + list(range(6)),
        }
    )
    plots.segmented_small_multiples(
        frame, "factor", "year", "share", "zone", "segment", tmp_path / "f.svg", "F"
    )
    marks = [line for line in drawn[0][0].get_lines() if line.get_marker() == "|"]
    assert len(marks) == 1 and marks[0].get_xdata()[0] == pytest.approx(2016.5)


@dataclass(frozen=True)
class EveryDrawing:
    """Every registered figure, drawn at both widths into ``folder``. ``axes`` holds the axes of
    each drawing as it was saved, by its path below the folder; ``end_labels`` the lines whose
    names stand at their ends, each with the axis, the position of its last point and its label."""

    folder: Path
    frames: dict[str, pd.DataFrame]
    captions: dict[str, str]
    axes: dict[str, list] = field(default_factory=dict)
    end_labels: list[tuple[object, tuple[float, float], object]] = field(default_factory=list)


@pytest.fixture(scope="module")
def every_drawing(tmp_path_factory: pytest.TempPathFactory) -> EveryDrawing:
    if not _TABLES_PRESENT:
        pytest.skip("run `python scripts/analyse.py tables` first")
    folder = tmp_path_factory.mktemp("figures")
    frames = {name: pd.read_csv(TABLES_DIR / f"{name}.csv") for name in summaries.SUMMARIES}
    built = EveryDrawing(folder, frames, {})
    save, end_labels = plots.save, plots._end_labels

    def keep(fig, path):
        built.axes[str(path.relative_to(folder))] = list(fig.axes)
        return save(fig, path)

    def keep_labels(axis, entries, *args, **kwargs):
        before = len(axis.texts)
        end_labels(axis, entries, *args, **kwargs)
        for (x, y, *_), label in zip(entries, axis.texts[before:], strict=True):
            built.end_labels.append((axis, (x, y), label))

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(plots, "save", keep)
        patch.setattr(plots, "_end_labels", keep_labels)
        built.captions.update(figures.build_all(folder, frames=frames))
    return built


def test_build_all_writes_every_registered_figure(
    every_drawing: EveryDrawing, tmp_path: Path
) -> None:
    frames, captions = every_drawing.frames, every_drawing.captions
    # The regional figures are whatever the microdata chart module draws from its tables.
    regional: dict[str, str] = {}
    microdata_charts.build(tmp_path, regional)
    tmp_path = every_drawing.folder
    expected = (
        EXPECTED_FIGURES
        | (EXPECTED_MODEL_FIGURES if summaries.model_tables_present() else set())
        | EXPECTED_SEVERITY_MODEL_FIGURES
        | EXPECTED_DRIVER_FIGURES
        | set(regional)
    )
    assert set(captions) == expected
    assert {p.stem for p in tmp_path.glob("*.svg")} == expected
    for name in expected:
        _svg_ok(tmp_path / f"{name}.svg")
    # Every figure is also drawn for a phone's column, no wider than the column allows, with
    # every piece of text at the size of the tick labels or larger.
    narrow = tmp_path / "narrow"
    assert {p.stem for p in narrow.glob("*.svg")} == expected
    for name in expected:
        _svg_ok(narrow / f"{name}.svg")
        width, smallest = _svg_width_and_smallest_text(narrow / f"{name}.svg")
        assert width <= plots.NARROW_MAX_POINTS, name
        assert smallest >= plots.TICK_SIZE, name
        # Shown 334 px wide (a 390 px phone, inside the dark theme's chart box), the smallest
        # text is 11 px or more.
        assert smallest * 334 / width >= 11, name
        assert width < figures.svg_width(tmp_path / f"{name}.svg"), name
    saved = json.loads((tmp_path / "captions.json").read_text(encoding="utf-8"))
    assert saved == captions
    # A count says what it counts.
    bare = [name for name, caption in captions.items() if re.search(r" n = [\d,]+\.", caption)]
    assert not bare, bare
    # A figure drawn from a table that rests on CORES's data ends its caption with the notice
    # CORES's terms require and the date the workbook states, and names CORES among its sources;
    # no other caption carries it.
    from dgt_stats import dictionary, io_traffic, labels

    notice = f" {io_traffic.cores_notice()}."
    for name, caption in captions.items():
        from_cores = any(
            "cores" in dictionary.TABLES[table].sources for table in dictionary.FIGURE_TABLES[name]
        )
        assert caption.endswith(notice) == from_cores, name
        assert (figures.FUEL_SOURCE in caption) == from_cores, name
    assert sum(caption.endswith(notice) for caption in captions.values()) >= 6
    # The Catalan charts cite the crash file in the form its licence requires.
    catalan = {name for name in captions if name.startswith(("cat", "sev"))}
    assert {"cat1_fatal_by_road", "sev2_held_out"} <= catalan
    for name in catalan:
        assert f"Source: {labels.SCT_CITATION}, " in captions[name], name
    # n is counted from the frame each figure draws and says what it counts.
    n_speed = int(frames["speed_severity_pooled"].speed_crashes.sum())
    assert captions["f1_speed_severity"].endswith(
        f"n = {n_speed:,} crashes with inappropriate speed recorded."
    )
    # The adjusted ratio's interval is for its weighting of the road types, not an allowance for
    # how much they differ.
    assert "is not a range for any one of them" in captions["f1_speed_severity"]
    assert "also for the differences between road types" not in captions["f1_speed_severity"]
    if EXPECTED_DRIVER_FIGURES:
        severity = pd.read_csv(TABLES_DIR / "risk_severity_and_licences.csv")
        n_involved = int(severity[severity.group != "65+"].involved.sum())
        assert captions["dr2_killed_per_involved"].endswith(f"n = {n_involved:,} drivers involved.")
        # The per-km chart shows each estimate, its sampling interval and its range under other
        # assumptions. The caption says what the marks are and which figures rest on Madrid's
        # split, and the chart's legend says what it draws. The ratios and the ranges, and where a
        # difference is not established or only suggested, stand in the page's table, its list and
        # the chart's alternative text (test_site.py), so the caption repeats no figure.
        caption = captions["dr1_involved_per_km"].split(" Source: ")[0]
        assert "95% sampling interval (line)" in caption
        assert "range under other assumptions (band)" in caption
        assert caption.endswith(
            "at 65–74 and 75 and over (hollow dots) they also rest on the Madrid survey's split of "
            "the 65-and-over kilometres at 75, so those figures are conditional on it."
        )
        assert not re.search(r"\d\.\d", caption)
        for chart in (tmp_path, narrow):
            labels = re.findall(
                r"<text[^>]*>([^<]+)</text>", (chart / "dr1_involved_per_km.svg").read_text()
            )
            for entry in (
                "Estimate, 95% sampling interval",
                "Also rests on Madrid&#39;s split at 75",
                "Range under other assumptions",
            ):
                assert entry in labels or entry.replace("&#39;", "'") in labels, (chart, entry)


_SVG = "{http://www.w3.org/2000/svg}"
_XLINK = "{http://www.w3.org/1999/xlink}href"


def _style(element: ElementTree.Element) -> dict[str, str]:
    parts = (part.split(":", 1) for part in (element.get("style") or "").split(";") if ":" in part)
    return {name.strip(): value.strip() for name, value in parts}


def _covered_intervals(path: Path) -> Iterator[tuple[float, str]]:
    """Read from an SVG: for each interval with its own marker, how far in points its longer arm
    reaches past the marker's outer edge (nothing of it shows at 0 or less) and the marker's fill.
    An interval is a two-point line of at most 5 pt (a range band is wider) and its marker is the
    one that stands on it; a row without an interval is a line of no length and is passed over."""
    root = ElementTree.fromstring(path.read_text(encoding="utf-8"))
    shapes = {e.get("id"): e for e in root.iter(f"{_SVG}path") if e.get("id")}
    axes = [g for g in root.iter(f"{_SVG}g") if re.fullmatch(r"axes_\d+", g.get("id") or "")]
    for group in axes:
        markers = []
        for use in group.iter(f"{_SVG}use"):
            shape = shapes[use.get(_XLINK)[1:]]
            look = {**_style(shape), **_style(use)}
            numbers = [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", shape.get("d"))]
            edge = float(look.get("stroke-width", 1)) if look.get("stroke") != "none" else 0
            radius = max(map(abs, numbers)) + edge / 2
            markers.append((float(use.get("x")), float(use.get("y")), radius, look.get("fill")))
        for lines in group.iter(f"{_SVG}g"):
            if not (lines.get("id") or "").startswith("LineCollection"):
                continue
            for line in lines.iter(f"{_SVG}path"):
                numbers = [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", line.get("d") or "")]
                if len(numbers) != 4 or float(_style(line).get("stroke-width", 1)) > 5:
                    continue
                (x0, y0), (x1, y1) = numbers[:2], numbers[2:]
                level = abs(y0 - y1) < 1e-6
                low, high = sorted((x0, x1) if level else (y0, y1))
                for x, y, radius, fill in markers:
                    along, across = (x, y - y0) if level else (y, x - x0)
                    if high > low and abs(across) < 0.01 and low - 0.01 <= along <= high + 0.01:
                        yield max(along - low, high - along) - radius, fill
                        break


def _svg_text(path: Path) -> str:
    root = ElementTree.fromstring(path.read_text(encoding="utf-8"))
    words = (" ".join(text.itertext()) for text in root.iter(f"{_SVG}text"))
    return " ".join(" ".join(words).split())


def test_a_drawing_whose_dot_covers_its_interval_says_so_and_no_other_does(
    every_drawing: EveryDrawing,
) -> None:
    # A caption promises 95% intervals; a short one can lie wholly under its own dot, most often in
    # the phone version. The drawing itself then says what a dot without a line means.
    said, intervals = set(), 0
    for path in sorted(every_drawing.folder.rglob("*.svg")):
        name = str(path.relative_to(every_drawing.folder))
        # An open ring is see-through: its interval shows inside it.
        reaches = [reach for reach, fill in _covered_intervals(path) if fill != "none"]
        intervals += len(reaches)
        note = plots.HIDDEN_INTERVAL_NOTE in _svg_text(path)
        if any(reach <= 0 for reach in reaches):
            assert note, name
        if note:
            assert min(reaches) < plots.SHOWN_POINTS + 0.01, name
            said.add(name)
    assert intervals > 300  # both widths of every chart of estimates were read
    # In the wide a3 the first panel shows eight bare dots; the phone's narrower axes hide more.
    assert "a3_sex_ratios.svg" in said and "narrow/cat1_fatal_by_road.svg" in said
    assert "cat1_fatal_by_road.svg" not in said
    # A level that has no interval at all is labelled so, and the note excepts it.
    if "narrow/s1_forest_fatal.svg" in every_drawing.axes:
        text = _svg_text(every_drawing.folder / "narrow" / "s1_forest_fatal.svg")
        assert f"{plots.HIDDEN_INTERVAL_NOTE}, except where its label says it has none" in text


def test_a_marker_that_hides_its_interval_is_noted_only_where_it_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drawn = _capture_axes(monkeypatch)
    rows = pd.DataFrame(
        {
            "name": ["short", "long", "reference"],
            "v": [1.5, 2.0, 1.0],
            "lo": [1.49, 1.0, 1.0],
            "hi": [1.51, 3.0, 1.0],
            "kind": ["focal", "focal", "reference"],
        }
    )

    def draw(frame: pd.DataFrame, name: str) -> str:
        plots.dot_interval(
            frame, "name", "v", "lo", "hi", tmp_path / name, "T", xlabel="Ratio", style="kind"
        )
        return drawn[-1][0].get_xlabel()

    assert draw(rows, "a.svg") == f"Ratio\n{plots.HIDDEN_INTERVAL_NOTE}"
    # The reference has no interval to hide, and the long one shows.
    assert draw(rows.drop(index=0), "b.svg") == "Ratio"
    # The note speaks of filled dots only, so a hollow one may not hide an interval.
    with pytest.raises(ValueError, match="a hollow marker hides its interval"):
        draw(rows.assign(kind=["conditional", "focal", "reference"]), "c.svg")


def test_the_note_on_hidden_intervals_moves_a_wide_charts_legend_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The legend stands at a fixed offset below the axes, where the lines of the note would meet it
    # in a chart of few rows: it keeps its distance from the label instead.
    drawn = _capture_axes(monkeypatch)
    rows = pd.DataFrame({"name": list("abc"), "v": 1.5, "lo": 1.0, "hi": 2.0})
    distances = []
    for low, high in ((1.0, 2.0), (1.499, 1.501)):
        rows.loc[0, ["lo", "hi"]] = low, high
        plots.dot_interval(
            rows,
            "name",
            "v",
            "lo",
            "hi",
            tmp_path / "legend.svg",
            "T",
            xlabel="Ratio",
            legend={"focal": "Estimate with 95% interval"},
        )
        axis = drawn[-1][0]
        axis.figure.draw_without_rendering()
        label, legend = axis.xaxis.label, axis.get_legend()
        assert (plots.HIDDEN_INTERVAL_NOTE in label.get_text()) == (low > 1.0)
        distances.append(label.get_window_extent().y0 - legend.get_window_extent().y1)
    assert distances[0] > 0 and distances[1] == pytest.approx(distances[0])


def test_every_numeric_axis_has_at_least_three_labelled_ticks(every_drawing: EveryDrawing) -> None:
    # With two numbers a reader cannot place a value on the far side of them.
    numbers = 0
    for name, axes in every_drawing.axes.items():
        for number, axis in enumerate(axes, 1):
            for scale in (axis.xaxis, axis.yaxis):
                low, high = sorted(scale.get_view_interval())
                shown = [
                    tick.label1.get_text()
                    for tick in scale.get_major_ticks()
                    if tick.label1.get_visible() and low <= tick.get_loc() <= high
                ]
                shown = [text for text in shown if text]
                if shown and all(re.fullmatch(r"[−+]?[\d.,]+[%×]?", text) for text in shown):
                    numbers += 1
                    assert len(shown) >= 3, (name, number, shown)
    assert numbers > 60


def test_a_label_at_the_end_of_a_line_stands_nearest_its_own_line(
    every_drawing: EveryDrawing,
) -> None:
    by_axis: dict[object, list] = {}
    for axis, end, label in every_drawing.end_labels:
        by_axis.setdefault(axis, []).append((end, label))
    assert max(map(len, by_axis.values())) >= 4  # the monthly profile's four lines
    for axis, entries in by_axis.items():
        ends = [axis.transData.transform(end)[1] for end, _ in entries]
        for own, (_, label) in zip(ends, entries, strict=True):
            at = axis.transData.transform(label.xy)[1]
            assert min(ends, key=lambda end: abs(end - at)) == own, label.get_text()


def test_a_phones_month_charts_name_their_lines_in_a_legend(every_drawing: EveryDrawing) -> None:
    # Four wrapped names pushed apart at a narrow chart's December end stood beside the ends of
    # other lines; the legend ties each name to its line's colour, dash and marker.
    for name in ("m1_season_profile", "m3_lockdown"):
        (wide,), (narrow,) = (every_drawing.axes[f"{at}{name}.svg"] for at in ("", "narrow/"))
        assert wide.get_legend() is None and not wide.figure.legends
        assert not [label for axis, _, label in every_drawing.end_labels if axis is narrow]
        (legend,) = narrow.figure.legends
        named = {
            text.get_text().replace("\n", " "): handle
            for text, handle in zip(legend.get_texts(), legend.legend_handles, strict=True)
        }
        lines = {line.get_label(): line for line in narrow.get_lines() if len(line.get_xdata()) > 2}
        assert set(named) == {name for name in lines if not name.startswith("_")}
        for label, handle in named.items():
            for look in ("get_color", "get_linestyle", "get_marker"):
                assert getattr(handle, look)() == getattr(lines[label], look)(), (name, label)


def test_a_month_chart_draws_its_own_series_over_the_others(every_drawing: EveryDrawing) -> None:
    # Deaths all but coincide with road fuel in January and with the motorway traffic in February:
    # drawn first, their markers lay under the others'.
    for name in ("m1_season_profile", "m3_lockdown"):
        for at in ("", "narrow/"):
            (axis,) = every_drawing.axes[f"{at}{name}.svg"]
            lines = {
                line.get_label(): line for line in axis.get_lines() if len(line.get_xdata()) > 2
            }
            deaths = lines.pop("Deaths, all roads")
            assert deaths.get_color() == plots.ACCENT and lines
            assert all(deaths.get_zorder() > line.get_zorder() for line in lines.values()), (
                at + name
            )


def test_a_dot_at_the_end_of_an_axis_stands_clear_of_its_rows_label(
    every_drawing: EveryDrawing,
) -> None:
    # A share of 0% puts its dot on the axis's left end, half of it outside the axes, where the
    # label of its row ends: in Barcelona's charts the two touched.
    at_the_end, close = 0, {}
    for name, axes in every_drawing.axes.items():
        for axis in axes:
            axis.figure.draw_without_rendering()
            point = axis.figure.dpi / 72
            boxes = [t.get_window_extent() for t in axis.get_yticklabels() if t.get_text().strip()]
            for dots in axis.get_lines():
                if dots.get_linestyle() != "None":
                    continue
                radius = (dots.get_markersize() + dots.get_markeredgewidth()) / 2
                for x, y in axis.transData.transform(dots.get_xydata()):
                    at_the_end += abs(x - axis.bbox.x0) < 0.01
                    for box in boxes:
                        if box.y0 <= y <= box.y1:
                            gap = (x - box.x1) / point - radius
                            close[name] = min(gap, close.get(name, gap))
    assert at_the_end and min(close.values()) >= 2, min(close, key=close.get)


def _words(text: str) -> str:
    return " ".join(text.split())


def _estimates(axis) -> list[tuple[float, ...]]:
    """The dots of a chart of estimates, each with the two ends of its interval."""
    ends = {
        round(float(start[1]), 6): (float(start[0]), float(end[0]))
        for collection in axis.collections
        if collection.get_linewidths()[0] < 5  # the band of a range is wider
        for start, end in collection.get_segments()
    }
    return sorted(
        (float(x), *ends[round(float(y), 6)])
        for dots in axis.get_lines()
        if dots.get_linestyle() == "None"
        for x, y in dots.get_xydata()
    )


def _lines(axis) -> dict[str, list[float]]:
    """The values of each line of a chart, left to right, by its name, and the heights of its
    shaded range. A series drawn in pieces names the first one only, so the others go by their
    colour; reference lines (two points, no marker) and the marks of a break are left out."""
    names: dict[str, str] = {}
    points: dict[str, list[tuple]] = {}
    for line in axis.get_lines():
        marker, name, colour = line.get_marker(), _words(line.get_label()), line.get_color()
        if marker == "|" or (marker == "None" and len(line.get_xdata()) < 3):
            continue
        name = names.setdefault(colour, name) if name.startswith("_") else name
        names.setdefault(colour, name)
        points.setdefault(name, []).extend(zip(line.get_xdata(), line.get_ydata(), strict=True))
    found = {name: [float(y) for _, y in sorted(pairs)] for name, pairs in points.items()}
    for area in axis.collections:
        found["range"] = sorted({round(float(y), 9) for _, y in area.get_paths()[0].vertices})
    return found


def _drawn_from() -> tuple[dict[str, list], dict[str, list]]:
    """What stands behind each panel of each drawing, as (committed table, rows, columns). In a
    chart of estimates the columns are the value and the ends of its interval, and a panel can
    hold two sets of dots; in a chart of lines each line has its column, and a shaded range two."""
    regional = f"level != 'all' and n >= {microdata_charts.MIN_N} and dimension"
    catalonia, people = "cat_fatal_share", "bcn_person_severity_share"
    share = "share ci_low ci_high"
    sexes, car = "drivers_sex_ratios", "scope == 'car' and measure"
    adjusted = "ratio_age_adjusted age_adjusted_low age_adjusted_high"
    killed = "killed_per_1000_involved"
    estimates = {
        "cat1_fatal_by_road": [[(catalonia, f"{regional} in ['zone', 'road type']", share)]],
        "cat2_fatal_by_speed_limit": [[(catalonia, f"{regional} == 'speed limit'", share)]],
        "cat3_fatal_by_unit": [[(catalonia, f"{regional} == 'unit type involved'", share)]],
        "cat4_fatal_by_crash_type": [[(catalonia, f"{regional} == 'crash subtype'", share)]],
        "bcn1_severity_by_road_user": [[(people, f"{regional} == 'road user'", share)]],
        # The caption counts the people of unrecorded age, whom the chart leaves out.
        "bcn2_severity_by_age": [
            [(people, f"{regional} == 'age band' and level != 'not recorded'", share)]
        ],
        "bcn4_crash_severity_by_type": [
            [("bcn_crash_severity_share", f"{regional} == 'crash type'", share)]
        ],
        "a3_sex_ratios": [
            [
                (sexes, f"{car} == '{measure}'", "ratio low high"),
                (sexes, f"{car} == '{measure}' and band == '18+'", adjusted),
            ]
            for measure in (
                "involved_per_1000_licences",
                "deaths_per_million_licences",
                "deaths_per_1000_involved",
            )
        ],
        "m2_month_effects": [
            [("season_month_effects", f"exposure == '{exposure}'", "rate_ratio low high")]
            for exposure in ("none", "road_fuel_tonnes")
        ],
        "f1_speed_severity": [
            [("speed_severity_pooled", "rate_ratio > 0", "rate_ratio ratio_low ratio_high")]
        ],
        "p2_july_placebos": [
            [("q8_points_calendar_placebo", "design == 'weighted'", "level_change low high")]
        ],
        "sev2_held_out": [
            [
                ("sev_tests", "roc_auc > 0", "roc_auc roc_auc_low roc_auc_high"),
                ("sev_tests", "in_domain_cv_roc_auc > 0", "in_domain_cv_roc_auc " * 3),
            ]
        ],
        "s1_forest_fatal": [
            [
                (
                    "q3_model_coefficients",
                    "outcome == 'fatal' and predictor != 'year' and not is_nuisance",
                    "odds_ratio or_low or_high",
                )
            ]
        ],
        "dr1_involved_per_km": [
            [
                (
                    "risk_national_ranges",
                    "measure == 'involved per km' and group not in ['65+', 'men to women']",
                    "ratio ratio_low ratio_high",
                )
            ]
        ],
        "dr2_killed_per_involved": [
            [
                (
                    "risk_severity_and_licences",
                    "group != '65+'",
                    f"{killed} {killed}_low {killed}_high",
                )
            ]
        ],
    }
    trends, check = "longrun_series", "longrun_km_check"
    last = int(pd.read_csv(TABLES_DIR / f"{trends}.csv").query("period == 'fitted'").year.max())
    deaths, road_use = "Deaths, all roads", seasonality.TRAFFIC_SERIES
    fuel = "road_fuel_tonnes"
    months, before = "q8_points_series", policy.INTERVENTIONS["points_licence"].date.year - 1
    projections = policy.projection_names(pd.read_csv(TABLES_DIR / "q8_points_pretrends.csv"))
    lines = {
        "l1_trend_projection": [
            {
                "Trend": (trends, f"measure == '{measure}' and year <= {last}", "expected"),
                "Trend projected": (
                    trends,
                    f"measure == '{measure}' and year >= {last}",
                    "expected",
                ),
                "Observed": (trends, f"measure == '{measure}'", "observed"),
                "range": (trends, f"measure == '{measure}' and year > {last}", "low high"),
            }
            for measure in ("count", "road_fuel")
        ],
        "l4_km_against_fuel": [
            {
                "Observed ÷ trend": (
                    check,
                    f"measure == '{measure}' and year > {last - figures.RATIO_ZOOM_YEARS}",
                    "ratio",
                ),
                "range": (
                    check,
                    f"measure == '{measure}' and year > {last}",
                    "range_low range_high",
                ),
            }
            for measure in figures.LONG_RUN_KM_PANELS
        ],
        "m1_season_profile": [
            {deaths: ("season_profile", "month > 0", "deaths_all")}
            | {name: ("season_profile", "month > 0", column) for column, name in road_use.items()}
        ],
        "m3_lockdown": [
            {
                deaths: ("season_lockdown", "month > 0", "deaths_change"),
                road_use[fuel]: ("season_lockdown", "month > 0", f"{fuel}_change"),
            }
        ],
        "f2_factor_shares": [
            {
                zone: ("factor_shares", f"factor == '{factor}' and zone_label == '{zone}'", "share")
                for zone in ("Interurban roads", "Urban streets")
            }
            for factor in (
                "Alcohol",
                "Inappropriate speed",
                "Distraction or inattention",
                "Illegal manoeuvres",
            )
        ],
        "p1_points_series": [
            {
                "Observed deaths": (months, rows, "deaths"),
                "Fitted model, weighted over the trends": (months, rows, "fitted_weighted"),
                projections["bend"]: (months, f"post and {rows}", "counterfactual_bend"),
                projections["shift"]: (months, f"post and {rows}", "counterfactual_shift"),
            }
            for rows in ("period > ''", f"period >= '{before}'")
        ],
    }
    return estimates, lines


def test_every_drawing_stands_at_its_tables_values(every_drawing: EveryDrawing) -> None:
    # CI compares each committed drawing with what the code draws again, which a column swapped in
    # the code passes: here each dot, interval, line and range is held to its committed table.
    import numpy as np

    def rows(name: str, query: str, columns: str) -> pd.DataFrame:
        return pd.read_csv(TABLES_DIR / f"{name}.csv").query(query)[columns.split()]

    estimates, lines = _drawn_from()
    # The calibration chart has a test of its own; the ranking and the shares recorded follow.
    others = {"sev1_predicted_observed", "v1_per_vehicle_vs_per_km", "d1_missingness"}
    assert {Path(name).stem for name in every_drawing.axes} == {*estimates, *lines, *others}
    for name, axes in every_drawing.axes.items():
        stem = Path(name).stem
        for axis, sources in zip(axes, estimates.get(stem, []), strict=stem in estimates):
            # An estimate without an interval is drawn with one of no length.
            tables = [rows(*source).dropna(subset=source[2].split()[:1]) for source in sources]
            expected = sorted(tuple(row) for t in tables for row in t.T.ffill().T.to_numpy())
            assert np.array(_estimates(axis)) == pytest.approx(np.array(expected)), name
        drawn = [axis for axis in axes if axis.get_lines()]
        for axis, sources in zip(drawn, lines.get(stem, []), strict=stem in lines):
            found = _lines(axis)
            assert found.keys() == sources.keys(), name
            for label, source in sources.items():
                values = rows(*source).to_numpy().ravel()
                values = sorted(set(values.round(9))) if label == "range" else list(values)
                assert found[label] == pytest.approx(values), (name, label)
        if stem == "dr1_involved_per_km":
            query = "measure == 'involved per km' and group in ['18-29', '30-44', '65-74', '75+']"
            spans = sorted(
                map(tuple, rows("risk_national_ranges", query, "range_min range_max").to_numpy())
            )
            bands = [c.get_segments() for c in axes[0].collections if c.get_linewidths()[0] > 5]
            drawn = sorted((start[0], end[0]) for band in bands for start, end in band)
            assert np.array(drawn) == pytest.approx(np.array(spans)), name
        if stem == "v1_per_vehicle_vs_per_km":
            rates = pd.read_csv(TABLES_DIR / "q6_rates_2022.csv")
            rates = rates[rates.measure == "fatal_involvement"]
            ranks = rates[["per_100k_vehicles", "per_billion_km"]].rank().to_numpy() - 1
            assert {tuple(line.get_ydata()) for line in axes[0].get_lines()} == set(
                map(tuple, ranks)
            )
            words = {(_words(text.get_text()), text.get_position()[1]) for text in axes[0].texts}
            for row, (left, right) in zip(rates.itertuples(), ranks, strict=True):
                assert (f"{_words(row.label)} {row.per_100k_vehicles:.1f}", left) in words, name
                assert (f"{row.per_billion_km:.1f} {_words(row.label)}", right) in words, name
        if stem == "d1_missingness":
            profile = pd.read_csv(TABLES_DIR / "missingness_by_year.csv")
            matrix = figures.recorded_where_applicable(profile)
            (image,) = axes[0].images
            assert np.array(image.get_array()) == pytest.approx(matrix.to_numpy()), name
            fields = [_words(label.get_text()) for label in axes[0].get_yticklabels()]
            assert fields == list(matrix.index), name


@pytest.mark.skipif(not EXPECTED_SEVERITY_MODEL_FIGURES, reason="run scripts/severity_model.py")
def test_each_series_of_the_calibration_chart_stands_at_its_own_prediction(
    every_drawing: EveryDrawing,
) -> None:
    # The chart is read against its diagonal, so a series moved sideways to clear the other would
    # tell a different story from its table.
    table = pd.read_csv(TABLES_DIR / "sev_calibration.csv")
    for name in ("sev1_predicted_observed.svg", "narrow/sev1_predicted_observed.svg"):
        (axis,) = every_drawing.axes[name]
        points = [line for line in axis.lines if line.get_linestyle() == "None"]
        parts = [
            table[table.estimator == estimator].sort_values("mean_predicted")
            for estimator in ("model", "road_x_crash_table")
        ]
        for markers, intervals, part in zip(points, axis.collections, parts, strict=True):
            assert markers.get_xydata() == pytest.approx(
                part[["mean_predicted", "observed"]].to_numpy()
            )
            segments = [segment.ravel().tolist() for segment in intervals.get_segments()]
            for segment, row in zip(segments, part.itertuples(), strict=True):
                at = row.mean_predicted
                assert segment == pytest.approx([at, row.observed_low, at, row.observed_high])
        # Where the two predict alike both show: the table's open ring and wider pale interval lie
        # around and behind the model's dot and interval.
        model, rings = points
        assert model.get_markersize() < rings.get_markersize()
        assert rings.get_markerfacecolor() == "none"
        first, second = axis.collections
        assert first.get_zorder() > second.get_zorder()
        assert first.get_linewidths()[0] < second.get_linewidths()[0]
        # A narrow chart's legend belongs to the figure, under its axes.
        legend = axis.get_legend() or axis.figure.legends[0]
        names = [text.get_text().replace("\n", " ") for text in legend.get_texts()]
        assert names == ["the model", "a table by road and crash type"]


def test_a_share_chart_draws_every_group_it_does_not_declare_left_out(tmp_path: Path) -> None:
    rows = [("all", 200), ("a", 100), ("b", 60), ("not recorded", 40), ("tiny", 5)]
    frame = pd.DataFrame(rows, columns=["level", "n"]).assign(
        dimension="d", label=lambda f: f.level, share=0.2, ci_low=0.1, ci_high=0.3
    )

    def draw(frame: pd.DataFrame, **kwargs: object) -> None:
        microdata_charts._shares(
            frame, "d", tmp_path / "s.svg", "T", "Share", 0.2, order=["b", "a"], **kwargs
        )

    # A group of 30 or more that the order omits would vanish without a word in the caption.
    with pytest.raises(ValueError, match=r"would leave out \['not recorded'\] unsaid"):
        draw(frame)
    draw(frame, left_out=("not recorded",))
    # One of fewer than 30 is left out by the rule that every caption states.
    draw(frame.assign(n=frame.n.where(frame.level != "not recorded", 29)))


@pytest.mark.skipif(
    not (TABLES_DIR / "bcn_person_severity_share.csv").exists(),
    reason="run `python scripts/microdata.py analyse` first",
)
def test_the_age_chart_says_whom_it_leaves_out(
    every_drawing: EveryDrawing, mutate, tmp_path: Path
) -> None:
    people = pd.read_csv(TABLES_DIR / "bcn_person_severity_share.csv")
    bands = people[people.dimension == "age band"].set_index("level")
    unknown = bands.loc["not recorded"]
    assert unknown.n >= microdata_charts.MIN_N and unknown.events == 0
    caption = every_drawing.captions["bcn2_severity_by_age"]
    assert (
        f"; the {unknown.n:,} people whose age is not recorded, none of them seriously or fatally "
        "injured, are left out. Source:"
    ) in caption
    assert "groups of fewer than" not in caption  # no band is that small
    # The people drawn and the people left out add up to the n that the caption prints.
    (axis,) = every_drawing.axes["bcn2_severity_by_age.svg"]
    labels = " ".join(label.get_text() for label in axis.get_yticklabels())
    drawn = [int(n.replace(",", "")) for n in re.findall(r"n=([\d,]+)", labels)]
    assert len(drawn) == 8
    assert caption.endswith(f"n = {sum(drawn) + int(unknown.n):,} people.")
    captions: dict[str, str] = {}

    def ages(level: str, column: str, value: object):
        def change(frame: pd.DataFrame) -> pd.DataFrame:
            frame.loc[(frame.dimension == "age band") & (frame.level == level), column] = value
            return frame

        return change

    # The clause follows the table, and a band that the chart does not know stops the build.
    mutate("bcn_person_severity_share", ages("not recorded", "events", 2))
    microdata_charts.barcelona_figures(tmp_path, captions)
    assert "not recorded, 2 of them seriously" in captions["bcn2_severity_by_age"]
    mutate("bcn_person_severity_share", ages("not recorded", "level", "over 100"))
    with pytest.raises(ValueError, match="bcn2: an age band is new, missing or too small"):
        microdata_charts.barcelona_figures(tmp_path, captions)


def test_the_regional_charts_say_what_they_draw(every_drawing: EveryDrawing) -> None:
    captions, axes = every_drawing.captions, every_drawing.axes
    # The intervals of the regional shares take each crash or person as independent.
    shares = [name for name in captions if re.match(r"(cat|bcn)\d_", name)]
    assert len(shares) == 7
    for name in shares:
        assert "with 95% intervals that allow for chance only" in captions[name], name
    # The source's crash type is a collision with an object without the vehicle first leaving the
    # road, which does not say that the object stood on it.
    for name in ("cat4_fatal_by_crash_type.svg", "narrow/cat4_fatal_by_crash_type.svg"):
        labels = [" ".join(label.get_text().split()) for label in axes[name][0].get_yticklabels()]
        assert sum(label.startswith("hit an object, no run-off (n=") for label in labels) == 1
        assert not any("object on the road" in label for label in labels)
    titles = json.loads((every_drawing.folder / "titles.json").read_text(encoding="utf-8"))
    # One held-out year and five held-out places; the licence's own July and fourteen others.
    tests = pd.read_csv(TABLES_DIR / "sev_tests.csv")
    assert tests.experiment.str.contains("temporal").sum() == 1 < len(tests) - 1
    assert titles["sev2_held_out"] == (
        "The Catalan severity model on a held-out year and held-out places"
    )
    assert titles["p2_july_placebos"] == (
        "The step estimated at July 2006 and, by the same calculation, at other Julys"
    )


@pytest.mark.skipif(not _TABLES_PRESENT, reason="run `python scripts/analyse.py tables` first")
def test_build_all_removes_a_figure_that_is_no_longer_registered(tmp_path: Path) -> None:
    stale = tmp_path / "q9_report_day_hour.svg"
    stale.write_text("<svg></svg>", encoding="utf-8")
    (tmp_path / "narrow").mkdir()
    stale_narrow = tmp_path / "narrow" / "ml9_withdrawn.svg"
    stale_narrow.write_text("<svg></svg>", encoding="utf-8")
    frames = {name: pd.read_csv(TABLES_DIR / f"{name}.csv") for name in summaries.SUMMARIES}
    figures.build_all(tmp_path, frames=frames)
    assert not stale.exists() and not stale_narrow.exists()


def _svg_width_and_smallest_text(path: Path) -> tuple[float, float]:
    """A chart's width in points and the size of its smallest text, in the same units."""

    text = path.read_text(encoding="utf-8")
    sizes = [float(size) for size in re.findall(r"font-size: ([\d.]+)px", text)]
    return figures.svg_width(path), min(sizes)


def _capture_axes(monkeypatch: pytest.MonkeyPatch) -> list[list]:
    """The axes of every chart drawn from now on, captured as it is saved."""
    drawn: list[list] = []
    save = plots.save

    def keep(fig, path):
        drawn.append(list(fig.axes))
        return save(fig, path)

    monkeypatch.setattr(plots, "save", keep)
    return drawn


def test_narrow_sets_and_restores_the_drawing_width() -> None:
    wide = (plots.FIGURE_WIDTH, plots.NOTE_SIZE, plots.NARROW)
    with plots.narrow():
        assert plots.FIGURE_WIDTH == plots.NARROW_WIDTH and plots.NARROW
        # Notes are set at the tick size, the smallest text a phone shows.
        assert plots.NOTE_SIZE == plots.TICK_SIZE
    assert (plots.FIGURE_WIDTH, plots.NOTE_SIZE, plots.NARROW) == wide
    with pytest.raises(RuntimeError), plots.narrow():
        raise RuntimeError("a chart failed")
    assert (plots.FIGURE_WIDTH, plots.NOTE_SIZE, plots.NARROW) == wide


def test_narrow_labels_wrap_and_wide_ones_do_not() -> None:
    label = "generic limit for the road (value not recorded)  (n=17,969)"
    assert plots._fit(label) == label
    with plots.narrow():
        lines = plots._fit(label).split("\n")
        assert lines[-1] == "(n=17,969)" and lines[-2] == "not recorded)"
        assert all(len(line) <= plots.NARROW_LABEL_CHARS for line in lines)
        # Never broken at a hyphen; a short label is left alone.
        assert plots._fit("75 and over (model-dependent)") == "75 and over\n(model-dependent)"
        assert plots._fit("Per resident") == "Per resident"
        # The lines are as even as the words allow: no word is left alone on the last line.
        assert plots._fit("2007–2011: left out") == "2007–2011:\nleft out"
        assert plots._axis_text("Ratio of deaths per 100 crashes, log scale") == (
            "Ratio of deaths per\n100 crashes, log scale"
        )


def test_narrow_charts_fit_a_phone_column(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    drawn = _capture_axes(monkeypatch)
    rows = pd.DataFrame(
        {
            "name": [
                "personal mobility vehicle rider  (n=528)",
                "van or light truck passenger  (n=40)",
                "car driver  (n=4,671)",
            ],
            "v": [0.02, 0.01, 0.001],
            "lo": [0.01, 0.0, 0.0005],
            "hi": [0.03, 0.09, 0.002],
        }
    )
    panels = pd.concat([rows.assign(panel=p) for p in ("First", "Second", "Third")])
    wide_out = plots.dot_interval_panels(
        panels, "panel", "name", "v", "lo", "hi", tmp_path / "wide.svg", "Wide", xlabel="Share"
    )
    with plots.narrow():
        dots = plots.dot_interval(
            rows,
            "name",
            "v",
            "lo",
            "hi",
            tmp_path / "dots.svg",
            "Dots",
            xlabel="Share of people in recorded crashes with a long axis label",
            reference=0.016,
            reference_label="all",
            percent=True,
        )
        stacked = plots.dot_interval_panels(
            panels, "panel", "name", "v", "lo", "hi", tmp_path / "panels.svg", "P", xlabel="Share"
        )
    for out in (dots, stacked):
        _svg_ok(out)
        width, smallest = _svg_width_and_smallest_text(out)
        assert width <= plots.NARROW_MAX_POINTS and smallest >= plots.TICK_SIZE, out.name
    assert figures.svg_width(wide_out) > 2 * plots.NARROW_MAX_POINTS
    # The long labels wrap, their counts on a line of their own.
    labels = [tick.get_text() for tick in drawn[1][0].get_yticklabels()]
    assert "personal mobility\nvehicle rider\n(n=528)" in labels
    # Side by side when wide, stacked when narrow, each stacked panel with its own numbers.
    wide_axes, narrow_axes = drawn[0], drawn[2]
    assert len({round(axis.get_position().y0, 3) for axis in wide_axes}) == 1
    assert len({round(axis.get_position().x0, 3) for axis in narrow_axes}) == 1
    assert len({round(axis.get_position().y0, 3) for axis in narrow_axes}) == 3
    assert all(axis.xaxis.get_tick_params()["labelbottom"] for axis in narrow_axes)


def test_narrow_bars_thin_crowded_year_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drawn = _capture_axes(monkeypatch)
    years = pd.DataFrame(
        {
            "year": [y for y in range(2010, 2025) for _ in range(2)],
            "group": ["a", "b"] * 15,
            "v": [1, 2] * 15,
        }
    )
    plots.bar_shares(years, "year", "group", "v", tmp_path / "wide.svg", "Bars")
    with plots.narrow():
        out = plots.bar_shares(years, "year", "group", "v", tmp_path / "narrow.svg", "Bars")
    assert figures.svg_width(out) <= plots.NARROW_MAX_POINTS
    wide = [label.get_text() for label in drawn[0][0].get_xticklabels()]
    narrow = [label.get_text() for label in drawn[1][0].get_xticklabels()]
    assert all(wide) and len(narrow) == len(wide)
    # Every second year is named, so the names do not run into each other; every bar stays.
    assert narrow[::2] == wide[::2] and not any(narrow[1::2])


def test_narrow_charts_name_the_months_they_thin_and_add_ticks_to_a_sparse_axis() -> None:
    plots.apply_style()
    with plots.narrow():
        fig, (months, change) = plt.subplots(2, 1, figsize=(1.6, 2.4))
        months.set_xticks(range(1, 13), plots.MONTH_TICKS)
        months.set_xlim(0.6, 12.4)
        change.plot([-0.15, 0.34], [0, 1])
        change.set_xlim(-0.15, 0.34)
        fig.draw_without_rendering()
        assert sum(-0.15 <= at <= 0.34 for at in change.get_xticks()) < 3
        plots._add_sparse_ticks(fig)
        plots._thin_crowded_ticks(fig)
    # A letter alone does not say which month it is: every other month is named instead.
    assert [label.get_text() for label in months.get_xticklabels()] == [
        "Jan",
        "",
        "Mar",
        "",
        "May",
        "",
        "Jul",
        "",
        "Sep",
        "",
        "Nov",
        "",
    ]
    # A change from -15% to +34% is labelled on both sides of 0, not at 0 and +20% only.
    shown = [at for at in change.get_xticks() if -0.15 <= at <= 0.34]
    assert len(shown) >= 3 and min(shown) < 0
    plt.close(fig)


def test_ratio_panels_and_line_panels(tmp_path: Path) -> None:
    years = list(range(2015, 2025))
    frame = pd.DataFrame(
        {
            "measure": ["Count"] * 10 + ["Per tonne"] * 10,
            "year": years * 2,
            "ratio": [1.0] * 5
            + [0.75, 0.85, 0.95, 1.0, 1.0]
            + [1.0] * 5
            + [1.0, 1.0, 1.1, 1.2, 1.1],
        }
    )
    frame["range_low"] = 0.9
    frame["range_high"] = 1.1
    out = plots.ratio_panels(
        frame,
        "measure",
        "year",
        "ratio",
        "range_low",
        "range_high",
        tmp_path / "ratio.svg",
        "Ratio",
        last_fitted=2019,
    )
    _svg_ok(out)
    text = out.read_text(encoding="utf-8")
    assert "Count" in text and "Per tonne" in text
    lines = pd.DataFrame(
        {
            "panel": ["A"] * 20 + ["B"] * 20,
            "series": (["Total"] * 10 + ["Part"] * 10) * 2,
            "year": years * 4,
            "index": list(range(100, 90, -1)) * 4,
        }
    )
    _svg_ok(
        plots.line_panels(
            lines,
            "panel",
            "year",
            "index",
            "series",
            tmp_path / "lines.svg",
            "Lines",
            focal="Total",
        )
    )


# Colour-vision deficiency simulation (Machado, Oliveira and Fernandes 2009, full severity) in
# linear sRGB; distances in OKLab, times 100.
_CVD = {
    "normal": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "protan": (
        (0.152286, 1.052583, -0.204868),
        (0.114503, 0.786281, 0.099216),
        (-0.003882, -0.048116, 1.051998),
    ),
    "deutan": (
        (0.367322, 0.860646, -0.227968),
        (0.280085, 0.672501, 0.047413),
        (-0.011820, 0.042940, 0.968881),
    ),
    "tritan": (
        (1.255528, -0.076749, -0.178779),
        (-0.078411, 0.930809, 0.147602),
        (0.004733, 0.691367, 0.303900),
    ),
}
_LMS = (
    (0.4122214708, 0.5363325363, 0.0514459929),
    (0.2119034982, 0.6806995451, 0.1073969566),
    (0.0883024619, 0.2817188376, 0.6299787005),
)
_LAB = (
    (0.2104542553, 0.7936177850, -0.0040720468),
    (1.9779984951, -2.4285922050, 0.4505937099),
    (0.0259040371, 0.7827717662, -0.8086757660),
)


def _oklab(colour: str, vision: str):
    import numpy as np
    from matplotlib.colors import to_rgb

    srgb = np.array(to_rgb(colour))
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    linear = np.clip(np.array(_CVD[vision]) @ linear, 0, 1)
    return np.array(_LAB) @ np.cbrt(np.array(_LMS) @ linear)


def test_the_season_series_differ_in_colour_and_marker() -> None:
    import itertools

    import numpy as np

    looks = [{"color": plots.ACCENT, "marker": "o"}, *figures.SEASON_STYLES.values()]
    assert len({look["marker"] for look in looks}) == len(looks)
    assert len({look["linestyle"] for look in figures.SEASON_STYLES.values()}) == 3
    # Every pair, deaths included, at least 15 apart with full colour vision and at least 10
    # under each colour-vision deficiency; the three greys these replace were 11 apart.
    for vision, floor in (("normal", 15), ("protan", 10), ("deutan", 10), ("tritan", 10)):
        for a, b in itertools.combinations([look["color"] for look in looks], 2):
            distance = 100 * np.linalg.norm(_oklab(a, vision) - _oklab(b, vision))
            assert distance >= floor, (vision, a, b, distance)


@pytest.mark.skipif(not _TABLES_PRESENT, reason="run `python scripts/analyse.py tables` first")
def test_the_long_run_captions_say_how_far_ahead_the_ranges_held(tmp_path: Path) -> None:
    """The bands of l1 and l4 are shaded for every projected year, so their captions say, from
    the table, how far ahead ranges built this way held before the pandemic: further ahead a year
    outside a band is not read as unusual. A table without a single held horizon stops the
    figures instead."""
    from dgt_stats import dictionary

    frames = {name: pd.read_csv(TABLES_DIR / f"{name}.csv") for name in summaries.SUMMARIES}

    def summary(name: str) -> pd.DataFrame:
        return frames[name].copy()

    captions: dict[str, str] = {}
    figures._long_run_figures(tmp_path, captions, summary)
    assert set(frames["longrun_series"].held_horizon) == {1}
    clause = (
        "(before 2020, ranges built this way held only one year ahead, so further ahead a year "
        "outside the band is not read as unusual)"
    )
    for name in ("l1_trend_projection", "l4_km_against_fuel"):
        assert clause in captions[name], name
    # The last year's measured kilometres are partly estimated, and the l4 caption says so.
    last = int(frames["longrun_km_check"].year.max())
    assert (
        f"the kilometres, partly estimated for {last}, leave out" in captions["l4_km_against_fuel"]
    )
    # The l4 caption reads longrun_series, so the page that shows l4 must link it.
    assert "longrun_series" in dictionary.FIGURE_TABLES["l4_km_against_fuel"]
    # The clause follows the table: held two years ahead, the captions say so.
    frames["longrun_series"] = frames["longrun_series"].assign(held_horizon=2)
    figures._long_run_figures(tmp_path, captions, summary)
    assert "held only two years ahead" in captions["l1_trend_projection"]
    frames["longrun_series"].loc[0, "held_horizon"] = 3
    with pytest.raises(ValueError, match="not one horizon"):
        figures._long_run_figures(tmp_path, captions, summary)


@pytest.mark.skipif(not _TABLES_PRESENT, reason="run `python scripts/analyse.py tables` first")
def test_season_long_run_and_sex_ratio_charts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drawn = _capture_axes(monkeypatch)
    frames = {name: pd.read_csv(TABLES_DIR / f"{name}.csv") for name in summaries.SUMMARIES}

    def summary(name: str) -> pd.DataFrame:
        return frames[name].copy()

    captions: dict[str, str] = {}
    figures._season_figures(tmp_path, captions, summary)
    figures._sex_figures(tmp_path, captions, summary)
    figures._long_run_figures(tmp_path, captions, summary)
    season_profile, _, lockdown, sex_ratios, trend = drawn[:5]
    # The road-use series take their own colour and marker; the lockdown chart draws road fuel
    # alone beside deaths.
    for axes, names in (
        (season_profile, list(figures.SEASON_STYLES)),
        (lockdown, ["Road fuel sold (petrol + diesel)"]),
    ):
        lines = {line.get_label(): line for line in axes[0].get_lines()}
        assert set(lines) >= set(names)
        for name in names:
            look = figures.SEASON_STYLES[name]
            assert lines[name].get_color() == look["color"], name
            assert lines[name].get_marker() == look["marker"], name
    assert "Petrol sold only" not in {line.get_label() for line in lockdown[0].get_lines()}
    # Ratios of men's to women's rates on a log axis, the same in every panel, and labelled so.
    assert all(axis.get_xscale() == "log" for axis in sex_ratios)
    assert "log scale" in sex_ratios[0].figure.get_supxlabel()
    # Each long-run panel names what it counts and the measure its trend was fitted to.
    titles = [axis.get_title(loc="left").replace("\n", " ") for axis in trend]
    assert titles == list(figures.LONG_RUN_PANELS.values())
    assert all("deaths a year" in title for title in titles)
    assert len(titles) == 2 and "per tonne of road fuel" in titles[1]


@pytest.mark.skipif(not summaries.model_tables_present(), reason="run `python scripts/model.py`")
def test_the_forest_plot_names_road_types_in_english(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drawn = _capture_axes(monkeypatch)
    figures._severity_figures(tmp_path, {})
    labels = [label.get_text().strip() for label in drawn[0][0].get_yticklabels()]
    # The page and its tables call DGT's autovía a dual carriageway; so does the chart.
    assert "dual carriageway" in labels
    assert not any("autov" in label.lower() for label in labels)
    # The circumstances whose odds ratio has no interval say so, and no other row does.
    table = summaries.read_model_table("q3_model_coefficients")
    alone = table[
        (table.outcome == "fatal")
        & ~table.is_nuisance.astype(bool)
        & table.odds_ratio.notna()
        & table.or_low.isna()
    ]
    said = [label for label in labels if label.endswith("(no interval)")]
    assert said == [f"{level} (no interval)" for level in alone.level]
    assert said == ["urban motorway or dual carriageway (no interval)"]


@pytest.mark.skipif(not summaries.model_tables_present(), reason="run `python scripts/model.py`")
def test_the_forest_caption_limits_its_intervals_only_when_a_level_has_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captions: dict[str, str] = {}
    figures._severity_figures(tmp_path, captions)
    assert "with 95% intervals where reliable, Spain" in captions["s1_forest_fatal"]
    read = summaries.read_model_table

    def every_level_with_an_interval(name: str) -> pd.DataFrame:
        table = read(name)
        if name != "q3_model_coefficients":
            return table
        return table.assign(
            or_low=table.or_low.fillna(table.odds_ratio),
            or_high=table.or_high.fillna(table.odds_ratio),
        )

    monkeypatch.setattr(summaries, "read_model_table", every_level_with_an_interval)
    figures._severity_figures(tmp_path, captions)
    assert "with 95% intervals, Spain" in captions["s1_forest_fatal"]
