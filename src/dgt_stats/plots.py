"""Chart functions for the site. Every function writes one SVG and returns its path.

The house style is restrained. One accent colour carries the series or estimate a chart is about;
context, reference and baseline series are drawn in greys, and every distinction that matters is
also made by line style, marker shape or a direct label, so no reading depends on colour alone.
Lines are labelled at their ends where the labels fit, legends are used otherwise, the grid is
faint and axes carry no box. The text is set in STIX Two Text, the serif of the site's technical
text, from the static fonts in ``dgt_stats/fonts``: matplotlib lays it out with them, and each
SVG embeds the glyphs it uses, so a chart reads the same on every system.

A chart's title is not drawn into the SVG: it is recorded in ``TITLES`` and printed above the
figure on the page, so that the title, the chart and the caption below it read as three parts.
The SVG is written without a timestamp, so an unchanged figure does not churn on rebuild.

Every chart is drawn twice: at ``FIGURE_WIDTH`` for a desktop column, and inside ``narrow()``
for a phone's. The narrow drawing is not the wide one shrunk: the same data, labels and
annotations are laid out for a column about 3.6 inches wide at the same text sizes, so side-by-side
panels are stacked, long category labels wrap, legends move below the plot and crowded category
ticks are thinned.
"""

from __future__ import annotations

import base64
import contextlib
import html
import io
import re
import textwrap
from collections.abc import Iterator
from pathlib import Path
from weakref import WeakKeyDictionary

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fontTools import subset as font_subset
from fontTools.ttLib import TTFont
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

matplotlib.use("Agg")

# The serif the chart text is set in, at the text weight and the weight of a few headings.
FONT_DIR = Path(__file__).resolve().parent / "fonts"
CHART_FONT = "STIX Two Text"
CHART_FONT_FILES = {
    400: FONT_DIR / "STIXTwoText-Regular.ttf",
    600: FONT_DIR / "STIXTwoText-SemiBold.ttf",
}
HEADING_WEIGHT = 600
# Lay chart text out with the committed files even where the system has its own copy of the
# family: another version would measure the text differently and move the layout.
font_manager.fontManager.ttflist = [
    entry
    for entry in font_manager.fontManager.ttflist
    if entry.name != CHART_FONT or Path(entry.fname).parent == FONT_DIR
]
for _font_file in CHART_FONT_FILES.values():
    font_manager.fontManager.addfont(str(_font_file))

SURFACE = "#ffffff"
TEXT_PRIMARY = "#1b1b1b"
TEXT_SECONDARY = "#555555"
GRID = "#ebebe8"
AXIS = "#b5b5b0"
# The accent is the colour of the series or estimate a chart is about, the site's turquoise-blue;
# the greys are for context.
ACCENT = "#1a8eab"
NEUTRAL = "#7d7d78"
NEUTRAL_LIGHT = "#bdbdb8"
REFERENCE = "#4f4f4f"

# Categorical colours, for the few charts whose categories are all of equal standing, in the order
# series take them. They are muted, and neighbouring pairs stay distinct under red-green
# colour-vision deficiency; each is also paired with its own line style (``_series_style``).
CATEGORICAL: tuple[str, ...] = (
    ACCENT,
    "#c0672c",
    "#5b3f8f",
    "#b08e24",
    "#6f6f6f",
    "#b04a63",
    "#5a8a32",
    "#3d5a80",
)

# Text in a line's own colour needs more contrast than the line: the accent and the orange are
# written in darker shades of the same hue.
LABEL_SHADES = {ACCENT: "#0b7285", "#c0672c": "#a4521d"}

# Context series beside one focal series: greys that differ in lightness and dash pattern.
CONTEXT_STYLES: tuple[tuple[str, object], ...] = (
    ("#454545", (0, (5, 2))),
    ("#6e6e69", (0, (5, 2, 1, 2))),
    ("#8f8f8a", (0, (1, 1.6))),
    ("#5f5f5a", (0, (2, 2))),
)
# Greys whose labels are printed in the secondary text colour, which reads better than a pale
# line colour.
GREYS = frozenset({NEUTRAL, NEUTRAL_LIGHT, *(colour for colour, _ in CONTEXT_STYLES)})

# Negative numbers carry a true minus sign, as in the site's text and tables.
MINUS = "\u2212"

# One-hue sequential ramp on the accent, light to dark.
SEQUENTIAL: tuple[str, ...] = ("#eef8fb", "#cdebf2", "#9fd6e5", "#5fb8cf", ACCENT, "#0c5466")

SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list("accent_ramp", list(SEQUENTIAL))

# Line styles and marker shapes cycled alongside the categorical colours, so that series can
# still be told apart in greyscale or with a colour-vision deficiency. The first four series
# differ by dash pattern alone; the next four repeat the dash patterns and add a marker.
LINE_STYLES: tuple[str, ...] = ("-", "--", "-.", ":")
MARKERS: tuple[str, ...] = ("o", "s", "^", "D")

FIGURE_WIDTH = 8.0
# Point sizes of the chart text; the page shows each chart at a fixed scale of its own size, so
# these are the sizes a reader sees, multiplied by that one factor.
FONT_SIZE = 9.5
TICK_SIZE = 9.0
NOTE_SIZE = 8.5

# The narrow drawing (``narrow``). The narrowest phone served, 320 CSS px, has a column of 288 px;
# a chart at most ``NARROW_MAX_POINTS`` wide fills it at 1.22 px a point or more, so the 9-point
# text is at least 11 px. Notes are set at the tick size.
NARROW_WIDTH = 3.0
NARROW_MAX_POINTS = 235.0
# Category labels in a narrow chart wrap at about this many characters, axis labels at about
# twice that.
NARROW_LABEL_CHARS = 18
# The size of a narrow chart's markers against a wide chart's (``_mark``).
NARROW_MARKER_SCALE = 0.8
NARROW = False

# The title of every chart drawn since the registry was last cleared, by file stem. The site
# prints it above the figure.
TITLES: dict[str, str] = {}

# The intervals and the markers of each set of estimates drawn on a figure, one interval a marker
# in the same order, for ``_note_hidden_intervals``.
ESTIMATES: WeakKeyDictionary[plt.Figure, list[tuple[object, object]]] = WeakKeyDictionary()
# An interval shows when it reaches at least this many points past its marker's edge: about one
# pixel of a phone's screen.
SHOWN_POINTS = 0.25
# The label of a level that has an estimate and no interval ends so, and the line that a drawing
# whose markers hide an interval carries under its axis label. A hollow marker is a reference level,
# which has no interval.
NO_INTERVAL = "(no interval)"
HIDDEN_INTERVAL_NOTE = "A filled dot without a line: its interval is too short to show"


@contextlib.contextmanager
def narrow(width: float = NARROW_WIDTH) -> Iterator[None]:
    """Draw every chart inside the block for a phone's column, ``width`` inches wide."""
    global FIGURE_WIDTH, NOTE_SIZE, NARROW
    saved = FIGURE_WIDTH, NOTE_SIZE, NARROW
    FIGURE_WIDTH, NOTE_SIZE, NARROW = width, TICK_SIZE, True
    try:
        yield
    finally:
        FIGURE_WIDTH, NOTE_SIZE, NARROW = saved


def _title(path: Path, title: str) -> None:
    """Record a chart's title for the page instead of drawing it into the SVG."""
    TITLES[Path(path).stem] = title


def _wrap(text: str, width: int) -> str:
    return textwrap.fill(str(text), width=max(width, 8), break_long_words=False)


def _fit(text: object, width: int = NARROW_LABEL_CHARS) -> str:
    """A category label as a narrow chart sets it: wrapped at about ``width`` characters between
    words (never at a hyphen), in lines as even as the words allow, so that no word is left
    alone on a last line that could share it, with a closing note in brackets on a line of its
    own where it fits there. Unchanged in a wide chart."""
    text = str(text)
    if not NARROW or len(text) <= width:
        return text
    head, gap, tail = text.partition("  (")
    if not gap:
        head, gap, tail = text.rpartition(" (")
    if head and gap and tail.endswith(")") and len(tail) < width:
        return f"{_fit(head, width)}\n({tail}"
    lines = _wrapped(text, width)
    # The narrowest width that takes no more lines than ``width`` does.
    while width > 1 and len(shorter := _wrapped(text, width - 1)) == len(lines):
        lines, width = shorter, width - 1
    return "\n".join(lines)


def _wrapped(text: str, width: int) -> list[str]:
    return textwrap.wrap(text, width=width, break_long_words=False, break_on_hyphens=False)


def _axis_text(text: str) -> str:
    """An axis label or legend entry, wrapped to a narrow chart's width."""
    return _fit(text, 2 * NARROW_LABEL_CHARS) if text else text


def _mark(size: float) -> float:
    """A marker's size in points: smaller in a narrow chart, whose plot is about half as wide, so
    that fewer short intervals are hidden under their dots (``_note_hidden_intervals`` names those
    that still are)."""
    return size * NARROW_MARKER_SCALE if NARROW else size


def _lines(texts: list[str]) -> int:
    """The most lines any of ``texts`` takes."""
    return max((str(text).count("\n") + 1 for text in texts), default=1)


def _row_positions(labels: list[object]) -> np.ndarray:
    """The height of each row of a chart with one row per label, the first at the top and the
    last at 0: one unit apart, and further apart around a label that a narrow chart wraps onto
    several lines, so that only those rows take more room."""
    sizes = [1.0 + (0.55 * str(label).count("\n") if NARROW else 0.0) for label in labels]
    tops = np.cumsum([0.0] + [(a + b) / 2 for a, b in zip(sizes, sizes[1:])])
    return tops[-1] - tops


def _legend_below(axis: plt.Axes, offset: float, ncol: int, **kwargs: object) -> None:
    """A legend under the plot: ``offset`` (a fraction of the axes' height) below a wide chart's
    axes in ``ncol`` columns, or under everything else in a narrow chart, one entry a line."""
    if not NARROW:
        axis.legend(loc="upper left", bbox_to_anchor=(0, offset), ncol=ncol, **kwargs)
        return
    if "handles" not in kwargs:
        handles, labels = axis.get_legend_handles_labels()
        kwargs.update(handles=handles, labels=labels)
    axis.figure.legend(loc="outside lower left", ncol=1, **kwargs)


def _subplots(*args: int, **kwargs: object) -> tuple[plt.Figure, object]:
    """``plt.subplots``, with constrained layout in a narrow chart, so that every label and
    legend fits inside the width instead of widening the saved figure."""
    if NARROW and "constrained_layout" not in kwargs and "layout" not in kwargs:
        kwargs["layout"] = "constrained"
    return plt.subplots(*args, **kwargs)


def _tight(fig: plt.Figure, **kwargs: object) -> None:
    """``tight_layout`` for a wide chart; a narrow one is already laid out by constraint."""
    if not NARROW:
        fig.tight_layout(**kwargs)


def _series_style(index: int) -> dict[str, object]:
    """Keyword arguments for ``Axes.plot`` that give series ``index`` its own dash pattern."""
    style: dict[str, object] = {"linestyle": LINE_STYLES[index % len(LINE_STYLES)]}
    if index >= len(LINE_STYLES):
        style.update(marker=MARKERS[(index - len(LINE_STYLES)) % len(MARKERS)], markersize=4)
    return style


def apply_style() -> None:
    # Start from matplotlib's own defaults, so that no matplotlibrc on the machine changes what is
    # drawn: a system-wide one that turns off text hinting, for example, changes how wide every
    # label measures, and with it where a narrow chart's constrained layout puts the axes.
    plt.rcdefaults()
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            # The serif the SVG embeds (``save``), so the layout here is the one a reader sees.
            "font.family": CHART_FONT,
            "font.size": FONT_SIZE,
            "text.color": TEXT_PRIMARY,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.labelsize": FONT_SIZE,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": FONT_SIZE,
            "axes.titleweight": "normal",
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.titlelocation": "left",
            "axes.titlepad": 8,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "axes.axisbelow": True,
            "xtick.color": AXIS,
            "ytick.color": AXIS,
            "xtick.labelcolor": TEXT_SECONDARY,
            "ytick.labelcolor": TEXT_SECONDARY,
            "xtick.labelsize": TICK_SIZE,
            "ytick.labelsize": TICK_SIZE,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "lines.linewidth": 1.8,
            "lines.solid_joinstyle": "round",
            "lines.solid_capstyle": "round",
            "legend.frameon": False,
            "legend.fontsize": TICK_SIZE,
            "legend.handlelength": 2.4,
            "svg.fonttype": "none",
            "svg.hashsalt": "dgt-stats",
            "figure.dpi": 100,
        }
    )


def _add_sparse_ticks(fig: plt.Figure) -> None:
    """Set ticks twice as close on an x axis that a narrow chart's automatic ticks label at fewer
    than three points, such as a change from -15% to +35% labelled only at 0 and +20%."""
    fig.draw_without_rendering()
    for axis in fig.axes:
        if (
            not axis.axison
            or type(axis.xaxis.get_major_locator()) is not matplotlib.ticker.AutoLocator
        ):
            continue
        left, right = sorted(axis.get_xlim())
        if sum(left <= at <= right for at in axis.get_xticks()) >= 3:
            continue
        limits = axis.get_xlim()
        bins = 2 * axis.xaxis.get_tick_space()
        axis.xaxis.set_major_locator(
            matplotlib.ticker.MaxNLocator(nbins=bins, steps=[1, 2, 2.5, 5, 10])
        )
        axis.set_xlim(limits)


def _thin_crowded_ticks(fig: plt.Figure) -> None:
    """Label every second tick on an x axis whose labels would touch, such as eleven years
    under the bars of a narrow chart; the ticks themselves stay. Months lettered one by one are
    named instead (Jan, Mar, May...), since a letter alone does not say which month it is."""
    renderer = fig.canvas.get_renderer()
    fig.draw_without_rendering()
    for axis in fig.axes:
        ticks = axis.get_xticks()
        labels = axis.xaxis.get_major_ticks()[: len(ticks)]
        texts = [tick.label1.get_text() for tick in labels]
        if tuple(texts) == MONTH_TICKS:
            texts = list(MONTH_SHORT_NAMES)
        left, right = sorted(axis.get_xlim())
        shown = [
            tick.label1
            for tick, at in zip(labels, ticks)
            if tick.label1.get_visible() and tick.label1.get_text() and left <= at <= right
        ]
        if len(shown) < 3 or any(label.get_rotation() for label in shown):
            continue
        boxes = sorted((label.get_window_extent(renderer) for label in shown), key=lambda b: b.x0)
        gap = TICK_SIZE * 0.4 * fig.dpi / 72
        if all(a.x1 + gap <= b.x0 for a, b in zip(boxes, boxes[1:])):
            continue
        limits = axis.get_xlim()
        axis.set_xticks(ticks, [t if i % 2 == 0 else "" for i, t in enumerate(texts)])
        axis.set_xlim(limits)


def _hides_an_interval(fig: plt.Figure) -> bool:
    """Whether a marker on the figure hides its interval: neither end reaches ``SHOWN_POINTS``
    past the marker's edge. An open ring hides nothing, and a row without an interval, drawn as
    one of no length, has nothing to hide."""
    estimates = ESTIMATES.get(fig, [])
    if estimates and not NARROW:
        # A narrow chart is laid out already, for its ticks.
        fig.draw_without_rendering()
    hidden = False
    for intervals, markers in estimates:
        face = markers.get_markerfacecolor()
        if face == "none":
            continue
        shape = matplotlib.markers.MarkerStyle(markers.get_marker())
        width = shape.get_path().transformed(shape.get_transform()).get_extents().width
        edge = (width * markers.get_markersize() + markers.get_markeredgewidth()) / 2
        centres = markers.get_transform().transform(markers.get_xydata())
        for segment, centre in zip(intervals.get_segments(), centres, strict=True):
            if len(segment) < 2 or (segment[0] == segment[1]).all():
                continue
            ends = intervals.get_transform().transform(segment)
            if np.abs(ends - centre).max() * 72 / fig.dpi < edge + SHOWN_POINTS:
                hidden = True
                if face == SURFACE:
                    raise ValueError("a hollow marker hides its interval, which no note explains")
    return hidden


def _note_hidden_intervals(fig: plt.Figure) -> None:
    """Say under the axis label of a drawing whose markers hide an interval what a dot without a
    line means, so that a short interval is not taken for a missing one. Only the drawing that
    needs the line carries it: an interval hidden in a narrow chart can show in the wide one. A
    legend under a wide chart's label moves down with it."""
    if not _hides_an_interval(fig):
        return
    note = HIDDEN_INTERVAL_NOTE
    labels = [label.get_text() for axis in fig.axes for label in axis.get_yticklabels()]
    if any(label.endswith(NO_INTERVAL) for label in labels):
        note += ", except where its label says it has none"
    note = _axis_text(note)
    if len(fig.axes) > 1:
        text = "\n".join(filter(None, (fig.get_supxlabel(), note)))
        fig.supxlabel(text, fontsize=NOTE_SIZE, color=TEXT_SECONDARY)
    else:
        axis, legend = fig.axes[0], fig.axes[0].get_legend()
        end = axis.xaxis.label.get_window_extent().y0
        axis.set_xlabel("\n".join(filter(None, (axis.get_xlabel(), note))))
        if legend is not None and legend.get_window_extent().y1 < axis.bbox.y0:
            # It stands at a fixed offset (``_legend_below``), in fractions of the axes' height.
            fig.draw_without_rendering()
            longer = (end - axis.xaxis.label.get_window_extent().y0) / axis.bbox.height
            left, top = axis.transAxes.inverted().transform(legend.get_bbox_to_anchor().min)
            legend.set_bbox_to_anchor((left, top - longer), axis.transAxes)


def save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if NARROW:
        _add_sparse_ticks(fig)
        _thin_crowded_ticks(fig)
    _note_hidden_intervals(fig)
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", metadata={"Date": None}, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    path.write_text(_embed_fonts(buffer.getvalue()), encoding="utf-8")
    return path


_TEXT = re.compile(r"<text\b([^>]*)>([^<]*)</text>")


def _font_data(weight: int, characters: str) -> str:
    """The chart font at ``weight``, cut to ``characters``, as a WOFF data URI."""
    options = font_subset.Options()
    options.flavor = "woff"
    options.layout_features = ["kern", "liga"]
    options.name_IDs = [1, 2]
    options.notdef_outline = True
    options.recalc_timestamp = False
    font = TTFont(CHART_FONT_FILES[weight], recalcTimestamp=False)
    subsetter = font_subset.Subsetter(options)
    subsetter.populate(text=characters)
    subsetter.subset(font)
    data = io.BytesIO()
    font_subset.save_font(font, data, options)
    return "data:font/woff;base64," + base64.b64encode(data.getvalue()).decode("ascii")


def _embed_fonts(svg: str) -> str:
    """Embed the glyphs a chart uses, by weight, and give its text a serif fallback.

    An SVG shown as an image cannot use the page's fonts, so without this the chart would be
    drawn in whatever serif the reader's system has, at widths the layout did not allow for.
    """
    by_weight: dict[int, set[str]] = {}
    for attributes, text in _TEXT.findall(svg):
        weight = HEADING_WEIGHT if "font-weight: 600" in attributes else 400
        by_weight.setdefault(weight, set()).update(html.unescape(text))
    if not by_weight:
        return svg
    # Labels laid out with two spaces keep them: SVG text collapses spaces unless told not to.
    rules = "text{white-space:pre}" + "".join(
        f"@font-face{{font-family:'{CHART_FONT}';font-weight:{weight};"
        f"src:url({_font_data(weight, ''.join(sorted(chars)))}) format('woff')}}"
        for weight, chars in sorted(by_weight.items())
    )
    svg = svg.replace(
        f"font-family: '{CHART_FONT}'", f"font-family: '{CHART_FONT}', 'Times New Roman', serif"
    )
    return svg.replace(
        '<defs>\n  <style type="text/css">', f'<defs>\n  <style type="text/css">{rules}', 1
    )


def caption(source: str, period: str, definition: str, n: str | int | None = None) -> str:
    parts = [f"Source: {source}", f"Period: {period}", f"Definition: {definition}"]
    if n is not None:
        parts.append(f"n = {n:,}" if isinstance(n, int) else f"n = {n}")
    return ". ".join(parts) + "."


def _tick(value: float, _: object = None) -> str:
    """Thousands separators, and up to two decimals only when the tick is not a whole number."""
    if float(value).is_integer():
        return f"{value:,.0f}".replace("-", MINUS)
    return f"{value:,.2f}".rstrip("0").rstrip(".").replace("-", MINUS)


def _thousands(axis: plt.Axes) -> None:
    axis.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_tick))


def _integer_x(axis: plt.Axes, nbins: int | str = "auto") -> None:
    """Whole-number x ticks (years); ``nbins`` limits the count in small panels."""
    axis.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=nbins, integer=True))


def _percent_text(value: float, decimals: int | None = None, signed: bool = False) -> str:
    """A share as a percentage: fixed ``decimals`` when given, otherwise up to two and only when
    the tick is not a whole percentage, so 2.5% and 7.5% are not both printed as 2% and 8%."""
    scaled = value * 100
    if decimals is not None:
        text = f"{scaled:.{decimals}f}"
    else:
        text = f"{scaled:.2f}".rstrip("0").rstrip(".")
    if float(text) == 0:
        text = text.lstrip("-")  # never "+0%" or "-0%"
    elif signed and not text.startswith("-"):
        text = f"+{text}"
    return f"{text}%".replace("-", MINUS)


def _percent(axis: plt.Axes, decimals: int | None = None) -> None:
    axis.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: _percent_text(v, decimals))
    )


def _reference_line(axis: plt.Axes, value: float, vertical: bool = False) -> None:
    """The value a comparison is read against: a dotted dark-grey line."""
    draw = axis.axvline if vertical else axis.axhline
    draw(value, color=REFERENCE, linewidth=1.1, linestyle=":", zorder=1)


def _end_labels(
    axis: plt.Axes, entries: list[tuple[float, float, str, str]], width: int = 24
) -> None:
    """Label lines at their right ends, nudging labels apart vertically so that none overlap.

    ``entries`` are ``(x, y, text, colour)`` at each line's last point. Labels are placed in
    display space, at least one line of text apart, and kept as close to their lines as that
    allows; the text is wrapped at ``width`` characters (at most 13 in a narrow chart).
    """
    if not entries:
        return
    if NARROW:
        width = min(width, 13)
    figure = axis.figure
    transform = axis.transData
    texts = [_wrap(text, width) for _, _, text, _ in entries]
    anchors = [transform.transform((x, y)) for x, y, _, _ in entries]
    line_height = TICK_SIZE * 1.25 * figure.dpi / 72
    heights = [line_height * (text.count("\n") + 1) for text in texts]
    order = sorted(range(len(entries)), key=lambda i: anchors[i][1])
    targets = {i: anchors[i][1] for i in order}
    # Relax overlapping neighbours apart, half each way, until every pair has room.
    for _ in range(200):
        moved = False
        for lower, upper in zip(order, order[1:]):
            room = (heights[lower] + heights[upper]) / 2
            gap = targets[upper] - targets[lower]
            if gap < room - 0.01:
                shift = (room - gap) / 2
                targets[lower] -= shift
                targets[upper] += shift
                moved = True
        if not moved:
            break
    inverse = transform.inverted()
    for i, (x, _, _, colour) in enumerate(entries):
        _, y = inverse.transform((anchors[i][0], targets[i]))
        axis.annotate(
            texts[i],
            (x, y),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=TICK_SIZE,
            color=TEXT_SECONDARY if colour in GREYS else LABEL_SHADES.get(colour, colour),
            annotation_clip=False,
            # A reference line that runs under a label stops short of its text.
            bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 0.6},
        )


def _line_look(
    names: list[object], focal: object | None, colors: dict[str, str] | None
) -> dict[object, dict[str, object]]:
    """Colour, dash and width for each series: one accent among greys, or categorical."""
    looks: dict[object, dict[str, object]] = {}
    context = 0
    for index, name in enumerate(names):
        if colors and str(name) in colors:
            looks[name] = {"color": colors[str(name)], "linestyle": "-", "linewidth": 1.8}
        elif focal is not None:
            if name == focal:
                looks[name] = {"color": ACCENT, "linestyle": "-", "linewidth": 2.2}
            else:
                colour, dash = CONTEXT_STYLES[context % len(CONTEXT_STYLES)]
                looks[name] = {"color": colour, "linestyle": dash, "linewidth": 1.5}
                context += 1
        else:
            looks[name] = {"color": CATEGORICAL[index], **_series_style(index)}
    return looks


def bar_shares(
    frame: pd.DataFrame,
    x: str,
    series: str,
    value: str,
    path: Path,
    title: str,
    order: list[str] | None = None,
    height: float = 4.6,
    colors: list[str] | None = None,
    hidden: tuple[str, ...] = (),
) -> Path:
    """Stacked 100 % bars, one colour per series in fixed order, thin surface gaps between them.

    ``hidden`` names series too small to see: they count in each bar's total, so the drawn
    shares are shares of everything, but they are neither drawn nor given a legend entry.
    """
    apply_style()
    wide = frame.pivot_table(index=x, columns=series, values=value, aggfunc="sum").fillna(0)
    if order:
        unknown = sorted(set(map(str, wide.columns)) - set(order) - set(hidden))
        if unknown:
            raise ValueError(f"series not in order: {unknown}")
        wide = wide.reindex(columns=[c for c in [*order, *hidden] if c in wide.columns])
    shares = wide.div(wide.sum(axis=1), axis=0)
    shares = shares.drop(columns=[c for c in hidden if c in shares.columns])
    palette = list(colors) if colors else list(CATEGORICAL)
    if shares.shape[1] > len(palette):
        raise ValueError("more series than fixed colours; fold to 'Other'")
    fig, axis = _subplots(figsize=(FIGURE_WIDTH, height))
    bottom = np.zeros(len(shares))
    positions = np.arange(len(shares))
    for index, column in enumerate(shares.columns):
        values = shares[column].to_numpy()
        light = matplotlib.colors.to_rgb(palette[index])
        outlined = 0.2126 * light[0] + 0.7152 * light[1] + 0.0722 * light[2] > 0.6
        axis.bar(
            positions,
            values,
            bottom=bottom,
            width=0.72,
            color=palette[index],
            # A pale fill gets an outline, so its segment and legend key stay visible on white.
            edgecolor=NEUTRAL if outlined else SURFACE,
            linewidth=0.8 if outlined else 1.2,
            label=_axis_text(str(column)),
        )
        bottom = bottom + values
    axis.set_xticks(positions, [str(v) for v in shares.index])
    axis.tick_params(axis="x", length=0)
    axis.set_ylim(0, 1)
    _percent(axis)
    _title(path, title)
    _legend_below(axis, -0.08, 2)
    return save(fig, path)


def heatmap(
    matrix: pd.DataFrame,
    path: Path,
    title: str,
    value_format: str = "{:.0f}",
    annotate: bool | None = None,
    percent: bool = False,
    height: float | None = None,
    xlabel: str = "",
    ylabel: str = "",
    bins: tuple[float, ...] | None = None,
) -> Path:
    """Sequential one-hue heatmap of a rows × columns matrix; cells annotated when there are few.

    ``bins`` (ascending edges, at most six bands) draws a binned scale instead of a continuous
    one: one shade of the ramp a band, darkest at the top, with every edge labelled on the
    colour bar. Cells are parted by thin lines of the background, and an empty cell is left
    blank.
    """
    apply_style()
    rows, cols = matrix.shape
    row_labels = [_fit(r) for r in matrix.index]
    height = height or max(2.5, 0.28 * rows + 1.6)
    if NARROW:
        # Room for the wrapped row labels and for the colour scale under the cells.
        height = max(height, (0.08 + 0.13 * _lines(row_labels)) * rows + 2.0)
    fig, axis = _subplots(figsize=(FIGURE_WIDTH, height))
    values = matrix.to_numpy(dtype=float)
    if bins is not None:
        if len(bins) - 1 > len(SEQUENTIAL) or list(bins) != sorted(bins):
            raise ValueError("heatmap bins: ascending edges of at most six bands")
        cmap = matplotlib.colors.ListedColormap(SEQUENTIAL[len(SEQUENTIAL) - len(bins) + 1 :])
        norm = matplotlib.colors.BoundaryNorm(bins, cmap.N)
    else:
        cmap, norm = SEQUENTIAL_CMAP, None
    image = axis.imshow(
        values, cmap=cmap.with_extremes(bad=SURFACE), norm=norm, aspect="auto", interpolation="none"
    )
    axis.grid(False)
    axis.set_xticks(
        range(cols),
        [str(c) for c in matrix.columns],
        fontsize=NOTE_SIZE,
        rotation=90 if NARROW and cols > 6 else 0,
    )
    axis.set_yticks(range(rows), row_labels, fontsize=NOTE_SIZE)
    # Thin background lines between the cells, so a row can be followed across the columns.
    axis.set_xticks(np.arange(cols + 1) - 0.5, minor=True)
    axis.set_yticks(np.arange(rows + 1) - 0.5, minor=True)
    axis.grid(True, which="minor", axis="both", color=SURFACE, linewidth=1.0)
    axis.tick_params(which="both", length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    if annotate is None:
        annotate = rows * cols <= 60
    if annotate:
        threshold = np.nanmin(values) + 0.55 * (np.nanmax(values) - np.nanmin(values))
        for r in range(rows):
            for c in range(cols):
                cell = values[r, c]
                if np.isnan(cell):
                    continue
                if percent:
                    text = f"{cell * 100:.1f}%" if cell < 0.1 else f"{cell * 100:.0f}%"
                else:
                    text = value_format.format(cell)
                axis.text(
                    c,
                    r,
                    text,
                    ha="center",
                    va="center",
                    fontsize=NOTE_SIZE,
                    color=SURFACE if cell >= threshold else TEXT_PRIMARY,
                )
    if NARROW:
        # The scale goes under the cells, where it does not take width from them.
        bar = fig.colorbar(image, ax=axis, location="bottom", fraction=0.025, pad=0.02, aspect=25)
    else:
        bar = fig.colorbar(image, ax=axis, fraction=0.03, pad=0.02)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)
    if bins is not None:
        # Every band's edges, the lowest included, so each colour reads as a range.
        bar.set_ticks(list(bins))
    if percent:
        # One decimal on every tick as soon as one tick is not a whole percentage, otherwise a
        # bar with ticks every half point would print the same label three times.
        whole = all(round(float(t) * 100, 6).is_integer() for t in bar.get_ticks())
        decimals = 0 if whole else 1
        bar.formatter = matplotlib.ticker.FuncFormatter(lambda v, _: _percent_text(v, decimals))
    else:
        bar.formatter = matplotlib.ticker.FuncFormatter(_tick)
    bar.update_ticks()
    _title(path, title)
    axis.set_xlabel(_axis_text(xlabel))
    axis.set_ylabel(_axis_text(ylabel))
    return save(fig, path)


# How each kind of row is drawn in a dot-and-interval chart: the estimate a chart is about, a
# comparison (a descriptive table), a baseline with nothing to estimate, the reference row the
# others are measured against, and a pooled or adjusted summary.
DOT_STYLES: dict[str, dict[str, object]] = {
    "focal": {
        "marker": "o",
        "size": 6.5,
        "face": ACCENT,
        "edge": SURFACE,
        "line": ACCENT,
        "alpha": 0.8,
    },
    "context": {
        "marker": "s",
        "size": 5.5,
        "face": NEUTRAL,
        "edge": SURFACE,
        "line": NEUTRAL,
        "alpha": 0.8,
    },
    "baseline": {
        "marker": "o",
        "size": 5.5,
        "face": SURFACE,
        "edge": NEUTRAL,
        "line": NEUTRAL_LIGHT,
        "alpha": 1.0,
    },
    "reference": {
        "marker": "o",
        "size": 6.0,
        "face": SURFACE,
        "edge": NEUTRAL,
        "line": NEUTRAL,
        "alpha": 0.9,
    },
    "summary": {
        "marker": "D",
        "size": 6.0,
        "face": TEXT_PRIMARY,
        "edge": SURFACE,
        "line": TEXT_PRIMARY,
        "alpha": 0.9,
    },
    # An estimate that rests on a further assumption (a conditional estimate): the focal colour,
    # hollow.
    "conditional": {
        "marker": "o",
        "size": 6.5,
        "face": SURFACE,
        "edge": ACCENT,
        "line": ACCENT,
        "alpha": 0.8,
    },
}
# A range across alternative assumptions, drawn as a broad light band behind a row's estimate and
# interval, so that it never looks like the interval: the interval is sampling error, the band
# how far the estimate moves under other analytic choices.
RANGE_BAND = {"color": "#d7d7d4", "linewidth": 8.0}


def _log_ratio_axis(
    axis: plt.Axes, lows, highs, reference: float | None = None, dense: bool = False
) -> None:
    """A logarithmic value axis for ratios: the range of the intervals (and the reference line)
    with a little room, labelled at each doubling, or also at 0.75, 1.5, 3 and so on when the
    range holds fewer than three doublings or ``dense`` asks for them."""
    values = [float(v) for v in [*lows, *highs] if pd.notna(v) and float(v) > 0]
    if reference is not None:
        values.append(float(reference))
    left, right = min(values) / 1.15, max(values) * 1.15
    axis.set_xscale("log")
    axis.set_xlim(left, right)
    doublings = [2.0**power for power in range(-4, 5)]
    ticks = [tick for tick in doublings if left <= tick <= right]
    if len(ticks) < 3 or dense:
        extended = sorted({*doublings, *(1.5 * tick for tick in doublings if tick >= 0.5)})
        ticks = [tick for tick in extended if left <= tick <= right]
    axis.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    axis.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axis.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))


def _dots(axis: plt.Axes, xs, ys, lows, highs, kind: str) -> None:
    look = DOT_STYLES[kind]
    intervals = axis.hlines(
        ys, lows, highs, color=look["line"], linewidth=1.6, alpha=look["alpha"], zorder=2
    )
    (markers,) = axis.plot(
        xs,
        ys,
        marker=look["marker"],
        markersize=_mark(look["size"]),
        markerfacecolor=look["face"],
        markeredgecolor=look["edge"] if look["face"] != SURFACE else look["edge"],
        markeredgewidth=1.0 if look["face"] != SURFACE else 1.4,
        linestyle="none",
        zorder=3,
    )
    ESTIMATES.setdefault(axis.figure, []).append((intervals, markers))


def dot_interval(
    frame: pd.DataFrame,
    label: str,
    value: str,
    low: str,
    high: str,
    path: Path,
    title: str,
    xlabel: str = "",
    reference: float | None = None,
    reference_label: str = "",
    percent: bool = False,
    highlight: str | None = None,
    keep_order: bool = False,
    reference_row: str | None = None,
    style: str | None = None,
    group: str | None = None,
    xlim: tuple[float, float] | None = None,
    log: bool = False,
    integer_ticks: bool = False,
    range_low: str | None = None,
    range_high: str | None = None,
    legend: dict[str, str] | None = None,
) -> Path:
    """Dots with interval whiskers, one row per label, highest value at the top.

    ``log`` draws the value axis on a logarithmic scale, for ratios, with labelled ticks at each
    doubling (as in ``forest``), so that a halving and a doubling look the same size.
    ``integer_ticks`` puts the value axis's ticks on whole numbers only, for counts and rates whose
    ticks would otherwise carry needless decimals.

    ``keep_order`` keeps the frame's own order (first row at the top) instead of ranking.
    ``highlight`` names a boolean column: its rows are drawn as filled accent dots and the
    others as hollow grey ones, for a true estimate among placebos. ``reference_row`` names the
    row the others are compared with, drawn hollow and grey and labelled as the reference.
    ``style`` names a column giving each row's kind (a key of ``DOT_STYLES``), and ``group`` a
    column whose values head blocks of rows (implies ``keep_order``). ``xlim`` fixes the value
    axis; a row whose value lies beyond its right end is written out at that end instead. A row
    with no value is a note: its label is written with nothing drawn beside it, so that a gap in
    a sequence (years left out, say) shows on the axis.

    ``range_low`` and ``range_high`` name columns of a range across alternative assumptions,
    drawn as a light band behind each row that has one (:data:`RANGE_BAND`), and taken into the
    value axis. ``legend`` lists the elements drawn, under the chart: each key is a kind of row
    (a key of ``DOT_STYLES``) or ``"range"`` for the band, and each value its text.
    """
    apply_style()
    if keep_order or group is not None:
        ordered = frame.reset_index(drop=True)
    else:
        ordered = frame.sort_values(value, ascending=False).reset_index(drop=True)
    kinds = []
    for _, row in ordered.iterrows():
        if style is not None:
            kinds.append(str(row[style]))
        elif reference_row is not None and str(row[label]) == reference_row:
            kinds.append("reference")
        elif highlight is not None:
            kinds.append("focal" if bool(row[highlight]) else "reference")
        else:
            kinds.append("focal")
    # Rows top to bottom, with a heading row before each group.
    rows: list[tuple[str, int | None]] = []
    previous = object()
    for index, row in ordered.iterrows():
        if group is not None and row[group] != previous:
            rows.append((str(row[group]), None))
            previous = row[group]
        text = str(row[label])
        if kinds[index] == "reference" and reference_row is not None:
            text += " (reference)"
        rows.append((text, index))
    rows = [(_fit(text), index) for text, index in rows]
    positions = _row_positions([text for text, _ in rows])
    top = positions[0]
    height = max(2.4, 0.27 * (top + 1) + 1.0)
    fig, axis = _subplots(figsize=(FIGURE_WIDTH, height))
    notes = {i for i in ordered.index if pd.isna(ordered.loc[i, value])}
    banded = range_low is not None and range_high is not None
    if banded:
        for pos, (_, i) in zip(positions, rows):
            if i is None or i in notes:
                continue
            start, end = ordered.loc[i, range_low], ordered.loc[i, range_high]
            if pd.notna(start) and pd.notna(end):
                axis.hlines(
                    pos,
                    float(start),
                    float(end),
                    color=RANGE_BAND["color"],
                    linewidth=RANGE_BAND["linewidth"],
                    capstyle="butt",
                    zorder=1,
                )
    for kind in DOT_STYLES:
        picked = [
            (pos, i)
            for pos, (_, i) in zip(positions, rows)
            if i is not None and i not in notes and kinds[i] == kind
        ]
        if not picked:
            continue
        ys = [pos for pos, _ in picked]
        idx = [i for _, i in picked]
        _dots(
            axis,
            ordered.loc[idx, value],
            ys,
            ordered.loc[idx, low],
            ordered.loc[idx, high],
            kind,
        )
    # A band is taller than a whisker: the reference line's label stands higher above the top row.
    headroom = 0.4 if banded else 0.0
    if reference is not None:
        _reference_line(axis, reference, vertical=True)
        if reference_label:
            axis.annotate(
                reference_label,
                (reference, top + 0.45 + headroom),
                xytext=(4, 0),
                textcoords="offset points",
                fontsize=NOTE_SIZE,
                color=TEXT_SECONDARY,
                va="center",
            )
    axis.set_yticks(positions, [text for text, _ in rows], fontsize=TICK_SIZE)
    for tick, (_, i) in zip(axis.get_yticklabels(), rows):
        if i is None:
            tick.set_fontweight(HEADING_WEIGHT)
            tick.set_color(TEXT_PRIMARY)
    # A dot at the axis's left end (a share of 0%) reaches past it: the labels stand clear of it.
    axis.tick_params(axis="y", length=0, pad=6)
    axis.spines["left"].set_visible(False)
    axis.grid(True, axis="x")
    axis.grid(False, axis="y")
    if xlim is not None:
        axis.set_xlim(*xlim)
        for pos, (_, i) in zip(positions, rows):
            if i is None or i in notes or float(ordered.loc[i, value]) <= xlim[1]:
                continue
            shown = (
                _percent_text(float(ordered.loc[i, value]), 1)
                if percent
                else _tick(float(ordered.loc[i, value]))
            )
            # The value is written out, with a short arrow to the axis end it lies beyond.
            axis.annotate(
                shown,
                (xlim[1], pos),
                xytext=(-22, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                fontsize=NOTE_SIZE,
                color=TEXT_PRIMARY,
                arrowprops={"arrowstyle": "->", "color": TEXT_PRIMARY, "lw": 0.8, "shrinkA": 3},
            )
    elif log:
        lows, highs = list(ordered[low]), list(ordered[high])
        if banded:
            lows, highs = lows + list(ordered[range_low]), highs + list(ordered[range_high])
        # Ranges are read against more ticks than intervals alone.
        _log_ratio_axis(axis, lows, highs, reference, dense=banded)
    elif float(ordered[low].min()) >= -1e-9:
        axis.set_xlim(left=0)
        # A share of 0 sits on the axis: its marker and interval are drawn whole, not cut in half
        # by the plot edge (every value lies inside the limits, so nothing else leaves the axes).
        for artist in [*axis.lines, *axis.collections]:
            artist.set_clip_on(False)
    if integer_ticks and not log:
        axis.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        axis.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    if percent:
        # Changes carry a sign; shares do not (an interval may end a rounding error below 0).
        signed = float(ordered[low].min()) < -1e-9
        axis.xaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda v, _: _percent_text(v, signed=signed))
        )
    axis.set_ylim(-0.7, top + 0.7 + headroom)
    _title(path, title)
    axis.set_xlabel(_axis_text(xlabel))
    if legend:
        handles = []
        for key, text in legend.items():
            if key == "range":
                handles.append(
                    matplotlib.lines.Line2D(
                        [],
                        [],
                        color=RANGE_BAND["color"],
                        linewidth=RANGE_BAND["linewidth"],
                        solid_capstyle="butt",
                        label=_axis_text(text),
                    )
                )
                continue
            look = DOT_STYLES[key]
            hollow = look["face"] == SURFACE
            handles.append(
                matplotlib.lines.Line2D(
                    [],
                    [],
                    color=look["line"],
                    alpha=look["alpha"],
                    linewidth=1.6,
                    marker=look["marker"],
                    markersize=_mark(look["size"]),
                    markerfacecolor=look["face"],
                    markeredgecolor=look["edge"],
                    markeredgewidth=1.4 if hollow else 1.0,
                    label=_axis_text(text),
                )
            )
        # Under the axis title, in one row (a narrow chart stacks the entries).
        _legend_below(axis, -0.27, len(handles), handles=handles)
    return save(fig, path)


def forest(
    frame: pd.DataFrame,
    group: str,
    label: str,
    value: str,
    low: str,
    high: str,
    path: Path,
    title: str,
    xlabel: str = "Odds ratio (log scale)",
    reference_flag: str | None = None,
) -> Path:
    """Odds ratios on a log axis, one row per level, grouped by predictor with group headings.

    Rows flagged by ``reference_flag`` are drawn as hollow markers at 1 with no whisker. A level
    with an odds ratio and no interval is drawn as its marker alone and its label says so, since a
    marker alone looks like a very narrow interval. A level the fit could not estimate (no crashes
    of the modelled outcome, so no odds ratio) is left out of the plot altogether rather than drawn
    as a labelled but empty row; the caption names it.
    """
    apply_style()
    estimable = frame[value].notna()
    if reference_flag is not None:
        estimable = estimable | frame[reference_flag].astype(bool)
    frame = frame[estimable]
    rows: list[tuple[str, pd.Series | None]] = []
    for name, block in frame.groupby(group, sort=False):
        rows.append((_fit(name), None))
        for _, row in block.iterrows():
            is_reference = reference_flag is not None and bool(row[reference_flag])
            alone = not is_reference and pd.isna(row[low])
            rows.append((_fit(f"{row[label]} {NO_INTERVAL}" if alone else row[label]), row))
    positions = _row_positions([text for text, _ in rows])
    top = positions[0]
    height = max(3.5, 0.24 * (top + 1) + 1.2)
    fig, axis = _subplots(figsize=(FIGURE_WIDTH, height))
    tick_labels = []
    for position, (text, row) in zip(positions, rows):
        if row is None:
            tick_labels.append(text)
            continue
        tick_labels.append("    " + text)
        is_reference = bool(row[reference_flag]) if reference_flag else False
        if is_reference:
            _dots(axis, [1.0], [position], [1.0], [1.0], "reference")
            continue
        ends = (row[low], row[high]) if pd.notna(row[low]) else (row[value], row[value])
        _dots(axis, [row[value]], [position], [ends[0]], [ends[1]], "focal")
    _reference_line(axis, 1.0, vertical=True)
    axis.set_xscale("log")
    axis.set_yticks(positions, tick_labels, fontsize=NOTE_SIZE)
    for tick, (_, row) in zip(axis.get_yticklabels(), rows):
        if row is None:
            tick.set_fontweight(HEADING_WEIGHT)
            tick.set_color(TEXT_PRIMARY)
    axis.tick_params(axis="y", length=0)
    axis.spines["left"].set_visible(False)
    # Labelled ticks at each doubling either side of 1; the default log locator labels only the
    # powers of ten, which leaves everything between 1 and 10 without a number.
    axis.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.1, 0.25, 0.5, 1, 2, 4, 8]))
    axis.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axis.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axis.grid(True, axis="x")
    axis.grid(False, axis="y")
    axis.set_ylim(-0.7, top + 0.7)
    _title(path, title)
    axis.set_xlabel(_axis_text(xlabel))
    return save(fig, path)


def calibration(
    frame: pd.DataFrame,
    predicted: str,
    observed: str,
    path: Path,
    title: str,
    series: str | None = None,
    xlabel: str = "Mean predicted probability in the decile",
) -> Path:
    """Observed share against mean predicted probability by bin (deciles by default), with the
    diagonal on which the two are equal."""
    apply_style()
    fig, axis = _subplots(figsize=(FIGURE_WIDTH, 4.8 if not NARROW else FIGURE_WIDTH))
    groups = [(None, frame)] if series is None else list(frame.groupby(series, sort=False))
    top = 0.0
    for index, (name, group) in enumerate(groups):
        group = group.sort_values(predicted)
        axis.plot(
            group[predicted],
            group[observed],
            marker=MARKERS[index % len(MARKERS)],
            markersize=_mark(6.5),
            linestyle=LINE_STYLES[index % len(LINE_STYLES)],
            linewidth=1.6,
            color=CATEGORICAL[index],
            markeredgecolor=SURFACE,
            markeredgewidth=1,
            label=None if name is None else str(name),
        )
        top = max(top, float(group[[predicted, observed]].max().max()))
    limit = top * 1.05
    axis.plot([0, limit], [0, limit], color=REFERENCE, linewidth=1.1, linestyle=":", zorder=1)
    axis.annotate(
        "predicted = observed",
        (limit * 0.97, limit * 0.97),
        ha="right",
        va="bottom",
        fontsize=NOTE_SIZE,
        color=TEXT_SECONDARY,
        rotation=0,
    )
    axis.set_xlim(-0.015 * limit, limit)
    axis.set_ylim(-0.015 * limit, limit)
    axis.grid(True, axis="both")
    _percent(axis, 1)
    axis.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:.1f}%"))
    _title(path, title)
    axis.set_xlabel(_axis_text(xlabel))
    axis.set_ylabel("Observed share")
    # Each series is named at its last point, to the left of it near the top right corner.
    for index, (name, group) in enumerate(groups):
        if name is None:
            continue
        last = group.sort_values(predicted).iloc[-1]
        right = float(last[predicted]) > 0.6 * limit
        axis.annotate(
            str(name),
            (float(last[predicted]), float(last[observed])),
            xytext=(-9, 3) if right else (9, -3),
            textcoords="offset points",
            ha="right" if right else "left",
            va="bottom" if right else "top",
            fontsize=TICK_SIZE,
            color=LABEL_SHADES.get(CATEGORICAL[index], CATEGORICAL[index]),
            bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 0.6},
        )
    return save(fig, path)


def calibration_comparison(
    frame: pd.DataFrame,
    path: Path,
    title: str,
    series: dict[str, str],
    xlabel: str = "Predicted probability (mean in the group)",
    ylabel: str = "Observed share",
) -> Path:
    """Observed share against mean predicted probability, by equal-sized group of prediction, for
    two estimators on the same records, every dot at its group's own mean prediction with its 95%
    interval, and a legend naming the two. The first in ``series`` is drawn as filled dots; the
    second as larger open rings, their intervals wider and paler behind the first's, so that both
    show where the two predict alike. Equal axes, with the diagonal on which prediction equals
    observation."""
    apply_style()
    side = min(5.4, FIGURE_WIDTH)
    # A narrow chart is taller than wide, so that its square plot takes the column's width and the
    # wrapped axis label and the legend stand under it.
    fig, axis = _subplots(figsize=(side, side * 1.3 if NARROW else side))
    top = float(frame[["mean_predicted", "observed_high"]].max().max()) * 1.06
    axis.plot([0, top], [0, top], color=REFERENCE, linewidth=1.1, linestyle=":", zorder=1)
    # A narrow chart's label is long against its axes: it starts lower so that it ends inside.
    start = (0.45, 0.37) if NARROW else (0.62, 0.56)
    axis.annotate(
        "predicted = observed",
        (top * start[0], top * start[1]),
        ha="left",
        va="top",
        rotation=45,
        rotation_mode="anchor",
        fontsize=NOTE_SIZE,
        color=TEXT_SECONDARY,
    )
    # Each estimator's marker (its colour, face and size) and interval (colour, width and layer).
    styles = [
        ((ACCENT, ACCENT, 5), (ACCENT, 1.4, 2)),
        ((NEUTRAL, "none", 9.5), (NEUTRAL_LIGHT, 3.2, 1.5)),
    ]
    handles = []
    for (estimator, label), (marker, interval) in zip(series.items(), styles, strict=True):
        part = frame[frame.estimator == estimator].sort_values("mean_predicted")
        colour, face, size = marker
        line_colour, line_width, layer = interval
        intervals = axis.vlines(
            part.mean_predicted,
            part.observed_low,
            part.observed_high,
            color=line_colour,
            linewidth=line_width,
            zorder=layer,
        )
        look = {
            "marker": "o",
            "markerfacecolor": face,
            "markeredgecolor": colour,
            "markeredgewidth": 1.4,
            "markersize": _mark(size),
        }
        (markers,) = axis.plot(
            part.mean_predicted, part.observed, linestyle="none", zorder=3, **look
        )
        ESTIMATES.setdefault(fig, []).append((intervals, markers))
        handles.append(
            matplotlib.lines.Line2D(
                [],
                [],
                color=line_colour,
                linewidth=line_width,
                solid_capstyle="butt",
                label=_axis_text(label),
                **look,
            )
        )
    if NARROW:
        # Inside a narrow chart's axes the legend would cover the highest groups.
        _legend_below(axis, 0, 1, handles=handles, frameon=False, handletextpad=0.4)
    else:
        axis.legend(
            handles=handles,
            loc="upper left",
            frameon=False,
            fontsize=NOTE_SIZE + 0.5,
            handletextpad=0.4,
            borderaxespad=0.2,
        )
    axis.set_xlim(0, top)
    axis.set_ylim(0, top)
    axis.set_aspect("equal", adjustable="box")
    axis.grid(True, axis="both")
    _percent(axis, 0)
    axis.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))
    _title(path, title)
    axis.set_xlabel(_axis_text(xlabel))
    axis.set_ylabel(_axis_text(ylabel))
    return save(fig, path)


# The bands of the missing-values chart: most fields are recorded in nearly every crash, so the
# top bands are narrow and the bottom ones wide.
RECORDED_BINS = (0.0, 0.2, 0.5, 0.8, 0.95, 1.0)


def missingness_heatmap(matrix: pd.DataFrame, path: Path, title: str) -> Path:
    """Field × year share of crashes with a value recorded, one row per field in the matrix's
    order (first at the top), on a binned scale."""
    return heatmap(
        matrix,
        path,
        title,
        percent=True,
        annotate=False,
        height=max(4.0, 0.24 * len(matrix) + 1.5),
        xlabel="Year",
        bins=RECORDED_BINS,
    )


def _panel_title(axis: plt.Axes, text: str, panels: int) -> None:
    """A small-multiple panel's title, wrapped to the panel's width so neighbours never collide."""
    width = int(FIGURE_WIDTH * 72 / max(panels, 1) / (FONT_SIZE * 0.56))
    axis.set_title(_wrap(text, width), fontsize=FONT_SIZE, loc="left")


def dot_interval_panels(
    frame: pd.DataFrame,
    panel: str,
    label: str,
    value: str,
    low: str,
    high: str,
    path: Path,
    title: str,
    order: list[str] | None = None,
    panel_order: list[str] | None = None,
    xlabel: str = "",
    reference: float | None = None,
    from_zero: bool = True,
    shared: bool = False,
    log: bool = False,
) -> Path:
    """Side-by-side dot-and-whisker panels sharing one row order (``order``, top to bottom).

    ``log`` (with ``shared``) puts every panel on one logarithmic scale, for ratios.

    Each panel has its own x scale, from zero unless ``from_zero`` is False (ratios read against
    ``reference``), so the panels compare rankings, not magnitudes; with ``shared`` every panel
    has the same scale and ticks, for panels of one measure. ``reference`` draws the same dotted
    vertical line on every panel, the null value a ratio is read against, and is always inside
    the scale. A row a panel has no value for says so. The axis label is written once, under
    the middle panel. A narrow chart stacks the panels, each with its labels and scale.
    """
    apply_style()
    labels_order = order or list(dict.fromkeys(frame[label]))
    panels = panel_order or list(dict.fromkeys(frame[panel]))
    row_labels = [_fit(v) for v in labels_order]
    if NARROW:
        panel_height = 0.3 * (_row_positions(row_labels)[0] + 1) + 0.75
        shape, size = (len(panels), 1), (FIGURE_WIDTH, panel_height * len(panels) + 0.4)
    else:
        shape, size = (1, len(panels)), (FIGURE_WIDTH, max(2.8, 0.34 * len(labels_order) + 1.6))
    fig, axes = plt.subplots(
        *shape,
        figsize=size,
        sharey=True,
        sharex=shared,
        constrained_layout=True,
    )
    axes = np.atleast_1d(axes)
    positions = _row_positions(row_labels)
    for axis, name in zip(axes, panels):
        block = frame[frame[panel] == name].set_index(label).reindex(labels_order)
        _dots(axis, block[value], positions, block[low], block[high], "focal")
        for pos, missing in zip(positions, block[value].isna()):
            if missing:
                axis.annotate(
                    "not available",
                    (0.03, pos),
                    xycoords=("axes fraction", "data"),
                    bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 0.6},
                    zorder=3,
                    va="center",
                    fontsize=NOTE_SIZE,
                    color=TEXT_SECONDARY,
                )
        _panel_title(axis, str(name), shape[1])
        axis.grid(True, axis="x")
        axis.grid(False, axis="y")
        axis.spines["left"].set_visible(False)
        axis.tick_params(axis="y", length=0)
        # Stacked panels each keep their scale's numbers.
        axis.tick_params(axis="x", labelbottom=True)
        if from_zero:
            axis.set_xlim(left=0)
        if reference is not None and not shared:
            left, right = axis.get_xlim()
            pad = 0.05 * (right - left)
            axis.set_xlim(min(left, reference - pad), max(right, reference + pad))
        axis.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_tick))
        axis.xaxis.set_major_locator(
            # A stacked panel is the full width of a narrow chart, with room for more numbers. A
            # panel beside others needs three at least: a ratio is read on both sides of 1.
            matplotlib.ticker.MaxNLocator(nbins=6 if NARROW else 5, steps=[1, 2, 2.5, 5, 10])
        )
        axis.tick_params(labelsize=NOTE_SIZE)
        if reference is not None:
            _reference_line(axis, reference, vertical=True)
    if shared and log:
        # One logarithmic scale for every panel (the axes share x), set once all are drawn.
        _log_ratio_axis(axes[0], frame[low], frame[high], reference)
        for axis in axes:
            axis.tick_params(labelsize=NOTE_SIZE)
    elif shared:
        # One scale for every panel, set once all of them are drawn.
        left = 0.0 if from_zero else float(frame[low].min())
        right = float(frame[high].max())
        if reference is not None:
            left, right = min(left, reference), max(right, reference)
        pad = 0.05 * (right - left)
        axes[0].set_xlim(left if from_zero else left - pad, right + pad)
    if xlabel:
        fig.supxlabel(_axis_text(xlabel), fontsize=NOTE_SIZE, color=TEXT_SECONDARY)
    axes[0].set_yticks(positions, row_labels, fontsize=TICK_SIZE)
    axes[0].set_ylim(-0.7, positions[0] + 0.7)
    _title(path, title)
    return save(fig, path)


def slope(
    frame: pd.DataFrame,
    label: str,
    left: str,
    right: str,
    path: Path,
    title: str,
    left_title: str,
    right_title: str,
    value_format: str = "{:,.1f}",
    highlight: list[str] | None = None,
) -> Path:
    """Two ranked columns joined by a line per row: how each label moves between two measures.

    Rows are placed by rank on each side (highest value at the top); the values are printed next to
    the labels so the reader has the numbers, not only the order. ``highlight`` names the rows
    drawn in the accent; the others are grey.
    """
    apply_style()
    n = len(frame)
    left_rank = frame[left].rank(ascending=False, method="first")
    right_rank = frame[right].rank(ascending=False, method="first")
    picked = set(highlight or [])
    fig, axis = _subplots(figsize=(FIGURE_WIDTH, max(3.0, 0.42 * n + 1.4)))
    # A narrow chart wraps the names, which are written on both sides, at 14 characters.
    names = [_fit(row[label], 14) for _, row in frame.iterrows()]
    # The gap between a dot and its text, in data units: the same few points at either width.
    gap = 0.08 if NARROW else 0.04
    for index, (_, row) in enumerate(frame.iterrows()):
        y0, y1 = n - left_rank.iloc[index], n - right_rank.iloc[index]
        focal = str(row[label]) in picked
        colour = ACCENT if focal else NEUTRAL_LIGHT
        text_colour = TEXT_PRIMARY if focal or not picked else TEXT_SECONDARY
        axis.plot(
            [0, 1],
            [y0, y1],
            color=colour,
            linewidth=2.2 if focal else 1.6,
            marker="o",
            markersize=6 if focal else 5,
            zorder=3 if focal else 2,
        )
        weight = HEADING_WEIGHT if focal else "normal"
        axis.text(
            -gap,
            y0,
            f"{names[index]}  {value_format.format(row[left])}",
            ha="right",
            va="center",
            fontsize=TICK_SIZE,
            color=text_colour,
            fontweight=weight,
        )
        axis.text(
            1 + gap,
            y1,
            f"{value_format.format(row[right])}  {names[index]}",
            ha="left",
            va="center",
            fontsize=TICK_SIZE,
            color=text_colour,
            fontweight=weight,
        )
    # A narrow chart's columns are too close for a heading of more than a dozen characters.
    for x, heading in ((0, left_title), (1, right_title)):
        axis.text(
            x,
            n - 0.2,
            _fit(heading, 12),
            ha="center",
            va="bottom",
            fontsize=TICK_SIZE,
            color=TEXT_SECONDARY,
        )
    axis.set_xlim(*((-1.0, 2.0) if NARROW else (-0.9, 1.9)))
    axis.set_ylim(-0.6, n + 0.4)
    axis.axis("off")
    _title(path, title)
    return save(fig, path)


# The legend names of the lines of an interrupted-series chart, unless the caller names them.
INTERVENTION_NAMES = {
    "observed": "Observed",
    "fitted": "Fitted",
    "counterfactual": "Counterfactual (no change)",
}


def intervention(
    frame: pd.DataFrame,
    x: str,
    observed: str,
    fitted: str,
    counterfactual: str,
    path: Path,
    title: str,
    break_date: pd.Timestamp,
    break_label: str,
    facet: str | None = None,
    facet_order: list[str] | None = None,
    shaded: list[tuple[pd.Timestamp, pd.Timestamp, str]] | None = None,
    ylabel: str = "",
    height: float | None = None,
    alternative: tuple[str, str] | None = None,
    names: dict[str, str] | None = None,
    zero_based: bool = True,
    zoom_from: pd.Timestamp | None = None,
) -> Path:
    """Observed monthly counts, the fitted line and the dashed counterfactual around a break.

    One panel, or one panel per ``facet`` value stacked with shared x and y axes, so that the
    groups a difference-in-differences design compares sit on one vertical scale. ``shaded``
    marks periods (for example a confounding change or the pandemic) with a labelled grey band.
    ``alternative`` is ``(column, label)`` for a second counterfactual drawn dotted beside the
    first, which is how two trend specifications are compared on one picture. ``names`` gives
    the legend names of the observed, fitted and counterfactual lines (``INTERVENTION_NAMES``).

    ``zero_based`` False starts the value axis near the lowest value, so the lines fill the
    panel. ``zoom_from`` (one panel only) adds a second panel under the first that enlarges the
    months from that date to the end, where the observed counts are read against the
    counterfactuals; the first panel shades those months.
    """
    apply_style()
    if zoom_from is not None and facet is not None:
        raise ValueError("intervention: a zoom panel goes with one panel only")
    names = {**INTERVENTION_NAMES, **(names or {})}
    facets = [None] if facet is None else (facet_order or list(dict.fromkeys(frame[facet])))
    frame = frame.sort_values(x)
    if zoom_from is not None:
        height = height or (5.6 if NARROW else 6.2)
        fig, axes = _subplots(
            2, 1, figsize=(FIGURE_WIDTH, height), gridspec_kw={"height_ratios": (1, 1.45)}
        )
        panels = [frame, frame[frame[x] >= zoom_from]]
    else:
        height = height or (3.8 if facet is None else 2.6 * len(facets) + 0.8)
        fig, axes = _subplots(
            len(facets), 1, figsize=(FIGURE_WIDTH, height), sharex=True, sharey=facet is not None
        )
        panels = [frame if name is None else frame[frame[facet] == name] for name in facets]
    axes = np.atleast_1d(axes)
    for index, (axis, panel) in enumerate(zip(axes, panels)):
        enlarged = zoom_from is not None and index == 1
        post = panel[panel[x] >= break_date]
        # Observed counts are drawn on top; with a zoom panel the fitted line is thinner than
        # the counterfactuals, so the comparison the chart is for is not hidden under it.
        axis.plot(
            panel[x],
            panel[observed],
            color=NEUTRAL,
            linewidth=0.9,
            marker="o",
            markersize=3.6 if enlarged else 2.6,
            label=_axis_text(names["observed"]),
            zorder=4,
        )
        axis.plot(
            panel[x],
            panel[fitted],
            color=ACCENT,
            linewidth=1.4 if zoom_from is not None else 2,
            label=_axis_text(names["fitted"]),
            zorder=2,
        )
        axis.plot(
            post[x],
            post[counterfactual],
            color=TEXT_PRIMARY,
            linewidth=1.7,
            linestyle=(0, (5, 2)),
            label=_axis_text(names["counterfactual"]),
            zorder=3,
        )
        if alternative is not None:
            column, alt_label = alternative
            axis.plot(
                post[x],
                post[column],
                color=NEUTRAL,
                linewidth=1.7,
                linestyle=(0, (1, 1.4)),
                label=_axis_text(alt_label),
                zorder=3,
            )
        axis.axvline(break_date, color=TEXT_PRIMARY, linewidth=0.9)
        for start, end, _ in shaded or []:
            axis.axvspan(start, end, color=GRID, alpha=0.8, linewidth=0)
        if zero_based:
            axis.set_ylim(bottom=0)
        _thousands(axis)
        axis.set_ylabel(_axis_text(ylabel))
        if facets[0] is not None:
            _panel_title(axis, str(facets[index]), 1)
    if zoom_from is not None:
        first, last = frame[x].min(), frame[x].max()
        overview, zoom = axes
        _panel_title(overview, f"{first:%B %Y} to {last:%B %Y}", 1)
        _panel_title(zoom, f"{zoom_from:%B %Y} to {last:%B %Y}, enlarged", 1)
        # The enlarged months are shaded in the first panel; the second panel's title names them.
        overview.axvspan(zoom_from, last, color=GRID, alpha=0.8, linewidth=0, zorder=0)
        pad = pd.Timedelta(days=12)
        zoom.set_xlim(zoom_from - pad, last + pad)
        for axis in axes:
            axis.xaxis.set_major_locator(matplotlib.dates.YearLocator())
            axis.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
        zoom.xaxis.set_minor_locator(matplotlib.dates.MonthLocator())
        zoom.tick_params(axis="x", which="minor", length=2, color=AXIS)
    # Period labels go in once every panel is drawn, one step below the break label so the two
    # never run into each other; both hang from the top of their panel.
    for axis in axes:
        for index, (start, _, label) in enumerate(shaded or []):
            axis.text(
                start,
                0.86 - 0.12 * index,  # stagger neighbouring labels
                f" {label}",
                transform=axis.get_xaxis_transform(),
                fontsize=NOTE_SIZE,
                color=TEXT_SECONDARY,
                va="top",
            )
    for axis in axes if zoom_from is not None else axes[:1]:
        axis.annotate(
            break_label,
            (break_date, 0.98),
            xycoords=("data", "axes fraction"),
            xytext=(4, 0),
            textcoords="offset points",
            fontsize=NOTE_SIZE,
            color=TEXT_PRIMARY,
            va="top",
        )
    _legend_below(axes[-1], -0.12, 3 if alternative is None else 2)
    _title(path, title)
    _tight(fig)
    return save(fig, path)


def _facet_row(n: int, height: float, narrow_height: float) -> tuple[plt.Figure, np.ndarray]:
    """``n`` panels sharing both scales: side by side, ``height`` inches tall, or in a narrow
    chart stacked, each ``narrow_height`` inches tall with the numbers of its own axes."""
    if NARROW:
        shape, size = (n, 1), (FIGURE_WIDTH, narrow_height * n + 0.3)
    else:
        shape, size = (1, n), (FIGURE_WIDTH, height)
    fig, axes = plt.subplots(
        *shape, figsize=size, sharey=True, sharex=True, constrained_layout=True
    )
    axes = np.atleast_1d(axes)
    for axis in axes:
        axis.tick_params(axis="x", labelbottom=True)
    return fig, axes


def _facet_ylabel(axes: np.ndarray, ylabel: str) -> None:
    """The value axis label: once, on the first of panels side by side, or on each stacked one."""
    for axis in axes if NARROW else axes[:1]:
        axis.set_ylabel(_axis_text(ylabel))


def trend_projection(
    frame: pd.DataFrame,
    facet: str,
    x: str,
    observed: str,
    expected: str,
    low: str,
    high: str,
    path: Path,
    title: str,
    last_fitted: int,
    order: list[str] | None = None,
    ylabel: str = "",
) -> Path:
    """Observed counts against a fitted trend and its projection, one panel per facet.

    The trend is solid up to ``last_fitted`` and dashed after it, with the prediction interval
    shaded only over the projected years; a thin vertical rule marks where fitting stopped. All
    panels share one y scale, because every facet is expressed in the same unit.
    """
    apply_style()
    facets = order or list(dict.fromkeys(frame[facet]))
    fig, axes = _facet_row(len(facets), 3.6, 2.3)
    for axis, name in zip(axes, facets):
        panel = frame[frame[facet] == name].sort_values(x)
        fitted = panel[panel[x] <= last_fitted]
        projected = panel[panel[x] >= last_fitted]
        after = panel[panel[x] > last_fitted]
        axis.fill_between(after[x], after[low], after[high], color=ACCENT, alpha=0.13, linewidth=0)
        axis.plot(fitted[x], fitted[expected], color=ACCENT, linewidth=2, label="Trend")
        axis.plot(
            projected[x],
            projected[expected],
            color=ACCENT,
            linewidth=1.8,
            linestyle=(0, (4, 2)),
            label="Trend projected",
        )
        axis.plot(
            panel[x],
            panel[observed],
            color=TEXT_PRIMARY,
            linewidth=0,
            marker="o",
            markersize=3.2,
            label="Observed",
        )
        axis.axvline(last_fitted + 0.5, color=AXIS, linewidth=0.9, linestyle=":")
        _panel_title(axis, str(name), 1 if NARROW else len(facets))
        axis.set_ylim(bottom=0)
        _thousands(axis)
        _integer_x(axis, nbins=4)
        axis.tick_params(labelsize=NOTE_SIZE)
    _facet_ylabel(axes, ylabel)
    axes[0].legend(loc="lower left", fontsize=NOTE_SIZE)
    _title(path, title)
    return save(fig, path)


def ratio_panels(
    frame: pd.DataFrame,
    facet: str,
    x: str,
    ratio: str,
    range_low: str,
    range_high: str,
    path: Path,
    title: str,
    last_fitted: int,
    order: list[str] | None = None,
    ylabel: str = "",
) -> Path:
    """Observed over trend, one panel per facet, with the trend's range shaded around 1.

    ``range_low`` and ``range_high`` are the trend's prediction interval divided by the expected
    value, so the shading is the same for every reading of the line: a year whose ratio lies
    outside the shaded band lies outside the trend's range. The band is shaded over the years
    after ``last_fitted`` only, where it is a prediction for years the trend was not fitted to; a
    thin vertical rule marks where fitting stopped, and a dotted line marks 1 (on trend). All
    panels share one scale.
    """
    apply_style()
    facets = order or list(dict.fromkeys(frame[facet]))
    fig, axes = _facet_row(len(facets), 3.4, 2.1)
    for axis, name in zip(axes, facets):
        panel = frame[frame[facet] == name].sort_values(x)
        after = panel[panel[x] > last_fitted]
        axis.fill_between(
            after[x],
            after[range_low],
            after[range_high],
            color=ACCENT,
            alpha=0.15,
            linewidth=0,
            label="Trend's 95% range",
        )
        axis.plot(
            panel[x],
            panel[ratio],
            color=TEXT_PRIMARY,
            linewidth=1.4,
            marker="o",
            markersize=3.2,
            label="Observed ÷ trend",
        )
        _reference_line(axis, 1.0)
        axis.axvline(last_fitted + 0.5, color=AXIS, linewidth=0.9, linestyle=":")
        _panel_title(axis, str(name), 1 if NARROW else len(facets))
        _integer_x(axis, nbins=4)
        axis.tick_params(labelsize=NOTE_SIZE)
    _facet_ylabel(axes, ylabel)
    axes[0].legend(loc="lower left", fontsize=NOTE_SIZE)
    _title(path, title)
    return save(fig, path)


def line_panels(
    frame: pd.DataFrame,
    facet: str,
    x: str,
    y: str,
    series: str,
    path: Path,
    title: str,
    order: list[str] | None = None,
    focal: str | None = None,
    reference: float | None = None,
    ylabel: str = "",
) -> Path:
    """Panels stacked one above the other, each with a few lines labelled at their ends.

    The panels share the x and y scales, so a series that appears in more than one panel (the
    ``focal`` one, drawn in the accent) is drawn identically in each; the others are greys. Used
    where two decompositions of the same quantity are read side by side.
    """
    apply_style()
    facets = order or list(dict.fromkeys(frame[facet]))
    fig, axes = _subplots(
        len(facets), 1, figsize=(FIGURE_WIDTH, 2.9 * len(facets) + 0.3), sharex=True, sharey=True
    )
    axes = np.atleast_1d(axes)
    # One scale for every panel, set before the lines so the end labels are placed on it.
    top = max(float(frame[y].max()), reference or 0.0) * 1.05
    axes[0].set_ylim(0, top)
    for axis, name in zip(axes, facets):
        panel = frame[frame[facet] == name]
        names = list(dict.fromkeys(panel[series]))
        if len(names) > len(CONTEXT_STYLES) + 1:
            raise ValueError("too many lines for one panel")
        looks = _line_look(names, focal, None)
        entries = []
        for line_name in names:
            group = panel[panel[series] == line_name].sort_values(x)
            look = looks[line_name]
            axis.plot(group[x], group[y], **look)
            last = group.iloc[-1]
            axis.plot(
                [last[x]],
                [last[y]],
                marker="o",
                markersize=5,
                color=look["color"],
                markeredgecolor=SURFACE,
                markeredgewidth=1.2,
                linestyle="none",
            )
            entries.append((last[x], last[y], str(line_name), look["color"]))
        if reference is not None:
            _reference_line(axis, reference)
        axis.set_ylim(0, top)
        _thousands(axis)
        _integer_x(axis)
        axis.set_title(str(name), fontsize=FONT_SIZE, loc="left")
        axis.set_ylabel(_axis_text(ylabel))
        _end_labels(axis, entries)
    _title(path, title)
    _tight(fig)
    return save(fig, path)


MONTH_TICKS = ("J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D")
MONTH_SHORT_NAMES = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)


def month_lines(
    frame: pd.DataFrame,
    series: str,
    value: str,
    path: Path,
    title: str,
    order: list[str] | None = None,
    reference: float | None = None,
    percent: bool = False,
    ylabel: str = "",
    zero_based: bool = False,
    focal: str | None = None,
    styles: dict[str, dict[str, object]] | None = None,
) -> Path:
    """One line per series across the twelve months (``month`` column, 1–12), on one axis.

    Used for seasonal indices, where ``reference`` (100 for an index, 0 for a change) is the
    average month, and for month-by-month changes. With ``focal`` that series is drawn in the
    accent and the others in greys, and a wide chart labels each at its December end; a narrow
    one, where the wrapped labels would be pushed beside the ends of other lines, and a chart
    without ``focal``, whose series take the categorical colours, have a legend. ``styles`` fixes
    a series' colour, dash, marker and marker size by name, for context series that must be told
    apart from each other.
    """
    apply_style()
    names = order or list(dict.fromkeys(frame[series]))
    if len(names) > len(CATEGORICAL):
        raise ValueError("more series than fixed colours; fold to 'Other' or facet")
    looks = _line_look(names, focal, None)
    fig, axis = _subplots(figsize=(FIGURE_WIDTH, 3.9))
    entries = []
    for name in names:
        group = frame[frame[series] == name].sort_values("month")
        look = dict(looks[name])
        look.pop("marker", None)
        look.pop("markersize", None)
        look = {
            "marker": "o",
            "markersize": 3.5 if name == focal or focal is None else 2.8,
            **look,
            **(styles or {}).get(str(name), {}),
        }
        # The series the chart is about lies over the others, so that none covers its markers.
        axis.plot(
            group["month"],
            group[value],
            label=str(name),
            zorder=2.1 if name == focal else 2,
            **look,
        )
        last = group.iloc[-1]
        entries.append((last["month"], last[value], str(name), look["color"]))
    if reference is not None:
        _reference_line(axis, reference)
    if zero_based:
        axis.set_ylim(bottom=0)
    if percent:
        signed = float(frame[value].min()) < 0
        axis.yaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda v, _: _percent_text(v, signed=signed))
        )
    axis.set_xticks(range(1, 13), MONTH_TICKS)
    axis.set_xlim(0.6, 12.4)
    _title(path, title)
    axis.set_ylabel(_axis_text(ylabel))
    if focal is not None and not NARROW:
        _end_labels(axis, entries, width=20)
    else:
        _legend_below(axis, -0.1, min(len(names), 2))
    return save(fig, path)


def segmented_small_multiples(
    frame: pd.DataFrame,
    facet: str,
    x: str,
    y: str,
    series: str,
    segment: str,
    path: Path,
    title: str,
    order: list[str] | None = None,
    series_order: list[str] | None = None,
    ncols: int = 3,
) -> Path:
    """Small multiples of shares whose lines break wherever ``segment`` changes.

    Each (series, segment) run is drawn as its own line in the series colour, so a recording
    break shows as a gap: the eye is not invited to read a trend across it. A short vertical
    mark in the series colour stands in each gap, so that a break does not read as a missing
    year; a series that breaks at every year is drawn as unjoined points with no marks. Each
    panel has its own percentage scale from zero.
    """
    apply_style()
    facets = order or list(dict.fromkeys(frame[facet]))
    names = series_order or list(dict.fromkeys(frame[series]))
    if NARROW:
        ncols = min(ncols, 2)
    nrows = int(np.ceil(len(facets) / ncols))
    fig, axes = _subplots(nrows, ncols, figsize=(FIGURE_WIDTH, 2.4 * nrows + 0.7), sharex=True)
    axes = np.atleast_1d(axes).ravel()
    for index, facet_name in enumerate(facets):
        axis = axes[index]
        panel = frame[frame[facet] == facet_name]
        for colour_index, name in enumerate(names):
            group = panel[panel[series] == name]
            runs = [run.sort_values(x) for _, run in group.groupby(segment, sort=True)]
            for run_index, run in enumerate(runs):
                axis.plot(
                    run[x],
                    run[y],
                    color=CATEGORICAL[colour_index],
                    marker="o",
                    markersize=3,
                    linewidth=1.6,
                    label=str(name) if run_index == 0 else None,
                    **{k: v for k, v in _series_style(colour_index).items() if k == "linestyle"},
                )
            if len(runs) == len(group):
                continue
            # A mark halfway between the two sides of each break, at their mean height.
            for before, after in zip(runs, runs[1:]):
                left, right = before.iloc[-1], after.iloc[0]
                axis.plot(
                    [(float(left[x]) + float(right[x])) / 2],
                    [(float(left[y]) + float(right[y])) / 2],
                    marker="|",
                    markersize=9,
                    markeredgewidth=1.4,
                    color=CATEGORICAL[colour_index],
                    linestyle="none",
                )
        _panel_title(axis, str(facet_name), ncols)
        axis.set_ylim(bottom=0)
        _percent(axis)
        _integer_x(axis, nbins=4)
        axis.tick_params(labelsize=NOTE_SIZE)
    for axis in axes[len(facets) :]:
        axis.set_visible(False)
    for index in range(len(facets)):
        if index + ncols >= len(facets):
            axes[index].tick_params(labelbottom=True)
    _title(path, title)
    handles, labels = axes[0].get_legend_handles_labels()
    if NARROW:
        fig.legend(handles, labels, loc="outside lower left", ncol=len(names))
    else:
        fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.01, 0.0), ncol=len(names))
    _tight(fig, rect=(0, 0.07, 1, 1))
    return save(fig, path)
