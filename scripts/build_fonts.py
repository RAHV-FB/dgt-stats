"""Subset the site's two open fonts: a web font for the pages and static fonts for the charts.

The web fonts, the sans in two styles, go to ``src/dgt_stats/site/fonts`` and the site build copies
them. The charts' fonts, two static weights of the serif, go to ``src/dgt_stats/fonts``: matplotlib
lays chart text out with them, and each chart embeds the glyphs it uses, so it reads the same on
every system. Every subset holds the characters of ``dgt_stats.site.style.UNICODE_RANGE``, the range
the stylesheet declares for the web font, so a character added there is added here too
(``tests/test_plots.py`` checks the committed chart fonts against it).

Not part of the pipeline: the subsets are committed. Run it again only to change the character set
or update a font. It needs ``fonttools`` with Brotli for WOFF2 output, and the source fonts from the
google/fonts repository (SIL Open Font License):

- ``ofl/nunitosans/NunitoSans[YTLC,opsz,wdth,wght].ttf`` and its italic: the stand-in for Avenir
  Next on systems that do not have it (Avenir Next ships with macOS and iOS only);
- ``ofl/stixtwotext/STIXTwoText[wght].ttf``: the serif of the charts.

Usage:
    python scripts/build_fonts.py <directory holding the source fonts>
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dgt_stats.site.style import UNICODE_RANGE  # noqa: E402

TARGET = ROOT / "src" / "dgt_stats" / "site" / "fonts"
CHART_TARGET = ROOT / "src" / "dgt_stats" / "fonts"

FEATURES = [
    "kern",
    "liga",
    "calt",
    "lnum",
    "onum",
    "tnum",
    "pnum",
    "frac",
    "sups",
    "subs",
    "case",
    "smcp",
    "c2sc",
    "ccmp",
    "locl",
    "mark",
    "mkmk",
]

# Source file, output file, and the axis limits kept in the subset.
FONTS = (
    (
        "NunitoSans[YTLC,opsz,wdth,wght].ttf",
        "NunitoSans.woff2",
        {"wght": (300, 800), "wdth": 100, "opsz": 12, "YTLC": 500},
    ),
    (
        "NunitoSans-Italic[YTLC,opsz,wdth,wght].ttf",
        "NunitoSans-Italic.woff2",
        {"wght": (300, 800), "wdth": 100, "opsz": 12, "YTLC": 500},
    ),
)

# The charts' serif: the text weight and the weight of their few headings.
CHART_FONTS = (
    ("STIXTwoText[wght].ttf", "STIXTwoText-Regular.ttf", 400),
    ("STIXTwoText[wght].ttf", "STIXTwoText-SemiBold.ttf", 600),
)


def _limited(path: Path, limits: dict) -> TTFont:
    """The font with its axes limited (or pinned), reloaded so the subsetter sees plain tables."""
    buffer = io.BytesIO()
    instancer.instantiateVariableFont(TTFont(path), limits, updateFontNames=True).save(buffer)
    buffer.seek(0)
    return TTFont(buffer)


def build(source: Path) -> list[Path]:
    unicodes = subset.parse_unicodes(UNICODE_RANGE)
    TARGET.mkdir(parents=True, exist_ok=True)
    written = []
    for name, output, limits in FONTS:
        font = _limited(source / name, limits)
        options = subset.Options()
        options.flavor = "woff2"
        options.layout_features = FEATURES
        options.name_IDs = ["*"]
        options.notdef_outline = True
        subsetter = subset.Subsetter(options)
        subsetter.populate(unicodes=unicodes)
        subsetter.subset(font)
        path = TARGET / output
        subset.save_font(font, str(path), options)
        written.append(path)
    CHART_TARGET.mkdir(parents=True, exist_ok=True)
    for name, output, weight in CHART_FONTS:
        font = _limited(source / name, {"wght": weight})
        options = subset.Options()
        options.layout_features = ["kern", "liga", "lnum", "tnum"]
        options.name_IDs = ["*"]
        options.notdef_outline = True
        subsetter = subset.Subsetter(options)
        subsetter.populate(unicodes=unicodes)
        subsetter.subset(font)
        path = CHART_TARGET / output
        subset.save_font(font, str(path), options)
        written.append(path)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("source", type=Path, help="directory holding the source fonts")
    args = parser.parse_args(argv)
    needed = dict.fromkeys(name for name, *_ in (*FONTS, *CHART_FONTS))
    missing = [name for name in needed if not (args.source / name).is_file()]
    if missing:
        parser.error(f"{args.source} does not hold {', '.join(missing)}")
    for path in build(args.source):
        print(path.relative_to(ROOT), path.stat().st_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
