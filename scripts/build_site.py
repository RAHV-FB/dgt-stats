"""Render the static site into site/ and the findings document docs/FINDINGS.md from
reports/tables and reports/figures.

Usage:
    python scripts/build_site.py
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dgt_stats import findings, site  # noqa: E402

log = logging.getLogger("build_site")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"
    )
    written = site.build()
    pages = [path.name for path in written if path.suffix == ".html"]
    log.info("wrote %d files to %s (pages: %s)", len(written), site.SITE_DIR, ", ".join(pages))
    log.info("wrote %s", findings.write())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
