"""Is a field's "not specified" level a circumstance, or a trace of how fully a crash was recorded?

Where a field's placeholder ("Sense especificar", or an unexplained "NA") is much rarer among fatal
crashes, the placeholder carries the outcome back into the features: a model can learn "this
record is incomplete, so the crash was not fatal". This module measures that for every categorical
field of the Catalonia file, three ways:

* by **outcome**: the placeholder rate among fatal crashes against serious ones;
* by **year**: whether the rate drifts (a change in recording practice);
* by **geography**: Barcelona municipality against the rest of Catalonia, and by demarcation.

A placeholder that a structural condition explains ("NA" for the road owner on urban streets, "NA"
for the junction type away from junctions) is not a recording artefact. A field is classed as
*outcome-dependent* when its placeholder covers at least :data:`MIN_RATE` of crashes, is not
structurally explained, and its rate among fatal crashes differs from the rate among serious
crashes by a factor of :data:`RATIO_LIMIT` or more. Those fields are left out of the severity
model; ``tests/test_microdata_tables.py`` checks that the catalogue agrees with this verdict.

An ordinary level can carry the outcome too, as "Encalç", the Catalan term for a rear-end
collision, does in Barcelona's records, where the city police used it mostly for serious crashes.
:func:`level_scan` therefore compares every recorded level of the fields the severity model reads
with the other crashes of the same zone, and flags a level whose fatal crashes are
:data:`LEVEL_RATIO_LIMIT` times the expected number or more, or that fraction of it or less.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from dgt_stats.microdata import catalonia
from dgt_stats.microdata.ml import features
from dgt_stats.paths import TABLES_DIR

PLACEHOLDERS = ("NA", "Sense especificar", "Sense Especificar")
MIN_RATE = 0.01
RATIO_LIMIT = 1.5
STRUCTURAL_COVERAGE = 0.9

# Placeholder levels with a structural meaning, and the condition that explains them.
STRUCTURAL: dict[tuple[str, str], tuple[str, str, str]] = {
    ("D_TITULARITAT_VIA", "NA"): ("zona", "Zona urbana", "urban street (no road owner recorded)"),
    ("D_TRACAT_ALTIMETRIC", "NA"): ("zona", "Zona urbana", "urban street"),
    ("D_SUBTIPUS_TRAM", "NA"): ("D_INTER_SECCIO", "En secció", "not at a junction"),
    ("D_REGULACIO_PRIORITAT", "NA"): ("D_INTER_SECCIO", "En secció", "not at a junction"),
}


def categorical_fields() -> list[str]:
    return [
        f.column
        for f in features.CATALONIA_TABLE.catalogue
        if f.kind == "categorical"
        and f.status in ("safe", "questionable")
        and f.sets
        and f.column.startswith("D_")
    ]


def audit(frame: pd.DataFrame | None = None, rows: np.ndarray | None = None) -> pd.DataFrame:
    """One row per field and placeholder level with its rates by outcome, year and place."""
    frame = catalonia.read() if frame is None else frame
    if rows is not None:
        frame = frame.iloc[rows]
    fatal = frame["fatal"].eq(1)
    bcn = frame["municipality"].eq("Barcelona")
    out = []
    for column in categorical_fields():
        values = frame[column].astype(str).str.strip()
        for level in PLACEHOLDERS:
            mask = values.eq(level)
            if mask.sum() == 0:
                continue
            by_year = mask.groupby(frame["year"]).mean()
            by_demarcation = mask.groupby(frame["demarcation"]).mean()
            structural = STRUCTURAL.get((column, level))
            coverage = (
                float(frame.loc[mask, structural[0]].eq(structural[1]).mean())
                if structural
                else float("nan")
            )
            rate_fatal = float(mask[fatal].mean())
            rate_serious = float(mask[~fatal].mean())
            ratio = rate_fatal / rate_serious if rate_serious > 0 else float("nan")
            out.append(
                {
                    "column": column,
                    "level": level,
                    "rows": int(mask.sum()),
                    "rate": float(mask.mean()),
                    "rate_fatal": rate_fatal,
                    "rate_serious": rate_serious,
                    "ratio_fatal_to_serious": ratio,
                    "rate_first_year": float(by_year.iloc[0]),
                    "rate_last_year": float(by_year.iloc[-1]),
                    "rate_min_year": float(by_year.min()),
                    "rate_max_year": float(by_year.max()),
                    "rate_barcelona_municipality": float(mask[bcn].mean()),
                    "rate_rest_of_catalonia": float(mask[~bcn].mean()),
                    "rate_min_demarcation": float(by_demarcation.min()),
                    "rate_max_demarcation": float(by_demarcation.max()),
                    "structural_explanation": structural[2] if structural else "",
                    "structural_coverage": coverage,
                }
            )
    result = pd.DataFrame(out)
    result["verdict"] = [verdict(row) for row in result.itertuples()]
    return result


def verdict(row) -> str:
    if row.structural_explanation and row.structural_coverage >= STRUCTURAL_COVERAGE:
        return "structural"
    if row.rate < MIN_RATE:
        return "too rare to matter"
    ratio = row.ratio_fatal_to_serious
    if ratio <= 1 / RATIO_LIMIT or ratio >= RATIO_LIMIT:
        return "outcome-dependent recording"
    return "no strong outcome dependence"


def outcome_dependent_fields(result: pd.DataFrame) -> set[str]:
    return set(result.loc[result.verdict.eq("outcome-dependent recording"), "column"])


# ----------------------------------------------------------------------------- every level
# The fields the severity model reads, as recorded, and the zone each level is compared within;
# the unit-type flags are scanned where the unit was involved. A test checks that the model reads
# no field outside these.
MODEL_FIELDS = (
    "D_TIPUS_VIA",
    "D_TITULARITAT_VIA",
    "D_SUBTIPUS_ACCIDENT",
    "D_LLUMINOSITAT",
    "D_CLIMATOLOGIA",
    "D_SUPERFICIE",
    "D_INTER_SECCIO",
    "speed_limit_category",
    "hour_band",
    "n_units",
    "demarcation",
)
MODEL_FLAGS = tuple(catalonia.UNIT_FLAGS.values())
ZONE_FIELD = "D_SUBZONA"
LEVEL_MIN_ROWS = 30
LEVEL_RATIO_LIMIT = 3.0
LEVEL_ALPHA = 0.05


def level_scan(
    frame: pd.DataFrame | None = None,
    rows: np.ndarray | None = None,
    fields: tuple[str, ...] = MODEL_FIELDS,
    flags: tuple[str, ...] = MODEL_FLAGS,
) -> pd.DataFrame:
    """One row per recorded level (of at least :data:`LEVEL_MIN_ROWS` crashes) of each field the
    model reads: its fatal crashes against the number expected from the fatal share of the other
    crashes in the same zone, with an exact Poisson test of the difference. A level is flagged when
    the ratio is :data:`LEVEL_RATIO_LIMIT` or more, or its inverse or less, and the test passes at
    :data:`LEVEL_ALPHA` divided by the number of levels scanned."""
    frame = catalonia.read() if frame is None else frame
    if rows is not None:
        frame = frame.iloc[rows]
    fatal = frame["fatal"].eq(1).to_numpy()
    zone = frame[ZONE_FIELD].astype(str).str.strip().to_numpy()
    recorded = {column: frame[column].astype(str).str.strip() for column in fields}
    recorded |= {flag: frame[flag].astype(bool).map({True: "involved"}) for flag in flags}
    out = []
    for column, values in recorded.items():
        for level, n in values.value_counts().items():
            if n < LEVEL_MIN_ROWS:
                continue
            mask = values.eq(level).to_numpy()
            rest = pd.Series(fatal[~mask]).groupby(zone[~mask]).mean()
            expected = float(pd.Series(zone[mask]).map(rest).fillna(fatal[~mask].mean()).sum())
            observed = int(fatal[mask].sum())
            tail = (
                stats.poisson.cdf(observed, expected)
                if observed < expected
                else stats.poisson.sf(observed - 1, expected)
            )
            out.append(
                {
                    "column": column,
                    "level": level,
                    "rows": int(n),
                    "fatal": observed,
                    "expected_fatal": expected,
                    "ratio_to_expected": observed / expected,
                    "p_value": min(1.0, 2 * float(tail)),
                }
            )
    result = pd.DataFrame(out)
    far = (result.ratio_to_expected >= LEVEL_RATIO_LIMIT) | (
        result.ratio_to_expected <= 1 / LEVEL_RATIO_LIMIT
    )
    flagged = far & (result.p_value < LEVEL_ALPHA / len(result))
    result["verdict"] = np.where(flagged, "outcome-dependent recording", "not flagged")
    return result


def write() -> pd.DataFrame:
    """Write ``ml_recording_artefacts`` (the placeholder audit) and ``ml_recording_levels`` (the
    scan of every level the model reads), both on every year but the last, so that the checks
    never read the most recent year."""
    frame = catalonia.read()
    training = np.flatnonzero(frame["year"] < frame["year"].max())
    result = audit(frame, training)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(TABLES_DIR / "ml_recording_artefacts.csv", index=False, float_format="%.6g")
    level_scan(frame, training).to_csv(
        TABLES_DIR / "ml_recording_levels.csv", index=False, float_format="%.6g"
    )
    return result
