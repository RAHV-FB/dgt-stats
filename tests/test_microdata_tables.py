"""The canonical Barcelona and Catalonia tables: keys, cardinality, semantics and cleaning rules."""

import numpy as np
import pandas as pd
import pytest

from dgt_stats.microdata import barcelona, catalonia
from dgt_stats.microdata.ml import recording

needs_barcelona = pytest.mark.skipif(
    not barcelona.PROCESSED_ACCIDENTS.exists(),
    reason="run `python scripts/microdata.py build` first",
)
needs_catalonia = pytest.mark.skipif(
    not catalonia.PROCESSED.exists(), reason="run `python scripts/microdata.py build` first"
)
KEY = barcelona.KEY


# ----------------------------------------------------------------------------- synthetic rules
def test_catalan_hours_are_hours_and_minutes() -> None:
    parsed = catalonia.parse_hour(pd.Series(["18,3", "9,05", "17", "0,45", "23,59", "25"]))
    assert parsed.hour.tolist()[:5] == [18, 9, 17, 0, 23]
    assert parsed.minute.tolist()[:5] == [30, 5, 0, 45, 59]
    assert pd.isna(parsed.hour.iloc[5])


def test_a_generic_limit_is_never_read_as_a_speed() -> None:
    raw = pd.Series(["100", "100", "50", "999", "NA", "99"])
    kind = pd.Series(
        [
            "Genérica via",
            "Senyal velocitat",
            "Senyal velocitat",
            "Genérica via",
            "Genérica via",
            "Senyal velocitat",
        ]
    )
    out = catalonia.speed_limit(raw, kind)
    assert out.speed_limit_kmh.isna().tolist() == [True, False, False, True, True, True]
    assert out.speed_limit_category.iloc[0].startswith("generic limit")
    assert out.speed_limit_category.iloc[5] == "posted, implausible value"


def test_cause_aggregation_keeps_one_row_per_crash_and_reads_blank_as_not_recorded() -> None:
    mediate = pd.DataFrame(
        {
            KEY: ["A", "B", "B", "C"],
            "Descripcio_causa_mediata": [
                "",
                "Alcoholèmia",
                "Excés de velocitat o inadequada",
                "Drogues o medicaments",
            ],
        }
    )
    out = barcelona.aggregate_mediate(mediate).set_index(KEY)
    assert len(out) == 3
    assert out.loc["A", "mediate_cause_status"] == "none_recorded"
    assert not out.loc["A", "mediate_alcohol_recorded"]
    assert out.loc["B", "n_mediate_causes"] == 2
    assert out.loc["B", "mediate_speed_recorded"] and out.loc["B", "mediate_alcohol_recorded"]
    driver = pd.DataFrame(
        {
            KEY: ["A", "B", "B", "C"],
            "Causa_conductor": ["No determinada", "Desobeir semàfor", "No determinada", ""],
        }
    )
    status = barcelona.aggregate_driver_causes(driver).set_index(KEY).driver_cause_status
    assert status.to_dict() == {"A": "not_determined", "B": "recorded", "C": "blank"}


def test_an_unlisted_victimisation_category_stops_the_build() -> None:
    people = pd.DataFrame({KEY: ["A"], "Descripcio_victimitzacio": ["Ferit molt greu"]})
    with pytest.raises(ValueError, match="unlisted victimisation"):
        barcelona.build_people(people)


def test_same_minute_records_are_counted_beside_the_matches_a_minute_apart() -> None:
    from dgt_stats.microdata import quality

    frame = pd.DataFrame(
        {
            "date": [pd.Timestamp("2020-05-01")] * 6,
            "hour": [10, 10, 10, 10, 12, 12],
            "minute": [5, 5, 5, 6, 0, 30],
            "municipality": ["A", "A", "A", "A", "B", "B"],
            "n_deaths": [1, 1, 1, 1, 0, 0],
            "n_serious_injuries": [0, 0, 0, 0, 1, 1],
            "n_units": [2, 2, 2, 2, 1, 1],
            "fatal": [1, 1, 1, 1, 0, 0],
        }
    )
    out = quality.same_minute_records(frame)
    # The three rows at 10:05 make one group, two rows beyond its first and three pairs; each
    # of them also matches the row at 10:06, one minute later.
    assert out["groups of rows sharing them"] == 1
    assert out["rows in those groups beyond the first of each"] == 2
    assert out["fatal rows in those groups beyond the first of each"] == 2
    assert out["pairs of rows sharing them at the same minute"] == 3
    assert out["pairs of rows sharing them one minute apart"] == 3
    assert list(out.values())[0] == 3


def test_rows_that_differ_only_in_the_time_may_differ_in_its_band_too() -> None:
    from dgt_stats.microdata import quality

    frame = pd.DataFrame(
        {
            "dat": ["01/06/2013"] * 4 + ["02/06/2013"],
            "hor": ["10,4", "21", "10,4", "9", "8"],
            "grupHor": ["Matí", "Tarda", "Matí", "Matí", "Matí"],
            "nomMun": ["Reus"] * 5,
            "F_MORTS": ["0", "0", "1", "0", "0"],
        }
    )
    out = quality.differ_only_in_time(frame, list(frame.columns))
    # 10:40 and 21:00 fall in different bands of the day and still differ only in the time; a
    # row with another death count, or on another day, is another crash.
    assert out.tolist() == [True, True, False, True, False]


def test_the_level_scan_flags_an_ordinary_level_used_mostly_for_one_outcome() -> None:
    # Barcelona's police used the Catalan term for a rear-end collision mostly for serious
    # crashes; the scan must find such a level, and pass the levels that only describe a crash.
    rng = np.random.default_rng(20251)
    n = 4000
    zone = np.where(np.arange(n) < n // 2, "Zona urbana", "Carretera")
    fatal = (rng.random(n) < np.where(zone == "Carretera", 0.2, 0.07)).astype(int)
    kind = rng.choice(np.array(["side", "head-on"], dtype=object), size=n)
    kind[np.flatnonzero(fatal)[:60]] = "term used when fatal"
    frame = pd.DataFrame(
        {"D_SUBZONA": zone, "fatal": fatal, "crash_type": kind, "involves_x": rng.random(n) < 0.3}
    )
    scan = recording.level_scan(frame, fields=("crash_type",), flags=("involves_x",))
    flagged = scan[scan.verdict == "outcome-dependent recording"]
    assert flagged.level.tolist() == ["term used when fatal"]
    assert set(scan.level) == {"side", "head-on", "term used when fatal", "involved"}


# ----------------------------------------------------------------------------- Barcelona
@needs_barcelona
def test_canonical_crash_ids_are_unique_and_cover_every_table() -> None:
    crashes = barcelona.read_crashes()
    assert crashes[KEY].is_unique
    ids = set(crashes[KEY])
    for role in barcelona.ROLES:
        assert set(barcelona.load(role)[KEY]) == ids, role


@needs_barcelona
def test_accident_type_is_one_to_one() -> None:
    crashes = barcelona.load("bcn_accidents")
    types = barcelona.load("bcn_accident_types")
    merged = crashes[[KEY]].merge(
        types[[KEY, "Descripcio_tipus_accident"]], on=KEY, validate="one_to_one"
    )
    assert len(merged) == len(crashes)


@needs_barcelona
def test_one_to_many_tables_reach_the_crash_table_only_after_aggregation() -> None:
    crashes = barcelona.read_crashes()
    for role, aggregate in (
        ("bcn_mediate_causes", barcelona.aggregate_mediate),
        ("bcn_driver_causes", barcelona.aggregate_driver_causes),
    ):
        raw = barcelona.load(role)
        assert raw[KEY].duplicated().any(), f"{role} has no repeated crash to test with"
        with pytest.raises(pd.errors.MergeError):
            crashes[[KEY]].merge(raw[[KEY]], on=KEY, validate="one_to_one")
        joined = crashes[[KEY]].merge(aggregate(raw), on=KEY, validate="one_to_one")
        assert len(joined) == len(crashes)


@needs_barcelona
def test_every_person_row_maps_to_a_crash_and_keeps_its_raw_victimisation() -> None:
    people = barcelona.read_people()
    crashes = barcelona.read_crashes()
    assert set(people[KEY]) <= set(crashes[KEY])
    assert people.person_record_id.is_unique
    joined = people[[KEY]].merge(crashes[[KEY]], on=KEY, validate="many_to_one")
    assert len(joined) == len(people)
    assert "Descripcio_victimitzacio" in people.columns
    excluded = people.injury_severity.isin(["not_recorded", "excluded_natural_death"])
    assert people.loc[excluded, "serious_or_fatal"].isna().all()
    assert people.loc[~excluded, "serious_or_fatal"].notna().all()


@needs_barcelona
def test_the_crash_table_counts_no_death_or_serious_injury_the_person_table_lacks() -> None:
    from dgt_stats.microdata import quality

    checks = quality.bcn_count_semantics(barcelona.read_crashes(), barcelona.read_people())
    checks = checks.set_index("check").value
    crashes = checks["crashes"]
    assert checks["crashes where persons died within 24 h = Numero_morts"] == crashes
    assert (
        checks[
            "crashes where serious-injury persons + persons died after 24 h = "
            "Numero_lesionats_greus"
        ]
        == crashes
    )
    # Slight injuries: in a few crashes the crash table counts more than the person table holds,
    # and never fewer.
    fewer = "crashes with fewer minor injuries in the crash table than minor-injury persons"
    more = "crashes with more minor injuries in the crash table than minor-injury persons"
    assert checks[fewer] == 0 and 0 < checks[more] < crashes / 100


@needs_barcelona
def test_blank_counts_are_zeros_by_the_victim_identity() -> None:
    crashes = barcelona.read_crashes()
    assert (
        crashes.n_victims
        == crashes.n_deaths + crashes.n_serious_injuries + crashes.n_minor_injuries
    ).all()
    for column in ("Numero_morts", "Numero_lesionats_greus", "Numero_victimes"):
        assert not crashes[column].astype(str).str.strip().eq("0").any()


# ----------------------------------------------------------------------------- Catalonia
@needs_catalonia
def test_catalan_crashes_have_unique_surrogate_ids_and_a_consistent_label() -> None:
    crashes = catalonia.read()
    assert crashes.cat_crash_id.is_unique
    assert (crashes.fatal.eq(1) == crashes.n_deaths.gt(0)).all()
    assert crashes.n_serious_injuries.gt(0)[crashes.fatal.eq(0)].all()
    assert crashes.speed_limit_kmh[crashes.D_LIMIT_VELOCITAT.ne("Senyal velocitat")].isna().all()


@needs_catalonia
def test_outcome_dependent_fields_stay_out_of_the_primary_feature_set() -> None:
    from dgt_stats.microdata.ml import features

    crashes = catalonia.read()
    training = np.flatnonzero(crashes.year < crashes.year.max())
    flagged = recording.outcome_dependent_fields(recording.audit(crashes, training))
    primary = {
        f.column
        for f in features.CATALONIA_TABLE.catalogue
        if f.status in ("safe", "questionable") and "context" in f.sets
    }
    assert flagged, "the recording check found nothing: review the thresholds"
    assert not flagged & primary


@needs_catalonia
def test_the_level_scan_covers_what_the_model_reads_and_flags_only_roads_it_leaves_out() -> None:
    from dgt_stats import severity_model as sev

    crashes = catalonia.read()
    # The model reads no field that the scan leaves out.
    scanned = [*recording.MODEL_FIELDS, *recording.MODEL_FLAGS, recording.ZONE_FIELD]
    assert len(sev.scenarios_from_records(crashes[scanned])) == len(crashes)
    training = np.flatnonzero(crashes.year < crashes.year.max())
    scan = recording.level_scan(crashes, training)
    flagged = scan[scan.verdict == "outcome-dependent recording"]
    # The road owner "other" is flagged, so the scan finds an ordinary level that follows the
    # outcome; any level it flags must lie mostly on the roads the model is not fitted on.
    assert not flagged.empty, "the level scan found nothing: review the thresholds"
    seen = crashes.iloc[training]
    road = sev.road_of(seen)
    for row in flagged.itertuples():
        on_level = seen[row.column].astype(str).str.strip().eq(row.level)
        assert road[on_level].isin(sev.EXCLUDED_ROADS).mean() > 0.5, (row.column, row.level)
