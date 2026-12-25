"""The canonical Barcelona and Catalonia tables: keys, cardinality, semantics and cleaning rules."""

import numpy as np
import pandas as pd
import pytest

from dgt_stats.microdata import barcelona, catalonia
from dgt_stats.microdata.ml import recording
from dgt_stats.paths import PROJECT_ROOT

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


# One crash and one person as the files record them, every value listed.
CRASH = {
    KEY: "A",
    "NK_Any": "2025",
    "Mes_any": "5",
    "Dia_mes": "5",
    "Descripcio_dia_setmana": "Dilluns",
    "Hora_dia": "10",
    "Descripcio_torn": "Matí",
    "Codi_districte": "2",
    "Nom_districte": "Eixample",
    "Codi_barri": "7",
    "Nom_barri": "la Dreta de l'Eixample",
    "Nom_carrer": "Aragó",
    "Numero_morts": "",
    "Numero_lesionats_greus": "",
    "Numero_lesionats_lleus": "1",
    "Numero_victimes": "1",
    "Numero_vehicles_implicats": "2",
    "Descripcio_causa_vianant": "",
}
PERSON = {
    KEY: "A",
    "NK_Any": "2025",
    "Mes_any": "5",
    "Dia_mes": "5",
    "Hora_dia": "10",
    "Edat": "30",
    "Descripcio_sexe": "D",
    "Descripcio_tipus_persona": "Conductor",
    "Desc_Tipus_vehicle_implicat": "Turisme",
    "Descripcio_victimitzacio": "Il.lès",
}


@pytest.mark.parametrize(
    "build, row, column, what, field, when_blank",
    [
        (barcelona.crash_core, CRASH, "Descripcio_dia_setmana", "weekdays", "weekday", None),
        (barcelona.crash_core, CRASH, "Descripcio_torn", "shifts", "shift", None),
        (barcelona.build_people, PERSON, "Descripcio_sexe", "sexes", "sex", "not recorded"),
        (barcelona.build_people, PERSON, "Descripcio_tipus_persona", "roles", "person_role", None),
        (
            barcelona.build_people,
            PERSON,
            "Desc_Tipus_vehicle_implicat",
            "vehicle types",
            "associated_vehicle_group",
            "not_recorded",
        ),
    ],
)
def test_an_unlisted_value_stops_the_barcelona_build(
    build, row, column, what, field, when_blank
) -> None:
    # A category new in the next edition must not join "other" or "not recorded" unseen; a blank
    # cell stays blank, or "not recorded" where the field has that level.
    with pytest.raises(ValueError, match=rf"unlisted {what}: \['Valor nou'\]"):
        build(pd.DataFrame([{**row, column: "Valor nou"}]))
    if column == "Descripcio_tipus_persona":
        with pytest.raises(ValueError, match="unlisted roles"):
            barcelona.person_composition(pd.DataFrame([{**row, column: "Valor nou"}]))
    for blank in ("", " ", None):
        value = build(pd.DataFrame([{**row, column: blank}]))[field].iloc[0]
        assert value == when_blank if when_blank else pd.isna(value), (field, blank)
    assert not pd.isna(build(pd.DataFrame([row]))[field].iloc[0])


def test_a_recorded_cause_outside_the_code_lists_stops_the_shares() -> None:
    from dgt_stats.microdata import descriptive

    # The crash table keeps a cause the lists do not hold under its own name.
    new = barcelona.aggregate_mediate(
        pd.DataFrame({KEY: ["A"], "Descripcio_causa_mediata": ["Causa nova"]})
    )
    assert bool(new.mediate_causa_nova_recorded.iloc[0])
    lists = {"mediate": barcelona.MEDIATE_CAUSES, "driver_cause": barcelona.DRIVER_CAUSES}
    listed = [
        f"{kind}_{code}_recorded" for kind, codes in lists.items() for code, _ in codes.values()
    ]
    crashes = pd.DataFrame({column: [False] for column in listed}).assign(
        n_driver_causes_recorded=[0],
        mediate_cause_status=["none_recorded"],
        pedestrian_cause=["none recorded"],
        pedestrian_cause_recorded=[False],
    )
    assert set(descriptive._recorded_causes(crashes)) == set(listed)
    for extra in (
        {"mediate_causa_nova_recorded": [True]},
        {"driver_cause_causa_nova_recorded": [True]},
        {"pedestrian_cause": ["Causa nova"]},
    ):
        with pytest.raises(ValueError, match="recorded causes outside the code lists"):
            descriptive._recorded_causes(crashes.assign(**extra))


@needs_barcelona
def test_the_cause_profiles_keep_every_crash_type_tied_for_the_last_place() -> None:
    from dgt_stats import dictionary
    from dgt_stats.microdata import descriptive
    from dgt_stats.paths import TABLES_DIR

    crashes = barcelona.read_crashes()
    types = crashes.accident_type.replace(descriptive.BCN_REAR_END_TYPES)
    profiles = descriptive.cause_profiles()
    committed = pd.read_csv(TABLES_DIR / "bcn_cause_profiles.csv")
    assert list(committed.measure) == list(profiles.measure)
    assert list(committed.events) == list(profiles.events)
    lengths = {}
    for (cause, group), rows in profiles.groupby(["cause", "group"]):
        recorded = crashes[f"mediate_{cause}_recorded"].astype(bool)
        counts = types[recorded if group == f"{cause} recorded" else ~recorded].value_counts()
        fifth = sorted(counts, reverse=True)[4]
        rows = rows[rows.measure.str.startswith("crash type: ")]
        listed = dict(zip(rows.measure.str.removeprefix("crash type: "), rows.events))
        assert listed == counts[counts >= fifth].to_dict(), group
        assert list(listed.items()) == sorted(listed.items(), key=lambda item: (-item[1], item[0]))
        lengths[group] = len(listed)
    # Three types share the fifth place among the few crashes with speed recorded.
    assert lengths == {
        "alcohol recorded": 5,
        "alcohol not recorded": 5,
        "speed recorded": 7,
        "speed not recorded": 5,
    }
    measure = dictionary.TABLES["bcn_cause_profiles"].columns["measure"]
    assert "one of the group's 5 most frequent crash types, with any tied for the last" in measure
    assert "A type without a row is less frequent, not necessarily zero." in measure


@pytest.mark.parametrize(
    "table", ["bcn_crash_severity_share", "bcn_person_severity_share", "cat_fatal_share"]
)
def test_the_labels_of_the_share_tables_are_english_words(table: str) -> None:
    from dgt_stats.microdata import descriptive
    from dgt_stats.paths import TABLES_DIR

    path = TABLES_DIR / f"{table}.csv"
    if not path.exists():
        pytest.skip("run `python scripts/microdata.py analyse` first")
    labels = pd.read_csv(path).label
    assert labels.str.strip().str.len().gt(0).all()
    terms = tuple(term for term in (*barcelona.ACCIDENT_TYPES, *descriptive.CATALAN_LABELS) if term)
    assert not [label for label in labels.unique() if "_" in label or label.startswith(terms)]


def test_a_level_named_by_a_key_is_labelled_in_words() -> None:
    from dgt_stats.microdata import descriptive

    levels = ["Zona urbana", "heavy_truck", "none_recorded", "motorway"]
    rows = descriptive._finish(pd.DataFrame({"level": levels, "n": [40] * 4, "events": [4] * 4}))
    assert list(rows.level) == levels
    assert list(rows.label) == ["urban street", "heavy truck", "none recorded", "motorway"]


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
    # The rows themselves, which the comparison with DGT's records counts by province and year.
    assert quality.repeated_fatal(frame).tolist() == [False, True, True, False, False, False]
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
def test_the_severity_note_gives_the_years_of_the_residual_codes() -> None:
    crashes = catalonia.read()
    streets = crashes[crashes.D_SUBZONA == "Zona urbana"]
    vehicle = streets[streets.n_other_units > 0].groupby("year").size()
    subtype = streets[streets.D_SUBTIPUS_ACCIDENT == "Altres"].groupby("year").size()
    since = subtype.loc[2012:]
    note = (PROJECT_ROOT / "docs/SEVERITY_MODEL.md").read_text(encoding="utf-8")
    assert (
        f"records another kind of vehicle in {vehicle[2020]} crashes in 2020 and in "
        f"{vehicle[2021]}, {vehicle[2022]} and {vehicle[2023]} in 2021, 2022 and 2023, and the "
        f'crash subtype "Altres" (other) in {subtype[2010]} and {subtype[2011]} in 2010 and 2011 '
        f"and in {since.min()}-{since.max()} a year since." in " ".join(note.split())
    )


# ----------------------------------------------------------------------------- Catalan road type
def test_road_type_years_are_those_that_code_motorways_and_dual_carriageways() -> None:
    # 2001 codes a fifth of its interurban crashes as motorways or dual carriageways, the other
    # years almost none; urban crashes do not count either way.
    crashes = pd.DataFrame(
        {
            "year": [2000] * 50 + [2001] * 50 + [2002] * 50,
            "zone": (["interurban road"] * 40 + ["urban"] * 10) * 3,
            "D_TIPUS_VIA": (
                ["Autopista"]
                + ["Carretera convencional"] * 39
                + ["Autovia"] * 10
                + ["Autopista"] * 4
                + ["Autovia"] * 4
                + ["Carretera convencional"] * 32
                + ["Via urbana"] * 10
                + ["Carretera convencional"] * 40
                + ["Autopista"] * 10
            ),
        }
    )
    assert catalonia.road_type_years(crashes) == [2001]


def test_the_severity_model_can_read_every_year_as_the_file_codes_most_of_them() -> None:
    from dgt_stats import severity_model

    frame = pd.DataFrame(
        {
            "D_SUBZONA": ["Carretera"] * 4 + ["Zona urbana"],
            "D_TIPUS_VIA": [
                "Autopista",
                "Autovia",
                "Autopista",
                "Carretera convencional",
                "Via urbana( inclou carrer i carrer residencial)",
            ],
            "D_TITULARITAT_VIA": ["Estatal", "Autonòmica", None, "Provincial", None],
        }
    )
    as_recorded = severity_model.road_of(frame).tolist()
    assert as_recorded == [
        "motorway",
        "dual_carriageway",
        "motorway",
        "conventional_provincial",
        "urban_street",
    ]
    # Read as conventional roads, as the file codes them outside 2013-2015: by owner network,
    # and among the left-out roads where no owner is named.
    assert severity_model.road_of_as_other_years(frame).tolist() == [
        "conventional_state",
        "conventional_regional",
        "conventional_owner_blank",
        "conventional_provincial",
        "urban_street",
    ]


CATALAN_CRASH = {
    "D_SUBZONA": "Carretera",
    "D_TIPUS_VIA": "Carretera convencional",
    "D_TITULARITAT_VIA": "NA",
    "demarcation": "Girona",
    "D_SUBTIPUS_ACCIDENT": "Encalç",
    "D_LLUMINOSITAT": "De dia, dia clar",
    "D_CLIMATOLOGIA": "Bon temps",
    "D_SUPERFICIE": "Sec i net",
    "D_INTER_SECCIO": "En secció",
    "speed_limit_category": "posted 80-90 km/h",
    "hour_band": "14-17",
    "n_units": 2,
} | {flag: flag == "involves_light_vehicle" for flag in catalonia.UNIT_FLAGS.values()}


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("D_SUBZONA", "Polígon", r"zone: unmapped source values \['Polígon'\]"),
        ("D_TIPUS_VIA", "Via verda", r"road type: unmapped source values \['Via verda'\]"),
        ("D_TITULARITAT_VIA", "Comarcal", r"road owner: unmapped source values \['Comarcal'\]"),
        ("demarcation", "Ebre", r"province: unmapped source values \['Ebre'\]"),
        ("hour_band", None, "hour: unmapped source values"),
        ("involves_moped", None, r"no record of a road user: \{'involves_moped': 1\}"),
    ],
)
def test_the_severity_model_refuses_a_value_it_does_not_know(
    column: str, value: str | None, message: str
) -> None:
    """Unread, such a value would count as a blank owner or as the input's reference level."""
    from dgt_stats import severity_model

    frame = pd.DataFrame([CATALAN_CRASH] * 2)
    scenario = severity_model.scenarios_from_records(frame).iloc[0]
    assert (scenario.road, scenario.province) == ("conventional_owner_blank", "Girona")
    assert (scenario.hour, scenario.light_vehicle, scenario.moped) == ("14-17", 1, 0)
    frame[column] = pd.Series([CATALAN_CRASH[column], value], dtype=object)
    with pytest.raises(ValueError, match=message):
        severity_model.scenarios_from_records(frame)


def _scenarios(*changes: dict[str, object]) -> pd.DataFrame:
    """The interurban reference crash with each set of changes, as recoded crashes."""
    from dgt_stats import severity_model

    return pd.concat(
        [
            severity_model.scenario_frame(severity_model.REFERENCE_SCENARIO | change)
            for change in changes
        ],
        ignore_index=True,
    )


@pytest.mark.parametrize("name", ["REFERENCE_SCENARIO", "URBAN_REFERENCE"])
def test_each_change_of_the_reference_crash_brings_only_what_it_implies(name: str) -> None:
    from dgt_stats import severity_model

    base = getattr(severity_model, name)
    variants = {(input_, level): s for input_, level, s in severity_model._variants(base)}
    assert set(severity_model.IMPLIED) <= set(variants)
    for (input_, level), scenario in variants.items():
        changed = {key for key in scenario if scenario[key] != base.get(key)}
        named = level if input_ == "users" else input_
        implied = severity_model.IMPLIED.get((input_, level), {})
        # One circumstance changes, and with it only what it implies.
        assert changed == {named} | set(implied), (input_, level)
    # A pedestrian struck involves one, one car alone runs off the road, and rain wets it.
    assert variants[("crash_type", "pedestrian_struck")]["pedestrian"] == 1
    for level in ("run_off_road", "fixed_object", "fall"):
        assert variants[("crash_type", level)]["units"] == "1", level
    for level in ("light_rain", "heavy_rain_snow"):
        assert variants[("weather", level)]["surface"] == "wet", level
    # From an urban crash no road user is added; the page's examples start from the other one.
    users = {level for input_, level in variants if input_ == "users"}
    assert bool(users) == (name == "REFERENCE_SCENARIO")
    if name == "REFERENCE_SCENARIO":
        assert set(severity_model.WORKED_EXAMPLES) <= set(variants)


def test_a_change_of_the_light_keeps_the_hour_and_a_change_of_the_hour_the_daylight() -> None:
    """So some rows pair conditions that do not occur together, which the dictionary says of each
    table that holds them and the page never quotes."""
    from dgt_stats import dictionary
    from dgt_stats import severity_model as sev

    dark_all_year = {"22-23", "00-05"}
    lights = {level for level in sev.LIGHTING if level not in ("day", "overcast")}
    for base in (sev.REFERENCE_SCENARIO, sev.URBAN_REFERENCE):
        assert (base["lighting"], base["hour"]) == ("day", "10-13")
        apart = {
            (name, level)
            for name, level, crash in sev._variants(base)
            if (crash["lighting"] in lights) != (crash["hour"] in dark_all_year)
        }
        assert apart == {("lighting", light) for light in lights} | {
            ("hour", band) for band in dark_all_year
        }
        assert not apart & set(sev.WORKED_EXAMPLES)
    for name in ("sev_contrasts", "sev_sensitivity", "sev_stability", "sev_road_coding"):
        assert (
            "A change of the lighting keeps the time of day, 10:00-13:59, and a change of the time "
            "of day keeps the daylight, so the rows for dawn or dusk, for night and for "
            "22:00-05:59 pair conditions that do not occur together: they show what the model's "
            "terms do, not a crash that can happen."
        ) in dictionary.TABLES[name].columns["level"], name


def test_a_subset_has_a_province_row_only_with_crashes_of_both_provinces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A province's row compares it with the reference crash's, Barcelona. Fitted on Barcelona's
    crashes alone the two estimates would be the same, and on the other three provinces' the
    reference crash would stand for none of them: neither area has such a row, and a period has one
    for each province that it holds."""
    from dgt_stats import dictionary
    from dgt_stats import severity_model as sev

    monkeypatch.setattr(sev, "N_BOOTSTRAP_STABILITY", 3)
    # Crashes of each province on two kinds of road, fatal more often in one than in the next,
    # and none in Lleida in the second half of the years.
    kinds = [
        (province, road, year, fatal)
        for province, tenths in zip(sev.PROVINCES, (1, 2, 4, 6), strict=True)
        for road in ("conventional_regional", "urban_street")
        for year in range(2010, 2014)
        for fatal in [1] * tenths + [0] * (10 - tenths)
        if not (province == "Lleida" and year > 2011)
    ]
    frame = pd.DataFrame(kinds, columns=["demarcation", "road", "year", "fatal"])
    scenarios = _scenarios(
        *({"province": row.demarcation, "road": row.road} for row in frame.itertuples())
    )
    rec = sev.Records(frame, scenarios, frame.year.to_numpy(), frame.fatal.to_numpy())
    choice = sev.Choice("common", 1.0, "average", True, (2010, 2012), (2013, 2013), True)
    table = sev.stability(choice, rec)
    assert list(table.columns[:4]) == ["subset", "base", "input", "level"]
    compared = {
        subset: {
            base: rows[rows.input == "province"].level.tolist()
            for base, rows in part.groupby("base")
            if base != sev.AVERAGE_BASE
        }
        for subset, part in table.groupby("subset")
    }
    others = [name for name in sev.PROVINCES if name != sev.REFERENCE_PROVINCE]
    assert compared == {
        "2010-2011": dict.fromkeys(("interurban", "urban"), others),
        "2012-2013": dict.fromkeys(("interurban", "urban"), ["Girona", "Tarragona"]),
        "Barcelona province": dict.fromkeys(("interurban", "urban"), []),
        "Girona, Lleida, Tarragona": dict.fromkeys(("interurban", "urban"), []),
    }
    # What the dictionary says of the reference crash there: a level between the three provinces'.
    columns, x = rec.design(choice.specification, choice.provinces)
    elsewhere = (frame.demarcation != "Barcelona").to_numpy()
    fitted = sev.fit_logistic(x[elsewhere], rec.y[elsewhere], choice.c, columns)
    for name, base in (("interurban", sev.REFERENCE_SCENARIO), ("urban", sev.URBAN_REFERENCE)):
        every = sev.scenario_contrasts(fitted, np.zeros((len(columns), len(columns))), base)
        shares = every[every.input == "province"].probability
        level = table[(table.subset == "Girona, Lleida, Tarragona") & (table.base == name)]
        assert shares.min() < level.base_probability.iloc[0] < shares.max(), name
    described = dictionary.TABLES["sev_stability"]
    assert "The two areas have no rows for the province: such a row compares two provinces" in (
        described.about
    )
    assert described.columns["base_probability"].endswith(
        "it lies between those of the three provinces fitted."
    )


def test_a_row_counts_the_crashes_that_share_what_it_does_not_change() -> None:
    from dgt_stats import severity_model as sev

    at_noon, at_night = {}, {"lighting": "night_unlit", "hour": "00-05"}
    crashes = _scenarios(
        at_noon,
        at_night,
        at_night,
        {"lighting": "night_unlit"},  # coded as night at noon
        {"hour": "00-05"},  # coded as daylight after midnight
        {"junction": "junction"},
        {"junction": "junction"} | at_night,
        {"junction": "junction", "road": "urban_street"},
        {"heavy_vehicle": 1},
        {"road": "urban_street"} | at_night,
    )
    support = {
        row: sev._support(crashes, sev.REFERENCE_SCENARIO, *row)
        for row in (
            ("junction", "junction"),
            ("users", "heavy_vehicle"),
            ("lighting", "night_unlit"),
            ("hour", "00-05"),
            ("road", "urban_street"),
        )
    }
    # The crashes with the level in the base's zone, and of them those in daylight at 10:00-13:59;
    # on a row that changes the light, those at that hour, and on one that changes the hour, those
    # in daylight.
    assert support == {
        ("junction", "junction"): (2, 1),
        ("users", "heavy_vehicle"): (1, 1),
        ("lighting", "night_unlit"): (4, 1),
        ("hour", "00-05"): (4, 1),
        ("road", "urban_street"): (2, 1),
    }


def test_the_added_terms_pick_out_the_crashes_they_name() -> None:
    from dgt_stats import severity_model as sev

    crashes = {
        "two cars": {},
        "two cars, within a junction": {"junction": "junction"},
        "a car and a lorry": {"heavy_vehicle": 1},
        "two lorries": {"light_vehicle": 0, "heavy_vehicle": 1},
        "a car and a tractor": {"other_unit": 1},
        "a car and a motorcycle": {"motorcycle": 1},
        "a lorry and a cyclist": {"light_vehicle": 0, "heavy_vehicle": 1, "bicycle": 1},
        "three cars": {"units": "3"},
        "two cars head-on": {"crash_type": "head_on"},
        "two cars on an urban street": {"road": "urban_street"},
    }
    terms = (sev.FRONT_SIDE_CARS, sev.FRONT_SIDE_VEHICLES, sev.FRONT_SIDE_WITH_HEAVY)
    columns = [f"interurban:{term}" for term in terms]
    columns += [f"{zone}:{sev.HEAVY_WITH_VULNERABLE}" for zone in ("interurban", "urban")]
    x = sev.design_matrix(_scenarios(*crashes.values()), columns)
    picked = {
        column: {crash for crash, on in zip(crashes, x[:, j]) if on}
        for j, column in enumerate(columns)
    }
    cars, vehicles, heavy, with_vulnerable, urban = picked.values()
    assert cars == {"two cars", "two cars, within a junction"}
    assert vehicles == cars | {"a car and a lorry", "two lorries", "a car and a tractor"}
    assert heavy == {"a car and a lorry", "two lorries"}
    assert with_vulnerable == {"a lorry and a cyclist"} and not urban
    # None of them is in the published design.
    published = sev.specification_columns("by_zone")
    assert not {c.split(":", 1)[-1] for c in published} & set(sev.COMBINATIONS)


def test_the_nearest_crashes_are_of_the_same_kind_as_the_row() -> None:
    from dgt_stats import severity_model as sev

    # Four crashes like the reference in kind, on another road, in another province, at night and
    # in rain; one of each worked example; and three that differ in what must match.
    unlike = [{"units": "3"}, {"junction": "approach"}, {"crash_type": "rear_end"}]
    like = [
        {"road": "conventional_state"},
        {"province": "Girona"},
        {"lighting": "night_unlit", "hour": "00-05"},
        {"weather": "light_rain", "surface": "wet"},
    ]
    variants = {(name, level): s for name, level, s in sev._variants(sev.REFERENCE_SCENARIO)}
    examples = [variants[example] for example in sev.WORKED_EXAMPLES]
    scenarios = _scenarios(*like, *examples, *unlike)
    fatal = np.array([1, 0, 0, 0] + [1] * len(examples) + [1] * len(unlike))
    rec = sev.Records(pd.DataFrame(), scenarios, np.zeros(len(fatal)), fatal)
    estimates = np.arange(len(fatal)) / 100
    table = sev.nearest_crashes(rec, estimates).set_index(["input", "level"])
    assert list(table.index) == [("reference", "reference"), *sev.WORKED_EXAMPLES]
    # A posted limit is no part of the kind of crash: the crash posted at 40-50 km/h is like the
    # reference in kind too, and only its own row asks for the limit.
    limit = len(like) + sev.WORKED_EXAMPLES.index(("speed_limit", "40_50"))
    reference = table.loc[("reference", "reference")]
    assert (reference.crashes, reference.fatal) == (5, 2)
    assert reference.model_mean == pytest.approx((0 + 0.01 + 0.02 + 0.03 + limit / 100) / 5)
    assert (table.drop(index=("reference", "reference")).crashes == 1).all()
    assert (table.fatal_share_low < table.fatal_share).all()
    assert (table.fatal_share <= table.fatal_share_high).all()


def test_the_coding_counts_set_each_code_beside_what_contradicts_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dgt_stats import severity_model as sev

    rain, dry = {"D_CLIMATOLOGIA": "Pluja forta"}, {"D_SUPERFICIE": "Sec i net"}
    wet = {"D_SUPERFICIE": "Mullat"}
    named = {"D_TITULARITAT_VIA": "Estatal"}
    city = {"D_SUBZONA": "Zona urbana", "municipality": "Barcelona", "hour": 23}
    lit = {"D_LLUMINOSITAT": "De nit, il·luminació artificial suficient"}
    poorly_lit = {"D_LLUMINOSITAT": "De nit, il·luminació artificial insuficient"}
    unlit = {"D_LLUMINOSITAT": "De nit, sense llum artificial"}
    changes = [
        named | rain | dry | {"fatal": 1},
        # Fatal too, on a road with no named owner, so the model leaves it out.
        rain | dry | {"fatal": 1},
        named | rain | wet,
        rain | dry | {"D_SUBZONA": "Zona urbana"},  # an urban street
        # Coded in daylight at each hour around those that are dark all year, 01:00 to 04:59.
        *(named | {"hour": hour} for hour in (0, 1, 3, 4, 5)),
        named | unlit | {"hour": 3},
        named | {"hour": None},
        city | lit,
        city | poorly_lit,
        city | unlit,
        city | poorly_lit | {"municipality": "Girona"},
        named | rain | dry | {"year": 2011},
    ]
    crash = CATALAN_CRASH | {"municipality": "Olot", "hour": 12, "year": 2010, "fatal": 0}
    frame = pd.DataFrame([crash | change for change in changes])
    frame["hour"] = frame.hour.astype("Int64")
    monkeypatch.setattr(catalonia, "read", lambda: frame)
    table = sev.condition_coding().set_index(["check", "year"])
    assert len(table) == 6
    columns = ["crashes", "crashes_coded_so", "fatal", "fatal_coded_so", "fitted"]
    columns += ["fitted_coded_so", "fitted_fatal", "fitted_fatal_coded_so"]
    assert list(table.columns) == columns
    assert table.loc[(sev.RAIN_CODED_DRY, 2010)].tolist() == [3, 2, 2, 2, 2, 1, 1, 1]
    assert table.loc[(sev.RAIN_CODED_DRY, 2011)].tolist() == [1, 1, 0, 0, 1, 1, 0, 0]
    assert table.loc[(sev.NIGHT_CODED_DAY, 2010)].tolist() == [4, 3, 0, 0, 4, 3, 0, 0]
    assert table.loc[(sev.CITY_CODED_POOR, 2010)].tolist() == [2, 1, 0, 0, 2, 1, 0, 0]


def test_a_value_not_specified_is_counted_beside_the_level_it_is_read_as() -> None:
    from dgt_stats import severity_model as sev

    changes = [
        {"D_LLUMINOSITAT": "Sense especificar", "D_CLIMATOLOGIA": "Sense especificar"},
        {"D_LLUMINOSITAT": "Sense especificar"},
        {"D_SUBTIPUS_ACCIDENT": "Sense Especificar"},
        {"speed_limit_category": "posted, implausible value"},
        {},
    ]
    frame = pd.DataFrame([CATALAN_CRASH | change for change in changes])
    scenarios = sev.scenarios_from_records(frame)
    rec = sev.Records(frame, scenarios, np.zeros(5), np.array([0, 1, 0, 0, 1]))
    table = sev.unspecified_values(rec).set_index("input")
    assert table.crashes.to_dict() == {
        "lighting": 2,
        "weather": 1,
        "surface": 0,
        "crash_type": 1,
        "speed_limit": 1,
        sev.ANY_UNSPECIFIED: 4,
    }
    assert table.fatal.to_dict() == dict.fromkeys(table.index, 0) | {
        "lighting": 1,
        sev.ANY_UNSPECIFIED: 1,
    }
    # Each is read as the level the table names: the input's reference, or "other".
    for name, row in table.drop(index=sev.ANY_UNSPECIFIED).iterrows():
        expected = "other" if name == "crash_type" else sev.REFERENCE[name]
        assert row.read_as == expected, name
    assert scenarios.lighting[1] == "day" and scenarios.crash_type[2] == "other"
    assert scenarios.weather[0] == "fine" and scenarios.speed_limit[3] == "not_recorded"


def test_each_type_of_collision_has_one_name_in_every_source() -> None:
    """DGT's code 2 and the Catalan "Envestida (frontal lateral)" are the same collision, and so
    are code 3 and the "Fregament o col·lisió lateral": each is named alike wherever it is."""
    from dgt_stats import dictionary, labels, severity_model
    from dgt_stats.microdata import descriptive
    from dgt_stats.paths import TABLES_DIR

    codes = labels.ENGLISH["TIPO_ACCIDENTE"]
    kinds = {
        "front-side collision": ("2", "Envestida (frontal lateral)", "Col.lisió fronto-lateral"),
        "side collision": ("3", "Fregament o col·lisió lateral", "Col.lisió lateral"),
        "head-on collision": ("1", "Col·lisió frontal", "Col.lisió frontal"),
    }
    for name, (code, catalan, city) in kinds.items():
        modelled = severity_model.CRASH_TYPES[severity_model._CRASH[catalan]]
        assert codes[code].lower() == modelled.lower() == name, name
        assert descriptive.CATALAN_LABELS[catalan] == name, name
        assert barcelona.ACCIDENT_TYPES[city] == name, name
    # The model's tables keep an earlier name as the code of two of them (the reference type's is
    # in none now): the definition of a column that holds such a code says which collision it is.
    explained = set()
    for path in sorted(TABLES_DIR.glob("sev_*.csv")):
        table = pd.read_csv(path, dtype=str)
        for column in table.columns:
            held = set(table[column].dropna().str.replace("^.*=", "", regex=True))
            for code in held & {"side_impact", "sideswipe"}:
                name = severity_model.CRASH_TYPES[code].lower()
                meaning = dictionary.TABLES[path.stem].columns[column]
                assert f"{code}: a {name}" in meaning, (path.stem, column, code)
                explained.add((path.stem, column))
    assert {("sev_contrasts", "level"), ("sev_coefficients", "column")} <= explained


def test_the_trees_say_that_they_stop_early() -> None:
    """scikit-learn would stop them early anyway with this many crashes, without a word in the
    code: the settings name the ceiling, the share held out and the patience."""
    from dgt_stats import severity_model

    settings = severity_model._trees().named_steps["model"].get_params()
    assert settings["early_stopping"] is True
    assert (settings["max_iter"], settings["validation_fraction"]) == (250, 0.1)
    assert settings["n_iter_no_change"] == 10


def test_the_severity_model_is_tested_up_to_the_last_year_of_its_file() -> None:
    from dgt_stats import severity_model

    last = severity_model.ROLLING_TEST_YEARS[-1]
    years = np.arange(2010, last + 2)
    later = severity_model.Records(pd.DataFrame(), pd.DataFrame(), years, years * 0)
    with pytest.raises(ValueError, match=f"crashes run to {last + 1}, the test years to {last}"):
        severity_model.nested_rolling(later)


def test_crashes_left_out_for_their_owner_field_can_be_placed_by_the_road_s_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dgt_stats import severity_model

    frame = pd.DataFrame(
        {
            "D_SUBZONA": ["Carretera"] * 6,
            "D_TIPUS_VIA": ["Carretera convencional"] * 6,
            "D_TITULARITAT_VIA": ["Estatal", "Estatal", "Autonòmica", None, "Altres", None],
        }
    )
    names = pd.Series(["N-II", "N-II", "N-II", "N-II", "C-99", "X-1"])
    monkeypatch.setattr(severity_model, "road_names", lambda _: names)
    # Named owners stay; a blank or "other" owner takes the network named most often on the
    # road's other crashes, or the regional network where none of them names one.
    assert severity_model.road_of_left_out_by_name(frame).tolist() == [
        "conventional_state",
        "conventional_state",
        "conventional_regional",
        "conventional_state",
        "conventional_regional",
        "conventional_regional",
    ]


def test_a_choice_s_margin_holds_zero_only_when_the_options_are_close() -> None:
    from dgt_stats import severity_model

    rng = np.random.default_rng(0)
    chosen = rng.uniform(0.2, 0.4, 500)
    low, high = severity_model._margin(chosen + 0.05, chosen)
    assert 0 < low <= 0.05 <= high
    low, high = severity_model._margin(chosen + rng.normal(0, 0.05, 500), chosen)
    assert low < 0 < high
    assert all(np.isnan(severity_model._margin(chosen[:0], chosen[:0])))


@needs_catalonia
def test_the_catalan_file_codes_motorways_only_in_2013_2015() -> None:
    from dgt_stats.microdata import descriptive

    crashes = catalonia.read()
    assert catalonia.road_type_years(crashes) == [2013, 2014, 2015]
    # The fatal shares by road type cover those years only, and say so.
    shares = descriptive.catalonia_severity()
    roads = shares[shares.dimension == "road type"]
    assert set(roads.dataset) == {"Catalonia 2013-2015"}
    assert roads.n.sum() == crashes.year.between(2013, 2015).sum()
    # The AP-7, a motorway along its whole length, switches with the coding.
    by_road = descriptive.road_type_by_road()
    ap7 = by_road.set_index("road").loc["AP-7"]
    assert ap7.coded_as == "motorway"
    assert ap7.motorway_coded_years == ap7.crashes_coded_years == 108
    assert (ap7.conventional_other_years, ap7.crashes_other_years) == (413, 422)
    # A road the file writes in capitals and in small letters is one row, with all its crashes.
    names = crashes.road.dropna().str.strip()
    assert len(set(names)) > len(set(names.str.upper()))
    assert by_road.road.is_unique and by_road.road.eq(by_road.road.str.upper()).all()
    counted = names.str.upper().value_counts()
    listed = by_road.set_index("road")
    whole = listed.crashes_coded_years + listed.crashes_other_years
    assert (whole == counted.reindex(whole.index)).all()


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
