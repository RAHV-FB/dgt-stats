"""The DGT coding tables (unrecorded shares, junction flag, fog and wind), the road-type coding,
the severity model's tests and the source comparison."""

import numpy as np
import pandas as pd
import pytest

from dgt_stats.paths import TABLES_DIR


def _table(name: str) -> pd.DataFrame:
    path = TABLES_DIR / f"{name}.csv"
    if not path.exists():
        pytest.skip(f"run `python scripts/microdata.py analyse` first ({name}.csv missing)")
    return pd.read_csv(path)


def test_barcelona_descriptive_tables_read_the_three_rear_end_codes_as_one_group() -> None:
    from dgt_stats.microdata import barcelona, descriptive

    # The outcome-dependent Catalan term was used for collisions of two vehicles and of several,
    # so the force's code for a multiple rear-end collision joins the group as well.
    codes = ("Encalç", "Abast", "Abast multiple")
    assert set(codes) == set(descriptive.BCN_REAR_END_CODES)
    recorded = pd.Series([barcelona.ACCIDENT_TYPES[code] for code in codes])
    merged = descriptive._bcn_crash_type(recorded)
    assert merged.nunique() == 1 and merged.iloc[0] == barcelona.ACCIDENT_TYPES["Abast"]
    # The crash table keeps the field as recorded.
    assert recorded.nunique() == len(codes)


def test_absence_coded_dgt_field_counts_blanks_as_recorded() -> None:
    from dgt_stats import dgt_coding

    frame = pd.DataFrame({c: [np.nan, "1"] for c in dgt_coding.CANDIDATES})
    status = dgt_coding.statuses(frame)
    assert status.loc[0, "CONDICION_VIENTO"] == "observed"
    assert status.loc[0, "CONDICION_NIEBLA"] == "observed"
    assert status.loc[0, "TIPO_VIA"] == "empty"
    # With no NUDO value, whether the junction fields apply is unknown: they stay unrecorded.
    assert status.loc[0, "NUDO_INFO"] == "empty"
    # The presence fields are read from DGT's dictionary: the condition fields with no
    # "not specified" code, which are fog and wind and nothing else.
    present = [c for c in dgt_coding.CANDIDATES if dgt_coding.presence_field(c)]
    assert present == ["CONDICION_NIEBLA", "CONDICION_VIENTO"]


def test_junction_fields_do_not_apply_away_from_a_junction() -> None:
    from dgt_stats import dgt_coding

    junction = dgt_coding.junction_code()
    assert junction == 1  # "En intersección o nudo" in DGT's dictionary
    rows = [
        # NUDO, NUDO_INFO, PRIORI_NORMA
        (1, 999, 999),  # at a junction, nothing recorded: unrecorded
        (1, 4, 0),  # at a junction, recorded
        (2, np.nan, 999),  # away from a junction: neither applies
        (2, 4, 1),  # away from a junction but recorded: a recorded value stays recorded
    ]
    frame = pd.DataFrame({c: ["1"] * len(rows) for c in dgt_coding.CANDIDATES})
    frame["NUDO"], frame["NUDO_INFO"], frame["PRIORI_NORMA"] = zip(*rows)
    status = dgt_coding.statuses(frame)
    assert list(status.NUDO_INFO) == ["not_specified", "observed", "not_applicable", "observed"]
    assert list(status.PRIORI_NORMA) == ["not_specified", "observed", "not_applicable", "observed"]
    # A field outside the junction fields keeps its 999 away from a junction.
    frame["CONDICION_METEO"] = 999
    assert (dgt_coding.statuses(frame).CONDICION_METEO == "not_specified").all()


def test_recording_by_year_counts_what_applies_and_what_is_recorded() -> None:
    """The table the data page's missing-values chart draws: per year and field, the crashes
    the audit's rule says a field applies to and those with a value recorded."""
    from dgt_stats import dgt_coding

    rows = [
        # ANYO, NUDO, NUDO_INFO, CONDICION_NIEBLA
        (2022, 1, 4, np.nan),  # at a junction, type recorded; no fog
        (2022, 1, 999, 1),  # at a junction, type not specified; light fog
        (2022, 2, np.nan, np.nan),  # away from a junction: the type does not apply
        (2023, 2, 4, np.nan),  # away, but a type recorded: recorded
    ]
    frame = pd.DataFrame({c: ["1"] * len(rows) for c in dgt_coding.CANDIDATES})
    frame["ANYO"], frame["NUDO"], frame["NUDO_INFO"], frame["CONDICION_NIEBLA"] = zip(*rows)
    out = dgt_coding.recording_by_year(frame).set_index(["column", "year"])
    assert set(out.index.get_level_values("column")) == set(dgt_coding.CANDIDATES)
    info = out.loc["NUDO_INFO"]
    assert list(info.applies) == [2, 1] and list(info.recorded) == [1, 1]
    assert info.loc[2022, "share_recorded_where_applies"] == pytest.approx(0.5)
    fog = out.loc["CONDICION_NIEBLA"]
    assert list(fog.applies) == [3, 1] and list(fog.recorded) == [3, 1]
    assert list(out.loc["DIA_SEMANA"].rows) == [3, 1]


def test_the_crossing_road_follows_the_junction_rule_where_it_is_read() -> None:
    """The crossing road is not a candidate, so the audit's own tables never read it; read for the
    missing-values chart, it does not apply away from a junction, like the junction fields."""
    from dgt_stats import dgt_coding

    assert dgt_coding.CROSSING_ROAD not in dgt_coding.CANDIDATES
    assert not dgt_coding.presence_field(dgt_coding.CROSSING_ROAD)
    rows = [
        # ANYO, NUDO, CARRETERA_CRUCE
        (2022, 1, "N-340"),  # at a junction, recorded
        (2022, 1, np.nan),  # at a junction, empty: unrecorded
        (2022, 2, np.nan),  # away from a junction: does not apply
    ]
    columns = (*dgt_coding.CANDIDATES, dgt_coding.CROSSING_ROAD)
    frame = pd.DataFrame({c: ["1"] * len(rows) for c in columns})
    frame["ANYO"], frame["NUDO"], frame[dgt_coding.CROSSING_ROAD] = zip(*rows)
    status = dgt_coding.statuses(frame, columns)
    assert list(status[dgt_coding.CROSSING_ROAD]) == ["observed", "empty", "not_applicable"]
    assert dgt_coding.CROSSING_ROAD not in dgt_coding.statuses(frame).columns
    out = dgt_coding.recording_by_year(frame, columns=columns).set_index("column")
    assert out.loc[dgt_coding.CROSSING_ROAD, "applies"] == 2
    assert out.loc[dgt_coding.CROSSING_ROAD, "recorded"] == 1


def test_presence_coding_flags_a_province_that_codes_fog_its_own_way(monkeypatch, tmp_path) -> None:
    """A presence field given to more than a tenth of a province-year's crashes is coded another
    way; the wind field's "." (no strong wind) does not count as the condition."""
    from dgt_stats import dgt_coding

    cat = pd.DataFrame(
        {"year": [2020] * 4, "province_code": [8] * 4, "D_BOIRA": ["Si", "Si", "No n'hi ha", "Si"]}
    )
    path = tmp_path / "catalonia.parquet"
    cat.to_parquet(path)
    monkeypatch.setattr(dgt_coding.catalonia, "PROCESSED", path)
    n = 20
    frame = pd.DataFrame(
        {
            "ANYO": [2020] * (2 * n),
            "COD_PROVINCIA": [8] * n + [28] * n,
            # Barcelona: light fog in 3 of 20 crashes; Madrid: in 1 of 20.
            "CONDICION_NIEBLA": [1, 1, 2] + [np.nan] * (n - 3) + [1] + [np.nan] * (n - 1),
            # Wind's "." is the recorded "no", never the condition.
            "CONDICION_VIENTO": ["."] * n + ["1"] + [np.nan] * (n - 1),
            "TOTAL_MU24H": [1, 1, 0, 1] + [0] * (n - 4) + [0] * n,
            "TOTAL_HG24H": [0] * (2 * n),
        }
    )
    out = dgt_coding.presence_coding(frame).set_index("province")
    assert out.loc[8, "CONDICION_NIEBLA_recorded"] == 3
    assert out.loc[8, "CONDICION_VIENTO_recorded"] == 0
    assert out.loc[28, "CONDICION_VIENTO_recorded"] == 1
    assert bool(out.loc[8, "CONDICION_NIEBLA_coding_break"])
    assert not bool(out.loc[28, "CONDICION_NIEBLA_coding_break"])
    # Fog among the severe crashes, beside the Catalan file's count for the same province-year.
    assert out.loc[8, "severe_CONDICION_NIEBLA_recorded"] == 2
    assert out.loc[8, "cat_file_fog"] == 3 and pd.isna(out.loc[28, "cat_file_fog"])
    breaks = dgt_coding.presence_breaks(out.reset_index())
    assert list(zip(breaks.field, breaks.province)) == [("CONDICION_NIEBLA", 8)]
    assert breaks.iloc[0].years == [2020]


def test_unrecorded_shares_are_taken_over_the_crashes_a_field_applies_to(monkeypatch) -> None:
    from dgt_stats import dgt_coding

    monkeypatch.setattr(dgt_coding, "MIN_PROVINCE_CRASHES", 1)
    # Province 28: four junction crashes, one with the junction type unrecorded, and four crashes
    # away from a junction. Province 41: two junction crashes, both recorded.
    nudo = [1, 1, 1, 1, 2, 2, 2, 2, 1, 1]
    info = [999, 4, 4, 4, np.nan, np.nan, np.nan, np.nan, 2, 2]
    frame = pd.DataFrame({c: ["1"] * len(nudo) for c in dgt_coding.CANDIDATES})
    frame["NUDO"], frame["NUDO_INFO"] = nudo, info
    frame["COD_PROVINCIA"] = [28] * 8 + [41] * 2
    frame["ANYO"] = 2020
    status = dgt_coding.statuses(frame)
    coding = pd.DataFrame(
        {"province": [28, 41], "year": [2020, 2020], "junction_flag_inverted": [False, False]}
    )
    regional = dgt_coding.regional_recording(frame, status, coding).set_index("field")
    row = regional.loc["NUDO_INFO"]
    assert row.applies_share == pytest.approx(6 / 10)
    assert row.unrecorded_share == pytest.approx(1 / 6)
    assert row.province_max == pytest.approx(1 / 4) and row.province_min == 0


def test_catalan_junction_years_name_the_place_dgt_counts_match() -> None:
    from dgt_stats import dgt_coding

    coding = pd.DataFrame(
        {
            "province": [8, 8, 28],
            "year": [2022, 2023, 2023],
            "catalan": [True, True, False],
            "severe_crashes": [100, 100, 50],
            "severe_at_junction": [30, 70, 20],
            "cat_file_severe_crashes": [100, 100, np.nan],
            "cat_file_within_junction": [25, 25, np.nan],
            "cat_file_near_junction": [5, 5, np.nan],
            "cat_file_between_junctions": [70, 70, np.nan],
            "junction_flag_inverted": [False, True, False],
        }
    )
    years = dgt_coding.catalan_junction_years(coding).set_index("year")
    assert years.loc[2022, "dgt_at_junction_matches"] == "within or near a junction"
    assert years.loc[2023, "dgt_at_junction_matches"] == "between junctions"
    assert bool(years.loc[2023, "junction_flag_inverted"])
    assert years.loc[2023, "cat_share_between_junctions"] == pytest.approx(0.7)


def test_road_type_coding_switches_only_in_the_catalan_records() -> None:
    coding = _table("gen_coding_by_region").set_index(["region", "year"])
    catalonia = coding.loc["Catalonia"]
    rest = coding.loc["Spain outside Catalonia"]
    before, after = catalonia.loc[:2020], catalonia.loc[2021:]
    assert (
        before.road_type_6_single_carriageway < 0.01 * before.road_type_5_dual_carriageway
    ).all()
    assert (after.road_type_5_dual_carriageway == 0).all()
    assert rest.road_type_5_dual_carriageway.max() < 1.5 * rest.road_type_5_dual_carriageway.min()


def test_the_dgt_audit_tables_follow_its_definition_of_unrecorded() -> None:
    from dgt_stats import dgt_coding

    regional = _table("dgt_audit_regional").set_index("field")
    # Blank fog and wind fields are the recorded "no"; the junction fields apply to some crashes.
    assert (regional.loc[["CONDICION_NIEBLA", "CONDICION_VIENTO"]].unrecorded_share == 0).all()
    assert (regional.loc[list(dgt_coding.JUNCTION_FIELDS)].applies_share < 1).all()
    junction = regional.loc[list(dgt_coding.JUNCTION_FIELDS)]
    assert junction.province_spread_without_inverted_junction_years.notna().all()


def test_only_catalan_records_have_the_junction_flag_inverted() -> None:
    from dgt_stats import dgt_coding

    coding = _table("dgt_audit_junction_coding")
    inverted = coding[coding.junction_flag_inverted]
    assert inverted.catalan.all()
    matched = dgt_coding.catalan_junction_years(coding)
    flipped = matched.junction_flag_inverted
    assert (matched[flipped].dgt_at_junction_matches == "between junctions").all()
    assert (matched[~flipped].dgt_at_junction_matches != "between junctions").all()


def test_every_source_answers_every_question() -> None:
    from dgt_stats import source_profile

    frame = _table("source_comparison")
    assert set(frame.question) == set(source_profile.QUESTIONS)
    assert (frame.groupby("source").question.nunique() == len(source_profile.QUESTIONS)).all()
    assert set(frame.basis) <= {"measured", "reconciled", "file", "documentation"}


def test_the_catalan_files_artefacts_include_its_road_type_break() -> None:
    answers = _table("source_comparison").set_index(["source", "question"]).answer
    text = answers.loc[("Catalonia, Servei Català de Trànsit", "known recording artefacts")]
    # Beside the outcome-dependent placeholders, as the DGT row lists DGT's coding breaks.
    assert "outcome-dependent recording" in text
    assert "D_TIPUS_VIA codes motorways and dual carriageways as such almost only in 2013-2015" in (
        text
    )
    years = _table("cat_road_type_by_year")
    cat = years[years.source == "Servei Català de Trànsit"]
    for code in ("Autopista", "Autovia"):
        rows = cat[cat.road_type == code]
        coded = int(rows[rows.file_codes_motorways].crashes.sum())
        assert f"{coded:,} of the {int(rows.crashes.sum()):,} '{code}' crashes" in text
    roads = _table("cat_road_type_by_road")
    assert (
        f"{int(roads.conventional_other_years.sum()):,} of the "
        f"{int(roads.crashes_other_years.sum()):,} crashes of the other years on the "
        f"{len(roads)} roads" in text
    )


def test_barcelona_source_profile_answers_without_its_result_tables(monkeypatch) -> None:
    from dgt_stats import source_profile
    from dgt_stats.microdata import barcelona

    if not barcelona.PROCESSED_ACCIDENTS.exists():
        pytest.skip("run `python scripts/microdata.py build` first")
    # A missing result table leaves a pointer to the step that writes it, not an error.
    monkeypatch.setattr(source_profile, "_table", lambda name: None)
    answers = {question: answer for question, answer, _ in source_profile.barcelona_files()}
    assert set(answers) == set(source_profile.QUESTIONS)
    assert "scripts/microdata.py quality" in answers["unit of observation"]
    assert "scripts/microdata.py analyse" in answers["known recording artefacts"]


def test_the_severity_tests_sit_beside_a_reference_and_the_table() -> None:
    tests = _table("sev_tests")
    # The last year, each province left out, and Barcelona city, each with its own in-domain
    # reference and the table fitted on the same training crashes.
    assert len(tests) == 6
    assert tests.in_domain_cv_roc_auc.notna().all() and tests.table_roc_auc.notna().all()
    gap = tests.roc_auc - tests.in_domain_cv_roc_auc
    assert np.allclose(gap, tests.transfer_gap, rtol=0, atol=1e-9)
    assert (tests.roc_auc_low <= tests.roc_auc).all() and (
        tests.roc_auc <= tests.roc_auc_high
    ).all()


def test_the_severity_contrasts_count_their_support_and_keep_to_what_the_model_can_say() -> None:
    contrasts = _table("sev_contrasts")
    one_at_a_time = contrasts[contrasts.base.isin(["interurban", "urban"])]
    # Each row counts the fitted crashes with its changed level, and of those the ones with the
    # reference crash's lighting and time of day.
    assert one_at_a_time.crashes_with_level.notna().all()
    assert (one_at_a_time.crashes_like_scenario <= one_at_a_time.crashes_with_level).all()
    rain = one_at_a_time[
        (one_at_a_time.base == "interurban") & (one_at_a_time.level == "heavy_rain_snow")
    ].iloc[0]
    assert rain.crashes_like_scenario < 20 <= rain.crashes_with_level
    # The road users add up in the model, which urban streets reject for heavy vehicles, so no
    # road-user contrast is written from the urban reference crash.
    for name in ("sev_contrasts", "sev_stability"):
        table = _table(name)
        assert table[(table.base == "urban") & (table.input == "users")].empty, name
    additive = _table("sev_additivity").set_index(["zone", "vulnerable_user"])
    urban = additive.loc[("urban", True)]
    assert urban.p_value < 0.001 and urban.ratio > additive.loc[("urban", False)].ratio
    # The heavy vehicle averaged over every fitted crash, with its interval.
    average = contrasts[contrasts.base == "every fitted crash"].iloc[0]
    assert average.ratio_low < average.ratio < average.ratio_high
    # The sensitivity refits start from the published model.
    variants = _table("sev_sensitivity")
    published = variants[variants.variant == "published"].set_index(["input", "level"])
    reference = one_at_a_time[one_at_a_time.base == "interurban"].set_index(["input", "level"])
    assert np.allclose(published.ratio, reference.loc[published.index].ratio, rtol=0, atol=1e-9)
    assert (
        variants.groupby("variant").crashes.first().max()
        == _table("sev_population")
        .query(
            "population == 'all crashes in the file' and zone == 'all zones' and province == 'all'"
        )
        .crashes.iloc[0]
    )


def test_the_severity_choices_carry_how_clearly_each_option_won() -> None:
    choices = _table("sev_choices")
    for name in ("specification", "through_town", "provinces"):
        low, high = choices[f"{name}_margin_low"], choices[f"{name}_margin_high"]
        assert (low <= high).all(), name
    # The chosen specification has the lower validation loss, so its margin's interval cannot
    # lie wholly below zero.
    assert (choices.specification_margin_high > 0).all()
    published = choices.set_index("fit").loc["published model"]
    assert published.provinces_margin_low > 0
    assert published.specification_margin_low <= 0 <= published.specification_margin_high


def test_the_late_deaths_table_compares_the_two_definitions_on_the_same_crashes() -> None:
    late = _table("cat_dgt_late_deaths").set_index(["dimension", "level"])
    assert (late.of_which_fatal_24h <= late.crashes_fatal_30d).all()
    # A death within 24 hours is a death within 30 days: the 30-day share is never lower.
    assert (late.fatal_share_30d >= late.fatal_share_24h).all()
    zones = late.loc["zone"]
    everything = late.loc[("all crashes", "all")]
    assert zones.crashes_fatal_30d.sum() == everything.crashes_fatal_30d
    assert set(late.years) == {"2016-2023"}
