"""The DGT coding tables (unrecorded shares, junction flag, fog and wind), the road-type coding,
the severity model's tests and the source comparison."""

import numpy as np
import pandas as pd
import pytest

from dgt_stats.paths import (
    RAW_CENSUS_DIR,
    RAW_INE_DIR,
    RAW_TABLES_DIR,
    SERIES_PATH,
    TABLES_DIR,
)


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


def test_a_rear_end_crash_without_a_vehicle_count_joins_neither_vehicle_band() -> None:
    from dgt_stats.microdata import descriptive

    counts = pd.Series([1, 2, 3, 14, 0, None], dtype="Int64")
    assert descriptive.rear_end_band(counts).tolist() == [
        "1 or 2 vehicles",
        "1 or 2 vehicles",
        "3 or more vehicles",
        "3 or more vehicles",
        "vehicles not recorded",
        "vehicles not recorded",
    ]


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


def test_a_tie_between_provinces_names_and_counts_none_by_its_order(monkeypatch) -> None:
    from dgt_stats import dgt_coding

    monkeypatch.setattr(dgt_coding, "MIN_PROVINCE_CRASHES", 1)
    provinces = [8, 17, 25, 43, 28, 41, 46]
    frame = pd.DataFrame({c: ["1"] * 20 * len(provinces) for c in dgt_coding.CANDIDATES})
    frame["COD_PROVINCIA"] = np.repeat(provinces, 20)
    frame["ANYO"] = 2020
    # The weather: unrecorded in one Madrid crash of twenty and nowhere else. The surface: in every
    # Catalan crash. The lighting: in 6, 5, 4, 3, 2 and 1 of six provinces' crashes.
    weather, surface, lighting = (np.ones(len(frame), dtype=int) for _ in range(3))
    weather[np.flatnonzero(frame.COD_PROVINCIA.eq(28))[0]] = 999
    surface[frame.COD_PROVINCIA.isin([8, 17, 25, 43])] = 999
    for province, count in zip([28, 8, 41, 17, 46, 25], range(6, 0, -1)):
        lighting[np.flatnonzero(frame.COD_PROVINCIA.eq(province))[:count]] = 999
    frame["CONDICION_METEO"], frame["CONDICION_FIRME"] = weather, surface
    frame["CONDICION_ILUMINACION"] = lighting
    coding = pd.DataFrame(
        {"province": provinces, "year": 2020, "junction_flag_inverted": [False] * len(provinces)}
    )
    table = dgt_coding.regional_recording(frame, dgt_coding.statuses(frame), coding)
    rows = table.set_index("field")
    named, counted = rows.highest_provinces, rows.catalan_provinces_in_top_five
    # Every province at zero: no name, no count.
    assert (named["DIA_SEMANA"], counted["DIA_SEMANA"]) == ("", 0)
    assert (named["CONDICION_METEO"], counted["CONDICION_METEO"]) == ("Madrid 5%", 0)
    # Four provinces tie at the top: all four are named, and all four are above the sixth.
    assert named["CONDICION_FIRME"] == ("Barcelona 100%; Girona 100%; Lleida 100%; Tarragona 100%")
    assert counted["CONDICION_FIRME"] == 4
    assert named["CONDICION_ILUMINACION"] == "Madrid 30%; Barcelona 25%; Sevilla 20%"
    assert counted["CONDICION_ILUMINACION"] == 2


def test_the_visibility_code_for_other_restrictions_reads_as_unknown_by_province_year() -> None:
    from dgt_stats import dgt_coding

    frame = pd.DataFrame({c: ["1"] * 40 for c in dgt_coding.CANDIDATES})
    frame["VISIB_RESTRINGIDA_POR"] = [17] * 8 + [1] * 12 + [17] + [1] * 19
    # Without the province and the year the code is read as DGT's list gives it.
    assert (dgt_coding.statuses(frame).VISIB_RESTRINGIDA_POR == "observed").all()
    frame["COD_PROVINCIA"], frame["ANYO"] = [8] * 20 + [28] * 20, 2023
    status = dgt_coding.statuses(frame).VISIB_RESTRINGIDA_POR
    assert list(status) == ["unknown"] * 8 + ["observed"] * 32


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


def test_the_register_names_the_published_cells_that_hold_no_number() -> None:
    from dgt_stats import source_profile

    # The register's row on the published tables' missing cells, against the files themselves.
    openpyxl = pytest.importorskip("openpyxl")
    question = "missing and not specified"
    (answer,) = (a for q, a, _ in source_profile.dgt_aggregates() if q == question)
    register = _table("source_comparison").set_index(["source", "question"]).answer
    assert register[("DGT and INE published aggregates", question)] == answer
    # These are examples: a few single cells are blank too, such as one total for motorcycles in the
    # 2024 table of drivers in interurban crashes by age.
    assert answer.startswith("some published cells hold no number: for example, ")

    def sheets(path, *names: str) -> dict[str, list[tuple]]:
        book = openpyxl.load_workbook(path, read_only=True, data_only=True)
        return {
            name: list(book[name].iter_rows(values_only=True)) for name in names or book.sheetnames
        }

    # DGT's historical series: '.' for personal mobility vehicles in every year before 2020, and
    # nowhere else.
    assert "historical series put '.' for personal mobility vehicles before 2020" in answer
    dotted = 0
    for sheet, body in sheets(SERIES_PATH).items():
        dots = [(row[0], j) for row in body for j, value in enumerate(row) if value == "."]
        if dots:
            header = next(row for row in body if any("VMP" in str(value) for value in row))
            assert {"VMP" in str(header[j]) for _, j in dots} == {True}, sheet
            assert sorted(year for year, _ in dots) == list(range(1993, 2020)), sheet
            dotted += 1
    assert dotted == 24

    # The census tables of women drivers: '.' where the table of both sexes counts nobody of
    # unknown age beyond the men's.
    marked = []
    for year in range(2014, 2021):
        by_sex = sheets(
            RAW_CENSUS_DIR / f"censo_tablas_{year}.xlsx", "P_6_1_1_7", "P_6_1_2_7", "P_6_1_3_7"
        )
        everyone, men, women = (
            {str(row[0]).strip(): row[1] for row in body} for body in by_sex.values()
        )
        dots = [classes for classes, value in women.items() if value == "."]
        assert all(everyone[c] == (men.get(c) or 0) for c in dots), year
        if dots:
            marked.append(year)
    assert marked == [2014, 2015, 2017, 2018, 2019, 2020]
    assert "women drivers put '.' where none is of unknown age (2014, 2015 and 2017-2020)" in answer

    # The 2024 table of urban victims by age has no number under the cyclists' three columns; the
    # next edition fills them.
    filled = {}
    for year in (2024, 2025):
        (body,) = sheets(
            RAW_TABLES_DIR / f"tablas_estadisticas_{year}.xlsx", "TABLA 4.1.U"
        ).values()
        first = next(row for row in body if "Bicicleta" in row).index("Bicicleta")
        cells = [row[first : first + 3] for row in body[4:] if row[2] is not None]
        filled[year] = sum(value is not None for row in cells for value in row) / (3 * len(cells))
    assert filled == {2024: 0, 2025: 1}
    assert "its 2024 table of urban victims by age leaves the cyclists' columns blank" in answer
    (body,) = sheets(RAW_TABLES_DIR / "tablas_estadisticas_2024.xlsx", "TABLA 4.2.I").values()
    header = next(row for row in body if "Motocicleta" in row)
    blank = [
        (header[j], row[1])
        for row in body[body.index(header) + 1 :]
        if row[1] is not None
        for j, value in enumerate(row)
        if j > 1 and header[j] is not None and value is None
    ]
    assert blank == [("Motocicleta", "Total")]

    # INE's residents by single year of age: no number from age 100 before 1 July 2012, and every
    # other cell filled.
    residents = pd.read_csv(RAW_INE_DIR / "ine_poblacion_edad_simple_sexo.csv")
    oldest = residents.age.str.fullmatch(r"10[0-4] años|105 y más años")
    before = (residents.year < 2012) | (
        (residents.year == 2012) & (residents.reference == "1 January")
    )
    assert (residents.population.isna() == (oldest & before)).all()
    assert "no residents by single year of age from 100 before July 2012" in answer
    assert "no missing cells" not in answer


def test_the_catalan_place_counts_say_that_a_renamed_place_counts_twice() -> None:
    from dgt_stats.microdata import catalonia, quality
    from dgt_stats.microdata.ml import features

    if not catalonia.PROCESSED.exists():
        pytest.skip("run `python scripts/microdata.py build` first")
    frame = catalonia.read()
    # The file writes the name of the crash's year. Val d'Aran became Aran in 2016, so its 42
    # comarques stand under 43 names.
    years = frame.groupby("comarca").year.agg(["min", "max"])
    assert years.loc["Val d'Aran", "max"] == 2015 and years.loc["Aran", "min"] == 2016
    checks = quality.cat_checks(frame)
    counts = checks.set_index("check").value
    renamed = "(a municipality renamed in the period counts under each name)"
    municipalities = frame.municipality.nunique()
    assert counts[f"municipality names {renamed}"] == municipalities
    assert (
        counts["comarca names (Val d'Aran, later named Aran, counts under each name)"]
        == len(years)
        == 43
    )
    assert list(_table("mq_cat_checks").check) == list(checks.check)
    answers = _table("source_comparison").set_index(["source", "question"]).answer
    geography = answers.loc[("Catalonia, Servei Català de Trànsit", "geography")]
    assert f"{municipalities} municipality names {renamed}" in geography
    (comarca,) = (f for f in features.CATALONIA_CATALOGUE if f.column == "comarca")
    assert comarca.reason == "comarca (42): finer geography"


def test_the_catalan_files_artefacts_include_its_road_type_break() -> None:
    from dgt_stats import severity_model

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
    # And the coding of the road surface and the lighting, which the Catalan model's notes count.
    coding = _table("sev_condition_coding").set_index(["check", "year"])
    rain = coding.loc[severity_model.RAIN_CODED_DRY]
    night = coding.loc[severity_model.NIGHT_CODED_DAY].sum()
    city = coding.loc[severity_model.CITY_CODED_POOR]
    assert (
        f"D_SUPERFICIE codes as dry {rain.loc[:2011].crashes_coded_so.sum()} of the "
        f"{rain.loc[:2011].crashes.sum()} interurban crashes in rain of 2010-2011 and "
        f"{rain.loc[2012:].crashes_coded_so.sum()} of the {rain.loc[2012:].crashes.sum()} of "
        f"2012-2023; D_LLUMINOSITAT codes as daylight {night.crashes_coded_so} of the "
        f"{night.crashes:,} crashes from 01:00 to 04:59, and as poorly lit none of the "
        f"{city.loc[:2016].crashes.sum()} night crashes on Barcelona city's lit streets of "
        f"2010-2016 and {city.loc[2017:].crashes_coded_so.sum()} of the "
        f"{city.loc[2017:].crashes.sum()} of 2017-2023 (see `sev_condition_coding`)" in text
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
    # Each estimate is given beside its interval and lies in it.
    for score in ("roc_auc", "pr_auc"):
        assert (tests[f"{score}_low"] <= tests[score]).all(), score
        assert (tests[score] <= tests[f"{score}_high"]).all(), score
    # A score that ranks no better than chance has the average precision of the fatal share.
    assert (tests.pr_auc > tests.test_prevalence).all()


def test_the_severity_tables_give_each_calibration_score_one_name() -> None:
    # The last test year is scored in both tables, on the same predictions.
    tests = _table("sev_tests")
    assert "calibration_intercept" not in tests.columns
    last = tests[tests.evidence_level.str.startswith("2")].iloc[0]
    scores = _table("sev_rolling_scores").set_index(["subset", "estimator"])
    row = scores.loc[(str(last.test_domain), "model")]
    for column in ("calibration_in_the_large", "calibration_slope"):
        assert np.isclose(last[column], row[column], rtol=1e-6), column


def test_the_severity_contrasts_count_their_support_and_keep_to_what_the_model_can_say() -> None:
    from dgt_stats import severity_model

    contrasts = _table("sev_contrasts")
    one_at_a_time = contrasts[contrasts.base.isin(["interurban", "urban"])]
    # Each row counts the fitted crashes with its changed level, and of those the ones with the
    # reference crash's lighting and time of day.
    assert one_at_a_time.crashes_with_level.notna().all()
    assert (one_at_a_time.crashes_like_scenario <= one_at_a_time.crashes_with_level).all()
    # Heavy rain was hardly ever recorded in the reference crash's light and hours, so the table
    # keeps its row and the model page does not quote it; every example it quotes has far more.
    rows = one_at_a_time[one_at_a_time.base == "interurban"].set_index(["input", "level"])
    rain = rows.loc[("weather", "heavy_rain_snow")]
    assert rain.crashes_like_scenario < 20 <= rain.crashes_with_level
    assert ("weather", "heavy_rain_snow") not in severity_model.WORKED_EXAMPLES
    assert rows.loc[list(severity_model.WORKED_EXAMPLES)].crashes_like_scenario.min() > 50
    # The road users add up in the model, which urban streets reject for heavy vehicles, so no
    # road-user contrast is written from the urban reference crash.
    for name in ("sev_contrasts", "sev_stability"):
        table = _table(name)
        assert table[(table.base == "urban") & (table.input == "users")].empty, name
    # A row for the province compares two provinces, so a model fitted without the crashes of one
    # has none: the two areas hold no such row, and each period those of the three other provinces.
    stability = _table("sev_stability")
    between = (
        stability[stability.input == "province"].groupby(["subset", "base"])["level"].nunique()
    )
    areas = {"Barcelona province", "Girona, Lleida, Tarragona"}
    periods = set(stability.subset) - areas
    assert areas < set(stability.subset) and len(periods) == 2
    assert set(between.index) == {
        (name, base) for name in periods for base in ("interurban", "urban")
    }
    assert set(between) == {3}
    # Every row counts its own subset's crashes with the level, so one that rests on a handful,
    # whose interval the penalty keeps narrow, shows it. The two periods hold every fitted crash
    # once between them, and so do the two areas.
    cell = ["base", "input", "level"]
    whole = contrasts.set_index(cell).crashes_with_level
    for halves in (periods, areas):
        counted = stability[stability.subset.isin(halves)].groupby(cell).crashes_with_level.sum()
        assert {"interurban", "urban", severity_model.AVERAGE_BASE} == set(
            counted.index.get_level_values("base")
        )
        assert (counted == whole.loc[counted.index]).all()
    additive = _table("sev_additivity").set_index(["zone", "vulnerable_user", "units"])
    urban = additive.loc[("urban", True, "any")]
    collisions = additive.loc[("urban", False, "two or more")]
    assert urban.p_value < 0.001 and urban.ratio > collisions.ratio
    # A zone's rows hold each of its fitted crashes once: those with a pedestrian or a rider, and
    # of the others those of one vehicle and those of two or more.
    population = _table("sev_population").set_index(["zone", "province", "period"])
    fitted = population[population.population.str.startswith("fitted")]
    interurban = additive.loc["interurban"]
    assert list(interurban.index) == [(True, "any"), (False, "one"), (False, "two or more")]
    for count in ("crashes", "fatal"):
        rows = interurban[[f"{count}_with_heavy_vehicle", f"{count}_without_heavy_vehicle"]]
        assert rows.to_numpy().sum() == fitted.loc[("interurban roads", "all", "all"), count]
    # The heavy vehicle averaged over every fitted crash, with its interval.
    averages = contrasts[contrasts.base.str.startswith(severity_model.AVERAGE_BASE)]
    averages = averages.set_index("base")
    assert list(averages.index) == [
        severity_model.AVERAGE_BASE,
        *severity_model.AVERAGE_ZONE_BASES.values(),
    ]
    assert (averages.ratio_low < averages.ratio).all() and (
        averages.ratio < averages.ratio_high
    ).all()
    # The whole is the crash-weighted mean of the kinds of road.
    zones = averages.loc[list(severity_model.AVERAGE_ZONE_BASES.values())]
    whole = averages.loc[severity_model.AVERAGE_BASE]
    assert zones.crashes_with_level.sum() == whole.crashes_with_level
    roads = contrasts[(contrasts.base == "interurban") & (contrasts.input == "road")].set_index(
        "level"
    )
    weights = [
        *roads.loc[["urban_street", "through_town"]].crashes_with_level,
        fitted.loc[("interurban roads", "all", "all"), "crashes"],
    ]
    for column in ("probability", "base_probability"):
        assert np.isclose(np.average(zones[column], weights=weights), whole[column], rtol=1e-7)
    # The sensitivity refits start from the published model.
    variants = _table("sev_sensitivity")
    published = variants[variants.variant == "published"].set_index(["base", "input", "level"])
    contrasts = contrasts.set_index(["base", "input", "level"])
    assert np.allclose(published.ratio, contrasts.loc[published.index].ratio, rtol=0, atol=1e-9)
    # Each variant gives the same contrasts and the average over its own crashes; only the one
    # without the surface and the lighting has none of theirs.
    for name, rows in variants.groupby("variant"):
        given = rows.set_index(["base", "input", "level"]).index
        assert given.is_unique and given.difference(published.index).empty, name
        left_out = {changed for _, changed, _ in published.index.difference(given)}
        without = name == severity_model.WITHOUT_SURFACE_AND_LIGHTING
        assert left_out == ({"surface", "lighting"} if without else set()), name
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
    # The table holds the count behind each share, over the crashes with a death or serious injury
    # within 24 hours. Every other crash with a death within 30 days is outside that population.
    severe = late.crashes_fatal_or_serious_24h
    assert (late.of_which_fatal_24h / severe).to_numpy() == pytest.approx(
        late.fatal_share_24h.to_numpy(), rel=1e-5
    )
    assert (late.of_which_fatal_30d / severe).to_numpy() == pytest.approx(
        late.fatal_share_30d.to_numpy(), rel=1e-5
    )
    assert (late.of_which_fatal_24h <= late.of_which_fatal_30d).all()
    assert (late.of_which_fatal_30d <= late.crashes_fatal_30d).all()
    zones = late.loc["zone"]
    everything = late.loc[("all crashes", "all")]
    assert zones.crashes_fatal_30d.sum() == everything.crashes_fatal_30d
    assert zones.of_which_fatal_30d.sum() == everything.of_which_fatal_30d
    assert set(late.years) == {"2016-2023"}


def test_outcome_recording_compares_the_crashes_with_a_death_and_the_others() -> None:
    from dgt_stats import dgt_coding

    # Outside Catalonia: 100 crashes with a death on interurban roads, 2 with the weather "not
    # specified" (999), and 300 others on urban streets, 60 with it. 200 Catalan crashes, recorded
    # in full.
    zones = [1] * 100 + [3] * 300 + [3] * 200
    frame = pd.DataFrame({c: ["1"] * len(zones) for c in dgt_coding.CANDIDATES})
    frame["COD_PROVINCIA"] = [28] * 400 + [8] * 200
    frame["TOTAL_MU30DF"] = [1] * 100 + [0] * 500
    frame["ZONA"] = zones
    frame["CONDICION_METEO"] = [999] * 2 + [1] * 98 + [999] * 60 + [1] * 240 + [1] * 200
    status = dgt_coding.statuses(frame)
    table = dgt_coding.outcome_recording(frame, status)
    rows = table[table.field.eq("CONDICION_METEO")].set_index(["region", "zone"])
    rest = rows.loc[("rest of Spain", "all zones")]
    assert (rest.fatal_crashes, rest.other_crashes) == (100, 300)
    assert rest.unrecorded_share_fatal == pytest.approx(0.02)
    assert rest.unrecorded_share_not_fatal == pytest.approx(0.2)
    assert rest.ratio_fatal_to_not_fatal == pytest.approx(0.1) and bool(rest.outcome_dependent)
    # Within one zone there are no crashes of the other group to compare with.
    assert not bool(rows.loc[("rest of Spain", "urban streets"), "outcome_dependent"])
    assert not bool(rows.loc[("Catalonia", "all zones"), "outcome_dependent"])
    assert dgt_coding.outcome_dependent_fields(table) == ["CONDICION_METEO"]
    assert dgt_coding.outcome_dependent_fields(table, region="Catalonia") == []
    assert dgt_coding.outcome_dependent_fields(table, "urban streets") == []
    # The right-of-way flags count as one field.
    assert set(table.field_group) == {dgt_coding.field_group(c) for c in dgt_coding.CANDIDATES}
    assert dgt_coding.field_group("PRIORI_SEMAFORO") == "PRIORI_*"


def _gap_table(street: tuple, interurban: tuple, overall: tuple) -> pd.DataFrame:
    """One field's rows of the outcome-recording table in the rest of Spain: for each zone, the
    crashes with a death and the others, and the unrecorded share of each."""
    rows = []
    for zone, (fatal, other, a, b) in (
        ("all zones", overall),
        ("urban streets", street),
        ("interurban roads", interurban),
    ):
        rows.append(
            {
                "field": "CONDICION_METEO",
                "region": "rest of Spain",
                "zone": zone,
                "fatal_crashes": fatal,
                "other_crashes": other,
                "unrecorded_share_fatal": a,
                "unrecorded_share_not_fatal": b,
                "ratio_fatal_to_not_fatal": a / b,
            }
        )
    return pd.DataFrame(rows)


def test_a_gap_from_where_crashes_happen_is_told_apart() -> None:
    from dgt_stats import dgt_coding

    overall = (1_000, 100_000, 0.03, 0.09)
    # Deaths more common on interurban roads, recorded more fully, and within each zone the gap
    # less than half as wide: the gap comes from the mix of zones.
    mixed = _gap_table((300, 70_000, 0.10, 0.12), (700, 30_000, 0.010, 0.010), overall)
    assert dgt_coding.zone_mix(mixed, "CONDICION_METEO")
    # The same gap within urban streets: not the mix.
    within = _gap_table((300, 70_000, 0.04, 0.12), (700, 30_000, 0.010, 0.010), overall)
    assert not dgt_coding.zone_mix(within, "CONDICION_METEO")
    # A wide gap on shares below the recording rule's minimum does not count.
    small = _gap_table((300, 70_000, 0.10, 0.12), (700, 30_000, 0.006, 0.002), overall)
    assert dgt_coding.zone_mix(small, "CONDICION_METEO")
    # Interurban crashes recorded less fully: not the mix either.
    fuller_streets = _gap_table((300, 70_000, 0.010, 0.012), (700, 30_000, 0.10, 0.10), overall)
    assert not dgt_coding.zone_mix(fuller_streets, "CONDICION_METEO")
    # Nor when deaths are no more common on interurban roads.
    same_rate = _gap_table((300, 70_000, 0.10, 0.12), (90, 30_000, 0.010, 0.010), overall)
    assert not dgt_coding.zone_mix(same_rate, "CONDICION_METEO")


def test_the_regional_coding_breaks_hold_in_the_audit_tables() -> None:
    from dgt_stats import dgt_coding

    places, falls = _table("dgt_audit_place_coding"), _table("dgt_audit_fall_coding")
    checks = dgt_coding.regional_break_checks(places, falls)
    assert all(checks.values()), [claim for claim, holds in checks.items() if not holds]
    # Each claim stops holding when its records stop showing it: Madrid city giving the
    # urban-motorway zone after 2018 as often as before.
    changed = places.copy()
    late = changed.place.eq("Madrid city") & changed.year.gt(dgt_coding.EARLY_LAST_YEAR)
    changed.loc[late, "zone_4"] = 600
    checks = dgt_coding.regional_break_checks(changed, falls)
    failed = [claim for claim, holds in checks.items() if not holds]
    assert len(failed) == 1 and "urban-motorway zone" in failed[0]
    # A Catalan fall count that no longer matches the Catalan file's.
    unmatched = falls.copy()
    unmatched.loc[unmatched.cat_file_falls.notna().idxmax(), "falls_match"] = False
    assert not all(dgt_coding.regional_break_checks(places, unmatched).values())
    # The Basque Country's records giving the obstacle code in their middle years no more often
    # than in the others.
    flat = places.copy()
    middle = flat.place.eq("Basque Country") & flat.year.between(
        int(places.year.min()) + 1, dgt_coding.BASQUE_OTHER_YEAR - 1
    )
    flat.loc[middle, f"code_{dgt_coding.OBSTACLE_CODE}"] = 60
    checks = dgt_coding.regional_break_checks(flat, falls)
    failed = [claim for claim, holds in checks.items() if not holds]
    assert len(failed) == 1 and "obstacle code" in failed[0]
    # The Basque Country's records giving 'other crash type' to the rest of Spain's share in 2017,
    # the overturn code to as many crashes from 2023 as before, or the fall code to no more crashes
    # from 2022 than before: each stops its own claim, and only it.
    basque = places.place.eq("Basque Country")
    crashes = places.crashes
    rest = places[places.place.eq("rest of Spain")].set_index("year")
    cases = {
        "'other crash type' to more than four times": (
            basque & places.year.eq(2017),
            f"code_{dgt_coding.OTHER_TYPE_CODE}",
            lambda rows: (
                crashes[rows]
                * float(rest.loc[2017, f"code_{dgt_coding.OTHER_TYPE_CODE}"])
                / float(rest.loc[2017, "crashes"])
            ).round(),
        ),
        "the overturn code to more than four times": (
            basque & places.year.gt(dgt_coding.BASQUE_OVERTURN_UNTIL),
            f"code_{dgt_coding.OVERTURN_CODE}",
            lambda rows: (crashes[rows] * 0.07).round(),
        ),
        "the fall code to a fifth more": (
            basque & places.year.ge(dgt_coding.BASQUE_FALL_FROM),
            f"code_{dgt_coding.FALL_CODE}",
            lambda rows: (crashes[rows] * 0.09).round(),
        ),
    }
    for claim, (rows, column, value) in cases.items():
        changed = places.copy()
        changed.loc[rows, column] = value(rows).astype(int)
        failed = [
            text
            for text, holds in dgt_coding.regional_break_checks(changed, falls).items()
            if not holds
        ]
        assert len(failed) == 1 and claim in failed[0], (claim, failed)


def test_the_dgt_artefacts_name_the_outcome_recording_and_the_coding_breaks() -> None:
    from dgt_stats import dgt_coding, dgt_places, features, source_profile

    comparison = _table("source_comparison")
    row = comparison[
        comparison.source.eq("DGT crash microdata")
        & comparison.question.eq("known recording artefacts")
    ]
    assert len(row) == 1
    answer = str(row.answer.iloc[0])
    # The committed table says what the audit tables measure now.
    assert answer == source_profile._dgt_artefacts()
    dependent = dgt_coding.outcome_dependent_fields(_table("dgt_audit_outcome_recording"))
    assert 0 < len(dependent) < 10
    assert f"; {source_profile.NUMBER_WORDS[len(dependent)]} fields have an unrecorded share" in (
        answer
    )
    for name in ("dgt_audit_outcome_recording", "dgt_audit_place_coding", "dgt_audit_fall_coding"):
        assert f"`{name}`" in answer, name
    assert "the Catalan provinces code falls as overturns" in answer
    # It opens with what moves a count: the towns the records cover, with every region and year of
    # the rule, and the cities whose people admitted step down, each with the table behind it.
    moves = dgt_places.region_moves(_table("dgt_audit_town_coverage"))
    steps = dgt_places.admission_steps(_table("dgt_audit_town_admissions"))
    covered, admitted = answer.split("; ")[:2]
    assert covered.startswith("the towns whose crashes the records cover change from year to year")
    assert admitted.startswith(
        "the people admitted to hospital per crash fall by more than a third"
    )
    assert "`dgt_audit_town_coverage`" in covered and "`dgt_audit_town_admissions`" in admitted
    for clause, rows, place in ((covered, moves, "community"), (admitted, steps, "name")):
        for name, part in rows.groupby(place):
            years = source_profile._join_words([str(year) for year in sorted(set(part.year))])
            assert f"{name} ({years})" in clause, name
        assert clause.count(" (2") == rows[place].nunique() > 1, clause
    # The visibility's code for a value not known, the lighting codes that change places and the
    # scan of every code are named, and part of the Basque fall is said to be in its recording.
    assert (
        "in 2021, 2023, 2024 and 2025 the Catalan provinces give a visibility they do not know as "
        "not specified or as limited by other restrictions, and none as unknown" in answer
    )
    assert "from April 2017 its records give lit streets at night the code for unlit ones" in answer
    assert (
        "(`dgt_audit_code_jumps` lists the changes of at least 20 points and 150 crashes from one "
        "year to the next)" in answer
    )
    assert (
        "the Basque records hold far fewer crashes in towns in 2025, part of the fall in their "
        "recording, which is not read as a change in safety" in answer
    )
    # The years the last records' crashes on urban crossings are read against are named.
    falls = dgt_coding.urban_crossing_falls(_table("dgt_audit_recodings")).set_index("year")
    against = source_profile._in_years(pd.Series(falls.reference.iloc[-1]))
    assert falls.flagged.iloc[-1] and against == "2020, 2021, 2022, 2023 and 2024"
    assert (
        f"code far fewer crashes on numbered roads as on urban crossings than in {against}, name no "
        "road for more of their interurban crashes" in answer
    )
    assert "caveated" not in answer
    # The Basque Country's middle years differ from both sides, and the city-years that fill a
    # field in according to the outcome are named.
    assert "collisions with an obstacle where their other years code run-offs" in answer
    assert (
        f"crashes as other crash types until {dgt_coding.BASQUE_OTHER_YEAR} (most in "
        f"{dgt_coding.BASQUE_OTHER_YEAR}) and as overturns until {dgt_coding.BASQUE_OVERTURN_UNTIL}"
        f", more crashes as falls from {dgt_coding.BASQUE_FALL_FROM}"
    ) in answer
    assert "`q3_city_year_recording`" in answer
    city_years = _table("q3_city_year_recording")
    assert features.city_years_in_text(city_years, with_fields=False) in answer
    # The row names every set of records whose fields the association analysis leaves unread
    # because they are filled in according to the outcome, not only the city-years: the Catalan
    # provinces' lighting, road surface and alignment, and Barcelona city's crash type.
    assert (
        "the Catalan provinces' records fill the lighting, road surface and alignment in "
        "according to the outcome, and Barcelona city's records the crash type, so the "
        "association analysis leaves those fields unread there"
    ) in answer
    for name in ("`q3_outcome_recording`", "`q3_crash_type_recording`"):
        assert name in answer, name
    checks = source_profile._outcome_filled(
        _table("q3_outcome_recording"), _table("q3_crash_type_recording")
    )
    assert len(checks) == 4 and all(checks.values()), checks
    # So are the codings of the vehicle count, the junction and the hour.
    counted, cities = _table("dgt_audit_detectors"), _table("q3_city_junction_hour")
    counted = counted[counted.pedestrians_among_vehicles]
    assert set(counted.province) == set(dgt_coding.CATALAN_PROVINCES)
    assert counted.year.nunique() == 1
    jumps, filled = (
        source_profile.NUMBER_WORDS[cities.city[cities[rule]].nunique()]
        for rule in ("junction_jump", "hour_filled")
    )
    assert (
        f"the Catalan provinces' records of {counted.year.iloc[0]} count the pedestrians struck "
        "among the vehicles, so it leaves the vehicle count of those crashes unread "
        "(`dgt_audit_detectors`); the share of crashes at a junction jumps from one year to the "
        f"next in the records of {jumps} cities, and those of {filled} cities give hour 0 to "
        "crashes coded in daylight (`q3_city_junction_hour`)"
    ) in answer


def test_a_coding_the_tables_no_longer_show_stops_the_source_comparison(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dgt_stats import source_profile

    read = source_profile._table

    def without_hours(name: str) -> pd.DataFrame | None:
        table = read(name)
        return table.assign(hour_filled=False) if name == "q3_city_junction_hour" else table

    monkeypatch.setattr(source_profile, "_table", without_hours)
    with pytest.raises(ValueError, match="the vehicle count, the junction and the hour no longer"):
        source_profile._dgt_artefacts()
