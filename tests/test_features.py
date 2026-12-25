"""The model frame's corrections to DGT's coding: the inverted junction flag read the other way
round, the Catalan urban streets coded "other" in 2024 read as urban streets, the fields the
Catalan records fill in according to the outcome not read there, nor the vehicle count where it
holds the pedestrians struck, and the marks on two codings of single cities."""

import numpy as np
import pandas as pd
import pytest

from dgt_stats import codes, features
from dgt_stats.paths import DGT_PROCESSED_CRASHES, TABLES_DIR
from dgt_stats.site import severity as severity_page


def _crashes() -> pd.DataFrame:
    """Two province-years: province 8 in 2023 with the flag the wrong way round (its crashes
    flagged away from a junction carry a junction type and right-of-way flags, those flagged at
    one carry neither), and province 28 in 2023 coded as DGT does everywhere else."""
    rows = [
        # province, NUDO, NUDO_INFO, PRIORI_NORMA
        (8, 1, 999, 999),  # flagged at a junction, nothing recorded: away from one
        (8, 1, 999, 999),
        (8, 2, 4, 1),  # flagged away, junction type and right of way: at a junction
        (8, 2, 2, 0),
        (8, 2, np.nan, 1),  # flagged away, no type but right of way: at a junction
        (28, 1, 4, 1),
        (28, 1, 999, 0),  # at a junction with no type
        (28, 2, np.nan, 999),
        (28, 2, 4, 999),  # away from a junction with a type: rare, not an inversion
        (28, 2, np.nan, 999),
    ]
    frame = pd.DataFrame(rows, columns=["COD_PROVINCIA", "NUDO", "NUDO_INFO", "PRIORI_NORMA"])
    frame["ANYO"] = 2023
    frame[features.MUNICIPALITY] = "00000"
    for column in features.RECORDING_OUTCOME:
        frame[column] = 0
    for column in codes.PRIORI_COLUMNS[1:]:
        frame[column] = frame.PRIORI_NORMA
    return frame.astype({"NUDO": "Int16", "NUDO_INFO": "Int16", "COD_PROVINCIA": "Int16"})


def test_the_inverted_province_years_are_found_from_the_junction_type() -> None:
    crashes = _crashes()
    inverted = features.inverted_junction_rows(crashes)
    assert list(inverted) == [True] * 5 + [False] * 5


def test_each_treatment_reads_the_inverted_flag_as_documented() -> None:
    crashes = _crashes()

    def read(treatment: str) -> list:
        return [None if pd.isna(v) else int(v) for v in features.junction_codes(crashes, treatment)]

    published = [1, 1, 2, 2, 2, 1, 1, 2, 2, 2]
    assert read("as published") == published
    # The flag the other way round in province 8 only.
    assert read("flip") == [2, 2, 1, 1, 1] + published[5:]
    with pytest.raises(ValueError):
        features.junction_codes(crashes, "something else")


def test_the_model_frame_reads_the_corrected_flag() -> None:
    crashes = _crashes()
    for column in ("ZONA", "TIPO_VIA", "TIPO_ACCIDENTE", "CONDICION_ILUMINACION"):
        crashes[column] = 1
    crashes["CONDICION_METEO"], crashes["CONDICION_FIRME"] = 1, 1
    crashes["TRAZADO_PLANTA"], crashes["TOTAL_VEHICULOS"] = 1, 2
    crashes["HORA"], crashes["hour_band"], crashes["weekend"] = 12, "10-13", False
    crashes["fatal"], crashes["serious"] = False, False
    frame = features.model_frame(crashes)
    assert list(frame.junction[:5]) == ["not at a junction"] * 2 + ["at a junction"] * 3
    assert list(frame.junction[5:]) == ["at a junction"] * 2 + ["not at a junction"] * 3
    assert frame.attrs["junction_inverted"] == [(8, 2023)]
    published = features.model_frame(crashes, junction="as published")
    assert list(published.junction[:2]) == ["at a junction"] * 2


def _plain_crashes(provinces: list[int], year: int = 2024) -> pd.DataFrame:
    """One crash per province, every field at an ordinary recorded value: an interurban crash on a
    conventional road at 23:00, in the dark without street lighting, in rain on a wet surface, in
    a curve."""
    n = len(provinces)
    frame = pd.DataFrame(
        {
            "ANYO": [year] * n,
            "COD_PROVINCIA": provinces,
            features.MUNICIPALITY: ["00000"] * n,
            "fatal": [False] * n,
            "serious": [False] * n,
            "ZONA": [1] * n,
            "TIPO_VIA": [6] * n,
            "TIPO_ACCIDENTE": [2] * n,
            "NUDO": [2] * n,
            "NUDO_INFO": [pd.NA] * n,
            "CONDICION_ILUMINACION": [5] * n,
            "CONDICION_METEO": [3] * n,
            "CONDICION_FIRME": [3] * n,
            "TRAZADO_PLANTA": [2] * n,
            "HORA": [23] * n,
            "hour_band": ["20-23"] * n,
            "weekend": [False] * n,
            "TOTAL_VEHICULOS": [2] * n,
            "TOTAL_MU24H": [0] * n,
            "TOTAL_HG24H": [0] * n,
        }
    )
    for column in codes.PRIORI_COLUMNS:
        frame[column] = pd.array([pd.NA] * n, dtype="Int16")
    return frame.astype({"NUDO": "Int16", "NUDO_INFO": "Int16", "COD_PROVINCIA": "Int16"})


def test_the_catalan_records_fields_filled_in_with_the_outcome_are_not_read() -> None:
    crashes = _plain_crashes([8, 17, 25, 43, 28, 46])
    frame = features.model_frame(crashes)
    catalan = frame.province.isin(features.CATALAN_PROVINCES)
    assert list(catalan) == [True] * 4 + [False] * 2
    # The fields filled in according to the outcome, and the weather besides.
    assert set(features.OUTCOME_FILLED_FIELDS) == {"lighting", "surface", "alignment"}
    assert set(features.NOT_READ_FIELDS) == {*features.OUTCOME_FILLED_FIELDS, "weather"}
    for name in features.NOT_READ_FIELDS:
        assert (frame.loc[catalan, name] == features.NOT_READ).all(), name
    assert list(frame.lighting[~catalan]) == ["dark, no lighting"] * 2
    assert list(frame.weather[~catalan]) == ["rain"] * 2
    assert list(frame.surface[~catalan]) == ["wet"] * 2
    assert list(frame.alignment[~catalan]) == ["curve"] * 2
    # The other predictors are read in every province, and the level is a nuisance level.
    assert (frame.zone == "interurban road").all() and (frame.road == "conventional").all()
    assert (frame.hour_band == "20-23").all()
    assert features.is_nuisance(features.NOT_READ)
    assert frame.attrs["not_read"] == features.NOT_READ_FIELDS
    # Read as recorded, for comparison only; no other field can be left unread.
    recorded = features.model_frame(crashes, not_read=())
    assert list(recorded.weather) == ["rain"] * 6 and list(recorded.alignment) == ["curve"] * 6
    assert list(recorded.lighting) == ["dark, no lighting"] * 6
    with pytest.raises(ValueError):
        features.model_frame(crashes, not_read=("zone",))
    # The fields named in running text, as the specification labels give them.
    assert features.labels_in_text(features.NOT_READ_FIELDS) == (
        "lighting, weather, road surface and alignment"
    )
    assert features.labels_in_text(("surface",)) == "road surface"


def test_streets_coded_other_are_read_as_urban_streets() -> None:
    # Province 8 codes its 2024 street crashes 14, "other"; province 28 codes most of its own 9.
    crashes = _plain_crashes([8, 8, 8, 8, 28, 28, 28, 28])
    crashes["ZONA"] = [3, 3, 3, 1, 3, 3, 3, 3]
    crashes["TIPO_VIA"] = [14, 14, 14, 14, 9, 9, 9, 14]
    crashes["TRAZADO_PLANTA"] = [998, 998, 998, 2, 998, 998, 998, 998]
    recoded = features.streets_coded_other(crashes)
    assert list(recoded) == [True] * 3 + [False] * 5
    assert list(features.road_codes(crashes)) == [9, 9, 9, 14, 9, 9, 9, 14]
    frame = features.model_frame(crashes)
    assert list(frame.road) == ["urban street"] * 3 + ["other road"] + ["urban street"] * 3 + [
        "other road"
    ]
    assert frame.attrs["streets_recoded"] == [(8, 2024)]
    assert frame.attrs["streets_recoded_crashes"] == 3
    table = features.road_coding_table(crashes).set_index("region")
    catalonia, rest = table.loc["Catalonia"], table.loc["rest of Spain"]
    assert catalonia.street_crashes == 3 and catalonia.street_coded_other == 3
    assert catalonia.recoded == 3 and catalonia.recoded_province_years == 1
    assert rest.street_coded_urban_street == 3 and rest.recoded == 0


def test_the_recording_table_counts_each_group() -> None:
    crashes = _plain_crashes([8, 8, 8, 28, 28])
    crashes["TOTAL_MU24H"] = [1, 0, 0, 0, 0]
    crashes["TOTAL_HG24H"] = [0, 0, 0, 2, 0]
    crashes["ZONA"] = [1, 1, 3, 1, 1]
    crashes["TRAZADO_PLANTA"] = [1, 4, 998, 4, 2]
    crashes["CONDICION_FIRME"] = [1, 3, 3, 3, 1]
    crashes["CONDICION_METEO"] = [4, 3, 1, 3, 1]
    crashes["HORA"] = pd.array([3, 1, 12, 4, pd.NA], dtype="Int16")
    crashes["CONDICION_ILUMINACION"] = [1, 4, 1, 5, 1]
    table = features.outcome_recording_table(crashes).set_index("province")
    barcelona, madrid = table.loc[8], table.loc[28]
    assert bool(barcelona.catalan) and not bool(madrid.catalan)
    assert barcelona.severe_crashes == 1 and barcelona.other_crashes == 2
    # Alignment applies off urban streets only.
    assert barcelona.other_off_street == 1 and barcelona.other_off_street_alignment_unknown == 1
    assert barcelona.severe_off_street == 1 and barcelona.severe_off_street_alignment_unknown == 0
    # The severe Catalan crash in heavy rain is coded on a dry surface.
    assert barcelona.severe_rain == 1 and barcelona.severe_rain_dry == 1
    assert barcelona.severe_rain_wet == 0 and barcelona.other_rain_wet == 1
    assert madrid.severe_crashes == 1 and madrid.severe_rain_wet == 1
    assert madrid.other_rain == 0 and madrid.other_off_street == 1
    # Between 01:00 and 04:59 the severe Catalan crash is coded in daylight; a crash at noon, or
    # with no hour, is not counted.
    assert barcelona.severe_dark_hours == 1 and barcelona.severe_dark_hours_daylight == 1
    assert barcelona.other_dark_hours == 1 and barcelona.other_dark_hours_daylight == 0
    assert madrid.severe_dark_hours == 1 and madrid.severe_dark_hours_daylight == 0
    assert madrid.other_dark_hours == 0 and madrid.other_dark_hours_daylight == 0


def test_the_coding_table_counts_the_record_crash_by_crash() -> None:
    table = features.junction_coding_table(_crashes()).set_index("region")
    catalonia, rest = table.loc["Catalonia"], table.loc["rest of Spain"]
    assert catalonia.inverted_province_years == 1 and rest.inverted_province_years == 0
    assert catalonia.flagged_at == 2 and catalonia.flagged_at_with_junction_fields == 0
    assert catalonia.flagged_away_with_junction_type == 2
    assert catalonia.flagged_away_with_junction_fields == 3
    assert catalonia.at_junction == 3 and catalonia.at_junction_with_junction_fields == 3
    assert catalonia.away_with_junction_fields == 0 and catalonia.recoded == 5
    assert rest.recoded == 0 and rest.at_junction == rest.flagged_at == 2


# ----------------------------------------------------------------------------- on the data
def _processed(columns: list[str]) -> pd.DataFrame:
    if not DGT_PROCESSED_CRASHES.exists():
        pytest.skip("run `python scripts/build_tables.py` first (processed crashes missing)")
    return pd.read_parquet(DGT_PROCESSED_CRASHES, columns=columns)


def test_the_features_find_the_province_years_the_audit_flags() -> None:
    path = TABLES_DIR / "dgt_audit_junction_coding.csv"
    if not path.exists():
        pytest.skip("run `python scripts/microdata.py analyse` first")
    audit = pd.read_csv(path)
    flagged = audit[audit.junction_flag_inverted.astype(bool)]
    crashes = _processed(["ANYO", "COD_PROVINCIA", "NUDO", "NUDO_INFO"])
    inverted = features.inverted_junction_rows(crashes)
    found = crashes.loc[inverted, ["COD_PROVINCIA", "ANYO"]].drop_duplicates()
    assert set(zip(found.COD_PROVINCIA.astype(int), found.ANYO.astype(int))) == set(
        zip(flagged.province, flagged.year)
    )
    assert int(inverted.sum()) == int(flagged.crashes.sum())


def test_corrected_catalan_junction_shares_are_in_line_with_earlier_years_and_spain() -> None:
    crashes = _processed(features.JUNCTION_COLUMNS)
    table = features.junction_coding_table(crashes).set_index(["region", "year"])
    catalonia, rest = table.loc["Catalonia"], table.loc["rest of Spain"]
    inverted = catalonia[catalonia.inverted_province_years > 0].index
    before = catalonia[catalonia.index < inverted.min()]
    assert list(inverted) == [2023, 2024, 2025]
    # As published the Catalan share at a junction jumps; corrected it lies among the earlier
    # years' shares and close to the rest of Spain's in the same years.
    assert (catalonia.loc[inverted].share_flagged_at > before.share_flagged_at.max() + 0.15).all()
    low, high = before.share_at_junction.min(), before.share_at_junction.max()
    assert catalonia.loc[inverted].share_at_junction.between(low, high).all()
    assert (
        catalonia.loc[inverted].share_at_junction - rest.loc[inverted].share_at_junction
    ).abs().max() < 0.02
    # Crash by crash, the corrected flag agrees with the rest of the record as in earlier years:
    # crashes it places at a junction carry a junction type or right-of-way flag, those away do not.
    corrected = catalonia.loc[inverted]
    assert (corrected.at_junction_with_junction_fields / corrected.at_junction > 0.99).all()
    assert (corrected.away_with_junction_fields / corrected.away_from_junction < 0.001).all()
    assert (corrected.flagged_at_with_junction_fields / corrected.flagged_at < 0.001).all()
    # Only the inverted province-years are recoded.
    assert int(table.recoded.sum()) == int(corrected.crashes.sum())


def test_corrected_catalan_severe_crashes_at_a_junction_match_the_catalan_file() -> None:
    """The Servei Català de Trànsit's file holds the same crashes with a death or serious injury
    within 24 hours. Corrected, DGT's count of those at a junction in 2023 matches the Catalan
    file's crashes within or near a junction, as in 2016-2020 and 2022, within 1% of the year's
    crashes (the audit's tolerance)."""
    from dgt_stats import dgt_coding

    path = TABLES_DIR / "dgt_audit_junction_coding.csv"
    if not path.exists():
        pytest.skip("run `python scripts/microdata.py analyse` first")
    audit = pd.read_csv(path)
    crashes = _processed(features.MODEL_COLUMNS)
    assert set(features.RECORDING_OUTCOME) <= set(features.MODEL_COLUMNS)
    corrected = features.junction_codes(crashes)
    severe = (crashes.TOTAL_MU24H.fillna(0) + crashes.TOTAL_HG24H.fillna(0)) > 0
    catalan = crashes.COD_PROVINCIA.astype(str).isin(features.CATALAN_PROVINCES)
    years = sorted(set(audit[audit.junction_flag_inverted.astype(bool)].year))
    compared = dgt_coding.catalan_junction_years(audit).set_index("year")
    checked = 0
    for year in years:
        if year not in compared.index or pd.isna(compared.loc[year, "cat_file_severe_crashes"]):
            continue
        rows = catalan & severe & crashes.ANYO.eq(year)
        at = int(corrected[rows].eq(1).sum())
        row = compared.loc[year]
        within_or_near = row.cat_file_within_junction + row.cat_file_near_junction
        assert abs(at - within_or_near) <= dgt_coding.MATCH_TOLERANCE * row.severe_crashes
        checked += 1
    assert checked >= 1


def test_the_streets_read_as_urban_are_the_catalan_ones_of_2024() -> None:
    crashes = _processed(["ANYO", "COD_PROVINCIA", "ZONA", "TIPO_VIA"])
    recoded = features.streets_coded_other(crashes)
    found = crashes.loc[recoded, ["COD_PROVINCIA", "ANYO"]].drop_duplicates()
    assert set(zip(found.COD_PROVINCIA.astype(int), found.ANYO.astype(int))) == {
        (int(province), 2024) for province in features.CATALAN_PROVINCES
    }
    table = features.road_coding_table(crashes).set_index(["region", "year"])
    catalonia = table.loc["Catalonia"]
    # Every Catalan street crash of 2024 is coded "other"; the year before, every one was a street,
    # and in 2025 nearly every one is a street again, which the rule leaves as published.
    assert catalonia.loc[2024, "recoded"] == catalonia.loc[2024, "street_crashes"] > 10_000
    assert catalonia.loc[2024, "street_coded_urban_street"] == 0
    assert catalonia.loc[2023, "street_coded_urban_street"] == catalonia.loc[2023, "street_crashes"]
    assert catalonia.loc[2025, "recoded"] == 0
    assert (
        catalonia.loc[2025, "street_coded_urban_street"]
        > 0.99 * catalonia.loc[2025, "street_crashes"]
    )
    assert table.loc["rest of Spain"].recoded.sum() == 0


def test_the_rondes_read_as_interurban_are_barcelonas_of_2025() -> None:
    """Barcelona's rondes are coded as interurban roads in every crash of 2016-2024 inside the city
    (and all but two outside it), and in 2025 as urban crossings inside the city and, on nearly
    half the crashes outside it, as urban motorways or urban crossings; the model reads the named
    ones of 2025 in an urban zone as on interurban roads, in the city and outside it, and no other
    crash's zone."""
    crashes = _processed(["ANYO", "COD_MUNICIPIO", "CARRETERA", "ZONA"])
    published = pd.to_numeric(crashes.ZONA, errors="coerce")
    read = features.zone_codes(crashes)
    changed = read.ne(published.astype("Int64")).fillna(False).astype(bool)
    assert sorted(crashes.ANYO[changed].unique()) == [2025]
    assert crashes.CARRETERA[changed].str.match(r"B-(?:10|20)").all()
    assert set(published[changed]) == {2, 4} and set(read[changed]) == {1}
    city = crashes.COD_MUNICIPIO[changed].eq("08019")
    assert int(city.sum()) == 276 and int((~city).sum()) == 96
    assert set(published[changed][~city.to_numpy()]) == {2, 4}
    # The two crashes outside the city coded as urban before 2025 stand as published.
    rondes = crashes.CARRETERA.astype("string").str.match(r"B-(?:10|20)\b").fillna(False)
    earlier = rondes & crashes.ANYO.lt(2025) & published.isin([2, 4])
    assert int(earlier.sum()) == 2 and not changed[earlier].any()


def test_the_placeholder_records_left_out_are_the_catalan_ones_of_2025() -> None:
    columns = [
        "ANYO",
        "COD_PROVINCIA",
        "CONDICION_ILUMINACION",
        "CONDICION_METEO",
        "CONDICION_FIRME",
        "TOTAL_MU24H",
        "TOTAL_MU30DF",
    ]
    crashes = _processed(columns)
    kept = features.model_crashes(crashes)
    assert kept.attrs["placeholder_records"] == len(crashes) - len(kept) == 14
    gone = crashes.drop(index=kept.index)
    assert set(gone.ANYO) == {2025}
    assert set(gone.COD_PROVINCIA.astype(int)) <= {8, 17, 25, 43}
    assert (gone.TOTAL_MU30DF == 1).all() and (gone.TOTAL_MU24H == 0).all()


def _recording_table() -> pd.DataFrame:
    crashes = _processed(
        [
            "COD_PROVINCIA",
            "TRAZADO_PLANTA",
            "CONDICION_FIRME",
            "CONDICION_METEO",
            "CONDICION_ILUMINACION",
            features.HOUR,
            *features.RECORDING_OUTCOME,
        ]
    )
    return features.outcome_recording_table(crashes)


def test_the_catalan_records_fill_alignment_and_surface_in_with_the_outcome() -> None:
    table = _recording_table()
    shares = table.assign(
        unknown_other=table.other_off_street_alignment_unknown / table.other_off_street,
        unknown_severe=table.severe_off_street_alignment_unknown / table.severe_off_street,
        dry_in_rain_severe=table.severe_rain_dry / table.severe_rain,
        dry_in_rain_other=table.other_rain_dry / table.other_rain,
    )
    catalan, others = shares[shares.catalan], shares[~shares.catalan]
    # Alignment is unknown for nearly every Catalan crash without a death or a hospital admission
    # within 24 hours and for a minority of those with one; no other province's records do this.
    assert {str(p) for p in shares[shares.unknown_other > 0.5].province} == set(
        features.CATALAN_PROVINCES
    )
    assert (catalan.unknown_other > 0.99).all() and (catalan.unknown_severe < 0.4).all()
    # In rain, most Catalan crashes with such an outcome are coded on a dry surface, few others
    # are, and in no other province with enough of them are many.
    assert (catalan.dry_in_rain_severe > 0.5).all() and (catalan.dry_in_rain_other < 0.1).all()
    assert (others[others.severe_rain >= 10].dry_in_rain_severe < 0.2).all()


def test_the_catalan_records_code_crashes_with_the_outcome_in_daylight_at_night() -> None:
    table = _recording_table()
    shares = table.assign(
        daylight_severe=table.severe_dark_hours_daylight / table.severe_dark_hours,
        daylight_other=table.other_dark_hours_daylight / table.other_dark_hours,
    )
    catalan = shares[shares.catalan]
    pooled = catalan.sum(numeric_only=True)
    rest = shares[~shares.catalan].sum(numeric_only=True)

    def daylight(counts: pd.Series, group: str) -> float:
        return counts[f"{group}_dark_hours_daylight"] / counts[f"{group}_dark_hours"]

    # Between 01:00 and 04:59, dark all year, each Catalan province codes its crashes with a death
    # or a hospital admission within 24 hours in daylight more often than its other crashes, and
    # together several times as often; elsewhere both are rare, the first rarer.
    assert (catalan.daylight_severe > catalan.daylight_other).all()
    assert daylight(pooled, "severe") > 2 * daylight(pooled, "other")
    assert daylight(rest, "severe") < daylight(rest, "other") < 0.05
    # No other province with enough such crashes at those hours codes them in daylight more often
    # by more than a percentage point (two do by less, since 2025 joined the pooled years).
    enough = shares[shares.severe_dark_hours >= 50]
    gap = enough.daylight_severe - enough.daylight_other
    assert {str(p) for p in enough[gap > severity_page.DAYLIGHT_GAP].province} == set(
        features.CATALAN_PROVINCES
    )
    assert severity_page.DAYLIGHT_GAP == 0.01


def test_barcelona_city_records_give_no_crash_type_the_model_reads() -> None:
    # Barcelona city's records give the crash type according to the outcome; the rest of the
    # province, the other Catalan provinces and Madrid city are read as recorded.
    crashes = _plain_crashes([8, 8, 17, 28])
    crashes[features.MUNICIPALITY] = [features.BARCELONA_CITY, "08015", "17079", "28079"]
    frame = features.model_frame(crashes)
    assert list(frame.crash_type) == [features.NOT_READ] + ["side or front-side collision"] * 3
    assert list(frame.municipality) == [features.BARCELONA_CITY, "08015", "17079", "28079"]
    assert frame.attrs["city_not_read_crashes"] == 1
    assert features.CITY_NOT_READ_FIELDS == ("crash_type",)
    assert features.NOT_READ in features.levels("crash_type")
    # The city's other fields are read like every Catalan record's: only the four fields are not.
    assert frame.zone.iloc[0] == "interurban road" and frame.lighting.iloc[0] == features.NOT_READ
    recorded = features.model_frame(crashes, city_not_read=())
    assert list(recorded.crash_type) == ["side or front-side collision"] * 4
    with pytest.raises(ValueError):
        features.model_frame(crashes, city_not_read=("zone",))


def _cell(
    province: int,
    municipality: str,
    zone: int,
    severe: int,
    other: int,
    unknown_other: int,
    unknown_severe: int = 0,
) -> pd.DataFrame:
    """One municipality-year-zone cell of 2023: ``severe`` crashes with a hospital admission within
    24 hours and ``other`` without, the first ``unknown_severe`` and ``unknown_other`` of each with
    the weather "unknown" (7), the rest clear."""
    crashes = _plain_crashes([province] * (severe + other), year=2023)
    crashes[features.MUNICIPALITY] = municipality
    crashes["ZONA"] = zone
    crashes["TOTAL_HG24H"] = [1] * severe + [0] * other
    crashes["CONDICION_METEO"] = (
        [7] * unknown_severe
        + [1] * (severe - unknown_severe)
        + [7] * unknown_other
        + [1] * (other - unknown_other)
    )
    return crashes


def _city_year_crashes() -> pd.DataFrame:
    """Five cells: a city's streets that leave the weather unrecorded for the crashes without the
    outcome only (A); the same city's interurban crashes, too few with the outcome to judge (B);
    another city's streets doing the same on too few crashes (C); a Catalan city's streets doing
    the same (D); and a city whose streets leave the weather unrecorded for every crash, with the
    outcome or without (E)."""
    cells = [
        _cell(20, "20069", 3, severe=40, other=200, unknown_other=200),
        _cell(20, "20069", 1, severe=10, other=30, unknown_other=30),
        _cell(28, "28079", 3, severe=40, other=200, unknown_other=100),
        _cell(8, "08019", 3, severe=40, other=200, unknown_other=200),
        _cell(48, "48020", 3, severe=40, other=200, unknown_other=200, unknown_severe=40),
    ]
    return pd.concat(cells, ignore_index=True)


def test_the_city_year_rule_finds_the_cells_that_fill_a_field_in_with_the_outcome() -> None:
    crashes = _city_year_crashes()
    table = features.city_year_recording_table(crashes)
    # Only the cells outside Catalonia with enough crashes with the outcome are judged.
    assert set(zip(table.municipality, table.zone)) == {
        ("20069", "street"),
        ("28079", "street"),
        ("48020", "street"),
    }
    weather = table[table.field == "weather"].set_index("municipality")
    assert weather.loc["20069"].unrecorded_share_other == 1.0
    assert weather.loc["20069"].unrecorded_share_severe == 0.0
    # The rule: outcome-dependent in A and C, not in E, where every crash leaves it unrecorded.
    assert list(weather.outcome_dependent) == [True, True, False]
    # Left unread only where enough crashes leave the field unrecorded.
    assert weather.loc["20069"].unrecorded >= features.MIN_CELL_UNRECORDED
    assert weather.loc["28079"].unrecorded < features.MIN_CELL_UNRECORDED
    assert list(weather.not_read) == [True, False, False]
    assert not table[table.field != "weather"].not_read.any()
    assert weather.loc["20069"].city == features.CITY_NAMES["20069"]
    assert (
        features.city_years_in_text(table) == "Donostia/San Sebastián's records of 2023 (weather)"
    )


def test_a_gap_that_could_be_chance_leaves_the_field_read() -> None:
    from scipy import stats

    # Two street cells that pass the rule's factor with enough crashes unrecorded: a city whose
    # crashes without the outcome all leave the weather unrecorded and those with one never do,
    # and another whose shares, 10% of 40 against 20% of 1,000, are a factor apart by a gap that
    # sampling alone gives often in a cell of 40 such crashes.
    crashes = pd.concat(
        [
            _cell(20, "20069", 3, severe=40, other=200, unknown_other=200),
            _cell(29, "29067", 3, severe=40, other=1000, unknown_other=200, unknown_severe=4),
        ],
        ignore_index=True,
    )
    table = features.city_year_recording_table(crashes)
    weather = table[table.field == "weather"].set_index("municipality")
    assert weather.outcome_dependent.all()
    assert (weather.unrecorded >= features.MIN_CELL_UNRECORDED).all()
    # The p-value is Fisher's exact test of the two shares, two-sided.
    expected = stats.fisher_exact([[4, 36], [200, 800]]).pvalue
    assert weather.loc["29067"].p_value == pytest.approx(expected)
    assert weather.loc["29067"].p_value > features.CELL_ALPHA
    assert weather.loc["20069"].p_value < features.CELL_ALPHA
    # Only the cell whose gap is too large to be chance is left unread, and only it is named.
    assert list(weather.not_read) == [True, False]
    assert features.city_years_in_text(table) == (
        "Donostia/San Sebastián's records of 2023 (weather)"
    )
    frame = features.model_frame(crashes)
    assert frame.attrs["city_years_not_read"] == {"weather": 240}
    assert not (frame.weather[crashes.COD_PROVINCIA == 29] == features.NOT_READ_CITY_YEAR).any()


def test_the_test_is_corrected_for_every_cell_the_rule_could_name() -> None:
    from scipy import stats

    # Three street cells with enough crashes unrecorded: one whose crashes without the outcome all
    # leave the weather unrecorded (A), one with a smaller gap whose p-value is below the level
    # uncorrected (B), and one that leaves it unrecorded for every crash (C), which fails the
    # factor but is one of the cells the rule could name, so the correction counts it.
    a = _cell(20, "20069", 3, severe=40, other=200, unknown_other=200)
    b = _cell(29, "29067", 3, severe=40, other=1000, unknown_other=290, unknown_severe=4)
    c = _cell(48, "48020", 3, severe=40, other=200, unknown_other=200, unknown_severe=40)
    table = features.city_year_recording_table(pd.concat([a, b, c], ignore_index=True))
    assert int(features.cell_tested(table).sum()) == 3
    weather = table[table.field == "weather"].set_index("municipality")
    raw = stats.fisher_exact([[4, 36], [290, 710]]).pvalue
    assert weather.loc["29067"].p_value == pytest.approx(raw)
    assert raw < features.CELL_ALPHA
    # Holm's method: the second smallest of the three p-values times two, at least the first's
    # corrected value, and above the level.
    corrected = max(2 * raw, 3 * float(weather.loc["20069"].p_value))
    assert weather.loc["29067"].p_holm == pytest.approx(corrected)
    assert corrected >= features.CELL_ALPHA
    assert weather.loc["29067"].outcome_dependent and not weather.loc["29067"].not_read
    assert weather.loc["20069"].not_read and not weather.loc["48020"].outcome_dependent
    # A row the rule could not name has no corrected p-value and is never left unread.
    untested = table[~features.cell_tested(table)]
    assert untested.p_holm.isna().all() and not untested.not_read.any()
    # Without the third cell the correction allows for two, and B's field is left unread.
    two = features.city_year_recording_table(pd.concat([a, b], ignore_index=True))
    assert bool(two[(two.field == "weather") & (two.municipality == "29067")].not_read.iloc[0])


def test_the_model_frame_leaves_those_fields_unread_in_every_crash_of_the_cell() -> None:
    crashes = _city_year_crashes()
    frame = features.model_frame(crashes)
    in_a = (frame.municipality == "20069") & (crashes.ZONA == 3)
    # Every crash of the cell, with the outcome or without, takes the level; nothing else does.
    assert (frame.weather[in_a] == features.NOT_READ_CITY_YEAR).all()
    assert not (frame.weather[~in_a] == features.NOT_READ_CITY_YEAR).any()
    assert (frame.surface[in_a] == "wet").all() and (frame.lighting[in_a] != "not read").all()
    assert frame.attrs["city_years_not_read"] == {"weather": int(in_a.sum())}
    # The level marks a field not read: a nuisance level, apart from the Catalan "not read", and
    # never merged into the reference, although it holds fewer crashes than a level needs.
    assert features.is_nuisance(features.NOT_READ_CITY_YEAR)
    assert features.NOT_READ_CITY_YEAR in features.levels("weather")
    assert int(in_a.sum()) < features.MIN_LEVEL_CRASHES <= len(crashes)
    assert features.NOT_READ_CITY_YEAR in list(frame.weather.cat.categories)
    catalan = frame.province == "8"
    assert (frame.weather[catalan] == features.NOT_READ).all()
    # The weather "unknown" of the other cells is an ordinary missing level, merged when small.
    assert "weather" in frame.attrs["merged_levels"]
    assert set(frame.attrs["merged_levels"]["weather"]) == {features.UNKNOWN}
    # Read as recorded, for comparison only.
    recorded = features.model_frame(crashes, city_years=False)
    assert not (recorded.weather == features.NOT_READ_CITY_YEAR).any()
    assert recorded.attrs["city_years_not_read"] == {}


def test_the_junction_is_left_unread_where_a_city_fills_it_in_with_the_outcome() -> None:
    # A city's street records of a year leave the junction empty for the crashes without the
    # outcome; a Catalan city's do the same, where the rule does not look and the model reads it.
    city = _cell(38, "38038", 3, severe=40, other=240, unknown_other=0)
    catalan = _cell(8, "08279", 3, severe=40, other=240, unknown_other=0)
    crashes = pd.concat([city, catalan], ignore_index=True)
    crashes.loc[crashes.TOTAL_HG24H.eq(0), "NUDO"] = pd.NA
    assert features.CITY_YEAR_FIELDS == ("junction", *features.NOT_READ_FIELDS)
    table = features.city_year_recording_table(crashes)
    found = table[table.not_read.astype(bool)]
    assert list(zip(found.municipality, found.field, strict=True)) == [("38038", "junction")]
    assert features.city_years_in_text(table) == (
        "Santa Cruz de Tenerife's records of 2023 (junction)"
    )
    frame = features.model_frame(crashes)
    inside = frame.municipality == "38038"
    assert (frame.junction[inside] == features.NOT_READ_CITY_YEAR).all()
    assert not (frame.junction[~inside] == features.NOT_READ_CITY_YEAR).any()
    assert features.NOT_READ_CITY_YEAR in features.levels("junction")
    assert frame.attrs["city_years_not_read"] == {"junction": 280}
    # Read as recorded, for comparison only.
    recorded = features.model_frame(crashes, city_years=False)
    assert not (recorded.junction == features.NOT_READ_CITY_YEAR).any()


def test_the_vehicle_count_is_left_unread_where_it_holds_the_pedestrians_struck() -> None:
    # Province 8 counts the pedestrian as a vehicle in most of its crashes with one struck in 2021
    # and in none in 2022; half of province 28's of 2021 have one vehicle, which the rule leaves.
    struck = {(8, 2021): [2, 2, 2, 1], (8, 2022): [1, 1, 1, 2], (28, 2021): [1, 1, 2, 2]}
    parts = []
    for (province, year), vehicles in struck.items():
        part = _plain_crashes([province] * 5, year=year)
        part["TIPO_ACCIDENTE"] = [7] * 4 + [2]
        part["TOTAL_VEHICULOS"] = [*vehicles, 2]
        parts.append(part)
    crashes = pd.concat(parts, ignore_index=True)
    assert list(features.pedestrian_struck(crashes)) == ([True] * 4 + [False]) * 3
    counted = features.pedestrians_among_vehicles(crashes)
    # Every crash with a pedestrian struck in that province-year, the one with one vehicle
    # included, and no other crash.
    assert list(counted) == [True] * 4 + [False] * 11
    frame = features.model_frame(crashes)
    assert (frame.vehicles[counted] == features.NOT_READ).all()
    assert list(frame.vehicles[~counted]) == [
        "2 vehicles",
        *(["1 vehicle"] * 3 + ["2 vehicles"] * 2),
        *(["1 vehicle"] * 2 + ["2 vehicles"] * 3),
    ]
    assert features.PEDESTRIAN_NOT_READ_FIELDS == ("vehicles",)
    assert features.levels("vehicles")[-1] == features.NOT_READ
    assert frame.attrs["vehicles_not_read"] == [(8, 2021)]
    assert frame.attrs["vehicles_not_read_crashes"] == 4
    # A crash with no vehicle recorded counts with those with one, as the documents say.
    others = ~features.pedestrian_struck(crashes)
    crashes.loc[others, "TOTAL_VEHICULOS"] = 0
    assert set(features.model_frame(crashes).vehicles[others]) == {"1 vehicle"}


def _city_years(municipality: str, years: dict[int, tuple[int, int, int, int]]) -> pd.DataFrame:
    """One city's crashes: per year, the crashes, those at a junction, those at hour 0 and those of
    these coded in daylight."""
    parts = []
    for year, (crashes, at_junction, hour_zero, daylight) in years.items():
        part = _plain_crashes([int(municipality[:2])] * crashes, year=year)
        part[features.MUNICIPALITY] = municipality
        part["NUDO"] = pd.array([1] * at_junction + [2] * (crashes - at_junction), dtype="Int16")
        part["HORA"] = [0] * hour_zero + [12] * (crashes - hour_zero)
        part["CONDICION_ILUMINACION"] = [1] * daylight + [5] * (crashes - daylight)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def test_the_city_rules_find_a_jump_of_the_junction_flag_and_a_filled_hour() -> None:
    crashes = pd.concat(
        [
            # A fall from half to a fifth of the crashes at a junction: 150 crashes moved. The
            # year after, no smaller than the first but short of the size the jump asks for, is
            # not judged; the third is low again; the last lies as low on too few crashes.
            _city_years(
                "28079",
                {
                    2016: (500, 250, 5, 0),
                    2017: (500, 100, 5, 0),
                    2018: (299, 150, 5, 0),
                    2019: (400, 90, 5, 0),
                    2020: (299, 60, 5, 0),
                },
            ),
            # The same fall over a year without a row: no change from the year before to judge.
            _city_years("30030", {2016: (500, 250, 5, 0), 2018: (500, 100, 5, 0)}),
            # A change of fourteen points, and one of twenty on too few crashes.
            _city_years("41091", {2016: (900, 450, 9, 0), 2017: (900, 324, 9, 0)}),
            _city_years("48044", {2016: (299, 150, 3, 0), 2017: (299, 90, 3, 0)}),
            # A change of twenty points that moves 80 crashes.
            _city_years("29067", {2016: (400, 200, 4, 0), 2017: (400, 120, 4, 0)}),
            # A fall of twenty points in two years, ten in each: no jump, so no low year either.
            _city_years(
                "38038",
                {2016: (900, 450, 9, 0), 2017: (900, 360, 9, 0), 2018: (900, 270, 9, 0)},
            ),
            # The same fall in the crashes of small towns, which one code pools.
            _city_years("28000", {2016: (500, 250, 5, 0), 2017: (500, 100, 5, 0)}),
            # Hour 0 in daylight: five crashes and 3% of them; four; and five of 200.
            _city_years("48020", {2016: (150, 75, 9, 5), 2017: (100, 50, 9, 4)}),
            _city_years("51001", {2016: (200, 100, 9, 5)}),
            # Fewer crashes than the rules ask for.
            _city_years("11027", {2016: (99, 50, 40, 40)}),
        ],
        ignore_index=True,
    )
    table = features.city_coding_table(crashes)
    assert not table.municipality.isin(["28000", "11027"]).any()
    rows = table.set_index(["municipality", "year"])
    assert list(rows.index[rows.junction_jump]) == [("28079", 2017)]
    assert rows.loc[("28079", 2017), "junction_change"] == pytest.approx(-0.3)
    assert np.isnan(rows.loc[("28079", 2016), "junction_change"])
    assert np.isnan(rows.loc[("30030", 2018), "junction_change"])
    # Low: the years with enough crashes that lie the threshold or more below the city's highest.
    assert list(rows.index[rows.junction_low]) == [("28079", 2017), ("28079", 2019)]
    assert list(rows.index[rows.hour_filled]) == [("48020", 2016)]
    assert rows.loc[("48020", 2016), ["hour_zero", "hour_zero_daylight"]].tolist() == [9, 5]
    assert rows.loc[("48020", 2016), "city"] == features.CITY_NAMES["48020"]
    # The frame marks the crashes of the low years, and those at hour 0 of the filled one, and
    # reads every one of them as recorded.
    frame = features.model_frame(crashes)
    low = frame[features.LOW_JUNCTION]
    assert int(low.sum()) == 900 and set(frame.municipality[low]) == {"28079"}
    assert set(frame.crash_year[low]) == {2017, 2019}
    filled = frame[features.HOUR_FILLED]
    assert int(filled.sum()) == 9 and set(frame.municipality[filled]) == {"48020"}
    assert int((frame.junction[low] == features.AT_JUNCTION).sum()) == 190
    assert not {features.LOW_JUNCTION, features.HOUR_FILLED} & set(features.PREDICTORS)


def test_an_inverted_junction_flag_is_no_jump_of_a_citys_own() -> None:
    # Province 8's records turn the flag round in 2023: read the other way round there, the city's
    # share at a junction is the same in both years.
    crashes = _city_years("08279", {2022: (400, 160, 0, 0), 2023: (400, 240, 0, 0)})
    turned = crashes.ANYO.eq(2023) & crashes.NUDO.eq(2)
    crashes.loc[crashes.ANYO.eq(2022) & crashes.NUDO.eq(1) | turned, "NUDO_INFO"] = 4
    table = features.city_coding_table(crashes)
    assert list(table.at_junction) == [160, 160] and not table.junction_jump.any()


def test_the_rule_needs_the_24_hour_counts() -> None:
    crashes = _city_year_crashes().drop(columns=list(features.RECORDING_OUTCOME))
    with pytest.raises(KeyError, match="24-hour counts"):
        features.model_frame(crashes)


def test_a_value_with_no_level_raises_where_the_fallback_is_not_specified() -> None:
    """A new code of DGT's does not pass for "not specified"; the number of vehicles, whose fallback
    is a level of its own, keeps it for every larger number."""
    crash_type = features.PREDICTORS["crash_type"]
    read = features._level_series(pd.Series([7, 999, 998, None], dtype="object"), crash_type)
    assert list(read) == [
        "pedestrian struck",
        features.NOT_SPECIFIED,
        read.iloc[2],
        features.NOT_SPECIFIED,
    ]
    for name, code in (("crash_type", 21), ("surface", 10), ("road", 15)):
        spec = features.PREDICTORS[name]
        assert spec["fallback"] == features.NOT_SPECIFIED
        with pytest.raises(ValueError, match=rf"{spec['source']} values with no level: \[{code}"):
            features._level_series(pd.Series([1, code], dtype="object"), spec)
    vehicles = features.PREDICTORS["vehicles"]
    assert vehicles["fallback"] != features.NOT_SPECIFIED
    assert set(features._level_series(pd.Series([4, 97]), vehicles)) == {vehicles["fallback"]}


@pytest.fixture(scope="module")
def recorded_crashes() -> pd.DataFrame:
    """The crashes the regressions read, with the fields the two rules on cities and the one on the
    vehicle count look at."""
    columns = [
        "ANYO",
        "COD_PROVINCIA",
        features.MUNICIPALITY,
        "TIPO_ACCIDENTE",
        "TOTAL_VEHICULOS",
        features.HOUR,
        "CONDICION_ILUMINACION",
        "CONDICION_METEO",
        "CONDICION_FIRME",
        "TOTAL_MU24H",
        "TOTAL_MU30DF",
        "NUDO",
        "NUDO_INFO",
        *codes.PRIORI_COLUMNS,
    ]
    return features.model_crashes(_processed(columns))


def test_the_vehicle_count_holds_the_pedestrians_in_the_catalan_records_of_2021(
    recorded_crashes: pd.DataFrame,
) -> None:
    crashes = recorded_crashes
    counted = features.pedestrians_among_vehicles(crashes)
    found = crashes.loc[counted, ["COD_PROVINCIA", "ANYO"]].drop_duplicates()
    assert set(zip(found.COD_PROVINCIA.astype(str), found.ANYO.astype(int))) == {
        (province, 2021) for province in features.CATALAN_PROVINCES
    }
    # Every province-year but those four has one vehicle in most of its crashes with a pedestrian
    # struck, by a margin that leaves the threshold no part in the choice.
    struck = crashes[features.pedestrian_struck(crashes)]
    one = struck.TOTAL_VEHICULOS.eq(1).groupby([struck.COD_PROVINCIA, struck.ANYO]).mean()
    others = one.drop(index=list(found.itertuples(index=False, name=None)))
    assert one.drop(index=others.index).max() < 0.02
    assert others.min() > 0.7 > features.PEDESTRIAN_ONE_VEHICLE_SHARE + 0.1
    # Their other crashes keep the vehicles of the years around: the pedestrians alone are added.
    catalan = crashes.COD_PROVINCIA.astype(str).isin(features.CATALAN_PROVINCES)
    rest = crashes[catalan & ~features.pedestrian_struck(crashes)]
    single = rest.TOTAL_VEHICULOS.eq(1).groupby(rest.ANYO).mean()
    assert single.loc[2020:2022].max() - single.loc[2020:2022].min() < 0.02


def test_the_cities_whose_junction_flag_jumps_and_whose_hour_is_filled(
    recorded_crashes: pd.DataFrame,
) -> None:
    table = features.city_coding_table(recorded_crashes)
    jumps = table[table.junction_jump]
    assert list(zip(jumps.city, jumps.year, strict=True)) == [
        ("Vitoria-Gasteiz", 2021),
        ("Terrassa", 2017),
        ("Terrassa", 2019),
        ("Donostia/San Sebastián", 2023),
        ("Madrid", 2017),
        ("Sevilla", 2017),
        ("Sevilla", 2018),
        ("Bilbao", 2017),
        ("Bilbao", 2021),
    ]
    low = table[table.junction_low].groupby("city").year.agg(list).to_dict()
    assert low == {
        "Vitoria-Gasteiz": [2021, 2022, 2023, 2024, 2025],
        "Terrassa": [2017, 2018],
        "Donostia/San Sebastián": [2023, 2024, 2025],
        "Madrid": [2017],
        "Sevilla": [2016, 2017],
        "Bilbao": [2016, 2021, 2022, 2023, 2024, 2025],
    }
    filled = table[table.hour_filled].groupby("city").year.agg(list).to_dict()
    assert filled == {
        "Terrassa": [2018],
        "El Puerto de Santa María": [2020],
        "Bilbao": [2021, 2022, 2023, 2024],
        "Getxo": [2021, 2022, 2023],
        "Ceuta": [2020],
    }
    # No other city-year comes near the hour's rule: the next has under half the share in daylight.
    rest = table[~table.hour_filled & (table.hour_zero_daylight >= features.HOUR_FILLED_CRASHES)]
    assert (rest.hour_zero_daylight / rest.crashes).max() < features.HOUR_FILLED_SHARE / 2


def test_the_catalan_overturn_code_is_read_as_a_fall() -> None:
    # The Catalan provinces' records give falls code 9 (an overturn on the carriageway) and never
    # code 10; elsewhere code 9 is an overturn.
    crashes = _plain_crashes([8, 25, 28, 8])
    crashes["TIPO_ACCIDENTE"] = [features.CATALAN_FALL_CODE] * 3 + [10]
    codes_read = features.crash_type_codes(crashes)
    fall = features._codes("crash_type", "fall")[0]
    assert list(codes_read) == [fall, fall, features.CATALAN_FALL_CODE, fall]
    frame = features.model_frame(crashes)
    assert list(frame.crash_type) == ["fall", "fall", "run-off or overturn", "fall"]
    assert frame.attrs["falls_recoded_crashes"] == 2


def test_every_crash_type_holds_crashes_from_every_large_community() -> None:
    # A level that a community's records never give stands for how they code, not for crashes of
    # that type: before the Catalan overturn code was read as a fall, Catalonia had no fall.
    if not DGT_PROCESSED_CRASHES.exists():
        pytest.skip("run `python scripts/build_tables.py` first (processed crashes missing)")
    from dgt_stats import regions

    frame = features.model_frame()
    read = frame.crash_type != features.NOT_READ
    community = regions.community(frame.province[read].astype(int))
    counts = pd.crosstab(community, frame.crash_type[read].astype(str))
    large = counts.index[counts.sum(axis=1) > 10_000]
    assert "Catalonia" in large and "Basque Country" in large
    levels = [
        str(level) for level in frame.crash_type.cat.categories if not features.is_nuisance(level)
    ]
    empty = [(c, level) for c in large for level in levels if counts.loc[c].get(level, 0) == 0]
    assert empty == []
