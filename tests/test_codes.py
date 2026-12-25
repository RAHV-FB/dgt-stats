import pandas as pd

from dgt_stats import codes


def test_dictionary_has_every_coded_column() -> None:
    dictionary = codes.load_dictionary()
    assert len(dictionary) == 33
    for column in codes.CATEGORICAL_COLUMNS:
        assert column in dictionary, column
    for column in codes.NOT_CODE_SHEETS:
        assert column not in dictionary


def test_dictionary_keeps_special_codes() -> None:
    assert codes.labels_for("CONDICION_VIENTO")["."] == "No se aprecia viento fuerte"
    assert codes.labels_for("ISLA")[""] == "No aplica"
    assert codes.labels_for("ACERA")["998"] == "No aplica"
    assert codes.labels_for("TITULARIDAD_VIA")["999"] == "Sin especificar"


def test_decode_maps_codes_and_keeps_unknown_values() -> None:
    out = codes.decode("TIPO_VIA", pd.Series([9, 999, None, 42, "6"], dtype="object"))
    assert out.iloc[0] == "Calle"
    assert out.iloc[1] == "999"
    assert pd.isna(out.iloc[2])
    assert out.iloc[3] == "42"
    assert out.iloc[4] == "Carretera Convencional de calzada única"


def test_decode_accepts_nullable_integer_series() -> None:
    values = pd.Series([1, 7, pd.NA], dtype="Int16")
    out = codes.decode("CONDICION_METEO", values)
    assert out.iloc[0] == "Despejado"
    assert out.iloc[1] == "Se desconoce"
    assert pd.isna(out.iloc[2])


def test_status_distinguishes_every_missing_state() -> None:
    values = pd.Series([1, 7, 999, 998, None], dtype="object")
    out = codes.status("CONDICION_METEO", values)
    assert list(out) == ["observed", "unknown", "not_specified", "not_applicable", "empty"]
    assert out.name == "status_CONDICION_METEO"
    assert list(out.cat.categories) == list(codes.STATUS_LEVELS)


def test_undocumented_island_code_is_not_specified() -> None:
    assert codes.labels_for("ISLA")["0"] == "Isla sin especificar"
    out = codes.status("ISLA", pd.Series([0, 1, None], dtype="object"))
    assert list(out) == ["not_specified", "observed", "empty"]
    assert "0" in codes.allowed_codes("ISLA")


def test_island_code_zero_does_not_apply_outside_the_island_provinces() -> None:
    """From March 2025 a quarter of the crashes outside the Balearic and Canary provinces carry
    ISLA 0, where no island applies: it reads as an empty island field does there, and stays "not
    specified" in the island provinces. Only the island field takes the province into account."""
    values = pd.Series([0, 0, 0, 0, None, 3], dtype="object")
    provinces = pd.Series([7, 35, 38, 28, 28, 35])
    out = codes.status("ISLA", values, provinces=provinces)
    assert list(out) == [
        "not_specified",
        "not_specified",
        "not_specified",
        "not_applicable",
        "empty",
        "observed",
    ]
    weather = codes.status("CONDICION_METEO", pd.Series([999]), provinces=pd.Series([28]))
    assert list(weather) == ["not_specified"]


def test_an_empty_island_field_in_the_island_provinces_is_the_island_not_recorded() -> None:
    """In the Balearic and Canary provinces every crash is on an island, so an empty island field
    is the island not recorded, as the code 0 is; outside them both mean that no island applies. A
    file that gave blanks where another gives 0 is therefore read the same way."""
    provinces = pd.Series([7, 35, 38, 28, 8])
    zeros = codes.status("ISLA", pd.Series([0] * 5, dtype="object"), provinces=provinces)
    blanks = codes.status("ISLA", pd.Series([None] * 5, dtype="object"), provinces=provinces)
    assert list(blanks[:3]) == list(zeros[:3]) == ["not_specified"] * 3
    # Outside them an empty cell is the dictionary's "No aplica" and 0 is "not applicable".
    assert list(zeros[3:]) == ["not_applicable"] * 2
    assert list(blanks[3:]) == ["empty"] * 2
    assert codes.labels_for("ISLA")[""] == "No aplica"


def test_every_island_of_the_dictionary_belongs_to_one_island_province() -> None:
    islands = {int(code) for code in codes.labels_for("ISLA") if code not in ("", "0")}
    assert set(codes.ISLAND_PROVINCE) == islands == set(range(1, 14))
    assert set(codes.ISLAND_PROVINCE.values()) == set(codes.ISLAND_PROVINCES)
    # Mallorca, Menorca, Ibiza, Formentera, Cabrera and Conejera are the Balearic province's; Gran
    # Canaria, Fuerteventura and Lanzarote Las Palmas'; Tenerife, La Palma, La Gomera and El Hierro
    # Santa Cruz de Tenerife's.
    labels = codes.labels_for("ISLA")
    province_of = {labels[str(code)]: province for code, province in codes.ISLAND_PROVINCE.items()}
    assert province_of["Mallorca"] == 7 and province_of["Tenerife"] == 38
    assert province_of["Gran Canaria"] == 35


def test_code_key_accepts_float_strings() -> None:
    assert codes._code_key("1.0") == "1"
    assert codes._code_key(2.0) == "2"
    assert codes._code_key(".") == "."


def test_status_without_explicit_unknown_code() -> None:
    out = codes.status("TIPO_VIA", pd.Series([4, 999]))
    assert list(out) == ["observed", "not_specified"]


def test_allowed_codes_are_those_of_the_fields_own_list() -> None:
    """A missing marker is allowed only where the field's sheet of DGT's dictionary lists it, so
    that the check of the codes fails on a 999 in a field that has none."""
    assert codes.allowed_codes("ZONA") == {"1", "2", "3", "4"}
    assert codes.allowed_codes("DIA_SEMANA") == {str(day) for day in range(1, 8)}
    assert "999" in codes.allowed_codes("CONDICION_METEO")
    assert "998" not in codes.allowed_codes("CONDICION_METEO")
    assert {"998", "999"} <= codes.allowed_codes("ACERA")


def test_visibility_code_17_is_unknown_where_a_province_year_gives_it_widely() -> None:
    """The Catalan records of some years give the restricted visibility "other restrictions" (17)
    where their other years give "unknown" (18). The rule reads the share of each province-year's
    own crashes, so the same code stays recorded where few crashes carry it."""
    values = pd.Series([17] * 4 + [999] * 6 + [17] + [1] * 19, dtype="object")
    provinces = pd.Series([8] * 10 + [28] * 20)
    years = pd.Series([2021] * 30)
    out = codes.status("VISIB_RESTRINGIDA_POR", values, provinces, years)
    assert list(out[:4]) == ["unknown"] * 4
    assert list(out[4:10]) == ["not_specified"] * 6
    # One crash in twenty of the other province: below the share, so the code means what it says.
    assert list(out[10:]) == ["observed"] * 20
    # Without the province and the year the code is read as its list gives it.
    assert list(codes.status("VISIB_RESTRINGIDA_POR", values)[:4]) == ["observed"] * 4
    # The same province's other year is read on its own crashes.
    years = pd.Series([2021] * 4 + [2022] * 26)
    provinces = pd.Series([8] * 30)
    values = pd.Series([17] * 4 + [17] + [18] * 25, dtype="object")
    out = codes.status("VISIB_RESTRINGIDA_POR", values, provinces, years)
    assert list(out[:5]) == ["unknown"] * 4 + ["observed"]
    assert list(out[5:]) == ["unknown"] * 25
    # No other field has such a code.
    assert not codes.coded_unknown_otherwise("ACERA", values, provinces, years).any()
