"""Code lists for the DGT crash microdata and the missing-value states they use.

The dictionary workbook (`data/raw/dgt/microdata/diccionario.xlsx`) has one sheet per coded column
with two columns, ``Valor`` and ``Etiqueta``. A handful of sheets describe free-text or numeric
fields and are not code lists. Missing information is encoded four different ways in the microdata and must stay
distinguishable:

* ``999``  "Sin especificar": the field was not reported.
* ``998``  "No aplica": the field does not apply to this crash (e.g. sidewalk on an interurban road).
* an explicit "unknown" code inside the code list (e.g. weather ``7`` "Se desconoce").
* an empty cell, used for optional fields (island, km post, fog, wind, junction detail).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable

import openpyxl
import pandas as pd

from dgt_stats.paths import DICTIONARY_PATH

NOT_SPECIFIED_CODE = 999
NOT_APPLICABLE_CODE = 998

# Dictionary sheets that document non-coded fields.
NOT_CODE_SHEETS = frozenset(
    {"COD_MUNICIPIO", "CARRETERA", "KM", "CARRETERA_CRUCE", "TOTALIZADORES"}
)

# Codes that occur in the published files but are absent from the dictionary, with the meaning
# inferred from the data. ``ISLA`` 0 appears in the island provinces from 2018 (7 crashes that
# year, 320 to 547 a year in 2021-2024, 169 in 2025), where a crash was assigned to no island, and
# outside them in 2024 (70 crashes) and 2025 (23,371 of the 97,183 records outside them, 24%: 3% in
# January and February, 14% in March and 26-31% a month from April, nearly all urban). No island
# applies outside the island provinces, so there the code means what an empty island field means,
# "not applicable"; inside them both mean the island was not recorded (:func:`status` with
# ``provinces``). So the reading does not change if a file gives a blank where another gave 0.
UNDOCUMENTED_CODES: dict[str, dict[str, str]] = {"ISLA": {"0": "Isla sin especificar"}}
UNDOCUMENTED_NOT_SPECIFIED: dict[str, str] = {"ISLA": "0"}
# The provinces with islands (INE codes): Illes Balears, Las Palmas and Santa Cruz de Tenerife.
ISLAND_PROVINCES = frozenset({7, 35, 38})
# The province of each island in DGT's dictionary (``ISLA`` 1 to 13): Mallorca, Menorca, Ibiza,
# Formentera, Cabrera and Conejera are in Illes Balears; Gran Canaria, Fuerteventura and Lanzarote in
# Las Palmas; Tenerife, La Palma, Gomera and Hierro in Santa Cruz de Tenerife. The check that a
# crash's island lies in its province reads it (``validate.check_island_codes``).
ISLAND_PROVINCE: dict[int, int] = {
    **{island: 7 for island in range(1, 7)},
    **{island: 35 for island in range(7, 10)},
    **{island: 38 for island in range(10, 14)},
}

# The four non-coded fields have no code list, so they carry no 999 or 998; each uses a placeholder
# of its own instead, and the missingness profile counts these as not observed:
#   CARRETERA   "No inventariada" is the dictionary sheet's own label for a crash with no road
#               (an urban street), so it is "not applicable", like the empty KM in the same rows,
#               and so it is on an interurban road coded to a municipality, another body or no
#               stated owner, whose roads need carry no number; except on an interurban road coded
#               to an owner whose roads carry a number (the State, an autonomous community or a
#               provincial council, :data:`NUMBERED_OWNERS`): there the road has a number the
#               record leaves out, so it is "not specified". 863 of the 1,965 such crashes of
#               2016-2025 are in Álava's and Gipuzkoa's records of 2016, which name few roads. The
#               Catalan records code the owner by the outcome, but they code few of their crashes
#               on unnamed interurban roads to those owners even among the fatal ones (14 of 96 in
#               2016-2024, against about four in five on the numbered roads they name;
#               ``dgt_coding.recodings_by_year``), so there too the owner code is read.
#   COD_MUNICIPIO "00000" is documented as "Municipio menos de 5000 habitantes", a deliberate
#               coarsening of the identifier, so it is "not specified", like ISLA 0.
#   KM          9999 (and 1000 in 2019, the year DGT used that value) is a fill value written
#               instead of an empty km post, and so is 0, which the Basque records write from 2021
#               on most of their crashes in towns, whose km post they left empty before. It is
#               inferred, not documented: the KM sheet gives only a number format. It counts as a
#               placeholder only where there is no road, because km 0 and km 1000 are real km
#               posts of a named road.
# CARRETERA_CRUCE needs no placeholder: it is simply empty when there is no junction.
NO_ROAD = "No inventariada"
# The road-owner codes (``TITULARIDAD_VIA``) whose roads carry a number: the State's, an autonomous
# community's and a provincial council's, cabildo's or consell's.
NUMBERED_OWNERS = (1, 2, 3)
TEXT_PLACEHOLDERS: dict[str, dict[str, str]] = {
    "CARRETERA": {NO_ROAD: "not_applicable"},
    "COD_MUNICIPIO": {"00000": "not_specified"},
}
# KM is a float column, so its placeholders are compared as numbers, not as text.
NUMERIC_PLACEHOLDERS: dict[str, dict[float, str]] = {
    "KM": {0.0: "not_specified", 1000.0: "not_specified", 9999.0: "not_specified"}
}


def blank_posts() -> str:
    """The kilometre posts that stand for none on a road with no name, in running text."""
    *others, last = (f"{value:.0f}" for value in sorted(NUMERIC_PLACEHOLDERS["KM"]))
    return f"{', '.join(others)} or {last}"


# Code that means "unknown" inside a column's own code list.
EXPLICIT_UNKNOWN: dict[str, int] = {
    "SENTIDO_1F": 4,
    "CONDICION_NIVEL_CIRCULA": 6,
    "CONDICION_FIRME": 9,
    "CONDICION_METEO": 7,
    "VISIB_RESTRINGIDA_POR": 18,
    "TRAZADO_PLANTA": 4,
}

# A field whose records, in some provinces and years, give "unknown" another code: the restricted
# visibility, whose code 17, "other restrictions", is on at most a few per cent of a province-year's
# crashes but for the Catalan ones of 2021 and from 2023, which give it to a third or more of
# theirs and the unknown code (18) to none, where their other years do the reverse. Above
# ``OTHER_CODE_SHARE`` of a province-year's crashes the code says nothing of the visibility, and
# :func:`status` reads it as "unknown" there. ``dgt_coding.detector_table`` counts both codes by
# province and year, and ``dgt_coding.detector_checks`` holds the rule to the province-years it is
# expected to find.
UNKNOWN_BY_OTHER_CODE: dict[str, int] = {"VISIB_RESTRINGIDA_POR": 17}
OTHER_CODE_SHARE = 0.1

PRIORI_COLUMNS: tuple[str, ...] = (
    "PRIORI_NORMA",
    "PRIORI_AGENTE",
    "PRIORI_SEMAFORO",
    "PRIORI_VERT_STOP",
    "PRIORI_VERT_CEDA",
    "PRIORI_HORIZ_STOP",
    "PRIORI_HORIZ_CEDA",
    "PRIORI_MARCAS",
    "PRIORI_PEA_NO_ELEV",
    "PRIORI_PEA_ELEV",
    "PRIORI_MARCA_CICLOS",
    "PRIORI_CIRCUNSTANCIAL",
    "PRIORI_OTRA",
)

CONDITION_COLUMNS: tuple[str, ...] = (
    "CONDICION_NIVEL_CIRCULA",
    "CONDICION_FIRME",
    "CONDICION_ILUMINACION",
    "CONDICION_METEO",
    "CONDICION_NIEBLA",
    "CONDICION_VIENTO",
    "VISIB_RESTRINGIDA_POR",
    "ACERA",
    "TRAZADO_PLANTA",
)

LOCATION_COLUMNS: tuple[str, ...] = (
    "DIA_SEMANA",
    "COD_PROVINCIA",
    "ISLA",
    "ZONA",
    "ZONA_AGRUPADA",
    "SENTIDO_1F",
    "TITULARIDAD_VIA",
    "TIPO_VIA",
    "TIPO_ACCIDENTE",
    "NUDO",
    "NUDO_INFO",
)

CATEGORICAL_COLUMNS: tuple[str, ...] = LOCATION_COLUMNS + PRIORI_COLUMNS + CONDITION_COLUMNS

STATUS_LEVELS: tuple[str, ...] = (
    "observed",
    "unknown",
    "not_specified",
    "not_applicable",
    "empty",
)


def _is_missing(value: object) -> bool:
    if value is None or value is pd.NA:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _code_key(value: object) -> str | None:
    """Normalise a raw cell or Series value to the string key used in the code map."""
    if _is_missing(value):
        return None
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, (int,)):
        return str(value)
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else str(value)
    text = str(value).strip()
    if text == "":
        return None
    if text.lstrip("-").isdigit():
        return str(int(text))
    try:
        number = float(text)
    except ValueError:
        return text
    return str(int(number)) if number.is_integer() else text


@lru_cache(maxsize=1)
def load_dictionary() -> dict[str, dict[str, str]]:
    """Return ``{column: {code: label}}`` for every code-list sheet in the dictionary workbook.

    Codes are strings (``"1"``, ``"999"``, ``"."``). A row with an empty code and a label (the
    ``ISLA`` sheet's "No aplica") is stored under the empty string so callers can label empty cells.
    """
    workbook = openpyxl.load_workbook(DICTIONARY_PATH, read_only=True, data_only=True)
    dictionary: dict[str, dict[str, str]] = {}
    for sheet in workbook.worksheets:
        if sheet.title in NOT_CODE_SHEETS:
            continue
        codes: dict[str, str] = {}
        in_body = False
        for row in sheet.iter_rows(values_only=True):
            first = row[0] if row else None
            second = row[1] if len(row) > 1 else None
            if not in_body:
                if isinstance(first, str) and first.strip().lower() == "valor":
                    in_body = True
                continue
            if second is None or str(second).strip() == "":
                continue
            key = _code_key(first)
            codes["" if key is None else key] = str(second).strip()
        if codes:
            codes.update(UNDOCUMENTED_CODES.get(sheet.title, {}))
            dictionary[sheet.title] = codes
    workbook.close()
    return dictionary


def labels_for(column: str) -> dict[str, str]:
    """Code → label map for one column; raises ``KeyError`` for non-coded columns."""
    return load_dictionary()[column]


def decode(column: str, values: Iterable[object]) -> pd.Series:
    """Map raw codes of ``column`` to their Spanish labels.

    Empty cells become ``<NA>``. A code missing from the dictionary is returned unchanged as text so
    that unexpected values stay visible rather than silently disappearing.
    """
    mapping = labels_for(column)
    series = values if isinstance(values, pd.Series) else pd.Series(list(values))
    keys = series.map(_code_key)
    out = keys.map(lambda k: pd.NA if _is_missing(k) else mapping.get(k, k))
    return out.astype("string")


def coded_unknown_otherwise(
    column: str, values: pd.Series, provinces: Iterable[object], years: Iterable[object]
) -> pd.Series:
    """The values of ``column`` that say "unknown" by another code (:data:`UNKNOWN_BY_OTHER_CODE`):
    those with that code in the province-years whose records give it to more than
    :data:`OTHER_CODE_SHARE` of their crashes. ``values`` must hold every crash of each
    province-year it holds any of."""
    code = UNKNOWN_BY_OTHER_CODE.get(column)
    if code is None:
        return pd.Series(False, index=values.index)
    given = pd.to_numeric(values, errors="coerce").eq(code).fillna(False).astype(bool)
    place = [
        pd.to_numeric(pd.Series(list(part), index=values.index), errors="coerce")
        for part in (provinces, years)
    ]
    share = given.astype(float).groupby(place).transform("mean")
    return given & share.gt(OTHER_CODE_SHARE)


def status(
    column: str,
    values: Iterable[object],
    provinces: Iterable[object] | None = None,
    years: Iterable[object] | None = None,
) -> pd.Series:
    """Classify each value as observed / unknown / not_specified / not_applicable / empty.

    ``provinces``, the crashes' province codes, matters for the island field. Outside the island
    provinces (:data:`ISLAND_PROVINCES`) no island applies: an empty cell is the dictionary's
    "No aplica" and stays "empty", and the undocumented 0 is "not applicable". Inside them every
    crash is on an island, so an empty cell and a 0 alike are "not specified", the island not
    recorded. Without the provinces every 0 is "not specified" and every empty cell "empty".

    With ``years`` too, the crashes' years, the restricted-visibility field's code 17 is "unknown"
    in the province-years whose records use it so (:func:`coded_unknown_otherwise`)."""
    series = values if isinstance(values, pd.Series) else pd.Series(list(values))
    keys = series.map(_code_key)
    unknown = EXPLICIT_UNKNOWN.get(column)
    unknown_key = None if unknown is None else str(unknown)
    not_specified_keys = {str(NOT_SPECIFIED_CODE), UNDOCUMENTED_NOT_SPECIFIED.get(column)}

    def classify(key: object) -> str:
        if _is_missing(key):
            return "empty"
        if key in not_specified_keys:
            return "not_specified"
        if key == str(NOT_APPLICABLE_CODE):
            return "not_applicable"
        if unknown_key is not None and key == unknown_key:
            return "unknown"
        return "observed"

    states = keys.map(classify)
    if provinces is not None and column == "ISLA":
        code = pd.to_numeric(pd.Series(list(provinces), index=series.index), errors="coerce")
        mainland = ~code.isin(ISLAND_PROVINCES)
        zero = keys.eq(UNDOCUMENTED_NOT_SPECIFIED["ISLA"]).fillna(False).astype(bool)
        states = states.mask(mainland & zero, "not_applicable")
        states = states.mask(~mainland & states.eq("empty"), "not_specified")
    if provinces is not None and years is not None and column in UNKNOWN_BY_OTHER_CODE:
        states = states.mask(coded_unknown_otherwise(column, series, provinces, years), "unknown")
    return pd.Series(
        pd.Categorical(states, categories=list(STATUS_LEVELS)),
        index=series.index,
        name=f"status_{column}",
    )


def allowed_codes(column: str) -> set[str]:
    """Every code that may appear in ``column``: those its sheet of DGT's dictionary lists and those
    of :data:`UNDOCUMENTED_CODES`. The missing markers, 999 and 998, are allowed only where the
    sheet lists them."""
    return set(labels_for(column)) - {""}
