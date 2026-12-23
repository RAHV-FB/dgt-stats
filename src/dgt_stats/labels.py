"""English labels for the DGT crash-type codes and the road-user death columns, and the Spanish
titles of the publications the captions and pages cite."""

from __future__ import annotations

from dgt_stats.paths import (
    CENSUS_TABLE_YEARS,
    KM_RELEASE_YEARS,
    MICRODATA_YEARS,
    ROAD_TRAFFIC_PATH,
    SERIES_YEAR,
    TABLE_YEARS,
)

# The titles of the DGT publications the study reads, with the years of the editions and files it
# holds, as the figure captions cite them and the pages mark them as Spanish.
SERIES_TITLE = f"Series históricas del Anuario de Accidentes {SERIES_YEAR}"
# The titles of the crash microdata, the driver census and the speed-factor report without their
# years: a result that rests on some of the years cites those years.
MICRODATA_NAME = "Ficheros de microdatos de accidentes con víctimas"
CENSUS_NAME = "Censo de conductores"
SPEED_REPORT_NAME = "Informe temático Factor Velocidad"
MICRODATA_TITLE = f"{MICRODATA_NAME} {MICRODATA_YEARS[0]}–{MICRODATA_YEARS[-1]}"
CENSUS_TITLE = f"{CENSUS_NAME} {CENSUS_TABLE_YEARS[0]}–{CENSUS_TABLE_YEARS[-1]}"
TABLES_TITLE = f"Accidentes con víctimas, tablas estadísticas {TABLE_YEARS[0]}–{TABLE_YEARS[-1]}"
# DGT's first kilometre release has a title of another form than the later ones.
KM_FIRST_RELEASE_NAME = "Kilómetros recorridos estimados a partir de la ITV"
KM_FIRST_RELEASE_TITLE = f"{KM_FIRST_RELEASE_NAME} {KM_RELEASE_YEARS[0]}"


def km_release_title(year: int) -> str:
    """The title of DGT's kilometre release for ``year`` (from 2024)."""
    return f"Kilómetros anualizados recorridos por el parque móvil {year}"


KM_RELEASE_TITLES = tuple(km_release_title(year) for year in KM_RELEASE_YEARS if year >= 2024)
# How the Llicència oberta d'ús d'informació - Catalunya requires the Catalan crash file to be
# cited: the Generalitat, the department and the body under it.
SCT_CITATION = (
    "Generalitat de Catalunya. Departament d'Interior i Seguretat Pública. Servei Català de Trànsit"
)
# The Ministry's road-traffic series: the tables of the year's edition of its yearbook Los
# transportes y las infraestructuras that its Dirección General de Carreteras publishes as a
# "Serie histórica".
ROAD_TRAFFIC_YEAR = int(ROAD_TRAFFIC_PATH.stem.rsplit("_", 1)[-1])
ROAD_TRAFFIC_TITLE = f"Los transportes y las infraestructuras {ROAD_TRAFFIC_YEAR}"
# The edition's table the study reads (``io_traffic.ROAD_TRAFFIC_TABLE``).
ROAD_TRAFFIC_TABLE = "tabla 1.2.14"

ENGLISH: dict[str, dict[str, str]] = {
    "TIPO_ACCIDENTE": {
        "1": "Head-on collision",
        "2": "Head-on/side collision",
        "3": "Side collision",
        "4": "Rear-end collision",
        "5": "Multiple or chain collision",
        "6": "Collision with obstacle or road element",
        "7": "Pedestrian struck",
        "8": "Animal struck",
        "9": "Overturn",
        "10": "Fall (rider or occupant)",
        "11": "Run-off road only",
        "12": "Run-off to the left with collision",
        "13": "Run-off to the left with plunge",
        "14": "Run-off to the left with overturn",
        "15": "Run-off to the left, other",
        "16": "Run-off to the right with collision",
        "17": "Run-off to the right with plunge",
        "18": "Run-off to the right with overturn",
        "19": "Run-off to the right, other",
        "20": "Other crash type",
    },
}


# Hour bands: (first hour, last hour) inclusive. Key and label are derived from the edges.
HOUR_BAND_EDGES: tuple[tuple[int, int], ...] = (
    (0, 6),
    (7, 9),
    (10, 13),
    (14, 16),
    (17, 19),
    (20, 23),
)
HOUR_BANDS: dict[str, str] = {
    f"{low:02d}-{high:02d}": f"{low:02d}:00–{high:02d}:59" for low, high in HOUR_BAND_EDGES
}

# 30-day death columns by road-user type -> label.
ROAD_USER_TYPES: dict[str, str] = {
    "TOT_PEAT_MU30DF": "Pedestrians",
    "TOT_BICI_MU30DF": "Cyclists",
    "TOT_CICLO_MU30DF": "Moped riders",
    "TOT_MOTO_MU30DF": "Motorcyclists",
    "TOT_VMP_MU30DF": "Personal mobility vehicles",
    "TOT_TUR_MU30DF": "Car occupants",
    "TOT_FURG_MU30DF": "Van occupants",
    "TOT_CAM_MENOS3500_MU30DF": "Light truck occupants (≤3.5 t)",
    "TOT_CAM_MAS3500_MU30DF": "Heavy truck occupants (>3.5 t)",
    "TOT_BUS_MU30DF": "Bus occupants",
    "TOT_OTRO_MU30DF": "Other vehicles",
    "TOT_SINESPECIF_MU30DF": "Unspecified vehicle",
}

VULNERABLE_TYPES: tuple[str, ...] = (
    "TOT_PEAT_MU30DF",
    "TOT_BICI_MU30DF",
    "TOT_CICLO_MU30DF",
    "TOT_MOTO_MU30DF",
    "TOT_VMP_MU30DF",
)
