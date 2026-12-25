"""What DGT's crash records hold of each place, from one year to the next.

The tables of :mod:`dgt_stats.dgt_coding` follow codings that are named one by one. The three here
read every town, city and province of the records by one rule each, so that a change is found
wherever it is, and the pages name what the rules find:

* **the towns the records cover** (:func:`town_coverage`, ``dgt_audit_town_coverage``): the crashes
  in towns of each larger town by year and month. A year with under a third of the town's largest,
  or a month with under a quarter of the months around it, shows a change in what the records hold
  of the town, not in its safety;
* **the people admitted to hospital** (:func:`town_admissions`, ``dgt_audit_town_admissions``): each
  larger city's people admitted by year and month, and the years in which those admitted per crash
  fall by more than a third while its crashes hold;
* **the codes of every field** (:func:`code_jumps`, ``dgt_audit_code_jumps``): the jumps from one
  year to the next in the share of a province's or a town's crashes that carry one code.

A town's crashes are those DGT's records place in its urban zone, and a town is an INE
municipality. The code 00000, which the records give small towns, names no town and is left out.
The Catalan records with placeholders for the crash's circumstances
(``dgt_coding.placeholder_records``) count as no crash here, as in the analyses; the scan of the
codes counts the records as published.
"""

from __future__ import annotations

import calendar

import numpy as np
import pandas as pd
from scipy import stats

from dgt_stats import codes, dgt_coding, regions, risk_trends
from dgt_stats.paths import DGT_PROCESSED_CRASHES, TABLES_DIR

# A town is read for its years where the records hold at least this many of its crashes in one of
# them, and a year is low where they hold less than this share of the town's largest year.
COVERED_CRASHES = 150
LOW_YEAR_SHARE = 1 / 3
# A town is read for its months where the records hold at least this many of its crashes over all
# their years. A month is thin where they hold less than this share of the median of the months
# around it, six on each side, and that median is at least ``THIN_MEDIAN``. The months of the 2020
# lockdown are not read.
MONTHLY_CRASHES = 600
THIN_SHARE = 1 / 4
THIN_MEDIAN = 15
MONTHS_AROUND = 6
LOCKDOWN = ((2020, 3), (2020, 4), (2020, 5))
# A region's crashes in towns move through the towns covered where the towns that enter or leave a
# low year change them by at least this share of the year before.
REGION_MOVE = 0.1

# A city's people admitted per crash are compared between two years with at least this many crashes
# each and at least this many people admitted in the first. A step is a fall of more than this
# share while the crashes hold, at ``CRASHES_HELD`` of the year before or more, that chance does
# not explain: below ``STEP_LEVEL`` shared among all the pairs of years compared.
ADMISSION_CRASHES = 300
ADMISSION_PEOPLE = 60
STEP_FALL = 1 / 3
CRASHES_HELD = 0.9
STEP_LEVEL = 0.05

# A code jumps where the share of a place's crashes that carry it changes by at least this much from
# one year to the next, and by at least this many crashes at the smaller year's total.
JUMP_SHARE = 0.2
JUMP_CRASHES = 150
# The fields the scan reads: every coded field but the province, which is the place itself.
SCANNED = tuple(field for field in codes.CATEGORICAL_COLUMNS if field != "COD_PROVINCIA")
# How the scan names an empty cell and the right-of-way flags, which it counts as one field.
EMPTY_CODE = "empty"
RIGHT_OF_WAY = "PRIORI_*"

MONTHS = [f"month_{month}" for month in range(1, 13)]

# The towns the tables name, by INE's municipality code: INE's names, in one language and in the
# order English text gives them. A town that the rules reach and this list lacks stops the
# build (:func:`town_names`), so the list decides no result.
TOWN_NAMES = {
    "01059": "Vitoria-Gasteiz",
    "02003": "Albacete",
    "03014": "Alicante",
    "03031": "Benidorm",
    "03065": "Elche",
    "03099": "Orihuela",
    "03133": "Torrevieja",
    "04013": "Almería",
    "04079": "Roquetas de Mar",
    "04902": "El Ejido",
    "05019": "Ávila",
    "06015": "Badajoz",
    "06083": "Mérida",
    "07011": "Calvià",
    "07026": "Ibiza",
    "07033": "Manacor",
    "07040": "Palma",
    "08015": "Badalona",
    "08019": "Barcelona",
    "08073": "Cornellà de Llobregat",
    "08077": "Esplugues de Llobregat",
    "08089": "Gavà",
    "08096": "Granollers",
    "08101": "L'Hospitalet de Llobregat",
    "08102": "Igualada",
    "08113": "Manresa",
    "08121": "Mataró",
    "08124": "Mollet del Vallès",
    "08169": "El Prat de Llobregat",
    "08180": "Ripollet",
    "08194": "Sant Adrià de Besòs",
    "08200": "Sant Boi de Llobregat",
    "08245": "Santa Coloma de Gramenet",
    "08266": "Cerdanyola del Vallès",
    "08279": "Terrassa",
    "08298": "Vic",
    "08301": "Viladecans",
    "08305": "Vilafranca del Penedès",
    "08307": "Vilanova i la Geltrú",
    "09059": "Burgos",
    "10037": "Cáceres",
    "11004": "Algeciras",
    "11012": "Cádiz",
    "11015": "Chiclana de la Frontera",
    "11020": "Jerez de la Frontera",
    "11022": "La Línea de la Concepción",
    "11027": "El Puerto de Santa María",
    "11031": "San Fernando",
    "11032": "Sanlúcar de Barrameda",
    "12135": "Vila-real",
    "14021": "Córdoba",
    "15030": "A Coruña",
    "15078": "Santiago de Compostela",
    "17066": "Figueres",
    "17079": "Girona",
    "17114": "Olot",
    "17152": "Roses",
    "18087": "Granada",
    "20069": "Donostia/San Sebastián",
    "21041": "Huelva",
    "22125": "Huesca",
    "23050": "Jaén",
    "24089": "León",
    "25120": "Lleida",
    "26089": "Logroño",
    "27028": "Lugo",
    "28005": "Alcalá de Henares",
    "28006": "Alcobendas",
    "28007": "Alcorcón",
    "28058": "Fuenlabrada",
    "28065": "Getafe",
    "28074": "Leganés",
    "28079": "Madrid",
    "28080": "Majadahonda",
    "28092": "Móstoles",
    "28106": "Parla",
    "28115": "Pozuelo de Alarcón",
    "28127": "Las Rozas de Madrid",
    "28134": "San Sebastián de los Reyes",
    "28148": "Torrejón de Ardoz",
    "29025": "Benalmádena",
    "29051": "Estepona",
    "29054": "Fuengirola",
    "29067": "Málaga",
    "29069": "Marbella",
    "29070": "Mijas",
    "29094": "Vélez-Málaga",
    "29901": "Torremolinos",
    "30016": "Cartagena",
    "30027": "Molina de Segura",
    "30030": "Murcia",
    "31201": "Pamplona",
    "32054": "Ourense",
    "33004": "Avilés",
    "33024": "Gijón",
    "33044": "Oviedo",
    "35016": "Las Palmas de Gran Canaria",
    "35017": "Puerto del Rosario",
    "35019": "San Bartolomé de Tirajana",
    "35022": "Santa Lucía de Tirajana",
    "36038": "Pontevedra",
    "36057": "Vigo",
    "37274": "Salamanca",
    "38001": "Adeje",
    "38006": "Arona",
    "38023": "San Cristóbal de La Laguna",
    "38038": "Santa Cruz de Tenerife",
    "39075": "Santander",
    "40194": "Segovia",
    "41004": "Alcalá de Guadaíra",
    "41038": "Dos Hermanas",
    "41091": "Sevilla",
    "43123": "Reus",
    "43148": "Tarragona",
    "43163": "El Vendrell",
    "45165": "Talavera de la Reina",
    "46131": "Gandia",
    "46190": "Paterna",
    "46244": "Torrent",
    "46250": "Valencia",
    "47186": "Valladolid",
    "48013": "Barakaldo",
    "48020": "Bilbao",
    "50297": "Zaragoza",
    "51001": "Ceuta",
    "52001": "Melilla",
}
# The code the records give small towns in place of their own.
SMALL_TOWNS = "00000"


def town_names(municipalities: pd.Series) -> pd.Series:
    """The name of each municipality code; a code without one raises, so none goes unnamed."""
    names = municipalities.map(TOWN_NAMES)
    if names.isna().any():
        unnamed = sorted(set(municipalities[names.isna()]))
        raise ValueError(f"municipalities with no name in dgt_places.TOWN_NAMES: {unnamed}")
    return names


def _municipality(frame: pd.DataFrame) -> np.ndarray:
    """Each crash's municipality code as text, empty where the records name no town."""
    code = frame.COD_MUNICIPIO.astype("string").str.strip().fillna("")
    return code.where(code.ne(SMALL_TOWNS), "").to_numpy(dtype=object)


def _whole(values: pd.Series) -> np.ndarray:
    return pd.to_numeric(values, errors="coerce").fillna(0).astype(int).to_numpy()


def _communities(municipalities: pd.Index | pd.Series) -> np.ndarray:
    """The community of each municipality, from the province in its code's first two digits."""
    provinces = pd.Series(np.asarray(municipalities, dtype=object)).str[:2].astype(int)
    return regions.community(provinces).astype(str).to_numpy()


# ------------------------------------------------------------------------------ the towns covered

COVERAGE_COLUMNS = [
    "ANYO",
    "MES",
    "COD_PROVINCIA",
    "COD_MUNICIPIO",
    "ZONA_AGRUPADA",
    *dgt_coding.PLACEHOLDER_FIELDS,
    "TOTAL_MU24H",
    "TOTAL_MU30DF",
    "TOTAL_HG24H",
    "TOTAL_HG30DF",
]


def town_coverage(frame: pd.DataFrame | None = None) -> pd.DataFrame:
    """The crashes in towns that the records hold of each larger town, one row per town and year.

    A town is read where it has at least :data:`COVERED_CRASHES` crashes in towns in one year or
    :data:`MONTHLY_CRASHES` in all years. ``crashes`` counts those of the year and ``month_1`` to
    ``month_12`` those of each month, ``severe_crashes`` those with a death or a hospital admission
    within 24 hours, ``admitted`` the people in them admitted to hospital, counted at 30 days, and
    ``community_crashes`` all the crashes in towns of its autonomous community.
    ``low_year`` says whether the year holds less than :data:`LOW_YEAR_SHARE` of the town's largest,
    where that has at least :data:`COVERED_CRASHES`, and ``thin_months`` how many of its months are
    thin (:func:`thin_months`).
    """
    if frame is None:
        frame = pd.read_parquet(DGT_PROCESSED_CRASHES, columns=COVERAGE_COLUMNS)
    in_towns = pd.to_numeric(frame.ZONA_AGRUPADA, errors="coerce").ne(1).fillna(True)
    kept = in_towns.to_numpy(dtype=bool) & ~dgt_coding.placeholder_records(frame).to_numpy(
        dtype=bool
    )
    frame = frame[kept]
    crashes = pd.DataFrame(
        {
            "municipality": _municipality(frame),
            "community": regions.community(frame.COD_PROVINCIA).astype(str).to_numpy(),
            "year": _whole(frame.ANYO),
            "month": _whole(frame.MES),
            "severe": _whole(frame.TOTAL_MU24H) + _whole(frame.TOTAL_HG24H) > 0,
            "admitted": _whole(frame.TOTAL_HG30DF),
        }
    )
    named = crashes[crashes.municipality.ne("")]
    years = sorted(crashes.year.unique())
    by_year = named.groupby(["municipality", "year"]).size().unstack("year", fill_value=0)
    by_year = by_year.reindex(columns=years, fill_value=0)
    largest = by_year.max(axis=1)
    towns = by_year.index[(largest >= COVERED_CRASHES) | (by_year.sum(axis=1) >= MONTHLY_CRASHES)]
    rows = pd.MultiIndex.from_product([towns, years], names=["municipality", "year"])
    named = named[named.municipality.isin(towns)]
    months = named.groupby(["municipality", "year", "month"]).size().unstack("month", fill_value=0)
    months = months.reindex(index=rows, columns=range(1, 13), fill_value=0)
    months.columns = MONTHS
    sums = named.groupby(["municipality", "year"])[["severe", "admitted"]].sum()
    sums = sums.reindex(rows, fill_value=0).astype(int)
    out = pd.DataFrame(index=rows).reset_index()
    out.insert(1, "name", town_names(out.municipality))
    out.insert(2, "community", _communities(out.municipality))
    out["crashes"] = months.sum(axis=1).to_numpy()
    out["severe_crashes"] = sums.severe.to_numpy()
    out["admitted"] = sums.admitted.to_numpy()
    total = crashes.groupby(["community", "year"]).size()
    out["community_crashes"] = [int(total.loc[key]) for key in zip(out.community, out.year)]
    top = out.municipality.map(largest)
    out["low_year"] = (top >= COVERED_CRASHES) & (out.crashes < LOW_YEAR_SHARE * top)
    out = pd.concat([out, months.astype(int).reset_index(drop=True)], axis=1)
    thin = thin_months(out).groupby(["municipality", "year"]).size()
    out.insert(
        out.columns.get_loc("low_year") + 1,
        "thin_months",
        thin.reindex(rows, fill_value=0).astype(int).to_numpy(),
    )
    return out


def thin_months(coverage: pd.DataFrame) -> pd.DataFrame:
    """The thin months of :func:`town_coverage`'s table, one row each: the town, the year and the
    month, its crashes in towns, and the median of the twelve months around it (``around``).

    A month is thin where it holds less than :data:`THIN_SHARE` of that median and the median is at
    least :data:`THIN_MEDIAN`, in a town with at least :data:`MONTHLY_CRASHES` crashes in all years;
    the months of the 2020 lockdown (:data:`LOCKDOWN`) are not read. At the ends of the records the
    median is of the months there are.
    """
    rows = []
    ordered = coverage.sort_values(["municipality", "year"])
    for (municipality, name, community), town in ordered.groupby(
        ["municipality", "name", "community"], sort=True
    ):
        values = town[MONTHS].to_numpy(dtype=float).ravel()
        if values.sum() < MONTHLY_CRASHES:
            continue
        when = [(int(year), month) for year in town.year for month in range(1, 13)]
        for i, (year, month) in enumerate(when):
            near = values[max(i - MONTHS_AROUND, 0) : i + MONTHS_AROUND + 1]
            median = float(np.median(np.delete(near, min(i, MONTHS_AROUND))))
            if (
                (year, month) not in LOCKDOWN
                and median >= THIN_MEDIAN
                and values[i] < THIN_SHARE * median
            ):
                rows.append(
                    {
                        "municipality": municipality,
                        "name": name,
                        "community": community,
                        "year": year,
                        "month": month,
                        "crashes": int(values[i]),
                        "around": median,
                    }
                )
    columns = ["municipality", "name", "community", "year", "month", "crashes", "around"]
    return pd.DataFrame(rows, columns=columns)


def region_moves(coverage: pd.DataFrame) -> pd.DataFrame:
    """The years in which a region's crashes in towns move through the towns its records cover,
    from :func:`town_coverage`'s table: one row per community and year in which the towns that enter
    or leave a low year change the community's crashes in towns by at least :data:`REGION_MOVE` of
    the year before.

    ``towns`` names those towns, the one that changes most first, ``before`` and ``after`` are the
    community's crashes in towns the year before and that year, ``moved`` the change in the
    towns' own and ``share`` that change over ``before``.
    """
    rows = []
    for community, part in coverage.groupby("community", sort=True):
        crashes = part.pivot(index="name", columns="year", values="crashes")
        low = part.pivot(index="name", columns="year", values="low_year").astype(bool)
        total = part.groupby("year").community_crashes.first()
        for before, after in zip(crashes.columns, crashes.columns[1:]):
            switched = low.index[low[before] != low[after]]
            change = (crashes[after] - crashes[before]).loc[switched]
            share = float(change.sum()) / float(total.loc[before])
            if abs(share) >= REGION_MOVE:
                order = (change * np.sign(share)).sort_values(ascending=False, kind="stable").index
                rows.append(
                    {
                        "community": community,
                        "year": int(after),
                        "towns": list(order),
                        "before": int(total.loc[before]),
                        "after": int(total.loc[after]),
                        "moved": int(change.sum()),
                        "share": share,
                    }
                )
    columns = ["community", "year", "towns", "before", "after", "moved", "share"]
    return pd.DataFrame(rows, columns=columns)


def widest_ranges(coverage: pd.DataFrame, number: int) -> pd.DataFrame:
    """The ``number`` towns with a low year whose crashes in towns range most, from
    :func:`town_coverage`'s table: each town's lowest and largest year with their crashes, the
    widest range first."""
    flagged = coverage[coverage.municipality.isin(coverage.municipality[coverage.low_year])]
    rows = []
    for name, town in flagged.groupby("name", sort=True):
        crashes = town.set_index("year").crashes
        rows.append(
            {
                "name": name,
                "low_year": int(crashes.idxmin()),
                "low": int(crashes.min()),
                "high_year": int(crashes.idxmax()),
                "high": int(crashes.max()),
            }
        )
    out = pd.DataFrame(rows)
    order = (out.high - out.low).sort_values(ascending=False, kind="stable").index
    return out.loc[order].head(number).reset_index(drop=True)


def fall_recording(
    coverage: pd.DataFrame, towns: list[str], year: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """What the records of ``towns`` show of a fall in their crashes in towns in ``year``, from
    :func:`town_coverage`'s table, as two frames:

    * the thin months of that year that hold no crash at all, each with the fewest and the most
      crashes of the same month in the earlier years (``low`` and ``high``, from ``first_year``);
    * the towns whose crashes with a death or a hospital admission within 24 hours do not fall while
      the others fall by more than ``dgt_coding.BASQUE_URBAN_FALL``, with both counts the year
      before and that year (``severe_before``, ``severe``, ``others_before``, ``others``).

    Such crashes are recorded more completely than the rest, so a fall that leaves them out is at
    least partly a fall in recording.
    """
    part = coverage[coverage.name.isin(towns)]
    months = thin_months(part)
    empty = months[months.year.eq(year) & months.crashes.eq(0)]
    rows = []
    for row in empty.itertuples():
        earlier = part[part.name.eq(row.name) & part.year.lt(year)]
        same = earlier[f"month_{row.month}"]
        rows.append(
            {
                "name": row.name,
                "month": int(row.month),
                "low": int(same.min()),
                "high": int(same.max()),
                "first_year": int(earlier.year.min()),
            }
        )
    blank = pd.DataFrame(rows, columns=["name", "month", "low", "high", "first_year"])
    rows = []
    for name in towns:
        town = part[part.name.eq(name)].set_index("year")
        before, after = town.loc[year - 1], town.loc[year]
        others_before = int(before.crashes - before.severe_crashes)
        others = int(after.crashes - after.severe_crashes)
        if after.severe_crashes >= before.severe_crashes and others < others_before * (
            1 - dgt_coding.BASQUE_URBAN_FALL
        ):
            rows.append(
                {
                    "name": name,
                    "severe_before": int(before.severe_crashes),
                    "severe": int(after.severe_crashes),
                    "others_before": others_before,
                    "others": others,
                }
            )
    columns = ["name", "severe_before", "severe", "others_before", "others"]
    return blank, pd.DataFrame(rows, columns=columns)


def recording_evidence(coverage: pd.DataFrame, towns: list[str], year: int) -> list[str]:
    """What :func:`fall_recording` finds, in running text: a clause for each month with no crash,
    against the same month of the earlier years, and one for the towns whose crashes with a death
    or a hospital admission within 24 hours do not fall while the others do, which says so where
    those are the towns whose crashes fall most. Empty where the records show neither."""
    blank, kept = fall_recording(coverage, towns, year)
    clauses = [
        f"{row.name}'s records hold no crash in towns in {calendar.month_name[row.month]} {year}, "
        f"against {row.low:,} to {row.high:,} in the {calendar.month_name[row.month]}s of "
        f"{row.first_year}–{year - 1}"
        for row in blank.itertuples(index=False)
    ]
    if not kept.empty:
        crashes = coverage[coverage.name.isin(towns)].pivot(
            index="name", columns="year", values="crashes"
        )
        falls = (crashes[year - 1] - crashes[year]).sort_values(ascending=False)
        names = list(kept.name)
        most = len(names) < len(falls) and set(names) == set(falls.index[: len(names)])
        listed = " and ".join(filter(None, [", ".join(names[:-1]), names[-1]]))
        before, after = kept.severe_before.sum(), kept.severe.sum()
        clauses.append(
            f"in {listed}{', where the fall is largest,' if most else ''} the crashes with a death "
            f"or a hospital admission within 24 hours go from {before:,} to {after:,} while the "
            f"others go from {kept.others_before.sum():,} to {kept.others.sum():,}"
        )
    return clauses


# ------------------------------------------------------------------------ people admitted to hospital

ADMISSION_COLUMNS = [
    "ANYO",
    "MES",
    "COD_PROVINCIA",
    "COD_MUNICIPIO",
    *dgt_coding.PLACEHOLDER_FIELDS,
    "TOTAL_MU24H",
    "TOTAL_MU30DF",
    "TOTAL_HG30DF",
]


def town_admissions(frame: pd.DataFrame | None = None) -> pd.DataFrame:
    """The people admitted to hospital within 30 days of a crash in each larger city, in all its
    zones, one row per city and year.

    A city is read where two consecutive years have at least :data:`ADMISSION_CRASHES` crashes each
    and the first :data:`ADMISSION_PEOPLE` people admitted; ``compared`` marks the second year of
    each such pair. ``crashes`` and ``admitted`` count the city's crashes and its people admitted,
    ``admitted_per_100_crashes`` sets one against the other, and ``month_1`` to ``month_12`` are the
    people admitted each month. ``ratio`` is the people admitted per crash over those of the year
    before, and ``p_value`` how often chance would give so few people, had their number per crash
    stayed the same: a binomial test of the later year's part of the two years' people against its
    part of their crashes. ``step`` marks a fall of more than :data:`STEP_FALL` while the city's
    crashes hold, at :data:`CRASHES_HELD` of the year before or more, with a ``p_value`` below
    :data:`STEP_LEVEL` over the number of pairs compared.
    """
    if frame is None:
        frame = pd.read_parquet(DGT_PROCESSED_CRASHES, columns=ADMISSION_COLUMNS)
    frame = frame[~dgt_coding.placeholder_records(frame).to_numpy(dtype=bool)]
    people = pd.DataFrame(
        {
            "municipality": _municipality(frame),
            "year": _whole(frame.ANYO),
            "month": _whole(frame.MES),
            "admitted": _whole(frame.TOTAL_HG30DF),
        }
    )
    people = people[people.municipality.ne("")]
    years = sorted(people.year.unique())
    by_year = people.groupby(["municipality", "year"]).admitted.agg(["size", "sum"]).unstack("year")
    crashes = by_year["size"].reindex(columns=years).fillna(0).astype(int)
    admitted = by_year["sum"].reindex(columns=years).fillna(0).astype(int)
    before_crashes, before_admitted = crashes.shift(axis=1), admitted.shift(axis=1)
    compared = (
        crashes.ge(ADMISSION_CRASHES)
        & before_crashes.ge(ADMISSION_CRASHES)
        & before_admitted.ge(ADMISSION_PEOPLE)
    )
    cities = crashes.index[compared.any(axis=1)]
    pairs = int(compared.loc[cities].to_numpy().sum())
    rows = pd.MultiIndex.from_product([cities, years], names=["municipality", "year"])
    in_cities = people[people.municipality.isin(cities)]
    months = in_cities.groupby(["municipality", "year", "month"]).admitted.sum().unstack("month")
    months = months.reindex(index=rows, columns=range(1, 13)).fillna(0).astype(int)
    months.columns = MONTHS

    def column(values: pd.DataFrame) -> np.ndarray:
        return values.loc[cities].to_numpy().ravel()

    out = pd.DataFrame(index=rows).reset_index()
    out.insert(1, "name", town_names(out.municipality))
    out.insert(2, "community", _communities(out.municipality))
    out["crashes"], out["admitted"] = column(crashes), column(admitted)
    out["admitted_per_100_crashes"] = 100 * out.admitted / out.crashes
    out["compared"] = column(compared).astype(bool)
    then_crashes = column(before_crashes.fillna(0)).astype(int)
    then_admitted = column(before_admitted.fillna(0)).astype(int)
    pair = out.compared.to_numpy()
    ratio = np.full(len(out), np.nan)
    chance = np.full(len(out), np.nan)
    now_crashes, now_admitted = out.crashes.to_numpy(), out.admitted.to_numpy()
    ratio[pair] = (now_admitted[pair] / now_crashes[pair]) / (
        then_admitted[pair] / then_crashes[pair]
    )
    chance[pair] = stats.binom.cdf(
        now_admitted[pair],
        now_admitted[pair] + then_admitted[pair],
        now_crashes[pair] / (now_crashes[pair] + then_crashes[pair]),
    )
    out["ratio"], out["p_value"] = ratio, chance
    out["step"] = (
        pair
        & (np.nan_to_num(ratio, nan=1.0) < 1 - STEP_FALL)
        & (now_crashes >= CRASHES_HELD * then_crashes)
        & (np.nan_to_num(chance, nan=1.0) < STEP_LEVEL / max(pairs, 1))
    )
    return pd.concat([out, months.reset_index(drop=True)], axis=1)


def admission_steps(admissions: pd.DataFrame) -> pd.DataFrame:
    """The steps of :func:`town_admissions`'s table, the largest first: the city, the year, its
    crashes and people admitted the year before and that year, the people its rate per crash of the
    year before would have given that year (``at_former_rate``), and those admitted in the last four
    months of the year before and the first four of that year (``last_months``, ``first_months``)."""
    table = admissions.set_index(["name", "year"]).sort_index()
    rows = []
    for (name, year), row in table[table.step.astype(bool)].iterrows():
        before = table.loc[(name, year - 1)]
        rows.append(
            {
                "name": name,
                "year": int(year),
                "crashes_before": int(before.crashes),
                "crashes": int(row.crashes),
                "admitted_before": int(before.admitted),
                "admitted": int(row.admitted),
                "at_former_rate": float(before.admitted) * float(row.crashes) / before.crashes,
                "last_months": int(before[MONTHS[-4:]].sum()),
                "first_months": int(row[MONTHS[:4]].sum()),
            }
        )
    columns = [
        "name",
        "year",
        "crashes_before",
        "crashes",
        "admitted_before",
        "admitted",
        "at_former_rate",
        "last_months",
        "first_months",
    ]
    out = pd.DataFrame(rows, columns=columns)
    order = (out.at_former_rate - out.admitted).sort_values(ascending=False, kind="stable").index
    return out.loc[order].reset_index(drop=True)


def trend_step(admissions: pd.DataFrame, first: int, last: int) -> pd.Series:
    """The largest of :func:`admission_steps` within a trend fitted over ``first`` to ``last``: one
    in a year after its first."""
    steps = admission_steps(admissions)
    steps = steps[steps.year.gt(first) & steps.year.le(last)]
    if steps.empty:
        raise ValueError(f"no city's people admitted step down within {first}-{last}")
    return steps.iloc[0]


def trend_without_step(
    admissions: pd.DataFrame, counts: pd.Series, first: int, last: int
) -> risk_trends.SegmentTrend:
    """The trend of Spain's people admitted (``counts``, by year) over ``first`` to ``last``, had the
    city of :func:`trend_step` kept the people admitted per crash of the year before its step.

    Only the step's own year is raised, by the people that rate would have added to it, so the step
    has to be in the trend's last year: a later year would need a rate the records do not show.
    """
    step = trend_step(admissions, first, last)
    if int(step.year) != last:
        raise ValueError(f"the largest step, in {step.year}, is not in the trend's last year")
    kept = counts.loc[first:last].astype(float)
    kept.loc[last] += float(step.at_former_rate) - float(step.admitted)
    return risk_trends.fit_segment(kept.index.to_numpy(), kept.to_numpy(), None)


# ----------------------------------------------------------------------------- the codes of a field


def code_jumps(frame: pd.DataFrame | None = None) -> pd.DataFrame:
    """The jumps in the codes of every coded field (:data:`SCANNED`), read on every
    province and town: one row per place, field, code and year in which the share of the place's
    crashes that carry the code changes by at least :data:`JUMP_SHARE` from the year before, and by
    at least :data:`JUMP_CRASHES` crashes at the smaller of the two years' totals.

    ``level`` says whether the place is a province or a municipality, ``place`` is its INE code and
    ``name`` its name; ``code`` is DGT's, or :data:`EMPTY_CODE` for an empty cell. ``crashes_before``
    and ``crashes`` count the place's records in the two years, ``with_code_before`` and
    ``with_code`` those that carry the code, ``share_before`` and ``share`` set one against the
    other, and ``moved`` is the change of share at the smaller total. The right-of-way flags are
    recorded together and count as one field, :data:`RIGHT_OF_WAY`, by the flag that moves most.
    """
    if frame is None:
        columns = ["ANYO", "COD_PROVINCIA", "COD_MUNICIPIO", *SCANNED]
        frame = pd.read_parquet(DGT_PROCESSED_CRASHES, columns=columns)
    when, years = pd.factorize(_whole(frame.ANYO), sort=True)
    provinces = pd.to_numeric(frame.COD_PROVINCIA, errors="coerce").astype(int)
    levels = {
        "province": provinces.map("{:02d}".format).to_numpy(dtype=object),
        "municipality": _municipality(frame),
    }
    fields = {
        field: pd.to_numeric(frame[field], errors="coerce").fillna(-1).astype(int).to_numpy()
        for field in SCANNED
    }
    rows = []
    for level, place in levels.items():
        where, places = pd.factorize(place, sort=True)
        size = _tally(where, np.zeros_like(where), when, (len(places), 1, len(years)))
        smaller = np.minimum(size[:, :, 1:], size[:, :, :-1])
        named = (places != "") & (smaller >= JUMP_CRASHES).any(axis=(1, 2))
        kept = named[where]
        for field, values in fields.items():
            which, found = pd.factorize(values[kept], sort=True)
            count = _tally(where[kept], which, when[kept], (len(places), len(found), len(years)))
            with np.errstate(divide="ignore", invalid="ignore"):
                change = np.abs(np.diff(count / size, axis=2))
            moved = change * smaller
            for i, j, k in zip(*np.nonzero((change >= JUMP_SHARE) & (moved >= JUMP_CRASHES))):
                rows.append(
                    {
                        "level": level,
                        "place": places[i],
                        "year": int(years[k + 1]),
                        "field": RIGHT_OF_WAY if field in codes.PRIORI_COLUMNS else field,
                        "code": int(found[j]),
                        "crashes_before": int(size[i, 0, k]),
                        "crashes": int(size[i, 0, k + 1]),
                        "with_code_before": int(count[i, j, k]),
                        "with_code": int(count[i, j, k + 1]),
                        "moved": float(moved[i, j, k]),
                    }
                )
    key = ["level", "place", "year", "field", "code"]
    whole = ["crashes_before", "crashes", "with_code_before", "with_code"]
    out = pd.DataFrame(rows, columns=[*key, *whole, "moved"])
    out = out.sort_values([*key, "moved"], ascending=[True] * len(key) + [False], kind="stable")
    out = out.drop_duplicates(key).reset_index(drop=True)
    labels = codes.labels_for("COD_PROVINCIA")
    town = out.level.eq("municipality")
    out["name"] = [labels.get(str(int(place)), place) for place in out.place]
    out.loc[town, "name"] = town_names(out.place[town])
    out["community"] = _communities(out.place)
    out["code"] = out.code.astype(str).where(out.code.ne(-1), EMPTY_CODE)
    out["share_before"] = out.with_code_before / out.crashes_before
    out["share"] = out.with_code / out.crashes
    out["moved"] = out.moved.round().astype(int)
    order = ["level", "place", "name", "community", "year", "field", "code", *whole]
    return out[[*order, "share_before", "share", "moved"]]


def _tally(
    first: np.ndarray, second: np.ndarray, third: np.ndarray, shape: tuple[int, int, int]
) -> np.ndarray:
    """How many rows hold each combination of three positions, as an array of ``shape``."""
    flat = np.ravel_multi_index((first, second, third), shape)
    return np.bincount(flat, minlength=int(np.prod(shape))).reshape(shape)


def write() -> dict[str, pd.DataFrame]:
    """Write ``dgt_audit_town_coverage``, ``dgt_audit_town_admissions`` and
    ``dgt_audit_code_jumps`` to ``reports/tables``."""
    tables = {
        "dgt_audit_town_coverage": town_coverage(),
        "dgt_audit_town_admissions": town_admissions(),
        "dgt_audit_code_jumps": code_jumps(),
    }
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(TABLES_DIR / f"{name}.csv", index=False, float_format="%.6g")
    return tables
