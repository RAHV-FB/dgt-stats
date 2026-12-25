import datetime as dt
import re

import pandas as pd
import pytest

from dgt_stats import io_traffic
from dgt_stats.paths import CORES_FUEL_PATH, PROJECT_ROOT, TOLL_TRAFFIC_PATH

pytestmark = pytest.mark.skipif(
    not (CORES_FUEL_PATH.exists() and TOLL_TRAFFIC_PATH.exists()),
    reason="the monthly traffic sources are not in data/raw",
)


def test_cores_fuel_is_a_complete_monthly_series_from_1996() -> None:
    fuel = io_traffic.read_cores_fuel()
    assert fuel.period.iloc[0] == pd.Timestamp("1996-01-01")
    assert fuel.period.is_monotonic_increasing and fuel.period.is_unique
    expected = pd.date_range(fuel.period.min(), fuel.period.max(), freq="MS")
    assert list(fuel.period) == list(expected)
    assert (fuel.road_fuel_tonnes == fuel.petrol_tonnes + fuel.diesel_tonnes).all()
    assert (fuel.road_fuel_tonnes > 0).all()
    # Road diesel overtook petrol in Spain during the 2000s; the series has to show it.
    assert fuel[fuel.year == 1996].diesel_tonnes.sum() > fuel[fuel.year == 1996].petrol_tonnes.sum()
    assert (
        fuel[fuel.year == 2006].diesel_tonnes.sum()
        > 3 * fuel[fuel.year == 2006].petrol_tonnes.sum()
    )
    # Summer is the peak of road-fuel consumption, which is what makes it a seasonality control.
    monthly = fuel[fuel.year.between(2000, 2007)].groupby("month").road_fuel_tonnes.mean()
    assert monthly.idxmax() in (7, 8)


def test_toll_traffic_is_a_complete_monthly_series_from_1990() -> None:
    toll = io_traffic.read_toll_traffic()
    assert toll.period.iloc[0] == pd.Timestamp("1990-01-01")
    expected = pd.date_range(toll.period.min(), toll.period.max(), freq="MS")
    assert list(toll.period) == list(expected)
    assert (toll.veh_km_millions > 0).all() and (toll.imd > 0).all()
    assert (toll.network_km > 0).all()
    # August is the peak on a holiday-heavy network, every year.
    peaks = (
        toll[toll.year.between(2000, 2007)]
        .groupby("year")
        .apply(
            lambda block: int(block.loc[block.veh_km_millions.idxmax(), "month"]),
            include_groups=False,
        )
    )
    assert set(peaks) <= {7, 8}
    # April 2020 is the lockdown floor of the whole series.
    assert toll.loc[toll.veh_km_millions.idxmin(), "period"] == pd.Timestamp("2020-04-01")


def test_two_monthly_cells_of_the_toll_workbook_are_slips() -> None:
    """The two that docs/data_sources.md names; every other month of 1996 and 2012 agrees with its
    length, intensity and days."""
    toll = io_traffic.read_toll_traffic().set_index("period")
    days = pd.Series(toll.index.days_in_month, index=toll.index)
    implied = toll.network_km * toll.imd * days / 1e6
    may, april = pd.Timestamp("2012-05-01"), pd.Timestamp("1996-04-01")
    both = toll[toll.year.isin([1996, 2012])]
    apart = (both.veh_km_millions / implied[both.index] - 1).abs() > 0.01
    assert list(both.index[apart]) == [april, may]
    assert toll.veh_km_millions[may] == toll.veh_km_millions[pd.Timestamp("2012-06-01")] == 1_362.75
    intensity = toll.veh_km_millions[april] * 1e6 / (toll.network_km[april] * days[april])
    register = (PROJECT_ROOT / "docs" / "data_sources.md").read_text(encoding="utf-8")
    assert (
        f"(1,362.75 million, where length, intensity and days give {implied[may]:,.0f}), and April "
        f"1996's average daily intensity, {toll.imd[april]:,.0f}, does not fit that month's "
        f"vehicle-kilometres, which give {intensity:,.0f}, the value the annual row agrees with"
    ) in register


def test_the_two_series_agree_on_the_shape_of_a_spanish_year() -> None:
    fuel = io_traffic.read_cores_fuel()
    toll = io_traffic.read_toll_traffic()
    window = slice("2000-01-01", "2007-11-01")
    a = fuel.set_index("period").road_fuel_tonnes.loc[window]
    b = toll.set_index("period").veh_km_millions.loc[window]
    assert len(a) == len(b) == 95
    seasonal_fuel = a.groupby(a.index.month).mean() / a.mean()
    seasonal_toll = b.groupby(b.index.month).mean() / b.mean()
    assert seasonal_fuel.corr(seasonal_toll) > 0.7
    assert seasonal_fuel.idxmax() == 7 and seasonal_toll.idxmax() == 8
    # The toll network is holiday traffic and swings far harder than national fuel sales, which
    # is why the seasons page treats the two as different measurements rather than one exposure.
    assert seasonal_toll.max() - seasonal_toll.min() > 3 * (
        seasonal_fuel.max() - seasonal_fuel.min()
    )


def test_measured_interurban_kilometres_parse_every_year_and_add_up() -> None:
    from dgt_stats.paths import ROAD_TRAFFIC_PATH

    if not ROAD_TRAFFIC_PATH.exists():
        pytest.skip("the Ministry's road-traffic series is not in data/raw")
    km = io_traffic.read_road_traffic().set_index("year")
    assert list(km.index) == list(range(2004, 2026))
    parts = km[list(io_traffic.ROAD_TRAFFIC_COLUMNS)].sum(axis=1)
    # The four types add up to the published total within 5 million vehicle-km in every year: the
    # 2009 row is 5 short, as in the 2023 edition, and no other year is more than 1 apart.
    gap = parts - km.total
    assert io_traffic.ROAD_TRAFFIC_SUM_TOLERANCE == 5
    assert gap.loc[2009] == -5 and (gap.drop(2009).abs() <= 1).all()
    # Two rows pinned to the printed table, so a shifted column cannot pass.
    assert km.loc[2023, "autovia_free_motorway"] == 140_043
    assert km.loc[2023, "conventional_heavy_share"] == pytest.approx(0.086)
    assert km.loc[2004, "total"] == 241_715
    # The 2025 edition adds 2024 and 2025 and revises 2021, most of it on autovías, with the
    # heavy-vehicle shares of conventional roads and of the whole network; toll motorways keep
    # the 2023 edition's figure.
    assert km.loc[2025, "total"] == 271_353
    assert km.loc[2024, "total"] == 262_020
    assert km.loc[2021, "total"] == 243_041
    assert km.loc[2021, "autovia_free_motorway"] == 128_712
    assert km.loc[2021, "toll_motorway"] == 13_563
    assert km.loc[2021, "conventional_heavy_share"] == pytest.approx(0.084)
    assert km.loc[2021, "heavy_share"] == pytest.approx(0.123)
    shares = [f"{name}_heavy_share" for name in io_traffic.ROAD_TRAFFIC_COLUMNS]
    assert km[shares].stack().between(0.03, 0.25).all()


def test_the_latest_year_of_measured_kilometres_is_partly_estimated() -> None:
    """The long-run notes say the latest year of the Ministry's series is partly estimated: the
    edition's own notes say some administrations sent no counts for it and their traffic was
    estimated."""
    import pymupdf

    from dgt_stats.paths import ROAD_TRAFFIC_PATH

    if not ROAD_TRAFFIC_PATH.exists():
        pytest.skip("the Ministry's road-traffic series is not in data/raw")
    latest = int(io_traffic.read_road_traffic().year.max())
    text = " ".join(" ".join(page.get_text().split()) for page in pymupdf.open(ROAD_TRAFFIC_PATH))
    assert re.search(rf"No se ha recibido datos de [^.]+ en {latest}\. Se ha estimado", text)
    assert f"Se ha estimado el tráfico {latest}" in text
    # The notes say the regional and provincial networks keep the year before's lengths, the
    # latest published: table 1.2.14's note (1).
    assert (
        f"el dato de longitud considerado corresponde al año {latest - 1} "
        "(último dato oficial publicado)"
    ) in text


def test_the_register_says_which_roads_the_measured_kilometres_leave_out() -> None:
    """docs/data_sources.md names the bodies whose roads table 1.2.14 leaves out and gives the
    Ministry's share as the estimate it is, not as a ceiling: note (1) of the edition."""
    import pymupdf

    from dgt_stats.paths import PROJECT_ROOT, ROAD_TRAFFIC_PATH

    if not ROAD_TRAFFIC_PATH.exists():
        pytest.skip("the Ministry's road-traffic series is not in data/raw")
    text = " ".join(" ".join(page.get_text().split()) for page in pymupdf.open(ROAD_TRAFFIC_PATH))
    (share,) = set(
        re.findall(
            r"administradas por los Ayuntamientos y otros organismos que según estimaciones de la "
            r"D\.G\.C\. puede ser el (\d+)% del tráfico total",
            text,
        )
    )
    register = " ".join((PROJECT_ROOT / "docs/data_sources.md").read_text(encoding="utf-8").split())
    assert (
        "Interurban roads run by municipalities and other bodies, which the Ministry estimates may "
        f"carry {share}% of all traffic, are not included"
    ) in register
    assert "covers interurban kilometres only, without the roads of municipalities and other" in (
        register
    )


def test_the_register_names_whose_traffic_the_latest_year_estimates() -> None:
    """docs/data_sources.md says whose traffic in the latest year table 1.2.15's notes estimate:
    the administrations of note (3), which sent no counts, grown with the regions' growth; the
    Balearic island councils whose latest counts are older, grown the same way (note 7); and other
    provincial councils, estimated from the councils' growth or from a curve fitted to the counts
    received (notes 4 and 5)."""
    import pymupdf

    from dgt_stats.paths import PROJECT_ROOT, ROAD_TRAFFIC_PATH

    if not ROAD_TRAFFIC_PATH.exists():
        pytest.skip("the Ministry's road-traffic series is not in data/raw")
    latest = int(io_traffic.read_road_traffic().year.max())
    text = " ".join(" ".join(page.get_text().split()) for page in pymupdf.open(ROAD_TRAFFIC_PATH))
    register = (PROJECT_ROOT / "docs/data_sources.md").read_text(encoding="utf-8")
    row = next(
        line
        for line in register.splitlines()
        if line.startswith(f"| `transportes/{ROAD_TRAFFIC_PATH.name}`")
    )
    row = row[row.index(f"The {latest} figures are partly estimated") :]
    # Note (3): every administration it names is named, in English where the name differs.
    named = re.search(rf"No se ha recibido datos de ([^.]+) en {latest}\.", text)
    assert named
    names = re.split(r", | y ", named.group(1))
    english = {"Andalucía": "Andalusia", "Aragón": "Aragon", "Cataluña": "Catalonia"}
    assert len(names) == 6 and "Álava" in names
    for name in names:
        assert english.get(name, name) in row, name
    assert f"the regions' growth from {latest - 1} to {latest} (note 3)" in row
    assert (
        "aplicando el crecimiento producido por el tráfico de las CCAA comparando el año "
        f"{latest - 1} y el año {latest}"
    ) in text
    # Note (7): the island councils whose latest counts are older, grown as in note (3).
    islands = re.search(
        r"Los datos de (\w+) y (\w+) son del año (\d{4}) y de (\w+) (\d{4}), incrementado como en "
        r"el punto 3\.",
        text,
    )
    assert islands
    first, second, year, third, third_year = islands.groups()
    assert (
        f"three Balearic island councils, {first}'s and {second}'s of {year} and {third}'s of "
        f"{third_year} (note 7)"
    ) in row
    # Notes (4) and (5): other provincial councils, by the growth of those that had counts or by
    # a curve fitted to the counts received; the register gives neither the growth nor the curve.
    assert (
        f"resultado del crecimiento {latest - 1}-{latest} de las diputaciones que disponían de "
        "datos"
    ) in text
    assert (
        f"Se ha estimado el tráfico {latest} mediante la curva polinómica" in text
        and f"basada en los datos de comunidades y diputaciones recibidos en {latest}" in text
    )
    assert (
        "other provincial councils is estimated from the growth of the councils that sent counts "
        "or from a curve fitted to the counts received (notes 4 and 5)"
    ) in row
    assert "1.68" not in row and "0.0066" not in row


def test_the_current_edition_records_what_it_revised() -> None:
    """The long-run notes state which years the current edition of the Ministry's series revised
    against the edition it replaced, which is no longer kept: the record must name the current
    edition and years that both editions hold."""
    from dgt_stats import labels
    from dgt_stats.paths import ROAD_TRAFFIC_PATH

    if not ROAD_TRAFFIC_PATH.exists():
        pytest.skip("the Ministry's road-traffic series is not in data/raw")
    replaced, years = io_traffic.ROAD_TRAFFIC_REVISIONS[labels.ROAD_TRAFFIC_YEAR]
    km = io_traffic.read_road_traffic()
    assert int(km.year.max()) == labels.ROAD_TRAFFIC_YEAR > replaced
    assert years and all(int(km.year.min()) <= year <= replaced for year in years)


def test_the_documents_name_the_years_estimated_in_their_own_editions() -> None:
    """Every year from the first the record names to the latest was partly estimated when first
    given, and docs/data_sources.md names the editions whose notes say so. The totals of the
    editions that are not archived are the 2025 edition's: it repeats them."""
    from dgt_stats import labels
    from dgt_stats.paths import PROJECT_ROOT

    years = io_traffic.ROAD_TRAFFIC_ESTIMATED_YEARS
    assert years == tuple(range(years[0], labels.ROAD_TRAFFIC_YEAR + 1))
    register = (PROJECT_ROOT / "docs/data_sources.md").read_text(encoding="utf-8")
    contract = (PROJECT_ROOT / "docs/DATA_CONTRACT.md").read_text(encoding="utf-8")
    for year in years[:-1]:
        assert f"`carreteras_{year}.pdf`" in register, year
    assert (
        f"The editions of {years[0]} to {years[-2]} did the same for their own last year, and "
        "later editions repeat those totals." in " ".join(contract.split())
    )
    assert not set(years) & set(io_traffic.ROAD_TRAFFIC_REVISIONS[labels.ROAD_TRAFFIC_YEAR][1])


def test_the_road_traffic_reader_requires_the_types_to_add_up(monkeypatch) -> None:
    """A row whose four types fall 5 million vehicle-km short of the published total, as the 2009
    row does, is read; one 6 short stops the reader."""

    class Page:
        def __init__(self, text: str) -> None:
            self.text = text

        def get_text(self) -> str:
            return self.text

    def table(short: int) -> list[Page]:
        # Printed as the table prints them: thousands with a point, decimals with a comma.
        lines = [io_traffic.ROAD_TRAFFIC_TABLE, io_traffic.ROAD_TRAFFIC_TITLE]
        for year, total in ((2004, 10_000), (2005, 11_000)):
            parts = (1_000, 5_000, 1_000, total - 7_000 - (short if year == 2005 else 0))
            cells = (cell for part in parts for cell in (f"{part:,}".replace(",", "."), "10,0"))
            lines += [str(year), *cells, f"{total:,}".replace(",", "."), "12,5"]
        return [Page("\n".join(lines))]

    monkeypatch.setattr(io_traffic.pymupdf, "open", lambda path: table(5))
    km = io_traffic.read_road_traffic().set_index("year")
    assert list(km.index) == [2004, 2005] and km.loc[2005, "conventional"] == 3_995
    assert km.loc[2005, "conventional_heavy_share"] == pytest.approx(0.1)
    monkeypatch.setattr(io_traffic.pymupdf, "open", lambda path: table(6))
    with pytest.raises(ValueError, match=r"do not add up to the total in \[2005\]"):
        io_traffic.read_road_traffic()


def test_road_fuel_does_not_depend_on_the_columns_it_does_not_read(tmp_path, monkeypatch) -> None:
    """The reader takes the two automotive subtotals and nothing else: a CORES release that
    relabels the biofuel shares beside them, which no analysis reads, gives the same series."""
    import openpyxl

    fuel = io_traffic.read_cores_fuel()
    assert list(fuel.columns) == [
        "period",
        "year",
        "month",
        "petrol_tonnes",
        "diesel_tonnes",
        "road_fuel_tonnes",
    ]
    workbook = openpyxl.load_workbook(CORES_FUEL_PATH)
    relabelled = 0
    for sheet in io_traffic.CORES_SHEETS:
        for row in workbook[sheet].iter_rows():
            for cell in row:
                if isinstance(cell.value, str) and cell.value.strip().startswith("% biocomb."):
                    cell.value = "share of biofuel"
                    relabelled += 1
    assert relabelled == 2
    copy = tmp_path / "cores.xlsx"
    workbook.save(copy)
    monkeypatch.setattr(io_traffic, "CORES_FUEL_PATH", copy)
    pd.testing.assert_frame_equal(io_traffic.read_cores_fuel(), fuel)


def test_the_cores_update_date_is_the_one_every_sheet_states(tmp_path, monkeypatch) -> None:
    """CORES's legal notice requires the date of last update beside its source notice. The date is
    read from the workbook, whose sheets all state it: a sheet with another date, or without the
    line, stops the reader rather than being passed over."""
    import openpyxl

    # The values as saved: the data sheets repeat the cover's line through a formula.
    workbook = openpyxl.load_workbook(CORES_FUEL_PATH, data_only=True)
    stated = {
        sheet.title: {
            str(row[0])
            for row in sheet.iter_rows(max_row=30, max_col=1, values_only=True)
            if "Actualizado" in str(row[0])
        }
        for sheet in workbook
    }
    updated = io_traffic.cores_updated()
    assert set(io_traffic.CORES_SHEETS) < set(stated)
    assert all(lines == {f"Actualizado el {updated:%d-%m-%Y}"} for lines in stated.values()), stated
    assert io_traffic.CORES_NOTICE == "Fuente CORES (www.cores.es)"
    assert io_traffic.cores_notice() == (
        f"Fuente CORES (www.cores.es), last updated {updated.day} {updated:%B %Y}"
    )

    read = io_traffic.cores_updated.__wrapped__
    for number, second in enumerate(("Actualizado el 14-09-2026", "Actualizado el 01-01-2020", "")):
        copy = tmp_path / f"{number}.xlsx"
        with pd.ExcelWriter(copy) as writer:
            for sheet, line in (("Inicio", "Actualizado el 14-09-2026"), ("Gasolinas", second)):
                frame = pd.DataFrame([["", ""], ["", "Consumo"], [line, ""], ["Año", "Mes"]])
                frame.to_excel(writer, sheet_name=sheet, header=False, index=False)
        monkeypatch.setattr(io_traffic, "CORES_FUEL_PATH", copy)
        if second == "Actualizado el 14-09-2026":
            assert read() == dt.date(2026, 9, 14)
        else:
            with pytest.raises(ValueError, match="do not state one date of last update"):
                read()
