"""Data sources and scope: what each source is, what it covers and what it cannot show.

How the results are produced from the sources, the checks on them and the assumptions tested are
on the methodology page (``data``).
"""

from __future__ import annotations

import re

import pandas as pd

from dgt_stats import (
    codes,
    dgt_coding,
    dgt_places,
    features,
    io_exposure,
    io_population,
    io_traffic,
    regions,
    risk_trends,
    validate,
)
from dgt_stats.emef.exposure import CONTEMPORARY_YEARS
from dgt_stats.emef.variables import DISTANCE_FROM, PROVINCE_FROM
from dgt_stats.exposure_risk import coverage
from dgt_stats.microdata import sources as microdata_sources
from dgt_stats.paths import RAW_DATA_DIR
from dgt_stats.site.components import (
    ALL_PAGES,
    DOCS_URL,
    SOURCE_REGISTER,
    _fmt_int,
    _fmt_pct,
    _join,
    _pct_at_most,
    downloads,
    esc,
    read_table,
    render_page,
    summary,
    table,
)
from dgt_stats.site.regional_common import _check, _year_label

TITLES = dict(ALL_PAGES)

# What the files do not record, each with what they hold instead. The first item of each pair
# is the subject; the second says what the files contain.
SCOPE: tuple[tuple[str, str], ...] = (
    (
        "Vehicle speeds",
        "No file records how fast a vehicle was travelling; the Catalan file's speed field is "
        "the posted limit of the road.",
    ),
    (
        "People and vehicles in Catalan crashes",
        "Catalonia publishes one row per crash and no linked person or vehicle records.",
    ),
    (
        "Alcohol and drug tests",
        "Barcelona records alcohol and drugs as causes the police attributed to a crash; no "
        "crash or person record holds a test result. DGT's speed report counts, by year, the "
        "crashes in which every driver was tested and at least one was positive for alcohol.",
    ),
    (
        "Individual people across Spain",
        "Person records exist only for Barcelona.",
    ),
    (
        "Who did what in a Barcelona crash",
        "The driver-cause and vehicle tables do not identify the person or vehicle concerned.",
    ),
    (
        "Road design and crash sites",
        "DGT's records locate a crash by road, kilometre point and municipality, without "
        "coordinates, detailed road geometry or traffic volume.",
    ),
    (
        "Rates per kilometre from the regional crash records",
        "Neither regional crash file has a measure of travel, so Catalonia's rates are per "
        "resident, at province level. Barcelona has rates per kilometre for car drivers by age "
        "on working days only, from the EMEF survey's kilometres driven inside the city, matched "
        'to the crash records in total, not record by record (<a href="drivers.html">Drivers</a>).',
    ),
)


def _words(number: int) -> str:
    """A count under ten in words, as in running prose."""
    words = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
    return words[number - 1] if 1 <= number <= len(words) else _fmt_int(number)


def _span(years: list[int]) -> str:
    """'a–b' for consecutive years, 'a and b' (or a list) otherwise."""
    years = sorted(set(years))
    if len(years) == 1:
        return str(years[0])
    if years == list(range(years[0], years[-1] + 1)):
        return f"{years[0]}–{years[-1]}"
    return _join([str(year) for year in years])


def _raw_years(prefix: str, contains: str = "") -> list[int]:
    """The years in the names of the raw files under ``data/raw/<prefix>``, read from the
    manifest."""
    paths = [
        row["path"]
        for row in microdata_sources.read_manifest()
        if row["path"].startswith(prefix) and contains in row["path"]
    ]
    years = sorted({int(year) for path in paths for year in re.findall(r"\d{4}", path)})
    _check(bool(years), "sources", f"the manifest dates the files under {prefix}")
    return years


def _span_of(values: pd.Series) -> str:
    years = pd.to_numeric(values, errors="coerce").dropna().astype(int)
    return _span(list(years))


def _source_table(numbers: dict[str, str]) -> str:
    stats_years = _raw_years("dgt/tables/chapters/") + _raw_years("dgt/tables/tablas_estadisticas")
    census_years = _raw_years("dgt/census/")
    census_text = min(_raw_years("dgt/census/censo_conductores"))
    # The census tables give car-licence holders by age and sex as combinations of licence
    # classes, then as the census total less the drivers without a B permit (io_exposure).
    combinations = io_exposure.CENSUS_CLASS_COMBINATION_YEARS
    car_tables = _span([*combinations, *io_exposure.CENSUS_B_TABLE_YEARS])
    km_years = _raw_years("dgt/km_itv_")
    km_owner = _span(_raw_years("dgt/km_itv_", "edad_propietario"))
    km_type = _span_of(read_table("q6_rates_2022").year)
    # The years whose crashes the vehicles page also sets against their own kilometres (table 5).
    km_own = _span_of(read_table("q6_ratios_by_exercise").year)
    _check(
        len(km_years) >= 2 and km_type != km_owner and int(km_owner) == max(km_years),
        "sources",
        "kilometre releases of different years, the earliest used by vehicle type and the latest "
        "by owner's age",
    )
    # DGT's yearly kilometre exercises, which the latest release sets side by side.
    exercises = read_table("risk_km_crosscheck")
    exercise_years = [int(year) for year in exercises.year]
    same_approach = exercises.comparable_with_year_before.astype(bool).tolist()
    _check(
        set(km_years) <= set(exercise_years)
        and len(exercise_years) >= 3
        and same_approach == [False, True] + [False] * (len(exercise_years) - 2),
        "sources",
        "the releases are among yearly exercises, of which the second followed the approach of "
        "the first and each later one used another method",
    )
    residents = _span([int(year) for year in io_population.read_population().year.unique()])
    single_ages = _span(
        [
            int(year)
            for year in pd.read_csv(
                RAW_DATA_DIR / "ine" / "ine_poblacion_edad_simple_sexo.csv", usecols=["year"]
            ).year.unique()
        ]
    )
    # The microdata only: the archived methodology report covers earlier years the study lacks.
    editions = _raw_years("emef/", "_persons")
    emef_years = _span(editions)
    _check(
        editions[0] < PROVINCE_FROM <= editions[-1],
        "sources",
        "the mobility survey's editions cover the fare area at first and the province later",
    )
    edm_year = _span(_raw_years("crtm/"))
    toll_from = int(io_traffic.read_toll_traffic().year.min())
    # The MOVILIA surveys behind the weekend and long-distance age mixes, and the employment
    # benchmark, which enter the ranges of the rates per km by driver age.
    movilia = sorted(
        re.findall(r"MOVILIA (\d{4})", f"{coverage.MOVILIA_DAILY} {coverage.MOVILIA_LONG}")
    )
    benchmark = read_table("emef_employment_benchmark")
    census = benchmark[benchmark.source.str.startswith("census")]
    _check(
        len(movilia) == 2 and len(census) == 1,
        "sources",
        "two MOVILIA surveys enter the ranges and there is one census benchmark",
    )
    rows = [
        (
            "National crash records",
            "DGT",
            f"Spain, every province, {numbers['dgt_span']}",
            f"One row per crash with at least one victim ({numbers['dgt_rows']} crashes).",
            "Counts and shares by zone and road type; the association analysis of crash "
            "circumstances.",
        ),
        (
            "Yearbook series",
            "DGT",
            f"Spain and its provinces, {numbers['yearbook_span']}",
            "Annual, monthly and provincial totals of crashes and casualties.",
            "National trends and seasons; the points-licence study; the totals the crash records "
            "are checked against.",
        ),
        (
            "Statistical tables",
            "DGT",
            f"Spain, {_span(stats_years)}",
            "Drivers involved and killed by age, sex and vehicle; vehicles involved by type; "
            "drivers by recorded infraction.",
            "Drivers and vehicles in crashes, including the car drivers by age behind the rates "
            "per kilometre by driver age; drivers recorded with a speed infraction.",
        ),
        (
            "Speed-factor report",
            "DGT",
            f"Spain outside Catalonia and the Basque Country, {numbers['factor_span']}",
            "Injury crashes with each police-recorded factor, and deaths in those with speed.",
            "Speed and the other recorded factors; never added to national totals.",
        ),
        (
            "Driver census",
            "DGT",
            f"Spain by province, {_span(census_years)}",
            "Licence holders by province, sex and age band; holders of a car licence (B permit) "
            f"by age and sex in the tables for {car_tables} (to {max(combinations)} as "
            f"combinations of the classes held) and in the text files from {census_text}.",
            "Rates per licence holder; car-licence holders by age and sex for the analysis of "
            "car drivers.",
        ),
        (
            "Kilometre estimates",
            "DGT",
            f"Spain, {_span(km_years)}",
            "Circulating fleet and mean annual kilometres by vehicle type, from the odometer "
            f"readings of roadworthiness inspections, in {_words(len(km_years))} of DGT's "
            f"{_words(len(exercise_years))} yearly releases; the latest sets the mean kilometres "
            "and the vehicle-kilometres of every exercise side by side, and gives kilometres by "
            "the owner's age band.",
            f"The national car-kilometre total behind the rates per kilometre by driver age "
            f"({km_owner}), of which company-registered cars are a part; rates per kilometre by "
            f"vehicle type ({km_type}), and each year's ratios to cars on its own kilometres "
            f"({km_own}).",
        ),
        (
            "Resident population",
            "INE",
            f"Spain by province, {residents}",
            "Residents by five-year age group and sex.",
            "Rates per resident; crashes per resident by province.",
        ),
        (
            "Population by single year of age",
            "INE",
            f"Spain, {single_ages}",
            "Residents of Spain by single year of age and sex.",
            "The population the survey age profiles are applied to for the national rates per "
            "kilometre by driver age.",
        ),
        (
            "Working-day mobility survey (EMEF)",
            "Autoritat del Transport Metropolità, Idescat and Institut Metròpoli",
            f"Barcelona area, working days, {emef_years}",
            "Public-use microdata of residents aged 16 and over (of the area of the ATM's "
            f"integrated fares to {PROVINCE_FROM - 1}, of the province of Barcelona since "
            f"{PROVINCE_FROM}): one row per respondent and per trip, with sex, age group and mode "
            f"and, from {DISTANCE_FROM}, the trip's straight-line distance in bands.",
            f"Car-driving kilometres by age, from the respondents of the {_span(CONTEMPORARY_YEARS)} "
            "editions, their trip distances estimated by a model fitted on every edition from "
            f"{DISTANCE_FROM}: the age profile behind the national rates per kilometre by driver "
            "age, and the kilometres driven inside Barcelona city behind its working-day rates.",
        ),
        (
            "Madrid household travel survey (EDM2018)",
            "Consorcio Regional de Transportes de Madrid",
            f"Comunidad de Madrid, Monday to Thursday, {edm_year}",
            "Public microdata: respondents with exact age and sex, and their trips as car "
            "drivers with distance.",
            "The split of driving between ages 65 to 74 and 75 and over, and a second age profile "
            "for the national rates per kilometre by driver age.",
        ),
        (
            "Mobility survey of Spain (MOVILIA)",
            "Ministerio de Transportes",
            f"Spain, {movilia[0]} and {movilia[1]}",
            "Published tables: trips by main mode and type of day, by age and by province, and "
            f"residents by province ({movilia[0]}); car journeys over 50 km by age "
            f"({movilia[1]}).",
            "Age mixes for weekend days and for long car journeys, given to the kilometres the "
            "working-day survey does not cover, and a measure of Spain's car travel per resident "
            "against the province of Barcelona's, in the ranges of the rates per kilometre by "
            "driver age.",
        ),
        (
            "Population census, relation with economic activity",
            "Idescat",
            f"Catalonia, 1 January {int(census.year.iloc[0])}",
            "Employed residents aged 65 and over.",
            "A check on the share of the EMEF's older respondents in work.",
        ),
        (
            "Road fuel",
            "CORES",
            f"Spain, monthly; the analysis uses {numbers['fuel_span']}",
            "Tonnes of automotive petrol and diesel sold, biofuels included.",
            "The traffic denominator of the national trends and seasons.",
        ),
        (
            "Toll-motorway traffic",
            "Ministerio de Transportes",
            f"State toll motorways, monthly from {toll_from}",
            "Average daily traffic and vehicle-kilometres on the toll network.",
            "A traffic index beside deaths by month; never a denominator.",
        ),
        (
            "Interurban vehicle-kilometres",
            "Ministerio de Transportes",
            f"State, regional and provincial road networks, {numbers['km_span']}",
            "Vehicle-kilometres by road type.",
            "Interurban deaths per measured kilometre, overall and by road type.",
        ),
        (
            "Catalan crash records",
            "Servei Català de Trànsit",
            f"Catalonia, {numbers['cat_span']}",
            "One row per crash with at least one death or serious injury "
            f"({numbers['cat_rows']} crashes).",
            "The analysis of Catalan crashes; the Catalan severity model and its tests.",
        ),
        (
            "Barcelona crash records",
            "Ajuntament de Barcelona (Guàrdia Urbana)",
            f"Barcelona city, {numbers['bcn_year']}",
            f"Six linked tables: {numbers['bcn_crashes']} crashes, {numbers['bcn_people']} "
            "person records, vehicle records, crash types and recorded causes.",
            "The analysis of Barcelona crashes and people; monthly totals beside DGT's records of "
            "the city; car drivers involved per kilometre by age on working days, with the EMEF.",
        ),
    ]
    frame = pd.DataFrame(
        rows, columns=["Source", "Published by", "Coverage", "Records", "Used for"]
    )
    page = f'<a href="long-run.html">{esc(TITLES["long-run"])}</a>'
    long_run = read_table("longrun_projection_sensitivity")
    _check(
        long_run.variant.eq("deaths_24h").any(),
        "sources",
        "the long-run trends have a 24-hour sensitivity test",
    )
    earlier, changed, later = exercise_years[:2], exercise_years[2], exercise_years[3:]
    exercise_list = _join([str(year) for year in exercise_years])
    _check(
        risk_trends.KM_REPORT_2023_TITLE.endswith(str(earlier[1]))
        and risk_trends.KM_REPORT_2024_TITLE.endswith(str(changed))
        and all(
            getattr(risk_trends, f"KM_REPORT_{year}_TITLE").endswith(str(year)) for year in later
        ),
        "sources",
        "each DGT kilometre report is cited for the exercise it describes",
    )
    _check(
        all(year in risk_trends.KM_LATER_EXERCISES for year in later),
        "sources",
        "each exercise after the change of method is described from its own report",
    )
    later_text = "".join(
        f" The {year} exercise followed the {year - 1} method but fitted its models to the "
        f"inspections of {year} only, with {risk_trends.KM_LATER_EXERCISES[year][0]}: "
        f"{risk_trends.KM_LATER_EXERCISES[year][1]}. Its report claims comparability with "
        f"{year - 1} for its cleaned inspection readings, not for the modelled kilometres, so it "
        "is an exercise of its own "
        f'(DGT, <a href="{getattr(risk_trends, f"KM_REPORT_{year}_URL")}">'
        f"{getattr(risk_trends, f'KM_REPORT_{year}_TITLE')}</a>, pp. 4, 7 and 12)."
        for year in later
    )
    return (
        table(frame, "Sources used in the study.")
        + "<p>The yearbook series and the statistical tables count deaths within 30 days. The "
        "yearbook's deaths within 24 hours are used only to check the crash records and in "
        f"a sensitivity test on {page} "
        '(<a href="data.html#definitions">definitions</a>).</p>'
        '<p id="kilometre-estimates">DGT has estimated the kilometres in '
        f"{_words(len(exercise_years))} yearly exercises, for {exercise_list}. Those for "
        f"{earlier[0]} and {earlier[1]} fitted models to the inspections of several years and "
        f"gave every vehicle the model's estimate. The {earlier[1]} exercise followed the "
        f"approach of {earlier[0]}, with the models refitted on a partly different set of "
        "inspection years and some variables changed (DGT, "
        f'<a href="{risk_trends.KM_REPORT_2023_URL}">{risk_trends.KM_REPORT_2023_TITLE}</a>, '
        f"pp. 4, 11 and 12). The {changed} exercise used a different method: the inspections of "
        f"{changed} only, a new filter on extreme values and new variables, with each vehicle's "
        "observed reading kept wherever a valid one exists. DGT "
        "says the change produced differences in some values (DGT, "
        f'<a href="{risk_trends.KM_REPORT_2024_URL}">{risk_trends.KM_REPORT_2024_TITLE}</a>, '
        f"pp. 4, 7 and 14; the {earlier[0]} report is cited in the "
        f'<a href="{SOURCE_REGISTER}">source register</a>).{later_text} The study therefore '
        f'compares only {earlier[0]} with {earlier[1]} (<a href="data.html#long-run-method">'
        'long-run notes</a>, <a href="vehicles.html#own-kilometres">vehicles page</a>) and uses '
        "one exercise for each rate per kilometre: "
        f"{km_type} by vehicle type, with each later year's ratios to cars on that year's own, "
        f"and {km_owner} by driver age.</p>"
    )


def _crash_records(numbers: dict[str, str]) -> str:
    return (
        '<h2 id="crash-records">The three sets of crash records</h2>'
        "<p>DGT's national file has one row per crash with at least one victim. It records the "
        "place, time, road and conditions, and counts the victims by severity, with deaths both "
        "within 24 hours and within 30 days. It has no rows for drivers, vehicles or people, so "
        "the analysis of drivers uses DGT's aggregate tables.</p>"
        "<p>The Catalan file has one row per crash with at least one death or serious injury: "
        f"{numbers['cat_fatal']} of its {numbers['cat_rows']} crashes ({numbers['cat_share']}) "
        "were fatal. Deaths are counted within 24 hours, and there is no crash identifier. Its "
        "“influence” fields record whether the police judged that a condition, such as fog or "
        "wind, influenced the crash.</p>"
        f"<p>Barcelona's Guàrdia Urbana publishes six tables for {numbers['bcn_year']} that "
        f"share a case number: crashes ({numbers['bcn_crashes']}, of which "
        f"{numbers['bcn_no_victim']} record no victim), crash types, contributing factors, "
        f"driver causes, people ({numbers['bcn_people']} records) and vehicles "
        f"({numbers['bcn_vehicles']} records). The person table records the injury of each "
        "person it holds, with deaths within 24 hours kept apart from later deaths: "
        f"{numbers['bcn_dead_24h']} people died within 24 hours and {numbers['bcn_dead_later']} "
        "later, and "
        f"{numbers['bcn_serious']} were seriously injured; {numbers['bcn_not_recorded']} person "
        "records carry no severity. The crash table classifies at 24 hours, so its "
        f"{numbers['bcn_serious_crash_table']} serious injuries include the "
        f"{numbers['bcn_dead_later']} later deaths. The vehicle table has more rows than the "
        f"crash table reports vehicles ({numbers['bcn_reported']}), so a vehicle row is not a unique "
        "vehicle.</p>"
    )


def _meeting(cat_dgt: pd.DataFrame) -> str:
    equal = int((cat_dgt.ratio_fatal_24h == 1).sum())
    _check(equal == len(cat_dgt), "sources", "fatal counts equal DGT's in every province-year")
    period = _span_of(cat_dgt.year)
    return (
        '<h2 id="no-linkage">No record is linked across sources</h2>'
        "<p>The files share no identifier, and crashes are not matched on date or place. The "
        "Catalan file's fatal crashes equal DGT's crashes with a death within 24 hours in every "
        f"province and year of {period} "
        '(<a href="catalonia.html#dgt-agreement">Catalonia</a>). Barcelona\'s crash and person '
        "tables are set beside DGT's records of the city in totals by month only "
        '(<a href="data.html#barcelona-dgt">methodology</a>). No other source records all the '
        "inputs of the Catalan severity model (DGT's records lack the posted limit and the kinds "
        "of vehicle involved), so it is tested only within the Catalan file "
        f'(<a href="severity-models.html">{esc(TITLES["severity-models"])}</a>). The rates per '
        "kilometre by driver age divide the number of drivers in each age group by the group's "
        "kilometres: for Spain, DGT's car kilometres shared out between the ages by two travel "
        "surveys; inside Barcelona, kilometres estimated from one of them "
        '(<a href="drivers.html">Drivers</a>).</p>'
    )


def _audit() -> str:
    regional = read_table("dgt_audit_regional")
    junctions = read_table("dgt_audit_junction_coding")
    # What counts as unrecorded: blank fog and wind fields are the recorded "no", and the junction
    # fields apply at a junction and, away from one, only where a value is recorded
    # (``dgt_coding.statuses``): some crashes flagged away from a junction, not all of them. The
    # few crashes with no flag keep their junction fields, so fields that applied only at a
    # junction would apply to every crash not flagged away from one, and to no other.
    shares = regional.set_index("field")
    not_away = 1 - float(junctions.away_from_junction.sum() / junctions.crashes.sum())
    _check(
        all(dgt_coding.presence_field(f) for f in ("CONDICION_NIEBLA", "CONDICION_VIENTO"))
        and float(shares.loc[["CONDICION_NIEBLA", "CONDICION_VIENTO"]].unrecorded_share.max()) == 0
        and {"NUDO_INFO", *codes.PRIORI_COLUMNS} == set(dgt_coding.JUNCTION_FIELDS)
        and bool(
            shares.loc[list(dgt_coding.JUNCTION_FIELDS)]
            .applies_share.between(not_away, 1, inclusive="neither")
            .all()
        ),
        "sources",
        "the fog and wind fields are filled in only when present; the junction fields apply "
        "at a junction and, away from one, only where a value is recorded",
    )
    priority = regional[regional.field.str.startswith("PRIORI_")]
    others = regional[~regional.field.str.startswith("PRIORI_")]
    _check(
        not priority.empty and not priority.comparable_across_provinces.astype(bool).any(),
        "sources",
        "the right-of-way fields are not recorded alike across provinces",
    )
    # The right-of-way flags answer one question in several columns unrecorded together,
    # so they count as one field.
    fields = len(others) + 1
    uneven = int((~others.comparable_across_provinces.astype(bool)).sum()) + 1
    _check(
        float(priority.unrecorded_share.max() - priority.unrecorded_share.min()) < 0.01,
        "sources",
        "the right-of-way flags are unrecorded together",
    )
    _check(0 < uneven < fields, "sources", "some fields are recorded alike and some are not")
    # The junction flag of the Catalan provinces' records, inverted from one year to the last.
    inverted = junctions[junctions.junction_flag_inverted.astype(bool)]
    inverted_from = int(inverted.year.min())
    catalan = set(junctions[junctions.catalan.astype(bool)].province)
    matched = dgt_coding.catalan_junction_years(junctions)
    flipped = matched[matched.junction_flag_inverted.astype(bool)]
    _check(
        set(inverted.province) == catalan
        and set(inverted.year) == set(range(inverted_from, int(junctions.year.max()) + 1))
        and len(inverted) == len(catalan) * len(set(inverted.year))
        and not flipped.empty
        and bool((flipped.dgt_at_junction_matches == "between junctions").all())
        and bool(
            (
                matched[~matched.junction_flag_inverted.astype(bool)].dgt_at_junction_matches
                != "between junctions"
            ).all()
        ),
        "sources",
        "only the Catalan provinces' records have the junction flag inverted, every year from "
        "the first to the last, and there DGT's junction crashes are the Catalan file's crashes "
        "between junctions",
    )
    worst_without = float(priority.province_max_without_inverted_junction_years.max())
    # The junction type is uneven only through the Catalan provinces' inverted years.
    junction_type = shares.loc["NUDO_INFO"]
    junction_without = float(junction_type.province_spread_without_inverted_junction_years)
    _check(
        not bool(junction_type.comparable_across_provinces)
        and junction_without <= dgt_coding.MAX_REGIONAL_SPREAD,
        "sources",
        "the junction type varies across provinces only through the inverted junction flag",
    )
    _check(
        worst_without < float(priority.province_max.max())
        and worst_without > dgt_coding.MAX_REGIONAL_SPREAD,
        "sources",
        "without the inverted years the right-of-way fields are still recorded unevenly",
    )
    coding = read_table("gen_coding_by_region").set_index(["region", "year"]).sort_index()
    cat_codes = coding.loc["Catalonia"]
    switch = int(cat_codes[cat_codes.road_type_5_dual_carriageway.eq(0)].index.min())
    _check(
        bool(
            (
                cat_codes.loc[: switch - 1].road_type_6_single_carriageway
                < 0.01 * cat_codes.loc[: switch - 1].road_type_5_dual_carriageway
            ).all()
        ),
        "sources",
        "the Catalan records code conventional roads their own way",
    )
    # The latest year's recodings, which the data page sets out (``data._recodings``).
    recodings = read_table("dgt_audit_recodings").set_index("year")
    recoded_year = int(recodings.index.max())
    latest, earlier = recodings.loc[recoded_year], recodings.loc[: recoded_year - 1]
    crossing = dgt_coding.urban_crossing_falls(recodings.reset_index()).set_index("year")
    # The years the latest records are read against: every year of the span the sentence gives.
    crossing_before = [int(year) for year in crossing.loc[recoded_year, "reference"]]
    unnamed = recodings.catalan_interurban_unnamed / recodings.catalan_interurban_crashes
    _check(
        float(latest.catalan_state_road_coded_state)
        < 0.1 * float(latest.catalan_state_road_crashes)
        and bool(
            (
                earlier.catalan_state_road_coded_state > 0.5 * earlier.catalan_state_road_crashes
            ).all()
        )
        and float(latest.catalan_c_road_deaths_regional) < 0.5 * float(latest.catalan_c_road_deaths)
        and bool(
            (earlier.catalan_c_road_deaths_regional > 0.5 * earlier.catalan_c_road_deaths).all()
        )
        and int(latest.rondes_read_interurban) > 0
        and bool(crossing.loc[recoded_year, "flagged"])
        and crossing_before == list(range(crossing_before[0], recoded_year))
        and float(unnamed.loc[recoded_year]) > float(unnamed.loc[: recoded_year - 1].max())
        and 0.2 < float(latest.island_zero_mainland) / float(latest.mainland_crashes) < 0.3,
        "sources",
        "in the latest year, unlike every year before, the Catalan records code nearly all "
        "State-road crashes and most C-road deaths as another body's, Barcelona's rondes as urban "
        "roads and, set against each of the years just before, far fewer crashes on numbered roads "
        "as on urban crossings, and name no road for a larger share of their interurban crashes, "
        "and about a quarter of crashes outside the island provinces carry the island code 0",
    )
    # The fields the Catalan provinces' national records fill in according to the outcome, which
    # the association analysis leaves unread there (its technical notes give the evidence).
    recording = read_table("q3_outcome_recording")
    in_catalonia = recording[recording.catalan.astype(bool)].sum(numeric_only=True)
    elsewhere = recording[~recording.catalan.astype(bool)].sum(numeric_only=True)

    def share(counts: pd.Series, group: str, part: str, whole: str) -> float:
        return float(counts[f"{group}_{part}"]) / float(counts[f"{group}_{whole}"])

    def daylight(counts: pd.Series, group: str) -> float:
        return share(counts, group, "dark_hours_daylight", "dark_hours")

    _check(
        set(features.OUTCOME_FILLED_FIELDS) == {"alignment", "surface", "lighting"}
        and share(in_catalonia, "other", "off_street_alignment_unknown", "off_street") > 0.95
        and share(in_catalonia, "severe", "off_street_alignment_unknown", "off_street") < 0.5
        and share(elsewhere, "other", "off_street_alignment_unknown", "off_street") < 0.05
        and share(in_catalonia, "severe", "rain_dry", "rain") > 0.5
        and share(in_catalonia, "other", "rain_dry", "rain") < 0.1
        and share(elsewhere, "severe", "rain_dry", "rain") < 0.1
        and daylight(in_catalonia, "severe") > 2 * daylight(in_catalonia, "other")
        and daylight(elsewhere, "severe") < daylight(elsewhere, "other"),
        "sources",
        "the Catalan provinces' national records fill road alignment, road surface and lighting "
        "in according to the outcome, and the rest of Spain's records taken together show none "
        "of the three patterns",
    )
    # The crash type, the urban-motorway zone and some missing values, coded their own way by some
    # records in some years (data.html's coding breaks).
    _check(
        all(
            dgt_coding.regional_break_checks(
                read_table("dgt_audit_place_coding"), read_table("dgt_audit_fall_coding")
            ).values()
        ),
        "sources",
        "Barcelona city's, Madrid city's, the Basque Country's, Andalusia's and the Catalan "
        "provinces' records code the crash type, the zone or some missing values their own way "
        "in some years",
    )
    # The fields whose unrecorded share differs between crashes with a death and the others by the
    # recording rule's factor, in the Catalan records or the rest of Spain's; and, outside
    # Catalonia, how many still do within the street or the interurban zone, where the place is
    # held fixed.
    outcome = read_table("dgt_audit_outcome_recording")
    dependent = dgt_coding.outcome_dependent_fields(outcome)
    marked = outcome[outcome.zone.eq("all zones") & outcome.outcome_dependent.astype(bool)]
    lower = marked.groupby("field_group").ratio_fatal_to_not_fatal.max() < 1
    _check(
        set(lower.index) == set(dependent) and lower.sum() > len(lower) / 2,
        "sources",
        "in most fields recorded according to the outcome, crashes with a death are unrecorded "
        "less often",
    )
    rest = "rest of Spain"
    rest_dependent = dgt_coding.outcome_dependent_fields(outcome, region=rest)
    rest_within = sorted(
        set(dgt_coding.outcome_dependent_fields(outcome, "urban streets", rest))
        | set(dgt_coding.outcome_dependent_fields(outcome, "interurban roads", rest))
    )
    rest_rows = outcome[outcome.region.eq(rest) & outcome.field_group.isin(rest_dependent)]
    by_zone = rest_rows.pivot_table(
        index="field",
        columns="zone",
        values=["unrecorded_share_fatal", "unrecorded_share_not_fatal"],
    ).dropna()
    _check(
        0 < len(rest_within) < len(rest_dependent)
        and set(rest_within) <= set(rest_dependent)
        and all(
            (by_zone[(share, "interurban roads")] < by_zone[(share, "urban streets")]).all()
            for share in ("unrecorded_share_fatal", "unrecorded_share_not_fatal")
        )
        and all(
            dgt_coding.zone_mix(outcome, field) for field in dgt_coding.OUTCOME_GAP_FIELDS.values()
        ),
        "sources",
        "outside Catalonia interurban crashes are recorded more fully in every field that passes "
        "the test, most of the weather and surface gap comes from the mix of zones, and fewer "
        "fields pass the test within one zone",
    )
    # The cities whose records fill the junction, the lighting, the weather or the road surface in
    # according to the outcome on their streets in a year or two, which the association analysis
    # leaves unread there (``features.city_year_rows``).
    city_years = read_table("q3_city_year_recording")
    flagged = city_years[city_years.not_read.astype(bool)]
    cells = features.city_years_not_read(city_years)
    cell_fields = [name for name in features.PREDICTORS if name in set(flagged.field)]
    _check(
        not flagged.empty
        and bool(flagged.city.fillna("").ne("").all())
        and bool((flagged.zone == "street").all())
        and bool((flagged.ratio_severe_to_other < 1).all())
        and bool((features.cell_p_values(flagged) < features.CELL_ALPHA).all())
        and set(cell_fields) <= set(features.CITY_YEAR_FIELDS)
        and cells.year.groupby(cells.city).nunique().max() <= 2,
        "sources",
        "some cities' records fill the junction, the lighting, the weather or the road surface in "
        "according to the outcome on their streets, in a year or two each, by gaps too large to be "
        "chance",
    )
    # The source register says what the national records are used for; the page's closing
    # sentence must say the same.
    register = read_table("source_comparison")
    used_for = register[
        register.source.eq("DGT crash microdata") & register.question.eq("used for")
    ].answer
    _check(
        len(used_for) == 1 and "province and year comparisons" in str(used_for.iloc[0]),
        "sources",
        "the source register, like the page, uses the national records to compare provinces and "
        "years",
    )
    fields_or = [f"the {features.PREDICTOR_LABELS[name].lower()}" for name in cell_fields]
    fields_or_text = (
        fields_or[0] if len(fields_or) == 1 else ", ".join(fields_or[:-1]) + " or " + fields_or[-1]
    )
    # The regions besides Catalonia whose records move crashes from one road group to another
    # within a zone from one year to the next (``dgt_coding.road_group_breaks``), as data.html's
    # coding breaks name them.
    moves = read_table("dgt_audit_road_breaks")
    movers = [
        regions.possessive(name)
        for name in sorted(set(moves.community.astype(str)) - {"Catalonia"})
    ]
    _check(
        bool(movers),
        "sources",
        "the records of some regions besides Catalonia move crashes from one road group to "
        "another within a zone in some years",
    )
    movers_text = _join(movers)
    # The regions whose crashes in towns move through the towns their records cover, as the data
    # page's first coding break names them (``dgt_places.region_moves``).
    towns = read_table("dgt_audit_town_coverage")
    covered = dgt_places.region_moves(towns)
    _check(
        covered.community.nunique() > 1,
        "sources",
        "the towns whose crashes the records cover change from year to year, enough to move the "
        "crashes in towns of several regions",
    )
    # The other changes of the latest records (the placeholder records and the Basque fall in
    # crashes in towns), and the regions whose records recode their numbered roads' owner for
    # one year, as the data page lists them (``data._recodings``, ``data._owner_recodes``).
    placeholders = int(latest.placeholder_records)
    basque_falls = [
        fall
        for fall in dgt_coding.basque_town_falls(recodings.reset_index())
        if fall["year"] == recoded_year
    ]
    _check(
        all(
            dgt_places.recording_evidence(towns, list(fall["capitals"]), recoded_year)
            for fall in basque_falls
        ),
        "sources",
        "the records show that part of the Basque fall in crashes in towns is in their recording",
    )
    recodes = dgt_coding.owner_recodes(read_table("dgt_audit_detectors"))
    _check(
        placeholders > 0
        and int(earlier.placeholder_records.sum()) == 0
        and len(set(recodes.year)) <= 1,
        "sources",
        "the placeholder records are all of the latest year, and the one-year owner recodes of "
        "the regions no name rule reads fall in one year",
    )
    recodes_text = (
        f" In {int(recodes.year.iloc[0])} the records of "
        + _join(
            [
                f"the {name}" if name in regions.WITH_ARTICLE else name
                for name in sorted(set(recodes.community))
            ]
        )
        + f" put more than {_words(dgt_coding.OWNER_RECODE_FACTOR)} times as many of their "
        "crashes on numbered roads off the measured networks as in any of the "
        f"{_words(dgt_coding.OWNER_RECODE_YEARS)} years before "
        '(<a href="data.html#coding-breaks">coding breaks</a>).'
        if not recodes.empty
        else ""
    )
    # The crash records against DGT's published totals: crashes, victims and deaths are equal in
    # every row, and the vehicles involved fall short in some years, within the check's tolerance.
    validation = read_table("validation")
    apart = validate.unequal_checks(validation)
    short = apart[apart.check == "table_2_3_vehicles"].sort_values("year")
    _check(
        set(validate.CRASH_TOTAL_CHECKS) <= set(validation.check)
        and not apart.check.isin(validate.CRASH_TOTAL_CHECKS).any()
        and not short.empty
        and bool((short.gap < 0).all()),
        "sources",
        "the crash records equal DGT's published crashes, victims and deaths in every check, and "
        "fall short of its published vehicles involved in some years",
    )
    missing = _join([f"{_fmt_int(-row.gap)} in {int(row.year)}" for row in short.itertuples()])
    severity = f'<a href="severity.html">{esc(TITLES["severity"])}</a>'
    return (
        '<h2 id="uneven-recording">Uneven recording in the national crash records</h2>'
        "<p>DGT's national crash file matches DGT's published crashes, victims and deaths exactly, "
        "and its published vehicles involved to within "
        f"{_pct_at_most(short.relative_gap.max(), 2)} ({missing.replace(' in ', ' short in ', 1)}; "
        '<a href="data.html#checks">checks on the data</a>), which makes it the source for '
        "national counts and trends. Comparing provinces, or one province's years, also needs "
        "records that cover the same towns and fields that mean the same, and three things differ: "
        "the towns whose crashes the records cover change from year to year, enough to move the "
        f"crashes in towns of {_words(covered.community.nunique())} regions by "
        f"{_fmt_pct(dgt_places.REGION_MOVE, 0)} or more in some years "
        '(<a href="data.html#coding-breaks">coding breaks</a>); provinces leave fields unrecorded '
        "at very different rates; and some records code some fields their own way, the four "
        "Catalan provinces' most of all.</p>"
        "<p>A field counts as unrecorded when it is “not specified”, “unknown” or left blank in a "
        "crash it applies to. The junction type and the fields that record who had right of way "
        "apply to a crash at a junction, and to one away from a junction only where a value is "
        "recorded. DGT fills in the fog and wind fields only when "
        "there was fog or strong wind, so a blank there means there was none, except in a few "
        'province-years that code them another way (<a href="data.html#coding-breaks">coding '
        "breaks</a>).</p>"
        f"<p>Of the {_fmt_int(fields)} fields examined (the {_fmt_int(len(priority))} that "
        f"record who had right of way counted as one), {_words(uneven)} have an unrecorded "
        f"share that varies by more than {dgt_coding.MAX_REGIONAL_SPREAD * 100:.0f} percentage "
        "points across the provinces with at least "
        f"{_fmt_int(dgt_coding.MIN_PROVINCE_CRASHES)} crashes, counting only the crashes each "
        "field applies to. The junction type is among them only because of the Catalan "
        f"provinces' records from {inverted_from}: without them its unrecorded "
        f"share varies by {junction_without * 100:.0f} points. Among the crashes the "
        "right-of-way fields apply to, the share with them "
        f"unrecorded runs from {_fmt_pct(priority.province_min.min(), 0)} in one province "
        f"to {_fmt_pct(priority.province_max.max(), 0)} in another, and reaches "
        f"{_fmt_pct(worst_without, 0)} without the Catalan provinces' records from "
        f"{inverted_from}, described next. Fields that are always filled in can still be coded "
        "differently: the records for the four Catalan provinces code almost every crash on a "
        "conventional road as one on a conventional road with a dual carriageway (DGT's code 5) "
        f"until {switch - 1}, and from {inverted_from} code the junction flag "
        "the wrong way round, recording crashes between junctions as at a junction and crashes "
        "at a junction as away from one, while the rest of Spain does neither. The crash type, "
        "the urban-motorway zone and some missing values are coded differently in some places "
        "too: the Catalan provinces' records give most falls the code for an overturn, and "
        "Barcelona city's, Madrid city's, the Basque Country's and Andalusia's change codes from "
        f"one year to another. {movers_text[:1].upper()}{movers_text[1:]} records also move "
        "crashes from one road type to another within a zone in some years "
        '(<a href="data.html#coding-breaks">coding breaks</a>). In '
        f"{recoded_year} the Catalan records code nearly all crashes on the State's roads, and "
        "most deaths on the Generalitat's, as on another body's roads, Barcelona's ring roads as "
        "urban roads and far fewer crashes on numbered roads as on urban crossings than in "
        f"{crossing_before[0]}–{crossing_before[-1]}, name no road for more of their interurban "
        "crashes, and hold "
        f"{_fmt_int(placeholders)} records whose one victim died after the first day, with "
        "placeholders for the crash's circumstances, which count as deaths and not as crashes; "
        + (
            "the Basque records hold far fewer crashes in towns than the year before, a fall that "
            "is partly in their recording and is not read as a change in safety; "
            if basque_falls
            else ""
        )
        + "and the island field of a quarter of the crashes outside the Balearic and Canary "
        "provinces carries a code DGT does not document "
        f'(<a href="data.html#coding-{recoded_year}">changes of {recoded_year}</a>).'
        f"{recodes_text}</p>"
        "<p>How a field is filled in can also depend on the outcome. The Catalan file shows it "
        '(<a href="data.html#records">reading police crash records</a>), and so does DGT\'s. In '
        f"{_words(len(dependent))} of its fields the unrecorded share differs by a factor of "
        f"{dgt_coding.OUTCOME_RATIO_LIMIT:.1f} or more between the crashes with a death within "
        "30 days and the others, in the four Catalan provinces' records or in the rest of "
        "Spain's (counting a field only where at least "
        f"{dgt_coding.OUTCOME_MIN_SHARE * 100:.0f}% of the others leave it unrecorded), and in "
        f"{_words(int(lower.sum()))} of them it is lower when someone died. Outside Catalonia "
        "part of that is where crashes happen: deaths are more common on interurban roads, whose "
        "crashes are recorded more fully there, and most of the gap in the weather and the road "
        "surface comes from that. Within the urban streets or the interurban roads alone, "
        f"{_words(len(rest_within))} of the {_words(len(rest_dependent))} fields that pass the "
        "test outside Catalonia still do "
        '(<a href="tables/dgt_audit_outcome_recording.csv">unrecorded shares by outcome</a>).</p>'
        "<p>The records for the four Catalan provinces go further and fill road alignment, road "
        "surface and lighting in according to whether someone died or was admitted to hospital "
        "within 24 hours, and Barcelona city's records fill the crash type in the same way. So "
        f"do the records of {_words(cells.city.nunique())} cities for {fields_or_text} on "
        "their streets in a year or two: "
        f"{esc(features.city_years_in_text(city_years, with_fields=False))}. The association "
        "analysis leaves those fields unread there, and the Catalan records' weather too, and "
        "elsewhere keeps missing values as levels of their own, which it fits but never reads as "
        "an effect "
        '(<a href="data.html#severity-missing">missing values and regional recording</a>).</p>'
        "<p>The national records are therefore used to describe Spain, including the "
        f"associations reported under {severity}, and to compare provinces and years, but not "
        "to rank provinces by how they record a field.</p>"
    )


def _scope() -> str:
    # The second item of each pair may carry a link, so it is written as HTML.
    items = "".join(f"<li>{esc(what)}. {why}</li>" for what, why in SCOPE)
    return (
        f'<h2 id="scope">What the files do not record</h2><ul>{items}</ul>'
        "<p>The source comparison under the downloads describes how each file is produced, and the "
        f'<a href="{DOCS_URL}/DATA_CONTRACT.md">usage rules</a> state how each may be used.</p>'
    )


# ----------------------------------------------------------------------------- sources
def page_sources(captions: dict[str, str]) -> str:
    validation = read_table("validation")
    rows = validation[validation.check == "row_count"]
    _check(
        bool(validation.passed.astype(bool).all()),
        "sources",
        "every reconciliation check passes",
    )
    shares = read_table("cat_fatal_share")
    overall = shares[(shares.dimension == "unit type involved") & (shares.level == "all")].iloc[0]
    structure = read_table("mq_bcn_structure").set_index("table")
    semantics = read_table("mq_bcn_count_semantics").set_index("check").value
    people = read_table("bcn_people_by_severity").groupby("injury_severity").person_records.sum()
    person_shares = read_table("bcn_person_severity_share")
    crashes = int(structure.loc["bcn_accidents", "rows"])
    explicit_zeros = int(semantics.filter(like="explicit zero").iloc[0])
    no_victim = int(semantics["blank cells in Numero_victimes"])
    reported = int(semantics["vehicles reported by the crash table (sum)"])
    _check(explicit_zeros == 0 and no_victim > 0, "sources", "blank counts mean no victim")
    _check(int(structure.loc["bcn_vehicles", "rows"]) > reported, "sources", "vehicle rows")
    dead_24h = int(semantics["persons recorded as died within 24 h"])
    dead_later = int(semantics["persons recorded as died after 24 h"])
    serious_crash_table = int(semantics["serious injuries in the crash table"])
    _check(
        dead_24h + dead_later == int(people["fatal"])
        and dead_24h == int(semantics["deaths in the crash table (Numero_morts)"])
        and serious_crash_table == int(people["serious"]) + dead_later,
        "sources",
        "the crash table counts deaths within 24 hours and puts later deaths among the serious",
    )
    numbers = {
        "dgt_rows": _fmt_int(rows.actual.sum()),
        "dgt_span": _span_of(rows.year),
        "yearbook_span": _span_of(read_table("risk_annual_panel").year),
        "factor_span": _span_of(read_table("factor_shares").year),
        "fuel_span": _span_of(read_table("risk_frequency_severity").year),
        "km_span": _span_of(read_table("longrun_km_panel").year),
        "cat_span": _span_of(read_table("cat_frequency").year),
        "cat_rows": _fmt_int(overall.n),
        "cat_fatal": _fmt_int(overall.events),
        "cat_share": _fmt_pct(overall.share),
        "bcn_year": _year_label(person_shares),
        "bcn_crashes": _fmt_int(crashes),
        "bcn_people": _fmt_int(structure.loc["bcn_people", "rows"]),
        "bcn_vehicles": _fmt_int(structure.loc["bcn_vehicles", "rows"]),
        "bcn_reported": _fmt_int(reported),
        "bcn_no_victim": _fmt_int(no_victim),
        "bcn_dead_24h": _fmt_int(dead_24h),
        "bcn_dead_later": _fmt_int(dead_later),
        "bcn_serious_crash_table": _fmt_int(serious_crash_table),
        "bcn_serious": _fmt_int(people["serious"]),
        "bcn_not_recorded": _fmt_int(people["not_recorded"]),
    }
    body = summary(
        "The study uses DGT's national statistics and three sets of police crash records: "
        "DGT's national file of injury crashes, the Catalan file of crashes with a death or "
        "serious injury, and the Guàrdia Urbana's records for Barcelona city. Travel surveys "
        "supply the kilometres driven by age. No record is linked across sources. The national "
        "records describe Spain; provinces record some fields unevenly."
    )
    body += '<h2 id="the-sources">The sources</h2>'
    body += _source_table(numbers)
    body += _crash_records(numbers)
    body += _meeting(read_table("cat_vs_dgt_province_year"))
    body += _audit()
    body += _scope()
    body += downloads(
        [
            ("source_comparison", "source comparison"),
            ("dgt_audit_town_coverage", "crashes in towns by municipality, year and month"),
            ("dgt_audit_regional", "unrecorded shares by field and province"),
            ("dgt_audit_junction_coding", "junction coding by province and year"),
            ("dgt_audit_place_coding", "crash type, zone and missing codes by place and year"),
            ("dgt_audit_outcome_recording", "unrecorded shares by outcome"),
            ("gen_coding_by_region", "road-type and junction codes by region and year"),
            ("dgt_audit_recodings", "yearly counts behind the coding changes"),
        ],
        method=("data.html#records", "reading police crash records"),
    )
    return render_page(
        "sources",
        "Data sources and scope",
        "What each source behind the study is, what it covers and what it cannot show.",
        body,
    )
