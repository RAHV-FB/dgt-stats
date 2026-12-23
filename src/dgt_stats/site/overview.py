"""The front page: what the study measures, the way into the tools, its main findings, its pages.

A short opening says what the study measures and how to read its comparisons; the interactive
tools follow, each with what it shows. Each main finding is one sentence: its answer, then the
number behind it and, where the number rests on assumptions or a model, what kind of result it is,
with links to the page that sets it out. The detail behind each finding and the analyses' own
checks are on those pages; the list of pages follows the navigation's groups. Every number is read
from a committed result table, and many qualitative sentences are checked against the tables before
the page is written.
"""

from __future__ import annotations

import math

from dgt_stats.exposure_risk import national as national_rates
from dgt_stats.policy import INTERVENTIONS
from dgt_stats.risk_trends import BASE_YEAR, DEATHS_30D_COUNTED_FROM
from dgt_stats.seasonality import LOCKDOWN_YEAR, PANDEMIC_YEARS
from dgt_stats.severity_model import AVERAGE_BASE
from dgt_stats.site.components import (
    ALL_PAGES,
    NAV_GROUPS,
    OVERVIEW,
    TOOL_SLUGS,
    _fmt_int,
    _fmt_pct,
    _signed_pct,
    cores_source,
    definition_link,
    esc,
    read_table,
    render_page,
    summary,
)
from dgt_stats.site.numbers import (
    _driver_numbers,
    _long_run_numbers,
    _speed_numbers,
    per_km_ratio,
)
from dgt_stats.site.regional_common import _year_label
from dgt_stats.site.vehicles import _facts as _vehicle_facts

TITLES = dict(ALL_PAGES)


def _require(section: str, checks: dict[str, bool]) -> None:
    failed = [claim for claim, holds in checks.items() if not holds]
    if failed:
        raise ValueError(f"overview ({section}): the tables no longer support: {failed}")


def _span(table: str) -> str:
    """The first and last year a table covers, joined by a dash."""
    years = read_table(table).year
    return f"{int(years.min())}–{int(years.max())}"


def page_index(captions: dict[str, str]) -> str:
    del captions
    years = read_table("longrun_series").year
    first, last = int(years.min()), int(years.max())
    body = summary(
        "The study measures how road deaths have changed, in number and relative to traffic; which "
        "drivers are involved in more crashes for the distance they drive; and which recorded "
        "circumstances go with deadlier crashes. Each comparison between an outcome and a "
        "circumstance is an association in the records, not an estimate of what caused it."
    )
    body += _tools()
    body += '<h2 id="main-findings">Main findings</h2>'
    body += '<ul class="findings">'
    body += _deaths()
    body += _drivers()
    body += _vehicles()
    body += _speed()
    body += _heavy_vehicles()
    body += "</ul>"
    body += _pages()
    # The page links no table, but the range at 18-29 (risk_national_ranges) rests in part on
    # CORES's fuel series, through the weights of the kilometres the surveys do not cover.
    body += cores_source()
    barcelona_year = _year_label(read_table("bcn_person_severity_share"))
    lead = (
        f"An independent statistical study of road deaths and injuries in Spain from {first} to "
        f"{last}, built from official statistics and from police crash records for Spain "
        f"({_span('dgt_audit_recodings')}, from DGT, the national traffic authority), Catalonia "
        f"({_span('cat_frequency')}) and Barcelona ({barcelona_year})."
    )
    return render_page("index", "Road safety in Spain", lead, body)


def _tools() -> str:
    """The way into the interactive tools: each one's title and, under it, what it shows."""
    questions = _page_questions()
    items = "".join(
        f'<li><a href="{slug}.html">{esc(TITLES[slug])}</a> {esc(questions[slug])}</li>'
        for slug in TOOL_SLUGS
    )
    return (
        '<div class="home-tools">'
        "<p>Two interactive tools work from the study's result tables:</p>"
        f"<ul>{items}</ul></div>"
    )


def _finding(answer: str, evidence: str, links: list[tuple[str, str]]) -> str:
    """One main finding in one sentence: its answer, then the numbers that support it, and the
    pages that set it out. Each link is ``(target, label)``, the target a page slug with an
    optional ``#section``; an empty label is the page's title."""

    def link(target: str, label: str) -> str:
        page, _, anchor = target.partition("#")
        href = f"{page}.html" + (f"#{anchor}" if anchor else "")
        return f'<a href="{href}">{esc(label or TITLES[page])}</a>'

    more = " · ".join(link(target, label) for target, label in links)
    return (
        f'<li><p><strong>{answer}</strong>: {evidence}</p><p class="finding-more">{more}</p></li>'
    )


def _deaths() -> str:
    """What happened to road deaths, as a count and relative to traffic, for which the road fuel
    sold stands in."""
    headline = read_table("risk_annual_panel").set_index("year").deaths_30d
    first, last = int(headline.index.min()), int(headline.index.max())
    segments = _long_run_numbers()["segments"]
    count = segments[segments.measure == "count"].sort_values("start")
    steep, flat = count.loc[count.annual_change.idxmin()], count.iloc[-1]
    end = int(steep.end)
    fall = 1 - float(headline.loc[end]) / float(headline.loc[first])
    # The count's last segment refitted on its own years, the trend the long-run page quotes; the
    # refit ends the year before its projection starts.
    projections = read_table("longrun_projection_sensitivity")
    main = projections[(projections.measure == "count") & (projections.variant == "main")]
    alone, refit_end = main.iloc[0], int(main.year.min()) - 1
    # Deaths per tonne of road fuel, as an index of their first year, as the long-run page reads it.
    per_fuel = read_table("risk_frequency_severity").set_index("year").deaths_per_fuel_index / 100
    fuel_first, fuel_last = int(per_fuel.index.min()), int(per_fuel.index.max())
    _require(
        "deaths",
        {
            "deaths fell by about three quarters to the steep fall's end": 0.7 < fall < 0.8,
            "the steepest segment of the count ends where the last starts": end == int(flat.start),
            "the count fell in the steepest segment": float(steep.high) < 0,
            "outside the pandemic years no year since the steep fall ended has had fewer deaths, "
            "and the last year had more": all(
                float(headline.loc[year]) >= float(headline.loc[end])
                for year in range(end, last + 1)
                if year not in PANDEMIC_YEARS
            )
            and float(headline.loc[last]) > float(headline.loc[end]),
            "the last segment refitted alone rises without a clear trend": int(alone.segment_start)
            == end
            and float(alone.annual_change) > 0
            and float(alone.annual_change_low) < 0 < float(alone.annual_change_high),
            "the years refitted alone end before the pandemic": refit_end < min(PANDEMIC_YEARS),
            "deaths per tonne of road fuel fell, against their first year, to the last year of the "
            "deaths": math.isclose(float(per_fuel.loc[fuel_first]), 1)
            and float(per_fuel.loc[fuel_last]) < 1
            and fuel_last == last,
            # DGT estimated the first years' deaths after the first 24 hours, and counts them
            # since.
            "the first year's deaths are DGT's estimate and the steep fall's end is counted": first
            < DEATHS_30D_COUNTED_FROM
            <= end,
        },
    )
    return _finding(
        f"Road deaths fell by about three quarters between {first} and {end} and, outside the "
        "pandemic years, have not been lower since",
        f"{_fmt_int(headline.loc[first])} people died in {first} (DGT's estimate), "
        f"{_fmt_int(headline.loc[end])} in {end} and {_fmt_int(headline.loc[last])} in {last}; "
        f"the trend over {end}–{refit_end}, before the pandemic, is a rise of "
        f"{_fmt_pct(float(alone.annual_change))} a year that is not statistically clear "
        f"({definition_link('95% interval')} "
        f"{_signed_pct(float(alone.annual_change_low), 1)} to "
        f"{_signed_pct(float(alone.annual_change_high), 1)}); per tonne of road fuel sold, a "
        f"stand-in for traffic, deaths fell {_fmt_pct(1 - float(per_fuel.loc[fuel_last]), 0)} "
        f"between {fuel_first} and {fuel_last}.",
        [
            ("long-run", ""),
            (f"long-run#since-{BASE_YEAR}", f"Long-run trends: since {BASE_YEAR}"),
        ],
    )


def _drivers() -> str:
    """Involvement per kilometre by age, an estimate printed with its sampling interval and the
    range across alternative assumptions, and deaths once involved, a count. The caveats on
    the older groups are the drivers page's, said once there."""
    numbers = _driver_numbers()
    young = per_km_ratio(numbers, "18-29")
    severity = numbers["severity"]
    oldest = severity.loc["75+"]
    _require(
        "drivers",
        {
            "the youngest drivers are involved more per km on every assumption": young["low"] > 1.2
            and float(numbers["central"].loc["18-29", "involved_ratio_low"]) > 2,
            "drivers aged 75 and over die far more often once involved, clearly": float(
                oldest.killed_ratio_low
            )
            > 2,
            "and between drivers of the same sex": float(oldest.killed_ratio_same_sex_low) > 2,
        },
    )
    per_km = _finding(
        "Drivers aged 18–29 are in more crashes than drivers aged 45–64 for the distance they drive",
        "per kilometre, car drivers aged 18–29 were involved in injury crashes, whoever caused "
        f"them, an estimated {young['ratio']} times as often as drivers aged 45–64 in "
        f"{national_rates.YEAR} (95% {definition_link('Sampling interval')} {young['interval']}; "
        f"{definition_link('Range under other assumptions')} {young['range']}).",
        [("drivers#involvement-in-crashes-per-kilometre-driven", "Drivers: crashes per kilometre")],
    )
    deaths = _finding(
        "Older drivers are far more likely to die once a crash has happened",
        f"car drivers aged 75 and over involved in an injury crash died "
        f"{float(oldest.killed_ratio_to_45_64):.1f} times as often as those aged 45–64 in "
        f"{national_rates.YEAR} (95% interval {float(oldest.killed_ratio_low):.1f}–"
        f"{float(oldest.killed_ratio_high):.1f}), and "
        f"{float(oldest.killed_ratio_same_sex):.1f} times as often "
        f"({float(oldest.killed_ratio_same_sex_low):.1f}–"
        f"{float(oldest.killed_ratio_same_sex_high):.1f}) between drivers of the same sex.",
        [("drivers#deaths-once-a-crash-has-happened", "Drivers: deaths once in a crash")],
    )
    return per_km + deaths


def _vehicles() -> str:
    f = _vehicle_facts()
    _require(
        "vehicles",
        {
            # "Far more often": over five times, clear of the cars' interval, and in every year
            # of the yearbook tables, not only the one quoted.
            "motorcycles are in fatal crashes far more often per km than cars": f.bike_per_km > 5
            and f.bounds("fatal_involvement", "motorcycle")[0]
            > f.bounds("fatal_involvement", "car")[1]
            and float(f.bike_years.min()) > 5
        },
    )
    return _finding(
        "Per kilometre driven, motorcycles are in fatal crashes far more often than cars",
        f"in {f.year}, {f.bike_per_km:.1f} times as often as cars, mostly because they are in "
        f"more crashes; the rate rests on DGT's modelled kilometres, and per vehicle on the road "
        f"the ratio is {f.bike_per_vehicle:.1f}.",
        [("vehicles", "")],
    )


def _speed() -> str:
    pooled = _speed_numbers()["pooled"]
    adjusted = pooled.loc["adjusted"]
    types = pooled.drop(index="adjusted")
    lowest, highest = types.loc[types.rate_ratio.idxmin()], types.loc[types.rate_ratio.idxmax()]
    # The pooled rows carry their period as "first-last".
    first_year, last_year = (int(year) for year in str(adjusted.year).split("-"))
    _require(
        "speed",
        {
            "more deaths per crash where speed is recorded, clearly": float(adjusted.ratio_low) > 1,
            "the pooled ratios and the adjusted one cover the same years": set(
                pooled.year.astype(str)
            )
            == {str(adjusted.year)},
            "every road type has more deaths per crash where speed is recorded, clearly on all "
            "but dual carriageways, whose interval reaches below one": bool(
                (types.rate_ratio > 1).all()
                and (types.drop(index="dual_carriageway").ratio_low > 1).all()
                and float(types.loc["dual_carriageway", "ratio_low"]) <= 1
            ),
            "the lowest ratio is on dual carriageways and the highest on urban streets": (
                lowest.name == "dual_carriageway" and highest.name == "urban"
            ),
            "the adjusted ratio lies between the road-type ratios": float(lowest.rate_ratio)
            < float(adjusted.rate_ratio)
            < float(highest.rate_ratio),
        },
    )
    return _finding(
        "Crashes in which the police recorded inappropriate speed are deadlier, most of all on "
        "urban streets",
        f"in Spain outside Catalonia and the Basque Country over {first_year}–{last_year}, those "
        f"crashes had {float(adjusted.rate_ratio):.1f} times as many deaths per crash as other "
        "crashes on the same kind of road, from "
        f"{float(lowest.rate_ratio):.1f} times on dual carriageways "
        '(<span lang="es">autovías</span>), where the difference is not clear, to '
        f"{float(highest.rate_ratio):.1f} times on urban streets.",
        [("factors#road-types", "")],
    )


def _heavy_vehicles() -> str:
    contrasts = read_table("sev_contrasts")
    rows = contrasts[contrasts.input == "users"].set_index(["base", "level"])
    heavy = rows.loc[(AVERAGE_BASE, "heavy_vehicle")]
    _require(
        "heavy vehicles",
        {
            "averaged over every fitted crash, a heavy vehicle goes with about twice the fatal "
            "share, clearly": 1.7 < float(heavy.ratio) < 2.3 and float(heavy.ratio_low) > 1.5,
        },
    )
    return _finding(
        "In Catalonia, severe crashes involving a heavy vehicle were fatal about twice as often",
        f"among the crashes of {_span('cat_frequency')} that killed or seriously injured someone, "
        "the Catalan severity model puts "
        f"the fatal share {float(heavy.ratio):.1f} times as high with a truck or bus involved, "
        "averaged over the recorded crashes with their other recorded circumstances held equal "
        f"(95% interval {float(heavy.ratio_low):.1f}–{float(heavy.ratio_high):.1f}, coefficient "
        "uncertainty only); the model has been tested only within Catalonia.",
        [("severity-models", "")],
    )


def _page_questions() -> dict[str, str]:
    """What each page answers, one line each. The years come from the tables and the settings
    each page rests on, so a line keeps up with its page."""
    first = int(read_table("longrun_series").year.min())
    licence = INTERVENTIONS["points_licence"].date
    return {
        "driver-risk": "Crash involvement and deaths of drivers of two age groups or sexes, side "
        "by side.",
        "crash-explorer": "Spain's recorded injury crashes, fatal crashes and deaths by year, "
        "region, road type and crash type.",
        "long-run": f"How road deaths have changed since {first} and since {BASE_YEAR}, against "
        "fuel sold and kilometres driven.",
        "seasons": "How road deaths vary from month to month, and how far they fell in the "
        f"{LOCKDOWN_YEAR} lockdown.",
        "policy": "Monthly road deaths before and after the points-based licence of "
        f"{licence:%B %Y}, and why the fall then cannot be attributed to it.",
        "drivers": "How often drivers of each age and sex are in crashes per kilometre, and how "
        "often a crash kills them.",
        "vehicles": "Crashes and deaths by type of vehicle, per vehicle and per kilometre.",
        "factors": "Deaths in crashes where the police recorded inappropriate speed, and how "
        "often they recorded speed, alcohol and other factors.",
        "severity": "Which recorded circumstances go with a death in Spain's injury crashes.",
        "catalonia": "Crashes with a death or serious injury in Catalonia, "
        f"{_span('cat_frequency')}.",
        "barcelona": "Every crash the Guàrdia Urbana attended in Barcelona in "
        f"{_year_label(read_table('bcn_person_severity_share'))}.",
        "severity-models": "A model of which severe crashes in Catalonia were fatal, and how well "
        "it holds up.",
        "sources": "Where every figure comes from, what it covers and what it cannot show.",
        "data": "Definitions, rates and intervals, the checks on the data, how to reproduce the "
        "results and each page's technical notes.",
        "downloads": "The result tables behind every page as CSV files: what each column holds "
        "and on what terms it may be reused.",
    }


def _pages() -> str:
    """The pages, in the navigation's groups and order, each with what it answers."""
    questions = _page_questions()
    groups = []
    for index, (group, pages) in enumerate(NAV_GROUPS):
        if group == OVERVIEW:
            continue
        rows = "".join(
            f'<div><dt><a href="{slug}.html">{esc(title)}</a></dt>'
            f"<dd>{esc(questions[slug])}</dd></div>"
            for slug, title in pages
        )
        groups.append(f'<h3 id="pages-{index}">{esc(group)}</h3><dl class="page-list">{rows}</dl>')
    return '<h2 id="the-pages">The pages</h2>' + "".join(groups)
