"""The findings document is generated from the committed tables and matches the committed file."""

import os
import re
import subprocess
import sys
from typing import Any

import pandas as pd
from scipy import stats

from dgt_stats import findings
from dgt_stats.paths import PROJECT_ROOT, TABLES_DIR

SECTIONS = 11


def test_the_committed_document_is_the_build() -> None:
    assert findings.DOCUMENT.read_text(encoding="utf-8") == findings.render()


def test_the_document_has_every_section_with_strength_and_limit() -> None:
    text = findings.render()
    headings = re.findall(r"^## (\d+)\. ", text, flags=re.M)
    assert headings == [str(number) for number in range(1, SECTIONS + 1)]
    assert text.count("Main limit:") == SECTIONS
    for section in re.split(r"^## ", text, flags=re.M)[1:]:
        assert re.search(r"\*\*(Strong|Moderate|Weak|Not established)\.\*\*", section)


def test_no_name_of_the_code_is_left_in_the_document() -> None:
    # The opening's link to the site was once written without its address, "({SITE_URL}/)".
    text = findings.render()
    assert "{" not in text and "}" not in text
    assert f"The evidence and checks are on the [site]({findings.SITE_URL}/)." in " ".join(
        text.split()
    )


def _section_text(number: int) -> str:
    """One numbered section of the document, on one line."""
    flat = " ".join(findings.render().split())
    start = flat.index(f"## {number}. ")
    end = flat.find(f"## {number + 1}. ")
    return flat[start : end if end > 0 else None]


def test_the_long_run_section_takes_its_years_and_steps_from_the_tables() -> None:
    from dgt_stats.site import components, long_run

    f = long_run._facts()
    text = findings.render()
    flat = " ".join(text.split())
    section = flat[flat.index("## 1. ") : flat.index("## 2. ")]
    first, last, end = int(f.panel.index.min()), int(f.panel.index.max()), int(f.steep.end)
    # The question, the answer and the opening carry the years of the tables, not typed ones.
    assert section.startswith(f"## 1. How have road deaths changed since {first}?")
    assert (
        f"Deaths fell steeply to {end} and, outside the pandemic years, have not been lower since."
    ) in section
    assert f"in Spain from {first} to {last}," in flat
    # How the long-run fall divides between crashes and deaths per crash is labelled as something
    # the data cannot tell, apart from the fall itself, and names both steps in the recorded
    # injury-crash series.
    step = components._fmt_pct(f.step_all, 0)
    assert f"rose {step} from {f.step_year - 1} to {f.step_year}" in section
    assert f"{f.urban_from}–{f.urban_to}" in section
    split = "**Not established.** How that fall divides between fewer crashes and less deadly ones."
    assert f"between {f.split_first} and {f.split_last}. - {split}" in section
    # The first year's deaths within 30 days are DGT's estimate, and the interval of the yearly
    # fall holds for the turning points found and for years that scatter independently.
    counted = f"{components._fmt_int(f.panel.deaths_30d.loc[first])} in {first}"
    assert f"by about three quarters, from an estimated {counted} to" in section
    assert ", turning points taken as known and years as independent)." in section
    # The last segment refitted alone and the last year's count, whose change since the base year
    # is not established.
    alone = findings._signed(f.count_alone.annual_change)
    assert f"Fitted alone, {f.flat.start}–{f.flat.end} gives {alone} a year (" in section
    died = components._fmt_int(f.panel.deaths_30d.loc[last])
    assert f"A change in deaths since {f.base_year}. The {died} deaths of {last} are " in section
    # The rise in admissions since the base year is one of several comparisons made with it, and
    # is not beyond ordinary variation once all are allowed for: the bullet says so, as the page.
    assert f.hosp_p < 0.05 < f.hosp_p_together

    def change(row: Any) -> str:
        return " to ".join(
            findings._signed(end - 1) for end in (row.ratio_low_yty, row.ratio_high_yty)
        )

    made = long_run.WORDS[len(long_run.SINCE_ROWS)]
    assert (
        f"ordinary year-to-year variation ({change(f.hosp.loc['road_fuel'])}), but not once the {made} "
        "comparisons made are allowed for;"
    ) in section
    # Without personal mobility and “other” vehicles, admissions per tonne are within ordinary
    # variation of the base year but still above their own falling trend: both readings, as on
    # the page, so the subset is not read as explaining the excess.
    without, trend = f.without, f.without_trend
    assert without.ratio_low_yty < 1 < without.ratio_to_base and trend.ratio_to_trend > 1
    assert (
        "without riders of personal mobility and “other” vehicles, "
        f"{components._fmt_pct(without.ratio_to_base - 1, 1)} ({change(without)}), within it."
    ) in section
    # The rise that the count of deaths would show is printed to the decimal at which the
    # statement of its chance holds, as on the page.
    assert (
        f"a real rise of {components._fmt_pct(f.detectable)} would be found "
        f"{long_run.TIMES[long_run.POWER]}."
    ) in section
    gaps = (
        f"The two are {components._fmt_pct(f.hosp_trend.ratio_to_trend - 1, 0)} and "
        f"{components._fmt_pct(trend.ratio_to_trend - 1, 0)} above their falling "
        f"{int(trend.first_year)}–{int(trend.last_year)} trends continued;"
    )
    assert gaps in section
    # The gaps to the trend are not given intervals that would hold that far ahead: they are set
    # beside how many trends fitted to earlier stretches were at least as far off as far ahead.
    for row in (f.hosp_trend, trend):
        low = components._fmt_pct(float(row.ratio_to_trend_low) - 1, 0)
        assert f"(+{low} to" not in section
    (far_all, stretches), (far_without, _) = (
        f.far_admissions["hospitalised_30d"],
        f.far_admissions["hospitalised_without_pmv_other"],
    )
    assert (
        f"trends continued; of {stretches} trends of each fitted to earlier years, {far_all} and "
        f"{far_without} were at least as far off {long_run.WORDS[f.read_ahead]} years ahead."
    ) in section
    assert "**Weak.** Hospital admissions per tonne of fuel" in section
    # The per-fuel gaps of the last two years are not read against a range that, that far ahead,
    # missed most pre-pandemic readings: the section says how often the projections rebuilt before
    # the pandemic were at least as far off, and the label stays Not established. Each of them is
    # read twice, over years they share, so the readings are not as many years.
    ahead = f"{long_run.WORDS[f.horizons[0]]} and {long_run.WORDS[f.horizons[1]]} years ahead"
    assert (
        f"{f.backtest_projections} projections rebuilt before {f.pandemic} were at least as far "
        f"off in {f.further} of {f.backtest_readings} readings ({ahead}, "
        f"{f.backtest_years_read} different years)."
    ) in section
    assert "outside a range" not in section and "outside its range" not in section
    # What stands above the trends is named: deaths per tonne of fuel, in the last two years.
    above = [
        " and ".join(components._fmt_pct(float(row.ratio) - 1, 0) for row in rows)
        for rows in ([f.fuel[year] for year in f.recent], f.fuel_later)
    ]
    assert (
        "**Not established.** A post-pandemic rise in risk. Deaths per tonne of fuel are "
        f"{above[0]} above the {f.fuel_start}–{f.fit_end} trend in "
        f"{' and '.join(str(year) for year in f.recent)}, {above[1]} above one from "
        f"{f.plateau_start};"
    ) in section
    # The Ministry's latest edition estimates part of its last year's kilometres, so the deaths
    # per measured kilometre of that year say so.
    assert (
        f"Deaths per measured interurban km, partly estimated in {f.km_last}, are "
        f"{components._fmt_pct(float(f.km_row.ratio) - 1, 0)} above trend, within range."
    ) in section
    # Admissions are the police records' count, not the hospital-coded MAIS3+ definition.
    assert "police-recorded admissions, not DGT's hospital-coded serious injuries (MAIS3+)" in (
        section
    )
    # No claim labelled Strong rests on the absence of a clear result.
    for bullet in re.findall(r"^- (.*(?:\n  .*)*)", text, flags=re.M):
        if bullet.startswith("**Strong.**"):
            words = " ".join(bullet.split())
            assert "no clear" not in words and "not shown" not in words, words


def test_the_road_types_say_that_the_last_years_kilometres_are_partly_estimated() -> None:
    from dgt_stats.site import long_run

    f = long_run._facts()
    flat = " ".join(findings.render().split())
    section = flat[flat.index("## 2. ") : flat.index("## 3. ")]
    # The comparison's last year is the Ministry edition's latest, part of whose kilometres the
    # edition estimates: the regional and provincial networks keep the year before's lengths.
    assert f.road_year == f.km_last
    assert (
        f"in {f.road_year}, {f.road_deaths:.2f} times ({f.road_low:.2f}–{f.road_high:.2f}, taking "
        f"the kilometres as exact; those of {f.road_year} are partly estimated)."
    ) in section
    # The kinds of road in neither rate, the networks' stretches through a town among them, and
    # the interurban roads of every body but the State, the regions and the provinces.
    assert section.endswith(
        "Main limit: urban streets and crossings, and roads of municipalities or other bodies, are "
        "left out. "
    )


def test_the_summer_answer_is_a_count_and_leaves_the_risk_open() -> None:
    # Deaths per day are counted. Whether summer is riskier than its traffic explains is what the
    # section's limit leaves unknown, so the answer does not say that more fuel is not the reason.
    from dgt_stats.site import components, seasons

    f = seasons._facts()
    section = _section_text(3)
    left_out = components._join([str(year) for year in f.left_out])

    def summer(exposure: str) -> str:
        """The three summer months against the average month, each with its interval, which lies
        above it; in no other month does the interval do so."""
        rows = {month: f.effect(exposure, month) for month in range(1, 13)}
        assert [month for month, row in rows.items() if float(row.low) > 1] == [7, 8, 9]
        return components._join(
            [
                f"{rows[month].rate_ratio:.2f} ({rows[month].low:.2f}–{rows[month].high:.2f})"
                for month in (7, 8, 9)
            ]
        )

    assert section.startswith(
        "## 3. When in the year are deaths highest? In July, August and September. - **Strong.** "
        f"Over {f.first}–{f.last} without {left_out}, deaths per day in July, August and "
        f"September were {summer('none')} times the average month's. - **Moderate.** Per tonne of "
        f"fuel they were {summer(seasons.FUEL)}."
    )
    assert "not only because" not in section
    assert section.endswith("so whether summer is riskier per kilometre is unknown. ")


def test_the_licence_section_asks_no_causal_question_and_gives_its_years() -> None:
    # The series can show when deaths fell, not why, so the heading asks when. The window of the
    # model and the years of the Julys it is refitted at come from the tables.
    from dgt_stats.site import policy

    p = policy._facts()
    section = _section_text(4)
    assert section.startswith(
        f"## 4. Did deaths fall when the {p.it.date.year} points licence began? They fell around "
        "its introduction; the series cannot show it caused the fall or whether it lasted."
    )
    assert "cut deaths" not in section
    window = f"{p.it.pre_start:%B %Y} to {p.it.post_end:%B %Y}"
    assert f"**Weak.** Over {window}, under every trend tried for the earlier months" in section
    # Every trend puts a fall at the change, but under two of the six the interval includes zero.
    assert (len(p.open_steps), len(p.chosen)) == (2, 6)
    assert "(two of six intervals include zero); weighted by how well each fits, −" in section
    julys = p.placebo_years
    assert int(p.true_july.n_fits) == len(julys) and p.it.date.year in julys
    assert (
        f"Refitted on the {p.pre_months} months before and {int(p.weighted.post_months)} after each "
        f"of {len(julys)} Julys of {julys[0]}–{julys[-1]}, July {p.it.date.year}"
    ) in section
    # The 17-month falls after two Julys have intervals that overlap, so they are ranked among all
    # the refits and not set against each other.
    falls = f"{p.runner_up.mean_change * 100:.1f}%", f"{p.true_july.mean_change * 100:.1f}%"
    first, second = (fall.replace("-", "−") for fall in falls)
    assert (
        f"Of those refits, July {int(p.runner_up.year)}'s has the largest 17-month fall, {first}, "
        f"and July {p.it.date.year}'s the next, {second}."
    ) in section


def test_the_document_opens_with_the_records_it_rests_on() -> None:
    # The three sets of crash records with their years, DGT's national ones first and with who DGT
    # is, as the site's first sentence and the sources page name them.
    from dgt_stats.site.components import read_table

    def years(table: str) -> str:
        found = read_table(table).year
        return f"{found.min()}–{found.max()}"

    opening = " ".join(findings.render().split("\n## ")[0].split())
    assert opening.startswith(
        "# Findings This study covers road deaths and injuries in Spain from "
        f"{years('risk_annual_panel').replace('–', ' to ')}, police crash records for Spain "
        f"({years('dgt_audit_recodings')}, from DGT, Spain's traffic authority), Catalonia "
        f"({years('cat_frequency')}) and Barcelona ("
    )
    assert "and kilometres by driver age. Every result is descriptive or an association" in opening


def test_the_document_is_short_plain_markdown() -> None:
    text = findings.render()
    assert 120 <= len(text.splitlines()) <= 200
    assert text.startswith("# Findings\n")
    assert "<" not in text and "TODO" not in text
    assert all(len(line) <= 100 for line in text.splitlines() if not line.startswith("#"))


def test_the_document_does_not_depend_on_the_process() -> None:
    # Another interpreter with another string-hash seed iterates sets of strings in another order,
    # so a document that depended on that order would differ from this process's.
    seed = "2" if os.environ.get("PYTHONHASHSEED") == "1" else "1"
    path = os.pathsep.join(filter(None, [str(PROJECT_ROOT / "src"), os.environ.get("PYTHONPATH")]))
    script = "import sys; from dgt_stats import findings; sys.stdout.write(findings.render())"
    rendered = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": path, "PYTHONIOENCODING": "utf-8"},
        capture_output=True,
        encoding="utf-8",
        check=True,
    ).stdout
    assert rendered == findings.render()


def test_the_document_links_the_site_and_prints_no_placeholder() -> None:
    # A string that names a value in braces without the f prefix prints the name.
    text = findings.render()
    assert f"[site]({findings.SITE_URL}/)" in " ".join(text.split())
    assert not re.findall(r"[{}]", text)


def test_every_link_in_the_document_resolves() -> None:
    """A link to a document beside it must find the file, and a link to the site the page and the
    section it names. The coding breaks are cited where they are listed, on the methodology page."""

    def page_and_anchor(link: str) -> tuple[str, str]:
        page, _, anchor = link.removeprefix(findings.SITE_URL).strip("/").partition("#")
        return (PROJECT_ROOT / "site" / (page or "index.html")).read_text(encoding="utf-8"), anchor

    text = findings.render()
    links = re.findall(r"\]\(([^)\s]+)\)", text)
    assert links
    for link in links:
        if link.startswith(findings.SITE_URL):
            html, anchor = page_and_anchor(link)
            assert not anchor or f'id="{anchor}"' in html, link
        else:
            assert (findings.DOCUMENT.parent / link).is_file(), link
    cited = re.search(r"\[police\s+coding\]\(([^)\s]+)\)", text)
    assert cited and cited.group(1).startswith(findings.SITE_URL)
    html, anchor = page_and_anchor(cited.group(1))
    heading = re.search(rf'<h[2-4] id="{anchor}">([^<]*)<', html)
    assert heading and heading.group(1).lower().startswith("coding breaks"), cited.group(1)


def test_every_driver_result_names_car_drivers() -> None:
    # Every number in the drivers section is for private-car drivers: per B-licence holder, men
    # among all motor-vehicle drivers (motorcyclists included) die far more often relative to
    # women than among car drivers, so a claim that drops the scope misleads.
    section = next(
        part for part in re.split(r"^## ", findings.render(), flags=re.M) if "drivers" in part[:40]
    )
    claims = section.split("\nMain limit:")[0].split("\n- ")[1:]
    assert len(claims) >= 4
    for claim in claims:
        assert "car drivers" in claim.lower() or "car-licence" in claim, claim
    assert "private-car drivers" in section.split("\nMain limit:")[1]


def test_each_comparison_of_the_sexes_stands_under_its_own_strength() -> None:
    # Per kilometre men are killed more often on every regional profile, which is Moderate. That
    # men and women differ in how often they are in injury crashes is not established, so it is
    # not given within a claim labelled Moderate.
    from dgt_stats.exposure_risk import national
    from dgt_stats.site import drivers

    f = drivers._facts()
    section = _section_text(5)
    moderate = section[section.index("**Moderate.**") : section.index("**Weak.**")]
    unknown = section[section.index("**Not established.**") : section.index("Main limit:")]
    involved, killed = f.involved_sex, f.killed_sex
    assert float(killed.range_low) > 1 and float(involved.range_low) < 1 < float(
        involved.range_high
    )
    assert (
        f"Men were killed {killed.ratio_men_to_women:.1f} times as often as women per kilometre "
        f"(range {killed.range_low:.1f}–{killed.range_high:.1f})."
    ) in moderate
    assert "injury crashes" not in moderate.split("Men were killed")[1]
    assert (
        f"or, at any age, men and women ({involved.ratio_men_to_women:.2f} times at 18 and over; "
        f"range {involved.range_low:.2f}–{involved.range_high:.2f})."
    ) in unknown
    # Each result per kilometre names its year.
    for claim in (moderate, section[section.index("**Weak.**") : section.index("**Not est")]):
        assert f"Per kilometre in {national.YEAR}, car drivers aged" in claim
    assert f"were in injury crashes in {national.YEAR} (" in unknown


def test_the_vehicles_section_says_how_the_later_kilometres_were_estimated() -> None:
    # The 2023 ratio is on 2023's own kilometres, which DGT estimated by the approach of 2022 with
    # its models refitted and some variables changed (its 2023 report, p. 11, note 4): the bullet
    # says both, so the two years are not read as made by one unchanged model.
    from dgt_stats.site import vehicles

    f = vehicles._facts()
    (later,) = f.later
    flat = " ".join(findings.render().split())
    section = flat[flat.index("## 6. ") : flat.index("## 7. ")]
    ratio = findings._times(f.bike_own.loc[later, "ratio_per_bn_km"])
    assert f"{ratio} in {later} on {later}'s (same approach, some variables changed)." in section
    assert "(estimated by the same approach)" not in section
    # On the kilometres of the years DGT estimated by another method the ratio is lower, and the
    # limit says so: the size of the lead depends on the kilometres.
    changed = f.bike_own[~f.bike_own.same_approach_as_base.astype(bool)]
    assert len(changed) == 2 and float(changed.ratio_per_bn_km.max()) < f.bike_per_km
    years = " and ".join(str(year) for year in changed.index)
    ratios = " and ".join(f"{value:.1f}" for value in changed.ratio_per_bn_km)
    limit = section[section.index("Main limit:") :]
    assert (
        f"on those of {years}, made by another method, the motorcycles' ratio in those years is "
        f"{ratios}."
    ) in limit
    # The answer names the types that lead per vehicle on the road, and a claim with its strength
    # gives their rates per vehicle and says what they count: the vehicles in fatal crashes, not
    # the crashes (two cars in one are two) and not the vehicles in injury crashes, of which there
    # are far more.
    assert "per vehicle on the road, buses and heavy trucks. - **Strong.** Per kilometre" in section
    per_vehicle = f.rates.fatal_involvement / f.rates.n_vehicles * 100_000
    assert per_vehicle.nlargest(2).index.tolist() == ["bus", "heavy_truck"]
    assert (f.rates.injury_involvement_per_100k_vehicles > 10 * per_vehicle).all()
    strong = section[section.index("**Strong.**") : section.index("**Moderate.**")]
    assert strong.endswith(
        f"In fatal crashes per 100,000 vehicles in {f.year}: buses {per_vehicle.bus:.1f}, heavy "
        f"trucks {per_vehicle.heavy_truck:.1f}, motorcycles {per_vehicle.motorcycle:.1f}, cars "
        f"{per_vehicle.car:.1f}. - "
    )
    # The heavy trucks' ratios are those of the year compared; the pooled ones are named as such.
    assert (
        f"**Moderate.** In {f.year}, per kilometre, heavy trucks had {f.truck_crashes:.2f} times "
        f"cars' injury crashes, but their fatal share was {f.truck_fatal_share:.1f} times a car's, "
        f"the highest of {f.first_year}–{f.last_year}, and {f.truck_fatal_shares[f.span]:.1f} "
        "times over those years."
    ) in section


def test_the_severity_sections_word_ratios_as_associations() -> None:
    # Odds ratios say what goes with a death once a crash has happened, not what decides it, and
    # those of the crash types name the type they are taken against.
    from dgt_stats.site import models, severity

    f = severity._facts()
    section = _section_text(8)
    assert "dominate" not in findings.render().lower()
    assert "reference crash" not in section
    # The fields the limit names are left unread in those records alone, and read elsewhere.
    assert "the regressions read none of them there, nor the Catalan weather." in section
    assert (
        f"**Moderate.** In {f.first_year}–{f.last_year}, against a {f.reference_crash} of two "
        f"vehicles, a pedestrian struck by one has {f.pedestrian_one.odds_ratio:.1f} times the "
        f"odds of a death ({f.pedestrian_one.or_low:.1f}–{f.pedestrian_one.or_high:.1f}) and a "
        "head-on collision "
        f"{f.head_on.odds_ratio:.1f} ({f.head_on.or_low:.1f}–{f.head_on.or_high:.1f}), averages "
        "weighted towards interurban roads"
    ) in section
    # The answer sets the kind of crash and the place against the weather and the light, and the
    # claim gives the odds ratios of both, each with its interval and the condition it is taken
    # against, the reference level of the fit.
    assert "The kind of crash and where it happens, much more than the weather or the light." in (
        section
    )
    odds = f.fatal
    dark, rain = odds.loc[("lighting", "dark, no lighting")], odds.loc[("weather", "rain")]
    for condition in (("lighting", "daylight"), ("weather", "clear")):
        assert bool(odds.loc[condition].is_reference), condition
    assert (
        f"Unlit darkness has {dark.odds_ratio:.1f} times daylight's "
        f"({dark.or_low:.1f}–{dark.or_high:.1f}) and rain {rain.odds_ratio:.1f} times clear "
        f"weather's ({rain.or_low:.1f}–{rain.or_high:.1f})."
    ) in section
    # The model's estimate for a heavy vehicle is its average over the crashes recorded, and the
    # range is that of the same average in every other fit the page gives. The reference crash,
    # which the model puts too low, gives no second ratio: the section says how far it is off.
    m = models._facts()
    section = _section_text(9)
    variants = pd.read_csv(TABLES_DIR / "sev_sensitivity.csv").query("base == 'every fitted crash'")
    assert set(variants.ratio) <= set(m.average_refits)
    assert len(m.average_refits) == len(variants) + 2
    assert (
        "Averaged over the crashes, other recorded circumstances held equal, the model puts the "
        f"fatal share with a heavy vehicle involved at {m.average_heavy.ratio:.1f} times that "
        f"without one ({m.average_heavy.ratio_low:.1f}–{m.average_heavy.ratio_high:.1f}, "
        f"coefficient uncertainty only; {m.average_refits.min():.1f} to "
        f"{m.average_refits.max():.1f} times in its variants and refits on two periods)."
    ) in section
    nearest = pd.read_csv(TABLES_DIR / "sev_nearest_crashes.csv").set_index("level")
    reference = nearest.loc["reference"]
    assert reference.model_mean < reference.fatal_share_low
    assert (
        "It puts interurban front-side collisions of two cars or vans between junctions too low "
        f"({100 * reference.model_mean:.1f}% against {100 * reference.fatal_share:.1f}% recorded)."
    ) in section
    # Within a kind of road the model's lead is not always beyond chance: on roads through towns
    # over neither table, on urban streets not over the one also split by heavy vehicle. The
    # section says so and does not say that the model fails there.
    gap = pd.read_csv(TABLES_DIR / "sev_comparison.csv")
    gap = gap[gap.metric == "roc_auc_minus_model"].set_index(["subset", "estimator"])
    unclear = gap[gap.index.get_level_values("subset").str.startswith("zone: ") & (gap.high > 0)]
    assert set(unclear.index) == {
        ("zone: through_town", "road_x_crash_table"),
        ("zone: through_town", "road_x_crash_x_heavy_table"),
        ("zone: urban", "road_x_crash_x_heavy_table"),
    }
    assert (unclear.low < 0).all()
    split = m.pooled.loc["road_x_crash_x_heavy_table"].roc_auc
    assert (
        f"than one also split by heavy vehicle ({split:.2f}), though not clearly on every kind of "
        "road."
    ) in section
    assert "does not beat" not in section and "except on roads through towns" not in section


def test_the_answers_on_who_and_which_name_a_higher_share_not_a_majority() -> None:
    """Section 9 asks which severe crashes were fatal and section 10 who is seriously hurt. Each
    answer names what goes with a higher share: most crashes with a heavy vehicle were not fatal,
    and most people seriously hurt were not 75 or older."""
    catalonia = pd.read_csv(TABLES_DIR / "cat_fatal_share.csv").set_index(["dimension", "label"])
    named = [
        ("zone", "interurban road"),
        ("unit type involved", "heavy vehicle"),
        ("crash subtype", "head-on collision"),
    ]
    assert (catalonia.loc[named].share < 0.5).all()
    section = _section_text(9)
    assert (
        "More often those on interurban roads, head-on collisions there and those with a heavy "
        "vehicle." in section
    )
    assert "Those on interurban roads, involving" not in section
    assert (
        "Main limit: the model was tested only within Catalonia; no other source records all its "
        "inputs, and its 24-hour fatal crashes are, in DGT's records, " in section
    )
    people = pd.read_csv(TABLES_DIR / "bcn_person_severity_share.csv")
    people = people.set_index(["dimension", "level"])
    hurt = people.loc["age band"].events
    assert hurt["75+"] < hurt.sum() / 5
    section = _section_text(10)
    assert (
        "More often pedestrians, motorcyclists and people aged 75 and over than others in a crash."
        in section
    )
    assert "Pedestrians, motorcyclists and the oldest" not in section
    # The share by age is counted in the same records as the claim above it, and Fisher's exact
    # test tells it apart from every younger band's: Strong by the document's own scale, with no
    # alternative to state.
    bands = people.loc["age band"].drop("not recorded")
    oldest = bands.loc["75+"]
    assert (bands.share.drop("75+") < oldest.share).all()
    p_values = [
        stats.fisher_exact(
            [[oldest.events, oldest.n - oldest.events], [band.events, band.n - band.events]]
        ).pvalue
        for _, band in bands.drop(index="75+").iterrows()
    ]
    assert max(p_values) < 0.05
    assert "- **Strong.** People aged 75 and over had the highest share by age (" in section


def test_the_data_section_gives_the_years_of_the_checks_and_the_two_police_counts() -> None:
    from dgt_stats import validate
    from dgt_stats.site import components, regional

    checks = components.read_table("validation")
    between = checks.check.isin(validate.CONSISTENCY_CHECKS)
    spans = [
        f"{int(part.year.min())}–{int(part.year.max())}"
        for part in (checks[~between], checks[between])
    ]
    section = _section_text(11)
    apart = checks[~between & (checks.expected != checks.actual)]
    furthest = (apart.actual / apart.expected - 1).abs().max()
    assert components._fmt_pct(furthest) == "1.1%" and furthest <= 0.011
    # The series does not add up in every year of its checks: from one year its bicycle column
    # leaves out cyclists whom its total counts, which the sentence says.
    series = checks[checks.check == "series_road_users"].astype({"year": int})
    short = series[series.expected != series.actual]
    assert sorted(set(short.year)) == list(range(short.year.min(), series.year.max() + 1))
    assert short.note.str.contains(validate.LEFT_OUT_NOTE).all()
    assert (
        f"All {(~between).sum():,} checks against totals and codes DGT publishes ({spans[0]}) "
        f"pass, {len(apart)} to within 1.1% and the rest exactly, and so do all "
        f"{between.sum():,} ({spans[1]}) that its yearbook series adds up (but for some cyclists "
        f"from {short.year.min()}) and its kilometre releases repeat one another."
    ) in section
    # The checks without a year are those of the codes, which read the crash records of the
    # years the other checks of those records cover.
    undated = checks[checks.year.isna()]
    records = checks[checks.check == "row_count"].year
    assert set(undated.check) == {"code_domain"}
    assert checks[~between].year.min() <= records.min() <= records.max() == checks.year.max()
    # One city and year is recorded by two police sources: the counts differ little over the year
    # and clearly in one month, and both are given.
    city = regional._barcelona_dgt_facts()
    total, month = city.total, city.exception
    assert (
        f"In Barcelona in {city.year} DGT's records hold "
        f"{total.dgt_crashes_with_victim_24h:,} crashes with a victim and the city police's "
        f"{total.gu_crashes_with_victim:,}, but {month.dgt_crashes_with_victim_24h} and "
        f"{month.gu_crashes_with_victim} in {city.exception_month}."
    ) in section


def test_the_drivers_section_reads_every_age_group_by_one_rule() -> None:
    # Per kilometre, the direction holds at 18-29 alone; at 30-44 and 75 and over every
    # alternative lies above 1, but the own sampling interval of the lowest reaches 1, so the lead
    # and the Weak claim say it is only suggested and why, as the README does, and the Moderate
    # claim names 18-29 alone. 65-74's Not established claim rests on the same split as 75 and over.
    from dgt_stats.site import drivers

    f = drivers._facts()
    assert f.robust == ["18-29"] and f.suggested == ["30-44", "75+"]
    flat = " ".join(findings.render().split())
    section = flat[flat.index("## 5. ") : flat.index("## 6. ")]
    assert (
        "at 30–44 and 75 and over it is only suggested, as the lowest alternative's own sampling "
        "interval reaches 1." in section
    )
    moderate = section[section.index("**Moderate.**") : section.index("**Weak.**")]
    weak = section[section.index("**Weak.**") : section.index("**Not established.**")]
    assert "30–44" not in moderate and "modestly" not in section
    assert "car drivers aged 30–44" in weak and "75 and over" in weak
    assert "but at each age the lowest alternative's own sampling interval reaches 1." in weak
    readme = " ".join((PROJECT_ROOT / "README.md").read_text(encoding="utf-8").split())
    assert (
        "For drivers aged 30-44 and 75 and over that is only suggested: the lowest alternative "
        "tried has a sampling interval that reaches 1, no difference." in readme
    )
    # “Within its own sampling error of 1” reads as an error of the size of 1.
    assert "sampling error of 1" not in flat + readme
    assert "times on the same split" in section[section.index("**Not established.**") :]


def test_every_paper_is_cited_by_one_rule_from_one_constant() -> None:
    # The names are spelled as in the paper's byline and the year is the journal issue's
    # (Crossref's records): Moreno-González is hyphenated and his paper is in the January 2027
    # issue, though its DOI says 2026; Guillen has no accent. Each paper is one constant in the
    # module of the analysis it bears on, and nothing else types it.
    from dgt_stats import policy, risk_trends, vehicles
    from dgt_stats.exposure_risk import national

    papers = {
        "Moreno-González and Labeaga, 2027": (vehicles, "10.1016/j.aap.2026.108895"),
        "Guillen et al., 2026": (national, "10.1111/risa.70423"),
        "Linden, 2026": (policy, "10.1080/00949655.2026.2697351"),
        "Cho, Kim and Hazlett, 2026": (risk_trends, "10.1017/pan.2026.10032"),
    }
    source = PROJECT_ROOT / "src" / "dgt_stats"
    code = {path: path.read_text(encoding="utf-8") for path in source.rglob("*.py")}
    documents = {
        path: path.read_text(encoding="utf-8")
        for path in [PROJECT_ROOT / "README.md", *(PROJECT_ROOT / "docs").glob("*.md")]
    }
    for citation, (module, doi) in papers.items():
        constants = {
            name: value
            for name, value in vars(module).items()
            if name.endswith("_CITATION") and value == citation
        }
        assert len(constants) == 1, citation
        url = getattr(module, next(iter(constants)).replace("_CITATION", "_URL"))
        assert url == f"https://doi.org/{doi}", citation
        assert sum(text.count(f'"{citation}"') for text in code.values()) == 1, citation
        assert sum(text.count(doi) for text in code.values()) == 1, citation
        # Wherever a document links the paper, the link's text is the citation.
        for path, text in documents.items():
            flat = " ".join(text.split())
            for link in re.findall(rf"\[([^\]]+)\]\(https://doi\.org/{re.escape(doi)}\)", flat):
                assert link == citation, (path.name, link)
    # The spellings and the year that the rule replaces are nowhere left.
    for path, text in {**code, **documents}.items():
        for old in ("Moreno González", "Guillén", "Labeaga, 2026", "Labeaga (2026)"):
            assert old not in text, (path.name, old)


def test_guillen_et_al_is_cited_where_the_distance_is_qualified() -> None:
    # The drivers section cites the paper from its constant, and the hand-written documents give
    # the same author-year and DOI.
    from dgt_stats.exposure_risk import national

    flat = " ".join(findings.render().split())
    section = flat[flat.index("## 5. ") : flat.index("## 6. ")]
    assert f"time behind the wheel is an alternative ({national.GUILLEN_2026_CITATION})" in section
    for doc in ("methodology.md", "DRIVER_AGE_EXPOSURE.md"):
        text = " ".join((PROJECT_ROOT / "docs" / doc).read_text(encoding="utf-8").split())
        assert f"[{national.GUILLEN_2026_CITATION}]({national.GUILLEN_2026_URL})" in text, doc
    # No site page module types the paper: the drivers pages do not cite it.
    for module in (PROJECT_ROOT / "src" / "dgt_stats" / "site").glob("*.py"):
        text = module.read_text(encoding="utf-8")
        assert "Guillen" not in text and "risa.70423" not in text, module.name


def test_the_data_section_says_which_data_lack_what() -> None:
    # Each gap is true only with the words that say whose it is, because the study holds the rest:
    # national kilometres by the vehicle's age, rates per kilometre in Barcelona (on the
    # survey's kilometres, not the crash records') and exact ages over 65 in Madrid's survey.
    from dgt_stats import edm2018
    from dgt_stats.site.components import read_table

    flat = " ".join(findings.render().split())
    section = flat[flat.index("## 11. ") :]
    assert (
        "The study lacks national kilometres by driver age, a measure of travel in the regional "
        "crash records and exact ages over 65 in the Barcelona survey."
    ) in section
    assert read_table("q6_km_by_age_2022").groupby("group").age_band.nunique().min() > 1
    assert read_table("risk_barcelona_rates").rate_per_bn_km.notna().all()
    madrid = edm2018.person_day().EDAD_FIN
    assert set(range(65, 100)) <= set(madrid)
    # The Barcelona survey's files stop at one open group, which is why its split is assumed.
    groups = read_table("emef_exposure_contemporary").age4.unique()
    assert [group for group in groups if int(group[:2]) >= 65] == ["65+"]
