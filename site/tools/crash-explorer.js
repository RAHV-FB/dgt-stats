/* The crash statistics explorer. It adds up the rows of tools/crash-explorer.json (built from
   reports/tables/explore_dgt_crashes.csv) that the reader selects, and shows the chosen outcome
   as a headline, a chart, the figures behind it and one line per caveat that applies. A selection
   under which no crash is counted says so, with the codings of the records that touch it, since
   one of them can be what empties it. Every number comes from that file; this script only selects,
   adds and divides. */
(function () {
  "use strict";

  var root = document.querySelector('[data-tool="crash-explorer"]');
  if (!root || !window.Tools) return;
  var T = window.Tools;

  // A row: the positions of its year, region, road type and crash type in the label lists, then
  // its counts: injury crashes, fatal crashes, deaths within 30 days, deaths by road-user group
  // and, of the deaths, those of the records with placeholders for the crash's circumstances.
  var CRASHES = 0, FATAL = 1, DEATHS = 2, USERS = 3, FIRST_COUNT = 4;
  var PER = 100;
  var ALL = "all", EACH = "each";
  // The filters that can also be the breakdown: their column in a row, the data file's list, the
  // list of the names their menu shows where some are shorter there, the option that selects
  // everything, and the one shown while each level is drawn separately.
  var FILTERS = {
    region: { column: 1, list: "regions", all: "Spain", each: "Each region, separately" },
    road: { column: 2, list: "roads", all: "All road types", each: "Each road type, separately" },
    type: { column: 3, list: "types", menu: "typeMenu", all: "All crash types", each: "Each crash type, separately" },
  };
  var NOUNS = { year: "year", region: "region", road: "road type", type: "crash type" };
  // The outcomes: their name, that of a count of one, and what they count or share out.
  var OUTCOMES = {
    crashes: { label: "Injury crashes", one: "Injury crash", count: CRASHES },
    fatal: { label: "Fatal crashes", one: "Fatal crash", count: FATAL },
    deaths: { label: "Deaths within 30 days", one: "Death within 30 days", count: DEATHS },
    fatal_share: { label: "Fatal crashes per 100 injury crashes", short: "Fatal per 100", share: FATAL },
    deaths_rate: { label: "Deaths per 100 injury crashes", short: "Deaths per 100", share: DEATHS },
    user: { label: "Deaths within 30 days", one: "Death within 30 days", count: USERS },
  };

  T.load(root.getAttribute("data-src"), root, start);

  function start(data) {
    var form = root.querySelector("form");
    var controls = {};
    ["from", "to", "region", "road", "type", "outcome", "user", "by"].forEach(function (name) {
      controls[name] = form.querySelector('[name="' + name + '"]');
    });
    var userField = root.querySelector('[data-field="user"]');
    var headline = root.querySelector("[data-headline]");
    var scope = root.querySelector("[data-scope]");
    var chart = root.querySelector("[data-chart]");
    var figures = root.querySelector("[data-table]");
    var caveats = root.querySelector("[data-caveats]");
    var announce = T.announcer(root.querySelector("[data-status]"));
    var saved = {};
    // The count after the last road-user group.
    var PLACEHOLDERS = USERS + data.users.length;

    function items(list) {
      return list.map(function (label, index) { return { value: String(index), label: String(label) }; });
    }
    function fillFilter(name) {
      var spec = FILTERS[name];
      var select = controls[name];
      if (controls.by.value === name) {
        if (!select.disabled) saved[name] = select.value;
        T.options(select, [{ value: EACH, label: spec.each }], EACH);
        select.disabled = true;
      } else if (select.disabled || !select.options.length) {
        T.options(select, [{ value: ALL, label: spec.all }].concat(items(data[spec.menu || spec.list])), saved[name] || ALL);
        select.disabled = false;
      }
    }
    var years = items(data.years);
    T.options(controls.from, years, "0");
    T.options(controls.to, years, String(years.length - 1));
    T.options(controls.user, items(data.users), "0");
    Object.keys(FILTERS).forEach(fillFilter);

    function chosen(name) {
      var value = controls[name].value;
      return value === ALL || value === EACH ? null : Number(value);
    }

    // The totals of the selected rows, by level of the breakdown.
    function totals() {
      var from = Number(controls.from.value), to = Number(controls.to.value);
      var by = controls.by.value;
      var filters = Object.keys(FILTERS)
        .filter(function (name) { return chosen(name) !== null; })
        .map(function (name) { return { column: FILTERS[name].column, level: chosen(name) }; });
      var zeros = function () { return data.rows[0].slice(FIRST_COUNT).map(function () { return 0; }); };
      var groups = {};
      data.rows.forEach(function (row) {
        if (row[0] < from || row[0] > to) return;
        for (var i = 0; i < filters.length; i++) {
          if (row[filters[i].column] !== filters[i].level) return;
        }
        var key = by === "year" ? row[0] : row[FILTERS[by].column];
        var sums = groups[key];
        if (!sums) sums = groups[key] = zeros();
        for (var j = FIRST_COUNT; j < row.length; j++) sums[j - FIRST_COUNT] += row[j];
      });
      var levels = by === "year"
        ? data.years.slice(from, to + 1).map(function (year, i) { return { key: from + i, label: String(year), year: year }; })
        : data[FILTERS[by].list].map(function (label, i) { return { key: i, label: label }; });
      return levels.map(function (level) {
        level.sums = groups[level.key] || zeros();
        return level;
      });
    }

    // The chosen outcome of a set of totals: a value, and for a fatal share its interval.
    function measure(sums) {
      var outcome = OUTCOMES[controls.outcome.value];
      var crashes = sums[CRASHES];
      if (outcome.count !== undefined) {
        var column = outcome.count === USERS ? USERS + Number(controls.user.value) : outcome.count;
        return { value: sums[column], crashes: crashes };
      }
      if (!crashes) return { value: null, crashes: 0 };
      var out = { value: (PER * sums[outcome.share]) / crashes, crashes: crashes };
      if (outcome.share === FATAL) {
        var interval = T.wilson(sums[FATAL], crashes, data.z);
        out.low = PER * interval.low;
        out.high = PER * interval.high;
      }
      return out;
    }

    function isShare() { return OUTCOMES[controls.outcome.value].share !== undefined; }
    function format(value) { return T.number(value, isShare() ? 2 : 0); }
    // Axis ticks with only the decimals they need.
    function tick(value) {
      var decimals = Number(value.toFixed(1)) === Math.round(value) ? 0 : Number(value.toFixed(2)) === Number(value.toFixed(1)) ? 1 : 2;
      return T.number(value, decimals);
    }
    // The outcome's name, in the singular for a count of one.
    function outcomeLabel(value) {
      var outcome = OUTCOMES[controls.outcome.value];
      var label = value === 1 && outcome.one ? outcome.one : outcome.label;
      return outcome.count === USERS ? label + ": " + data.users[Number(controls.user.value)].toLowerCase() : label;
    }
    function firstYear() { return data.years[Number(controls.from.value)]; }
    function lastYear() { return data.years[Number(controls.to.value)]; }
    // Whether the selected years hold a year.
    function selected(year) { return year >= firstYear() && year <= lastYear(); }
    function yearSpan() {
      return firstYear() === lastYear() ? String(firstYear()) : firstYear() + "–" + lastYear();
    }
    // The selected crashes in words, the breakdown's levels as "each" region, road type or crash
    // type, or as "any" of them, and a chosen level by its full name, which the menu can shorten.
    // "Not recorded" takes its noun: "road type not recorded".
    function scopeOf(each) {
      return Object.keys(FILTERS).map(function (name) {
        if (controls[name].value === EACH) return each + " " + NOUNS[name];
        var level = chosen(name);
        var label = level === null ? FILTERS[name].all : data[FILTERS[name].list][level];
        if (label === data.notRecorded) return NOUNS[name] + " " + label.toLowerCase();
        return name === "region" ? label : label.toLowerCase();
      }).concat([yearSpan()]).join(", ");
    }
    function capital(text) { return text.charAt(0).toUpperCase() + text.slice(1); }
    function scopeText() { return capital(scopeOf("each")); }

    function cell(tag, text, attributes) { return T.element(tag, attributes || {}, text); }

    // The levels of the breakdown with their results: years in order, other levels from the
    // largest value down, with records that do not name the level last.
    function figuresOf(levels, by) {
      var rows = levels.map(function (level) {
        return { label: level.label, year: level.year, result: measure(level.sums) };
      });
      if (by !== "year") {
        rows.sort(function (a, b) {
          var lastA = a.label === data.notRecorded, lastB = b.label === data.notRecorded;
          if (lastA !== lastB) return lastA ? 1 : -1;
          var x = a.result.value === null ? -1 : a.result.value, y = b.result.value === null ? -1 : b.result.value;
          return y - x;
        });
      }
      return rows;
    }
    function lowSupport(result) { return result.crashes > 0 && result.crashes < data.minSupport; }

    function drawTable(rows, by) {
      figures.textContent = "";
      var outcome = controls.outcome.value;
      var interval = outcome === "fatal_share";
      var table = T.element("table");
      table.appendChild(cell("caption", outcomeLabel() + " by " + NOUNS[by] + ". " + scopeText(), { class: "visually-hidden" }));
      var head = T.element("tr");
      var columns = [NOUNS[by].charAt(0).toUpperCase() + NOUNS[by].slice(1), "Injury crashes"];
      if (outcome !== "crashes") columns.push(OUTCOMES[outcome].short || outcomeLabel());
      if (interval) columns.push("95% interval");
      columns.forEach(function (name, i) { head.appendChild(cell("th", name, i ? { scope: "col", class: "num" } : { scope: "col" })); });
      table.appendChild(T.element("thead")).appendChild(head);
      var body = table.appendChild(T.element("tbody"));
      rows.forEach(function (figure) {
        var result = figure.result;
        var row = T.element("tr");
        var label = cell("th", figure.label, { scope: "row" });
        if (lowSupport(result)) {
          label.appendChild(document.createTextNode(" "));
          label.appendChild(cell("span", "low support", { class: "tool-flag" }));
        }
        row.appendChild(label);
        row.appendChild(cell("td", T.number(result.crashes, 0), { class: "num" }));
        if (outcome !== "crashes") row.appendChild(cell("td", format(result.value), { class: "num" }));
        if (interval) {
          row.appendChild(cell("td", result.value === null ? "–" : T.range(result.low, result.high, format), { class: "num" }));
        }
        body.appendChild(row);
      });
      figures.appendChild(table);
    }

    function drawChart(rows, by) {
      var label = outcomeLabel();
      var description = label + " by " + NOUNS[by] + ". " + scopeText();
      if (by === "year") {
        T.lineChart(chart, {
          series: [{ label: label, points: rows.map(function (row) { return [row.year, row.result.value]; }) }],
          format: format,
          tick: tick,
          yLabel: label,
          description: description,
        });
        return;
      }
      var bars = rows.map(function (row) {
        var result = row.result;
        return { label: row.label, value: result.value, low: result.low, high: result.high, muted: lowSupport(result) };
      });
      T.barChart(chart, { bars: bars, format: format, tick: tick, xLabel: label, description: description });
    }

    function line(parts) {
      var item = T.element("li");
      parts.forEach(function (part) {
        if (typeof part === "string") item.appendChild(document.createTextNode(part));
        else item.appendChild(T.element("a", { href: part.href }, part.text));
      });
      caveats.appendChild(item);
    }

    // "a", "a and b", "a, b and c"; with serial set, "a, and b" and "a, b, and c", for items that
    // hold an "and" of their own.
    function list(items, serial) {
      if (items.length < 2) return items.join("");
      return items.slice(0, -1).join(", ") + (serial ? ", and " : " and ") + items[items.length - 1];
    }
    function roadName(position) { return data.roads[position].toLowerCase(); }
    // A count of records in running text: in words up to nine.
    function counted(n) {
      var words = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"];
      return words[n] || T.number(n, 0);
    }
    // Whether the selection is read by a dimension the records code their own way: one of its
    // levels is chosen or it is the breakdown. A crash with no code recorded is in no such coding.
    function readBy(name, by) {
      var level = chosen(name);
      return by === name || (level !== null && data[FILTERS[name].list][level] !== data.notRecorded);
    }

    // The changes in the towns whose crashes a region's records cover that move its crashes in
    // towns. data.towns has one entry per region and year. A change matters to a selection that
    // holds its year or the one before, and to all roads or urban streets, where nearly all of the
    // towns' crashes are. The changes of one region's records alone, chosen or not, say through
    // which towns and by how much; those of several name each region with its years.
    function drawTowns() {
      var road = chosen("road"), region = chosen("region");
      if (road !== null && road !== data.streets) return;
      var moves = data.towns.filter(function (move) {
        return (selected(move.year) || selected(move.year - 1)) && (region === null || move.region === region);
      });
      if (!moves.length) return;
      var link = { href: "data.html#coding-breaks", text: "coding breaks" };
      if (moves.some(function (move) { return move.region !== moves[0].region; })) {
        var named = [], keyed = {};
        moves.forEach(function (move) {
          if (!keyed[move.region]) named.push(keyed[move.region] = { name: move.name, years: [] });
          keyed[move.region].years.push(String(move.year));
        });
        line([
          "Some regions' records change the towns whose crashes they cover from one year to the next: " +
            list(named.map(function (item) { return item.name + " in " + list(item.years); }), true) +
            ". Crashes in towns there, and in Spain as a whole, are not comparable across those years (",
          link,
          ").",
        ]);
        return;
      }
      line([
        capital(moves[0].name) + " records change the towns whose crashes they cover: " +
          moves.map(function (move) { return move.text; }).join("; and ") +
          ". Crashes in towns there are not comparable across " + (moves.length > 1 ? "those years" : "that year") + " (",
        link,
        ").",
      ]);
    }

    // The moves between road types that the selection includes. data.breaks has one entry per
    // region and year in which the region's records move crashes from one road type to another;
    // they matter only where a road type is chosen or is the breakdown, and in the selected years.
    // The moves of one region's records alone, chosen or not, say between which road types; those
    // of several name each region with its years. Where the records then hold no crash on a road
    // type for some years (move.empty), the move also matters to those years, for its region or a
    // breakdown by region, and the line says how long.
    function drawRoadBreaks(by) {
      var road = chosen("road"), region = chosen("region");
      if (!readBy("road", by)) return;
      var moves = data.breaks.filter(function (move) {
        var emptied = (region !== null || by === "region") && move.empty.some(selected) &&
          (road === null || move.none.indexOf(road) >= 0);
        return (selected(move.year) || emptied) && (region === null || move.region === region) &&
          (road === null || move.roads.indexOf(road) >= 0);
      });
      if (!moves.length) return;
      var several = moves.some(function (move) { return move.region !== moves[0].region; });
      var link = { href: "data.html#coding-breaks", text: "coding breaks" };
      var groups = [], keyed = {};
      moves.forEach(function (move) {
        var key = several ? String(move.region) : move.roads.join(",") + "/" + move.none.join(",");
        if (!keyed[key]) groups.push(keyed[key] = { move: move, years: [] });
        keyed[key].years.push(String(move.year));
      });
      if (several) {
        var named = groups.map(function (group) { return group.move.name + " in " + list(group.years); });
        var serial = named.some(function (item) { return item.indexOf(" and ") >= 0; });
        line([
          "Some regions' records move crashes from one road type to another from one year to the next: " +
            list(named, serial) + " (",
          link,
          ").",
        ]);
        return;
      }
      var phrases = groups.map(function (group) {
        var phrase = "between " + list(group.move.roads.map(roadName)) + " in " + list(group.years);
        if (group.move.none.length) {
          var empty = group.move.empty, none = " record none on " + list(group.move.none.map(roadName));
          phrase += empty.length > 1 ? ", and" + none + " in " + empty[0] + "–" + empty[empty.length - 1] :
            ", when they" + none;
        }
        return phrase;
      });
      line([capital(moves[0].name) + " records move crashes " + phrases.join(", and ") + " (", link, ")."]);
    }

    // The other changes of the latest records that the data page lists and the counts are open to
    // (data.recodings), each in the selected years only: Barcelona's ring roads coded as urban
    // roads, which moves their crashes between road types, where a road type is chosen or is the
    // breakdown and the Catalan records are in the selection; and the years with far fewer Basque
    // crashes in towns, with what the records show of the fall being in their recording, for the
    // Basque Country or a breakdown by region.
    function drawRecodings(by) {
      var region = chosen("region"), recodings = data.recodings;
      var catalanRecords = region === null || region === data.catalonia;
      var rondes = recodings.rondes.filter(selected);
      if (rondes.length && catalanRecords && readBy("road", by)) {
        var last = rondes[rondes.length - 1];
        line([
          "Catalonia's records code Barcelona's ring roads as urban roads in " + list(rondes.map(String)) +
            ", those inside the city with the road type of an urban street (",
          { href: "data.html#coding-" + last, text: "changes of " + last },
          ").",
        ]);
      }
      var basque = recodings.basque.filter(function (fall) { return selected(fall.year); });
      if (basque.length && (region === data.basque || by === "region")) {
        var latest = basque[basque.length - 1].year;
        line([
          "The Basque Country's records hold " +
            basque
              .map(function (fall) {
                return fall.fall + "% fewer crashes in towns in " + fall.year + " than the year before" + (fall.where ? ", " + fall.where : "");
              })
              .join(", and ") +
            ", while their interurban crashes hold steady." +
            basque
              .filter(function (fall) { return fall.recording; })
              .map(function (fall) { return " Part of the fall is in the recording: " + fall.recording + "."; })
              .join("") +
            " It is not read as a change in safety (",
          { href: "data.html#coding-" + latest, text: "changes of " + latest },
          ").",
        ]);
      }
    }

    // The records in the selection that carry placeholders for the crash's circumstances
    // (data.recodings.placeholders: whose records and which years'), each with one death after the
    // first day, so as many as those deaths. The deaths count, under the road user killed, and the
    // records count as no crash.
    function drawPlaceholders(deaths) {
      if (!deaths) return;
      var records = data.recodings.placeholders;
      var years = records.years.filter(selected);
      var last = years[years.length - 1];
      var user = " under the road-user group of the person killed, but the ";
      var none = " as no crash and no fatal crash (";
      line([
        "The selection holds " + counted(deaths) + " of " + records.name + " records of " +
          list(years.map(String)) + " that carry placeholders for the crash's circumstances, " +
          (deaths === 1
            ? "with one death after the first day: the death counts," + user + "record counts" + none
            : "each with one death after the first day: the deaths count, each" + user + "records count" + none),
        { href: "data.html#coding-" + last, text: "changes of " + last },
        ").",
      ]);
    }

    // The records that code the crash type their own way. data.typeRegimes has one entry per set
    // of records: its region, its name as an owner, the years in which it codes the crash type its
    // own way and those years in words, and what its records do, in parts that each hold in some
    // of those years, with the years that open the part's sentence; for the Catalan provinces also
    // how the explorer reads their overturn code. A part or a reading can carry exceptions, clauses
    // added to its text where the selection includes their years, and a tail that closes it. They
    // matter only where a crash type is chosen or is the breakdown, and a selection includes a set
    // of records, a part or an exception when it holds its region and one of its years. For Spain
    // or each region the line names every set the selection includes, with its years; for one
    // region, one line per set says what its records do in the parts the selection includes.
    function drawTypeRegimes(by) {
      var region = chosen("region");
      if (!readBy("type", by)) return;
      function during(item) { return item.years.some(selected); }
      function clause(item) {
        var exceptions = (item.exceptions || []).filter(during).map(function (exception) { return exception.text; });
        return [item.text].concat(exceptions).join(", ") + (item.tail || "");
      }
      var included = data.typeRegimes.filter(function (regime) {
        return during(regime) && (region === null || regime.region === region);
      });
      if (!included.length) return;
      var link = { href: "data.html#coding-breaks", text: "coding breaks" };
      if (region === null) {
        var named = included.map(function (regime) { return regime.name + " " + regime.when; });
        var serial = named.some(function (item) { return item.indexOf(" and ") >= 0; });
        var readings = included
          .filter(function (regime) { return regime.reading; })
          .map(function (regime) { return " " + clause(regime.reading) + "."; })
          .join("");
        line(["Some records in this selection code the crash type their own way: " + list(named, serial) + " (", link, ")." + readings]);
        return;
      }
      included.forEach(function (regime) {
        // The first sentence names the records; the others go on with "they".
        var sentences = regime.parts.filter(during).map(function (part, index) {
          var subject = index === 0 ? regime.name + " records" : "they";
          return capital(part.lead ? part.lead + " " + subject : subject) + " " + clause(part);
        });
        line([sentences.join(". ") + " (", link, ")."]);
      });
    }

    // How the records code the selected crashes: the towns they cover, the moves between road
    // types, the latest records' other changes and the crash types coded their own way.
    function drawCodings(by) {
      drawTowns();
      drawRoadBreaks(by);
      drawRecodings(by);
      drawTypeRegimes(by);
    }

    function drawCaveats(results, by, placeholders) {
      caveats.textContent = "";
      var outcome = controls.outcome.value;
      if (outcome !== "crashes") {
        line(["Deaths are those within 30 days of the crash; a fatal crash had at least one."]);
      }
      if (isShare()) {
        line(["Shares are among injury crashes recorded by the police, not rates per person, vehicle or kilometre driven."]);
      } else {
        line(["Only injury crashes recorded by the police are counted."]);
      }
      drawPlaceholders(placeholders);
      drawCodings(by);
      var low = results.some(lowSupport);
      if (low) {
        line(["Rows marked low support rest on fewer than " + data.minSupport + " injury crashes: numbers that small vary widely by chance."]);
      }
    }

    // The table needs a keyboard stop only while it is wider than its column, as site.js gives the
    // tables of the other pages; site.js looks when the page loads, before this one is drawn.
    function tableStop() {
      if (figures.scrollWidth > figures.clientWidth + 1) figures.setAttribute("tabindex", "0");
      else figures.removeAttribute("tabindex");
    }

    // The levels of the breakdown and the totals over them.
    function result() {
      var levels = totals();
      var all = levels[0].sums.map(function (_, j) {
        return levels.reduce(function (sum, level) { return sum + level.sums[j]; }, 0);
      });
      return { levels: levels, all: all };
    }

    function render() {
      ["region", "road", "type"].forEach(fillFilter);
      userField.hidden = controls.outcome.value !== "user";
      var by = controls.by.value;
      var shown = result(), levels = shown.levels, all = shown.all;
      if (!all[CRASHES]) {
        headline.textContent = "No injury crash is counted for this selection.";
        scope.textContent = "The records cover " + data.years[0] + "–" + data.years[data.years.length - 1] +
          "; none of their injury crashes is counted under " + scopeOf("any") + ".";
        chart.textContent = "";
        figures.textContent = "";
        tableStop();
        caveats.textContent = "";
        drawCodings(by);
        announce(headline.textContent);
        return;
      }
      var total = measure(all);
      headline.textContent = "";
      headline.appendChild(cell("strong", format(total.value)));
      var label = outcomeLabel(total.value);
      headline.appendChild(document.createTextNode(" " + label.charAt(0).toLowerCase() + label.slice(1)));
      if (total.low !== undefined) {
        headline.appendChild(document.createTextNode(" (95% interval " + T.range(total.low, total.high, format) + ")"));
      }
      var crashes = T.number(total.crashes, 0) + (total.crashes === 1 ? " injury crash" : " injury crashes");
      scope.textContent = scopeText() + (isShare() ? "; " + crashes : "") + ".";
      var rows = figuresOf(levels, by);
      drawChart(rows, by);
      drawTable(rows, by);
      tableStop();
      drawCaveats(rows.map(function (row) { return row.result; }), by, all[PLACEHOLDERS]);
      announce(headline.textContent + ". " + scope.textContent);
    }

    function changed(event) {
      var target = event.target;
      if (target === controls.from && Number(controls.from.value) > Number(controls.to.value)) {
        controls.to.value = controls.from.value;
      }
      if (target === controls.to && Number(controls.to.value) < Number(controls.from.value)) {
        controls.from.value = controls.to.value;
      }
      render();
    }
    form.addEventListener("change", changed);
    form.addEventListener("submit", function (event) { event.preventDefault(); });
    T.onResize(function () {
      var by = controls.by.value, shown = result();
      if (shown.all[CRASHES]) drawChart(figuresOf(shown.levels, by), by);
      tableStop();
    });
    render();
  }
})();
