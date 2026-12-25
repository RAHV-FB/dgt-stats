/* The driver risk comparison: two groups of car drivers side by side. Every value, interval and
   range, and every sentence on what a figure per kilometre establishes, comes from
   driver-risk.json; the script only chooses which to show and says what they are. */
(function () {
  "use strict";

  var root = document.querySelector('[data-tool="driver-risk"]');
  if (!root || !window.Tools) return;
  var T = window.Tools;
  var form = root.querySelector("[data-controls]");
  var field = function (name) { return form.elements[name]; };
  var show = function (name, visible) { root.querySelector('[data-field="' + name + '"]').hidden = !visible; };
  var out = {
    headline: root.querySelector("[data-headline]"),
    detail: root.querySelector("[data-detail]"),
    chart: root.querySelector("[data-chart]"),
    note: root.querySelector("[data-note]"),
  };
  var announce = T.announcer(root.querySelector("[data-status]"));
  var groupFields = root.querySelector("[data-groups]");
  var data = null;
  var PER_KM = { involved_per_km: true, killed_per_km: true };
  var DIFFERENT = "Choose two different groups to compare them.";

  // The menu gives each measure its short name, which the closed list shows whole; the chart
  // carries the full one.
  function measures() {
    var list = data.age.map(function (m) { return { value: m.id, label: m.menu }; });
    if (field("mode").value === "sex") {
      return list.filter(function (m) { return PER_KM[m.value] || data.sex.observed[m.value]; });
    }
    return list;
  }
  function measure() {
    var id = field("measure").value;
    for (var i = 0; i < data.age.length; i += 1) if (data.age[i].id === id) return data.age[i];
    return null;
  }
  function ratio(v) { return T.number(v, 2); }
  function ageLabel(g) { return data.age_labels[g]; }
  function drivers(g) { return "drivers aged " + ageLabel(g); }

  function controls(keep) {
    var mode = field("mode").value;
    T.options(field("measure"), measures(), keep ? undefined : "involved_per_km");
    var m = measure();
    var sex = mode === "sex", bands = sex && !PER_KM[m.id];
    show("a", !sex); show("b", !sex);
    show("band", bands);
    // Men against women per kilometre is at 18 and over: no group is left to choose.
    groupFields.hidden = sex && !bands;
    if (!sex) chooseGroups(m, keep);
  }

  // The age groups a measure offers. A choice it still offers is kept. One it does not goes back to
  // its list's first choice or, where the other list holds that, to the first group that differs,
  // so that a change of measure never leaves a group compared with itself.
  function chooseGroups(m, keep) {
    var first = { a: "18-29", b: data.reference };
    var offered = data.ages.filter(function (g) { return m.groups[g]; });
    var chosen = keep ? { a: field("a").value, b: field("b").value } : { a: first.a, b: first.b };
    [["a", "b"], ["b", "a"]].forEach(function (pair) {
      if (offered.indexOf(chosen[pair[0]]) >= 0) return;
      chosen[pair[0]] = [first[pair[0]]].concat(offered).filter(function (g) { return g !== chosen[pair[1]]; })[0];
    });
    var items = offered.map(function (g) { return { value: g, label: ageLabel(g) }; });
    T.options(field("a"), items, chosen.a);
    T.options(field("b"), items, chosen.b);
  }

  // The figures a chart draws, as a table that a screen reader can read in full. A table takes
  // the width of its content, so a hidden block holds it.
  function figures(caption, columns, rows) {
    var holder = T.element("div", { class: "visually-hidden", "data-figures": "" });
    var table = holder.appendChild(T.element("table"));
    table.appendChild(T.element("caption", {}, caption));
    var head = T.element("tr");
    columns.forEach(function (name) { head.appendChild(T.element("th", { scope: "col" }, name)); });
    table.appendChild(T.element("thead")).appendChild(head);
    var body = table.appendChild(T.element("tbody"));
    rows.forEach(function (cells) {
      var row = body.appendChild(T.element("tr"));
      cells.forEach(function (text, i) { row.appendChild(T.element(i ? "td" : "th", i ? {} : { scope: "row" }, text)); });
    });
    out.chart.appendChild(holder);
  }

  function renderPerKmAge(m) {
    var a = field("a").value, b = field("b").value;
    var chosen = a === b ? [a] : [a, b];
    var sentences = [], details = [];
    // Each group's sentence says what its figure establishes; its interval and range follow, and
    // the figures for 65-74 and 75 and over carry the condition they rest on.
    chosen.forEach(function (g) {
      if (g === data.reference) return;
      sentences.push(m.groups[g].sentence);
      details.push(m.groups[g].detail);
    });
    if (!sentences.length) sentences.push(drivers(data.reference).replace(/^d/, "D") + " are the reference: every per-kilometre figure is a ratio to their rate.");
    if (chosen.some(function (g) { return m.groups[g].conditional; })) details.push(m.condition);
    if (a === b) {
      details.push(DIFFERENT);
    } else if (a !== data.reference && b !== data.reference) {
      // Two ratios to the same reference: no interval is estimated for the ratio between them,
      // so it is not printed.
      details.push("Both figures are ratios to " + drivers(data.reference) + "; how they compare with each other is not estimated here.");
    }
    out.headline.textContent = sentences.join(" ");
    out.detail.textContent = details.join(" ");
    var groups = data.ages.filter(function (g) { return m.groups[g]; });
    var bars = groups.map(function (g) {
      var e = m.groups[g];
      return { label: ageLabel(g), value: e.value, low: e.low, high: e.high, shown: g === data.reference ? "1" : e.ratio,
        rangeLow: e.range_low, rangeHigh: e.range_high, muted: g !== a && g !== b };
    });
    var description = m.label + " by age, as a ratio to drivers aged " + ageLabel(data.reference);
    T.barChart(out.chart, { bars: bars, log: true, reference: 1, style: "dot",
      xLabel: "Times the rate of drivers aged " + ageLabel(data.reference) + " (log scale). Line: 95% sampling interval; band: range under other assumptions.",
      description: description });
    // The table quotes every group, the conditional ones included, so its caption carries the
    // condition.
    figures(description + "." + (m.condition ? " " + m.condition : ""),
      ["Age", "Times the " + ageLabel(data.reference) + " rate", "95% sampling interval", "Range under other assumptions"],
      groups.map(function (g) {
        var e = m.groups[g];
        return g === data.reference ? [ageLabel(g), "1", "", ""] : [ageLabel(g), e.ratio, e.interval, e.range];
      }));
    out.note.textContent = "Estimate for Spain, " + data.year + ", private-car drivers; the kilometres by age come from travel surveys.";
  }

  // Whether group ``whole`` is made of others, ``part`` among them.
  function holds(whole, part) { return (data.parts[whole] || []).indexOf(part) >= 0; }

  function renderObservedAge(m) {
    var a = field("a").value, b = field("b").value;
    var f = function (v) { return T.number(v, m.decimals); };
    var ga = m.groups[a], gb = m.groups[b];
    var line = function (g, x) { return ageLabel(g) + ": " + f(x.value) + " " + m.scale + " (95% interval " + f(x.ci[0]) + "–" + f(x.ci[1]) + ")"; };
    out.headline.textContent = line(a, ga) + ".";
    if (a === b) {
      out.detail.textContent = DIFFERENT;
    } else {
      var r = m.pairs[a + "|" + b];
      var text = line(b, gb) + ". " + ageLabel(a) + " against " + ageLabel(b) + ": " +
        ratio(r[0]) + " times (95% interval " + ratio(r[1]) + "–" + ratio(r[2]) + ").";
      var whole = holds(a, b) ? a : holds(b, a) ? b : null;
      if (whole) {
        text += " " + ageLabel(whole) + " includes the drivers aged " + ageLabel(whole === a ? b : a) +
          ", and the interval allows for the drivers counted in both.";
      }
      out.detail.textContent = text;
    }
    var groups = data.ages.filter(function (g) { return m.groups[g]; });
    var bars = groups.map(function (g) {
      var x = m.groups[g];
      return { label: ageLabel(g), value: x.value, low: x.ci[0], high: x.ci[1], muted: g !== a && g !== b };
    });
    T.barChart(out.chart, { bars: bars, format: f, xLabel: m.label + ". Line: 95% interval.",
      description: m.label + " by age" });
    figures(m.label + " by age.", ["Age", "Rate " + m.scale, "95% interval"], groups.map(function (g) {
      var x = m.groups[g];
      return [ageLabel(g), f(x.value), f(x.ci[0]) + "–" + f(x.ci[1])];
    }));
    out.note.textContent = "Observed, Spain, " + data.year + ", private-car drivers.";
  }

  function renderSex(m) {
    if (PER_KM[m.id]) {
      var k = data.sex.per_km[m.id];
      // The headline says what the ratio establishes; the detail gives its interval and range, and
      // the ratio at equal age. The chart draws the ratios the text states, and no other.
      out.headline.textContent = k.sentence;
      out.detail.textContent = k.detail + (k.by_age ? " " + k.by_age : "");
      var about = m.label + ", men against women, at 18 and over" + (k.by_age ? " and by age" : "");
      T.barChart(out.chart, { bars: k.rows.map(function (e) {
        return { label: e.label, value: e.ratio, low: e.low, high: e.high, rangeLow: e.range_low, rangeHigh: e.range_high, shown: e.shown };
      }), log: true, reference: 1, style: "dot",
        xLabel: "Ratio of men to women (log scale). Line: 95% sampling interval; band: range across the regional profiles.",
        description: about });
      figures(about + ".", ["Age", "Times women's rate", "95% sampling interval", "Range across the regional profiles"],
        k.rows.map(function (e) { return [e.label, e.shown, e.interval, e.range]; }));
      out.note.textContent = "Estimate for Spain, " + data.year + ", private-car drivers aged 18 and over.";
      return;
    }
    var band = data.sex.observed[m.id][field("band").value];
    var f = function (v) { return T.number(v, m.decimals); };
    var part = function (who, x) { return who + " " + f(x[0]) + " (95% interval " + f(x[1]) + "–" + f(x[2]) + ")"; };
    out.headline.textContent = band.label + ": " + part("men", band.men) + ", " + part("women", band.women) + " " + m.scale + ".";
    // Where the pooled years' ratios differ by more than chance in the counts, the lowest and the
    // highest year's stand in place of the interval, as on the drivers page.
    out.detail.textContent = "Men against women: " + ratio(band.ratio[0]) + " times (" +
      (band.years_apart || "95% interval " + ratio(band.ratio[1]) + "–" + ratio(band.ratio[2])) + ")." +
      (band.equal_age ? " " + band.equal_age : "");
    var pair = [["Men", band.men], ["Women", band.women]];
    var description = m.label + ", men and women aged " + band.label;
    T.barChart(out.chart, { bars: pair.map(function (p) { return { label: p[0], value: p[1][0], low: p[1][1], high: p[1][2] }; }),
      format: f, xLabel: m.label + ", " + band.label + ". Line: 95% interval.", description: description });
    figures(description + ".", ["Sex", "Rate " + m.scale, "95% interval"], pair.map(function (p) {
      return [p[0], f(p[1][0]), f(p[1][1]) + "–" + f(p[1][2])];
    }));
    out.note.textContent = "Observed, Spain, " + data.sex.years + " pooled, private-car drivers.";
  }

  function render() {
    var m = measure();
    if (field("mode").value === "sex") renderSex(m);
    else if (PER_KM[m.id]) renderPerKmAge(m);
    else renderObservedAge(m);
    announce(out.headline.textContent);
  }

  function reset() {
    T.options(field("mode"), [{ value: "age", label: "Age groups" }, { value: "sex", label: "Men and women" }], "age");
    T.options(field("band"), data.sex.bands.map(function (b) { return { value: b, label: data.sex.observed.involved_per_licence[b].label }; }), data.sex.bands[0]);
    controls(false);
    render();
  }

  T.load(root.getAttribute("data-src"), root, function (loaded) {
    data = loaded;
    reset();
    field("mode").addEventListener("change", function () { controls(false); render(); });
    ["measure", "a", "b"].forEach(function (name) {
      field(name).addEventListener("change", function () { controls(true); render(); });
    });
    field("band").addEventListener("change", render);
    form.querySelector("[data-reset]").addEventListener("click", reset);
    T.onResize(render);
  });
})();
