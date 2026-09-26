"use strict";
// Static dashboard: reads precomputed JSON from ./data and draws SVG charts. No server code.

const NS = "http://www.w3.org/2000/svg";
const WD = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
const state = { index: null, user: null, doc: null, facet: "place", horizon: "30min", day: null };
const cache = new Map();
const tip = document.getElementById("tooltip");

const css = (v) => getComputedStyle(document.querySelector(".viz-root")).getPropertyValue(v).trim();
const FACETS = {
  place: { names: ["A (most visited)", "B (second place)", "other / transit", "no GPS fix"], colors: () => [css("--series-1"), css("--series-2"), css("--series-3"), css("--neutral")] },
  motion: { names: ["still", "handled", "active"], colors: () => [css("--seq-1"), css("--seq-2"), css("--seq-3")] },
  charge: { names: ["unplugged", "plugged in"], colors: () => [css("--neutral"), css("--series-1")] },
};
// token id = (place*3 + motion)*2 + charge
function parts(t) { const p = Math.floor(t / 6), r = t % 6; return { place: p, motion: Math.floor(r / 2), charge: r % 2 }; }
function tokName(t) {
  if (t < 0 || t >= 24) return "not recorded";
  const q = parts(t);
  return `${state.index.places[q.place]} | ${state.index.motions[q.motion]} | ${state.index.charges[q.charge]}`;
}
function facetColor(t) { if (t < 0 || t >= 24) return null; return FACETS[state.facet].colors()[parts(t)[state.facet]]; }
const hhmm = (s) => `${String(Math.floor(s / 2)).padStart(2, "0")}:${s % 2 ? "30" : "00"}`;
const fmt = (x, d = 3) => (x === null || x === undefined || Number.isNaN(x) ? "n/a" : Number(x).toFixed(d));

function el(tag, attrs = {}, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}
function svg(container, w, h) {
  container.innerHTML = "";
  const s = el("svg", { width: w, height: h, viewBox: `0 0 ${w} ${h}`, role: "img" });
  container.appendChild(s);
  return s;
}
function text(parent, x, y, str, attrs = {}) { const t = el("text", { x, y, ...attrs }, parent); t.textContent = str; return t; }
function showTip(evt, html) {
  tip.innerHTML = html; tip.hidden = false;
  const pad = 14, r = tip.getBoundingClientRect();
  let x = evt.clientX + pad, y = evt.clientY + pad;
  if (x + r.width > innerWidth - 8) x = evt.clientX - r.width - pad;
  if (y + r.height > innerHeight - 8) y = evt.clientY - r.height - pad;
  tip.style.left = `${x}px`; tip.style.top = `${y}px`;
}
function hideTip() { tip.hidden = true; }
function legend(container, items) {
  container.innerHTML = items.map(([label, color, kind]) =>
    `<span><i class="${kind || ""}" style="background:${color}"></i>${label}</span>`).join("");
}
function chartWidth(elm, min = 560) { return Math.max(min, elm.clientWidth || 900); }

async function loadJSON(url) {
  if (cache.has(url)) return cache.get(url);
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  const j = await r.json();
  cache.set(url, j);
  return j;
}

// ---------- header ----------
function drawTiles() {
  const cu = state.index.results.cross_user.table;
  const an = state.index.anomaly;
  const bases = ["yesterday", "last_week", "persistence", "user_majority", "user_profile"];
  const best = bases.reduce((a, b) => (cu[b].top1.mean > cu[a].top1.mean ? b : a));
  const tiles = [
    [fmt(cu.transformer.top1.mean * 100, 1) + "%", `Transformer top-1 accuracy, unseen participants (best baseline, ${state.index.labels[best].toLowerCase()}: ${fmt(cu[best].top1.mean * 100, 1)}%)`],
    [fmt(cu.transformer.nll.mean, 2), `Transformer NLL in nats (best baseline: ${fmt(Math.min(...bases.map((b) => cu[b].nll.mean)), 2)})`],
    [fmt(an.weekend_swap.z_transformer_mc, 2), `AUROC, weekday replaced by a weekend day, transformer MC Dropout z-score (time-of-day profile: ${fmt(an.weekend_swap.z_profile, 2)})`],
    [fmt(state.index.calibration.mc_dropout.ece, 3), `ECE of MC Dropout forecasts (deterministic: ${fmt(state.index.calibration.deterministic.ece, 3)})`],
  ];
  document.getElementById("tiles").innerHTML = tiles.map(([v, l]) => `<div class="tile"><div class="v">${v}</div><div class="l">${l}</div></div>`).join("");
}

// ---------- heatmap ----------
function drawHeatmap() {
  const { doc } = state;
  const box = document.getElementById("heatmap");
  const f = FACETS[state.facet];
  legend(document.getElementById("heat-legend"), f.names.map((n, i) => [n, f.colors()[i]]));
  const left = 78, top = 18, cw = Math.max(10, Math.floor((chartWidth(box) - left - 10) / 48)), ch = 18, gap = 2;
  const W = left + 48 * cw + 10, H = top + doc.days.length * (ch + gap) + 6;
  const s = svg(box, W, H);
  for (let h = 0; h <= 24; h += 3) text(s, left + h * 2 * cw, 12, `${String(h).padStart(2, "0")}:00`, { "text-anchor": "middle" });
  const ts = doc.temporal_test_start;
  doc.days.forEach((d, r) => {
    const y = top + r * (ch + gap);
    const toks = doc.tokens[d.day];
    const g = el("g", { class: "row-hit" }, s);
    if (d.day === state.day) el("rect", { x: 2, y: y - 1, width: W - 4, height: ch + 2, fill: "none", stroke: css("--text-secondary"), "stroke-width": 1.5, rx: 4 }, g);
    text(g, 6, y + ch - 5, `Day ${d.day + 1} ${WD[d.weekday]}`, { class: "ink" });
    toks.forEach((t, sl) => {
      const c = facetColor(t);
      const x = left + sl * cw;
      const rect = el("rect", { x: x + 1, y, width: cw - gap, height: ch, rx: 2,
        fill: c || "none", stroke: c ? "none" : css("--grid"), "stroke-width": c ? 0 : 1 }, g);
      rect.addEventListener("mousemove", (e) => showTip(e, `<b>Day ${d.day + 1} (${WD[d.weekday]}) ${hhmm(sl)}</b><br>${tokName(t)}`));
      rect.addEventListener("mouseleave", hideTip);
    });
    g.addEventListener("click", () => { state.day = d.day; drawHeatmap(); drawForecast(); });
    if (d.day === ts.day) {
      const x = left + ts.slot * cw;
      el("line", { x1: x, x2: x, y1: y - 2, y2: y + ch + 2, stroke: css("--text-primary"), "stroke-width": 2 }, s);
    }
  });
  const tsRow = doc.days.findIndex((d) => d.day === ts.day);
  if (tsRow >= 0) text(s, W - 8, H - 1, "| start of this participant's temporal test period (last 30%)", { "text-anchor": "end" });
}

// ---------- forecast ----------
function drawForecast() {
  const { doc } = state;
  const d = doc.days.find((x) => x.day === state.day) || doc.days[0];
  const fc = doc.forecast[state.horizon];
  const actual = doc.tokens[d.day], pred = fc.pred[d.day], pers = fc.persistence[d.day];
  const pa = fc.p_actual[d.day], ps = fc.p_actual_std[d.day], ent = fc.entropy[d.day];
  document.getElementById("daylabel").textContent = `Day ${d.day + 1} (${WD[d.weekday]}), ${state.horizon === "30min" ? "30 minutes" : "3 hours"} ahead`;
  let n = 0, hitT = 0, hitP = 0;
  actual.forEach((t, i) => { if (t < 24 && pred[i] >= 0) { n++; hitT += pred[i] === t; hitP += pers[i] === t; } });
  document.getElementById("dayacc").textContent = n ? `This day: transformer ${hitT}/${n} slots correct, persistence ${hitP}/${n}` : "No forecastable slots on this day";

  const box = document.getElementById("strips");
  const left = 110, cw = Math.max(10, Math.floor((chartWidth(box) - left - 10) / 48)), ch = 18;
  const W = left + 48 * cw + 10;
  const s = svg(box, W, 3 * (ch + 6) + 18);
  const rows = [["Actual", actual], ["Transformer", pred], ["Persistence", pers]];
  rows.forEach(([name, arr], r) => {
    const y = 4 + r * (ch + 6);
    text(s, 6, y + ch - 5, name, { class: "ink" });
    arr.forEach((t, sl) => {
      const c = facetColor(t);
      const miss = r > 0 && t >= 0 && actual[sl] < 24 && t !== actual[sl];
      const rect = el("rect", { x: left + sl * cw + 1, y, width: cw - 2, height: ch, rx: 2, fill: c || "none",
        stroke: c ? (miss ? css("--text-primary") : "none") : css("--grid"), "stroke-width": c ? (miss ? 1 : 0) : 1 }, s);
      rect.addEventListener("mousemove", (e) => showTip(e, `<b>${hhmm(sl)} ${name}</b><br>${tokName(t)}${r > 0 && t >= 0 ? `<br>actual: ${tokName(actual[sl])}${miss ? " (miss)" : ""}` : ""}`));
      rect.addEventListener("mouseleave", hideTip);
    });
  });
  for (let h = 0; h <= 24; h += 3) text(s, left + h * 2 * cw, 3 * (ch + 6) + 14, `${String(h).padStart(2, "0")}:00`, { "text-anchor": "middle" });

  lineChart(document.getElementById("pchart"), { left, cw, values: pa, band: ps, ymax: 1, label: "P(actual token)", fmtv: (v) => fmt(v, 2),
    tipf: (i) => `<b>${hhmm(i)}</b><br>P(actual) ${fmt(pa[i], 2)} &plusmn; ${fmt(ps[i], 2)}<br>actual: ${tokName(actual[i])}<br>forecast: ${tokName(pred[i])}` });
  lineChart(document.getElementById("echart"), { left, cw, values: ent, ymax: Math.log(24), label: "Predictive entropy (nats)", fmtv: (v) => fmt(v, 1),
    tipf: (i) => `<b>${hhmm(i)}</b><br>entropy ${fmt(ent[i], 2)} nats (max ${fmt(Math.log(24), 2)})` });
}

function lineChart(box, { left, cw, values, band, ymax, label, tipf, fmtv }) {
  const H = 140, top = 24, bottom = 12, ph = H - top - bottom, W = left + 48 * cw + 10;
  const s = svg(box, W, H);
  const X = (i) => left + i * cw + cw / 2, Y = (v) => top + ph * (1 - v / ymax);
  text(s, 6, 12, label, { class: "ink" });
  [0, 0.5, 1].forEach((f) => {
    el("line", { x1: left, x2: W - 10, y1: Y(f * ymax), y2: Y(f * ymax), stroke: css(f === 0 ? "--axis" : "--grid"), "stroke-width": 1 }, s);
    text(s, left - 6, Y(f * ymax) + 4, fmtv(f * ymax), { "text-anchor": "end" });
  });
  // contiguous segments (gaps where the slot was not observed)
  const segs = []; let cur = [];
  values.forEach((v, i) => { if (v === null) { if (cur.length) segs.push(cur); cur = []; } else cur.push(i); });
  if (cur.length) segs.push(cur);
  const col = css("--series-1");
  for (const seg of segs) {
    if (band) {
      const up = seg.map((i) => `${X(i)},${Y(Math.min(ymax, values[i] + (band[i] || 0)))}`);
      const dn = seg.slice().reverse().map((i) => `${X(i)},${Y(Math.max(0, values[i] - (band[i] || 0)))}`);
      el("polygon", { points: up.concat(dn).join(" "), fill: col, "fill-opacity": 0.18, stroke: "none" }, s);
    }
    if (seg.length === 1) el("circle", { cx: X(seg[0]), cy: Y(values[seg[0]]), r: 2.5, fill: col }, s);
    else el("polyline", { points: seg.map((i) => `${X(i)},${Y(values[i])}`).join(" "), fill: "none", stroke: col, "stroke-width": 2, "stroke-linejoin": "round" }, s);
  }
  const cross = el("line", { y1: top, y2: top + ph, stroke: css("--muted"), "stroke-width": 1, visibility: "hidden" }, s);
  const hit = el("rect", { x: left, y: top, width: 48 * cw, height: ph, fill: "transparent" }, s);
  hit.addEventListener("mousemove", (e) => {
    const r = s.getBoundingClientRect();
    const i = Math.max(0, Math.min(47, Math.floor((e.clientX - r.left - left) / cw)));
    cross.setAttribute("x1", X(i)); cross.setAttribute("x2", X(i)); cross.setAttribute("visibility", "visible");
    showTip(e, values[i] === null ? `<b>${hhmm(i)}</b><br>no forecast (slot not recorded)` : tipf(i));
  });
  hit.addEventListener("mouseleave", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
}

// ---------- deviation ----------
const INJ = [["weekend_swap", "weekday replaced by a weekend day", "--series-2"], ["time_shift", "routine delayed 3 h", "--series-3"], ["other_user", "day from another participant", "--seq-3"]];
function drawDeviation() {
  const { doc } = state;
  const box = document.getElementById("devchart");
  legend(document.getElementById("dev-legend"), [["real day (z-score)", css("--series-1")], ...INJ.map(([, l, c]) => [l, css(c), "dot"]), ["flag threshold z = 2", css("--critical"), "line"]]);
  const days = doc.days;
  const W = chartWidth(box), H = 220, left = 44, top = 14, bottom = 34, ph = H - top - bottom;
  const vals = days.flatMap((d) => [d.z, ...Object.values(d.injected)]).filter((v) => v !== null);
  const ymax = Math.max(4, ...vals.map((v) => Math.min(v, 30))) * 1.08, ymin = Math.min(-2.5, ...vals) * 1.08;
  const Y = (v) => top + ph * (ymax - Math.max(ymin, Math.min(ymax, v))) / (ymax - ymin);
  const bw = (W - left - 10) / days.length;
  const s = svg(box, W, H);
  const ticks = []; for (let v = Math.ceil(ymin); v <= ymax; v += Math.max(1, Math.round((ymax - ymin) / 6))) ticks.push(v);
  ticks.forEach((v) => { el("line", { x1: left, x2: W - 10, y1: Y(v), y2: Y(v), stroke: css(v === 0 ? "--axis" : "--grid") }, s); text(s, left - 6, Y(v) + 4, v, { "text-anchor": "end" }); });
  el("line", { x1: left, x2: W - 10, y1: Y(2), y2: Y(2), stroke: css("--critical"), "stroke-width": 1.5, "stroke-dasharray": "5 4" }, s);
  let flagged = 0;
  days.forEach((d, i) => {
    const cx = left + i * bw + bw / 2;
    text(s, cx, H - bottom + 14, `D${d.day + 1}`, { "text-anchor": "middle" });
    text(s, cx, H - bottom + 26, WD[d.weekday], { "text-anchor": "middle" });
    if (d.z === null) { text(s, cx, Y(0) - 4, "n/a", { "text-anchor": "middle" }); return; }
    const w = Math.min(28, bw * 0.45);
    const y0 = Y(0), y1 = Y(d.z);
    const bar = el("rect", { x: cx - w / 2, y: Math.min(y0, y1), width: w, height: Math.max(1, Math.abs(y1 - y0)), rx: 3, fill: css("--series-1") }, s);
    bar.addEventListener("mousemove", (e) => showTip(e, `<b>Day ${d.day + 1} (${WD[d.weekday]})</b><br>z = ${fmt(d.z, 2)} (profile baseline z = ${fmt(d.z_profile, 2)})<br>mean surprisal ${fmt(d.surprisal, 2)} nats over ${d.observed} slots${d.z > 2 ? '<br><span class="flag">&#9650; flagged</span>' : ""}`));
    bar.addEventListener("mouseleave", hideTip);
    if (d.z > 2) { flagged++; text(s, cx, y1 - 5, "▲ flagged", { "text-anchor": "middle", fill: css("--critical"), "font-weight": 600 }); }
    INJ.forEach(([k, label, c], j) => {
      const v = d.injected[k];
      if (v === undefined || v === null) return;
      const dot = el("circle", { cx: cx + w / 2 + 6 + j * 7, cy: Y(v), r: 4.5, fill: css(c), stroke: css("--surface-1"), "stroke-width": 2 }, s);
      dot.addEventListener("mousemove", (e) => showTip(e, `<b>Day ${d.day + 1}, injected: ${label}</b><br>z = ${fmt(v, 2)}${v > ymax ? " (clipped)" : ""}`));
      dot.addEventListener("mouseleave", hideTip);
    });
  });
  const scored = days.filter((d) => d.z !== null).length;
  document.getElementById("devsummary").innerHTML = `${scored} scorable days (at least 12 recorded slots and a previous day of history); ${flagged} real day${flagged === 1 ? "" : "s"} flagged.`;
}

// ---------- generalization ----------
function drawScatter() {
  const box = document.getElementById("scatter");
  const us = state.index.users.filter((u) => u.top1_transformer !== null && u.top1_persistence !== null);
  const W = Math.min(520, chartWidth(box, 320)), H = 350, m = { l: 44, r: 12, t: 24, b: 36 };
  const s = svg(box, W, H);
  const lo = 0, hi = 1;
  const X = (v) => m.l + (W - m.l - m.r) * (v - lo) / (hi - lo), Y = (v) => H - m.b - (H - m.t - m.b) * (v - lo) / (hi - lo);
  for (let v = 0; v <= 1.001; v += 0.2) {
    el("line", { x1: X(v), x2: X(v), y1: m.t, y2: H - m.b, stroke: css("--grid") }, s);
    el("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), stroke: css("--grid") }, s);
    text(s, X(v), H - m.b + 14, v.toFixed(1), { "text-anchor": "middle" });
    text(s, m.l - 6, Y(v) + 4, v.toFixed(1), { "text-anchor": "end" });
  }
  el("line", { x1: X(0), y1: Y(0), x2: X(1), y2: Y(1), stroke: css("--axis"), "stroke-dasharray": "4 4" }, s);
  text(s, (m.l + W - m.r) / 2, H - 4, "persistence top-1", { "text-anchor": "middle", class: "ink" });
  text(s, 4, 12, "transformer top-1", { class: "ink" });
  let above = 0;
  us.forEach((u) => {
    if (u.top1_transformer > u.top1_persistence) above++;
    const sel = u.id === state.user;
    const c = el("circle", { cx: X(u.top1_persistence), cy: Y(u.top1_transformer), r: sel ? 7 : 4.5,
      fill: sel ? css("--series-2") : css("--series-1"), "fill-opacity": sel ? 1 : 0.75, stroke: css("--surface-1"), "stroke-width": 2, style: "cursor:pointer" }, s);
    c.addEventListener("mousemove", (e) => showTip(e, `<b>${u.id}</b> (fold ${u.fold + 1})<br>transformer ${fmt(u.top1_transformer)}<br>persistence ${fmt(u.top1_persistence)}<br>time-of-day profile ${fmt(u.top1_profile)}<br>click to open`));
    c.addEventListener("mouseleave", hideTip);
    c.addEventListener("click", () => selectUser(u.id));
  });
  text(s, X(0.03), Y(0.93), `${above} of ${us.length} participants above the diagonal`, { class: "ink" });
}

const HZ = [["transformer", "--series-1"], ["persistence", "--series-2"], ["user_profile", "--series-3"]];
function drawHorizon() {
  const box = document.getElementById("horizonchart");
  const ph = state.index.results.cross_user.per_horizon_top1;
  legend(document.getElementById("hz-legend"), HZ.map(([k, c]) => [state.index.labels[k], css(c), "line"]));
  const W = Math.min(520, chartWidth(box, 320)), H = 260, m = { l: 44, r: 16, t: 10, b: 36 };
  const s = svg(box, W, H);
  const all = HZ.flatMap(([k]) => ph[k]);
  const lo = Math.floor(Math.min(...all) * 10) / 10, hi = Math.ceil(Math.max(...all) * 10) / 10;
  const X = (i) => m.l + (W - m.l - m.r) * i / 5, Y = (v) => H - m.b - (H - m.t - m.b) * (v - lo) / (hi - lo);
  for (let v = lo; v <= hi + 1e-9; v += 0.1) { el("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), stroke: css("--grid") }, s); text(s, m.l - 6, Y(v) + 4, v.toFixed(1), { "text-anchor": "end" }); }
  for (let i = 0; i < 6; i++) text(s, X(i), H - m.b + 14, `+${(i + 1) * 30}m`, { "text-anchor": "middle" });
  text(s, (m.l + W - m.r) / 2, H - 4, "forecast step", { "text-anchor": "middle", class: "ink" });
  HZ.forEach(([k, c]) => {
    el("polyline", { points: ph[k].map((v, i) => `${X(i)},${Y(v)}`).join(" "), fill: "none", stroke: css(c), "stroke-width": 2 }, s);
    ph[k].forEach((v, i) => {
      const dot = el("circle", { cx: X(i), cy: Y(v), r: 4, fill: css(c), stroke: css("--surface-1"), "stroke-width": 2 }, s);
      dot.addEventListener("mousemove", (e) => showTip(e, `<b>${state.index.labels[k]}</b><br>step +${(i + 1) * 30} min: top-1 ${fmt(v)}`));
      dot.addEventListener("mouseleave", hideTip);
    });
  });
}

const REL = [["deterministic", "Transformer (deterministic)", "--series-1"], ["mc_dropout", "Transformer + MC Dropout", "--series-2"], ["persistence", "Persistence baseline", "--series-3"]];
function drawReliability() {
  const box = document.getElementById("reliability");
  const cal = state.index.calibration;
  legend(document.getElementById("rel-legend"), REL.map(([k, l, c]) => [`${l}, ECE ${fmt(cal[k].ece)}`, css(c), "line"]));
  const W = Math.min(420, chartWidth(box, 300)), H = 330, m = { l: 44, r: 12, t: 24, b: 36 };
  const s = svg(box, W, H);
  const X = (v) => m.l + (W - m.l - m.r) * v, Y = (v) => H - m.b - (H - m.t - m.b) * v;
  for (let v = 0; v <= 1.001; v += 0.2) {
    el("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), stroke: css("--grid") }, s);
    text(s, m.l - 6, Y(v) + 4, v.toFixed(1), { "text-anchor": "end" });
    text(s, X(v), H - m.b + 14, v.toFixed(1), { "text-anchor": "middle" });
  }
  el("line", { x1: X(0), y1: Y(0), x2: X(1), y2: Y(1), stroke: css("--axis"), "stroke-dasharray": "4 4" }, s);
  text(s, (m.l + W - m.r) / 2, H - 4, "top-1 confidence", { "text-anchor": "middle", class: "ink" });
  text(s, 4, 12, "observed accuracy", { class: "ink" });
  REL.forEach(([k, l, c]) => {
    const bins = cal[k].reliability.filter((b) => b.n >= 20);
    el("polyline", { points: bins.map((b) => `${X(b.conf)},${Y(b.acc)}`).join(" "), fill: "none", stroke: css(c), "stroke-width": 2 }, s);
    bins.forEach((b) => {
      const dot = el("circle", { cx: X(b.conf), cy: Y(b.acc), r: 4, fill: css(c), stroke: css("--surface-1"), "stroke-width": 2 }, s);
      dot.addEventListener("mousemove", (e) => showTip(e, `<b>${l}</b><br>confidence ${fmt(b.conf, 2)}, accuracy ${fmt(b.acc, 2)}<br>${b.n} forecasts`));
      dot.addEventListener("mouseleave", hideTip);
    });
  });
}

function drawTables() {
  const an = state.index.anomaly;
  const sc = [["z_transformer_mc", "Transformer + MC Dropout"], ["z_transformer", "Transformer"], ["z_transformer_mc_excess", "Surprisal minus entropy"], ["z_profile", "Time-of-day profile"], ["z_hamming", "Hamming vs profile"], ["z_combined", "Transformer MC + profile"]];
  const kinds = [["weekend_swap", "Weekend swap"], ["time_shift", "3 h shift"], ["other_user", "Other participant"], ["pooled", "All pooled"]];
  let h = `<table><thead><tr><th>Scorer</th>${kinds.map(([, l]) => `<th>${l}</th>`).join("")}</tr></thead><tbody>`;
  for (const [k, l] of sc) {
    const best = kinds.map(([kk]) => Math.max(...sc.map(([s2]) => an[kk][s2] ?? 0)));
    h += `<tr><td>${l}</td>${kinds.map(([kk], j) => `<td class="${an[kk][k] === best[j] ? "best" : ""}">${fmt(an[kk][k])}</td>`).join("")}</tr>`;
  }
  document.getElementById("anomtable").innerHTML = h + "</tbody></table>";

  const res = state.index.results;
  const keys = [["top1", "Top-1", 1], ["top3", "Top-3", 1], ["macro_f1", "Macro-F1", 1], ["nll", "NLL", -1]];
  let t = "";
  for (const [tag, title] of [["cross_user", "Unseen participants (5-fold cross-user)"], ["temporal", "Per-participant temporal holdout (last 30%)"]]) {
    const tab = res[tag].table, ms = Object.keys(tab);
    const best = Object.fromEntries(keys.map(([k, , dir]) => [k, ms.reduce((a, b) => (dir * tab[b][k].mean > dir * tab[a][k].mean ? b : a))]));
    t += `<p class="note"><b>${title}</b>: ${res[tag].n_targets.toLocaleString()} target slots from ${res[tag].n_users} participants. Mean over seeds [95% participant-bootstrap CI]. Bold = best.</p>`;
    t += `<table><thead><tr><th>Method</th>${keys.map(([, l]) => `<th>${l}</th>`).join("")}</tr></thead><tbody>`;
    for (const m of ms) t += `<tr><td>${state.index.labels[m] || m}</td>${keys.map(([k]) => `<td class="${best[k] === m ? "best" : ""}">${fmt(tab[m][k].mean)} <span class="muted">[${fmt(tab[m][k].lo)}, ${fmt(tab[m][k].hi)}]</span></td>`).join("")}</tr>`;
    t += "</tbody></table>";
  }
  document.getElementById("tables").innerHTML = t;
}

// ---------- wiring ----------
async function selectUser(id) {
  state.user = id;
  document.getElementById("user").value = id;
  state.doc = await loadJSON(`data/users/${id}.json`);
  const scored = state.doc.days.filter((d) => d.z !== null);
  state.day = (scored.find((d) => d.weekday < 5) || scored[0] || state.doc.days[0]).day;
  const u = state.index.users.find((x) => x.id === id);
  document.getElementById("usermeta").textContent = `fold ${u.fold + 1} of 5 | ${u.days} days | ${u.observed_slots} recorded slots | top-1: transformer ${fmt(u.top1_transformer)}, persistence ${fmt(u.top1_persistence)}`;
  const url = new URL(location.href); url.searchParams.set("u", id); history.replaceState(null, "", url);
  drawAll();
}
function drawAll() { drawHeatmap(); drawForecast(); drawDeviation(); drawScatter(); }

async function main() {
  state.index = await loadJSON("data/index.json");
  const sel = document.getElementById("user");
  const users = state.index.users.slice().sort((a, b) => b.observed_slots - a.observed_slots);
  sel.innerHTML = users.map((u) => `<option value="${u.id}">${u.id} (${u.observed_slots} slots)</option>`).join("");
  sel.addEventListener("change", () => selectUser(sel.value));
  const step = (k) => { const i = users.findIndex((u) => u.id === state.user); selectUser(users[(i + k + users.length) % users.length].id); };
  document.getElementById("prev").onclick = () => step(-1);
  document.getElementById("next").onclick = () => step(1);
  document.getElementById("facet").onchange = (e) => { state.facet = e.target.value; drawHeatmap(); drawForecast(); };
  document.getElementById("horizon").onchange = (e) => { state.horizon = e.target.value; drawForecast(); };
  const dstep = (k) => { const ds = state.doc.days; const i = ds.findIndex((d) => d.day === state.day); state.day = ds[Math.max(0, Math.min(ds.length - 1, i + k))].day; drawHeatmap(); drawForecast(); };
  document.getElementById("dprev").onclick = () => dstep(-1);
  document.getElementById("dnext").onclick = () => dstep(1);
  drawTiles(); drawHorizon(); drawReliability(); drawTables();
  const want = new URL(location.href).searchParams.get("u");
  await selectUser(users.some((u) => u.id === want) ? want : users[0].id);
  let rt; addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(() => { drawAll(); drawHorizon(); drawReliability(); }, 150); });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { drawAll(); drawHorizon(); drawReliability(); drawTiles(); });
  document.body.dataset.ready = "1";
}
main().catch((e) => { document.getElementById("tiles").innerHTML = `<p class="flag">Failed to load data: ${e.message}</p>`; });
