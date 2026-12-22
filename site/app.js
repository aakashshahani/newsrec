// NewsRec in the browser: the trained two-tower's user encoder and item vectors, exported by
// scripts/export_site_data.py, doing exactly what serving/service.py does, on one day's news.
import * as d3 from "https://cdn.jsdelivr.net/npm/d3@7.9.0/+esm";
import { makeModel } from "./model.js";

const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const pct = (x, digits = 1) => `${(x * 100).toFixed(digits)}%`;
const SECTION = {
  news: "News", sports: "Sports", finance: "Finance", lifestyle: "Lifestyle",
  foodanddrink: "Food & drink", travel: "Travel", health: "Health", autos: "Autos",
  weather: "Weather", entertainment: "Entertainment", music: "Music", movies: "Movies",
  tv: "TV", video: "Video", kids: "Kids", middleeast: "Middle East", northamerica: "North America",
};
const section = (c) => SECTION[c] ?? c;

const [catalog, model, results, vecBuf] = await Promise.all([
  fetch("data/catalog.json").then((r) => r.json()),
  fetch("data/model.json").then((r) => r.json()),
  fetch("data/results.json").then((r) => r.json()),
  fetch("data/vectors.bin").then((r) => r.arrayBuffer()),
]);
const D = model.dim;
const V = new Float32Array(vecBuf);               // (N, D) row-major
const N = V.length / D;
const norms = new Float32Array(N);
for (let i = 0; i < N; i++) {
  let s = 0;
  for (let k = 0; k < D; k++) s += V[i * D + k] ** 2;
  norms[i] = Math.sqrt(s);
}

// ------------------------------------------------------------------ the model
const { recommend: rank } = makeModel(model, V);

function recommend(rows, k = 10) {
  const t0 = performance.now();
  const r = rank(rows, k);
  return { ...r, ms: performance.now() - t0 };
}

// "Because you read": the read article most similar to the recommendation (cosine)
function because(i, rows) {
  let best = -1, bestSim = -Infinity;
  for (const r of rows) {
    let s = 0;
    for (let k = 0; k < D; k++) s += V[i * D + k] * V[r * D + k];
    s /= norms[i] * norms[r] + 1e-8;
    if (s > bestSim) { bestSim = s; best = r; }
  }
  return best;
}

// The page's model must match the Python scorer: check.json holds its top 10 and scores for
// a fixed history. CI runs the same comparison on many histories (tests/test_site_parity.py).
// Exposed for the screenshot script, and logged with ?check.
const check = await fetch("data/check.json").then((r) => r.json());
const indexOf = new Map(catalog.ids.map((id, i) => [id, i]));
window.newsrecCheck = () => {
  const r = recommend(check.history.map((id) => indexOf.get(id)));
  const got = r.top.map((i) => catalog.ids[i]);
  const gotScores = r.top.map((i) => r.scores[i]);
  // scores must agree at every rank; ids only where the scores aren't tied
  const ok = gotScores.every((s, j) => Math.abs(s - check.scores[j]) < 1e-4 &&
    (got[j] === check.top10[j] || Math.abs(r.scores[indexOf.get(check.top10[j])] - s) < 1e-4));
  return { ok, got, expected: check.top10 };
};
if (new URLSearchParams(location.search).has("check")) console.log("model check", window.newsrecCheck());

// ------------------------------------------------------------------ the demo
const state = { read: [], filter: "all" };
const menuEl = document.getElementById("menu");
const feedEl = document.getElementById("feed");
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const menuCats = [...new Set(catalog.menu.map((i) => catalog.categories[i]))];
document.getElementById("chips").innerHTML = ["all", ...menuCats].map((c) =>
  `<button type="button" data-cat="${esc(c)}" aria-pressed="${c === "all"}">${c === "all" ? "All" : esc(section(c))}</button>`).join("");
for (const b of document.querySelectorAll("#chips button")) {
  b.addEventListener("click", () => {
    state.filter = b.dataset.cat;
    for (const o of document.querySelectorAll("#chips button")) o.setAttribute("aria-pressed", String(o === b));
    renderMenu();
  });
}

function renderMenu() {
  const items = catalog.menu.filter((i) => state.filter === "all" || catalog.categories[i] === state.filter);
  menuEl.innerHTML = items.map((i) => {
    const on = state.read.includes(i);
    return `<li><button type="button" data-i="${i}" aria-pressed="${on}">
      <span class="title">${esc(catalog.titles[i])}</span>
      <span class="meta">${esc(section(catalog.categories[i]))}${catalog.cold[i] ? ' <span class="badge">not in training</span>' : ""}</span>
      <span class="state">${on ? "Read" : "Read it"}</span></button></li>`;
  }).join("");
}
menuEl.addEventListener("click", (e) => {
  const b = e.target.closest("button[data-i]");
  if (!b) return;
  const i = Number(b.dataset.i);
  state.read = state.read.includes(i) ? state.read.filter((x) => x !== i) : [...state.read, i];
  renderMenu();
  renderFeed();
});
document.getElementById("reset").addEventListener("click", () => {
  state.read = [];
  renderMenu();
  renderFeed();
});

let previous = new Set();
function renderFeed() {
  const rows = state.read;
  const { top: ranked, w, ms } = recommend(rows, 30);
  // MIND carries some stories under several ids; show each headline once
  const shown = new Set(rows.map((r) => catalog.titles[r].toLowerCase()));
  const top = [];
  for (const i of ranked) {
    const t = catalog.titles[i].toLowerCase();
    if (shown.has(t)) continue;
    shown.add(t);
    top.push(i);
    if (top.length === 10) break;
  }
  document.getElementById("timing").textContent = `ranked ${N.toLocaleString()} articles in ${ms.toFixed(1)} ms`;
  document.getElementById("empty").hidden = rows.length > 0;
  document.getElementById("reset").hidden = rows.length === 0;
  document.getElementById("feed-title").textContent = rows.length ? "Your front page" : "Today's front page";

  const readsEl = document.getElementById("reads");
  readsEl.hidden = rows.length < 2;
  document.getElementById("weights").innerHTML = rows
    .map((r, i) => ({ r, w: w[i] }))
    .sort((a, b) => b.w - a.w)
    .map(({ r, w: x }) => `<li><span class="t">${esc(catalog.titles[r])}</span>
      <span class="w"><span style="width:${(x * 100).toFixed(1)}%"></span></span>
      <span class="p">${Math.round(x * 100)}%</span></li>`).join("");

  feedEl.innerHTML = top.map((i) => {
    const src = rows.length ? because(i, rows) : -1;
    const why = src >= 0 ? `Because you read: ${esc(catalog.titles[src])}` : "A broad pick to start with";
    return `<li class="${previous.has(i) ? "" : "fresh"}">
      <span class="title">${esc(catalog.titles[i])}</span>
      <span class="meta">${esc(section(catalog.categories[i]))}${catalog.cold[i] ? ' <span class="badge">not in training</span>' : ""}</span>
      <span class="why">${why}</span></li>`;
  }).join("");
  previous = new Set(top);
}

renderMenu();
renderFeed();

// ------------------------------------------------------------------ the numbers
// Charts are drawn at the width they are shown at, so their text stays readable on a phone.
const widthOf = (sel, max) => Math.max(280, Math.min(max, document.querySelector(sel).parentElement.clientWidth || max));
const fresh = (sel, w, h) => { const s = d3.select(sel); s.attr("viewBox", `0 0 ${w} ${h}`).selectAll("*").remove(); return s; };
// a row's name: left of its mark, or above it where there's no room
const rowName = (s, stack, m, y, text) => s.append("text").attr("class", "name").attr("x", stack ? m.l - 8 : m.l - 12)
  .attr("y", stack ? y - 14 : y + 4).attr("text-anchor", stack ? "start" : "end").text(text);
const eda = results.eda;
const fill = (sel, text) => { for (const el of document.querySelectorAll(sel)) el.textContent = text; };
fill("[data-articles]", results.catalog.articles.toLocaleString());
fill("[data-cold]", pct(results.catalog.cold_share, 0));
fill("[data-cold-items]", pct(eda.cold_item_rate_dev));
fill("[data-cold-users]", pct(eda.cold_user_rate_dev));
fill("[data-p99]", results.latency.p99.toFixed(1));

function leaderboard() {
  const names = {
    popularity: "Popularity", svd: "SVD", als: "ALS", sasrec: "Sequential transformer",
    hybrid: "Hybrid blend", reranker: "Re-ranker (fixed)", two_tower: "Two-tower",
  };
  const rows = Object.values(results.leaderboard).filter((r) => names[r.model])
    .sort((a, b) => a.auc - b.auc);
  const w = widthOf("#leaderboard", 760), stack = w < 520, rowH = stack ? 50 : 40, m = { t: 10, r: 60, b: 30, l: stack ? 10 : 190 };
  const h = m.t + m.b + rows.length * rowH;
  const s = fresh("#leaderboard", w, h);
  const x = d3.scaleLinear([0.5, 0.67], [m.l, w - m.r]);
  const y = (i) => m.t + i * rowH + rowH / 2 + (stack ? 6 : 0);
  s.append("g").attr("class", "grid").selectAll("line").data(x.ticks(4)).join("line")
    .attr("x1", x).attr("x2", x).attr("y1", m.t).attr("y2", h - m.b);
  s.append("g").attr("class", "axis").attr("transform", `translate(0,${h - m.b})`)
    .call(d3.axisBottom(x).ticks(4).tickSize(0).tickPadding(8)).call((g) => g.select(".domain").remove());
  const tip = d3.select("#lbtip");
  const host = document.querySelector("#why .chart");
  rows.forEach((r, i) => {
    const best = r.model === "two_tower";
    const c = best ? css("--accent") : css("--bar");
    const g = s.append("g");
    rowName(g, stack, m, y(i), names[r.model]);
    g.append("line").attr("x1", x(0.5)).attr("x2", x(r.auc)).attr("y1", y(i)).attr("y2", y(i))
      .attr("stroke", c).attr("stroke-width", best ? 4 : 3).attr("stroke-linecap", "round");
    g.append("circle").attr("cx", x(r.auc)).attr("cy", y(i)).attr("r", 7).attr("fill", c)
      .attr("stroke", css("--paper")).attr("stroke-width", 2);
    g.append("text").attr("class", "val").attr("x", x(r.auc) + 13).attr("y", y(i) + 4).text(r.auc.toFixed(3));
    g.append("rect").attr("x", 0).attr("y", y(i) - rowH / 2).attr("width", w).attr("height", rowH).attr("fill", "transparent")
      .on("mousemove", (event) => {
        const [px, py] = d3.pointer(event, host);
        tip.html(`<b>${names[r.model]}</b><br>AUC ${r.auc.toFixed(4)}<br>MRR ${r.mrr.toFixed(4)}, nDCG@10 ${r["ndcg@10"].toFixed(4)}<br>catalog coverage ${pct(r.coverage)} (spread, not quality)`)
          .style("left", `${Math.min(px + 14, host.clientWidth - 240)}px`).style("top", `${py + 10}px`).style("opacity", 1);
      })
      .on("mouseleave", () => tip.style("opacity", 0));
  });
}
leaderboard();

function ablation() {
  const a = results.reranker_ablation;
  const rows = [
    ["Leaky features (original)", a.leaky],
    ["Point-in-time, nightly counts", a.frozen],
    ["Point-in-time, live counts", a.live],
    ["Retrieval score only (control)", a.score_only],
  ];
  const w = widthOf("#ablation", 760), stack = w < 520, rowH = stack ? 52 : 46, m = { t: 26, r: stack ? 70 : 90, b: 30, l: stack ? 10 : 230 };
  const h = m.t + m.b + rows.length * rowH;
  const s = fresh("#ablation", w, h);
  const x = d3.scaleLinear([-0.052, 0.006], [m.l, w - m.r]);
  const y = (i) => m.t + i * rowH + rowH / 2 + (stack ? 6 : 0);
  s.append("g").attr("class", "axis").attr("transform", `translate(0,${h - m.b})`)
    .call(d3.axisBottom(x).ticks(stack ? 3 : 5).tickFormat(d3.format("+.2f")).tickSize(0).tickPadding(8))
    .call((g) => g.select(".domain").remove());
  s.append("line").attr("x1", x(0)).attr("x2", x(0)).attr("y1", m.t - 10).attr("y2", h - m.b)
    .attr("stroke", css("--ink-3")).attr("stroke-dasharray", "3 3");
  s.append("text").attr("x", x(0)).attr("y", 12).attr("text-anchor", "middle").text("ties the two-tower");
  rows.forEach(([name, r], i) => {
    const d = r.auc_minus_two_tower;
    const leak = i === 0;
    const c = leak ? css("--new") : css("--accent");
    rowName(s, stack, m, y(i), name);
    s.append("line").attr("x1", x(d.ci95[0])).attr("x2", x(d.ci95[1])).attr("y1", y(i)).attr("y2", y(i))
      .attr("stroke", c).attr("stroke-width", 3).attr("stroke-linecap", "round");
    s.append("circle").attr("cx", x(d.mean)).attr("cy", y(i)).attr("r", 7).attr("fill", c)
      .attr("stroke", css("--paper")).attr("stroke-width", 2);
    const label = `${d.mean >= 0 ? "+" : "−"}${Math.abs(d.mean).toFixed(4)}`;
    s.append("text").attr("class", "val").attr("x", w - m.r + 14).attr("y", y(i) + 4).text(label);
  });
}
ablation();

function abChart() {
  const r = results.ab.two_tower_vs_popularity;
  fill("[data-ctr-a]", pct(r.ctr_a));
  fill("[data-ctr-b]", pct(r.ctr_b));
  const ci = r.lift_ci95_clustered ?? r.lift_ci95;
  document.querySelector("[data-ab-note]").textContent =
    `That's +${(r.abs_lift * 100).toFixed(1)} points (95% interval +${(ci[0] * 100).toFixed(1)} to +${(ci[1] * 100).toFixed(1)}, ` +
    `${r.lift_ci95_clustered ? "resampling readers, since one reader's sessions aren't independent" : "treating impressions as independent"}). ` +
    "Popularity here uses stale training-week counts and is close to random, and these are the same logged clicks the table above uses, so this is not independent evidence. " +
    "It's a replay of logged slates, not a live test, so it can't capture how a new feed would change what people see.";
  const se = (p, n) => Math.sqrt(p * (1 - p) / n);
  const bars = [["Popularity", r.ctr_a, r.n_a, css("--bar")], ["Two-tower", r.ctr_b, r.n_b, css("--accent")]];
  const w = widthOf("#abchart", 520), h = 260, m = { t: 20, r: 20, b: 34, l: 46 };
  const s = fresh("#abchart", w, h);
  const x = d3.scaleBand(bars.map((b) => b[0]), [m.l, w - m.r]).padding(0.45);
  const y = d3.scaleLinear([0, 0.22], [h - m.b, m.t]);
  s.append("g").attr("class", "grid").selectAll("line").data(y.ticks(4)).join("line")
    .attr("x1", m.l).attr("x2", w - m.r).attr("y1", y).attr("y2", y);
  s.append("g").attr("class", "axis").attr("transform", `translate(${m.l},0)`)
    .call(d3.axisLeft(y).ticks(4).tickFormat(d3.format(".0%")).tickSize(0).tickPadding(8)).call((g) => g.select(".domain").remove());
  s.append("g").attr("class", "axis").attr("transform", `translate(0,${h - m.b})`)
    .call(d3.axisBottom(x).tickSize(0).tickPadding(10)).call((g) => g.select(".domain").remove());
  for (const [name, p, n, c] of bars) {
    const bx = x(name), bw = x.bandwidth();
    s.append("path").attr("fill", c)
      .attr("d", `M${bx},${y(0)}V${y(p) + 4}q0,-4 4,-4h${bw - 8}q4,0 4,4V${y(0)}Z`);
    const e = 1.96 * se(p, n);
    s.append("line").attr("x1", bx + bw / 2).attr("x2", bx + bw / 2).attr("y1", y(p - e)).attr("y2", y(p + e))
      .attr("stroke", css("--ink")).attr("stroke-width", 1.5);
    s.append("text").attr("class", "val").attr("x", bx + bw / 2).attr("y", y(p + e) - 8).attr("text-anchor", "middle").text(pct(p));
  }
}
abChart();

let lastWidth = window.innerWidth, resizeTimer;
const redraw = () => { leaderboard(); ablation(); abChart(); };
window.addEventListener("resize", () => {
  if (window.innerWidth === lastWidth) return;      // phones fire this when the address bar hides
  lastWidth = window.innerWidth;
  clearTimeout(resizeTimer); resizeTimer = setTimeout(redraw, 150);
});
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redraw);
