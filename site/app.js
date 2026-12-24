"use strict";
// CPCB's six bands: upper limit, name, colour, plain-language effect.
const BANDS = [
  [50, "Good", "#3a9d4a", "Little or no effect on health."],
  [100, "Satisfactory", "#97c93d", "Sensitive people may notice minor breathing discomfort."],
  [200, "Moderate", "#f0cf3a", "Uncomfortable for people with asthma, lung or heart disease."],
  [300, "Poor", "#ee8c2b", "Breathing discomfort for most people after long exposure."],
  [400, "Very poor", "#d3382c", "Respiratory illness likely after long exposure."],
  [Infinity, "Severe", "#8c1a2b", "Affects healthy people, and seriously affects those already ill."]];
// City centres. The PM2.5 grid is about 45 km wide, so finer points add nothing.
const CITY = {Delhi: [28.65, 77.23], Ghaziabad: [28.67, 77.45], Noida: [28.57, 77.33],
  "Greater Noida": [28.47, 77.50], Gurugram: [28.46, 77.03], Faridabad: [28.41, 77.31]};
const HOUR = 36e5, $ = id => document.getElementById(id);
const band = v => BANDS.find(b => v <= b[0]);
const fmt = (t, o) => new Intl.DateTimeFormat("en-IN", {timeZone: "Asia/Kolkata", ...o}).format(t);
const clock = t => fmt(t, {hour: "numeric", hour12: true});
const dayClock = t => `${fmt(t, {weekday: "short"})} ${clock(t)}`;
const short = n => n.replace(/\s*-\s*[A-Z]+$/, "").replace(/,\s*(Delhi|Ghaziabad|Greater Noida|Noida|Gurugram|Faridabad)$/, "");
function el(tag, props = {}, ...kids) { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; }
function swatch(v) { const d = el("span", {className: "dot"}); d.style.setProperty("--c", band(v)[2]); return d; }
function remember(k, v) { try { if (v === undefined) return localStorage.getItem(k); localStorage.setItem(k, v); } catch { return null; } }

let data, observed, city = "All", current, outlook = {};

/* One chart for both plots. past/future: [time, value, lo?, hi?] */
function plot(box, past, future, unit) {
  const W = Math.max(300, box.clientWidth), H = 210, L = 34, R = 8, T = 26, B = 24;
  const all = [...past, ...future], ok = all.filter(p => p[1] != null);
  box.replaceChildren();
  if (ok.length < 2) { box.append(el("p", {textContent: "Not enough readings yet to draw a trend."})); return; }
  const t0 = all[0][0], t1 = all.at(-1)[0], top = Math.max(...ok.map(p => p[3] ?? p[1]));
  const step = [10, 20, 25, 50, 100, 200].find(s => top / s <= 5) || 200, max = Math.ceil(top / step) * step;
  const x = t => L + (t - t0) / (t1 - t0) * (W - L - R), y = v => T + (1 - v / max) * (H - T - B);
  const path = pts => { let d = "", pen = false; for (const p of pts) { if (p[1] == null) { pen = false; continue; } d += `${pen ? "L" : "M"}${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`; pen = true; } return d; };
  let s = "";
  for (let v = 0; v <= max; v += step) s += `<line class="grid" x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/><text x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${v}</text>`;
  const IST = 5.5 * HOUR, day = 24 * HOUR;
  for (let t = Math.ceil((t0 + IST) / day) * day - IST; t <= t1; t += day) if (x(t) < W - 30) s += `<line class="grid" x1="${x(t)}" x2="${x(t)}" y1="${T}" y2="${H - B}"/><text x="${x(t) + 4}" y="${H - 6}">${fmt(t, {weekday: "short"})}</text>`;
  const b = future.filter(p => p[2] != null);
  if (b.length) s += `<path class="bd" d="M${b.map(p => `${x(p[0])},${y(p[3])}`).join("L")}L${b.slice().reverse().map(p => `${x(p[0])},${y(p[2])}`).join("L")}Z"/>`;
  s += `<path class="ln" d="${path(past)}"/><path class="ln fc" d="${path(future)}"/><line class="cross" y1="${T}" y2="${H - B}" visibility="hidden"/>`;
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${unit} from ${dayClock(t0)} to ${dayClock(t1)}, peaking at ${Math.round(Math.max(...ok.map(p => p[1])))}">${s}</svg>`;
  const tip = el("div", {className: "tip", hidden: true}), cross = box.querySelector(".cross"); box.append(tip);
  box.onpointermove = box.onpointerdown = e => {
    const r = box.getBoundingClientRect(), t = t0 + ((e.clientX - r.left) / r.width * W - L) / (W - L - R) * (t1 - t0);
    const p = ok.reduce((a, c) => Math.abs(c[0] - t) < Math.abs(a[0] - t) ? c : a);
    tip.hidden = false; tip.textContent = `${dayClock(p[0])}: ${Math.round(p[1])}${p[2] != null && p[2] !== p[3] ? ` (${p[2]} to ${p[3]})` : ""}`;
    const half = tip.offsetWidth / 2; tip.style.left = Math.min(r.width - half, Math.max(half, x(p[0]) / W * r.width)) + "px";
    cross.setAttribute("x1", x(p[0])); cross.setAttribute("x2", x(p[0])); cross.setAttribute("visibility", "visible");
  };
  box.onpointerleave = () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); };
}

function showStation() {
  const s = data.stations.find(r => r.id === current), b = band(s.aqi);
  $("station").value = s.id; $("place").textContent = `${short(s.name)}, ${s.city}`;
  $("aqi").textContent = s.aqi; $("cat").replaceChildren(swatch(s.aqi), b[1]); $("advice").textContent = b[3];
  $("ahead").replaceChildren(...Object.entries(s.forecast).map(([h, [lo, mid, hi]]) =>
    el("li", {}, el("span", {textContent: dayClock(observed + h * HOUR)}), el("b", {}, swatch(mid), String(mid)), el("span", {textContent: `${lo} to ${hi}`}))));
  const past = s.history.map((v, i) => [observed - (s.history.length - 1 - i) * HOUR, v]);
  while (past.length > 2 && past[0][1] == null) past.shift();
  plot($("trend"), past, [[observed, s.aqi, s.aqi, s.aqi], ...Object.entries(s.forecast).map(([h, [lo, mid, hi]]) => [observed + h * HOUR, mid, lo, hi])], "Air quality index");
  showOutlook(s.city);
}

async function showOutlook(c) {
  const [lat, lon] = CITY[c];
  try {
    outlook[c] ??= fetch(`https://air-quality-api.open-meteo.com/v1/air-quality?latitude=${lat}&longitude=${lon}&hourly=pm2_5&past_days=1&forecast_days=3&timeformat=unixtime`)
      .then(r => { if (!r.ok) throw new Error(r.status); return r.json(); });
    const j = await outlook[c];
    if (data.stations.find(r => r.id === current).city !== c) return;
    const now = Date.now(), pts = j.hourly.time.map((t, i) => [t * 1000, j.hourly.pm2_5[i]]).filter(p => p[1] != null && p[0] > now - 24 * HOUR && p[0] < now + 48 * HOUR);
    const next = pts.filter(p => p[0] >= now);
    if (!next.length) throw new Error("empty");
    const best = next.reduce((a, p) => p[1] < a[1] ? p : a), worst = next.reduce((a, p) => p[1] > a[1] ? p : a);
    $("pm-sub").textContent = `${c}, in µg/m³. Cleanest around ${dayClock(best[0])} (${Math.round(best[1])}), worst around ${dayClock(worst[0])} (${Math.round(worst[1])}).`;
    const i = pts.indexOf(next[0]); plot($("pm"), pts.slice(0, i + 1), pts.slice(i), "PM2.5 in micrograms per cubic metre");
  } catch {
    delete outlook[c]; $("pm").replaceChildren();
    $("pm-sub").textContent = "The regional outlook did not load. Check your connection and reload the page.";
  }
}

function showList() {
  for (const b of $("cities").children) b.setAttribute("aria-pressed", b.textContent === city);
  $("rows").replaceChildren(...data.stations.filter(s => city === "All" || s.city === city).map(s => {
    const btn = el("button", {type: "button"}, short(s.name), el("small", {textContent: s.city}));
    btn.onclick = () => { choose(s.id); scrollTo({top: 0, behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth"}); };
    const cell = v => el("td", {className: "n", title: band(v)[1]}, swatch(v), String(v), el("small", {textContent: band(v)[1]}));
    return el("tr", {}, el("td", {}, btn), cell(s.aqi), cell(s.forecast[24][1]));
  }));
}
function choose(id) { current = id; remember("station", id); showStation(); }

async function start() {
  const get = async f => { const r = await fetch(`data/${f}.json`, {cache: "no-cache"}); if (!r.ok) throw new Error(f); return r.json(); };
  try { data = await get("latest"); } catch { $("stamp").textContent = "Station readings did not load. Reload to try again."; return; }
  observed = Date.parse(data.observed);
  const when = fmt(observed, {day: "numeric", month: "short", hour: "numeric", minute: "2-digit", hour12: true});
  $("stamp").textContent = `Readings from ${when}`;
  if (Date.now() - observed > data.fresh_hours * HOUR) {
    $("stale").hidden = false;
    $("stale").textContent = `Not live: the newest station data here is from ${when}. The forecasts below start from that time. The PM2.5 outlook further down loads separately and is current.`;
  }
  const names = Object.keys(CITY).filter(c => data.stations.some(s => s.city === c));
  $("station").replaceChildren(...names.map(c => { const g = el("optgroup", {label: c}); g.append(...data.stations.filter(s => s.city === c).sort((a, b) => a.name.localeCompare(b.name)).map(s => el("option", {value: s.id, textContent: short(s.name)}))); return g; }));
  $("station").onchange = e => choose(e.target.value);
  $("cities").replaceChildren(...["All", ...names].map(c => { const b = el("button", {type: "button", textContent: c}); b.onclick = () => { city = c; showList(); }; return b; }));
  const saved = remember("station");
  current = (data.stations.find(s => s.id === saved) || data.stations.find(s => s.city === "Ghaziabad") || data.stations[0]).id;
  showStation(); showList();
  let w = innerWidth; addEventListener("resize", () => { if (innerWidth !== w) { w = innerWidth; showStation(); } });
  try {
    const m = await get("metrics");
    $("scores").replaceChildren(...m.results.map(r => el("tr", {}, el("td", {textContent: r.horizon === 1 ? "1 hour" : `${r.horizon} hours`}),
      ...[r.mae.toFixed(1), r.mae_persistence.toFixed(1), `${Math.round(r.gain_pct)}%`].map(t => el("td", {className: "n", textContent: t})))));
  } catch { $("scores").replaceChildren(el("tr", {}, el("td", {textContent: "Scores did not load.", colSpan: 4}))); }
}
start();
