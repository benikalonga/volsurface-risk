const $ = (id) => document.getElementById(id);
const num = (x, d = 2) => x.toLocaleString("en", { minimumFractionDigits: d, maximumFractionDigits: d });

async function json(url, options) {
  const res = await fetch(url, options);
  if (!res.ok) throw new Error(`Request failed with status ${res.status}`);
  return res.json();
}

function stats(el, entries) {
  el.replaceChildren(...entries.map(([k, v]) => {
    const box = document.createElement("div");
    const dt = document.createElement("dt"), dd = document.createElement("dd");
    dt.textContent = k; dd.textContent = v; box.append(dt, dd);
    return box;
  }));
}

function context(canvas) {
  const r = canvas.getBoundingClientRect(), dpr = devicePixelRatio || 1;
  canvas.width = r.width * dpr; canvas.height = r.height * dpr;
  const c = canvas.getContext("2d");
  c.scale(dpr, dpr);
  c.font = "12px system-ui";
  return [c, r.width, r.height];
}

let surface, risk, yaw = -0.65, pitch = 0.5;

function drawSurface() {
  if (!surface) return;
  const [c, w, h] = context($("surface"));
  const { k, t, vol, quotes } = surface;
  const visible = quotes.filter((q) => Math.abs(q.k) <= 0.4);
  const all = [...vol.flat(), ...visible.map((q) => q.vol)];
  const lo = Math.min(...all), hi = Math.max(...all);
  const size = Math.min(w * 0.6, h * 0.82), tMax = t.at(-1);
  // Square-root time spreads out the short end, where the smile is steepest.
  const point = (ki, ti, v) => {
    const x = ki / 0.8, y = Math.sqrt(ti / tMax) - 0.5, z = (v - lo) / (hi - lo) - 0.5;
    const a = x * Math.cos(yaw) - y * Math.sin(yaw), b = x * Math.sin(yaw) + y * Math.cos(yaw);
    return [w / 2 + a * size, h / 2 - (z * 0.62 * Math.cos(pitch) + b * Math.sin(pitch)) * size, b];
  };
  const faces = [];
  for (let i = 0; i < t.length - 1; i++) for (let j = 0; j < k.length - 1; j++) {
    const p = [point(k[j], t[i], vol[i][j]), point(k[j + 1], t[i], vol[i][j + 1]),
      point(k[j + 1], t[i + 1], vol[i + 1][j + 1]), point(k[j], t[i + 1], vol[i + 1][j])];
    faces.push({ p, depth: p.reduce((s, q) => s + q[2], 0), v: (vol[i][j] - lo) / (hi - lo) });
  }
  faces.sort((a, b) => b.depth - a.depth);
  for (const { p, v } of faces) {
    c.beginPath(); p.forEach((q, i) => (i ? c.lineTo(q[0], q[1]) : c.moveTo(q[0], q[1]))); c.closePath();
    c.fillStyle = `hsl(${165 - 145 * v} 48% ${42 + 16 * v}%)`; c.fill();
    c.strokeStyle = "rgba(255,255,255,.3)"; c.lineWidth = 0.5; c.stroke();
  }
  c.fillStyle = "#17211b";
  for (const q of visible) { const [x, y] = point(q.k, q.t, q.vol); c.beginPath(); c.arc(x, y, 2.6, 0, 7); c.fill(); }
  c.textAlign = "center"; c.fillStyle = "#5c6a61";
  for (const v of [-0.4, 0, 0.4]) { const [x, y] = point(v, t[0] * 0.2, lo); c.fillText(`k ${v}`, x, y + 16); }
  for (const v of [0.5, 1, 2]) { const [x, y] = point(0.46, v, lo); c.fillText(`${v}y`, x, y + 14); }
  c.textAlign = "left";
  c.fillText(`${num(lo * 100, 1)}% to ${num(hi * 100, 1)}% volatility`, 0, 14);
}

function drawHistogram() {
  if (!risk) return;
  const [c, w, h] = context($("hist"));
  const sorted = [...risk.pnl].sort((a, b) => a - b);
  const span = Math.max(-sorted[2], sorted.at(-3), risk.es * 1.1), bins = Array(60).fill(0);
  for (const p of sorted) bins[Math.max(0, Math.min(59, Math.floor((p / span + 1) * 30)))]++;
  const top = Math.max(...bins), bw = w / 60;
  bins.forEach((n, i) => {
    c.fillStyle = ((i + 1) / 30 - 1) * span <= -risk.var ? "#b3402a" : "#8fb3a3";
    c.fillRect(i * bw, h - 20 - (n / top) * (h - 34), bw - 1, (n / top) * (h - 34));
  });
  c.fillStyle = "#5c6a61";
  c.fillText(num(-span, 0), 0, h - 4);
  c.textAlign = "center"; c.fillText("0", w / 2, h - 4);
  c.textAlign = "right"; c.fillText(num(span, 0), w, h - 4);
}

async function loadRisk() {
  risk = await json(`/api/risk?level=${$("level").value}`);
  $("desk").textContent = `${risk.desk.client}, ${risk.desk.trader}, ${risk.desk.contact} (synthetic demo data)`;
  stats($("var"), [["Value at risk", num(risk.var)], ["Expected shortfall", num(risk.es)]]);
  stats($("greeks"), Object.entries(risk.greeks).map(([k, v]) => [k, num(v, 1)]));
  $("books").replaceChildren(...Object.entries(risk.components).map(([book, v]) => {
    const tr = document.createElement("tr");
    tr.insertCell().textContent = book; tr.insertCell().textContent = num(v);
    return tr;
  }));
  drawHistogram();
}

async function loadSurface() {
  surface = await json("/api/surface");
  const { butterfly, calendar } = surface.arbitrage, count = butterfly.length + calendar.length;
  $("arb").textContent = count ? `${butterfly.length} butterfly and ${calendar.length} calendar violations` : "No static arbitrage found";
  $("arb").classList.toggle("bad", count > 0);
  const p = surface.heston;
  stats($("heston"), [["Heston v0", num(p.v0, 4)], ["kappa", num(p.kappa, 3)], ["theta", num(p.theta, 4)],
    ["xi", num(p.xi, 3)], ["rho", num(p.rho, 3)], ["Fit RMSE", `${num(p.rmse * 1e4, 1)} bp`]]);
  drawSurface();
}

$("pricer").addEventListener("submit", async (e) => {
  e.preventDefault();
  const body = Object.fromEntries([...new FormData(e.target)].map(([k, v]) => [k, Number(v)]));
  try {
    const r = await json("/api/price", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
    stats($("priced"), [["European", num(r.european, 4)], ["American", num(r.american, 4)],
      ["Early exercise", num(r.premium, 4)], ["Delta", num(r.greeks.delta, 4)]]);
  } catch (err) { stats($("priced"), [["Could not price", err.message]]); }
});

const canvas = $("surface");
let last = null;
canvas.addEventListener("pointerdown", (e) => { last = e; canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener("pointermove", (e) => {
  if (!last) return;
  yaw += (e.clientX - last.clientX) * 0.008;
  pitch = Math.max(0.1, Math.min(1.4, pitch + (e.clientY - last.clientY) * 0.008));
  last = e; drawSurface();
});
for (const type of ["pointerup", "pointercancel"]) canvas.addEventListener(type, () => { last = null; });
$("level").addEventListener("change", loadRisk);
addEventListener("resize", () => { drawSurface(); drawHistogram(); });

Promise.all([loadSurface(), loadRisk()]).catch((err) => { $("desk").textContent = `Could not load data. ${err.message}`; });
$("pricer").requestSubmit();
