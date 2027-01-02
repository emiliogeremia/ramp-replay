// Everything drawn by hand: boxes over the picture, the ramp from above, blind spots and turnaround bars.
import { clock } from "./core.js";

export const INK = { accent: "#4cc9f0", text: "#e8edf2", soft: "#a3afbc", faint: "#56616d", line: "#262e38", alert: "#ef4444", bg: "#0b0e12", panel: "#12161c" };
const COLOUR = { aircraft: INK.accent, person: INK.text, vehicle: INK.soft, object: INK.soft };

export function fit(canvas) {
  const s = Math.min(devicePixelRatio || 1, 2), r = canvas.getBoundingClientRect(), w = Math.round(r.width * s), h = Math.round(r.height * s);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  const g = canvas.getContext("2d");
  g.setTransform(s, 0, 0, s, 0, 0);
  g.clearRect(0, 0, r.width, r.height);
  return [g, r.width, r.height];
}

// Stored points are one a second: t, x, y, sigma, heading, moving, engine, x0, y0, x1, y1, length, width.
export function at(track, t) {
  const p = track.points;
  if (!p.length || t < p[0][0] - .6 || t > p[p.length - 1][0] + .9) return null;
  let lo = 0, hi = p.length - 1;
  while (lo < hi) { const m = (lo + hi + 1) >> 1; if (p[m][0] <= t) lo = m; else hi = m - 1; }
  const a = p[lo], b = p[lo + 1];
  if (!b) return a;
  const gap = b[0] - a[0];
  if (gap > 2.6) return t - a[0] < .9 ? a : b[0] - t < .6 ? b : null;       // out of sight, so draw nothing
  const k = Math.max(0, Math.min(1, (t - a[0]) / gap)), out = a.map((v, i) => (typeof v === "number" && typeof b[i] === "number" ? v + (b[i] - v) * k : v));
  if (a[4] !== null && b[4] !== null) { const d = ((b[4] - a[4] + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI; out[4] = a[4] + d * k; }
  out[5] = a[5]; out[6] = a[6];
  return out;
}

const NAME = { aircraft: "Aircraft", person: "Person", vehicle: "Vehicle", object: "Object" };
export const nameOf = (tr) => tr.label || `${NAME[tr.cls]} ${tr.number}`;

export function drawBoxes(canvas, things, red) {
  const [g, w, h] = fit(canvas), size = w < 520 ? 10.5 : 12.5;
  g.font = `560 ${size}px Inter, sans-serif`;
  for (const o of things) {
    const hot = red.has(o.number), c = hot ? INK.alert : COLOUR[o.cls], [x0, y0, x1, y1] = [o.box[0] * w, o.box[1] * h, o.box[2] * w, o.box[3] * h];
    g.strokeStyle = c; g.lineWidth = hot ? 2.5 : 1.5; g.setLineDash(o.cls === "object" ? [5, 4] : []);
    g.strokeRect(x0, y0, x1 - x0, y1 - y0);
    g.setLineDash([]);
    if (w < 520 && o.cls !== "aircraft" && !hot) continue;
    const text = nameOf(o) + (o.engine ? " · prop live" : ""), tw = g.measureText(text).width + 10, ty = y0 > size + 10 ? y0 - size - 8 : y1 + 2;
    g.fillStyle = "rgb(11 14 18 / .82)"; g.fillRect(x0 - .5, ty, tw, size + 7);
    g.fillStyle = hot ? "#ff9b9b" : c; g.fillText(text, x0 + 4.5, ty + size + 1);
  }
}

// ---- the ramp from above, in metres
export class RampMap {
  constructor(canvas, zones, camera) { this.canvas = canvas; this.zones = zones; this.camera = camera; this.measure(); }
  measure() {
    const near = this.zones.filter((z) => z.kind !== "taxilane" && z.kind !== "road").flatMap((z) => z.polygon), all = near.length ? near : this.zones.flatMap((z) => z.polygon);
    if (!all.length) all.push([-20, 5], [20, 45]);
    const xs = all.map((p) => p[0]), ys = all.map((p) => p[1]);
    for (const z of this.zones) if (z.kind === "taxilane" || z.kind === "road") ys.push(...z.polygon.map((p) => p[1]));
    this.box = [Math.min(...xs) - 9, Math.min(...ys) - 4, Math.max(...xs) + 9, Math.max(...ys) + 3];
  }
  start(names = true) {
    const [g, w, h] = fit(this.canvas), [x0, y0, x1, y1] = this.box, k = Math.min(w / (x1 - x0), h / (y1 - y0));
    this.g = g; this.k = k; this.w = w; this.h = h;
    const ox = (w - k * (x1 - x0)) / 2, oy = (h - k * (y1 - y0)) / 2;
    this.px = (x, y) => [ox + (x - x0) * k, h - oy - (y - y0) * k];
    for (const z of this.zones) {
      this.path(z.polygon);
      g.fillStyle = z.kind === "taxilane" ? "#151c24" : z.kind === "stand" ? "#171d25" : "transparent"; g.fill();
      g.strokeStyle = INK.line; g.lineWidth = 1; g.setLineDash(z.kind === "gear" || z.kind === "road" ? [3, 4] : []); g.stroke(); g.setLineDash([]);
      if (z.kind === "gear" || (!names && z.kind === "stand")) continue;
      const cx = z.polygon.reduce((a, p) => a + p[0], 0) / z.polygon.length, top = z.kind === "stand" ? Math.max(...z.polygon.map((p) => p[1])) : z.polygon.reduce((a, p) => a + p[1], 0) / z.polygon.length, [tx, ty] = this.px(cx, top);
      g.fillStyle = INK.faint; g.font = "520 11px Inter, sans-serif"; g.textAlign = "center"; g.fillText(z.name, tx, ty - (z.kind === "stand" ? 6 : -4));
    }
    const step = 10, [bx, by] = [14, h - 14];          // scale bar
    g.strokeStyle = INK.soft; g.beginPath(); g.moveTo(bx, by - 4); g.lineTo(bx, by); g.lineTo(bx + step * k, by); g.lineTo(bx + step * k, by - 4); g.stroke();
    g.fillStyle = INK.soft; g.textAlign = "left"; g.fillText("10 m", bx + step * k + 6, by + 1);
    return g;
  }
  path(poly) { const g = this.g; g.beginPath(); poly.forEach((p, i) => (i ? g.lineTo(...this.px(...p)) : g.moveTo(...this.px(...p)))); g.closePath(); }
  draw(things, red, marks = [], trails = []) {
    const g = this.start();
    for (const t of trails) {
      g.strokeStyle = red.has(t.number) ? "rgb(239 68 68 / .55)" : "rgb(163 175 188 / .35)"; g.lineWidth = 1.5; g.beginPath();
      let pen = false;
      for (const p of t.points) { if (p[1] === null) { pen = false; continue; } const q = this.px(p[1], p[2]); if (pen && p[0] - pen < 2.6) g.lineTo(...q); else g.moveTo(...q); pen = p[0]; }
      g.stroke();
    }
    for (const m of marks) {
      const [x, y] = this.px(m.x, m.y);
      g.strokeStyle = INK.alert; g.lineWidth = 2; g.beginPath(); g.arc(x, y, 7, 0, 7); g.stroke();
      if (m.text) { g.fillStyle = "#ff9b9b"; g.font = "560 11px Inter, sans-serif"; g.textAlign = "left"; g.fillText(m.text, x + 11, y + 4); }
    }
    for (const o of things) {
      if (o.x === null || o.x === undefined) continue;
      const hot = red.has(o.number), c = hot ? INK.alert : COLOUR[o.cls], [x, y] = this.px(o.x, o.y), k = this.k;
      if (o.sigma) { g.fillStyle = hot ? "rgb(239 68 68 / .16)" : "rgb(163 175 188 / .12)"; g.beginPath(); g.arc(x, y, Math.max(o.sigma * k * 2, 5), 0, 7); g.fill(); }
      g.save(); g.translate(x, y); g.rotate(-(o.heading || 0)); g.fillStyle = c; g.strokeStyle = c;
      if (o.cls === "aircraft") {
        const l = (o.length || 8.3) * k, s = (o.width || 11) * k;
        g.lineWidth = Math.max(2, .13 * l); g.lineCap = "round"; g.beginPath(); g.moveTo(.38 * l, 0); g.lineTo(-.5 * l, 0); g.stroke();
        g.lineWidth = Math.max(2, .15 * l); g.beginPath(); g.moveTo(.1 * l, -s / 2); g.lineTo(.1 * l, s / 2); g.stroke(); g.lineWidth = Math.max(1.5, .08 * l); g.beginPath(); g.moveTo(-.47 * l, -s * .16); g.lineTo(-.47 * l, s * .16); g.stroke();
        if (o.engine) { g.lineWidth = 1.5; g.strokeStyle = hot ? INK.alert : INK.text; g.beginPath(); g.arc(.42 * l, 0, .14 * l, 0, 7); g.stroke(); }
      } else if (o.cls === "person") { g.beginPath(); g.arc(0, 0, 4, 0, 7); g.fill(); }
      else { const l = (o.length || 5.4) * k, s = (o.width || 1.9) * k; g.lineWidth = 1.5; g.strokeRect(-l / 2, -s / 2, l, s); g.globalAlpha = .35; g.fillRect(-l / 2, -s / 2, l, s); }
      g.restore();
      if (o.cls === "aircraft" || hot) { g.fillStyle = hot ? "#ff9b9b" : INK.text; g.font = "560 11px Inter, sans-serif"; g.textAlign = "left"; g.fillText(nameOf(o), x + 9, y - 9); }
    }
  }
  // Smallest grey object the camera would notice in each square of pavement.
  blind(map, look, limit) {
    const g = this.start(false), s = map.step * this.k - 1.5;
    for (const c of map.cells) {
      const [x, y] = this.px(c.x, c.y), v = c.found[look];
      g.fillStyle = c.covered ? "#1a2028" : v === undefined ? "#39424d" : v <= limit ? `rgb(76 201 240 / ${.85 - .6 * (v / Math.max(limit, .03))})` : "#39424d";
      g.fillRect(x - s / 2, y - s / 2, s, s);
      if (c.covered) { g.strokeStyle = "#39424d"; g.beginPath(); g.moveTo(x - s / 3, y + s / 3); g.lineTo(x + s / 3, y - s / 3); g.stroke(); }
      if (s > 24 && !c.covered) { g.fillStyle = v !== undefined && v <= limit && v / Math.max(limit, .03) < .6 ? "#06222c" : INK.text; g.font = "560 10px Inter, sans-serif"; g.textAlign = "center"; g.fillText(v === undefined ? "none" : Math.round(v * 100), x, y + 3.5); }
    }
  }
}

export function drawTurn(canvas, turn) {
  const [g, w, h] = fit(canvas), a = turn.began, b = Math.max(turn.until, a + 1), m = Object.fromEntries(turn.milestones.map((q) => [q.name, q.t]));
  g.font = "500 11px Inter, sans-serif"; g.textAlign = "left";
  const rows = [["Aircraft", [[a, b]], INK.accent], ["Engine or beacon", [turn.partial ? null : [a, m.engine_off ?? b], m.engine_on ? [m.engine_on, b] : null], INK.soft], ["Vehicle alongside", [m.first_vehicle ? [m.first_vehicle, m.last_vehicle_clear ?? b] : null], INK.soft], ["Nobody near", turn.idle, "#56616d"]];
  const left = w < 520 ? 0 : 128, lx = (t) => left + ((Math.max(a, Math.min(b, t)) - a) / (b - a)) * (w - left - 2);
  rows.forEach(([label, spans, c], i) => {
    const y = 4 + i * 18;
    if (left) { g.fillStyle = INK.faint; g.fillText(label, 0, y + 10); }
    g.fillStyle = "#171d25"; g.fillRect(left, y, w - left, 12);
    for (const s of spans) if (s) { g.fillStyle = c; g.beginPath(); g.roundRect(lx(s[0]), y, Math.max(2, lx(s[1]) - lx(s[0])), 12, 3); g.fill(); }
  });
  g.fillStyle = INK.faint; g.fillText(clock(a, turn.timebase), left, h - 3); g.textAlign = "right"; g.fillText(clock(b, turn.timebase), w, h - 3);
}
