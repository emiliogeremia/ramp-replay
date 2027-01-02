import { act, api, can, h, num, put, say, table } from "../core.js";

// Click a taped spot, type where it is, and watch the error. Saving needs an admin.
export async function calibrate(main, [key]) {
  const now = await api(`/api/calibration/${key}`), head = h("div.head", h("div", h("p.small", h("a", { href: "#/settings" }, "Settings")), h("h1", "Calibration"), h("p", "Click at least five spots on flat pavement, spread over near and far and left and right. Type where each one is in metres, x to the right and y away from the camera, all from one spot you choose as 0, 0.")));
  if (!can("admin")) { put(main, head, h("div.panel", now.calibrated ? report(now) : h("p.soft", "Not calibrated."), h("p.small.faint", "Only an admin can open the picture, because it is not blurred."))); return; }
  const image = h("img", { src: `/api/calibration/${key}/still.jpg`, alt: "One picture from the camera" }), canvas = h("canvas"), list = h("div.points"), out = h("div");
  let points = (now.points || []).map((p) => ({ image: p.image, ground: [...p.ground] })), grid = now.grid || [], off = (now.points || []).map((p) => p.off);
  const size = () => [image.naturalWidth || 1920, image.naturalHeight || 1080];
  const draw = () => {
    const [w, hh] = size(), g = canvas.getContext("2d");
    canvas.width = w; canvas.height = hh;
    g.strokeStyle = "rgb(76 201 240 / .55)"; g.lineWidth = 1.5;
    for (const line of grid) { g.beginPath(); line.forEach((p, i) => (i ? g.lineTo(...p) : g.moveTo(...p))); g.stroke(); }
    points.forEach((p, i) => { const [x, y] = p.image; g.strokeStyle = "#0b0e12"; g.lineWidth = 7; cross(g, x, y); g.strokeStyle = "#e8edf2"; g.lineWidth = 3; cross(g, x, y); g.font = "600 24px Inter, sans-serif"; g.lineWidth = 6; g.strokeStyle = "#0b0e12"; g.strokeText(i + 1, x + 14, y - 12); g.fillStyle = "#e8edf2"; g.fillText(i + 1, x + 14, y - 12); });
  };
  const cross = (g, x, y) => { g.beginPath(); g.moveTo(x - 13, y); g.lineTo(x + 13, y); g.moveTo(x, y - 13); g.lineTo(x, y + 13); g.stroke(); };
  const fill = () => list.replaceChildren(points.length ? table(["Point", "x#", "y#", "Off, m#", ""], points.map((p, i) => [i + 1, ...[0, 1].map((k) => h("input", { type: "number", step: .01, value: Math.round(p.ground[k] * 1000) / 1000, "aria-label": `Point ${i + 1} ${"xy"[k]}`, onchange: (e) => { p.ground[k] = Number(e.target.value); tryIt(); } })), off[i] === undefined ? "" : `${num(off[i], 2)}`, h("button.plain", { onclick: () => { points.splice(i, 1); off = []; fill(); tryIt(); }, "aria-label": `Remove point ${i + 1}` }, "\u00d7")])) : h("p.empty", "No points yet. Click the first taped spot in the picture."));
  const tryIt = async () => {
    draw();
    if (points.length < 4) { grid = []; out.replaceChildren(h("p.soft", `${4 - points.length} more needed.`)); draw(); return; }
    try { const r = await api(`/api/calibration/${key}/try`, { method: "POST", body: { points } }); grid = r.grid; off = r.points.map((p) => p.off); out.replaceChildren(report(r)); } catch (e) { grid = []; off = []; out.replaceChildren(h("p.alert-text", e.message)); }
    draw(); fill();
  };
  canvas.addEventListener("click", (e) => { const r = canvas.getBoundingClientRect(), [w, hh] = size(); points.push({ image: [((e.clientX - r.left) / r.width) * w, ((e.clientY - r.top) / r.height) * hh], ground: [0, 0] }); off = []; fill(); draw(); list.querySelectorAll("tr:last-child input")[0]?.focus(); });
  image.addEventListener("load", draw);
  put(main, head, h("div.cols", h("div.stack", h("div.picker.shot", image, canvas), h("p.small.faint", "The blue grid is 5 m. If it does not lie flat along the painted lines, a point is wrong.")), h("div.stack", h("div.panel", h("h2", "Points"), list), h("div.panel", h("h2", "How good is it"), out, h("div.row", { style: "margin-top:14px" }, h("button.go", { onclick: act(async () => { const r = await api(`/api/calibration/${key}`, { method: "PUT", body: { points, note: "Entered on the calibration page" } }); out.replaceChildren(report(r)); say("Saved. It is used from the next recording on"); }) }, "Save"))))));
  fill();
  if (now.calibrated) out.replaceChildren(report(now)); else tryIt();
}

function report(r) {
  const q = r.quality;
  return h("div.stack", h("p", h("b", r.verdict[0].toUpperCase() + r.verdict.slice(1)), "."), h("p.small.soft", `${q.points} points. They miss by ${(q.residual_m_rms * 100).toFixed(1)} cm on average.`, q.leave_one_out_rms_m === null ? "" : ` Leaving each out in turn, the others place it within ${(q.leave_one_out_rms_m * 100).toFixed(0)} cm. That is the number to trust.`, ` The camera comes out ${r.height} m high. Check that against the real mast.`), table(["Distance", "Error bar#"], r.errors.map((e) => [`${e.range} m`, `± ${num(e.sigma, 2)} m`])));
}
