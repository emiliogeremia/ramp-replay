import { act, api, can, clock, figure, h, pct, put, say, stamp, state, table, worst } from "../core.js";
import { RampMap } from "../draw.js";
import { Player } from "../player.js";

export async function accuracy(main) {
  const a = await api("/api/accuracy"), o = await api("/api/overview"), f = a.false_alarms, all = f.kinds.all, m = a.missed, sim = a.scorecards.simulated, real = a.scorecards.real;
  const session = o.cameras.map((c) => c.last).find((s) => s?.calibrated), holder = h("div");
  put(main, 
    h("div.head", h("div", h("h1", "How good is it?"), h("p", "False alarms come from your verdicts. Misses come from people watching random minutes in which nothing was flagged. Both carry the range they could really be in."))),
    h("div.figures",
      figure(f.false_per_hour.rate === null ? "not known" : f.false_per_hour.rate.toFixed(2), "false alarms an hour", f.false_per_hour.rate === null ? "" : `likely ${f.false_per_hour.low.toFixed(2)} to ${f.false_per_hour.high.toFixed(2)} over ${f.hours} h, ${worst(f.false_per_hour, all.unreviewed)}`),
      figure(pct(all.precision), "of judged flags were right", all.precision === null ? "" : `likely ${Math.round(all.low * 100)} to ${Math.round(all.high * 100)}%`),
      figure(m.checked ? m.missed_per_hour : "not known", "missed events an hour", m.checked ? `could be up to ${m.missed_per_hour_high}` : "watch some quiet minutes to find out"),
      figure(m.recall ? pct(m.recall) : "not known", "of real events were flagged", m.recall ? `likely ${Math.round(m.recall_low * 100)} to ${Math.round(m.recall_high * 100)}%` : "")),
    o.simulated && h("p.small.faint", { style: "margin-top:10px" }, "The records behind these four numbers include simulated shifts with a simulated reviewer. They show that the counting works, not how good the system is on a real ramp."),
    h("div.half", { style: "margin-top:24px" },
      h("div.panel", h("h2", "By kind of flag"), table(["Kind", "Flags#", "Right#", "False#", "Not judged#"], Object.entries(f.kinds).filter(([k]) => k !== "all").map(([k, v]) => [cap(state.names[k] || k), v.flags, v.real + v.expected, v.false, v.unreviewed]))),
      h("div.panel", h("h2", "What did it miss?"), h("p.soft", m.text), h("div.row", { style: "margin-top:14px" }, h("a.button", { href: "#/check" }, "Watch quiet minutes")), h("h2", { style: "margin:24px 0 8px" }, "Learning from verdicts"), h("p.soft.small", a.priority?.used ? `The queue can be put in order of what is likely real. Right order ${pct(a.priority.auc)} of the time on shifts it had not seen, from ${a.priority.verdicts} verdicts. It never hides a flag.` : `Off. ${cap(a.priority?.why || "it needs at least 40 verdicts")}.`), h("div.row", { style: "margin-top:10px" }, can("operator") && h("button", { onclick: act(async () => { const r = await api("/api/labels.zip", { method: "POST" }), url = URL.createObjectURL(await r.blob()), l = h("a", { href: url, download: "ramp-replay-labels.zip" }); l.click(); setTimeout(() => URL.revokeObjectURL(url), 5000); }) }, `Download ${a.labelled} labelled example${a.labelled === 1 ? "" : "s"}`)))),
    holder, real && realCard(real), sim && simCard(sim));
  if (session) blindSpots(holder, session, sim?.targets?.map_check);
}

const cap = (t) => t[0].toUpperCase() + t.slice(1);
const cell = (s) => (s && s.n ? h("span", `${Math.round(s.share * 100)}%`, h("span.faint.small", ` of ${s.n}`)) : h("span.faint", "none"));

async function blindSpots(holder, s, mark) {
  const wrong = mark && mark.said_yes_missed / Math.max(mark.said_yes_missed + mark.said_yes_found, 1);
  const maps = await api(`/api/sessions/${s.id}/blind-map`);
  if (!maps.length) return;
  const full = await api(`/api/sessions/${s.id}`), canvas = h("canvas.ramp-map", { role: "img", "aria-label": "Smallest object that would be noticed in each part of the pavement" }), map = new RampMap(canvas, full.config.zones), read = h("p.soft");
  let look = maps[0].looks[0], limit = .1, which = maps.length - 1;
  const draw = () => {
    const m = maps[which], open = m.cells.filter((c) => !c.covered), ok = open.filter((c) => c.found[look] !== undefined && c.found[look] <= limit);
    map.blind(m, look, limit);
    read.textContent = `At ${clock(m.t, s.timebase)}, a ${look} object ${Math.round(limit * 100)} cm wide would be noticed on ${Math.round((ok.length / Math.max(open.length, 1)) * 100)}% of the watched pavement in plain view. ${m.cells.length - open.length} of ${m.cells.length} squares were covered by something.`;
  };
  const pick = (label, options, on) => h("label", label, h("select", { onchange: (e) => { on(e.target.value); draw(); } }, options));
  holder.append(h("div.panel", { style: "margin-top:24px" }, h("div.row.spread", h("h2", "Where is it blind?"), h("div.row", pick("Object", maps[0].looks.map((l) => h("option", { value: l }, l)), (v) => (look = v)), pick("Width", maps[0].sizes.map((v) => h("option", { value: v, selected: v === limit }, `${Math.round(v * 100)} cm`)), (v) => (limit = Number(v))), maps.length > 1 && pick("Time", maps.map((m, i) => h("option", { value: i, selected: i === which }, clock(m.t, s.timebase))), (v) => (which = Number(v))))),
    h("p.small.faint", { style: "margin:6px 0 12px;max-width:80ch" }, "The system paints test objects into its own picture, in memory only, and asks the possible-FOD check whether it would notice. Numbers are the smallest width found, in centimetres. Grey squares are blind at this size."), h("div.half", canvas, h("div.stack", read, mark && h("p.soft", `How far to trust it: in the simulated test it said yes for ${mark.said_yes_missed + mark.said_yes_found} objects, and ${mark.said_yes_missed} of them (${Math.round(wrong * 100)}%) were missed. It said no for ${mark.said_no_missed + mark.said_no_found}, and ${mark.said_no_found === 0 ? "none of those was" : `${mark.said_no_found} of those were`} found. Believe the blind squares, and doubt the rest.`), h("p.small.faint", "This tests noticing a change on clean pavement in this light. Rain, glare and night can only make it worse. It is not a FOD detection system and does not meet FAA AC 150/5220-24.")))));
  draw();
}

function simCard(c) {
  const t = c.targets, d = c.distance;
  return h("div.panel", { style: "margin-top:24px" }, h("h2", "Scorecard on simulated video"), h("p.small.faint", { style: "max-width:80ch;margin-bottom:14px" }, `${(c.hours * 60).toFixed(0)} minutes of rendered video with exact truth, from camera positions the rules were never tuned on. It shows whether the measuring and the logic work. It says nothing about accuracy on a real ramp.`),
    h("div.half", h("div", h("h3", "Events"), table(["Kind", "Happened#", "Found", "Flags that were right", "False#"], Object.entries(c.events).map(([k, v]) => [cap(k === "all" ? "all" : state.names[k] || k), v.true, cell(v.recall), cell(v.precision), v.false]))),
      h("div", h("h3", "Distance error, metres"), table(["From the camera", "Taped point#", "Tracked object#", "Clearance#", "Inside two error bars"], Object.entries({ near: "under 25 m", mid: "25 to 40 m", far: "over 40 m" }).map(([k, v]) => [v, d[k].point.median ?? "", d[k].object.median ?? "", d[k].clearance.median ?? "", cell(d[k].within_two_sigma)])))),
    t && h("div", { style: "margin-top:20px" }, h("h3", `Test objects from FAA AC 150/5220-24: ${Math.round(t.faa_share.share * 100)}% found. The advisory circular asks for 90%.`), table(["Object", "Width#", "Found", "Found within 30 m"], Object.entries(t.items).map(([k, v]) => [cap(k), `${v.size_cm} cm`, cell(v.all), cell(v.within_30m)]))));
}

function realCard(c) {
  return h("div.panel", { style: "margin-top:24px" }, h("h2", "On real video"), h("p.small.faint", { style: "max-width:80ch;margin-bottom:14px" }, c.note), h("div.half",
    h("div", h("h3", "Detector on real pictures"), table(["Class", "Found", "Boxes that were right"], Object.entries(c.detector || {}).map(([k, v]) => [cap(k), cell(v.recall), cell(v.precision)]))),
    h("div", h("h3", "Flags"), table(["Clip", "Flags#", "Right#", "False#"], (c.clips || []).map((q) => [q.name, q.flags, q.real, q.false])))));
}

// ---- watching quiet minutes
export async function check(main) {
  const c = await api("/api/checks"), todo = c.rows.filter((r) => !r.result), sessions = (await api("/api/sessions")).filter((s) => s.timebase === "clock"), again = () => check(main);
  const pick = h("select", { "aria-label": "Recording" }, sessions.map((s) => h("option", { value: s.id }, `${stamp(s.started)}, ${s.title}${s.video ? "" : " (positions only)"}`))), n = h("input", { type: "number", min: 1, max: 200, value: 10, "aria-label": "How many" });
  put(main, h("div.head", h("div", h("p.small", h("a", { href: "#/accuracy" }, "Accuracy")), h("h1", "Watch quiet minutes"), h("p", "Each window is 30 seconds in which the system flagged nothing, picked at random. Watch it and say whether something should have been flagged. That is the only honest way to count misses."))));
  if (!todo.length) { main.append(h("div.panel", h("h2", c.rows.length ? "All drawn windows are done" : "Draw some windows"), h("p.soft", c.estimate.text), h("div.row", { style: "margin-top:14px" }, pick, n, h("button.go", { disabled: !can("operator") || !sessions.length, onclick: act(async () => { const r = await api("/api/checks/draw", { method: "POST", body: { session: Number(pick.value), n: Number(n.value) } }); if (!r.made.length) say("That recording has no unflagged windows left", true); await again(); }) }, "Draw windows")))); return; }
  const w = todo[0], s = await api(`/api/sessions/${w.session}`), map = h("canvas.ramp-map"), p = new Player(s, { range: [w.start, w.end], map: s.calibrated ? map : null }), kind = h("select", { "aria-label": "What was missed" }, Object.entries(state.names).filter(([k]) => k !== "camera").map(([k, v]) => h("option", { value: k }, cap(v))));
  const send = (body, text) => act(async () => { await api(`/api/checks/${w.id}`, { method: "POST", body }); say(text); await again(); });
  main.append(h("div.cols", h("div.stack", p.element, !s.video && h("p.small.faint", "This recording has positions only, so judge from the map.")), h("div.stack", h("div.panel", h("h2", `${todo.length} to go`), h("p.soft.small", `${stamp(w.start, w.timebase)}, ${s.title}`), h("div.stack", { style: "margin-top:14px" }, h("button.go", { onclick: send({ result: "clear" }, "Nothing missed") }, "Nothing missed"), h("div.row", kind, h("button", { onclick: () => send({ result: "missed", kind: kind.value }, "Recorded as a miss")() }, "This was missed")), h("button.plain", { onclick: send({ result: "unsure" }, "Skipped") }, "Cannot tell"))), s.calibrated && h("div.panel.flush", h("h2", "From above"), map))));
}
