import { act, api, can, clock, h, pct, provenance, put, say, span, stamp, verdictTag } from "../core.js";
import { Player } from "../player.js";
import { distanceOf } from "./queue.js";

export async function flag(main, [id]) {
  const r = await api(`/api/incidents/${id}`), i = r.incident, s = await api(`/api/sessions/${i.session}`), again = () => flag(main, [id]);
  const post = (path, body, text) => act(async () => { await api(`/api/incidents/${id}/${path}`, { method: "POST", body: typeof body === "function" ? body() : body }); say(text); await again(); });
  const reason = h("input", { placeholder: "Why, if it helps", "aria-label": "Reason", style: "width:100%", maxlength: 1000 }), who = h("input", { placeholder: "Name", "aria-label": "Assign to", value: i.assignee || "" }), note = h("input", { placeholder: "Add a note", "aria-label": "Note", style: "flex:1", maxlength: 1000 });
  const map = h("canvas.ramp-map", { role: "img", "aria-label": "The moment from above" }), from = Math.max(s.started, r.scene.start + 20), to = Math.min(s.ended, r.scene.end);
  const p = new Player(s, { range: [from, to], map: s.calibrated ? map : null, focus: i.kind === "fod" ? [] : i.tracks, marks: i.x !== null && i.kind === "fod" ? [{ x: i.x, y: i.y, text: "here" }] : [] });
  p.seek(Math.max(from, i.start - 4));
  const measure = distanceOf(i), ok = can("operator");
  put(main, 
    h("div.head", h("div", h("p.small", h("a", { href: "#/queue" }, "Queue"), ` · flag ${id}`), h("h1", i.title), h("p", [stamp(i.start, i.timebase), i.end && i.end - i.start > .5 ? `for ${span(i.end - i.start, i.timebase)}` : "", i.camera_title, i.zone].filter(Boolean).join(" · "))),
      h("div.row", provenance(i.provenance), h("span.tag" + (i.severity === "critical" ? ".red" : ""), i.severity), h("span.tag", i.status + (i.assignee ? ` to ${i.assignee}` : "")), verdictTag(i.verdict), r.next && h("a.button", { href: `#/flag/${r.next}` }, "Next open flag"))),
    h("div.cols.acts",
      h("div.stack",
        i.shot ? h("img.shot.first", { src: `/media/${i.shot}`, alt: `Picture of the moment: ${i.title}. Faces and plates are blurred.` }) : h("div.panel.first", h("p.soft", i.provenance === "simulated" ? "No picture. This flag comes from a simulated past shift that only has positions." : "No picture was kept for this flag.")),
        measure && h("div.figures", h("div", h("b", measure), h("span", i.kind === "speed" ? "fastest measured" : i.kind === "prop" ? "closest to the propeller" : "closest measured")), i.threshold && h("div", h("b", i.kind === "speed" ? `${Math.round(i.threshold * 3.6)} km/h` : `${i.threshold} m`), h("span", "limit set for this rule")), i.chance !== null && h("div", h("b", pct(i.chance)), h("span", "chance it really crossed the limit"), h("small", "from the error bar alone"))),
        !i.measured && h("div.panel", h("p.soft", "This camera is not calibrated. The flag compares sizes in the picture, so no distance is given.")),
        i.kind === "fod" && h("div.panel", h("p", i.note ? i.note[0].toUpperCase() + i.note.slice(1) + "." : ""), h("p.small.faint", { style: "margin-top:6px" }, "It was not on the pavement before, and it stayed after everyone left. The system does not know what it is. It can be a shadow, a mark or nothing.")),
        h("div", h("h2", { style: "margin-bottom:10px" }, "Play it back"), p.element),
        h("div.panel", h("h2", "What the record shows"), h("ol.lines", r.lines.map((l) => h(l.main ? "li.main" : "li", h("button.time", { onclick: () => p.seek(l.t) }, clock(l.t, i.timebase).replace(" of video", "")), h("span", l.text), h("span.small.faint", l.source)))), h("p.small.faint", { style: "margin-top:12px" }, r.limits.join(" ")))),
      h("div.stack",
        h("div.panel.second", h("h2", "Was it right?"), h("div.verdicts", [["real", "Real"], ["false", "False"], ["expected", "Expected"]].map(([v, t]) => h("button", { disabled: !ok, "aria-pressed": i.verdict === v ? "true" : "false", onclick: post("verdict", () => ({ verdict: v, reason: reason.value }), "Saved, and added to the labelled set") }, t))), h("div", { style: "margin-top:10px" }, reason), h("p.small.faint", { style: "margin-top:10px" }, ok ? "Expected means it happened and was fine, such as a marshaller in the taxilane." : "You need the operator role to judge flags.")),
        ok && h("div.panel", h("h2", "Handle it"), h("div.stack", h("div.row", i.status === "new" && h("button", { onclick: post("action", { action: "acknowledge" }, "Acknowledged") }, "Acknowledge"), i.status !== "resolved" ? h("button.go", { onclick: post("action", { action: "resolve" }, "Resolved") }, "Resolve") : h("button", { onclick: post("action", { action: "reopen" }, "Opened again") }, "Open again")),
          i.status !== "resolved" && h("div.row", who, h("button", { onclick: post("action", () => ({ action: "assign", detail: who.value }), "Assigned") }, "Assign")), h("div.row", note, h("button", { onclick: post("action", () => ({ action: "note", detail: note.value }), "Note added") }, "Add")))),
        s.calibrated && h("div.panel.flush", h("h2", "From above"), map),
        r.incident.objects.some((o) => o.cls === "aircraft") && h("div.panel", h("h2", "Aircraft"), r.incident.objects.filter((o) => o.cls === "aircraft").map((o) => h("p.small.soft", h("b", { style: "color:var(--text)" }, o.label || `Aircraft ${o.number}`), o.type ? `, ${o.type}` : "", o.label ? `. Named from ADS-B with ${pct(o.identity_confidence)} confidence. ${o.identity_note || ""}` : ". No ADS-B match."))),
        h("div.panel", h("h2", "History"), i.log.length ? h("ol.small.soft", i.log.map((l) => h("li", { style: "padding:4px 0" }, `${stamp(l.at)} · ${l.who} · ${l.action}${l.detail ? `: ${l.detail}` : ""}`))) : h("p.small.faint", "Nobody has touched this flag yet.")))));
}
