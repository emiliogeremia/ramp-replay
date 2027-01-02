import { act, api, can, clock, figure, h, provenance, put, say, span, state, table, worst } from "../core.js";
import { drawTurn } from "../draw.js";

const STATE = { met: ["span.tag", "met"], late: ["span.tag.red", "late"], at_risk: ["span.tag.acc", "close"], running: ["span.tag.line", "running"], unknown: ["span.tag.line", "not judged"] };

export async function shifts(main, [day]) {
  const days = await api("/api/days");
  if (!days.length) { put(main, h("div.head", h("div", h("h1", "Shifts"), h("p", "No finished recording with real clock time yet. Video with an unknown speed never counts here.")))); return; }
  day = days.some((d) => d.day === day) ? day : days[0].day;
  const s = await api(`/api/shift/${day}`), f = s.false_alarms, all = f.kinds.all, title = new Intl.DateTimeFormat("en-GB", { weekday: "long", day: "numeric", month: "long", timeZone: "UTC" }).format(new Date(`${day}T12:00:00Z`));
  put(main, 
    h("div.head", h("div", h("h1", title), h("p", `${span(s.hours * 3600)} recorded in ${s.sessions.length === 1 ? "one session" : `${s.sessions.length} sessions`}. `, s.provenance.map(provenance))), h("div.row", h("select", { "aria-label": "Day", onchange: (e) => (location.hash = `#/shifts/${e.target.value}`) }, days.map((d) => h("option", { value: d.day, selected: d.day === day }, `${d.day}, ${span(d.hours * 3600)}`))), h("a.button", { href: `/api/shift/${day}/report.html`, target: "_blank", rel: "noopener" }, "Printable report"))),
    h("div.figures", figure(s.turns.length, "aircraft on stands", `${s.aircraft.named} of ${s.aircraft.seen} aircraft tracks named from ADS-B`), figure(s.breaches.length, "missed targets"), figure(s.flags, "flags", `${all.real} real, ${all.false} false, ${all.unreviewed} not judged`), figure(f.false_per_hour.rate === null ? "not known" : f.false_per_hour.rate.toFixed(1), "false alarms an hour", `${f.false_per_hour.rate === null ? "" : worst(f.false_per_hour, all.unreviewed) + ". "}${s.camera_down_s ? `Camera not trusted for ${span(s.camera_down_s)}` : "Camera trusted all shift"}`)),
    h("div.half", { style: "margin-top:24px" },
      h("div.panel", h("h2", "How long things took"), table(["Step", "Seen#", "Median#", "9 in 10 under#"], s.steps.map((x) => [x.name, x.n, x.n ? span(x.median) : "", x.n ? span(x.p90) : ""]))),
      h("div.panel", h("h2", "Missed targets"), table(["Aircraft", "Target", "Over by#", "Record shows"], s.breaches.map((b) => [`${b.aircraft}, ${b.stand}`, b.target, span(b.over), b.cause]), "No target was missed in what was seen."))),
    h("div.panel.flush", { style: "margin-top:24px" }, h("h2", "Each turnaround"), s.turns.length ? s.turns.map((u) => turn(u, () => shifts(main, [day]))) : h("p.empty", { style: "padding:18px" }, "No aircraft stopped on a stand.")),
    h("div.panel", { style: "margin-top:24px" }, h("h2", "What this page may be missing"), h("ul.small.soft", s.gaps.map((g) => h("li", { style: "padding:3px 0" }, g)))));
  for (const c of main.querySelectorAll("canvas.gantt")) drawTurn(c, s.turns.find((u) => String(u.id) === c.dataset.turn));
}

function turn(u, again) {
  const form = h("div"), missing = Object.entries(state.milestones).filter(([k]) => !u.milestones.some((m) => m.name === k && m.source === "manual"));
  const open = () => {
    const name = h("select", { "aria-label": "Milestone" }, missing.map(([k, v]) => h("option", { value: k }, v))), time = h("input", { type: "time", step: 1, "aria-label": "Time", value: clock(u.began) });
    form.replaceChildren(h("div.row", { style: "margin-top:12px" }, name, time, h("button.go", { onclick: act(async () => {
      const [a, b, c = 0] = time.value.split(":").map(Number), [p, q, r] = clock(u.began).split(":").map(Number);
      let shiftBy = a * 3600 + b * 60 + c - (p * 3600 + q * 60 + r);
      if (shiftBy < -43200) shiftBy += 86400;
      await api(`/api/turns/${u.id}/milestones`, { method: "POST", body: { name: name.value, at: Math.floor(u.began) + shiftBy } });
      say("Saved as a manual entry"); again();
    }) }, "Save"), h("button.plain", { onclick: () => form.replaceChildren() }, "Cancel")));
  };
  const c = h("canvas.gantt", { role: "img", "aria-label": `Bars for ${u.label || "aircraft"} on ${u.stand}` });
  c.dataset.turn = u.id;
  return h("section.turn", h("div.row.spread", h("h3", u.label || "No ADS-B match", h("span.soft", { style: "font-weight:400" }, ` on ${u.stand}${u.type ? `, ${u.type}` : ""}`), u.partial ? h("span.tag.line", { style: "margin-left:8px" }, "already parked at the start") : ""), can("operator") && h("button.plain", { onclick: open }, "Correct a time")), c,
    h("div.marks", u.milestones.map((m) => h("span", `${m.label} `, h("b", clock(m.t, u.timebase)), " ", h("span.faint", `${m.source === "manual" ? `entered by ${m.who}` : m.source}, ${Math.round(m.confidence * 100)}%`)))), !u.milestones.length && h("p.small.faint", "No milestones, because the aircraft was there before the recording and has not left."),
    !u.partial && h("div.targets", u.targets.map((g) => h("div", h("div", h(...STATE[g.state])), h("span", g.name, h("span.faint", ` ${span(g.target)}`)), h("span.soft", g.reason, g.cause ? `. ${g.cause}.` : "")))), form);
}
