import { act, api, h, provenance, put, span, stamp, verdictTag } from "../core.js";

export async function ask(main, _, query) {
  const examples = await api("/api/ask/examples"), box = h("input", { type: "search", placeholder: "How many people were in the taxilane last week?", "aria-label": "Question", value: query.get("q") || "", maxlength: 300 }), out = h("div.stack", { style: "margin-top:24px", "aria-live": "polite" });
  const go = (q) => { location.hash = `#/ask?q=${encodeURIComponent(q)}`; };
  put(main, h("div.head", h("div", h("h1", "Ask the record"), h("p", "Questions are answered by counting what was stored, never by guessing. If the record cannot answer, it says so. Nothing leaves this computer."))),
    h("form.ask", { onsubmit: (e) => { e.preventDefault(); if (box.value.trim().length > 1) go(box.value.trim()); } }, box, h("button.go", "Ask")), h("div.chips", { style: "margin-top:14px" }, examples.map((q) => h("button", { type: "button", onclick: () => go(q) }, q))), out);
  if (!query.get("q")) { box.focus(); return; }
  await act(async () => {
    const a = await api(`/api/ask?q=${encodeURIComponent(query.get("q"))}`);
    if (!a.ok) { out.append(h("div.panel", h("p.answer", a.text), h("p.small.soft", { style: "margin-top:10px" }, a.reading ? `Read as: ${a.reading}.` : "Try naming a zone, an aircraft, a kind of flag or a time, like the examples above."))); return; }
    out.append(h("div.panel", h("p.answer", a.text), h("p.small.soft", { style: "margin-top:10px" }, `Read as: ${a.reading}. If that is not what you meant, ask another way.`), a.limits.length > 0 && h("ul.small.faint", { style: "margin-top:10px" }, a.limits.map((l) => h("li", l)))));
    if (a.by_hour) out.append(h("div.panel", h("h2", "By hour"), Object.entries(a.by_hour).map(([k, n]) => h("div.row", { style: "gap:12px;margin:3px 0" }, h("span.small.soft", { style: "width:44px" }, `${String(k).padStart(2, "0")}:00`), h("div", { style: `height:12px;border-radius:3px;background:var(--accent);width:${(n / Math.max(...Object.values(a.by_hour))) * 60}%` }), h("span.small", n)))));
    if (a.weeks) out.append(h("div.panel", h("h2", "By week, per recorded hour"), a.weeks.map((w) => h("div.row", { style: "gap:12px;margin:5px 0" }, h("span.small.soft", { style: "width:150px" }, `week of ${w.week}`), h("span.small", `${w.rate === null ? "" : w.rate.toFixed(2)}`), h("span.small.faint", `likely ${w.low.toFixed(2)} to ${w.high.toFixed(2)}, ${w.count} in ${w.hours.toFixed(1)} h`)))));
    if (a.rows.length) out.append(h("div.panel.flush", h("h2", a.shown < a.count ? `First ${a.shown} of ${a.count}` : "The evidence"), a.rows.map((r) => h(r.incident ? "a.item.slim" : "div.item.slim", r.incident ? { href: `#/flag/${r.incident}` } : {}, h("div", h("h3", r.what), h("p", [stamp(r.start), r.end - r.start > 1 ? `for ${span(r.end - r.start)}` : "", r.camera_title].filter(Boolean).join(" · "), r.because?.length ? ` · while ${r.because.join("; ")}` : "")), h("div.end.row", verdictTag(r.verdict), provenance(r.provenance))))));
  })();
}
