import { act, api, can, h, provenance, put, say, stamp, state, verdictTag } from "../core.js";

const PAGE = 40;
export const distanceOf = (i) => (i.measured && i.distance !== null ? `${i.distance.toFixed(1)} m ± ${Math.max(i.sigma || 0, .1).toFixed(1)}` : i.kind === "speed" && i.value ? `${Math.round(i.value * 3.6)} km/h` : "");

export async function queue(main, [status = "open", kind = ""], query) {
  const order = query.get("order") || "new", offset = Number(query.get("from") || 0), go = (s, k, o) => `#/queue/${s}/${k}${o !== "new" ? `?order=${o}` : ""}`;
  const q = await api(`/api/incidents?${new URLSearchParams({ ...(status !== "all" && { status }), ...(kind && { kind }), order, limit: PAGE, offset })}`);
  const count = Object.fromEntries(q.counts.map((c) => [c.status, c.n])), open = (count.new || 0) + (count.acknowledged || 0) + (count.assigned || 0);
  const tab = (s, text) => h("a.button", { href: go(s, kind, order), "aria-current": s === status ? "page" : null, style: s === status ? "border-color:var(--accent);color:var(--accent)" : "" }, text);
  put(main, 
    h("div.head", h("div", h("h1", "Queue"), h("p", "Every flag is a question for a person. Judge it, and the answer goes into the accuracy numbers and the labelled set.")), h("a.button", { href: "/api/incidents.csv" }, "Download list")),
    h("div.row.spread", h("div.tabs", tab("open", `Open ${open}`), tab("new", `New ${count.new || 0}`), tab("assigned", `Assigned ${count.assigned || 0}`), tab("resolved", `Resolved ${count.resolved || 0}`), tab("all", "All")),
      h("div.row", h("select", { "aria-label": "Kind of flag", onchange: (e) => (location.hash = go(status, e.target.value, order)) }, h("option", { value: "" }, "Every kind"), Object.entries(state.names).map(([k, v]) => h("option", { value: k, selected: k === kind }, v[0].toUpperCase() + v.slice(1)))),
        h("select", { "aria-label": "Order", onchange: (e) => (location.hash = go(status, kind, e.target.value)) }, h("option", { value: "new", selected: order === "new" }, "Newest first"), h("option", { value: "likely", selected: order === "likely" }, "Most serious first")))),
    h("div.panel.flush", { style: "margin-top:18px" }, q.rows.length ? q.rows.map((i) => row(i, () => queue(main, [status, kind], query))) : h("p.empty", { style: "padding:28px 18px" }, status === "open" ? "Nothing is waiting." : "No flags here.")),
    q.total > PAGE && h("div.row", { style: "margin-top:14px" }, h("span.small.faint", `${offset + 1} to ${Math.min(offset + PAGE, q.total)} of ${q.total}`), offset > 0 && h("a.button", { href: `#/queue/${status}/${kind}?order=${order}&from=${Math.max(0, offset - PAGE)}` }, "Newer"), offset + PAGE < q.total && h("a.button", { href: `#/queue/${status}/${kind}?order=${order}&from=${offset + PAGE}` }, "Older")) || "");
}

function row(i, again) {
  const quick = i.status === "new" && can("operator");
  return h("a.item.sev." + i.severity, { href: `#/flag/${i.id}` },
    i.crop || i.shot ? h("img", { src: `/media/${i.crop || i.shot}`, alt: "", loading: "lazy" }) : h("div.noshot", "no picture"),
    h("div", h("h3", i.title), h("p", [stamp(i.start, i.timebase), i.camera_title, distanceOf(i), i.kind === "fod" ? i.note : ""].filter(Boolean).join(" · "))),
    h("div.row.end", i.provenance === "simulated" && provenance("simulated"), i.priority !== null && !i.verdict && h("span.tag", { title: "Learned from past verdicts. It only sets the order." }, `${Math.round(i.priority * 100)}% likely real`), verdictTag(i.verdict), i.status !== "new" && h("span.tag", i.status + (i.assignee ? ` to ${i.assignee}` : "")),
      quick && h("button", { onclick: (e) => { e.preventDefault(); e.stopPropagation(); return act(async () => { await api(`/api/incidents/${i.id}/action`, { method: "POST", body: { action: "acknowledge" } }); say("Acknowledged"); again(); })(e); } }, "Acknowledge")));
}
