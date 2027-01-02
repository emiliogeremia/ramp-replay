import { act, api, can, h, num, put, say, span, stamp, state, table } from "../core.js";

// The settings worth changing. Times are seconds, distances metres and speeds metres a second.
const KNOBS = { prop: [["limit", "Closest to a live propeller", "m"]], proximity: [["limit", "Vehicle closest to an aircraft", "m"], ["min_speed", "Ignore vehicles slower than", "m/s"]], person_moving_aircraft: [["limit", "Person closest to a moving aircraft", "m"]], speed: [["limit", "Ramp speed limit", "m/s"], ["hold", "Must last", "s"]], zone: [["hold", "Must last", "s"]], left_behind: [["still", "Standing in the taxilane for", "s"]] };

export async function rules(main) {
  const r = await api("/api/rules"), [key, now] = Object.entries(r.cameras)[0], out = h("div"), inputs = [];
  const rows = Object.entries(KNOBS).map(([rule, knobs]) => h("tr", h("td", (state.names[rule] || rule).replace(/^./, (c) => c.toUpperCase())), h("td", knobs.map(([k, text, unit]) => { const i = h("input", { type: "number", min: 0, max: 1000, step: .1, value: now[rule][k] }); inputs.push({ rule, k, i, was: now[rule][k] }); return h("label.row", { style: "margin:3px 0" }, h("span", { style: "width:230px" }, text), i, h("span.faint", unit)); }))));
  put(main, h("div.head", h("div", h("h1", "Try a rule on the past"), h("p", "Change a limit and see what it would have flagged in every recorded shift, before anyone lives with it. Nothing here changes the running rules. To keep a change, put it in the site file."))),
    h("div.panel", h("div.scroll", h("table", h("tbody", rows))), h("div.row", { style: "margin-top:14px" }, h("button.go", { disabled: !can("operator"), onclick: act(async () => {
      const changes = {};
      for (const q of inputs) if (Number(q.i.value) !== q.was) (changes[q.rule] ||= {})[q.k] = Number(q.i.value);
      if (!Object.keys(changes).length) { say("Change at least one number first", true); return; }
      out.replaceChildren(h("p.loading", "Playing back every recorded shift"));
      try { show(out, await api("/api/backtest", { method: "POST", body: changes }), changes); } catch (e) { out.replaceChildren(); throw e; }
    }) }, "Play it back"), h("span.small.faint", `Current limits are those of ${key}.`))), out);
}

function show(out, b, changes) {
  const yaml = ["rules:", ...Object.entries(changes).flatMap(([r, o]) => [`  ${r}:`, ...Object.entries(o).map(([k, v]) => `    ${k}: ${v}`)])].join("\n");
  out.replaceChildren(h("div.panel", { style: "margin-top:24px" }, h("h2", `Over ${b.sessions} recordings, ${b.hours} hours`),
    table(["Rule", "An hour now#", "An hour with the change#", "Real ones kept#", "Real ones lost#", "False ones gone#", "Playback matches history#"], Object.entries(b.rules).map(([k, t]) => [state.names[k], num(t.rate_now, 2), h("b", num(t.rate_proposed, 2)), t.real_kept, t.real_lost ? h("span.alert-text", t.real_lost) : 0, `${t.false_gone} of ${t.false_gone + t.false_kept}`, t.playback_match === null ? "" : `${Math.round(t.playback_match * 100)}%`])),
    h("p.small.faint", { style: "margin-top:10px;max-width:80ch" }, "Playback uses one stored position a second, so very short events can differ from the live run. The last column says how closely playback with today's settings repeats what was really flagged. Trust the rest no more than that."),
    b.new_examples.length > 0 && h("div", { style: "margin-top:16px" }, h("h3", "Flags you do not get today"), h("ul.small.soft", b.new_examples.map((e) => h("li", { style: "padding:3px 0" }, `${stamp(e.start)}: ${e.title}, ${span(Math.max(1, e.end - e.start))}`)))),
    h("div", { style: "margin-top:16px" }, h("h3", "To keep it, add this under the camera in config/site.yaml"), h("pre.small", { style: "background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:12px;overflow:auto" }, yaml))));
}
