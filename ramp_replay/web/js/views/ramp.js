import { act, api, can, clock, figure, h, pct, provenance, put, say, span, state, verdictTag, worst } from "../core.js";
import { LivePlayer, Player } from "../player.js";

export async function ramp(main, [chosen]) {
  const o = await api("/api/overview");
  const cam = o.cameras.find((c) => c.key === chosen) || o.cameras[0], holder = h("div"), map = h("canvas.ramp-map", { role: "img", "aria-label": "The ramp from above" }), side = h("div.stack"), under = h("div.stack");
  const f = o.false_alarms, rate = f.rate.rate;
  const start = h("button", { disabled: !can("operator"), onclick: act(async () => { await api(`/api/cameras/${cam.key}/run`, { method: "POST" }); setTimeout(() => ramp(main, [cam.key]), 1200); }) }, cam.last ? "Process again" : "Process this camera");
  put(main, 
    h("div.head", h("div", h("h1", cam.title), h("p", cam.calibrated ? "Calibrated. Distances carry an error bar, and no distance is shown where the error is too big." : cam.ready ? "Not calibrated, so there are no distances here." : "Waiting for calibration. It does not watch until the taped points are in.")), h("div.row", o.cameras.length > 1 && h("select", { "aria-label": "Camera", onchange: (e) => (location.hash = `#/ramp/${e.target.value}`) }, o.cameras.map((c) => h("option", { value: c.key, selected: c === cam }, c.title))), cam.ready ? !cam.running && start : h("a.button.go", { href: `#/calibrate/${cam.key}` }, "Calibrate this camera"))),
    h("div.figures",
      figure(rate === null ? "not known" : rate.toFixed(1), "false alarms an hour", rate === null ? "nothing judged yet" : `likely ${f.rate.low.toFixed(1)} to ${f.rate.high.toFixed(1)}, ${worst(f.rate, f.all.unreviewed)}`),
      figure(pct(f.all.precision), "of judged flags were right", `${f.all.real + f.all.expected + f.all.false} judged in ${f.hours} h`),
      figure(o.missed.checked ? (o.missed.missed_per_hour).toFixed(1) : "not known", "missed events an hour", o.missed.checked ? `from ${o.missed.checked} watched half minutes` : "no quiet minutes watched yet"),
      figure(o.waiting, "flags waiting", o.critical ? h("span.alert-text", `${o.critical} critical`) : "none critical")),
    h("div.cols", { style: "margin-top:24px" }, h("div.stack", holder, under), side));
  const mapPanel = h("div.panel.flush", h("h2", "From above"), map, h("div.legend", h("span", h("i", { style: "background:#4cc9f0" }), "Aircraft"), h("span", h("i", { style: "background:#e8edf2;border-radius:9px" }), "Person"), h("span", h("i", { style: "background:#a3afbc" }), "Vehicle"), h("span", h("i", { style: "background:#ef4444" }), "Flagged"), h("span", "Halo is two error bars wide")));
  if (cam.error) side.append(h("div.panel", h("h2", "The camera stopped"), h("p.alert-text", cam.error)));

  if (cam.running) {
    const list = h("div"), zones = cam.calibrated ? await zonesOf(cam) : [];
    if (cam.calibrated) side.append(mapPanel);
    side.append(h("div.panel.flush", h("h2", "Flagged right now"), list));
    const live = new LivePlayer(cam.key, { map: cam.calibrated ? map : null, zones, onEnd: () => { say("Finished. Showing the recording."); ramp(main, [cam.key]); },
      onState: (s) => list.replaceChildren(...(s.flags.length ? s.flags.map((i) => slim(i, null)) : [h("p.empty", { style: "padding:14px 18px" }, "Nothing flagged. That is not proof that nothing is wrong.")])) });
    holder.append(live.element);
    return;
  }
  if (!cam.last) { holder.append(h("div.panel", h("h2", "Nothing recorded yet"), h("p.soft", "Press Process this camera to run the detector over its video. On a laptop with no graphics chip that can take longer than the video itself."))); return; }

  const s = await api(`/api/sessions/${cam.last.id}`), turns = await api(`/api/turns?session=${s.id}`), only = s.adsb_only;
  if (s.calibrated) side.append(mapPanel);
  const p = new Player(s, { map, onTime: (t) => mark(t) });
  holder.append(p.element);
  const items = s.incidents.map((i) => ({ i, el: slim(i, s, () => p.seek(Math.max(s.started, i.start - 3))) }));
  const mark = (t) => items.forEach(({ i, el }) => el.style.setProperty("background", t >= i.start && t <= (i.end ?? i.start + 20) + 1 ? "var(--raised)" : ""));
  side.append(h("div.panel.flush", h("h2", "Flags in this recording"), items.length ? items.map((q) => q.el) : h("p.empty", { style: "padding:14px 18px" }, "None raised. That is not proof that nothing happened.")));
  under.append(h("div.panel", h("div.row.spread", h("h2", "On the stands"), h("a.small", { href: s.timebase === "clock" ? `#/shifts/${dayOf(s.started)}` : "#/shifts" }, "Shift summary")),
    turns.length ? turns.map((u) => h("p.small.soft", { style: "margin-top:8px" }, h("b", { style: "color:var(--text)" }, u.label || "no ADS-B match"), ` on ${u.stand}. `, u.partial ? "Already parked when the recording began." : u.milestones.map((m) => `${m.label} ${clock(m.t, u.timebase)}`).join(" · "), " ", u.targets.filter((g) => g.state === "late").map((g) => h("span.tag.red", `${g.name}: ${g.reason}`)))) : h("p.empty", "No aircraft stopped on a stand.")));
  under.append(h("details.panel", h("summary", "How this recording was made"), h("dl.small.soft", { style: "margin-top:10px;display:grid;gap:6px" },
    h("div", "Data: ", provenance(s.provenance), s.provenance === "simulated" ? " a made-up ramp, used for testing. It shows nothing about accuracy on a real one." : ""), h("div", `Detector: ${s.detector}`),
    h("div", s.calibration ? `Calibration: ${s.calibration.points} points, off by ${(s.calibration.residual_m_rms * 100).toFixed(1)} cm on average, ${(s.calibration.leave_one_out_rms_m * 100).toFixed(0)} cm when each point is left out in turn` : "No calibration"),
    s.stats && h("div", `${s.stats.looked} pictures looked at, ${s.stats.too_far_to_measure} possible flags held back because the error bar was too big, ${s.stats.gear_kept_quiet} cones or chocks found where they belong`),
    only.length > 0 && h("div", "Heard on ADS-B and not matched to the picture: ", only.map((a) => `${a.flight || a.hex} (${a.note})`).join(", ")))));
}

const dayOf = (t) => new Intl.DateTimeFormat("en-CA", { timeZone: state.zone }).format(t * 1000);

async function zonesOf(cam) {
  const s = cam.live ? cam.live.session : null, all = s ? await api(`/api/sessions/${s}`).catch(() => null) : null;
  return all?.config.zones || [];
}

function slim(i, s, go) {
  return h("div.item.slim.sev." + i.severity, h("div", h("h3", h("a", { href: `#/flag/${i.id}`, style: "color:inherit" }, i.title)), s && h("p", clock(i.start, s.timebase), i.end && i.end - i.start > 1 ? `, for ${span(i.end - i.start, s.timebase)}` : "")), h("div.end.row", verdictTag(i.verdict), go && h("button.plain", { onclick: go, "aria-label": `Play ${i.title}` }, "Play")));
}
