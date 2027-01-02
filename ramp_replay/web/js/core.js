// Small helpers shared by every view: requests, elements, times and messages.

export const state = { user: null, site: "", zone: "UTC", names: {}, milestones: {}, notice: "" };

export async function api(path, { method = "GET", body } = {}) {
  const r = await fetch(path, { method, headers: { ...(body !== undefined && { "Content-Type": "application/json" }), ...(method !== "GET" && { "X-Ramp-Replay": "1" }) }, body: body === undefined ? undefined : JSON.stringify(body) });
  if (r.status === 401 && path !== "/api/login") { state.user = null; dispatchEvent(new Event("signed-out")); }
  if (!r.ok) {
    const e = await r.json().catch(() => ({}));
    const detail = Array.isArray(e.detail) ? e.detail.map((d) => d.msg).join(", ") : e.error;
    throw new Error(detail || `The server answered ${r.status}`);
  }
  return (r.headers.get("content-type") || "").includes("json") ? r.json() : r;
}

// h("div.panel", { onclick }, child, [children], "text"). Text is always set as text, never as HTML.
const clean = (kids) => kids.flat(3).filter((c) => c !== null && c !== undefined && c !== false).map((c) => (c instanceof Node ? c : String(c)));
export const put = (el, ...kids) => el.replaceChildren(...clean(kids));

export function h(spec, ...rest) {
  const [tag, ...classes] = spec.split(".");
  const el = document.createElement(tag || "div");
  if (classes.length) el.className = classes.join(" ");
  const props = rest[0] && typeof rest[0] === "object" && !(rest[0] instanceof Node) && !Array.isArray(rest[0]) ? rest.shift() : {};
  for (const [k, v] of Object.entries(props)) {
    if (v === undefined || v === null || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "value" || k === "checked") el[k] = v;
    else if (k === "style") el.style.cssText = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  el.append(...clean(rest));
  return el;
}

let hide;
export function say(text, bad = false) {
  document.getElementById("toast").replaceChildren(h(bad ? "p.bad" : "p", text));
  clearTimeout(hide);
  hide = setTimeout(() => document.getElementById("toast").replaceChildren(), bad ? 6000 : 3000);
}

// Wrap a click so that a failure is shown and the button cannot be pressed twice.
export const act = (work) => async (e) => {
  const b = e?.currentTarget;
  if (b) b.disabled = true;
  try { await work(e); } catch (x) { say(x.message, true); } finally { if (b) b.disabled = false; }
};

// ---- times. Video time always says that it is video time.
const fmt = (opts) => new Intl.DateTimeFormat("en-GB", { timeZone: state.zone, hourCycle: "h23", ...opts });
export const clock = (t, kind = "clock") => (kind === "clock" ? fmt({ hour: "2-digit", minute: "2-digit", second: "2-digit" }).format(t * 1000) : `${t.toFixed(1)} s of video`);
export const date = (t) => fmt({ day: "numeric", month: "short" }).format(t * 1000);
export const stamp = (t, kind = "clock") => (kind === "clock" ? `${date(t)}, ${clock(t)}` : clock(t, kind));
export const worst = (rate, unjudged) => (unjudged ? `up to ${rate.if_unjudged_false.toFixed(1)} if the ${unjudged} not judged are false` : "every flag was judged");
export function span(s, kind = "clock") {
  if (s === null || s === undefined) return "";
  if (kind !== "clock") return `${s.toFixed(1)} video-seconds`;
  s = Math.round(s);
  if (s < 90) return `${s} s`;
  return s < 3600 ? `${Math.floor(s / 60)} min ${String(s % 60).padStart(2, "0")} s` : `${Math.floor(s / 3600)} h ${String(Math.floor((s % 3600) / 60)).padStart(2, "0")} min`;
}
export const pct = (v) => (v === null || v === undefined ? "not known" : `${Math.round(v * 100)}%`);
export const range = (s) => (s && s.n ? `${Math.round(s.low * 100)} to ${Math.round(s.high * 100)}%` : "");
export const num = (v, d = 1) => (v === null || v === undefined ? "" : Number(v).toFixed(d));
export const can = (role) => ["viewer", "operator", "admin"].indexOf(state.user?.role) >= ["viewer", "operator", "admin"].indexOf(role);

export function provenance(p) {
  return h(p === "simulated" ? "span.tag.line" : "span.tag.acc", { simulated: "simulated", recorded: "recorded", live: "live" }[p] || p);
}
export function verdictTag(v) {
  return v ? h("span.tag", { real: "judged real", false: "judged false", expected: "judged expected" }[v]) : null;
}
export function table(head, rows, none = "Nothing yet.") {
  if (!rows.length) return h("p.empty", none);
  const cls = (c) => (c.endsWith("#") ? "th.num" : "th");
  return h("div.scroll", h("table", h("thead", h("tr", head.map((c) => h(cls(c), c.replace("#", ""))))), h("tbody", rows.map((r) => h("tr", r.map((c, i) => h(head[i].endsWith("#") ? "td.num" : "td", c)))))));
}
export const figure = (value, label, note) => h("div", h("b", value), h("span", label), note && h("small", note));
