// Sign-in, navigation and the frame around every page.
import { api, h, say, state } from "./core.js";
import { ramp } from "./views/ramp.js";
import { queue } from "./views/queue.js";
import { flag } from "./views/flag.js";
import { shifts } from "./views/shifts.js";
import { ask } from "./views/ask.js";
import { accuracy, check } from "./views/accuracy.js";
import { rules } from "./views/rules.js";
import { settings } from "./views/settings.js";
import { calibrate } from "./views/calibrate.js";

const PAGES = { ramp, queue, flag, shifts, ask, accuracy, check, rules, settings, calibrate };
const NAV = [["ramp", "Ramp"], ["queue", "Queue"], ["shifts", "Shifts"], ["ask", "Ask"], ["accuracy", "Accuracy"], ["rules", "Rules"], ["settings", "Settings"]];
const UNDER = { flag: "queue", check: "accuracy", calibrate: "settings" };
const app = document.getElementById("app");

function door(message = "") {
  const name = h("input", { autocomplete: "username", required: true, autofocus: true }), password = h("input", { type: "password", autocomplete: "current-password", required: true }), note = h("p.alert-text.small", message);
  app.replaceChildren(h("div.door", h("form", { onsubmit: async (e) => { e.preventDefault(); try { await api("/api/login", { method: "POST", body: { name: name.value, password: password.value } }); await begin(); } catch (x) { note.textContent = x.message; } } },
    h("div.brand", h("img", { src: "icon.svg", alt: "" }), "Ramp Replay"), h("label", "Name", name), h("label", "Password", password), note, h("button.go", { style: "justify-content:center" }, "Sign in"), h("p.small.faint", "First time here? Use the link the program printed when it started."))));
  name.focus();
}

let turn = 0;
async function show() {
  const [path, search = ""] = location.hash.replace(/^#\/?/, "").split("?"), [page = "", ...rest] = path.split("/").map(decodeURIComponent), name = PAGES[page] ? page : "ramp", mine = ++turn, here = UNDER[name] || name;
  const main = h("main", { id: "main", tabindex: "-1" }, h("p.loading", "Loading"));
  const o = await api("/api/overview").catch(() => null);
  if (mine !== turn || !state.user) return;
  Object.assign(state, { names: o?.names || state.names, milestones: o?.milestones || state.milestones, zone: o?.zone || "UTC" });
  app.replaceChildren(
    h("header.top", h("div.top-in", h("a.brand", { href: "#/ramp" }, h("img", { src: "icon.svg", alt: "" }), state.site), h("nav.main", { "aria-label": "Main" }, NAV.map(([k, t]) => h("a", { href: `#/${k}`, "aria-current": k === here ? "page" : null }, t, k === "queue" && o?.waiting ? h(o.critical ? "span.n.red" : "span.n", o.waiting) : ""))), h("div.who", h("span.name", `${state.user.name}, ${state.user.role}`), h("button.plain", { onclick: async () => { await api("/api/logout", { method: "POST" }); state.user = null; door(); } }, "Sign out")))),
    h("div.notice", h("div", h("b", "Shadow mode. "), state.notice.replace("Shadow mode. ", ""), o?.simulated && !o.real ? " All data here is simulated." : "")), main);
  document.title = `${NAV.find(([k]) => k === here)?.[1] || "Ramp"} · Ramp Replay`;
  try { await PAGES[name](main, rest, new URLSearchParams(search)); } catch (e) { if (state.user) main.replaceChildren(h("div.panel", h("h2", "This page could not be loaded"), h("p.soft", e.message))); }
}

async function begin() {
  const key = new URLSearchParams(location.search).get("key");
  if (key) {
    history.replaceState(null, "", location.pathname + location.hash);       // keep the key out of the history
    try { await api("/api/login", { method: "POST", body: { key } }); } catch (e) { say(e.message, true); }
  }
  const me = await api("/api/me");
  Object.assign(state, { user: me.user, site: me.site, notice: me.notice });
  me.user ? show() : door();
}

addEventListener("hashchange", () => state.user && show());
addEventListener("signed-out", () => door("You were signed out."));
begin().catch((e) => app.replaceChildren(h("p.loading", `The program is not answering. ${e.message}`)));
