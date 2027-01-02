// Plays a stored session with its boxes, its map and a scrubber. Also shows a camera that is running now.
import { api, clock, h, provenance } from "./core.js";
import { RampMap, at, drawBoxes } from "./draw.js";

const CHUNK = 240;

export class Player {
  // session: from /api/sessions/N. range: [from, to] in session time, or the whole session.
  constructor(session, { range, map, focus = [], onTime, marks = [] } = {}) {
    Object.assign(this, { session, focus, onTime, marks, tracks: new Map(), loaded: new Set(), shown: -1 });
    [this.from, this.to] = range || [session.started, session.ended];
    this.size = session.config.size || [1920, 1080];
    this.canvas = h("canvas", { "aria-hidden": "true" });
    this.video = session.video ? h("video", { src: `/media/${session.video}`, muted: true, playsinline: true, preload: "auto" }) : null;
    if (this.video) this.video.muted = true;
    this.play = h("button", { onclick: () => this.toggle(), "aria-label": "Play" }, "Play");
    this.slider = h("input", { type: "range", min: 0, max: this.to - this.from, step: .1, value: 0, "aria-label": "Position in the recording", oninput: () => this.seek(this.from + Number(this.slider.value)) });
    this.time = h("span.small.soft.nowrap");
    this.speed = h("select", { "aria-label": "Speed", onchange: () => this.video && (this.video.playbackRate = Number(this.speed.value)) }, [1, 2, 4].map((v) => h("option", { value: v }, `${v}x`)));
    this.ticks = h("div.ticks", session.incidents.filter((i) => i.start >= this.from && i.start <= this.to).map((i) => h(i.severity === "critical" ? "button.red" : "button", { title: `${i.title}, ${clock(i.start, session.timebase)}`, "aria-label": `Go to ${i.title}`, style: `left:${((i.start - this.from) / (this.to - this.from)) * 100}%`, onclick: () => this.seek(Math.max(this.from, i.start - 3)) })));
    this.screen = h("div.screen", this.video, this.canvas, h("div.stamp", provenance(session.provenance), !session.calibrated && h("span.tag", "not calibrated, no distances")));
    this.element = h("div.player", this.video ? this.screen : null, h("div.transport", this.play, h("div.track", this.ticks, this.slider), this.time, this.speed));
    this.map = map && session.calibrated ? new RampMap(map, session.config.zones) : null;
    this.now = this.from;
    if (this.video) this.video.addEventListener("loadedmetadata", () => this.seek(this.now), { once: true });
    this.frame = requestAnimationFrame(() => this.tick());
    this.load(this.from);
  }
  async load(t) {
    const k = Math.floor((t - this.session.started) / CHUNK);
    if (k < 0 || this.loaded.has(k)) return;
    this.loaded.add(k);
    const a = this.session.started + k * CHUNK;
    try {
      const scene = await api(`/api/sessions/${this.session.id}/scene?start=${a - 2}&end=${a + CHUNK + 2}`);
      for (const tr of scene.tracks) {
        const have = this.tracks.get(tr.number);
        if (!have) { this.tracks.set(tr.number, tr); continue; }
        const seen = new Set(have.points.map((p) => p[0]));
        have.points = [...have.points, ...tr.points.filter((p) => !seen.has(p[0]))].sort((p, q) => p[0] - q[0]);
      }
      this.shown = -1;
    } catch { this.loaded.delete(k); }
  }
  things(t) {
    const [w, hh] = this.size, out = [];
    for (const tr of this.tracks.values()) {
      const p = at(tr, t);
      if (p) out.push({ number: tr.number, cls: tr.cls, label: tr.label, x: p[1], y: p[2], sigma: p[3], heading: p[4], engine: p[6], box: [p[7] / w, p[8] / hh, p[9] / w, p[10] / hh], length: p[11], width: p[12] });
    }
    return out;
  }
  toggle() { this.playing ? this.pause() : this.start(); }
  start() {
    if (this.now >= this.to - .2) this.seek(this.from);
    this.playing = true; this.play.textContent = "Pause"; this.play.setAttribute("aria-label", "Pause"); this.last = performance.now();
    this.video?.play().catch(() => this.pause());
  }
  pause() { this.playing = false; this.play.textContent = "Play"; this.play.setAttribute("aria-label", "Play"); this.video?.pause(); }
  seek(t) { this.now = Math.max(this.from, Math.min(this.to, t)); if (this.video) this.video.currentTime = this.now - this.session.started; this.shown = -1; }
  tick() {
    if (!this.element.isConnected && this.wasOn) { this.pause(); return; }       // the page moved on
    this.wasOn = this.wasOn || this.element.isConnected;
    if (this.playing) {
      if (this.video) { if (!this.video.seeking) this.now = this.session.started + this.video.currentTime; }
      else { const n = performance.now(); this.now += ((n - this.last) / 1000) * Number(this.speed.value); this.last = n; }
      if (this.now >= this.to) { this.now = this.to; this.pause(); }
    }
    if (Math.abs(this.now - this.shown) > .03 && this.element.isConnected) { this.shown = this.now; this.paint(); }
    this.frame = requestAnimationFrame(() => this.tick());
  }
  paint() {
    const t = this.now, s = this.session;
    this.load(t); this.load(Math.min(t + 40, this.to));
    const live = s.incidents.filter((i) => t >= i.start - .3 && t <= Math.min((i.end ?? i.key_time) + 1, i.kind === "fod" ? i.start + 20 : 1e18));
    const red = new Set([...this.focus, ...live.flatMap((i) => (i.kind === "fod" ? [] : i.tracks || []))]), things = this.things(t);
    if (this.video) drawBoxes(this.canvas, things, red);
    if (this.map) this.map.draw(things, red, [...this.marks, ...live.filter((i) => i.kind === "fod" && i.x !== null)], this.focus.length ? [...this.tracks.values()].filter((q) => this.focus.includes(q.number)).map((q) => ({ number: q.number, points: q.points.filter((p) => p[0] <= t && p[0] > t - 30) })) : []);
    this.slider.value = t - this.from;
    this.time.textContent = clock(t, s.timebase);
    this.onTime?.(t);
  }
}

// A running camera: pictures and boxes as they come.
export class LivePlayer {
  constructor(key, { map, zones, onState, onEnd }) {
    this.key = key;
    this.image = h("img", { alt: "Live picture, faces and plates blurred" });
    this.canvas = h("canvas", { "aria-hidden": "true" });
    this.info = h("span.small.soft", "Waiting for the first picture");
    this.element = h("div.player", h("div.screen", this.image, this.canvas, h("div.stamp", h("span.tag.acc", "processing now"))), h("div.transport", this.info));
    this.map = map ? new RampMap(map, zones) : null;
    this.events = new EventSource(`/api/cameras/${key}/stream`);
    this.events.onmessage = (e) => {
      if (!this.element.isConnected && this.wasOn) { this.close(); return; }
      this.wasOn = this.wasOn || this.element.isConnected;
      const s = JSON.parse(e.data);
      this.show(s); onState?.(s);
    };
    this.events.addEventListener("ended", () => { this.close(); onEnd?.(); });
  }
  show(s) {
    if (!this.loading) {
      this.loading = true;
      const next = new Image();
      next.onload = next.onerror = () => { this.loading = false; if (next.width) { this.image.src = next.src; this.paint(s); } };
      next.src = `/api/cameras/${this.key}/picture.jpg?${s.t}`;
    }
    this.info.textContent = `${s.at} · ${s.tracks.length} in view${s.camera_state === "ok" ? "" : ` · camera ${s.camera_state}`}`;
  }
  paint(s) {
    const red = new Set(s.flags.flatMap((f) => f.tracks)), things = s.tracks.map((t) => ({ ...t, length: t.dims?.[0], width: t.dims?.[1] }));
    drawBoxes(this.canvas, things, red);
    this.map?.draw(things, red);
  }
  close() { this.events.close(); }
}
