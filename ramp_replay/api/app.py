"""The local web service behind the dashboard. It listens on this computer only unless told otherwise.

Reading needs a viewer, working the queue needs an operator, and settings need an admin. Every change
goes in the audit log under the name of whoever is signed in.
"""
from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Body, Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .. import SHADOW_NOTICE, __version__
from ..calibration import CalibrationError
from ..core.config import ConfigError, ready
from ..ingest.sources import SourceError
from ..memory import backtest, checks, priority, reconstruct, trends
from ..memory.answer import EXAMPLES, NAMES, Memory
from ..reports import shift
from ..reports.export import LabelledSet, incidents_csv, shift_html
from ..rules.engine import DEFAULTS, SEVERITY
from ..rules.turnaround import LABELS, MILESTONES
from ..store import StoreError
from .auth import COOKIE, SESSION_S, Auth, allowed
from .calibrate import CalibrationDesk
from .live import Hub, Runner

WEB = Path(__file__).resolve().parent.parent / "web"
RETRAIN_EVERY = 10


class Login(BaseModel):
    name: str = ""
    password: str = ""
    key: str = ""


class Act(BaseModel):
    action: Literal["acknowledge", "assign", "resolve", "reopen", "note"]
    detail: str = Field("", max_length=1000)


class Verdict(BaseModel):
    verdict: Literal["real", "false", "expected"]
    reason: str = Field("", max_length=1000)


class Milestone(BaseModel):
    name: str
    at: float


class CheckAnswer(BaseModel):
    result: Literal["clear", "missed", "unsure"]
    kind: str | None = None
    count: int = Field(1, ge=1, le=50)


class Draw(BaseModel):
    session: int
    n: int = Field(10, ge=1, le=200)


class NewUser(BaseModel):
    name: str
    password: str
    role: Literal["viewer", "operator", "admin"]


class UserChange(BaseModel):
    role: Literal["viewer", "operator", "admin"] | None = None
    disabled: bool | None = None
    password: str | None = None


class Points(BaseModel):
    points: list[dict]
    note: str = Field("", max_length=300)


def create_app(site, store, media, labels, scorecards=None, autostart=(), secure_cookie=False):
    media, hub, auth = Path(media), Hub(), Auth(store)
    dataset, memory, desk = LabelledSet(store, media, labels), Memory(store, site["zone"]), CalibrationDesk(site, store, media)
    if store.setting("retention_days") is None:
        store.set_setting("retention_days", site["retention_days"])

    def after(session):
        priority.apply(store, session)
        tidy()

    def tidy():
        store.purge(store.setting("retention_days", site["retention_days"]), media)
        dataset.drop_missing()

    runner = Runner(site, store, media, hub, after)

    @asynccontextmanager
    async def life(_):
        store.close_cut_off()
        tidy()
        for key in autostart:
            runner.start(key)
        yield
        await asyncio.to_thread(runner.stop_all)

    app = FastAPI(title="Ramp Replay", version=__version__, lifespan=life, docs_url=None, redoc_url=None, openapi_url="/api/openapi.json")
    app.state.auth, app.state.runner, app.state.hub, app.state.store = auth, runner, hub, store

    # ------------------------------------------------------------ guards
    @app.middleware("http")
    async def protect(request: Request, go):
        if request.method not in ("GET", "HEAD") and request.headers.get("x-ramp-replay") != "1":
            return JSONResponse(dict(error="this request did not come from the dashboard"), 403)     # another website cannot add this header
        r = await go(request)
        r.headers["X-Content-Type-Options"] = "nosniff"
        r.headers["X-Frame-Options"] = "DENY"
        r.headers["Referrer-Policy"] = "no-referrer"
        r.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        if request.url.path.startswith("/api"):
            r.headers.setdefault("Cache-Control", "no-store")
        return r

    def fail(status):
        return lambda _, e: JSONResponse(dict(error=str(e)), status)

    app.add_exception_handler(StoreError, fail(400))
    app.add_exception_handler(CalibrationError, fail(400))
    app.add_exception_handler(ConfigError, fail(400))
    app.add_exception_handler(SourceError, fail(503))
    app.add_exception_handler(HTTPException, lambda _, e: JSONResponse(dict(error=e.detail), e.status_code))

    def need(role):
        def check(request: Request):
            who = auth.who(request.cookies.get(COOKIE))
            if who is None:
                raise HTTPException(401, "sign in first")
            if not allowed(who["role"], role):
                raise HTTPException(403, f"this needs the {role} role")
            return who["name"]
        return Depends(check)

    viewer, operator, admin = need("viewer"), need("operator"), need("admin")

    def found(row, what):
        if row is None:
            raise HTTPException(404, f"no such {what}")
        return row

    # ------------------------------------------------------------ signing in
    @app.post("/api/login")
    def login(body: Login, response: Response):
        token = auth.use_link(body.key) if body.key else auth.login(body.name, body.password)
        response.set_cookie(COOKIE, token, max_age=SESSION_S, httponly=True, samesite="strict", secure=secure_cookie)
        return auth.who(token)

    @app.post("/api/logout")
    def logout(request: Request, response: Response):
        auth.logout(request.cookies.get(COOKIE))
        response.delete_cookie(COOKIE)
        return dict(ok=True)

    @app.get("/api/me")
    def me(request: Request):
        return dict(user=auth.who(request.cookies.get(COOKIE)), version=__version__, notice=SHADOW_NOTICE, site=site["name"])

    # ------------------------------------------------------------ the ramp
    def newest(key):
        return store.row("SELECT * FROM sessions WHERE camera=? AND ended IS NOT NULL AND media IS NOT NULL ORDER BY started DESC, id DESC LIMIT 1", key) or store.row("SELECT * FROM sessions WHERE camera=? AND ended IS NOT NULL ORDER BY started DESC LIMIT 1", key)

    def session_card(s):
        return s and dict(id=s["id"], camera=s["camera"], title=s["title"], started=s["started"], ended=s["ended"], timebase=s["timebase"], zone=s["zone"], provenance=s["provenance"], detector=s["detector"], calibrated=bool(s["calibrated"]), video=s["media"],
                          calibration=json.loads(s["calibration"]) if s["calibration"] else None, stats=json.loads(s["stats"]) if s["stats"] else None)

    @app.get("/api/overview")
    def overview(_=viewer):
        cameras = []
        for key, cam in site["cameras"].items():
            slot, last = hub.get(key), newest(key)
            cameras.append(dict(key=key, title=cam["title"], running=runner.running(key), live=slot["state"] if slot else None, error=runner.errors.get(key), calibrated=bool(cam["calibration"]), ready=bool(cam["calibration"] or cam["perspective"]), provenance=cam["provenance"], last=session_card(last)))
        new = store.row("SELECT COUNT(*) AS n, SUM(severity='critical') AS critical FROM incidents WHERE status='new'")
        alarms = checks.false_alarms(store)
        return dict(site=site["name"], zone=site["zone"], cameras=cameras, waiting=new["n"], critical=new["critical"] or 0, false_alarms=dict(hours=alarms["hours"], rate=alarms["false_per_hour"], all=alarms["kinds"]["all"]), missed=checks.estimate(store),
                    simulated=bool(store.value("SELECT 1 FROM sessions WHERE provenance='simulated' LIMIT 1")), real=bool(store.value("SELECT 1 FROM sessions WHERE provenance!='simulated' LIMIT 1")), names=NAMES, milestones=LABELS, severity=SEVERITY)

    @app.post("/api/cameras/{key}/run")
    def run(key: str, who=operator):
        ready(found(site["cameras"].get(key), "camera"))
        started = runner.start(key)
        if started:
            store.audit(who, "camera.run", key)
        return dict(started=started)

    @app.post("/api/cameras/{key}/stop")
    def stop(key: str, who=operator):
        stopped = runner.stop(key)
        if stopped:
            store.audit(who, "camera.stop", key)
        return dict(stopped=stopped)

    @app.get("/api/cameras/{key}/picture.jpg")
    def picture(key: str, _=viewer):
        slot = hub.get(key)
        if not slot or not slot["jpeg"]:
            raise HTTPException(404, "no live picture")
        return Response(slot["jpeg"], media_type="image/jpeg")

    @app.get("/api/cameras/{key}/stream")
    async def stream(key: str, request: Request, _=viewer):
        found(site["cameras"].get(key), "camera")

        async def events():
            seen, quiet = 0, 0
            while not await request.is_disconnected():
                slot = hub.get(key)
                if slot and slot["version"] != seen:
                    seen, quiet = slot["version"], 0
                    yield f"data: {json.dumps(slot['state'])}\n\n"
                elif not slot and not runner.running(key):
                    yield "event: ended\ndata: {}\n\n"
                    return
                else:
                    quiet += 1
                    if quiet % 50 == 0:
                        yield ": still here\n\n"
                await asyncio.sleep(.2)
        return StreamingResponse(events(), media_type="text/event-stream", headers={"X-Accel-Buffering": "no"})

    @app.get("/api/sessions")
    def sessions(camera: str | None = None, limit: int = Query(60, ge=1, le=500), _=viewer):
        rows = store.rows("SELECT * FROM sessions WHERE ended IS NOT NULL AND (? IS NULL OR camera=?) ORDER BY started DESC LIMIT ?", camera, camera, limit)
        return [session_card(s) for s in rows]

    @app.get("/api/sessions/{session}")
    def session(session: int, _=viewer):
        s = found(store.row("SELECT * FROM sessions WHERE id=?", session), "session")
        return dict(session_card(s), config=json.loads(s["config"]), adsb_only=store.rows("SELECT * FROM adsb_only WHERE session=? ORDER BY first", session),
                    incidents=[{k: i[k] for k in ("id", "kind", "title", "severity", "start", "end", "key_time", "verdict", "status", "x", "y", "tracks")} for i in store.incidents("i.session=?", (session,), "i.start", 5000)])

    @app.get("/api/sessions/{session}/scene")
    def scene(session: int, start: float, end: float, _=viewer):
        if not 0 < end - start <= 900:
            raise HTTPException(400, "ask for up to 15 minutes at a time")
        view = reconstruct.scene(store, session, start, end)
        view.pop("config")
        return view

    @app.get("/api/sessions/{session}/blind-map")
    def blind_map(session: int, _=viewer):
        rows = store.rows("SELECT t, result FROM blind_maps WHERE session=? ORDER BY t", session)
        return [dict(t=r["t"], **json.loads(r["result"])) for r in rows]

    # ------------------------------------------------------------ the queue
    @app.get("/api/incidents")
    def incidents(status: str | None = None, kind: str | None = None, verdict: str | None = None, session: int | None = None, order: Literal["new", "likely"] = "new", limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0), _=viewer):
        where, args = ["1=1"], []
        for column, value in (("i.kind", kind), ("i.session", session)):
            if value is not None:
                where.append(f"{column}=?")
                args.append(value)
        if status == "open":
            where.append("i.status!='resolved'")
        elif status:
            where.append("i.status=?")
            args.append(status)
        if verdict:
            where.append(f"COALESCE({store.LATEST},'none')=?")
            args.append(verdict)
        where = " AND ".join(where)
        rank = "CASE i.severity WHEN 'critical' THEN 0 WHEN 'warning' THEN 1 ELSE 2 END, COALESCE(i.priority, .5) DESC, i.start DESC" if order == "likely" else "i.start DESC"
        return dict(total=store.value(f"SELECT COUNT(*) FROM incidents i JOIN sessions s ON s.id=i.session WHERE {where}", *args), rows=store.incidents(where, args, rank, limit, offset), counts=store.rows("SELECT status, COUNT(*) AS n FROM incidents GROUP BY status"))

    @app.get("/api/incidents.csv")
    def incident_list(who=viewer):
        store.audit(who, "export.incidents")
        return PlainTextResponse(incidents_csv(store), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=ramp-replay-incidents.csv"})

    @app.get("/api/incidents/{incident}")
    def incident(incident: int, _=viewer):
        found(store.value("SELECT 1 FROM incidents WHERE id=?", incident), "incident")
        view = reconstruct.rebuild(store, incident)
        view["next"] = store.value("SELECT id FROM incidents WHERE status!='resolved' AND id<? ORDER BY id DESC LIMIT 1", incident)
        return view

    @app.post("/api/incidents/{incident}/action")
    def act(incident: int, body: Act, who=operator):
        store.act(incident, who, body.action, body.detail)
        return store.incident(incident)

    @app.post("/api/incidents/{incident}/verdict")
    def verdict(incident: int, body: Verdict, who=operator):
        store.verdict(incident, who, body.verdict, body.reason)
        dataset.add(incident)
        n = store.value("SELECT COUNT(*) FROM verdicts")
        if n % RETRAIN_EVERY == 0:
            priority.train(store)
        return dict(store.incident(incident), labelled=len(dataset.entries()))

    # ------------------------------------------------------------ turnarounds and shifts
    @app.get("/api/turns")
    def turn_list(session: int | None = None, day: str | None = None, _=viewer):
        if session is not None:
            return shift.turns(store, "u.session=?", (session,))
        s = shift.summary(store, _day(day), site["zone"]) if day else None
        return s["turns"] if s else []

    @app.post("/api/turns/{turn}/milestones")
    def milestone(turn: int, body: Milestone, who=operator):
        u = found(store.row("SELECT u.*, s.started, s.ended AS session_end FROM turns u JOIN sessions s ON s.id=u.session WHERE u.id=?", turn), "turnaround")
        if body.name not in MILESTONES:
            raise HTTPException(400, "unknown milestone")
        if not u["started"] <= body.at <= (u["session_end"] or time.time()):
            raise HTTPException(400, "that time is outside the recording")
        with store.write() as db:
            db.execute("INSERT INTO milestones (turn, name, t, source, confidence, who) VALUES (?,?,?,'manual',1,?) ON CONFLICT (turn, name) DO UPDATE SET t=excluded.t, source='manual', confidence=1, who=excluded.who", (turn, body.name, body.at, who))
            store.audit(who, "milestone.manual", turn, f"{body.name} {body.at:.1f}")
        return shift.turns(store, "u.id=?", (turn,))[0]

    def _day(day):
        try:
            return time.strftime("%Y-%m-%d", time.strptime(day, "%Y-%m-%d"))
        except ValueError:
            raise HTTPException(400, "a day looks like 2026-12-15") from None

    @app.get("/api/days")
    def day_list(_=viewer):
        return shift.days(store, site["zone"])

    @app.get("/api/shift/{day}")
    def shift_summary(day: str, _=viewer):
        return found(shift.summary(store, _day(day), site["zone"]), "recorded day")

    @app.get("/api/shift/{day}/report.html")
    def shift_report(day: str, who=viewer):
        s = found(shift.summary(store, _day(day), site["zone"]), "recorded day")
        store.audit(who, "export.shift", day)
        return HTMLResponse(shift_html(s))

    # ------------------------------------------------------------ memory
    @app.get("/api/ask")
    def ask(q: str = Query(..., min_length=2, max_length=300), _=viewer):
        answer = memory.ask(q)
        answer["shown"], answer["rows"] = min(len(answer["rows"]), 200), answer["rows"][:200]
        return answer

    @app.get("/api/ask/examples")
    def examples(_=viewer):
        return EXAMPLES

    @app.get("/api/trends")
    def trend(kind: str | None = None, _=viewer):
        rows = [r for r in store.incidents("s.timebase='clock' AND i.kind!='camera'" + (" AND i.kind=?" if kind else ""), (kind,) if kind else (), limit=100000) if r["verdict"] != "false"]
        return trends.trend_of(store, rows, site["zone"])

    @app.get("/api/hot-spots")
    def hot_spots(kind: str | None = None, _=viewer):
        return trends.hot_spots(store, [kind] if kind else None)

    @app.post("/api/backtest")
    def try_rules(changes: dict = Body(...), _=operator):
        if not changes or not all(isinstance(v, dict) for v in changes.values()):
            raise HTTPException(400, "send at least one rule with its changed settings")
        return backtest.compare(store, changes)

    @app.get("/api/rules")
    def rules(_=viewer):
        cams = {k: {r: {**DEFAULTS[r], **(c["rules"].get(r) or {})} for r in DEFAULTS} for k, c in site["cameras"].items()}
        return dict(cameras=cams, names=NAMES)

    # ------------------------------------------------------------ how good is it
    @app.get("/api/accuracy")
    def accuracy(_=viewer):
        cards = {}
        for f in sorted(Path(scorecards).glob("*.json")) if scorecards else ():
            cards[f.stem] = json.loads(f.read_text())
        return dict(false_alarms=checks.false_alarms(store), missed=checks.estimate(store), priority=store.setting("priority"), labelled=len(dataset.entries()), scorecards=cards)

    @app.get("/api/checks")
    def check_list(_=viewer):
        rows = store.rows("SELECT c.*, s.camera, s.title, s.started AS session_start, s.media, s.timebase, s.zone AS tz, s.provenance FROM checks c JOIN sessions s ON s.id=c.session ORDER BY c.result IS NOT NULL, c.id LIMIT 300")
        return dict(rows=rows, estimate=checks.estimate(store))

    @app.post("/api/checks/draw")
    def check_draw(body: Draw, who=operator):
        return dict(made=checks.draw(store, body.session, body.n, who=who))

    @app.post("/api/checks/{check}")
    def check_answer(check: int, body: CheckAnswer, who=operator):
        checks.answer(store, check, who, body.result, body.kind, body.count)
        return checks.estimate(store)

    @app.post("/api/labels.zip")
    def labels_zip(who=operator):
        path = dataset.zip(dataset.folder / "export.zip")
        store.insert("exports", at=time.time(), who=who, kind="labels", path=str(path))
        store.audit(who, "export.labels", "", f"{len(dataset.entries())} examples")
        return FileResponse(path, filename="ramp-replay-labels.zip")

    # ------------------------------------------------------------ calibration
    @app.get("/api/calibration/{key}")
    def calibration(key: str, _=viewer):
        return desk.current(found(site["cameras"].get(key), "camera"))

    @app.get("/api/calibration/{key}/still.jpg")
    def still(key: str, _=admin):
        return Response(desk.still(found(site["cameras"].get(key), "camera")), media_type="image/jpeg")

    @app.post("/api/calibration/{key}/try")
    def calibration_try(key: str, body: Points, _=operator):
        return desk.attempt(found(site["cameras"].get(key), "camera"), body.points)[1]

    @app.put("/api/calibration/{key}")
    def calibration_save(key: str, body: Points, who=admin):
        return desk.save(found(site["cameras"].get(key), "camera"), body.points, body.note, who)

    # ------------------------------------------------------------ settings
    @app.get("/api/settings")
    def settings(_=viewer):
        size = sum(f.stat().st_size for f in media.rglob("*") if f.is_file()) if media.exists() else 0
        days = store.setting("retention_days", site["retention_days"])
        return dict(retention_days=days, would_delete=len(store.purge(days, media, dry_run=True)), media_mb=round(size / 1e6, 1), database_mb=round(Path(store.path).stat().st_size / 1e6, 1) if Path(store.path).exists() else 0, sessions=store.value("SELECT COUNT(*) FROM sessions"), version=__version__)

    @app.put("/api/settings/retention")
    def retention(days: int = Body(..., embed=True, ge=1, le=3650), who=admin):
        store.set_setting("retention_days", days, who)
        return dict(days=days, would_delete=len(store.purge(days, media, dry_run=True)))

    @app.post("/api/settings/purge")
    def purge(who=admin):
        gone = store.purge(store.setting("retention_days", site["retention_days"]), media, who)
        dataset.drop_missing()
        return dict(deleted=len(gone))

    @app.get("/api/users")
    def users(_=admin):
        return auth.people()

    @app.post("/api/users")
    def user_add(body: NewUser, who=admin):
        auth.add(body.name, body.password, body.role, who)
        return auth.people()

    @app.patch("/api/users/{name}")
    def user_change(name: str, body: UserChange, who=admin):
        if body.password is not None:
            auth.set_password(name, body.password, who)
        if body.role is not None or body.disabled is not None:
            auth.change(name, who, body.role, body.disabled)
        return auth.people()

    @app.get("/api/audit")
    def audit(limit: int = Query(200, ge=1, le=2000), _=admin):
        ok, n, text = store.verify_audit()
        return dict(ok=ok, entries=n, text=text, rows=store.rows("SELECT id, at, who, action, target, detail FROM audit ORDER BY id DESC LIMIT ?", limit))

    # ------------------------------------------------------------ files
    @app.get("/media/{path:path}")
    def media_file(path: str, _=viewer):
        f = (media / path).resolve()
        if not f.is_relative_to(media.resolve()) or not f.is_file():
            raise HTTPException(404, "no such picture")
        return FileResponse(f)

    @app.get("/api/health")
    def health():
        return dict(ok=True, version=__version__)

    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
    return app
