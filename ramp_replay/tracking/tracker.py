"""Online tracking. Boxes in, steady objects with a place, speed and heading out.

Boxes are matched twice, strong ones first and weak ones second (the ByteTrack idea), so a faint
box can keep a track alive but never start one. On a calibrated camera every object also gets a
position on the pavement in metres with a covariance. On an uncalibrated one it does not.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import lap
import numpy as np

from ..core.geom import iou_matrix, share_inside
from ..vision.detect import AIRCRAFT, CLASSES, OBJECT, PERSON, VEHICLE
from ..vision.shapes import AIRCRAFT_SIZES, VEHICLE_SIZES, default_dims, footprint, place, points_for

CONFIG = dict(strong=.35, start=.45, weak=.10, confirm_hits=3, lost_moving_s=1.6, lost_still_s=25.0, gate_iou=.12,
              moving_speed=.45, sigma_floor=dict(aircraft=.45, vehicle=.35, person=.22, object=.4),
              edge_px=dict(aircraft=6.0, vehicle=5.0, person=2.0, object=8.0),      # how far off a detector's box edge stays, however long you watch
              accel=dict(aircraft=.8, vehicle=2.5, person=1.2, object=2.5))
HEADINGS = np.arange(12) * np.pi / 6
NEAR_TURNS = np.array([-.7, -.4, -.2, -.1, 0, .1, .2, .4, .7])


@dataclass
class Track:
    id: int
    box: np.ndarray
    conf: float
    first: float
    seen: float
    votes: np.ndarray
    hits: int = 1
    vbox: np.ndarray = field(default_factory=lambda: np.zeros(4))
    confirmed: bool = False
    pos: np.ndarray | None = None        # metres
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))
    p: np.ndarray | None = None          # 4x4 covariance of position and velocity
    last: np.ndarray | None = None       # the latest box as it came, before smoothing
    off: tuple = (0, 0.0, 0.0)           # how many looks a still thing has been out of place, and which way
    rest: np.ndarray | None = None       # its box while it stood still, learned slowly
    leaving: bool = False
    off_at: float = 0.0                  # when it began to set off
    held: float = -1e9                   # when the picture last showed that it still stands there
    steady: np.ndarray = field(default_factory=lambda: np.zeros((2, 2)))     # the part of the error that averaging does not remove
    heading: float = 0.0
    heading_known: bool = False
    moving: bool = False
    anchor: tuple | None = None          # where it last stood still, to measure real travel
    dims: tuple | None = None
    sizes: np.ndarray = field(default_factory=lambda: np.zeros(len(VEHICLE_SIZES)))
    turns: np.ndarray = field(default_factory=lambda: np.zeros(len(HEADINGS)))
    misfit: float = 0.0
    type_code: str | None = None         # set by ADS-B fusion
    image_speed: float = 0.0             # person-heights a second, uncalibrated cameras only
    fitted: float = -1e9
    still_since: float | None = None
    likeness: np.ndarray = field(default_factory=lambda: np.zeros(2))    # how well it fits an aircraft and a vehicle shape

    @property
    def cls(self):
        name = CLASSES[int(np.argmax(self.votes))]
        # The detector goes by looks, and a tank truck can look like a fuselage. Size on the ground settles it.
        # It only gets a say when the detector itself has been in two minds.
        doubt = self.votes[VEHICLE] + self.votes[OBJECT] > .1 * self.votes[AIRCRAFT]
        if name == "aircraft" and doubt and self.likeness[1] - self.likeness[0] > .4:
            return "vehicle"
        return "aircraft" if name in ("vehicle", "object") and self.votes[AIRCRAFT] > .3 and self.likeness[0] - self.likeness[1] > 2.5 else name

    @property
    def speed(self):
        return float(np.hypot(*self.vel)) if self.pos is not None else self.image_speed

    @property
    def sigma(self):
        """One-sigma position error in metres, along the worst direction."""
        return float(np.sqrt(np.linalg.eigvalsh(self.cov)[-1])) if self.p is not None else float("nan")

    @property
    def cov(self):
        return self.p[:2, :2] + self.steady

    def shape(self):
        return footprint(self.cls, self.pos, self.heading, self.dims or default_dims(self.cls, self.type_code))

    @property
    def nose(self):
        length = (self.dims or default_dims("aircraft", self.type_code))[0]
        return self.pos + .41 * length * np.array([np.cos(self.heading), np.sin(self.heading)])


class Tracker:
    def __init__(self, calibration=None, pose=None, person_height=None, config=None, size=(1920, 1080)):
        """person_height(row): apparent height in pixels of a standing person, for uncalibrated cameras."""
        self.cal, self.pose, self.person_height, self.size = calibration, pose, person_height, size
        self.cfg = {**CONFIG, **(config or {})}
        self.tracks, self.next_id, self.t = [], 1, None

    # ------------------------------------------------------------ matching
    def _match(self, tracks, rows, limit):
        if not tracks or not len(rows):
            return [], list(range(len(tracks))), list(range(len(rows)))
        predicted = np.array([tr.box for tr in tracks])
        big = np.array([max(tr.box[2] - tr.box[0], tr.box[3] - tr.box[1]) for tr in tracks])
        centre = lambda b: (b[:, :2] + b[:, 2:]) / 2
        overlap = iou_matrix(predicted, rows[:, :4])
        newest = np.array([tr.box if tr.last is None else tr.last for tr in tracks])
        recent = np.maximum(overlap, iou_matrix(newest, rows[:, :4]))       # smoothing lags when a parked aircraft sets off
        d = np.linalg.norm(centre(predicted)[:, None] - centre(rows[:, :4])[None], axis=2) / (big[:, None] + 12)
        size = np.sqrt((rows[:, 2] - rows[:, 0]) * (rows[:, 3] - rows[:, 1]))[None] / np.sqrt(np.prod(predicted[:, 2:] - predicted[:, :2], axis=1))[:, None]
        unlike = np.abs(np.log(np.maximum(size, 1e-3)))
        cls = np.array([[0 if tr.votes.argmax() == int(r[5]) else 1 for r in rows] for tr in tracks])
        cost = 1 - overlap + .5 * d + .35 * unlike + .3 * cls
        reach = np.where(cls == 0, .55, .25)
        cost[(overlap < self.cfg["gate_iou"]) & ((d > reach) | (unlike > .5))] = 1e3
        settled = np.array([tr.hits > 20 and not tr.moving for tr in tracks])
        cost[settled[:, None] & (recent < .45)] = 1e3      # a parked thing does not jump, so something driving past cannot take its number
        person = np.array([tr.votes.argmax() == PERSON for tr in tracks])[:, None] != (rows[:, 5] == PERSON)[None]
        cost[person] = 1e3                  # a person never turns into a truck
        _, x, y = lap.lapjv(cost, extend_cost=True, cost_limit=limit)
        return [(i, j) for i, j in enumerate(x) if j >= 0], [i for i, j in enumerate(x) if j < 0], [j for j, i in enumerate(y) if i < 0]

    def update(self, rows, t):
        """Advance to time t with this frame's detections. Returns confirmed tracks."""
        dt = 0.0 if self.t is None else max(t - self.t, 1e-3)
        self.t = t
        for tr in self.tracks:
            self._predict(tr, dt)
        rows = np.asarray(rows, float).reshape(-1, 6)
        strong, weak = rows[rows[:, 4] >= self.cfg["strong"]], rows[(rows[:, 4] < self.cfg["strong"]) & (rows[:, 4] >= self.cfg["weak"])]
        pairs, left, fresh = self._match(self.tracks, strong, 1.5)
        for i, j in pairs:
            self._correct(self.tracks[i], strong[j], t, dt)
        rest = [self.tracks[i] for i in left]
        pairs, _, _ = self._match(rest, weak, 1.1)
        for i, j in pairs:
            self._correct(rest[i], weak[j], t, dt)
        for j in fresh:
            if strong[j][4] >= self.cfg["start"] and not self._swallows(strong[j]):
                self._start(strong[j], t)
        self.tracks = [tr for tr in self.tracks if self._alive(tr, t)]
        return [tr for tr in self.tracks if tr.confirmed and not (self.pose is not None and tr.cls == "aircraft" and tr.misfit > .38 and not self._cut(tr.box))]

    def hold(self, ids, t):
        """These parked aircraft still look the same in the picture, whatever the detector makes of them now."""
        for tr in self.tracks:
            if tr.id in ids and not tr.moving and not tr.off[0]:
                tr.seen = tr.held = t

    def _cut(self, box):
        """A box at the edge of the picture shows only part of the thing, so a bad fit says nothing about it."""
        return box[0] < 4 or box[1] < 4 or box[2] > self.size[0] - 4 or box[3] > self.size[1] - 4

    def _swallows(self, row):
        """One box drawn around two things that are already tracked is not a third thing."""
        held = [tr for tr in self.tracks if tr.confirmed and tr.cls != "person" and share_inside(tr.box, row[:4]) > .7]
        return len(held) >= 2

    def merged(self, row):
        """One box around a parked aircraft and whatever stands in front of it says nothing true about either."""
        if int(row[5]) == PERSON:
            return False
        area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
        if any(tr.confirmed and tr.hits > 8 and iou_matrix(tr.box[None], row[None, :4])[0, 0] > .6 for tr in self.tracks):
            return False
        return any(tr.confirmed and tr.hits > 20 and not tr.moving and tr.cls == "aircraft" and area(row) > 1.35 * area(tr.box) and share_inside(tr.box, row[:4]) > .8 for tr in self.tracks)

    def _alive(self, tr, t):
        gone = t - tr.seen
        if not tr.confirmed:
            return gone < .9
        if gone <= 0:
            return True
        x, y = (tr.box[0] + tr.box[2]) / 2, (tr.box[1] + tr.box[3]) / 2
        if not (0 <= x < self.size[0] and 0 <= y < self.size[1]):
            return False
        return gone < (self.cfg["lost_moving_s"] if tr.moving or tr.cls == "person" else self.cfg["lost_still_s"])

    # ------------------------------------------------------------ one track
    def _start(self, row, t):
        votes = np.zeros(len(CLASSES))
        votes[int(row[5])] = row[4]
        tr = Track(self.next_id, row[:4].copy(), float(row[4]), t, t, votes)
        self.next_id += 1
        if self.pose is not None:
            self._measure(tr, t, 0.0)
        self.tracks.append(tr)

    def _predict(self, tr, dt):
        if tr.moving or tr.hits < 5:
            tr.box = tr.box + tr.vbox * dt
            if (tr.box[2:] - tr.box[:2]).min() < 3:      # a shrinking box must not turn inside out
                middle = (tr.box[:2] + tr.box[2:]) / 2
                tr.box, tr.vbox = np.concatenate([middle - 3, middle + 3]), np.zeros(4)
        if tr.pos is not None and tr.held != tr.seen:
            if tr.moving or tr.hits < 5:
                tr.pos = tr.pos + tr.vel * dt
            f = np.eye(4)
            f[0, 2] = f[1, 3] = dt
            q, a = np.zeros((4, 4)), self.cfg["accel"][tr.cls] * (1.0 if tr.moving or tr.hits < 8 else .25)
            for k in (0, 1):
                q[k, k], q[k, k + 2], q[k + 2, k], q[k + 2, k + 2] = dt ** 4 / 4, dt ** 3 / 2, dt ** 3 / 2, dt ** 2
            tr.p = f @ tr.p @ f.T + q * a * a

    def _correct(self, tr, row, t, dt):
        new = tr.last = self._own_part(tr, row[:4].copy())
        gap = max(t - tr.seen, 1e-3)
        before = tr.box - tr.vbox * dt
        tr.vbox = .6 * tr.vbox + .4 * (new - before) / max(dt, 1e-3) if dt and gap < 2 * dt + .01 else tr.vbox * .5
        tr.leaving = self._sets_off(tr, new, t)
        mix = 1.0 if tr.leaving else .75 if tr.moving or tr.hits < 5 or tr.off[0] > 1 else .3
        tr.box = (1 - mix) * tr.box + mix * new
        tr.votes = tr.votes * .995
        tr.votes[int(row[5])] += row[4]
        tr.conf, tr.seen, tr.hits = float(row[4]), t, tr.hits + 1
        tr.confirmed = tr.confirmed or tr.hits >= self.cfg["confirm_hits"]
        if self.pose is not None:
            self._measure(tr, t, dt)
        else:
            self._image_motion(tr, t)

    @staticmethod
    def _own_part(tr, new):
        """A box around a parked thing often stretches over whoever passes next to it. One edge that moves
        while the opposite one stays is that, and not the thing itself, so the edge is kept where it was."""
        if tr.votes.argmax() == PERSON or tr.moving or tr.hits < 20:
            return new
        size = np.tile(tr.box[2:] - tr.box[:2], 2)
        shift = (new - tr.box) / size
        for k in (0, 1):
            one, other = shift[k], shift[k + 2]
            if max(abs(one), abs(other)) > .03 and not (one * other > 0 and min(abs(one), abs(other)) > .3 * max(abs(one), abs(other))):
                far = k if abs(one) > abs(other) else k + 2
                new[far] = tr.box[far]
        return new

    def _image_motion(self, tr, t):
        foot = np.array([(tr.box[0] + tr.box[2]) / 2, tr.box[3]])
        unit = self.person_height(foot[1]) if self.person_height else max(tr.box[3] - tr.box[1], 20)
        if tr.anchor is None:
            tr.anchor = [(t, foot)]
        tr.anchor.append((t, foot))
        tr.anchor = [a for a in tr.anchor if t - a[0] <= .5] or tr.anchor[-1:]
        t0, f0 = tr.anchor[0]
        travel = np.hypot(*(foot - f0)) / unit
        tr.image_speed = float(travel / max(t - t0, .1))
        size = (tr.box[2] - tr.box[0]) / unit
        tr.moving = travel > max(.15, .06 * size) and tr.image_speed > .6

    def _measure(self, tr, t, dt):
        """Place the object on the pavement and update its position, speed and heading."""
        cls = tr.cls
        foot = self.cal.to_ground([((tr.box[0] + tr.box[2]) / 2, tr.box[3])])[0]
        if not np.isfinite(foot).all():
            return
        if cls == "person":
            away = foot - self.pose.position[:2]      # the box ends at the toes nearest the camera
            z, tr.misfit, tr.dims = foot + .18 * away / max(np.hypot(*away), 1), 0.0, None
        else:
            z = self._fit(tr, cls, foot, t)
        tr.steady = self.cal.covariance(z, self.cfg["edge_px"][cls])[0]
        if cls in ("vehicle", "object"):    # an outline that fits no vehicle is not a well measured one, however long it is watched
            tr.steady = tr.steady + np.eye(2) * (.35 * tr.misfit * tr.dims[0]) ** 2
        r = self.cal.covariance(z, 3.0)[0] + np.eye(2) * (self.cfg["sigma_floor"][cls] * (1 + 4 * tr.misfit)) ** 2
        if tr.pos is None:
            tr.pos, tr.p = np.array(z, float), np.zeros((4, 4))
            tr.p[:2, :2], tr.p[2:, 2:] = r, np.eye(2) * (4.0 if cls != "person" else 1.5)
            tr.anchor = (t, tr.pos.copy())
            return
        h = np.eye(2, 4)
        d = np.asarray(z) - tr.pos
        s = tr.p[:2, :2] + r
        far = float(d @ np.linalg.solve(s, d))
        if tr.leaving:                      # it drove away, so stop trusting where it stood
            tr.p = np.zeros((4, 4))
            tr.p[:2, :2], tr.p[2:, 2:], tr.leaving = r * 4, np.eye(2) * 9.0, False
            s, far = tr.p[:2, :2] + r, 0.0
            tr.rest = None
            if cls != "aircraft":             # how far it came since it set off says how fast it is, so there is no need to wait for that
                tr.moving, tr.still_since = True, None
                tr.vel = d / max(t - tr.off_at + .2, .4)
                tr.p[:2, :2], tr.p[2:, 2:] = r * 1.5, np.eye(2) * 2.0
                s = tr.p[:2, :2] + r
        if far > 16:                        # a jump this unlikely is usually a bad box, so trust it less
            r = r * far / 16
            s = tr.p[:2, :2] + r
        k = tr.p @ h.T @ np.linalg.inv(s)
        step = k @ d
        tr.pos, tr.vel = tr.pos + step[:2], tr.vel + step[2:]
        tr.p = (np.eye(4) - k @ h) @ tr.p
        self._motion(tr, t)

    @staticmethod
    def _sets_off(tr, new, t):
        """Has a still thing started to move? Opposite edges of its box must shift the same way three looks
        running. When something passes in front only one edge moves, so that does not count."""
        if tr.moving or tr.hits < 20:
            tr.off, tr.rest = (0, 0.0, 0.0), None
            return False
        if tr.rest is None:
            tr.rest = tr.box.copy()
        edge = (new - tr.rest) / max(tr.rest[2] - tr.rest[0], tr.rest[3] - tr.rest[1])
        x, y = (np.sign(u) * min(abs(u), abs(v)) if u * v > 0 else 0.0 for u, v in ((edge[0], edge[2]), (edge[1], edge[3])))
        n, x0, y0 = tr.off
        if np.hypot(x, y) < .03:
            tr.off = (0, 0.0, 0.0)
            tr.rest += .05 * (new - tr.rest)
            return False
        before = n
        tr.off = (n + 1 if n and x * x0 + y * y0 > .7 * np.hypot(x, y) * np.hypot(x0, y0) else 1, x, y)
        if tr.off[0] <= before or not before:
            tr.off_at = t
        return tr.off[0] >= 3

    def _motion(self, tr, t):
        """Moving needs both speed and real travel, so box flicker on a parked aircraft is not motion."""
        t0, home = tr.anchor
        travel, limit = float(np.hypot(*(tr.pos - home))), max(.5, 1.5 * tr.sigma)
        if tr.cls == "aircraft":
            limit = max(limit, 1.0)
        fast = tr.speed > self.cfg["moving_speed"]
        if tr.moving:
            if not fast:
                tr.still_since = tr.still_since or t
                if t - tr.still_since > .8:
                    tr.moving, tr.anchor = False, (t, tr.pos.copy())
            else:
                tr.still_since = None
        elif fast and travel > limit:
            tr.moving, tr.still_since = True, None
        elif not fast and t - t0 > 3:
            tr.anchor = (t, .8 * home + .2 * tr.pos)
        if tr.moving and tr.speed > .7:
            want = float(np.arctan2(tr.vel[1], tr.vel[0]))
            turn = (want - tr.heading + np.pi) % (2 * np.pi) - np.pi
            tr.heading = want if not tr.heading_known else tr.heading + .5 * turn
            tr.heading_known = True
        elif not tr.moving and tr.hits > 8:
            tr.vel = tr.vel * .7

    def _compare(self, tr, guess):
        """Does the box fit an aircraft standing there, or a vehicle? Each look adds a little evidence."""
        turns = HEADINGS if not tr.heading_known else np.array([tr.heading])
        best = [min(place(self.pose, tr.box, points_for(c, d), turns, guess, 4)[1].min() for d in sizes) for c, sizes in (("aircraft", AIRCRAFT_SIZES), ("vehicle", VEHICLE_SIZES))]
        gain = np.clip((best[1] - best[0]) / .08, -1.5, 1.5)
        tr.likeness = np.clip(.9 * tr.likeness + (.6 * max(gain, 0), .6 * max(-gain, 0)), 0, 8)

    def _size_up(self, tr, cls, guess):
        """Which size of vehicle is this, and which way does it point? Both at once, because a wrong size makes the
        right heading look bad. The wrong size puts a truck two metres off. A box cut by the frame has no say."""
        box = tr.box if tr.last is None else tr.last
        turns = HEADINGS if not tr.heading_known else tr.heading + NEAR_TURNS
        fits = [place(self.pose, box, points_for(cls, dims), turns, guess, 4)[1] for dims in VEHICLE_SIZES]
        if not self._cut(box):
            tr.sizes = .9 * tr.sizes + np.exp(-(np.array([m.min() for m in fits]) / .06) ** 2 / 2)
            tr.dims = VEHICLE_SIZES[int(np.argmax(tr.sizes))]
        if tr.dims not in VEHICLE_SIZES:
            tr.dims = VEHICLE_SIZES[int(np.argmax(tr.sizes))] if tr.sizes.any() else default_dims(cls)
        miss = fits[VEHICLE_SIZES.index(tr.dims)]
        best = int(miss.argmin())
        if not tr.heading_known:
            tr.heading = float(turns[best])
        elif miss[best] < .1 and miss[best] < miss[len(NEAR_TURNS) // 2] - .02:
            tr.heading += .5 * float(NEAR_TURNS[best])

    def _fit(self, tr, cls, foot, t):
        guess = tr.pos if tr.pos is not None and np.hypot(*(tr.pos - foot)) < 12 else foot + (0, .8)
        if tr.type_code or tr.dims is None:
            tr.dims = default_dims(cls, tr.type_code)
        if (tr.hits < 12 or t - tr.fitted > 2.0) and not (tr.heading_known and cls == "aircraft"):
            tr.fitted = t                   # now and then, look again at what it is and which way it points
            self._compare(tr, guess)
            if cls == "aircraft":
                _, miss = place(self.pose, tr.box, points_for(cls, tr.dims), HEADINGS, guess, 4)
                tr.turns = .8 * tr.turns + np.exp(-(miss / .06) ** 2 / 2)
                tr.heading = float(HEADINGS[int(np.argmax(tr.turns))])
        if cls != "aircraft" and (tr.moving or tr.hits < 12 or tr.fitted == t):
            self._size_up(tr, cls, guess)
        xy, miss = place(self.pose, tr.box, points_for(cls, tr.dims), [tr.heading], guess)
        tr.misfit = float(miss[0])
        return xy[0] if tr.misfit < .6 and np.hypot(*(xy[0] - foot)) < .9 * tr.dims[0] + 2 else foot + (0, .8)
