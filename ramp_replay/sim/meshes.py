"""Procedural meshes for the simulated ramp. Every mesh is an (n, 10) array: position, normal, colour, glow."""
from __future__ import annotations

import numpy as np

WHITE, DARK, GLASS, TYRE, METAL = (.90, .91, .92), (.13, .14, .16), (.10, .14, .19), (.05, .05, .055), (.55, .57, .6)


def _mesh(tri, colour, glow=0.0, normals=None):
    tri = np.asarray(tri, float).reshape(-1, 3, 3)
    if normals is None:
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        normals = np.repeat(n, 3, 0)
    p = tri.reshape(-1, 3)
    return np.column_stack([p, normals, np.tile(colour, (len(p), 1)), np.full(len(p), glow)]).astype("f4")


def move(m, offset=(0, 0, 0), yaw=0.0, pitch=0.0):
    """Pitch about x, then yaw about z (radians), then shift."""
    c, s, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    r = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    out = m.copy()
    out[:, :3] = m[:, :3] @ r.T + offset
    out[:, 3:6] = m[:, 3:6] @ r.T
    return out


def hexa(c, colour, glow=0.0):
    """Solid from 8 corners: bottom ring 0-3 then top ring 4-7, counter-clockwise from above."""
    c = np.asarray(c, float)
    quads = [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return _mesh([c[[a, b, d]] for a, b, e, f in quads for a, b, d in ((a, b, e), (a, e, f))], colour, glow)


def box(size, at=(0, 0, 0), colour=WHITE, glow=0.0, taper=1.0):
    """Box standing on `at`, its top shrunk by `taper`."""
    (w, l, h), (x, y, z) = size, at
    ring = np.array([(-w / 2, -l / 2), (w / 2, -l / 2), (w / 2, l / 2), (-w / 2, l / 2)])
    low, top = np.column_stack([ring, np.zeros(4)]), np.column_stack([ring * taper, np.full(4, h)])
    return hexa(np.vstack([low, top]) + (x, y, z), colour, glow)


def loft(sections, colour, sides=20, square=2.4):
    """Tube along y. sections: (y, centre z, half width, half height[, colour])."""
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    shape = np.column_stack([np.sign(np.cos(a)) * np.abs(np.cos(a)) ** (2 / square), np.sign(np.sin(a)) * np.abs(np.sin(a)) ** (2 / square)])
    rings = [np.column_stack([shape[:, 0] * s[2], np.full(sides, s[0]), shape[:, 1] * s[3] + s[1]]) for s in sections]
    normal = np.column_stack([np.cos(a), np.zeros(sides), np.sin(a)])
    out = []
    for i in range(len(rings) - 1):
        p, q, tint = rings[i], rings[i + 1], sections[i][4] if len(sections[i]) > 4 else colour
        tri, nor = [], []
        for k in range(sides):
            j = (k + 1) % sides
            tri += [p[k], q[k], q[j], p[k], q[j], p[j]]
            nor += [normal[k], normal[k], normal[j], normal[k], normal[j], normal[j]]
        flat = abs(sections[i][0] - sections[i + 1][0]) < 1e-6
        out.append(_mesh(tri, tint, normals=None if flat else np.array(nor)))
    return np.vstack(out)


def wheel(r, width, at):
    a = np.linspace(0, 2 * np.pi, 15)
    ring = np.column_stack([np.zeros(15), np.cos(a) * r, np.sin(a) * r + r])
    l, rr = ring - (width / 2, 0, 0), ring + (width / 2, 0, 0)
    tri = []
    for k in range(14):
        tri += [l[k], rr[k], rr[k + 1], l[k], rr[k + 1], l[k + 1], (-width / 2, 0, r), l[k + 1], l[k], (width / 2, 0, r), rr[k], rr[k + 1]]
    return move(_mesh(tri, TYRE), at)


def ball(r, at, colour, glow=0.0, n=8):
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, n * 2 + 1), np.linspace(0, np.pi, n + 1))
    p = np.stack([np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)], -1)
    tri = [q for i in range(n) for j in range(2 * n) for q in (p[i, j], p[i + 1, j], p[i + 1, j + 1], p[i, j], p[i + 1, j + 1], p[i, j + 1])]
    return _mesh(np.array(tri) * r + at, colour, glow, normals=np.array(tri))


def cone(r, h, at, colour, n=14, top=0.12):
    a = np.linspace(0, 2 * np.pi, n + 1)
    b, t = np.column_stack([np.cos(a) * r, np.sin(a) * r, 0 * a]), np.column_stack([np.cos(a) * r * top, np.sin(a) * r * top, 0 * a + h])
    tri = [q for k in range(n) for q in (b[k], b[k + 1], t[k + 1], b[k], t[k + 1], t[k], t[k], t[k + 1], (0, 0, h))]
    return move(_mesh(tri, colour), at)


def _slab(root, tip, thick, colour):
    """Flying surface between two chords ((x, y_front, y_back, z), ...)."""
    (xr, fr, br, zr), (xt, ft, bt, zt) = root, tip
    ring = [(xr, br, zr), (xt, bt, zt), (xt, ft, zt), (xr, fr, zr)] if xt > xr else [(xt, bt, zt), (xr, br, zr), (xr, fr, zr), (xt, ft, zt)]
    low = np.array(ring) - (0, 0, thick / 2)
    return hexa(np.vstack([low, low + (0, 0, thick)]), colour)


def light_single(high_wing=True, stripe=(.12, .25, .5)):
    """Four-seat trainer, nose toward +y, origin under the middle. About 8.3 m long and 11 m across."""
    nose, tail = 3.35, -4.35
    parts = [loft([
        (nose, 1.15, .18, .18), (nose - .15, 1.15, .42, .38), (nose - 1.2, 1.18, .52, .46, stripe), (nose - 1.45, 1.3, .55, .6, GLASS),
        (nose - 2.1, 1.48, .58, .76, GLASS), (nose - 3.0, 1.48, .58, .76, GLASS), (nose - 3.9, 1.42, .52, .62), (-2.2, 1.35, .3, .36, stripe),
        (tail + .3, 1.42, .09, .16), (tail, 1.45, .03, .08)], WHITE)]
    z = 2.22 if high_wing else 0.85
    for s in (-1, 1):
        parts.append(_slab((s * .4, 1.55, -.05, z), (s * 5.5, 1.42, .25, z + (.08 if high_wing else .42)), .16, WHITE))
        parts.append(_slab((s * .05, -3.35, -4.25, 1.5), (s * 1.7, -3.55, -4.2, 1.5), .07, WHITE))
        if high_wing:
            parts.append(_slab((s * .5, .95, .8, .85), (s * 2.6, .95, .8, 2.16), .05, METAL))
        parts += [wheel(.21, .15, (s * 1.25, -.15, 0)), _slab((s * .4, -.05, -.2, .8), (s * 1.25, -.05, -.2, .25), .06, METAL)]
    fin = np.array([(-.04, -4.45, 1.5), (.04, -4.45, 1.5), (.04, -3.0, 1.5), (-.04, -3.0, 1.5), (-.03, -4.55, 2.68), (.03, -4.55, 2.68), (.03, -4.05, 2.68), (-.03, -4.05, 2.68)])
    parts += [hexa(fin, stripe), wheel(.18, .13, (0, 2.45, 0)), box((.07, .07, .7), (0, 2.5, .25), METAL), cone(.14, .01, (0, nose, 1.15), DARK)]
    return np.vstack(parts)


def propeller(angle):
    """Two blades at a given angle, on the nose of `light_single`."""
    b = box((.13, .03, .92), (0, 0, 0), DARK, taper=.7)
    blades = np.vstack([b, move(b, pitch=np.pi)])
    c, s = np.cos(angle), np.sin(angle)
    r = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    blades[:, :3] = blades[:, :3] @ r.T + (0, 3.42, 1.15)
    blades[:, 3:6] = blades[:, 3:6] @ r.T
    return blades


def pickup(colour=(.86, .87, .88)):
    """Service pickup, 5.4 m long, nose toward +y."""
    parts = [box((1.9, 5.4, .62), (0, 0, .42), colour), box((1.78, 2.0, .68), (0, .45, 1.04), GLASS, taper=.84), box((1.52, 1.55, .05), (0, .45, 1.72), colour),
             box((1.6, 1.9, .04), (0, -1.6, 1.05), DARK), box((1.7, .08, .18), (0, 2.68, .55), DARK),
             box((.3, .06, .14), (.68, 2.71, .78), (.95, .95, .85)), box((.3, .06, .14), (-.68, 2.71, .78), (.95, .95, .85)),
             box((.22, .05, .2), (.8, -2.71, .72), (.6, .05, .05)), box((.22, .05, .2), (-.8, -2.71, .72), (.6, .05, .05))]
    parts += [wheel(.37, .24, (x, y, 0)) for x in (-.86, .86) for y in (-1.7, 1.7)]
    return np.vstack(parts)


def fuel_truck():
    """Small avgas truck, 7 m long, nose toward +y."""
    parts = [box((2.1, 7.0, .35), (0, 0, .5), DARK), box((2.1, 1.7, 1.0), (0, 2.6, .8), WHITE), box((2.0, 1.45, .75), (0, 2.5, 1.8), GLASS, taper=.88),
             box((1.8, 1.25, .06), (0, 2.5, 2.55), WHITE), loft([(-3.3, 1.65, .05, .05), (-3.3, 1.65, 1.0, .78), (1.5, 1.65, 1.0, .78), (1.5, 1.65, .05, .05)], WHITE),
             box((2.06, 4.2, .2), (0, -.9, 1.5), (.75, .12, .1)), box((1.9, .08, .25), (0, 3.48, .6), DARK)]
    parts += [wheel(.45, .3, (x, y, 0)) for x in (-.9, .9) for y in (-2.1, 2.35)]
    return np.vstack(parts)


def person(stride=0.0, vest=(.80, .95, .15), trousers=(.12, .15, .25)):
    """Standing 1.76 m person facing +y. `stride` swings the legs and arms, in radians."""
    parts = [box((.42, .25, .58), (0, 0, .86), vest, taper=1.06), ball(.115, (0, .01, 1.62), (.72, .53, .42)), box((.24, .25, .07), (0, 0, 1.68), DARK, taper=.7)]
    for s in (-1, 1):
        leg = move(box((.16, .18, .88), (0, 0, -.88), trousers), pitch=s * stride)
        arm = move(box((.10, .12, .58), (0, 0, -.58), vest), pitch=-s * stride * .8)
        parts += [move(leg, (s * .11, 0, .88)), move(arm, (s * .28, 0, 1.42))]
    return np.vstack(parts)


def traffic_cone():
    return np.vstack([box((.36, .36, .03), colour=(.1, .1, .1)), cone(.14, .7, (0, 0, .03), (.95, .3, .06)), cone(.098, .14, (0, 0, .33), (.95, .95, .95), top=.72)])


def chock():
    return np.vstack([box((.5, .16, .15), (0, s * .32, 0), (.95, .75, .05), taper=.55) for s in (-1, 1)])


def hangar(w, l, h, colour=(.63, .67, .70)):
    parts = [box((w, l, h), colour=colour), box((w * 1.02, l * 1.02, h * .12), (0, 0, h), (.42, .46, .5), taper=.9)]
    parts += [box((w * .26, .2, h * .78), (w * k, -l / 2 - .1, 0), (.48, .53, .57)) for k in (-.3, 0, .3)]
    return np.vstack(parts)
