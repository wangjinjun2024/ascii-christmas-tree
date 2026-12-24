"""ASCII Christmas Tree — 3D point-cloud ASCII renderer (high-fidelity edition).

Supports:
  - Pygame window mode (when `pygame` is installed)
  - Automatic ANSI 24-bit true-color terminal mode (when `pygame` is absent)
  - Headless verification mode: `python christmas_tree.py --check`
  - PIL bloom preview export: `python christmas_tree.py --render-png <dir>`
"""

from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass, field

import numpy as np

# window & cell metrics
TITLE = "ASCII Christmas Tree"
CW, CH, FONT_PX = 9, 14, 15
CELL = CH / CW
TAU = 2.0 * math.pi

# world bounds
GROUND = -1.35
Y0 = -1.05
Y1 = 1.50

# animation timeline (seconds)
T_GROW = (1.0, 5.8)
T_GARLAND = (5.5, 7.6)
T_BALLS = (7.2, 8.8)
T_LIGHTS = (8.5, 10.2)
T_GIFTS = (9.8, 11.4)
T_STAR = 11.5
T_MSG = 13.0

# camera framing (clean gap above MERRY CHRISTMAS + full star clearance)
CAM_Z = 4.30
CAM_Y = -0.02
DEFAULT_PITCH = 0.16
FOV_SCALE = 0.92
CY_FRAC = 0.43

# vibrant palette (RGB 0..1)
TRUNK_DARK = np.array([0.42, 0.23, 0.11], dtype=np.float32)
TRUNK_LIGHT = np.array([0.62, 0.35, 0.17], dtype=np.float32)
NEEDLE_DARK = np.array([0.10, 0.48, 0.17], dtype=np.float32)
NEEDLE_LIGHT = np.array([0.24, 0.86, 0.30], dtype=np.float32)
GOLD = np.array([1.00, 0.86, 0.24], dtype=np.float32)
BAUBLE_GOLD = np.array([1.00, 0.80, 0.18], dtype=np.float32)
RED = np.array([1.00, 0.14, 0.16], dtype=np.float32)
BLUE = np.array([0.18, 0.44, 1.00], dtype=np.float32)
SILVER = np.array([0.94, 0.97, 1.00], dtype=np.float32)
GREEN_BOX = np.array([0.14, 0.84, 0.32], dtype=np.float32)
WARM = np.array([1.00, 0.84, 0.32], dtype=np.float32)
WHITE_WARM = np.array([1.00, 0.96, 0.86], dtype=np.float32)
SNOW_COL = np.array([0.78, 0.86, 0.98], dtype=np.float32)
GROUND_COL = np.array([0.44, 0.54, 0.70], dtype=np.float32)
BG_RGB = (7, 10, 16)

# part kinds
TRUNK = 0
NEEDLE = 1
TINSEL = 2
BALL = 3
LIGHT = 4
GIFT = 5

# rich varied ASCII luminance ramp for 3D tree geometry
TREE_RAMP = ":-~=+*oxvV%0O&WXN#@"
TREE_RAMP_CODES = np.frombuffer(TREE_RAMP.encode("ascii"), dtype=np.uint8)
MESSAGE = "M E R R Y   C H R I S T M A S"

# dual directional lighting (key + subtle front-right fill for crisp 3D depth)
_LDIR = np.array([0.42, 0.68, -0.60], dtype=np.float32)
LIGHT_DIR = _LDIR / np.linalg.norm(_LDIR)
_FDIR = np.array([-0.45, 0.20, -0.87], dtype=np.float32)
FILL_DIR = _FDIR / np.linalg.norm(_FDIR)


def envelope(y):
    u = np.clip((y - Y0) / (Y1 - Y0), 0.0, 1.0)
    return 1.22 * (1.0 - u) ** 0.88 + 0.03 * (1.0 - u)


def grow_time(y):
    return T_GROW[0] + (T_GROW[1] - T_GROW[0]) * np.clip(
        (y - GROUND) / (Y1 - GROUND), 0.0, 1.0
    )


def fib_sphere(n: int) -> np.ndarray:
    i = np.arange(n, dtype=np.float32)
    z = 1.0 - 2.0 * (i + 0.5) / n
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = i * 2.399963229728653
    return np.stack([r * np.cos(phi), z, r * np.sin(phi)], axis=1).astype(np.float32)


def in_poly(px: np.ndarray, py: np.ndarray, poly: np.ndarray) -> np.ndarray:
    res = np.zeros(px.shape, dtype=bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i - 1) % n]
        cond = ((y1 > py) != (y2 > py)) & (
            px < (x2 - x1) * (py - y1) / ((y2 - y1) + 1e-12) + x1
        )
        res ^= cond
    return res


@dataclass
class Parts:
    pts: list = field(default_factory=list)
    nrm: list = field(default_factory=list)
    col: list = field(default_factory=list)
    kind: list = field(default_factory=list)
    t0: list = field(default_factory=list)
    phase: list = field(default_factory=list)
    centre: list = field(default_factory=list)
    pop: list = field(default_factory=list)

    def add(
        self,
        pts,
        nrm,
        col,
        kind: int,
        t0,
        phase=0.0,
        centre=None,
        pop: bool = False,
    ):
        p = np.asarray(pts, dtype=np.float32).reshape(-1, 3)
        m = p.shape[0]
        if m == 0:
            return
        n = np.asarray(nrm, dtype=np.float32)
        if n.ndim == 1:
            n = np.broadcast_to(n, (m, 3)).copy()
        norm_len = np.linalg.norm(n, axis=1, keepdims=True)
        n = n / np.maximum(norm_len, 1e-6)

        c = np.asarray(col, dtype=np.float32)
        if c.ndim == 1:
            c = np.broadcast_to(c, (m, 3)).copy()

        t_arr = np.broadcast_to(np.asarray(t0, dtype=np.float32), (m,)).copy()
        ph_arr = np.broadcast_to(np.asarray(phase, dtype=np.float32), (m,)).copy()
        if centre is None:
            cen = p.copy()
        else:
            cen = np.broadcast_to(np.asarray(centre, dtype=np.float32), (m, 3)).copy()

        self.pts.append(p)
        self.nrm.append(n)
        self.col.append(c)
        self.kind.append(np.full(m, kind, dtype=np.uint8))
        self.t0.append(t_arr)
        self.phase.append(ph_arr)
        self.centre.append(cen)
        self.pop.append(np.full(m, pop, dtype=bool))

    def pack(self) -> dict:
        return {
            "pts": np.concatenate(self.pts, axis=0),
            "nrm": np.concatenate(self.nrm, axis=0),
            "col": np.concatenate(self.col, axis=0),
            "kind": np.concatenate(self.kind, axis=0),
            "t0": np.concatenate(self.t0, axis=0),
            "phase": np.concatenate(self.phase, axis=0),
            "centre": np.concatenate(self.centre, axis=0),
            "pop": np.concatenate(self.pop, axis=0),
        }


def build():
    rng = np.random.default_rng(7)
    q = Parts()
    tips = []

    # 1. trunk
    n_trunk = 1400
    ty = rng.uniform(GROUND, Y0 + 0.45, n_trunk)
    tu = (ty - GROUND) / (Y0 + 0.45 - GROUND)
    tr = 0.145 * (1.0 - tu) + 0.068 * tu
    ta = rng.uniform(0.0, TAU, n_trunk)
    tpts = np.stack([tr * np.cos(ta), ty, tr * np.sin(ta)], axis=1)
    tnrm = np.stack([np.cos(ta), np.zeros(n_trunk), np.sin(ta)], axis=1)
    shade = rng.uniform(0.0, 1.0, (n_trunk, 1))
    tcol = TRUNK_DARK * (1.0 - shade) + TRUNK_LIGHT * shade
    q.add(tpts, tnrm, tcol, TRUNK, grow_time(ty))

    # 2. needles: 24 dense whorls of drooping spruce branches with upward tip curl
    for i, y in enumerate(np.linspace(Y0 + 0.02, Y1 - 0.06, 24)):
        u = (y - Y0) / (Y1 - Y0)
        R = float(envelope(y)) + 0.02
        nb = int(6 + 12 * (1.0 - u))
        for b in range(nb):
            a = TAU * (b + 0.5 * rng.random()) / nb + i * 0.77
            L = R * rng.uniform(0.84, 1.04)
            n = int(38 + 340 * L)
            s = rng.random(n) ** 0.62
            d = np.array([math.cos(a), 0.0, math.sin(a)], dtype=np.float32)
            perp = np.array([-math.sin(a), 0.0, math.cos(a)], dtype=np.float32)

            droop = -0.18 * L * (s ** 1.6) + 0.06 * L * (s ** 3.0)
            spread = 0.058 * (1.0 - 0.42 * s) + 0.016 * (1.0 - u)
            ox = rng.normal(0.0, spread, n)
            oy = rng.normal(0.0, spread * 0.72, n)
            oz = rng.normal(0.0, 0.02, n)

            pts = (
                (L * s + oz)[:, None] * d[None, :]
                + ox[:, None] * perp[None, :]
                + np.stack([np.zeros(n), y + droop + oy, np.zeros(n)], axis=1)
            )
            nrm = (
                d[None, :] * 0.68
                + np.array([0.0, 0.56, 0.0], dtype=np.float32)[None, :]
                + perp[None, :] * rng.normal(0.0, 0.25, n)[:, None]
                + np.array([0.0, 0.16, 0.0], dtype=np.float32)[None, :] * s[:, None]
            )
            mix = np.clip(s * 0.85 + rng.uniform(-0.08, 0.24, n), 0.0, 1.0)[:, None]
            col = NEEDLE_DARK * (1.0 - mix) + NEEDLE_LIGHT * mix
            col = np.clip(col * (0.82 + 0.30 * u), 0.0, 1.0)
            q.add(pts, nrm, col, NEEDLE, grow_time(pts[:, 1]), phase=rng.random(n) * TAU)

            # outer branch tip pushed outward (+0.04) so fairy lights sit proud of needles
            tip = d * (L + 0.04) + np.array(
                [0.0, y - 0.18 * L + 0.06 * L, 0.0], dtype=np.float32
            )
            tips.append(tip)

    # 3. spiral garland (proud of needles at envelope + 0.11)
    u = np.linspace(0.0, 1.0, 1100, dtype=np.float32)
    gy = Y0 + 0.08 + u * (Y1 - Y0 - 0.24)
    ag = u * 5.2 * TAU
    gr = envelope(gy) + 0.11 + 0.015 * np.sin(u * 26.0 * TAU)
    sag = -0.022 * np.abs(np.sin(u * 13.0 * TAU))
    line = np.stack([gr * np.cos(ag), gy + sag, gr * np.sin(ag)], axis=1)
    t_garland = T_GARLAND[0] + u * (T_GARLAND[1] - T_GARLAND[0])
    for _ in range(4):
        nrm = np.stack(
            [np.cos(ag), np.full_like(u, 0.3), np.sin(ag)], axis=1
        ) + 0.6 * rng.normal(0.0, 0.22, line.shape)
        jitter = rng.normal(0.0, 0.015, line.shape)
        q.add(
            line + jitter,
            nrm,
            GOLD,
            TINSEL,
            t_garland,
            phase=rng.random(line.shape[0]) * TAU,
        )

    # 4. baubles: 34 glossy red and gold spheres sitting proud of foliage
    sphere = fib_sphere(200)
    for k in range(34):
        uu = (k + rng.random()) / 34.0
        by = Y0 + 0.08 + uu * (Y1 - Y0 - 0.38)
        ba = k * 2.39996 + rng.random() * 0.4
        c = np.array([math.cos(ba), 0.0, math.sin(ba)], dtype=np.float32) * (
            float(envelope(by)) + 0.085
        ) + np.array([0.0, by - 0.03, 0.0], dtype=np.float32)
        rad = 0.072 + 0.038 * (1.0 - uu)
        col = RED if k % 2 == 0 else BAUBLE_GOLD
        bt0 = T_BALLS[0] + rng.random() * (T_BALLS[1] - T_BALLS[0])
        q.add(
            c + sphere * rad,
            sphere,
            col,
            BALL,
            bt0,
            phase=rng.random() * TAU,
            centre=c,
            pop=True,
        )

    # 5. fairy lights on exterior branch tips (170 bulbs)
    tips_arr = np.array(tips, dtype=np.float32)
    n_lights = min(170, len(tips_arr))
    pick = rng.choice(len(tips_arr), n_lights, replace=False)
    bulb = fib_sphere(24)
    light_pos = tips_arr[pick]
    light_t0 = T_LIGHTS[0] + rng.random(n_lights) * (T_LIGHTS[1] - T_LIGHTS[0])
    light_phase = rng.random(n_lights).astype(np.float32) * TAU
    for c, lt0, lph in zip(light_pos, light_t0, light_phase):
        col = WARM if rng.random() < 0.8 else WHITE_WARM
        q.add(
            c + bulb * 0.036,
            bulb,
            col,
            LIGHT,
            lt0,
            centre=c,
            phase=float(lph),
        )

    # 6. presents: 6 compact 3D boxes with offset crossed ribbon (no z-fighting!) and bow
    gifts = [
        (0.3, 1.12, 0.29, 0.23, 0.27, 0.4, RED, GOLD),
        (1.5, 1.18, 0.25, 0.29, 0.25, 0.2, BLUE, SILVER),
        (2.6, 1.10, 0.33, 0.18, 0.25, 1.0, GOLD, RED),
        (3.7, 1.18, 0.23, 0.31, 0.23, 0.5, RED, SILVER),
        (4.7, 1.12, 0.29, 0.21, 0.29, 0.1, GREEN_BOX, RED),
        (5.6, 1.22, 0.25, 0.23, 0.25, 0.7, RED, GOLD),
    ]
    loop = fib_sphere(90)
    face_nrm = np.array(
        [[0, 1, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float32
    )
    for g, (a, dist, w, h, d, rot, body, rib) in enumerate(gifts):
        areas = np.array([w * d, h * d, h * d, h * w, h * w], dtype=np.float32)
        m = int(6800 * float(areas.sum()))
        face = rng.choice(5, m, p=areas / areas.sum())
        fa = rng.random(m) - 0.5
        fb = rng.random(m) - 0.5
        lx = np.select(
            [face == 0, face == 1, face == 2],
            [fa * w, np.full(m, 0.5 * w), np.full(m, -0.5 * w)],
            default=fa * w,
        )
        ly = np.select(
            [face == 0],
            [np.full(m, h)],
            default=(fb + 0.5) * h,
        )
        lz = np.select(
            [face == 0, face == 3, face == 4],
            [fb * d, np.full(m, 0.5 * d), np.full(m, -0.5 * d)],
            default=fa * d,
        )
        is_rib = (np.abs(lx) < 0.028) | (np.abs(lz) < 0.028)
        cols = np.where(is_rib[:, None], rib[None, :], body[None, :])
        local_nrm = face_nrm[face]
        local_pts = np.stack([lx, ly, lz], axis=1) + np.where(
            is_rib[:, None], local_nrm * 0.008, 0.0
        )

        # crossed bow on top
        bow_pts = []
        bow_nrm = []
        for sgn in (-1.0, 1.0):
            lp = loop * np.array([0.056, 0.026, 0.023], dtype=np.float32)
            lp += np.array([sgn * 0.048, h + 0.026, 0.0], dtype=np.float32)
            bow_pts.append(lp)
            bow_nrm.append(loop)
            lp2 = loop * np.array([0.023, 0.026, 0.056], dtype=np.float32)
            lp2 += np.array([0.0, h + 0.026, sgn * 0.048], dtype=np.float32)
            bow_pts.append(lp2)
            bow_nrm.append(loop)
        bow_pts = np.concatenate(bow_pts, axis=0)
        bow_nrm = np.concatenate(bow_nrm, axis=0)
        bow_col = np.broadcast_to(rib, bow_pts.shape).copy()

        all_pts = np.concatenate([local_pts, bow_pts], axis=0)
        all_nrm = np.concatenate([local_nrm, bow_nrm], axis=0)
        all_col = np.concatenate([cols, bow_col], axis=0)

        cr, sr = math.cos(rot), math.sin(rot)
        rmat = np.array([[cr, 0.0, -sr], [0.0, 1.0, 0.0], [sr, 0.0, cr]], dtype=np.float32)
        origin = np.array(
            [math.cos(a) * dist, GROUND, math.sin(a) * dist], dtype=np.float32
        )
        world_pts = all_pts @ rmat.T + origin
        world_nrm = all_nrm @ rmat.T
        gt0 = T_GIFTS[0] + (g / max(1, len(gifts) - 1)) * (T_GIFTS[1] - T_GIFTS[0])
        q.add(
            world_pts,
            world_nrm,
            all_col,
            GIFT,
            gt0,
            centre=origin + np.array([0.0, h * 0.5, 0.0], dtype=np.float32),
            pop=True,
        )

    packed = q.pack()

    # precompute nearest fairy light radiance for each needle point (warm interior glow!)
    n_total = len(packed["pts"])
    near_idx = np.full(n_total, -1, dtype=np.int16)
    near_w = np.zeros(n_total, dtype=np.float32)
    needle_idx = np.flatnonzero(packed["kind"] == NEEDLE)
    npts = packed["pts"][needle_idx]
    # vectorized chunked nearest-neighbor against 170 light positions
    chunk = 4096
    max_d2 = 0.42 * 0.42
    for start in range(0, len(needle_idx), chunk):
        end = min(len(needle_idx), start + chunk)
        diff = npts[start:end, None, :] - light_pos[None, :, :]
        d2 = np.sum(diff * diff, axis=2)
        best = np.argmin(d2, axis=1)
        best_d2 = d2[np.arange(end - start), best]
        hit = best_d2 < max_d2
        gidx = needle_idx[start:end]
        near_idx[gidx[hit]] = best[hit].astype(np.int16)
        w = (1.0 - np.sqrt(best_d2[hit]) / 0.42) ** 1.45
        near_w[gidx[hit]] = w.astype(np.float32)

    packed["near_light_idx"] = near_idx
    packed["near_light_w"] = near_w

    # richer background sky stars (320) & falling snow (140)
    sky_rng = np.random.default_rng(42)
    n_stars = 320
    bg_stars = {
        "u": sky_rng.random(n_stars).astype(np.float32),
        "v": (sky_rng.random(n_stars) * 0.72).astype(np.float32),
        "phase": (sky_rng.random(n_stars) * TAU).astype(np.float32),
        "kind": sky_rng.choice([0, 1, 2], n_stars, p=[0.42, 0.36, 0.22]),
    }

    n_snow = 140
    snow = {
        "u": sky_rng.random(n_snow).astype(np.float32),
        "v": sky_rng.random(n_snow).astype(np.float32),
        "speed": sky_rng.uniform(0.032, 0.090, n_snow).astype(np.float32),
        "sway": sky_rng.uniform(0.008, 0.025, n_snow).astype(np.float32),
        "phase": (sky_rng.random(n_snow) * TAU).astype(np.float32),
        "big": sky_rng.random(n_snow) < 0.30,
    }

    return packed, light_t0, light_phase, bg_stars, snow


def project(
    pts: np.ndarray,
    cols: int,
    rows: int,
    aspect: float,
    rot: float = 0.0,
    pitch: float = DEFAULT_PITCH,
):
    cr, sr = math.cos(rot), math.sin(rot)
    cp, sp = math.cos(pitch), math.sin(pitch)
    fov = rows * FOV_SCALE

    x = pts[..., 0]
    y = pts[..., 1] - CAM_Y
    z = pts[..., 2]

    rx = x * cr + z * sr
    rz = -x * sr + z * cr
    ry = y * cp - rz * sp
    rz2 = y * sp + rz * cp + CAM_Z

    valid = rz2 > 0.35
    inv = np.where(valid, 1.0 / np.maximum(rz2, 0.35), 0.0)
    sx = cols * 0.5 + (rx * fov * inv) * aspect
    sy = rows * CY_FRAC - (ry * fov * inv)
    return sx, sy, rz2


def put(char: np.ndarray, col: np.ndarray, r: int, c: int, ch_code: int, tint, power: float):
    rows, cols = char.shape
    if 0 <= r < rows and 0 <= c < cols:
        char[r, c] = ch_code
        col[r, c] = np.clip(np.asarray(tint, dtype=np.float32) * power, 0.0, 1.0)


def star(
    char: np.ndarray,
    col: np.ndarray,
    cx: float,
    cy: float,
    size: float,
    t: float,
    power: float,
    cell: float,
    flash: float = 0.0,
):
    gold = GOLD
    tint = gold + (1.0 - gold) * flash
    power = power * (1.0 + 1.45 * flash)
    # Screen coordinates (y down): 0°='-', 45°='\', 90°='|', 135°='/'
    ray_glyphs = (ord("-"), ord("\\"), ord("|"), ord("/"))

    for k in range(8):
        ang = k * TAU / 8.0 + 0.08 * math.sin(t * 0.7)
        reach = (
            size
            * (2.1 + 0.45 * math.sin(t * 3.0 + k * 1.3))
            * (1.0 if k % 2 == 0 else 0.58)
            * (1.0 + 0.70 * flash)
        )
        # Keep downward rays shorter so they don't cut into the upper foliage
        if math.sin(ang) > 0.25:
            reach *= 0.42
        idx = int(round((math.degrees(ang) % 180.0) / 45.0)) % 4
        ch = ray_glyphs[idx]
        s = size * 1.05
        while s <= reach:
            fade = max(0.28, 1.0 - (s - size * 1.05) / max(0.1, reach))
            x = int(round(cx + math.cos(ang) * s * cell))
            y = int(round(cy + math.sin(ang) * s))
            put(char, col, y, x, ch, tint, power * (0.48 + 0.52 * fade))
            s += 0.5

    # filled 5-pointed star polygon
    verts = []
    for i in range(10):
        r = size * (1.08 if i % 2 == 0 else 0.45)
        a = -math.pi / 2.0 + i * TAU / 10.0 + 0.04 * math.sin(t * 0.7)
        verts.append((cx + math.cos(a) * r * cell, cy + math.sin(a) * r))
    poly = np.array(verts, dtype=np.float32)

    rows, cols = char.shape
    x0 = max(0, int(math.floor(poly[:, 0].min())))
    x1 = min(cols - 1, int(math.ceil(poly[:, 0].max())))
    y0 = max(0, int(math.floor(poly[:, 1].min())))
    y1 = min(rows - 1, int(math.ceil(poly[:, 1].max())))
    if x0 <= x1 and y0 <= y1:
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        mask = in_poly(gx.astype(np.float32), gy.astype(np.float32), poly)
        dist = np.hypot((gx - cx) / max(1e-3, cell), gy - cy) / max(1e-3, size)
        bright = np.clip(1.18 - 0.30 * dist, 0.55, 1.28) * power
        for ly, lx, b in zip(gy[mask], gx[mask], bright[mask]):
            ch = ord("@") if b > 1.05 else ord("#") if b > 0.72 else ord("*")
            put(char, col, int(ly), int(lx), ch, tint, float(b))


def render_frame(
    scene: dict,
    light_t0: np.ndarray,
    light_phase: np.ndarray,
    bg_stars: dict,
    snow: dict,
    t: float,
    cols: int,
    rows: int,
    yaw_offset: float = 0.0,
    pitch: float = DEFAULT_PITCH,
):
    char = np.zeros((rows, cols), dtype=np.uint8)
    col = np.zeros((rows, cols, 3), dtype=np.float32)
    zbuf = np.full((rows, cols), 1e9, dtype=np.float32)

    rot = t * 0.324 + yaw_offset
    cp, sp = math.cos(pitch), math.sin(pitch)
    fov = rows * FOV_SCALE
    half_cols = cols * 0.5
    half_rows = rows * CY_FRAC

    # 1. twinkling sky stars
    for u, v, ph, kd in zip(
        bg_stars["u"], bg_stars["v"], bg_stars["phase"], bg_stars["kind"]
    ):
        r = int(v * rows)
        c = int(u * cols)
        if 0 <= r < rows and 0 <= c < cols:
            tw = 0.35 + 0.65 * (0.5 + 0.5 * math.sin(t * 2.1 + float(ph)))
            ch = ord("+") if kd == 0 and tw > 0.60 else ord("*") if kd == 2 and tw > 0.76 else ord(".")
            put(char, col, r, c, ch, SNOW_COL, tw * 0.78)

    # 2. per-cell raycast perspective snowy ground (zero gaps down to bottom edge!)
    dy_w = GROUND - CAM_Y
    grow_k = float(np.clip((t - T_GROW[0]) / 2.2, 0.0, 1.0))
    lights_k = float(np.clip((t - T_LIGHTS[0]) / 1.8, 0.0, 1.0))

    rr, cc = np.meshgrid(np.arange(rows, dtype=np.float32), np.arange(cols, dtype=np.float32), indexing="ij")
    dx = (cc - half_cols) / (fov * CELL)
    dy = (half_rows - rr) / fov
    denom = dy * cp + sp
    # raycast against y = GROUND below horizon
    valid_g = denom < -0.008
    safe_denom = np.where(valid_g, denom, -1.0)
    z_world = (dy_w * (cp - dy * sp) - dy * CAM_Z) / safe_denom
    rz_g = dy_w * sp + z_world * cp + CAM_Z
    x_world = dx * rz_g
    gmask = valid_g & (rz_g > 0.4) & (rz_g < 22.0)

    if np.any(gmask):
        xw = x_world[gmask]
        zw = z_world[gmask]
        rzm = rz_g[gmask]
        ri = rr[gmask].astype(np.int32)
        ci = cc[gmask].astype(np.int32)

        # smooth snowdrift wave texture + deterministic sparkle hash
        wave = 0.5 + 0.5 * np.sin(xw * 1.9 + zw * 0.7) * np.cos(zw * 1.4 - xw * 0.6)
        h = np.sin(ri * 127.1 + ci * 311.7) * 43758.5453
        h = h - np.floor(h)
        keep = h < (0.86 - 0.18 * np.clip(rzm / 20.0, 0.0, 1.0))

        dist_xz = np.hypot(xw, zw)
        # dark ambient occlusion under tree + warm golden bounce light when lights turn on
        ao = 1.0 - 0.42 * grow_k * np.clip(1.0 - dist_xz / 1.35, 0.0, 1.0)
        bounce = lights_k * 0.24 * np.clip(1.0 - dist_xz / 1.85, 0.0, 1.0) ** 1.6

        dist_fade = np.clip(1.35 / (rzm * 0.30 + 0.9), 0.12, 0.56)
        lum_g = dist_fade * (0.65 + 0.55 * wave) * ao

        # glyph selection for rich perspective snow floor
        g_code = np.where(
            (wave > 0.80) & (rzm < 5.5),
            ord("="),
            np.where(
                (wave > 0.52) & (rzm < 8.5),
                ord("-"),
                np.where(h < 0.38, ord(":"), ord(".")),
            ),
        ).astype(np.uint8)

        base_c = (
            GROUND_COL[None, :] * lum_g[:, None]
            + WARM[None, :] * (bounce * (0.8 + 0.2 * wave))[:, None]
        )
        base_c = np.clip(base_c, 0.0, 1.0)

        for r_i, c_i, cd, rgb_v in zip(ri[keep], ci[keep], g_code[keep], base_c[keep]):
            if char[r_i, c_i] == 0:
                char[r_i, c_i] = cd
                col[r_i, c_i] = rgb_v

    # 3. 3D scene points (strict z-buffer!)
    pts = scene["pts"]
    nrm = scene["nrm"]
    base_col = scene["col"]
    kind = scene["kind"]
    t0 = scene["t0"]
    phase = scene["phase"]
    centre = scene["centre"]
    pop = scene["pop"]
    near_idx = scene["near_light_idx"]
    near_w = scene["near_light_w"]

    vis = t >= t0
    if np.any(vis):
        vp = pts[vis].copy()
        vn = nrm[vis]
        vc = base_col[vis].copy()
        vk = kind[vis]
        vt0 = t0[vis]
        vph = phase[vis]
        vcen = centre[vis]
        vpop = pop[vis]
        vni = near_idx[vis]
        vnw = near_w[vis]
        age = t - vt0

        # pop-in animation for baubles and gifts
        pmask = vpop & (age < 0.35)
        if np.any(pmask):
            s = np.clip(age[pmask] / 0.28, 0.05, 1.0)
            s = 1.0 - (1.0 - s) ** 3
            vp[pmask] = vcen[pmask] + (vp[pmask] - vcen[pmask]) * s[:, None]

        # rotate normals for dual directional lighting
        cr, sr = math.cos(rot), math.sin(rot)
        rnx = vn[:, 0] * cr + vn[:, 2] * sr
        rnz = -vn[:, 0] * sr + vn[:, 2] * cr
        rny = vn[:, 1] * cp - rnz * sp
        rnz2 = vn[:, 1] * sp + rnz * cp
        rn = np.stack([rnx, rny, rnz2], axis=1)

        ndotl = np.clip(rn @ LIGHT_DIR, 0.0, 1.0)
        ndotf = np.clip(rn @ FILL_DIR, 0.0, 1.0)
        shade = 0.26 + 0.66 * ndotl + 0.20 * ndotf
        # stronger face separation on gift boxes for unmistakable 3D cube depth
        gift_shade = 0.22 + 0.76 * ndotl + 0.10 * ndotf
        lum = np.where(vk == GIFT, gift_shade, shade)

        # warm golden radiance cast from nearest fairy light onto surrounding needles
        has_light = (vni >= 0) & (vk == NEEDLE)
        if np.any(has_light):
            li = vni[has_light]
            lon = t >= light_t0[li]
            if np.any(lon):
                tw = 0.68 + 0.32 * np.sin(t * 3.8 + light_phase[li])
                glow_amt = vnw[has_light] * tw * 0.72 * lon.astype(np.float32)
                idx_h = np.flatnonzero(has_light)
                vc[idx_h] = np.clip(vc[idx_h] + WARM[None, :] * glow_amt[:, None] * 0.78, 0.0, 1.0)
                lum[idx_h] = lum[idx_h] + glow_amt * 0.38

        # glossy white-tinted Phong specular highlight on baubles
        is_ball = vk == BALL
        if np.any(is_ball):
            spec = np.clip(ndotl[is_ball], 0.0, 1.0) ** 9 * 1.15
            vc[is_ball] = vc[is_ball] + (1.0 - vc[is_ball]) * np.clip(spec * 0.70, 0.0, 0.88)[:, None]
            lum[is_ball] = lum[is_ball] + spec * 0.65

        # twinkle for tinsel and fairy lights
        is_tinsel = vk == TINSEL
        is_light = vk == LIGHT
        lum = np.where(is_tinsel, 0.58 + 0.52 * (0.5 + 0.5 * np.sin(t * 4.4 + vph)), lum)
        lum = np.where(is_light, 0.85 + 0.38 * np.sin(t * 3.8 + vph), lum)

        # bright white growth / pop flash
        flash = np.where(
            ((vk == NEEDLE) | (vk == TRUNK) | (vk == GIFT) | (vk == BALL)) & (age < 0.32),
            np.clip(1.0 - age / 0.32, 0.0, 1.0) ** 2,
            0.0,
        )
        vc = vc * (1.0 - flash[:, None]) + flash[:, None]
        lum = np.clip(lum + flash * 0.90, 0.0, 1.35)

        sx, sy, sz = project(vp, cols, rows, CELL, rot=rot, pitch=pitch)
        sc = np.rint(sx).astype(np.int32)
        sr_i = np.rint(sy).astype(np.int32)
        ok = (sr_i >= 0) & (sr_i < rows) & (sc >= 0) & (sc < cols) & (sz > 0.35)

        idx = np.flatnonzero(ok)
        # strict depth order: nearer points overwrite farther ones
        order = idx[np.argsort(-sz[idx])]
        for i in order:
            r = int(sr_i[i])
            c = int(sc[i])
            z = float(sz[i])
            if z < zbuf[r, c]:
                zbuf[r, c] = z
                lv = float(lum[i])
                norm_l = np.clip((lv - 0.16) / 1.15, 0.0, 1.0)
                ri_ch = int(norm_l * (len(TREE_RAMP_CODES) - 1))
                char[r, c] = TREE_RAMP_CODES[ri_ch]
                col[r, c] = np.clip(vc[i] * (0.28 + 0.84 * lv), 0.0, 1.0)

    # 4. falling snowflakes
    for u, v, spd, sw, ph, big in zip(
        snow["u"], snow["v"], snow["speed"], snow["sway"], snow["phase"], snow["big"]
    ):
        fx = (float(u) + math.sin(t * 0.9 + float(ph)) * float(sw)) % 1.0
        fy = (float(v) + t * float(spd)) % 1.0
        r = int(fy * rows)
        c = int(fx * cols)
        if 0 <= r < rows and 0 <= c < cols and zbuf[r, c] > 1e8:
            put(char, col, r, c, ord("*") if big else ord("+"), SNOW_COL, 0.88 if big else 0.58)

    # 5. star topper (lifted cleanly above cone apex)
    if t >= T_STAR:
        on = float(np.clip((t - T_STAR) / 0.45, 0.0, 1.0))
        flash = float(np.clip(1.0 - (t - T_STAR) / 1.0, 0.0, 1.0) ** 2)
        tx, ty, _ = project(
            np.array([0.0, Y1 + 0.20, 0.0], dtype=np.float32),
            cols,
            rows,
            CELL,
            rot=rot,
            pitch=pitch,
        )
        star(
            char,
            col,
            float(tx),
            float(ty),
            (1.4 + 1.5 * on) * (1.0 + 0.05 * math.sin(t * 3.0)),
            t,
            on,
            CELL,
            flash=flash,
        )

    # 6. typing message at rows - 5 (clean snowy gap below front gift boxes)
    if t > T_MSG:
        row = rows - 5
        x0 = (cols - len(MESSAGE)) // 2
        shown = min(len(MESSAGE), int((t - T_MSG) * 10))
        r0 = max(0, row - 1)
        r1 = min(rows, row + 2)
        c0 = max(x0 - 3, 0)
        c1 = min(cols, x0 + shown + 3)
        char[r0:r1, c0:c1] = 0
        palette = (RED, GOLD, GREEN_BOX)
        for i, ch in enumerate(MESSAGE[:shown]):
            if ch != " ":
                tint = palette[(i // 2 + int(t * 1.5)) % 3]
                pw = 0.88 + 0.25 * math.sin(t * 5.0 + i * 0.5)
                put(char, col, row, x0 + i, ord(ch), tint, pw)

    info = {
        "rotation_deg": (math.degrees(rot) % 360.0),
        "lights": int(np.sum(t >= light_t0)),
        "letters": int((char > 0).sum()),
    }
    return char, col, info


def run_pygame():
    import pygame

    pygame.init()
    cols, rows = 104, 60
    w, h = cols * CW, rows * CH
    screen = pygame.display.set_mode((w, h))
    pygame.display.set_caption(TITLE)
    font = pygame.font.SysFont("Consolas,JetBrains Mono,monospace", FONT_PX, bold=True)
    clock = pygame.time.Clock()

    scene, light_t0, light_phase, bg_stars, snow = build()
    t0_wall = time.perf_counter()
    paused = False
    t_cur = 0.0
    yaw_offset = 0.0
    glyph_cache: dict[tuple[int, int, int, int], pygame.Surface] = {}

    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                elif ev.key == pygame.K_r:
                    t0_wall = time.perf_counter()
                    t_cur = 0.0
                elif ev.key == pygame.K_SPACE:
                    paused = not paused
                    if not paused:
                        t0_wall = time.perf_counter() - t_cur

        if not paused:
            t_cur = time.perf_counter() - t0_wall

        char, col, info = render_frame(
            scene, light_t0, light_phase, bg_stars, snow, t_cur, cols, rows, yaw_offset
        )
        screen.fill(BG_RGB)

        rgb_u8 = (np.clip(col, 0.0, 1.0) * 255).astype(np.uint8)
        rs, cs = np.nonzero(char)
        for r, c in zip(rs, cs):
            code = int(char[r, c])
            rgb = (
                int(rgb_u8[r, c, 0] // 8 * 8),
                int(rgb_u8[r, c, 1] // 8 * 8),
                int(rgb_u8[r, c, 2] // 8 * 8),
            )
            key = (code, rgb[0], rgb[1], rgb[2])
            surf = glyph_cache.get(key)
            if surf is None:
                surf = font.render(chr(code), True, rgb)
                glyph_cache[key] = surf
            screen.blit(surf, (c * CW, r * CH))

        hud = font.render(
            f"rotation {info['rotation_deg']:06.2f}°   lights {info['lights']}   letters {info['letters']:,}",
            True,
            (180, 195, 220),
        )
        screen.blit(hud, (14, h - 24))
        clock_hud = font.render(f"• t {t_cur:04.1f}s", True, (180, 195, 220))
        screen.blit(clock_hud, (w - 110, 10))
        pygame.display.flip()
        clock.tick(30)

    pygame.quit()


def run_terminal():
    scene, light_t0, light_phase, bg_stars, snow = build()
    if os.name == "nt":
        os.system("")
    sys.stdout.write("\x1b[2J\x1b[?25l")
    t0_wall = time.perf_counter()
    try:
        while True:
            t_cur = time.perf_counter() - t0_wall
            term = os.get_terminal_size()
            cols = max(60, min(116, term.columns - 2))
            rows = max(28, min(58, term.lines - 4))
            char, col, info = render_frame(
                scene, light_t0, light_phase, bg_stars, snow, t_cur, cols, rows
            )
            rgb_u8 = (np.clip(col, 0.0, 1.0) * 255).astype(np.uint8)
            lines = ["\x1b[H"]
            for r in range(rows):
                row_parts = []
                for c in range(cols):
                    ch = char[r, c]
                    if ch == 0:
                        row_parts.append(" ")
                    else:
                        rv, gv, bv = rgb_u8[r, c]
                        row_parts.append(f"\x1b[38;2;{rv};{gv};{bv}m{chr(ch)}")
                lines.append("".join(row_parts) + "\x1b[0m")
            lines.append(
                f"\x1b[38;2;180;195;220m{TITLE} | t {t_cur:04.1f}s | "
                f"rotation {info['rotation_deg']:06.2f}° | lights {info['lights']} | "
                f"letters {info['letters']:,}\x1b[0m"
            )
            sys.stdout.write("\n".join(lines))
            sys.stdout.flush()
            time.sleep(max(0.0, 1.0 / 20.0))
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\x1b[?25h\x1b[0m\n")


def run_check():
    scene, light_t0, light_phase, bg_stars, snow = build()
    print(f"Total 3D points: {len(scene['pts']):,}")
    for t in (0.0, 2.0, 8.2, 11.6, 15.5):
        char, col, info = render_frame(
            scene, light_t0, light_phase, bg_stars, snow, t, 104, 60
        )
        nz = char > 0
        avg_rgb = float(col[nz].mean()) if np.any(nz) else 0.0
        r_ch, g_ch, b_ch = col[:, :, 0], col[:, :, 1], col[:, :, 2]
        n_red = int(((r_ch > 0.6) & (g_ch < 0.35)).sum())
        n_gold = int(((r_ch > 0.7) & (g_ch > 0.55) & (b_ch < 0.45)).sum())
        n_green = int(((g_ch > 0.25) & (g_ch > r_ch * 1.25)).sum())
        bottom_fill = int((char[55:60] > 0).sum())
        print(
            f"t={t:4.1f}s | rot={info['rotation_deg']:6.2f}° | "
            f"lights={info['lights']:3d} | letters={info['letters']:,} | "
            f"avgRGB={avg_rgb:.3f} | G={n_green} R={n_red} Au={n_gold} | "
            f"rows55-59={bottom_fill}/520"
        )


def render_png_previews(out_dir: str):
    from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

    os.makedirs(out_dir, exist_ok=True)
    scene, light_t0, light_phase, bg_stars, snow = build()
    cols, rows = 104, 60
    cw, ch = 9, 14
    w, h = cols * cw, rows * ch

    font_path = None
    for cand in (
        r"C:\Windows\Fonts\consolab.ttf",
        r"C:\Windows\Fonts\consola.ttf",
        r"C:\Windows\Fonts\lucon.ttf",
    ):
        if os.path.exists(cand):
            font_path = cand
            break
    font = ImageFont.truetype(font_path, 14) if font_path else ImageFont.load_default()
    hud_font = ImageFont.truetype(font_path, 12) if font_path else ImageFont.load_default()

    for t in (2.0, 8.2, 11.6, 15.8):
        char, col, info = render_frame(
            scene, light_t0, light_phase, bg_stars, snow, t, cols, rows
        )
        base = Image.new("RGB", (w, h), BG_RGB)
        glow_src = Image.new("RGB", (w, h), (0, 0, 0))
        d_base = ImageDraw.Draw(base)
        d_glow = ImageDraw.Draw(glow_src)
        rgb_u8 = (np.clip(col, 0.0, 1.0) * 255).astype(np.uint8)

        rs, cs = np.nonzero(char)
        for r, c in zip(rs, cs):
            txt = chr(int(char[r, c]))
            rgb = (int(rgb_u8[r, c, 0]), int(rgb_u8[r, c, 1]), int(rgb_u8[r, c, 2]))
            px = c * cw + cw // 2
            py = r * ch + ch // 2
            d_base.text((px, py), txt, font=font, fill=rgb, anchor="mm")
            if max(rgb) > 120:
                d_glow.text((px, py), txt, font=font, fill=rgb, anchor="mm")

        small = glow_src.resize((w // 4, h // 4), Image.BILINEAR).filter(
            ImageFilter.GaussianBlur(radius=2.5)
        )
        bloom = small.resize((w, h), Image.BILINEAR)
        bloom_dim = bloom.point(lambda p: int(p * 0.45))
        out = ImageChops.add(base, bloom_dim)
        d_out = ImageDraw.Draw(out)
        d_out.text((w - 16, 12), f"• t {t:04.1f}s", font=hud_font, fill=(190, 205, 228), anchor="ra")
        d_out.text((16, h - 46), TITLE, font=hud_font, fill=(226, 232, 240))
        d_out.text(
            (16, h - 31),
            f"rotation {info['rotation_deg']:06.2f}°   lights {info['lights']}",
            font=hud_font,
            fill=(190, 205, 228),
        )
        d_out.text(
            (16, h - 16),
            f"letters {info['letters']:,}",
            font=hud_font,
            fill=(190, 205, 228),
        )

        out_path = os.path.join(out_dir, f"tree_t{t:.1f}.png")
        out.save(out_path)
        print(f"Saved {out_path} ({w}x{h}, letters={info['letters']:,}, lights={info['lights']})")


def main():
    if "--check" in sys.argv:
        run_check()
        return
    if "--render-png" in sys.argv:
        idx = sys.argv.index("--render-png")
        out_dir = sys.argv[idx + 1] if idx + 1 < len(sys.argv) else "."
        render_png_previews(out_dir)
        return
    try:
        import pygame  # noqa: F401
    except ImportError:
        run_terminal()
    else:
        run_pygame()


if __name__ == "__main__":
    main()
