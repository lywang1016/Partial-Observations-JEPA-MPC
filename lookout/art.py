"""Drawing primitives at logical resolution. All labels are English."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pygame as pg

from jepa import world as w

from .world import tiles

W, H = 1600, 1050
BG = "#0A111C"
NAV = "#101B2A"
CARD = "#131F2E"
PANEL = "#1B2B3E"
EDGE = "#2A3B51"
HAIR = "#344A62"
INK = "#EEF5FF"
DIM = "#A1B5CD"
MUTE = "#829AB6"
MINT = "#58E4C3"
PINE = "#153D3F"
BLUE = "#73B9FF"
ICE = "#A4D4FF"
PURPLE = "#C1AEFF"
PLUM = "#342F52"
AMBER = "#FFB365"
RED = "#FF8C85"
CELL = "#1B2D42"
WALL = "#455970"
YELLOW = "#FFE173"
DEEP = "#091824"
DIR = ("Up", "Down", "Left", "Right", "Wait")
AKEY = ("U", "D", "L", "R", "W")
NAMES = ("Up", "Down", "Left", "Right", "Wait")
SCALE = (
    (0, (23, 40, 60)),
    (0.005, (25, 58, 78)),
    (0.03, (22, 94, 111)),
    (0.16, (19, 160, 158)),
    (0.35, (69, 213, 179)),
    (0.7, (214, 236, 129)),
    (1, (255, 189, 89)),
)


@lru_cache(maxsize=1001)
def lut(j):
    v = j / 1000
    for (lower, lo), (h, hi) in zip(SCALE, SCALE[1:]):
        if v <= h:
            return tuple(round(a + (b - a) * (v - lower) / (h - lower)) for a, b in zip(lo, hi))
    return SCALE[-1][1]


def heat(p):
    return lut(round(float(p) * 1000))


@lru_cache(maxsize=128)
def font(size, style=""):
    name = {"": "DejaVuSans", "b": "DejaVuSans-Bold", "m": "DejaVuSansMono"}[style]
    return pg.font.Font(str(Path(__file__).parent / "fonts" / (name + ".ttf")), size)


@lru_cache(maxsize=1700)
def label(s, size, c, style):
    return font(size, style).render(s, True, c)


def trim(s, size, maxw, style=""):
    s = str(s)
    if font(size, style).size(s)[0] <= maxw:
        return s
    while s and font(size, style).size(s + "…")[0] > maxw:
        s = s[:-1]
    return s + "…"


def pct(p):
    return f"{p * 100:.1f}%"


def coord(i):
    return f"({i % 8}, {i // 8})"


def where(rect, mouse):
    r = pg.Rect(rect)
    if not r.collidepoint(mouse):
        return None
    return int((mouse[1] - r.top) * 8 // r.h) * 8 + int((mouse[0] - r.left) * 8 // r.w)


class Canvas:
    def __init__(self):
        self.s = pg.Surface((W, H)).convert()
        self.buttons = []
        self.mouse = (-10, -10)

    def txt(self, s, x, y, n=16, c=INK, style="", anchor="left", limit=None):
        text = str(s) if limit is None else trim(str(s), n, limit, style)
        surf = label(text, n, c, style)
        pos = surf.get_rect()
        setattr(
            pos,
            {"left": "midleft", "right": "midright", "center": "center"}[anchor],
            (int(x), int(y)),
        )
        self.s.blit(surf, pos)

    def box(self, rect, c=CARD, stroke=None, r=10, th=1):
        b = pg.Rect(rect)
        if c:
            pg.draw.rect(self.s, c, b, border_radius=r)
        if stroke:
            pg.draw.rect(self.s, stroke, b, th, border_radius=r)
        return b

    def line(self, x, y, u, v, c=EDGE, t=1):
        pg.draw.line(self.s, c, (round(x), round(y)), (round(u), round(v)), t)

    def dot(self, x, y, r, c, w=0):
        pg.draw.circle(self.s, c, (round(x), round(y)), int(r), w)

    def poly(self, pts, c):
        pg.draw.polygon(self.s, c, pts)
        pg.draw.aalines(self.s, c, True, pts)

    def arrow(self, x, y, a, c, r=9, t=2):
        if a == 4:
            self.dot(x, y, max(2, int(r * 0.5)), c, 2)
            return
        dx, dy = w.DELTA[a]
        self.line(x - dx * r, y - dy * r, x + dx * r, y + dy * r, c, t)
        for s in [-1, 1]:
            self.line(
                x + dx * r,
                y + dy * r,
                x + dx * r * 0.27 + s * dy * r * 0.68,
                y + dy * r * 0.27 + s * dx * r * 0.68,
                c,
                t,
            )

    def badge(self, rect, s, c=MINT, fill=PINE, n=13):
        b = self.box(rect, fill, r=6)
        self.txt(s, *b.center, n, c, "b", "center", b.w - 6)

    def hit(self, rect, key):
        b = pg.Rect(rect)
        self.buttons.append((b, key))
        return b.collidepoint(self.mouse)

    def button(self, rect, key, s, kind="", size=15, icon="", active=True):
        b = pg.Rect(rect)
        hover = self.hit(b, key) if active else False
        fill, fg, border = (
            {
                "": (PANEL, INK, HAIR),
                "mint": (PINE, MINT, "#307069"),
                "primary": (MINT, DEEP, MINT),
                "purple": (PLUM, PURPLE, "#5D527C"),
                "quiet": (NAV, DIM, EDGE),
                "red": ("#452C36", RED, "#874555"),
                "blue": ("#1A3750", ICE, "#386084"),
            }[kind]
            if active
            else (NAV, MUTE, EDGE)
        )
        if hover:
            border = MINT if kind != "purple" else PURPLE
            fill = pg.Color(fill).lerp(pg.Color("white"), 0.1)
        self.box(b, fill, border, 8)
        x, y = b.center
        if icon:
            m = x - (font(size, "b").size(s)[0] + 24) // 2 + 7
            x += 13
            if icon == "play":
                self.poly([(m - 5, y - 7), (m - 5, y + 7), (m + 6, y)], fg)
            elif icon == "pause":
                for u in [-4, 3]:
                    self.box((m + u, y - 7, 4, 14), fg, r=1)
            elif icon == "step":
                self.poly([(m - 6, y - 6), (m - 6, y + 6), (m + 3, y)], fg)
                self.line(m + 6, y - 6, m + 6, y + 6, fg, 2)
            elif icon == "dice":
                self.box((m - 8, y - 8, 17, 17), None, fg, 4)
                for i, j in [(0, 0), (-4, -4), (4, -4), (-4, 4), (4, 4)]:
                    self.dot(m + i, y + j, 1.9, fg)
            elif icon == "folder":
                self.box((m - 9, y - 5, 19, 13), None, fg, 3, 2)
                self.line(m - 8, y - 7, m - 2, y - 7, fg, 2)
            elif icon == "edit":
                self.line(m - 6, y + 5, m + 5, y - 6, fg, 5)
                self.dot(m - 9, y + 8, 1, fg)
                self.line(m - 3, y + 8, m + 8, y + 8, fg, 2)
            elif icon == "save":
                self.box((m - 8, y - 8, 17, 17), None, fg, 3, 2)
                self.box((m - 4, y + 1, 9, 7), None, fg, 2, 2)
                self.line(m - 4, y - 5, m + 4, y - 5, fg, 2)
        self.txt(s, x, y, size, fg, "b", "center", b.w - (31 if icon else 8))

    def robot(self, x, y, a, r=17, small=False):
        dx, dy = w.DELTA[a]
        self.dot(x, y, r + 2, DEEP)
        self.dot(x, y, r, BLUE)
        self.dot(x, y, max(r - 3, 1), "#16456C")

        def pt(along, across):
            return x + (along * dx - across * dy) * r, y + (along * dy + across * dx) * r

        self.poly([pt(0.68, 0), pt(-0.40, -0.48), pt(-0.19, 0), pt(-0.40, 0.48)], INK)

    def body(self, x, y, a, r=16):
        self.box((x - r - 1, y - r - 1, r * 2 + 2, r * 2 + 2), AMBER, "#FFD4A1", max(3, r // 2))
        self.arrow(x, y, a, "#673C17", int(r * 0.6), 3)

    def flag(self, x, y, r=16):
        self.box((x - r - 2, y - r - 2, 2 * r + 4, 2 * r + 4), PINE, MINT, 7, 2)
        self.line(x - 6, y - 10, x - 6, y + 11, MINT, 2)
        self.poly([(x - 5, y - 10), (x + 10, y - 5), (x - 5, y + 1)], MINT)

    def wall(self, x, y, k):
        self.box((x, y, k, k), WALL, "#526882" if k >= 28 else None, r=5 if k >= 28 else 1)
        if k >= 28:
            for i in range(8, 2 * k - 6, 10):
                v = max(i - k + 3, 3)
                m = min(i - 3, k - 3)
                self.line(x + v, y + m, x + m, y + v, "#53687F")

    def image(self, array, x, y, k):
        gray = np.repeat(np.asarray(array).T[:, :, None], 3, axis=2)
        im = pg.surfarray.make_surface(gray)
        self.box((x - 3, y - 3, k + 6, k + 6), DEEP, HAIR, 4)
        self.s.blit(pg.transform.scale(im, (k, k)), (x, y))


def center(rect, p):
    x, y, w_, _ = rect
    return x + (p % 8) * w_ // 8 + w_ // 16, y + (p // 8) * w_ // 8 + w_ // 16


def world(c, rect, s, st, trail=(), path=(), truth=True, fov=True, probe=None, focus=None):
    x, y, size, _ = rect
    k = size // 8
    visible = w.FOV[st.face, st.robot] if st.robot >= 0 else np.zeros(64, bool)
    c.box((x - 3, y - 3, size + 6, size + 6), BG, r=7)
    for i in range(64):
        u, v = x + (i % 8) * k + 1, y + (i // 8) * k + 1
        lit = fov and visible[i]
        if i in s.walls:
            c.wall(u, v, k - 2)
        else:
            c.box((u, v, k - 2, k - 2), "#224460" if lit else CELL, r=5)
        if lit:
            for j, (dx, dy) in enumerate(w.DELTA[:4]):
                a = int(w.NEXT[i, j])
                if a < 64 and visible[a]:
                    continue
                cx, cy = u + k // 2 - 1 + dx * (k // 2 - 2), v + k // 2 - 1 + dy * (k // 2 - 2)
                c.line(
                    cx + dy * (k // 2 - 3),
                    cy + dx * (k // 2 - 3),
                    cx - dy * (k // 2 - 3),
                    cy - dx * (k // 2 - 3),
                    BLUE,
                    2,
                )
    for route, col, dashed in ((trail, "#487FB6", False), (path, MINT, True)):
        for p, q in zip(route, route[1:]):
            a, b = center(rect, p)
            u, v = center(rect, q)
            if p == q:
                c.dot(a, b, k // 2 - 4, col, 2)
            else:
                for i in range(5 if dashed else 1):
                    t = i / 5
                    t2 = t + 0.123 if dashed else 1
                    c.line(
                        a + t * (u - a),
                        b + t * (v - b),
                        a + t2 * (u - a),
                        b + t2 * (v - b),
                        col,
                        3,
                    )
                c.dot(u, v, 4, col)
    if s.goal >= 0:
        c.flag(*center(rect, s.goal), 16)
    if st.robot >= 0:
        c.robot(*center(rect, st.robot), st.face, k // 3)
    for obj in st.objects:
        points = tiles(obj)
        if not points or 64 in points:
            continue
        if truth:
            # A single rounded outline spans the entire rigid body. Two independent
            # adjacent cells always have a gap, even if headings coincide.
            u, v = center(rect, points[0])
            ex, ey = center(rect, points[-1])
            r = k // 3
            c.box(
                (u - r, v - r, ex - u + 2 * r + 1, ey - v + 2 * r + 1),
                AMBER,
                "#FFD6AE",
                max(4, r // 2),
            )
            for p in points:
                xx, yy = center(rect, p)
                if p in (st.robot, s.goal):
                    c.arrow(xx + k // 5, yy + k // 5, obj[1], "#673C17", max(3, k // 9), 2)
                    if p == st.robot:
                        c.robot(xx - k // 8, yy - k // 8, st.face, k // 5)
                    else:
                        c.dot(xx - k // 8, yy - k // 8, max(4, k // 7), MINT)
                else:
                    c.arrow(xx, yy, obj[1], "#673C17", max(5, k // 5), max(2, k // 17))
        else:
            for p in points:
                if visible[p]:
                    u, v = center(rect, p)
                    d = k // 5 if p in (st.robot, s.goal) else 0
                    c.dot(u + d, v + d, k // 6 if d else k // 4, AMBER)
    for z, color in ((probe, YELLOW), (focus, INK)):
        if z is not None:
            u, v = center(rect, z)
            c.box((u - k // 2 + 2, v - k // 2 + 2, k - 4, k - 4), None, color, 6, 2)


def belief(c, rect, v, t, probe=None, focus=None, mode="Prob"):
    x, y, size, _ = rect
    k = size // 8
    tiny = k < 30
    data = v.prior if t == -1 else {key: arr[t] for key, arr in v.forecast.items()}
    p = data["occupancy"]
    robot = int(data["robot"].argmax())
    face = int(v.poses[max(t, 0)] // 64)
    c.box((x - 3, y - 3, size + 6, size + 6), BG, r=5)
    for i in range(64):
        u, b = x + i % 8 * k, y + i // 8 * k
        cx, cy = u + k // 2, b + k // 2
        m = 1 if tiny else 2
        wall = data["static"][i] >= 0.5
        if wall:
            c.wall(u + m // 2, b + m // 2, k - m)
        else:
            c.box((u + m // 2, b + m // 2, k - m, k - m), heat(p[i]), r=1 if tiny else 5)
        if i == robot:
            if tiny:
                c.dot(cx, cy, k // 2 - 1, DEEP)
                c.dot(cx, cy, k // 2 - 2, BLUE)
                dx, dy = w.DELTA[face]
                c.dot(cx + dx * 3, cy + dy * 3, 2, INK)
            else:
                c.robot(
                    cx,
                    cy - (6 if p[i] >= 0.005 else 0),
                    face,
                    min(k // 3, 13 if p[i] >= 0.005 else 16),
                )
                if p[i] >= 0.005:
                    c.txt(
                        pct(p[i]),
                        cx,
                        cy + (11 if k < 42 else 15),
                        9 if k < 42 else 12,
                        INK if p[i] < 0.16 else DEEP,
                        "m",
                        "center",
                    )
        elif not tiny and p[i] >= 0.005 and not wall:
            fg = INK if p[i] < 0.14 else DEEP
            if mode == "Prob" or (mode == "Motion" and t == 0 and v.prior is None):
                s = f"{p[i] * 100:.0f}%" if p[i] >= 0.0995 else f"{p[i] * 100:.1f}%"
                c.txt(
                    s, cx, cy, 11 if k < 42 else 14, fg, "b" if len(s) <= 3 else "m", "center"
                )
            else:
                a = int(data[mode.lower()][i].argmax())
                c.arrow(cx, cy - 6, a, fg, 8, 2)
                c.txt(pct(p[i]), cx, cy + 12, 12, fg, "m", "center")
        if not tiny and t > 0:
            mask = w.FOV[face, int(v.poses[t] % 64)]
            if mask[i]:
                for j, (dx, dy) in enumerate(w.DELTA[:4]):
                    nxt = int(w.NEXT[i, j])
                    if nxt < 64 and mask[nxt]:
                        continue
                    a1, a2 = cx + dx * (k // 2 - 1), cy + dy * (k // 2 - 1)
                    c.line(
                        a1 + dy * (k // 2 - 2),
                        a2 + dx * (k // 2 - 2),
                        a1 - dy * (k // 2 - 2),
                        a2 - dx * (k // 2 - 2),
                        PURPLE,
                        2,
                    )
        if not tiny and i in (probe, focus):
            c.box((u + 2, b + 2, k - 4, k - 4), None, INK if i == focus else YELLOW, 5, 2)
