"""The live instrument panel and ten future frames."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from jepa import world as w

from . import scenes
from .art import (
    AMBER,
    BG,
    BLUE,
    CARD,
    DEEP,
    DIM,
    DIR,
    EDGE,
    HAIR,
    ICE,
    INK,
    MINT,
    MUTE,
    NAV,
    PINE,
    PURPLE,
    RED,
    YELLOW,
    W,
    belief,
    coord,
    heat,
    pct,
    where,
    world,
)
from .world import occupied

LIVE = (44, 205, 400, 400)
DECODE = (732, 205, 400, 400)
SLIDES = {
    "horizon": (1317, 551, 185, 24),
    "risk": (1317, 594, 185, 24),
    "explore": (1317, 637, 185, 24),
}
IMAGES = ((508, 203, 160, 160), (508, 448, 160, 160))


def top(c, a, v):
    c.box((0, 0, W, 68), NAV, r=0)
    c.line(0, 67, W, 67)
    c.box((24, 14, 40, 40), MINT, r=11)
    for x, y in ((35, 43), (35, 26), (53, 26), (53, 43)):
        c.dot(x, y, 4, DEEP)
    c.line(35, 43, 35, 26, DEEP, 3)
    c.line(35, 26, 53, 26, DEEP, 3)
    c.arrow(45, 43, 3, DEEP, 6, 2)
    c.txt("JEPA", 78, 33, 25, INK, "b")
    c.line(160, 21, 160, 48, HAIR)
    c.txt("Active perception", 179, 33, 22, INK, "b")
    c.badge((411, 20, 86, 28), scenes.PROFILE.name.upper(), ICE, "#1D344C", 14)
    color = MINT if "JEPA" in a.engine.title else AMBER
    c.dot(529, 34, 4, color)
    c.txt(a.engine.title, 542, 24, 15, color, "b")
    c.txt(a.engine.label, 542, 46, 13, DIM, "m")
    for x, width, key, s, icon in [
        (926, 145, "random", "Random", "dice"),
        (1082, 144, "edit", "Build", "edit"),
        (1237, 143, "library", "Scenes", "folder"),
        (1391, 119, "save", "Save", "save"),
        (1521, 55, "help", "?", ""),
    ]:
        c.button((x, 14, width, 40), key, s, "mint" if key == "library" else "", 16, icon)
    for x, width, key, s, ic in [
        (24, 108, "play", "Pause" if a.playing else "Play", "pause" if a.playing else "play"),
        (142, 100, "step", "Step", "step"),
        (252, 74, "back", "Back", ""),
        (336, 80, "reset", "Reset", ""),
        (426, 68, "speed", f"{a.speed:g}x", ""),
    ]:
        c.button(
            (x, 82, width, 36),
            key,
            s,
            "primary" if key == "play" else "",
            15,
            ic,
            not (
                key in ("play", "step") and v.outcome or key == "back" and not v.request.moves
            ),
        )
    q = v.request
    s = q.scene
    c.line(515, 86, 515, 114, HAIR)
    c.txt(f"t = {len(q.moves):02}", 535, 100, 17, ICE, "m")
    c.txt(s.name, 624, 100, 16, INK, "b", limit=310 if s.pair else 580)
    if s.prefix:
        if s.pair:
            empty = s.pair.startswith("empty/")
            c.button(
                (954, 82, 108, 36),
                "other",
                ("Try turn" if s.pair.endswith("/0") else "Try wait") if empty else "Swap A/B",
                "purple",
                14,
            )
        if s.cut:
            c.button(
                (1070, 82, 102, 36),
                "forget",
                "Use full" if q.forget else "Suffix",
                "red" if q.forget else "",
                14,
            )
        if s.pair.startswith("pair/"):
            c.button((1180, 82, 108, 36), "compare", "Compare", "mint", 14)
        c.button((1296, 82, 94, 36), "replay", "Replay", "", 14)
    status = (
        "Updating"
        if a.job
        else v.outcome or ("Replay" if q.scripted else "Playing" if a.playing else "Paused")
    )
    c.badge(
        (1399, 84, 177, 32),
        status,
        RED if "contact" in status or status == "Edge swap" else MINT,
        PINE,
        15,
    )


def card(c, x, width, title):
    c.box((x, 134, width, 553), CARD, EDGE, 16)
    c.txt(title, x + 20, 162, 19, INK, "b")
    c.line(x + 1, 189, x + width - 2, 189)


def preview_action(c, a, v):
    x, y = c.mouse
    if a.modal or v.outcome or not (1179 <= x < 1563 and 300 <= y < 475):
        return None
    return (y - 300) // 35


@lru_cache(maxsize=2)
def overlay_rollout(walls, root, plan):
    # A display-only copy. Called after inference and never passed back to MPC.
    wall = np.zeros(64, np.uint8)
    wall[list(walls)] = 1
    path = [root]
    for cmd in plan:
        path.append(path[-1].advance(wall.reshape(8, 8), cmd))
    return path


def board(c, a, v, focus):
    peek = preview_action(c, a, v)
    synced = a.sync and a.truth and a.h > 0 and peek is None
    card(c, 24, 440, f"Truth H+{a.h}" if synced else "Live world")
    c.button(
        (186, 146, 67, 31), "sync", "Sync", "purple" if a.sync else "quiet", 14, active=a.truth
    )
    c.button((261, 146, 84, 31), "path", "Path", "mint" if a.path else "quiet", 14)
    c.button((353, 146, 92, 31), "truth", "Truth", "blue" if a.truth else "quiet", 14)
    q = v.request
    s = q.scene
    end = q.ctrl.horizon + 1
    if q.scripted:
        end = min(11, len(s.prefix) - len(q.moves) + 1)
    path = list(v.poses[:end] % 64) if a.path and not v.outcome else []
    st = v.states[-1]
    if synced:
        st = overlay_rollout(s.walls, st, tuple(map(int, v.plan)))[a.h]
        path = list(v.poses[: a.h + 1] % 64) if a.path else []
    if s.goal in path and not q.scripted:
        path = path[: path.index(s.goal) + 1]
    world(
        c,
        LIVE,
        s,
        st,
        [z.robot for z in v.states[-14:]] if a.path else [],
        path,
        a.truth,
        True,
        s.probe,
        focus,
    )
    for x, col, tag in [
        (50, BLUE, "Robot"),
        (138, MINT, "Goal"),
        (216, AMBER, "Obstacle"),
        (326, ICE, "View"),
    ]:
        if tag == "View":
            c.box((x - 4, 624, 14, 13), "#224460", BLUE, 3)
        elif tag == "Goal":
            c.line(x - 2, 625, x - 2, 637, col, 2)
            c.poly([(x, 624), (x + 9, 627), (x, 631)], col)
        else:
            c.dot(x, 631, 6, col)
        c.txt(tag, x + 16, 631, 14, DIM)
    if peek is not None:
        # A camera outline depends only on the commanded pose and known geometry.
        nxt = int(w.NEXT[st.robot, peek])
        if nxt == 64 or nxt in s.walls:
            nxt = st.robot
        face = st.face if peek == 4 else peek
        yy, xx = np.nonzero(w.FOV[face, nxt].reshape(8, 8))
        c.box(
            (
                LIVE[0] + int(xx.min()) * 50 + 2,
                LIVE[1] + int(yy.min()) * 50 + 2,
                50 * int(xx.max() - xx.min() + 1) - 4,
                50 * int(yy.max() - yy.min() + 1) - 4,
            ),
            None,
            PURPLE,
            7,
            3,
        )
        c.txt(
            f"{DIR[peek]}    /    H+1 view    /    Look {v.decision.direct[peek]:.3f}",
            244,
            662,
            15,
            PURPLE,
            "b",
            "center",
        )
    elif focus is not None:
        c.txt(
            f"Cell {focus:02d}   {coord(focus)}    /    "
            + ("Inside view" if w.FOV[st.face, st.robot, focus] else "Outside view"),
            244,
            662,
            14,
            ICE,
            "m",
            "center",
        )
    elif synced:
        occ = np.zeros(64)
        occ[list(occupied(st.objects))] = 1
        pred = v.forecast["occupancy"][a.h]
        brier = np.square(pred - occ).sum()
        incorrect = np.sum((pred >= 0.5) != occ)
        match = (
            "Exact map"
            if not incorrect
            else f"{incorrect} cell error{'s' if incorrect > 1 else ''}"
        )
        c.txt(
            f"H{a.h}    /    Brier {brier:.4f}    /    {match}",
            244,
            662,
            14,
            PURPLE,
            "m",
            "center",
        )
    elif q.scripted:
        c.txt(
            f"Recorded commands    {len(q.moves)} / {len(s.prefix)}",
            244,
            662,
            15,
            PURPLE,
            "b",
            "center",
        )
    elif s.pair.startswith("pair/") and q.anchored:
        from .scenes import pairs

        i = int(s.pair.split("/")[1])
        task = int(pairs()["task"][i])
        if task in (0, 2):
            msg = f"H0   /   P(two bodies)    {pct(v.forecast['count'][0, 1])}"
        else:
            h = int(task == 3)
            msg = f"H{h}   /   P(cell {s.probe} occupied)    {pct(v.forecast['occupancy'][h, s.probe])}"
        c.txt(msg, 244, 662, 15, YELLOW, "b", "center")
    elif s.probe is not None and s.pair.startswith("empty/"):
        pre = (pct(v.prior["occupancy"][s.probe]) + "  →  ") if v.prior else ""
        c.txt(
            f"Probe {s.probe}   /   {pre}{pct(v.forecast['occupancy'][0, s.probe])}",
            244,
            662,
            15,
            YELLOW,
            "b",
            "center",
        )
    elif a.truth and (st.conflict or st.reflected):
        msg = "Bodies bounced" if st.conflict else "Wall reflection"
        c.txt(f"{msg}    /    Goal {coord(s.goal)}", 244, 662, 15, YELLOW, "b", "center")
    else:
        c.txt(
            f"{coord(st.robot)}   {DIR[st.face].upper()}    /    Goal {coord(s.goal)}",
            244,
            662,
            15,
            ICE,
            "m",
            "center",
        )


def inputs(c, a, v):
    card(c, 478, 220, "Sensor input")
    c.txt("2 ch", 678, 162, 13, DIM, "m", "right")
    for i, (x, y, k, _) in enumerate(IMAGES):
        c.image(v.sensor.image[i], x, y, k)
        if c.hit((x, y, k, k), ("image", i)):
            c.box((x - 3, y - 3, k + 6, k + 6), None, MINT, 5, 2)
        c.txt(["01   Grayscale", "02   View mask"][i], 588, y + k + 22, 16, INK, "b", "center")
    q = v.request
    if q.since:
        mode = "Reset"
    elif q.forget and q.start:
        mode = "Suffix"
    elif not q.moves:
        mode = "Cold"
    else:
        mode = "Full"
    c.txt(f"{mode} · {q.frames}f", 489, 420, 13, PURPLE if q.start else ICE, "b", limit=94)
    c.button(
        (585, 405, 100, 30),
        "cold",
        "Restore" if q.start else "Clear mem",
        "purple" if q.start else "",
        12,
        active=bool(q.moves),
    )
    ct = sum(j < 64 for j in v.sensor.observed)
    c.txt(f"32 × 32   /   {ct} seen", 588, 662, 14, DIM, "m", "center")


def decoded(c, a, v, focus):
    t = a.h
    card(
        c,
        712,
        440,
        "Before view" if t == -1 else "Current belief" if not t else f"Forecast  H+{t}",
    )
    c.button(
        (895, 146, 68, 31),
        "prior",
        "Prior",
        "purple" if t == -1 else "",
        14,
        active=v.prior is not None,
    )
    c.button((970, 146, 55, 31), "now", "H0", "mint" if not t else "", 14)
    c.button((1032, 146, 100, 31), "mode", a.mode, "", 14)
    belief(c, DECODE, v, t, v.request.scene.probe, focus, a.mode)
    data = v.prior if t == -1 else {key: arr[t] for key, arr in v.forecast.items()}
    p = data["occupancy"]
    robot = int(data["robot"].argmax())
    if focus is None:
        c.txt(f"Mass  {p.sum():.2f}", 732, 629, 15, INK, "m")
        c.txt(f"Variance  {np.sum(p * (1 - p)):.3f}", 1132, 629, 15, PURPLE, "m", "right")
        c.txt("0%", 732, 661, 13, DIM, "m")
        for i in range(120):
            c.box((759 + i, 655, 1, 11), heat((i / 119) ** 2), r=0)
        c.txt("100%", 886, 661, 13, DIM, "m")
        c.txt(
            "Facing from pose" if t <= 0 else "Planned view",
            1132,
            661,
            14,
            ICE if t <= 0 else PURPLE,
            "",
            "right",
        )
    else:
        c.txt(
            f"Cell {focus}    Obstacle {100 * p[focus]:.2f}%    Wall {pct(data['static'][focus])}",
            932,
            628,
            14,
            INK,
            "m",
            "center",
        )
        c.txt(
            f"Robot {pct(data['robot'][focus])}    Top cell {robot}    Facing {DIR[v.poses[max(t, 0)] // 64]}",
            932,
            660,
            14,
            ICE,
            "m",
            "center",
        )


def control(c, a, v):
    q = v.request
    d = v.decision
    card(c, 1166, 410, "MPC decision")
    c.txt(f"{v.runtime:.0f} ms", 1555, 162, 14, MUTE, "m", "right")
    action = int(v.plan[0])
    c.box((1185, 202, 48, 48), PINE, r=12)
    c.arrow(1209, 226, action, MINT, 13, 3)
    c.txt("RECORDED" if q.scripted else "NEXT ACTION", 1246, 211, 12, DIM, "b")
    label = DIR[action] if not v.outcome else "Stopped"
    if v.poses[1] % 64 == v.sensor.robot and action != 4 and not v.outcome:
        label = "Turn " + label.lower()
    c.txt(label, 1245, 236, 21, MINT, "b")
    c.txt("EXPLORE 0", 1555, 211, 12, DIM, "b", "right")
    c.txt(DIR[d.plain] if not v.outcome else "—", 1555, 236, 19, PURPLE, "b", "right")
    c.line(1185, 264, 1556, 264)
    for x, s in [
        (1187, "Action"),
        (1333, "Vertex"),
        (1409, "Swap"),
        (1483, "Look"),
        (1555, "Cost"),
    ]:
        c.txt(
            s, x, 284, 14, PURPLE if s == "Look" else DIM, "b", "left" if x == 1187 else "right"
        )
    for i in range(5):
        y = 316 + i * 35
        best = i == d.first
        if best:
            c.box((1179, y - 16, 384, 32), PINE, r=6)
        if preview_action(c, a, v) == i:
            c.box((1179, y - 16, 384, 32), None, PURPLE, 6, 2)
        col = MINT if best else INK
        c.arrow(1195, y, i, col, 7, 2)
        c.txt(DIR[i], 1211, y, 15, col, "b" if best else "")
        for x, t in [
            (1333, pct(d.vertex[i])),
            (1409, pct(d.swap[i])),
            (1483, f"{d.direct[i]:.3f}"),
            (1555, f"{d.cost[i]:.2f}" if np.isfinite(d.cost[i]) else "—"),
        ]:
            c.txt(t, x, y, 15, PURPLE if x == 1483 and not best else col, "m", "right")
    c.line(1185, 481, 1556, 481)
    chosen = d.first
    if q.scripted:
        msg = "Advice only   /   Following recorded actions"
    elif v.outcome:
        msg = "Back or reset to continue"
    elif d.looks[chosen]:
        msg = f"Best look  H+{d.looks[chosen]}     /     Credit  −{q.ctrl.explore * d.scores[chosen] / 10:.2f}"
    else:
        msg = "No exploration credit"
    c.txt(msg, 1371, 505, 14, PURPLE, "b", "center")
    c.line(1185, 528, 1556, 528)
    for name, (x, y, length, height) in SLIDES.items():
        n = a.slide[1] if a.slide and a.slide[0] == name else getattr(q.ctrl, name)
        t = (n - 1) / 9 if name == "horizon" else n / 100
        color = {"risk": AMBER, "explore": PURPLE, "horizon": MINT}[name]
        c.txt(
            {"risk": "Risk weight", "explore": "Explore", "horizon": "Horizon"}[name],
            1187,
            y + 12,
            15,
            INK,
            "b",
        )
        c.box((x, y + 10, length, 5), HAIR, r=3)
        c.box((x, y + 10, max(1, t * length), 5), color, r=3)
        c.dot(x + t * length, y + 12, 9, DEEP)
        c.dot(x + t * length, y + 12, 7, color)
        c.txt(
            ("H" if name == "horizon" else "") + str(n), 1556, y + 12, 16, color, "m", "right"
        )
        c.hit((x - 10, y - 4, length + 20, height + 8), ("slider", name))


def distributions(c, a, v):
    """The two categorical heads are separate from the sum of the 64 marginals."""
    h = a.h
    data = v.prior if h < 0 else {k: arr[h] for k, arr in v.forecast.items()}
    c.box((24, 700, 1552, 78), CARD, EDGE, 13)
    name = "Prior" if h < 0 else f"H{h}"
    c.txt("Decoder" if "JEPA" in a.engine.title else "Posterior", 44, 725, 17, INK, "b")
    c.txt(name, 44, 752, 15, ICE, "m")
    for x, key, title, col in [(191, "count", "Bodies", MINT), (662, "area", "Area", PURPLE)]:
        p = data[key]
        c.line(x - 20, 714, x - 20, 764)
        c.txt(title, x, 725, 16, INK, "b")
        mean = float(p @ np.arange(1, len(p) + 1))
        c.txt(f"E = {mean:.2f}", x, 752, 14, col, "m")
        for j, vj in enumerate(p):
            u = x + 110 + j * 120
            c.txt(str(j + 1), u, 726, 16, col, "b")
            c.txt(pct(vj), u + 100, 726, 15, INK, "m", "right")
            c.box((u, 748, 100, 8), DEEP, r=4)
            if vj > 0:
                c.box((u, 748, max(1, round(100 * vj)), 8), col, r=4)
    c.line(1270, 714, 1270, 764)
    c.txt("Simulator", 1293, 725, 15, AMBER if a.truth else MUTE, "b")
    c.txt(
        "TRUTH" if a.truth else "HIDDEN",
        1552,
        725,
        12,
        AMBER if a.truth else MUTE,
        "b",
        "right",
    )
    bodies = v.states[-1].objects
    n = len(bodies)
    k = len(occupied(bodies))
    txt = (
        f"{n} {'body' if n == 1 else 'bodies'}   /   {k} {'cell' if k == 1 else 'cells'}"
        if a.truth
        else "Enable Truth to reveal"
    )
    c.txt(txt, 1293, 752, 15, INK if a.truth else DIM, "m")


def future(c, a, v):
    c.box((24, 792, 1552, 219), CARD, EDGE, 15)
    c.txt("Open-loop forecast", 44, 821, 19, INK, "b")
    q = v.request
    c.txt(
        "Recorded actions + wait"
        if q.scripted
        else f"MPC   /   H{q.ctrl.horizon} plan   /   Execute first, then replan",
        291,
        821,
        15,
        DIM,
    )
    c.txt(
        "Select H+1–10   ·   Sync shows matching truth   ·   H0 returns to now",
        1554,
        821,
        14,
        ICE,
        "",
        "right",
    )
    for t in range(1, 11):
        x = 42 + 152 * (t - 1)
        b = (x, 845, 145, 151)
        hover = c.hit(b, ("h", t))
        selected = a.h == t
        c.box(
            b,
            PINE if selected else NAV,
            MINT if selected else HAIR if hover else EDGE,
            9,
            2 if selected or hover else 1,
        )
        belief(c, (x + 16, 854, 112, 112), v, t)
        col = MINT if selected else INK
        c.txt(f"H+{t}", x + 15, 982, 14, col, "b")
        c.arrow(x + 74, 982, int(v.plan[t - 1]), ICE, 6)
        c.txt(DIR[v.plan[t - 1]], x + 131, 982, 14, ICE, "", "right")
    if a.notice and a.notice[1] > a.now:
        c.txt(a.notice[0], 27, 1030, 15, YELLOW, "b", limit=1510)
    elif v.prior is not None:
        p = v.prior["occupancy"]
        r = v.forecast["occupancy"][0]
        before = float((p * (1 - p)).sum())
        after = float((r * (1 - r)).sum())
        c.txt(
            f"Prior variance  {before:.3f}     →     H0  {after:.3f}     /     Reduction  {before - after:+.3f}",
            26,
            1030,
            15,
            PURPLE,
            "m",
        )
        c.txt(
            "Arrows   Move / turn      W   Wait      N   Step      F1   Guide",
            1574,
            1030,
            14,
            MUTE,
            "",
            "right",
        )
    else:
        c.txt(
            "Arrows   Move / turn      W   Wait      Space   Play      N   Step      F1   Guide",
            26,
            1030,
            14,
            MUTE,
        )
        c.txt(
            "Known map    /    Front camera    /    1–2 rigid bodies",
            1574,
            1030,
            14,
            MUTE,
            "",
            "right",
        )


def dashboard(c, a):
    v = a.view
    c.s.fill(BG)
    c.buttons = []
    top(c, a, v)
    focus = where(LIVE, c.mouse)
    if focus is None:
        focus = where(DECODE, c.mouse)
    board(c, a, v, focus)
    inputs(c, a, v)
    decoded(c, a, v, focus)
    control(c, a, v)
    distributions(c, a, v)
    future(c, a, v)
