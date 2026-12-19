"""Library, scene editor and help panels. SDL calls stay on the main thread."""

from __future__ import annotations

import numpy as np
import pygame as pg

from .art import (
    AMBER,
    CARD,
    DIM,
    DIR,
    EDGE,
    HAIR,
    ICE,
    INK,
    MINT,
    MUTE,
    NAV,
    PANEL,
    PINE,
    PURPLE,
    YELLOW,
    H,
    W,
    belief,
    coord,
    trim,
    where,
    world,
)
from .compare import event_label
from .scenes import (
    FEATURES,
    NOTES,
    OUT,
    TASK_NAMES,
    TRAIN_NAMES,
    challenge,
    demos,
    empty,
    load,
    memory,
    open_scene,
    pairs,
    tags,
    training,
)
from .world import Scene, State, occupied, tiles

EDIT = (340, 202, 520, 520)
TOOLS = ["Robot", "Goal", "Wall", "Erase", "Body 1", "Body 2"]


class TrainRows:
    """Lazy row names keep browsing independent of the large episode arrays."""

    def __init__(self, kind):
        self.rows = np.flatnonzero(tags()["kind"] == kind)
        self.kind = kind

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        row = int(self.rows[i])
        z = tags()
        note = f"Training only    /    t = {z['event'][row]}"
        if self.kind == 3:
            note += "    /    Conflict at H1"
        else:
            mate = int(z["mate"][row])
            note += f"    /    Earlier cue at {z['cue'][row]}"
            note += f"    /    Mate {mate}" if mate >= 0 else "    /    Unpaired"
        return (f"{TRAIN_NAMES[self.kind - 1]}   /   Row {row}", note, ("train", row))


def inventory():
    files = []
    for file in sorted((OUT / "scenes").glob("*.json"), reverse=True):
        try:
            q = load(file)
            files.append(
                (
                    q.scene.name,
                    f"Saved at t = {len(q.moves)}   /   Risk {q.ctrl.risk}   /   Explore {q.ctrl.explore}",
                    file,
                )
            )
        except (OSError, TypeError, ValueError, KeyError, IndexError, AttributeError):
            continue
    cats = [("Showcase", [(x, z, s) for x, s, z in FEATURES])]
    try:
        m = pairs()
        for k, name in enumerate(TASK_NAMES):
            entries = []
            for ii in np.flatnonzero(m["task"] == k):
                i = int(ii)
                note = f"t = {m['anchor'][i]}   /   {NOTES[k]}"
                entries.append(
                    (f"Pair #{i:03d}     ·     Probe {m['probe'][i]}", note, ("pair", i))
                )
            cats.append((name, entries))
    except (OSError, ValueError, KeyError):
        cats.append(("Pairs unavailable", []))
    try:
        for k, name in enumerate(TRAIN_NAMES, 1):
            cats.append((f"Train · {name}", TrainRows(k)))
    except (OSError, ValueError, KeyError):
        cats.append(("Train unavailable", []))
    for gap in (5, 9, 17, 41):
        cats.append(
            (
                f"Memory   /   {gap}",
                [
                    (
                        f"Memory pair {i + 1:03d}",
                        f"{gap} blank frames    /    Matched view    /    t = {len(row[1][-1])}",
                        ("memory", i),
                    )
                    for i, row in enumerate(demos()["memory"])
                    if row[0] == gap
                ],
            )
        )
    cats.append(
        (
            "Empty views",
            [
                (
                    f"Test {row}   /   Frame {len(data[-1])}",
                    f"WAIT vs blocked turn   /   Hidden probe at cell {p}",
                    ("empty", i),
                )
                for i, (row, p, data) in enumerate(demos()["empty"])
            ],
        )
    )
    cats.append(("My scenes", files))
    return cats


def get_request(source, side, ctrl):
    if isinstance(source, Scene):
        return open_scene(source, ctrl)
    if isinstance(source, tuple):
        kind, i = source
        if kind == "train":
            return open_scene(training(i), ctrl)
        return open_scene(
            {"memory": memory, "empty": empty, "pair": challenge}[kind](i, side), ctrl
        )
    return load(source)


def jump(a, num):
    name, rows = a.cats[a.cat]
    if isinstance(rows, TrainRows):
        j = int(np.searchsorted(rows.rows, num))
        if j < len(rows) and rows.rows[j] == num:
            a.page = j // 7
            return
        raise ValueError("This row is outside the selected training category.")
    if name in TASK_NAMES:
        for i, (_, items) in enumerate(a.cats):
            if not isinstance(items, TrainRows) and a.cats[i][0] in TASK_NAMES:
                for j, (_, _, src) in enumerate(items):
                    if src[1] == num:
                        a.cat, a.page = i, j // 7
                        return
        raise ValueError("Choose a pair ID from 0 to 511.")
    if 1 <= num <= max(1, (len(rows) + 6) // 7):
        a.page = num - 1
    else:
        raise ValueError("Page out of range.")


def overlay(c, rect, title):
    tint = pg.Surface((W, H), pg.SRCALPHA)
    tint.fill((3, 9, 18, 210))
    c.s.blit(tint, (0, 0))
    c.buttons = []
    x, y, width, h = rect
    c.box(rect, CARD, HAIR, 17)
    c.txt(title, x + 28, y + 38, 23, INK, "b")
    c.button((x + width - 75, y + 19, 50, 36), "close", "×", "", 21)
    c.line(x + 1, y + 75, x + width - 2, y + 75)


def library(c, a):
    overlay(c, (230, 87, 1140, 798), "Scene library")
    c.txt(
        "Recorded cases load their history. Train entries come from augmentation.",
        470,
        126,
        14,
        DIM,
    )
    c.button((1124, 106, 151, 38), "featured", "Pair #421", "purple", 15)
    c.txt("COLLECTIONS", 260, 201, 14, MUTE, "b")
    for i, (name, rows) in enumerate(a.cats):
        y = 224 + i * 44
        rect = (251, y, 260, 38)
        hover = c.hit(rect, ("cat", i))
        sel = i == a.cat
        c.box(rect, PINE if sel else PANEL if hover else NAV, MINT if sel else EDGE, 9)
        c.txt(name, 264, y + 19, 14, MINT if sel else INK, "b")
        c.txt(str(len(rows)), 497, y + 19, 13, DIM, "m", "right")
    c.line(523, 163, 523, 884)
    name, rows = a.cats[a.cat]
    pages = max(1, (len(rows) + 6) // 7)
    c.txt(name, 551, 201, 19, ICE, "b")
    c.txt(f"{len(rows)} entries", 1340, 201, 14, DIM, "m", "right")
    if not rows:
        c.txt(
            "Save a custom layout or a live session to see it here."
            if name == "My scenes"
            else "Check the selected data folder.",
            945,
            460,
            17,
            DIM,
            "",
            "center",
        )
    for j, (title, note, source) in enumerate(rows[a.page * 7 : a.page * 7 + 7]):
        y = 227 + 81 * j
        c.box((547, y, 800, 73), NAV, EDGE, 10)
        c.txt(title, 565, y + 23, 17, INK, "b", limit=530)
        c.txt(note, 565, y + 49, 14, DIM, limit=568)
        if isinstance(source, tuple) and source[0] != "train":
            labels = ["A", "B"] if source[0] != "empty" else ["Wait", "Turn"]
            for side in range(2):
                c.button(
                    (1155 + side * 92, y + 17, 83, 38),
                    ("open", j, side),
                    labels[side],
                    "mint" if not side else "purple",
                    15,
                )
        else:
            c.button((1212, y + 17, 114, 38), ("open", j, 0), "Load", "mint", 15)
    c.button((549, 813, 116, 42), "prev", "Previous", "", 15, active=a.page > 0)
    c.txt(f"Page {a.page + 1} of {pages}", 698, 834, 14, DIM, "m")
    field = (
        "Pair ID" if name in TASK_NAMES else "Row ID" if isinstance(rows, TrainRows) else "Page"
    )
    c.txt(field, 957, 834, 14, ICE, "b", "right")
    c.box((971, 814, 125, 40), NAV, HAIR, 6)
    c.txt(a.digits or "Type ID", 985, 834, 14, INK if a.digits else MUTE, "m")
    c.button((1106, 814, 81, 40), "jump", "Go", "mint", 14, active=bool(a.digits))
    c.button((1229, 813, 116, 42), "next", "Next", "", 15, active=a.page < pages - 1)
    c.txt("Wheel or arrows to page.", 261, 862, 13, MUTE)


def edit(c, a):
    e = a.editor
    s = e.scene
    overlay(c, (300, 102, 1000, 766), "Build a scene")
    c.txt("The editor uses the current layout. Starting here resets memory.", 544, 140, 15, DIM)
    world(c, EDIT, s, State.start(s), fov=True, focus=where(EDIT, c.mouse))
    c.txt("PLACEMENT", 904, 214, 14, MUTE, "b")
    locations = [s.robot, s.goal, None, None, s.objects[0][0], s.objects[1][0]]
    for i, tool in enumerate(TOOLS):
        x, y = 903 + i % 2 * 180, 244 + i // 2 * 62
        suffix = "  +" if locations[i] == -1 else ""
        c.button((x, y, 167, 48), ("tool", i), tool + suffix, "mint" if e.tool == i else "", 16)
    c.txt("HEADING", 904, 454, 14, MUTE, "b")
    for i in range(4):
        c.button(
            (903 + i * 90, 476, 78, 40),
            ("direction", i),
            DIR[i],
            "blue" if e.direction == i else "",
            14,
            active=e.tool in (0, 4, 5),
        )
    c.txt("FIXED SHAPE", 904, 549, 14, MUTE, "b")
    active = e.tool >= 4
    if active:
        body = s.objects[e.tool - 4]
        c.button((1145, 533, 108, 30), "remove", "Remove", "red", 13, active=body[0] >= 0)
    for i, label in enumerate(("Single", "Horizontal", "Vertical"), 1):
        c.button(
            (903 + (i - 1) * 119, 574, 112, 42),
            ("shape", i),
            label,
            "mint" if active and body[2] == i else "",
            14,
            active=active,
        )
    for i, txt in enumerate(
        (
            "Place one or two bodies. R turns the heading.",
            "Click a bar’s left or top cell to place it.",
            "Drag walls. Right-click to erase. Ctrl+Z undoes.",
            "Keep all free cells connected.",
        )
    ):
        c.txt(txt, 904, 651 + i * 27, 14, DIM)
    if active and (p := where(EDIT, c.mouse)) is not None:
        loc = tiles((p, body[1], body[2]))
        invalid = bool(
            set(loc) & set((64, s.robot, s.goal, *s.walls, *tiles(s.objects[5 - e.tool])))
        )
        for b in loc:
            if b < 64:
                c.box(
                    (EDIT[0] + 65 * (b % 8) + 3, EDIT[1] + 65 * (b // 8) + 3, 59, 59),
                    None,
                    YELLOW if invalid else MINT,
                    8,
                    3,
                )
    n = sum(o[0] >= 0 for o in s.objects)
    c.txt(
        f"Walls {len(s.walls)}    /    Bodies {n}    /    Occupied cells {len(occupied(s.objects))}",
        340,
        754,
        15,
        DIM,
        "m",
    )
    c.line(327, 779, 1272, 779)
    for x, width, key, name, kind in [
        (336, 110, "clear", "Clear", ""),
        (460, 110, "undo", "Undo", ""),
        (904, 145, "saveedit", "Save as", "mint"),
        (1064, 186, "apply", "Start planning", "primary"),
    ]:
        c.button((x, 800, width, 45), key, name, kind, 16)


def guide(c, a):
    overlay(c, (239, 76, 1122, 818), "Reading the dashboard")
    rows = [
        (
            "Live world",
            "Truth shows the simulator, including hidden bodies. The blue border is the current view.",
            "Select H+1–10 and enable Sync to compare the forecast with simulated truth. T toggles Truth.",
        ),
        (
            "Sensor input",
            "The two 32 × 32 arrays are grayscale and mask. Click a channel to inspect both at pixel scale.",
            "The map is globally known. No hidden positions, goal or object identities enter JEPA.",
        ),
        (
            "Belief & future",
            "Prior precedes the sensor update. H0 follows it. H+1 to H+10 use actions alone. Purple outlines the view.",
            "Robot position and walls come from the decoder in JEPA mode. Facing comes from the pose.",
        ),
        (
            "Cell values",
            "Hover for probabilities. Prob cycles through motion and obstacle heading, given occupancy.",
            "Mass sums occupancy. Bodies and Area are independent readouts for object count and occupied cells.",
        ),
        (
            "Risk weight",
            "Vertex is destination occupancy. Swap is opposing edge flow. WAIT and blocked turns have no swap.",
            "Each move costs 1 + risk × min(1, vertex + swap). The last pose pays remaining map distance.",
        ),
        (
            "Explore",
            "Hover a row to see its H1 view. Look sums visible variance. Credit uses one look with 0.75 discount.",
            "Set Explore to 0 for the risk-only choice. Cost includes the best continuation and any credit.",
        ),
        (
            "History",
            "Swap A/B restores the paired anchor. Suffix keeps the shared frames. Compare uses the recorded H10 plan.",
            "Replay pauses at the anchor. Clear mem uses only the current frame. Restore rebuilds the history.",
        ),
        (
            "Shortcuts",
            "Space play    N step    B back    R reset    G random    E build    O scenes    L save    S screenshot",
            "Arrows move / turn    W wait    [ ] inspect    M modes    C compare    F11 full screen    Esc close",
        ),
    ]
    for i, (head, first, second) in enumerate(rows):
        y = 194 + 84 * i
        c.txt(head, 267, y, 16, MINT, "b")
        c.txt(first, 459, y, 15, INK, limit=876)
        c.txt(second, 459, y + 26, 15, DIM, limit=876)
        if i < 7:
            c.line(268, y + 54, 1333, y + 54)


def image_zoom(c, a):
    overlay(c, (230, 99, 1140, 773), "Sensor input at native values")
    for i, (title, x) in enumerate([("Grayscale", 270), ("Field-of-view mask", 817)]):
        c.txt(title, x, 211, 18, MINT if i == a.channel else INK, "b")
        c.image(a.view.sensor.image[i], x, 243, 512)
        mx, my = c.mouse
        if x <= mx < x + 512 and 243 <= my < 755:
            j, k = (mx - x) // 16, (my - 243) // 16
            c.box((x + j * 16, 243 + k * 16, 16, 16), None, YELLOW, 0, 2)
            c.txt(
                f"Pixel ({j}, {k}) = {a.view.sensor.image[i, k, j]}",
                x + 511,
                211,
                15,
                YELLOW,
                "m",
                "right",
            )
    c.txt(
        "0  Free      42  Unknown      85  Wall      170  Detected      255  Robot",
        270,
        792,
        14,
        DIM,
    )
    c.txt("0  Outside view        255  Inside view", 817, 792, 14, DIM)
    c.txt(
        "32 × 32   /   Unsigned 8-bit pixels   /   Hover for the exact value",
        800,
        834,
        15,
        ICE,
        "m",
        "center",
    )


def modal(c, a):
    if a.modal == "compare":
        compare_dialog(c, a)
    if a.modal == "library":
        library(c, a)
    if a.modal == "edit":
        edit(c, a)
    if a.modal == "help":
        guide(c, a)
    if a.modal == "image":
        image_zoom(c, a)
    if a.modal == "save":
        overlay(c, (457, 282, 686, 362), "Save to My scenes")
        c.txt("Include the layout, executed commands and MPC settings.", 491, 397, 16, DIM)
        c.box((491, 432, 618, 61), NAV, MINT, 8)
        c.txt(trim(a.name, 18, 566) + "|", 506, 463, 18, INK)
        c.txt("Enter to save    /    Ctrl+A to clear", 492, 525, 14, DIM)
        c.button((946, 562, 162, 46), "commit", "Save scene", "primary", 16)
    if a.notice and a.notice[1] > a.now:
        c.box((185, 909, 1230, 44), NAV, HAIR, 8)
        c.txt(a.notice[0], 800, 931, 16, YELLOW, "b", "center", 1200)


def compare_dialog(c, a):
    z = a.report
    h = a.inspect
    overlay(c, (73, 27, 1454, 991), f"Pair #{z.index:03d}    /    {TASK_NAMES[z.task]}")
    c.txt("Paired evaluation   ·   Recorded actions   ·   MPC paused", 674, 65, 16, DIM)
    c.badge(
        (1196, 47, 219, 35),
        a.engine.title,
        MINT if "JEPA" in a.engine.title else AMBER,
        NAV,
        15,
    )
    c.txt(NOTES[z.task], 105, 134, 17, INK, "b")
    c.txt(
        f"Anchor t = {z.anchor}     /     Same input from t = {z.start}     /     Probe {z.probe}  {coord(z.probe)}",
        105,
        165,
        14,
        ICE,
        "m",
    )
    for i in range(11):
        c.button(
            (741 + 69 * i, 126, 61, 42), ("inspect", i), f"H{i}", "mint" if h == i else "", 15
        )
    c.line(103, 193, 1493, 193)
    c.txt("PROBE EVENT", 109, 220, 14, MUTE, "b")
    for x, label, col in [
        (566, "Simulator", AMBER),
        (934, "Full history", MINT),
        (1303, "Same suffix only", PURPLE),
    ]:
        c.txt(label, x, 220, 18, col, "b", "center")
    for i in range(2):
        y = 245 + 343 * i
        st = z.truth[i][h]
        c.box((103, y, 285, 280), NAV, EDGE, 12)
        c.badge((121, y + 16, 36, 34), "AB"[i], ICE if not i else PURPLE, PANEL, 18)
        desc = (
            ("One single", "Two singles"),
            ("Rigid bar", "One single"),
            ("Rigid bar", "Two singles"),
            ("Rigid bar", "Two singles"),
        )[z.task][i]
        c.txt(desc, 170, y + 33, 18, INK, "b")
        c.txt(event_label(z.task, z.probe), 121, y + 80, 15, ICE, "b")
        for j, label in enumerate(("Full", "Suffix")):
            top = y + 116 + j * 57
            col = (MINT, PURPLE)[j]
            val = z.scores[i, j]
            c.txt(label, 121, top, 15, col, "b")
            c.txt(f"{val:.2%}", 367, top, 17, INK, "m", "right")
            c.box((121, top + 15, 246, 7), PANEL, r=3)
            if val > 0:
                c.box((121, top + 15, max(1, round(246 * val)), 7), col, r=3)
        c.line(121, y + 215, 367, y + 215)
        ref = z.truth[i][int(z.task == 3)]
        yes = len(ref.objects) == 2 if z.task in (0, 2) else z.probe in occupied(ref.objects)
        c.txt("Actual event", 121, y + 246, 15, DIM)
        c.txt("Yes" if yes else "No", 367, y + 246, 16, AMBER, "b", "right")
        s = replace_goal(z.scenes[i])
        world(c, (426, y, 280, 280), s, st, probe=z.probe)
        c.txt(
            f"H{h}    /    {len(occupied(st.objects))} occupied cells",
            566,
            y + 302,
            14,
            DIM,
            "m",
            "center",
        )
        for j, x in enumerate((794, 1163)):
            v = z.views[i][j]
            belief(c, (x, y, 280, 280), v, h, probe=z.probe)
            p = v.forecast["occupancy"][h]
            c.txt(
                f"Mass {p.sum():.2f}    Brier {z.errors[i, j, h]:.4f}",
                x + 140,
                y + 302,
                14,
                MINT if j == 0 else PURPLE,
                "m",
                "center",
            )
        if not i:
            c.line(103, y + 323, 1493, y + 323)
    c.line(103, 921, 1493, 921)
    for i in range(2):
        c.image(z.image[i], 110 + i * 75, 938, 60)
    frames = z.anchor - z.start + 1
    c.txt(
        f"Identical sensor input at H0    /    {z.anchor + 1} full frames    /    {frames} shared frame{'s' if frames > 1 else ''}",
        275,
        953,
        16,
        INK,
        "b",
    )
    c.txt(
        "The event stays fixed. H0–H10 change the maps and Brier scores. Yellow marks the probe.",
        275,
        982,
        15,
        DIM,
    )
    c.button((1208, 946, 125, 41), ("side", 0), "Open A", "mint", 15)
    c.button((1345, 946, 125, 41), ("side", 1), "Open B", "purple", 15)


def replace_goal(scene):
    from dataclasses import replace

    # The paired evaluation does not include a planning target.
    return replace(scene, goal=-1)
