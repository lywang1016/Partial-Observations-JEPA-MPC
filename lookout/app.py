"""Native Pygame application. One worker serializes observation and inference."""

from __future__ import annotations

import secrets
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pygame as pg

from .art import Canvas, H, W, where
from .compare import compare
from .dialogs import EDIT, get_request, inventory, jump, modal
from .editor import Editor
from .panels import SLIDES, dashboard
from .scenes import OUT, challenge, load, open_scene, other, save
from .session import Runner
from .world import random_scene


class App:
    def __init__(self, engine, q, size=None):
        pg.display.init()
        pg.font.init()
        pg.display.set_caption("JEPA   /   Active perception    •    Partial observations")
        self.screen_size = pg.display.get_desktop_sizes()[0]
        sw, sh = self.screen_size
        scale = min(1, (sw - 50) / W, (sh - 100) / H)
        self.win_size = size or (max(800, int(W * scale)), max(485, int(H * scale)))
        self.full = False
        self.screen = pg.display.set_mode(self.win_size, pg.RESIZABLE)
        self.clock = pg.time.Clock()
        self.c = Canvas()
        self.c.s.fill("#0A111C")
        self.c.txt("Opening the first scene…", 800, 485, 24, anchor="center")
        self.present()
        self.running = True
        self.playing = False
        self.speed = 1
        self.path = True
        self.truth = True
        self.sync = False
        self.mode = "Prob"
        self.h = 0
        self.cat = self.page = 0
        self.digits = ""
        self.report = None
        self.pairjob = None
        self.slide = self.notice = self.job = self.modal = self.editor = None
        self.now = self.last = pg.time.get_ticks()
        self.engine = engine
        self.runner = Runner(engine)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="front-jepa")
        self.view = self.pool.submit(self.runner.run, q).result()

    def resize(self):
        sw, sh = self.screen.get_size()
        scale = min(sw / W, sh / H)
        dest = pg.Rect(0, 0, max(1, int(W * scale)), max(1, int(H * scale)))
        dest.center = (sw // 2, sh // 2)
        return dest

    def mouse(self, p):
        r = self.resize()
        return (p[0] - r.x) * W // r.w, (p[1] - r.y) * H // r.h

    def present(self):
        r = self.resize()
        self.screen.fill("#080F18")
        image = pg.transform.smoothscale(self.c.s, r.size) if r.size != (W, H) else self.c.s
        self.screen.blit(image, r)
        pg.display.flip()

    def draw(self, mouse=None):
        self.c.mouse = mouse if mouse is not None else self.mouse(pg.mouse.get_pos())
        dashboard(self.c, self)
        if self.modal:
            modal(self.c, self)

    def message(self, s):
        self.notice = str(s), self.now + 4300

    def capture(self):
        folder = OUT / "screenshots"
        folder.mkdir(exist_ok=True, parents=True)
        f = folder / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".png")
        pg.image.save(self.c.s, str(f))
        self.message("Screenshot saved    /    " + f.name)
        print("Saved", f, flush=True)

    def hide(self):
        if self.modal == "save":
            pg.key.stop_text_input()
        self.modal = None
        self.slide = None
        self.notice = None

    def submit(self, q, reset=True):
        if self.job:
            return
        q.validate()
        self.hide()
        if reset:
            self.h = 0
        self.job = self.pool.submit(self.runner.run, q)

    def open_compare(self, index):
        self.inspect = 1
        self.playing = False
        self.hide()
        if self.report is not None and self.report.index == index:
            self.inspect = (0, 0, 2, 1)[self.report.task]
            self.modal = "compare"
        else:
            self.pairjob = self.pool.submit(compare, self.engine, index)
            self.message("Replaying both histories with the recorded H10 plan…")

    def collect(self, block=False):
        if self.pairjob and (block or self.pairjob.done()):
            f = self.pairjob
            self.pairjob = None
            self.notice = None
            try:
                self.report = f.result()
                self.inspect = (0, 0, 2, 1)[self.report.task]
                self.modal = "compare"
            except Exception as err:
                traceback.print_exc()
                self.message(err)

        if self.job and (block or self.job.done()):
            f = self.job
            self.job = None
            try:
                previous = self.view
                self.view = f.result()
                if self.view.outcome or (
                    previous.request.scripted and self.view.request.anchored
                ):
                    self.playing = False
                if (
                    self.playing
                    and len(self.view.request.moves) - len(self.view.request.scene.prefix) >= 64
                ):
                    self.playing = False
                    self.message("64 live moves reached. Step manually or reset.")
                self.last = pg.time.get_ticks()
            except Exception as err:
                self.playing = False
                traceback.print_exc()
                self.message(err)

    def adjust(self, x):
        name = self.slide[0]
        left, _, length, _ = SLIDES[name]
        u = max(0, min(1, (x - left) / length))
        self.slide = name, (1 + round(u * 9) if name == "horizon" else round(u * 100))

    def begin_save(self, q, editing):
        self.target = q.validate()
        self.saving_edit = editing
        self.name = q.scene.name[:50]
        self.modal = "save"
        self.replace_text = True
        pg.key.start_text_input()

    def action(self, key):
        q = self.view.request
        s = q.scene
        if key == "fullscreen":
            self.full = not self.full
            if self.full:
                self.win_size = self.screen.get_size()
            self.screen = pg.display.set_mode(
                self.screen_size if self.full else self.win_size,
                pg.FULLSCREEN if self.full else pg.RESIZABLE,
            )
            return
        if key == "capture":
            self.capture()
            return
        if key == "close":
            if self.modal:
                back = self.modal == "save" and self.saving_edit
                self.hide()
                if back:
                    self.modal = "edit"
            else:
                self.running = False
            return
        if self.pairjob:
            return
        if key == "play":
            if not self.view.outcome:
                self.playing = not self.playing
                self.last = 0
            return
        if key == "speed":
            self.speed = {0.5: 1, 1: 2, 2: 4, 4: 0.5}[self.speed]
            return
        if key in ("truth", "path", "sync"):
            setattr(self, key, not getattr(self, key))
            return
        if key == "mode":
            self.mode = {"Prob": "Motion", "Motion": "Heading", "Heading": "Prob"}[self.mode]
            return
        if key == "prior" and self.view.prior is not None:
            self.h = -1
            self.playing = False
            return
        if key == "now":
            self.h = 0
            return
        if isinstance(key, tuple) and key[0] == "h":
            self.h = key[1]
            self.playing = False
            return
        if self.job:
            self.playing = False
            self.message("Finishing the current forecast. Try again in a moment.")
            return
        self.playing = False
        self.notice = None
        if key == "step" or isinstance(key, tuple) and key[0] == "manual":
            if not self.view.outcome:
                self.submit(self.view.next_request(None if key == "step" else key[1]))
        elif key == "back" and q.moves:
            self.submit(replace(q, moves=q.moves[:-1], since=min(q.since, len(q.moves) - 1)))
        elif key == "reset":
            self.submit(replace(q, moves=s.prefix, since=0))
        elif key == "replay":
            self.submit(replace(q, moves=(), since=0, forget=False))
            self.playing = True
        elif key == "forget":
            self.submit(replace(q, moves=s.prefix, forget=not q.forget, since=0))
        elif key == "cold" and q.moves:
            self.submit(replace(q, forget=False, since=0 if q.start else len(q.moves)))
        elif key == "compare" and s.pair.startswith("pair/"):
            self.open_compare(int(s.pair.split("/")[1]))
        elif key == "featured":
            self.submit(open_scene(challenge(421), q.ctrl))
        elif key == "jump" and self.digits:
            jump(self, int(self.digits))
            self.digits = ""
        elif key == "random":
            self.submit(open_scene(random_scene(secrets.randbelow(10_000_000)), q.ctrl))
        elif key == "other":
            self.submit(replace(open_scene(other(s), q.ctrl), forget=q.forget))
        elif key == "library":
            self.cats = inventory()
            self.digits = ""
            self.cat = min(self.cat, len(self.cats) - 1)
            self.page = 0
            self.modal = "library"
        elif key == "edit":
            self.editor = Editor(q, self.view.states[-1])
            self.modal = "edit"
        elif key == "help":
            self.modal = "help"
        elif key == "save":
            self.begin_save(q, False)
        elif key in ("prev", "next"):
            self.page = min(
                max(0, self.page + (-1 if key == "prev" else 1)),
                max(0, (len(self.cats[self.cat][1]) - 1) // 7),
            )
        elif key == "remove":
            self.editor.remove()
        elif key == "clear":
            self.editor.clear()
        elif key == "undo":
            self.editor.undo()
        elif key in ("saveedit", "apply"):
            new = open_scene(self.editor.commit(), q.ctrl)
            if key == "apply":
                self.submit(new)
            else:
                self.begin_save(new, True)
        elif key == "commit":
            file = save(self.target, self.name)
            self.hide()

            print("Saved", file, flush=True)
            if self.saving_edit:
                self.submit(load(file))
            self.message("Saved to My scenes    /    " + self.name.strip())
        elif isinstance(key, tuple):
            k, i = key[:2]
            if k == "cat":
                self.cat, self.page = i, 0
                self.digits = ""
            elif k == "open":
                source = self.cats[self.cat][1][self.page * 7 + i][2]
                self.submit(get_request(source, key[2], q.ctrl))
            elif k == "slider":
                self.slide = (i, getattr(q.ctrl, i))
            elif k == "horizon":
                self.submit(replace(q, ctrl=replace(q.ctrl, horizon=i)), False)
            elif k == "image":
                self.channel, self.modal = i, "image"
            elif k == "direction":
                self.editor.turn(i)
            elif k == "tool":
                self.editor.select(i)
            elif k == "shape":
                self.editor.resize(i)
            elif k == "inspect":
                self.inspect = i
            elif k == "side":
                self.submit(open_scene(challenge(self.report.index, i), q.ctrl))

    def keyboard(self, e):
        k = e.key
        if k == pg.K_ESCAPE:
            self.action("close")
        elif k == pg.K_F11:
            self.action("fullscreen")
        elif self.modal == "save":
            if k in (pg.K_RETURN, pg.K_KP_ENTER):
                self.action("commit")
            elif k == pg.K_BACKSPACE:
                self.name = "" if self.replace_text else self.name[:-1]
                self.replace_text = False
            elif k == pg.K_a and e.mod & pg.KMOD_CTRL:
                self.name = ""
                self.replace_text = False
        elif k == pg.K_s:
            self.capture()
        elif self.modal == "edit":
            if k == pg.K_z and e.mod & pg.KMOD_CTRL:
                self.editor.undo()
            if k == pg.K_r:
                self.editor.turn([3, 2, 0, 1][self.editor.direction])
        elif self.modal == "compare":
            if k in (pg.K_LEFT, pg.K_LEFTBRACKET):
                self.inspect = max(0, self.inspect - 1)
            if k in (pg.K_RIGHT, pg.K_RIGHTBRACKET):
                self.inspect = min(10, self.inspect + 1)
            if k == pg.K_HOME:
                self.inspect = 0
            if k == pg.K_c:
                self.action("close")
        elif self.modal == "library":
            if pg.K_0 <= k <= pg.K_9:
                self.digits = (self.digits + str(k - pg.K_0))[:6]
            if k == pg.K_BACKSPACE:
                self.digits = self.digits[:-1]
            if k in (pg.K_RETURN, pg.K_KP_ENTER):
                self.action("jump")
            if k in (pg.K_RIGHT, pg.K_PAGEDOWN):
                self.action("next")
            if k in (pg.K_LEFT, pg.K_PAGEUP):
                self.action("prev")
        elif not self.modal:
            keys = {
                pg.K_SPACE: "play",
                pg.K_n: "step",
                pg.K_b: "back",
                pg.K_r: "reset",
                pg.K_g: "random",
                pg.K_e: "edit",
                pg.K_o: "library",
                pg.K_l: "save",
                pg.K_F1: "help",
                pg.K_m: "mode",
                pg.K_t: "truth",
                pg.K_y: "sync",
                pg.K_UP: ("manual", 0),
                pg.K_DOWN: ("manual", 1),
                pg.K_LEFT: ("manual", 2),
                pg.K_RIGHT: ("manual", 3),
                pg.K_w: ("manual", 4),
                pg.K_HOME: "now",
                pg.K_LEFTBRACKET: ("h", max(0, self.h - 1)),
                pg.K_RIGHTBRACKET: ("h", min(10, self.h + 1)),
            }
            if k == pg.K_c and self.view.request.scene.pair.startswith("pair/"):
                self.action("compare")
            if k == pg.K_x and self.view.request.scene.pair:
                self.action("other")
            if k == pg.K_f and self.view.request.scene.cut:
                self.action("forget")
            if k in keys:
                self.action(keys[k])
            if pg.K_0 <= k <= pg.K_9:
                self.action(("horizon", k - pg.K_0 or 10))

    def event(self, e):
        if e.type == pg.QUIT:
            self.running = False
        elif e.type == pg.KEYDOWN:
            self.keyboard(e)
        elif e.type == pg.TEXTINPUT and self.modal == "save":
            if self.replace_text:
                self.name = ""
                self.replace_text = False
            self.name = (self.name + e.text)[:50]
        elif e.type == pg.DROPFILE and not self.job and not self.pairjob:
            self.playing = False
            self.submit(load(Path(e.file)))
        elif e.type == pg.MOUSEWHEEL:
            if self.modal == "compare":
                self.inspect = max(0, min(10, self.inspect - e.y))
            elif self.modal == "library":
                self.action("prev" if e.y > 0 else "next")
            elif not self.modal:
                self.action(("h", max(0, min(10, self.h - e.y))))
        elif e.type == pg.MOUSEBUTTONDOWN and e.button in (1, 3):
            p = self.mouse(e.pos)
            if self.modal == "edit" and where(EDIT, p) is not None:
                self.editor.begin(where(EDIT, p), e.button == 3)
            elif e.button == 1:
                for b, key in reversed(self.c.buttons):
                    if b.collidepoint(p):
                        self.action(key)
                        if self.slide:
                            self.adjust(p[0])
                        break
        elif e.type == pg.MOUSEMOTION:
            p = self.mouse(e.pos)
            if self.slide:
                self.adjust(p[0])
            if self.modal == "edit" and self.editor.brush is not None:
                z = where(EDIT, p)
                if z is not None:
                    self.editor.apply(z)
        elif e.type == pg.MOUSEBUTTONUP:
            if self.editor:
                self.editor.brush = None
            if self.slide:
                self.adjust(self.mouse(e.pos)[0])
                k, n = self.slide
                self.slide = None
                q = self.view.request
                self.submit(replace(q, ctrl=replace(q.ctrl, **{k: n})), False)

    def loop(self):
        while self.running:
            self.now = pg.time.get_ticks()
            oldmodal = self.modal
            self.collect()
            if self.modal != oldmodal:
                self.draw()
            for e in pg.event.get():
                try:
                    before = self.modal
                    self.event(e)
                    if self.modal != before:
                        self.draw()
                except Exception as err:
                    self.playing = False
                    self.message(err)
            if (
                self.playing
                and not self.job
                and not self.pairjob
                and not self.modal
                and not self.view.outcome
                and self.now - self.last >= 950 / self.speed
            ):
                self.submit(self.view.next_request())
            self.draw()
            self.present()
            self.clock.tick(40)

    def shutdown(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        from .art import font, label

        font.cache_clear()
        label.cache_clear()
        pg.quit()
