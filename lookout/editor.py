"""Two editor slots. An absent body has no anchor until placement."""

from dataclasses import replace

from .scenes import copy_live
from .world import Scene, occupied, tiles


class Editor:
    def __init__(self, q, state):
        s = copy_live(q, state)
        self.scene = replace(s, objects=s.objects + ((-1, 2, 1),) * (2 - len(s.objects)))
        self.stack = []
        self.brush = None
        self.direction = s.face
        self.tool = 2

    def commit(self):
        return replace(
            self.scene, objects=tuple(o for o in self.scene.objects if o[0] >= 0)
        ).validate()

    def push(self):
        self.stack.append(self.scene)
        self.stack = self.stack[-100:]

    def select(self, i):
        self.tool = i
        if i == 0:
            self.direction = self.scene.face
        if i >= 4:
            self.direction = self.scene.objects[i - 4][1]

    def clear(self):
        self.push()
        self.scene = Scene("Custom scene", (), -1, 3, -1, ((-1, 3, 1), (-1, 2, 1)))
        self.select(0)

    def undo(self):
        if self.stack:
            self.scene = self.stack.pop()
            self.select(self.tool)

    def begin(self, p, right):
        self.push()
        self.brush = 3 if right else self.tool
        try:
            self.apply(p)
        finally:
            if self.brush not in (2, 3):
                self.brush = None

    def check(self, bodies, i):
        loc = tiles(bodies[i])
        if 64 in loc:
            raise ValueError(
                "The bar extends off the board. Place its left or top end one cell inward."
            )
        if set(loc) & set(
            (*self.scene.walls, self.scene.robot, self.scene.goal, *tiles(bodies[1 - i]))
        ):
            raise ValueError(
                "The body needs free cells. Move it or erase the obstruction first."
            )

    def apply(self, p):
        t = self.brush
        s = self.scene
        walls = set(s.walls)
        r, f, g = s.robot, s.face, s.goal
        bodies = list(s.objects)
        if t == 3:
            walls.discard(p)
            if r == p:
                r = -1
            if g == p:
                g = -1
            for i, o in enumerate(bodies):
                if p in tiles(o):
                    bodies[i] = (-1, *o[1:])
        elif t == 2:
            if p in (r, g, *occupied(bodies)):
                return
            walls.add(p)
        elif t in (0, 1):
            if p in walls or p in occupied(bodies) or p == (r if t == 1 else g):
                raise ValueError("Choose a free cell or right-click to erase.")
            if t == 0:
                r, f = p, self.direction
            else:
                g = p
        elif t in (4, 5):
            i = t - 4
            bodies[i] = (p, self.direction, bodies[i][2])
            self.check(bodies, i)
        self.scene = Scene("Custom scene", tuple(sorted(walls)), r, f, g, tuple(bodies))

    def turn(self, h):
        if self.tool not in (0, 4, 5):
            return
        self.push()
        self.direction = h
        s = self.scene
        if self.tool == 0:
            self.scene = replace(s, face=h)
        else:
            b = list(s.objects)
            i = self.tool - 4
            b[i] = (b[i][0], h, b[i][2])
            self.scene = replace(s, objects=tuple(b))

    def resize(self, k):
        if self.tool not in (4, 5):
            return
        s = self.scene
        b = list(s.objects)
        i = self.tool - 4
        b[i] = (*b[i][:2], k)
        self.check(b, i)
        self.push()
        self.scene = replace(s, objects=tuple(b))

    def remove(self):
        if self.tool not in (4, 5):
            return
        self.push()
        b = list(self.scene.objects)
        i = self.tool - 4
        b[i] = (-1, *b[i][1:])
        self.scene = replace(self.scene, objects=tuple(b))
