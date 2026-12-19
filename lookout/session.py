"""One serial inference worker owns the filter. Rendering only reads snapshots."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np

from .mpc import Decision, Graph, poses_for
from .scenes import Request
from .world import PublicFrame, State


@dataclass
class View:
    request: Request
    states: tuple
    sensor: PublicFrame
    decision: Decision
    plan: np.ndarray
    poses: np.ndarray
    forecast: dict
    prior: dict | None
    runtime: float
    outcome: str
    mode: str

    def next_request(self, override=None):
        q = self.request
        return replace(
            q, moves=q.moves + (int(self.plan[0] if override is None else override),)
        )


class Runner:
    def __init__(self, engine):
        self.engine = engine
        self.last = None
        self.belief = None

    def run(self, q):
        tick = time.perf_counter()
        q.validate()
        s = q.scene
        wall = s.grid()
        start = q.start
        old = self.last
        extend = (
            old is not None
            and old.scene == s
            and old.start == start
            and q.moves[: len(old.moves)] == old.moves
        )
        if extend:
            states = list(self.states)
            left = len(old.moves)
            frames = []
            b = self.belief
        else:
            states = [State.start(s)]
            left = 0
            frames = [] if start else [states[0].sense(wall)]
            b = None
        for action in q.moves[left:]:
            st = states[-1].advance(wall, action)
            states.append(st)
            if len(states) - 1 >= start:
                frames.append(st.sense(wall))
        if frames:
            actions = q.moves[left if extend else start :]
            prior = None
            # Keep the pre-sensor H1 from the previous belief, for the Prior switch.
            # It is independent of the current detections. Reuse the exact previous
            # first-action branch on an ordinary single tick.
            if len(frames) > 1:
                b = self.engine.assimilate(b, actions[:-1], frames[:-1])
                prev = self.engine.imagine(b, frames[-2], np.array([[actions[-1]]], int))
                prior = {k: v[0, 1] for k, v in prev.items()}
            elif extend:
                idx = actions[-1]
                if self.graph.refs[idx, 0] == idx:
                    prior = {k: v[idx, 1] for k, v in self.out.items()}
                else:
                    prev = self.engine.imagine(b, self.obs, np.array([[idx]], int))
                    prior = {k: v[0, 1] for k, v in prev.items()}
            b = self.engine.assimilate(b, actions[-1:] if b is not None else (), frames[-1:])
            obs = frames[-1]
            graph = Graph(obs, s.goal)
            out = self.engine.imagine(b, obs, graph.refs)
        else:
            graph, out, obs, prior = self.graph, self.out, self.obs, self.prior
        decision = graph.plan(out, q.ctrl)
        plan, poses = decision.actions, decision.poses
        mode = "MPC"
        if q.scripted:
            mode = "Replay"
            plan = np.full(10, 4, int)
            actual = s.prefix[len(q.moves) : len(q.moves) + 10]
            plan[: len(actual)] = actual
            poses = poses_for(graph.root, graph.dest, plan)
        chosen = np.flatnonzero(np.all(graph.refs == plan, axis=1))
        if len(chosen):
            result = {k: v[chosen[0]] for k, v in out.items()}
        else:
            r = self.engine.imagine(b, obs, plan[None, :])
            result = {k: v[0].copy() for k, v in r.items()}
            # Preserve an identical root even across different inference batch shapes.
            for k in result:
                result[k][0] = out[k][0, 0]
        # Replay prefixes follow the original data convention, including contacts.
        status = ""
        if not (q.scripted or q.anchored):
            if states[-1].contact:
                status = "Vertex contact" if states[-1].contact & 1 else "Edge swap"
            elif obs.robot == s.goal:
                status = "Goal reached"
        self.prior = prior
        self.last, self.belief, self.states, self.graph, self.out, self.obs = (
            q,
            b,
            tuple(states),
            graph,
            out,
            obs,
        )
        return View(
            q,
            self.states,
            obs,
            decision,
            plan,
            poses,
            result,
            prior,
            1000 * (time.perf_counter() - tick),
            status,
            mode,
        )
