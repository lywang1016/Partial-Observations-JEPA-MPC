"""Finite-horizon, pose-aware MPC. No simulator objects or hidden labels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from jepa import world as w

from .world import distance, geometry, number

DISCOUNT = 0.75
POSE = np.arange(256)
SRC = POSE[:, None] % 64
ACT = np.arange(5)
REVERSE = np.array([1, 0, 3, 2, 4])
B = np.arange(5)
VIEWS = w.FOV.reshape(256, 64).astype(float)


@dataclass(frozen=True)
class Controls:
    horizon: int = 10
    risk: int = 20
    explore: int = 30

    def validate(self):
        if (
            not number(self.horizon, 11)
            or self.horizon < 1
            or not number(self.risk, 101)
            or not number(self.explore, 101)
        ):
            raise ValueError("Horizon must be 1 to 10. Both weights must be 0 to 100.")
        return self


@dataclass
class Decision:
    first: int
    actions: np.ndarray
    poses: np.ndarray
    cost: np.ndarray
    vertex: np.ndarray
    swap: np.ndarray
    direct: np.ndarray
    scores: np.ndarray
    looks: np.ndarray
    plain: int
    plain_cost: np.ndarray


def poses_for(pose, dest, actions):
    path = [pose]
    for a in actions:
        path.append(int(dest[path[-1], a]))
    return np.array(path)


class Graph:
    def __init__(self, obs, goal):
        self.goal = goal
        self.root = obs.face * 64 + obs.robot
        world = geometry(obs.wall)
        self.d = distance(obs.wall, goal)
        heading = np.where(ACT == w.WAIT, POSE[:, None] // 64, ACT)
        self.dest = world[SRC, ACT] + 64 * heading
        self.cell = self.dest % 64
        self.mask = VIEWS * (1 - obs.wall.ravel())
        self.done = POSE % 64 == goal
        # Stable tie order puts a real WAIT before a redundant wall contact.
        self.turn = (self.cell == SRC) & (ACT != w.WAIT)
        self.priority = self.turn * 5 + ACT
        self.refs = np.full((5, 10), w.WAIT, int)
        p = self.root % 64
        if p != goal:
            self.refs[:, 0] = ACT
            p = world[p, ACT]
            for t in range(1, 10):
                a = np.where(p == goal, w.WAIT, self.d[world[p]].argmin(1))
                self.refs[:, t] = a
                p = world[p, a]

    def plan(self, out, options):
        """5 branches, each with its own H1 action, then a shortest reference.

        The optional bonus pays once for one future look, chosen in the DP.
        spent = no bonus left. available = one opportunity remains.
        Obstacles are exogenous in this environment.
        """
        options.validate()
        H = options.horizon
        p = out["occupancy"][:, 1 : H + 1].astype(float)
        motion = out["motion"][:, 1 : H + 1]
        benefit = (p * (1 - p)) @ self.mask.T
        v = np.broadcast_to(self.d[POSE % 64].astype(float), (5, 256))
        spent = available = v
        policies = []
        first = self.root
        weight = options.explore / 10
        for t in reversed(range(H)):
            # flow at source u ending with movement v -> u, for robot u -> v.
            vertex = p[:, t][:, self.cell]
            edge = p[:, t][:, SRC] * motion[:, t][:, SRC, REVERSE]
            swap = np.where(self.cell == SRC, 0.0, edge)
            stage = 1 + options.risk * np.minimum(1, vertex + swap)
            gain = benefit[:, t][:, self.dest]
            gain = np.where(self.cell == self.goal, 0.0, gain)
            gain *= DISCOUNT**t
            q0 = stage + spent[:, self.dest]
            qlater = stage + available[:, self.dest]
            qnow = q0 - weight * gain
            take = (qnow <= qlater + 1e-10) & (gain > 0) & (weight > 0)
            q = np.minimum(qnow, qlater)
            for vals in (q0, q):
                vals[:, self.done, :] = np.inf
                vals[:, self.done, w.WAIT] = 0

            def min_action(vals):
                m = vals.min(2)
                a = np.where(vals <= m[..., None] + 1e-10, self.priority, 99).argmin(2)
                return m, a

            spent, a0 = min_action(q0)
            available, a = min_action(q)
            policies.append((a0, a, take, gain))

        def root_choice(vals):
            cost = vals[B, first, B]
            which = np.where(cost <= cost.min() + 1e-10, self.priority[first], 99).argmin()
            return int(which), cost

        choice, cost = root_choice(q)
        plain, cost0 = root_choice(q0)
        actions = np.full((5, 10), w.WAIT, int)
        looks = np.zeros(5, int)
        scores = np.zeros(5, float)
        for i in B:
            pose = first
            for t, (a0, a, take, gain) in enumerate(reversed(policies)):
                if self.done[pose]:
                    break
                cmd = i if not t else (a0 if looks[i] else a)[i, pose]
                if not looks[i] and take[i, pose, cmd]:
                    looks[i] = t + 1
                    scores[i] = gain[i, pose, cmd]
                actions[i, t] = cmd
                pose = self.dest[pose, cmd]
        plan = actions[choice]
        return Decision(
            choice,
            plan,
            poses_for(first, self.dest, plan),
            cost,
            vertex[B, first, B],
            swap[B, first, B],
            gain_at_root(self, benefit),
            scores,
            looks,
            plain,
            cost0,
        )


def gain_at_root(graph, benefit):
    dst = graph.dest[graph.root]
    return np.where(dst % 64 == graph.goal, 0.0, benefit[B, 0, dst])
