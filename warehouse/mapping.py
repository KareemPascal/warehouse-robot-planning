"""Occupancy-grid mapping with a simulated range sensor (log-odds Bayes filter).

A robot that starts with no map drives around the warehouse, casts sensor
beams, and fuses each reading into a log-odds grid. Two exploration
strategies are compared:

* random walk: the robot moves to a random free neighbour each step
* frontier:    the robot plans (BFS over cells it *believes* are free) to the
               nearest frontier, a known-free cell next to unexplored space
               (Yamauchi, 1997)
"""
from __future__ import annotations

import collections
import math

import numpy as np

from .grid import MOVES, Cell, Grid

L_OCC = math.log(0.9 / 0.1)      # inverse sensor model: beam endpoint hit an obstacle
L_FREE = math.log(0.3 / 0.7)     # cells the beam passed through
L_CLAMP = 20.0
P_FREE, P_OCC = 0.4, 0.6         # classification thresholds
UNKNOWN, FREE, OCC = -1, 0, 1


class OccupancyMapper:
    def __init__(self, truth: Grid, start: Cell, rng: np.random.Generator,
                 beams: int = 9, fov: float = math.pi / 2, max_range: int = 20):
        self.truth, self.rng = truth, rng
        self.pos, self.heading = start, rng.uniform(0, 2 * math.pi)
        self.beams, self.fov, self.max_range = beams, fov, max_range
        self.log_odds = np.zeros(truth.occ.shape)
        self.sense()

    # ----------------------------------------------------------- sensing
    def sense(self) -> None:
        r0, c0 = self.pos
        for ang in self.heading + np.linspace(-self.fov / 2, self.fov / 2, self.beams):
            seen = set()
            for d in range(1, self.max_range + 1):
                cell = (int(round(r0 + d * math.sin(ang))), int(round(c0 + d * math.cos(ang))))
                if not self.truth.in_bounds(cell):
                    break
                if cell in seen:
                    continue
                seen.add(cell)
                if self.truth.occ[cell]:
                    self.log_odds[cell] += L_OCC
                    break
                self.log_odds[cell] += L_FREE
        np.clip(self.log_odds, -L_CLAMP, L_CLAMP, out=self.log_odds)
        self.log_odds[self.pos] = -L_CLAMP          # the robot is standing on it

    def belief(self) -> np.ndarray:
        """Per-cell class: FREE / OCC / UNKNOWN."""
        p = 1.0 / (1.0 + np.exp(-self.log_odds))
        out = np.full(p.shape, UNKNOWN)
        out[p < P_FREE] = FREE
        out[p > P_OCC] = OCC
        return out

    # ----------------------------------------------------------- moving
    def _move(self, nxt: Cell) -> None:
        dr, dc = nxt[0] - self.pos[0], nxt[1] - self.pos[1]
        self.heading = math.atan2(dr, dc)
        self.pos = nxt

    def step_random(self) -> None:
        options = list(self.truth.neighbors(self.pos))
        if options:
            self._move(options[self.rng.integers(len(options))])
        else:
            self.heading += math.pi / 2
        self.sense()

    def step_frontier(self) -> bool:
        """One step toward the nearest frontier. False when none remain."""
        bel = self.belief()

        def is_frontier(cell):
            r, c = cell
            return any(0 <= r + dr < bel.shape[0] and 0 <= c + dc < bel.shape[1]
                       and bel[r + dr, c + dc] == UNKNOWN for dr, dc in MOVES)

        r0, c0 = self.pos
        for dr, dc in MOVES:                      # standing on a frontier: look at it
            n = (r0 + dr, c0 + dc)
            if self.truth.in_bounds(n) and bel[n] == UNKNOWN:
                self.heading = math.atan2(dr, dc)
                self.sense()
                return True

        parent = {self.pos: None}
        q = collections.deque([self.pos])
        target = None
        while q:
            cur = q.popleft()
            if cur != self.pos and is_frontier(cur):
                target = cur
                break
            for dr, dc in MOVES:
                n = (cur[0] + dr, cur[1] + dc)
                if n not in parent and self.truth.in_bounds(n) and bel[n] == FREE:
                    parent[n] = cur
                    q.append(n)
        if target is None:
            return False                          # map complete
        while parent[target] != self.pos:         # first step of the BFS path
            target = parent[target]
        if self.truth.is_free(target):
            self._move(target)
        else:                                     # belief was wrong: re-sense
            self.heading = math.atan2(target[0] - self.pos[0], target[1] - self.pos[1])
        self.sense()
        return True

    # ----------------------------------------------------------- scoring
    def scores(self) -> dict:
        """Coverage = share of truly free cells mapped FREE.
        False-occupied = truly free cells wrongly mapped OCC (would block planning)."""
        bel, occ = self.belief(), self.truth.occ
        free = occ == 0
        return {
            "coverage": float((bel[free] == FREE).mean()),
            "false_occupied": float((bel[free] == OCC).mean()),
            "false_free": float((bel[occ == 1] == FREE).mean()),
        }


def explore(truth: Grid, strategy: str, steps: int, seed: int, record_every: int = 25):
    """Run one exploration; returns (mapper, curve of (step, coverage))."""
    rng = np.random.default_rng(seed)
    free = truth.free_cells()
    mapper = OccupancyMapper(truth, free[rng.integers(len(free))], rng)
    mapper.steps_taken = 0
    curve = [(0, mapper.scores()["coverage"])]
    for t in range(1, steps + 1):
        if strategy == "random":
            mapper.step_random()
        elif not mapper.step_frontier():
            curve.append((t, mapper.scores()["coverage"]))
            break
        mapper.steps_taken = t
        if t % record_every == 0:
            curve.append((t, mapper.scores()["coverage"]))
    return mapper, curve
