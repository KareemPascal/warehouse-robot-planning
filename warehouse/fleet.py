"""Multi-robot pickup-and-delivery with people moving around the floor.

Discrete-time, deterministic for a given seed, and independent of any GUI so
it can be benchmarked headless (`render.py` only draws its state).

* Orders (items with priority 1-5) appear at random shelf-side cells.
* A task allocator assigns open orders to idle robots (see `assign`).
* Robots plan with A* and execute one cell per tick. Before each move they
  check the next cell; if a robot or a person is there they wait, and after
  `REPLAN_AFTER` blocked ticks they re-plan treating occupied cells as walls.
* Deliveries happen at a packing station (an obstacle cell); a robot delivers
  from any free cell next to it, so several robots can unload at once.
* Robots move one at a time against the live occupancy, so two robots can
  never enter the same cell or swap through each other.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .astar import astar, manhattan
from .grid import MOVES, Cell, Grid

REPLAN_AFTER = 2
AGING_TICKS = 500        # one priority level per 500 ticks waited (best trade-off in the sweep)
SIDESTEP_AFTER = 8


@dataclass
class Order:
    pos: Cell
    prio: int
    created: int
    robot: int | None = None


@dataclass
class Robot:
    rid: int
    pos: Cell
    state: str = "idle"                     # idle | to_item | to_drop
    order: Order | None = None
    path: list[Cell] = field(default_factory=list)
    blocked_for: int = 0


@dataclass
class Stats:
    delivered: int = 0
    created: dict[int, int] = field(default_factory=lambda: {p: 0 for p in range(1, 6)})
    latency: dict[int, list[int]] = field(default_factory=lambda: {p: [] for p in range(1, 6)})
    waits: int = 0
    replans: int = 0
    collisions: int = 0
    moves: int = 0


class Fleet:
    def __init__(self, grid: Grid, n_robots: int = 4, n_people: int = 4, seed: int = 0,
                 order_rate: float = 0.08, strategy: str = "priority",
                 station: Cell | None = None, aging_ticks: float = AGING_TICKS):
        self.rng = np.random.default_rng(seed)
        occ = grid.occ.copy()
        self.station = station or (45, 30)
        occ[self.station] = 1                                   # station is solid
        self.grid = Grid(occ)
        self.dock = [n for n in self.grid.neighbors(self.station)]
        assert self.dock, "station needs at least one free neighbour"
        self.strategy, self.order_rate, self.aging_ticks = strategy, order_rate, aging_ticks
        free = [c for c in self.grid.free_cells()]
        self._free = free
        starts = [free[i] for i in self.rng.choice(len(free), n_robots + n_people, replace=False)]
        self.robots = [Robot(i, starts[i]) for i in range(n_robots)]
        self.people = starts[n_robots:]
        self._heading = [MOVES[self.rng.integers(4)] for _ in self.people]
        # orders spawn next to shelving, like real pick faces
        self._pick_faces = [c for c in free if any(not self.grid.is_free((c[0] + dr, c[1] + dc))
                                                    for dr, dc in MOVES)]
        self.orders: list[Order] = []
        self.t = 0
        self.stats = Stats()

    # ------------------------------------------------------------ helpers
    def occupied(self, exclude: int | None = None) -> set[Cell]:
        cells = {r.pos for r in self.robots if r.rid != exclude}
        return cells | set(self.people)

    def _plan(self, robot: Robot, avoid: set[Cell] = frozenset()) -> None:
        if robot.state == "to_item":
            robot.path = astar(self.grid, robot.pos, robot.order.pos, frozenset(avoid - {robot.order.pos})) or []
        elif robot.state == "to_drop":
            best = None
            for d in sorted(self.dock, key=lambda c: manhattan(c, robot.pos)):
                p = astar(self.grid, robot.pos, d, frozenset(avoid - {d}))
                if p and (best is None or len(p) < len(best)):
                    best = p
            robot.path = best or []
        else:
            robot.path = []

    # ------------------------------------------------------------ allocation
    def assign(self) -> None:
        """Greedy auction: orders are offered in strategy order and each goes to the
        idle robot with the shortest true (BFS) travel distance to it.
        'priority': highest *effective* priority first, where waiting raises
        priority (aging) so low-priority orders cannot starve under load.
        'strict': raw priority only (starves priority-1 orders when overloaded).
        'fifo': oldest first."""
        idle = [r for r in self.robots if r.state == "idle"]
        if not idle:
            return
        if self.strategy == "priority":
            key = lambda o: (-(o.prio + (self.t - o.created) / self.aging_ticks), o.created)
        elif self.strategy == "strict":
            key = lambda o: (-o.prio, o.created)
        else:
            key = lambda o: o.created
        for order in sorted((o for o in self.orders if o.robot is None), key=key):
            if not idle:
                break
            dist = self.grid.distances_to(order.pos)
            robot = min(idle, key=lambda r: (dist[r.pos], r.rid))
            if dist[robot.pos] == np.inf:
                continue
            idle.remove(robot)
            order.robot, robot.order, robot.state = robot.rid, order, "to_item"
            self._plan(robot)

    # ------------------------------------------------------------ dynamics
    def _spawn(self) -> None:
        if self.rng.random() < self.order_rate:
            taken = {o.pos for o in self.orders}
            cell = self._pick_faces[self.rng.integers(len(self._pick_faces))]
            if cell not in taken:
                prio = int(self.rng.choice([1, 2, 3, 4, 5], p=[.3, .25, .2, .15, .1]))
                self.orders.append(Order(cell, prio, self.t))
                self.stats.created[prio] += 1

    def _move_people(self) -> None:
        if self.t % 2:                                          # people walk at half speed
            return
        robots = {r.pos for r in self.robots}
        for i, p in enumerate(self.people):
            options = [self._heading[i]] * 3 + list(MOVES)      # mostly keep walking straight
            for k in self.rng.permutation(len(options)):
                dr, dc = options[k]
                n = (p[0] + dr, p[1] + dc)
                if self.grid.is_free(n) and n not in robots and n not in self.people:
                    self.people[i], self._heading[i] = n, (dr, dc)
                    break

    def _move_robot(self, robot: Robot) -> None:
        if robot.state == "idle":
            return
        if not robot.path:
            self._plan(robot, self.occupied(robot.rid))
            self.stats.replans += 1
            if not robot.path:
                return
        if len(robot.path) == 1:                                # arrived
            self._arrive(robot)
            return
        nxt = robot.path[1]
        if nxt in self.occupied(robot.rid):
            robot.blocked_for += 1
            self.stats.waits += 1
            if robot.blocked_for >= SIDESTEP_AFTER:             # break deadlocks
                options = [n for n in self.grid.neighbors(robot.pos, self.occupied(robot.rid))]
                if options:
                    robot.pos = options[self.rng.integers(len(options))]
                    robot.blocked_for = 0
                    self._plan(robot)
            elif robot.blocked_for >= REPLAN_AFTER:
                self._plan(robot, self.occupied(robot.rid))
                self.stats.replans += 1
            return
        robot.pos, robot.blocked_for = nxt, 0
        robot.path.pop(0)
        self.stats.moves += 1
        if len(robot.path) == 1:
            self._arrive(robot)

    def _arrive(self, robot: Robot) -> None:
        if robot.state == "to_item":
            robot.state = "to_drop"
            self._plan(robot)
        elif robot.state == "to_drop":
            o = robot.order
            self.orders.remove(o)
            self.stats.delivered += 1
            self.stats.latency[o.prio].append(self.t - o.created)
            robot.state, robot.order, robot.path = "idle", None, []

    def step(self) -> None:
        self.t += 1
        self._spawn()
        self._move_people()
        self.assign()
        for robot in self.robots:
            self._move_robot(robot)
        cells = [r.pos for r in self.robots]
        if len(set(cells)) != len(cells) or set(cells) & set(self.people):
            self.stats.collisions += 1

    def run(self, ticks: int) -> "Fleet":
        for _ in range(ticks):
            self.step()
        return self

    def summary(self) -> dict:
        lat = self.stats.latency
        all_lat = [x for v in lat.values() for x in v]
        return {
            "ticks": self.t,
            "delivered": self.stats.delivered,
            "throughput_per_1000": 1000 * self.stats.delivered / max(1, self.t),
            "mean_latency": float(np.mean(all_lat)) if all_lat else None,
            "latency_by_priority": {p: (float(np.mean(v)) if v else None) for p, v in lat.items()},
            # Delivered-only latency hides starvation (undelivered orders drop out),
            # so also report waits that count open orders at their current age.
            "wait_incl_open_by_priority": {
                p: (float(np.mean(v)) if (v := lat[p] + [self.t - o.created for o in self.orders if o.prio == p])
                    else None) for p in range(1, 6)},
            "served_share_by_priority": {
                p: (len(lat[p]) / self.stats.created[p] if self.stats.created[p] else None) for p in range(1, 6)},
            "open_orders": len(self.orders),
            "waits": self.stats.waits,
            "replans": self.stats.replans,
            "collisions": self.stats.collisions,
        }
