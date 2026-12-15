"""A* on the 4-connected occupancy grid."""
from __future__ import annotations

import heapq
import itertools

from .grid import Cell, Grid


def manhattan(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def astar(grid: Grid, start: Cell, goal: Cell,
          blocked: frozenset | set = frozenset()) -> list[Cell] | None:
    """Shortest path start -> goal (both inclusive) avoiding obstacles and
    `blocked` cells (e.g. other robots, people). None if unreachable.

    Manhattan distance is admissible and consistent for unit-cost 4-connected
    moves, so the first time the goal is popped the path is optimal and every
    cell only needs expanding once (closed set).
    """
    if not grid.is_free(start) or not grid.is_free(goal) or goal in blocked:
        return None
    tie = itertools.count()                        # FIFO among equal f-scores
    open_heap = [(manhattan(start, goal), next(tie), start)]
    g = {start: 0}
    parent: dict[Cell, Cell] = {}
    closed: set[Cell] = set()
    while open_heap:
        _, _, cur = heapq.heappop(open_heap)
        if cur == goal:
            path = [cur]
            while cur in parent:
                cur = parent[cur]
                path.append(cur)
            return path[::-1]
        if cur in closed:
            continue                               # stale heap entry
        closed.add(cur)
        for n in grid.neighbors(cur, blocked):
            cand = g[cur] + 1
            if cand < g.get(n, 1 << 30):
                g[n], parent[n] = cand, cur
                heapq.heappush(open_heap, (cand + manhattan(n, goal), next(tie), n))
    return None
