"""Occupancy grid shared by the mapper, planners, RL environment and fleet sim."""
from __future__ import annotations

import collections
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MAP = ROOT / "maps" / "warehouse_50x50.npy"

# 4-connected moves: up, down, left, right
MOVES: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))
Cell = tuple[int, int]


class Grid:
    """Binary occupancy grid: 1 = obstacle (shelving/walls), 0 = free floor."""

    def __init__(self, occupancy: np.ndarray):
        self.occ = np.asarray(occupancy, dtype=np.uint8)
        self.rows, self.cols = self.occ.shape
        self._dist_cache: dict[Cell, np.ndarray] = {}

    @classmethod
    def load(cls, path: str | Path = DEFAULT_MAP) -> "Grid":
        return cls(np.load(path))

    def in_bounds(self, cell: Cell) -> bool:
        r, c = cell
        return 0 <= r < self.rows and 0 <= c < self.cols

    def is_free(self, cell: Cell) -> bool:
        return self.in_bounds(cell) and self.occ[cell] == 0

    def neighbors(self, cell: Cell, blocked: frozenset | set = frozenset()):
        r, c = cell
        for dr, dc in MOVES:
            n = (r + dr, c + dc)
            if self.is_free(n) and n not in blocked:
                yield n

    def free_cells(self) -> list[Cell]:
        return [tuple(map(int, rc)) for rc in np.argwhere(self.occ == 0)]

    def distances_to(self, goal: Cell) -> np.ndarray:
        """Exact shortest-path (geodesic) distance from every cell to `goal`
        by BFS; obstacles/unreachable cells are +inf. Cached per goal."""
        if goal not in self._dist_cache:
            d = np.full(self.occ.shape, np.inf)
            if self.is_free(goal):
                d[goal] = 0
                q = collections.deque([goal])
                while q:
                    cur = q.popleft()
                    for n in self.neighbors(cur):
                        if d[n] == np.inf:
                            d[n] = d[cur] + 1
                            q.append(n)
            self._dist_cache[goal] = d
        return self._dist_cache[goal]

    def local_patch(self, cell: Cell, radius: int = 2) -> np.ndarray:
        """(2r+1)^2 occupancy window centred on `cell`; outside the map = 1."""
        size = 2 * radius + 1
        padded = np.pad(self.occ, radius, constant_values=1)
        r, c = cell
        return padded[r:r + size, c:c + size]
