import numpy as np
import pytest

from warehouse.astar import astar
from warehouse.fleet import Fleet
from warehouse.grid import Grid
from warehouse.mapping import explore
from warehouse.nav import NavEnv, pso_tune, sample_pairs


@pytest.fixture(scope="module")
def grid():
    return Grid.load()


def test_astar_matches_bfs_shortest_path(grid):
    for start, goal in sample_pairs(grid, 150, seed=7, min_dist=1):
        path = astar(grid, start, goal)
        assert path[0] == start and path[-1] == goal
        assert len(path) - 1 == grid.distances_to(goal)[start]          # optimal
        for a, b in zip(path, path[1:]):                                # legal moves
            assert abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1 and grid.is_free(b)


def test_astar_respects_blocked_cells_and_unreachable_goals():
    g = Grid(np.array([[0, 0, 0],
                       [1, 1, 0],
                       [0, 0, 0]]))
    assert len(astar(g, (0, 0), (2, 0))) == 7
    assert astar(g, (0, 0), (2, 0), blocked={(1, 2)}) is None
    assert astar(g, (0, 0), (1, 0)) is None                            # goal is a wall
    assert astar(g, (0, 0), (0, 0)) == [(0, 0)]


def test_frontier_exploration_maps_everything_without_errors(grid):
    mapper, curve = explore(grid, "frontier", steps=2000, seed=0)
    s = mapper.scores()
    assert s["coverage"] == 1.0 and s["false_occupied"] == 0.0 and s["false_free"] == 0.0
    assert curve[-1][0] < 2000                                         # terminated by itself


def test_geodesic_shaping_rewards_the_shortest_path(grid):
    env = NavEnv(grid, shaping="geodesic")
    start, goal = sample_pairs(grid, 1, seed=3)[0]
    env.reset(start, goal)
    path = astar(grid, start, goal)
    total = 0.0
    from warehouse.grid import MOVES
    for a, b in zip(path, path[1:]):
        _, r, reached, _ = env.step(MOVES.index((b[0] - a[0], b[1] - a[1])))
        assert r > 0                                                   # every optimal step pays
        total += r
    assert reached


def test_pso_finds_the_peak_of_a_simple_function():
    best, score, _ = pso_tune(lambda p: -(p["x"] - 0.3) ** 2 - (p["y"] + 1) ** 2,
                              {"x": (-2, 2), "y": (-2, 2)}, particles=12, iters=40, log=lambda *a: None)
    assert abs(best["x"] - 0.3) < 0.05 and abs(best["y"] + 1) < 0.05


def test_fleet_delivers_orders_without_collisions(grid):
    fleet = Fleet(grid, n_robots=5, n_people=4, seed=0).run(1500)
    s = fleet.summary()
    assert s["collisions"] == 0
    assert s["delivered"] > 40
    cells = [r.pos for r in fleet.robots]
    assert len(set(cells)) == len(cells)


def test_strict_priority_starves_low_priority_but_aging_does_not(grid):
    strict = Fleet(grid, n_robots=3, seed=0, strategy="strict").run(4000).summary()["latency_by_priority"]
    aging = Fleet(grid, n_robots=3, seed=0, strategy="priority").run(4000).summary()["latency_by_priority"]
    assert strict[1] is None                     # overloaded: priority-1 never served
    assert aging[1] is not None                  # aging: everyone is served ...
    assert aging[5] < aging[1]                   # ... and urgent orders still go first
