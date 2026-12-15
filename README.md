# FleetMind: Autonomous Warehouse Robots, from Mapping to Fleet Dispatch

A complete 2D simulation of an autonomous warehouse, built in Python and PyTorch:

1. **Mapping.** A robot with a simulated range sensor explores an unknown floor and builds an occupancy-grid map. It uses frontier-based exploration, compared against a random walk.
2. **Path planning.** A* search over the map, used as the optimal reference.
3. **Learned navigation.** A Double DQN agent learns to drive to any goal. An ablation finds what made the original design fail, and particle swarm optimisation (PSO) tunes the hyperparameters.
4. **Fleet operation.** Multiple robots pick up prioritised orders and deliver them to a packing station while avoiding moving people and each other. Three dispatch policies are compared.

![Fleet simulation](assets/fleet.gif)

*Blue squares are robots; a robot carrying an order shows it as a small coloured parcel, and thin blue lines are planned routes. Orange squares are open orders, darker for higher priority. Purple circles are people walking the aisles. The green cell is the packing station.*

Every number below is produced by `scripts/experiments.py` and stored in `results/`.

---

## 1. Mapping an unknown warehouse

The robot starts with every cell marked unknown. A 9-beam, 90° range sensor (range 20 cells) updates a **log-odds occupancy grid**. Cells a beam passes through become more likely free; the cell a beam hits becomes more likely occupied.

- **Frontier exploration** (Yamauchi, 1997) repeatedly drives to the nearest boundary between known-free and unknown space.
- **Random walk** is the baseline.

![Mapping results](assets/mapping.png)

| 10 runs, 3,000-step budget | Frontier | Random walk |
|---|---|---|
| Free floor mapped (mean) | **100%** | 88.4% |
| Worst run | **100%** | 58.7% |
| Runs that reached 95% coverage | **10 / 10** | 5 / 10 |
| Steps to 95% coverage (median) | **205** | 1,750 (successful runs only) |
| Misclassified cells | 0 | 0 |

## 2. Path planning with A*

`warehouse/astar.py` uses a Manhattan heuristic, which is admissible on a 4-connected grid, plus a closed set. The tests check its path length against breadth-first search on random start/goal pairs. A* is the reference that the learned agent is scored against.

## 3. Learning to navigate (Double DQN + PSO)

The agent gets a goal and must reach it using only what a real robot could sense: a local window of the occupancy grid, the offset to the goal, and a short memory. Every variant is scored on the **same 500 held-out start/goal pairs**. "Path" is the route length relative to the A* optimum, measured on successful routes.

![Navigation results](assets/navigation.png)

**What the ablation shows, one change at a time:**

| Variant | Success | Why it matters |
|---|---|---|
| Original design | 0.0% | The state was just position, goal and four "is the neighbour blocked" bits, so the agent cannot see a shelf until it hits it. Reward shaping on Manhattan distance actively punishes the detours that walls require. |
| + local 5×5 view of the map | 38.6% | The agent can now see obstacles. |
| + 7×7 view, visit counts, last action | 32.0% | More information alone does not help: the Manhattan-shaped reward is still misleading. |
| + reward shaped on true (BFS) distance to goal | **82.0%** | The shaping now points along real corridors, so detours are no longer penalised. This beats the greedy heuristic (72.6%). |
| + PSO-tuned hyperparameters | **97.9%** (3 seeds: 96.4 / 98.4 / 98.8) | Routes are 1.01× the optimal length. |

**How PSO was run so it can't overfit the test set:** 6 particles × 4 iterations search the learning rate, discount factor γ, hidden-layer width and ε-decay schedule. Each candidate trains for a short 40k-step budget and is scored on a separate set of 200 validation routes; the 500 test routes are never seen during tuning. PSO's main finding was a **lower discount factor (γ ≈ 0.95 instead of 0.99)** with a lower learning rate. The tuned and default settings were each retrained from scratch with 3 random seeds at the full 150k-step budget. The tuned run with the worst seed (96.4%) still beats the default run with the best seed (83.6%).

The honest framing: A* with a full map is still perfect and far cheaper. The learned agent is interesting because it works from **local sensing only**, which is the situation a robot is in while the map is still incomplete or changing.

## 4. Running a fleet

`warehouse/fleet.py` simulates robots, orders and people tick by tick:

- **Orders** appear at shelf pick faces with priority 1 (low) to 5 (urgent).
- **Dispatch** is a greedy auction: open orders are ranked by the dispatch policy, and each in turn goes to the idle robot with the shortest real travel distance (BFS) to it.
- **Collision avoidance:** robots move against live occupancy, so they never share a cell with a person or another robot. A blocked robot waits, replans with A* around the obstacle after 2 ticks, and sidesteps after 8 ticks to break deadlocks.
- **People** wander the aisles at half the robots' speed.

![Fleet results](assets/fleet_results.png)

**Scaling** (5 seeds × 5,000 ticks each; orders arrive at 80 per 1,000 ticks):

| Robots | 1 | 2 | 3 | 4 | 6 | 8 | 10 |
|---|---|---|---|---|---|---|---|
| Deliveries per 1,000 ticks | 14.1 | 28.4 | 39.6 | 48.8 | 70.2 | **79.2** | 77.6 |
| Mean order latency (ticks) | 1,840 | 1,513 | 1,201 | 831 | 330 | **89** | 96 |
| Collisions | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Throughput grows almost linearly until 8 robots meet demand. A 10th robot adds nothing but congestion: blocked-robot waits double from 8 to 10 robots. That makes 8 the right fleet size for this layout and order rate.

**Dispatch policy** (3 robots, so the system is overloaded and the policy really matters):

| Policy | Urgent (P5) mean wait | Low-priority (P1) mean wait | P1 orders delivered | Deliveries / 1,000 ticks |
|---|---|---|---|---|
| First-come first-served | 1,327 | 1,387 | 53% | 33.1 |
| Strict priority | **97** | 2,728 | **2%** | 37.9 |
| Priority + aging (500 ticks per level) | 327 | 1,885 | 48% | **39.6** |

Waits include orders still open at the end of the run, so starved orders count against a policy instead of disappearing from the average. Strict priority looks excellent for urgent orders but effectively never serves priority-1 orders. Aging raises an order's priority by one level for every 500 ticks it waits. It keeps urgent orders 4× faster than first-come first-served while serving low-priority orders almost as fairly, and it delivers the most orders overall. The right-hand panel sweeps the aging rate to show the full trade-off curve; 500 ticks per level was chosen from it.

## What I found and fixed in the original version

The first version of this project had working pieces but results that did not hold up. Rebuilding it meant finding out why:

- **The DQN could not see.** Its state had no view of the map, so it could only learn by bumping into shelves. Giving it a local view was necessary but, on its own, not enough (see the ablation).
- **The reward shaping was wrong in two ways.** Shaping on Manhattan distance penalises every detour around a shelf. Separately, the discounted form γΦ(s′) − Φ(s) with γ < 1 leaks a small positive reward for standing still far from the goal, so the agent learned to loop. Switching to true path distance and an undiscounted difference took success from about 55% to 82%.
- **Exploration never really happened.** ε (the random-action rate) decayed per episode with a large time constant, so it barely moved during training. It now decays linearly over a fixed fraction of training steps.
- **PSO was optimising noise.** It ranked candidates by their noisy training reward. The original "optimised" agent scored 3.5%, below the 30.5% baseline. It now ranks them by success on held-out validation routes and is confirmed on separate test routes with multiple seeds.
- **Strict priority starves low-priority orders.** Delivered-order latency hid this, because starved orders are never delivered and so never counted. Measuring waits that include still-open orders exposed it, and priority aging fixed it.
- **Frontier exploration could stall** when the robot stood on a frontier facing the wrong way. It now turns to face unknown space first, which took coverage from 12.7% to 100%.

## Run it

```bash
pip install -r requirements.txt

python scripts/run_fleet.py                   # live pygame window
python scripts/run_fleet.py --gif out.gif     # headless recording

python scripts/experiments.py mapping         # ~1 min
python scripts/experiments.py fleet           # ~7 min (fleet size + dispatch policies)
python scripts/experiments.py navigation      # ~80 min on CPU; resumable

python -m pytest -q                           # 7 tests
```

## Project layout

```
warehouse/
  grid.py      occupancy map, neighbours, BFS distances, local sensor windows
  mapping.py   log-odds mapping, frontier and random exploration
  astar.py     A* planner
  nav.py       navigation environment, Double DQN, PSO
  fleet.py     multi-robot dispatch, collision avoidance, metrics
  render.py    pygame drawing
scripts/       experiment runner and fleet viewer
maps/          the 50×50 warehouse layout
results/       raw JSON behind every number in this README
tests/         unit and behaviour tests
```

## License

© Kareem Pascal. All rights reserved. The code is public so it can be read and evaluated. See [LICENSE](LICENSE) for what is and isn't permitted.
