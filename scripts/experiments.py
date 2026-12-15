"""Reproduce every number and figure in the README.

    python scripts/experiments.py mapping      # ~10 s
    python scripts/experiments.py fleet        # ~7 min (includes dispatch)
    python scripts/experiments.py dispatch     # ~1 min, dispatch comparison only
    python scripts/experiments.py navigation   # ~2 h on CPU; resumable (results/navigation.json)
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from warehouse.grid import Grid  # noqa: E402

RES, ASSETS = ROOT / "results", ROOT / "assets"
BLUE, ORANGE, GREY, INK = "#2a6fdb", "#d9730d", "#8a8f98", "#333333"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
                     "axes.titleweight": "bold", "font.size": 10})


def save(name, obj):
    RES.mkdir(exist_ok=True)
    (RES / name).write_text(json.dumps(obj, indent=2))


# ------------------------------------------------------------------ mapping
def mapping(seeds=range(10), steps=3000):
    from warehouse.mapping import FREE, OCC, explore

    grid = Grid.load()
    out, curves = {}, {}
    for strategy in ("frontier", "random"):
        runs = [explore(grid, strategy, steps, s, record_every=10) for s in seeds]
        steps_to_95 = [next((t for t, c in curve if c >= 0.95), None) for _, curve in runs]
        out[strategy] = {
            "final_coverage_mean": float(np.mean([m.scores()["coverage"] for m, _ in runs])),
            "final_coverage_min": float(np.min([m.scores()["coverage"] for m, _ in runs])),
            "steps_to_95pct": steps_to_95,
            "false_occupied_max": float(np.max([m.scores()["false_occupied"] for m, _ in runs])),
            "false_free_max": float(np.max([m.scores()["false_free"] for m, _ in runs])),
        }
        grid_t = np.arange(0, steps + 1, 10)
        mat = np.array([np.interp(grid_t, *zip(*curve), right=curve[-1][1]) for _, curve in runs])
        curves[strategy] = (grid_t, mat, runs[0][0])
    save("mapping.json", out)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    ax = axes[0]
    for strategy, color, label in (("frontier", BLUE, "Frontier-based"), ("random", ORANGE, "Random walk")):
        t, mat, _ = curves[strategy]
        ax.fill_between(t, mat.min(0) * 100, mat.max(0) * 100, color=color, alpha=0.15, linewidth=0)
        ax.plot(t, mat.mean(0) * 100, color=color, linewidth=2, label=label)
    ax.set(xlabel="robot steps", ylabel="free floor mapped (%)", ylim=(0, 102), xlim=(0, steps),
           title=f"Map coverage ({len(list(seeds))} runs, band = min-max)")
    ax.legend(frameon=False, loc="lower right")
    done = {"frontier": f"Frontier: finished in {curves['frontier'][2].steps_taken} steps",
            "random": f"Random walk: after {steps:,} steps"}
    for ax, strategy in ((axes[1], "frontier"), (axes[2], "random")):
        mapper, name = curves[strategy][2], done[strategy]
        bel = mapper.belief()
        img = np.full(bel.shape + (3,), 0.78)                 # unknown = grey
        img[bel == FREE] = 1.0
        img[bel == OCC] = 0.24
        ax.imshow(img, interpolation="nearest")
        ax.set_title(name, fontsize=10)
        ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    fig.tight_layout()
    fig.savefig(ASSETS / "mapping.png", dpi=130)
    print(json.dumps(out, indent=2))


# ------------------------------------------------------------------ fleet
def fleet(seeds=range(5), ticks=5000):
    """Throughput vs fleet size, then the dispatch-policy comparison."""
    from warehouse.fleet import Fleet

    grid = Grid.load()
    scaling = {}
    for n in (1, 2, 3, 4, 6, 8, 10):
        runs = [Fleet(grid, n_robots=n, seed=s).run(ticks).summary() for s in seeds]
        scaling[n] = {"throughput_per_1000": float(np.mean([r["throughput_per_1000"] for r in runs])),
                      "mean_latency": float(np.mean([r["mean_latency"] for r in runs])),
                      "waits_per_1000": float(np.mean([r["waits"] for r in runs]) * 1000 / ticks),
                      "collisions": int(sum(r["collisions"] for r in runs))}
        print(n, scaling[n], flush=True)
    save("fleet.json", {"ticks": ticks, "seeds": len(list(seeds)),
                        "order_arrivals_per_1000": Fleet(grid).order_rate * 1000, "scaling": scaling})
    dispatch(seeds, ticks)


def dispatch(seeds=range(5), ticks=5000, robots=3):
    """Dispatch policies on an overloaded fleet. Waits include orders still open
    at the end (at their current age), so starvation cannot hide."""
    from warehouse.fleet import Fleet

    grid = Grid.load()
    data = json.loads((RES / "fleet.json").read_text())
    out = {}
    for strategy in ("fifo", "strict", "priority"):
        runs = [Fleet(grid, n_robots=robots, seed=s, strategy=strategy).run(ticks).summary() for s in seeds]
        out[strategy] = {
            "wait_incl_open": {p: float(np.mean([r["wait_incl_open_by_priority"][p] for r in runs]))
                               for p in range(1, 6)},
            "served_share": {p: float(np.mean([r["served_share_by_priority"][p] for r in runs]))
                             for p in range(1, 6)},
            "delivered_per_1000": float(np.mean([r["throughput_per_1000"] for r in runs])),
        }
        print(strategy, out[strategy], flush=True)
    # Aging rate is a dial between "urgent first" and "nobody starves": sweep it.
    sweep = {}
    for aging in (60, 125, 250, 500, 1000, 2000, 4000):
        runs = [Fleet(grid, n_robots=robots, seed=s, aging_ticks=aging).run(ticks).summary() for s in seeds]
        sweep[aging] = {"p5_wait": float(np.mean([r["wait_incl_open_by_priority"][5] for r in runs])),
                        "p1_served": float(np.mean([r["served_share_by_priority"][1] for r in runs]))}
        print("aging", aging, sweep[aging], flush=True)
    data["dispatch"] = {"robots": robots, **out, "aging_sweep": sweep}
    data.pop("dispatch_3_robots", None)
    save("fleet.json", data)
    plot_fleet(json.loads((RES / "fleet.json").read_text()))


def plot_fleet(data):
    scaling, arrival, disp = data["scaling"], data["order_arrivals_per_1000"], data["dispatch"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    ax = axes[0]
    ns = [int(n) for n in scaling]
    ax.plot(ns, [scaling[str(n)]["throughput_per_1000"] for n in ns], color=BLUE, marker="o",
            linewidth=2, markersize=7)
    ax.axhline(arrival, color=GREY, linestyle="--", linewidth=1.2)
    ax.text(ns[0], arrival + 2, f"order arrival rate ({arrival:.0f})", color=INK, fontsize=9)
    ax.set(xlabel="robots", ylabel="deliveries per 1,000 ticks", title="Throughput scales until demand is met",
           ylim=(0, arrival * 1.25), xticks=ns)
    series = (("fifo", GREY, "First-come first-served"), ("strict", ORANGE, "Strict priority"),
              ("priority", BLUE, "Priority + aging"))
    prios, width = np.arange(1, 6), 0.26
    ax = axes[1]
    for i, (key, color, label) in enumerate(series):
        vals = [disp[key]["wait_incl_open"][str(p)] for p in prios]
        ax.bar(prios + (i - 1) * width, vals, width * 0.92, color=color, label=label)
    ax.set(xlabel="order priority (5 = most urgent)", ylabel="mean wait incl. still-open orders (ticks)",
           title=f"Waiting time by priority ({disp['robots']} robots, overloaded)", xticks=prios)
    ax.legend(frameon=False, loc="upper right")

    ax = axes[2]                                   # trade-off: urgent wait vs low-priority starvation
    sweep = disp["aging_sweep"]
    xs = [sweep[k]["p5_wait"] for k in sweep]
    ys = [100 * sweep[k]["p1_served"] for k in sweep]
    ax.plot(xs, ys, color=BLUE, linewidth=2, marker="o", markersize=7, label="Priority + aging (sweep)")
    for k, x, y in zip(sweep, xs, ys):
        ax.annotate(f"{k}", (x, y), textcoords="offset points", xytext=(6, -12), fontsize=8, color=INK)
    for key, color, label in series[:2]:
        ax.plot(disp[key]["wait_incl_open"]["5"], 100 * disp[key]["served_share"]["1"], marker="s",
                markersize=9, color=color, linestyle="none", label=label)
    ax.set(xlabel="priority-5 (urgent) mean wait (ticks)  \u2192 worse",
           ylabel="priority-1 orders delivered (%)  \u2191 better", ylim=(-3, 105),
           title="Aging trades urgent speed for fairness")
    ax.text(0.98, 0.04, "labels = ticks per +1 priority level", transform=ax.transAxes,
            ha="right", fontsize=8, color=GREY)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(ASSETS / "fleet_results.png", dpi=130)


def navigation(steps=150_000, pso_steps=40_000, seeds=(0, 1, 2)):
    """Ablation ladder -> PSO on a validation set -> tuned vs default over 3 seeds,
    all scored on 500 held-out test routes. Saves after every stage."""
    import dataclasses

    import torch

    from warehouse.astar import astar
    from warehouse.nav import DQNConfig, evaluate, greedy_manhattan_policy, pso_tune, sample_pairs, train_dqn

    torch.set_num_threads(4)
    grid = Grid.load()
    test = sample_pairs(grid, 500, seed=999)
    val = sample_pairs(grid, 200, seed=123)
    path = RES / "navigation.json"
    data = json.loads(path.read_text()) if path.exists() else {}

    def stage(key, fn):
        if key in data:                                   # resume after an interruption
            print("cached", key, data[key], flush=True)
            return data[key]
        t = time.time()
        data[key] = {**fn(), "seconds": round(time.time() - t)}
        save("navigation.json", data)
        print(key, data[key], flush=True)
        return data[key]

    stage("a_star", lambda: {"success": float(np.mean([astar(grid, s, g) is not None for s, g in test])),
                             "path_ratio": 1.0})
    stage("greedy_heuristic", lambda: evaluate(grid, greedy_manhattan_policy, test))
    ladder = [("original_blind_manhattan", "blind", "manhattan"),
              ("local_view_manhattan", "local", "manhattan"),
              ("memory_manhattan", "memory", "manhattan"),
              ("memory_geodesic", "memory", "geodesic")]
    for key, obs, shaping in ladder:
        cfg = DQNConfig(observation=obs, shaping=shaping, total_steps=steps)
        stage(key, lambda cfg=cfg: evaluate(grid, train_dqn(grid, cfg), test, cfg.observation))

    def objective(p):
        cfg = DQNConfig(lr=10 ** p["log10_lr"], gamma=p["gamma"], hidden=int(round(p["hidden"])),
                        eps_decay_frac=p["eps_decay_frac"], total_steps=pso_steps)
        return evaluate(grid, train_dqn(grid, cfg), val)["success"]

    def run_pso():
        best, score, hist = pso_tune(objective, {"log10_lr": (-4.0, -2.5), "gamma": (0.95, 0.995),
                                                 "hidden": (64, 256), "eps_decay_frac": (0.1, 0.6)},
                                     particles=6, iters=4, seed=0)
        return {"best": best, "val_success_at_pso_budget": score, "history": hist}
    pso = stage("pso", run_pso)

    b = pso["best"]
    tuned = dict(lr=10 ** b["log10_lr"], gamma=b["gamma"], hidden=int(round(b["hidden"])),
                 eps_decay_frac=b["eps_decay_frac"])
    for name, overrides in (("default", {}), ("pso_tuned", tuned)):
        for seed in seeds:
            cfg = dataclasses.replace(DQNConfig(total_steps=steps, seed=seed), **overrides)
            stage(f"{name}_seed{seed}", lambda cfg=cfg: evaluate(grid, train_dqn(grid, cfg), test))
    plot_navigation(data, seeds)


def plot_navigation(data, seeds=(0, 1, 2)):
    rows = [("A* (plans with the full map)", data["a_star"], None, GREY),
            ("Greedy toward goal (heuristic)", data["greedy_heuristic"], None, GREY),
            ("DQN, original design", data["original_blind_manhattan"], None, ORANGE),
            ("+ local 5x5 view", data["local_view_manhattan"], None, ORANGE),
            ("+ memory, 7x7 view", data["memory_manhattan"], None, ORANGE),
            ("+ distance-to-goal reward fix", data["memory_geodesic"], None, BLUE)]
    for name, label in (("default", "Default hyperparameters (3 seeds)"), ("pso_tuned", "PSO-tuned (3 seeds)")):
        runs = [data[f"{name}_seed{s}"] for s in seeds if f"{name}_seed{s}" in data]
        if runs:
            v = [r["success"] for r in runs]
            rows.append((label, {"success": float(np.mean(v)),
                                 "path_ratio": float(np.nanmean([r["path_ratio"] for r in runs]))},
                         (min(v), max(v)), BLUE))
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(rows) + 1.2))
    y = np.arange(len(rows))[::-1]
    for yi, (label, r, rng, color) in zip(y, rows):
        ax.barh(yi, 100 * r["success"], color=color, height=0.62)
        if rng:
            ax.plot([100 * rng[0], 100 * rng[1]], [yi, yi], color=INK, linewidth=1.5)
        pr = "" if r["path_ratio"] != r["path_ratio"] else f"  (path {r['path_ratio']:.2f}x optimal)"
        end = 100 * max(r["success"], rng[1] if rng else 0)
        ax.text(end + 1.5, yi, f"{100 * r['success']:.1f}%{pr}", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xticks(range(0, 101, 20))
    ax.spines["bottom"].set_bounds(0, 100)
    ax.set(xlim=(0, 140), xlabel="routes completed on 500 held-out start/goal pairs (%)",
           title="Learned navigation vs. planning")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(ASSETS / "navigation.png", dpi=130)


if __name__ == "__main__":
    t = time.time()
    {"mapping": mapping, "fleet": fleet, "dispatch": dispatch, "navigation": navigation}.get(sys.argv[1], lambda: sys.exit(__doc__))()
    print(f"done in {time.time() - t:.0f}s")
