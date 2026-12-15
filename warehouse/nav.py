"""Goal-conditioned point-to-point navigation learned with a DQN.

The environment is the same warehouse grid used by A*. Each episode samples a
start and a goal; the agent must reach the goal by 4-connected moves.

Two design choices are configurable so the original design can be compared
with the fixed one:

observation
    "blind": one-hot direction to goal + clipped |dr|,|dc|. This was the
             original design: the agent cannot see obstacles.
    "local": 5x5 occupancy window around the robot + normalised goal offset.
    "memory": 7x7 window + goal offset + the robot's own short-term memory:
             how often it has already visited each neighbouring cell this
             episode, and its previous action. Without memory a greedy policy
             on a partially observed map loops forever in front of obstacles.
shaping
    "manhattan": reward += 0.6 * decrease in Manhattan distance (original).
                 This ignores walls, so it rewards walking into dead ends.
    "geodesic":  reward += 0.1 * decrease in true (BFS) distance to the goal,
                 so detours around shelving are never rewarded. An earlier
                 version used the discounted potential form
                 gamma*phi(s') - phi(s); with gamma < 1 that pays
                 (1 - gamma) * distance for standing still, so far from the
                 goal, looping in place looked almost as good as progress.
"""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .grid import MOVES, Cell, Grid


@dataclass
class DQNConfig:
    observation: str = "memory"
    shaping: str = "geodesic"
    lr: float = 1e-3
    gamma: float = 0.99
    hidden: int = 128
    eps_end: float = 0.05
    eps_decay_frac: float = 0.4      # share of training spent annealing epsilon 1 -> eps_end
    total_steps: int = 60_000
    batch_size: int = 64
    buffer_size: int = 50_000
    target_sync: int = 500
    train_every: int = 2
    seed: int = 0


# ------------------------------------------------------------------ pairs
def sample_pairs(grid: Grid, n: int, seed: int, min_dist: int = 5) -> list[tuple[Cell, Cell]]:
    """Reproducible (start, goal) pairs that are connected and >= min_dist apart."""
    rng = np.random.default_rng(seed)
    free = grid.free_cells()
    pairs = []
    while len(pairs) < n:
        s, g = (free[i] for i in rng.integers(len(free), size=2))
        if min_dist <= grid.distances_to(g)[s] < np.inf:
            pairs.append((s, g))
    return pairs


# ------------------------------------------------------------------ env
class NavEnv:
    STEP, BUMP, GOAL = -0.01, -0.05, 1.0

    def __init__(self, grid: Grid, observation: str = "memory", shaping: str = "geodesic",
                 gamma: float = 0.99):
        self.grid, self.observation, self.shaping, self.gamma = grid, observation, shaping, gamma

    @property
    def obs_dim(self) -> int:
        return {"blind": 11, "local": 25 + 2, "memory": 49 + 2 + 4 + 4}[self.observation]

    def reset(self, start: Cell, goal: Cell) -> np.ndarray:
        self.pos, self.goal, self.t = start, goal, 0
        self.visits = {start: 1}
        self.last_action = None
        self.dist = self.grid.distances_to(goal)
        self.optimal = int(self.dist[start])
        self.limit = max(50, 3 * self.optimal)
        return self.obs()

    def obs(self) -> np.ndarray:
        dr, dc = self.goal[0] - self.pos[0], self.goal[1] - self.pos[1]
        if self.observation == "blind":       # the original state encoding
            onehot = np.zeros(9, np.float32)
            onehot[int(np.sign(dr) + 1) * 3 + int(np.sign(dc) + 1)] = 1
            return np.concatenate([onehot, [min(abs(dr), 5) / 5, min(abs(dc), 5) / 5]]).astype(np.float32)
        goal_vec = [dr / self.grid.rows, dc / self.grid.cols]
        if self.observation == "local":
            patch = self.grid.local_patch(self.pos, 2).astype(np.float32).ravel()
            return np.concatenate([patch, goal_vec]).astype(np.float32)
        patch = self.grid.local_patch(self.pos, 3).astype(np.float32).ravel()
        r, c = self.pos
        seen = [min(self.visits.get((r + mr, c + mc), 0), 3) / 3 for mr, mc in MOVES]
        last = np.zeros(4, np.float32)
        if self.last_action is not None:
            last[self.last_action] = 1
        return np.concatenate([patch, goal_vec, seen, last]).astype(np.float32)

    def _phi(self, cell: Cell) -> float:
        if self.shaping == "manhattan":
            return -0.6 * (abs(self.goal[0] - cell[0]) + abs(self.goal[1] - cell[1]))
        return -0.1 * self.dist[cell]

    def step(self, action: int):
        dr, dc = MOVES[action]
        nxt = (self.pos[0] + dr, self.pos[1] + dc)
        reward = self.STEP
        if not self.grid.is_free(nxt):
            nxt, reward = self.pos, reward + self.BUMP
        reward += self._phi(nxt) - self._phi(self.pos)   # looping nets exactly 0
        self.pos, self.t = nxt, self.t + 1
        self.visits[nxt] = self.visits.get(nxt, 0) + 1
        self.last_action = action
        reached = nxt == self.goal
        if reached:
            reward += self.GOAL
        return self.obs(), reward, reached, self.t >= self.limit


# ------------------------------------------------------------------ agent
class QNet(nn.Module):
    def __init__(self, obs_dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, len(MOVES)))

    def forward(self, x):
        return self.net(x)


def train_dqn(grid: Grid, cfg: DQNConfig, train_seed_pairs: int = 10_000) -> QNet:
    """Double DQN with a replay buffer, Huber loss and a periodically synced target net."""
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    env = NavEnv(grid, cfg.observation, cfg.shaping, cfg.gamma)
    q, target = QNet(env.obs_dim, cfg.hidden), QNet(env.obs_dim, cfg.hidden)
    target.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=cfg.lr)

    n, D = cfg.buffer_size, env.obs_dim
    S, S2 = np.zeros((n, D), np.float32), np.zeros((n, D), np.float32)
    A, R, DONE = np.zeros(n, np.int64), np.zeros(n, np.float32), np.zeros(n, np.float32)
    size = ptr = 0

    pairs = sample_pairs(grid, train_seed_pairs, seed=10_000 + cfg.seed)
    decay = max(1, int(cfg.eps_decay_frac * cfg.total_steps))
    s = env.reset(*pairs[0])
    ep = 0
    for step in range(cfg.total_steps):
        eps = max(cfg.eps_end, 1.0 - (1.0 - cfg.eps_end) * step / decay)
        if random.random() < eps:
            a = random.randrange(len(MOVES))
        else:
            with torch.no_grad():
                a = int(q(torch.from_numpy(s)).argmax())
        s2, r, reached, timeout = env.step(a)
        S[ptr], A[ptr], R[ptr], S2[ptr], DONE[ptr] = s, a, r, s2, float(reached)
        ptr, size = (ptr + 1) % n, min(size + 1, n)
        s = s2
        if reached or timeout:                # timeouts are NOT terminal for bootstrapping
            ep += 1
            s = env.reset(*pairs[ep % len(pairs)])

        if size >= 1000 and step % cfg.train_every == 0:
            idx = np.random.randint(size, size=cfg.batch_size)
            sb, s2b = torch.from_numpy(S[idx]), torch.from_numpy(S2[idx])
            ab, rb, db = torch.from_numpy(A[idx]), torch.from_numpy(R[idx]), torch.from_numpy(DONE[idx])
            with torch.no_grad():             # Double DQN: online net picks, target net evaluates
                a2 = q(s2b).argmax(1, keepdim=True)
                y = rb + cfg.gamma * (1 - db) * target(s2b).gather(1, a2).squeeze(1)
            loss = F.smooth_l1_loss(q(sb).gather(1, ab[:, None]).squeeze(1), y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(q.parameters(), 10.0)
            opt.step()
        if step % cfg.target_sync == 0:
            target.load_state_dict(q.state_dict())
    return q


@torch.no_grad()
def evaluate(grid: Grid, policy, pairs, observation: str = "memory") -> dict:
    """Greedy rollouts. `policy` is a QNet, or a callable (env) -> action.
    Success = goal reached within max(50, 3 x optimal) steps.
    Path ratio = steps taken / shortest possible (1.0 = optimal), successes only."""
    env = NavEnv(grid, observation)
    ok, ratios = 0, []
    for start, goal in pairs:
        s = env.reset(start, goal)
        while True:
            a = int(policy(torch.from_numpy(s)).argmax()) if isinstance(policy, nn.Module) else policy(env)
            s, _, reached, timeout = env.step(a)
            if reached:
                ok += 1
                ratios.append(env.t / env.optimal)
                break
            if timeout:
                break
    return {"success": ok / len(pairs), "path_ratio": float(np.mean(ratios)) if ratios else float("nan")}


def greedy_manhattan_policy(env: NavEnv) -> int:
    """Baseline: step to the free neighbour that most reduces Manhattan distance."""
    best, best_d = 0, None
    for i, (dr, dc) in enumerate(MOVES):
        n = (env.pos[0] + dr, env.pos[1] + dc)
        if env.grid.is_free(n):
            d = abs(env.goal[0] - n[0]) + abs(env.goal[1] - n[1])
            if best_d is None or d < best_d:
                best, best_d = i, d
    return best


# ------------------------------------------------------------------ PSO
def pso_tune(objective, bounds: dict[str, tuple[float, float]], particles: int, iters: int,
             seed: int = 0, log=print) -> tuple[dict, float, list]:
    """Particle swarm optimisation (maximisation) over a box.
    Inertia 0.6, cognitive/social weights 1.5, velocity clamped to 25% of range."""
    rng = np.random.default_rng(seed)
    names = list(bounds)
    lo, hi = np.array([bounds[k][0] for k in names]), np.array([bounds[k][1] for k in names])
    vmax = 0.25 * (hi - lo)
    x = rng.uniform(lo, hi, size=(particles, len(names)))
    v = np.zeros_like(x)
    to_dict = lambda row: dict(zip(names, map(float, row)))
    score = np.array([objective(to_dict(p)) for p in x])
    pbest, pscore = x.copy(), score.copy()
    g = int(pscore.argmax())
    history = [(0, float(pscore[g]))]
    log(f"[PSO] init best {pscore[g]:.3f} {to_dict(pbest[g])}")
    for it in range(1, iters + 1):
        r1, r2 = rng.random(x.shape), rng.random(x.shape)
        v = np.clip(0.6 * v + 1.5 * r1 * (pbest - x) + 1.5 * r2 * (pbest[g] - x), -vmax, vmax)
        x = np.clip(x + v, lo, hi)
        score = np.array([objective(to_dict(p)) for p in x])
        better = score > pscore
        pbest[better], pscore[better] = x[better], score[better]
        g = int(pscore.argmax())
        history.append((it, float(pscore[g])))
        log(f"[PSO] iter {it}/{iters} best {pscore[g]:.3f} {to_dict(pbest[g])}")
    return to_dict(pbest[g]), float(pscore[g]), history


def config_dict(cfg: DQNConfig) -> dict:
    return asdict(cfg)
