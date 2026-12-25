# -*- coding: utf-8 -*-
"""第二层 TPE: 离散参数 l(x)/g(x) 频率密度 (裁定 §四)。

good = 该臂 reward 前 20% (至少 1 个), bad = 其余; Laplace 平滑防零密度。
suggest: 从空间均匀抽 n_candidates 组, 取 Σ log l - log g 最大者。
Phase-1 参数全离散 (协议注明), 连续密度留 Phase-2。
"""
import math
import random
from collections import defaultdict


class DiscreteTPE:
    def __init__(self, seed: int = 42, min_obs: int = 4, n_candidates: int = 64,
                 good_frac: float = 0.2):
        self.rng = random.Random(seed)
        self.min_obs = min_obs
        self.n_candidates = n_candidates
        self.good_frac = good_frac
        self.obs: dict[str, list] = defaultdict(list)   # arm → [(params, reward)]

    def observe(self, arm: str, params: dict, reward: float) -> None:
        self.obs[arm].append((dict(params), float(reward)))

    def suggest(self, arm: str, space: dict) -> dict:
        rows = self.obs[arm]
        if len(rows) < self.min_obs:
            return {k: self.rng.choice(list(v)) for k, v in space.items()}
        rewards = sorted(r for _, r in rows)
        thr = rewards[max(int(len(rewards) * (1 - self.good_frac)) - 1, 0)]
        good = [p for p, r in rows if r >= thr]
        bad = [p for p, r in rows if r < thr] or [p for p, r in rows]
        n_g, n_b = len(good), len(bad)
        best, best_s = None, float("-inf")
        for _ in range(self.n_candidates):
            cand = {k: self.rng.choice(list(v)) for k, v in space.items()}
            s = 0.0
            for key, choices in space.items():
                K = len(choices)
                cg = sum(1 for p in good if p[key] == cand[key])
                cb = sum(1 for p in bad if p[key] == cand[key])
                lg = (cg + 0.5) / (n_g + 0.5 * K)
                lb = (cb + 0.5) / (n_b + 0.5 * K)
                s += math.log(lg) - math.log(lb)
            if s > best_s:
                best_s, best = s, cand
        return best
