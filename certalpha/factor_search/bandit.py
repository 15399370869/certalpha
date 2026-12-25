# -*- coding: utf-8 -*-
"""第一层 Bandit: Contextual Thompson Sampling (Bayesian logistic + Laplace)。

学的是 P(候选通过 mine 门槛 | 模板上下文), 不是最终收益 (裁定 §三)。
context = [arm one-hot(N_ARMS), arm 历史失败率, 批次序号/7, 活动累计通过率]
采样: beta ~ N(mu, H^-1); score_arm = mean_s(x·beta) + 1.0 * std_s(x·beta) (S=64)。

theory_prior (可选, 令文 §九 接线): 长度 n_arms 的加性先验向量 (或 {arm: prior} dict),
直接加在 score 上 —— 只做**先验**, 不改似然、不改门槛。默认 None → 全零, 搜索行为
与接线前逐位一致 (冻结口径; 见 scripts/hypothesis_gate_tests.py F 组)。
"""
from typing import Optional

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


class ContextualThompson:
    def __init__(self, n_arms: int, n_batches: int, seed: int = 42,
                 theory_prior=None):
        self.n_arms = n_arms
        self.n_batches = n_batches
        self.d = n_arms + 3
        self.rng = np.random.default_rng(seed)
        self.prior = self._coerce_prior(theory_prior, n_arms)
        self.X: list[np.ndarray] = []
        self.y: list[int] = []
        self.arm_tries = np.zeros(n_arms, dtype=int)
        self.arm_fails = np.zeros(n_arms, dtype=int)
        self.n_obs = 0
        self.n_pass = 0
        self._mu: Optional[np.ndarray] = None
        self._chol: Optional[np.ndarray] = None

    @staticmethod
    def _coerce_prior(theory_prior, n_arms: int) -> np.ndarray:
        """None → 全零 (接线前行为); dict {arm_int: prior} 或等长序列 → 向量。"""
        if theory_prior is None:
            return np.zeros(n_arms, dtype=float)
        if isinstance(theory_prior, dict):
            vec = np.zeros(n_arms, dtype=float)
            for k, v in theory_prior.items():
                i = int(k)
                if not 0 <= i < n_arms:
                    raise ValueError(f"theory_prior 键 {i} 越界 (n_arms={n_arms})")
                vec[i] = float(v)
            return vec
        vec = np.asarray(theory_prior, dtype=float)
        if vec.shape != (n_arms,):
            raise ValueError(
                f"theory_prior 长度 {vec.shape} ≠ n_arms={n_arms}")
        return vec

    def context(self, arm: int, batch_idx: int) -> np.ndarray:
        x = np.zeros(self.d)
        x[arm] = 1.0
        x[-3] = (self.arm_fails[arm] / self.arm_tries[arm]
                 if self.arm_tries[arm] else 0.5)
        x[-2] = batch_idx / max(self.n_batches - 1, 1)
        x[-1] = self.n_pass / self.n_obs if self.n_obs else 0.3
        return x

    def observe(self, arm: int, batch_idx: int, passed: bool) -> None:
        self.X.append(self.context(arm, batch_idx))
        self.y.append(1 if passed else 0)
        self.arm_tries[arm] += 1
        if not passed:
            self.arm_fails[arm] += 1
        self.n_obs += 1
        self.n_pass += int(passed)
        self._mu = None                      # 惰性重拟合

    def _fit(self, n_iter: int = 6) -> None:
        if self._mu is not None or not self.X:
            return
        X = np.asarray(self.X)
        y = np.asarray(self.y, dtype=float)
        prior_p = np.eye(self.d)             # N(0, I) 先验精度
        mu = np.zeros(self.d)
        for _ in range(n_iter):
            p = np.clip(_sigmoid(X @ mu), 1e-6, 1 - 1e-6)
            W = p * (1 - p)
            H = X.T @ (X * W[:, None]) + prior_p
            grad = X.T @ (y - p) - mu
            try:
                delta = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                break
            mu = mu + delta
            if float(np.max(np.abs(delta))) < 1e-8:
                break
        try:
            H = X.T @ (X * (p * (1 - p))[:, None]) + prior_p
            self._chol = np.linalg.cholesky(np.linalg.inv(H) + 1e-10 * np.eye(self.d))
        except np.linalg.LinAlgError:
            self._chol = np.eye(self.d)
        self._mu = mu

    def sample_top_arms(self, k: int, batch_idx: int, n_samples: int = 64) -> list[dict]:
        self._fit()
        if self._mu is None:                 # 冷启动无观测 → 先验
            self._mu = np.zeros(self.d)
            self._chol = np.eye(self.d)
        betas = self._mu + self.rng.standard_normal((n_samples, self.d)) @ self._chol.T
        out = []
        for arm in range(self.n_arms):
            x = self.context(arm, batch_idx)
            r = betas @ x
            out.append({"arm": arm, "mean": float(r.mean()),
                        "uncertainty": float(r.std()),
                        "score": float(r.mean() + r.std() + self.prior[arm]),
                        "theory_prior": float(self.prior[arm]),
                        "tries": int(self.arm_tries[arm]),
                        "fails": int(self.arm_fails[arm])})
        out.sort(key=lambda d: -d["score"])
        return out[:k]
