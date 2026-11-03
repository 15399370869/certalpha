"""Kronos K 线基础模型桥 — 生成式 AI 先验因子源 (R19).

Kronos(shiyu-coder/Kronos, arXiv 2508.02739): BSQ 二值球面分词器 + 分层自回归
transformer, 对 K 线 (open/high/low/close/volume/amount) 做**生成式**预测。
与点预测模型不同, 它可采样多条未来路径 —— 这给了因子研究两个独有信息维度:
  * 预测分布的均值(方向性先验)
  * 预测分布的离散度(模型内生的不确定性/分歧度)

本桥产出 4 个候选因子(date × stock 矩阵, 仅锚点日有值):
  kronos_ret       锚点日预测持有末收益(跨路径均值) —— 方向性先验
  kronos_disp      预测收益的跨路径标准差 —— 不确定性/分歧度因子
  kronos_vol       预测窗口隐含波动: mean((high-low)/close) —— 波动率先验
  kronos_voldelta  预测持有末量能变化 —— 量能先验

设计纪律(与项目铁律对齐):
  * 严格因果: 锚点日 t 的上下文只含 ≤t 的 K 线; y_stamp 日历特征本就事先可知。
    截断重算可复现(日期驱动采样种子), 可过 detect_lookahead。
  * 诚实降级: torch/Kronos 源码/权重不可用 → RealKronosBackend 显式报错,
    绝不静默假装; MockKronosBackend 是确定性测试桩(仿 ScriptedClient 定位),
    明确标注非真实模型, 仅验证管线连通/因果性。
  * 不绕闸门: 产出仅是候选因子值矩阵, 仍须走既有 prescreen/lookahead/
    DSR/PBO/holdout 全链(script kronos_factor_run.py 演示)。
  * 核心包保持纯 pandas/numpy: torch 只在 RealKronosBackend 内惰性导入。

用法(真实模型):
    CERTALPHA_KRONOS_SRC=/path/to/Kronos  python scripts/kronos_factor_run.py --real
环境变量: CERTALPHA_KRONOS_SRC(Kronos 仓库根, 含 model/kronos.py),
    CERTALPHA_KRONOS_MODEL(默认 NeoQuasar/Kronos-mini, 4.1M 参数 CPU 可跑),
    CERTALPHA_KRONOS_TOKENIZER(默认 NeoQuasar/Kronos-Tokenizer-2k)。
"""
from __future__ import annotations

import os
import sys
from typing import Callable, Protocol

import numpy as np
import pandas as pd

# Kronos 输入通道顺序(与 model/kronos.py KronosPredictor 一致)
CHANNEL_COLS = ("open", "high", "low", "close", "volume", "amount")
_C_CLOSE, _C_VOL = 3, 4


class KronosBackend(Protocol):
    """后端协议: 给定上下文窗口, 采样 sample_count 条未来 K 线路径.

    返回 np.ndarray, 形状 (sample_count, pred_len, 6), 通道顺序 CHANNEL_COLS,
    **去归一化真实量纲**(价格=原始价格, 量=原始量)。实现必须严格因果:
    只使用 ctx / x_stamp(≤t) 的信息; y_stamp(未来日历戳)仅作时间特征。
    """

    model_id: str

    def predict_paths(self, ctx: pd.DataFrame, x_stamp: pd.Series,
                      y_stamp: pd.Series, pred_len: int,
                      sample_count: int, seed: int = 0) -> np.ndarray: ...


class MockKronosBackend:
    """离线测试桩: 确定性"动量延续+种子噪声"伪预测器。

    定位仿 llm_adapter.ScriptedClient —— 离线 demo/测试保底轨。
    **明确不是真实 Kronos 模型**, 产出无 alpha 含义, 只验证桥接/因果性/
    因子构造/降级路径; 真实研究请用 RealKronosBackend。
    """

    def __init__(self, seed: int = 7, noise: float = 0.02, drift_coef: float = 0.25):
        self.seed = seed
        self.noise = noise
        self.drift_coef = drift_coef
        self.model_id = "mock_momentum_v1(非真实模型, 仅管线测试)"

    def predict_paths(self, ctx: pd.DataFrame, x_stamp: pd.Series,
                      y_stamp: pd.Series, pred_len: int,
                      sample_count: int, seed: int = 0) -> np.ndarray:
        close = ctx["close"].to_numpy(dtype=float)
        if len(close) < 3:
            raise ValueError("MockKronosBackend: 上下文不足 3 根K线")
        last = float(close[-1])
        w = close[-min(len(close), 20):]
        mom = last / float(w.mean()) - 1.0          # 温和动量延续先验
        drift = self.drift_coef * mom / max(pred_len, 1)
        v0 = float(ctx["volume"].to_numpy(dtype=float)[-1])
        out = np.empty((sample_count, pred_len, 6), dtype=float)
        for k in range(sample_count):
            rng = np.random.default_rng([self.seed, seed, k])   # 确定性
            r = drift + self.noise * rng.standard_normal(pred_len)
            cpath = last * np.cumprod(1.0 + r)
            o = np.concatenate(([last], cpath[:-1]))
            hi = np.maximum(o, cpath) * (1.0 + 0.005 * rng.random(pred_len))
            lo = np.minimum(o, cpath) * (1.0 - 0.005 * rng.random(pred_len))
            v = v0 * np.clip(1.0 + 0.1 * rng.standard_normal(pred_len), 0.1, None)
            a = v * cpath
            out[k] = np.stack([o, hi, lo, cpath, v, a], axis=1)
        return out


class RealKronosBackend:
    """真实 Kronos 后端(惰性加载 torch + HF 权重; 失败显式报错不假装)。

    每条路径独立调用 auto_regressive_inference(sample_count=1) + 独立种子,
    规避官方实现内部对多路径取均值(取不到分布)的问题; 采样种子日期驱动,
    保证截断重算一致(可过前视检测)。
    推理配置对齐官方 finetune/qlib_test.py: T=0.6, top_p=0.9。
    """

    def __init__(self, model_id: str | None = None, tokenizer_id: str | None = None,
                 device: str | None = None, max_context: int = 512, clip: float = 5.0,
                 temperature: float = 0.6, top_p: float = 0.9,
                 src_dir: str | None = None):
        self.model_id = model_id or os.environ.get(
            "CERTALPHA_KRONOS_MODEL", "NeoQuasar/Kronos-mini")
        self.tokenizer_id = tokenizer_id or os.environ.get(
            "CERTALPHA_KRONOS_TOKENIZER", "NeoQuasar/Kronos-Tokenizer-2k")
        self.src_dir = src_dir or os.environ.get("CERTALPHA_KRONOS_SRC", "")
        if not self.src_dir or not os.path.isdir(self.src_dir):
            raise RuntimeError(
                "RealKronosBackend 需要 Kronos 源码目录: 设 CERTALPHA_KRONOS_SRC "
                "指向 Kronos 仓库根(含 model/kronos.py)。certalpha 核心保持零 "
                "torch 依赖, 桥接为可选惰性导入; 离线测试请用 MockKronosBackend。")
        self._device = device
        self.max_context = max_context
        self.clip = clip
        self.T = temperature
        self.top_p = top_p
        self._loaded = False

    # ------------------------------------------------------------------
    def _load(self) -> None:
        if self._loaded:
            return
        try:
            import torch
        except ImportError as e:  # noqa: BLE001 — 诚实报错, 不降级假装
            raise RuntimeError(
                "RealKronosBackend 需要 torch(Kronos 官方要求 >=2.0): "
                "pip install torch; 或改用 MockKronosBackend(仅管线测试)") from e
        if self.src_dir not in sys.path:
            sys.path.insert(0, self.src_dir)
        from model.kronos import (Kronos, KronosTokenizer,      # noqa: PLC0415
                                  auto_regressive_inference, calc_time_stamps)
        self._torch = torch
        self._ari = auto_regressive_inference
        self._cts = calc_time_stamps
        self._model = Kronos.from_pretrained(self.model_id)
        self._tok = KronosTokenizer.from_pretrained(self.tokenizer_id)
        if self._device is None:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = self._model.to(self._device).eval()
        self._tok = self._tok.to(self._device).eval()
        self._loaded = True

    # ------------------------------------------------------------------
    def predict_paths(self, ctx: pd.DataFrame, x_stamp: pd.Series,
                      y_stamp: pd.Series, pred_len: int,
                      sample_count: int, seed: int = 0) -> np.ndarray:
        self._load()
        torch = self._torch
        x = ctx[list(CHANNEL_COLS)].to_numpy(dtype=float)       # (T, 6)
        mu = x.mean(axis=0)
        sd = x.std(axis=0) + 1e-5                                # 官方口径 +1e-5
        xn = np.clip((x - mu) / sd, -self.clip, self.clip)
        xt = torch.tensor(xn, dtype=torch.float32).unsqueeze(0)          # (1,T,6)
        xs = torch.tensor(self._cts(x_stamp).to_numpy(dtype=np.float32),
                          dtype=torch.float32).unsqueeze(0)              # (1,T,5)
        ys = torch.tensor(self._cts(y_stamp).to_numpy(dtype=np.float32),
                          dtype=torch.float32).unsqueeze(0)              # (1,pred_len,5)
        paths = []
        for k in range(sample_count):
            torch.manual_seed(int(seed) + k)                 # 日期驱动种子(外层注入)
            p = self._ari(self._tok, self._model, xt, xs, ys, self.max_context,
                          pred_len, clip=self.clip, T=self.T, top_k=0,
                          top_p=self.top_p, sample_count=1, verbose=False)
            paths.append(np.asarray(p[0], dtype=float))      # (pred_len, 6) 归一化空间
        return np.stack(paths) * sd + mu                     # 去归一化 (S, pred_len, 6)


# ---------------------------------------------------------------------------
# 因子抽取: 面板(MultiIndex field×code) → 4 个候选因子矩阵
# ---------------------------------------------------------------------------

FACTOR_KEYS = ("kronos_ret", "kronos_disp", "kronos_vol", "kronos_voldelta")


def _anchor_dates(idx: pd.DatetimeIndex, *, anchors: list | None,
                  anchor_every: int, min_history: int,
                  pred_len: int, n_cal: int) -> list:
    """锚点日: 默认按 anchor_every 步长扫描, 且保证 t 后还有 pred_len 个
    **日历日**(预测路径的 y_stamp 必须落在交易日历内)。"""
    if anchors is not None:
        return list(anchors)
    hi = n_cal - pred_len
    if hi <= min_history:
        return []
    return list(idx[min_history:hi:anchor_every])


def extract_kronos_factors(
    panel: pd.DataFrame,
    backend: KronosBackend,
    *,
    anchors: list | None = None,
    anchor_every: int = 1,
    lookback: int = 250,
    pred_len: int = 5,
    sample_count: int = 8,
    seed: int = 0,
    min_history: int = 60,
    calendar: pd.DatetimeIndex | None = None,
) -> tuple[dict[str, pd.DataFrame], dict]:
    """从面板抽取 Kronos 先验因子。

    panel: MultiIndex(field, code) 宽表(需 close/volume, open/high/low 供
    预测通道; amount 缺失时按官方口径 volume×均价补齐)。
    calendar: 完整交易日历(默认=面板日期轴)。y_stamp 取自日历而非面板未来行
    —— 交易日历是**先验已知**的合法输入(非行情, 无前视), 这样截断重算时
    锚点集与 y_stamp 保持不变, 前视检测才有意义。
    返回 (factors, meta): factors 为 4 个 date×stock 矩阵, **非锚点日=NaN**
    (信号刷新频率=锚点频率, 诚实标注不做前向填充); meta 含后端/参数/覆盖率
    等审计信息。
    """
    if not isinstance(panel.columns, pd.MultiIndex):
        raise ValueError("extract_kronos_factors 需要 MultiIndex(field, code) 面板")
    need = ["close", "volume", "open", "high", "low"]
    blocks: dict[str, pd.DataFrame] = {}
    for f in need:
        try:
            blocks[f] = panel[f]
        except KeyError as e:
            raise ValueError(f"面板缺少字段 {f!r}: Kronos 通道需要 OHLCV") from e
    try:
        blocks["amount"] = panel["amount"]
        has_amount = True
    except KeyError:
        has_amount = False
    codes = blocks["close"].columns
    idx = blocks["close"].index
    cal = pd.DatetimeIndex(calendar) if calendar is not None else idx
    cal_pos = {d: i for i, d in enumerate(cal)}
    anchor_list = _anchor_dates(idx, anchors=anchors, anchor_every=anchor_every,
                                min_history=min_history, pred_len=pred_len,
                                n_cal=len(cal))

    factors = {k: pd.DataFrame(np.nan, index=idx, columns=codes)
               for k in FACTOR_KEYS}
    n_calls = n_skip = 0
    for t in anchor_list:
        ci = cal_pos.get(pd.Timestamp(t))
        if ci is None or ci + pred_len >= len(cal):
            continue
        y_idx = cal[ci + 1:ci + 1 + pred_len]
        up_to_t = idx[idx <= t]                       # 只用 ≤t 的行情行(因果)
        hist_idx = up_to_t[max(0, len(up_to_t) - lookback):]
        # 采样种子由锚点日期驱动 → 截断重算(前视检测)得到相同值
        t_seed = (seed + int(pd.Timestamp(t).strftime("%Y%m%d"))) % (2 ** 31)
        for s in codes:
            cols = need + (["amount"] if has_amount else [])
            sub = pd.DataFrame({f: blocks[f].loc[hist_idx, s] for f in cols})
            sub = sub.dropna(subset=["close", "volume", "open", "high", "low"])
            if len(sub) < min_history or sub.index[-1] != t:
                n_skip += 1          # 历史不足/当日停牌 → 诚实 NaN, 不沿用旧值
                continue
            if not has_amount:
                sub["amount"] = (sub["volume"]
                                 * sub[["open", "high", "low", "close"]].mean(axis=1))
            paths = backend.predict_paths(
                sub[list(CHANNEL_COLS)], pd.Series(sub.index),
                pd.Series(y_idx), pred_len, sample_count, seed=t_seed)
            n_calls += 1
            last_close = float(sub["close"].iloc[-1])
            last_vol = float(sub["volume"].iloc[-1])
            pc = paths[:, :, _C_CLOSE] / last_close - 1.0        # (S, pred_len)
            factors["kronos_ret"].loc[t, s] = float(pc[:, -1].mean())
            factors["kronos_disp"].loc[t, s] = (
                float(pc[:, -1].std(ddof=1)) if sample_count > 1 else 0.0)
            factors["kronos_vol"].loc[t, s] = float(
                ((paths[:, :, 1] - paths[:, :, 2])
                 / np.maximum(paths[:, :, _C_CLOSE], 1e-12)).mean())
            factors["kronos_voldelta"].loc[t, s] = float(
                (paths[:, -1, _C_VOL] / last_vol - 1.0).mean())

    meta = {
        "backend_model_id": backend.model_id,
        "n_anchor_dates": len(anchor_list),
        "n_predict_calls": n_calls,
        "n_skipped_cells": n_skip,
        "anchor_every": anchor_every, "lookback": lookback,
        "pred_len": pred_len, "sample_count": sample_count,
        "calendar_provided": calendar is not None,
        "signal_refresh_note": "非锚点日=NaN(信号刷新频率=锚点频率), 不做前向填充",
        "honesty_note": "AI 先验因子仅是候选, 仍须走 prescreen/lookahead/DSR/PBO 全链",
    }
    return factors, meta


def make_kronos_factor_fn(backend: KronosBackend, key: str = "kronos_ret",
                          **cfg) -> Callable[[pd.DataFrame], pd.DataFrame]:
    """构造 factor_fn(panel) -> 因子矩阵 —— 可直接喂 detect_lookahead/ prescreen。

    对传入面板**就地重算**(锚点从面板日历推导), 因此截断重算可复现,
    前视检测是真实有效的(不是对预计算常量的空转)。
    """
    if key not in FACTOR_KEYS:
        raise ValueError(f"未知 Kronos 因子 {key!r}; 可选: {FACTOR_KEYS}")

    def fn(panel: pd.DataFrame) -> pd.DataFrame:
        factors, _ = extract_kronos_factors(panel, backend, **cfg)
        return factors[key]

    return fn
