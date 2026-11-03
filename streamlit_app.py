"""CertAlpha Streamlit MVP — 五阶段工作台（浏览器操作，复用 certalpha 模块）。

运行:
    pip install streamlit
    streamlit run streamlit_app.py

设计: UI 只做按钮/指标/图表, 全部验证逻辑直接 import certalpha 现有模块,
零前端工程化。约 120 行覆盖: 数据检查 / 因子生成 / 回测验证 / 严格确认 / 报告。
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import streamlit as st

from certalpha._paths import CACHE_DIR, NOTES_DIR
from certalpha.spec import FactorSpec, LabelSpec, Source

st.set_page_config(page_title="CertAlpha · AI 因子挖掘工作台", layout="wide")


# ---------------------------------------------------------------------------
# 缓存与 LLM 配置
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="加载 297 只股票面板…")
def get_bundle():
    from certalpha.panel_loader import build_panel
    return build_panel(CACHE_DIR)


def load_llm() -> dict:
    p = ROOT / ".llm_config.json"
    base = {"base_url": "https://api.deepseek.com", "api_key": "",
            "model": "deepseek-chat", "temperature": 0.7}
    if p.exists():
        try:
            base.update(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            pass
    return base


def save_llm(cfg: dict):
    (ROOT / ".llm_config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------------------
# 业务函数（直接复用 certalpha）
# ---------------------------------------------------------------------------
def data_check():
    b = get_bundle()
    close = b.close[b.codes]
    return {
        "股票数": int(close.shape[1]), "交易日": int(close.shape[0]),
        "覆盖率": f"{close.notna().mean().mean():.1%}",
        "区间": f"{close.index.min().date()} ~ {close.index.max().date()}",
        "universe": b.universe_type,
        "跳变>21%": int((close.pct_change().abs() > 0.21).sum().sum()),
    }


def generate_offline(n: int) -> list[dict]:
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "br", str(ROOT / "scripts" / "benchmark_routes.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return [{"factor_id": f"off_{i:02d}", "hypothesis": name, "expression": expr,
             "family": (params or {}).get("family", "")}
            for i, (name, expr, params, _) in enumerate(m.LLM_SPECS[:n])]


def generate_real(n: int, query: str) -> list[dict]:
    from certalpha.llm_adapter import HypothesisAgent, OpenAICompatClient
    cfg = load_llm()
    client = OpenAICompatClient(api_key=cfg["api_key"], base_url=cfg["base_url"],
                                model=cfg["model"], temperature=cfg["temperature"])
    agent = HypothesisAgent(client=client, notes_dir=str(NOTES_DIR), kb_top_k=3)
    out, prior = [], []
    for i in range(n):
        try:
            s = agent.propose([], seq=i + 1, query=query, prior_candidates=prior)
            prior.append({"expression": s.expression, "params": s.params})
            out.append({"factor_id": f"llm_{i:02d}", "hypothesis": s.hypothesis,
                        "expression": s.expression, "family": s.params.get("family", "")})
        except Exception as e:  # noqa: BLE001
            out.append({"factor_id": f"llm_{i:02d}", "error": str(e)[:120]})
    return out


def backtest(expression: str, profile: str):
    from certalpha.orchestrator import Orchestrator, config_from_profile
    from certalpha.panel_loader import build_fwd_returns
    import tempfile
    b = get_bundle()
    close = b.close[b.codes]
    panel = b.panel.loc[:, (slice(None), b.codes)]
    fwd = build_fwd_returns(close, 5, open_=b.open_[b.codes], timing="next_open")
    spec = FactorSpec(factor_id=f"ui_{int(time.time())}", hypothesis="UI",
                      economic_rationale="网页回测", expression=expression.strip(),
                      params={"family": "ui"}, label=LabelSpec(horizon=5),
                      source=Source(kb_docs=["streamlit"]))
    cfg = config_from_profile(profile, workdir=tempfile.mkdtemp(prefix="st_"),
                              use_global_trial_ledger=False, holdout_start="")
    use_pit = b.universe_type == "point_in_time"
    r = Orchestrator(cfg).process(spec, panel, fwd,
                                  universe_mask=b.universe_mask if use_pit else None)
    st_ = r.get("stages", {})
    return {"status": r.get("status"), "stages": list(st_.keys()),
            "prescreen": st_.get("prescreen"),
            "dsr": st_.get("fullcheck", {}).get("dsr", {}),
            "pbo": st_.get("fullcheck", {}).get("pbo", {})}


# ---------------------------------------------------------------------------
# 界面
# ---------------------------------------------------------------------------
st.title("CertAlpha · AI 因子挖掘工作台")
st.caption("不比收益率，比可证明的防过拟合纪律")

# —— 侧栏: LLM 配置 ——
with st.sidebar:
    st.header("AI 模型配置")
    cfg = load_llm()
    base_url = st.text_input("Base URL", cfg["base_url"])
    api_key = st.text_input("API Key", cfg.get("api_key", ""), type="password",
                            placeholder="留空 = 离线假设库演示")
    model = st.text_input("Model", cfg["model"])
    temperature = st.slider("Temperature", 0.0, 2.0, float(cfg.get("temperature", 0.7)))
    if st.button("保存配置"):
        save_llm({"base_url": base_url, "api_key": api_key,
                  "model": model, "temperature": temperature})
        st.success("已保存")
    st.divider()
    st.caption("无 Key 时因子生成自动用内置 30 个研报启发假设（离线可演示）。")

t1, t2, t3, t4, t5 = st.tabs(
    ["① 数据检查", "② 因子生成", "③ 回测验证", "④ 严格确认", "⑤ 报告"])

with t1:
    st.subheader("数据检查")
    if st.button("检查数据", type="primary"):
        with st.spinner("加载面板…"):
            d = data_check()
        cols = st.columns(3)
        for i, (k, v) in enumerate(d.items()):
            cols[i % 3].metric(k, v)

with t2:
    st.subheader("因子生成")
    n = st.number_input("数量", 1, 30, 8)
    real = st.checkbox("真实 LLM（需已配置 Key）")
    query = st.text_input("查询", "A股截面因子挖掘 异象")
    if st.button("生成因子", type="primary"):
        with st.spinner("生成中…"):
            items = generate_real(n, query) if (real and api_key) else generate_offline(n)
        st.session_state["factors"] = items
    if "factors" in st.session_state:
        for it in st.session_state["factors"]:
            if "error" in it:
                st.error(f"{it['factor_id']}: {it['error']}")
                continue
            with st.expander(f"{it['factor_id']} · {it['hypothesis']}"):
                st.code(it["expression"], language="python")
                st.caption(f"family: {it.get('family', '')}")

with t3:
    st.subheader("回测验证")
    expr = st.text_input("表达式", "rank(-(close/delay(close,21)-1))")
    profile = st.selectbox("协议", ["confirmation_snapshot_padded", "legacy_reproduction"])
    if st.button("回测", type="primary"):
        with st.spinner("全链验证中（前视→预筛→DSR/PBO）…"):
            r = backtest(expr, profile)
        c1, c2, c3 = st.columns(3)
        c1.metric("状态", r["status"])
        c2.metric("预筛 IC", r.get("prescreen", {}).get("mean_rankic"))
        c3.metric("DSR", r.get("dsr", {}).get("probability"))
        st.caption("stages: " + " → ".join(r["stages"]))

with t4:
    st.subheader("严格确认")
    st.info(
        "旧版页面不再允许直接运行 holdout。确证须先预注册并冻结合同，"
        "再从主工作台提交一次性授权，由独立 worker 执行；修改内容必须新建协议和 run ID。"
    )
    st.button("运行严格 Campaign（请到主工作台预注册）", disabled=True)

with t5:
    st.subheader("报告")
    if st.button("加载报告", type="primary"):
        sp = ROOT / "certalpha_runs" / "d3_confirmation" / "summary.json"
        if sp.exists():
            st.json(json.loads(sp.read_text(encoding="utf-8")))
        else:
            st.warning("尚无证书，先运行「严格确认」")
