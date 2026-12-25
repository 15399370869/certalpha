#!/bin/bash
# go_v2_campaign.sh — v2 因子挖掘全量跑批入口（匡时云卷持久化版本）
# 用法: bash /gemini/data-1/scripts/go_v2_campaign.sh [--smoke|--resume]
#
# 设计:
#   - 容器漂移时重建 /workspace → /gemini/data-1 软链
#   - 账本去重: 按 shard_id 首记胜出（先到先得）
#   - 看门狗: 每 20min 判活（CPU 双采样）, 慢但在算不杀
#   - 幂等续跑: 从已完成的 shard 后继续

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
CAMPAIGN_ROOT="${CAMPAIGN_ROOT:-$PROJECT_ROOT/certalpha_runs/factor_v2/campaign_v2}"
WORKERS="${WORKERS:-8}"
LOG_FILE="${CAMPAIGN_ROOT}/campaign.log"
WATCHDOG_LOG="${CAMPAIGN_ROOT}/watchdog.log"
HEARTBEAT_FILE="${CAMPAIGN_ROOT}/.heartbeat"

# ── 1. 修复容器漂移 ──────────────────────────────────────
if [ "$(readlink -f /workspace 2>/dev/null)" != "$PROJECT_ROOT" ]; then
    echo "[go] 修复 /workspace → $PROJECT_ROOT"
    rm -f /workspace
    ln -sfn "$PROJECT_ROOT" /workspace 2>/dev/null || true
    # 重建 python 路径
    export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
fi

# ── 2. 清理宿主 Python 环境 ──────────────────────────────
unset PYTHONPATH PYTHONHOME

VENV_PYTHON="$PROJECT_ROOT/.venv/bin/python3"
if [ ! -x "$VENV_PYTHON" ]; then
    echo "[go] .venv 不存在, 尝试系统 python3"
    VENV_PYTHON="$(command -v python3)"
fi

CHAIN_CMD=("$VENV_PYTHON" -u "$PROJECT_ROOT/scripts/v2_campaign_chain.py")

# ── 3. 解析参数 ──────────────────────────────────────────
MODE="neg-mine"
SMOKE=false
RESUME=false

for arg in "$@"; do
    case "$arg" in
        --smoke) SMOKE=true; MODE="smoke" ;;
        --resume) RESUME=true ;;
        --neg-mine) MODE="neg-mine" ;;
        --workers=*) WORKERS="${arg#*=}" ;;
    esac
done

echo "[go] $(date '+%Y-%m-%d %H:%M:%S') 启动 v2_campaign $MODE"
echo "      workers=$WORKERS resume=$RESUME project=$PROJECT_ROOT"

# ── 4. 看门狗进程（后台 20min 轮询） ────────────────────
start_watchdog() {
    (
        while true; do
            sleep 1200  # 20min
            if [ ! -f "$HEARTBEAT_FILE" ]; then
                echo "[watchdog] $(date) no heartbeat — skipping (刚启动)"
                continue
            fi
            # CPU 双采样判活
            CPU1=$(awk '{print $1+$2}' /proc/stat 2>/dev/null || echo 0)
            sleep 5
            CPU2=$(awk '{print $1+$2}' /proc/stat 2>/dev/null || echo 0)
            if [ "$CPU1" = "$CPU2" ] && [ "$CPU1" != "0" ]; then
                echo "[watchdog] $(date) CPU 静止 5s — 可能卡死, 记录但暂不杀"
                echo "STALL_WARNING=$(date)" >> "$WATCHDOG_LOG"
            else
                echo "[watchdog] $(date) 正常运行" >> "$WATCHDOG_LOG"
            fi
        done
    ) &
    echo $! > "${CAMPAIGN_ROOT}/.watchdog_pid"
    echo "[go] watchdog started (20min interval, pid $(cat ${CAMPAIGN_ROOT}/.watchdog_pid))"
}

mkdir -p "$CAMPAIGN_ROOT"

# ── 5. 执行 ──────────────────────────────────────────────
trap 'echo "[go] $(date) 收到信号, 记录 heartbeat 后退出" >> "$LOG_FILE"; date +%s > "$HEARTBEAT_FILE"' INT TERM

start_watchdog

echo "[go] $(date) 开始执行 $MODE" | tee -a "$LOG_FILE"

if [ "$SMOKE" = true ]; then
    "${CHAIN_CMD[@]}" --smoke 2>&1 | tee -a "${CAMPAIGN_ROOT}/smoke.log"
    echo "[go] smoke exit_code=$?" | tee -a "$LOG_FILE"
else
    "${CHAIN_CMD[@]}" --neg-mine \
        --workers "$WORKERS" \
        --out "$CAMPAIGN_ROOT" \
        2>&1 | tee -a "$LOG_FILE"
    echo "[go] campaign exit_code=$?" | tee -a "$LOG_FILE"
fi

# ── 6. 退出清理 ──────────────────────────────────────────
date +%s > "$HEARTBEAT_FILE"
WPID=$(cat "${CAMPAIGN_ROOT}/.watchdog_pid" 2>/dev/null || echo "")
[ -n "$WPID" ] && kill "$WPID" 2>/dev/null || true

echo "[go] $(date) 完成" | tee -a "$LOG_FILE"