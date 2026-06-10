#!/usr/bin/env bash
# ============================================================
#  05_monitor.sh  —  训练监控（定期打印 loss / GPU / 进度）
#  用法：bash 05_monitor.sh <exp_dir>
#  行为：每 5 分钟打印一次最新训练状态
#  停止：Ctrl+C
# ============================================================

EXP_DIR="${1:?Usage: bash 05_monitor.sh <exp_dir>}"
LOG_FILE="$EXP_DIR/train.log"
CKPT="$EXP_DIR/energy_seg_best.pth"

if [ ! -f "$LOG_FILE" ]; then
    echo "[MON] ✗ 找不到 $LOG_FILE"
    exit 1
fi

echo "[MON] 监控 $EXP_DIR（每 60 秒刷新，按 Ctrl+C 退出）"
echo "============================================================"

while true; do
    clear
    echo "==== 监控时间 $(date) ===="
    echo ""

    # ── 1. GPU 状态 ────────────────────────────────────
    echo "[GPU]"
    nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu \
               --format=csv 2>/dev/null | head -3
    echo ""

    # ── 2. 最新 epoch 训练摘要 ─────────────────────────
    echo "[最新 epoch 摘要]"
    grep -A 20 "Epoch.*Completed" "$LOG_FILE" | tail -30
    echo ""

    # ── 3. Best loss ──────────────────────────────────
    if [ -f "$CKPT" ]; then
        ckpt_size=$(du -h "$CKPT" | cut -f1)
        ckpt_time=$(stat -c %y "$CKPT" 2>/dev/null | cut -d. -f1)
        echo "[Checkpoint] $ckpt_size,  修改于 $ckpt_time"
    else
        echo "[Checkpoint] 尚未生成"
    fi
    echo ""

    # ── 4. Tripwire 状态 ──────────────────────────────
    trip_count=$(grep -c "FATAL" "$LOG_FILE" 2>/dev/null || echo 0)
    if [ "$trip_count" -gt 0 ]; then
        echo "⚠ [FATAL] 检测到 $trip_count 条致命错误，训练可能已终止"
        grep "FATAL" "$LOG_FILE" | tail -3
    fi

    # ── 5. 进程状态 ──────────────────────────────────
    pid=$(pgrep -f "train.py --exp_name" | head -1)
    if [ -n "$pid" ]; then
        echo "[Process] PID=$pid  运行中 ✓"
    else
        echo "[Process] 训练已结束 ✗"
        break
    fi

    sleep 60
done
