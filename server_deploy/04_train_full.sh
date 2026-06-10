#!/usr/bin/env bash
# ============================================================
#  04_train_full.sh  —  完整 200 epoch 训练
#  用法：bash 04_train_full.sh <exp_name>
#  示例：bash 04_train_full.sh merged_v1
# ============================================================

set -e

EXP_NAME="${1:-merged_full}"

WORK_DIR="/data/dcase2026_task3"
cd "$WORK_DIR/code"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dcase2026

# ── 训练前确认 ────────────────────────────────────────
echo "[TRAIN] 实验名: $EXP_NAME"
echo "[TRAIN] GPU:    $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
echo "[TRAIN] VRAM:   $(nvidia-smi --query-gpu=memory.total --format=csv,noheader 2>/dev/null | head -1)"
echo "[TRAIN] PyTorch:$(python -c 'import torch; print(torch.__version__)' 2>/dev/null)"
echo "[TRAIN] CUDA:   $(python -c 'import torch; print(torch.cuda.is_available())' 2>/dev/null)"
echo ""

# ── 选项说明（取消注释以切换） ────────────────────────
EXTRA_ARGS=""

# 是否启用 RIR 增强（需要 TAU-SRIR_DB）
# EXTRA_ARGS="$EXTRA_ARGS"  # ← 默认启用
# EXTRA_ARGS="$EXTRA_ARGS --no_rir"   # ← 关掉 RIR

# 是否启用环境噪声（需要 FSD50K）
# EXTRA_ARGS="$EXTRA_ARGS"
# EXTRA_ARGS="$EXTRA_ARGS --no_noise"

# 是否启用 Dasheng（会下载 ~350MB）
EXTRA_ARGS="$EXTRA_ARGS --no_dasheng"

echo "[TRAIN] 训练参数: --exp_name $EXP_NAME $EXTRA_ARGS"
echo ""

# ── 后台启动训练（用 nohup，断网不挂） ──────────────────
mkdir -p logs
LOG_FILE="logs/train_${EXP_NAME}_$(date +%Y%m%d_%H%M%S).log"

echo "[TRAIN] 训练将在后台启动，日志写入 $LOG_FILE"
echo "[TRAIN] 用 'tail -f $LOG_FILE' 实时查看"
echo ""

nohup python train.py --exp_name "$EXP_NAME" $EXTRA_ARGS > "$LOG_FILE" 2>&1 &
TRAIN_PID=$!
echo "[TRAIN] PID: $TRAIN_PID"

# ── 持续监控（前 60 秒每 10 秒打一次，之后退出） ──────
echo ""
echo "[TRAIN] 监控前 60 秒："
for i in 1 2 3 4 5 6; do
    sleep 10
    if ps -p $TRAIN_PID > /dev/null; then
        # 看最新一行日志
        last=$(tail -1 "$LOG_FILE" 2>/dev/null | head -c 100)
        echo "  [$(date +%H:%M:%S)] 进程运行中：$last"
    else
        echo "  [$(date +%H:%M:%S)] 进程已退出（崩溃？）。最近日志："
        tail -30 "$LOG_FILE"
        exit 1
    fi
done

echo ""
echo "[TRAIN] ✓ 训练已在后台稳定运行。后续操作："
echo "  tail -f $LOG_FILE                          # 实时看日志"
echo "  ps -p $TRAIN_PID                           # 看进程状态"
echo "  bash 05_monitor.sh experiments/$EXP_NAME  # 启动定期监控"
echo "  bash 06_inference.sh experiments/$EXP_NAME_<时间戳>  # 训练完后跑推理"
