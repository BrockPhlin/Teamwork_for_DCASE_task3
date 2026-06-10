#!/usr/bin/env bash
# ============================================================
#  06_inference.sh  —  训练完成后跑推理 + 评估
#  用法：bash 06_inference.sh <exp_dir>
#  示例：bash 06_inference.sh experiments/merged_v1_20260610_123456
# ============================================================

set -e

EXP_DIR="${1:?Usage: bash 06_inference.sh <exp_dir>}"
WORK_DIR="/data/dcase2026_task3"
GT_ROOT="/data/dcase2026_task3/dataset/labels_dev"

cd "$WORK_DIR/code"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dcase2026

# ── 校验 ──────────────────────────────────────────────
if [ ! -f "$EXP_DIR/energy_seg_best.pth" ]; then
    echo "[INFER] ✗ $EXP_DIR/energy_seg_best.pth 不存在"
    exit 1
fi

# ── 1. 推理 ───────────────────────────────────────────
echo "[INFER] 开始推理 …"
python run_inference.py \
    --exp_dir "$EXP_DIR" \
    --gt_root "$GT_ROOT" \
    --save_thresholds "$EXP_DIR/thresholds.json" \
    --split test 2>&1 | tee "$EXP_DIR/inference_run.log"

# 检查 JSON 数量
json_count=$(find "$EXP_DIR/inference_outputs" -name "*.json" 2>/dev/null | wc -l)
echo "[INFER] ✓ 生成 $json_count 个 inference JSON"

# ── 2. 评估（带动态阈值） ─────────────────────────────
# 如果你想要 baseline 评估（不带动态阈值），把 --thresholds_json 去掉
echo ""
echo "[INFER] 开始评估 …"
python evaluate.py \
    --exp_dir "$EXP_DIR" \
    --gt_root "$GT_ROOT" \
    --thresholds_json "$EXP_DIR/thresholds.json" \
    --split test 2>&1 | tee "$EXP_DIR/eval_run.log"

# ── 3. 报告 ───────────────────────────────────────────
echo ""
echo "============================================================"
echo "[INFER] ✓✓✓ 推理 + 评估完成"
echo "============================================================"
echo ""
echo "  推理 JSON : $EXP_DIR/inference_outputs/*.json"
echo "  动态阈值 : $EXP_DIR/thresholds.json"
echo "  评估报告 : $EXP_DIR/eval_summary.txt"
echo ""
echo "  Mask mAP / AP50 / Pearson r / Distance MAPE:"
grep -A 3 "Mask mAP" "$EXP_DIR/eval_summary.txt" | head -10
echo ""
echo "  Per-class Mask mAP:"
grep -A 15 "PER-CLASS" "$EXP_DIR/eval_summary.txt" | head -16
