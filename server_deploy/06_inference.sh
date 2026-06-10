#!/usr/bin/env bash
# ============================================================
#  06_inference.sh  —  训练完成后跑推理 + 评估
#  用法：bash 06_inference.sh <exp_dir>
#  示例：bash 06_inference.sh experiments/merged_v1_20260610_123456
#  行为：默认用程文博的动态阈值搜索版（run_inference.py / evaluate.py 已融合进 merged/code/）
#        若 GT 缺失/搜索失败，自动回退到 baseline 行为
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

# ── 1. 推理（带动态阈值搜索） ─────────────────────────
echo "[INFER] STEP 1: 推理 + 动态阈值搜索 …"
echo "[INFER]   优先用 merged/code/run_inference.py（程文博版，含 per-class 动态阈值）"
echo ""

# 检查 GT 是否存在
gt_count=$(find "$GT_ROOT" -name "*.json" 2>/dev/null | wc -l)
if [ "$gt_count" -eq 0 ]; then
    echo "[INFER] ⚠ GT 目录无 JSON → 自动禁用动态阈值搜索（用 baseline 全局阈值）"
    SEARCH_FLAG="--no_search"
else
    SEARCH_FLAG=""
fi

python run_inference.py \
    --exp_dir "$EXP_DIR" \
    --gt_root "$GT_ROOT" \
    --save_thresholds "$EXP_DIR/thresholds.json" \
    $SEARCH_FLAG \
    --split test 2>&1 | tee "$EXP_DIR/inference_run.log"

# 检查 JSON 数量
json_count=$(find "$EXP_DIR/inference_outputs" -name "*.json" 2>/dev/null | wc -l)
if [ "$json_count" -eq 0 ]; then
    echo "[INFER] ✗ 未生成 inference JSON → 终止"
    exit 1
fi
echo "[INFER] ✓ 生成 $json_count 个 inference JSON"

# 检查 thresholds.json 是否生成
if [ -f "$EXP_DIR/thresholds.json" ] && [ -s "$EXP_DIR/thresholds.json" ]; then
    echo "[INFER] ✓ 动态阈值已保存到 thresholds.json"
    THRESH_FLAG="--thresholds_json $EXP_DIR/thresholds.json"
else
    echo "[INFER] ⚠ thresholds.json 未生成（GT 缺失或搜索失败）→ 用全局默认阈值评估"
    THRESH_FLAG=""
fi

# ── 2. 评估（用动态阈值） ─────────────────────────────
echo ""
echo "[INFER] STEP 2: 评估（merged/code/evaluate.py，程文博版） …"
python evaluate.py \
    --exp_dir "$EXP_DIR" \
    --gt_root "$GT_ROOT" \
    $THRESH_FLAG \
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
echo "  ===== 关键指标 ====="
if [ -f "$EXP_DIR/eval_summary.txt" ]; then
    grep -A 5 "Mask mAP" "$EXP_DIR/eval_summary.txt" | head -8
    echo ""
    echo "  ===== Per-class Mask mAP ====="
    grep -A 15 "PER-CLASS" "$EXP_DIR/eval_summary.txt" | head -16
else
    echo "[INFER] ⚠ 评估报告未生成"
fi
