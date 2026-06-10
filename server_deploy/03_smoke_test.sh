#!/usr/bin/env bash
# ============================================================
#  03_smoke_test.sh  —  烟测：1 epoch + 1 sequence 推理
#  目的：确认整条 pipeline（数据 → 模型 → 损失 → 推理 → JSON）跑通
#  耗时：约 5-15 分钟
# ============================================================

set -e

WORK_DIR="/data/dcase2026_task3"
cd "$WORK_DIR/code"

# 激活环境
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dcase2026

# ── 1. 1-epoch 烟测训练 ────────────────────────────────
echo ""
echo "============================================================"
echo "[SMOKE] STEP 1: 1-epoch 训练（验证 forward + 损失 + 反向传播）"
echo "============================================================"

# 临时把 NUM_EPOCHS / TRAIN_FRAMES_PER_EPOCH 改小
# 做法：传 --num_epochs 1（train.py 支持）+ 临时 sed 改 frames_per_epoch
cp train.py train.py.bak
sed -i 's/^TRAIN_FRAMES_PER_EPOCH = .*/TRAIN_FRAMES_PER_EPOCH = 300/' train.py
grep "^TRAIN_FRAMES_PER_EPOCH" train.py

python train.py --exp_name smoke --num_epochs 1 --no_dasheng 2>&1 | tee /tmp/smoke_train.log

# 恢复
mv train.py.bak train.py
grep "^TRAIN_FRAMES_PER_EPOCH" train.py

# 检查 1：checkpoint 是否生成
if [ ! -f "experiments/smoke_*/energy_seg_best.pth" ]; then
    echo "[SMOKE] ✗ 训练未生成 checkpoint"
    exit 1
fi
echo "[SMOKE] ✓ 训练 checkpoint 已生成"

# ── 2. 1-sequence 推理烟测 ────────────────────────────
echo ""
echo "============================================================"
echo "[SMOKE] STEP 2: 1-sequence 推理（验证 inference + JSON 格式）"
echo "============================================================"

# 用 baseline 的 run_inference.py（merged/ 里有）
# 限制到 5 个 sequence 跑
python run_inference.py \
    --exp_dir experiments/smoke_* \
    --num_seqs 2 \
    --split test 2>&1 | tee /tmp/smoke_infer.log

# 检查 2：JSON 文件是否生成
json_count=$(find experiments/smoke_*/inference_outputs -name "*.json" 2>/dev/null | wc -l)
if [ "$json_count" -lt 1 ]; then
    echo "[SMOKE] ✗ 未生成 inference JSON"
    exit 1
fi
echo "[SMOKE] ✓ 推理 JSON 已生成 ($json_count 个文件)"

# ── 3. 评估烟测 ────────────────────────────────────────
echo ""
echo "============================================================"
echo "[SMOKE] STEP 3: 评估（验证 evaluate.py 完整跑通）"
echo "============================================================"

python evaluate.py \
    --exp_dir experiments/smoke_* \
    --gt_root /data/dcase2026_task3/dataset/labels_dev \
    --split test 2>&1 | tee /tmp/smoke_eval.log

if [ ! -f "experiments/smoke_*/eval_summary.txt" ]; then
    echo "[SMOKE] ✗ 评估未生成报告"
    exit 1
fi
echo "[SMOKE] ✓ 评估报告已生成"

# ── 4. JSON schema 校验 ────────────────────────────────
echo ""
echo "============================================================"
echo "[SMOKE] STEP 4: 验证 JSON 输出 schema 正确"
echo "============================================================"

python -c "
import json, glob, sys
files = glob.glob('experiments/smoke_*/inference_outputs/*.json')
if not files:
    print('NO JSON FOUND'); sys.exit(1)
required_keys = {'metadata_frame_index','instance_id','category_id','score','distance','segmentation'}
fp = files[0]
with open(fp) as f: data = json.load(f)
n_anns = len(data.get('annotations', []))
print(f'File : {fp}')
print(f'#anns: {n_anns}')
if n_anns == 0:
    print('NO ANNOTATIONS — score_thr 太高？'); sys.exit(1)
ann0 = data['annotations'][0]
missing = required_keys - set(ann0.keys())
if missing:
    print(f'MISSING KEYS: {missing}'); sys.exit(1)
# segmentation 必须是 [[x, y, e], ...]
seg = ann0['segmentation']
if not isinstance(seg, list) or not isinstance(seg[0], list):
    print('BAD segmentation structure'); sys.exit(1)
trip = seg[0][0]
if not (isinstance(trip, list) and len(trip) == 3):
    print('BAD triplet structure'); sys.exit(1)
print(f'✓ All required keys present')
print(f'✓ segmentation: list of {len(seg[0])} triplets, first = [{trip[0]:.2f}, {trip[1]:.2f}, {trip[2]:.4f}]')
"

echo ""
echo "============================================================"
echo "[SMOKE] ✓✓✓ 全部 4 步通过。可以跑正式训练了。"
echo "============================================================"
echo ""
echo "下一步："
echo "  bash 04_train_full.sh merged_v1     # 200 epoch 完整训练"
