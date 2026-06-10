#!/usr/bin/env bash
# ============================================================
#  03b_tiny_smoke.sh  —  极小烟测：1 batch forward + backward
#  目的：3 分钟内确认 GPU + 数据 + 模型能跑（不写 checkpoint）
#  适合：第一次连服务器时验证
# ============================================================

set -e

WORK_DIR="/data/dcase2026_task3"
cd "$WORK_DIR/code"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dcase2026

echo "============================================================"
echo "[TINY] 极小烟测：1 step forward + backward"
echo "============================================================"

python << 'EOF'
import sys, os, time
import torch
import torch.nn.functional as F

print(f"[TINY] PyTorch:  {torch.__version__}")
print(f"[TINY] CUDA:     {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"[TINY] Device:   {torch.cuda.get_device_name(0)}")
    print(f"[TINY] VRAM:     {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# 1. 装 train.py 的 patch
import importlib
sys.path.insert(0, '.')
from train import install_forward_patch
install_forward_patch(alpha=1.0, beta=2.0, gamma=1.0, delta=0.5,
                      focal_gamma=2.0, dice_smooth=1.0)

# 2. import 模型 + 数据
from model import EnergyInstanceModel, get_sequence_infos, EnergySegDataset
from acoustic_features import AcousticFeatureExtractor
from augmentation import SeldAugmentor
from torch.utils.data import DataLoader

LABELS_BASE = "/data/dcase2026_task3/dataset/labels_dev"
MIC_BASE    = "/data/dcase2026_task3/dataset/mic_dev"
FRAMES_BASE = ""

# 3. 找 1 个 train sequence
train_infos = get_sequence_infos("train", LABELS_BASE, FRAMES_BASE)
print(f"[TINY] {len(train_infos)} train sequences found")
if not train_infos:
    print("[TINY] ✗ 没找到 train sequences — 数据集路径错？")
    sys.exit(1)
seq = train_infos[0]
print(f"[TINY] Using sequence: {seq[2]}")

# 4. 起 extractor + dataset
extractor = AcousticFeatureExtractor(
    uplam_checkpoint="/data/dcase2026_task3/code/UpLAM.pth",
    device=torch.device("cpu"),
    num_bands=9,
)
ds = EnergySegDataset(
    sequence_infos=[seq],
    frames_base=FRAMES_BASE, mic_base=MIC_BASE,
    acoustic_extractor=extractor,
    frames_per_epoch=4,        # 极小
    img_w=360, img_h=180, dist_norm=500.0,
    cache_max_size=10, augmentor=None,
)
print(f"[TINY] Dataset size: {len(ds)}")

# 5. 起模型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = EnergyInstanceModel(num_classes=14, n_channels=12, img_w=360, img_h=180).to(device)
model.train()
print(f"[TINY] Model on {device}, params: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")

# 6. 取 1 个 batch
loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0, collate_fn=lambda b: ([x[0] for x in b], [x[1] for x in b]))
images, targets = next(iter(loader))
images = [im.to(device) for im in images]
targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in t.items()} for t in targets]
print(f"[TINY] Batch: {len(images)} images, target keys: {list(targets[0].keys())[:5]}")

# 7. forward + backward
t0 = time.time()
with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
    losses = model(images, targets)
total = sum(losses.values())
print(f"[TINY] Forward done in {time.time()-t0:.1f}s, total loss = {total.item():.4f}")
for k, v in losses.items():
    print(f"        {k}: {v.item():.4f}")

t0 = time.time()
total.backward()
print(f"[TINY] Backward done in {time.time()-t0:.1f}s")

# 8. 检查显存峰值
if torch.cuda.is_available():
    peak = torch.cuda.max_memory_allocated() / 1e9
    print(f"[TINY] Peak GPU memory: {peak:.2f} GB")

print()
print("============================================================")
print("[TINY] ✓✓✓ 极小烟测全部通过。GPU + 数据 + 模型 + forward + backward 都 OK")
print("============================================================")
print()
print("下一步：")
print("  bash 03_smoke_test.sh        # 1-epoch 烟测")
EOF
