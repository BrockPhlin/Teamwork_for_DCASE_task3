#!/usr/bin/env bash
# ============================================================
#  02_install_env.sh  —  在服务器上安装 Python 环境 + 依赖
#  平台：Linux x86_64 + CUDA 12.x + A100 40G（推荐）
#  跑前：服务器上已有 conda
# ============================================================

set -e

# ── 配置 ───────────────────────────────────────────────
WORK_DIR="/data/dcase2026_task3"
ENV_NAME="dcase2026"
PYTHON_VERSION="3.10.19"
CUDA_VERSION="12.1"   # PyTorch 官方 wheel 对应的 CUDA 版本

cd "$WORK_DIR"

# ── 1. Conda 环境 ──────────────────────────────────────
echo "[ENV] 创建 conda 环境 $ENV_NAME (Python $PYTHON_VERSION) …"
conda create -n "$ENV_NAME" python="$PYTHON_VERSION" -y
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

# ── 2. PyTorch + CUDA ──────────────────────────────────
echo "[ENV] 安装 PyTorch (CUDA $CUDA_VERSION) …"
conda install -y -c pytorch -c nvidia \
    pytorch torchvision torchaudio \
    pytorch-cuda="$CUDA_VERSION"

# ── 3. 基础依赖 ────────────────────────────────────────
echo "[ENV] 安装基础依赖 …"
pip install --no-cache-dir \
    numpy scipy soundfile librosa \
    scikit-image scikit-learn Pillow tqdm \
    pycocotools astropy matplotlib psutil \
    pyyaml

# ── 4. Dasheng（可选，徐莘宁的语义流） ─────────────────
echo "[ENV] 安装 Dasheng 依赖（可选） …"
pip install --no-cache-dir transformers || {
    echo "[ENV] ⚠ transformers 安装失败，启用 Dasheng 时会报错；可继续跑，去掉 --no_dasheng 即可"
}

# ── 5. 验证 GPU + 关键 import ─────────────────────────
echo ""
echo "[ENV] 验证 GPU …"
python -c "
import torch
print('PyTorch :', torch.__version__)
print('CUDA    :', torch.cuda.is_available())
if torch.cuda.is_available():
    print('Device  :', torch.cuda.get_device_name(0))
    print('VRAM    :', torch.cuda.get_device_properties(0).total_memory / 1e9, 'GB')
    x = torch.zeros(2, 2, device='cuda')
    print('GPU op  :', (x + 1).sum().item(), '✓')
"

echo ""
echo "[ENV] 验证 baseline 关键 import …"
cd "$WORK_DIR/code"
python -c "
import lam_model
print('✓ lam_model')

import augmentation
have = [n for n in dir(augmentation) if n in ('RirConvolver','NoiseMixer','GainRandomizer','SeldAugmentor')]
print('✓ augmentation:', have)

import acoustic_features
have = [n for n in dir(acoustic_features) if n in ('DashengWrapper','AcousticFeatureExtractor')]
print('✓ acoustic_features:', have)

import model
have = [n for n in dir(model) if n in ('EnergyInstanceModel','FPNEnergyDecoder','SEBlock')]
print('✓ model:', have)

print('\\n[ENV] ✓ 所有 import 通过')
"

# ── 6. 验证 UpLAM 权重 ────────────────────────────────
echo ""
echo "[ENV] 验证 UpLAM 权重 …"
if [ -f "UpLAM.pth" ]; then
    python -c "
import torch
ckpt = torch.load('UpLAM.pth', map_location='cpu', weights_only=True)
print('✓ UpLAM.pth loaded, keys =', len(ckpt.keys()) if isinstance(ckpt, dict) else 'N/A')
"
else
    echo "[ENV] ⚠ UpLAM.pth 不在当前目录！请确认它与 train.py 同目录"
    exit 1
fi

# ── 7. 验证数据集可读 ──────────────────────────────────
echo ""
echo "[ENV] 验证数据集 …"
DATASET_DIR="$WORK_DIR/dataset"
for d in frames mic_dev labels_dev; do
    if [ -d "$DATASET_DIR/$d" ]; then
        n=$(find "$DATASET_DIR/$d" -type f | wc -l)
        echo "  ✓ $d : $n files"
    else
        echo "  ✗ $d : MISSING — 请先跑 01_upload_dataset.sh"
        exit 1
    fi
done

echo ""
echo "[ENV] ✓ 环境准备完成。下一步：跑 03_smoke_test.sh"
