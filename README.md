# Merged · DCASE 2026 Task 3 — 融合三组优化后的训练代码

> 这是 `/Users/bob/Desktop/merged/` 目录，**最终用来训练**的代码就在 `code/` 下。

---

## 1. 这是什么

三个人分别负责 DCASE 2026 Task 3 的一个改进方向：

| 方向 | 同学 | 改进点 | 产出文件 |
|---|---|---|---|
| **S_A** 数据/特征流 | 徐莘宁 | RIR 混响、噪声叠加、SpecAugment、通道交换（X/Z + 标签联动）、Dasheng Embedding | `acoustic_features.py` + `augmentation.py` |
| **S_B** 模型结构 | 薛逸龙 | FPNEnergyDecoder 改 U-Net-lite + SE 通道注意力 + 通道数 128→96 | `model.py`（其中 `FPNEnergyDecoder` / `SEBlock` 改了）|
| **S_C** 损失函数 | 程文博 | BCE + Dice + Focal 组合损失、Fullmap 损失 δ·BCE+(1-δ)·MSE、动态阈值后处理 | `train.py`（monkey-patch） + `run_inference.py` + `evaluate.py` |

**本目录**把三人的代码融合到 `code/` 下，并新增一个**统一的训练入口**（`code/train.py`），它会：
1. **引用** 徐莘宁的 `acoustic_features.py` + `augmentation.py`（自动拿到所有增强）
2. **引用** 薛逸龙的 `model.py`（自动拿到 U-Net FPN + SE）
3. **monkey-patch** 替换 `EnergyInstanceModel.forward` 把 MSE 换成 BCE+Dice+Focal
4. **统一注入** 所有 augmentor 到 extractor（per-wav / per-epoch 缓存）

---

## 2. 文件清单

```
merged/
├── README.md              ← 你正在看的
└── code/
    ├── train.py           ← 融合版训练入口（这是你要跑的脚本）
    ├── model.py           ← 薛逸龙 U-Net FPN + SE
    ├── lam_model.py       ← baseline UpLAM
    ├── acoustic_features.py ← 徐莘宁（RIR / noise / Dasheng）
    ├── augmentation.py    ← 徐莘宁（X/Z 通道交换 + 标签联动）
    ├── convert_tau_srir.py ← 徐莘宁的一次性工具
    ├── UpLAM.pth          ← baseline 预训练权重
    ├── run_inference.py   ← baseline（来自 /Volumes/Capitano/.../code/）
    └── evaluate.py        ← baseline（来自 /Volumes/Capitano/.../code/）
```

> **注意**：`run_inference.py` 和 `evaluate.py` 暂时没融合程文博的"动态阈值搜索"——如果想用，按他 `/Users/bob/Desktop/程文博/` 下的版本替换即可。

---

## 3. 上服务器前的准备

### 3.1 修改路径

打开 `code/train.py`，把 4 个路径常量改成你服务器上的实际路径：

```python
# ── 2.1 数据集路径 ──────────────────────────────────────
FRAMES_BASE      = ""                # Track A：空字符串
LABELS_BASE      = "/data/dcase2026_task3/dataset/labels_dev"
MIC_BASE         = "/data/dcase2026_task3/dataset/mic_dev"
UPLAM_CHECKPOINT = "/data/dcase2026_task3/code/UpLAM.pth"

# ── 2.3 增强资源路径 ────────────────────────────────────
RIR_DIR          = "/data/dcase2026_task3/dataset/rir_dir"           # 可选
NOISE_DIR        = "/data/dcase2026_task3/dataset/fsd50k_noise_24k"  # 可选
```

### 3.2 准备 RIR / 噪声 / Dasheng 资源（按需）

| 资源 | 来源 | 是否必须 |
|---|---|---|
| **TAU-SRIR_DB** | https://zenodo.org/records/6408611 | 否（`ENABLE_RIR=False` 跳过）|
| **FSD50K 噪声子集** | https://zenodo.org/records/6408611 之外的 FSD50K | 否（`ENABLE_NOISE=False` 跳过）|
| **Dasheng 权重** | `mispeech/dasheng-base`（HF）或本地 | 否（`ENABLE_DASHENG=False` 跳过）|

**推荐第一次训练**：关掉 RIR / Noise / Dasheng，**只跑"薛逸龙 U-Net + 程文博组合损失"**，确保最稳。

```bash
python train.py --exp_name merged_smoke --no_rir --no_noise --no_dasheng
```

加上后再逐步打开。

### 3.3 烟测

训练前先做 1-epoch 烟测，避免跑 200 epoch 中途崩：

```python
# 临时改 train.py 顶部
TRAIN_FRAMES_PER_EPOCH = 500
NUM_EPOCHS = 1
```

或者直接：
```bash
python train.py --exp_name smoke --num_epochs 1
# 同时临时把 train.py 里的 TRAIN_FRAMES_PER_EPOCH 改成 500
```

---

## 4. 完整训练命令

```bash
cd /path/to/merged/code

# ── 烟测（500 帧、1 epoch） ─────────────────────────────
python train.py --exp_name smoke

# ── 完整训练（200 epoch，全栈增强） ───────────────────
python train.py --exp_name merged_full

# ── 关闭某项增强 ──────────────────────────────────────
python train.py --exp_name no_rir  --no_rir
python train.py --exp_name no_noise --no_noise
python train.py --exp_name no_swap --no_swap
python train.py --exp_name no_dasheng --no_dasheng

# ── 调程文博的组合损失权重 ─────────────────────────────
python train.py --exp_name loss_ablation \
    --alpha 1.0 --beta 2.0 --gamma 1.0 --delta 0.5
```

---

## 5. 训练完成后怎么推理 / 评估

`code/run_inference.py` 和 `code/evaluate.py` 仍是 baseline 版本（**没动态阈值**）。如果你想要动态阈值，把 `/Users/bob/Desktop/程文博/` 下的对应文件覆盖过来：

```bash
cd /path/to/merged/code
cp /Users/bob/Desktop/程文博/run_inference.py ./run_inference_cwb.py
cp /Users/bob/Desktop/程文博/evaluate.py      ./evaluate_cwb.py

# 推理
python run_inference_cwb.py \
    --exp_dir experiments/merged_full_xxx \
    --gt_root /data/dcase2026_task3/dataset/labels_dev \
    --save_thresholds experiments/merged_full_xxx/thresholds.json

# 评估（带动态阈值）
python evaluate_cwb.py \
    --exp_dir experiments/merged_full_xxx \
    --thresholds_json experiments/merged_full_xxx/thresholds.json
```

如果懒得换，直接用 baseline 版（路径常量要改）：

```bash
# 改 baseline 里的 FRAMES_BASE/LABELS_BASE/MIC_BASE/UPLAM_CHECKPOINT 后：
python run_inference.py --exp_dir experiments/merged_full_xxx
python evaluate.py      --exp_dir experiments/merged_full_xxx
```

---

## 6. 三人贡献溯源

| 文件 | 来源 |
|---|---|
| `code/model.py` | 薛逸龙 (`/Users/bob/Desktop/薛逸龙/code/model.py`) |
| `code/lam_model.py` | baseline (`/Volumes/Capitano/2026DECASEtask3/code/lam_model.py`) |
| `code/acoustic_features.py` | 徐莘宁 (`/Users/bob/Desktop/徐莘宁/acoustic_features.py`) |
| `code/augmentation.py` | 徐莘宁 (`/Users/bob/Desktop/徐莘宁/augmentation.py`) |
| `code/convert_tau_srir.py` | 徐莘宁（RIR 转换工具）|
| `code/UpLAM.pth` | baseline |
| `code/train.py` | **本目录新增**（融合三组优化）|
| `code/run_inference.py` | baseline（可被程文博版替换）|
| `code/evaluate.py` | baseline（可被程文博版替换）|

---

## 7. 调试 / 常见问题

| 问题 | 解决 |
|---|---|
| `FileNotFoundError: rir_dir` | `RIR_DIR` 路径不存在 → 跑 `--no_rir` |
| `ModuleNotFoundError: transformers` | Dasheng 依赖 → 跑 `--no_dasheng` 或 `pip install transformers` |
| OOM | `TRAIN_FRAMES_PER_EPOCH` 调到 8000，或 batch 自动检测后显存不够就改小 `batch_size`（目前是按 VRAM 自动选的）|
| `audio_scale` 异常 | 薛逸龙 model.py 初始化保持 baseline 的 `audio_raw=-0.274`，别动 |
| NMS 报错（PyTorch 2.x） | `train.py` 第 170 行已 monkey-patch 绕过 |

---

## 8. 预期效果

- **baseline**（仅 Mask R-CNN + UpLAM + MSE）：mAP ~ 0.46（来自 `experiments/baseline_2026*` 历史 run）
- **+ 薛逸龙 U-Net + SE**：预期 +0.02-0.04 mAP（更强 decoder + 通道注意力）
- **+ 徐莘宁 RIR/Noise/SpecAugment**：预期 +0.01-0.03 mAP（防过拟合）
- **+ 程文博 BCE+Dice+Focal**：预期 +0.02-0.05 mAP（前景主导）
- **最终预期**：mAP 0.50-0.55 区间（视数据/调参而定）

最终成绩以服务器上跑出来的 `eval_summary.txt` 为准。
