# ============================================================
#  merged/code/train.py  —  融合三组优化后的训练入口
#  ----------------------------------------------------------
#  本文件融合了：
#    · 徐莘宁 (S_A)：数据/特征流
#        - RIR 房间混响 + 通道交换（X/Z） + 标签联动
#        - FSD50K 环境噪声 + 时域增益 + SpecAugment
#        - Dasheng 预训练 Embedding（可选，N_DASHENG_BANDS=0 关闭）
#    · 薛逸龙 (S_B)：模型结构
#        - FPNEnergyDecoder 改造为 U-Net-lite
#        - SE 通道注意力 × 3 层
#        - 通道数 128 → 96（显存优化）
#    · 程文博 (S_C)：损失函数
#        - BCE + Dice + Focal 组合损失（替换 baseline 的纯 MSE）
#        - Fullmap 损失 δ·BCE + (1-δ)·MSE
#        - Distance 损失保持 smooth_l1
#  ----------------------------------------------------------
#  本目录下的依赖：
#    - model.py              ← 薛逸龙改进版（含 U-Net FPN + SE）
#    - acoustic_features.py  ← 徐莘宁改进版（含 RIR/noise/Dasheng）
#    - augmentation.py       ← 徐莘宁改进版（含 通道交换 + 标签联动）
#    - lam_model.py          ← baseline (UpLAM 4ch → 9 bands)
#    - UpLAM.pth             ← baseline 预训练权重
#  ============================================================

import os
import sys
import time
import math
import random
import warnings
import argparse
import shutil
from collections import defaultdict
from contextlib import contextmanager

from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ── 0. MLOps UTILITIES ──────────────────────────────────────────────────────
class Logger(object):
    def __init__(self, filename, stream=sys.stdout):
        self.terminal = stream
        self.log = open(filename, "a", encoding="utf-8")
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()
    def flush(self):
        self.terminal.flush()
        self.log.flush()

def set_seed(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ── 1. AUTO-DETECT HPC RESOURCES ───────────────────────────────────────────
def detect_resources():
    import psutil
    total_ram_gb = psutil.virtual_memory().total / 1e9
    cpu_count    = os.cpu_count() or 1

    gpu_vram_gb = 0.0
    if torch.cuda.is_available():
        props       = torch.cuda.get_device_properties(0)
        gpu_vram_gb = props.total_memory / 1e9

    num_workers  = min(max(cpu_count - 1, 0), 8)
    cache_per_ds = min(500, max(100, int(total_ram_gb * 5)))

    if   gpu_vram_gb >= 40: batch_size = 64
    elif gpu_vram_gb >= 24: batch_size = 32
    elif gpu_vram_gb >= 16: batch_size = 16
    elif gpu_vram_gb >=  8: batch_size = 8
    else:                   batch_size = 4

    pin = torch.cuda.is_available()
    print(f"\n[TUNING] BATCH_SIZE  = {batch_size}")
    print(f"[TUNING] NUM_WORKERS = {num_workers}")
    print(f"[TUNING] CACHE_MAX   = {cache_per_ds} frames per dataset")
    print(f"[TUNING] RAM         = {total_ram_gb:.1f} GB")
    print(f"[TUNING] pin_memory  = {pin}\n")
    return batch_size, num_workers, cache_per_ds, pin


# ════════════════════════════════════════════════════════════════════════════
#  2. CONFIG  —  路径、超参、增强开关、损失权重
# ════════════════════════════════════════════════════════════════════════════
# ── 2.1 数据集路径（按你服务器上实际情况修改） ────────────────────────────
FRAMES_BASE      = ""                # Track A：空字符串 → audio-only
LABELS_BASE      = "/data/dcase2026_task3/dataset/labels_dev"
MIC_BASE         = "/data/dcase2026_task3/dataset/mic_dev"
UPLAM_CHECKPOINT = "/data/dcase2026_task3/code/UpLAM.pth"
# ↑ 上服务器前改成真实路径

# ── 2.2 模型 / 训练超参（与 baseline 一致） ────────────────────────────────
IMG_W, IMG_H     = 360, 180
N_ACOUSTIC       = 9                  # UpLAM 固定输出 9 bands
NUM_CLASSES      = 14                 # 13 类 + 背景
NUM_EPOCHS       = 200                # 完整训练；smoke 测试可降到 1-2

PATIENCE            = 15
SCHEDULER_PATIENCE  = 3
TRAIN_FRAMES_PER_EPOCH = 15000
VAL_FRAMES_PER_EPOCH   = None
LR                  = 1e-4
ENERGY_ANNOT_W      = 5.0
FULLMAP_ANNOT_W     = 10.0
DIST_NORM           = 500.0
UNFREEZE_LAYER4_EPOCH = 3
UNFREEZE_LAYER3_EPOCH = 7
ENERGY_MASK_TRIPWIRE = 0.060
OBJ_GAP_TRIPWIRE     = 0.10

# ── 2.3 徐莘宁的增强开关（可独立关掉） ────────────────────────────────────
ENABLE_RIR        = True
RIR_DIR           = "/data/dcase2026_task3/dataset/rir_dir"     # 改
RIR_PROB          = 0.5

ENABLE_NOISE      = True
NOISE_DIR         = "/data/dcase2026_task3/dataset/fsd50k_noise_24k"  # 改
NOISE_PROB        = 0.5
SNR_DB_RANGE      = (5.0, 20.0)

ENABLE_GAIN       = True
GAIN_PROB         = 0.5
GAIN_DB_RANGE     = (-6.0, 6.0)

ENABLE_SWAP_X     = True
SWAP_X_PROB       = 0.25
ENABLE_SWAP_Z     = True
SWAP_Z_PROB       = 0.25

ENABLE_SPEC_TIME  = True
SPEC_TIME_N_MASKS = 2
SPEC_TIME_MAX_FRAC = 0.1

# ── 2.4 徐莘宁的 Dasheng 开关 ──────────────────────────────────────────────
ENABLE_DASHENG    = False              # True 会下载 ~350MB Dasheng-base
N_DASHENG_BANDS   = 0                 # 0=关闭；1-3 启用
DASHENG_MODEL_ID  = "mispeech/dasheng-base"   # 或本地路径
DASHENG_LOCAL_DIR = None              # 额外 HF cache

# ── 2.5 程文博的组合损失权重 ──────────────────────────────────────────────
LOSS_ALPHA_DICE   = 1.0
LOSS_BETA_FOCAL   = 2.0
LOSS_GAMMA_BCE    = 1.0
LOSS_DELTA_BCE    = 0.5
LOSS_FOCAL_GAMMA  = 2.0
LOSS_DICE_SMOOTH  = 1.0

# ── 2.6 派生 N_CHANNELS ────────────────────────────────────────────────────
N_CHANNELS = 3 + N_ACOUSTIC + N_DASHENG_BANDS     # 3 RGB + 9 UpLAM + N_DASHENG

# ── 2.7 NMS monkey-patch（徐莘宁修复 PyTorch 2.x 兼容性 bug） ───────────
try:
    import torchvision.ops as _tvops
    _orig_nms = _tvops.nms
    def _safe_nms(boxes, scores, iou_threshold):
        # 强制在 float32 / cpu 上算，避开某些 GPU 路径下的 _autocast_nms bug
        return _orig_nms(boxes.float(), scores.float(), float(iou_threshold)).to(scores.dtype)
    _tvops.nms = _safe_nms
    print("[PATCH] torchvision.ops.nms monkey-patched (PyTorch 2.x compat).")
except Exception as _e:
    print(f"[WARN] NMS monkey-patch skipped: {_e}")


# ── DashengWrapper 可选导入 ────────────────────────────────────────────────
try:
    from acoustic_features import DashengWrapper
    _HAS_DASHENG = True
except ImportError:
    DashengWrapper = None
    _HAS_DASHENG = False
    if ENABLE_DASHENG:
        print("[WARN] ENABLE_DASHENG=True 但 `transformers` 未安装 → 已自动禁用。")


# ════════════════════════════════════════════════════════════════════════════
#  3. 程文博：组合损失函数
# ════════════════════════════════════════════════════════════════════════════
def focal_loss_with_logits(logits, target, gamma=2.0, alpha=0.5, reduction="mean"):
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p_t = target * torch.sigmoid(logits) + (1 - target) * (1 - torch.sigmoid(logits))
    focal_factor = (1.0 - p_t).pow(gamma)
    loss = alpha * focal_factor * bce
    if reduction == "mean":  return loss.mean()
    if reduction == "sum":   return loss.sum()
    return loss

def dice_loss_with_logits(logits, target, smooth=1.0, reduction="mean"):
    pred = torch.sigmoid(logits)
    iflat = pred.reshape(pred.size(0), -1)
    tflat = target.reshape(target.size(0), -1)
    inter = (iflat * tflat).sum(dim=1)
    denom = iflat.sum(dim=1) + tflat.sum(dim=1)
    dice  = (2.0 * inter + smooth) / (denom + smooth)
    loss  = 1.0 - dice
    if reduction == "mean":  return loss.mean()
    if reduction == "sum":   return loss.sum()
    return loss

def bce_dice_focal_loss(logits, target, alpha=1.0, beta=2.0, gamma=1.0,
                        focal_gamma=2.0, dice_smooth=1.0):
    l_dice  = dice_loss_with_logits(logits, target, smooth=dice_smooth)
    l_focal = focal_loss_with_logits(logits, target, gamma=focal_gamma, alpha=0.5)
    l_bce   = F.binary_cross_entropy_with_logits(logits, target)
    return alpha * l_dice + beta * l_focal + gamma * l_bce


# ════════════════════════════════════════════════════════════════════════════
#  4. 程文博：monkey-patch 替换 EnergyInstanceModel.forward
#  （不改 model.py；只是把硬编码的 MSE 换成组合损失）
# ════════════════════════════════════════════════════════════════════════════
def install_forward_patch(alpha, beta, gamma, delta, focal_gamma, dice_smooth):
    import model as _model_mod
    EnergyInstanceModel = _model_mod.EnergyInstanceModel

    def _patched_forward(self, images, targets=None):
        is_train   = self.training
        orig_sizes = [img.shape[-2:] for img in images]

        images_t, targets_t = self.det.transform(images, targets)
        img_sizes   = images_t.image_sizes

        x = images_t.tensors
        rgb_feats       = x[:, :3, :, :]
        acoustic_feats  = x[:, 3:, :, :]
        acoustic_normed = self.acoustic_norm(acoustic_feats)
        x_normed        = torch.cat([rgb_feats, acoustic_normed], dim=1)

        features    = self.det.backbone(x_normed)
        fpn4        = self._fpn4(features)
        full_energy = self.energy_decoder(fpn4)

        if is_train:
            device = images_t.tensors.device

            proposals, rpn_losses = self.det.rpn(images_t, features, targets_t)
            _, roi_losses         = self.det.roi_heads(features, proposals, img_sizes, targets_t)

            gt_boxes_t = [
                self._jitter_boxes(tgt["boxes"].to(device), h, w)
                for tgt, (h, w) in zip(targets_t, img_sizes)
            ]
            energy_flat, dist_flat = self._roi_energy(fpn4, gt_boxes_t, img_sizes)
            gt_e, gt_m = self._gt_roi_energy_targets(
                targets, gt_boxes_t, img_sizes, orig_sizes, device
            )
            M = energy_flat.shape[0]

            # ── 组合损失替换原 MSE ────────────────────────────────────────
            if M > 0:
                pred_01 = energy_flat.unsqueeze(1).clamp(1e-6, 1.0 - 1e-6)
                pred_lg = torch.log(pred_01 / (1.0 - pred_01))  # 还原 logits
                energy_loss = bce_dice_focal_loss(
                    pred_lg, gt_m,
                    alpha=alpha, beta=beta, gamma=gamma,
                    focal_gamma=focal_gamma, dice_smooth=dice_smooth,
                )
            else:
                energy_loss = images_t.tensors.new_zeros(1).squeeze()

            # ── distance 保持 smooth_l1 ───────────────────────────────────
            gt_dists = torch.cat([tgt["distances"].to(device) for tgt in targets])
            if len(gt_dists) > 0 and len(dist_flat) == len(gt_dists):
                dist_loss = F.smooth_l1_loss(dist_flat, gt_dists)
            else:
                dist_loss = images_t.tensors.new_zeros(1).squeeze()

            # ── fullmap = δ·BCE + (1-δ)·MSE ───────────────────────────────
            vmap_loss = images_t.tensors.new_zeros(1).squeeze()
            for i, tgt in enumerate(targets):
                pred_i = full_energy[i, 0]
                gt_v   = tgt["vmap"].to(device)
                vm     = tgt["vmask"].to(device)
                vmap_loss = vmap_loss + (vm.float() * (pred_i - gt_v).pow(2)).mean()
                vmap_loss = vmap_loss + delta * F.binary_cross_entropy(
                    pred_i.clamp(1e-6, 1-1e-6), vm.float()
                )
            vmap_loss = vmap_loss / max(len(targets), 1)

            return {
                **rpn_losses,
                **roi_losses,
                "loss_energy_mask": energy_loss,
                "loss_fullmap":     vmap_loss,
                "loss_distance":    dist_loss,
            }
        else:
            # 推理路径：完全透传 baseline
            proposals, _ = self.det.rpn(images_t, features, None)
            detections_raw, _ = self.det.roi_heads(features, proposals, img_sizes, None)
            all_boxes = [raw["boxes"] for raw in detections_raw]
            counts    = [len(b) for b in all_boxes]
            if sum(counts) > 0:
                e_flat, d_flat = self._roi_energy(fpn4, all_boxes, img_sizes)
                e_per_img      = list(e_flat.split(counts))
                d_per_img      = list(d_flat.split(counts))
            else:
                e_per_img = [torch.zeros(0, 28, 28) for _ in detections_raw]
                d_per_img = [torch.zeros(0)         for _ in detections_raw]
            detections = self.det.transform.postprocess(detections_raw, img_sizes, orig_sizes)
            for i, det in enumerate(detections):
                det["energy_maps"] = e_per_img[i].detach().cpu()
                det["dist_pred"]   = d_per_img[i].detach().cpu()
                det["full_energy"] = full_energy[i, 0].detach().cpu()
            return detections

    EnergyInstanceModel.forward = _patched_forward
    print(f"[PATCH] EnergyInstanceModel.forward replaced: "
          f"α={alpha} β={beta} γ={gamma} δ={delta} focal_γ={focal_gamma}")


# ── 5. EVAL BEHAVIOR CONTEXT MANAGER ────────────────────────────────────────
@contextmanager
def eval_behavior_for_loss(model):
    target_types = (
        nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
        nn.Dropout, nn.Dropout2d, nn.Dropout3d,
    )
    modules     = [m for m in model.modules() if isinstance(m, target_types)]
    orig_states = {m: m.training for m in modules}
    for m in modules:
        m.eval()
    try:
        yield
    finally:
        for m, state in orig_states.items():
            m.train(mode=state)


# ── 6. BACKBONE PROGRESSIVE UNFREEZING ─────────────────────────────────────
def apply_backbone_freeze(model: nn.Module, epoch: int):
    body = model.det.backbone.body
    always_trainable = [
        body.conv1.conv1_rgb, body.conv1.conv1_audio, body.bn1, model.acoustic_norm
    ]
    for module in always_trainable:
        for p in module.parameters():
            p.requires_grad = True
    body.conv1.rgb_scale.requires_grad = True
    body.conv1.audio_raw.requires_grad = True
    for p in body.layer1.parameters():
        p.requires_grad = True
    for p in body.layer2.parameters():
        p.requires_grad = False
    layer4_active = epoch >= UNFREEZE_LAYER4_EPOCH
    for p in body.layer4.parameters():
        p.requires_grad = layer4_active
    layer3_active = epoch >= UNFREEZE_LAYER3_EPOCH
    for p in body.layer3.parameters():
        p.requires_grad = layer3_active
    for p in model.det.backbone.fpn.parameters():
        p.requires_grad = True
    active_layers = ["1"]
    if layer3_active: active_layers.append("3")
    if layer4_active: active_layers.append("4")
    phase = f"layer{'+'.join(sorted(active_layers, key=int))} + heads+FPN"
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total     = sum(p.numel() for p in model.parameters())
    return phase, n_trainable, n_total


def _get_pg(optimizer, name):
    return next(g for g in optimizer.param_groups if g.get("name") == name)


def freeze_backbone_bn(model: nn.Module):
    body = model.det.backbone.body
    for layer in [body.layer1, body.layer2, body.layer3, body.layer4]:
        if not any(p.requires_grad for p in layer.parameters()):
            for m in layer.modules():
                if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                    m.eval()


# ── 7. PLOTTING ────────────────────────────────────────────────────────────
def plot_losses(history: dict, save_path: str = "training_loss.png"):
    base_keys = [k for k in history.keys() if not k.startswith("val_") and k != "total"]
    all_keys  = ["total"] + sorted(base_keys)
    epochs    = range(1, len(history.get("total", [])) + 1)
    n_plots   = len(all_keys)
    cols, rows = 4, math.ceil(n_plots / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4 * rows))
    axes      = np.array(axes).flatten()
    fig.suptitle("Training & Validation Loss Curves (Merged S_A + S_B + S_C)",
                 fontsize=15, y=1.02)

    def smooth(v, k=7):
        if len(v) < k:
            return v, 0
        k = max(3, min(k, (len(v) // 3) * 2 + 1) | 1)
        return np.convolve(v, np.ones(k) / k, mode="valid"), k // 2

    for i, key in enumerate(all_keys):
        ax    = axes[i]
        vals  = history.get(key, [])
        title = "Total Loss" if key == "total" else key.replace("loss_", "").replace("_", " ").capitalize()
        ax.plot(list(epochs), vals, lw=1, color="steelblue", alpha=0.4, label="train (raw)")
        if len(vals) >= 5:
            s, pad = smooth(vals)
            ax.plot(list(range(pad + 1, len(vals) - pad + 1)), s, lw=2, color="orangered", label="train (smoothed)")
        val_key = "val_total" if key == "total" else f"val_{key}"
        if val_key in history and len(history[val_key]) == len(epochs):
            ax.plot(list(epochs), history[val_key], lw=2, color="green", label="validation")
        ax.legend(fontsize=7)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.grid(alpha=0.3)
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Loss curves → {save_path}")


# ── 8. TRAINING LOOP ───────────────────────────────────────────────────────
def train(train_infos, val_infos, exp_dir,
          alpha, beta, gamma, delta, focal_gamma, dice_smooth):

    best_model_path = os.path.join(exp_dir, "energy_seg_best.pth")

    batch_size, num_workers, cache_max, pin_memory = detect_resources()
    print(f"[TRAIN] NUM_CLASSES = {NUM_CLASSES}")
    print(f"[TRAIN] Loss config : α={alpha} β={beta} γ={gamma} δ={delta} focal_γ={focal_gamma}")

    use_amp = torch.cuda.is_available()
    scaler  = torch.amp.GradScaler("cuda", enabled=use_amp)
    if use_amp:
        print("[TRAIN] Mixed precision (AMP) ENABLED")

    # ── 先把 forward patch 注入，再 import model ─────────────────────────────
    install_forward_patch(alpha, beta, gamma, delta, focal_gamma, dice_smooth)

    from acoustic_features import AcousticFeatureExtractor
    from augmentation       import SeldAugmentor
    from model              import (get_sequence_infos, EnergySegDataset, collate_fn,
                                    worker_init_fn, EnergyInstanceModel)

    # ── Dasheng wrapper（可选） ──────────────────────────────────────────────
    dasheng_wrapper = None
    if ENABLE_DASHENG and N_DASHENG_BANDS > 0:
        if not _HAS_DASHENG:
            print("[TRAIN] ENABLE_DASHENG=True 但 DashengWrapper 不可用 → 已禁用。")
        else:
            try:
                dasheng_wrapper = DashengWrapper(
                    model_id        = DASHENG_MODEL_ID,
                    cache_dir       = DASHENG_LOCAL_DIR,
                    device          = "auto",
                    context_seconds = 1.0,
                )
                print(f"[TRAIN] Dasheng wrapper ready: model={DASHENG_MODEL_ID}, "
                      f"n_bands={N_DASHENG_BANDS}, context=1.0s")
            except Exception as e:
                print(f"[WARN] Dasheng init failed ({e}) → 已禁用。")
                dasheng_wrapper = None

    # ── Acoustic extractor（接受 dasheng / rir / noise / gain） ─────────────
    acoustic_extractor = AcousticFeatureExtractor(
        uplam_checkpoint = UPLAM_CHECKPOINT,
        device           = torch.device("cpu"),
        num_bands        = N_ACOUSTIC,
        dasheng_wrapper  = dasheng_wrapper,
        n_dasheng_bands  = N_DASHENG_BANDS if ENABLE_DASHENG else 0,
    )
    acoustic_extractor.clear_cache()

    # ── Augmentor ────────────────────────────────────────────────────────────
    train_augmentor = SeldAugmentor(
        img_w                 = IMG_W,
        img_h                 = IMG_H,
        n_acoustic            = N_ACOUSTIC,    # 仅 UpLAM 通道数
        azimuth_rotate        = True,
        hflip_prob            = 0.5,
        max_bands_masked      = 4,
        intensity_scale_range = (0.6, 1.4),
        acoustic_noise_std    = 0.03,
        rgb_jitter_prob       = 0.8,
        # ── 徐莘宁的增强开关 ────────────────────────────────────────────────
        rir_dir     = RIR_DIR      if ENABLE_RIR   else None,
        rir_prob    = RIR_PROB     if ENABLE_RIR   else 0.0,
        swap_x_prob = SWAP_X_PROB  if ENABLE_SWAP_X else 0.0,
        swap_z_prob = SWAP_Z_PROB  if ENABLE_SWAP_Z else 0.0,
        noise_dir     = NOISE_DIR     if ENABLE_NOISE else None,
        noise_prob    = NOISE_PROB    if ENABLE_NOISE else 0.0,
        snr_db_range  = SNR_DB_RANGE,
        gain_prob     = GAIN_PROB     if ENABLE_GAIN  else 0.0,
        gain_db_range = GAIN_DB_RANGE,
        spec_time_n_masks  = SPEC_TIME_N_MASKS  if ENABLE_SPEC_TIME else 0,
        spec_time_max_frac = SPEC_TIME_MAX_FRAC if ENABLE_SPEC_TIME else 0.0,
    )

    # ── 把 augmentor 里的 audio-level 模块挂到 extractor（per-wav / per-epoch）
    if hasattr(train_augmentor, "rir_convolver") and train_augmentor.rir_convolver.enabled:
        acoustic_extractor.rir_convolver = train_augmentor.rir_convolver
        print(f"[TRAIN] RIR ON  : dir={train_augmentor.rir_convolver.rir_dir}, "
              f"prob={train_augmentor.rir_convolver.prob}, "
              f"#rirs={len(train_augmentor.rir_convolver.rirs)}")
    if hasattr(train_augmentor, "noise_mixer") and train_augmentor.noise_mixer.enabled:
        acoustic_extractor.noise_mixer = train_augmentor.noise_mixer
        print(f"[TRAIN] Noise ON: dir={train_augmentor.noise_mixer.noise_dir}, "
              f"prob={train_augmentor.noise_mixer.prob}, "
              f"snr={train_augmentor.noise_mixer.snr_db_range}, "
              f"#clips={len(train_augmentor.noise_mixer.noise_files)}")
    if hasattr(train_augmentor, "gain_randomizer") and train_augmentor.gain_randomizer.enabled:
        acoustic_extractor.gain_randomizer = train_augmentor.gain_randomizer
        print(f"[TRAIN] Gain ON : prob={train_augmentor.gain_randomizer.prob}, "
              f"db_range={train_augmentor.gain_randomizer.gain_db_range}")
    if hasattr(acoustic_extractor, "spec_time_n_masks"):
        acoustic_extractor.spec_time_n_masks  = train_augmentor.spec_time_n_masks
        acoustic_extractor.spec_time_max_frac = train_augmentor.spec_time_max_frac
        if train_augmentor.spec_time_n_masks > 0:
            print(f"[TRAIN] SpecTime ON: n_masks={train_augmentor.spec_time_n_masks}, "
                  f"max_frac={train_augmentor.spec_time_max_frac}")

    print(f"[TRAIN] SwapX prob={train_augmentor.swap_x_prob} | "
          f"SwapZ prob={train_augmentor.swap_z_prob} | "
          f"hflip={train_augmentor.hflip_prob} | "
          f"rgb_jitter={train_augmentor.rgb_jitter_prob} | "
          f"azimuth_rotate={train_augmentor.azimuth_rotate}")

    # ── Datasets ─────────────────────────────────────────────────────────────
    train_dataset = EnergySegDataset(
        sequence_infos     = train_infos,
        frames_base        = FRAMES_BASE,
        mic_base           = MIC_BASE,
        acoustic_extractor = acoustic_extractor,
        frames_per_epoch   = TRAIN_FRAMES_PER_EPOCH,
        img_w=IMG_W, img_h=IMG_H,
        dist_norm          = DIST_NORM,
        cache_max_size     = cache_max,
        augmentor          = train_augmentor,
    )

    print("[TRAIN] Calculating ROI-level class weights...")
    ann_counts = {cat: len(samples) for cat, samples in train_dataset.class_to_sample_indices.items()}
    total_anns = sum(ann_counts.values())
    num_fg_classes = NUM_CLASSES - 1
    class_weights = torch.ones(NUM_CLASSES, dtype=torch.float32, device=DEVICE)
    for cat, count in ann_counts.items():
        model_cat = cat + 1
        if count > 0:
            raw = total_anns / (num_fg_classes * count)
            class_weights[model_cat] = torch.clamp(torch.tensor(math.sqrt(raw)), max=10.0)
    class_weights[0] = 1.0
    print(f"[TRAIN] Smoothed Class Weights: {class_weights.cpu().numpy().round(3)}")

    val_dataset = EnergySegDataset(
        sequence_infos     = val_infos,
        frames_base        = FRAMES_BASE, mic_base = MIC_BASE,
        acoustic_extractor = acoustic_extractor,
        frames_per_epoch   = VAL_FRAMES_PER_EPOCH,
        img_w=IMG_W, img_h=IMG_H, dist_norm=DIST_NORM,
        cache_max_size     = max(1, cache_max // 2),
        augmentor          = None,
    )
    val_dataset.current_indices = np.arange(len(val_dataset.all_samples))
    if VAL_FRAMES_PER_EPOCH is not None:
        val_dataset.current_indices = val_dataset.current_indices[:VAL_FRAMES_PER_EPOCH]

    loader_kwargs = dict(
        collate_fn=collate_fn, num_workers=num_workers, pin_memory=pin_memory,
        prefetch_factor=3 if num_workers > 0 else None,
        worker_init_fn=worker_init_fn if num_workers > 0 else None,
        persistent_workers=False,
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, **loader_kwargs)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=True, **loader_kwargs)

    # ── Model（薛逸龙 U-Net FPN + SE） ──────────────────────────────────────
    model = EnergyInstanceModel(
        num_classes     = NUM_CLASSES,
        n_channels      = N_CHANNELS,
        img_w=IMG_W, img_h=IMG_H,
        energy_annot_w  = ENERGY_ANNOT_W,
        fullmap_annot_w = FULLMAP_ANNOT_W,
        class_weights   = class_weights,
    ).to(DEVICE)

    # ── Optimizer ────────────────────────────────────────────────────────────
    body = model.det.backbone.body
    stem_rgb_params   = list(body.conv1.conv1_rgb.parameters()) + [body.conv1.rgb_scale]
    stem_audio_params = list(body.conv1.conv1_audio.parameters()) + [body.conv1.audio_raw]
    norm_params       = list(body.bn1.parameters()) + list(model.acoustic_norm.parameters())
    layer1_params     = list(body.layer1.parameters())
    backbone_l2_params = list(body.layer2.parameters())
    backbone_l3_params = list(body.layer3.parameters())
    backbone_l4_params = list(body.layer4.parameters())
    fpn_params         = list(model.det.backbone.fpn.parameters())
    rpn_params        = list(model.det.rpn.parameters())
    box_head_params   = list(model.det.roi_heads.box_head.parameters())
    box_pred_params   = list(model.det.roi_heads.box_predictor.parameters())
    custom_params     = (list(model.energy_head.parameters())
                         + list(model.energy_decoder.parameters())
                         + list(model.distance_head.parameters()))
    optimizer = optim.AdamW([
        {"params": stem_rgb_params,    "lr": LR*0.2,  "weight_decay": 1e-4, "name": "stem_rgb"},
        {"params": stem_audio_params,  "lr": LR*2.0,  "weight_decay": 0.0,  "name": "stem_audio"},
        {"params": norm_params,        "lr": LR*1.0,  "weight_decay": 1e-4, "name": "norms"},
        {"params": layer1_params,      "lr": LR*0.1,  "weight_decay": 1e-4, "name": "bb_l1"},
        {"params": backbone_l2_params, "lr": LR*0.05, "weight_decay": 1e-4, "name": "bb_l2"},
        {"params": backbone_l3_params, "lr": LR*0.05, "weight_decay": 1e-4, "name": "bb_l3"},
        {"params": backbone_l4_params, "lr": LR*0.1,  "weight_decay": 1e-4, "name": "bb_l4"},
        {"params": fpn_params,         "lr": LR*0.2,  "weight_decay": 1e-4, "name": "fpn"},
        {"params": rpn_params,         "lr": LR*0.1,  "weight_decay": 5e-3, "name": "rpn"},
        {"params": box_head_params,    "lr": LR*0.02, "weight_decay": 5e-2, "name": "box_head"},
        {"params": box_pred_params,    "lr": LR*0.02, "weight_decay": 5e-2, "name": "box_pred"},
        {"params": custom_params,      "lr": LR*0.5,  "weight_decay": 1e-2, "name": "custom"},
    ])
    initial_lrs = {pg["name"]: pg["lr"] for pg in optimizer.param_groups}
    print("\n[TRAIN] Optimizer Parameter Groups:")
    for pg in optimizer.param_groups:
        print(f"  - {pg['name']:<12}: lr={pg['lr']:.1e} | wd={pg['weight_decay']:.1e} | "
              f"params={sum(p.numel() for p in pg['params'])}")

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5,
        patience=SCHEDULER_PATIENCE, min_lr=1e-8, verbose=True,
    )

    history           = defaultdict(list)
    t0                = time.time()
    best_loss         = float("inf")
    phase_best_loss   = float("inf")
    epochs_no_improve = 0
    prev_phase, _, _  = apply_backbone_freeze(model, 1)

    imagenet_mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE, dtype=torch.float32).view(3, 1, 1)

    def to_float(v):
        return v.item() if isinstance(v, torch.Tensor) else float(v or 0)

    def abbreviate_loss_name(name):
        return (name.replace("loss_", "")
                    .replace("classifier", "cls")
                    .replace("objectness", "obj")
                    .replace("rpn_box_reg", "rpn_box")
                    .replace("box_reg", "box")
                    .replace("distance", "dist")
                    .replace("energy_mask", "mask")
                    .replace("fullmap", "fmap")[:7])

    print(f"\n[TRAIN] Max {NUM_EPOCHS} epochs × {len(train_dataset)} frames | "
          f"batch={batch_size} | workers={num_workers} | device={DEVICE}")

    tripwire_consecutive  = 0
    obj_divergence_epochs = 0

    for epoch in range(1, NUM_EPOCHS + 1):
        train_dataset.reset_epoch(balanced=True)
        if epoch % 10 == 1:
            acoustic_extractor.clear_cache()
        if hasattr(acoustic_extractor, "set_epoch"):
            acoustic_extractor.set_epoch(epoch)

        phase, n_trainable, n_total = apply_backbone_freeze(model, epoch)

        if phase != prev_phase:
            print(f"\n[FREEZE] Phase Transition: '{prev_phase}' → '{phase}'")
            print(f"         ({n_trainable/1e6:.1f}M / {n_total/1e6:.1f}M params active)")
            phase_ckpt_path = os.path.join(exp_dir, f"phase_boundary_ep{epoch-1}.pth")
            if os.path.exists(best_model_path):
                shutil.copy2(best_model_path, phase_ckpt_path)
                print(f"[FREEZE] Boundary checkpoint → {phase_ckpt_path}")
            else:
                torch.save(model.state_dict(), phase_ckpt_path)
                print(f"[FREEZE] Boundary checkpoint (current state) → {phase_ckpt_path}")
            epochs_no_improve = 0
            scheduler.num_bad_epochs = 0
            scheduler.best = float("inf")
            phase_best_loss = float("inf")
            tripwire_consecutive = 0
            obj_divergence_epochs = 0
            for pg in optimizer.param_groups:
                pg["lr"] = initial_lrs[pg["name"]]
            print(f"[FREEZE] Hard reset: counters + LRs restored.")
            prev_phase = phase

        # ── TRAIN ───────────────────────────────────────────────────────────
        model.train()
        freeze_backbone_bn(model)
        ep_losses = defaultdict(float)
        n = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:3d}/{NUM_EPOCHS} [Train]",
                    leave=False, file=sys.__stdout__, dynamic_ncols=True)
        for images, targets in pbar:
            images  = [img.to(DEVICE, non_blocking=pin_memory) for img in images]
            targets = [{k: v.to(DEVICE, non_blocking=pin_memory) if isinstance(v, torch.Tensor) else v
                        for k, v in t.items()} for t in targets]
            for i in range(len(images)):
                if random.random() < 0.15:
                    images[i][:3, :, :] = imagenet_mean
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss_dict = model(images, targets)
                total     = sum(loss_dict.values())
            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()

            ep_losses["total"] += total.item()
            for k, v in loss_dict.items():
                ep_losses[k] += to_float(v)
            n += 1
            postfix = {"Tot": f"{ep_losses['total']/n:.3f}"}
            for k in loss_dict.keys():
                postfix[abbreviate_loss_name(k)] = f"{ep_losses[k]/n:.3f}"
            pbar.set_postfix(postfix)

        for k, v in ep_losses.items():
            history[k].append(v / max(n, 1))

        # ── VALIDATION ──────────────────────────────────────────────────────
        val_ep_losses = defaultdict(float)
        val_n         = 0
        if len(val_loader) > 0:
            pbar_val = tqdm(val_loader, desc=f"Epoch {epoch:3d}/{NUM_EPOCHS} [Val]",
                            leave=False, file=sys.__stdout__, dynamic_ncols=True)
            with torch.no_grad(), eval_behavior_for_loss(model):
                for images, targets in pbar_val:
                    images  = [img.to(DEVICE, non_blocking=pin_memory) for img in images]
                    targets = [{k: v.to(DEVICE, non_blocking=pin_memory) if isinstance(v, torch.Tensor) else v
                                for k, v in t.items()} for t in targets]
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        loss_dict = model(images, targets)
                        val_total = sum(loss_dict.values())
                    val_ep_losses["total"] += val_total.item()
                    for k, v in loss_dict.items():
                        val_ep_losses[k] += to_float(v)
                    val_n += 1
                    postfix_val = {"Tot": f"{val_ep_losses['total']/val_n:.3f}"}
                    for k in loss_dict.keys():
                        postfix_val[abbreviate_loss_name(k)] = f"{val_ep_losses[k]/val_n:.3f}"
                    pbar_val.set_postfix(postfix_val)

            for k, v in val_ep_losses.items():
                history[f"val_{k}"].append(v / max(val_n, 1))

            if epoch >= UNFREEZE_LAYER3_EPOCH:
                train_obj = history.get("loss_objectness", [0.0])[-1]
                val_obj   = history.get("val_loss_objectness", [0.0])[-1]
                obj_gap   = val_obj - train_obj
                if obj_gap > OBJ_GAP_TRIPWIRE:
                    obj_divergence_epochs += 1
                else:
                    obj_divergence_epochs = 0
                print(f"  [OBJ Gap] val-train={obj_gap:.4f} | divergence_epochs={obj_divergence_epochs}/3")
                if obj_divergence_epochs >= 3:
                    print(f"\n[!] FATAL: RPN Objectness Divergence! Terminating.")
                    break
            if epoch >= UNFREEZE_LAYER3_EPOCH + 2:
                em_val = history.get("val_loss_energy_mask", [0.0])
                if em_val and em_val[-1] > ENERGY_MASK_TRIPWIRE:
                    tripwire_consecutive += 1
                else:
                    tripwire_consecutive = 0
                if tripwire_consecutive >= 2:
                    print(f"\n[!] FATAL: val_loss_energy_mask exceeded {ENERGY_MASK_TRIPWIRE}.")
                    break

        # ── EPOCH SUMMARY ───────────────────────────────────────────────────
        print(f"\n[{time.strftime('%H:%M:%S')}] Epoch {epoch}/{NUM_EPOCHS} Completed "
              f"({time.time()-t0:.1f}s) | phase={phase}")
        train_tot = history["total"][-1]
        train_sum = sum(history[k][-1] for k in ep_losses if k != "total")
        print(f"  [Train] Verification: Sum({train_sum:.4f}) == Total({train_tot:.4f})")
        for k in sorted(ep_losses):
            if k != "total":
                print(f"          - {k:<28}: {history[k][-1]:.4f}")
        val_avg_total = float("inf")
        if val_n > 0:
            val_avg_total = history["val_total"][-1]
            val_sum       = sum(history[f'val_{k}'][-1] for k in val_ep_losses if k != "total")
            print(f"  [Val]   Verification: Sum({val_sum:.4f}) == Total({val_avg_total:.4f})")
            for k in sorted(val_ep_losses):
                if k != "total":
                    print(f"          - {k:<28}: {history[f'val_{k}'][-1]:.4f}")

        head_lr = _get_pg(optimizer, "custom")["lr"]
        fpn_lr  = _get_pg(optimizer, "fpn")["lr"]
        print(f"  [LR] heads={head_lr:.2e} | FPN={fpn_lr:.2e} | "
              f"scheduler_bad_epochs={scheduler.num_bad_epochs}")
        rgb_s = model.det.backbone.body.conv1.rgb_scale.item()
        audio_raw = model.det.backbone.body.conv1.audio_raw
        effective_audio = (F.softplus(audio_raw) + 0.10).item()
        print(f"  [Stem Scalars] rgb_scale={rgb_s:.4f} | audio_scale={effective_audio:.4f}")

        track_raw = val_avg_total if val_n > 0 else train_tot
        scheduler.step(track_raw)
        if track_raw < best_loss:
            best_loss = track_raw
            torch.save(model.state_dict(), best_model_path)
            print(f"  [*] New global best: {best_loss:.4f}. Model saved → {best_model_path}")
        if track_raw < phase_best_loss:
            phase_best_loss = track_raw
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            print(f"  [!] No phase improvement for {epochs_no_improve}/{PATIENCE} epochs. "
                  f"(Phase Best: {phase_best_loss:.4f}, Curr: {track_raw:.4f})")
            if epochs_no_improve >= PATIENCE:
                print(f"\n[!] Early stopping triggered after {epoch} epochs.")
                break

    print(f"\n[TRAIN] Finished in {time.time()-t0:.1f}s")
    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path, map_location=DEVICE, weights_only=True))
    return model, dict(history)


# ── MAIN ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    warnings.filterwarnings("ignore")

    parser = argparse.ArgumentParser(
        description="DCASE 2026 Task 3 — 融合 S_A/S_B/S_C 三组优化的训练入口")
    parser.add_argument("--exp_name",    type=str, default="merged_full")
    parser.add_argument("--seed",        type=int, default=42)
    parser.add_argument("--alpha",       type=float, default=LOSS_ALPHA_DICE)
    parser.add_argument("--beta",        type=float, default=LOSS_BETA_FOCAL)
    parser.add_argument("--gamma",       type=float, default=LOSS_GAMMA_BCE)
    parser.add_argument("--delta",       type=float, default=LOSS_DELTA_BCE)
    parser.add_argument("--focal_gamma", type=float, default=LOSS_FOCAL_GAMMA)
    parser.add_argument("--dice_smooth", type=float, default=LOSS_DICE_SMOOTH)
    parser.add_argument("--no_rir",   action="store_true", help="禁用 RIR 增强")
    parser.add_argument("--no_noise", action="store_true", help="禁用环境噪声")
    parser.add_argument("--no_swap",  action="store_true", help="禁用 X/Z 通道交换")
    parser.add_argument("--no_dasheng", action="store_true", help="禁用 Dasheng")
    parser.add_argument("--num_epochs", type=int, default=NUM_EPOCHS)
    args = parser.parse_args()

    if args.no_rir:    ENABLE_RIR = False
    if args.no_noise:  ENABLE_NOISE = False
    if args.no_swap:   ENABLE_SWAP_X = ENABLE_SWAP_Z = False
    if args.no_dasheng: ENABLE_DASHENG = False
    NUM_EPOCHS = args.num_epochs

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    exp_dir   = os.path.join(os.getcwd(), "experiments", f"{args.exp_name}_{timestamp}")
    os.makedirs(exp_dir, exist_ok=True)

    sys.stdout = Logger(os.path.join(exp_dir, "train.log"), sys.stdout)
    sys.stderr = Logger(os.path.join(exp_dir, "error.log"), sys.stderr)
    print(f"[MAIN] merged/train.py — 融合 S_A (徐莘宁) + S_B (薛逸龙) + S_C (程文博)")
    print(f"[MAIN] Starting experiment: {args.exp_name}")
    print(f"[MAIN] Output directory:    {exp_dir}")
    print(f"[MAIN] Track : {'A (audio-only)' if not FRAMES_BASE else 'B (audiovisual)'}")
    print(f"[MAIN] N_CHANNELS = {N_CHANNELS} (3 RGB + 9 UpLAM + {N_DASHENG_BANDS} Dasheng)")
    print(f"[MAIN] Augmentations : RIR={ENABLE_RIR}, Noise={ENABLE_NOISE}, "
          f"Gain={ENABLE_GAIN}, SwapX={ENABLE_SWAP_X}, SwapZ={ENABLE_SWAP_Z}, "
          f"SpecTime={ENABLE_SPEC_TIME}, Dasheng={ENABLE_DASHENG}")

    if torch.cuda.is_available():
        DEVICE    = torch.device("cuda")
        _gpu_note = f"  [{torch.cuda.get_device_name(0)}]"
        torch.backends.cudnn.benchmark = True
    else:
        DEVICE    = torch.device("cpu")
        _gpu_note = "  [CPU only]"
    print(f"[INFO] Device: {DEVICE}{_gpu_note}")

    set_seed(args.seed)
    train_infos = get_sequence_infos("train", LABELS_BASE, FRAMES_BASE)
    test_infos  = get_sequence_infos("test",  LABELS_BASE, FRAMES_BASE)
    if not train_infos:
        raise FileNotFoundError(f"No train directories found in {LABELS_BASE}")
    print(f"\n[MAIN] {len(train_infos)} training sequences | {len(test_infos)} val sequences")

    model, history = train(
        train_infos, test_infos, exp_dir,
        alpha=args.alpha, beta=args.beta, gamma=args.gamma, delta=args.delta,
        focal_gamma=args.focal_gamma, dice_smooth=args.dice_smooth,
    )
    plot_losses(history, os.path.join(exp_dir, "training_loss.png"))
    print("\n[DONE]")
    print(f"  All artifacts saved to: {exp_dir}")
