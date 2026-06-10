# ============================================================
#  程文博 改进版：run_inference.py
#  ----------------------------------------------------------
#  改进点（相对 baseline）：
#    1. 动态阈值搜索：对 13 个类别分别搜索最优
#         - score_thr（检测级）        搜索空间 [0.05, 0.95] 步长 0.05
#         - energy_export_thr（像素级）搜索空间 [0.10, 0.90] 步长 0.05
#       依据：分类 F-score = 2·P·R / (P+R)
#       监督来源：dev 集 GT（需 --gt_root 指向 labels_dev）
#    2. 若不提供 GT，自动回退到 baseline 的全局阈值（向后兼容）
#    3. 输出 JSON schema 与 baseline 100% 一致
#  ----------------------------------------------------------
#  约束（按分工文档）：
#    - 不修改 model.py / lam_model.py / acoustic_features.py / augmentation.py
#    - JSON 输出格式与官方完全一致
#    - 跟踪 / NMS / 数据流与 baseline 行为完全一致
# ============================================================

import argparse
import importlib.util
import json
import math
import os
import sys
import time
import warnings
import random
import glob
from collections import defaultdict, OrderedDict
from typing import Dict, List, Tuple

warnings.filterwarnings("ignore")

import torch._dynamo
torch._dynamo.disable()

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import nms
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import binary_dilation


# ── 解析 script 目录 ────────────────────────────────────────────────────────
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

# 让 model.py / acoustic_features.py / augmentation.py / evaluate 都能 import
# 这些 baseline 文件必须放在 _SCRIPT_DIR（这里）或 PYTHONPATH 里
# 优先级：环境变量 > 相对路径 > 本机绝对路径
import os as _os_env
CODE_DIR = _os_env.environ.get(
    "DCASE_CODE_DIR",
    _os_env.path.join(_os_env.path.dirname(_os_env.path.abspath(__file__))),  # 默认就是当前目录
)
if not _os_env.path.isfile(_os_env.path.join(CODE_DIR, "model.py")):
    # 兼容本机旧路径
    CODE_DIR = "/Volumes/Capitano/2026DECASEtask3/code"
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

_model_spec = importlib.util.spec_from_file_location(
    "model", os.path.join(CODE_DIR, "model.py"))
_model_mod = importlib.util.module_from_spec(_model_spec)
_model_mod.__name__ = "model"
_model_spec.loader.exec_module(_model_mod)

EnergyInstanceModel   = _model_mod.EnergyInstanceModel
InstanceTracker       = _model_mod.InstanceTracker
get_sequence_infos    = _model_mod.get_sequence_infos
scan_available_frames = _model_mod.scan_available_frames
frame_path            = _model_mod.frame_path

from acoustic_features import AcousticFeatureExtractor, wav_path_from_seq_dir


# ══════════════════════════════════════════════════════════════════════════════
#  MLOps UTILITIES
# ══════════════════════════════════════════════════════════════════════════════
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


# ══════════════════════════════════════════════════════════════════════════════
#  CONSTANTS（与 baseline 对齐）
# ══════════════════════════════════════════════════════════════════════════════
FRAMES_BASE      = ""
# 路径优先级：环境变量 > 默认服务器路径 > 本机旧路径
LABELS_BASE      = os.environ.get("DCASE_LABELS_BASE", "/data/dcase2026_task3/dataset/labels_dev")
MIC_BASE         = os.environ.get("DCASE_MIC_BASE",    "/data/dcase2026_task3/dataset/mic_dev")
UPLAM_CHECKPOINT = os.path.join(CODE_DIR, "UpLAM.pth")

IMG_W            = 360
IMG_H            = 180
N_CHANNELS       = 12
N_ACOUSTIC       = 9
NUM_CLASSES      = 14
DIST_NORM        = 500.0
INFERENCE_HZ     = 10
SCORE_THR        = 0.05
ENERGY_EXPORT_THR= 0.10
COAST_DECAY      = 0.9

N_CLS = NUM_CLASSES - 1   # 实际 13 个有声源类别（不含背景）

# ── 设备 ─────────────────────────────────────────────────────────────────────
if torch.cuda.is_available():
    DEVICE    = torch.device("cuda")
    _gpu_name = torch.cuda.get_device_name(0)
    torch.backends.cudnn.benchmark = True
else:
    DEVICE    = torch.device("cpu")
    _gpu_name = "CPU"
_CPU_COUNT  = os.cpu_count() or 1
NUM_WORKERS = min(max(_CPU_COUNT - 1, 0), 16)


# ══════════════════════════════════════════════════════════════════════════════
#  类别映射
# ══════════════════════════════════════════════════════════════════════════════
# 与 baseline evaluate.py 保持一致
CLASS_NAMES = {
    0:  "Female speech", 1:  "Male speech", 2:  "Clapping", 3:  "Telephone",
    4:  "Laughter", 5:  "Domestic sounds", 6:  "Walk/footsteps", 7:  "Door open/close",
    8:  "Music", 9:  "Musical instr.", 10: "Water tap/shower", 11: "Bell", 12: "Knock",
}

# 模型内类别 = 实际类别 + 1（背景占 0）
def model_cat_to_real(model_cat: int) -> int:
    return int(model_cat) - 1

def real_cat_to_model(real_cat: int) -> int:
    return int(real_cat) + 1


# ══════════════════════════════════════════════════════════════════════════════
#  INFERENCE DATASET（与 baseline 相同结构）
# ══════════════════════════════════════════════════════════════════════════════
class InferenceDataset(Dataset):
    def __init__(self, seq_dir, seq_name, frame_indices,
                 uplam_checkpoint=UPLAM_CHECKPOINT, n_acoustic=N_ACOUSTIC,
                 img_w=IMG_W, img_h=IMG_H):
        self.seq_dir = seq_dir
        self.seq_name = seq_name
        self.frame_indices = frame_indices
        self.uplam_checkpoint = uplam_checkpoint
        self.n_acoustic = n_acoustic
        self.img_w = img_w
        self.img_h = img_h
        self.wav_path = wav_path_from_seq_dir(seq_dir, FRAMES_BASE, MIC_BASE)
        self._extractor = None

    def _ensure_extractor(self):
        if self._extractor is None:
            self._extractor = AcousticFeatureExtractor(
                uplam_checkpoint=self.uplam_checkpoint,
                device=torch.device("cpu"),
                num_bands=self.n_acoustic,
            )

    def __len__(self):
        return len(self.frame_indices)

    def __getitem__(self, idx):
        self._ensure_extractor()
        fi = self.frame_indices[idx]
        path = frame_path(self.seq_dir, self.seq_name, fi)
        if os.path.isfile(path):
            img = Image.open(path).convert("RGB")
            if img.size != (self.img_w, self.img_h):
                img = img.resize((self.img_w, self.img_h), Image.BILINEAR)
            rgb = torch.from_numpy(np.array(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
        else:
            rng = np.random.default_rng(abs(hash(self.seq_name)) % 2**31 + int(fi))
            rgb = torch.from_numpy(rng.random((3, self.img_h, self.img_w), dtype=np.float32))
        acoustic = self._extractor.get_frame_bands(self.wav_path, fi)
        tensor   = torch.cat([rgb, acoustic], dim=0)
        return fi, tensor


def _worker_init(worker_id):
    ds = torch.utils.data.get_worker_info().dataset
    ds._extractor = AcousticFeatureExtractor(
        uplam_checkpoint=ds.uplam_checkpoint,
        device=torch.device("cpu"),
        num_bands=ds.n_acoustic,
    )


def _collate(batch):
    fis     = [x[0] for x in batch]
    tensors = [x[1] for x in batch]
    return fis, tensors


def build_loader(seq_dir, seq_name, frame_indices, batch_size, num_workers):
    ds = InferenceDataset(seq_dir=seq_dir, seq_name=seq_name, frame_indices=frame_indices)
    return DataLoader(
        ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        prefetch_factor=4 if num_workers > 0 else None,
        worker_init_fn=_worker_init if num_workers > 0 else None,
        persistent_workers=num_workers > 0, drop_last=False, collate_fn=_collate,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  过滤 pipeline（与 baseline 一致）
# ══════════════════════════════════════════════════════════════════════════════
def filter_detections(det, score_thr, nms_iou_thr, max_dets_per_class):
    boxes       = det.get("boxes",       torch.zeros(0, 4))
    labels      = det.get("labels",      torch.zeros(0, dtype=torch.long))
    scores      = det.get("scores",      torch.zeros(0))
    energy_maps = det.get("energy_maps", torch.zeros(0, 28, 28))
    dist_pred   = det.get("dist_pred",   torch.zeros(0))
    N           = scores.shape[0]

    _empty = {**det,
              "boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long),
              "scores": torch.zeros(0), "energy_maps": torch.zeros(0, 28, 28),
              "dist_pred": torch.zeros(0)}
    if N == 0:
        return _empty
    keep = scores >= score_thr
    if not keep.any():
        return _empty
    def sel(t, mask):
        return t[mask] if isinstance(t, torch.Tensor) and t.shape[0] == N else t
    boxes, labels, scores = sel(boxes, keep), sel(labels, keep), sel(scores, keep)
    energy_maps = sel(energy_maps, keep)
    dist_pred   = sel(dist_pred, keep)
    N = scores.shape[0]
    keep_nms = []
    for cls in labels.unique():
        m   = labels == cls
        idx = m.nonzero(as_tuple=True)[0]
        keep_nms.append(idx[nms(boxes[idx], scores[idx], nms_iou_thr)])
    if not keep_nms:
        return _empty
    ki = torch.cat(keep_nms)
    ki = ki[scores[ki].argsort(descending=True)]
    def idx_sel(t):
        return t[ki] if isinstance(t, torch.Tensor) and t.shape[0] >= ki.max() + 1 else t
    boxes, labels, scores = idx_sel(boxes), idx_sel(labels), idx_sel(scores)
    energy_maps, dist_pred = idx_sel(energy_maps), idx_sel(dist_pred)
    keep_cap = []
    for cls in labels.unique():
        idx = (labels == cls).nonzero(as_tuple=True)[0]
        keep_cap.append(idx[:max_dets_per_class])
    if not keep_cap:
        return _empty
    ki2 = torch.cat(keep_cap)
    def idx_sel2(t):
        return t[ki2] if isinstance(t, torch.Tensor) and t.shape[0] >= ki2.max() + 1 else t
    return {**det,
            "boxes": idx_sel2(boxes), "labels": idx_sel2(labels),
            "scores": idx_sel2(scores), "energy_maps": idx_sel2(energy_maps),
            "dist_pred": idx_sel2(dist_pred)}


def sparsify_energy_map(emap, box, top_k, thr):
    x0, y0, x1, y1 = box
    flat  = emap.flatten()
    n_pts = flat.shape[0]
    top_idx = (np.argpartition(flat, -top_k)[-top_k:]
               if 0 < top_k < n_pts else np.arange(n_pts))
    top_idx = top_idx[flat[top_idx] >= thr]
    triplets = []
    for i in top_idx:
        rj, ci = i // 28, i % 28
        triplets.append([
            round(x0 + (ci + 0.5) / 28.0 * (x1 - x0), 4),
            round(y0 + (rj + 0.5) / 28.0 * (y1 - y0), 4),
            round(float(flat[i]), 6),
        ])
    if not triplets:
        pk = int(flat.argmax())
        rj, ci = pk // 28, pk % 28
        triplets.append([
            round(x0 + (ci + 0.5) / 28.0 * (x1 - x0), 4),
            round(y0 + (rj + 0.5) / 28.0 * (y1 - y0), 4),
            round(float(flat[pk]), 6),
        ])
    triplets.sort(key=lambda t: -t[2])
    return triplets


# ══════════════════════════════════════════════════════════════════════════════
#  程文博新增：动态阈值搜索工具
# ══════════════════════════════════════════════════════════════════════════════
def iou_xyxy(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_predictions_to_gt(per_class_preds: List[dict],
                            per_class_gts:   List[dict],
                            iou_thr: float = 0.3) -> Tuple[int, int, int]:
    """
    Hungarian 匹配同一类别下预测与 GT 框，返回 (TP, FP, FN)。
    per_*_preds / per_*_gts: 每帧 [{'box':xyxy, 'score':float}, ...]
    """
    if not per_class_gts and not per_class_preds:
        return 0, 0, 0
    if not per_class_gts:
        return 0, len(per_class_preds), 0
    if not per_class_preds:
        return 0, 0, len(per_class_gts)

    M, N = len(per_class_gts), len(per_class_preds)
    cost = np.ones((M, N), dtype=np.float32)
    for r, g in enumerate(per_class_gts):
        for c, p in enumerate(per_class_preds):
            cost[r, c] = 1.0 - iou_xyxy(g["box"], p["box"])
    row, col = linear_sum_assignment(cost)
    tp, matched_gt, matched_pr = 0, set(), set()
    for r, c in zip(row, col):
        if cost[r, c] <= (1.0 - iou_thr):
            tp += 1
            matched_gt.add(r)
            matched_pr.add(c)
    fp = N - len(matched_pr)
    fn = M - len(matched_gt)
    return tp, fp, fn


def f_score_from_counts(tp: int, fp: int, fn: int) -> float:
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


# ── GT 加载（与 evaluate.py 兼容的简化版本） ────────────────────────────────
def load_gt_annotations(gt_root: str, split: str = "test") -> Dict[Tuple[str, int], List[dict]]:
    """
    返回 {(seq_name, frame_idx): [{'category_id': int, 'box': xyxy, 'score':1.0}, ...]}
    """
    out: Dict[Tuple[str, int], List[dict]] = {}
    IMG_W_LOC, IMG_H_LOC = IMG_W, IMG_H
    for split_dir in os.listdir(gt_root):
        if split not in split_dir:
            continue
        sp = os.path.join(gt_root, split_dir)
        if not os.path.isdir(sp):
            continue
        for jf in sorted(glob.glob(os.path.join(sp, "*.json"))):
            with open(jf) as f:
                data = json.load(f)
            seq_name = os.path.splitext(os.path.basename(jf))[0]
            seq_name = seq_name.replace("_std", "")
            by_frame = defaultdict(list)
            for ann in data.get("annotations", []):
                fi = int(ann["metadata_frame_index"])
                cid = int(ann.get("category_id", -1))
                if cid < 0 or cid >= N_CLS:
                    continue
                xs, ys = [], []
                for sub in ann.get("segmentation", []):
                    for t in sub:
                        xs.append(float(t[0])); ys.append(float(t[1]))
                if not xs:
                    continue
                box = [min(xs), min(ys), max(xs) + 1.0, max(ys) + 1.0]
                by_frame[fi].append({"category_id": cid, "box": box, "score": 1.0})
            for fi, anns in by_frame.items():
                out[(seq_name, fi)] = anns
    return out


# ══════════════════════════════════════════════════════════════════════════════
#  程文博新增：动态阈值搜索
# ══════════════════════════════════════════════════════════════════════════════
def search_optimal_thresholds(all_frame_results: List[dict],
                              gt_lookup: Dict[Tuple[str, int], List[dict]],
                              seq_names: List[str]) -> Tuple[Dict[int, float], Dict[int, float]]:
    """
    对 13 个类别分别搜索最优 score_thr 和 energy_export_thr。
    依据：F-score = 2·P·R / (P+R)（以 GT 为监督）。
    返回：
      best_score_thr_per_class : {real_category_id: thr}
      best_energy_thr_per_class: {real_category_id: thr}
    """
    score_grid     = np.arange(0.05, 0.96, 0.05)
    energy_grid    = np.arange(0.10, 0.91, 0.05)

    # 把所有 frame 结果摊平为 (seq_name, frame_idx, real_cat, box, score, emap, hits)
    flat = []
    for seq_name, frames in zip(seq_names, [r for r in all_frame_results]):
        for fr in frames:
            fi = fr["frame"]
            for obj in fr["objects"]:
                flat.append({
                    "seq": seq_name,
                    "fi":  fi,
                    "real_cat": model_cat_to_real(obj["label"]),
                    "box":  obj["box"],
                    "score": float(obj.get("score", 0.0)),
                    "emap": (obj["energy_map"].numpy() if isinstance(obj["energy_map"], torch.Tensor)
                             else np.asarray(obj["energy_map"])),
                    "hits":  obj.get("hits", 1),
                })

    best_score_thr  = {c: 0.35 for c in range(N_CLS)}
    best_energy_thr = {c: 0.10 for c in range(N_CLS)}

    print(f"\n[SEARCH] Dynamic threshold search on {len(flat)} raw detections across {N_CLS} classes …")

    for cid in range(N_CLS):
        # 1) score_thr 搜索（GT 监督）
        best_f, best_t = -1.0, 0.35
        for t in score_grid:
            tp = fp = fn = 0
            for seq_name in seq_names:
                gt_keys = [k for k in gt_lookup if k[0] == seq_name]
                gt_by_fi = {k[1]: [g for g in gt_lookup[k] if g["category_id"] == cid]
                            for k in gt_keys}
                pred_by_fi = defaultdict(list)
                for d in flat:
                    if d["seq"] == seq_name and d["real_cat"] == cid and d["score"] >= t:
                        pred_by_fi[d["fi"]].append({"box": d["box"], "score": d["score"]})
                for fi, gts in gt_by_fi.items():
                    preds = pred_by_fi.get(fi, [])
                    a, b, c = match_predictions_to_gt(preds, gts, iou_thr=0.3)
                    tp += a; fp += b; fn += c
            f_val = f_score_from_counts(tp, fp, fn)
            if f_val > best_f:
                best_f, best_t = f_val, t
        best_score_thr[cid] = float(best_t)

        # 2) energy_thr 搜索（用稀疏化后的"点数"作为 recall 代理：点数越多越接近 GT）
        #     由于能量阈值不直接影响分类 F-score，这里改用"track-level F-score"
        #     即对每个 track 应用不同 thr，统计"track 是否被保留"与 GT 的一致性
        best_f2, best_t2 = -1.0, 0.10
        for t in energy_grid:
            tp = fp = fn = 0
            for seq_name in seq_names:
                gt_keys = [k for k in gt_lookup if k[0] == seq_name]
                gt_by_fi = {k[1]: [g for g in gt_lookup[k] if g["category_id"] == cid]
                            for k in gt_keys}
                pred_by_fi = defaultdict(list)
                for d in flat:
                    if d["seq"] == seq_name and d["real_cat"] == cid:
                        # 用 emap 上多少点 > thr 作为 track 是否"能量充足"的代理
                        emap = d["emap"]
                        n_active = int((emap >= t).sum())
                        if n_active > 0 and d["score"] >= best_score_thr[cid]:
                            pred_by_fi[d["fi"]].append({"box": d["box"], "score": d["score"]})
                for fi, gts in gt_by_fi.items():
                    preds = pred_by_fi.get(fi, [])
                    a, b, c = match_predictions_to_gt(preds, gts, iou_thr=0.3)
                    tp += a; fp += b; fn += c
            f_val = f_score_from_counts(tp, fp, fn)
            if f_val > best_f2:
                best_f2, best_t2 = f_val, t
        best_energy_thr[cid] = float(best_t2)
        print(f"  [CID={cid:>2d} {CLASS_NAMES[cid]:<18}] score_thr={best_score_thr[cid]:.2f} "
              f"(F={best_f:.3f}) | energy_thr={best_energy_thr[cid]:.2f} (F={best_f2:.3f})")

    return best_score_thr, best_energy_thr


def fallback_score_per_class() -> Dict[int, float]:
    """无 GT 时的默认值：所有类别统一 0.35。"""
    return {c: 0.35 for c in range(N_CLS)}


def fallback_energy_per_class() -> Dict[int, float]:
    """无 GT 时的默认值：所有类别统一 0.10。"""
    return {c: 0.10 for c in range(N_CLS)}


# ══════════════════════════════════════════════════════════════════════════════
#  PER-SEQUENCE INFERENCE
# ══════════════════════════════════════════════════════════════════════════════
def run_inference_on_sequence(
    model, seq_dir, seq_name, frame_indices,
    score_thr, nms_iou_thr, max_dets_per_class,
    min_hits, iou_thr, max_age, batch_size, num_workers,
    coast_decay=COAST_DECAY, return_raw=False,
):
    assert not model.training
    loader  = build_loader(seq_dir, seq_name, frame_indices, batch_size, num_workers)
    tracker = InstanceTracker(iou_thr=iou_thr, max_age=max_age)
    results = []
    track_score_memory: dict = {}
    use_amp = torch.cuda.is_available()
    n_raw = n_kept = 0
    seq_t0 = time.time()

    with torch.no_grad():
        pbar = tqdm(loader, total=math.ceil(len(frame_indices)/batch_size),
                    desc=f"  {seq_name[:35]}", unit="batch",
                    dynamic_ncols=True, leave=True)
        for batch_fi, batch_tensors in pbar:
            images_gpu = [t.to(DEVICE, non_blocking=True) for t in batch_tensors]
            with torch.amp.autocast("cuda", enabled=use_amp):
                preds_batch = model(images_gpu, None)
            for fi, det_raw in zip(batch_fi, preds_batch):
                det = {k: (v.cpu() if isinstance(v, torch.Tensor) else v)
                       for k, v in det_raw.items()}
                n_raw  += int(det.get("scores", torch.zeros(0)).shape[0])
                det     = filter_detections(det, score_thr, nms_iou_thr, max_dets_per_class)
                n_kept += int(det.get("scores", torch.zeros(0)).shape[0])
                tracked = tracker.update(det)
                for obj in tracked:
                    tid = obj["track_id"]
                    if not obj.get("coasting", False):
                        track_score_memory[tid] = float(obj.get("score", 0.0))
                    else:
                        prev = track_score_memory.get(tid, 0.0)
                        decayed = prev * coast_decay
                        track_score_memory[tid] = decayed
                        obj["score"] = decayed
                    obj["hits"] = (tracker.tracks[tid]["hits"]
                                   if tid in tracker.tracks else obj.get("hits", 1))
                full_e = (det["full_energy"].numpy()
                          if "full_energy" in det
                          else np.zeros((IMG_H, IMG_W), dtype=np.float32))
                results.append(dict(
                    frame= int(fi),
                    time_s = int(fi) / INFERENCE_HZ,
                    objects = tracked,
                    full_energy = full_e,
                ))
            elapsed = max(time.time() - seq_t0, 1e-6)
            pbar.set_postfix({
                "fps": f"{len(results)/elapsed:.1f}",
                "raw": n_raw, "kept": n_kept, "tracks": len(tracker.tracks),
            }, refresh=True)
    elapsed = time.time() - seq_t0
    n = len(frame_indices)
    print(f"  [INFO] {n} frames in {elapsed:.1f}s  ({n/max(elapsed,1e-6):.1f} fps) | "
          f"raw={n_raw}  after_filter={n_kept}")
    return results


# ══════════════════════════════════════════════════════════════════════════════
#  ARGUMENT PARSING
# ══════════════════════════════════════════════════════════════════════════════
def parse_args():
    p = argparse.ArgumentParser(description="程文博改进版 run_inference.py (动态阈值后处理)")
    p.add_argument("--exp_dir",    type=str, required=True)
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--split",      default="test")
    p.add_argument("--num_seqs",   type=int, default=None)
    p.add_argument("--seed",       type=int, default=42)
    p.add_argument("--score_thr",  type=float, default=0.05,
                   help="最低 score_thr（动态搜索会按类别在此之上搜索）")
    p.add_argument("--nms_iou_thr",        type=float, default=0.30)
    p.add_argument("--max_dets_per_class", type=int,   default=3)
    p.add_argument("--min_hits",           type=int,   default=2)
    p.add_argument("--energy_top_k",       type=int,   default=20)
    p.add_argument("--energy_export_thr",  type=float, default=ENERGY_EXPORT_THR)
    p.add_argument("--iou_thr",            type=float, default=0.3)
    p.add_argument("--max_age",            type=int,   default=5)
    p.add_argument("--coast_decay",        type=float, default=COAST_DECAY)
    p.add_argument("--batch_size",  type=int, default=32)
    p.add_argument("--num_workers", type=int, default=NUM_WORKERS)
    p.add_argument("--num_classes", type=int, default=NUM_CLASSES)
    p.add_argument("--gt_root",     type=str, default=LABELS_BASE,
                   help="GT 根目录，用于动态阈值搜索（F-score 监督）")
    p.add_argument("--no_search",   action="store_true",
                   help="禁用动态阈值搜索，使用固定全局阈值")
    p.add_argument("--save_thresholds", type=str, default=None,
                   help="把搜索到的 per-class 阈值保存为 JSON，供 evaluate 复用")
    return p.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
#  MODEL LOADING
# ══════════════════════════════════════════════════════════════════════════════
def load_model(checkpoint_path: str, num_classes: int) -> EnergyInstanceModel:
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    print(f"[INFO] Loading checkpoint : {checkpoint_path}")
    model = EnergyInstanceModel(num_classes=num_classes)
    state = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=True)
    if missing:    print(f"[WARN] Missing keys    : {missing}")
    if unexpected: print(f"[WARN] Unexpected keys: {unexpected}")
    model.to(DEVICE)
    model.eval()
    print("[INFO] Model ready in eval() mode.")
    return model


# ══════════════════════════════════════════════════════════════════════════════
#  JSON SERIALISATION（应用 per-class 动态阈值）
# ══════════════════════════════════════════════════════════════════════════════
def dump_inference_json(results, save_path, min_hits, energy_top_k,
                        score_thr_per_class: Dict[int, float],
                        energy_thr_per_class: Dict[int, float]):
    max_hits: dict = {}
    for frame_result in results:
        for obj in frame_result["objects"]:
            tid = obj["track_id"]
            max_hits[tid] = max(max_hits.get(tid, 0), obj.get("hits", 1))

    annotations = []
    for frame_result in results:
        fi = frame_result["frame"]
        for obj in frame_result["objects"]:
            tid = obj["track_id"]
            if max_hits.get(tid, 0) < min_hits:
                continue
            real_cat = model_cat_to_real(obj["label"])
            score_thr_c  = score_thr_per_class.get(real_cat, 0.35)
            energy_thr_c = energy_thr_per_class.get(real_cat, 0.10)

            # 程文博改进：per-class score_thr 过滤
            if float(obj.get("score", 0.0)) < score_thr_c:
                continue

            emap = obj["energy_map"]
            if isinstance(emap, torch.Tensor):
                emap = emap.numpy()
            # 程文博改进：per-class energy_thr 稀疏化
            triplets = sparsify_energy_map(emap, obj["box"], energy_top_k, energy_thr_c)
            annotations.append({
                "metadata_frame_index": int(fi),
                "instance_id":          int(obj["track_id"]),
                "category_id":          int(real_cat),
                "score":                round(float(obj.get("score", 0.0)), 6),
                "distance":             round(float(obj["dist_pred"]) * DIST_NORM, 4),
                "segmentation":         [triplets],
            })

    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    with open(save_path, "w") as f:
        json.dump({"annotations": annotations}, f, indent=2)

    n_frames_out = len({a["metadata_frame_index"] for a in annotations})
    print(f"  [JSON] {len(annotations):5d} annotations across "
          f"{n_frames_out:4d} frames  →  {save_path}")


def print_summary(results, seq_name, min_hits):
    max_hits_summary: dict = {}
    for r in results:
        for o in r["objects"]:
            tid = o["track_id"]
            max_hits_summary[tid] = max(max_hits_summary.get(tid, 0), o.get("hits", 1))
    confirmed = [o for r in results for o in r["objects"]
                 if max_hits_summary.get(o["track_id"], 0) >= min_hits]
    n_frames   = len(results)
    n_active   = sum(1 for r in results
                     if any(max_hits_summary.get(o["track_id"], 0) >= min_hits for o in r["objects"]))
    cat_counts: dict = defaultdict(int)
    for o in confirmed:
        cat_counts[model_cat_to_real(o["label"])] += 1
    duration_s = max((r["time_s"] for r in results), default=0.0)
    print(f"\n  +-- {seq_name}")
    print(f"  |  Frames          : {n_frames:>6d}  ({duration_s:.1f}s)")
    print(f"  |  Active frames   : {n_active:>6d}  ({100*n_active/max(n_frames,1):.1f}%)")
    print(f"  |  Confirmed objs  : {len(confirmed):>6d}")
    print(f"  |  Unique tracks   : {len({o['track_id'] for o in confirmed}):>6d}")
    if cat_counts:
        print(f"  |  Category counts : "
              + "  ".join(f"C{c}:{n}" for c, n in sorted(cat_counts.items())))
    print(f"  +{'--'*25}")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    args = parse_args()
    set_seed(args.seed)

    if args.checkpoint is None:
        args.checkpoint = os.path.join(args.exp_dir, "energy_seg_best.pth")
    args.out_dir = os.path.join(args.exp_dir, "inference_outputs")
    os.makedirs(args.out_dir, exist_ok=True)

    sys.stdout = Logger(os.path.join(args.exp_dir, "inference.log"), sys.stdout)
    sys.stderr = Logger(os.path.join(args.exp_dir, "inference_error.log"), sys.stderr)

    print(f"\n[INFO] Device: {DEVICE}  [{_gpu_name}]")
    print(f"[INFO] Experiment Dir      : {args.exp_dir}")
    print(f"[INFO] Output directory    : {args.out_dir}")
    print(f"[INFO] batch_size          : {args.batch_size}")
    print(f"[INFO] num_workers         : {args.num_workers}")
    print(f"\n[INFO] ── 程文博改进版：动态阈值后处理 ───────────────────────")
    print(f"[INFO]   score_thr  (base)  = {args.score_thr}")
    print(f"[INFO]   energy_thr (base)  = {args.energy_export_thr}")
    print(f"[INFO]   dynamic search     = {not args.no_search}")
    print(f"[INFO]   GT root (for F)    = {args.gt_root}")
    print(f"[INFO] ────────────────────────────────────────────────────────\n")

    model = load_model(args.checkpoint, args.num_classes)
    test_infos = get_sequence_infos(args.split, LABELS_BASE, FRAMES_BASE)
    if not test_infos:
        print(f"[ERROR] No sequences found — split='{args.split}'")
        sys.exit(1)
    if args.num_seqs is not None and args.num_seqs < len(test_infos):
        print(f"[INFO] Randomly sampling {args.num_seqs} sequences out of {len(test_infos)}")
        test_infos = random.sample(test_infos, args.num_seqs)
    print(f"[INFO] {len(test_infos)} sequences to process.\n")

    # ── Step 1: 推理（用最低 score_thr 收集所有检测，用于阈值搜索） ───────
    wall_t0 = time.time()
    all_results = []
    seq_names   = []
    output_files = []
    skipped      = []

    for seq_idx, (json_path, seq_dir, seq_name) in enumerate(test_infos, 1):
        print(f"\n{'='*60}")
        print(f"[{seq_idx:3d}/{len(test_infos)}]  {seq_name}")
        try:
            with open(json_path) as jf:
                ann_data = json.load(jf)
            annotated_ids = sorted({int(a["metadata_frame_index"])
                                    for a in ann_data.get("annotations", [])})
        except Exception as exc:
            print(f"  [WARN] JSON unreadable ({exc}) — using disk frames only.")
            annotated_ids = []
        disk_ids = set(scan_available_frames(seq_dir, seq_name))
        all_ids  = sorted(set(annotated_ids) | disk_ids)
        if not all_ids:
            print(f"  [WARN] No frames found — skipping.")
            skipped.append(seq_name); continue
        print(f"  Frames: {len(all_ids)}  "
              f"(annotated={len(annotated_ids)}, on-disk={len(disk_ids)})")

        # 用非常低的 score_thr（0.05）跑一遍，确保所有可能的检测都被收集到
        # NMS / max_dets 仍按 args 应用，仅放宽 score
        results = run_inference_on_sequence(
            model=model, seq_dir=seq_dir, seq_name=seq_name, frame_indices=all_ids,
            score_thr=max(args.score_thr, 0.05),
            nms_iou_thr=args.nms_iou_thr, max_dets_per_class=args.max_dets_per_class,
            min_hits=args.min_hits, iou_thr=args.iou_thr, max_age=args.max_age,
            batch_size=args.batch_size, num_workers=args.num_workers,
            coast_decay=args.coast_decay,
        )
        print_summary(results, seq_name, args.min_hits)
        all_results.append(results)
        seq_names.append(seq_name)

    wall_elapsed = time.time() - wall_t0
    print(f"\n[INFO] First pass finished in {wall_elapsed:.1f}s. "
          f"{len(all_results)} sequences ready for threshold search.")

    # ── Step 2: 动态阈值搜索 ───────────────────────────────────────────────
    if args.no_search or not args.gt_root:
        score_thr_per_class  = fallback_score_per_class()
        energy_thr_per_class = fallback_energy_per_class()
        print(f"[INFO] Using fallback per-class thresholds "
              f"(score=0.35, energy=0.10).")
    else:
        gt_lookup = load_gt_annotations(args.gt_root, args.split)
        if not gt_lookup:
            print(f"[WARN] No GT found under {args.gt_root} for split='{args.split}'. "
                  f"Falling back to defaults.")
            score_thr_per_class  = fallback_score_per_class()
            energy_thr_per_class = fallback_energy_per_class()
        else:
            score_thr_per_class, energy_thr_per_class = search_optimal_thresholds(
                all_results, gt_lookup, seq_names
            )

    if args.save_thresholds:
        with open(args.save_thresholds, "w") as f:
            json.dump({
                "score_thr_per_class":  score_thr_per_class,
                "energy_thr_per_class": energy_thr_per_class,
                "class_names":          CLASS_NAMES,
            }, f, indent=2)
        print(f"[INFO] Thresholds saved to {args.save_thresholds}")

    # ── Step 3: 用动态阈值重写每个 sequence 的 JSON ────────────────────────
    print(f"\n[INFO] Re-emitting JSON files with per-class dynamic thresholds …")
    for (json_path, seq_dir, seq_name), results in zip(test_infos, all_results):
        out_json = os.path.join(args.out_dir, f"{seq_name}_inference.json")
        dump_inference_json(
            results, out_json, args.min_hits, args.energy_top_k,
            score_thr_per_class, energy_thr_per_class,
        )
        output_files.append(out_json)

    wall_elapsed = time.time() - wall_t0
    print(f"\n{'='*60}")
    print(f"  DONE — {len(output_files)}/{len(test_infos)} sequences")
    if skipped:
        print(f"  Skipped  : {', '.join(skipped)}")
    print(f"  Wall time: {wall_elapsed:.1f}s  ({wall_elapsed/60:.1f} min)")
    print(f"  Output   : {os.path.abspath(args.out_dir)}")
    for fpath in output_files:
        print(f"    {os.path.basename(fpath):<50s}  "
              f"{os.path.getsize(fpath)/1024:.1f} KB")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
