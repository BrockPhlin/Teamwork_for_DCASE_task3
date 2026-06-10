"""
把 TAU-SRIR_DB/rirs_*.mat (MATLAB v7.3 / HDF5) 转成 4ch 24kHz float32 .wav，
供 code/augmentation.py 的 RirConvolver 加载。

RirConvolver 行为（见 augmentation.py:31-89）：
  - os.listdir(rir_dir) 读 .wav，不递归
  - sf.read(..., always_2d=True, dtype="float32")
  - 检查 file_sr == self.sr（默认 24000），不一致只警告
  - 多通道 RIR 直接 convolve 到多通道 audio
所以每个 (trajectory, 位置) 存成 4ch 24kHz float32 wav 就刚好。

每个 rirs_XX_YYY.mat 内 #refs# 下的 key：
  - 大写 A-K、小写 b-z 都是 (N, 4, 7200) float64，N = 该 trajectory 上的位置数
  - 'a' 是 (2,) uint64 元数据引用，跳过

输出命名：<room>_<U_/L_><key>_<idx>.wav  (U_=大写 cell，L_=小写 cell)
  例：rirs_05_sa203_U_A_0000.wav、rirs_05_sa203_L_b_0000.wav
  [坑] Windows NTFS 大小写不敏感 → 原始 <room>_<key>_<idx>.wav 会让 b 覆盖 B、c 覆盖 C...
       第一次跑漏了 20188 个 RIR。已修复。

[坑 2] 大文件分卷下载必须 MD5 校验！2026-06-04 下完 16.8 GB 的 4 卷没校验，
        结果 z01 是坏的（curl --retry 3 没救回来），7z 把 z02 报错误导了排查方向。
        教训：download → md5sum → 解压。
        详见下面 ZENODO_MD5 字典 + verify_md5() + --verify-md5 flag。
"""
import argparse
import hashlib
import sys
from pathlib import Path
import numpy as np
import h5py
import soundfile as sf

SR = 24000
SKIP_KEYS = {"a"}  # 元数据引用，不是 RIR

# Zenodo record 6408611 (TAU-SRIR DB) 4 个分卷的 MD5
# 来源：https://zenodo.org/api/records/6408611 的 files[].checksum 字段
# 出错时只能整个 archive 重下（多卷 ZIP 缺一卷会全坏），所以校验很关键。
ZENODO_MD5 = {
    "TAU-SRIR_DB.zip": "32315cfddc2fd6d732f27b4323f9fd1c",
    "TAU-SRIR_DB.z01": "c57dd9b1e6fdae85aa4af3ce6af61d43",
    "TAU-SRIR_DB.z02": "3bb4bf28755250a170642ff64cb1b25e",
    "TAU-SRIR_DB.z03": "1a7f1ce10c5501dda6bdf6ad1e5a4e24",
}


def _md5_of_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def verify_md5(directory: Path) -> bool:
    """
    校验 directory 下所有 TAU-SRIR_DB.{zip,z0?} 的 MD5。
    返回 True 全对，False 有坏的。坏文件会被打 *BAD* 标。
    """
    print(f"=== MD5 verify: {directory} ===")
    all_ok = True
    for name, expected in ZENODO_MD5.items():
        p = directory / name
        if not p.exists():
            print(f"  [MISS] {name}")
            all_ok = False
            continue
        got = _md5_of_file(p)
        ok  = got == expected
        sz  = p.stat().st_size / 1e9
        tag = "OK  " if ok else "*BAD*"
        print(f"  [{tag}] {name:25s}  {sz:.3f} GB  md5={got}  (expected {expected})")
        if not ok:
            all_ok = False
    return all_ok


def convert_one(mat_path: Path, out_dir: Path, max_per_cell: int = None) -> int:
    room = mat_path.stem  # e.g. rirs_05_sa203
    n_written = 0
    with h5py.File(mat_path, "r") as f:
        refs = f["#refs#"]
        keys = sorted(refs.keys(), key=lambda k: (k.islower(), k))
        for key in keys:
            if key in SKIP_KEYS:
                continue
            ds = refs[key]
            if ds.ndim != 3 or ds.shape[1] != 4 or ds.shape[2] != 7200:
                print(f"  [{room}] skip {key}: unexpected shape {ds.shape}")
                continue
            data = ds[()].astype(np.float32)  # (N, 4, 7200)
            n = data.shape[0] if max_per_cell is None else min(data.shape[0], max_per_cell)
            # Windows NTFS is case-insensitive: 'b_0000' collides with 'B_0000'.
            # Prefix with 'U_'/'L_' to make uppercase vs lowercase keys distinct on disk.
            prefix = "U_" if key.isupper() else "L_"
            for i in range(n):
                rir = data[i].T  # (7200, 4) for soundfile
                out_path = out_dir / f"{room}_{prefix}{key}_{i:04d}.wav"
                sf.write(out_path, rir, SR, subtype="FLOAT")
                n_written += 1
    return n_written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=r"E:\大二\课程\大二下\人工智能\2026DECASEtask3\dataset\TAU-SRIR_DB")
    ap.add_argument("--dst", default=r"E:\data\rir_dir")
    ap.add_argument("--dry-run", action="store_true", help="只统计数量不写文件")
    ap.add_argument("--max-per-cell", type=int, default=None,
                    help="每个 cell 最多取多少个 RIR (default: 全部). 例 50 = 总 ~15750")
    ap.add_argument("--verify-md5", type=str, default=None, metavar="DIR",
                    help="校验 DIR 下 TAU-SRIR_DB 4 个分卷的 MD5，然后退出（不转换）。"
                         "例: --verify-md5 E:\\data\\tau_srir_src")
    args = ap.parse_args()

    if args.verify_md5:
        ok = verify_md5(Path(args.verify_md5))
        sys.exit(0 if ok else 1)

    src = Path(args.src)
    dst = Path(args.dst)
    if not args.dry_run:
        dst.mkdir(parents=True, exist_ok=True)

    mats = sorted(src.glob("rirs_*.mat"))
    if not mats:
        raise SystemExit(f"no rirs_*.mat in {src}")

    print(f"src = {src}")
    print(f"dst = {dst} (dry_run={args.dry_run}, max_per_cell={args.max_per_cell})")
    print(f"found {len(mats)} .mat files")

    total = 0
    for m in mats:
        n = convert_one(m, dst, args.max_per_cell) if not args.dry_run else _count_one(m, args.max_per_cell)
        total += n
        print(f"  {m.name}: {n} RIRs")
    print(f"total: {total} RIRs")


def _count_one(mat_path: Path, max_per_cell: int = None) -> int:
    n = 0
    with h5py.File(mat_path, "r") as f:
        refs = f["#refs#"]
        for key in refs.keys():
            if key in SKIP_KEYS:
                continue
            ds = refs[key]
            if ds.ndim == 3 and ds.shape[1] == 4 and ds.shape[2] == 7200:
                n += min(ds.shape[0], max_per_cell) if max_per_cell else ds.shape[0]
    return n


if __name__ == "__main__":
    main()
