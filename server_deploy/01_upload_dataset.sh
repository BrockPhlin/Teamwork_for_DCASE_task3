#!/usr/bin/env bash
# ============================================================
#  upload_dataset.sh  —  本机执行，打包 + 上传 5 个数据集目录
# ============================================================
#  5 个目录：
#    dataset/frames/                  必须
#    dataset/mic_dev/                 必须
#    dataset/labels_dev/              必须
#    dataset/TAU-SRIR_DB/             可选（RIR 增强）
#    dataset/FSD50K.dev_audio/        可选（噪声增强）
#  预估总大小：40-100 GB（看 RIR/噪声子集是否完整）
# ============================================================

set -e

# ── 配置区（按你实际情况改） ────────────────────────────
LOCAL_DATASET="/Volumes/Capitano/2026DECASEtask3/dataset"
REMOTE_USER="your_user"
REMOTE_HOST="your.server.com"   # 或 IP
REMOTE_PORT=22
REMOTE_DIR="/data/dcase2026_task3/dataset"

# 上传模式：rsync（推荐，断点续传） / scp / 分卷
UPLOAD_MODE="rsync"
CHUNK_GB=2                         # 分卷大小（仅 split 模式有效）

# ── 检查本地源 ─────────────────────────────────────────
echo "[UPLOAD] Checking local dataset at $LOCAL_DATASET …"
for d in frames mic_dev labels_dev; do
    if [ ! -d "$LOCAL_DATASET/$d" ]; then
        echo "[FATAL] Missing $LOCAL_DATASET/$d"
        exit 1
    fi
done
echo "[UPLOAD] ✓ 必须目录 (frames / mic_dev / labels_dev) 全部存在"

OPTIONAL=("TAU-SRIR_DB" "FSD50K.dev_audio")
for d in "${OPTIONAL[@]}"; do
    if [ -d "$LOCAL_DATASET/$d" ]; then
        echo "[UPLOAD] ✓ 可选目录 $d 存在"
    else
        echo "[UPLOAD] ⚠ 可选目录 $d 不存在 → 跳过（可后续补充）"
    fi
done

# ── 大小预估 ───────────────────────────────────────────
echo ""
echo "[UPLOAD] 目录大小预估："
du -sh "$LOCAL_DATASET"/frames "$LOCAL_DATASET"/mic_dev "$LOCAL_DATASET"/labels_dev 2>/dev/null
for d in "${OPTIONAL[@]}"; do
    if [ -d "$LOCAL_DATASET/$d" ]; then
        du -sh "$LOCAL_DATASET/$d"
    fi
done

# ── 远端目标创建 ───────────────────────────────────────
echo ""
echo "[UPLOAD] 准备远端目标 $REMOTE_USER@$REMOTE_HOST:$REMOTE_DIR …"
ssh -p $REMOTE_PORT $REMOTE_USER@$REMOTE_HOST "mkdir -p $REMOTE_DIR"
echo "[UPLOAD] ✓ 远端目录就绪"

# ── 上传 ───────────────────────────────────────────────
case "$UPLOAD_MODE" in
    rsync)
        echo ""
        echo "[UPLOAD] 模式：rsync（推荐，断点续传 + 校验）"
        for d in frames mic_dev labels_dev; do
            echo "[UPLOAD] → $d"
            rsync -avzP -e "ssh -p $REMOTE_PORT" \
                "$LOCAL_DATASET/$d/" \
                "$REMOTE_USER@$REMOTE_HOST:$REMOTE_DIR/$d/"
        done
        for d in "${OPTIONAL[@]}"; do
            if [ -d "$LOCAL_DATASET/$d" ]; then
                echo "[UPLOAD] → $d (optional)"
                rsync -avzP -e "ssh -p $REMOTE_PORT" \
                    "$LOCAL_DATASET/$d/" \
                    "$REMOTE_USER@$REMOTE_HOST:$REMOTE_DIR/$d/"
            fi
        done
        ;;
    scp)
        echo "[UPLOAD] 模式：scp（无续传，重传请删旧文件）"
        for d in frames mic_dev labels_dev; do
            echo "[UPLOAD] → $d"
            scp -P $REMOTE_PORT -r "$LOCAL_DATASET/$d" \
                "$REMOTE_USER@$REMOTE_HOST:$REMOTE_DIR/"
        done
        for d in "${OPTIONAL[@]}"; do
            if [ -d "$LOCAL_DATASET/$d" ]; then
                scp -P $REMOTE_PORT -r "$LOCAL_DATASET/$d" \
                    "$REMOTE_USER@$REMOTE_HOST:$REMOTE_DIR/"
            fi
        done
        ;;
    split)
        echo "[UPLOAD] 模式：tar + split 分卷（每卷 ${CHUNK_GB}GB）"
        tar -czf - -C "$LOCAL_DATASET" \
            frames mic_dev labels_dev \
            $([ -d "$LOCAL_DATASET/TAU-SRIR_DB" ] && echo "TAU-SRIR_DB") \
            $([ -d "$LOCAL_DATASET/FSD50K.dev_audio" ] && echo "FSD50K.dev_audio") \
            | split -b ${CHUNK_GB}G - dataset_part_

        echo "[UPLOAD] 上传分卷文件 …"
        scp -P $REMOTE_PORT dataset_part_* \
            "$REMOTE_USER@$REMOTE_HOST:$REMOTE_DIR/"

        echo "[UPLOAD] 远端合并 + 解压 …"
        ssh -p $REMOTE_PORT $REMOTE_USER@$REMOTE_HOST "
            cd $REMOTE_DIR && cat dataset_part_* | tar -xzf -
        "
        rm -f dataset_part_*
        ;;
    *)
        echo "[FATAL] Unknown UPLOAD_MODE: $UPLOAD_MODE"
        exit 1
        ;;
esac

# ── 远端校验 ───────────────────────────────────────────
echo ""
echo "[UPLOAD] 远端完整性校验 …"
ssh -p $REMOTE_PORT $REMOTE_USER@$REMOTE_HOST "
    for d in frames mic_dev labels_dev; do
        if [ -d $REMOTE_DIR/\$d ]; then
            n=\$(find $REMOTE_DIR/\$d -type f | wc -l)
            echo \"  ✓ \$d : \$n files\"
        else
            echo \"  ✗ \$d : MISSING\"
        fi
    done
    for d in TAU-SRIR_DB FSD50K.dev_audio; do
        if [ -d $REMOTE_DIR/\$d ]; then
            n=\$(find $REMOTE_DIR/\$d -type f | wc -l)
            echo \"  ✓ \$d (optional) : \$n files\"
        fi
    done
"
echo ""
echo "[UPLOAD] ✓ 上传完成。下一步：ssh 到服务器运行 02_install_env.sh"
