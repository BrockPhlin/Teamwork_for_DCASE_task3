# 服务器部署方案 · DCASE 2026 Task 3

> 这是给 **co-work / 远程助手** 执行的完整方案。
> 一步一步执行，每步都有判定 + 失败处理。

## 服务器规格推荐

| 资源 | 推荐 | 备注 |
|---|---|---|
| **GPU** | A100 40G × 1 | 1 张够；batch 自动检测锁 64 |
| **CPU** | 16 核 | `num_workers=8` 够用 |
| **内存** | 64-128 GB | `cache_per_ds` 按 RAM 自动调，64G → 320 帧缓存 |
| **磁盘** | 本地 NVMe，**≥200 GB 空闲** | 5 个数据集目录 + checkpoint |
| **系统** | Linux x86_64 + CUDA 12.x | macOS / Windows 会卡很多 |
| **Python** | 3.10.19（conda） | 与 baseline README 一致 |
| **PyTorch** | ≥ 2.1 + CUDA 12.1 | 老版本有 NMS bug |

## 阶段一览

| 阶段 | 脚本 | 耗时 | 是否阻塞 |
|---|---|---|---|
| **0. 上传数据集** | `01_upload_dataset.sh` | 几小时 | ✅ 阻塞下一步 |
| **1. 装环境** | `02_install_env.sh` | 10-30 分钟 | ✅ 阻塞下一步 |
| **2. 烟测** | `03_smoke_test.sh` | 5-15 分钟 | ✅ 阻塞正式训练 |
| **3. 正式训练** | `04_train_full.sh` | 24-30 小时 | 🔄 后台跑 |
| **3b. 训练监控** | `05_monitor.sh` | 持续 | 旁路 |
| **4. 推理 + 评估** | `06_inference.sh` | 1-3 小时 | 训练完才能跑 |

---

## 阶段 0：上传数据集（本地执行）

修改 `01_upload_dataset.sh` 顶部的：
- `REMOTE_USER` / `REMOTE_HOST` / `REMOTE_PORT`
- `UPLOAD_MODE`（`rsync` 推荐，`scp` 备选，`split` 应对超大文件）

```bash
# 本机
bash 01_upload_dataset.sh
```

**成功标志**：
```
✓ frames : XXXXX files
✓ mic_dev : XXXXX files
✓ labels_dev : XX files
✓ TAU-SRIR_DB (optional) : XXXXX files
✓ FSD50K.dev_audio (optional) : XXXXX files
```

**5 个目录总大小约 40-100 GB**。rsync 有断点续传，断网重连可继续。

---

## 阶段 1：服务器装环境（远程执行）

```bash
# 服务器上
bash 02_install_env.sh
```

**成功标志**：
```
[ENV] ✓ 所有 import 通过
[ENV] ✓ UpLAM.pth 验证
[ENV] ✓ 数据集目录齐全
```

**这一步会创建 conda 环境 `dcase2026`**。后续脚本都会自动激活它。

**常见失败**：

| 错误 | 解决 |
|---|---|
| `conda: command not found` | 服务器没装 conda，先装 Miniconda |
| `torch.cuda.is_available() == False` | CUDA / driver 没装好；先跑 `nvidia-smi` 验证 |
| `astropy` / `basemap` 装不上 | 这两个是 baseline 强依赖；我们的 train.py 不会 import `basemap`，但 `lam_model.py` 顶部的 `import` 会触发。**建议：** `pip install astropy`；`basemap` 在 Linux 上可以装但很慢，先尝试 `pip install basemap` 跳过（lam_model 顶部的 import 会失败但实际训练不用 basemap）|
| `transformers` 安装失败 | 不影响，可继续；训练时不要加 Dasheng |

---

## 阶段 2：烟测（远程执行，**必跑**）

```bash
# 服务器上
bash 03_smoke_test.sh
```

**这步会做**：
1. 1-epoch 训练（300 帧，验证 forward + 损失 + 反向传播）
2. 2-sequence 推理（验证 JSON 输出）
3. 1 步评估（验证 evaluate.py 完整跑通）
4. JSON schema 校验（确保输出格式与官方一致）

**成功标志**：
```
[SMOKE] ✓✓✓ 全部 4 步通过。可以跑正式训练了。
```

**如果失败**：
- **训练崩**：把 `train.py` 报错的最后 50 行日志发回来
- **推理崩**：检查 GPU 显存（`nvidia-smi`），可能 batch_size 太大
- **评估崩**：通常是因为 labels_dev 里某个 sequence 没 GT，可以忽略这条 sequence

---

## 阶段 3：正式训练（远程执行，后台跑）

```bash
# 服务器上
bash 04_train_full.sh merged_v1
```

**这步会**：
- 后台启动 200 epoch 训练（用 `nohup`，断网不挂）
- 监控前 60 秒确认稳定
- 输出 PID 和日志路径

**训练配置（merged/code/train.py 顶部常量）**：
- 默认启用 RIR / Noise / SpecAugment / 通道交换
- **默认关闭 Dasheng**（需要下载 ~350MB，按需开）

**关掉某项增强训练**：
```bash
# 不依赖 RIR 数据时
bash 04_train_full.sh merged_no_rir
# 然后手动编辑 /data/dcase2026_task3/code/train.py 改 ENABLE_RIR=False
```

或者用 CLI 开关（已暴露）：
```bash
# 但 04_train_full.sh 写死了不带这些 flag，要手动传
python train.py --exp_name merged_no_rir --no_rir
```

**200 epoch 预估耗时**：
- A100 40G + 16 核 + 64G RAM：**24-30 小时**
- 8 核 + 32G RAM：**40-60 小时**

---

## 阶段 3b：训练监控（另开一个 ssh 窗口）

```bash
# 服务器上，另一个 ssh
bash 05_monitor.sh experiments/merged_v1_<时间戳>
```

每分钟刷新一次：
- GPU 利用率 / 显存占用
- 最新 epoch 训练 / 验证 loss
- 是否有 FATAL 错误

**停止**：Ctrl+C（**不影响训练进程本身**）。

---

## 阶段 4：推理 + 评估（训练完才能跑）

```bash
# 服务器上
bash 06_inference.sh experiments/merged_v1_<时间戳>
```

**这步会**：
1. 跑 `run_inference.py`（**程文博版**，含 per-class 动态阈值搜索）→ 生成 JSON
2. 跑 `evaluate.py`（**程文博版**，接受 per-class 阈值）→ 算指标
3. 把指标打印出来
4. **GT 缺失时自动回退**到 baseline 全局阈值

**成功标志**：
```
[INFER] Mask mAP / AP50 / Pearson r / Distance MAPE:
  Mask mAP  (IoU 0.50:0.95)  : 0.5234
  Mask AP50 (IoU = 0.50)     : 0.7891
  Pearson r (alignment)      : 0.6123
  Distance MAPE (Relative)   : 23.45 %
```

---

## 故障应急

### 训练中断 / 早停
- 看 `experiments/<exp>/train.log` 最后 30 行
- 99% 是 tripwire（FATAL）触发：`val_loss_energy_mask` 持续超阈值 / RPN 漂移
- 解决：调小 `TRAIN_FRAMES_PER_EPOCH` 重新跑

### OOM
- 改 `train.py` 顶部的 `TRAIN_FRAMES_PER_EPOCH` 从 15000 → 8000
- 改 `batch_size` 没用（自动检测锁了 64）

### 推理时 GPU 不见
- `nvidia-smi` 看下，可能被别人抢了
- 如果多人共用服务器，加 `--batch_size 16` 让单次占用小一点

### JSON 输出为空
- `score_thr=0.05` 还过滤掉所有检测 → 模型没收敛
- 跑 `bash 06_inference.sh` 前用 `--num_seqs 2` 限制到 2 个 sequence 先验证

### `bash: conda: command not found`
- 在 `.bashrc` 加上 `source /opt/conda/etc/profile.d/conda.sh`
- 或者每条命令前手动 `source`

---

## 全部完成后

- 把 `eval_summary.txt` 截图发给我
- 把 `experiments/<exp>/` 整个目录 `tar` 下来，scp 回本机存档
- 服务器上 `bash` 卸载：`conda env remove -n dcase2026`

---

## 上交报告需要哪些东西

1. **指标截图**：`eval_summary.txt` 的 Mask mAP / Pearson r / Distance MAPE
2. **训练曲线**：`training_loss.png`
3. **模型架构说明**：3 段，分别说明徐莘宁 / 薛逸龙 / 程文博的改进
4. **Ablation 实验**（建议）：
   - baseline 0.46 → +徐莘宁 → +薛逸龙 → +程文博 → 全部融合
   - 至少跑 2 个对比（baseline vs 全栈）
5. **代码仓库**：`/Users/bob/Desktop/merged/` 整个目录

---

## 联系

执行中遇到问题，把 **最后 30-50 行日志** 直接发回来，我帮你定位。
