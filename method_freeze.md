# CIM gate2 方法说明（当前版本）

> 本文件记录当前提交使用的方法版本（gate2）、参数、代码位置与复现命令。任何后续改动都必须新建版本号，不得覆盖本配置。

## 1. 版本与代码

- 版本：**CIM gate2**（2026-12-11 02:08 打包）
- 代码包：`lan/cim_code_20261211.tar.gz`（523 KB）
  - SHA256：`4d23589138612ea809f2dc9c6b48195eab8bd4d1ad087bb63367d31d17ee2032`
- 解包内容：`src/`（SAM2 + RCMS + CIM 源码）、`run_batch.py`、`eval_set.py`、`apply_presence_gate.py`
- 安装：`pip install -e src`；运行脚本会把 `src` 加入 `sys.path`（如未加入，设置 `PYTHONPATH=$PWD/src`）。

## 2. 模型与推理配置

| 项目 | 值 |
|---|---|
| train 评测模型 | 零样本 `sam2.1_hiera_large.pt`（`/mnt/workspace/models/sam2/`） |
| valid 模型 | 官方 `sam2.1_hiera_l_MOSEv2_mss_lvt16.pt`（SHA256 `03fb442d...`） |
| valid config | `configs/sam2.1/sam2.1_hiera_l_rcms_mqf_mss_lvt.yaml` |
| 关键配置 | `num_maskmem=7`；MSS sigmoid scale/bias = 7.5/−4；`num_prev_frames_to_promote=4`；`low_quality_threshold=0.6` |
| dtype | FP16 autocast |
| 确定性 | `torch.use_deterministic_algorithms(True)`、cuDNN deterministic、`CUBLAS_WORKSPACE_CONFIG=:4096:8` |
| 输入/输出 | 1024×1024；首帧 GT mask；非重叠约束；logits>0 |

## 3. CIM 默认参数（gate2）

| 参数 | 值 | 说明 |
|---|---|---|
| `cim_enabled` | True | 启用原型/竞争计算 |
| `cim_readout_enabled` | **False** | 逐帧多候选改选默认关闭（消融显示有害） |
| `cim_redetect_enabled` | True | 开启局部恢复 |
| `cim_redetect_stride` | 2 | 每 2 帧检查一次 |
| `cim_redetect_max` | 20 | 每目标最多触发次数 |
| `cim_redetect_radius` | 8 | 运动窗口半径（64×64 特征格） |
| `cim_redetect_tau_low` | 0.10 | 触发阈值（默认 map 证据低） |
| `cim_redetect_tau_gap` | 0.25 | 峰-默认证据差触发阈值 |
| `cim_switch_margin` | 0.15 | 相对默认综合分的最小切换增益 |
| `cim_lambda_pos` / `cim_lambda_neg` | 0.3 / 0.5 | 正/负证据权重 |
| `cim_tau_restore` | 0.15 | 默认正负 margin 足够大时回退 |
| `cim_readout_margin` | 0.05 | readout 增益阈值（readout 关闭时无效） |
| `cim_neg_topk` / `cim_neg_max` | 8 / 16 | 首帧网格负原型数量 / 负库上限 |
| `cim_use_anchors` | True | anchors 参与正相似度；本版对结果无影响 |

### 内置门控（`_cim_redetect`）

1. 空默认（默认 mask 为空）：`object_score > −0.6`；
2. 非空默认：`map_default ≥ 0.30`；
3. 候选：`p0_sim ≥ 0.55`；
4. 候选：`neg_sim ≤ 0.60`（空默认豁免）；
5. 面积比（相对上一帧）：`[0.5, 2.0]`；
6. 峰到运动预测点距离：`≤ 8` 特征格；
7. 综合分增益：`> 0.15`。

> 以上阈值在 dev60 上调参，test60b/rand200 只做独立评估。**未使用** AMG 竞争候选、presence 输出门控、自适应 mask 降采样（见负结果）。

## 4. 运行命令

### 4.1 train 评测（零样本 L）

```bash
python run_batch.py \
  --cfg configs/sam2.1/sam2.1_hiera_l.yaml \
  --ckpt /path/sam2.1_hiera_large.pt \
  --video_dir <JPEGImages> --ann_dir <Annotations> \
  --out_dir <out> --video_list <videos.json> --dtype fp16 \
  --cim 1 --redetect 1 --readout 0
```

### 4.2 valid 433（官方 Large + RCMS）

```bash
python run_batch.py \
  --cfg configs/sam2.1/sam2.1_hiera_l_rcms_mqf_mss_lvt.yaml \
  --ckpt /path/sam2.1_hiera_l_MOSEv2_mss_lvt16.pt \
  --video_dir <valid JPEGImages> --ann_dir <valid Annotations> \
  --out_dir <valid_out> --video_list <valid_videos.json> --dtype fp16 \
  --cim 0   # o0 baseline
# o1: --cim 1 --redetect 1 --readout 0
```

### 4.3 评测

```bash
python eval_set.py --pred <out> --ann <Annotations> \
  --videos <videos.json> --out <csv> --workers 5
```

## 5. 消融定义

| 名称 | 命令 | 结果（dev60 J&F） |
|---|---|---:|
| B0 | `--cim 0` | 58.430 |
| 逐帧竞争读出 | `--cim 1 --redetect 0 --readout 1` | 58.395 |
| 宽松门控 + 恢复（gate1） | `--switch_margin 0.05 --tau_low 0.55 --tau_gap 0.05` | 58.583 |
| **gate2（最终）** | 默认 | **58.706** |
| gate2 − 负原型 | `--neg_topk 0` | 58.429（全部切换被拒） |
| gate2 − anchors | `--anchors 0` | 58.706（逐项一致） |

## 6. 正式外部评测（B 的 S1/S2 dev）

| 子集 | B0 J&F | CIM J&F | Δ | 胜负 |
|---|---:|---:|---:|---|
| S1 crowded dev（89） | 51.02 | 50.24 | −0.78 | 8/19 |
| S2 reappear dev（100） | 72.09 | 72.02 | −0.08 | 1/1 |

- 结论：**默认全量开启会在广泛拥挤子集上净回退**；CIM 只适合“基线已灾难性丢失”的按需恢复（条件分析：基线 J&F<10% 的 33 视频平均 +0.48）。
- 权威 CSV：`lan/dev60_results/formal/`。

## 7. 关键结果与文件

- dev60：`lan/dev60_results/dev60/base.csv`、`cim_gate2.csv`
- test60b：`lan/dev60_results/test60b/base.csv`、`cim_gate2.csv`
- rand200：`lan/dev60_results/rand200/base.csv`、`cim_gate2.csv`
- 消融：`lan/dev60_results/ablations/{readout,noneg,noanchor,gate1_loose}.csv`
- 逐视频日志：`<out>/_cim_logs/<vid>.json`（`event=redetect`、`skip_tiny_default` 等；最终 gate2 无 skip_tiny_default）

## 8. 已知限制

- 1/16 特征对小目标身份验证不可靠；rand200 的 26 次切换中 12 次为错误切换。
- 空默认 + 同类干扰场景仍可能幻觉（62c501f8 等）。
- anchors 在本版无实际作用；逐帧 readout 有害，已关闭。
- valid 官方分：纯自推 o0（官方 Large + RCMS）= **54.33**（submission 1099071）；CIM o1 = **53.58**（submission 1099256），比 o0 低 0.75；Force_Best 保留 o0。

## 9. 版本纪律

- 本文档对应 gate2；任何阈值/代码改动必须新建 `gate3+` 并在 dev60、test60b、rand200 三组上重新评估后才可替换。
- 禁止在 valid_o0/o1 运行期间修改共享代码包。
