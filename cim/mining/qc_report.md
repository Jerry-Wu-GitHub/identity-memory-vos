# AMG 竞争候选挖掘：质量检查报告 v1（15 valid）

时间：H1–H2（2026-12-10）。执行：实验员C。数据：homework 15 valid，首帧 1080p/4K。
产物：`mining/out/competitors/*.json`（20 个 target、163 个竞争者），`out/viz/*.png` 人工查看面板。

## 1. 参数与规则

- SAM2.1-Large（零样本权重 `sam2.1_hiera_large.pt`；官方微调权重下载中，mask 本身与权重无关）。
- AMG：`points_per_side=32, pred_iou_thresh=0.8, stability_score_thresh=0.9, crop_n_layers=0`。
- 过滤：`iou_target<0.1`，`area_ratio∈[0.25,4]`，按目标锚点余弦 sim 取 top-8，IoU>0.85 去重。
- 多目标视频其他实例首帧 GT 必然入池（source=gt_instance），不读逐帧 GT。
- 嵌入与 A 端 `_cim_raw_hw` 完全同源：`forward_image → _prepare_backbone_features → vision_feats[-1]`（1/16 分辨率 64×64，不加 no_mem_embed），masked mean + L2。

## 2. 统计（15 视频 / 20 target / 163 candidates）

| 指标 | 值 |
|---|---|
| 每视频 AMG 提案数（中位数） | 46.5（18–90） |
| 每 target 竞争者数（中位数） | 8（5–10）；GT 实例额外 +1~2 |
| top-1 sim 均值 | 0.719（0.476–0.927） |
| top-8 sim 均值 | 0.544 |
| 目标面积占比 | 0.04%–8.9%，其中 12/20 <3%（small） |

自检：`check_cache.py` → 163/163 通过（PNG/RLE 一致、IoU/面积比/sim 复算误差 <1e-3）。

## 3. 人工查看结论（5 个拥挤场景）

查看面板：`out/viz/{2smf7uq9,c8lutf29,msinig6m,q0sizv6m,lcgc29va}.png`（另有 8jsm23a7）。

- **msinig6m（考拉帽人群，3 目标）**：top-8 全部为其他考拉玩偶/人物身上的考拉，含 2 个 GT 实例；同一干扰物在不同目标下均入池，符合"竞争证据"预期。最佳。
- **2smf7uq9（火烈鸟群）**：8 个候选全部是其他火烈鸟，覆盖前后景、不同尺度，适合 ID-switch 场景。
- **q0sizv6m（豚鼠群，2 目标）**：GT 实例 + AMG 其他豚鼠，质量高。
- **c8lutf29（斗牛）**：唯一公牛是目标；top-1 是背景红衣人（sim 0.758），其余为观众。单目标场景下"同类物"少，AMG 候选退化为"非目标负样本"，仍可用于抑制背景误检，但不能靠 sim 门限识别同类。
- **lcgc29va（车站人流）**：目标是 0.04% 极小目标，候选为远近行人，尺度跨度大；小目标 AMG 提案数多但同类（目标类）覆盖不稳定。
- **8jsm23a7（麻将+手）**：目标为小麻将牌，候选覆盖其他牌与手部区域；对"相似牌面"覆盖尚可，但手指/桌布偶有混入。

## 4. 风险与建议（给 A/B）

1. **sim 门限只在拥挤场景可用**：单目标/非同类场景 top-8 会含背景（人的 sim 可到 0.75）。建议 A 采用层级：GT 其他实例 always-on；AMG 候选只在 `n_gt>=1` 或多同类场景启用，或对 sim 设更高门限（如 >0.6 且要求候选间互相一致 ≥2 帧）。
2. **低分辨率池化的语义分辨力有限**（1/16 特征 64×64）：对极小目标/细粒度相似物（麻将花色）不够；如需提升，可加 1/8 或 DINO 特征做二次排序（不改变 A 端接口）。
3. **AMG 对极小/远景目标召回不足**（车站）；对 S1 train 子集，建议 B 的"同类提案数"过滤使用 `crowding.n_candidates` 与 `sim_top1` 的组合，而不是单看 AMG 数量。
4. 首帧目标 mask 面积与 meta 一致（15/15 校验通过）。

## 5. 复现

```bash
/tmp/venv-cim/bin/python cim/mining/amg_cache.py --videos <ids...>
/tmp/venv-cim/bin/python cim/mining/check_cache.py
/tmp/venv-cim/bin/python cim/viz/first_frame_panel.py
```

缓存包（15 valid, v1）：file-transfer id `b4DCNrAGrLhuOwq0`；可视化包：`NYFfgzOWW1v5wtUp`。

## 6. dev60 / 灾难视频的补充观察（23:xx 更新）

- dev60：60 视频 / 72 target，AMG 提案中位数 30.5（5–153），候选数中位 8，top1 sim 中位 0.718。
- **f415f9ad（兔群，目标丢失型）**：目标是小白兔（面积 0.24%），top-8 覆盖笼中其他兔子（图 `out/viz/f415f9ad_obj1.png`），是 AMG 挖掘的理想场景；sim 0.38–0.61。
- **36cc4055（越野摩托群，灾难失败）**：目标仅 212 px（0.04%），32×32 网格密度的 AMG 只产生 2 个通过过滤的候选，且 sim 0.22–0.29（基本是背景/路面）。该视频 CIM 的收益来自 redetect 门控，不是 AMG。
  - 结论：对极小目标，`points_per_side=32` 不够；需要 `crop_n_layers≥1` 或 ROI 放大后重跑 AMG（列为改进项，需要 A 决定是否改变固定参数）。
- 旧 RCMS-dev 代码上，AMG 竞争者只改变 s_neg/restore 标志，5 个灾难视频的最终 mask 逐帧完全一致（详见 `ablation_amg.md`）；AMG 的潜在增量应通过 redetect 门控体现，需要 A 新版代码上的 dev60 A/B 验证。
