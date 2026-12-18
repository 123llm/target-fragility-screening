# S5 数据与地理泄漏审计（2026-10-13）

> 所有数字来自 `results/S5/geo_audit.json`（`scripts/s5_geo_audit.py`，对 `datasets/` 只读），以及本文注明的 anyfetch 抓取原文。未运行的项一律写「未验证」。

## 1. RSVQA-LR（全部 772 张 GeoTIFF 逐张读取）

| 检查项 | 实测 |
|---|---|
| EPSG（GeoKey 3072 ProjectedCSType） | **3857**：772/772；GeoAscii 为 `WGS 84 / Pseudo-Mercator` |
| JSON `upperleft_map_x` == GeoTIFF 左边界 | 违例 **0**/772 |
| JSON `upperleft_map_y` == GeoTIFF **下边界** | 违例 **0**/772（S1 只核了 572 张 train，现在覆盖全部） |
| 投影像素间隔 | 15.84–16.85 m（EPSG:3857） |
| 换算到地面的像素间隔（× cos φ） | **9.88–10.11 m**，与 Sentinel-2 的 10 m 一致。JSON 中的 `10m` 是**地面**分辨率，不是投影步长 |
| Sentinel-2 tile | **8 个**：31UET 159、31UFT/31UFU/31UGT/31UGU/32ULE 各 100、31UFV 58、31UGS 55 |
| 地理范围 | 北纬 50.74–53.51°，东经 3.39–7.20°（荷兰/比利时一带） |
| 原划分正面积交叠 pair | train–val **12**、train–test **5**、val–test **4**（与 S1 一致） |

### 1.1 缓冲半径扫描
冲突图的边定义为两个 footprint 的地面间隙 ≤ r；重叠或相接时间隙记为 0。

| r (km) | 连通分量 | 最大分量（占比） | ≥5 张的分量 | C 规模（规则） | C–E 最小间隙 (km) | C 覆盖 tile 数 |
|---|---|---|---|---|---|---|
| 0 | 389 | 44 (5.7%) | 30 | 118 | 0.0 | 8 |
| 0.5 | 309 | 99 (12.8%) | 29 | 116 | 0.78 | 7 |
| 1 | 302 | 99 (12.8%) | 27 | 162 | 1.30 | 7 |
| 2 | 290 | 99 (12.8%) | 28 | 116 | 2.06 | 7 |
| **5** | **110** | **189 (24.5%)** | **21** | **118** | **5.07** | **5** |
| 10 | 10 | 743 (96.2%) | 4 | 不可行 | — | — |

**冻结**：冻结规则在运行前已写入脚本 docstring，即取满足「最大分量 ≤ 50% 且能用完整分量凑出 15–25% 的 C」的最大 r。据此 r\* = **5 km**，**C = 118 张，E = 654 张**，C 与 E 之间的最小地面间隙为 5.07 km。
- 文件：`data_derived/splits/S5_rsvqa_lr.json`（只读），sha256 `9f8ad4289f0b5bfff01f8004c2cc62e3d6d1b0ef75607b9a7bea7ae2583f09f4`。
- 题型保留：C 与 E 的题型占比几乎相同（comp 0.407/0.394，count 0.293/0.299，presence 0.291/0.297，rural_urban 0.010/0.010）。
- 局限：C 只覆盖 5 个 tile。r=10 km 时几乎所有图连成一片，说明这片区域本身是空间连续的。

## 2. EarthVQA（无逐图坐标）

- 发布文件中**没有任何逐图地理坐标**，S1 已核实。
- 数据作者的原文（anyfetch 抓取）：
  - LoveDA（arXiv:2110.08733 v6，NeurIPS 2021 D&B）："the training, validation, and test sets were split so that they were spatially independent"；"each area is covered by 1024×1024 images, without overlap"。
  - EarthVQA（arXiv:2312.12222，AAAI 2024）："Following the balanced division (Wang et al. 2021), train set includes 2522 images …, val set includes 1669 images"。
- 因此 **Train（白化估计）与 Val（评测）在区县级别空间独立**，依据是数据作者的声明，本项目**无法独立核实**。
- 城乡标签可以恢复：EarthVQA 原文 "Each urban image has 42 QAs and each rural image has 29 QAs"。实测 Val 中每图题数只有 29（992 张）和 42（677 张）两种，与 Rural/Urban 答案逐图完全一致（E：29↔Rural 643 张，42↔Urban 426 张）。
- Val 的图像 id 范围是 2522–4190。同一区县内相邻图块之间可能存在空间自相关，而逐图 bootstrap 无法处理这一点，因此新增一项**敏感性分析**（见 DECISIONS F2）。

## 3. RSVQA-HR（只有元数据，影像未下载）

- 共 10,561 张 active 图。传感器只有一种（ULTRACAM_EAGLE_FALCON），分辨率只有一种（0.1524 m），S1 已实测。
- 用左上角坐标做单链接聚类。坐标假定为 EPSG:3857，**未验证**（影像未下载）：

| 链接阈值 | 聚类数 | ≥100 张的聚类 | 最大几个聚类的规模 |
|---|---|---|---|
| 1 km | 35 | 7 | 7484, 1056, 153, 151, 150, 141, 104 |
| 5 km | 19 | 7 | 7617, 1056(test_phili), 804, 272, 149, 141, 104 |
| 10 km | 11 | 4 | 8048, 1056, 967, 104 |
| 25 km | 3 | 3 | 9401, 1056, 104 |

- 结论：同一传感器内确实存在若干分离的聚类，但都在美国东北部。最大聚类占 70% 以上，test_phili（费城）是唯一明显独立的区域。**不足以构成多个独立地理组的主检验。**

## 4. LHRS-Bench
- `imgs_png/` 按 magic bytes 统计：png 89、jpeg 19，与 S1 一致。无地理标签。

## 5. 跨数据集
EarthVQA（中国南京/常州/武汉，0.3 m，WorldView-3/Google Earth）与 RSVQA-LR（荷兰/比利时，10 m，Sentinel-2）同时在国家、传感器、分辨率和题目分布四个方面不同。**任何跨数据集差异都不能归因于地理。**

## 6. 未验证
- RSVQA-HR 影像是否带 GeoTIFF、逐图 footprint、问答统计：未下载，**未验证**。
- EarthVQA 的区县级空间独立：只有作者声明，**无法核实**。
- EarthVQA 中 13 张新增样本（6000 − 5987）落在哪个划分：**未验证**。
