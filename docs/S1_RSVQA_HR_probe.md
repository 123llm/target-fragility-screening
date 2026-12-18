# RSVQA-HR 可达性与地理对照可行性（S1 实测）

> 状态：**初步探测完成，正式 EDA 留待 S5**。本文件只记录 S1 期间实测到的事实与由此产生的方向性结论。
> 所有数字均为本机实测，命令与文件路径见各节。未实测项一律标注 `未验证`。

## 1. 来源与许可（已核验）

- 官方项目页 `https://rsvqa.sylvainlobry.com/`（HTTP 200，实测可达）。
- RSVQA-HR 官方下载源为 **Zenodo record 6344367**：标题 `Remote Sensing VQA - High Resolution (RSVQA HR)`，DOI `10.5281/zenodo.6344367`，版本 1.0，发布日期 2022-03-10，许可 **CC-BY-4.0**（`access_right: open`）。
- 对比：RSVQA-LR = Zenodo 6344334（0.14 GB）；RSVQAxBEN = Zenodo 5084904（26.67 GB，**超出本文需要，未下载**）。

### 网络可达性实测（重要）
| 目标 | 结果 |
|---|---|
| `huggingface.co` | **不可达**，IPv4 与 IPv6 均超时（10 s） |
| `hf-mirror.com` | 可达（HTTP 200，可正常拉取文件） |
| `zenodo.org` | **本地 DNS 投毒**：`getent hosts zenodo.org` 返回空；公共 DNS（alidns/cloudflare）可解析出真实 IP `188.184.98.114`，用 `curl --resolve` 可正常访问 |
| `github.com` / `arxiv.org` / `pypi.org` | 可达 |
| `modelscope.cn` | 可达 |

**结论**：本项目后续任何 HF 下载必须设 `HF_ENDPOINT=https://hf-mirror.com`；任何 Zenodo 下载必须解析真实 IP 后用 `curl --resolve`（或写 `/etc/hosts`）。

### RSVQA-HR 完整文件清单（实测，共 17 个文件 / 13.46 GB）

| 文件 | 大小 |
|---|---|
| `Images.tar` | 12907.5 MB |
| `USGSquestions.json` | 207.5 MB |
| `USGS_split_train_questions.json` | 132.0 MB |
| `USGSanswers.json` | 123.0 MB |
| `USGS_split_train_answers.json` | 82.4 MB |
| `USGS_split_test_questions.json` | 66.3 MB |
| `USGS_split_test_phili_questions.json` | 50.9 MB |
| `USGS_split_test_answers.json` | 48.8 MB |
| `USGS_split_val_questions.json` | 43.6 MB |
| `USGS_split_test_phili_answers.json` | 42.4 MB |
| `USGS_split_val_answers.json` | 35.4 MB |
| `USGSpeople.json` | 16.2 MB |
| `USGSimages.json` | 11.2 MB |
| `USGS_split_train_images.json` | 6.7 MB |
| `USGS_split_test_images.json` | 2.6 MB |
| `USGS_split_test_phili_images.json` | 1.5 MB |
| `USGS_split_val_images.json` | 1.4 MB |

已下载的仅有**元数据**（6 个 JSON，共约 40 MB，存放于 `data_derived/cache/rsvqa_hr_probe/`）。**`Images.tar`（12.9 GB 影像）与问答 JSON 尚未下载。**

## 2. 元数据 schema（实测）

三个 split 的 `*_images.json` 与 `USGSimages.json` 顶层结构均为 `{"images": [ ... ]}`，单条字段**逐字**为：

```
id, date_added, original_name, sensor, upperleft_map_x, upperleft_map_y,
res_x, res_y, people_id, type, questions_ids, active
```

`USGSimages.json` 含 **10,659** 条（`id` 范围 0–10658）。

## 3. 关键实测结果（F 方向的 go/no-go 证据）

### 3.1 各 split 的 active 计数（实测）

| split | total | active | inactive（字段为 null） |
|---|---|---|---|
| train | 10659 | **6251** | 4408 |
| val | 10659 | **1028** | 9631 |
| test | 10659 | **2226** | 8433 |
| test_phili | 10659 | **1056** | 9603 |

- 四个 split 的 active 图像 **id 完全不相交**（并集 10,561 = 各自之和 10,561）。
- 与 RSVQA-LR 的结构陷阱同源：三个 split 文件都各自含全部 10,659 个 id，**只有本 split 的 `active=true` 条目带完整字段**，`active=false` 条目的 `sensor`/`res_x`/`upperleft_map_*`/`people_id` 等**全部为 null**。必须按 id 合并后才能得到完整记录。

### 3.2 「区域」标签不存在 —— **否定性关键发现**

`USGSpeople.json` 实测：`{"people": [ ... ]}`，**只有 1 条记录**：

```
id=0, login="AutoDB", name="Automatic DB creation", email="", images=[10659 个 id]
```

因此 `people_id` 恒为 0 或 null，**它不是地理区域标签，只是数据集自动生成时的单一用户占位**。

### 3.3 传感器与分辨率：全域单一，无对照

| split | sensor 取值数 | res_x 取值数 | 实测 sensor | 实测 res |
|---|---|---|---|---|
| train (active) | 1 | 1 | `ULTRACAM_EAGLE_FALCON` | `.1524m` |
| val (active) | 1 | 1 | `ULTRACAM_EAGLE_FALCON` | `.1524m` |
| test (active) | 1 | 1 | `ULTRACAM_EAGLE_FALCON` | `.1524m` |
| test_phili (active) | 1 | 1 | `ULTRACAM_EAGLE_FALCON` | `.1524m` |

`type` 亦恒为 `RGB`。**整个 RSVQA-HR 只有单一传感器、单一地面分辨率（0.1524 m）。**

### 3.4 地理范围（EPSG:3857 坐标反算 WGS84，实测）

| split | lon 范围 | lat 范围 |
|---|---|---|
| train (active) | [-74.222, -70.247] | [40.572, 43.656] |
| val (active) | [-73.997, -72.331] | [40.693, 41.126] |
| test (active) | [-74.006, -72.635] | [40.702, 40.952] |
| test_phili (active) | [-75.186, -75.141] | [39.915, 39.963] |

全部落在**美国东北部**（约 345 km × 415 km 的范围）。`test_phili` 单独位于费城附近，与其余三者不交叠。

split 之间 bbox 粗判交叠（**仅为包围盒层面，非逐图 footprint，正式结论留待 S5**）：

| 对比 | bbox 交叠 |
|---|---|
| train vs val | 交叠（dx=185525, dy=63839） |
| train vs test | 交叠（dx=152669, dy=36701） |
| val vs test | 交叠（dx=151665, dy=36701） |
| train/test/val vs test_phili | 不交叠 |

## 4. 由此得出的方向性结论（待 S5 正式确认）

**F 方向（遥感地理外观异质性作为独立验证条件）在 RSVQA-HR 上无法成立为主结论。** 依据：

1. **没有可核实的地理区域标签。** 元数据里唯一的候选 `people_id` 实测是单一自动生成用户（`AutoDB`），不是区域。地理信息**只能**从 `upperleft_map_x/y` 反算，而这只是每张图的左上角坐标，不是行政/生态区域划分。
2. **无法构造"同语义跨地理对照"。** 要构成对照，需要同一语义内容（如同类地物、同类问题）在若干独立地理区域各有足够样本；这里全域是**单一传感器、单一分辨率、单一大片连续区域**（美东北），且各 split 的包围盒互相交叠，区域间差异与"同一片区域的相邻街区差异"不可区分。
3. **传感器/分辨率混淆被排除的同时，地理对照也随之消失。** 全域单一传感器确实消掉了传感器混淆，但也意味着**没有第二个传感器/分辨率可做对照**，LR→HR 迁移又会同时改变国家、传感器与分辨率三者，不可归因于地理。
4. 因此按用户提示词第 2、3 节的规定，F 应**降级为探索性分析**，或在 S5 明确标记 `REVISE`。

## 5. 尚待 S5 完成的核验（本次未做，明确标为未验证）

- 逐图 footprint 级别的地理交叠计算（需要下载 `Images.tar` 12.9 GB 或至少确认影像是否自带 GeoTIFF 标签；**`Images.tar` 尚未下载，其影像是否含 GeoTIFF 地理标签 `未验证`**）。
- `USGS_split_test_phili_*` 是否为独立地理测试集、其余 split 是否地理不重叠——**未验证**。
- 问答 JSON 的题目数、答案空间、每图题数——**未验证**（相关 JSON 未下载）。
- RSVQA-HR 影像与 RSVQA-LR 影像是否存在地理重叠——**未验证**。

## 6. 磁盘影响

- 已占用约 40 MB（元数据）。若 S5 决定下载 `Images.tar`（12.9 GB）+ 问答 JSON（约 0.9 GB），需约 14 GB；`/` 当前剩余 811 GB，**空间充足**。
- 下载须遵守：只写入 `datasets/` 下**明确的新子目录**，不覆盖现有五套数据集。
