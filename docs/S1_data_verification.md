# 数据集实测核验（S1，主控亲自复算）

> 本文件记录**主控亲自运行并通过的**核验结果。与子代理审计结论交叉印证；凡主控未亲自复算的项，明确标注 `未验证`。
> 所有操作均为只读，未改动原始数据集。

## 1. EarthVQA

### 1.1 目录结构（实测）
```
EarthVQA/
├── Train/images_png/  (2522)   Train/masks_png/ (2522)
├── Val/images_png/    (1669)   Val/masks_png/   (1669)
├── Test/images_png/   (1809)   ← 无 masks
├── Train_QA.json  Val_QA.json  Test_QA.json
```

### 1.2 QA JSON 实测（全部命中预期）

| split | 图像数 | QA 总数 | 每图 min/max/mean/median |
|---|---|---|---|
| Train | 2522 | **88,166** | 29 / 42 / **34.96** / 29 |
| Val | 1669 | **57,202** | 29 / 42 / **34.27** / 29 |
| Test | 1809 | **63,216** | 20 / 42 / 34.95 / 29 |
| **合计** | 6000 | **208,584** | 与标称 208,593 **差 9 条** |

- 顶层结构：`dict`，键为图像名（如 `275.png`、`rural1_1_1.png`），值为 QA 列表。**是 `图像名 -> QA列表`**。
- 单条 QA 字段**逐字**：`['Type', 'Question', 'Answer']`。
- 单条样例：`{"Type": "Basic Judging", "Question": "Are there any buildings in this scene?", "Answer": "Yes"}`。

### 1.3 Type 分布（逐 split 实测）

| Type | Train | Val | Test |
|---|---|---|---|
| Basic Judging | 17,654 | 11,683 | 12,663 |
| Basic Counting | 17,654 | 11,683 | 12,663 |
| Reasoning-based Judging | 35,414 | 22,468 | 25,385 |
| Comprehensive Analysis | 10,088 | 6,676 | 7,233 |
| Reasoning-based Counting | 2,522 | 1,669 | 1,808 |
| Object Situation Analysis | 4,834 | 3,023 | 3,464 |

### 1.4 Answer 空间（实测粗分类）

| split | Yes/No | 纯数字 | 其余文本 |
|---|---|---|---|
| Train | 50,546 | 2,522 | 35,098 |
| **Val** | **32,482** | 1,669 | 23,051 |
| Test | — | — | 63,216（**全为文本类，因 `Answer` 全为空串**） |

- **Val 的 32,482 条 Yes/No 精确复现**了你提示词第 1 节的记载。
- **确认它不是统一单选题**：存在 Yes/No、纯整数（Basic Counting / Reasoning-based Counting）、以及大量自由文本（Comprehensive Analysis、Object Situation Analysis、部分 Reasoning-based Judging）。

### 1.5 Test split 无答案（实测证据）
`Test_QA.json` 单条样本的**全部字段**逐字为：
```
{"Type": "Basic Judging", "Question": "Are there any buildings in this scene?", "Answer": ""}
```
即字段名与 Train/Val 相同，但 **`Answer` 为空字符串**。实测 Test 的 63,216 条 `Answer` **全部落入"文本类"**（因为空串不匹配 Yes/No 或数字规则），**无一条有真实答案**。

> ⚠️ **对 S6/S9 的直接影响**：Test 不能用 `Answer` 存在性来判定"有无答案"，必须用**空串判定**。且 Test 的字段名与有答案 split 完全相同，误用会静默地把空串当成合法答案——这是一个**静默失败风险**，必须在解析器中加断言。

### 1.6 未验证项
- 图像文件的实际格式分布（magic bytes）与尺寸分布：**未验证**（子代理审计中，主控未复算）。
- `masks_png` 的用途与内容：**未验证**。
- 是否存在跨 split 重复图像：**未验证**。
- 地理元数据：**未验证**（待子代理结论）。

## 2. RSVQA-LR（主控亲自完整复算）

### 2.1 split 结构与 772 条合并逻辑（实测）

| split | image JSON 总条目 | `active=true` | `active=false` |
|---|---|---|---|
| train | 772 | **572** | 200 |
| val | 772 | **100** | 672 |
| test | 772 | **100** | 672 |
| **并集** | — | **772** | — |

- 与既有认知一致：**每个 split 的 JSON 都含全部 772 个 id，只有本 split 的 `active=true` 条目带完整字段**，其余为 null。必须按 id 合并三 split 才得到 772 条完整记录。
- **三 split active 且完全不相交**（572+100+100 = 772，并集恰为 772）。

### 2.2 单条字段（逐字）
```
['active', 'date_added', 'id', 'original_name', 'people_id',
 'questions_ids', 'res_x', 'res_y', 'sensor', 'type', 'upperleft_map_x', 'upperleft_map_y']
```
样例：
```json
{"id": 0, "original_name": "S2B_MSIL1C_20181010T104019_N0206_R008_T31UGS_20181010T161145_1024-2560.tif",
 "sensor": "S2", "upperleft_map_x": 663601.4384423415, "upperleft_map_y": 6650583.5827256255,
 "res_x": "10m", "res_y": "10m", "people_id": 0, "type": "RGB", "active": true}
```

### 2.3 GeoTIFF 地理标签（逐张实测，全部 772 张）

- **772 张 `.tif` 全部含 GeoTIFF 地理标签，无一张缺失。**
- 图像尺寸全部为 **256 × 256**。
- GeoKeyDirectoryTag(34735) 实测前若干值：`[1, 1, 0, 7, 1024, 0, 1, 1, 1025, 0, 1, 1, 1026, 34737, 25, 0, 2049, 34737, 7, 25]`（1024=GTModelType=1 投影坐标系；1025=GTRasterType=1；2049=GeographicType/ProjectedCSType 走 ASCII 参数）。

### 2.4 陷阱 (a)：JSON 与 GeoTIFF 的坐标关系（**实测 572/572 全部命中**）

| 断言 | 实测结果 |
|---|---|
| JSON `upperleft_map_x` == GeoTIFF **左边界** | **572 / 572 一致** |
| JSON `upperleft_map_y` == GeoTIFF **下边界**（**而非上边界**） | **572 / 572 一致** |

具体数值证据（train 前 3 条）：

| 图 id | JSON x | GeoTIFF left | JSON y | GeoTIFF top | GeoTIFF bottom |
|---|---|---|---|---|---|
| 0 | 663601.44 | 663601.44 | 6650583.58 | 6654639.04 | **6650583.58** |
| 1 | 663601.44 | 663601.44 | 6646528.13 | 6650583.58 | **6646528.13** |
| 2 | 683878.71 | 683878.71 | 6670860.85 | 6674916.30 | **6670860.85** |

> **`upperleft_map_y` 字段名有误导性：它的值是下边界（y 最小值），不是上边界。** 命名与语义相反，极易在计算 footprint 时出错。S6 必须加此断言。

### 2.5 陷阱 (b)：像素间隔 vs JSON `res_x`（**实测明显不一致**）

| 来源 | 值 |
|---|---|
| GeoTIFF `ModelPixelScale` sx | **15.8416 ~ 16.8507**（EPSG:3857 投影米） |
| GeoTIFF `ModelPixelScale` sy | **15.8416 ~ 16.8507** |
| JSON `res_x` | **`'10m'`（全部 572 条同一值）** |
| JSON `res_y` | **`'10m'`（全部 572 条同一值）** |

**结论：JSON 的 `res_x='10m'` 不是 EPSG:3857 坐标系中的实际像素步长。** 实际步长约 15.84–16.85 投影米，差异源于 Sentinel-2 原生 10 m 地面分辨率在 Web Mercator 投影下随纬度产生的尺度拉伸。**任何用 `res_x` 计算距离量纲或缓冲半径的代码都会系统性低估约 1.6–1.7 倍。**

### 2.6 原划分地理交叠（**实测 12 / 5 / 4 完全复现**）

交叠判定算法：由 GeoTIFF 求每图 EPSG:3857 轴对齐 footprint，两矩形求交面积 > 0 即计为交叠 pair。

| 对比 | 实测正面积交叠 pair 数 | 期望 |
|---|---|---|
| **train–val** | **12** | 12 ✓ |
| **train–test** | **5** | 5 ✓ |
| **val–test** | **4** | 4 ✓ |

**这不是边界擦边，而是实质重叠。** 部分 pair 的交叠比例：

| pair | 交叠占较小图面积 |
|---|---|
| train 图689 × val 图509 | **52.07%** |
| train 图365 × test 图257 | **57.08%** |
| val 图569 × test 图328 | 36.47% |
| train 图740 × val 图528 | 35.57% |
| train 图749 × val 图546 | 32.96% |
| train 图620 × val 图507 | 28.40% |
| train 图714 × val 图528 | 26.01% |
| val 图506 × test 图290 | 12.46% |
| val 图530 × test 图328 | 11.32% |
| 其余（train–val 4 对、train–test 4 对、val–test 2 对） | 1.20% ~ 24.38% |

> **结论：原 RSVQA-LR 划分不能被称为严格地理不重叠。** 且交叠不止在 train–val 之间，**val–test 也交叠 4 对**——这意味着连"用 val 调参、test 评测"都可能泄漏。S5/S6 必须重新划分并冻结，且缓冲区必须基于**实测投影米**（§2.5）而非 JSON 的 `res_x`。

### 2.7 未验证项
- Sentinel-2 tile 数量（你记载为 8 个，非 9 个）：**主控未复算**（可从 `original_name` 中的 `T31UGS` 类字段提取，留待 S5）。
- QA JSON 的题目数、答案空间、每图题数：**未验证**。
- 是否有国家/地区标签：**未验证**。

## 3. LHRS-Bench（主控亲自复算）

- 目录：`imgs_jpg/`（108 文件）、`imgs_png/`（108 文件）、`qa.json`（259,441 B）。
- `imgs_jpg` 与 `imgs_png` 的**文件名 108 个完全一一对应**。

### 3.1 格式陷阱（**19 个精确复现**）

`imgs_png/` 共 108 个文件，**扩展名全部是大写 `.PNG`**。按 magic bytes 实测：

| 项 | 结果 |
|---|---|
| 扩展名 `.PNG` 但实际是 **JPEG** | **19 个**：`082 083 084 086 087 089 090 091 092 095 096 099 100 101 102 104 105 106 107`（均为 `.PNG` 后缀） |
| magic bytes | 全部为 `ffd8ffe000104a46...`（标准 JPEG SOI + APP0 JFIF） |
| magic 无法识别的文件 | **0 个** |
| **PIL 解码验证** | **19 / 19 全部可正常解码** |

> **结论：这是「扩展名与实际内容不符」，不是「文件损坏」。** 加载时必须按文件头/解码器识别格式，不得凭扩展名切分，也不得改写原件。

### 3.2 题目规模（**108 图 / 690 题精确复现**）

`qa.json` 顶层为 `dict`，键为 `['img_num', 'qa_num', 'qtype', 'data']`：

| 字段 | 声明值 | 实测值 |
|---|---|---|
| `img_num` | 108 | **108**（`data` 长度） |
| `qa_num` | 690 | **690**（`sum(len(x['qa_pairs']))`） |

- 每图题数 min/max/mean = **3 / 9 / 6.39**。
- `data` 单图字段**逐字**：`['filename', 'qa_pairs']`；单条 QA 字段**逐字**：`['answer', 'choices', 'question', 'type']`。
- `qa_pairs` 内**无** `img_id` 之类字段——图像归属只能靠外层 `filename`。

### 3.3 答案与选项格式（S6 解析器必须容忍）

| 项 | 实测 |
|---|---|
| `answer` 取值 | `'B.' 218`、`'A.' 213`、`'C.' 149`、`'D.' 110` |
| **格式** | **字母 + 英文句点**（如 `"C."`），**不是裸字母** |
| 选项数分布 | 4 选项 **480** 题、2 选项 **158** 题、3 选项 **52** 题（**变长**） |

> **解析器要求**：必须容忍句点、容忍 2–4 变长选项。你提示词第 4 节要求「LHRS 选项字母按固定规则提取」——该固定规则必须显式处理句点与变长。

### 3.4 `qtype` 分布（顶层声明的题型计数）

`{'1 identity': 634, '2 color': 113, '3 orientation': 39, '4 shape': 37, '5 quantity': 137, '6 area': 75, '7 distance': 22, '8 resolution': 21, '9 modality': 23, '10 location': 204, '11 reasoning': 46}`（合计 1351，因单题可多标签）。

单题 `type` 标签计数实测：`1:634, 10:204, 5:137, 2:113, 6:75, 11:46, 3:39, 4:37, 9:23, 7:22, 8:21`。

### 3.5 地理标签

**未发现任何逐图地理坐标或国家标签。** 单图字段只有 `filename` 与 `qa_pairs`；单条 QA 只有 `answer/choices/question/type`。

> 这印证了你提示词第 1 节的记载：**LHRS-Bench 不能凭「全球采样」断定哪张图来自哪国**。

## 4. RSICD（主控亲自复算）

- 目录：`RSICD_images/`（**10,921** 图像）、`dataset_rsicd.json`（12,470,775 B）。
- JSON 顶层键：`['images', 'dataset']`，其中 `dataset` 是字符串 `'RSICD'`，**样本全在 `images` 列表里**。
- `images` 单条字段：`['filename', 'imgid', 'sentences', 'sentids', 'split']`；`sentences` 单条字段：`['imgid', 'raw', 'sentid', 'tokens']`。

| 项 | 实测值 |
|---|---|
| 图像数 | **10,921** |
| caption 总数 | **54,605** |
| 每图 caption 数 | **恒为 5**（min=max=mean=5.00，分布 `{5: 10921}`） |
| split 分布 | train **8734** / val **1094** / test **1093** |
| JSON 唯一文件名 | 10,921 |
| 磁盘图像文件 | 10,921 |
| **JSON 列出但磁盘缺失** | **0** |
| **磁盘存在但未列出** | **0** |

caption 样例：`"many planes are parked next to a long building in an airport ."`（注意分词后 `tokens` 与 `raw` 均有，且句末标点独立成 token）。

## 5. DIOR-RSVG（主控亲自复算）

- 目录：`JPEGImages/`（**17,402**）、`Annotations/`（**17,402** 个 `.xml`）、`train.txt` / `val.txt` / `test.txt`。
- 标注为 **Pascal VOC 风格 XML**。单条 `<object>` 字段**逐字**：`name`、`pose`、`bndbox`(`xmin`,`ymin`,`xmax`,`ymax`)、**`description`**（即指代表达）。

样例（`00001.xml`）：
```xml
<annotation>
  <filename>00001.jpg</filename>
  <size><width>800</width><height>800</height><depth>3</depth></size>
  <object>
    <name>golffield</name>
    <pose>Unspecified</pose>
    <bndbox><xmin>133</xmin><ymin>237</ymin><xmax>684</xmax><ymax>672</ymax></bndbox>
    <description>A green and brown golf field</description>
  </object>
</annotation>
```

| 项 | 实测值 |
|---|---|
| 标注文件（图像）数 | **17,402** |
| `<object>` 总数（框 / 指代表达） | **38,320** |
| 有 `description` 的 object | **38,320（100%）** |
| 无 `description` 的 object | **0** |
| 每图 object 数 min/max/mean | **1 / 11 / 2.20** |
| 每图 object 数分布 | 1 个:7329、2 个:4365、3 个:2696、4 个:1623、5 个:920、6 个:297、7 个:111、8 个:37、9 个:15、10 个:8、11 个:1 |
| 类别数 | **20** |
| 类别分布（前 5） | vehicle 7098、baseballfield 3658、windmill 2996、bridge 2486、groundtrackfield 2455 |
| **框坐标系** | **绝对像素坐标**（`xmax=684 <= width=800`，非归一化；已由数值范围与 `<size>` 交叉验证） |
| 图像尺寸 | 绝大多数 **800×800**（17,385 / 17,402）；其余为 788×800、787×800、801×800 等**非方形** |
| XML 解析失败 | **0** |

> **注意**：有 **17 张图不是 800×800**（含 1 张 813×800）。任何假设「DIOR-RSVG 全为 800×800」的代码会在 17 张图上出错。

## 4. 本轮已确认的跨数据集共性风险

1. **NULL 填充的三 split 结构**：RSVQA-LR 与 **RSVQA-HR 完全相同**——每个 split 文件都含全部 id，只有 `active=true` 带完整字段（RSVQA-HR 实测见 `S1_RSVQA_HR_probe.md`）。这是该系列数据集的统一设计，任何只读单个 split 文件的代码都会得到错误的样本量。
2. **坐标字段命名误导**：`upperleft_map_y` 实际是**下边界**（RSVQA-LR 572/572 实测）。RSVQA-HR 用的是同一套 schema，**极可能同样如此，但主控未复算 HR 的影像 GeoTIFF，故该点对 HR 标为 `未验证`**。
3. **`res_x` 不是投影米**：RSVQA-LR 实测 `10m` vs 实际 15.84–16.85 投影米。
4. **test split 的静默失败**：EarthVQA 的 test 保留字段名但 `Answer` 为空串（而非缺失字段），极易被静默当成合法答案。
