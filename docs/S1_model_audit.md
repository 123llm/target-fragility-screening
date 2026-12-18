# 六模型静态白盒审计（S1 实测，已独立复核）

> 状态：**模型侧审计完成**。全程只读、未加载大权重入内存、未用 GPU。关键结论已由主控独立复算（见 §7「独立复核」）。
> 未实测项一律标注 `未验证`。

## 1. 权重精度与体积（safetensors header 实测）

| 模型 | 体积 | 权重精度（header dtype 计数） | 总参数 |
|---|---|---|---|
| `llava-1.5-7b-hf` | 14 G | **F16 × 686**（100% fp16） | 7.0634 B |
| `instructblip-vicuna-7b` | 30 G | **F32 × 1096**（100% fp32） | 7.9137 B |
| `blip2-opt-2.7b` | 14 G | **F32 × 1247**（100% fp32） | 3.7448 B |
| `blip2-flan-t5-xl` | 15 G | **F32 × 1289**（100% fp32） | 3.9424 B |
| `minigptv2` | 649 M | F32 × 162（**仅 connector**） | 0.0566 B |
| `Qwen2-VL-7B-Instruct` | 16 G | **BF16 × 730**（100% bf16） | 8.2914 B |

**硬约束**：`instructblip-vicuna-7b`(fp32 31.7 GB)、`blip2-opt-2.7b`(15.0 GB)、`blip2-flan-t5-xl`(15.8 GB)、`Qwen2-VL`(bf16 16.6 GB)、`llava`(fp16 14.1 GB) **均 ≥ 或贴近本机 15 GB 物理内存**。整模型 fp16/原精度 CPU 加载**不可行**，必须量化或流式分片加载。这与你提示词第 1 节「不能因 7B 标称约 14 GB 就推断 fp16 加载与攻击反传一定能放入 16 GB」一致，且实测更紧。

## 2. 架构分解

| 模型 | 视觉塔 | 连接器 | LLM 基座 |
|---|---|---|---|
| `llava-1.5-7b-hf` | CLIP ViT-L/14-336：`clip_vision_model`，hidden **1024**、**24** 层、patch 14、img **336**、intermediate 4096；前缀 `vision_tower.vision_model.`（391 tensor，**303.5 M**） | `multi_modal_projector`：2 层 MLP(gelu) 1024→4096→4096（**21.0 M**）；**无 Q-Former、无 num_query_tokens** | Vicuna-7B v1.5（`lmsys/vicuna-7b-v1.5`），llama，32 层，hidden 4096，vocab 32064 |
| `instructblip-vicuna-7b` | EVA-CLIP ViT-g/14-224：`instructblip_vision_model`，hidden **1408**、**39** 层、patch 14、img **224**、intermediate 6144；前缀 `vision_model.`（474 tensor，**986.0 M**） | InstructBLIP Q-Former：hidden 768、12 层、12 头、intermediate 3072、encoder_hidden 1408、**`num_query_tokens=32`**、vocab 30523（**185.7 M**）+ `language_projection` 768→4096 | Vicuna-7B，`LLaMAForCausalLM`，32 层，hidden 4096，vocab 32064 |
| `blip2-opt-2.7b` | EVA-CLIP ViT-g/14-224：`blip_2_vision_model`，配置同上（**986.0 M**） | BLIP-2 Q-Former：配置同上但 **254 tensor**（**105.1 M**）+ `language_projection` 768→**2560** | OPT-2.7B（`facebook/opt-2.7b`），32 层，hidden 2560，ffn 10240，vocab 50304 |
| `blip2-flan-t5-xl` | EVA-CLIP ViT-g/14-224：**与 opt 版逐字段相同**（**986.0 M**） | BLIP-2 Q-Former：与 opt 版**逐字段相同** + `language_projection` 768→**2048** | Flan-T5-XL，`t5`，d_model 2048，24+24 层，vocab 32128，**`is_encoder_decoder=true`** |
| `minigptv2` | **不在此目录**：EVA-ViT-g（patch 14、embed_dim 1408、depth 39、img 448），缓存于 `~/.cache/torch/hub/checkpoints/eva_vit_g.pth`（1.9 GB，**已存在**） | `llama_proj`: Linear(**5632**→4096) + Llama-2 LoRA（r=64, α=16, target `q_proj`/`v_proj`）（**仅 56.6 M**） | **不在此目录**：Llama-2-7B-chat → `models/Llama-2-7b-chat-hf`（13 G，`NousResearch/Llama-2-7b-chat-hf`） |
| `Qwen2-VL-7B-Instruct` | 自研 ViT：embed_dim 1280、depth 32、16 头、patch 14、temporal 2、spatial_merge 2；**naive dynamic resolution，无固定 image_size**；前缀 `visual.`（391 tensor，**675.8 M**） | `visual.merger`（PatchMerger）：`ln_q`(1280)→MLP(1280→5120→3584)，`merge_size=2`（**45 M**）；**无 Q-Former** | Qwen2-7B，**扁平 config**，28 层，hidden 3584，28 头/4 KV 头，vocab 152064，**mRoPE** |

**全部六个模型的视觉塔与连接器权重都内嵌在本目录**，无需外部路径——**唯独 `minigptv2` 例外**（见 §4）。

## 3. 【最重要发现】视觉塔共享关系

### 3.1 四个模型共享同一 EVA-CLIP ViT-g 视觉塔

`blip2-opt-2.7b`、`blip2-flan-t5-xl`、`instructblip-vicuna-7b` 的 `vision_model.*`，以及 `minigptv2` 外部依赖的 `eva_vit_g.pth`，**是同一套权重**。

证据（逐元素全量比对，474 个 tensor）：
- `blip2-opt-2.7b` vs `blip2-flan-t5-xl`：**472 / 474 逐比特相同**。
- `blip2-opt-2.7b` vs `instructblip-vicuna-7b`：**472 / 474 逐比特相同**。
- 唯一不同的始终是**同两个** tensor：`vision_model.post_layernorm.weight` 与 `.bias`。
- 与本地 `eva_vit_g.pth` 交叉验证：`patch_embed.proj.weight`、`blocks.0.attn.qkv.weight` **逐比特相同**。

### 3.2 LLaVA-1.5 使用**不同**的视觉塔

`llava-1.5-7b-hf` 是 **CLIP ViT-L/14-336**（hidden 1024 / 24 层 / img 336 / 303.5 M），与上述 EVA-CLIP ViT-g（hidden 1408 / 39 层 / img 224 / 986.0 M）**架构与权重均不同源**。

**这直接否定了「LLaVA 与 InstructBLIP 共享视觉塔」的说法**（你提示词第 2 节明确要求不得如此声称）。实测三选一结论：**【不共享视觉塔】**。依据：`model_type` 不同（`clip_vision_model` vs `instructblip_vision_model`）；四个关键维度不同；key 前缀不同（`vision_tower.vision_model.` vs `vision_model.`）；tensor 数不同（391 vs 474）；attention 实现不同（分离 `q/k/v/out_proj` + 有 `pre_layrnorm` vs fused `qkv`+`projection` + 无 pre-LN）；数值上 shape 本身不可对齐。

### 3.3 Q-Former 不共享

两个 BLIP-2 的 `qformer_config` 逐字段相同、254 个 key 集合与 shape **完全一致**，但**实际数值全部不同**（maxabs 差异 0.093 ~ 0.164，远大于 fp32 噪声），包括 `query_tokens` 本身。结论：**【Q-Former 权重不同源】**——各自由不同随机种子初始化、在各自 LLM 下独立预训练，符合 BLIP-2 论文做法。

**因此你提示词第 2 节关于「BLIP-2 OPT 与 FlanT5 至多是候选阴性对照，不能仅因同类架构就宣称视觉塔和 Q-Former 权重完全相同」的要求，实测答案是：视觉塔共享、Q-Former 不共享。** 这个组合恰好使它们成为**更有价值的对照**——视觉塔固定而 Q-Former/LLM 变化，可分离两者的贡献。

## 4. `minigptv2` 目录不完整（已核实）

`models/minigptv2/` 内**只有 2 个条目**：`minigptv2_checkpoint.pth`（679.8 MB）与 `.cache/huggingface/`。**没有 `config.json`**（已用 `find` 确认），没有 safetensors，没有 tokenizer。

`.pth` 内容实测：顶层键 `['model','optimizer','config','scaler','epoch']`，`epoch=35`。`model` state_dict **仅 162 个 tensor / 0.0566 B 参数**，全部 fp32：
1. `llama_proj.weight (4096, 5632)` + bias = 23.07 M —— 视觉→LLM 投影层
2. LLaMA-2 LoRA（`lora_A`/`lora_B` × `q_proj`/`v_proj` × 32 层）≈ 33.6 M
3. 32 个 `rotary_emb.inv_freq` 常量

**结论：这只是 connector（投影层 + LoRA），不是完整模型。** 缺失：

| 缺失部件 | 本地是否有 | 位置 |
|---|---|---|
| LLM 基座 Llama-2-7B-chat | **有** | `models/Llama-2-7b-chat-hf`（13 G） |
| 视觉塔 EVA-ViT-g | **有**（已缓存） | `~/.cache/torch/hub/checkpoints/eva_vit_g.pth`（1.9 GB） |
| `ln_vision` (LayerNorm(1408)) | 运行时构造 | `MiniGPT-4/minigpt4/models/base_model.py` |
| 配置 | **有** | `MiniGPT-4/eval_configs/minigptv2_eval.yaml`（`ckpt` 已指向本地路径） |
| 官方代码库 | **有** | `/home/llm123/paper/LVLM/MiniGPT-4/` |

**因此 MiniGPT-v2 可运行，但走的是官方 `MiniGPT-4` 代码库的 registry 机制，不是 HF `AutoModel`。** checkpoint 内嵌的原始路径 `/ibex/project/...` 在本机不存在（原训练机路径），已由本地配置替代。

## 5. 加载与白盒可行性（静态判定，未实测加载）

| 模型 | HF `AutoModel` 可加载 | 需 `trust_remote_code` | 判定依据 |
|---|---|---|---|
| `llava-1.5-7b-hf` | 静态判定**可以** | **不需要** | 无自定义 `.py`、无 `auto_map`；`LlavaForConditionalGeneration` 已注册 |
| `instructblip-vicuna-7b` | 静态判定**可以** | **不需要** | 同上 |
| `blip2-opt-2.7b` | 静态判定**可以** | **不需要** | 同上 |
| `blip2-flan-t5-xl` | 静态判定**可以** | **不需要** | 同上 |
| `Qwen2-VL-7B-Instruct` | 静态判定**可以** | **不需要** | 同上 |
| `minigptv2` | **不可以** | 不适用 | 非 HF 格式，走 `MiniGPT-4` registry |
| （非考察）`InternVL2_5-8B` | 可以 | **需要** | `config.json` 有 `auto_map` 指向目录内 `.py` |

> ⚠️ **以上均为静态判定，实际 `from_pretrained` 未运行**——理由是整模型权重超过物理内存（见 §1）。这必须在 S7/S12 用实际加载验证。

**视觉塔参数量**（16 GB 单卡白盒反传的参考）：

| 模型 | 视觉塔参数 | 连接器参数 |
|---|---|---|
| LLaVA-1.5 | 303.5 M | 21.0 M |
| InstructBLIP | 986.0 M | 185.7 M |
| BLIP-2 ×2 | 986.0 M | 105.1 M |
| Qwen2-VL | 675.8 M（含 merger 45 M） | — |
| MiniGPT-v2 | 986.0 M（外部） | 56.6 M |

**注意 Qwen2-VL 的 naive dynamic resolution**：`max_pixels` = 12,845,056（≈655k patch token 上限），激活随输入分辨率增长，需限制 `max_pixels` 否则易爆显存。

## 6. 来源与版本（可复现性）

| 模型 | repo id | commit hash | 下载日期 |
|---|---|---|---|
| llava-1.5-7b-hf | `llava-hf/llava-1.5-7b-hf` | `b234b804b114d9e37bb655e11cbbb5f5e971b7a9` | 2026-07-22 |
| instructblip-vicuna-7b | `Salesforce/instructblip-vicuna-7b` | `19103d0c5b5263c8a7891012e08573439fb6607f` | 2026-07-23 |
| blip2-opt-2.7b | `Salesforce/blip2-opt-2.7b` | `59a1ef6c1e5117b3f65523d1c6066825bcf315e3` | 2026-07-23 |
| blip2-flan-t5-xl | `Salesforce/blip2-flan-t5-xl` | `0eb0d3b46c14c1f8c7680bca2693baafdb90bb28` | 2026-07-23 |
| Qwen2-VL-7B-Instruct | `Qwen/Qwen2-VL-7B-Instruct` | `eed13092ef92e448dd6875b2a00151bd3fdb0ac` | 2026-07-23 |
| minigptv2 | `camenduru/MiniGPT-v2`（仅 checkpoint） | 无 `refs/main`（单文件下载） | 2026-07-22 |
| （非考察）Llama-2-7b-chat-hf | `NousResearch/Llama-2-7b-chat-hf` | `351844e75ed0bcbbe3f10671b3c808d2b83894ee` | 2026-07-22 |

commit hash 来自 `~/.cache/huggingface/hub/models--*/refs/main`；**`config.json` 内不含 commit 字段**。

## 7. 独立复核（主控亲自复算）

主控用独立的字节级脚本（`struct` 解析 safetensors header + `md5` 比对原始 tensor 字节）复核了最关键的一条断言，结果**一致**：

| tensor | blip2-opt-2.7b | blip2-flan-t5-xl | instructblip | 结论 |
|---|---|---|---|---|
| `vision_model.embeddings.patch_embedding.weight` | `363d16216a1a` | `363d16216a1a` | `363d16216a1a` | **SAME** |
| `vision_model.encoder.layers.0.self_attn.qkv.weight` | `0d2361fb835c` | `0d2361fb835c` | `0d2361fb835c` | **SAME** |
| `vision_model.encoder.layers.20.mlp.fc1.weight` | `7c9f57402968` | `7c9f57402968` | `7c9f57402968` | **SAME** |
| `vision_model.post_layernorm.weight` | `8bf98b34c474` | `070fdb4d1616` | `117cda8df8d8` | **ALL DIFF** |
| `vision_model.post_layernorm.bias` | `51d4ae33e6cb` | `e75a4dd0f52d` | `0007c8458ef6` | **ALL DIFF** |

LLaVA 侧复核：`vision_tower.vision_model.embeddings.patch_embedding.weight` shape = `[1024, 3, 14, 14]`，BLIP-2 侧为 `[1408, 3, 14, 14]` —— shape 不可对齐，**确认不同源**。

## 8. 待 S3/S5/S7 处理的未验证项

- 六个模型的实际 `from_pretrained` 加载与显存峰值：**未验证**（本轮未加载）。
- `post_layernorm` 为何在三个 EVA 塔间两两不同的成因（HF 转换重新初始化 vs 微调解冻）：**未验证**，需查 HF 转换脚本。
- `minigptv2` 端到端可运行性：**未验证**（`infer_minigptv2.py` 硬编码 `cuda:0`）。
- InstructBLIP 与 BLIP-2 的 Q-Former 结构差异已从 key 集合层面确认（328 vs 254 tensor），**未做数值比对**（key 集合不同已足以判定不同源）。
- `instructblip` 与 `Qwen2-VL` 的权重分片 md5：**未验证**（体积过大）。

## 9. 方法学影响（供 S3 理论审计与 S4 预注册参考）

**六模型按视觉塔可归为三类**，这对你的 A+F 设计是决定性的事实：

| 视觉塔 | 模型 | 独立性 |
|---|---|---|
| EVA-CLIP ViT-g (986 M) | BLIP-2 OPT、BLIP-2 FlanT5、InstructBLIP、MiniGPT-v2 | **4 个模型共享同一视觉塔权重** |
| CLIP ViT-L/14-336 (303.5 M) | LLaVA-1.5 | 独立 |
| Qwen2-VL 自研 ViT (675.8 M) | Qwen2-VL | 独立 |

这意味着：
1. 你提示词第 3 节要求审计的「六个模型只能提供有限数量的独立模型级样本」问题**比预想更严重**——按视觉塔计，不是 6 个独立来源，而是 **3 个独立视觉塔**，且其中 4 个模型共享同一个。任何以「六模型 × 五目标 = 30 个 pair」为独立样本量的统计推断都需要重新论证自由度。
2. 好消息：共享视觉塔 + 不同 Q-Former/LLM 的 BLIP-2 双模型，是**分离「视觉塔贡献」与「连接器/LLM 贡献」的天然对照**，比原本设想的「阴性对照」更有价值。
3. `κ`（白化局部增益）若定义在视觉编码器侧，则在 EVA-CLIP 的四个模型上**理论上应有强相关甚至相同**——这既是可检验的预言，也是一个需要预先设计的独立性问题（同一份 `W`/同一视觉塔导致的伪独立）。
