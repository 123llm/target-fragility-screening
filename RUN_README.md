# RUN_README — pre-registered study "image-level transfer predictability" (R1)

This file lets another agent run the formal experiments **without reading the conversation history**.
The study design is frozen in `configs/preregistration.yaml` (read-only) and `DECISIONS.md` (sections P, F, F4–F6).
**Do not change any frozen choice.** If something cannot be run as specified, stop and report — never improvise.

---

## 0. Environment (verified on the original machine)

| Item | Value |
|---|---|
| OS | WSL2 Ubuntu 26.04, user `llm123` |
| GPU | 1× RTX 4080 16 GB (all steps run with one model resident at a time) |
| Host RAM | 15 GB (model loading peaks at 13.3–14.4 GB host RSS — do **not** run two jobs at once) |
| Python | `/home/llm123/paper/LVLM/venv/bin/python` (3.14.4), torch 2.13.0+cu130, transformers 5.14.1, bitsandbytes 0.49.2, peft 0.19.1, scipy 1.18.0, numpy 2.5.1, tifffile 2026.7.14 |
| Network | HuggingFace only through `HF_ENDPOINT=https://hf-mirror.com` (no download is needed for these runs) |
| Project root | `/home/llm123/paper/LVLM/TPAMI_AF_Transferability` (all commands below are run from here) |

Read-only inputs (never write here; `scripts/check_data_immutable.py` verifies them):
- datasets: `/home/llm123/paper/LVLM/datasets/{EarthVQA,RSVQA-LR,LHRS-Bench,RSICD,DIOR-RSVG}`
- models: `/home/llm123/paper/LVLM/models/{llava-1.5-7b-hf,instructblip-vicuna-7b,blip2-opt-2.7b,blip2-flan-t5-xl,minigptv2,Qwen2-VL-7B-Instruct,Llama-2-7b-chat-hf}`
- MiniGPT-v2 code: `/home/llm123/paper/LVLM/MiniGPT-4` (official repo; loaded by `src/models/lvlm.py`, which fixes the silent LoRA-key mismatch, see DECISIONS F5)

Frozen split files (read-only, sha256 checked at load time):
- `data_derived/splits/S4_earthvqa.json` — EarthVQA C (300) / E (1069) + design/evaluation questions
- `data_derived/splits/S5_rsvqa_lr.json` — RSVQA-LR C (118) / E (654), 5 km geographic buffer

---

## 1. Order of execution (never reorder)

```bash
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
# 0. unit tests (CPU + GPU, ~1 h): all must print PASS
/home/llm123/paper/LVLM/venv/bin/python tests/test_s4_splits.py
/home/llm123/paper/LVLM/venv/bin/python tests/test_data_and_parsers.py
/home/llm123/paper/LVLM/venv/bin/python tests/test_stats_and_isolation.py
/home/llm123/paper/LVLM/venv/bin/python tests/test_towers.py          # GPU
/home/llm123/paper/LVLM/venv/bin/python tests/test_s8_estimators.py   # GPU
# 1. C-phase stage 1: EarthVQA calibration grid -> results/S4C/eps_star.json
bash scripts/pipeline_c.sh c1
# 2. C-phase stage 2: RSVQA-LR calibration + write-once results/S4C/selections.json (prints its sha256)
bash scripts/pipeline_c.sh c2
# 3. HUMAN STEP: append the printed selections sha256 to DECISIONS.md (change log). E-phase scripts refuse
#    to run until that hash is present (src/pipeline.py require_c_freeze).
# 4. E-phase: all evaluation runs + scripts/e_phase.py -> results/S10/e_phase.json
#    The pre-registered budget-overrun rule is built in (DECISIONS F7): A-e2e runs on E_sub600; the F1 Gram runs on
#    E_sub600 unless eps* = 4. The script prints "eps*=.. LV=.. E2E_SET=.. GRAM_SET=.." first; do not override them.
bash scripts/pipeline_e.sh
# 5. tables from machine results only
/home/llm123/paper/LVLM/venv/bin/python scripts/make_tables.py
```

Each pipeline step is **resumable**: after a crash or power loss, re-run the same command; finished work is
skipped (PNG + log row for attacks, `(dataset,image,condition,kind)` rows for queries, one row per image for
predictors). Logs: `logs/C/*.log`, `logs/E/*.log` (`=== <time> <command>` before every step; `!!! FAILED` on error,
which also stops the script).

Smoke mode (S12 only; results must never be reported): `bash scripts/s12_smoke.sh` runs C1 -> C2 -> E -> tables ->
validation -> resume check with `SMOKE=1 LIMIT=2`. `SMOKE=1` redirects **every** output to `results/S12_smoke/`,
`data_derived/cache/S12_smoke/`, `logs/S12_smoke/` and maps all EarthVQA / RSVQA-LR sets (E included) to the first
LIMIT calibration images, so the formal paths stay empty (DECISIONS F6). `SYNTH=1 LIMIT=300 python tests/synth_e2e.py`
checks the analysis chain on planted synthetic data (`results/S12_synth/`). Neither touches the formal outputs.

Measured on the original machine (S12, `results/S12_smoke/budget.json`): formal total ≈ 290 GPU-h with two eps
levels, ≈ 251 h with eps* = 4; after the built-in overrun rule ≈ 236 h / ≈ 242 h (cap 250). The exact Qwen2-VL
Gram (≈ 204 s / image) dominates. Peak GPU memory: attacks ≤ 9.4 GiB (A-e2e Qwen2-VL), Gram ≤ 13.1 GiB (Qwen tower),
generation of the six targets ≤ 9.7 GiB (S7 smoke); llava_fp16 (batch 1) completed under the cap, its peak was not
logged (unverified; at batch 8 it reached the 15.19 GiB cap and failed). `vram_guard` caps PyTorch at 0.95 × VRAM: an overflow raises
OutOfMemoryError instead of silently spilling into host RAM (WSL2 sysmem fallback). Optionally also set
NVIDIA Control Panel -> "CUDA - Sysmem Fallback Policy" -> "Prefer No Sysmem Fallback".

Reproducibility: query results are deterministic (greedy). Attack images are **not** bitwise reproducible on
regeneration (GPU atomics in bicubic-resize / attention backward, amplified by sign-PGD; S12: 50 % of pixels differ by
≤ 2 levels, L∞ still ≤ eps). Finished images are never recomputed, so archive `data_derived/cache/S9/` with the results.

---

## 2. Scripts and arguments

| Script | Purpose | Key arguments |
|---|---|---|
| `scripts/run_attack.py` | perturbations (A-enc, A-e2e, random) | `--attack enc|e2e|rand --source <tower|lvlm> --dataset --set --eps 1,2,.. --seed --steps --limit` |
| `scripts/run_eval.py` | target LVLM answers on clean/perturbed images | `--target --dataset --set --conditions c1,c2,.. --kinds --limit` |
| `scripts/run_margin.py` | F3 clean first-token margins | `--target --dataset --set` |
| `scripts/run_features.py` | baselines + tower drift (N2, src_random_drift) | `--dataset --set --conditions --towers` |
| `scripts/run_gram.py` | F1 spectral candidates (exact Gram; caches EVA/CLIP top-8 eigenpairs for F2) | `--tower --dataset --set --batch` |
| `scripts/run_rho.py` | F2 coupling (secondary, EVA<->CLIP; needs the cached eigenpairs) | `--dataset earthvqa --set C_sub100|E_sub300` |
| `scripts/c_phase.py` | C-phase selections (eps*, P1, b*, f*) | `--eps-only` (stage 1), `--dry` |
| `scripts/e_phase.py` | all pre-registered tests | `--e2e-set E|E_sub600 --f1-set E|E_sub600 --B 2000` |
| `scripts/s12_budget.py` | GPU-hour estimate from smoke rates | run with `SMOKE=1` |
| `scripts/watch_job.sh` | health watcher (errors, VRAM spill, stalls) | `<log> [<log> ...]` |
| `scripts/make_tables.py` | LaTeX tables | – |
| `scripts/check_data_immutable.py` | dataset integrity | `--verify [--full]` |

Sources: towers `eva_vit_g_blip2opt`, `clip_vit_l_llava`, `qwen2vl_vit` (A-enc); LVLMs `blip2opt`, `llava`, `qwen2vl` (A-e2e).
Targets: `llava instructblip blip2opt blip2t5 minigptv2 qwen2vl` (+ precision controls `llava_fp16`, `blip2opt_nf4`).
Sets: EarthVQA `C`, `E`, `C_sub150`, `E_sub200/300/400/600`; RSVQA-LR `C`, `E`; LHRS/RSICD/DIOR `all`.
Condition strings: `clean`, `rand:<e>`, `enc:<tower>:<e>:s<seed>`, `e2e:<lvlm>:<e>:s<seed>` (e in 1/255 units).

---

## 3. Outputs and fields

| File | One row per | Fields |
|---|---|---|
| `data_derived/cache/S9/<attack>/<source>/eps<e>/seed<s>/<dataset>/<image>.png` | perturbed image | uint8 RGB, original resolution |
| `results/S9/attack_log.jsonl` | (attack, source, dataset, image, eps, seed) | `linf_8bit` (must be ≤ e), `l2`, `seconds`, `loss_trace`, `n_design`, `gpu_peak_gib` |
| `results/S9/eval/<target>.jsonl` | (dataset, image, condition, kind) | `qids`, `gt`, `raw` (model text), `pred` (parsed; `INVALID` if unparseable), grounding: `box`, `iou` |
| `results/S9/margin/<target>.jsonl` | (dataset, image) | `qids`, `gt`, `logit_yes`, `logit_no`, `margin_correct`, `class_ids` |
| `results/S9/features.jsonl` | (dataset, image, tower, condition) | `baseline`: `src_feat_norm`, `grad_l1_featnorm`, `pix_std`, `laplacian_energy`; else `tok_cos_drift` |
| `results/S9/gram/<tower>.jsonl` | (dataset, image) | `sigma_max_raw`, `sigma_max_zca_lw`, `frobenius`, `cond`, `eff_rank`, `seconds` |
| `results/S9/rho.jsonl` | (dataset, image) | `<src>-><tgt>`: `rho_k`, `rho_1`, `c1`, `c1_rel`; `selfcheck_rel_err`, `selfcheck_ok` |
| `results/S4C/eps_star.json`, `selections.json` | – | eps*, flip grid on C, target health, P1, b*/f* per pair (write-once, read-only) |
| `results/S10/e_phase.json` | – | per pair N1 (g, CI, holm_p, verdict), N2, N3, D1 matrix, family + global verdicts, RSVQA-LR replication |
| `paper/tables/*.tex` | – | generated tables with a provenance comment (source sha256) |

## 4. How to confirm success
- every pipeline log ends without `!!! FAILED`; `check_data_immutable.py --verify --full` prints `PASS`;
- `attack_log.jsonl`: all `linf_8bit <= eps` (checked by `scripts/validate_results.py`);
- `scripts/validate_results.py` (S16) prints `PASS` for row counts / schema / completeness;
- `results/S10/e_phase.json` contains `global` and one entry per P1 pair.

## 5. Failure recovery and rules
- OOM / crash: re-run the same command (resumable). Never lower precision or change batch semantics silently;
  `BATCH` in `run_eval.py` only changes speed, not results (greedy decoding, left padding).
- A model that cannot load: stop and report (pre-registered fallback is decided by the study owner, logged in DECISIONS).
- Budget: the S12-measured rates exceed 250 GPU-h; the pre-registered overrun rule (A-e2e on `E_sub600`, then F1 on
  `E_sub600` iff eps* != 4) is logged in DECISIONS F7 and is the default of `scripts/pipeline_e.sh`.
- Smoke / synthetic outputs live only under `results/S12_smoke/`, `results/S12_synth/` (S12 already deleted their PNG
  cache and synthetic rows); they never mix with the formal paths and need no further cleanup.
- Seeds: attacks seed 0 (N3 retest seed 1), random noise seed 1, bootstrap seed 0 — fixed in code.
- To relocate output directories, change `CACHE`/`RES` in `src/pipeline.py` only.
