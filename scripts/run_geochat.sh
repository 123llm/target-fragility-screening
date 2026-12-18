#!/usr/bin/env bash
# Exploratory GeoChat target (DECISIONS F20): wait for the download, convert, smoke gate, then C and E runs.
# Every step logs GEOCHAT_STEP_OK / GEOCHAT_STOP to logs/geochat_run.log; the first failure stops the chain.
set -u
ROOT=/home/llm123/paper/LVLM/TPAMI_AF_Transferability
PY=/home/llm123/paper/LVLM/venv/bin/python
LOG=$ROOT/logs/geochat_run.log
DL=$ROOT/logs/geochat_download.log
cd "$ROOT"
say() { echo "[$(date -Is)] $*" >> "$LOG"; }
stop() { say "GEOCHAT_STOP $*"; exit 1; }

say "start"
# only markers written after the last "v2 start" line count (the log also holds the failed v1 attempt)
v2tail() { tail -n +"$(grep -n 'v2 start' "$DL" | tail -1 | cut -d: -f1)" "$DL"; }
until grep -q 'v2 start' "$DL" 2>/dev/null && v2tail | grep -q -E 'GEOCHAT_DOWNLOAD_(DONE|FAILED)'; do sleep 60; done
v2tail | grep -q GEOCHAT_DOWNLOAD_FAILED && stop "download failed (see $DL)"
ls /home/llm123/paper/LVLM/models/geochat-7B/pytorch_model-0000{1,2}-of-00002.bin >/dev/null 2>&1 || stop "weights missing after download"
say "GEOCHAT_STEP_OK download $(du -sh /home/llm123/paper/LVLM/models/geochat-7B | cut -f1)"

if [ ! -f /home/llm123/paper/LVLM/models/geochat-7b-hf/conversion_report.json ]; then
  $PY scripts/convert_geochat.py >> "$LOG" 2>&1 || stop "conversion failed"
fi
$PY scripts/check_geochat_pe.py >> "$LOG" 2>&1 || stop "position-embedding check failed to run"
# revised gate (F20 addendum): the checkpoint stores the un-interpolated PE, so the PE is checked separately
# (raw vs CLIP, converted vs GeoChat interpolation); every other vision tensor must match with no shape mismatch
$PY - >> "$LOG" 2>&1 <<'EOF' || stop "conversion check failed"
import json, sys
r = json.load(open("/home/llm123/paper/LVLM/models/geochat-7b-hf/conversion_report.json"))
print("conversion check:", {k: r.get(k) for k in ("n_tensors", "vision_check_n", "vision_check_max_abs_diff",
      "vision_check_shape_mismatch", "pe_raw_max_abs_diff", "pe_interp_max_abs_diff")})
pe = "vision_tower.vision_model.embeddings.position_embedding.weight"
small = lambda x: x is not None and x < 1e-2
ok = (small(r["vision_check_max_abs_diff"]) and set(r["vision_check_shape_mismatch"]) <= {pe}
      and small(r.get("pe_raw_max_abs_diff")) and small(r.get("pe_interp_max_abs_diff")))
sys.exit(0 if ok else 1)
EOF
say "GEOCHAT_STEP_OK conversion"

$PY scripts/run_geochat.py --what eval --set C --limit 5 >> "$LOG" 2>&1 || stop "smoke run failed"
$PY - >> "$LOG" 2>&1 <<'EOF' || stop "smoke gate: valid-reply rate below 0.90"
import json, sys
rows = [json.loads(l) for l in open("results/S11_geochat/eval/geochat.jsonl")]
pred = [p for r in rows for p in r["pred"]]
valid = sum(p != "INVALID" for p in pred) / len(pred)
clean = [r for r in rows if r["condition"] == "clean"]
acc = sum(p == g for r in clean for p, g in zip(r["pred"], r["gt"])) / sum(len(r["gt"]) for r in clean)
print(f"smoke: rows={len(rows)} answers={len(pred)} valid={valid:.3f} clean_acc={acc:.3f}; first raw: {rows[0]['raw'][:4]}")
sys.exit(0 if valid >= 0.90 else 1)
EOF
say "GEOCHAT_STEP_OK smoke"

for step in "margin C" "eval C" "margin E" "eval E"; do
  set -- $step
  $PY scripts/run_geochat.py --what "$1" --set "$2" >> "$ROOT/logs/geochat_$1_$2.log" 2>&1 || stop "$step failed"
  say "GEOCHAT_STEP_OK $step"
done
say "GEOCHAT_ALL_DONE"
