#!/usr/bin/env bash
# Download GeoChat-7B (MBZUAI/geochat-7B, Apache-2.0) for the exploratory remote-sensing target (DECISIONS F20).
# v2: the hf CLI failed through hf-mirror.com (Xet CAS 401 Unauthorized, 6 attempts), so the two weight shards are
# fetched with curl from the mirror's resolve URLs (resumable, rate-limit aware) and checked against the LFS sha256 of
# the pinned revision. GEOCHAT_DOWNLOAD_DONE is written only if every hash matches; otherwise GEOCHAT_DOWNLOAD_FAILED.
set -u
ROOT=/home/llm123/paper/LVLM/TPAMI_AF_Transferability
DEST=/home/llm123/paper/LVLM/models/geochat-7B
REV=cca91eb4c40d833c60579a5af95a7514181fe291
URL=https://hf-mirror.com/MBZUAI/geochat-7B/resolve/$REV
LOG=$ROOT/logs/geochat_download.log
mkdir -p "$DEST"
echo "[$(date -Is)] v2 start (curl) rev=$REV" >> "$LOG"
declare -A SHA=(
  [pytorch_model-00001-of-00002.bin]=c07dfeb86c2f9e0b3081568fc5b9cb9482e55fe5d7bb246f5bcb28d9d74416ee
  [pytorch_model-00002-of-00002.bin]=2a479eb04a95c0e802057268261064772eff2351cf560236f1d93ca35b62be35
  [tokenizer.model]=9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347
)
ok=1
for f in pytorch_model-00002-of-00002.bin pytorch_model-00001-of-00002.bin; do
  for attempt in $(seq 1 30); do
    curl -L -C - --fail --retry 5 --retry-delay 60 --retry-all-errors --connect-timeout 30 \
         -o "$DEST/$f.part" "$URL/$f" >> "$LOG" 2>&1 && break
    echo "[$(date -Is)] $f attempt $attempt failed (exit $?); waiting 90 s" >> "$LOG"
    sleep 90
  done
  [ -f "$DEST/$f.part" ] && mv "$DEST/$f.part" "$DEST/$f"
done
for f in "${!SHA[@]}"; do
  got=$(sha256sum "$DEST/$f" 2>/dev/null | cut -d' ' -f1)
  if [ "$got" = "${SHA[$f]}" ]; then echo "sha256 OK $f" >> "$LOG"; else echo "sha256 MISMATCH $f got=$got" >> "$LOG"; ok=0; fi
done
( cd "$DEST" && sha256sum *.bin *.json tokenizer.model > SHA256SUMS ) >> "$LOG" 2>&1
du -sh "$DEST" >> "$LOG"
if [ $ok = 1 ]; then echo "[$(date -Is)] GEOCHAT_DOWNLOAD_DONE" >> "$LOG"; else echo "[$(date -Is)] GEOCHAT_DOWNLOAD_FAILED" >> "$LOG"; fi
