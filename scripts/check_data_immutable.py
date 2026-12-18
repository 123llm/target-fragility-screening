"""Data-immutability guard for /home/llm123/paper/LVLM/datasets (read-only inputs).

  --build    hash every file (sha256) -> data_derived/manifests/datasets_sha256.json (refuses to overwrite)
  --verify   quick check: same file set, sizes and mtimes as the manifest
  --full     with --verify: re-hash every file and compare sha256
Exit code 1 on any difference. Run --verify before and after every experiment stage (S12, S16).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

DATASETS = Path("/home/llm123/paper/LVLM/datasets")
ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data_derived" / "manifests" / "datasets_sha256.json"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scan():
    return {str(p.relative_to(DATASETS)): p for p in sorted(DATASETS.rglob("*")) if p.is_file()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    files = scan()
    if a.build:
        if MANIFEST.exists():
            sys.exit(f"{MANIFEST} exists; refusing to overwrite")
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        rec = {k: {"size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns, "sha256": sha256(p)}
               for k, p in files.items()}
        MANIFEST.write_text(json.dumps(rec))
        MANIFEST.chmod(0o444)
        print(f"built manifest: {len(rec)} files, {sum(v['size'] for v in rec.values()) / 1e9:.2f} GB")
        return
    ref = json.loads(MANIFEST.read_text())
    diffs = [f"missing: {k}" for k in ref if k not in files] + [f"new: {k}" for k in files if k not in ref]
    for k, p in files.items():
        if k not in ref:
            continue
        st = p.stat()
        if st.st_size != ref[k]["size"] or st.st_mtime_ns != ref[k]["mtime_ns"]:
            diffs.append(f"size/mtime changed: {k}")
        elif a.full and sha256(p) != ref[k]["sha256"]:
            diffs.append(f"content changed: {k}")
    mode = "full" if a.full else "quick"
    print(f"{'FAIL' if diffs else 'PASS'} ({mode}; {len(ref)} manifest files, {len(files)} on disk)")
    for d in diffs[:30]:
        print("  ", d)
    sys.exit(1 if diffs else 0)


if __name__ == "__main__":
    main()
