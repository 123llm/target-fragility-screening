"""Evict Linux page cache for large read-only inputs (model weights, datasets, derived caches) without root:
open O_RDONLY + posix_fadvise(DONTNEED). Never writes or modifies a file."""
import os, sys, subprocess
roots = ["/home/llm123/paper/LVLM/models", "/home/llm123/paper/LVLM/datasets",
         "/home/llm123/paper/LVLM/TPAMI_AF_Transferability/data_derived",
         "/home/llm123/paper/LVLM/venv"]
print(subprocess.run(["free", "-m"], capture_output=True, text=True).stdout)
n = tot = 0
for r in roots:
    if not os.path.isdir(r):
        print("skip (absent)", r); continue
    for dp, _, fs in os.walk(r):
        for f in fs:
            p = os.path.join(dp, f)
            try:
                if os.path.islink(p) or not os.path.isfile(p):
                    continue
                fd = os.open(p, os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
                n += 1; tot += os.path.getsize(p)
            except OSError:
                pass
print(f"advised {n} files, {tot/2**30:.1f} GiB")
print(subprocess.run(["free", "-m"], capture_output=True, text=True).stdout)
