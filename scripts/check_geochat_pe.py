"""Position-embedding check for the GeoChat conversion (DECISIONS F20, revision of the conversion gate).
The GeoChat checkpoint stores the un-interpolated CLIP position embedding (577, 1024); GeoChat interpolates it to
(1297, 1024) at load time, so the shape-only comparison in convert_geochat.py always reports a mismatch for it.
This script checks the two things that matter and appends them to conversion_report.json:
  pe_raw_max_abs_diff:    checkpoint PE (577) vs llava-1.5-7b-hf CLIP PE (577)
  pe_interp_max_abs_diff: converted PE (1297) vs geochat_interpolate(checkpoint PE)
  python scripts/check_geochat_pe.py
"""
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_geochat import DST, LLAVA, SRC, geochat_interpolate  # noqa: E402

PE = "vision_tower.vision_model.embeddings.position_embedding.weight"
GK = "model.vision_tower.vision_tower." + PE[len("vision_tower."):]


def tensor_from(index_dir, index_name, key, loader):
    shard = json.loads((index_dir / index_name).read_text())["weight_map"][key]
    t = loader(index_dir / shard)
    return t[key].float().clone()


def main():
    g = tensor_from(SRC, "pytorch_model.bin.index.json", GK,
                    lambda p: torch.load(p, map_location="cpu", mmap=True, weights_only=True))
    l = tensor_from(LLAVA, "model.safetensors.index.json", PE, lambda p: load_file(str(p)))
    c = tensor_from(DST, "model.safetensors.index.json", PE, lambda p: load_file(str(p)))
    raw = float((g - l).abs().max()) if g.shape == l.shape else None
    interp = geochat_interpolate(g).to(torch.float16).float()
    itp = float((c - interp).abs().max()) if c.shape == interp.shape else None
    rp = DST / "conversion_report.json"
    rep = json.loads(rp.read_text())
    rep.update(pe_checkpoint_shape=list(g.shape), pe_converted_shape=list(c.shape),
               pe_raw_max_abs_diff=raw, pe_interp_max_abs_diff=itp)
    rp.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("pe_checkpoint_shape", "pe_converted_shape",
                                          "pe_raw_max_abs_diff", "pe_interp_max_abs_diff")}))


if __name__ == "__main__":
    main()
