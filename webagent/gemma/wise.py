#!/usr/bin/env python
"""WiSE-FT (arXiv 2109.01903) for a single-file checkpoint: theta = a*ft + (1-a)*base, to win back general skill a
fine-tune lost while keeping part of its task gain. CPU or GPU; no training.

    python webagent/gemma/wise.py <ft dir> <base dir> <out prefix> 0.5 0.7 ...

``base`` must hold every tensor of ``ft`` with the same shape and dtype (for Gemma 4 E2B: the text-only copy from
webagent/gemma/strip_audio.py). Writes <prefix>-a<alpha>/ with model.safetensors and the fine-tune's other files
(config, tokenizer, chat template), plus <prefix>-report.json.
"""

import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def main(ft: str, base: str, prefix: str, alphas: list[float]) -> None:
    fdir, bdir = Path(ft), Path(base)
    f = safe_open(str(fdir / "model.safetensors"), "pt")
    b = safe_open(str(bdir / "model.safetensors"), "pt")
    missing = sorted(set(f.keys()) - set(b.keys()))
    if missing:
        raise SystemExit(f"fine-tune tensors absent from base ({len(missing)}): {missing[:10]}")
    # A Gemma 4 save drops the k/v projections of the KV-shared layers (they reuse an earlier layer's K/V and are
    # never read); the base copy still holds them. They are skipped and listed.
    base_only = sorted(set(b.keys()) - set(f.keys()))
    report = {"ft": ft, "base": base, "n_keys": len(f.keys()), "base_only_skipped": base_only, "outputs": {},
              "tensors_changed_by_ft": 0}
    for i, alpha in enumerate(alphas):
        out = {}
        for k in sorted(f.keys()):
            x, y = f.get_tensor(k), b.get_tensor(k)
            if x.shape != y.shape or x.dtype != y.dtype:
                raise SystemExit(f"{k}: {x.shape}/{x.dtype} vs {y.shape}/{y.dtype}")
            if i == 0 and not torch.equal(x, y):
                report["tensors_changed_by_ft"] += 1
            out[k] = (alpha * x.float() + (1 - alpha) * y.float()).to(x.dtype) if x.is_floating_point() else x
        odir = Path(f"{prefix}-a{alpha:g}")
        odir.mkdir(parents=True, exist_ok=True)
        for p in fdir.iterdir():
            if p.is_file() and p.name != "model.safetensors" and p.suffix not in (".pt", ".bin"):
                shutil.copy2(p, odir / p.name)
        save_file(out, str(odir / "model.safetensors"), metadata=f.metadata())
        report["outputs"][f"{alpha:g}"] = str(odir)
    Path(f"{prefix}-report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], [float(x) for x in sys.argv[4:]])
