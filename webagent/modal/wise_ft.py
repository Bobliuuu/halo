"""WiSE-FT (arXiv 2109.01903): interpolate a fine-tuned checkpoint with the base, theta = a*ft + (1-a)*base, to win
back general skill the fine-tune lost while keeping part of its task gain. CPU only.

    MODAL_PROFILE=arnold-17059 modal run webagent/modal/wise_ft.py --ft ckpt/sft-r1b/checkpoint-32 \
        --base ckpt/sft-lr0/checkpoint-1 --alphas 0.3,0.5,0.7 --prefix ckpt/wise-sftr1

``base`` must have the same keys and dtypes as ``ft``: use the lr=0 save of the same Halo run (the base weights in the
trainer's own HF layout). Writes <prefix>-a<alpha>/ with model.safetensors and every other file of ``ft``.
"""

import json
import shutil
import sys
from pathlib import Path

import modal

if modal.is_local():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from webagent.modal.app import V, image, vol  # noqa: E402

app = modal.App("haloft-wise")


@app.function(image=image, volumes={V: vol}, timeout=3600, cpu=8, memory=65536)
def interpolate(ft: str, base: str, alphas: list[float], prefix: str) -> dict:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    fdir, bdir = Path(V) / ft, Path(V) / base
    f = safe_open(str(fdir / "model.safetensors"), "pt")
    b = safe_open(str(bdir / "model.safetensors"), "pt")
    fkeys, bkeys = set(f.keys()), set(b.keys())
    if fkeys != bkeys:
        raise ValueError(f"key sets differ: {sorted(fkeys ^ bkeys)[:10]}")
    metadata = f.metadata()
    report = {"ft": ft, "base": base, "n_keys": len(fkeys), "outputs": {}}
    changed = 0
    for alpha in alphas:
        out = {}
        for k in sorted(fkeys):
            x, y = f.get_tensor(k), b.get_tensor(k)
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError(f"{k}: {x.shape}/{x.dtype} vs {y.shape}/{y.dtype}")
            if alpha == alphas[0] and not torch.equal(x, y):
                changed += 1
            out[k] = (alpha * x.float() + (1 - alpha) * y.float()).to(x.dtype) if x.is_floating_point() else x
        odir = Path(V) / f"{prefix}-a{alpha:g}"
        odir.mkdir(parents=True, exist_ok=True)
        for p in fdir.iterdir():  # config, tokenizer, chat template: the fine-tune's own
            if p.is_file() and p.name != "model.safetensors" and p.suffix not in (".pt", ".bin"):
                shutil.copy2(p, odir / p.name)
        save_file(out, str(odir / "model.safetensors"), metadata=metadata)
        report["outputs"][f"{alpha:g}"] = str(odir.relative_to(V))
    report["tensors_changed_by_ft"] = changed
    (Path(V) / f"{prefix}-report.json").write_text(json.dumps(report, indent=2))
    vol.commit()
    return report


@app.local_entrypoint()
def main(ft: str, base: str, alphas: str = "0.3,0.5,0.7", prefix: str = "ckpt/wise"):
    print(json.dumps(interpolate.remote(ft, base, [float(a) for a in alphas.split(",")], prefix), indent=2))
