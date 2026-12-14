#!/usr/bin/env python
"""Text-only copy of a Gemma 4 E2B/E4B checkpoint: audio_config set to null, the audio tower and its embedder dropped.

    python webagent/gemma/strip_audio.py <src checkpoint dir> <dst dir>

Why: Halo builds Gemma 4 with SDPA attention, which transformers' Gemma4AudioModel does not support, so the full
checkpoint fails to load for training. The web agent is text only. The vision tower is kept; the language model's
weights are copied unchanged, so text outputs match the original checkpoint's.
"""

import json
import os
import shutil
import sys

from safetensors.torch import load_file, save_file

AUDIO_PREFIXES = ("model.audio_tower.", "model.embed_audio.")


def main(src: str, dst: str) -> None:
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(src):
        if f not in ("model.safetensors", "config.json") and not f.startswith("."):
            shutil.copy(os.path.join(src, f), os.path.join(dst, f))
    sd = load_file(os.path.join(src, "model.safetensors"))
    drop = [k for k in sd if k.startswith(AUDIO_PREFIXES)]
    for k in drop:
        del sd[k]
    save_file(sd, os.path.join(dst, "model.safetensors"), metadata={"format": "pt"})
    config = json.load(open(os.path.join(src, "config.json")))
    config["audio_config"] = None
    json.dump(config, open(os.path.join(dst, "config.json"), "w"), indent=2)
    print(json.dumps({"dropped": len(drop), "kept": len(sd)}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
