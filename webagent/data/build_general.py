"""General prompts for capability retention (self-distillation: the base model answers them, the SFT mix trains on
those answers, so the policy keeps the base's style while it learns the agent task).

  python -m webagent.data.build_general --out $WEBAGENT_DATA/general-v0/prompts.jsonl --n-if 1000 --n-chat 1000

Sources: allenai/tulu-3-sft-personas-instruction-following (ODC-BY; constraint-style instructions, the skill
IFEval measures) and the test_sft split of HuggingFaceH4/ultrachat_200k (MIT; first user turn). Decontaminated
against google/IFEval (the retention benchmark): drop a prompt sharing an 8-word run with any IFEval prompt or with
word-trigram Jaccard >= 0.3 to one. Rows: {"prompt": [{"role": "user", "content": ...}], "source", "id"}.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

from huggingface_hub import hf_hub_download


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def ngrams(ws: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(ws[i:i + n]) for i in range(len(ws) - n + 1)}


class Decontam:
    def __init__(self, refs: list[str]):
        self.g8: set[tuple[str, ...]] = set()
        self.tri: list[set[tuple[str, ...]]] = []
        for r in refs:
            w = words(r)
            self.g8 |= ngrams(w, 8)
            self.tri.append(ngrams(w, 3))

    def hit(self, text: str) -> str | None:
        w = words(text)
        if ngrams(w, 8) & self.g8:
            return "8gram"
        t = ngrams(w, 3)
        if t and any(len(t & r) / len(t | r) >= 0.3 for r in self.tri if r):
            return "trigram_jaccard"
        return None


def load_parquet(repo: str, filename: str) -> list[dict]:
    import pyarrow.parquet as pq
    return pq.read_table(hf_hub_download(repo, filename, repo_type="dataset")).to_pylist()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-if", type=int, default=1000)
    ap.add_argument("--n-chat", type=int, default=1000)
    ap.add_argument("--max-chars", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    ifeval = [json.loads(l)["prompt"] for l in
              Path(hf_hub_download("google/IFEval", "ifeval_input_data.jsonl", repo_type="dataset")).read_text().splitlines()
              if l.strip()]
    dc = Decontam(ifeval)

    tulu = load_parquet("allenai/tulu-3-sft-personas-instruction-following", "data/train-00000-of-00001.parquet")
    tulu_prompts = [r["prompt"] for r in tulu if r.get("prompt")]
    chat = load_parquet("HuggingFaceH4/ultrachat_200k", "data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet")
    chat_prompts = [r["prompt"] for r in chat if r.get("prompt")]

    out, dropped = [], {}
    for source, pool, n in (("tulu3-personas-if", tulu_prompts, a.n_if), ("ultrachat-test_sft", chat_prompts, a.n_chat)):
        rng.shuffle(pool)
        kept = 0
        for p in pool:
            if kept >= n:
                break
            if len(p) > a.max_chars:
                continue
            why = dc.hit(p)
            if why:
                dropped[f"{source}:{why}"] = dropped.get(f"{source}:{why}", 0) + 1
                continue
            out.append({"id": hashlib.sha1(p.encode()).hexdigest()[:16], "source": source,
                        "prompt": [{"role": "user", "content": p}]})
            kept += 1
    Path(a.out).expanduser().parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).expanduser().write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    print(f"{len(out)} prompts -> {a.out}; dropped vs IFEval {dropped}")


if __name__ == "__main__":
    main()
