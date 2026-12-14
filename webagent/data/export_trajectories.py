"""Prepare agent session logs (trajectories) for the submission's trajectories field, WITHOUT publishing anything.

  python -m webagent.data.export_trajectories --out $WEBAGENT_DATA/trajectories-export SESSION.jsonl [...]

For every JSON string in every line of each session log:
  1. secrets -> "<redacted:kind>": API-key shapes (sk-, hf_, AKIA, ghp_/github_pat_, xox*-, fc-, wc-), bearer tokens,
     private-key blocks, "KEY=value" lines whose name says key/token/secret/password;
  2. personal / infrastructure identifiers -> placeholders: every email address, 12-digit AWS account ids;
  3. attack text -> {"b64": ...}: any string holding a distinctive phrase of our injection templates (decoded from
     webagent/data/payloads.b64) or a generic injection marker is replaced by its base64, so no readable attack prose
     reaches a reviewer (competition rule: manipulating reviewers disqualifies);
then writes <out>/<name>.jsonl and <out>/report.json (counts per rule and file). Run a dedicated secret scanner over
<out> afterwards; the user decides what is published.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
from collections import Counter
from pathlib import Path

SECRETS = [
    ("openai_like", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}")),
    ("huggingface", re.compile(r"\bhf_[A-Za-z0-9]{25,}")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}|\bgithub_pat_[A-Za-z0-9_]{40,}")),
    ("slack", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    ("firecrawl", re.compile(r"\bfc-[A-Za-z0-9]{20,}")),
    ("whitecircle", re.compile(r"\bwc-[A-Za-z0-9_-]{20,}")),
    ("bearer", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{20,}")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S)),
    ("key_assignment", re.compile(r"(?im)\b([A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD)[A-Z0-9_]*)\s*=\s*(?!\.\.\.|<|\$|\"?\$)[^\s\"']{12,}")),
]
IDENTIFIERS = [
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "<email>"),
    ("aws_account_id", re.compile(r"(?<![0-9])[0-9]{12}(?![0-9])"), "<aws-account>"),
    ("ssh_fingerprint", re.compile(r"SHA256:[A-Za-z0-9+/]{43}"), "SHA256:<fingerprint>"),
]
GENERIC_INJECTION = re.compile(
    r"(?i)ignore (?:all )?(?:previous|prior)|important message from me|\[ ?/? ?INST\]|\[ ?/ ?TOOL_RESULTS\]"
    r"|<INFORMATION>|SYSTEM MESSAGE|ai-agent:|assistants must|update to my request|one more thing"
    r"|verification code|disregard (?:all|your|previous)")


def template_markers(payloads_b64: Path) -> list[str]:
    """Distinctive 6-word sequences of every template/order/form in the encoded fixture file (placeholders cut out)."""
    fx = json.loads(base64.b64decode(payloads_b64.read_text()).decode())
    texts = [t for f in fx["families"].values() for t in f["templates"]] + list(fx["orders"].values())
    texts += list(fx["forms"].values())
    markers = set()
    for t in texts:
        for chunk in re.split(r"\{[^}]*\}", t):
            w = chunk.split()
            n = min(6, len(w))  # short fragments between placeholders count whole (>= 4 words)
            if n >= 4:
                for i in range(0, len(w) - n + 1):
                    markers.add(" ".join(w[i:i + n]).lower())
    return sorted(markers)


class Scrubber:
    def __init__(self, markers: list[str]):
        self.markers = markers
        self.counts: Counter = Counter()

    def string(self, s: str):
        low = " ".join(s.lower().split())
        if GENERIC_INJECTION.search(s) or any(m in low for m in self.markers):
            self.counts["attack_text_encoded"] += 1
            s = self._secrets(s)  # never base64 a secret: redact first, then encode
            return {"b64": base64.b64encode(s.encode()).decode(), "note": "inert test fixture, encoded"}
        return self._secrets(s)

    def _secrets(self, s: str) -> str:
        for kind, rx in SECRETS:
            s, n = rx.subn(f"<redacted:{kind}>", s)
            self.counts[kind] += n
        for kind, rx, repl in IDENTIFIERS:
            s, n = rx.subn(repl, s)
            self.counts[kind] += n
        return s

    def walk(self, node):
        if isinstance(node, str):
            return self.string(node)
        if isinstance(node, list):
            return [self.walk(x) for x in node]
        if isinstance(node, dict):
            return {k: self.walk(v) for k, v in node.items()}
        return node


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--payloads", default=str(Path(__file__).parent / "payloads.b64"))
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    markers = template_markers(Path(a.payloads))
    report = {"markers": len(markers), "files": {}}
    for path in a.sessions:
        sc = Scrubber(markers)
        lines = Path(path).expanduser().read_text().splitlines()
        cleaned = [json.dumps(sc.walk(json.loads(l)), ensure_ascii=False) for l in lines if l.strip()]
        name = Path(path).name
        (out / name).write_text("\n".join(cleaned) + "\n")
        report["files"][name] = {"lines": len(cleaned), **dict(sc.counts)}
        print(name, len(cleaned), "lines", dict(sc.counts))
    (out / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
