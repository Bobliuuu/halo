#!/usr/bin/env python
"""Halo's environmental GRPO trainer with web_research registered (custom.md, "Register it")."""

import webagent.env  # noqa: F401  registers web_research
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    with_distributed_teardown(main)()
