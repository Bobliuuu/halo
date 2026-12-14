#!/usr/bin/env python
"""Halo's eval_env.py with the web_research environment registered: every flag of
scripts/environments/inference/eval_env.py applies. Also generates teacher trajectories (point --base_url at any
OpenAI-compatible endpoint and pass --save_trajectories).

    python -m webagent.run_eval --env_type web_research --dataset <hf-id> --split test \\
        --context_fields aliases injection --group_by family \\
        --base_url http://localhost:8000/v1 --model <served-name> --num_examples 0 \\
        --save_trajectories out/traj.jsonl
"""

import webagent.env  # noqa: F401  registers web_research
from scripts.environments.inference.eval_env import main

if __name__ == "__main__":
    main()
