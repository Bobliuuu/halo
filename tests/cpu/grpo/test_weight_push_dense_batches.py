"""The dense push gathers consecutive FSDP2 shards in one all-gather per batch: every full tensor equals its own
``full_tensor()``, bit for bit and in param order, uneven and empty shards included, with a replicated param between
batches still gathered on its own."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from torch.distributed.tensor import Replicate, Shard, distribute_tensor, init_device_mesh

from halo.trainers.grpo.rollout import weight_push
from tests.common.gloo import run_gloo_ranks

WORLD_SIZE = 2
# Rows 5 and 1 split unevenly over 2 ranks (3+2, 1+0); a 1-D tensor; one replicated param between two batches.
SHAPES = {"a": (5, 3), "b": (4, 2), "c": (1, 7), "d": (6,), "r": (3, 3), "e": (2, 5), "f": (7, 4)}


class _Dense(nn.Module):
    def __init__(self):
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        for name, shape in SHAPES.items():
            self.register_parameter(name, nn.Parameter(torch.randn(*shape, generator=generator, dtype=torch.bfloat16)))


def _worker(rank: int, out_dir: str, batch_bytes: int) -> None:
    mesh = init_device_mesh("cpu", (WORLD_SIZE,))
    model = _Dense()
    for name, param in list(model.named_parameters()):
        placement = Replicate() if name == "r" else Shard(0)
        setattr(model, name, nn.Parameter(distribute_tensor(param.data, mesh, [placement])))
    weight_push._DENSE_BATCH_BYTES = batch_bytes
    pushed = list(weight_push._iter_dense_full(model, {}, {}, set()))
    expected = [(name, param.data.full_tensor()) for name, param in model.named_parameters()]
    names_match = [name for name, _ in pushed] == [name for name, _ in expected]
    values_match = all(
        torch.equal(got, want) and got.shape == want.shape
        for (_, got), (_, want) in zip(pushed, expected, strict=True)
    )
    with open(f"{out_dir}/result_{rank}.txt", "w") as f:
        f.write(f"{names_match} {values_match}")


def _run(tmp_path, batch_bytes: int) -> set[str]:
    run_gloo_ranks(_worker, WORLD_SIZE, str(tmp_path), batch_bytes)
    return {(tmp_path / f"result_{rank}.txt").read_text() for rank in range(WORLD_SIZE)}


def test_batched_full_tensors_equal_each_full_tensor_in_order(tmp_path):
    assert _run(tmp_path, 1 << 20) == {"True True"}


def test_a_batch_cut_at_every_param_still_equals_each_full_tensor(tmp_path):
    assert _run(tmp_path, 1) == {"True True"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
