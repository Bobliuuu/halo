"""gather_cat_to_rank hands ``dst`` every rank's tensor concatenated in group-rank order, bit for bit, by the whole
all-gather below its size bound and by the windowed reduce above it; a rank that does not receive gets None and stays in
step with its peers."""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist

from halo.runtime import collectives
from tests.common.gloo import run_gloo_ranks

# Odd sizes, so a window boundary falls inside a tensor; one uint8 tensor, whose bytes are its elements.
CASES = [((3, 5, 7), torch.bfloat16), ((1,), torch.float32), ((2, 1000), torch.uint8)]


def _local(rank: int, shape, dtype) -> torch.Tensor:
    generator = torch.Generator().manual_seed(100 + rank)
    return torch.randint(0, 255, shape, generator=generator).to(dtype)


def _worker(rank: int, out_dir: str, world: int, whole_bytes: int, window_bytes: int) -> None:
    collectives._WHOLE_GATHER_BYTES = whole_bytes
    collectives._GATHER_WINDOW_BYTES = window_bytes
    dst = world - 1
    lines = []
    for shape, dtype in CASES:
        got = collectives.gather_cat_to_rank(_local(rank, shape, dtype), None, world, dst=dst)
        want = torch.cat([_local(peer, shape, dtype) for peer in range(world)])
        lines.append(str(got is None) if rank != dst else str(got.dtype == dtype and torch.equal(got, want)))
        # The destination opting out still joins every collective its peers run.
        skipped = collectives.gather_cat_to_rank(_local(rank, shape, dtype), None, world, dst=dst, receive=False)
        lines.append(str(skipped is None))
    dist.barrier()
    with open(f"{out_dir}/result_{rank}.txt", "w") as f:
        f.write(" ".join(lines))


@pytest.mark.parametrize("world", [2, 3])
@pytest.mark.parametrize("whole_bytes,window_bytes", [(1 << 30, 64 << 20), (0, 7)], ids=["whole", "windowed"])
def test_dst_gets_every_ranks_tensor_in_rank_order(tmp_path, world, whole_bytes, window_bytes):
    run_gloo_ranks(_worker, world, str(tmp_path), world, whole_bytes, window_bytes)
    results = {(tmp_path / f"result_{rank}.txt").read_text() for rank in range(world)}
    assert results == {" ".join(["True"] * 2 * len(CASES))}, results


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
