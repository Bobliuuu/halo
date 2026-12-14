# Submission

## Track

- Track: opt-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Category (optimization tracks): weight-sync
- Reference row (optimization tracks): gpt-oss-20b-weight-sync-ep2
- Best-use tracks: modal
- Team lead: @Bobliuuu
- Branch of the public fork that holds the final code: opt-gpt-oss-weight-sync

## What changed and why

The trainer-to-vLLM weight push waited for vLLM's HTTP reply to every ~1 GiB chunk (receive, `load_weights`, device
sync) before it gathered the next EP layer, so about 50 round trips ran end to end. The vLLM client now declares chunk
k+1 as soon as chunk k's NCCL broadcast has retired, which proves the engine is already inside k's update call. A chunk
pipelines only if it is larger than NCCL's FIFO capacity, so its retirement really does prove receipt. Replies are read
before `/finish_weight_update`, and a failed call aborts the transport (`halo/weight_sync/clients/base.py`). The update
also opens on a thread beside the first gathers (`update_stream.py`), and chunks are 4 GiB. The dense weights are
gathered in one `all_gather_into_tensor` per 256 MiB instead of one `full_tensor()` per parameter (`weight_push.py`). The
EP expert gather to the forwarding rank is one all-gather into the result instead of zero-filled 64 MiB SUM-reduces
(`halo/runtime/collectives.py`). Snapshots are waited on only before the quiesce, each layer's gather waits only for the push's start, a sender
thread declares, packs and broadcasts so the gather loop only hands chunks off, and online GRPO starts the
update's open when its optimizer step starts (overlapped there, outside the measured span). The same bytes go
on the wire.

## Result

Measured with the kit's own `compare.py rl` on 3x B300 (vLLM 0.32.0 on one GPU, the trainer at EP2 on two), base e4048dd7 and
head 0aadc8bb from a fresh clone, 10 launches in ABBA order (5 per arm), seed 42, each scored by the base tree's `rl_metrics.py`:

- **0.553 s -> 0.222 s per weight push (2.49x)**: `rl_metrics.py` seconds_per_sync, the median over steps 3-20.
- Every push including the first two, beside it: 0.569 -> 0.239 s, 2.38x.
- The kit's own block in submission.yaml: 1.81 -> 4.50 syncs/s.
- Exact-push test on both arms: served log-probs unchanged by a no-op push (0 of 2,025 positions differ, bar 1e-5), and
  the trained weights are served after a push. Every repeat passes the workload, reward, log-prob gap and generation length checks.

Verified (public id fr-104b7723baa6); caveats: a weight-sync speed claim for this kit and this hardware only (per weight push, not the
training step's wall time); two earlier attempts under previous pre-registrations were void by their own rules and none of
their figures is used; an earlier development measurement on B200 is in the notes, labelled unverified.

## How to reproduce

```bash
torchrun --nproc_per_node=2 scripts/training/grpo/online.py \
  scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --output_dir=<empty dir>
```

Run it beside the vLLM server of the row's notes (rows.yaml, gpt-oss-20b-online-grpo-ep2), and score it with
`rl_metrics.py --sync`. It needs 3 GPUs; it was measured on B300 and takes about 8 minutes (unverified) per launch, server boot
included. `HALO_WEIGHT_SYNC_PHASE_LOG=1` logs each push's phases.

## What it builds on

Nothing beyond Halo 1.3.0 and vLLM 0.32.0's weight-transfer engine.

## Limits

- Trainer side only: the engine still loads chunk by chunk. The broadcast to vLLM, paced by vLLM's consumer, is now
  the largest part of a push.
- Pipelining is on for a single vLLM client. SGLang and multi-server groups keep the reply-per-chunk path.
- The forwarding rank holds up to two 4 GiB chunks and their packed copy.
- The whole-result expert gather allocates a scratch of the result's size (at most 2 GiB) on the other EP ranks.
- Not measured on H100/H200, or at EP above 2.

## Acknowledgment

- Rules read and accepted by: @Bobliuuu, 2026-12-02
