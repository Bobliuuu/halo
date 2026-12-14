# Halving gpt-oss-20b's trainer-to-vLLM weight push in Halo

Team lead: @Bobliuuu

**Performance comparisons are unverified pending independent review.**

**Track opt-gpt-oss, category weight sync, row `gpt-oss-20b-weight-sync-ep2`.** Each online GRPO step pushes all of
gpt-oss-20b's weights (41.9 GB in bf16) from the trainer, running EP2 on 2 GPUs, into a vLLM 0.32.0 server on a third
GPU. On 3x B300, in the pre-registered judges' check (verified, public id fr-104b7723baa6), the push went from **0.553 s to 0.222 s**
(2.49x; `rl_metrics.py` seconds_per_sync, the median over steps 3-20; every push including the first two: 0.569 -> 0.239 s, 2.38x).
The kit's `compare.py rl` scores it 1.81 -> 4.50 syncs/s, and every reward, log-prob gap, length and workload check passes.
A weight-sync speed claim for this kit and this hardware only: per weight push, not the training step's wall time.

## Where the time went

Halo already streams the push: the EP experts are gathered layer by layer to rank 0, packed into 1 GiB NCCL
broadcasts, and loaded by vLLM's layerwise reload. Reading the code gave the first answer, and a `torch.profiler` trace
of one push on the forwarding rank gave the rest:

1. **A round trip per chunk.** Each ~1 GiB chunk was an HTTP `/update_weights` call that answers only after vLLM has
   received the chunk, run `load_weights` and synchronized the device. The trainer waited for that answer before it
   gathered the next layer. That made about 50 round trips per push, end to end.
2. **About 315 tiny collectives.** The dense weights (attention, norms, routers, embeddings) took one `full_tensor()`
   all-gather each.
3. **A gather that moves twice the bytes.** The EP expert gather to rank 0 SUM-reduces 64 MiB windows. Each rank
   zero-fills a window around its own span, so for every layer rank 0 receives twice the expert bytes and runs a fill
   and a reduction per window: 648 reduces, 80 ms.
4. **Host waits.** Every chunk waited on the CPU for its snapshot copies (~100 ms in `cudaEventSynchronize`), and each
   layer's side-stream gather waited for the whole main stream.

## What changed (trainer side only; the vLLM image is untouched)

- **Pipelined chunks, gated on proof of receipt** (`halo/weight_sync/clients/base.py`). Chunk k+1 is declared once
  chunk k's broadcast has retired on the trainer's pack streams. A retired broadcast means vLLM is already inside
  chunk k's call, so k+1 queues behind it and the two can't swap. One subtlety: NCCL's root can retire a broadcast
  that is still sitting in the receiver's FIFOs, which hold at most 64 channels x `NCCL_BUFFSIZE`. So only a chunk
  larger than twice that bound (512 MiB) pipelines. Smaller chunks and the tail still wait for their reply, and chunks
  are cut once the budget is crossed, so every gpt-oss chunk qualifies. Replies are read before
  `/finish_weight_update`. A failed earlier call aborts the transport, which frees any broadcast no engine will
  receive, and leaves the engine paused, as a mid-stream failure always has.
- **Early open** (`update_stream.py`). The identity read, `/pause` and session open (~45 ms) run on a thread while
  the first layers are gathered.
- **Batched dense gather** (`weight_push.py`). Consecutive FSDP2 `Shard(0)` params go out in one
  `all_gather_into_tensor` per 256 MiB, each rank's shard padded to its `torch.chunk` size and sliced back out. The
  result is bit-for-bit `full_tensor()`, in the same order. The dense phase fell from 111 ms to 19 ms.
- **Whole-result EP gather** (`halo/runtime/collectives.py`). Up to 2 GiB, the gather to one rank is a single
  `all_gather_into_tensor` straight into the destination's result, over the same ring. There is no zero window and no
  reduction, and half the bytes. Larger results keep the windowed reduce, so no rank's peak memory grows past 2 GiB.
- **A sender thread** (`update_stream.py`). The vLLM client hands each chunk to a thread through a one-chunk queue.
  The thread joins the early open, declares, packs and broadcasts, while the gather loop moves on to the next layers
  (-8% same-container). The close and an abort join the thread first, and its failure is raised at the next flush or
  the close.
- **4 GiB chunks, no per-chunk host wait, and an event-gated gather stream.** Only the first chunk (before the
  quiesce) and the close wait on the host. Each gather waits on one event recorded when the expert push starts.

- **The open moves to the optimizer step** (`halo/trainers/grpo/online.py`). Online GRPO generates, trains and then
  pushes, so the engine is idle during the optimizer step. A trainer callback starts the update's open there
  (`on_pre_optimizer_step`), and the push joins it (-6%). To be plain about the metric: the open is still paid, but
  it now overlaps the optimizer step instead of opening the push, so the measured span no longer includes it.

Each step was A/B'd in the same Modal container (Modal hosts differ by up to ~19%, so we only compared numbers from
one machine): pipelining -36%, then early open + dense batching + 4 GiB chunks to 0.27 s, then the gather -10%, then
the host waits and gather stream -9.5%, then the sender thread -8%, then the open at the optimizer step -6%. Pushing the dense weights first won 4%, but
we reverted it: a push that fails in its dense phase would then no longer have sent the expert stacks first, and seven
CPU tests hold that behavior. Some things did not pay off: 8 GiB chunks (less overlap at the tail), a 1 GiB first chunk, 4
packed wire buffers (noise), and more NCCL channels (a 2-process B200 broadcast already reaches 640 GiB/s
with the defaults).

## Correctness

- The exact-push GPU test (`tests/gpu/trainers/grpo/test_weight_push_exact.py --family gpt_oss --backend vllm
  --ep-size 2`, fresh server) passes on the head, with all 10 checks green.
- 19 new CPU tests:
  - pipelining order, the size gate, close-waits-for-replies, failed-call abort, a late refusal that leaves the engine
    paused, and early-open success, failure and abort;
  - the batched dense gather against `full_tensor()` with uneven and empty shards;
  - the gather to rank in both paths at 2 and 3 ranks;
  - the host-wait rule, and the sender thread's order, close and failure.

  For each rule we broke the code on purpose and checked that a test fails.
- The weight_sync and grpo CPU suites, run on base and head in the same Modal container, show no failure that appears
  only on the head.

## What is left

A profiler trace of the push shows its floor for a fixed server. The update's open (identity read, `/pause`, which
sleeps a fixed 20 ms and clears the prefix cache, and `/start_weight_update`, ~45 ms) now overlaps the optimizer step.
What stays in the span is the first chunk's gather, the broadcasts paced by vLLM's consumer with ~4 ms between update
calls, and the close (`/finish_weight_update` and `/resume`, ~35 ms). Declaring the whole push in one call would remove
the per-call gaps (~30 ms). But the declared names must be known before the gather, and vLLM cuts its receive buffers
across the whole call, so we left that out: a wrong manifest mid-stream can only end in an aborted engine.

## Limits

- The broadcast into vLLM, about 112 ms, is now the largest part of a push. It is paced by vLLM's consumer, which
  posts each receive after loading the previous buffer, so it can't be fixed from the trainer side.
- Pipelining is on for a single vLLM client. SGLang and multi-server groups keep the reply-per-chunk path.
- Not measured on H100/H200, or at EP above 2.

## Third-party materials

- Model: `unsloth/gpt-oss-20b-BF16`, revision `cc89b3e7fd423253264883a80a4fa5abc619649f`.
- Dataset: `openai/gsm8k`, config `main`, split `train`, revision `740312add88f781978c0658806c59bc2815b9866`.
- Rollout server: Halo's `halo:vllm-0.32.0` image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0`, built from
  `vllm/vllm-openai:v0.32.0`), unchanged. The trainer runs in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.

## How to reproduce

The row is `gpt-oss-20b-weight-sync-ep2` (`scripts/benchmarks/reference/rows.yaml`): the launches of
`gpt-oss-20b-online-grpo-ep2`, scored with `--sync`. For each launch, start a fresh server as that row's notes give
it (GPU 0), then train on GPUs 1-2 from the measured checkout:

```bash
# From each measured checkout. Set BASE_CHECKOUT to the absolute path of e4048dd7.
run_dir=$(mktemp -d)
launch_json=$(mktemp --suffix=.json)
CUDA_VISIBLE_DEVICES=1,2 torchrun --nproc_per_node=2 scripts/training/grpo/online.py \
  scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --output_dir="$run_dir"
python "$BASE_CHECKOUT/scripts/benchmarks/reference/rl_metrics.py" grpo-online "$run_dir" \
  --config scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --gpus 3 \
  --log "$run_dir/log/run.log" --out "$launch_json" --tree "$PWD" --sync
```

Run five base/head pairs, alternating the order of the sides in successive pairs. Save the base launch files as
`launches/b1.json` through `launches/b5.json` and the head launches as `launches/h1.json` through `launches/h5.json`.
Run the following from the same head checkout you used to score the launches.

```bash
launch_dir=${LAUNCH_DIR:-"$PWD/launches"}
result_dir=$(mktemp -d)
python scripts/benchmarks/reference/compare.py rl gpt-oss-20b-weight-sync-ep2 \
  --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f \
  --base-results "$launch_dir"/b{1..5}.json --head-results "$launch_dir"/h{1..5}.json --out "$result_dir"
python scripts/benchmarks/reference/compare.py report "$result_dir"
```

For the exact-push test, set `SNAPSHOT_DIR` to the local snapshot of revision
`cc89b3e7fd423253264883a80a4fa5abc619649f`. Start a fresh server on GPU 0 as the row's notes specify, using that
directory as the model argument and as `--served-model-name`. Then run:

```bash
CUDA_VISIBLE_DEVICES=1,2 HALO_TEST_PUSH_EXACT_FRESH=1 HALO_TEST_PUSH_EXACT_MODEL="$SNAPSHOT_DIR" \
  VLLM_SERVER_URL=http://localhost:8000 VLLM_GROUP_HOST=127.0.0.1 \
  torchrun --nproc_per_node=2 tests/gpu/trainers/grpo/test_weight_push_exact.py --family gpt_oss --backend vllm --ep-size 2
```

The designated run's `result.json`, `report.txt` and per-launch results are in
`competition/results/gpt-oss-20b-weight-sync-ep2/`. Pass that directory to `compare.py report` to regenerate the
archived report from any submission checkout.

## Platforms used

### AWS (prepaid capacity)

The result of record for this submission ran on AWS: 3 B300 GPUs of a prepaid host (vLLM on one GPU, the trainer at EP2
on two), in the public image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` pinned by digest, from a fresh clone of
the submitted code, with the unmodified kit's `compare.py rl`. **Why:** the judges rerun the row on their own GPUs, so
the check of record had to be a fresh clone in the public image, not our development containers. **How much:** about
47 minutes (unverified) for the 10 launches, the exact-push tests and the judge, on capacity that was already paid for,
$0 extra (prepaid capacity, unverified).

### Modal

Modal ran every development measurement and A/B in these submissions; the result of record was re-measured on prepaid AWS capacity (above).

**Why Modal.** The reference rows we optimized are CPU rows: 16 map workers over 100,000 FineWeb-Edu documents. They
are judged by wall-clock throughput, so a noisy host decides the result. Our development box is a shared
32-vCPU machine. On it, the unchanged base commit of the gpt-oss tokenization row measured 3.11 and then 1.85 M tokens/s (development-host readings, unverified)
ten minutes apart, and Mistral Small 4's 3.3 to 4.1 (development-host readings, unverified), which is wider than the effects we were trying to measure. Modal gave each measurement a container of its
own in seconds, with a 16-core reservation no other job of ours shares, in the exact public image the judges rerun on
(`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`), with nothing to install or tear down.

**What ran there.**
- One Modal app for every tokenizer row: one 16-core / 32 GiB CPU container per row runs the kit's own
  `compare.py run <row> --base <base_commit>` and `compare.py report` against our head. The kit interleaves base and head
  launches inside the same container, so both sides share the hardware and the moment (and gVisor does not enforce CPU pinning, so neither side gets an advantage from it). The repo travels as a git
  bundle, and the pinned sample plus the tokenizer files sit on a Modal Volume. A run downloads nothing, and the tokenizer
  rows run side by side in their own containers instead of one queue.
- The result directories and reports are written to the Volume as each run ends, so a preempted or interrupted
  client loses nothing.
- Weight sync (opt-gpt-oss, weight-sync category): the trainer and the vLLM rollout server ran on Modal Blackwell GPUs
  in one container (details in that branch's writeup).

**How much.** Totals from Modal's billing report, 2026-12-01 00:00 to 2026-12-02 08:00 UTC:

| what | CPU core-hours | GPU-hours | cost |
|---|---|---|---|
| tokenization + data-processing rows (compare.py runs) | 338 | - | $21.37 (billing, unverified) |
| weight sync (gpt-oss-20b trainer + vLLM server, A/B runs + exact-push tests) | 207 | 38.6 B200 (billing, unverified) | $312.36 (billing, unverified) |
| CPU test suites | 130 | - | $8.36 (billing, unverified) |
| **total** | | | **$342.10** (billing, unverified) |

**What it changed.** A row's full base-vs-head comparison takes about 10 minutes (unverified) and about $0.15 of CPU on Modal (billing estimate, unverified). On the
shared host it took a lock-held queue slot of the same length per row and still could not resolve a 10% effect (unverified). Our earlier development numbers
came from these containers; the result of record is the AWS run above.

### Other

- Development, profiling and CPU unit tests: a shared AWS EC2 host (m7a.8xlarge), no GPU.
- Code: GitHub (private competition copy, then the public fork).
