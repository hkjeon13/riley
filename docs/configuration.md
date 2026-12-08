# Configuration

Use `riley serve --help` for the command-line options. The defaults in the
capacity table apply to a direct CLI launch. The image adds the defaults
listed under [Container defaults](#container-defaults).

## Capacity

| Option | Default | Meaning |
|---|---|---|
| `--model PATH` | required | Checkpoint directory |
| `--model-id ID` | source model name | Name clients put in `"model"` |
| `--bind ADDRESS` | `127.0.0.1:8080` | Listener address |
| `--device ORDINAL` | 0 | CUDA device |
| `--max-active-sequences N` | 8 | Requests generating at the same time |
| `--http-workers N` | max(8, max-active-sequences) on native serving | Positive number of HTTP workers. Each active stream occupies a worker through delivery. The GPU active sequence limit is configured separately. |
| `--max-waiting-requests N` | 64 | Queue length; further requests get 429 |
| `--max-sequence-tokens N` | checkpoint maximum | Prompt plus output tokens per request |
| `--request-timeout-ms MS` | 120,000 | Generation deadline after backend submission, from 1 to 3,600,000 milliseconds. Applies to both streaming and non-streaming requests. |
| `--max-output-tokens N` | min(1024, context − 1) | Upper bound for `max_tokens` |
| `--kv-blocks N` | enough for every active sequence | KV-cache size, in 16-token blocks |
| `--max-weight-bytes N` | 2 GiB (8 GiB with the D128 backend) | Refuse checkpoints larger than this |
| `--api-key-env NAME` | off | Require `Authorization: Bearer` with the value of this environment variable on `/v1/*` |

GPU memory is reserved at start-up from these bounds and does not grow with
load. Lower `--max-sequence-tokens` and `--max-active-sequences` to what you
actually serve: with Qwen2.5-3B, 32 sequences of 1,024 tokens use about 8.5 GiB.

A long context multiplies this. Qwen3-4B with 32 sequences of 8,192 tokens
needs about 48 GiB of KV alone and fails with `op=kv_cache_write` on a 40 GB
GPU. Pass `--kv-blocks` to serve the same limits from less memory; sequences
then wait for blocks instead of being promised their whole context up front.

## Container defaults

The CUDA 12.4 distribution entrypoint fills in the following options when
they are omitted. Explicit options passed to the wrapper take precedence.
[Entrypoint](../deploy/docker/entrypoint.sh) · [CPU contract tests](https://github.com/hkjeon13/riley/blob/596973bf4146a5f7615a77dcb9295ed319b3bb0f/ci/tests/test_distribution_entrypoint.py)

| Option | Image default |
|---|---|
| `--bind` | `RILEY_BIND`, or `0.0.0.0:8080` |
| `--inference-profile` | `native-bf16-varlen-v1` |
| `--model-id` | Hub repository name without its revision suffix, bundled preset name, or local directory basename |
| `--max-weight-bytes` | Sum of the file sizes in `riley-checkpoint.json`, when the manifest is present |

Hub downloads and bundled presets use `RILEY_MODEL_DIR`, which defaults to
`/models`. The selected inference profile supplies the execution defaults
described under [Execution options](#execution-options).

## Step size

Riley runs one *step* at a time. A step contains one row per decoding request
plus as many prompt tokens as fit.

| Option | Default | Meaning |
|---|---|---|
| `--batch-token-budget N` | 512 | Rows per step |
| `--prefill-chunk-tokens N` | 512 | Prompt tokens one request may add to a step |
| `--batch-shape-policy` | `fixed-max` | `power-of-two` runs each step at the smallest listed shape that fits |
| `--batch-shape-buckets LIST` | powers of two | The shapes used by `power-of-two` |
| `--prefill-plateau-rows LIST` | off | See below |

A larger budget finishes prompt bursts in fewer steps (better tail
time-to-first-token) but makes every step that carries prompt tokens slower for
the requests already decoding. For Qwen2.5-3B, 256 was the best trade-off.

`--prefill-burst-steady-budget N` keeps steps at N rows while more than
`--prefill-burst-max-decode-rows` rows are decoding and opens the whole budget
otherwise. With `--prefill-burst-min-prompt-tokens M` the budget also opens only
while a ready prompt has at least M tokens left, or a prompt of at least M
tokens has started (its last chunk keeps the wide step), so short prompts that
arrive together keep the steady size. For Qwen2.5-7B on an A100, a budget of 512 with
`--prefill-burst-steady-budget 256 --prefill-burst-max-decode-rows 0
--prefill-burst-min-prompt-tokens 512` cut a lone 3,500-token prompt's TTFT by
about 4 % and cost short prompts about 0.6 ms
([serving validation](serving-validation.md#prompt-speed)). Outputs do not
change.

For a long-context server (`--max-sequence-tokens` above 1,024) that receives
RAG-sized prompts, a burst to 1,024 rows works better: `--batch-token-budget
1024 --prefill-chunk-tokens 1024`, buckets ending in `...,256,512,1024`,
`--prefill-burst-steady-budget 256 --prefill-burst-max-decode-rows 32
--prefill-burst-min-prompt-tokens 512`. For Qwen2.5-7B this cut TTFT by 11–26 %
on 2,000–7,000-token prompts. Requests decoding next to such a prompt pay for
it: TPOT at 8 clients rose from 16.6 to 19.6 ms
([serving validation](serving-validation.md#prompt-steps-of-1024-rows)).
`fixed-tile-unsplit-v1` accepts budgets up to 2,048 (on a context of at most
8,192 tokens).

Since 2026-12-07, a server with `--inference-profile native-bf16-varlen-v1`
and an explicit `--max-sequence-tokens` above 1,024 and at most 8,192 takes
these step options unless any step option is given: `--batch-token-budget
1024 --prefill-chunk-tokens 1024`, buckets ending in `...,256,512,1024`,
`--prefill-burst-steady-budget 512 --prefill-burst-max-decode-rows 0
--prefill-burst-min-prompt-tokens 512`, and `--prefill-order
shortest-first-v1`. Steps grow to 1,024 rows only while nothing decodes and to
512 while requests decode, and prompts with fewer remaining tokens go first.
On an RTX 4090 with Qwen2.5-0.5B this reached the first token sooner than vLLM
0.27.1 on every long-prompt cell measured (rag-c8 TTFT p50 39 against 58 ms)
with the same time per token; outputs do not change
([plan](latency-plan/phase-1-scheduler.md)). Give any step option to keep
the previous behaviour.

`--prefill-order arrival|shortest-first-v1` chooses the prompt order directly,
and `--admission-lookahead N` lets up to N waiting requests that fit start
behind a request that waits for KV room (off by default: it lowers the median
first token under KV pressure but raised the 95th percentile in one cell).

`--prefill-plateau-rows` exists because step cost is not smooth in the row
count: with Qwen2.5-3B on an RTX 4090 a step costs about 1 ms more from row 129
and again from row 193. With `--prefill-plateau-rows 128,192`, a step that
would end just past such a boundary leaves those few prompt tokens for the next
step. A request waits at most once and its output does not change. The
boundaries depend on model and GPU, so measure before using other values.

## Execution options

Most remaining options select between an original implementation and a faster
one. They are grouped here by what they do to the output.

**Bit-identical to the default path** — same tokens, same logits:

| Option | Fast value | What it does |
|---|---|---|
| `--execution-completion` | `iteration-batch` (default) | Wait for the GPU once per step, not once per kernel |
| `--mlp-activation` | `fused-silu-multiply-v1` | SiLU and gate multiply in one kernel |
| `--query-key-rope` | `fused-split-v1` | RoPE inside the Q/K/V split kernel |
| `--kv-cache-write` | `fused-split-v1` | KV-cache write inside the same kernel |
| `--lm-head-rows` | `output-rows-v1` | Compute logits only for rows that emit a token |
| `--gemm-algorithm-selection` | `bit-equivalent-table-v1` | Per row count, use the fastest GEMM algorithm that reproduces the reference algorithm's bytes |
| `--decode-step-graph` | `capture-v1` | Record steps as CUDA graphs and replay them |
| `--sampling-backend` | `gpu-greedy` | Greedy token selection on the GPU |

**Different rounding, still independent of batching** — a request's output is
the same whatever else is in the batch, but may differ from the default path
in the last bits:

| Option | Value | What it does |
|---|---|---|
| `--residual-rmsnorm` | `fused` | Residual add and RMSNorm in one kernel |
| `--mlp-residual-norm` | `fused-next-norm-v1` | MLP residual add fused with the next norm |
| `--projection-bias-backend` | `merged-qkv-strict-staged-v1` | One GEMM for Q, K and V |
| `--gemm-reduction-policy` | `first-heuristic-split-k-v1` | A faster cuBLASLt reduction order, fixed for all row counts |
| `--decode-attention-backend` | `native-bf16-paged-split-gqa-d128-two-stage` | Paged attention for Qwen2.5-3B (16 query heads, 2 KV heads, head size 128) |
| `--decode-attention-merge` | `global-max-v1` | Merge attention pages in one kernel |
| `--decode-attention-producer` | `tensor-core-v1` | Compute attention pages with tensor-core arithmetic |

The component reference path is scoped to its qualified attention geometry.
For long conversations with Qwen2.5-7B-Instruct on a 40 GB A100, select
`--inference-profile native-bf16-prefix-32k-v1`. It uses page attention, a
32,768-token context, a 2,048-token output limit, eight active slots, 4,096
physical KV blocks and up to 2,048 retained prefix blocks. The prefill and
batch budgets are both 256 rows. Explicit CLI options override these values.
Concurrent requests share the physical pool. The measured continuation cases
used one active request at a time. [Agent continuation measurements](agentic-serving/02-prefill-and-reuse.md)

`--inference-profile native-bf16-prefix-32k-tile-v1` is the same configuration
with fixed-tile attention instead of page attention. It changes output bytes
relative to the page profile (both stay independent of batching). On an RTX
4090 with Qwen2.5-0.5B it reached the first token 3–5 times sooner at 7K–28K
prompt tokens (28K: 2.71 to 0.55 s). Fixed-tile attention accepts these
geometries up to 8,192 context tokens with 2,048 rows and 32 sequences, up to
32,768 with 512 rows and 8 sequences, or up to 131,072 with 32 rows and 2
sequences. The 32K tile profile defaults to 256 rows. On Qwen2.5-0.5B,
allowing 512 when no requests were decoding used an additional 209 MiB at
startup. To reproduce the measured configuration, add the following flags to
the 32K tile profile. [4090 benchmark](latency-plan/4090-followup.md#phase-5-32k-prefill)

```sh
--batch-token-budget 512 --prefill-chunk-tokens 512 \
--prefill-burst-steady-budget 256 --prefill-burst-max-decode-rows 0 \
--prefill-burst-min-prompt-tokens 512 \
--batch-shape-buckets 1,2,4,8,16,24,32,48,64,80,96,112,128,144,160,176,192,208,224,240,256,512
```

The `native-bf16-varlen-v1` profile selects fixed-tile attention for supported
64- and 128-dimensional heads. Explicit options take precedence over the
profile values below. The direct CLI defaults to `immediate-v1` event
publication when no profile or explicit value is supplied.

| Option | `native-bf16-varlen-v1` default |
|---|---|
| `--native-attention-mode` | `fixed-tile-unsplit-v1` |
| `--max-sequence-tokens` | `1024` |
| `--batch-token-budget` | `256` |
| `--prefill-chunk-tokens` | `256` |
| `--event-publication` | `after-submit-v1` |

For long prompts, the fixed-tile route supports up to 8,192 context tokens and
1,024 rows per step in the measured configuration. To expand the context, pass
`--max-sequence-tokens 8192` within the checkpoint's supported range. Set the
step and prefill budgets and the bucket list together when using a wider step.
The profile sets prefill plateau boundaries at 128 and 192 rows. Each boundary
must be below the step budget. For a 192-row step budget, set
`--prefill-plateau-rows 128` and end the batch shape bucket list at 192.
[Profile source](../crates/riley-server/src/inference_profile.rs) · [Long-prompt measurements](serving-validation.md#prompt-steps-of-1024-rows)

`--attention-kv-chunk-tokens N`, a multiple of 16 with default 512 (1,024 before
2026-11-05), sets where this attention cuts a row's context. Without it,
models with two KV heads or fewer cut generated tokens' context at 256 and
prompt tokens' at 512; an explicit `N` applies to both. Smaller parts give
a decoding row at long context more parallel work. Rows that fit in one part keep the same
bytes, and a server whose context is no longer than `N` skips the split
([measurements](serving-validation.md#long-context)).

On the native CUDA serving path, `--startup-warmup step-shapes-v1` runs internal
greedy requests before the server accepts connections. The default is
`disabled`. Warmup adds to startup time, and the exercised shapes depend on the
model and scheduler configuration. The `batch_shapes` counters in `/metrics`
show which buckets have run.

For a native single-GPU server using power-of-two or explicit dense row buckets,
`--step-time-target-ms 3.0` sets a best-effort GPU duration for iterations
containing both prefill and decode. With startup warmup enabled, the server
submits three single-output prompts per eligible bucket after its usual shape
warmup. During serving, each bucket uses the median of its three most recent
mixed GPU timings, falling back to its measured full-width prefill times. The
largest affordable measured width is capped by the existing burst policy.
An unmeasured table leaves the ordinary budget in effect. An explicit
`--startup-warmup disabled` skips startup calibration and learns from traffic.

When the target is shorter than a feasible mixed step, the scheduler leaves
room for ready decoders and at least one prompt row within the ordinary
budget. After eight consecutive small prefill chunks the first ready prompt
can use a wider step. Pure decode and pure prefill retain their usual planning
rules. Set a target only when the measured streaming latency and first-token
trade-off suits the workload. [4090 measurements](../benchmarks/evidence/20261208-step-time-4090/README.md)

Within `batch_shapes.by_phase`, `prefill_only`, `decode_only`, and `mixed` each
report `iterations`, `prefill_tokens`, `decode_tokens`, and `gpu_execution_ns`.
These counters accumulate committed iterations over the life of the process.
Prefill tokens count computed prompt rows and exclude cached rows. Decode
tokens count input rows scheduled for generation. Each iteration contributes
its runtime-reported GPU duration once. For a mixed iteration that duration
covers the whole batch. Subtract two scrapes of the same process to measure
work during an interval. Check `batch_shapes.metrics_degraded` before using
the totals. The shutdown report includes the final counters.

## Prefix cache

`--prefix-cache-blocks N` keeps up to N prompt KV blocks for requests that
start with the same tokens. It needs `--decode-attention-producer tensor-core-v1`,
which both `--inference-profile` values set. N blocks are added to the default
`--kv-blocks`; with an explicit `--kv-blocks` the cache shares that pool. It is
off by default. See [prefix-cache.md](prefix-cache.md). With the cache on, a prompt whose
next block another prompt is computing waits for it and reuses it
(`--prefix-cache-inflight wait-v1`, the default with the cache; `compute`
computes a private copy). Prompts sharing a cold 2,000-word prefix reached the
first token 34 % sooner at the 95th percentile.

## Recommended configuration for Qwen2.5-3B

This is the configuration behind [performance.md](performance.md):

```bash
riley serve --model /models/qwen2.5-3b-instruct --model-id qwen3b \
  --max-active-sequences 32 --max-sequence-tokens 1024 --max-output-tokens 128 \
  --max-weight-bytes 8589934592 \
  --batch-token-budget 256 --prefill-chunk-tokens 256 \
  --batch-shape-policy power-of-two \
  --batch-shape-buckets 1,2,4,8,16,24,32,48,64,80,96,112,128,144,160,176,192,208,224,240,256 \
  --prefill-plateau-rows 128,192 \
  --decode-attention-backend native-bf16-paged-split-gqa-d128-two-stage \
  --decode-attention-merge global-max-v1 \
  --decode-attention-producer tensor-core-v1 \
  --projection-bias-backend merged-qkv-strict-staged-v1 \
  --gemm-reduction-policy first-heuristic-split-k-v1 \
  --gemm-algorithm-selection bit-equivalent-table-v1 \
  --residual-rmsnorm fused --mlp-activation fused-silu-multiply-v1 \
  --mlp-residual-norm fused-next-norm-v1 \
  --query-key-rope fused-split-v1 --kv-cache-write fused-split-v1 \
  --lm-head-rows output-rows-v1 --decode-step-graph capture-v1 \
  --sampling-backend gpu-greedy
```

With this configuration, each prompt produced exactly one output across
concurrency 1 to 32 in every measured run, and 11 of 15 test prompts produced
the same tokens as Hugging Face Transformers; the other four diverge at a
position where the reference's two best logits are within 0.25 of each other.

## The reference-exact route

A build with the `hf-exact-probe` feature adds
`--numerics-profile hf-eager-qwen-p2048-o128-probe-v1`. It serves one request
at a time (2,048-token prompt, up to 128 greedy output tokens) and reproduces
the Hugging Face Transformers BF16 output byte for byte, logits included. It is
a correctness anchor, not a serving mode: it is several times slower.
