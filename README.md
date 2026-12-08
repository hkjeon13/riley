# Riley

Riley is a Rust-native LLM inference server for NVIDIA GPUs. It serves dense BF16
Llama, Qwen and SmolLM2 checkpoints over an OpenAI-compatible HTTP API. Rust
handles scheduling and KV-cache management. Ahead-of-time CUDA kernels and
cuBLASLt run inference.

[Installation](#installation) · [Usage](#usage) · [Performance](#performance) · [Documentation](#documentation)

## Installation

### Docker

The quickest start is the container image. It needs an NVIDIA driver 550 or
newer and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html),
and carries kernels for `sm_80` (A100), `sm_86` (RTX 30xx/A10) and `sm_89`
(RTX 40xx/L4/L40). Pass a Hugging Face model id, as with vLLM:

```bash
docker run --gpus '"device=0"' -p 8080:8080 -v riley-models:/models \
  riley:cu124 serve --model Qwen/Qwen2.5-7B-Instruct
```

```bash
curl -s http://localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "Qwen/Qwen2.5-7B-Instruct", "messages": [{"role": "user", "content": "What is the capital of France?"}], "max_tokens": 32}'
```

The first start resolves the id (optionally `@branch`, `@tag` or `@commit`) to
a commit, checks that Riley supports the model's `config.json`, and downloads
it into `/models/hub`; every weight file is checked against the Hub's own LFS
SHA-256 and every JSON file against its git blob id. Later starts reuse the
download and, if the Hub is unreachable, fall back to the newest one. Supported
are the dense Llama, Qwen2.5/Qwen3 and SmolLM2 architectures in BF16
safetensors; other models are refused before any weight is downloaded.

`serve --model` uses the Hub repository name, preset name or directory
basename as the default API model ID. A Hub revision selects the checkpoint.
The wrapper also supplies the native profile, a weight limit from the
checkpoint manifest and `--bind 0.0.0.0:8080`. Explicit CLI options take
precedence. [Container defaults](docs/configuration.md#container-defaults)

| Command | What it does |
|---|---|
| `serve --model NAME` | Also takes a bundled preset name, e.g. `qwen3-4b`: 16 of the qualified models at the measured commits |
| `serve --model /models/DIR ...` | Serve a checkpoint you prepared yourself |
| `presets` | List the bundled presets and their Hub repositories |
| `download MODEL...` | Download and verify Hub ids or presets into `/models` without serving |
| `riley-checkpoint ...` | The checkpoint tool described under [Prepare a model](#prepare-a-model) |

Set `-e HF_TOKEN=...` for gated repositories. The container runs as UID 65532;
a named volume works as is, while a host directory mounted at `/models` must be
writable by that user (or run with `--user "$(id -u):$(id -g)"`).

Build the image yourself from the repository root:

```bash
docker build -f deploy/docker/Dockerfile -t riley:cu124 .
```

Pass `--build-arg RILEY_CUDA_ARCHITECTURES=80` to compile for fewer GPUs and
build faster. Presets live in [`deploy/docker/presets`](deploy/docker/presets);
each is a `riley-checkpoint` manifest cross-checked against the Hub's own
size, LFS SHA-256 and git blob ids at the pinned commit.

### Requirements

| | Needed | Tested with |
|---|---|---|
| OS | Linux x86_64 | Ubuntu 22.04 |
| GPU | One NVIDIA GPU, compute capability 8.0 or newer | A100-SXM4-40GB (`sm_80`), RTX 4090 (`sm_89`) |
| CUDA Toolkit | 12.x with `nvcc`, cuBLAS and cuBLASLt | 12.4 (A100), 12.8.1 (RTX 4090) |
| Rust | 1.85, pinned by `rust-toolchain.toml` | 1.85.0 |
| Build tools | CMake 3.22+ and a C/C++ compiler | |

Python is not needed to build or run the server.

### Build

Kernels are compiled ahead of time for the GPU architectures in
`RILEY_CUDA_ARCHITECTURES` (default `89`). Set it to your GPU: `80` for A100,
`86` for RTX 30xx/A10, `89` for RTX 40xx/L4/L40, or a list such as `80;89`.

```bash
git clone https://github.com/hkjeon13/riley.git
cd riley
export CUDA_HOME=/usr/local/cuda
export RILEY_CUDA_ARCHITECTURES=80
cargo build --locked --release -p riley-server --features server,cuda
```

The binary links the CUDA runtime and cuBLASLt dynamically, so put them on the
loader path before running it:

```bash
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"
./target/release/riley --version
```

Without a CUDA toolkit you can still build and test everything that does not
touch the GPU:

```bash
cargo test --locked --workspace --no-default-features
```

### Prepare a model

Riley reads Hugging Face files (`config.json`, `tokenizer.json`, BF16
safetensors) directly, but only from a directory that has a
`riley-checkpoint.json` manifest listing every file with its size and SHA-256
and the exact Hub commit. A server will not start on a checkpoint whose files
do not match.

Build the checkpoint tool, resolve the Hub revision and download into a new
directory:

```bash
cargo build --locked --release --features hub \
  --manifest-path tools/riley-checkpoint/Cargo.toml
checkpoint=tools/riley-checkpoint/target/release/riley-checkpoint
"$checkpoint" plan --repository Qwen/Qwen3-4B --revision main --output plan.json --allow-network
"$checkpoint" download --manifest plan.json --destination /models/qwen3-4b --allow-network
```

See the [checkpoint guide](tools/riley-checkpoint/README.md) for gated models,
offline preparation and verification.

## Usage

### Start the server

The example below uses the fixed-tile native profile. The performance tables
link to the settings used for each model and workload.

```bash
./target/release/riley serve \
  --model /models/qwen3-4b --model-id qwen3-4b \
  --inference-profile native-bf16-varlen-v1 \
  --max-active-sequences 32 \
  --max-output-tokens 128 \
  --max-weight-bytes 34359738368
```

| Option | What it sets |
|---|---|
| `--inference-profile native-bf16-varlen-v1` | BF16 kernels, decode-step CUDA capture and fixed-tile attention. The profile supplies 1,024 context tokens, 256 step rows and 256 prefill tokens by default. The fixed-tile route supports up to 8,192 context tokens and 1,024 step rows. Explicit CLI values override the profile |
| `--max-active-sequences 32` | Maximum active requests in this example. The CLI defaults to 8, and the fixed-tile route accepts up to 32 |
| `--max-output-tokens 128` | Upper bound for a request's `max_tokens` |
| `--max-weight-bytes` | Largest checkpoint the server accepts. Defaults to 2 GiB or 8 GiB with the D128 native backend. This example allows 32 GiB |
| `--bind`, `--device` | Listener address (default `127.0.0.1:8080`) and CUDA device |

The native profile needs a head dimension of 64 or 128, which every listed
model has. Without `--inference-profile` the server uses its most conservative
numerical path, which is much slower. These limits size the fixed device KV
pool. Host RSS under load is measured separately in the
[mixed-load measurements](benchmarks/evidence/20261124-w5-pointer-soak/verified.json).
See `riley serve --help` and [Configuration](docs/configuration.md) for all options.

Wait until the model is loaded:

```bash
curl -s http://127.0.0.1:8080/readyz
```

### Send requests

```bash
curl -s http://127.0.0.1:8080/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "qwen3-4b", "prompt": "The capital of France is", "max_tokens": 16, "temperature": 0}'
```

Stream tokens as server-sent events with `"stream": true`:

```bash
curl -sN http://127.0.0.1:8080/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "qwen3-4b", "prompt": "Write a haiku about GPUs.", "max_tokens": 64, "temperature": 0, "stream": true}'
```

Chat clients use `/v1/chat/completions` with model-specific templates.
See the [API reference](docs/api.md) for streaming, tool calls, structured output,
log probabilities, cancellation and authentication.

## Performance

### A100 qualification

The 24-model BF16 greedy qualification ran both engines on the same A100-SXM4-40GB.
Against vLLM 0.27.1, Riley had 1.01–2.97× the throughput in all 144 measured
8–32-client cells and lower median first-token latency in all 192 cells.
The later 64-output-token single-client comparison had Riley/vLLM median TPOT
ratios of 0.882–1.015×. The long-prompt C8 remeasurement included a worst-case
first-token p95 ratio of 1.44×. [Full per-model tables](docs/model-coverage-a100-perf-by-model.md) ·
[Serving validation](docs/serving-validation.md) ·
[Long-prompt remeasurement](benchmarks/evidence/20261104-goal/stage1t16-table.md)

### RTX 4090 improvements

| BF16 workload | Change | Measured result |
|---|---|---|
| Qwen2.5-0.5B, sampled, 8 concurrent requests | CPU top-p sampler | Throughput 983 → 2,043 tok/s. Median time per output token 8.08 → 3.69 ms. |
| Qwen2.5-0.5B, about 28K input tokens | Fixed-tile prefill, 512 rows when idle | Median time to first token 543 → 505 ms. Startup device allocation rose 209 MiB. |
| Qwen2.5-7B, long prompts, 8 concurrent requests | Optional `--step-time-target-ms 40` | Throughput 241.76 → 264.60 tok/s. Token gap p99 56.63 → 31.53 ms. First-token p95 1,363 → 1,293 ms. |

In the 7B test, median first-token latency rose from 397 to 461 ms. All 256
measured requests across the four alternating runs matched the baseline output.
Choose the 40 ms budget for workloads where smaller output gaps matter more
than median time to first token. The near-28K prefill row and sampling results
are from separate 0.5B experiments. [0.5B tests](docs/latency-plan/4090-followup.md) ·
[7B tests and raw results](benchmarks/evidence/20261208-remaining-4090/README.md)

### Prefix reuse and agent workflows

On one A100, Qwen2.5-7B at 32 concurrent clients delivered 765 → 2,156 tok/s
with 448 shared prompt tokens and prefix caching enabled. Every measured output
was identical. Enable shared prefix caching only for clients allowed to share
prefix information. [Prefix cache](docs/prefix-cache.md) ·
[Measurements](docs/serving-validation.md)

Agent workflow results cover tool calls, retrieval and long contexts. The benchmark
notes identify the GPUs, request shapes, answer checks and comparator limitations.
[Agent workflow results](docs/agentic-serving/README.md)

## Documentation

- [Supported models and CUDA image qualification](docs/model-support.md)
- [Server options and execution profiles](docs/configuration.md)
- [OpenAI-compatible API](docs/api.md)
- [Riley versus containerized vLLM](benchmarks/live/README.md)
- [Development and validation](CONTRIBUTING.md)

Riley is licensed under the [MIT License](LICENSE).
