# Compare Riley with vLLM

Both engines serve the same local BF16 Hugging Face checkpoint on one NVIDIA GPU.
The Rust client sends the same request corpus to each engine over the
OpenAI-compatible streaming completions API. The host needs Rust, curl, jq,
Docker and the NVIDIA Container Toolkit. The vLLM runtime is packaged in the
official CUDA image.

Build Riley and the client from the repository root on the GPU host.

```bash
cargo build --release --locked -p riley-server --features server,cuda --bin riley
cargo build --release --locked -p riley-server --features server --example serving_bench
docker pull vllm/vllm-openai@sha256:6666717cd1cadf9adfff8abec9c3f2eca6e27e742de06fe7d7f129fa3d647732
benchmarks/live/compare-serving.sh target/release/riley \
  target/release/examples/serving_bench /models/qwen2.5-0.5b results-qwen
```

Use a checkpoint prepared by [riley-checkpoint](../../tools/riley-checkpoint/README.md).
The runner binds both endpoints to loopback, starts one engine on the selected
GPU, measures it, and shuts it down before starting the next engine.
The order is Riley, vLLM, vLLM, Riley. The default image is the linux/amd64
build of vLLM 0.27.1-cu129. Set `VLLM_IMAGE` to a locally available image
compatible with the GPU and installed driver if needed.

Set `RILEY_GPU`, `RILEY_PORT` and `VLLM_PORT` to select the device and unused ports.
Each run warms up once per client. Set `CONCURRENCY`, `REQUESTS`, `PROMPT_WORDS`,
`MAX_TOKENS` and `CONTEXT` to select the workload. Both engines use greedy
sampling with normal stopping. The runner validates the prompt hashes and
input token counts. Compare the output token counts and finish reasons before
interpreting throughput or latency. The result JSON contains those fields,
completion text hashes, TTFT, end-to-end time, TPOT and the gaps between
nonempty SSE chunks. A chunk can contain more than one token.

For an already running server, use the same client directly.

```bash
target/release/examples/serving_bench http://127.0.0.1:8080 qwen 4 24 768 64
```

Historical engine-internal traces, release qualification tools and agent
scenarios are described in the [historical tooling notes](../../ci/README.md).
