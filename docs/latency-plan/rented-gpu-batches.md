# Rented GPU evaluation

Prepare the binary, verified checkpoint, workload and container image before
starting the paid run. Use the [Rust HTTP runner](../../benchmarks/live/README.md)
to measure Riley and vLLM against the same public checkpoint on one device.
Keep the device, image digest, precision, context, concurrency and prompt
corpus fixed across the runs. Collect latency, output token counts and hashes.

For a group of independent Riley changes, measure a common baseline at the
start and end. Screen each candidate on the same inputs. Confirm the selected
candidate twice with a fresh process per run. Include the first-token p50/p95,
TPOT and streaming gaps when deciding whether to retain a change. Keep raw
JSON and the binary, container and checkpoint identities with the results.

RTX 4090 measurements are available for [Qwen2.5-7B BF16](../../benchmarks/evidence/20261208-remaining-4090/README.md).
Larger BF16 models and multi-GPU runs need their own results.
