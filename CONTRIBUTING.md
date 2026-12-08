# Contributing to Riley

Use the pinned Rust toolchain from `rust-toolchain.toml`. Run the CPU checks
from the repository root before submitting a change.

```bash
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets --no-default-features -- -D warnings
cargo clippy --locked -p riley-server --all-targets --features server -- -D warnings
cargo test --locked --workspace --all-targets --no-default-features
cargo test --locked -p riley-server --lib --features server
ci/check_no_python.sh
ci/check_cargo_sources.sh
ci/check_serving_source_contract.sh
```

Use a Linux NVIDIA host with the CUDA toolkit for GPU changes. Record the
device, driver, model revision, options, inputs and raw results with each
performance claim. Use the same device and workload for engine comparisons.
See the [validation lanes](ci/README.md) and
[Riley versus containerized vLLM](benchmarks/live/README.md).

Keep serving dependencies within the pinned Cargo workspace. Update the
reviewed source digests when changing the CLI, inference profiles, or
distribution image files.
