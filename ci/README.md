# Validation

Production CPU CI runs Rust format, Clippy, workspace and server tests, the
feature matrix, an isolated build, C ABI checks, and a synthetic model load
with an empty executable search path. It checks the approved Cargo registry
versions and checksums and the reviewed serving source digests. Checkpoint
preparation has a separate workflow for its offline and Hub features.

Native CUDA CI compiles the C ABI and Rust runtime on Linux. The self-hosted
GPU smoke exercises CUDA allocations and kernels. Distribution image CI builds
from a committed source archive and checks the image labels, user,
entrypoint, CLI, native linkage and runtime file inventory. Routing-fuzz CI
runs the Rust test matrix and retains receipts from failing tests.

For model inference comparisons, use the
[Rust HTTP benchmark and vLLM container](../benchmarks/live/README.md).

## Historical tooling

The [pre-migration tree](https://github.com/hkjeon13/riley/tree/596973bf4146a5f7615a77dcb9295ed319b3bb0f)
contains the original Python benchmark drivers, engine reference oracles and
release qualification tooling. To reproduce a historical lane, check out the
revision cited by that run. The earlier RC3 release, soak and reproducibility
gates, the evidence validators, extension policy checks, detailed dependency
graph policy and routing receipt validator belong to that tooling. The current
CPU and CUDA checks, and the Rust HTTP benchmark, cover their stated scopes.
Committed evidence archives retain their recorded contents.
