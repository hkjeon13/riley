mod inference_profile;
mod native_attention;
use native_attention::NativeAttentionMode;

#[cfg(any(feature = "cuda", test))]
use std::collections::BTreeMap;
use std::env;
use std::ffi::{OsStr, OsString};
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::process::ExitCode;
#[cfg(all(any(feature = "cuda", test), unix))]
use std::sync::Arc;

#[cfg(any(feature = "cuda", test))]
use sha2::Digest;

#[cfg(all(feature = "server", unix, any(feature = "cuda", test)))]
#[allow(unsafe_code)]
mod signal;

const DEFAULT_MAX_WEIGHT_BYTES: u64 = 2 * 1_024 * 1_024 * 1_024;
const MAX_BATCH_SHAPE_BUCKETS: usize = 24;
// Must stay aligned with the native runtime owner's dense-row bound (which
// also caps budget x sequence tokens at the qualified 256 x 32768 workspace).
const NATIVE_BF16_PAGED_SPLIT_GQA_D128_TWO_STAGE_MAX_BATCH_TOKENS: usize = 1024;
const NATIVE_BF16_PAGED_SPLIT_GQA_D128_TWO_STAGE_DEFAULT_MAX_WEIGHT_BYTES: u64 =
    8 * 1_024 * 1_024 * 1_024;
#[cfg(any(feature = "cuda", test))]
const NATIVE_BF16_PAGED_SPLIT_GQA_D128_TWO_STAGE_MAX_SEQUENCE_TOKENS: usize = 32_768;
#[cfg(any(feature = "cuda", test))]
const NATIVE_BF16_PAGED_SPLIT_GQA_D128_TWO_STAGE_RAGGED_BACKEND_ID: &str = "riley.cuda.ragged-paged-attention.native-bf16-paged-split-gqa.qwen2.5-3b.d128.qh16.kvh2.block16.transition-v2";
#[cfg(any(feature = "cuda", test))]
const NATIVE_BF16_PAGED_SPLIT_GQA_D128_TWO_STAGE_MAX_GROUP_HEADS: usize = 8;
#[cfg(any(feature = "cuda", test))]
const NATIVE_BF16_PAGED_SPLIT_GQA_D128_TWO_STAGE_HEAD_SIZE: usize = 128;
// Second head size of the two-stage attention (tensor-core producer with the
// global-max merge only; the executor rejects other producers).
#[cfg(any(feature = "cuda", test))]
const NATIVE_BF16_PAGED_SPLIT_GQA_D64_TWO_STAGE_HEAD_SIZE: usize = 64;
#[cfg(any(feature = "cuda", test))]
const NATIVE_BF16_PAGED_SPLIT_GQA_D128_TWO_STAGE_PAGE_SIZE: usize = 16;
#[cfg(any(feature = "cuda", test))]
const FIXED37_MAX_SEQUENCE_TOKENS: usize = 8_192;
/// Rows up to this length keep the bytes of the unsplit attention.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const DEFAULT_ATTENTION_KV_CHUNK_TOKENS: u64 = 512;
/// Models with this many KV heads or fewer give a decoding row too little
/// parallel work at 512, so their generated rows split at half that; prompt
/// rows have work enough in their own query rows and keep 512.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const FEW_KV_HEADS: usize = 2;
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const FEW_KV_HEADS_GENERATED_KV_CHUNK_TOKENS: u64 = 256;

/// The KV chunks of prompt rows and of generated rows (`None`: the prompt
/// chunk): an explicit chunk applies to both.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn attention_kv_chunks(explicit: Option<u64>, key_value_heads: usize) -> (u64, Option<u64>) {
    match explicit {
        Some(tokens) => (tokens, None),
        None if key_value_heads <= FEW_KV_HEADS => (
            DEFAULT_ATTENTION_KV_CHUNK_TOKENS,
            Some(FEW_KV_HEADS_GENERATED_KV_CHUNK_TOKENS),
        ),
        None => (DEFAULT_ATTENTION_KV_CHUNK_TOKENS, None),
    }
}
#[cfg(feature = "cuda")]
const _: () =
    assert!(FIXED37_MAX_SEQUENCE_TOKENS == riley_runtime::llama::LLAMA_FIXED37_MAX_SEQUENCE_TOKENS);
#[cfg(all(feature = "server", unix, any(feature = "cuda", test)))]
const SHUTDOWN_METRICS_ENV: &str = "RILEY_SHUTDOWN_METRICS_PATH";

const USAGE: &str = "\
usage:
  riley --version
  riley serve --model PATH [options]

serve options:
  --inference-profile MODE       native-bf16-v1 | native-bf16-varlen-v1 | native-bf16-prefix-32k-v1 |
                                 native-bf16-prefix-32k-tile-v1
                                 opt-in BF16 defaults; explicit options override
  --native-attention-mode MODE   page-v1 | fixed-tile-unsplit-v1 (D64/D128 tensor-core native route)
  --attention-kv-chunk-tokens N  fixed-tile context split, multiple of 16 (default: 512)
  --model-id ID                  public model ID (default: checkpoint source model)
  --bind ADDRESS                 listener address (default: 127.0.0.1:8080)
  --device ORDINAL               CUDA device ordinal (default: 0)
  --tensor-parallel-devices LIST tensor parallelism over 2..8 NVLink peer GPUs, CUDA ordinals in
                                 rank order (e.g. 4,5); excludes --device
  --max-active-sequences N       active scheduler capacity (default: 8)
  --http-workers N               HTTP worker threads (native default: max(8, active sequences))
  --max-waiting-requests N       waiting scheduler capacity (default: 64)
  --request-timeout-ms MS        generation deadline after submission, 1..3600000 (default: 120000)
  --admission-timeout-ms MS      bounded queue/command wait, 1..3600000 (default: 30000)
  --max-sequence-tokens N        context bound (default: checkpoint maximum)
  --max-output-tokens N          API output bound (default: min(1024, context-1))
  --step-time-target-ms MS       target GPU duration for a mixed step (opt-in, fractional ms)
  --batch-token-budget N         tokens per CUDA iteration (default: 512)
  --prefill-chunk-tokens N       prompt tokens per request/iteration (default: 512)
  --prefill-plateau-rows LIST    ascending iteration sizes after which one more row costs a
                                 step-up (for example 128,192): an iteration that would end at
                                 most --prefill-plateau-defer-tokens past one runs the overflowing
                                 prompt tokens in the next iteration instead; a request waits at
                                 most once and its output does not change (default: off)
  --prefill-coalescing-tokens N  hold newly admitted prompts back until N prompt tokens are ready
                                 or the oldest has waited --prefill-coalescing-wait-us, so that
                                 several prompts start in one iteration; applies from
                                 --prefill-coalescing-min-decode-rows decode rows; a prompt's
                                 output does not change (default: off)
  --prefill-coalescing-wait-us N longest a ready prompt is held back (default: 10000)
  --prefill-coalescing-min-decode-rows N
                                 fewest decode rows for coalescing to apply (default: 4)
  --prefill-burst-steady-budget N
                                 iteration budget while more than --prefill-burst-max-decode-rows
                                 rows are decoding; with fewer, the whole --batch-token-budget is
                                 open to prompts, so a burst starts in fewer, larger steps; a
                                 prompt's output does not change (default: off)
  --prefill-burst-max-decode-rows N
                                 most decode rows at which the whole budget stays open (default: 8)
  --prefill-order MODE           arrival or shortest-first-v1: plan prompts with fewer remaining
                                 tokens first, aged prompts in arrival order (default: arrival;
                                 shortest-first-v1 on a native-bf16-varlen-v1 server with
                                 --max-sequence-tokens 1025..=8192)
  --admission-lookahead N        admit up to N waiting requests that fit behind a head that waits
                                 for KV room (default: 0)
  --prefix-cache-inflight MODE   compute or wait-v1: with the prefix cache, a prompt waits while
                                 another prompt computes its next block, then reuses it
                                 (default: wait-v1 with --prefix-cache-blocks, else compute)
  --prefill-burst-max-decode-percent P
                                 the same bound as P percent of --max-active-sequences, rounded up
                                 (exclusive with --prefill-burst-max-decode-rows)
  --prefill-burst-min-prompt-tokens N
                                 open the whole budget only while a ready prompt has at least N
                                 tokens left, so short prompts arriving together keep the steady
                                 budget (default: 0, any prompt)
  --prefill-plateau-defer-tokens N
                                 largest overflow put off by --prefill-plateau-rows (default: 32)
  --prefill-plateau-min-decode-rows N
                                 fewest decode rows for --prefill-plateau-rows to apply
                                 (default: 12)
  --kv-blocks N                  physical 16-token KV blocks (default: full active promise)
  --prefix-cache-blocks N        keep up to N prompt KV blocks for requests that start with the
                                 same tokens, on top of the default --kv-blocks; needs
                                 --decode-attention-producer tensor-core-v1 (default: no cache)
  --api-key-env NAME             require this environment variable's value as a bearer token on
                                 every /v1 endpoint (default: no authentication)
  --residual-rmsnorm MODE        fused E0 candidate or separate path (default: separate)
  --execution-completion MODE    per-operation or iteration-batch (default: iteration-batch)
  --batch-shape-policy MODE      fixed-max or power-of-two (default: fixed-max)
  --batch-shape-buckets LIST     custom power-of-two-policy shapes, ending at token budget
  --metadata-transport MODE      synchronous or packed-async (default: synchronous)
  --execution-graph-policy MODE  disabled, auto, or require (default: disabled)
  --graph-numerics existing|vllm-smol-p128-v1  explicit bounded arithmetic (default: existing)
  --projection-bias-backend MODE strict-staged-v1, cublaslt-bias-epilogue-experimental-v1, or
                                 merged-qkv-strict-staged-v1 (default: strict-staged-v1)
  --decode-attention-backend MODE existing, native-bf16-paged-split-gqa-d128-two-stage, materialized-bf16-reference-d128, or materialized-bf16-reference-d64 (default: existing)
  --sampling-backend MODE        cpu or gpu-greedy (default: cpu)
  --reduction-profile ID         canonical-v1 or fixed-contiguous-37-balanced-v1 (default: canonical-v1)
  --gemm-reduction-policy ID     canonical or first-heuristic-split-k-v1 (default: canonical)
  --gemm-algorithm-selection ID  anchor-v1 or bit-equivalent-table-v1: per-row-count algorithms
                                 verified bit-identical to the anchor; needs the first-heuristic
                                 policy (default: anchor-v1)
  --decode-attention-merge ID    ordered-v1 or global-max-v1 page merge for the native D128
                                 backend (default: ordered-v1)
  --mlp-activation ID            separate-v1 or fused-silu-multiply-v1: one kernel for SiLU and
                                 the gate multiply, bit-identical (default: separate-v1)
  --step-uploads ID              per-buffer-v1 or staged-batch-v1: copy an iteration's tokens and
                                 metadata to the device inside its command batch from one pinned
                                 buffer instead of one synchronized upload per buffer; needs
                                 synchronous metadata transport and iteration-batch completion
                                 (default: per-buffer-v1)
  --startup-warmup ID            disabled or step-shapes-v1: before serving, run internal requests
                                 that step through the decode and prefill-mixed row shapes, so
                                 --decode-step-graph capture-v1 records them at start-up rather
                                 than under traffic (default: disabled)
  --event-publication ID         immediate-v1 or after-submit-v1: publish an iteration's events
                                 after the next iteration is submitted to the GPU, same events
                                 and order (default: immediate-v1)
  --mlp-projection ID            separate-v1 or merged-gate-up-v1: one GEMM over the concatenated
                                 gate|up weights (a second device copy of both); needs
                                 --mlp-activation fused-silu-multiply-v1 (default: separate-v1)
  --query-key-rope ID            separate-v1 or fused-split-v1: apply RoPE inside the merged QKV
                                 split kernel, bit-identical (default: separate-v1)
  --kv-cache-write ID            separate-v1 or fused-split-v1: write the KV cache inside the merged
                                 QKV split kernel, same stored bytes; needs --query-key-rope
                                 fused-split-v1 (default: separate-v1)
  --decode-attention-producer ID shared-kv-v1 or tensor-core-v1: produce the native D128 page
                                 states of every row with tensor-core arithmetic (different
                                 rounding, identical in every batch and chunk); needs
                                 --decode-attention-merge global-max-v1 and excludes
                                 --prompt-attention tensor-core-v1 (default: shared-kv-v1)
  --prompt-attention ID          shared-kv-v1, tensor-core-v1 or dense-v1: produce the attention of
                                 prompt tokens with the tensor-core prefill kernel (different
                                 rounding for prompt tokens, identical in every batch and chunk);
                                 needs --decode-attention-merge global-max-v1. dense-v1 is that
                                 kernel for every prompt token and any head geometry, next to
                                 --decode-attention-producer tensor-core-v1 (default: shared-kv-v1)
  --mlp-residual-norm ID         separate-v1 or fused-next-norm-v1: fuse the MLP residual add with
                                 the following norm; needs --residual-rmsnorm fused
                                 (default: separate-v1)
  --lm-head-rows ID              dense-v1 or output-rows-v1: in steps that mix prefill and decode,
                                 run the LM head on output rows only, bit-identical
                                 (default: dense-v1)
  --greedy-tie-break ID          lowest-token-v1, fp32-rescore-v1, fp32-window1-v1 or fp32-window2-v1:
                                 tokens sharing a row's largest BF16 logit (window N: within N BF16
                                 steps of it) are rescored in FP32 from the hidden state and LM head;
                                 other rows are unchanged; needs --sampling-backend gpu-greedy
                                 (default: lowest-token-v1)
  --owned-decode-batch MODE      disabled, grouped-v1, lt-mlp-v2, bounded-gateup-sm80-v1 or bounded-projections-sm80-v2 / native-kv-sm80-v3 / native-attention-sm80-v4 / native-prefill-sm80-v5: explicit owned decode batching
  --owned-decode-graph MODE      disabled or segments-v1: reuse exact owned decode segments
  --decode-step-graph MODE       disabled or capture-v1: record pure-decode steps of the native
                                 D128 route as CUDA graphs and replay them (default: disabled)
  --owned-mlp-graph ID           off | pure-decode-v1; requires owned HF, iteration-batch, fused SiLU
  --numerics-profile ID          existing | owned-hf-eager-bf16-v1 | hf-eager-qwen-p2048-o128-probe-v1;
                                owned profile requires the owned-hf-eager feature, eager-only;
                                prompt tokens must fit both batch and prefill token budgets;
                                 the HF-exact profile needs an hf-exact-probe build and
                                 --max-active-sequences 1, and serves only P2048/O<=128 greedy
  --logit-observation-dir DIR    with the HF-exact profile, write each published logit row to DIR
  --max-weight-bytes N           checkpoint resident-byte bound (default: 2147483648; native D128: 8589934592)
  --c02-candidate-id ID          release candidate identity for C02 evidence mode
  --c02-configuration-profile ID stable-default or max-performance-exact
  --c02-startup-artifact PATH    absolute create-only C02 startup artifact path
  --c02-audit-dir PATH           absolute C02 generation-audit output directory
  --c02-shutdown-artifact PATH   direct-child C02 shutdown-v2 JSON artifact in audit dir
  --shutdown-on-stdin            gracefully stop after one input line or EOF";

#[allow(clippy::large_enum_variant)] // Parsed once at process startup; avoid an extra heap allocation.
#[derive(Debug, Eq, PartialEq)]
enum CliCommand {
    Help,
    Version,
    Serve(ServeOptions),
}

#[derive(Debug, Eq, PartialEq)]
// Keep the complete cold option-validation/receipt mapping visible.
#[allow(clippy::struct_excessive_bools)]
struct ServeOptions {
    model_path: PathBuf,
    model_id: Option<String>,
    bind_address: String,
    device_ordinal: u32,
    tensor_parallel_devices: Vec<u32>,
    max_active_sequences: usize,
    max_waiting_requests: usize,
    admission_timeout_ms: u64,
    request_timeout_ms: Option<u64>,
    http_workers: Option<NonZeroUsize>,
    max_sequence_tokens: Option<usize>,
    max_output_tokens: Option<usize>,
    batch_token_budget: usize,
    prefill_chunk_tokens: usize,
    prefill_plateau: Option<riley_scheduler::PrefillPlateauPolicy>,
    prefill_coalescing: Option<riley_scheduler::PrefillCoalescingPolicy>,
    prefill_burst: Option<riley_scheduler::PrefillBurstPolicy>,
    step_time_target: Option<std::num::NonZeroU64>,
    prefill_shortest_first: bool,
    admission_lookahead: usize,
    prefix_wait_inflight: bool,
    physical_kv_blocks: Option<usize>,
    prefix_cache_blocks: Option<usize>,
    api_key_env: Option<String>,
    residual_rmsnorm: ResidualRmsNormMode,
    execution_completion: ExecutionCompletionMode,
    batch_shape_policy: BatchShapePolicyMode,
    batch_shape_buckets: Option<Vec<usize>>,
    metadata_transport: MetadataTransportMode,
    sampling_backend: SamplingBackendMode,
    execution_graph_policy: riley_runtime::llama::ExecutionGraphPolicy,
    projection_bias_backend: ProjectionBiasBackendMode,
    decode_attention_backend: DecodeAttentionBackendMode,
    reduction_profile: ReductionProfileMode,
    numerics_profile: NumericsProfileMode,
    logit_observation_dir: Option<PathBuf>,
    first_heuristic_gemm_reductions: bool,
    bit_equivalent_gemm_selection: bool,
    d128_global_merge: bool,
    owned_mlp_graph: bool,
    fused_silu_multiply: bool,
    merged_gate_up: bool,
    publish_after_submit: bool,
    startup_warmup: bool,
    staged_step_uploads: bool,
    fused_qkv_rope: bool,
    fused_kv_write: bool,
    prompt_attention_mma: bool,
    dense_prompt_attention: bool,
    d128_tensor_core_producer: bool,
    native_attention_mode: Option<NativeAttentionMode>,
    attention_kv_chunk_tokens: Option<u64>,
    fused_mlp_residual_norm: bool,
    output_row_lm_head: bool,
    greedy_fp32_ties: bool,
    greedy_fp32_window_ulps: u32,
    decode_step_capture: bool,
    owned_decode_graph: bool,
    owned_decode_batch: u8,
    vllm_smol_p128_graph: bool,
    max_weight_bytes: u64,
    shutdown_on_stdin: bool,
    c02_runtime_config: Option<C02RuntimeConfigOptions>,
    c02_audit_dir: Option<PathBuf>,
    c02_shutdown_artifact: Option<C02ShutdownArtifactOptions>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ResidualRmsNormMode {
    Fused,
    Separate,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ExecutionCompletionMode {
    PerOperation,
    IterationBatch,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BatchShapePolicyMode {
    FixedMaximum,
    PowerOfTwo,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SamplingBackendMode {
    Cpu,
    GpuGreedy,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum MetadataTransportMode {
    Synchronous,
    PackedAsync,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ReductionProfileMode {
    CanonicalV1,
    FixedContiguous37BalancedV1,
}

/// Whole-route numerics selection. The HF-exact profile replaces the scheduler
/// and batch executor with the source-bound exact decode owner and serves only
/// its qualified geometry.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum NumericsProfileMode {
    #[default]
    Existing,
    HfEagerQwenP2048O128ProbeV1,
    OwnedHfEagerBf16V1,
}

/// Explicit server-level Q/K/V projection-bias selection.
///
/// The cuBLASLt path is a separately qualified, eager-only numerical
/// candidate. It stays opt-in so normal service starts retain the staged
/// compatibility contract.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum ProjectionBiasBackendMode {
    #[default]
    StrictStagedV1,
    CublasLtBiasEpilogueExperimentalV1,
    /// One merged Q|K|V GEMM followed by the staged bias split.
    MergedQkvStrictStagedV1,
}

impl ProjectionBiasBackendMode {
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    const fn cli_id(self) -> &'static str {
        match self {
            Self::StrictStagedV1 => "strict-staged-v1",
            Self::CublasLtBiasEpilogueExperimentalV1 => "cublaslt-bias-epilogue-experimental-v1",
            Self::MergedQkvStrictStagedV1 => "merged-qkv-strict-staged-v1",
        }
    }
}

/// Explicit server-level choice for the continuous-batch decode attention path.
///
/// The native D128 mode is deliberately opt-in. It is eager-only and its
/// model/graph contract is checked before CUDA preparation; there is no
/// fallback to a D64 implementation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum DecodeAttentionBackendMode {
    #[default]
    Existing,
    NativeBf16PagedSplitGqaD128TwoStage,
    MaterializedBf16ReferenceD128,
    MaterializedBf16ReferenceD64,
    OwnedHfEagerBf16V1,
}

impl DecodeAttentionBackendMode {
    const fn uses_paged_geometry(self) -> bool {
        !matches!(self, Self::Existing)
    }

    #[cfg(any(feature = "cuda", test))]
    const fn cli_id(self) -> &'static str {
        match self {
            Self::Existing => "existing",
            Self::MaterializedBf16ReferenceD128 => "materialized-bf16-reference-d128",
            Self::MaterializedBf16ReferenceD64 => "materialized-bf16-reference-d64",
            Self::OwnedHfEagerBf16V1 => "owned-hf-eager-bf16-v1",
            Self::NativeBf16PagedSplitGqaD128TwoStage => {
                "native-bf16-paged-split-gqa-d128-two-stage"
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum C02ConfigurationProfile {
    StableDefault,
    MaxPerformanceExact,
}

impl C02ConfigurationProfile {
    #[cfg(any(feature = "cuda", test))]
    const fn as_str(self) -> &'static str {
        match self {
            Self::StableDefault => "stable-default",
            Self::MaxPerformanceExact => "max-performance-exact",
        }
    }
}

#[derive(Debug, Eq, PartialEq)]
struct C02RuntimeConfigOptions {
    candidate_id: String,
    configuration_profile: C02ConfigurationProfile,
    startup_artifact: PathBuf,
}

/// Parsed C02 shutdown-v2 target. Only the validated direct-child basename is
/// retained: the writer never reopens the user-provided path during shutdown.
#[derive(Debug, Eq, PartialEq)]
struct C02ShutdownArtifactOptions {
    basename: String,
}

fn main() -> ExitCode {
    let launch_arguments: Vec<OsString> = env::args_os().skip(1).collect();
    match parse_arguments(launch_arguments.iter().cloned()) {
        Ok(CliCommand::Help) => {
            print_usage();
            ExitCode::SUCCESS
        }
        Ok(CliCommand::Version) => print_version(),
        Ok(CliCommand::Serve(options)) => {
            // The receipt hashes the exact validated serve launch identity.
            let launch_environment: Vec<(OsString, OsString)> = env::vars_os().collect();
            match run_serve(options, &launch_arguments, &launch_environment) {
                Ok(()) => ExitCode::SUCCESS,
                Err(error) => {
                    eprintln!("riley: {error}");
                    ExitCode::FAILURE
                }
            }
        }
        Err(error) => {
            eprintln!("riley: {error}\n");
            print_usage_to_stderr();
            ExitCode::from(2)
        }
    }
}

fn print_usage() {
    print!("{USAGE}");
}

fn print_usage_to_stderr() {
    eprint!("{USAGE}");
}

fn print_version() -> ExitCode {
    match riley_server::version_line() {
        Ok(version) => {
            println!("{version}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("riley: {error}");
            ExitCode::FAILURE
        }
    }
}

#[allow(clippy::too_many_lines)]
fn parse_arguments(arguments: impl IntoIterator<Item = OsString>) -> Result<CliCommand, String> {
    let mut arguments = inference_profile::expand(arguments)?.into_iter();
    let Some(command) = arguments.next() else {
        return Err("a command is required".to_owned());
    };
    if command == "--help" || command == "-h" {
        ensure_finished(&mut arguments)?;
        return Ok(CliCommand::Help);
    }
    if command == "--version" || command == "-V" {
        ensure_finished(&mut arguments)?;
        return Ok(CliCommand::Version);
    }
    if command != "serve" {
        return Err(format!("unknown command {}", display_argument(&command)));
    }

    let mut model_path = None;
    let mut model_id = None;
    let mut bind_address = None;
    let mut device_ordinal = None;
    let mut tensor_parallel_devices: Option<Vec<u32>> = None;
    let mut max_active_sequences = None;
    let mut max_waiting_requests = None;
    let mut admission_timeout_ms = None;
    let mut request_timeout_ms = None;
    let mut http_workers = None;
    let mut max_sequence_tokens = None;
    let mut max_output_tokens = None;
    let mut batch_token_budget = None;
    let mut prefill_chunk_tokens = None;
    let mut prefill_plateau_rows = None;
    let mut prefill_plateau_defer_tokens = None;
    let mut prefill_plateau_min_decode_rows = None;
    let mut prefill_coalescing_tokens = None;
    let mut prefill_coalescing_wait_us = None;
    let mut prefill_coalescing_min_decode_rows = None;
    let mut step_time_target = None;
    let mut prefill_burst_steady_budget = None;
    let mut prefill_burst_max_decode_rows = None;
    let mut prefill_burst_max_decode_percent = None;
    let mut prefill_burst_min_prompt_tokens = None;
    let mut prefill_shortest_first = None;
    let mut admission_lookahead = None;
    let mut prefix_wait_inflight = None;
    let mut physical_kv_blocks = None;
    let mut prefix_cache_blocks = None;
    let mut api_key_env = None;
    let mut residual_rmsnorm = None;
    let mut execution_completion = None;
    let mut batch_shape_policy = None;
    let mut batch_shape_buckets = None;
    let mut metadata_transport = None;
    let mut sampling_backend = None;
    let mut execution_graph_policy = None;
    let mut owned_decode_graph = None;
    let mut owned_decode_batch = None;
    let mut graph_numerics = None;
    let mut projection_bias_backend = None;
    let mut decode_attention_backend = None;
    let mut reduction_profile = None;
    let mut numerics_profile = None;
    let mut gemm_reduction_policy = None;
    let mut gemm_algorithm_selection = None;
    let mut decode_attention_merge = None;
    let mut owned_mlp_graph = None;
    let mut mlp_activation = None;
    let mut mlp_projection = None;
    let mut event_publication = None;
    let mut startup_warmup = None;
    let mut step_uploads = None;
    let mut query_key_rope = None;
    let mut kv_cache_write = None;
    let mut prompt_attention = None;
    let mut native_attention_mode = None;
    let mut attention_kv_chunk_tokens = None;
    let mut decode_attention_producer = None;
    let mut mlp_residual_norm = None;
    let mut lm_head_rows = None;
    let mut greedy_tie_break = None;
    let mut decode_step_graph = None;
    let mut logit_observation_dir = None;
    let mut max_weight_bytes = None;
    let mut shutdown_on_stdin = false;
    let mut c02_candidate_id = None;
    let mut c02_configuration_profile = None;
    let mut c02_startup_artifact = None;
    let mut c02_audit_dir = None;
    let mut c02_shutdown_artifact = None;

    while let Some(flag) = arguments.next() {
        let Some(flag_text) = flag.to_str() else {
            return Err("serve option names must be UTF-8".to_owned());
        };
        match flag_text {
            "--help" | "-h" => {
                ensure_finished(&mut arguments)?;
                return Ok(CliCommand::Help);
            }
            "--model" => set_once(
                &mut model_path,
                PathBuf::from(next_value(&mut arguments, "--model")?),
                "--model",
            )?,
            "--model-id" => set_once(
                &mut model_id,
                parse_utf8(next_value(&mut arguments, "--model-id")?, "--model-id")?,
                "--model-id",
            )?,
            "--bind" => set_once(
                &mut bind_address,
                parse_utf8(next_value(&mut arguments, "--bind")?, "--bind")?,
                "--bind",
            )?,
            "--device" => set_once(
                &mut device_ordinal,
                parse_number(next_value(&mut arguments, "--device")?, "--device")?,
                "--device",
            )?,
            "--tensor-parallel-devices" => {
                const OPTION: &str = "--tensor-parallel-devices";
                let list = parse_utf8(next_value(&mut arguments, OPTION)?, OPTION)?;
                let devices = list
                    .split(',')
                    .map(|ordinal| {
                        ordinal
                            .parse::<u32>()
                            .map_err(|_| format!("{OPTION} requires comma-separated CUDA ordinals"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let mut distinct = devices.clone();
                distinct.sort_unstable();
                distinct.dedup();
                if !(2..=8).contains(&devices.len()) || distinct.len() != devices.len() {
                    return Err(format!("{OPTION} requires 2 to 8 distinct CUDA ordinals"));
                }
                set_once(&mut tensor_parallel_devices, devices, OPTION)?;
            }
            "--max-active-sequences" => set_once(
                &mut max_active_sequences,
                parse_number(
                    next_value(&mut arguments, "--max-active-sequences")?,
                    "--max-active-sequences",
                )?,
                "--max-active-sequences",
            )?,
            "--http-workers" => set_once(
                &mut http_workers,
                parse_number(next_value(&mut arguments, "--http-workers")?, "--http-workers")?,
                "--http-workers",
            )?,
            "--request-timeout-ms" => set_once(
                &mut request_timeout_ms,
                parse_timeout_ms(next_value(&mut arguments, "--request-timeout-ms")?, "--request-timeout-ms")?,
                "--request-timeout-ms",
            )?,
            "--admission-timeout-ms" => set_once(
                &mut admission_timeout_ms,
                parse_timeout_ms(next_value(&mut arguments, "--admission-timeout-ms")?, "--admission-timeout-ms")?,
                "--admission-timeout-ms",
            )?,
            "--max-waiting-requests" => set_once(
                &mut max_waiting_requests,
                parse_number(
                    next_value(&mut arguments, "--max-waiting-requests")?,
                    "--max-waiting-requests",
                )?,
                "--max-waiting-requests",
            )?,
            "--max-sequence-tokens" => set_once(
                &mut max_sequence_tokens,
                parse_number(
                    next_value(&mut arguments, "--max-sequence-tokens")?,
                    "--max-sequence-tokens",
                )?,
                "--max-sequence-tokens",
            )?,
            "--max-output-tokens" => set_once(
                &mut max_output_tokens,
                parse_number(
                    next_value(&mut arguments, "--max-output-tokens")?,
                    "--max-output-tokens",
                )?,
                "--max-output-tokens",
            )?,
            "--batch-token-budget" => set_once(
                &mut batch_token_budget,
                parse_number(
                    next_value(&mut arguments, "--batch-token-budget")?,
                    "--batch-token-budget",
                )?,
                "--batch-token-budget",
            )?,
            "--prefill-chunk-tokens" => set_once(
                &mut prefill_chunk_tokens,
                parse_number(
                    next_value(&mut arguments, "--prefill-chunk-tokens")?,
                    "--prefill-chunk-tokens",
                )?,
                "--prefill-chunk-tokens",
            )?,
            "--kv-blocks" => set_once(
                &mut physical_kv_blocks,
                parse_number(next_value(&mut arguments, "--kv-blocks")?, "--kv-blocks")?,
                "--kv-blocks",
            )?,
            "--prefix-cache-blocks" => set_once(
                &mut prefix_cache_blocks,
                parse_number(
                    next_value(&mut arguments, "--prefix-cache-blocks")?,
                    "--prefix-cache-blocks",
                )?,
                "--prefix-cache-blocks",
            )?,
            "--api-key-env" => set_once(
                &mut api_key_env,
                next_value(&mut arguments, "--api-key-env")?.to_string_lossy().into_owned(),
                "--api-key-env",
            )?,
            "--residual-rmsnorm" => set_once(
                &mut residual_rmsnorm,
                parse_residual_rmsnorm(next_value(&mut arguments, "--residual-rmsnorm")?)?,
                "--residual-rmsnorm",
            )?,
            "--execution-completion" => set_once(
                &mut execution_completion,
                parse_execution_completion(next_value(&mut arguments, "--execution-completion")?)?,
                "--execution-completion",
            )?,
            "--batch-shape-policy" => set_once(
                &mut batch_shape_policy,
                parse_batch_shape_policy(next_value(&mut arguments, "--batch-shape-policy")?)?,
                "--batch-shape-policy",
            )?,
            "--prefill-plateau-rows" => set_once(
                &mut prefill_plateau_rows,
                parse_prefill_plateau_rows(next_value(&mut arguments, "--prefill-plateau-rows")?)?,
                "--prefill-plateau-rows",
            )?,
            "--prefill-plateau-defer-tokens" => set_once(
                &mut prefill_plateau_defer_tokens,
                parse_number(
                    next_value(&mut arguments, "--prefill-plateau-defer-tokens")?,
                    "--prefill-plateau-defer-tokens",
                )?,
                "--prefill-plateau-defer-tokens",
            )?,
            "--prefill-coalescing-tokens" => set_once(
                &mut prefill_coalescing_tokens,
                parse_number(
                    next_value(&mut arguments, "--prefill-coalescing-tokens")?,
                    "--prefill-coalescing-tokens",
                )?,
                "--prefill-coalescing-tokens",
            )?,
            "--prefill-coalescing-wait-us" => set_once(
                &mut prefill_coalescing_wait_us,
                parse_number(
                    next_value(&mut arguments, "--prefill-coalescing-wait-us")?,
                    "--prefill-coalescing-wait-us",
                )?,
                "--prefill-coalescing-wait-us",
            )?,
            "--prefill-coalescing-min-decode-rows" => set_once(
                &mut prefill_coalescing_min_decode_rows,
                parse_number(
                    next_value(&mut arguments, "--prefill-coalescing-min-decode-rows")?,
                    "--prefill-coalescing-min-decode-rows",
                )?,
                "--prefill-coalescing-min-decode-rows",
            )?,
            "--step-time-target-ms" => {
                let value = next_value(&mut arguments, "--step-time-target-ms")?;
                let value = parse_utf8(value, "--step-time-target-ms")?;
                let invalid = "--step-time-target-ms requires positive milliseconds representable in nanoseconds";
                let ms = value.parse::<f64>().map_err(|_| invalid)?;
                let duration = std::time::Duration::try_from_secs_f64(ms / 1000.0).map_err(|_| invalid)?;
                let ns = u64::try_from(duration.as_nanos()).ok().and_then(std::num::NonZeroU64::new).ok_or(invalid)?;
                set_once(&mut step_time_target, ns, "--step-time-target-ms")?;
            }
            "--prefill-burst-steady-budget" => set_once(
                &mut prefill_burst_steady_budget,
                parse_number(
                    next_value(&mut arguments, "--prefill-burst-steady-budget")?,
                    "--prefill-burst-steady-budget",
                )?,
                "--prefill-burst-steady-budget",
            )?,
            "--prefill-burst-max-decode-rows" => set_once(
                &mut prefill_burst_max_decode_rows,
                parse_number(
                    next_value(&mut arguments, "--prefill-burst-max-decode-rows")?,
                    "--prefill-burst-max-decode-rows",
                )?,
                "--prefill-burst-max-decode-rows",
            )?,
            "--prefill-burst-min-prompt-tokens" => set_once(
                &mut prefill_burst_min_prompt_tokens,
                parse_number(
                    next_value(&mut arguments, "--prefill-burst-min-prompt-tokens")?,
                    "--prefill-burst-min-prompt-tokens",
                )?,
                "--prefill-burst-min-prompt-tokens",
            )?,
            "--prefill-order" => set_once(
                &mut prefill_shortest_first,
                match parse_utf8(next_value(&mut arguments, "--prefill-order")?, "--prefill-order")?
                    .as_str()
                {
                    "arrival" => false,
                    "shortest-first-v1" => true,
                    _ => return Err("--prefill-order requires arrival or shortest-first-v1".to_owned()),
                },
                "--prefill-order",
            )?,
            "--prefix-cache-inflight" => set_once(
                &mut prefix_wait_inflight,
                match parse_utf8(
                    next_value(&mut arguments, "--prefix-cache-inflight")?,
                    "--prefix-cache-inflight",
                )?
                .as_str()
                {
                    "compute" => false,
                    "wait-v1" => true,
                    _ => {
                        return Err("--prefix-cache-inflight requires compute or wait-v1".to_owned());
                    }
                },
                "--prefix-cache-inflight",
            )?,
            "--admission-lookahead" => set_once(
                &mut admission_lookahead,
                parse_number(
                    next_value(&mut arguments, "--admission-lookahead")?,
                    "--admission-lookahead",
                )?,
                "--admission-lookahead",
            )?,
            "--prefill-burst-max-decode-percent" => set_once(
                &mut prefill_burst_max_decode_percent,
                parse_number(
                    next_value(&mut arguments, "--prefill-burst-max-decode-percent")?,
                    "--prefill-burst-max-decode-percent",
                )?,
                "--prefill-burst-max-decode-percent",
            )?,
            "--prefill-plateau-min-decode-rows" => set_once(
                &mut prefill_plateau_min_decode_rows,
                parse_number(
                    next_value(&mut arguments, "--prefill-plateau-min-decode-rows")?,
                    "--prefill-plateau-min-decode-rows",
                )?,
                "--prefill-plateau-min-decode-rows",
            )?,
            "--batch-shape-buckets" => set_once(
                &mut batch_shape_buckets,
                parse_batch_shape_buckets(next_value(&mut arguments, "--batch-shape-buckets")?)?,
                "--batch-shape-buckets",
            )?,
            "--metadata-transport" => set_once(
                &mut metadata_transport,
                parse_metadata_transport(next_value(&mut arguments, "--metadata-transport")?)?,
                "--metadata-transport",
            )?,
            "--graph-numerics" => {
                let value = next_value(&mut arguments, "--graph-numerics")?;
                let enabled = match value.to_str() {
                    Some("existing") => false,
                    Some("vllm-smol-p128-v1") => true,
                    _ => {
                        return Err(
                            "--graph-numerics requires existing or vllm-smol-p128-v1".to_owned()
                        );
                    }
                };
                set_once(&mut graph_numerics, enabled, "--graph-numerics")?;
            }
            "--execution-graph-policy" => {
                let value = next_value(&mut arguments, "--execution-graph-policy")?;
                let policy = match value.to_str() {
                    Some("disabled") => riley_runtime::llama::ExecutionGraphPolicy::Disabled,
                    Some("auto") => riley_runtime::llama::ExecutionGraphPolicy::Auto,
                    Some("require") => riley_runtime::llama::ExecutionGraphPolicy::Require,
                    _ => {
                        return Err(
                            "--execution-graph-policy requires disabled, auto, or require"
                                .to_owned(),
                        );
                    }
                };
                set_once(
                    &mut execution_graph_policy,
                    policy,
                    "--execution-graph-policy",
                )?;
            }
            "--projection-bias-backend" => set_once(
                &mut projection_bias_backend,
                parse_projection_bias_backend(next_value(
                    &mut arguments,
                    "--projection-bias-backend",
                )?)?,
                "--projection-bias-backend",
            )?,
            "--decode-attention-backend" => set_once(
                &mut decode_attention_backend,
                parse_decode_attention_backend(next_value(
                    &mut arguments,
                    "--decode-attention-backend",
                )?)?,
                "--decode-attention-backend",
            )?,
            "--sampling-backend" => set_once(
                &mut sampling_backend,
                parse_sampling_backend(next_value(&mut arguments, "--sampling-backend")?)?,
                "--sampling-backend",
            )?,
            "--reduction-profile" => set_once(
                &mut reduction_profile,
                parse_reduction_profile(next_value(&mut arguments, "--reduction-profile")?)?,
                "--reduction-profile",
            )?,
            "--owned-decode-batch" => set_once(
                &mut owned_decode_batch,
                match parse_utf8(next_value(&mut arguments,"--owned-decode-batch")?,"--owned-decode-batch")?.as_str() {
                    "disabled" => 0, "grouped-v1" => 1, "lt-mlp-v2" => 2, "exact-r2-v3"=>3, "exact-r2-global-v4"=>4, "exact-smallrows-v5"=>5, "bounded-gateup-sm80-v1"=>6, "bounded-projections-sm80-v2"=>7, "native-kv-sm80-v3"=>8, "native-attention-sm80-v4"=>9, "native-prefill-sm80-v5"=>10,
                    _ => return Err("--owned-decode-batch requires disabled, grouped-v1, lt-mlp-v2, exact-r2-v3, exact-r2-global-v4 exact-smallrows-v5, bounded-gateup-sm80-v1 or bounded-projections-sm80-v2 / native-kv-sm80-v3 / native-attention-sm80-v4 / native-prefill-sm80-v5".to_owned()),
                }, "--owned-decode-batch",
            )?,
            "--owned-decode-graph" => set_once(
                &mut owned_decode_graph,
                match parse_utf8(next_value(&mut arguments,"--owned-decode-graph")?,"--owned-decode-graph")?.as_str() {
                    "disabled" => false, "segments-v1" => true,
                    _ => return Err("--owned-decode-graph requires disabled or segments-v1".to_owned()),
                }, "--owned-decode-graph",
            )?,
            "--decode-step-graph" => set_once(
                &mut decode_step_graph,
                match parse_utf8(
                    next_value(&mut arguments, "--decode-step-graph")?,
                    "--decode-step-graph",
                )?
                .as_str()
                {
                    "disabled" => false,
                    "capture-v1" => true,
                    _ => {
                        return Err(
                            "--decode-step-graph requires disabled or capture-v1".to_owned()
                        );
                    }
                },
                "--decode-step-graph",
            )?,
            "--lm-head-rows" => set_once(
                &mut lm_head_rows,
                match parse_utf8(
                    next_value(&mut arguments, "--lm-head-rows")?,
                    "--lm-head-rows",
                )?
                .as_str()
                {
                    "dense-v1" => false,
                    "output-rows-v1" => true,
                    _ => {
                        return Err("--lm-head-rows requires dense-v1 or output-rows-v1".to_owned());
                    }
                },
                "--lm-head-rows",
            )?,
            "--greedy-tie-break" => set_once(
                &mut greedy_tie_break,
                match parse_utf8(
                    next_value(&mut arguments, "--greedy-tie-break")?,
                    "--greedy-tie-break",
                )?
                .as_str()
                {
                    "lowest-token-v1" => None,
                    "fp32-rescore-v1" => Some(0),
                    "fp32-window1-v1" => Some(1),
                    "fp32-window2-v1" => Some(2),
                    _ => {
                        return Err(
                            "--greedy-tie-break requires lowest-token-v1, fp32-rescore-v1, fp32-window1-v1 or fp32-window2-v1".to_owned(),
                        );
                    }
                },
                "--greedy-tie-break",
            )?,
            "--mlp-residual-norm" => set_once(
                &mut mlp_residual_norm,
                match parse_utf8(
                    next_value(&mut arguments, "--mlp-residual-norm")?,
                    "--mlp-residual-norm",
                )?
                .as_str()
                {
                    "separate-v1" => false,
                    "fused-next-norm-v1" => true,
                    _ => {
                        return Err(
                            "--mlp-residual-norm requires separate-v1 or fused-next-norm-v1"
                                .to_owned(),
                        );
                    }
                },
                "--mlp-residual-norm",
            )?,
            "--query-key-rope" => set_once(
                &mut query_key_rope,
                match parse_utf8(
                    next_value(&mut arguments, "--query-key-rope")?,
                    "--query-key-rope",
                )?
                .as_str()
                {
                    "separate-v1" => false,
                    "fused-split-v1" => true,
                    _ => {
                        return Err(
                            "--query-key-rope requires separate-v1 or fused-split-v1".to_owned()
                        );
                    }
                },
                "--query-key-rope",
            )?,
            "--decode-attention-producer" => set_once(
                &mut decode_attention_producer,
                match parse_utf8(
                    next_value(&mut arguments, "--decode-attention-producer")?,
                    "--decode-attention-producer",
                )?
                .as_str()
                {
                    "shared-kv-v1" => false,
                    "tensor-core-v1" => true,
                    _ => {
                        return Err(
                            "--decode-attention-producer requires shared-kv-v1 or tensor-core-v1"
                                .to_owned(),
                        );
                    }
                },
                "--decode-attention-producer",
            )?,
            "--native-attention-mode" => set_once(
                &mut native_attention_mode,
                NativeAttentionMode::parse(&parse_utf8(
                    next_value(&mut arguments, "--native-attention-mode")?,
                    "--native-attention-mode",
                )?)?,
                "--native-attention-mode",
            )?,
            "--attention-kv-chunk-tokens" => set_once(
                &mut attention_kv_chunk_tokens,
                parse_number(
                    next_value(&mut arguments, "--attention-kv-chunk-tokens")?,
                    "--attention-kv-chunk-tokens",
                )?,
                "--attention-kv-chunk-tokens",
            )?,
            "--prompt-attention" => set_once(
                &mut prompt_attention,
                match parse_utf8(
                    next_value(&mut arguments, "--prompt-attention")?,
                    "--prompt-attention",
                )?
                .as_str()
                {
                    "shared-kv-v1" => 0_u8,
                    "tensor-core-v1" => 1,
                    "dense-v1" => 2,
                    _ => {
                        return Err(
                            "--prompt-attention requires shared-kv-v1, tensor-core-v1 or dense-v1"
                                .to_owned(),
                        );
                    }
                },
                "--prompt-attention",
            )?,
            "--kv-cache-write" => set_once(
                &mut kv_cache_write,
                match parse_utf8(
                    next_value(&mut arguments, "--kv-cache-write")?,
                    "--kv-cache-write",
                )?
                .as_str()
                {
                    "separate-v1" => false,
                    "fused-split-v1" => true,
                    _ => {
                        return Err(
                            "--kv-cache-write requires separate-v1 or fused-split-v1".to_owned()
                        );
                    }
                },
                "--kv-cache-write",
            )?,
            "--step-uploads" => set_once(
                &mut step_uploads,
                match parse_utf8(
                    next_value(&mut arguments, "--step-uploads")?,
                    "--step-uploads",
                )?
                .as_str()
                {
                    "per-buffer-v1" => false,
                    "staged-batch-v1" => true,
                    _ => {
                        return Err(
                            "--step-uploads requires per-buffer-v1 or staged-batch-v1".to_owned()
                        );
                    }
                },
                "--step-uploads",
            )?,
            "--startup-warmup" => set_once(
                &mut startup_warmup,
                match parse_utf8(
                    next_value(&mut arguments, "--startup-warmup")?,
                    "--startup-warmup",
                )?
                .as_str()
                {
                    "disabled" => false,
                    "step-shapes-v1" => true,
                    _ => {
                        return Err(
                            "--startup-warmup requires disabled or step-shapes-v1".to_owned()
                        );
                    }
                },
                "--startup-warmup",
            )?,
            "--event-publication" => set_once(
                &mut event_publication,
                match parse_utf8(
                    next_value(&mut arguments, "--event-publication")?,
                    "--event-publication",
                )?
                .as_str()
                {
                    "immediate-v1" => false,
                    "after-submit-v1" => true,
                    _ => {
                        return Err(
                            "--event-publication requires immediate-v1 or after-submit-v1"
                                .to_owned(),
                        );
                    }
                },
                "--event-publication",
            )?,
            "--mlp-projection" => set_once(
                &mut mlp_projection,
                match parse_utf8(
                    next_value(&mut arguments, "--mlp-projection")?,
                    "--mlp-projection",
                )?
                .as_str()
                {
                    "separate-v1" => false,
                    "merged-gate-up-v1" => true,
                    _ => {
                        return Err(
                            "--mlp-projection requires separate-v1 or merged-gate-up-v1".to_owned()
                        );
                    }
                },
                "--mlp-projection",
            )?,
            "--owned-mlp-graph" => set_once(&mut owned_mlp_graph,
                match parse_utf8(next_value(&mut arguments,"--owned-mlp-graph")?,"--owned-mlp-graph")?.as_str(){
                    "off"=>false,"pure-decode-v1"=>true,_=>return Err("--owned-mlp-graph requires off or pure-decode-v1".to_owned()),
                },"--owned-mlp-graph")?,
            "--mlp-activation" => set_once(
                &mut mlp_activation,
                match parse_utf8(
                    next_value(&mut arguments, "--mlp-activation")?,
                    "--mlp-activation",
                )?
                .as_str()
                {
                    "separate-v1" => false,
                    "fused-silu-multiply-v1" => true,
                    _ => {
                        return Err(
                            "--mlp-activation requires separate-v1 or fused-silu-multiply-v1"
                                .to_owned(),
                        );
                    }
                },
                "--mlp-activation",
            )?,
            "--decode-attention-merge" => set_once(
                &mut decode_attention_merge,
                match parse_utf8(
                    next_value(&mut arguments, "--decode-attention-merge")?,
                    "--decode-attention-merge",
                )?
                .as_str()
                {
                    "ordered-v1" => false,
                    "global-max-v1" => true,
                    _ => {
                        return Err(
                            "--decode-attention-merge requires ordered-v1 or global-max-v1"
                                .to_owned(),
                        );
                    }
                },
                "--decode-attention-merge",
            )?,
            "--gemm-algorithm-selection" => set_once(
                &mut gemm_algorithm_selection,
                match parse_utf8(
                    next_value(&mut arguments, "--gemm-algorithm-selection")?,
                    "--gemm-algorithm-selection",
                )?
                .as_str()
                {
                    "anchor-v1" => false,
                    "bit-equivalent-table-v1" => true,
                    _ => {
                        return Err(
                            "--gemm-algorithm-selection requires anchor-v1 or bit-equivalent-table-v1"
                                .to_owned(),
                        );
                    }
                },
                "--gemm-algorithm-selection",
            )?,
            "--gemm-reduction-policy" => set_once(
                &mut gemm_reduction_policy,
                match parse_utf8(
                    next_value(&mut arguments, "--gemm-reduction-policy")?,
                    "--gemm-reduction-policy",
                )?
                .as_str()
                {
                    "canonical" => false,
                    "first-heuristic-split-k-v1" => true,
                    _ => {
                        return Err(
                            "--gemm-reduction-policy requires canonical or first-heuristic-split-k-v1"
                                .to_owned(),
                        );
                    }
                },
                "--gemm-reduction-policy",
            )?,
            "--numerics-profile" => set_once(
                &mut numerics_profile,
                parse_numerics_profile(next_value(&mut arguments, "--numerics-profile")?)?,
                "--numerics-profile",
            )?,
            "--logit-observation-dir" => set_once(
                &mut logit_observation_dir,
                PathBuf::from(next_value(&mut arguments, "--logit-observation-dir")?),
                "--logit-observation-dir",
            )?,
            "--max-weight-bytes" => set_once(
                &mut max_weight_bytes,
                parse_number(
                    next_value(&mut arguments, "--max-weight-bytes")?,
                    "--max-weight-bytes",
                )?,
                "--max-weight-bytes",
            )?,
            "--c02-candidate-id" => set_once(
                &mut c02_candidate_id,
                parse_utf8(
                    next_value(&mut arguments, "--c02-candidate-id")?,
                    "--c02-candidate-id",
                )?,
                "--c02-candidate-id",
            )?,
            "--c02-configuration-profile" => set_once(
                &mut c02_configuration_profile,
                parse_c02_configuration_profile(next_value(
                    &mut arguments,
                    "--c02-configuration-profile",
                )?)?,
                "--c02-configuration-profile",
            )?,
            "--c02-startup-artifact" => set_once(
                &mut c02_startup_artifact,
                PathBuf::from(parse_utf8(
                    next_value(&mut arguments, "--c02-startup-artifact")?,
                    "--c02-startup-artifact",
                )?),
                "--c02-startup-artifact",
            )?,
            "--c02-audit-dir" => set_once(
                &mut c02_audit_dir,
                PathBuf::from(parse_utf8(
                    next_value(&mut arguments, "--c02-audit-dir")?,
                    "--c02-audit-dir",
                )?),
                "--c02-audit-dir",
            )?,
            "--c02-shutdown-artifact" => set_once(
                &mut c02_shutdown_artifact,
                PathBuf::from(parse_utf8(
                    next_value(&mut arguments, "--c02-shutdown-artifact")?,
                    "--c02-shutdown-artifact",
                )?),
                "--c02-shutdown-artifact",
            )?,
            "--shutdown-on-stdin" => {
                if shutdown_on_stdin {
                    return Err("--shutdown-on-stdin may occur only once".to_owned());
                }
                shutdown_on_stdin = true;
            }
            _ => return Err(format!("unknown serve option {flag_text}")),
        }
    }

    let residual_rmsnorm = residual_rmsnorm.unwrap_or(ResidualRmsNormMode::Separate);
    let execution_completion = execution_completion.unwrap_or(
        if numerics_profile == Some(NumericsProfileMode::OwnedHfEagerBf16V1) {
            ExecutionCompletionMode::PerOperation
        } else {
            ExecutionCompletionMode::IterationBatch
        },
    );
    let batch_shape_policy = batch_shape_policy.unwrap_or(
        if numerics_profile == Some(NumericsProfileMode::OwnedHfEagerBf16V1) {
            BatchShapePolicyMode::PowerOfTwo
        } else {
            BatchShapePolicyMode::FixedMaximum
        },
    );
    if step_time_target.is_some()
        && (batch_shape_policy != BatchShapePolicyMode::PowerOfTwo
            || tensor_parallel_devices.is_some())
    {
        return Err("--step-time-target-ms requires timed single-device execution with --batch-shape-policy power-of-two".to_owned());
    }
    let batch_token_budget = batch_token_budget.unwrap_or(512);
    let metadata_transport = metadata_transport.unwrap_or(MetadataTransportMode::Synchronous);
    if metadata_transport == MetadataTransportMode::PackedAsync
        && execution_completion != ExecutionCompletionMode::IterationBatch
    {
        return Err(
            "packed-async metadata transport requires iteration-batch completion".to_owned(),
        );
    }
    if batch_shape_buckets.is_some() && batch_shape_policy != BatchShapePolicyMode::PowerOfTwo {
        return Err("--batch-shape-buckets requires --batch-shape-policy power-of-two".to_owned());
    }
    if let Some(buckets) = batch_shape_buckets.as_deref() {
        validate_batch_shape_buckets(buckets, batch_token_budget)?;
    }
    let c02_runtime_config = parse_c02_runtime_config_options(
        c02_candidate_id,
        c02_configuration_profile,
        c02_startup_artifact,
    )?;
    let c02_audit_dir = parse_c02_audit_dir(c02_runtime_config.as_ref(), c02_audit_dir)?;
    let c02_shutdown_artifact = parse_c02_shutdown_artifact(
        c02_runtime_config.as_ref(),
        c02_audit_dir.as_deref(),
        c02_shutdown_artifact,
    )?;
    let bind_address = bind_address.unwrap_or_else(|| "127.0.0.1:8080".to_owned());

    let vllm_smol_p128_graph = graph_numerics.unwrap_or(false);
    let execution_graph_policy =
        execution_graph_policy.unwrap_or(riley_runtime::llama::ExecutionGraphPolicy::Disabled);
    let projection_bias_backend = projection_bias_backend.unwrap_or_default();
    let requested_decode_attention_backend = decode_attention_backend.unwrap_or_default();
    let decode_attention_backend = if numerics_profile
        == Some(NumericsProfileMode::OwnedHfEagerBf16V1)
    {
        if !matches!(
            requested_decode_attention_backend,
            DecodeAttentionBackendMode::Existing | DecodeAttentionBackendMode::OwnedHfEagerBf16V1
        ) {
            return Err("owned-hf-eager-bf16-v1 selects its own attention; conflicting legacy backend override".to_owned());
        }
        DecodeAttentionBackendMode::OwnedHfEagerBf16V1
    } else {
        requested_decode_attention_backend
    };
    let reduction_profile = reduction_profile.unwrap_or(ReductionProfileMode::CanonicalV1);
    let numerics_profile = numerics_profile.unwrap_or_default();
    if [
        "RILEY_CLASSIC_GEMM_DIAGNOSTIC",
        "RILEY_HF_ATTENTION_DIAGNOSTIC",
        "RILEY_REQUEST_GEMM_DIAGNOSTIC",
        "RILEY_ATOMIC_PREFILL_DIAGNOSTIC",
    ]
    .iter()
    .any(|k| std::env::var_os(k).is_some())
    {
        return Err("legacy numerical diagnostic environment is unsupported; use --numerics-profile owned-hf-eager-bf16-v1".to_owned());
    }
    if decode_attention_backend == DecodeAttentionBackendMode::OwnedHfEagerBf16V1
        && numerics_profile != NumericsProfileMode::OwnedHfEagerBf16V1
    {
        return Err(
            "owned attention requires --numerics-profile owned-hf-eager-bf16-v1".to_owned(),
        );
    }
    if numerics_profile == NumericsProfileMode::OwnedHfEagerBf16V1
        && !cfg!(feature = "owned-hf-eager")
    {
        return Err(
            "owned-hf-eager-bf16-v1 requires a build with --features server,owned-hf-eager"
                .to_owned(),
        );
    }
    if numerics_profile == NumericsProfileMode::HfEagerQwenP2048O128ProbeV1 {
        if !cfg!(feature = "hf-exact-probe") {
            return Err(
                "--numerics-profile hf-eager-qwen-p2048-o128-probe-v1 requires a build with the hf-exact-probe feature"
                    .to_owned(),
            );
        }
        if max_active_sequences != Some(1) {
            return Err(
                "--numerics-profile hf-eager-qwen-p2048-o128-probe-v1 requires --max-active-sequences 1"
                    .to_owned(),
            );
        }
    } else if logit_observation_dir.is_some() {
        return Err(
            "--logit-observation-dir requires --numerics-profile hf-eager-qwen-p2048-o128-probe-v1"
                .to_owned(),
        );
    }
    let max_active_sequences = max_active_sequences.unwrap_or(8);
    let max_weight_bytes = max_weight_bytes.unwrap_or_else(|| {
        if decode_attention_backend.uses_paged_geometry() {
            NATIVE_BF16_PAGED_SPLIT_GQA_D128_TWO_STAGE_DEFAULT_MAX_WEIGHT_BYTES
        } else {
            DEFAULT_MAX_WEIGHT_BYTES
        }
    });
    let prefill_chunk_tokens = prefill_chunk_tokens.unwrap_or_else(|| {
        if decode_attention_backend.uses_paged_geometry() {
            batch_token_budget
        } else {
            512
        }
    });
    if prefill_plateau_rows.is_none()
        && (prefill_plateau_defer_tokens.is_some() || prefill_plateau_min_decode_rows.is_some())
    {
        return Err(
            "--prefill-plateau-defer-tokens and --prefill-plateau-min-decode-rows require --prefill-plateau-rows"
                .to_owned(),
        );
    }
    if prefill_coalescing_tokens.is_none()
        && (prefill_coalescing_wait_us.is_some() || prefill_coalescing_min_decode_rows.is_some())
    {
        return Err(
            "--prefill-coalescing-wait-us and --prefill-coalescing-min-decode-rows require --prefill-coalescing-tokens"
                .to_owned(),
        );
    }
    let prefill_coalescing = prefill_coalescing_tokens
        .map(|min_tokens: usize| {
            riley_scheduler::PrefillCoalescingPolicy {
                min_tokens,
                max_wait_ns: (prefill_coalescing_wait_us.unwrap_or(10_000_usize) as u64)
                    .saturating_mul(1_000),
                min_decode_rows: prefill_coalescing_min_decode_rows.unwrap_or(4),
            }
            .validate()
            .map_err(|error| format!("invalid --prefill-coalescing-tokens policy: {error}"))
        })
        .transpose()?;
    if prefill_burst_steady_budget.is_none()
        && (prefill_burst_max_decode_rows.is_some()
            || prefill_burst_max_decode_percent.is_some()
            || prefill_burst_min_prompt_tokens.is_some())
    {
        return Err(
            "--prefill-burst-max-decode-rows, --prefill-burst-max-decode-percent and --prefill-burst-min-prompt-tokens require --prefill-burst-steady-budget"
                .to_owned(),
        );
    }
    if prefill_burst_max_decode_rows.is_some() && prefill_burst_max_decode_percent.is_some() {
        return Err(
            "--prefill-burst-max-decode-rows and --prefill-burst-max-decode-percent are exclusive"
                .to_owned(),
        );
    }
    if prefill_burst_max_decode_percent.is_some_and(|percent: usize| percent == 0 || percent > 100)
    {
        return Err("--prefill-burst-max-decode-percent must be 1 to 100".to_owned());
    }
    let prefill_burst = prefill_burst_steady_budget
        .map(|steady_budget: usize| {
            if steady_budget < max_active_sequences {
                return Err(
                    "--prefill-burst-steady-budget must hold every active sequence's decode row"
                        .to_owned(),
                );
            }
            riley_scheduler::PrefillBurstPolicy {
                steady_budget,
                // A share of the active sequences scales the bound with
                // concurrency: few-client servers rarely see a large step.
                max_decode_rows: prefill_burst_max_decode_percent.map_or_else(
                    || prefill_burst_max_decode_rows.unwrap_or(8),
                    |percent: usize| (max_active_sequences * percent).div_ceil(100),
                ),
                min_prompt_tokens: prefill_burst_min_prompt_tokens.unwrap_or(0),
            }
            .validate(batch_token_budget)
            .map_err(|error| format!("invalid --prefill-burst-steady-budget policy: {error}"))
        })
        .transpose()?;
    let prefill_plateau = prefill_plateau_rows
        .map(|boundaries| {
            riley_scheduler::PrefillPlateauPolicy {
                boundaries,
                max_deferred_tokens: prefill_plateau_defer_tokens.unwrap_or(32),
                min_decode_rows: prefill_plateau_min_decode_rows.unwrap_or(12),
            }
            .validate(batch_token_budget)
            .map_err(|error| format!("invalid --prefill-plateau-rows policy: {error}"))
        })
        .transpose()?;
    if vllm_smol_p128_graph
        && execution_graph_policy != riley_runtime::llama::ExecutionGraphPolicy::Require
    {
        return Err("vllm-smol-p128-v1 requires --execution-graph-policy require".to_owned());
    }
    if vllm_smol_p128_graph && c02_runtime_config.is_some() {
        return Err("vllm-smol-p128-v1 uses separate numerical qualification, not C02 exact-change artifacts".to_owned());
    }
    if projection_bias_backend == ProjectionBiasBackendMode::CublasLtBiasEpilogueExperimentalV1
        && execution_graph_policy != riley_runtime::llama::ExecutionGraphPolicy::Disabled
    {
        return Err(
            "cublaslt-bias-epilogue-experimental-v1 is eager-only and requires --execution-graph-policy disabled"
                .to_owned(),
        );
    }
    if projection_bias_backend == ProjectionBiasBackendMode::CublasLtBiasEpilogueExperimentalV1
        && reduction_profile != ReductionProfileMode::CanonicalV1
    {
        return Err(
            "cublaslt-bias-epilogue-experimental-v1 requires --reduction-profile canonical-v1"
                .to_owned(),
        );
    }
    if projection_bias_backend == ProjectionBiasBackendMode::CublasLtBiasEpilogueExperimentalV1
        && c02_runtime_config.is_some()
    {
        return Err(
            "cublaslt-bias-epilogue-experimental-v1 uses separate numerical qualification, not C02 exact-change artifacts"
                .to_owned(),
        );
    }
    if projection_bias_backend == ProjectionBiasBackendMode::MergedQkvStrictStagedV1 {
        if execution_graph_policy != riley_runtime::llama::ExecutionGraphPolicy::Disabled {
            return Err(
                "merged-qkv-strict-staged-v1 is eager-only and requires --execution-graph-policy disabled"
                    .to_owned(),
            );
        }
        if reduction_profile != ReductionProfileMode::CanonicalV1 {
            return Err(
                "merged-qkv-strict-staged-v1 requires --reduction-profile canonical-v1".to_owned(),
            );
        }
        if c02_runtime_config.is_some() {
            return Err(
                "merged-qkv-strict-staged-v1 uses separate numerical qualification, not C02 exact-change artifacts"
                    .to_owned(),
            );
        }
    }
    // The fused kernel rounds the residual at the same BF16 boundary as the
    // separate path. Its iteration-batch use is qualified (byte-identical
    // serving outputs) only for the native D128 route.
    if residual_rmsnorm == ResidualRmsNormMode::Fused
        && execution_completion == ExecutionCompletionMode::IterationBatch
        && decode_attention_backend
            != DecodeAttentionBackendMode::NativeBf16PagedSplitGqaD128TwoStage
    {
        return Err(
            "fused residual RMSNorm with iteration-batch completion requires the native D128 decode attention backend"
                .to_owned(),
        );
    }
    let decode_step_capture = decode_step_graph.unwrap_or(false);
    if decode_step_capture {
        if decode_attention_backend
            != DecodeAttentionBackendMode::NativeBf16PagedSplitGqaD128TwoStage
        {
            return Err(
                "--decode-step-graph capture-v1 requires the native D128 decode attention backend"
                    .to_owned(),
            );
        }
        if execution_completion != ExecutionCompletionMode::IterationBatch
            || metadata_transport != MetadataTransportMode::Synchronous
        {
            return Err(
                "--decode-step-graph capture-v1 requires iteration-batch completion and synchronous metadata transport"
                    .to_owned(),
            );
        }
    }
    let staged_step_uploads = step_uploads.unwrap_or(false);
    if staged_step_uploads
        && (execution_completion != ExecutionCompletionMode::IterationBatch
            || metadata_transport != MetadataTransportMode::Synchronous)
    {
        return Err(
            "--step-uploads staged-batch-v1 requires iteration-batch completion and synchronous metadata transport"
                .to_owned(),
        );
    }
    let bit_equivalent_gemm_selection = gemm_algorithm_selection.unwrap_or(false);
    if bit_equivalent_gemm_selection && !gemm_reduction_policy.unwrap_or(false) {
        return Err(
            "--gemm-algorithm-selection bit-equivalent-table-v1 requires --gemm-reduction-policy first-heuristic-split-k-v1"
                .to_owned(),
        );
    }
    let fused_mlp_residual_norm = mlp_residual_norm.unwrap_or(false);
    if fused_mlp_residual_norm && residual_rmsnorm != ResidualRmsNormMode::Fused {
        return Err(
            "--mlp-residual-norm fused-next-norm-v1 requires --residual-rmsnorm fused".to_owned(),
        );
    }
    let fused_qkv_rope = query_key_rope.unwrap_or(false);
    let fused_kv_write = kv_cache_write.unwrap_or(false);
    let dense_prompt_attention = prompt_attention == Some(2);
    let prompt_attention_mma = prompt_attention == Some(1);
    let d128_tensor_core_producer = decode_attention_producer.unwrap_or(false);
    if dense_prompt_attention && !d128_tensor_core_producer {
        return Err(
            "--prompt-attention dense-v1 requires --decode-attention-producer tensor-core-v1"
                .to_owned(),
        );
    }
    if d128_tensor_core_producer {
        if !decode_attention_merge.unwrap_or(false) {
            return Err(
                "--decode-attention-producer tensor-core-v1 requires --decode-attention-merge global-max-v1"
                    .to_owned(),
            );
        }
        if prompt_attention_mma {
            return Err(
                "--decode-attention-producer tensor-core-v1 already covers prompt tokens and excludes --prompt-attention tensor-core-v1"
                    .to_owned(),
            );
        }
    }
    if fused_kv_write && !fused_qkv_rope {
        return Err(
            "--kv-cache-write fused-split-v1 requires --query-key-rope fused-split-v1".to_owned(),
        );
    }
    if fused_qkv_rope
        && projection_bias_backend != ProjectionBiasBackendMode::MergedQkvStrictStagedV1
    {
        return Err(
            "--query-key-rope fused-split-v1 requires --projection-bias-backend merged-qkv-strict-staged-v1"
                .to_owned(),
        );
    }
    let merged_gate_up = mlp_projection.unwrap_or(false);
    if merged_gate_up && !mlp_activation.unwrap_or(false) {
        return Err(
            "--mlp-projection merged-gate-up-v1 requires --mlp-activation fused-silu-multiply-v1"
                .to_owned(),
        );
    }
    let d128_global_merge = decode_attention_merge.unwrap_or(false);
    if native_attention_mode.is_some()
        && (decode_attention_backend
            != DecodeAttentionBackendMode::NativeBf16PagedSplitGqaD128TwoStage
            || !d128_tensor_core_producer
            || !d128_global_merge)
    {
        return Err("--native-attention-mode requires native D128 attention, tensor-core-v1 producer and global-max-v1 merge".into());
    }
    // Only this route has been shown to give a prompt's tokens the same keys
    // and values wherever the prompt is split.
    if prefix_cache_blocks.is_some() && !d128_tensor_core_producer {
        return Err(
            "--prefix-cache-blocks requires --decode-attention-producer tensor-core-v1".into(),
        );
    }
    if let Some(tokens) = attention_kv_chunk_tokens {
        if native_attention_mode != Some(NativeAttentionMode::FixedTileUnsplit) {
            return Err("--attention-kv-chunk-tokens requires fixed-tile-unsplit-v1".into());
        }
        if tokens % 16 != 0 {
            return Err("--attention-kv-chunk-tokens must be a multiple of 16".into());
        }
    }
    if native_attention_mode == Some(NativeAttentionMode::FixedTileUnsplit)
        && !fixed_tile_geometry_supported(
            max_sequence_tokens,
            batch_token_budget,
            max_active_sequences,
        )
    {
        return Err("fixed-tile-unsplit-v1 requires an explicit context bound with a measured geometry: <=8192 tokens with budget <=2048 and <=32 sequences, <=32768 with budget <=256 and <=8, or <=131072 with budget <=32 and <=2".into());
    }
    if d128_global_merge
        && decode_attention_backend
            != DecodeAttentionBackendMode::NativeBf16PagedSplitGqaD128TwoStage
    {
        return Err(
                "--decode-attention-merge global-max-v1 requires the native D128 decode attention backend"
                    .to_owned(),
            );
    }
    if decode_attention_backend.uses_paged_geometry()
        && execution_graph_policy != riley_runtime::llama::ExecutionGraphPolicy::Disabled
    {
        return Err(
            "native-bf16-paged-split-gqa-d128-two-stage is eager-only and requires --execution-graph-policy disabled"
                .to_owned(),
        );
    }
    if decode_attention_backend.uses_paged_geometry()
        && reduction_profile != ReductionProfileMode::CanonicalV1
    {
        return Err(
            "native-bf16-paged-split-gqa-d128-two-stage requires --reduction-profile canonical-v1"
                .to_owned(),
        );
    }
    let owned_decode_graph = owned_decode_graph.unwrap_or(false);
    let owned_decode_batch = owned_decode_batch.unwrap_or(0);
    if matches!(owned_decode_batch, 6..=10) && max_active_sequences > 32 {
        return Err(
            "bounded SM80 decode batching requires --max-active-sequences at most 32".to_owned(),
        );
    }
    if owned_decode_batch == 5 && max_active_sequences > 32 {
        return Err(
            "--owned-decode-batch exact-smallrows-v5 requires --max-active-sequences at most 32"
                .to_owned(),
        );
    }
    if owned_decode_batch == 4 && max_active_sequences > 2 {
        return Err("--owned-decode-batch exact-r2-global-v4 requires --max-active-sequences at most 2; larger batches retain exact-r2-v3".to_owned());
    }

    if (owned_decode_graph || owned_decode_batch != 0)
        && (numerics_profile != NumericsProfileMode::OwnedHfEagerBf16V1
            || execution_completion != ExecutionCompletionMode::IterationBatch)
    {
        return Err(
            "--owned-decode-graph requires owned-hf-eager-bf16-v1 and iteration-batch completion"
                .to_owned(),
        );
    }
    if owned_mlp_graph.unwrap_or(false)
        && (numerics_profile != NumericsProfileMode::OwnedHfEagerBf16V1
            || execution_completion != ExecutionCompletionMode::IterationBatch
            || !mlp_activation.unwrap_or(false))
    {
        return Err("--owned-mlp-graph pure-decode-v1 requires owned HF numerics, iteration-batch completion and fused SiLU".to_owned());
    }
    if numerics_profile == NumericsProfileMode::OwnedHfEagerBf16V1 {
        if metadata_transport != MetadataTransportMode::Synchronous
            || (staged_step_uploads && owned_decode_batch != 10)
            || residual_rmsnorm != ResidualRmsNormMode::Separate
            || decode_step_capture
            || vllm_smol_p128_graph
            || fused_mlp_residual_norm
            || fused_kv_write
            || prompt_attention_mma
            || dense_prompt_attention
            || d128_tensor_core_producer
            || d128_global_merge
            || merged_gate_up
            || gemm_reduction_policy.unwrap_or(false)
            || bit_equivalent_gemm_selection
            || prefill_plateau.is_some()
            || prefill_coalescing.is_some()
            || step_time_target.is_some()
            || prefill_burst.is_some()
            || projection_bias_backend != ProjectionBiasBackendMode::StrictStagedV1
            || fused_qkv_rope
            || c02_runtime_config.is_some()
        {
            return Err("owned-hf-eager-bf16-v1 requires synchronous metadata and separate norms without graph, C02, or component overrides".to_owned());
        }
        if max_sequence_tokens.is_some_and(|n| n > 9216) {
            return Err(
                "owned-hf-eager-bf16-v1 supports --max-sequence-tokens at most 9216".to_owned(),
            );
        }
    }
    let maximum_paged_batch_tokens = match decode_attention_backend {
        DecodeAttentionBackendMode::OwnedHfEagerBf16V1 => 8192,
        DecodeAttentionBackendMode::MaterializedBf16ReferenceD64 => 512,
        // The fixed-tile planner plans up to 2,048 rows.
        _ if native_attention_mode == Some(NativeAttentionMode::FixedTileUnsplit) => 2048,
        _ => NATIVE_BF16_PAGED_SPLIT_GQA_D128_TWO_STAGE_MAX_BATCH_TOKENS,
    };
    if decode_attention_backend.uses_paged_geometry()
        && batch_token_budget > maximum_paged_batch_tokens
    {
        return Err(format!(
            "selected paged attention backend requires --batch-token-budget at most {maximum_paged_batch_tokens}"
        ));
    }
    if decode_attention_backend.uses_paged_geometry() && prefill_chunk_tokens > batch_token_budget {
        return Err(
            "native-bf16-paged-split-gqa-d128-two-stage requires --prefill-chunk-tokens no greater than --batch-token-budget"
                .to_owned(),
        );
    }
    if decode_attention_backend.uses_paged_geometry() && max_active_sequences > batch_token_budget {
        return Err(
            "native-bf16-paged-split-gqa-d128-two-stage requires --max-active-sequences no greater than --batch-token-budget"
                .to_owned(),
        );
    }
    Ok(CliCommand::Serve(ServeOptions {
        model_path: model_path.ok_or_else(|| "serve requires --model PATH".to_owned())?,
        model_id,
        bind_address,
        device_ordinal: match (&tensor_parallel_devices, device_ordinal) {
            (Some(_), Some(_)) => {
                return Err("--tensor-parallel-devices excludes --device".to_owned());
            }
            (Some(devices), None) => devices[0],
            (None, ordinal) => ordinal.unwrap_or(0),
        },
        tensor_parallel_devices: tensor_parallel_devices.unwrap_or_default(),
        max_active_sequences,
        max_waiting_requests: max_waiting_requests.unwrap_or(64),
        admission_timeout_ms: admission_timeout_ms.unwrap_or(30_000),
        request_timeout_ms,
        http_workers,
        max_sequence_tokens,
        max_output_tokens,
        batch_token_budget,
        prefill_chunk_tokens,
        prefill_plateau,
        prefill_coalescing,
        prefill_burst,
        step_time_target,
        prefill_shortest_first: prefill_shortest_first.unwrap_or(false),
        admission_lookahead: admission_lookahead.unwrap_or(0),
        // With the prefix cache a prompt waits for the same block in flight
        // by default (decision D8); outputs do not change.
        prefix_wait_inflight: prefix_wait_inflight.unwrap_or(prefix_cache_blocks.is_some()),
        physical_kv_blocks,
        prefix_cache_blocks,
        api_key_env,
        residual_rmsnorm,
        execution_completion,
        batch_shape_policy,
        batch_shape_buckets,
        metadata_transport,
        sampling_backend: sampling_backend.unwrap_or(SamplingBackendMode::Cpu),
        execution_graph_policy,
        projection_bias_backend,
        decode_attention_backend,
        reduction_profile,
        numerics_profile,
        logit_observation_dir,
        first_heuristic_gemm_reductions: gemm_reduction_policy.unwrap_or(false),
        bit_equivalent_gemm_selection,
        d128_global_merge,
        owned_mlp_graph: owned_mlp_graph.unwrap_or(false),
        fused_silu_multiply: mlp_activation.unwrap_or(false),
        merged_gate_up,
        publish_after_submit: event_publication.unwrap_or(false),
        startup_warmup: startup_warmup.unwrap_or(step_time_target.is_some()),
        staged_step_uploads,
        fused_qkv_rope,
        fused_kv_write,
        prompt_attention_mma,
        dense_prompt_attention,
        d128_tensor_core_producer,
        native_attention_mode,
        attention_kv_chunk_tokens,
        fused_mlp_residual_norm,
        output_row_lm_head: lm_head_rows.unwrap_or(false),
        greedy_fp32_ties: greedy_tie_break.flatten().is_some(),
        greedy_fp32_window_ulps: greedy_tie_break.flatten().unwrap_or(0),
        decode_step_capture,
        owned_decode_graph,
        owned_decode_batch,
        vllm_smol_p128_graph,
        max_weight_bytes,
        shutdown_on_stdin,
        c02_runtime_config,
        c02_audit_dir,
        c02_shutdown_artifact,
    }))
}

fn parse_residual_rmsnorm(value: OsString) -> Result<ResidualRmsNormMode, String> {
    match parse_utf8(value, "--residual-rmsnorm")?.as_str() {
        "fused" => Ok(ResidualRmsNormMode::Fused),
        "separate" => Ok(ResidualRmsNormMode::Separate),
        _ => Err("--residual-rmsnorm requires fused or separate".to_owned()),
    }
}

fn parse_execution_completion(value: OsString) -> Result<ExecutionCompletionMode, String> {
    match parse_utf8(value, "--execution-completion")?.as_str() {
        "per-operation" => Ok(ExecutionCompletionMode::PerOperation),
        "iteration-batch" => Ok(ExecutionCompletionMode::IterationBatch),
        _ => Err("--execution-completion requires per-operation or iteration-batch".to_owned()),
    }
}

fn parse_batch_shape_policy(value: OsString) -> Result<BatchShapePolicyMode, String> {
    match parse_utf8(value, "--batch-shape-policy")?.as_str() {
        "fixed-max" => Ok(BatchShapePolicyMode::FixedMaximum),
        "power-of-two" => Ok(BatchShapePolicyMode::PowerOfTwo),
        _ => Err("--batch-shape-policy requires fixed-max or power-of-two".to_owned()),
    }
}

fn parse_prefill_plateau_rows(value: OsString) -> Result<Vec<usize>, String> {
    parse_utf8(value, "--prefill-plateau-rows")?
        .split(',')
        .map(|entry| {
            entry.parse::<usize>().map_err(|_| {
                "--prefill-plateau-rows requires comma-separated positive decimal integers"
                    .to_owned()
            })
        })
        .collect()
}

fn parse_batch_shape_buckets(value: OsString) -> Result<Vec<usize>, String> {
    let value = parse_utf8(value, "--batch-shape-buckets")?;
    if value.is_empty() {
        return Err("--batch-shape-buckets requires a non-empty comma-separated list".to_owned());
    }
    let mut buckets = Vec::new();
    for entry in value.split(',') {
        if buckets.len() == MAX_BATCH_SHAPE_BUCKETS {
            return Err(format!(
                "--batch-shape-buckets supports at most {MAX_BATCH_SHAPE_BUCKETS} entries"
            ));
        }
        let bucket = entry.parse::<usize>().map_err(|_| {
            "--batch-shape-buckets requires comma-separated positive decimal integers".to_owned()
        })?;
        buckets.push(bucket);
    }
    Ok(buckets)
}

fn validate_batch_shape_buckets(buckets: &[usize], maximum_rows: usize) -> Result<(), String> {
    if buckets.first().copied() != Some(1) {
        return Err("--batch-shape-buckets must start with 1".to_owned());
    }
    if buckets.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err("--batch-shape-buckets must be strictly increasing".to_owned());
    }
    if buckets.last().copied() != Some(maximum_rows) {
        return Err(
            "--batch-shape-buckets must end at the effective --batch-token-budget".to_owned(),
        );
    }
    Ok(())
}

fn parse_metadata_transport(value: OsString) -> Result<MetadataTransportMode, String> {
    match parse_utf8(value, "--metadata-transport")?.as_str() {
        "synchronous" => Ok(MetadataTransportMode::Synchronous),
        "packed-async" => Ok(MetadataTransportMode::PackedAsync),
        _ => Err("--metadata-transport requires synchronous or packed-async".to_owned()),
    }
}

fn parse_sampling_backend(value: OsString) -> Result<SamplingBackendMode, String> {
    match parse_utf8(value, "--sampling-backend")?.as_str() {
        "cpu" => Ok(SamplingBackendMode::Cpu),
        "gpu-greedy" => Ok(SamplingBackendMode::GpuGreedy),
        _ => Err("--sampling-backend requires cpu or gpu-greedy".to_owned()),
    }
}

fn parse_projection_bias_backend(value: OsString) -> Result<ProjectionBiasBackendMode, String> {
    match parse_utf8(value, "--projection-bias-backend")?.as_str() {
        "strict-staged-v1" => Ok(ProjectionBiasBackendMode::StrictStagedV1),
        "cublaslt-bias-epilogue-experimental-v1" => {
            Ok(ProjectionBiasBackendMode::CublasLtBiasEpilogueExperimentalV1)
        }
        "merged-qkv-strict-staged-v1" => Ok(ProjectionBiasBackendMode::MergedQkvStrictStagedV1),
        _ => Err(
            "--projection-bias-backend requires strict-staged-v1 or cublaslt-bias-epilogue-experimental-v1"
                .to_owned(),
        ),
    }
}

fn parse_decode_attention_backend(value: OsString) -> Result<DecodeAttentionBackendMode, String> {
    match parse_utf8(value, "--decode-attention-backend")?.as_str() {
        "existing" => Ok(DecodeAttentionBackendMode::Existing),
        "materialized-bf16-reference-d128" => Ok(DecodeAttentionBackendMode::MaterializedBf16ReferenceD128),
        "materialized-bf16-reference-d64" => Ok(DecodeAttentionBackendMode::MaterializedBf16ReferenceD64),
        "owned-hf-eager-bf16-v1" => Ok(DecodeAttentionBackendMode::OwnedHfEagerBf16V1),
        "native-bf16-paged-split-gqa-d128-two-stage" => {
            Ok(DecodeAttentionBackendMode::NativeBf16PagedSplitGqaD128TwoStage)
        }
        _ => Err(
            "--decode-attention-backend requires existing, native-bf16-paged-split-gqa-d128-two-stage, or materialized-bf16-reference-d128"
                .to_owned(),
        ),
    }
}

fn parse_numerics_profile(value: OsString) -> Result<NumericsProfileMode, String> {
    match parse_utf8(value, "--numerics-profile")?.as_str() {
        "existing" => Ok(NumericsProfileMode::Existing),
        "hf-eager-qwen-p2048-o128-probe-v1" => Ok(NumericsProfileMode::HfEagerQwenP2048O128ProbeV1),
        "owned-hf-eager-bf16-v1" => Ok(NumericsProfileMode::OwnedHfEagerBf16V1),
        _ => Err(
            "--numerics-profile requires existing, owned-hf-eager-bf16-v1, or hf-eager-qwen-p2048-o128-probe-v1".to_owned(),
        ),
    }
}

fn parse_reduction_profile(value: OsString) -> Result<ReductionProfileMode, String> {
    match parse_utf8(value, "--reduction-profile")?.as_str() {
        "canonical-v1" => Ok(ReductionProfileMode::CanonicalV1),
        "fixed-contiguous-37-balanced-v1" => Ok(ReductionProfileMode::FixedContiguous37BalancedV1),
        _ => Err(
            "--reduction-profile requires canonical-v1 or fixed-contiguous-37-balanced-v1"
                .to_owned(),
        ),
    }
}

fn parse_c02_configuration_profile(value: OsString) -> Result<C02ConfigurationProfile, String> {
    match parse_utf8(value, "--c02-configuration-profile")?.as_str() {
        "stable-default" => Ok(C02ConfigurationProfile::StableDefault),
        "max-performance-exact" => Ok(C02ConfigurationProfile::MaxPerformanceExact),
        _ => Err(
            "--c02-configuration-profile requires stable-default or max-performance-exact"
                .to_owned(),
        ),
    }
}

fn parse_c02_runtime_config_options(
    candidate_id: Option<String>,
    configuration_profile: Option<C02ConfigurationProfile>,
    startup_artifact: Option<PathBuf>,
) -> Result<Option<C02RuntimeConfigOptions>, String> {
    if candidate_id.is_none() && configuration_profile.is_none() && startup_artifact.is_none() {
        return Ok(None);
    }
    let (Some(candidate_id), Some(configuration_profile), Some(startup_artifact)) =
        (candidate_id, configuration_profile, startup_artifact)
    else {
        return Err("--c02-candidate-id, --c02-configuration-profile, and \
--c02-startup-artifact must be supplied together"
            .to_owned());
    };
    validate_c02_candidate_id(&candidate_id)?;
    if startup_artifact.as_os_str().is_empty() || !startup_artifact.is_absolute() {
        return Err("--c02-startup-artifact must be an absolute non-empty path".to_owned());
    }
    Ok(Some(C02RuntimeConfigOptions {
        candidate_id,
        configuration_profile,
        startup_artifact,
    }))
}

fn parse_c02_audit_dir(
    runtime_config: Option<&C02RuntimeConfigOptions>,
    audit_dir: Option<PathBuf>,
) -> Result<Option<PathBuf>, String> {
    let Some(audit_dir) = audit_dir else {
        return Ok(None);
    };
    if runtime_config.is_none() {
        return Err("--c02-audit-dir requires complete C02 runtime configuration".to_owned());
    }
    if audit_dir.as_os_str().is_empty() || !audit_dir.is_absolute() {
        return Err("--c02-audit-dir must be an absolute non-empty path".to_owned());
    }
    Ok(Some(audit_dir))
}

fn parse_c02_shutdown_artifact(
    runtime_config: Option<&C02RuntimeConfigOptions>,
    audit_dir: Option<&std::path::Path>,
    artifact: Option<PathBuf>,
) -> Result<Option<C02ShutdownArtifactOptions>, String> {
    let Some(artifact) = artifact else {
        return Ok(None);
    };
    if runtime_config.is_none() {
        return Err(
            "--c02-shutdown-artifact requires complete C02 runtime configuration".to_owned(),
        );
    }
    let audit_dir = audit_dir.ok_or_else(|| {
        "--c02-shutdown-artifact requires --c02-audit-dir as its held evidence root".to_owned()
    })?;
    if artifact.as_os_str().is_empty() || !artifact.is_absolute() {
        return Err("--c02-shutdown-artifact must be an absolute non-empty path".to_owned());
    }
    let relative = artifact.strip_prefix(audit_dir).map_err(|_| {
        "--c02-shutdown-artifact must be a direct child of --c02-audit-dir".to_owned()
    })?;
    let mut components = relative.components();
    let Some(std::path::Component::Normal(component)) = components.next() else {
        return Err("--c02-shutdown-artifact must name one direct-child file".to_owned());
    };
    if components.next().is_some() {
        return Err("--c02-shutdown-artifact must be a direct child of --c02-audit-dir".to_owned());
    }
    let basename = component.to_str().ok_or_else(|| {
        "--c02-shutdown-artifact requires an ASCII-safe UTF-8 basename".to_owned()
    })?;
    if !c02_shutdown_artifact_basename_is_valid(basename) {
        return Err(
            "--c02-shutdown-artifact must be a nonhidden ASCII-safe .json basename of at most 246 bytes"
                .to_owned(),
        );
    }
    Ok(Some(C02ShutdownArtifactOptions {
        basename: basename.to_owned(),
    }))
}

fn c02_shutdown_artifact_basename_is_valid(value: &str) -> bool {
    let bytes = value.as_bytes();
    bytes.len() > b".json".len()
        && bytes.len() <= 246
        // The source contract uses the exact lowercase schema extension,
        // rather than accepting a platform-dependent case variant.
        && bytes.ends_with(b".json")
        && bytes.iter().copied().enumerate().all(|(index, byte)| {
            (index == 0 && byte.is_ascii_alphanumeric())
                || (index != 0
                    && (byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'_')))
        })
}

fn validate_c02_candidate_id(candidate_id: &str) -> Result<(), String> {
    let Some(version_and_rc) = candidate_id.strip_prefix("riley-") else {
        return Err(c02_candidate_id_error());
    };
    let Some((version, rc)) = version_and_rc.rsplit_once("-rc") else {
        return Err(c02_candidate_id_error());
    };
    let mut parts = version.split('.');
    let (Some(major), Some(minor), Some(patch)) = (parts.next(), parts.next(), parts.next()) else {
        return Err(c02_candidate_id_error());
    };
    if parts.next().is_some()
        || !is_canonical_non_negative_decimal(major)
        || !is_canonical_non_negative_decimal(minor)
        || !is_canonical_non_negative_decimal(patch)
        || !is_canonical_positive_decimal(rc)
    {
        return Err(c02_candidate_id_error());
    }
    Ok(())
}

fn is_canonical_non_negative_decimal(value: &str) -> bool {
    !value.is_empty()
        && value.bytes().all(|byte| byte.is_ascii_digit())
        && (value == "0" || !value.starts_with('0'))
}

fn is_canonical_positive_decimal(value: &str) -> bool {
    is_canonical_non_negative_decimal(value) && value != "0"
}

fn c02_candidate_id_error() -> String {
    "--c02-candidate-id must match riley-X.Y.Z-rcN with canonical decimal components".to_owned()
}

/// Context, step and slot bounds under which fixed-tile attention was
/// measured: the 8K serving matrix, and the long-context runs of
/// docs/agentic-serving/02-prefill-and-reuse.md (Qwen 32K with steps of 256
/// and 8 slots, Llama to 112K with steps of 32 and 2 slots). The planner's
/// partial-state workspace grows with context times rows, which these bounds
/// keep inside what those runs allocated.
fn fixed_tile_geometry_supported(
    max_sequence_tokens: Option<usize>,
    batch_token_budget: usize,
    max_active_sequences: usize,
) -> bool {
    let Some(tokens) = max_sequence_tokens else {
        return false;
    };
    (tokens <= 8192 && batch_token_budget <= 2048 && max_active_sequences <= 32)
        || (tokens <= 32_768 && batch_token_budget <= 512 && max_active_sequences <= 8)
        || (tokens <= 131_072 && batch_token_budget <= 32 && max_active_sequences <= 2)
}

#[cfg(any(feature = "cuda", test))]
fn validate_reduction_profile_context(
    profile: ReductionProfileMode,
    maximum_sequence_tokens: usize,
) -> Result<(), String> {
    if profile == ReductionProfileMode::FixedContiguous37BalancedV1
        && maximum_sequence_tokens > FIXED37_MAX_SEQUENCE_TOKENS
    {
        return Err(format!(
            "--reduction-profile fixed-contiguous-37-balanced-v1 requires an effective \
--max-sequence-tokens no greater than {FIXED37_MAX_SEQUENCE_TOKENS}"
        ));
    }
    Ok(())
}

fn ensure_finished(arguments: &mut impl Iterator<Item = OsString>) -> Result<(), String> {
    match arguments.next() {
        None => Ok(()),
        Some(extra) => Err(format!("unexpected argument {}", display_argument(&extra))),
    }
}

fn next_value(
    arguments: &mut impl Iterator<Item = OsString>,
    option: &str,
) -> Result<OsString, String> {
    arguments
        .next()
        .ok_or_else(|| format!("{option} requires a value"))
}

fn parse_utf8(value: OsString, option: &str) -> Result<String, String> {
    value
        .into_string()
        .map_err(|_| format!("{option} requires a UTF-8 value"))
}

fn parse_timeout_ms(value: OsString, option: &str) -> Result<u64, String> {
    let milliseconds: u64 = parse_number(value, option)?;
    if !(1..=3_600_000).contains(&milliseconds) {
        return Err(format!("{option} must be between 1 and 3600000"));
    }
    Ok(milliseconds)
}

fn parse_number<T>(value: OsString, option: &str) -> Result<T, String>
where
    T: std::str::FromStr,
{
    let value = parse_utf8(value, option)?;
    value
        .parse::<T>()
        .map_err(|_| format!("{option} requires a non-negative decimal integer"))
}

fn set_once<T>(slot: &mut Option<T>, value: T, option: &str) -> Result<(), String> {
    if slot.replace(value).is_some() {
        Err(format!("{option} may occur only once"))
    } else {
        Ok(())
    }
}

fn display_argument(argument: &OsStr) -> String {
    argument.to_string_lossy().into_owned()
}

#[cfg(any(feature = "cuda", test))]
const fn native_bf16_paged_split_gqa_d128_two_stage_geometry_supported(
    query_heads: usize,
    key_value_heads: usize,
    head_size: usize,
    page_size: usize,
) -> bool {
    query_heads != 0
        && key_value_heads != 0
        && query_heads % key_value_heads == 0
        && query_heads / key_value_heads
            <= NATIVE_BF16_PAGED_SPLIT_GQA_D128_TWO_STAGE_MAX_GROUP_HEADS
        && (head_size == NATIVE_BF16_PAGED_SPLIT_GQA_D128_TWO_STAGE_HEAD_SIZE
            || head_size == NATIVE_BF16_PAGED_SPLIT_GQA_D64_TWO_STAGE_HEAD_SIZE)
        && page_size == NATIVE_BF16_PAGED_SPLIT_GQA_D128_TWO_STAGE_PAGE_SIZE
}

#[cfg(any(feature = "cuda", test))]
const fn native_bf16_paged_split_gqa_d128_two_stage_context_supported(
    maximum_sequence_tokens: usize,
) -> bool {
    maximum_sequence_tokens <= NATIVE_BF16_PAGED_SPLIT_GQA_D128_TWO_STAGE_MAX_SEQUENCE_TOKENS
}

#[cfg(feature = "cuda")]
fn validate_native_bf16_paged_split_gqa_d128_two_stage_model(
    backend: DecodeAttentionBackendMode,
    model: &riley_model::LoadedModel,
    max_sequence_tokens: usize,
) -> Result<(), String> {
    if !backend.uses_paged_geometry() {
        return Ok(());
    }

    let spec = model.spec();
    if backend == DecodeAttentionBackendMode::OwnedHfEagerBf16V1 {
        if spec.dtype().name() != "bf16" || max_sequence_tokens > 9216 || spec.blocks().is_empty() {
            return Err(
                "owned-hf-eager-bf16-v1 requires BF16 blocks and sequence<=9216".to_owned(),
            );
        }
        return Ok(()); // Exact supported model geometry is checked by the runtime before weight upload.
    }
    if backend == DecodeAttentionBackendMode::MaterializedBf16ReferenceD64 {
        if spec.dtype().name() != "bf16"
            || max_sequence_tokens > 32768
            || spec.blocks().is_empty()
            || spec.blocks().iter().any(|b| {
                let a = b.attention();
                a.head_dimension() != 64
                    || a.query_heads() == 0
                    || a.key_value_heads() == 0
                    || a.query_heads() % a.key_value_heads() != 0
                    || a.query_heads() / a.key_value_heads() > 8
            })
        {
            return Err("materialized-bf16-reference-d64 requires BF16 D64 GQA ratio<=8 and sequence<=32768".to_owned());
        }
        return Ok(());
    }
    // The bound is on the sequences the server admits, not on the checkpoint
    // context: a longer-context model serves with --max-sequence-tokens.
    if !native_bf16_paged_split_gqa_d128_two_stage_context_supported(max_sequence_tokens) {
        return Err(format!(
            "{} requires --max-sequence-tokens at most {}; found {}",
            backend.cli_id(),
            NATIVE_BF16_PAGED_SPLIT_GQA_D128_TWO_STAGE_MAX_SEQUENCE_TOKENS,
            max_sequence_tokens,
        ));
    }
    if spec.dtype().name() != "bf16" {
        return Err(format!(
            "{} requires a BF16 model, found {}",
            backend.cli_id(),
            spec.dtype()
        ));
    }
    let page_size = riley_runtime::paged_kv::KV_BLOCK_SIZE;
    if page_size != NATIVE_BF16_PAGED_SPLIT_GQA_D128_TWO_STAGE_PAGE_SIZE {
        return Err(format!(
            "{} requires {}-token paged KV blocks, found {page_size}",
            backend.cli_id(),
            NATIVE_BF16_PAGED_SPLIT_GQA_D128_TWO_STAGE_PAGE_SIZE,
        ));
    }
    let Some(first) = spec.blocks().first() else {
        return Err(format!(
            "{} requires at least one decoder block",
            backend.cli_id()
        ));
    };
    for block in spec.blocks() {
        let attention = block.attention();
        if !native_bf16_paged_split_gqa_d128_two_stage_geometry_supported(
            attention.query_heads(),
            attention.key_value_heads(),
            attention.head_dimension(),
            page_size,
        ) {
            return Err(format!(
                "{} requires at most {} query heads per key/value head, D={} and page={}; layer {} has QH={} KVH={} D={}",
                backend.cli_id(),
                NATIVE_BF16_PAGED_SPLIT_GQA_D128_TWO_STAGE_MAX_GROUP_HEADS,
                NATIVE_BF16_PAGED_SPLIT_GQA_D128_TWO_STAGE_HEAD_SIZE,
                NATIVE_BF16_PAGED_SPLIT_GQA_D128_TWO_STAGE_PAGE_SIZE,
                block.index(),
                attention.query_heads(),
                attention.key_value_heads(),
                attention.head_dimension(),
            ));
        }
    }
    debug_assert!(
        native_bf16_paged_split_gqa_d128_two_stage_geometry_supported(
            first.attention().query_heads(),
            first.attention().key_value_heads(),
            first.attention().head_dimension(),
            page_size,
        )
    );
    Ok(())
}

#[cfg(any(feature = "cuda", test))]
fn native_bf16_paged_split_gqa_d128_two_stage_startup_receipt(
    resolved_ragged_backend: &str,
    query_heads: usize,
    key_value_heads: usize,
    head_size: usize,
) -> Result<String, String> {
    if resolved_ragged_backend != NATIVE_BF16_PAGED_SPLIT_GQA_D128_TWO_STAGE_RAGGED_BACKEND_ID {
        return Err(format!(
            "native-bf16-paged-split-gqa-d128-two-stage resolved unexpected ragged backend {resolved_ragged_backend}; expected {NATIVE_BF16_PAGED_SPLIT_GQA_D128_TWO_STAGE_RAGGED_BACKEND_ID}"
        ));
    }
    Ok(format!(
        "RILEY_DECODE_ATTENTION requested_backend=native-bf16-paged-split-gqa-d128-two-stage resolved_ragged_backend={resolved_ragged_backend} fallback_reason=none query_heads={query_heads} key_value_heads={key_value_heads} head_size={head_size} page_size={NATIVE_BF16_PAGED_SPLIT_GQA_D128_TWO_STAGE_PAGE_SIZE} graph=false",
    ))
}

#[cfg(any(feature = "cuda", test))]
fn projection_bias_backend_startup_receipt(
    requested_backend: ProjectionBiasBackendMode,
    resolved_backend: &str,
) -> Result<String, String> {
    if requested_backend.cli_id() != resolved_backend {
        return Err(format!(
            "projection bias requested backend {} resolved unexpected backend {resolved_backend}",
            requested_backend.cli_id(),
        ));
    }
    Ok(format!(
        "RILEY_PROJECTION_BIAS requested_backend={} resolved_backend={resolved_backend} fallback_reason=none",
        requested_backend.cli_id(),
    ))
}

#[cfg(not(feature = "cuda"))]
fn run_serve(
    options: ServeOptions,
    _launch_arguments: &[OsString],
    _launch_environment: &[(OsString, OsString)],
) -> Result<(), String> {
    let _ = (
        options.model_path,
        options.model_id,
        options.bind_address,
        options.device_ordinal,
        options.max_active_sequences,
        options.max_waiting_requests,
        options.max_sequence_tokens,
        options.max_output_tokens,
        options.batch_token_budget,
        options.prefill_chunk_tokens,
        options.physical_kv_blocks,
        options.residual_rmsnorm,
        options.execution_completion,
        options.step_time_target,
        options.batch_shape_policy,
        options.batch_shape_buckets,
        options.metadata_transport,
        options.sampling_backend,
        options.execution_graph_policy,
        options.projection_bias_backend,
        options.decode_attention_backend,
        options.reduction_profile,
        options.max_weight_bytes,
        options.shutdown_on_stdin,
        options.c02_runtime_config,
        options.c02_audit_dir,
        options.c02_shutdown_artifact,
    );
    Err("serve requires a build with --features server,cuda".to_owned())
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_lines)]
fn run_serve(
    options: ServeOptions,
    launch_arguments: &[OsString],
    launch_environment: &[(OsString, OsString)],
) -> Result<(), String> {
    use std::net::{IpAddr, Ipv4Addr, SocketAddr};
    use std::sync::Arc;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    use riley_model::{LoadLimits, LoadedModel};
    use riley_runtime::llama::{
        LlamaBatchMetadataConfig, LlamaReductionProfile, PreparedLlamaBatchExecutorConfig,
        PreparedLlamaForwardConfig,
    };
    use riley_runtime::paged_kv::KV_BLOCK_SIZE;
    use riley_scheduler::{OverloadPolicy, SchedulerConfig};
    use riley_server::chat::ChatTemplate;
    use riley_server::domain::{ModelMetadata, RequestLimits};
    use riley_server::engine::{
        CudaBackendConfig, CudaEngineResources, EngineConfig, InferenceEngine,
    };
    use riley_server::service::{CompletionBackend, ServerConfig, start_server_with_chat};

    #[cfg(not(unix))]
    return Err("serve currently requires POSIX SIGINT/SIGTERM support".to_owned());
    #[cfg(unix)]
    let shutdown_signals = Arc::new(
        signal::ShutdownSignals::block()
            .map_err(|error| format!("could not block shutdown signals: {error}"))?,
    );
    let shutdown_metrics_path = shutdown_metrics_path_from_env()?;
    let c02_runtime_config = options.c02_runtime_config;
    let c02_audit_dir = options.c02_audit_dir;
    let c02_shutdown_artifact = options.c02_shutdown_artifact;
    if shutdown_metrics_path.is_some() && c02_shutdown_artifact.is_some() {
        return Err(format!(
            "{SHUTDOWN_METRICS_ENV} and --c02-shutdown-artifact are mutually exclusive"
        ));
    }

    validate_positive("--max-active-sequences", options.max_active_sequences)?;
    validate_positive("--max-waiting-requests", options.max_waiting_requests)?;
    validate_positive("--batch-token-budget", options.batch_token_budget)?;
    validate_positive("--prefill-chunk-tokens", options.prefill_chunk_tokens)?;
    if options.prefill_chunk_tokens > options.batch_token_budget {
        return Err("--prefill-chunk-tokens must not exceed --batch-token-budget".to_owned());
    }
    if options.vllm_smol_p128_graph
        && (options.max_active_sequences != 1
            || !matches!(options.batch_token_budget, 1 | 128)
            || options.prefill_chunk_tokens != options.batch_token_budget
            || options.batch_shape_policy != BatchShapePolicyMode::FixedMaximum)
    {
        return Err("vllm-smol-p128-v1 requires one active sequence, fixed-max shape, and matching batch/prefill budgets of 1 or 128".to_owned());
    }
    if options.batch_token_budget < options.max_active_sequences {
        return Err(
            "--batch-token-budget must permit at least one token per active sequence".to_owned(),
        );
    }
    if options.max_weight_bytes == 0 {
        return Err("--max-weight-bytes must be greater than zero".to_owned());
    }

    let bind_address = options
        .bind_address
        .parse::<SocketAddr>()
        .map_err(|_| "--bind must be an IP socket address such as 127.0.0.1:8080".to_owned())?;
    if c02_runtime_config.is_some() && bind_address.ip() != IpAddr::V4(Ipv4Addr::LOCALHOST) {
        return Err("C02 evidence mode requires --bind 127.0.0.1:PORT".to_owned());
    }
    // Open the private root and retain its descriptor chain before model/CUDA
    // setup. Generation audit and shutdown-v2 writers clone this one held
    // root, so later pathname rebinding cannot redirect either evidence leaf.
    let c02_audit_root = c02_audit_dir
        .as_deref()
        .map(c02_open_audit_root)
        .transpose()?;
    let c02_process_identity = c02_audit_root
        .as_ref()
        .map(|_| c02_capture_process_identity())
        .transpose()?;
    let load_limits = LoadLimits::default()
        .with_weight_byte_limits(options.max_weight_bytes, options.max_weight_bytes)
        .map_err(|error| format!("invalid model load limit: {error}"))?;
    let model = LoadedModel::load(&options.model_path, load_limits)
        .map_err(|error| format!("model load failed: {error}"))?;
    let attention_heads = model.spec().blocks().first().map_or((0, 0), |block| {
        (
            block.attention().query_heads(),
            block.attention().key_value_heads(),
        )
    });
    let attention_head_size = model
        .spec()
        .blocks()
        .first()
        .map_or(0, |block| block.attention().head_dimension());
    let model_context = model.spec().max_sequence_length();
    let max_sequence_tokens = options.max_sequence_tokens.unwrap_or(
        if options.numerics_profile == NumericsProfileMode::OwnedHfEagerBf16V1 {
            model_context.min(9216)
        } else {
            model_context
        },
    );
    if max_sequence_tokens < 2 || max_sequence_tokens > model_context {
        return Err(format!(
            "--max-sequence-tokens must be between 2 and the model bound {model_context}"
        ));
    }
    validate_native_bf16_paged_split_gqa_d128_two_stage_model(
        options.decode_attention_backend,
        &model,
        max_sequence_tokens,
    )?;
    if options.native_attention_mode == Some(NativeAttentionMode::FixedTileUnsplit)
        && model
            .spec()
            .blocks()
            .iter()
            .any(|block| !matches!(block.attention().head_dimension(), 64 | 128))
    {
        return Err(
            "fixed-tile-unsplit-v1 requires head dimension 64 or 128 in every layer".into(),
        );
    }
    validate_reduction_profile_context(options.reduction_profile, max_sequence_tokens)?;
    let default_output_tokens = 1_024_usize.min(max_sequence_tokens - 1);
    let max_output_tokens = options.max_output_tokens.unwrap_or(default_output_tokens);
    if max_output_tokens == 0 || max_output_tokens >= max_sequence_tokens {
        return Err("--max-output-tokens must be positive and smaller than the context".to_owned());
    }

    let blocks_per_sequence = max_sequence_tokens.div_ceil(KV_BLOCK_SIZE);
    let full_active_promise = options
        .max_active_sequences
        .checked_mul(blocks_per_sequence)
        .ok_or_else(|| "KV block promise overflowed".to_owned())?;
    // The cache's blocks come on top of the promise, so that a small active
    // set does not leave it a pool too small to hold a few prompts.
    let physical_kv_blocks = match options.physical_kv_blocks {
        Some(blocks) => blocks,
        None => full_active_promise
            .checked_add(options.prefix_cache_blocks.unwrap_or(0))
            .ok_or_else(|| "KV block count overflowed".to_owned())?,
    };
    validate_positive("--kv-blocks", physical_kv_blocks)?;
    let maximum_live_requests = options
        .max_active_sequences
        .checked_add(options.max_waiting_requests)
        .ok_or_else(|| "request capacity overflowed".to_owned())?;
    // Admission commands cover active plus waiting requests. Keep one extra
    // slot for metrics/wake control traffic, without increasing inference
    // or scheduler waiting capacity.
    let command_queue_capacity = maximum_live_requests
        .checked_add(1)
        .ok_or_else(|| "command queue capacity overflowed".to_owned())?;
    let maximum_waiting_prompt_tokens = options
        .max_waiting_requests
        .checked_mul(max_sequence_tokens)
        .ok_or_else(|| "waiting prompt-token capacity overflowed".to_owned())?;

    let scheduler = SchedulerConfig {
        max_waiting_requests: options.max_waiting_requests,
        max_waiting_prompt_tokens: maximum_waiting_prompt_tokens,
        max_active_sequences: options.max_active_sequences,
        max_sequence_tokens,
        iteration_token_budget: options.batch_token_budget,
        max_prefill_chunk_tokens: options.prefill_chunk_tokens,
        aging_threshold_ns: 100_000_000,
        overload_policy: OverloadPolicy::Wait,
        admission_timeout_ns: Some(options.admission_timeout_ms * 1_000_000),
        max_promised_kv_blocks: physical_kv_blocks,
        metrics_window_samples: 1_024,
    };
    let batch_metadata = LlamaBatchMetadataConfig::new(
        options.max_active_sequences,
        options.batch_token_budget,
        physical_kv_blocks,
        options.max_active_sequences,
        physical_kv_blocks,
    )
    .map_err(|error| format!("invalid batch configuration: {error}"))?;
    let forward = match options.projection_bias_backend {
        ProjectionBiasBackendMode::StrictStagedV1 => PreparedLlamaForwardConfig::default(),
        ProjectionBiasBackendMode::CublasLtBiasEpilogueExperimentalV1 => {
            PreparedLlamaForwardConfig::default().with_cublaslt_bias_epilogue_projection_bias()
        }
        ProjectionBiasBackendMode::MergedQkvStrictStagedV1 => {
            PreparedLlamaForwardConfig::default().with_merged_qkv_projection()
        }
    };
    let owned_wide_query = options.numerics_profile == NumericsProfileMode::OwnedHfEagerBf16V1
        && model.spec().blocks().first().is_some_and(|b| {
            b.attention().query_heads() * b.attention().head_dimension()
                > model.spec().embedding().hidden_size()
        });
    let forward = if owned_wide_query {
        forward.with_merged_qkv_projection()
    } else {
        forward
    };
    let forward = if options.merged_gate_up {
        forward.with_merged_gate_up_projection()
    } else {
        forward
    };
    let forward = if options.first_heuristic_gemm_reductions {
        forward.with_first_heuristic_gemm_reductions()
    } else {
        forward
    };
    let forward = if options.bit_equivalent_gemm_selection {
        forward.with_bit_equivalent_gemm_selection()
    } else {
        forward
    };
    let executor = PreparedLlamaBatchExecutorConfig::new(batch_metadata, forward);
    let executor = match options.residual_rmsnorm {
        ResidualRmsNormMode::Fused => executor.with_fused_residual_norm(),
        ResidualRmsNormMode::Separate => executor.with_separate_residual_norm(),
    };
    let executor = match options.execution_completion {
        ExecutionCompletionMode::PerOperation => executor.with_per_operation_completion(),
        ExecutionCompletionMode::IterationBatch => executor.with_iteration_batch_completion(),
    };
    let executor = match options.metadata_transport {
        MetadataTransportMode::Synchronous => executor.with_synchronous_metadata(),
        MetadataTransportMode::PackedAsync => executor.with_packed_async_metadata(),
    };
    let executor = if options.staged_step_uploads {
        executor.with_staged_step_uploads()
    } else {
        executor
    };
    let executor = match options.batch_shape_policy {
        BatchShapePolicyMode::FixedMaximum => executor.with_fixed_maximum_shape(),
        BatchShapePolicyMode::PowerOfTwo => match options.batch_shape_buckets.as_deref() {
            Some(buckets) => executor
                .with_custom_active_row_buckets(buckets)
                .map_err(|error| format!("invalid batch shape buckets: {error}"))?,
            None => executor.with_active_row_buckets(),
        },
    };
    let executor = match options.reduction_profile {
        ReductionProfileMode::CanonicalV1 => {
            executor.with_reduction_profile(LlamaReductionProfile::CanonicalV1)
        }
        ReductionProfileMode::FixedContiguous37BalancedV1 => {
            executor.with_reduction_profile(LlamaReductionProfile::FixedContiguous37BalancedV1)
        }
    };
    let executor = if options.vllm_smol_p128_graph {
        executor.with_vllm_smol_p128_graph()
    } else {
        executor
    };
    let executor = if options.fused_silu_multiply {
        executor.with_fused_silu_multiply()
    } else {
        executor
    };
    let executor = if options.owned_mlp_graph {
        executor.with_owned_mlp_graphs()
    } else {
        executor
    };
    let executor = if options.fused_qkv_rope || owned_wide_query {
        executor.with_fused_qkv_rope()
    } else {
        executor
    };
    let executor = if options.fused_kv_write {
        executor.with_fused_kv_write()
    } else {
        executor
    };
    let executor = if options.prompt_attention_mma {
        executor.with_prompt_attention_mma()
    } else {
        executor
    };
    let executor = if options.dense_prompt_attention {
        executor.with_dense_prompt_attention()
    } else {
        executor
    };
    let executor = if options.d128_tensor_core_producer {
        executor.with_d128_tensor_core_producer()
    } else {
        executor
    };
    let executor = if options.fused_mlp_residual_norm {
        executor.with_fused_mlp_residual_norm()
    } else {
        executor
    };
    let executor = if options.output_row_lm_head {
        executor.with_output_row_lm_head()
    } else {
        executor
    };
    let executor = if options.greedy_fp32_ties {
        executor.with_greedy_fp32_window(options.greedy_fp32_window_ulps)
    } else {
        executor
    };
    // The native D128 mode is eager-only and must retain its explicit
    // selection. Graph-capable existing modes keep the established
    // grouped-head selection; the default remains the legacy path.
    let executor = match options.owned_decode_batch {
        1 => {
            eprintln!("RILEY_OWNED_BATCH mode=grouped-v1 rows_per_matrix=1");
            executor.with_owned_decode_batch()
        }
        2 => {
            eprintln!("RILEY_OWNED_BATCH mode=lt-mlp-v2 coalesced_n=11008 coalesced_k=2048");
            executor.with_owned_mlp_decode_batch()
        }
        3 => {
            eprintln!(
                "RILEY_OWNED_BATCH mode=exact-r2-v3 q4_r2_gate=true cached_request_rows=true atomic_prefill=true"
            );
            executor.with_exact_r2_decode_batch()
        }
        4 => {
            eprintln!(
                "RILEY_OWNED_BATCH mode=exact-r2-global-v4 q4_r2_gate=true q4_r2_down_output_global=true cached_request_rows=true atomic_prefill=true"
            );
            executor.with_exact_r2_global_decode_batch()
        }
        5 => {
            eprintln!(
                "RILEY_OWNED_BATCH mode=exact-smallrows-v5 actual_row_graph_keys=true cached_request_rows=true atomic_prefill=true"
            );
            executor.with_exact_smallrows_decode_batch()
        }
        6 => {
            eprintln!(
                "RILEY_OWNED_BATCH mode=bounded-gateup-sm80-v1 max_gemm_rows=16 actual_row_graph_keys=true"
            );
            executor.with_bounded_sm80_gateup_batch()
        }
        7 => {
            eprintln!(
                "RILEY_OWNED_BATCH mode=bounded-projections-sm80-v2 q_rows=32 output_rows=8 down_rows=4"
            );
            executor.with_bounded_sm80_projection_batch()
        }
        8 => {
            eprintln!(
                "RILEY_OWNED_BATCH mode=native-kv-sm80-v3 q_rows=32 output_rows=8 down_rows=4 kv_reuse=2,4,8 native_k_stride=32 kv_unroll=16"
            );
            executor.with_bounded_sm80_projection_kv_batch()
        }
        9 => {
            eprintln!(
                "RILEY_OWNED_BATCH mode=native-attention-sm80-v4 kv_vector_bytes=16 gqa_reuse=4 fused_decode_scale=true"
            );
            executor.with_bounded_sm80_attention_batch()
        }
        10 => {
            eprintln!(
                "RILEY_OWNED_BATCH mode=native-prefill-sm80-v5 prefill_gate_original=64..130 prefill_gate_merged=161..576 prefill_down_native_lt_v7=161..576 prefill_gate_lt_v7=257..512 decode_down_slice_v9=5..32 decode_gate_up_native_v8=17..32 paged_attention_chunk_v6=2..32 attention_t=24..216"
            );
            executor.with_bounded_sm80_prefill_batch()
        }
        _ => executor,
    };
    let executor = if options.owned_decode_graph {
        eprintln!(
            "RILEY_OWNED_GRAPH mode=segments-v1 attention_capture=qualified exact_bucket=true"
        );
        executor.with_owned_decode_graph()
    } else {
        executor
    };
    let executor = match options.decode_attention_backend {
        DecodeAttentionBackendMode::OwnedHfEagerBf16V1 => executor
            .with_owned_hf_eager_bf16()
            .with_serving_sequence_token_bound(max_sequence_tokens),
        DecodeAttentionBackendMode::MaterializedBf16ReferenceD128 => executor
            .with_materialized_bf16_reference_d128()
            .with_serving_sequence_token_bound(max_sequence_tokens),
        DecodeAttentionBackendMode::MaterializedBf16ReferenceD64 => executor
            .with_materialized_bf16_reference_d64()
            .with_serving_sequence_token_bound(max_sequence_tokens),
        DecodeAttentionBackendMode::Existing => {
            if options.execution_graph_policy
                == riley_runtime::llama::ExecutionGraphPolicy::Disabled
            {
                executor
            } else {
                executor.with_grouped_ragged_attention_heads()
            }
        }
        DecodeAttentionBackendMode::NativeBf16PagedSplitGqaD128TwoStage => {
            let executor = executor
                .with_native_bf16_paged_split_gqa_d128_two_stage()
                .with_serving_sequence_token_bound(max_sequence_tokens);
            let executor = if options.d128_global_merge {
                executor.with_d128_global_merge()
            } else {
                executor
            };
            if options.decode_step_capture {
                executor.with_decode_step_capture()
            } else {
                executor
            }
        }
    };
    let model_id = options
        .model_id
        .unwrap_or_else(|| model.provenance().source_model().to_owned());
    // A template that does not compile disables only the chat endpoint.
    let chat_template = match model.chat_template().map(ChatTemplate::compile) {
        Some(Ok(template)) => Some(Arc::new(template)),
        Some(Err(error)) => {
            eprintln!("RILEY_CHAT disabled: {error}");
            None
        }
        None => {
            eprintln!("RILEY_CHAT disabled: the checkpoint lists no chat template");
            None
        }
    };
    let created_unix_seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let warmup_model_id = model_id.clone();
    let metadata = ModelMetadata {
        model_id,
        created_unix_seconds,
        owned_by: "riley".to_owned(),
        context_window_tokens: max_sequence_tokens,
        max_output_tokens,
    };
    #[cfg(all(feature = "hf-exact-probe", unix))]
    if options.numerics_profile == NumericsProfileMode::HfEagerQwenP2048O128ProbeV1 {
        if c02_runtime_config.is_some()
            || c02_audit_root.is_some()
            || c02_shutdown_artifact.is_some()
        {
            return Err(
                "C02 evidence mode is not available with the HF-exact numerics profile".to_owned(),
            );
        }
        if !options.tensor_parallel_devices.is_empty() {
            return Err("the HF-exact numerics profile runs on one GPU".to_owned());
        }
        return run_serve_hf_exact(HfExactServe {
            metadata,
            model,
            device_ordinal: options.device_ordinal,
            max_waiting_requests: options.max_waiting_requests,
            admission_timeout_ms: options.admission_timeout_ms,
            request_timeout_ms: options.request_timeout_ms,
            http_workers: options.http_workers,
            maximum_live_requests,
            max_output_tokens,
            bind_address,
            shutdown_on_stdin: options.shutdown_on_stdin,
            logit_observation_dir: options.logit_observation_dir,
            shutdown_signals,
            shutdown_metrics_path,
        });
    }
    if let Some(mode) = options.native_attention_mode {
        riley_runtime::set_native_d128_attention_flashinfer(mode.setting());
        if mode == NativeAttentionMode::FixedTileUnsplit {
            let (prompt, generated) =
                attention_kv_chunks(options.attention_kv_chunk_tokens, attention_heads.1);
            riley_runtime::set_native_flashinfer_kv_chunk(prompt);
            if !riley_runtime::set_native_flashinfer_generated_kv_chunk(generated) {
                return Err(format!("invalid generated-row KV chunk {generated:?}"));
            }
            eprintln!(
                "RILEY_ATTENTION_KV_CHUNK prompt={prompt} generated={}",
                generated.unwrap_or(prompt)
            );
        }
        eprintln!("RILEY_NATIVE_ATTENTION mode={}", mode.cli_id());
    }
    let resources = CudaEngineResources::prepare(
        metadata,
        model,
        CudaBackendConfig {
            device_ordinal: options.device_ordinal,
            tensor_parallel_devices: options.tensor_parallel_devices.clone(),
            scheduler,
            executor,
            gpu_greedy: options.sampling_backend == SamplingBackendMode::GpuGreedy,
        },
    )
    .map_err(|error| format!("CUDA backend preparation failed: {error}"))?
    .with_execution_graph_policy(options.execution_graph_policy)
    .with_prefill_plateau_policy(options.prefill_plateau.clone())
    .and_then(|engine| engine.with_prefill_coalescing_policy(options.prefill_coalescing))
    .and_then(|engine| engine.with_prefill_burst_policy(options.prefill_burst))
    .map(|engine| {
        engine
            .with_step_time_target(options.step_time_target)
            .with_prefill_shortest_first(options.prefill_shortest_first)
            .with_admission_lookahead(options.admission_lookahead)
            .with_prefix_wait_inflight(options.prefix_wait_inflight)
    })
    .and_then(|engine| engine.with_prefix_cache(options.prefix_cache_blocks))
    .map_err(|error| {
        format!("invalid prefill plateau, coalescing or prefix cache policy: {error}")
    })?;
    let calibration_buckets = if options.step_time_target.is_some() && options.startup_warmup {
        resources
            .effective_runtime_facts()
            .batch_shape_buckets()
            .to_vec()
    } else {
        Vec::new()
    };
    let native_d128_two_stage_startup_receipt = if options.decode_attention_backend
        == DecodeAttentionBackendMode::NativeBf16PagedSplitGqaD128TwoStage
    {
        let facts = resources.effective_runtime_facts();
        Some(native_bf16_paged_split_gqa_d128_two_stage_startup_receipt(
            facts.attention_decode(),
            attention_heads.0,
            attention_heads.1,
            attention_head_size,
        )?)
    } else {
        None
    };
    if matches!(
        options.decode_attention_backend,
        DecodeAttentionBackendMode::MaterializedBf16ReferenceD128
            | DecodeAttentionBackendMode::MaterializedBf16ReferenceD64
    ) {
        let facts = resources.effective_runtime_facts();
        let actual = facts.attention_decode();
        let expected = if options.decode_attention_backend
            == DecodeAttentionBackendMode::MaterializedBf16ReferenceD64
        {
            "riley.cuda.ragged-paged-attention.materialized-bf16-reference.d64.v1"
        } else {
            "riley.cuda.ragged-paged-attention.materialized-bf16-reference.d128.v1"
        };
        if actual != expected {
            return Err(format!(
                "materialized BF16 reference selection mismatch: {actual}"
            ));
        }
    }
    let projection_bias_startup_receipt = {
        let facts = resources.effective_runtime_facts();
        if options.numerics_profile == NumericsProfileMode::OwnedHfEagerBf16V1 {
            if facts.attention_prefill() != "riley.cuda.owned-hf-bf16-gqa-tiled-f32.v1"
                || facts.attention_decode() != "riley.cuda.owned-hf-bf16-gqa-tiled-f32.v1"
                || facts.gemm_reduction_policy() != "owned-hf-eager-bf16-v1"
            {
                return Err("owned numerical profile resolved an unexpected backend".to_owned());
            }
            format!(
                "RILEY_PROJECTION_BIAS requested_profile=owned-hf-eager-bf16-v1 resolved_backend={} fallback_reason=none",
                facts.projection_bias_backend()
            )
        } else {
            projection_bias_backend_startup_receipt(
                options.projection_bias_backend,
                facts.projection_bias_backend(),
            )?
        }
    };
    let (c02_receipt, c02_generation_audit) = match c02_runtime_config.as_ref() {
        Some(c02) => {
            let facts = resources.effective_runtime_facts();
            let effective_config = c02_effective_config_from_facts(&facts)?;
            let runtime_identity = c02_runtime_identity(
                c02.configuration_profile,
                launch_arguments,
                launch_environment,
            )?;
            let receipt = c02_endpoint_receipt(c02, &runtime_identity, &effective_config)?;
            let generation_audit = match (c02_audit_root.as_ref(), c02_process_identity) {
                (Some(directory), Some(process_identity)) => {
                    Some(Arc::new(C02GenerationAuditWriter::new(
                        Arc::clone(directory),
                        c02,
                        &runtime_identity,
                        process_identity,
                    )?))
                }
                (Some(_), None) => {
                    return Err("C02 audit root has no captured process identity".to_owned());
                }
                (None, _) => None,
            };
            (Some(receipt), generation_audit)
        }
        None => (None, None),
    };
    let resources = match c02_generation_audit {
        Some(generation_audit) => resources.with_c02_generation_audit(generation_audit),
        None => resources,
    };
    let engine = Arc::new(
        InferenceEngine::start_cuda(
            resources,
            EngineConfig {
                command_queue_capacity,
                event_channel_capacity: 32,
                max_inflight_requests: maximum_live_requests,
                admission_timeout: Duration::from_millis(options.admission_timeout_ms),
                idle_poll_interval: Duration::from_millis(1),
                publish_after_submit: options.publish_after_submit,
            },
        )
        .map_err(|error| format!("inference engine startup failed: {error}"))?,
    );
    if options.startup_warmup {
        warm_up_step_shapes(
            &engine,
            &warmup_model_id,
            &calibration_buckets,
            options.max_active_sequences,
            options.batch_token_budget,
            max_sequence_tokens,
            max_output_tokens,
        );
    }
    let runtime_config_body = match (c02_runtime_config.as_ref(), c02_receipt) {
        (Some(c02), Some(receipt)) => {
            write_c02_startup_artifact(&c02.startup_artifact, c02, &receipt)?;
            Some(Arc::<[u8]>::from(receipt.bytes))
        }
        (None, None) => None,
        _ => return Err("internal C02 runtime configuration state mismatch".to_owned()),
    };
    let c02_shutdown_writer = match (
        c02_shutdown_artifact,
        c02_audit_root.as_ref(),
        c02_process_identity,
    ) {
        (Some(artifact), Some(directory), Some(process_identity)) => Some(
            C02ShutdownArtifactWriter::new(Arc::clone(directory), artifact, process_identity)?,
        ),
        (Some(_), _, _) => {
            return Err(
                "C02 shutdown artifact has no held audit root or process identity".to_owned(),
            );
        }
        (None, _, _) => None,
    };

    let request_limits = RequestLimits {
        max_output_tokens,
        ..RequestLimits::default()
    };
    let api_key = match options.api_key_env.as_deref() {
        Some(name) => {
            let key = std::env::var(name)
                .ok()
                .filter(|key| !key.is_empty())
                .ok_or_else(|| format!("--api-key-env: {name} is unset or empty"))?;
            // Lives as long as the server, and keeps ServerConfig `Copy`.
            Some(&*Box::leak(key.into_boxed_str()))
        }
        None => None,
    };
    let server_config = ServerConfig {
        request_timeout: options.request_timeout_ms.map_or_else(
            || ServerConfig::default().request_timeout,
            Duration::from_millis,
        ),
        api_key,
        bind_address,
        request_limits,
        worker_threads: options.http_workers.map_or(
            options
                .max_active_sequences
                .max(ServerConfig::default().worker_threads),
            NonZeroUsize::get,
        ),
        ..ServerConfig::default()
    };
    let backend: Arc<dyn CompletionBackend> = engine;
    let server = start_server_with_chat(
        server_config,
        backend,
        runtime_config_body,
        c02_audit_root.is_some(),
        chat_template,
    )
    .map_err(|error| format!("HTTP server startup failed: {error}"))?;
    if let Some(receipt) = native_d128_two_stage_startup_receipt {
        eprintln!("{receipt}");
    }
    eprintln!("{projection_bias_startup_receipt}");
    println!(
        "riley listening on http://{} (graceful_signals=SIGINT,SIGTERM graceful_stdin_shutdown={})",
        server.local_address(),
        options.shutdown_on_stdin
    );

    let trigger = wait_for_shutdown(Arc::clone(&shutdown_signals), options.shutdown_on_stdin)?;
    println!("riley graceful shutdown requested by {trigger}");
    match (shutdown_metrics_path, c02_shutdown_writer) {
        (Some(path), None) => {
            let snapshot = server
                .shutdown_with_metrics()
                .map_err(|error| format!("graceful shutdown failed: {error}"))?;
            write_shutdown_metrics(&path, &snapshot)?;
            println!(
                "riley wrote verified shutdown metrics to {}",
                path.display()
            );
            Ok(())
        }
        (None, Some(writer)) => {
            let evidence = server
                .shutdown_with_c02_evidence()
                .map_err(|error| format!("graceful C02 shutdown failed: {error}"))?;
            writer.write(evidence.final_metrics)?;
            println!(
                "riley wrote verified C02 shutdown evidence to {}",
                writer.artifact_basename
            );
            Ok(())
        }
        (None, None) => server
            .shutdown()
            .map_err(|error| format!("graceful shutdown failed: {error}")),
        (Some(_), Some(_)) => Err("internal shutdown artifact configuration conflict".to_owned()),
    }
}

#[cfg(all(feature = "hf-exact-probe", unix))]
struct HfExactServe {
    metadata: riley_server::domain::ModelMetadata,
    model: riley_model::LoadedModel,
    device_ordinal: u32,
    max_waiting_requests: usize,
    admission_timeout_ms: u64,
    request_timeout_ms: Option<u64>,
    http_workers: Option<NonZeroUsize>,
    maximum_live_requests: usize,
    max_output_tokens: usize,
    bind_address: std::net::SocketAddr,
    shutdown_on_stdin: bool,
    logit_observation_dir: Option<PathBuf>,
    shutdown_signals: std::sync::Arc<signal::ShutdownSignals>,
    shutdown_metrics_path: Option<PathBuf>,
}

/// Best-effort start-up warm-up: internal requests whose iterations pass
/// through the row shapes ordinary traffic produces, so every recordable step
/// shape is recorded before the server accepts connections.
///
/// `max_active - 1` requests decode side by side and end one after another
/// (pure-decode shapes for every active count); meanwhile one prompt after
/// another of growing length joins them (prefill-mixed shapes up to the token
/// budget). The requests are ordinary greedy completions; their text is
/// discarded and a failure only shortens the warm-up.
#[cfg(feature = "cuda")]
fn warm_up_step_shapes(
    engine: &riley_server::engine::InferenceEngine,
    model_id: &str,
    calibration_buckets: &[usize],
    max_active: usize,
    token_budget: usize,
    max_sequence_tokens: usize,
    max_output_tokens: usize,
) {
    use riley_server::domain::{GenerationEvent, GenerationRequest, SamplingParameters};
    use std::time::{Duration, Instant};

    let started = Instant::now();
    let request = |prompt_tokens: usize, max_new_tokens: usize| GenerationRequest {
        model_id: model_id.to_owned(),
        // One short common word per token for the supported BPE vocabularies.
        prompt: " a".repeat(prompt_tokens.max(1)),
        max_new_tokens: max_new_tokens.clamp(1, max_output_tokens),
        sampling: SamplingParameters {
            temperature: 0.0,
            top_p: 1.0,
            seed: Some(0),
        },
        stop_sequences: Vec::new(),
        stream: false,
        include_token_ids: false,
        expose_token_ids: false,
        logprobs_top: None,
        grammar: None,
        add_special_tokens: true,
    };
    let finish = |handle: &riley_server::engine::GenerationHandle| loop {
        match handle.recv_timeout(Duration::from_secs(60)) {
            Ok(GenerationEvent::Finished { .. } | GenerationEvent::Failed { .. }) | Err(_) => break,
            Ok(_) => {}
        }
    };
    let decoders = max_active.saturating_sub(1);
    // Prompt lengths that take the iteration to each 16-row shape boundary
    // above the decoders, up to the token budget.
    // Steps above 256 rows are never recorded, so the recordable shapes end
    // there; one longer prompt below loads the wider steps' kernels.
    let recorded_budget = token_budget.min(256);
    let mut prompt_lengths = Vec::new();
    let mut total = (decoders / 16 + 1) * 16;
    while total <= recorded_budget {
        let length = total - decoders;
        if length + 1 < max_sequence_tokens {
            prompt_lengths.push(length);
        }
        total += 16;
    }
    // Decoders outlive the prompts, then end one iteration apart.
    let decode_tokens = 2 * prompt_lengths.len() + 8;
    let handles: Vec<_> = (0..decoders)
        .filter_map(|index| engine.submit(request(1, decode_tokens + index)).ok())
        .collect();
    let mut submitted = handles.len();
    for &length in &prompt_lengths {
        if let Ok(handle) = engine.submit(request(length, 1)) {
            submitted += 1;
            finish(&handle);
        }
    }
    for handle in &handles {
        finish(handle);
    }
    if token_budget > recorded_budget && token_budget + 1 < max_sequence_tokens {
        if let Ok(handle) = engine.submit(request(token_budget, 1)) {
            submitted += 1;
            finish(&handle);
        }
    }
    // Alone: prefill-only and single-row decode shapes.
    if let Ok(handle) = engine.submit(request(1, 4)) {
        submitted += 1;
        finish(&handle);
    }
    // Give each bucket three independent prefill observations before mixed
    // serving begins. Different initial words avoid reusing a cached prefix.
    for (index, &rows) in calibration_buckets.iter().enumerate() {
        if rows >= max_sequence_tokens {
            continue;
        }
        for prefix in [" red", " blue", " green"] {
            let mut input = request(rows, 1);
            let first = [
                " air", " sun", " day", " sea", " tea", " bed", " joy", " ash",
            ];
            // Encode the bucket index in the first three words.
            let mut words = [prefix, first[index % 8], first[index / 8 % 8]].into_iter();
            input.prompt = (0..rows).map(|_| words.next().unwrap_or(" a")).collect();
            if let Ok(handle) = engine.submit(input) {
                submitted += 1;
                finish(&handle);
            }
        }
    }
    eprintln!(
        "riley startup warm-up: {submitted} internal requests in {:.2} s",
        started.elapsed().as_secs_f64()
    );
}

/// Serves the HF-exact numerics profile through the ordinary HTTP service and
/// engine worker. Only the backend differs from the scheduler route.
#[cfg(all(feature = "hf-exact-probe", unix))]
fn run_serve_hf_exact(serve: HfExactServe) -> Result<(), String> {
    use std::sync::Arc;
    use std::time::Duration;

    use riley_server::domain::RequestLimits;
    use riley_server::engine::{
        EngineConfig, HF_EXACT_PROFILE_ID, HfExactEngineResources, InferenceEngine,
    };
    use riley_server::service::{CompletionBackend, ServerConfig, start_server_with_c02_metrics};

    let mut resources = HfExactEngineResources::prepare_with_admission_timeout(
        serve.metadata,
        serve.model,
        serve.device_ordinal,
        serve.max_waiting_requests,
        Duration::from_millis(serve.admission_timeout_ms),
    )
    .map_err(|error| format!("HF-exact backend preparation failed: {error}"))?;
    if let Some(directory) = serve.logit_observation_dir {
        resources =
            resources.with_logit_observation(Arc::new(LogitObservationDirectory::open(directory)?));
    }
    let engine = Arc::new(
        InferenceEngine::start_hf_exact(
            resources,
            EngineConfig {
                command_queue_capacity: serve.max_waiting_requests,
                event_channel_capacity: 32,
                max_inflight_requests: serve.maximum_live_requests,
                admission_timeout: Duration::from_millis(serve.admission_timeout_ms),
                idle_poll_interval: Duration::from_millis(1),
                publish_after_submit: false,
            },
        )
        .map_err(|error| format!("inference engine startup failed: {error}"))?,
    );
    let server_config = ServerConfig {
        request_timeout: serve.request_timeout_ms.map_or_else(
            || ServerConfig::default().request_timeout,
            Duration::from_millis,
        ),
        worker_threads: serve
            .http_workers
            .map_or(ServerConfig::default().worker_threads, NonZeroUsize::get),
        bind_address: serve.bind_address,
        request_limits: RequestLimits {
            max_output_tokens: serve.max_output_tokens,
            ..RequestLimits::default()
        },
        ..ServerConfig::default()
    };
    let backend: Arc<dyn CompletionBackend> = engine;
    let server = start_server_with_c02_metrics(server_config, backend, None, false)
        .map_err(|error| format!("HTTP server startup failed: {error}"))?;
    eprintln!(
        "riley numerics profile {HF_EXACT_PROFILE_ID}: single-pass P2048 prefill, contiguous KV, singleton cache-on decode, direct cuBLAS; scheduler=none; requests outside P2048/O<=128 greedy are rejected"
    );
    println!(
        "riley listening on http://{} (graceful_signals=SIGINT,SIGTERM graceful_stdin_shutdown={})",
        server.local_address(),
        serve.shutdown_on_stdin
    );
    let trigger = wait_for_shutdown(Arc::clone(&serve.shutdown_signals), serve.shutdown_on_stdin)?;
    println!("riley graceful shutdown requested by {trigger}");
    match serve.shutdown_metrics_path {
        Some(path) => {
            let snapshot = server
                .shutdown_with_metrics()
                .map_err(|error| format!("graceful shutdown failed: {error}"))?;
            write_shutdown_metrics(&path, &snapshot)?;
            println!(
                "riley wrote verified shutdown metrics to {}",
                path.display()
            );
            Ok(())
        }
        None => server
            .shutdown()
            .map_err(|error| format!("graceful shutdown failed: {error}")),
    }
}

/// Writes each observed logit row to its own never-replaced file.
#[cfg(all(feature = "hf-exact-probe", unix))]
struct LogitObservationDirectory {
    root: PathBuf,
}

#[cfg(all(feature = "hf-exact-probe", unix))]
impl LogitObservationDirectory {
    fn open(root: PathBuf) -> Result<Self, String> {
        if !root.is_absolute() || !root.is_dir() {
            return Err(
                "--logit-observation-dir must be an existing absolute directory".to_owned(),
            );
        }
        Ok(Self { root })
    }
}

#[cfg(all(feature = "hf-exact-probe", unix))]
impl riley_server::engine::LogitObservationSink for LogitObservationDirectory {
    fn observe(
        &self,
        request_id: &str,
        generated_index: usize,
        logits_bf16_native: &[u8],
    ) -> Result<(), String> {
        use std::fs::OpenOptions;
        use std::io::Write;

        if request_id.is_empty()
            || !request_id
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
        {
            return Err("request identifier cannot name an observation file".to_owned());
        }
        let path = self
            .root
            .join(format!("{request_id}-{generated_index:03}.bf16"));
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|error| format!("could not create {}: {error}", path.display()))?;
        file.write_all(logits_bf16_native)
            .and_then(|()| file.sync_all())
            .map_err(|error| format!("could not write {}: {error}", path.display()))
    }
}

#[cfg(all(feature = "server", feature = "cuda", unix))]
fn shutdown_metrics_path_from_env() -> Result<Option<PathBuf>, String> {
    validate_shutdown_metrics_path(env::var_os(SHUTDOWN_METRICS_ENV))
}

#[cfg(all(feature = "server", unix, any(feature = "cuda", test)))]
fn validate_shutdown_metrics_path(value: Option<OsString>) -> Result<Option<PathBuf>, String> {
    let Some(value) = value else {
        return Ok(None);
    };
    let path = PathBuf::from(value);
    if path.as_os_str().is_empty() {
        return Err(format!("{SHUTDOWN_METRICS_ENV} must not be empty"));
    }
    if !path.is_absolute() {
        return Err(format!("{SHUTDOWN_METRICS_ENV} must be an absolute path"));
    }
    Ok(Some(path))
}

#[cfg(all(feature = "server", unix, any(feature = "cuda", test)))]
fn write_shutdown_metrics(
    path: &std::path::Path,
    snapshot: &riley_server::service::OperationalMetricsSnapshot,
) -> Result<(), String> {
    use std::fs::OpenOptions;
    use std::io::Write;

    let mut document = serde_json::to_vec(&snapshot)
        .map_err(|error| format!("could not serialize shutdown metrics: {error}"))?;
    document.push(b'\n');
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|error| {
            format!(
                "could not create shutdown metrics {} without replacement: {error}",
                path.display()
            )
        })?;
    file.write_all(&document).map_err(|error| {
        format!(
            "could not write shutdown metrics {}: {error}",
            path.display()
        )
    })?;
    file.sync_all().map_err(|error| {
        format!(
            "could not sync shutdown metrics {}: {error}",
            path.display()
        )
    })
}

#[cfg(any(feature = "cuda", test))]
const C02_RUNTIME_CONFIG_SCHEMA_VERSION: &str = "riley.effective-runtime-config.v1";
#[cfg(any(feature = "cuda", test))]
const C02_STARTUP_ARTIFACT_SCHEMA_VERSION: &str =
    "riley.effective-runtime-config-startup-artifact.v1";
#[cfg(any(feature = "cuda", test))]
const C02_FORBIDDEN_ENVIRONMENT_KEYS: [&str; 4] = [
    "RILEY_FREEZE_SHA",
    "RILEY_GATE_E_REPORT_SHA",
    "RILEY_CONFIGURATION_SHA",
    "RILEY_BASE_RELEASE_CANDIDATE_REPORT_SHA",
];

#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Eq, PartialEq)]
struct C02RuntimeIdentity {
    configuration_profile: C02ConfigurationProfile,
    configuration_sha256: String,
}

#[cfg(any(feature = "cuda", test))]
#[derive(Debug)]
struct C02EndpointReceipt {
    document: BTreeMap<String, serde_json::Value>,
    bytes: Vec<u8>,
}

#[cfg(any(feature = "cuda", test))]
fn c02_runtime_identity(
    configuration_profile: C02ConfigurationProfile,
    launch_arguments: &[OsString],
    launch_environment: &[(OsString, OsString)],
) -> Result<C02RuntimeIdentity, String> {
    let mut argv = Vec::with_capacity(launch_arguments.len());
    for argument in launch_arguments {
        let argument = c02_utf8(argument, "launch argv")?;
        if argument.is_empty() || argument.trim() != argument || argument.contains(['\r', '\n']) {
            return Err(
                "C02 launch argv must contain non-empty trimmed single-line UTF-8 values"
                    .to_owned(),
            );
        }
        argv.push(argument);
    }
    if argv.first().is_none_or(|argument| argument != "serve") {
        return Err("C02 launch argv must exclude the executable and begin with serve".to_owned());
    }

    let mut environment = BTreeMap::new();
    for (key, value) in launch_environment {
        let key = c02_utf8(key, "launch environment key")?;
        let value = c02_utf8(value, "launch environment value")?;
        if !c02_environment_key_is_valid(&key) {
            return Err(
                "C02 launch environment keys must be uppercase ASCII names beginning with A-Z or _"
                    .to_owned(),
            );
        }
        if value.contains(['\r', '\n']) {
            return Err("C02 launch environment values must be single-line UTF-8".to_owned());
        }
        if C02_FORBIDDEN_ENVIRONMENT_KEYS.contains(&key.as_str()) {
            return Err(format!(
                "C02 launch environment must not contain self-referential attestation key {key}"
            ));
        }
        if environment.insert(key.clone(), value).is_some() {
            return Err(format!(
                "C02 launch environment contains duplicate key {key}"
            ));
        }
    }

    let mut launch_document = BTreeMap::new();
    launch_document.insert(
        "argv".to_owned(),
        serde_json::Value::Array(argv.into_iter().map(serde_json::Value::String).collect()),
    );
    launch_document.insert("environment".to_owned(), c02_json_value(&environment)?);
    let encoded = c02_canonical_json_bytes(&launch_document)?;
    Ok(C02RuntimeIdentity {
        configuration_profile,
        configuration_sha256: c02_sha256_hex(&encoded),
    })
}

#[cfg(any(feature = "cuda", test))]
fn c02_endpoint_receipt(
    c02: &C02RuntimeConfigOptions,
    runtime_identity: &C02RuntimeIdentity,
    effective_config: &BTreeMap<String, serde_json::Value>,
) -> Result<C02EndpointReceipt, String> {
    if c02.configuration_profile != runtime_identity.configuration_profile {
        return Err("C02 runtime identity profile drifted from parsed launch profile".to_owned());
    }
    let effective_config_sha256 = c02_sha256_hex(&c02_canonical_json_bytes(effective_config)?);
    let runtime_identity = c02_json_object([
        (
            "configuration_profile".to_owned(),
            serde_json::Value::String(c02.configuration_profile.as_str().to_owned()),
        ),
        (
            "configuration_sha256".to_owned(),
            serde_json::Value::String(runtime_identity.configuration_sha256.clone()),
        ),
    ])?;
    let mut document = BTreeMap::new();
    document.insert(
        "schema_version".to_owned(),
        serde_json::Value::String(C02_RUNTIME_CONFIG_SCHEMA_VERSION.to_owned()),
    );
    document.insert(
        "candidate_id".to_owned(),
        serde_json::Value::String(c02.candidate_id.clone()),
    );
    document.insert("runtime_identity".to_owned(), runtime_identity);
    document.insert(
        "effective_config".to_owned(),
        c02_json_value(effective_config)?,
    );
    document.insert(
        "effective_config_sha256".to_owned(),
        serde_json::Value::String(effective_config_sha256),
    );
    let bytes = c02_canonical_json_bytes(&document)?;
    Ok(C02EndpointReceipt { document, bytes })
}

#[cfg(any(feature = "cuda", test))]
const C02_GENERATION_AUDIT_SCHEMA_VERSION: &str = "riley.c02-generation-audit.v2";
#[cfg(any(feature = "cuda", test))]
const C02_GENERATION_AUDIT_COMPLETION_SCHEMA_VERSION: &str =
    "riley.c02-generation-audit-completion.v2";
#[cfg(any(feature = "cuda", test))]
const C02_NATIVE_FALLBACK_EVENT_SCHEMA_VERSION: &str = "riley.c02-native-fallback-event.v1";
#[cfg(any(feature = "cuda", test))]
const C02_NATIVE_FALLBACK_EVENT_COMPLETION_SCHEMA_VERSION: &str =
    "riley.c02-native-fallback-event-completion.v1";
// Keep these producer limits synchronized with
// `benchmarks/release/candidates/c02-generation-audit-v2.schema.json`.
//
// `emitted_text_delta` is capped in Unicode scalar values, not UTF-8 bytes:
// serde_json serializes Rust `String` values as valid JSON Unicode strings and
// JSON Schema's `maxLength` is defined over Unicode characters. Rust's
// `str::chars` counts exactly those scalar values for a valid Rust string.
#[cfg(any(feature = "cuda", test))]
const C02_GENERATION_AUDIT_MAX_PROMPT_TOKEN_IDS: usize = 131_072;
#[cfg(any(feature = "cuda", test))]
const C02_GENERATION_AUDIT_MAX_COMMITTED_OUTPUT_TOKENS: usize = 65_536;
#[cfg(any(feature = "cuda", test))]
const C02_GENERATION_AUDIT_MAX_SAMPLING_SELECTIONS: usize = 65_536;
#[cfg(any(feature = "cuda", test))]
const C02_GENERATION_AUDIT_MAX_EMITTED_TEXT_DELTA_CHARS: usize = 1_048_576;
#[cfg(any(feature = "cuda", test))]
const C02_NATIVE_FALLBACK_EVENT_MAX_EVENTS: usize = C02_GENERATION_AUDIT_MAX_SAMPLING_SELECTIONS;

/// Linux process identity retained in each raw C02 audit leaf so a PID cannot
/// be replayed after it has been reused by a later process.
#[cfg(any(feature = "cuda", test))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct C02AuditProcessIdentity {
    pid: u32,
    start_ticks: u64,
}

#[cfg(any(all(feature = "cuda", target_os = "linux"), test))]
fn c02_process_identity_from_linux_proc_stat(
    stat: &str,
) -> Result<C02AuditProcessIdentity, String> {
    // Field 2 (`comm`) may contain spaces and parentheses, so splitting the
    // whole line is unsound. After its final ')' field 3 is index 0 and
    // starttime (field 22) is index 19.
    let (before_comm_end, after_comm_end) = stat
        .rsplit_once(')')
        .ok_or_else(|| "C02 process stat has no terminating comm field".to_owned())?;
    let pid = before_comm_end
        .trim_start()
        .split_ascii_whitespace()
        .next()
        .ok_or_else(|| "C02 process stat has no PID field".to_owned())?
        .parse::<u32>()
        .map_err(|_| "C02 process stat PID is not an unsigned integer".to_owned())?;
    let start_ticks = after_comm_end
        .split_ascii_whitespace()
        .nth(19)
        .ok_or_else(|| "C02 process stat has no start-tick field".to_owned())?
        .parse::<u64>()
        .map_err(|_| "C02 process stat start ticks are not an unsigned integer".to_owned())?;
    if start_ticks == 0 {
        return Err("C02 process stat start ticks must be greater than zero".to_owned());
    }
    Ok(C02AuditProcessIdentity { pid, start_ticks })
}

#[cfg(any(feature = "cuda", test))]
fn c02_generation_audit_record_basename(server_request_id: &str) -> Result<String, String> {
    if !server_request_id.starts_with("cmpl-")
        || server_request_id.len() == "cmpl-".len()
        || server_request_id.len() > 128
        || !server_request_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
    {
        return Err("C02 audit record has an invalid source-issued request ID".to_owned());
    }
    Ok(format!("{server_request_id}.json"))
}

#[cfg(any(feature = "cuda", test))]
fn c02_generation_audit_completion_basename(record_basename: &str) -> Result<String, String> {
    let completion_basename = format!("{record_basename}.complete");
    if completion_basename.len() > 255 {
        return Err("C02 audit completion marker basename is too long".to_owned());
    }
    Ok(completion_basename)
}

#[cfg(any(feature = "cuda", test))]
fn c02_generation_audit_completion_marker_bytes(
    record_basename: &str,
    raw_bytes: &[u8],
) -> Result<Vec<u8>, String> {
    let _ = c02_generation_audit_completion_basename(record_basename)?;
    let completion = c02_json_object([
        (
            "schema_version".to_owned(),
            serde_json::Value::String(C02_GENERATION_AUDIT_COMPLETION_SCHEMA_VERSION.to_owned()),
        ),
        (
            "artifact_filename".to_owned(),
            serde_json::Value::String(record_basename.to_owned()),
        ),
        (
            "artifact_sha256".to_owned(),
            serde_json::Value::String(c02_sha256_hex(raw_bytes)),
        ),
    ])?;
    c02_canonical_json_bytes(&completion)
}

#[cfg(any(feature = "cuda", test))]
fn c02_native_fallback_event_basename(server_request_id: &str) -> Result<String, String> {
    let record_basename = c02_generation_audit_record_basename(server_request_id)?;
    let stem = record_basename
        .strip_suffix(".json")
        .ok_or_else(|| "C02 audit record basename has no JSON suffix".to_owned())?;
    Ok(format!("{stem}.fallback.json"))
}

#[cfg(any(feature = "cuda", test))]
fn c02_native_fallback_event_completion_basename(event_basename: &str) -> Result<String, String> {
    let server_request_id = event_basename
        .strip_suffix(".fallback.json")
        .ok_or_else(|| "C02 native fallback event has an invalid basename".to_owned())?;
    if c02_native_fallback_event_basename(server_request_id)? != event_basename {
        return Err("C02 native fallback event has an invalid basename".to_owned());
    }
    let completion_basename = format!("{event_basename}.complete");
    if completion_basename.len() > 255 {
        return Err("C02 native fallback completion marker basename is too long".to_owned());
    }
    Ok(completion_basename)
}

#[cfg(any(feature = "cuda", test))]
fn c02_native_fallback_event_completion_marker_bytes(
    event_basename: &str,
    event_bytes: &[u8],
) -> Result<Vec<u8>, String> {
    let _ = c02_native_fallback_event_completion_basename(event_basename)?;
    let completion = c02_json_object([
        (
            "schema_version".to_owned(),
            serde_json::Value::String(
                C02_NATIVE_FALLBACK_EVENT_COMPLETION_SCHEMA_VERSION.to_owned(),
            ),
        ),
        (
            "artifact_filename".to_owned(),
            serde_json::Value::String(event_basename.to_owned()),
        ),
        (
            "artifact_sha256".to_owned(),
            serde_json::Value::String(c02_sha256_hex(event_bytes)),
        ),
    ])?;
    c02_canonical_json_bytes(&completion)
}

/// Extract the only C02-P1 native fallback that this source version can
/// attest: a request-local, scheduler-committed GPU-greedy selection that
/// switched to CPU normative sampling because of a request parameter.
///
/// The cold profile name alone is never sufficient. Conversely, a selection
/// with a static incompatibility, an uncommitted iteration, a GPU selection,
/// or a mixed request is not a complete exact-fallback event and deliberately
/// receives no leaf.
#[cfg(any(feature = "cuda", test))]
fn c02_native_fallback_projection(
    configuration_profile: C02ConfigurationProfile,
    native_fallback_attribution_complete: bool,
    selections: &[riley_server::engine::C02CommittedSamplingSelection],
) -> Result<Option<Vec<riley_server::engine::C02CommittedSamplingSelection>>, String> {
    use riley_server::engine::{C02GpuGreedyIneligibility, C02SamplingBackend};

    if configuration_profile != C02ConfigurationProfile::MaxPerformanceExact
        || !native_fallback_attribution_complete
        || selections.is_empty()
    {
        return Ok(None);
    }
    if selections.len() > C02_NATIVE_FALLBACK_EVENT_MAX_EVENTS {
        return Err("C02 native fallback event count exceeds its schema limit".to_owned());
    }
    let mut events = Vec::new();
    events
        .try_reserve_exact(selections.len())
        .map_err(|_| "C02 native fallback event staging allocation failed".to_owned())?;
    for &selection in selections {
        let request_induced_fallback = matches!(
            (
                selection.configured_backend,
                selection.selected_backend,
                selection.ineligibility_reason,
                selection.committed,
            ),
            (
                C02SamplingBackend::GpuGreedy,
                C02SamplingBackend::CpuNormative,
                Some(
                    C02GpuGreedyIneligibility::NonZeroTemperature
                        | C02GpuGreedyIneligibility::RepetitionPenalty
                        | C02GpuGreedyIneligibility::FinishTokenMask
                ),
                true,
            )
        );
        if !request_induced_fallback {
            return Ok(None);
        }
        events.push(selection);
    }
    Ok(Some(events))
}

#[cfg(any(feature = "cuda", test))]
// Keep the complete cold option-validation/receipt mapping visible.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_lines)]
fn c02_native_fallback_event_bytes(
    candidate_id: &str,
    configuration_profile: C02ConfigurationProfile,
    configuration_sha256: &str,
    process_identity: C02AuditProcessIdentity,
    native_fallback_attribution_complete: bool,
    server_request_id: &str,
    generation_audit_basename: &str,
    generation_audit_bytes: &[u8],
    events: &[riley_server::engine::C02CommittedSamplingSelection],
) -> Result<Vec<u8>, String> {
    use riley_server::engine::{C02GpuGreedyIneligibility, C02SamplingBackend};

    validate_c02_candidate_id(candidate_id)?;
    if configuration_profile != C02ConfigurationProfile::MaxPerformanceExact {
        return Err("C02 native fallback event requires max-performance-exact profile".to_owned());
    }
    if !native_fallback_attribution_complete {
        return Err(
            "C02 native fallback event lacks complete request-local attribution".to_owned(),
        );
    }
    if configuration_sha256.len() != 64
        || configuration_sha256
            .bytes()
            .any(|byte| !byte.is_ascii_hexdigit())
        || configuration_sha256
            .bytes()
            .any(|byte| byte.is_ascii_uppercase())
        || configuration_sha256.bytes().all(|byte| byte == b'0')
    {
        return Err(
            "C02 native fallback event has an invalid runtime configuration SHA".to_owned(),
        );
    }
    if process_identity.pid == 0 || process_identity.start_ticks == 0 {
        return Err("C02 native fallback event has an invalid process identity".to_owned());
    }
    let expected_audit_basename = c02_generation_audit_record_basename(server_request_id)?;
    if generation_audit_basename != expected_audit_basename {
        return Err("C02 native fallback event audit basename drifts from request ID".to_owned());
    }
    let _ = c02_native_fallback_event_basename(server_request_id)?;
    if events.is_empty() || events.len() > C02_NATIVE_FALLBACK_EVENT_MAX_EVENTS {
        return Err("C02 native fallback event count is outside its schema bounds".to_owned());
    }
    let mut serialized_events = Vec::new();
    serialized_events
        .try_reserve_exact(events.len())
        .map_err(|_| "C02 native fallback event serialization allocation failed".to_owned())?;
    for event in events {
        if event.iteration_id == 0 {
            return Err(
                "C02 native fallback event iteration ID is outside its schema bounds".to_owned(),
            );
        }
        let Some(reason) = event.ineligibility_reason else {
            return Err("C02 native fallback event lacks an ineligibility reason".to_owned());
        };
        if !matches!(
            (
                event.configured_backend,
                event.selected_backend,
                reason,
                event.committed,
            ),
            (
                C02SamplingBackend::GpuGreedy,
                C02SamplingBackend::CpuNormative,
                C02GpuGreedyIneligibility::NonZeroTemperature
                    | C02GpuGreedyIneligibility::RepetitionPenalty
                    | C02GpuGreedyIneligibility::FinishTokenMask,
                true,
            )
        ) {
            return Err("C02 native fallback event is not an exact committed fallback".to_owned());
        }
        serialized_events.push(c02_json_object([
            (
                "iteration_id".to_owned(),
                serde_json::Value::Number(serde_json::Number::from(event.iteration_id)),
            ),
            (
                "configured_backend".to_owned(),
                serde_json::Value::String(event.configured_backend.as_str().to_owned()),
            ),
            (
                "selected_backend".to_owned(),
                serde_json::Value::String(event.selected_backend.as_str().to_owned()),
            ),
            (
                "ineligibility_reason".to_owned(),
                serde_json::Value::String(reason.as_str().to_owned()),
            ),
            ("committed".to_owned(), serde_json::Value::Bool(true)),
        ])?);
    }
    let runtime_identity = c02_json_object([
        (
            "configuration_profile".to_owned(),
            serde_json::Value::String(configuration_profile.as_str().to_owned()),
        ),
        (
            "configuration_sha256".to_owned(),
            serde_json::Value::String(configuration_sha256.to_owned()),
        ),
    ])?;
    let process = c02_json_object([
        (
            "pid".to_owned(),
            serde_json::Value::Number(serde_json::Number::from(process_identity.pid)),
        ),
        (
            "start_ticks".to_owned(),
            serde_json::Value::Number(serde_json::Number::from(process_identity.start_ticks)),
        ),
    ])?;
    let generation_audit = c02_json_object([
        (
            "artifact_filename".to_owned(),
            serde_json::Value::String(generation_audit_basename.to_owned()),
        ),
        (
            "artifact_sha256".to_owned(),
            serde_json::Value::String(c02_sha256_hex(generation_audit_bytes)),
        ),
    ])?;
    let mut document = BTreeMap::new();
    document.insert(
        "schema_version".to_owned(),
        serde_json::Value::String(C02_NATIVE_FALLBACK_EVENT_SCHEMA_VERSION.to_owned()),
    );
    document.insert(
        "candidate_id".to_owned(),
        serde_json::Value::String(candidate_id.to_owned()),
    );
    document.insert("runtime_identity".to_owned(), runtime_identity);
    document.insert("process_identity".to_owned(), process);
    document.insert(
        "server_request_id".to_owned(),
        serde_json::Value::String(server_request_id.to_owned()),
    );
    document.insert("generation_audit".to_owned(), generation_audit);
    document.insert(
        "fallback_selections".to_owned(),
        serde_json::Value::Array(serialized_events),
    );
    c02_canonical_json_bytes(&document)
}

#[cfg(feature = "cuda")]
fn c02_capture_process_identity() -> Result<C02AuditProcessIdentity, String> {
    #[cfg(target_os = "linux")]
    {
        let stat = std::fs::read_to_string("/proc/self/stat")
            .map_err(|error| format!("could not read /proc/self/stat for C02 audit: {error}"))?;
        let identity = c02_process_identity_from_linux_proc_stat(&stat)?;
        if identity.pid != std::process::id() {
            return Err("C02 process stat PID differs from the running process".to_owned());
        }
        Ok(identity)
    }
    #[cfg(not(target_os = "linux"))]
    {
        Err("--c02-audit-dir requires Linux /proc PID start-tick support".to_owned())
    }
}

/// Strict descriptor-relative C02 audit I/O.
///
/// The source has no safe standard-library replacement for `openat` with
/// `O_NOFOLLOW`; the narrowly scoped unsafe boundary below retains every
/// opened directory descriptor for the writer lifetime and never falls back
/// when a required kernel flag is unavailable.
#[cfg(all(any(feature = "cuda", test), unix))]
#[allow(unsafe_code)]
mod c02_strict_audit_io {
    use std::ffi::{CStr, CString};
    use std::fs::File;
    use std::io::Write;
    use std::os::fd::{AsRawFd, FromRawFd, RawFd};
    use std::os::unix::ffi::OsStrExt;
    use std::path::{Component, Path};

    #[derive(Debug)]
    pub(super) struct C02HeldPrivateDirectory {
        // The final item is the private evidence root. Keeping the complete
        // chain open prevents a later path rebinding from changing the root
        // used by `openat` and retains the validated parent topology.
        chain: Vec<File>,
    }

    impl C02HeldPrivateDirectory {
        pub(super) fn open(path: &Path) -> Result<Self, String> {
            if path.as_os_str().is_empty() || !path.is_absolute() {
                return Err("--c02-audit-dir must be an absolute non-empty path".to_owned());
            }
            let raw_path = path.as_os_str().as_bytes();
            if raw_path.len() < 2
                || raw_path[0] != b'/'
                || raw_path[1..].split(|byte| *byte == b'/').any(|component| {
                    component.is_empty() || component == b"." || component == b".."
                })
            {
                return Err("--c02-audit-dir must contain only normal path components".to_owned());
            }

            let flags = directory_open_flags()?;
            let slash = CString::new("/").expect("literal path has no NUL");
            let root = open_directory_at(libc::AT_FDCWD, &slash, flags, "C02 audit path root")?;
            validate_ancestor_directory(&root, "C02 audit path root")?;
            let mut chain = vec![root];
            let mut normal_components = 0_usize;
            for component in path.components() {
                let Component::Normal(component) = component else {
                    if matches!(component, Component::RootDir) {
                        continue;
                    }
                    return Err(
                        "--c02-audit-dir must contain only normal path components".to_owned()
                    );
                };
                normal_components = normal_components
                    .checked_add(1)
                    .ok_or_else(|| "C02 audit path component count overflowed".to_owned())?;
                let name = CString::new(component.as_bytes())
                    .map_err(|_| "C02 audit path component contains a NUL byte".to_owned())?;
                let parent_fd = chain
                    .last()
                    .expect("C02 audit path always retains /")
                    .as_raw_fd();
                let next = open_directory_at(parent_fd, &name, flags, "C02 audit path ancestor")?;
                validate_ancestor_directory(&next, "C02 audit path ancestor")?;
                chain.push(next);
            }
            if normal_components == 0 {
                return Err("--c02-audit-dir must not be the filesystem root".to_owned());
            }
            validate_private_root(
                chain
                    .last()
                    .expect("C02 audit path with a component retains a root"),
            )?;
            Ok(Self { chain })
        }

        pub(super) fn create_new_regular_leaf(
            &self,
            basename: &str,
            bytes: &[u8],
        ) -> Result<(), String> {
            if !safe_basename(basename) {
                return Err(
                    "C02 audit output must be an ASCII-safe direct-child basename".to_owned(),
                );
            }
            let name = CString::new(basename)
                .map_err(|_| "C02 audit output basename contains a NUL byte".to_owned())?;
            let flags = leaf_open_flags()?;
            let fd = unsafe { libc::openat(self.root().as_raw_fd(), name.as_ptr(), flags, 0o600) };
            if fd < 0 {
                return Err(format!(
                    "could not create C02 audit leaf {basename} without replacement: {}",
                    std::io::Error::last_os_error()
                ));
            }
            let mut file = unsafe { File::from_raw_fd(fd) };
            validate_new_leaf(&file, basename)?;
            file.write_all(bytes)
                .map_err(|error| format!("could not write C02 audit leaf {basename}: {error}"))?;
            file.sync_all()
                .map_err(|error| format!("could not fsync C02 audit leaf {basename}: {error}"))?;
            self.root().sync_all().map_err(|error| {
                format!("could not fsync C02 audit directory after {basename}: {error}")
            })
        }

        fn root(&self) -> &File {
            self.chain
                .last()
                .expect("C02 held directory chain is never empty")
        }
    }

    fn directory_open_flags() -> Result<i32, String> {
        if libc::O_NOFOLLOW == 0
            || libc::O_DIRECTORY == 0
            || libc::O_CLOEXEC == 0
            || libc::O_NONBLOCK == 0
        {
            return Err(
                "C02 audit requires O_NOFOLLOW, O_DIRECTORY, O_CLOEXEC, and O_NONBLOCK; no fallback is allowed"
                    .to_owned(),
            );
        }
        Ok(libc::O_RDONLY
            | libc::O_NOFOLLOW
            | libc::O_DIRECTORY
            | libc::O_CLOEXEC
            | libc::O_NONBLOCK)
    }

    fn leaf_open_flags() -> Result<i32, String> {
        if libc::O_NOFOLLOW == 0 || libc::O_CLOEXEC == 0 {
            return Err(
                "C02 audit requires O_NOFOLLOW and O_CLOEXEC; no fallback is allowed".to_owned(),
            );
        }
        Ok(libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC)
    }

    fn open_directory_at(
        parent_fd: RawFd,
        name: &CStr,
        flags: i32,
        label: &str,
    ) -> Result<File, String> {
        let fd = unsafe { libc::openat(parent_fd, name.as_ptr(), flags) };
        if fd < 0 {
            return Err(format!(
                "could not securely open {label}: {}",
                std::io::Error::last_os_error()
            ));
        }
        let file = unsafe { File::from_raw_fd(fd) };
        let stat = fstat(&file, label)?;
        if stat.st_mode & libc::S_IFMT != libc::S_IFDIR {
            return Err(format!("{label} is not a directory"));
        }
        Ok(file)
    }

    fn validate_ancestor_directory(file: &File, label: &str) -> Result<(), String> {
        let stat = fstat(file, label)?;
        let effective_uid = unsafe { libc::geteuid() };
        if stat.st_uid != 0 && stat.st_uid != effective_uid {
            return Err(format!(
                "{label} is not owned by root or the effective user"
            ));
        }
        let writable_by_group_or_other = stat.st_mode & 0o022 != 0;
        if writable_by_group_or_other && stat.st_mode & libc::S_ISVTX == 0 {
            return Err(format!(
                "{label} is group/other-writable without a sticky boundary"
            ));
        }
        Ok(())
    }

    fn validate_private_root(file: &File) -> Result<(), String> {
        let stat = fstat(file, "C02 audit directory")?;
        let effective_uid = unsafe { libc::geteuid() };
        if stat.st_uid != effective_uid || stat.st_mode & 0o7777 != 0o700 {
            return Err(
                "--c02-audit-dir must be owned by the effective user with exact mode 0700"
                    .to_owned(),
            );
        }
        Ok(())
    }

    fn validate_new_leaf(file: &File, basename: &str) -> Result<(), String> {
        let stat = fstat(file, "C02 audit output")?;
        let effective_uid = unsafe { libc::geteuid() };
        if stat.st_mode & libc::S_IFMT != libc::S_IFREG
            || stat.st_nlink != 1
            || stat.st_uid != effective_uid
            || stat.st_mode & 0o7777 != 0o600
        {
            return Err(format!(
                "new C02 audit leaf {basename} is not an euid-owned 0600 single-link regular file"
            ));
        }
        Ok(())
    }

    fn fstat(file: &File, label: &str) -> Result<libc::stat, String> {
        let mut stat = unsafe { std::mem::zeroed::<libc::stat>() };
        if unsafe { libc::fstat(file.as_raw_fd(), &mut stat) } != 0 {
            return Err(format!(
                "could not inspect {label}: {}",
                std::io::Error::last_os_error()
            ));
        }
        Ok(stat)
    }

    fn safe_basename(value: &str) -> bool {
        !value.is_empty()
            && value.len() <= 255
            && value != "."
            && value != ".."
            && value
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'_'))
    }
}

#[cfg(all(any(feature = "cuda", test), unix))]
use c02_strict_audit_io::C02HeldPrivateDirectory;

// The audit root is opened and topology-validated once at startup. Every C02
// writer receives a clone of this held descriptor root; no shutdown path is
// opened again after launch-time validation.
#[cfg(all(any(feature = "cuda", test), unix))]
type C02SharedAuditRoot = Arc<C02HeldPrivateDirectory>;

#[cfg(all(any(feature = "cuda", test), unix))]
fn c02_open_audit_root(path: &std::path::Path) -> Result<C02SharedAuditRoot, String> {
    C02HeldPrivateDirectory::open(path).map(Arc::new)
}

#[cfg(all(feature = "cuda", not(unix)))]
type C02SharedAuditRoot = std::sync::Arc<()>;

#[cfg(all(feature = "cuda", not(unix)))]
fn c02_open_audit_root(_path: &std::path::Path) -> Result<C02SharedAuditRoot, String> {
    Err("--c02-audit-dir requires Unix no-follow descriptor APIs".to_owned())
}

/// Raw source-owned C02 generation-audit writer.
///
/// The writer owns a held, private directory descriptor rather than a path.
/// It creates a request JSON leaf and its hash-bound completion marker with
/// no-replace descriptor-relative calls. It records sampling-path selection
/// only; it does not imply executor, attention, or GEMM fallback.
#[cfg(all(any(feature = "cuda", test), unix))]
struct C02GenerationAuditWriter {
    directory: C02SharedAuditRoot,
    candidate_id: String,
    configuration_profile: C02ConfigurationProfile,
    configuration_sha256: String,
    process_identity: C02AuditProcessIdentity,
}

#[cfg(all(any(feature = "cuda", test), unix))]
impl C02GenerationAuditWriter {
    fn new(
        directory: C02SharedAuditRoot,
        c02: &C02RuntimeConfigOptions,
        identity: &C02RuntimeIdentity,
        process_identity: C02AuditProcessIdentity,
    ) -> Result<Self, String> {
        if c02.configuration_profile != identity.configuration_profile {
            return Err("C02 audit identity profile drifted from parsed launch profile".to_owned());
        }
        if process_identity.pid == 0 || process_identity.start_ticks == 0 {
            return Err(
                "C02 audit process identity must have nonzero PID and start ticks".to_owned(),
            );
        }
        Ok(Self {
            directory,
            candidate_id: c02.candidate_id.clone(),
            configuration_profile: identity.configuration_profile,
            configuration_sha256: identity.configuration_sha256.clone(),
            process_identity,
        })
    }
}

#[cfg(any(feature = "cuda", test))]
fn validate_c02_generation_audit_schema_bounds(
    record: &riley_server::engine::C02GenerationAuditRecord,
) -> Result<(), String> {
    if record.prompt_token_ids.len() > C02_GENERATION_AUDIT_MAX_PROMPT_TOKEN_IDS {
        return Err("C02 generation audit prompt token count exceeds its schema limit".to_owned());
    }
    if record.committed_output_tokens.len() > C02_GENERATION_AUDIT_MAX_COMMITTED_OUTPUT_TOKENS {
        return Err("C02 generation audit output token count exceeds its schema limit".to_owned());
    }
    if record.sampling_selections.len() > C02_GENERATION_AUDIT_MAX_SAMPLING_SELECTIONS {
        return Err(
            "C02 generation audit sampling selection count exceeds its schema limit".to_owned(),
        );
    }
    if record
        .sampling_selections
        .iter()
        .any(|selection| selection.iteration_id == 0)
    {
        return Err("C02 generation audit iteration ID is outside its schema bounds".to_owned());
    }
    if record.committed_output_tokens.iter().any(|token| {
        token.emitted_text_delta.chars().count() > C02_GENERATION_AUDIT_MAX_EMITTED_TEXT_DELTA_CHARS
    }) {
        return Err("C02 generation audit emitted text delta exceeds its schema limit".to_owned());
    }
    Ok(())
}

#[cfg(all(any(feature = "cuda", test), unix))]
impl riley_server::engine::C02GenerationAuditSink for C02GenerationAuditWriter {
    // Keep the complete cold option-validation/receipt mapping visible.
    #[allow(clippy::too_many_lines)]
    fn write_record(
        &self,
        record: riley_server::engine::C02GenerationAuditRecord,
    ) -> Result<(), String> {
        // Validate every schema capacity before creating the raw leaf. An
        // oversize record must leave neither an evidence leaf nor a marker.
        validate_c02_generation_audit_schema_bounds(&record)?;
        let record_basename = c02_generation_audit_record_basename(&record.server_request_id)?;
        let server_request_id = record.server_request_id.clone();
        let fallback_events = c02_native_fallback_projection(
            self.configuration_profile,
            record.native_fallback_attribution_complete,
            &record.sampling_selections,
        )?;
        let finish_reason = match record.finish_reason {
            riley_server::domain::FinishReason::Length => "length",
            riley_server::domain::FinishReason::Stop => "stop",
            riley_server::domain::FinishReason::Cancelled
            | riley_server::domain::FinishReason::Error => {
                return Err("C02 generation audit refuses a non-success terminal".to_owned());
            }
            _ => {
                return Err("C02 generation audit refuses an unsupported terminal".to_owned());
            }
        };
        if record.committed_output_tokens.len() != record.sampling_selections.len()
            || record.prompt_token_ids.is_empty()
            || record.committed_output_tokens.is_empty()
            || record
                .sampling_selections
                .iter()
                .any(|selection| !selection.committed)
            || record.sampling_selections.iter().any(|selection| {
                matches!(
                    (selection.selected_backend, selection.ineligibility_reason),
                    (riley_server::engine::C02SamplingBackend::GpuGreedy, Some(_))
                        | (riley_server::engine::C02SamplingBackend::CpuNormative, None)
                )
            })
        {
            return Err(
                "C02 generation audit record is not an exact committed selection projection"
                    .to_owned(),
            );
        }
        let output_tokens = record
            .committed_output_tokens
            .into_iter()
            .map(|token| {
                c02_json_object([
                    (
                        "token_id".to_owned(),
                        serde_json::Value::Number(serde_json::Number::from(token.token_id)),
                    ),
                    (
                        "emitted_text_delta".to_owned(),
                        serde_json::Value::String(token.emitted_text_delta),
                    ),
                ])
            })
            .collect::<Result<Vec<_>, _>>()?;
        let selections = record
            .sampling_selections
            .into_iter()
            .map(|selection| {
                c02_json_object([
                    (
                        "iteration_id".to_owned(),
                        serde_json::Value::Number(serde_json::Number::from(selection.iteration_id)),
                    ),
                    (
                        "configured_backend".to_owned(),
                        serde_json::Value::String(selection.configured_backend.as_str().to_owned()),
                    ),
                    (
                        "selected_backend".to_owned(),
                        serde_json::Value::String(selection.selected_backend.as_str().to_owned()),
                    ),
                    (
                        "ineligibility_reason".to_owned(),
                        selection
                            .ineligibility_reason
                            .map_or(serde_json::Value::Null, |reason| {
                                serde_json::Value::String(reason.as_str().to_owned())
                            }),
                    ),
                    (
                        "committed".to_owned(),
                        serde_json::Value::Bool(selection.committed),
                    ),
                ])
            })
            .collect::<Result<Vec<_>, _>>()?;
        let runtime_identity = c02_json_object([
            (
                "configuration_profile".to_owned(),
                serde_json::Value::String(self.configuration_profile.as_str().to_owned()),
            ),
            (
                "configuration_sha256".to_owned(),
                serde_json::Value::String(self.configuration_sha256.clone()),
            ),
        ])?;
        let process_identity = c02_json_object([
            (
                "pid".to_owned(),
                serde_json::Value::Number(serde_json::Number::from(self.process_identity.pid)),
            ),
            (
                "start_ticks".to_owned(),
                serde_json::Value::Number(serde_json::Number::from(
                    self.process_identity.start_ticks,
                )),
            ),
        ])?;
        let usage = c02_json_object([
            (
                "prompt_tokens".to_owned(),
                serde_json::Value::Number(serde_json::Number::from(record.usage.prompt_tokens())),
            ),
            (
                "completion_tokens".to_owned(),
                serde_json::Value::Number(serde_json::Number::from(
                    record.usage.completion_tokens(),
                )),
            ),
            (
                "total_tokens".to_owned(),
                serde_json::Value::Number(serde_json::Number::from(record.usage.total_tokens())),
            ),
        ])?;
        let mut document = BTreeMap::new();
        document.insert(
            "schema_version".to_owned(),
            serde_json::Value::String(C02_GENERATION_AUDIT_SCHEMA_VERSION.to_owned()),
        );
        document.insert(
            "candidate_id".to_owned(),
            serde_json::Value::String(self.candidate_id.clone()),
        );
        document.insert("runtime_identity".to_owned(), runtime_identity);
        document.insert("process_identity".to_owned(), process_identity);
        document.insert(
            "server_request_id".to_owned(),
            serde_json::Value::String(record.server_request_id),
        );
        document.insert(
            "delivery_mode".to_owned(),
            serde_json::Value::String(record.delivery_mode.as_str().to_owned()),
        );
        document.insert(
            "prompt_token_ids".to_owned(),
            serde_json::Value::Array(
                record
                    .prompt_token_ids
                    .into_iter()
                    .map(serde_json::Number::from)
                    .map(serde_json::Value::Number)
                    .collect(),
            ),
        );
        document.insert(
            "committed_output_tokens".to_owned(),
            serde_json::Value::Array(output_tokens),
        );
        document.insert(
            "sampling_selections".to_owned(),
            serde_json::Value::Array(selections),
        );
        document.insert(
            "finish_reason".to_owned(),
            serde_json::Value::String(finish_reason.to_owned()),
        );
        document.insert("usage".to_owned(), usage);
        let bytes = c02_canonical_json_bytes(&document)?;
        self.directory
            .create_new_regular_leaf(&record_basename, &bytes)?;

        // A raw leaf without this independently create-only hash-bound marker
        // is deliberately incomplete evidence. Do not clean up a failed leaf:
        // a retry could overwrite the causal failure boundary.
        let completion_bytes =
            c02_generation_audit_completion_marker_bytes(&record_basename, &bytes)?;
        self.directory.create_new_regular_leaf(
            &c02_generation_audit_completion_basename(&record_basename)?,
            &completion_bytes,
        )?;

        // This is a distinct source-owned leaf, not an interpretation of the
        // configuration or a copied wrapper trace. It is written only after
        // the exact generation-audit leaf and its marker are durable, and
        // only for a complete request-local projection of committed,
        // request-induced GPU-greedy -> CPU-normative selections.
        if let Some(events) = fallback_events {
            let event_basename = c02_native_fallback_event_basename(&server_request_id)?;
            let event_bytes = c02_native_fallback_event_bytes(
                &self.candidate_id,
                self.configuration_profile,
                &self.configuration_sha256,
                self.process_identity,
                record.native_fallback_attribution_complete,
                &server_request_id,
                &record_basename,
                &bytes,
                &events,
            )?;
            self.directory
                .create_new_regular_leaf(&event_basename, &event_bytes)?;
            let event_completion_bytes =
                c02_native_fallback_event_completion_marker_bytes(&event_basename, &event_bytes)?;
            self.directory.create_new_regular_leaf(
                &c02_native_fallback_event_completion_basename(&event_basename)?,
                &event_completion_bytes,
            )?;
        }
        Ok(())
    }
}

#[cfg(any(feature = "cuda", test))]
const C02_SHUTDOWN_SCHEMA_VERSION: &str = "riley.c02-shutdown-quiescence.v2";
#[cfg(any(feature = "cuda", test))]
const C02_SHUTDOWN_COMPLETION_SCHEMA_VERSION: &str = "riley.c02-shutdown-quiescence-complete.v2";

#[cfg(any(feature = "cuda", test))]
fn c02_shutdown_completion_basename(artifact_basename: &str) -> Result<String, String> {
    if !c02_shutdown_artifact_basename_is_valid(artifact_basename) {
        return Err("C02 shutdown artifact basename is not a safe nonhidden JSON leaf".to_owned());
    }
    let completion_basename = format!("{artifact_basename}.complete");
    if completion_basename.len() > 255 {
        return Err("C02 shutdown completion marker basename is too long".to_owned());
    }
    Ok(completion_basename)
}

#[cfg(any(feature = "cuda", test))]
fn c02_shutdown_artifact_bytes(
    artifact_basename: &str,
    process_identity: C02AuditProcessIdentity,
    final_metrics: riley_server::engine::C02CaptureMetrics,
) -> Result<Vec<u8>, String> {
    let _ = c02_shutdown_completion_basename(artifact_basename)?;
    if process_identity.pid == 0 || process_identity.start_ticks == 0 {
        return Err(
            "C02 shutdown process identity must have nonzero PID and start ticks".to_owned(),
        );
    }
    if !final_metrics.is_quiescent() {
        return Err("C02 shutdown refuses non-quiescent final source metrics".to_owned());
    }
    let mut document = BTreeMap::new();
    document.insert(
        "schema_version".to_owned(),
        serde_json::Value::String(C02_SHUTDOWN_SCHEMA_VERSION.to_owned()),
    );
    document.insert(
        "capture_status".to_owned(),
        serde_json::Value::String("captured".to_owned()),
    );
    document.insert(
        "qualification_status".to_owned(),
        serde_json::Value::String("not-run".to_owned()),
    );
    document.insert(
        "server_pid".to_owned(),
        serde_json::Value::Number(serde_json::Number::from(process_identity.pid)),
    );
    document.insert(
        "server_start_ticks".to_owned(),
        serde_json::Value::Number(serde_json::Number::from(process_identity.start_ticks)),
    );
    document.insert("worker_ready".to_owned(), serde_json::Value::Bool(false));
    document.insert(
        "final_metrics".to_owned(),
        riley_server::service::c02_capture_metrics_json_value(final_metrics)?,
    );
    c02_canonical_json_bytes(&document)
}

#[cfg(any(feature = "cuda", test))]
fn c02_shutdown_completion_marker_bytes(
    artifact_basename: &str,
    artifact_bytes: &[u8],
) -> Result<Vec<u8>, String> {
    let _ = c02_shutdown_completion_basename(artifact_basename)?;
    let completion = c02_json_object([
        (
            "schema_version".to_owned(),
            serde_json::Value::String(C02_SHUTDOWN_COMPLETION_SCHEMA_VERSION.to_owned()),
        ),
        (
            "artifact_filename".to_owned(),
            serde_json::Value::String(artifact_basename.to_owned()),
        ),
        (
            "artifact_sha256".to_owned(),
            serde_json::Value::String(c02_sha256_hex(artifact_bytes)),
        ),
    ])?;
    c02_canonical_json_bytes(&completion)
}

/// Create-only writer for C02 shutdown-v2 evidence. Its root descriptor was
/// opened at startup and is shared with generation-audit writing. The final
/// allocation values are sampled from the still-owned context before its
/// close, but this writer is reachable only after the context close succeeds
/// and the engine publishes its final zero-ownership snapshot.
#[cfg(all(any(feature = "cuda", test), unix))]
struct C02ShutdownArtifactWriter {
    directory: C02SharedAuditRoot,
    artifact_basename: String,
    process_identity: C02AuditProcessIdentity,
}

#[cfg(all(any(feature = "cuda", test), unix))]
impl C02ShutdownArtifactWriter {
    fn new(
        directory: C02SharedAuditRoot,
        artifact: C02ShutdownArtifactOptions,
        process_identity: C02AuditProcessIdentity,
    ) -> Result<Self, String> {
        let _ = c02_shutdown_completion_basename(&artifact.basename)?;
        if process_identity.pid == 0 || process_identity.start_ticks == 0 {
            return Err(
                "C02 shutdown process identity must have nonzero PID and start ticks".to_owned(),
            );
        }
        Ok(Self {
            directory,
            artifact_basename: artifact.basename,
            process_identity,
        })
    }

    fn write(&self, final_metrics: riley_server::engine::C02CaptureMetrics) -> Result<(), String> {
        let artifact_bytes = c02_shutdown_artifact_bytes(
            &self.artifact_basename,
            self.process_identity,
            final_metrics,
        )?;
        self.directory
            .create_new_regular_leaf(&self.artifact_basename, &artifact_bytes)?;
        let completion_bytes =
            c02_shutdown_completion_marker_bytes(&self.artifact_basename, &artifact_bytes)?;
        self.directory.create_new_regular_leaf(
            &c02_shutdown_completion_basename(&self.artifact_basename)?,
            &completion_bytes,
        )
    }
}

#[cfg(all(feature = "cuda", not(unix)))]
struct C02ShutdownArtifactWriter;

#[cfg(all(feature = "cuda", not(unix)))]
impl C02ShutdownArtifactWriter {
    fn new(
        _directory: C02SharedAuditRoot,
        _artifact: C02ShutdownArtifactOptions,
        _process_identity: C02AuditProcessIdentity,
    ) -> Result<Self, String> {
        Err("--c02-shutdown-artifact requires Unix no-follow descriptor APIs".to_owned())
    }

    fn write(&self, _final_metrics: riley_server::engine::C02CaptureMetrics) -> Result<(), String> {
        Err("--c02-shutdown-artifact requires Unix no-follow descriptor APIs".to_owned())
    }
}

#[cfg(all(feature = "cuda", not(unix)))]
struct C02GenerationAuditWriter;

#[cfg(all(feature = "cuda", not(unix)))]
impl C02GenerationAuditWriter {
    fn new(
        _directory: C02SharedAuditRoot,
        _c02: &C02RuntimeConfigOptions,
        _identity: &C02RuntimeIdentity,
        _process_identity: C02AuditProcessIdentity,
    ) -> Result<Self, String> {
        Err("--c02-audit-dir requires Unix no-follow descriptor APIs".to_owned())
    }
}

#[cfg(all(feature = "cuda", not(unix)))]
impl riley_server::engine::C02GenerationAuditSink for C02GenerationAuditWriter {
    fn write_record(
        &self,
        _record: riley_server::engine::C02GenerationAuditRecord,
    ) -> Result<(), String> {
        Err("--c02-audit-dir requires Unix no-follow descriptor APIs".to_owned())
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_lines)] // Closed ten-dimension receipt mapping is easier to audit as one unit.
fn c02_effective_config_from_facts(
    facts: &riley_server::engine::CudaEffectiveRuntimeFacts,
) -> Result<BTreeMap<String, serde_json::Value>, String> {
    let batch_token_budget = facts.batch_token_budget();
    let batch_shape_buckets = facts.batch_shape_buckets();
    if batch_token_budget == 0
        || batch_shape_buckets.is_empty()
        || batch_shape_buckets.last().copied() != Some(batch_token_budget)
        || batch_shape_buckets.iter().any(|bucket| *bucket == 0)
        || batch_shape_buckets
            .windows(2)
            .any(|pair| pair[0] >= pair[1])
    {
        return Err("prepared C02 batch-shape facts are invalid".to_owned());
    }
    match facts.batch_shape_policy() {
        "fixed-max" if batch_shape_buckets == [batch_token_budget] => {}
        "power-of-two" if batch_shape_buckets.first().copied() == Some(1) => {}
        _ => return Err("prepared C02 batch-shape policy and buckets disagree".to_owned()),
    }
    if !matches!(
        facts.execution_completion_mode(),
        "per-operation" | "iteration-batch"
    ) || !matches!(facts.metadata_transport(), "synchronous" | "packed-async")
        || !matches!(facts.sampling_backend(), "cpu" | "gpu-greedy")
        || facts.metadata_transport() == "packed-async"
            && facts.execution_completion_mode() != "iteration-batch"
        || facts.cross_profile_fallback() != "forbidden"
        || !matches!(
            facts.runtime_selection(),
            "exact-fallback-allowed" | "fail-closed"
        )
        || facts.kv_layout() != "paged"
        || facts.kv_block_tokens() == 0
        || facts.kv_physical_blocks() == 0
        || !c02_implementation_id(facts.attention_prefill())
        || !c02_implementation_id(facts.attention_decode())
        || !c02_implementation_id(facts.gemm_reduction_policy())
        || !matches!(facts.residual_rmsnorm(), "fused" | "separate")
    {
        return Err(
            "prepared C02 effective runtime facts violate the closed receipt contract".to_owned(),
        );
    }

    let bucket_values = batch_shape_buckets
        .iter()
        .copied()
        .map(serde_json::Number::from)
        .map(serde_json::Value::Number)
        .collect();
    let experimental_flags = c02_json_object([(
        "residual_rmsnorm".to_owned(),
        serde_json::Value::String(facts.residual_rmsnorm().to_owned()),
    )])?;
    let mut effective_config = BTreeMap::new();
    effective_config.insert(
        "execution_completion_mode".to_owned(),
        serde_json::Value::String(facts.execution_completion_mode().to_owned()),
    );
    effective_config.insert(
        "batch_shape".to_owned(),
        c02_json_object([
            (
                "policy".to_owned(),
                serde_json::Value::String(facts.batch_shape_policy().to_owned()),
            ),
            (
                "buckets".to_owned(),
                serde_json::Value::Array(bucket_values),
            ),
        ])?,
    );
    effective_config.insert(
        "metadata_transport".to_owned(),
        serde_json::Value::String(facts.metadata_transport().to_owned()),
    );
    effective_config.insert(
        "sampling_backend".to_owned(),
        serde_json::Value::String(facts.sampling_backend().to_owned()),
    );
    effective_config.insert(
        "attention_backend".to_owned(),
        c02_json_object([
            (
                "prefill".to_owned(),
                serde_json::Value::String(facts.attention_prefill().to_owned()),
            ),
            (
                "decode".to_owned(),
                serde_json::Value::String(facts.attention_decode().to_owned()),
            ),
        ])?,
    );
    effective_config.insert(
        "gemm_reduction_policy".to_owned(),
        serde_json::Value::String(facts.gemm_reduction_policy().to_owned()),
    );
    effective_config.insert("experimental_flags".to_owned(), experimental_flags);
    effective_config.insert(
        "fallback_policy".to_owned(),
        c02_json_object([
            (
                "cross_profile_fallback".to_owned(),
                serde_json::Value::String(facts.cross_profile_fallback().to_owned()),
            ),
            (
                "runtime_selection".to_owned(),
                serde_json::Value::String(facts.runtime_selection().to_owned()),
            ),
        ])?,
    );
    effective_config.insert(
        "batch_token_budget".to_owned(),
        serde_json::Value::Number(serde_json::Number::from(batch_token_budget)),
    );
    effective_config.insert(
        "kv_geometry".to_owned(),
        c02_json_object([
            (
                "layout".to_owned(),
                serde_json::Value::String(facts.kv_layout().to_owned()),
            ),
            (
                "block_tokens".to_owned(),
                serde_json::Value::Number(serde_json::Number::from(facts.kv_block_tokens())),
            ),
            (
                "physical_blocks".to_owned(),
                serde_json::Value::Number(serde_json::Number::from(facts.kv_physical_blocks())),
            ),
        ])?,
    );
    Ok(effective_config)
}

#[cfg(feature = "cuda")]
fn c02_implementation_id(value: &str) -> bool {
    let bytes = value.as_bytes();
    let Some(first) = bytes.first() else {
        return false;
    };
    (first.is_ascii_lowercase() || first.is_ascii_digit())
        && bytes.len() <= 256
        && bytes[1..].iter().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'.' | b'_' | b'-')
        })
}

#[cfg(any(feature = "cuda", test))]
fn c02_environment_key_is_valid(value: &str) -> bool {
    let bytes = value.as_bytes();
    let Some(first) = bytes.first() else {
        return false;
    };
    (first.is_ascii_uppercase() || *first == b'_')
        && bytes[1..]
            .iter()
            .all(|byte| byte.is_ascii_uppercase() || byte.is_ascii_digit() || *byte == b'_')
}

#[cfg(any(feature = "cuda", test))]
fn write_c02_startup_artifact(
    path: &std::path::Path,
    c02: &C02RuntimeConfigOptions,
    endpoint: &C02EndpointReceipt,
) -> Result<(), String> {
    use std::io::Write;

    let mut document = BTreeMap::new();
    document.insert(
        "schema_version".to_owned(),
        serde_json::Value::String(C02_STARTUP_ARTIFACT_SCHEMA_VERSION.to_owned()),
    );
    document.insert(
        "created_at_utc".to_owned(),
        serde_json::Value::String(c02_utc_timestamp(std::time::SystemTime::now())?),
    );
    document.insert(
        "candidate_id".to_owned(),
        serde_json::Value::String(c02.candidate_id.clone()),
    );
    document.insert(
        "endpoint_path".to_owned(),
        serde_json::Value::String("/v1/config".to_owned()),
    );
    document.insert(
        "runtime_identity".to_owned(),
        endpoint
            .document
            .get("runtime_identity")
            .cloned()
            .ok_or_else(|| "C02 endpoint receipt omitted runtime identity".to_owned())?,
    );
    document.insert(
        "endpoint_payload_sha256".to_owned(),
        serde_json::Value::String(c02_sha256_hex(&endpoint.bytes)),
    );
    document.insert(
        "endpoint_payload".to_owned(),
        c02_json_value(&endpoint.document)?,
    );
    let encoded = c02_canonical_json_bytes(&document)?;
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|error| {
            format!(
                "could not create C02 startup artifact {} without replacement: {error}",
                path.display()
            )
        })?;
    file.write_all(&encoded).map_err(|error| {
        format!(
            "could not write C02 startup artifact {}: {error}",
            path.display()
        )
    })?;
    file.sync_all().map_err(|error| {
        format!(
            "could not sync C02 startup artifact {}: {error}",
            path.display()
        )
    })
}

#[cfg(any(feature = "cuda", test))]
fn c02_json_object(
    values: impl IntoIterator<Item = (String, serde_json::Value)>,
) -> Result<serde_json::Value, String> {
    c02_json_value(&values.into_iter().collect::<BTreeMap<_, _>>())
}

#[cfg(any(feature = "cuda", test))]
fn c02_json_value<T: serde::Serialize>(value: &T) -> Result<serde_json::Value, String> {
    serde_json::to_value(value)
        .map_err(|error| format!("could not construct canonical C02 JSON value: {error}"))
}

#[cfg(any(feature = "cuda", test))]
fn c02_canonical_json_bytes<T: serde::Serialize>(value: &T) -> Result<Vec<u8>, String> {
    serde_json::to_vec(value)
        .map_err(|error| format!("could not serialize canonical C02 JSON: {error}"))
}

#[cfg(any(feature = "cuda", test))]
fn c02_sha256_hex(value: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";

    let digest = sha2::Sha256::digest(value);
    let mut encoded = String::with_capacity(digest.len() * 2);
    for byte in digest {
        encoded.push(char::from(HEX[usize::from(byte >> 4)]));
        encoded.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    encoded
}

#[cfg(any(feature = "cuda", test))]
fn c02_utf8(value: &OsStr, label: &str) -> Result<String, String> {
    value
        .to_str()
        .map(str::to_owned)
        .ok_or_else(|| format!("C02 {label} must be UTF-8"))
}

#[cfg(any(feature = "cuda", test))]
fn c02_utc_timestamp(now: std::time::SystemTime) -> Result<String, String> {
    let seconds = now
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|_| "C02 startup artifact timestamp predates Unix epoch".to_owned())?
        .as_secs();
    c02_utc_timestamp_from_unix_seconds(seconds)
}

#[cfg(any(feature = "cuda", test))]
fn c02_utc_timestamp_from_unix_seconds(seconds: u64) -> Result<String, String> {
    let seconds = i64::try_from(seconds)
        .map_err(|_| "C02 startup artifact timestamp is out of range".to_owned())?;
    let days = seconds.div_euclid(86_400);
    let seconds_of_day = seconds.rem_euclid(86_400);
    let (year, month, day) = c02_civil_from_unix_days(days);
    if !(0..=9_999).contains(&year) {
        return Err("C02 startup artifact timestamp year is out of range".to_owned());
    }
    let hour = seconds_of_day / 3_600;
    let minute = seconds_of_day.rem_euclid(3_600) / 60;
    let second = seconds_of_day.rem_euclid(60);
    Ok(format!(
        "{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z"
    ))
}

#[cfg(any(feature = "cuda", test))]
fn c02_civil_from_unix_days(days: i64) -> (i64, i64, i64) {
    let shifted = days + 719_468;
    let era = (if shifted >= 0 {
        shifted
    } else {
        shifted - 146_096
    }) / 146_097;
    let day_of_era = shifted - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let mut year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_prime = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_prime + 2) / 5 + 1;
    let month = month_prime + if month_prime < 10 { 3 } else { -9 };
    year += i64::from(month <= 2);
    (year, month, day)
}

#[cfg(all(feature = "cuda", unix))]
fn wait_for_shutdown(
    signals: std::sync::Arc<signal::ShutdownSignals>,
    include_stdin: bool,
) -> Result<&'static str, String> {
    use std::io;
    use std::sync::mpsc;
    use std::thread;

    fn signal_name(signal: signal::ShutdownSignal) -> &'static str {
        match signal {
            signal::ShutdownSignal::Interrupt => "SIGINT",
            signal::ShutdownSignal::Terminate => "SIGTERM",
        }
    }

    if !include_stdin {
        return signals
            .wait()
            .map(signal_name)
            .map_err(|error| format!("shutdown signal wait failed: {error}"));
    }

    let (sender, receiver) = mpsc::sync_channel(2);
    let signal_sender = sender.clone();
    thread::Builder::new()
        .name("riley-signal-wait".to_owned())
        .spawn(move || {
            let result = signals
                .wait()
                .map(signal_name)
                .map_err(|error| format!("shutdown signal wait failed: {error}"));
            let _ = signal_sender.send(result);
        })
        .map_err(|error| format!("could not start shutdown signal waiter: {error}"))?;
    thread::Builder::new()
        .name("riley-stdin-wait".to_owned())
        .spawn(move || {
            let mut line = String::new();
            let result = io::stdin()
                .read_line(&mut line)
                .map(|_| "stdin")
                .map_err(|error| format!("shutdown input failed: {error}"));
            let _ = sender.send(result);
        })
        .map_err(|error| format!("could not start shutdown stdin waiter: {error}"))?;
    receiver
        .recv()
        .map_err(|_| "all shutdown waiters exited without a trigger".to_owned())?
}

#[cfg(feature = "cuda")]
fn validate_positive(option: &str, value: usize) -> Result<(), String> {
    if value == 0 {
        Err(format!("{option} must be greater than zero"))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;
    use std::path::PathBuf;

    use super::{
        BatchShapePolicyMode, C02_GENERATION_AUDIT_COMPLETION_SCHEMA_VERSION,
        C02_GENERATION_AUDIT_MAX_COMMITTED_OUTPUT_TOKENS,
        C02_GENERATION_AUDIT_MAX_EMITTED_TEXT_DELTA_CHARS,
        C02_GENERATION_AUDIT_MAX_PROMPT_TOKEN_IDS, C02_GENERATION_AUDIT_MAX_SAMPLING_SELECTIONS,
        C02_GENERATION_AUDIT_SCHEMA_VERSION, C02_NATIVE_FALLBACK_EVENT_COMPLETION_SCHEMA_VERSION,
        C02_NATIVE_FALLBACK_EVENT_MAX_EVENTS, C02_NATIVE_FALLBACK_EVENT_SCHEMA_VERSION,
        C02_SHUTDOWN_COMPLETION_SCHEMA_VERSION, C02_SHUTDOWN_SCHEMA_VERSION,
        C02AuditProcessIdentity, C02ConfigurationProfile, C02RuntimeConfigOptions,
        C02ShutdownArtifactOptions, CliCommand, DEFAULT_MAX_WEIGHT_BYTES,
        DecodeAttentionBackendMode, ExecutionCompletionMode, FIXED37_MAX_SEQUENCE_TOKENS,
        MetadataTransportMode, NATIVE_BF16_PAGED_SPLIT_GQA_D128_TWO_STAGE_RAGGED_BACKEND_ID,
        NumericsProfileMode, ProjectionBiasBackendMode, ReductionProfileMode, ResidualRmsNormMode,
        SamplingBackendMode, ServeOptions, USAGE, c02_canonical_json_bytes, c02_endpoint_receipt,
        c02_generation_audit_completion_basename, c02_generation_audit_completion_marker_bytes,
        c02_generation_audit_record_basename, c02_native_fallback_event_basename,
        c02_native_fallback_event_bytes, c02_native_fallback_event_completion_basename,
        c02_native_fallback_event_completion_marker_bytes, c02_native_fallback_projection,
        c02_process_identity_from_linux_proc_stat, c02_runtime_identity, c02_sha256_hex,
        c02_shutdown_artifact_bytes, c02_shutdown_completion_basename,
        c02_shutdown_completion_marker_bytes, c02_utc_timestamp_from_unix_seconds,
        native_bf16_paged_split_gqa_d128_two_stage_context_supported,
        native_bf16_paged_split_gqa_d128_two_stage_geometry_supported,
        native_bf16_paged_split_gqa_d128_two_stage_startup_receipt, parse_arguments,
        projection_bias_backend_startup_receipt, validate_reduction_profile_context,
        validate_shutdown_metrics_path, write_c02_startup_artifact, write_shutdown_metrics,
    };

    fn args<'a>(values: &'a [&'a str]) -> impl Iterator<Item = OsString> + 'a {
        values.iter().map(OsString::from)
    }

    #[test]
    fn c02_generation_audit_v2_schema_is_narrow_and_canonical() {
        let schema: serde_json::Value = serde_json::from_str(include_str!(
            "../../../benchmarks/release/candidates/c02-generation-audit-v2.schema.json"
        ))
        .expect("decode C02 generation-audit schema");
        assert_eq!(
            schema["properties"]["schema_version"]["const"],
            C02_GENERATION_AUDIT_SCHEMA_VERSION
        );
        let required = schema["required"].as_array().expect("required fields");
        for field in [
            "runtime_identity",
            "process_identity",
            "server_request_id",
            "committed_output_tokens",
            "sampling_selections",
            "finish_reason",
            "usage",
        ] {
            assert!(
                required.iter().any(|entry| entry == field),
                "missing required audit field {field}"
            );
        }
        assert_eq!(
            schema["$defs"]["samplingSelection"]["properties"]["committed"]["const"],
            true
        );
        assert_eq!(
            schema["$defs"]["outputToken"]["required"],
            serde_json::json!(["token_id", "emitted_text_delta"])
        );
        assert_eq!(
            schema["properties"]["prompt_token_ids"]["maxItems"],
            serde_json::json!(C02_GENERATION_AUDIT_MAX_PROMPT_TOKEN_IDS)
        );
        assert_eq!(
            schema["properties"]["committed_output_tokens"]["maxItems"],
            serde_json::json!(C02_GENERATION_AUDIT_MAX_COMMITTED_OUTPUT_TOKENS)
        );
        assert_eq!(
            schema["properties"]["sampling_selections"]["maxItems"],
            serde_json::json!(C02_GENERATION_AUDIT_MAX_SAMPLING_SELECTIONS)
        );
        assert_eq!(
            schema["$defs"]["outputToken"]["properties"]["emitted_text_delta"]["maxLength"],
            serde_json::json!(C02_GENERATION_AUDIT_MAX_EMITTED_TEXT_DELTA_CHARS)
        );
        assert_eq!(
            schema["properties"]["process_identity"]["properties"]["start_ticks"]["minimum"],
            1
        );
        assert!(
            schema["description"]
                .as_str()
                .expect("schema description")
                .contains("sampling-path selection")
        );

        let completion: serde_json::Value = serde_json::from_str(include_str!(
            "../../../benchmarks/release/candidates/c02-generation-audit-completion-v2.schema.json"
        ))
        .expect("decode C02 audit completion schema");
        assert_eq!(
            completion["properties"]["schema_version"]["const"],
            C02_GENERATION_AUDIT_COMPLETION_SCHEMA_VERSION
        );
        assert_eq!(
            completion["properties"]["artifact_filename"]["pattern"],
            "^cmpl-[A-Za-z0-9_-]{1,123}\\.json$"
        );
        assert!(
            completion["description"]
                .as_str()
                .expect("completion description")
                .contains(".complete")
        );
    }

    #[test]
    // Keep the complete cold option-validation/receipt mapping visible.
    #[allow(clippy::too_many_lines)]
    fn c02_native_fallback_event_v1_is_a_closed_committed_sampling_projection() {
        use riley_server::engine::{
            C02CommittedSamplingSelection, C02GpuGreedyIneligibility, C02SamplingBackend,
        };

        fn selection(reason: C02GpuGreedyIneligibility) -> C02CommittedSamplingSelection {
            C02CommittedSamplingSelection {
                iteration_id: 7,
                configured_backend: C02SamplingBackend::GpuGreedy,
                selected_backend: C02SamplingBackend::CpuNormative,
                ineligibility_reason: Some(reason),
                committed: true,
            }
        }

        let schema: serde_json::Value = serde_json::from_str(include_str!(
            "../../../benchmarks/release/candidates/c02-native-fallback-event-v1.schema.json"
        ))
        .expect("decode native fallback event schema");
        assert_eq!(
            schema["properties"]["schema_version"]["const"],
            C02_NATIVE_FALLBACK_EVENT_SCHEMA_VERSION
        );
        assert_eq!(
            schema["required"],
            serde_json::json!([
                "schema_version",
                "candidate_id",
                "runtime_identity",
                "process_identity",
                "server_request_id",
                "generation_audit",
                "fallback_selections"
            ])
        );
        assert_eq!(
            schema["properties"]["runtime_identity"]["properties"]["configuration_profile"]["const"],
            "max-performance-exact"
        );
        assert_eq!(
            schema["properties"]["fallback_selections"]["maxItems"],
            serde_json::json!(C02_NATIVE_FALLBACK_EVENT_MAX_EVENTS)
        );
        assert_eq!(
            schema["$defs"]["event"]["properties"]["ineligibility_reason"]["enum"],
            serde_json::json!([
                "nonzero-temperature",
                "repetition-penalty",
                "finish-token-mask"
            ])
        );

        let completion: serde_json::Value = serde_json::from_str(include_str!(
            "../../../benchmarks/release/candidates/c02-native-fallback-event-completion-v1.schema.json"
        ))
        .expect("decode native fallback completion schema");
        assert_eq!(
            completion["properties"]["schema_version"]["const"],
            C02_NATIVE_FALLBACK_EVENT_COMPLETION_SCHEMA_VERSION
        );
        assert_eq!(
            completion["properties"]["artifact_filename"]["pattern"],
            "^cmpl-[A-Za-z0-9_-]{1,123}\\.fallback\\.json$"
        );

        let fallback = selection(C02GpuGreedyIneligibility::NonZeroTemperature);
        let projection = c02_native_fallback_projection(
            C02ConfigurationProfile::MaxPerformanceExact,
            true,
            &[fallback],
        )
        .expect("project exact committed fallback");
        assert_eq!(projection, Some(vec![fallback]));
        assert_eq!(
            c02_native_fallback_projection(
                C02ConfigurationProfile::StableDefault,
                true,
                &[fallback],
            )
            .expect("stable profile is not a fallback event"),
            None
        );
        assert_eq!(
            c02_native_fallback_projection(
                C02ConfigurationProfile::MaxPerformanceExact,
                false,
                &[fallback],
            )
            .expect("mixed batch cannot make a request-local fallback event"),
            None
        );
        for mut rejected in [
            selection(C02GpuGreedyIneligibility::GpuGreedyNotConfigured),
            selection(C02GpuGreedyIneligibility::AddressableVocabularyMismatch),
            selection(C02GpuGreedyIneligibility::RepetitionPenalty),
        ] {
            if rejected.ineligibility_reason == Some(C02GpuGreedyIneligibility::RepetitionPenalty) {
                rejected.committed = false;
            }
            assert_eq!(
                c02_native_fallback_projection(
                    C02ConfigurationProfile::MaxPerformanceExact,
                    true,
                    &[rejected],
                )
                .expect("unreviewed selection is not an event"),
                None
            );
        }
        let mut gpu_selected = fallback;
        gpu_selected.selected_backend = C02SamplingBackend::GpuGreedy;
        gpu_selected.ineligibility_reason = None;
        assert_eq!(
            c02_native_fallback_projection(
                C02ConfigurationProfile::MaxPerformanceExact,
                true,
                &[gpu_selected],
            )
            .expect("GPU selection is not a fallback event"),
            None
        );

        let audit_basename =
            c02_generation_audit_record_basename("cmpl-native-fallback").expect("safe audit");
        let audit_bytes = br#"{"schema_version":"riley.c02-generation-audit.v2"}"#;
        let event_bytes = c02_native_fallback_event_bytes(
            "riley-1.2.3-rc4",
            C02ConfigurationProfile::MaxPerformanceExact,
            &"a".repeat(64),
            C02AuditProcessIdentity {
                pid: 321,
                start_ticks: 4_242,
            },
            true,
            "cmpl-native-fallback",
            &audit_basename,
            audit_bytes,
            &[fallback],
        )
        .expect("serialize exact fallback event");
        assert!(!event_bytes.ends_with(b"\n"));
        let event: serde_json::Value =
            serde_json::from_slice(&event_bytes).expect("decode native fallback event");
        assert_eq!(event.as_object().expect("event object").len(), 7);
        assert_eq!(
            event["schema_version"],
            C02_NATIVE_FALLBACK_EVENT_SCHEMA_VERSION
        );
        assert_eq!(
            event["runtime_identity"]["configuration_profile"],
            "max-performance-exact"
        );
        assert_eq!(event["process_identity"]["pid"], 321);
        assert_eq!(event["server_request_id"], "cmpl-native-fallback");
        assert_eq!(
            event["generation_audit"]["artifact_filename"],
            audit_basename
        );
        assert_eq!(
            event["generation_audit"]["artifact_sha256"],
            c02_sha256_hex(audit_bytes)
        );
        assert_eq!(
            event["fallback_selections"][0]["ineligibility_reason"],
            "nonzero-temperature"
        );
        for reason in [
            C02GpuGreedyIneligibility::NonZeroTemperature,
            C02GpuGreedyIneligibility::RepetitionPenalty,
            C02GpuGreedyIneligibility::FinishTokenMask,
        ] {
            let reason_event = c02_native_fallback_event_bytes(
                "riley-1.2.3-rc4",
                C02ConfigurationProfile::MaxPerformanceExact,
                &"a".repeat(64),
                C02AuditProcessIdentity {
                    pid: 321,
                    start_ticks: 4_242,
                },
                true,
                "cmpl-native-fallback",
                &audit_basename,
                audit_bytes,
                &[selection(reason)],
            )
            .expect("serialize every reviewed native fallback reason");
            let decoded: serde_json::Value =
                serde_json::from_slice(&reason_event).expect("decode reviewed fallback reason");
            assert_eq!(
                decoded["fallback_selections"][0]["ineligibility_reason"],
                reason.as_str()
            );
        }

        let event_basename =
            c02_native_fallback_event_basename("cmpl-native-fallback").expect("safe event");
        assert_eq!(event_basename, "cmpl-native-fallback.fallback.json");
        let completion_basename = c02_native_fallback_event_completion_basename(&event_basename)
            .expect("safe fallback completion");
        assert_eq!(
            completion_basename,
            "cmpl-native-fallback.fallback.json.complete"
        );
        let marker: serde_json::Value = serde_json::from_slice(
            &c02_native_fallback_event_completion_marker_bytes(&event_basename, &event_bytes)
                .expect("serialize fallback completion marker"),
        )
        .expect("decode fallback completion marker");
        assert_eq!(
            marker["schema_version"],
            C02_NATIVE_FALLBACK_EVENT_COMPLETION_SCHEMA_VERSION
        );
        assert_eq!(marker["artifact_filename"], event_basename);
        assert_eq!(marker["artifact_sha256"], c02_sha256_hex(&event_bytes));
        assert!(c02_native_fallback_event_basename("cmpl-../escape").is_err());
        assert!(c02_native_fallback_event_completion_basename("cmpl-x.json").is_err());
        assert!(
            c02_native_fallback_event_bytes(
                "riley-1.2.3-rc4",
                C02ConfigurationProfile::StableDefault,
                &"a".repeat(64),
                C02AuditProcessIdentity {
                    pid: 321,
                    start_ticks: 4_242,
                },
                true,
                "cmpl-native-fallback",
                &audit_basename,
                audit_bytes,
                &[fallback],
            )
            .is_err()
        );
        assert!(
            c02_native_fallback_event_bytes(
                "riley-1.2.3-rc4",
                C02ConfigurationProfile::MaxPerformanceExact,
                &"a".repeat(64),
                C02AuditProcessIdentity {
                    pid: 321,
                    start_ticks: 4_242,
                },
                false,
                "cmpl-native-fallback",
                &audit_basename,
                audit_bytes,
                &[fallback],
            )
            .is_err(),
            "an unproven request-local attribution cannot serialize a fallback leaf"
        );
        let mut zero_iteration = fallback;
        zero_iteration.iteration_id = 0;
        assert!(
            c02_native_fallback_event_bytes(
                "riley-1.2.3-rc4",
                C02ConfigurationProfile::MaxPerformanceExact,
                &"a".repeat(64),
                C02AuditProcessIdentity {
                    pid: 321,
                    start_ticks: 4_242,
                },
                true,
                "cmpl-native-fallback",
                &audit_basename,
                audit_bytes,
                &[zero_iteration],
            )
            .is_err(),
            "a native fallback event cannot serialize an out-of-schema iteration ID"
        );
    }

    #[test]
    fn c02_linux_process_identity_parser_handles_a_parenthesized_comm() {
        assert_eq!(
            c02_process_identity_from_linux_proc_stat(
                "321 (riley worker) R 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 4242 20"
            ),
            Ok(C02AuditProcessIdentity {
                pid: 321,
                start_ticks: 4242,
            })
        );
        assert!(c02_process_identity_from_linux_proc_stat("321 no-parens").is_err());
        assert!(
            c02_process_identity_from_linux_proc_stat(
                "321 (riley worker) R 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 0 20"
            )
            .is_err()
        );
    }

    #[test]
    fn c02_generation_audit_marker_binds_only_a_safe_create_only_leaf() {
        let record = c02_generation_audit_record_basename("cmpl-safe_123")
            .expect("source-issued completion ID becomes a safe leaf");
        assert_eq!(record, "cmpl-safe_123.json");
        assert_eq!(
            c02_generation_audit_completion_basename(&record),
            Ok("cmpl-safe_123.json.complete".to_owned())
        );
        assert!(c02_generation_audit_record_basename("cmpl-").is_err());
        assert!(c02_generation_audit_record_basename("cmpl-../escape").is_err());

        let raw = br#"{\"schema_version\":\"riley.c02-generation-audit.v2\"}"#;
        let marker: serde_json::Value = serde_json::from_slice(
            &c02_generation_audit_completion_marker_bytes(&record, raw)
                .expect("canonical completion marker"),
        )
        .expect("decode completion marker");
        assert_eq!(
            marker["schema_version"],
            C02_GENERATION_AUDIT_COMPLETION_SCHEMA_VERSION
        );
        assert_eq!(marker["artifact_filename"], record);
        assert_eq!(marker["artifact_sha256"], c02_sha256_hex(raw));
    }

    #[cfg(unix)]
    fn c02_test_path(label: &str) -> PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};

        static NEXT_PATH: AtomicU64 = AtomicU64::new(0);
        std::fs::canonicalize(std::env::temp_dir())
            .expect("canonical test temporary directory")
            .join(format!(
                "riley-c02-{label}-{}-{}",
                std::process::id(),
                NEXT_PATH.fetch_add(1, Ordering::AcqRel),
            ))
    }

    #[cfg(unix)]
    fn create_private_c02_test_directory(path: &std::path::Path) {
        use std::os::unix::fs::PermissionsExt;

        std::fs::create_dir(path).expect("create C02 test directory");
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700))
            .expect("set C02 test directory mode");
    }

    #[cfg(unix)]
    #[test]
    fn c02_audit_directory_is_private_held_and_descriptor_relative() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        use super::c02_strict_audit_io::C02HeldPrivateDirectory;

        let outer = c02_test_path("audit-root");
        std::fs::create_dir(&outer).expect("create C02 test parent");
        let evidence = outer.join("evidence");
        create_private_c02_test_directory(&evidence);

        {
            let held = C02HeldPrivateDirectory::open(&evidence)
                .expect("open exact private audit directory");
            held.create_new_regular_leaf("cmpl-held.json", b"{}")
                .expect("create first leaf");
            assert!(
                held.create_new_regular_leaf("cmpl-held.json", b"replacement")
                    .is_err(),
                "a record leaf must not be replaced"
            );

            let rebound = outer.join("rebound");
            std::fs::rename(&evidence, &rebound).expect("rebind visible audit path");
            create_private_c02_test_directory(&evidence);
            held.create_new_regular_leaf("cmpl-after-rebind.json", b"{}")
                .expect("write through held root descriptor");
            assert!(rebound.join("cmpl-after-rebind.json").is_file());
            assert!(!evidence.join("cmpl-after-rebind.json").exists());

            let insecure = outer.join("insecure");
            create_private_c02_test_directory(&insecure);
            std::fs::set_permissions(&insecure, std::fs::Permissions::from_mode(0o750))
                .expect("make test directory non-private");
            assert!(C02HeldPrivateDirectory::open(&insecure).is_err());

            let special_bits = outer.join("special-bits");
            create_private_c02_test_directory(&special_bits);
            std::fs::set_permissions(&special_bits, std::fs::Permissions::from_mode(0o1700))
                .expect("set C02 test directory special bit");
            assert!(C02HeldPrivateDirectory::open(&special_bits).is_err());

            let target = outer.join("target");
            create_private_c02_test_directory(&target);
            let alias = outer.join("alias");
            symlink(&target, &alias).expect("create audit symlink");
            assert!(C02HeldPrivateDirectory::open(&alias).is_err());
        }

        std::fs::remove_dir_all(&outer).expect("remove exact C02 test directory");
    }

    #[cfg(unix)]
    #[test]
    fn c02_shutdown_writer_binds_raw_final_metrics_to_a_nonhidden_marker() {
        use riley_server::engine::C02CaptureMetrics;

        let outer = c02_test_path("shutdown-writer");
        std::fs::create_dir(&outer).expect("create C02 writer parent");
        let evidence = outer.join("evidence");
        create_private_c02_test_directory(&evidence);
        let writer = super::C02ShutdownArtifactWriter::new(
            super::c02_open_audit_root(&evidence).expect("hold private audit root"),
            C02ShutdownArtifactOptions {
                basename: "shutdown.json".to_owned(),
            },
            C02AuditProcessIdentity {
                pid: 321,
                start_ticks: 4_242,
            },
        )
        .expect("construct C02 shutdown writer");

        // After launch-time validation, rebinding the visible path must not
        // redirect either the artifact or its marker.
        let rebound = outer.join("rebound");
        std::fs::rename(&evidence, &rebound).expect("rebind visible audit path");
        create_private_c02_test_directory(&evidence);
        writer
            .write(C02CaptureMetrics::default())
            .expect("write quiescent C02 shutdown evidence");
        assert!(
            writer.write(C02CaptureMetrics::default()).is_err(),
            "shutdown evidence is create-only"
        );
        assert!(!evidence.join("shutdown.json").exists());

        let artifact_path = rebound.join("shutdown.json");
        let raw = std::fs::read(&artifact_path).expect("read shutdown artifact");
        assert!(!raw.ends_with(b"\n"));
        assert_eq!(
            raw,
            c02_shutdown_artifact_bytes(
                "shutdown.json",
                C02AuditProcessIdentity {
                    pid: 321,
                    start_ticks: 4_242,
                },
                C02CaptureMetrics::default(),
            )
            .expect("canonical shutdown bytes")
        );
        let artifact: serde_json::Value =
            serde_json::from_slice(&raw).expect("decode shutdown artifact");
        assert_eq!(artifact.as_object().expect("artifact object").len(), 7);
        assert_eq!(artifact["schema_version"], C02_SHUTDOWN_SCHEMA_VERSION);
        assert_eq!(artifact["capture_status"], "captured");
        assert_eq!(artifact["qualification_status"], "not-run");
        assert_eq!(artifact["server_pid"], 321);
        assert_eq!(artifact["server_start_ticks"], 4_242);
        assert_eq!(artifact["worker_ready"], false);
        assert_eq!(
            artifact["final_metrics"]["schema_version"],
            "riley.c02-capture-metrics.v2"
        );

        let marker_name =
            c02_shutdown_completion_basename("shutdown.json").expect("safe completion basename");
        assert_eq!(marker_name, "shutdown.json.complete");
        let marker_raw = std::fs::read(rebound.join(&marker_name)).expect("read completion marker");
        assert!(!marker_raw.ends_with(b"\n"));
        assert_eq!(
            marker_raw,
            c02_shutdown_completion_marker_bytes("shutdown.json", &raw)
                .expect("canonical completion marker")
        );
        let marker: serde_json::Value =
            serde_json::from_slice(&marker_raw).expect("decode completion marker");
        assert_eq!(marker.as_object().expect("marker object").len(), 3);
        assert_eq!(
            marker["schema_version"],
            C02_SHUTDOWN_COMPLETION_SCHEMA_VERSION
        );
        assert_eq!(marker["artifact_filename"], "shutdown.json");
        assert_eq!(marker["artifact_sha256"], c02_sha256_hex(&raw));
        std::fs::remove_dir_all(&outer).expect("remove exact C02 test directory");
    }

    #[cfg(all(any(feature = "cuda", test), unix))]
    #[test]
    // Keep the complete cold option-validation/receipt mapping visible.
    #[allow(clippy::too_many_lines)]
    fn c02_generation_audit_writer_creates_a_bound_leaf_and_marker_once() {
        use riley_server::domain::{FinishReason, TokenUsage};
        use riley_server::engine::{
            C02CommittedSamplingSelection, C02GenerationAuditDeliveryMode,
            C02GenerationAuditRecord, C02GenerationAuditSink, C02GenerationAuditToken,
            C02GpuGreedyIneligibility, C02SamplingBackend,
        };

        let outer = c02_test_path("writer");
        std::fs::create_dir(&outer).expect("create C02 writer test parent");
        let evidence = outer.join("evidence");
        create_private_c02_test_directory(&evidence);
        let c02 = C02RuntimeConfigOptions {
            candidate_id: "riley-1.2.3-rc4".to_owned(),
            configuration_profile: C02ConfigurationProfile::MaxPerformanceExact,
            startup_artifact: outer.join("startup.json"),
        };
        let identity = super::C02RuntimeIdentity {
            configuration_profile: C02ConfigurationProfile::MaxPerformanceExact,
            configuration_sha256: "a".repeat(64),
        };
        {
            let writer = super::C02GenerationAuditWriter::new(
                super::c02_open_audit_root(&evidence).expect("hold C02 audit root"),
                &c02,
                &identity,
                C02AuditProcessIdentity {
                    pid: 321,
                    start_ticks: 4242,
                },
            )
            .expect("construct strict C02 writer");
            let record = C02GenerationAuditRecord {
                server_request_id: "cmpl-writer-test".to_owned(),
                delivery_mode: C02GenerationAuditDeliveryMode::NonStream,
                prompt_token_ids: vec![1],
                committed_output_tokens: vec![C02GenerationAuditToken {
                    token_id: 2,
                    emitted_text_delta: "x".to_owned(),
                }],
                sampling_selections: vec![C02CommittedSamplingSelection {
                    iteration_id: 7,
                    configured_backend: C02SamplingBackend::GpuGreedy,
                    selected_backend: C02SamplingBackend::CpuNormative,
                    ineligibility_reason: Some(C02GpuGreedyIneligibility::NonZeroTemperature),
                    committed: true,
                }],
                native_fallback_attribution_complete: true,
                finish_reason: FinishReason::Length,
                usage: TokenUsage::new(1, 1).expect("small usage"),
            };
            let mut empty = record.clone();
            empty.server_request_id = "cmpl-empty-output".to_owned();
            empty.committed_output_tokens.clear();
            empty.sampling_selections.clear();
            assert!(writer.write_record(empty).is_err());
            assert!(!evidence.join("cmpl-empty-output.json").exists());
            writer
                .write_record(record.clone())
                .expect("create audit record");
            let mut gpu_selected = record.clone();
            gpu_selected.server_request_id = "cmpl-writer-gpu-selected".to_owned();
            gpu_selected.sampling_selections[0].selected_backend = C02SamplingBackend::GpuGreedy;
            gpu_selected.sampling_selections[0].ineligibility_reason = None;
            writer
                .write_record(gpu_selected)
                .expect("GPU selection remains an ordinary audit record");
            let mut ambiguous_batch = record.clone();
            ambiguous_batch.server_request_id = "cmpl-writer-ambiguous-batch".to_owned();
            ambiguous_batch.native_fallback_attribution_complete = false;
            writer
                .write_record(ambiguous_batch)
                .expect("an ambiguous batch remains an ordinary audit record");
            let mut zero_iteration = record.clone();
            zero_iteration.server_request_id = "cmpl-writer-zero-iteration".to_owned();
            zero_iteration.sampling_selections[0].iteration_id = 0;
            assert!(
                writer.write_record(zero_iteration).is_err(),
                "an out-of-schema generation audit iteration cannot create evidence"
            );
            let collision_marker =
                evidence.join("cmpl-writer-marker-collision.fallback.json.complete");
            std::fs::write(&collision_marker, b"preexisting marker")
                .expect("stage nonreplaceable fallback marker collision");
            let mut marker_collision = record.clone();
            marker_collision.server_request_id = "cmpl-writer-marker-collision".to_owned();
            assert!(
                writer.write_record(marker_collision).is_err(),
                "a fallback marker collision must prevent successful terminal publication"
            );
            assert!(
                writer.write_record(record).is_err(),
                "a source-issued request ID cannot overwrite audit evidence"
            );
        }
        let raw_path = evidence.join("cmpl-writer-test.json");
        let raw = std::fs::read(&raw_path).expect("read created audit leaf");
        let decoded: serde_json::Value = serde_json::from_slice(&raw).expect("decode audit leaf");
        assert_eq!(decoded["process_identity"]["pid"], 321);
        assert_eq!(
            decoded["sampling_selections"][0]["selected_backend"],
            "cpu-normative"
        );
        assert_eq!(
            decoded["committed_output_tokens"][0]["emitted_text_delta"],
            "x"
        );
        let marker: serde_json::Value = serde_json::from_slice(
            &std::fs::read(evidence.join("cmpl-writer-test.json.complete"))
                .expect("read completion marker"),
        )
        .expect("decode completion marker");
        assert_eq!(marker["artifact_filename"], "cmpl-writer-test.json");
        assert_eq!(marker["artifact_sha256"], c02_sha256_hex(&raw));
        let fallback_path = evidence.join("cmpl-writer-test.fallback.json");
        let fallback_raw = std::fs::read(&fallback_path).expect("read native fallback event");
        let fallback: serde_json::Value =
            serde_json::from_slice(&fallback_raw).expect("decode native fallback event");
        assert_eq!(
            fallback["schema_version"],
            C02_NATIVE_FALLBACK_EVENT_SCHEMA_VERSION
        );
        assert_eq!(fallback["candidate_id"], "riley-1.2.3-rc4");
        assert_eq!(
            fallback["runtime_identity"]["configuration_profile"],
            "max-performance-exact"
        );
        assert_eq!(fallback["process_identity"]["pid"], 321);
        assert_eq!(fallback["server_request_id"], "cmpl-writer-test");
        assert_eq!(
            fallback["generation_audit"]["artifact_filename"],
            "cmpl-writer-test.json"
        );
        assert_eq!(
            fallback["generation_audit"]["artifact_sha256"],
            c02_sha256_hex(&raw)
        );
        assert_eq!(
            fallback["fallback_selections"][0]["ineligibility_reason"],
            "nonzero-temperature"
        );
        let fallback_marker_name =
            c02_native_fallback_event_completion_basename("cmpl-writer-test.fallback.json")
                .expect("safe native fallback marker basename");
        let fallback_marker_raw = std::fs::read(evidence.join(&fallback_marker_name))
            .expect("read native fallback marker");
        assert_eq!(
            fallback_marker_raw,
            c02_native_fallback_event_completion_marker_bytes(
                "cmpl-writer-test.fallback.json",
                &fallback_raw,
            )
            .expect("canonical native fallback marker")
        );
        let fallback_marker: serde_json::Value =
            serde_json::from_slice(&fallback_marker_raw).expect("decode native fallback marker");
        assert_eq!(
            fallback_marker["schema_version"],
            C02_NATIVE_FALLBACK_EVENT_COMPLETION_SCHEMA_VERSION
        );
        assert_eq!(
            fallback_marker["artifact_filename"],
            "cmpl-writer-test.fallback.json"
        );
        assert_eq!(
            fallback_marker["artifact_sha256"],
            c02_sha256_hex(&fallback_raw)
        );
        assert!(
            !evidence
                .join("cmpl-writer-gpu-selected.fallback.json")
                .exists(),
            "a GPU-selected audit record must not manufacture fallback evidence"
        );
        assert!(
            evidence.join("cmpl-writer-ambiguous-batch.json").is_file()
                && evidence
                    .join("cmpl-writer-ambiguous-batch.json.complete")
                    .is_file()
                && !evidence
                    .join("cmpl-writer-ambiguous-batch.fallback.json")
                    .exists(),
            "a multi-output batch cannot attribute another request's fallback reason"
        );
        assert!(
            !evidence.join("cmpl-writer-zero-iteration.json").exists(),
            "an out-of-schema iteration ID must fail before the audit leaf"
        );
        assert!(
            evidence.join("cmpl-writer-marker-collision.json").is_file()
                && evidence
                    .join("cmpl-writer-marker-collision.json.complete")
                    .is_file(),
            "the earlier audit pair remains causal evidence after fallback publication fails"
        );
        assert!(
            evidence
                .join("cmpl-writer-marker-collision.fallback.json")
                .is_file(),
            "a failed fallback marker leaves a nonterminal source event rather than replacement"
        );
        assert_eq!(
            std::fs::read(evidence.join("cmpl-writer-marker-collision.fallback.json.complete"))
                .expect("read collision marker"),
            b"preexisting marker"
        );
        std::fs::remove_dir_all(&outer).expect("remove exact C02 writer test directory");
    }

    #[cfg(all(any(feature = "cuda", test), unix))]
    #[test]
    fn c02_generation_audit_writer_refuses_schema_oversize_without_evidence() {
        use riley_server::domain::{FinishReason, TokenUsage};
        use riley_server::engine::{
            C02CommittedSamplingSelection, C02GenerationAuditDeliveryMode,
            C02GenerationAuditRecord, C02GenerationAuditSink, C02GenerationAuditToken,
            C02GpuGreedyIneligibility, C02SamplingBackend,
        };

        fn selection() -> C02CommittedSamplingSelection {
            C02CommittedSamplingSelection {
                iteration_id: 7,
                configured_backend: C02SamplingBackend::GpuGreedy,
                selected_backend: C02SamplingBackend::CpuNormative,
                ineligibility_reason: Some(C02GpuGreedyIneligibility::NonZeroTemperature),
                committed: true,
            }
        }

        fn record(server_request_id: &str) -> C02GenerationAuditRecord {
            C02GenerationAuditRecord {
                server_request_id: server_request_id.to_owned(),
                delivery_mode: C02GenerationAuditDeliveryMode::NonStream,
                prompt_token_ids: vec![1],
                committed_output_tokens: vec![C02GenerationAuditToken {
                    token_id: 2,
                    emitted_text_delta: "x".to_owned(),
                }],
                sampling_selections: vec![selection()],
                native_fallback_attribution_complete: true,
                finish_reason: FinishReason::Length,
                usage: TokenUsage::new(1, 1).expect("small usage"),
            }
        }

        let outer = c02_test_path("writer-oversize");
        std::fs::create_dir(&outer).expect("create C02 writer test parent");
        let evidence = outer.join("evidence");
        create_private_c02_test_directory(&evidence);
        let c02 = C02RuntimeConfigOptions {
            candidate_id: "riley-1.2.3-rc4".to_owned(),
            configuration_profile: C02ConfigurationProfile::MaxPerformanceExact,
            startup_artifact: outer.join("startup.json"),
        };
        let identity = super::C02RuntimeIdentity {
            configuration_profile: C02ConfigurationProfile::MaxPerformanceExact,
            configuration_sha256: "a".repeat(64),
        };
        let writer = super::C02GenerationAuditWriter::new(
            super::c02_open_audit_root(&evidence).expect("hold C02 audit root"),
            &c02,
            &identity,
            C02AuditProcessIdentity {
                pid: 321,
                start_ticks: 4242,
            },
        )
        .expect("construct strict C02 writer");

        let mut oversized_prompt = record("cmpl-oversized-prompt");
        oversized_prompt.prompt_token_ids = vec![1; C02_GENERATION_AUDIT_MAX_PROMPT_TOKEN_IDS + 1];

        let mut oversized_output = record("cmpl-oversized-output");
        oversized_output.committed_output_tokens = vec![
            C02GenerationAuditToken {
                token_id: 2,
                emitted_text_delta: "x".to_owned(),
            };
            C02_GENERATION_AUDIT_MAX_COMMITTED_OUTPUT_TOKENS
                + 1
        ];
        oversized_output.sampling_selections =
            vec![selection(); C02_GENERATION_AUDIT_MAX_COMMITTED_OUTPUT_TOKENS + 1];

        let mut oversized_selections = record("cmpl-oversized-selections");
        oversized_selections.sampling_selections =
            vec![selection(); C02_GENERATION_AUDIT_MAX_SAMPLING_SELECTIONS + 1];

        let mut oversized_delta = record("cmpl-oversized-delta");
        oversized_delta.committed_output_tokens[0].emitted_text_delta =
            "x".repeat(C02_GENERATION_AUDIT_MAX_EMITTED_TEXT_DELTA_CHARS + 1);

        for oversized in [
            oversized_prompt,
            oversized_output,
            oversized_selections,
            oversized_delta,
        ] {
            let record_basename =
                c02_generation_audit_record_basename(&oversized.server_request_id)
                    .expect("oversized test request ID is still a safe basename");
            assert!(writer.write_record(oversized).is_err());
            assert!(
                !evidence.join(&record_basename).exists(),
                "oversized record must not create its raw audit leaf"
            );
            assert!(
                !evidence
                    .join(
                        c02_generation_audit_completion_basename(&record_basename)
                            .expect("marker basename")
                    )
                    .exists(),
                "oversized record must not create its completion marker"
            );
        }

        std::fs::remove_dir_all(&outer).expect("remove exact C02 writer test directory");
    }

    #[test]
    fn version_and_help_are_exact_commands() {
        assert_eq!(
            parse_arguments(args(&["--version"])),
            Ok(CliCommand::Version)
        );
        assert_eq!(parse_arguments(args(&["-h"])), Ok(CliCommand::Help));
        assert!(USAGE.contains("--execution-completion MODE"));
        assert!(USAGE.contains("(default: iteration-batch)"));
        assert!(USAGE.contains("--projection-bias-backend MODE"));
        assert!(USAGE.contains("cublaslt-bias-epilogue-experimental-v1"));
        assert!(USAGE.contains("--decode-attention-backend MODE"));
        assert!(USAGE.contains("native-bf16-paged-split-gqa-d128-two-stage"));
        assert!(USAGE.contains("--reduction-profile ID"));
        assert!(USAGE.contains("(default: canonical-v1)"));
        assert!(USAGE.contains("--batch-shape-policy MODE"));
        assert!(USAGE.contains("(default: fixed-max)"));
        assert!(USAGE.contains("--batch-shape-buckets LIST"));
        assert!(USAGE.contains("--metadata-transport MODE"));
        assert!(USAGE.contains("(default: synchronous)"));
        assert!(USAGE.contains("--sampling-backend MODE"));
        assert!(USAGE.contains("(default: cpu)"));
        assert!(USAGE.contains("--c02-candidate-id ID"));
        assert!(USAGE.contains("--c02-configuration-profile ID"));
        assert!(USAGE.contains("--c02-startup-artifact PATH"));
        assert!(USAGE.contains("--c02-audit-dir PATH"));
        assert!(USAGE.contains("--c02-shutdown-artifact PATH"));
        assert!(parse_arguments(args(&["--version", "extra"])).is_err());
        assert!(parse_arguments(args(&[])).is_err());
    }

    #[test]
    fn admission_timeout_cli_accepts_explicit_budget_and_preserves_default() {
        let default = parse_arguments(args(&["serve", "--model", "/m"])).unwrap();
        let CliCommand::Serve(default) = default else {
            panic!("serve expected")
        };
        assert_eq!(default.admission_timeout_ms, 30_000);
        for milliseconds in ["1", "600000", "3600000"] {
            let parsed = parse_arguments(args(&[
                "serve",
                "--model",
                "/m",
                "--admission-timeout-ms",
                milliseconds,
            ]))
            .unwrap();
            let CliCommand::Serve(options) = parsed else {
                panic!("serve expected")
            };
            assert_eq!(options.admission_timeout_ms.to_string(), milliseconds);
            assert!(
                options
                    .admission_timeout_ms
                    .checked_mul(1_000_000)
                    .is_some()
            );
        }
        assert!(USAGE.contains("--admission-timeout-ms MS"));
    }

    #[test]
    fn http_workers_are_positive_optional_and_independent_of_gpu_slots() {
        let Ok(CliCommand::Serve(defaults)) = parse_arguments(args(&["serve", "--model", "/m"]))
        else {
            panic!("expected serve options");
        };
        assert!(defaults.http_workers.is_none());
        let Ok(CliCommand::Serve(options)) =
            parse_arguments(args(&["serve", "--model", "/m", "--http-workers", "16"]))
        else {
            panic!("expected explicit HTTP capacity");
        };
        assert_eq!(
            options.http_workers.map(std::num::NonZeroUsize::get),
            Some(16)
        );
        assert_eq!(options.max_active_sequences, 8);
        for invalid in ["0", "-1", "1.5", "none"] {
            assert!(
                parse_arguments(args(&["serve", "--model", "/m", "--http-workers", invalid]))
                    .is_err()
            );
        }
        assert!(
            parse_arguments(args(&[
                "serve",
                "--model",
                "/m",
                "--http-workers",
                "8",
                "--http-workers",
                "16"
            ]))
            .is_err()
        );
    }

    #[test]
    fn request_timeout_is_optional_and_independent_of_admission_timeout() {
        let Ok(CliCommand::Serve(defaults)) = parse_arguments(args(&["serve", "--model", "/m"]))
        else {
            panic!("expected serve options")
        };
        assert_eq!(defaults.request_timeout_ms, None);
        let Ok(CliCommand::Serve(options)) = parse_arguments(args(&[
            "serve",
            "--model",
            "/m",
            "--request-timeout-ms",
            "900000",
        ])) else {
            panic!("expected explicit request deadline")
        };
        assert_eq!(options.request_timeout_ms, Some(900_000));
        assert_eq!(options.admission_timeout_ms, 30_000);
        for value in ["0", "3600001", "abc"] {
            assert!(
                parse_arguments(args(&[
                    "serve",
                    "--model",
                    "/m",
                    "--request-timeout-ms",
                    value
                ]))
                .is_err()
            );
        }
        assert!(
            parse_arguments(args(&[
                "serve",
                "--model",
                "/m",
                "--request-timeout-ms",
                "100",
                "--request-timeout-ms",
                "200"
            ]))
            .is_err()
        );
    }

    #[test]
    fn admission_timeout_cli_rejects_unbounded_invalid_and_duplicate_budgets() {
        for value in ["0", "-1", "1.5", "3600001", "18446744073709551616", "none"] {
            assert!(
                parse_arguments(args(&[
                    "serve",
                    "--model",
                    "/m",
                    "--admission-timeout-ms",
                    value
                ]))
                .is_err(),
                "{value}"
            );
        }
        assert!(
            parse_arguments(args(&["serve", "--model", "/m", "--admission-timeout-ms"])).is_err()
        );
        assert!(
            parse_arguments(args(&[
                "serve",
                "--model",
                "/m",
                "--admission-timeout-ms",
                "600000",
                "--admission-timeout-ms",
                "30000"
            ]))
            .is_err()
        );
    }

    #[test]
    fn tensor_parallel_devices_take_two_to_eight_distinct_ordinals_and_exclude_device() {
        let Ok(CliCommand::Serve(options)) = parse_arguments(args(&[
            "serve",
            "--model",
            "/m",
            "--tensor-parallel-devices",
            "4,5",
        ])) else {
            panic!("tensor-parallel serve must parse");
        };
        assert_eq!(options.tensor_parallel_devices, [4, 5]);
        assert_eq!(options.device_ordinal, 4);
        for value in ["4", "4,4", "0,1,2,3,4,5,6,7,8", "4,x", ""] {
            assert!(
                parse_arguments(args(&[
                    "serve",
                    "--model",
                    "/m",
                    "--tensor-parallel-devices",
                    value
                ]))
                .is_err(),
                "{value}"
            );
        }
        assert!(
            parse_arguments(args(&[
                "serve",
                "--model",
                "/m",
                "--device",
                "1",
                "--tensor-parallel-devices",
                "4,5",
            ]))
            .is_err()
        );
    }

    #[test]
    fn serve_defaults_are_bounded_and_model_is_required() {
        assert_eq!(
            parse_arguments(args(&["serve", "--model", "/models/fixture"])),
            Ok(CliCommand::Serve(ServeOptions {
                model_path: PathBuf::from("/models/fixture"),
                model_id: None,
                bind_address: "127.0.0.1:8080".to_owned(),
                device_ordinal: 0,
                tensor_parallel_devices: Vec::new(),
                max_active_sequences: 8,
                max_waiting_requests: 64,
                admission_timeout_ms: 30_000,
                request_timeout_ms: None,
                http_workers: None,
                max_sequence_tokens: None,
                max_output_tokens: None,
                batch_token_budget: 512,
                prefill_chunk_tokens: 512,
                prefill_plateau: None,
                prefill_coalescing: None,
                prefill_burst: None,
                step_time_target: None,
                prefill_shortest_first: false,
                admission_lookahead: 0,
                prefix_wait_inflight: false,
                physical_kv_blocks: None,
                prefix_cache_blocks: None,
                api_key_env: None,
                residual_rmsnorm: ResidualRmsNormMode::Separate,
                execution_completion: ExecutionCompletionMode::IterationBatch,
                batch_shape_policy: BatchShapePolicyMode::FixedMaximum,
                batch_shape_buckets: None,
                metadata_transport: MetadataTransportMode::Synchronous,
                execution_graph_policy: riley_runtime::llama::ExecutionGraphPolicy::Disabled,
                projection_bias_backend: ProjectionBiasBackendMode::StrictStagedV1,
                decode_attention_backend: DecodeAttentionBackendMode::Existing,
                sampling_backend: SamplingBackendMode::Cpu,
                reduction_profile: ReductionProfileMode::CanonicalV1,
                numerics_profile: NumericsProfileMode::Existing,
                logit_observation_dir: None,
                first_heuristic_gemm_reductions: false,
                bit_equivalent_gemm_selection: false,
                d128_global_merge: false,
                owned_mlp_graph: false,
                fused_silu_multiply: false,
                merged_gate_up: false,
                publish_after_submit: false,
                startup_warmup: false,
                staged_step_uploads: false,
                fused_qkv_rope: false,
                fused_kv_write: false,
                prompt_attention_mma: false,
                dense_prompt_attention: false,
                d128_tensor_core_producer: false,
                native_attention_mode: None,
                attention_kv_chunk_tokens: None,
                fused_mlp_residual_norm: false,
                output_row_lm_head: false,
                greedy_fp32_ties: false,
                greedy_fp32_window_ulps: 0,
                decode_step_capture: false,
                owned_decode_graph: false,
                owned_decode_batch: 0,
                vllm_smol_p128_graph: false,
                max_weight_bytes: DEFAULT_MAX_WEIGHT_BYTES,
                shutdown_on_stdin: false,
                c02_runtime_config: None,
                c02_audit_dir: None,
                c02_shutdown_artifact: None,
            }))
        );
        assert!(parse_arguments(args(&["serve"])).is_err());
    }

    #[test]
    fn c02_runtime_identity_is_all_or_none_and_fail_closed() {
        let parsed = parse_arguments(args(&[
            "serve",
            "--model",
            "/models/fixture",
            "--c02-candidate-id",
            "riley-1.2.3-rc4",
            "--c02-configuration-profile",
            "stable-default",
            "--c02-startup-artifact",
            "/tmp/riley-c02-startup.json",
            "--c02-audit-dir",
            "/tmp/riley-c02-audit",
        ]));
        let Ok(CliCommand::Serve(options)) = parsed else {
            panic!("valid C02 identity must parse");
        };
        assert_eq!(
            options.c02_audit_dir,
            Some(PathBuf::from("/tmp/riley-c02-audit"))
        );
        let c02 = options
            .c02_runtime_config
            .expect("all C02 inputs must enable evidence mode");
        assert_eq!(c02.candidate_id, "riley-1.2.3-rc4");
        assert_eq!(
            c02.configuration_profile,
            C02ConfigurationProfile::StableDefault
        );
        assert_eq!(c02.configuration_profile.as_str(), "stable-default");
        assert_eq!(
            c02.startup_artifact,
            PathBuf::from("/tmp/riley-c02-startup.json")
        );

        for invalid in [
            vec![
                "serve",
                "--model",
                "/models/fixture",
                "--c02-candidate-id",
                "riley-1.2.3-rc4",
            ],
            vec![
                "serve",
                "--model",
                "/models/fixture",
                "--c02-candidate-id",
                "riley-01.2.3-rc4",
                "--c02-configuration-profile",
                "stable-default",
                "--c02-startup-artifact",
                "/tmp/riley-c02-startup.json",
            ],
            vec![
                "serve",
                "--model",
                "/models/fixture",
                "--c02-candidate-id",
                "riley-1.2.3-rc0",
                "--c02-configuration-profile",
                "max-performance-exact",
                "--c02-startup-artifact",
                "relative.json",
            ],
            vec![
                "serve",
                "--model",
                "/models/fixture",
                "--c02-audit-dir",
                "/tmp/riley-c02-audit",
            ],
            vec![
                "serve",
                "--model",
                "/models/fixture",
                "--c02-candidate-id",
                "riley-1.2.3-rc4",
                "--c02-configuration-profile",
                "stable-default",
                "--c02-startup-artifact",
                "/tmp/riley-c02-startup.json",
                "--c02-audit-dir",
                "relative-audit",
            ],
            vec![
                "serve",
                "--model",
                "/models/fixture",
                "--c02-candidate-id",
                "riley-1.2.3-rc4",
                "--c02-configuration-profile",
                "unexpected",
                "--c02-startup-artifact",
                "/tmp/riley-c02-startup.json",
            ],
        ] {
            assert!(
                parse_arguments(args(&invalid)).is_err(),
                "invalid C02 inputs: {invalid:?}"
            );
        }
    }

    #[test]
    fn c02_shutdown_artifact_requires_one_safe_nonhidden_audit_child() {
        let parsed = parse_arguments(args(&[
            "serve",
            "--model",
            "/models/fixture",
            "--c02-candidate-id",
            "riley-1.2.3-rc4",
            "--c02-configuration-profile",
            "stable-default",
            "--c02-startup-artifact",
            "/tmp/riley-c02-startup.json",
            "--c02-audit-dir",
            "/tmp/riley-c02-audit",
            "--c02-shutdown-artifact",
            "/tmp/riley-c02-audit/shutdown.json",
        ]));
        let Ok(CliCommand::Serve(options)) = parsed else {
            panic!("valid C02 shutdown artifact must parse");
        };
        assert_eq!(
            options.c02_shutdown_artifact,
            Some(C02ShutdownArtifactOptions {
                basename: "shutdown.json".to_owned(),
            })
        );

        for invalid in [
            vec![
                "serve",
                "--model",
                "/models/fixture",
                "--c02-shutdown-artifact",
                "/tmp/shutdown.json",
            ],
            vec![
                "serve",
                "--model",
                "/models/fixture",
                "--c02-candidate-id",
                "riley-1.2.3-rc4",
                "--c02-configuration-profile",
                "stable-default",
                "--c02-startup-artifact",
                "/tmp/riley-c02-startup.json",
                "--c02-shutdown-artifact",
                "/tmp/riley-c02-audit/shutdown.json",
            ],
            vec![
                "serve",
                "--model",
                "/models/fixture",
                "--c02-candidate-id",
                "riley-1.2.3-rc4",
                "--c02-configuration-profile",
                "stable-default",
                "--c02-startup-artifact",
                "/tmp/riley-c02-startup.json",
                "--c02-audit-dir",
                "/tmp/riley-c02-audit",
                "--c02-shutdown-artifact",
                "/tmp/riley-c02-audit/nested/shutdown.json",
            ],
            vec![
                "serve",
                "--model",
                "/models/fixture",
                "--c02-candidate-id",
                "riley-1.2.3-rc4",
                "--c02-configuration-profile",
                "stable-default",
                "--c02-startup-artifact",
                "/tmp/riley-c02-startup.json",
                "--c02-audit-dir",
                "/tmp/riley-c02-audit",
                "--c02-shutdown-artifact",
                "/tmp/riley-c02-audit/.shutdown.json",
            ],
            vec![
                "serve",
                "--model",
                "/models/fixture",
                "--c02-candidate-id",
                "riley-1.2.3-rc4",
                "--c02-configuration-profile",
                "stable-default",
                "--c02-startup-artifact",
                "/tmp/riley-c02-startup.json",
                "--c02-audit-dir",
                "/tmp/riley-c02-audit",
                "--c02-shutdown-artifact",
                "/tmp/riley-c02-audit/shutdown.txt",
            ],
        ] {
            assert!(
                parse_arguments(args(&invalid)).is_err(),
                "invalid C02 shutdown artifact arguments: {invalid:?}"
            );
        }
    }

    #[test]
    fn c02_receipt_bytes_and_startup_artifact_are_canonical_and_create_only() {
        use std::collections::BTreeMap;
        use std::sync::atomic::{AtomicU64, Ordering};

        static NEXT_PATH: AtomicU64 = AtomicU64::new(0);
        let c02 = C02RuntimeConfigOptions {
            candidate_id: "riley-1.2.3-rc4".to_owned(),
            configuration_profile: C02ConfigurationProfile::StableDefault,
            startup_artifact: std::env::temp_dir().join(format!(
                "riley-c02-runtime-config-{}-{}",
                std::process::id(),
                NEXT_PATH.fetch_add(1, Ordering::AcqRel),
            )),
        };
        let launch_arguments = vec![
            OsString::from("serve"),
            OsString::from("--model"),
            OsString::from("/model"),
        ];
        let launch_environment = vec![
            (OsString::from("BETA"), OsString::from("two")),
            (OsString::from("ALPHA"), OsString::from("one")),
        ];
        let identity = c02_runtime_identity(
            c02.configuration_profile,
            &launch_arguments,
            &launch_environment,
        )
        .expect("canonical launch identity");
        assert_eq!(
            identity.configuration_sha256,
            c02_sha256_hex(
                b"{\"argv\":[\"serve\",\"--model\",\"/model\"],\"environment\":{\"ALPHA\":\"one\",\"BETA\":\"two\"}}"
            )
        );
        assert!(
            c02_runtime_identity(
                c02.configuration_profile,
                &launch_arguments,
                &[(
                    OsString::from("RILEY_FREEZE_SHA"),
                    OsString::from("forbidden"),
                )],
            )
            .is_err()
        );
        assert!(
            c02_runtime_identity(
                c02.configuration_profile,
                &launch_arguments,
                &[(OsString::from("lowercase"), OsString::from("rejected"))],
            )
            .is_err()
        );

        let effective_config = BTreeMap::from([(
            "batch_token_budget".to_owned(),
            serde_json::Value::Number(serde_json::Number::from(8_usize)),
        )]);
        let receipt = c02_endpoint_receipt(&c02, &identity, &effective_config)
            .expect("canonical endpoint receipt");
        assert!(!receipt.bytes.ends_with(b"\n"));
        assert_eq!(
            receipt.bytes,
            c02_canonical_json_bytes(&receipt.document).expect("canonical endpoint bytes")
        );
        let endpoint: serde_json::Value =
            serde_json::from_slice(&receipt.bytes).expect("decode endpoint receipt");
        assert_eq!(endpoint["candidate_id"], c02.candidate_id);
        assert_eq!(
            endpoint["runtime_identity"]["configuration_sha256"],
            identity.configuration_sha256
        );

        write_c02_startup_artifact(&c02.startup_artifact, &c02, &receipt)
            .expect("write create-only C02 artifact");
        assert!(write_c02_startup_artifact(&c02.startup_artifact, &c02, &receipt).is_err());
        let artifact_raw = std::fs::read(&c02.startup_artifact).expect("read C02 artifact");
        assert!(!artifact_raw.ends_with(b"\n"));
        let artifact: serde_json::Value =
            serde_json::from_slice(&artifact_raw).expect("decode C02 artifact");
        assert_eq!(artifact["endpoint_path"], "/v1/config");
        assert_eq!(
            artifact["endpoint_payload_sha256"],
            c02_sha256_hex(&receipt.bytes)
        );
        assert_eq!(
            artifact["endpoint_payload"],
            serde_json::to_value(&receipt.document).expect("encode endpoint document")
        );
        std::fs::remove_file(&c02.startup_artifact).expect("remove exact test artifact");

        assert_eq!(
            c02_utc_timestamp_from_unix_seconds(0).expect("epoch timestamp"),
            "1970-01-01T00:00:00Z"
        );
        assert_eq!(
            c02_utc_timestamp_from_unix_seconds(1_709_164_800).expect("leap timestamp"),
            "2024-02-29T00:00:00Z"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn serve_explicit_options_and_duplicate_rejection_are_deterministic() {
        let parsed = parse_arguments(args(&[
            "serve",
            "--model",
            "/m",
            "--model-id",
            "fixture",
            "--bind",
            "0.0.0.0:9000",
            "--device",
            "2",
            "--max-active-sequences",
            "4",
            "--max-waiting-requests",
            "9",
            "--max-sequence-tokens",
            "2048",
            "--max-output-tokens",
            "128",
            "--batch-token-budget",
            "64",
            "--prefill-chunk-tokens",
            "32",
            "--kv-blocks",
            "512",
            "--residual-rmsnorm",
            "separate",
            "--execution-completion",
            "iteration-batch",
            "--batch-shape-policy",
            "power-of-two",
            "--batch-shape-buckets",
            "1,2,4,8,16,32,64",
            "--metadata-transport",
            "packed-async",
            "--sampling-backend",
            "gpu-greedy",
            "--reduction-profile",
            "fixed-contiguous-37-balanced-v1",
            "--max-weight-bytes",
            "4096",
            "--shutdown-on-stdin",
        ]));
        assert_eq!(
            parsed,
            Ok(CliCommand::Serve(ServeOptions {
                model_path: PathBuf::from("/m"),
                model_id: Some("fixture".to_owned()),
                bind_address: "0.0.0.0:9000".to_owned(),
                device_ordinal: 2,
                tensor_parallel_devices: Vec::new(),
                max_active_sequences: 4,
                max_waiting_requests: 9,
                admission_timeout_ms: 30_000,
                request_timeout_ms: None,
                http_workers: None,
                max_sequence_tokens: Some(2048),
                max_output_tokens: Some(128),
                batch_token_budget: 64,
                prefill_chunk_tokens: 32,
                prefill_plateau: None,
                prefill_coalescing: None,
                prefill_burst: None,
                step_time_target: None,
                prefill_shortest_first: false,
                admission_lookahead: 0,
                prefix_wait_inflight: false,
                physical_kv_blocks: Some(512),
                prefix_cache_blocks: None,
                api_key_env: None,
                residual_rmsnorm: ResidualRmsNormMode::Separate,
                execution_completion: ExecutionCompletionMode::IterationBatch,
                batch_shape_policy: BatchShapePolicyMode::PowerOfTwo,
                batch_shape_buckets: Some(vec![1, 2, 4, 8, 16, 32, 64]),
                metadata_transport: MetadataTransportMode::PackedAsync,
                execution_graph_policy: riley_runtime::llama::ExecutionGraphPolicy::Disabled,
                projection_bias_backend: ProjectionBiasBackendMode::StrictStagedV1,
                decode_attention_backend: DecodeAttentionBackendMode::Existing,
                sampling_backend: SamplingBackendMode::GpuGreedy,
                reduction_profile: ReductionProfileMode::FixedContiguous37BalancedV1,
                numerics_profile: NumericsProfileMode::Existing,
                logit_observation_dir: None,
                first_heuristic_gemm_reductions: false,
                bit_equivalent_gemm_selection: false,
                d128_global_merge: false,
                owned_mlp_graph: false,
                fused_silu_multiply: false,
                merged_gate_up: false,
                publish_after_submit: false,
                startup_warmup: false,
                staged_step_uploads: false,
                fused_qkv_rope: false,
                fused_kv_write: false,
                prompt_attention_mma: false,
                dense_prompt_attention: false,
                d128_tensor_core_producer: false,
                native_attention_mode: None,
                attention_kv_chunk_tokens: None,
                fused_mlp_residual_norm: false,
                output_row_lm_head: false,
                greedy_fp32_ties: false,
                greedy_fp32_window_ulps: 0,
                decode_step_capture: false,
                owned_decode_graph: false,
                owned_decode_batch: 0,
                vllm_smol_p128_graph: false,
                max_weight_bytes: 4096,
                shutdown_on_stdin: true,
                c02_runtime_config: None,
                c02_audit_dir: None,
                c02_shutdown_artifact: None,
            }))
        );
        assert!(parse_arguments(args(&["serve", "--model", "/a", "--model", "/b"])).is_err());
        assert!(parse_arguments(args(&["serve", "--model", "/a", "--bogus"])).is_err());
        assert!(
            parse_arguments(args(&[
                "serve",
                "--model",
                "/a",
                "--metadata-transport",
                "unknown",
            ]))
            .is_err()
        );
        assert!(
            parse_arguments(args(&[
                "serve",
                "--model",
                "/a",
                "--metadata-transport",
                "synchronous",
                "--metadata-transport",
                "packed-async",
            ]))
            .is_err()
        );
        assert!(
            parse_arguments(args(&[
                "serve",
                "--model",
                "/a",
                "--sampling-backend",
                "unknown",
            ]))
            .is_err()
        );
        assert!(
            parse_arguments(args(&[
                "serve",
                "--model",
                "/a",
                "--sampling-backend",
                "cpu",
                "--sampling-backend",
                "gpu-greedy",
            ]))
            .is_err()
        );
        assert!(
            parse_arguments(args(&[
                "serve",
                "--model",
                "/a",
                "--residual-rmsnorm",
                "unknown",
            ]))
            .is_err()
        );
        assert!(
            parse_arguments(args(&[
                "serve",
                "--model",
                "/a",
                "--residual-rmsnorm",
                "fused",
                "--execution-completion",
                "iteration-batch",
            ]))
            .is_err()
        );
        assert!(
            parse_arguments(args(&[
                "serve",
                "--model",
                "/a",
                "--execution-completion",
                "unknown",
            ]))
            .is_err()
        );
        assert!(
            parse_arguments(args(&[
                "serve",
                "--model",
                "/a",
                "--batch-shape-policy",
                "unknown",
            ]))
            .is_err()
        );
        assert!(
            parse_arguments(args(&[
                "serve",
                "--model",
                "/a",
                "--batch-shape-policy",
                "fixed-max",
                "--batch-shape-policy",
                "fixed-max",
            ]))
            .is_err()
        );
    }

    #[test]
    fn tensor_core_producer_requires_the_global_merge_and_excludes_the_prompt_producer() {
        let native = [
            "serve",
            "--model",
            "/a",
            "--batch-token-budget",
            "256",
            "--decode-attention-backend",
            "native-bf16-paged-split-gqa-d128-two-stage",
            "--execution-graph-policy",
            "disabled",
            "--reduction-profile",
            "canonical-v1",
            "--decode-attention-producer",
            "tensor-core-v1",
        ];
        let merge = ["--decode-attention-merge", "global-max-v1"];
        let Ok(CliCommand::Serve(options)) =
            parse_arguments(args(&[&native[..], &merge[..]].concat()))
        else {
            panic!("serve options");
        };
        assert!(options.d128_tensor_core_producer);
        assert!(parse_arguments(args(&native)).is_err());
        assert!(
            parse_arguments(args(
                &[
                    &native[..],
                    &merge[..],
                    &["--prompt-attention", "tensor-core-v1"]
                ]
                .concat()
            ))
            .is_err()
        );
        assert!(
            parse_arguments(args(&[
                "serve",
                "--model",
                "/a",
                "--decode-attention-producer",
                "tiled",
            ]))
            .is_err()
        );
    }

    #[test]
    fn prefill_plateau_flags_build_a_validated_policy() {
        let base = ["serve", "--model", "/a", "--batch-token-budget", "256"];
        let parse = |extra: &[&str]| parse_arguments(args(&[&base[..], extra].concat()));
        let Ok(CliCommand::Serve(off)) = parse(&[]) else {
            panic!("serve options");
        };
        assert_eq!(off.prefill_plateau, None);
        let Ok(CliCommand::Serve(defaults)) = parse(&["--prefill-plateau-rows", "128,192"]) else {
            panic!("serve options");
        };
        assert_eq!(
            defaults.prefill_plateau,
            Some(riley_scheduler::PrefillPlateauPolicy {
                boundaries: vec![128, 192],
                max_deferred_tokens: 32,
                min_decode_rows: 12,
            })
        );
        let Ok(CliCommand::Serve(explicit)) = parse(&[
            "--prefill-plateau-rows",
            "128",
            "--prefill-plateau-defer-tokens",
            "48",
            "--prefill-plateau-min-decode-rows",
            "0",
        ]) else {
            panic!("serve options");
        };
        assert_eq!(
            explicit.prefill_plateau,
            Some(riley_scheduler::PrefillPlateauPolicy {
                boundaries: vec![128],
                max_deferred_tokens: 48,
                min_decode_rows: 0,
            })
        );
        for rejected in [
            &["--prefill-plateau-rows", "192,128"][..],
            &["--prefill-plateau-rows", "256"],
            &["--prefill-plateau-rows", "128,x"],
            &["--prefill-plateau-defer-tokens", "8"],
            &[
                "--prefill-plateau-rows",
                "128",
                "--prefill-plateau-defer-tokens",
                "0",
            ],
        ] {
            assert!(parse(rejected).is_err(), "{rejected:?}");
        }
    }

    #[test]
    // Keep the complete cold option-validation/receipt mapping visible.
    #[allow(clippy::too_many_lines)]
    fn custom_batch_shape_buckets_require_active_policy_and_exact_budget_bound() {
        assert!(
            parse_arguments(args(&[
                "serve",
                "--model",
                "/a",
                "--batch-shape-buckets",
                "1,2,4,512",
            ]))
            .is_err()
        );
        assert_eq!(
            parse_arguments(args(&[
                "serve",
                "--model",
                "/a",
                "--batch-token-budget",
                "7",
                "--batch-shape-policy",
                "power-of-two",
                "--batch-shape-buckets",
                "1,3,7",
            ])),
            Ok(CliCommand::Serve(ServeOptions {
                model_path: PathBuf::from("/a"),
                model_id: None,
                bind_address: "127.0.0.1:8080".to_owned(),
                device_ordinal: 0,
                tensor_parallel_devices: Vec::new(),
                max_active_sequences: 8,
                max_waiting_requests: 64,
                admission_timeout_ms: 30_000,
                request_timeout_ms: None,
                http_workers: None,
                max_sequence_tokens: None,
                max_output_tokens: None,
                batch_token_budget: 7,
                prefill_chunk_tokens: 512,
                prefill_plateau: None,
                prefill_coalescing: None,
                prefill_burst: None,
                step_time_target: None,
                prefill_shortest_first: false,
                admission_lookahead: 0,
                prefix_wait_inflight: false,
                physical_kv_blocks: None,
                prefix_cache_blocks: None,
                api_key_env: None,
                residual_rmsnorm: ResidualRmsNormMode::Separate,
                execution_completion: ExecutionCompletionMode::IterationBatch,
                batch_shape_policy: BatchShapePolicyMode::PowerOfTwo,
                batch_shape_buckets: Some(vec![1, 3, 7]),
                metadata_transport: MetadataTransportMode::Synchronous,
                execution_graph_policy: riley_runtime::llama::ExecutionGraphPolicy::Disabled,
                projection_bias_backend: ProjectionBiasBackendMode::StrictStagedV1,
                decode_attention_backend: DecodeAttentionBackendMode::Existing,
                sampling_backend: SamplingBackendMode::Cpu,
                reduction_profile: ReductionProfileMode::CanonicalV1,
                numerics_profile: NumericsProfileMode::Existing,
                logit_observation_dir: None,
                first_heuristic_gemm_reductions: false,
                bit_equivalent_gemm_selection: false,
                d128_global_merge: false,
                owned_mlp_graph: false,
                fused_silu_multiply: false,
                merged_gate_up: false,
                publish_after_submit: false,
                startup_warmup: false,
                staged_step_uploads: false,
                fused_qkv_rope: false,
                fused_kv_write: false,
                prompt_attention_mma: false,
                dense_prompt_attention: false,
                d128_tensor_core_producer: false,
                native_attention_mode: None,
                attention_kv_chunk_tokens: None,
                fused_mlp_residual_norm: false,
                output_row_lm_head: false,
                greedy_fp32_ties: false,
                greedy_fp32_window_ulps: 0,
                decode_step_capture: false,
                owned_decode_graph: false,
                owned_decode_batch: 0,
                vllm_smol_p128_graph: false,
                max_weight_bytes: DEFAULT_MAX_WEIGHT_BYTES,
                shutdown_on_stdin: false,
                c02_runtime_config: None,
                c02_audit_dir: None,
                c02_shutdown_artifact: None,
            }))
        );

        for invalid in [
            "",
            "0,7",
            "2,7",
            "1,2,2,7",
            "1,4,2,7",
            "1,2,4",
            "1,2,3,4,5,6,7,8,9,10,11",
            "1,,7",
        ] {
            assert!(
                parse_arguments(args(&[
                    "serve",
                    "--model",
                    "/a",
                    "--batch-token-budget",
                    "7",
                    "--batch-shape-policy",
                    "power-of-two",
                    "--batch-shape-buckets",
                    invalid,
                ]))
                .is_err(),
                "invalid bucket list {invalid:?}"
            );
        }
        assert!(
            parse_arguments(args(&[
                "serve",
                "--model",
                "/a",
                "--batch-token-budget",
                "7",
                "--batch-shape-policy",
                "power-of-two",
                "--batch-shape-buckets",
                "1,7",
                "--batch-shape-buckets",
                "1,7",
            ]))
            .is_err()
        );
    }

    #[test]
    fn reduction_profile_values_and_duplicates_fail_closed() {
        assert!(
            parse_arguments(args(&[
                "serve",
                "--model",
                "/a",
                "--reduction-profile",
                "unknown",
            ]))
            .is_err()
        );
        assert!(
            parse_arguments(args(&[
                "serve",
                "--model",
                "/a",
                "--reduction-profile",
                "canonical-v1",
                "--reduction-profile",
                "canonical-v1",
            ]))
            .is_err()
        );
    }

    #[test]
    fn projection_bias_backend_cli_is_explicit_eager_and_fail_closed() {
        let CliCommand::Serve(default) =
            parse_arguments(args(&["serve", "--model", "/qwen25-3b"])).expect("default serve")
        else {
            panic!("serve")
        };
        assert_eq!(
            default.projection_bias_backend,
            ProjectionBiasBackendMode::StrictStagedV1
        );
        assert_eq!(default.projection_bias_backend.cli_id(), "strict-staged-v1");

        let CliCommand::Serve(candidate) = parse_arguments(args(&[
            "serve",
            "--model",
            "/qwen25-3b",
            "--projection-bias-backend",
            "cublaslt-bias-epilogue-experimental-v1",
        ]))
        .expect("explicit fused candidate") else {
            panic!("serve")
        };
        assert_eq!(
            candidate.projection_bias_backend,
            ProjectionBiasBackendMode::CublasLtBiasEpilogueExperimentalV1
        );
        assert_eq!(
            candidate.projection_bias_backend.cli_id(),
            "cublaslt-bias-epilogue-experimental-v1"
        );
        assert_eq!(
            candidate.execution_graph_policy,
            riley_runtime::llama::ExecutionGraphPolicy::Disabled
        );
        assert_eq!(
            candidate.reduction_profile,
            ReductionProfileMode::CanonicalV1
        );

        for arguments in [
            vec![
                "serve",
                "--model",
                "/qwen25-3b",
                "--projection-bias-backend",
                "unknown",
            ],
            vec![
                "serve",
                "--model",
                "/qwen25-3b",
                "--projection-bias-backend",
                "strict-staged-v1",
                "--projection-bias-backend",
                "cublaslt-bias-epilogue-experimental-v1",
            ],
            vec![
                "serve",
                "--model",
                "/qwen25-3b",
                "--projection-bias-backend",
                "cublaslt-bias-epilogue-experimental-v1",
                "--execution-graph-policy",
                "auto",
            ],
            vec![
                "serve",
                "--model",
                "/qwen25-3b",
                "--projection-bias-backend",
                "cublaslt-bias-epilogue-experimental-v1",
                "--reduction-profile",
                "fixed-contiguous-37-balanced-v1",
            ],
            vec![
                "serve",
                "--model",
                "/qwen25-3b",
                "--projection-bias-backend",
                "cublaslt-bias-epilogue-experimental-v1",
                "--c02-candidate-id",
                "riley-1.2.3-rc4",
                "--c02-configuration-profile",
                "stable-default",
                "--c02-startup-artifact",
                "/tmp/riley-c02-startup.json",
            ],
        ] {
            assert!(
                parse_arguments(arguments.into_iter().map(OsString::from)).is_err(),
                "candidate combination must fail closed"
            );
        }
    }

    #[test]
    fn owned_decode_graph_requires_exact_iteration_profile() {
        let base = [
            "serve",
            "--model",
            "/qwen25-3b",
            "--owned-decode-graph",
            "segments-v1",
        ];
        assert!(parse_arguments(args(&base)).is_err());
        let mut exact = base.to_vec();
        exact.extend(["--numerics-profile", "owned-hf-eager-bf16-v1"]);
        assert!(parse_arguments(args(&exact)).is_err());
        exact.extend(["--execution-completion", "iteration-batch"]);
        // The numerical profile is available only in builds that include
        // its CUDA implementation; CPU-only parser tests must reject it.
        assert_eq!(
            parse_arguments(args(&exact)).is_ok(),
            cfg!(feature = "owned-hf-eager")
        );
    }

    #[test]
    fn materialized_bf16_reference_cli_requires_eager_canonical_and_rejects_native_overrides() {
        let base = [
            "serve",
            "--model",
            "/qwen17",
            "--decode-attention-backend",
            "materialized-bf16-reference-d128",
            "--batch-token-budget",
            "32",
        ];
        let CliCommand::Serve(options) = parse_arguments(args(&base)).expect("explicit reference")
        else {
            panic!("serve")
        };
        assert_eq!(
            options.decode_attention_backend,
            DecodeAttentionBackendMode::MaterializedBf16ReferenceD128
        );
        assert_eq!(options.prefill_chunk_tokens, 32);
        for extra in [
            ["--decode-step-graph", "capture-v1"],
            ["--decode-attention-merge", "global-max-v1"],
        ] {
            let mut input = base.to_vec();
            input.extend(extra);
            assert!(parse_arguments(args(&input)).is_err());
        }
    }

    #[test]
    fn prefill_burst_percent_scales_with_active_sequences() {
        let burst = |active: &str, extra: &[&str]| {
            let mut argv = vec![
                "serve",
                "--model",
                "/qwen25-3b",
                "--max-active-sequences",
                active,
                "--batch-token-budget",
                "512",
                "--prefill-chunk-tokens",
                "512",
                "--prefill-burst-steady-budget",
                "256",
            ];
            argv.extend_from_slice(extra);
            parse_arguments(args(&argv))
        };
        for (active, rows) in [("32", 10), ("16", 5), ("8", 3), ("1", 1)] {
            let CliCommand::Serve(options) =
                burst(active, &["--prefill-burst-max-decode-percent", "31"]).unwrap()
            else {
                panic!("serve expected");
            };
            assert_eq!(options.prefill_burst.unwrap().max_decode_rows, rows);
        }
        assert!(burst("8", &["--prefill-burst-max-decode-percent", "0"]).is_err());
        assert!(burst("8", &["--prefill-burst-max-decode-percent", "101"]).is_err());
        assert!(
            burst(
                "8",
                &[
                    "--prefill-burst-max-decode-percent",
                    "31",
                    "--prefill-burst-max-decode-rows",
                    "3"
                ]
            )
            .is_err()
        );
        let CliCommand::Serve(options) =
            burst("8", &["--prefill-burst-min-prompt-tokens", "512"]).unwrap()
        else {
            panic!("serve expected");
        };
        assert_eq!(options.prefill_burst.unwrap().min_prompt_tokens, 512);
        assert!(
            parse_arguments(args(&[
                "serve",
                "--model",
                "/m",
                "--prefill-burst-min-prompt-tokens",
                "512",
            ]))
            .is_err()
        );
    }

    #[test]
    // Keep the complete cold option-validation/receipt mapping visible.
    #[allow(clippy::too_many_lines)]
    fn native_d128_two_stage_cli_is_explicit_eager_and_fail_closed() {
        let CliCommand::Serve(options) = parse_arguments(args(&[
            "serve",
            "--model",
            "/qwen25-3b",
            "--decode-attention-backend",
            "native-bf16-paged-split-gqa-d128-two-stage",
            "--batch-token-budget",
            "32",
        ]))
        .expect("explicit native D128 backend") else {
            panic!("serve")
        };
        assert_eq!(
            options.decode_attention_backend,
            DecodeAttentionBackendMode::NativeBf16PagedSplitGqaD128TwoStage
        );
        assert_eq!(
            options.decode_attention_backend.cli_id(),
            "native-bf16-paged-split-gqa-d128-two-stage"
        );
        assert_eq!(
            options.execution_graph_policy,
            riley_runtime::llama::ExecutionGraphPolicy::Disabled
        );
        assert_eq!(options.reduction_profile, ReductionProfileMode::CanonicalV1);
        assert_eq!(options.batch_token_budget, 32);
        assert_eq!(options.prefill_chunk_tokens, 32);
        assert_eq!(options.max_weight_bytes, 8 * 1_024 * 1_024 * 1_024);
        assert!(native_bf16_paged_split_gqa_d128_two_stage_context_supported(32_768));
        assert!(!native_bf16_paged_split_gqa_d128_two_stage_context_supported(32_769));
        // The default 512-token budget is within the dense-row bound; the
        // runtime owner then bounds budget x sequence tokens.
        assert!(
            parse_arguments(args(&[
                "serve",
                "--model",
                "/qwen25-3b",
                "--decode-attention-backend",
                "native-bf16-paged-split-gqa-d128-two-stage",
            ]))
            .is_ok()
        );
        assert!(
            parse_arguments(args(&[
                "serve",
                "--model",
                "/qwen25-3b",
                "--decode-attention-backend",
                "native-bf16-paged-split-gqa-d128-two-stage",
                "--batch-token-budget",
                "32",
                "--max-active-sequences",
                "33",
            ]))
            .is_err()
        );
        assert!(
            parse_arguments(args(&[
                "serve",
                "--model",
                "/qwen25-3b",
                "--decode-attention-backend",
                "native-bf16-paged-split-gqa-d128-two-stage",
                "--batch-token-budget",
                "1025",
                "--prefill-chunk-tokens",
                "1025",
            ]))
            .is_err()
        );
        assert!(
            parse_arguments(args(&[
                "serve",
                "--model",
                "/qwen25-3b",
                "--decode-attention-backend",
                "native-bf16-paged-split-gqa-d128-two-stage",
                "--batch-token-budget",
                "32",
                "--prefill-chunk-tokens",
                "33",
            ]))
            .is_err()
        );
        assert!(
            parse_arguments(args(&[
                "serve",
                "--model",
                "/qwen25-3b",
                "--decode-attention-backend",
                "unknown",
            ]))
            .is_err()
        );
        assert!(
            parse_arguments(args(&[
                "serve",
                "--model",
                "/qwen25-3b",
                "--decode-attention-backend",
                "native-bf16-paged-split-gqa-d128-two-stage",
                "--decode-attention-backend",
                "existing",
            ]))
            .is_err()
        );
        assert!(
            parse_arguments(args(&[
                "serve",
                "--model",
                "/qwen25-3b",
                "--decode-attention-backend",
                "native-bf16-paged-split-gqa-d128-two-stage",
                "--execution-graph-policy",
                "auto",
            ]))
            .is_err()
        );
        assert!(
            parse_arguments(args(&[
                "serve",
                "--model",
                "/qwen25-3b",
                "--decode-attention-backend",
                "native-bf16-paged-split-gqa-d128-two-stage",
                "--reduction-profile",
                "fixed-contiguous-37-balanced-v1",
            ]))
            .is_err()
        );
    }

    #[test]
    fn native_d128_two_stage_receipt_pins_geometry_and_no_fallback() {
        assert!(native_bf16_paged_split_gqa_d128_two_stage_geometry_supported(16, 2, 128, 16));
        assert!(native_bf16_paged_split_gqa_d128_two_stage_geometry_supported(9, 3, 64, 16));
        assert!(!native_bf16_paged_split_gqa_d128_two_stage_geometry_supported(9, 3, 96, 16));
        assert!(!native_bf16_paged_split_gqa_d128_two_stage_geometry_supported(16, 2, 128, 32));
        assert!(native_bf16_paged_split_gqa_d128_two_stage_geometry_supported(12, 2, 128, 16));
        assert!(native_bf16_paged_split_gqa_d128_two_stage_geometry_supported(28, 4, 128, 16));
        assert!(!native_bf16_paged_split_gqa_d128_two_stage_geometry_supported(18, 2, 128, 16));
        let receipt = native_bf16_paged_split_gqa_d128_two_stage_startup_receipt(
            NATIVE_BF16_PAGED_SPLIT_GQA_D128_TWO_STAGE_RAGGED_BACKEND_ID,
            16,
            2,
            128,
        )
        .expect("native ragged backend receipt");
        assert_eq!(
            receipt,
            "RILEY_DECODE_ATTENTION requested_backend=native-bf16-paged-split-gqa-d128-two-stage resolved_ragged_backend=riley.cuda.ragged-paged-attention.native-bf16-paged-split-gqa.qwen2.5-3b.d128.qh16.kvh2.block16.transition-v2 fallback_reason=none query_heads=16 key_value_heads=2 head_size=128 page_size=16 graph=false"
        );
        assert!(
            native_bf16_paged_split_gqa_d128_two_stage_startup_receipt(
                "riley.cuda.ragged-paged-attention.legacy-d64-v1",
                16,
                2,
                128,
            )
            .is_err()
        );
    }

    #[test]
    fn projection_bias_receipt_binds_the_prepared_backend_without_fallback() {
        assert_eq!(
            projection_bias_backend_startup_receipt(
                ProjectionBiasBackendMode::StrictStagedV1,
                "strict-staged-v1",
            )
            .expect("strict selection"),
            "RILEY_PROJECTION_BIAS requested_backend=strict-staged-v1 resolved_backend=strict-staged-v1 fallback_reason=none"
        );
        assert_eq!(
            projection_bias_backend_startup_receipt(
                ProjectionBiasBackendMode::CublasLtBiasEpilogueExperimentalV1,
                "cublaslt-bias-epilogue-experimental-v1",
            )
            .expect("fused selection"),
            "RILEY_PROJECTION_BIAS requested_backend=cublaslt-bias-epilogue-experimental-v1 resolved_backend=cublaslt-bias-epilogue-experimental-v1 fallback_reason=none"
        );
        assert!(
            projection_bias_backend_startup_receipt(
                ProjectionBiasBackendMode::CublasLtBiasEpilogueExperimentalV1,
                "strict-staged-v1",
            )
            .is_err()
        );
    }

    #[test]
    fn fused_residual_norm_requires_explicit_per_operation_completion() {
        assert!(
            parse_arguments(args(&[
                "serve",
                "--model",
                "/a",
                "--residual-rmsnorm",
                "fused",
            ]))
            .is_err()
        );
        assert_eq!(
            parse_arguments(args(&[
                "serve",
                "--model",
                "/a",
                "--residual-rmsnorm",
                "fused",
                "--execution-completion",
                "per-operation",
            ])),
            Ok(CliCommand::Serve(ServeOptions {
                model_path: PathBuf::from("/a"),
                model_id: None,
                bind_address: "127.0.0.1:8080".to_owned(),
                device_ordinal: 0,
                tensor_parallel_devices: Vec::new(),
                max_active_sequences: 8,
                max_waiting_requests: 64,
                admission_timeout_ms: 30_000,
                request_timeout_ms: None,
                http_workers: None,
                max_sequence_tokens: None,
                max_output_tokens: None,
                batch_token_budget: 512,
                prefill_chunk_tokens: 512,
                prefill_plateau: None,
                prefill_coalescing: None,
                prefill_burst: None,
                step_time_target: None,
                prefill_shortest_first: false,
                admission_lookahead: 0,
                prefix_wait_inflight: false,
                physical_kv_blocks: None,
                prefix_cache_blocks: None,
                api_key_env: None,
                residual_rmsnorm: ResidualRmsNormMode::Fused,
                execution_completion: ExecutionCompletionMode::PerOperation,
                batch_shape_policy: BatchShapePolicyMode::FixedMaximum,
                batch_shape_buckets: None,
                metadata_transport: MetadataTransportMode::Synchronous,
                execution_graph_policy: riley_runtime::llama::ExecutionGraphPolicy::Disabled,
                projection_bias_backend: ProjectionBiasBackendMode::StrictStagedV1,
                decode_attention_backend: DecodeAttentionBackendMode::Existing,
                sampling_backend: SamplingBackendMode::Cpu,
                reduction_profile: ReductionProfileMode::CanonicalV1,
                numerics_profile: NumericsProfileMode::Existing,
                logit_observation_dir: None,
                first_heuristic_gemm_reductions: false,
                bit_equivalent_gemm_selection: false,
                d128_global_merge: false,
                owned_mlp_graph: false,
                fused_silu_multiply: false,
                merged_gate_up: false,
                publish_after_submit: false,
                startup_warmup: false,
                staged_step_uploads: false,
                fused_qkv_rope: false,
                fused_kv_write: false,
                prompt_attention_mma: false,
                dense_prompt_attention: false,
                d128_tensor_core_producer: false,
                native_attention_mode: None,
                attention_kv_chunk_tokens: None,
                fused_mlp_residual_norm: false,
                output_row_lm_head: false,
                greedy_fp32_ties: false,
                greedy_fp32_window_ulps: 0,
                decode_step_capture: false,
                owned_decode_graph: false,
                owned_decode_batch: 0,
                vllm_smol_p128_graph: false,
                max_weight_bytes: DEFAULT_MAX_WEIGHT_BYTES,
                shutdown_on_stdin: false,
                c02_runtime_config: None,
                c02_audit_dir: None,
                c02_shutdown_artifact: None,
            }))
        );
        assert!(
            parse_arguments(args(&[
                "serve",
                "--model",
                "/a",
                "--execution-completion",
                "per-operation",
                "--metadata-transport",
                "packed-async",
            ]))
            .is_err()
        );
    }

    #[test]
    fn fixed37_profile_rejects_an_advertised_context_above_its_ragged_limit() {
        validate_reduction_profile_context(
            ReductionProfileMode::FixedContiguous37BalancedV1,
            FIXED37_MAX_SEQUENCE_TOKENS,
        )
        .expect("the exact fixed37 boundary is supported");
        assert!(
            validate_reduction_profile_context(
                ReductionProfileMode::FixedContiguous37BalancedV1,
                FIXED37_MAX_SEQUENCE_TOKENS + 1,
            )
            .is_err()
        );
        validate_reduction_profile_context(
            ReductionProfileMode::CanonicalV1,
            FIXED37_MAX_SEQUENCE_TOKENS + 1,
        )
        .expect("canonical profile retains the model context bound");
    }

    #[cfg(unix)]
    #[test]
    fn shutdown_metrics_path_is_absolute_and_create_only() {
        use std::sync::atomic::{AtomicU64, Ordering};

        static NEXT_PATH: AtomicU64 = AtomicU64::new(0);
        assert_eq!(validate_shutdown_metrics_path(None), Ok(None));
        assert!(validate_shutdown_metrics_path(Some(OsString::new())).is_err());
        assert!(validate_shutdown_metrics_path(Some(OsString::from("relative.json"))).is_err());

        let path = std::env::temp_dir().join(format!(
            "riley-shutdown-metrics-{}-{}",
            std::process::id(),
            NEXT_PATH.fetch_add(1, Ordering::AcqRel)
        ));
        assert_eq!(
            validate_shutdown_metrics_path(Some(path.clone().into_os_string())),
            Ok(Some(path.clone()))
        );
        let snapshot = riley_server::service::OperationalMetricsSnapshot::default();
        write_shutdown_metrics(&path, &snapshot).expect("create shutdown metrics");
        assert!(write_shutdown_metrics(&path, &snapshot).is_err());
        let encoded = std::fs::read(&path).expect("read shutdown metrics");
        let decoded: serde_json::Value =
            serde_json::from_slice(&encoded).expect("decode shutdown metrics");
        assert_eq!(decoded["active_requests"], 0);
        assert_eq!(decoded["counters"]["dropped_observations"], 0);
        assert!(decoded["counters"].get("dropped_samples").is_none());
        std::fs::remove_file(&path).expect("remove exact test artifact");
    }
}

#[cfg(test)]
mod graph_policy_cli_tests {
    use super::*;
    #[test]
    fn graph_policy_is_explicit_and_closed() {
        for (value, expected) in [
            (
                "disabled",
                riley_runtime::llama::ExecutionGraphPolicy::Disabled,
            ),
            ("auto", riley_runtime::llama::ExecutionGraphPolicy::Auto),
            (
                "require",
                riley_runtime::llama::ExecutionGraphPolicy::Require,
            ),
        ] {
            let command = parse_arguments(
                [
                    "serve",
                    "--model",
                    "/tmp/model",
                    "--execution-graph-policy",
                    value,
                ]
                .map(OsString::from),
            )
            .expect("policy");
            let CliCommand::Serve(options) = command else {
                panic!("serve")
            };
            assert_eq!(options.execution_graph_policy, expected);
        }
        assert!(
            parse_arguments(
                [
                    "serve",
                    "--model",
                    "/tmp/model",
                    "--execution-graph-policy",
                    "yes"
                ]
                .map(OsString::from)
            )
            .is_err()
        );
    }
}

#[cfg(test)]
mod graph_numerics_cli_tests {
    use super::*;
    #[test]
    fn numerical_profile_requires_explicit_required_graph() {
        for policy in ["auto", "disabled"] {
            assert!(
                parse_arguments(
                    [
                        "serve",
                        "--model",
                        "/tmp/model",
                        "--graph-numerics",
                        "vllm-smol-p128-v1",
                        "--execution-graph-policy",
                        policy
                    ]
                    .map(OsString::from)
                )
                .is_err()
            );
        }
        let CliCommand::Serve(options) = parse_arguments(
            [
                "serve",
                "--model",
                "/tmp/model",
                "--graph-numerics",
                "vllm-smol-p128-v1",
                "--execution-graph-policy",
                "require",
            ]
            .map(OsString::from),
        )
        .expect("explicit profile") else {
            panic!("serve")
        };
        assert!(options.vllm_smol_p128_graph);
        let CliCommand::Serve(default) =
            parse_arguments(["serve", "--model", "/tmp/model"].map(OsString::from))
                .expect("default")
        else {
            panic!("serve")
        };
        assert!(!default.vllm_smol_p128_graph);
        assert!(
            parse_arguments(
                [
                    "serve",
                    "--model",
                    "/tmp/model",
                    "--graph-numerics",
                    "unknown"
                ]
                .map(OsString::from)
            )
            .is_err()
        );
        assert!(
            parse_arguments(
                [
                    "serve",
                    "--model",
                    "/tmp/model",
                    "--graph-numerics",
                    "existing",
                    "--graph-numerics",
                    "existing"
                ]
                .map(OsString::from)
            )
            .is_err()
        );
    }
}

#[cfg(test)]
mod owned_hf_cli_tests {
    use super::*;
    fn base(extra: &[&str]) -> Result<CliCommand, String> {
        let mut a = vec![
            "serve",
            "--model",
            "/models/fixture",
            "--numerics-profile",
            "owned-hf-eager-bf16-v1",
        ];
        a.extend_from_slice(extra);
        parse_arguments(a.into_iter().map(OsString::from))
    }
    #[test]
    #[cfg(feature = "owned-hf-eager")]
    fn native_kv_sm80_cli_is_explicit_and_bounded() {
        assert!(base(&["--owned-decode-batch", "native-kv-sm80-v3"]).is_err());
        let CliCommand::Serve(o) = base(&[
            "--owned-decode-batch",
            "native-kv-sm80-v3",
            "--execution-completion",
            "iteration-batch",
            "--max-active-sequences",
            "32",
        ])
        .unwrap() else {
            panic!("serve")
        };
        assert_eq!(o.owned_decode_batch, 8);
        assert!(
            base(&[
                "--owned-decode-batch",
                "native-kv-sm80-v3",
                "--execution-completion",
                "iteration-batch",
                "--max-active-sequences",
                "33"
            ])
            .is_err()
        );
    }
    #[test]
    #[cfg(feature = "owned-hf-eager")]
    fn native_attention_sm80_cli_is_explicit_and_bounded() {
        assert!(base(&["--owned-decode-batch", "native-attention-sm80-v4"]).is_err());
        let CliCommand::Serve(o) = base(&[
            "--owned-decode-batch",
            "native-attention-sm80-v4",
            "--execution-completion",
            "iteration-batch",
            "--max-active-sequences",
            "32",
        ])
        .unwrap() else {
            panic!("serve")
        };
        assert_eq!(o.owned_decode_batch, 9);
        assert!(
            base(&[
                "--owned-decode-batch",
                "native-attention-sm80-v4",
                "--execution-completion",
                "iteration-batch",
                "--max-active-sequences",
                "33"
            ])
            .is_err()
        );
    }
    #[test]
    #[cfg(feature = "owned-hf-eager")]
    fn native_prefill_sm80_cli_is_explicit_and_bounded() {
        assert!(base(&["--owned-decode-batch", "native-prefill-sm80-v5"]).is_err());
        let CliCommand::Serve(o) = base(&[
            "--owned-decode-batch",
            "native-prefill-sm80-v5",
            "--execution-completion",
            "iteration-batch",
            "--max-active-sequences",
            "32",
        ])
        .unwrap() else {
            panic!("serve")
        };
        assert_eq!(o.owned_decode_batch, 10);
        assert!(
            base(&[
                "--owned-decode-batch",
                "native-prefill-sm80-v5",
                "--execution-completion",
                "iteration-batch",
                "--max-active-sequences",
                "33"
            ])
            .is_err()
        );
    }
    #[test]
    #[cfg(feature = "owned-hf-eager")]
    fn bounded_sm80_gateup_cli_is_explicit_and_bounded() {
        assert!(base(&["--owned-decode-batch", "bounded-gateup-sm80-v1"]).is_err());
        let CliCommand::Serve(o) = base(&[
            "--owned-decode-batch",
            "bounded-gateup-sm80-v1",
            "--execution-completion",
            "iteration-batch",
            "--max-active-sequences",
            "32",
        ])
        .unwrap() else {
            panic!("serve")
        };
        assert_eq!(o.owned_decode_batch, 6);
        assert!(
            base(&[
                "--owned-decode-batch",
                "bounded-gateup-sm80-v1",
                "--execution-completion",
                "iteration-batch",
                "--max-active-sequences",
                "33"
            ])
            .is_err()
        );
    }
    #[test]
    #[cfg(feature = "owned-hf-eager")]
    fn owned_mlp_graph_cli_requires_reviewed_launch_configuration() {
        assert!(base(&["--owned-mlp-graph", "pure-decode-v1"]).is_err());
        assert!(
            base(&[
                "--owned-mlp-graph",
                "pure-decode-v1",
                "--execution-completion",
                "iteration-batch"
            ])
            .is_err()
        );
        let CliCommand::Serve(o) = base(&[
            "--owned-mlp-graph",
            "pure-decode-v1",
            "--execution-completion",
            "iteration-batch",
            "--mlp-activation",
            "fused-silu-multiply-v1",
        ])
        .unwrap() else {
            panic!("serve")
        };
        assert!(o.owned_mlp_graph);
    }
    #[test]
    fn owned_hf_cli_has_explicit_completion_and_rejects_arithmetic_overrides() {
        if cfg!(feature = "owned-hf-eager") {
            let CliCommand::Serve(o) = base(&[
                "--batch-token-budget",
                "8192",
                "--max-sequence-tokens",
                "8704",
            ])
            .unwrap() else {
                panic!("serve")
            };
            assert_eq!(o.numerics_profile, NumericsProfileMode::OwnedHfEagerBf16V1);
            assert_eq!(
                o.decode_attention_backend,
                DecodeAttentionBackendMode::OwnedHfEagerBf16V1
            );
            assert_eq!(
                o.execution_completion,
                ExecutionCompletionMode::PerOperation
            );
            assert_eq!(o.batch_shape_policy, BatchShapePolicyMode::PowerOfTwo);
            let CliCommand::Serve(batched) =
                base(&["--execution-completion", "iteration-batch"]).unwrap()
            else {
                panic!("serve")
            };
            assert_eq!(
                batched.execution_completion,
                ExecutionCompletionMode::IterationBatch
            );
            let CliCommand::Serve(fused) =
                base(&["--mlp-activation", "fused-silu-multiply-v1"]).unwrap()
            else {
                panic!("serve")
            };
            assert!(fused.fused_silu_multiply);
        } else {
            assert!(base(&[]).unwrap_err().contains("owned-hf-eager"));
        }
        for bad in [
            &["--batch-token-budget", "8193"][..],
            &["--max-sequence-tokens", "9217"],
            &["--execution-graph-policy", "require"],
            &[
                "--decode-attention-backend",
                "materialized-bf16-reference-d128",
            ],
            &["--residual-rmsnorm", "fused"],
        ] {
            assert!(base(bad).is_err(), "accepted {bad:?}");
        }
    }
}

#[cfg(test)]
mod native_profile_cli_tests {
    use super::*;
    fn parse(extra: &[&str]) -> Result<CliCommand, String> {
        let mut a = vec![
            "serve",
            "--model",
            "/models/fixture",
            "--inference-profile",
            "native-bf16-v1",
        ];
        a.extend_from_slice(extra);
        parse_arguments(a.into_iter().map(OsString::from))
    }
    #[test]
    fn prefix_32k_profile_reproduces_the_measured_configuration_and_allows_overrides() {
        let named = [
            "serve",
            "--model",
            "/m",
            "--inference-profile",
            "native-bf16-prefix-32k-v1",
        ];
        let measured = [
            "serve",
            "--model",
            "/m",
            "--inference-profile",
            "native-bf16-varlen-v1",
            "--native-attention-mode",
            "page-v1",
            "--max-sequence-tokens",
            "32768",
            "--max-output-tokens",
            "2048",
            "--max-active-sequences",
            "8",
            "--kv-blocks",
            "4096",
            "--prefix-cache-blocks",
            "2048",
            "--batch-token-budget",
            "256",
            "--prefill-chunk-tokens",
            "256",
        ];
        assert_eq!(
            parse_arguments(named.map(OsString::from)).unwrap(),
            parse_arguments(measured.map(OsString::from)).unwrap()
        );
        let args = named
            .into_iter()
            .chain(["--prefix-cache-blocks", "1536"])
            .map(OsString::from);
        let CliCommand::Serve(options) = parse_arguments(args).unwrap() else {
            panic!("expected serve")
        };
        assert_eq!(options.prefix_cache_blocks, Some(1536));
    }

    #[test]
    fn prefix_32k_tile_profile_is_the_32k_profile_with_fixed_tile_attention() {
        let named = [
            "serve",
            "--model",
            "/m",
            "--inference-profile",
            "native-bf16-prefix-32k-tile-v1",
        ];
        let explicit = [
            "serve",
            "--model",
            "/m",
            "--inference-profile",
            "native-bf16-prefix-32k-v1",
            "--native-attention-mode",
            "fixed-tile-unsplit-v1",
        ];
        assert_eq!(
            parse_arguments(named.map(OsString::from)).unwrap(),
            parse_arguments(explicit.map(OsString::from)).unwrap()
        );
    }

    #[test]
    fn prefill_order_and_admission_lookahead_parse_and_default_off() {
        let CliCommand::Serve(default) = parse(&[]).unwrap() else {
            panic!("serve")
        };
        assert!(!default.prefill_shortest_first);
        assert_eq!(default.admission_lookahead, 0);
        let CliCommand::Serve(set) = parse(&[
            "--prefill-order",
            "shortest-first-v1",
            "--admission-lookahead",
            "4",
        ])
        .unwrap() else {
            panic!("serve")
        };
        assert!(set.prefill_shortest_first);
        assert_eq!(set.admission_lookahead, 4);
        assert!(parse(&["--prefill-order", "random"]).is_err());
        assert!(!default.prefix_wait_inflight);
        let CliCommand::Serve(wait) = parse(&["--prefix-cache-inflight", "wait-v1"]).unwrap()
        else {
            panic!("serve")
        };
        assert!(wait.prefix_wait_inflight);
        let CliCommand::Serve(cached) = parse(&["--prefix-cache-blocks", "64"]).unwrap() else {
            panic!("serve")
        };
        assert!(
            cached.prefix_wait_inflight,
            "the prefix cache waits by default"
        );
        let CliCommand::Serve(computed) = parse(&[
            "--prefix-cache-blocks",
            "64",
            "--prefix-cache-inflight",
            "compute",
        ])
        .unwrap() else {
            panic!("serve")
        };
        assert!(!computed.prefix_wait_inflight);
        assert!(parse(&["--prefix-cache-inflight", "maybe"]).is_err());
    }

    #[test]
    fn fixed_tile_geometry_follows_the_measured_bounds() {
        assert!(fixed_tile_geometry_supported(Some(8192), 2048, 32));
        assert!(!fixed_tile_geometry_supported(Some(8192), 4096, 32));
        assert!(!fixed_tile_geometry_supported(Some(8193), 1024, 32));
        assert!(fixed_tile_geometry_supported(Some(32_768), 256, 8));
        assert!(!fixed_tile_geometry_supported(Some(32_768), 512, 8));
        assert!(!fixed_tile_geometry_supported(Some(32_768), 256, 9));
        assert!(fixed_tile_geometry_supported(Some(131_072), 32, 2));
        assert!(!fixed_tile_geometry_supported(Some(131_073), 32, 2));
        assert!(!fixed_tile_geometry_supported(None, 256, 8));
        assert!(fixed_tile_geometry_supported(Some(1024), 2048, 8));
    }

    #[test]
    fn native_profile_selects_the_measured_route_and_keeps_default_launch_unchanged() {
        let CliCommand::Serve(p) = parse(&[]).unwrap() else {
            panic!("serve")
        };
        assert_eq!(p.max_sequence_tokens, Some(1024));
        assert_eq!(p.batch_token_budget, 256);
        assert_eq!(p.prefill_chunk_tokens, 256);
        assert_eq!(
            p.decode_attention_backend,
            DecodeAttentionBackendMode::NativeBf16PagedSplitGqaD128TwoStage
        );
        assert_eq!(
            p.projection_bias_backend,
            ProjectionBiasBackendMode::MergedQkvStrictStagedV1
        );
        assert_eq!(p.sampling_backend, SamplingBackendMode::GpuGreedy);
        assert_eq!(p.native_attention_mode, Some(NativeAttentionMode::Page));
        assert!(
            p.dense_prompt_attention
                && p.publish_after_submit
                && p.startup_warmup
                && p.staged_step_uploads
        );
        assert!(
            p.decode_step_capture
                && p.fused_silu_multiply
                && p.merged_gate_up
                && p.fused_qkv_rope
                && p.fused_kv_write
                && p.fused_mlp_residual_norm
                && p.bit_equivalent_gemm_selection
        );
        let CliCommand::Serve(d) =
            parse_arguments(["serve", "--model", "/models/fixture"].map(OsString::from)).unwrap()
        else {
            panic!("serve")
        };
        assert_eq!(d.batch_token_budget, 512);
        assert!(!d.merged_gate_up);
        assert!(!d.decode_step_capture);
    }
    #[test]
    fn explicit_overrides_still_require_consistent_execution_options() {
        let CliCommand::Serve(p) =
            parse(&["--max-sequence-tokens", "512", "--sampling-backend", "cpu"]).unwrap()
        else {
            panic!("serve")
        };
        assert_eq!(p.max_sequence_tokens, Some(512));
        assert_eq!(p.sampling_backend, SamplingBackendMode::Cpu);
        assert!(parse(&["--metadata-transport", "packed-async"]).is_err());
        assert!(parse(&["--numerics-profile", "owned-hf-eager-bf16-v1"]).is_err());
    }
    #[test]
    fn models_with_two_kv_heads_split_generated_rows_at_half_length() {
        assert_eq!(attention_kv_chunks(None, 1), (512, Some(256)));
        assert_eq!(attention_kv_chunks(None, 2), (512, Some(256)));
        assert_eq!(attention_kv_chunks(None, 4), (512, None));
        assert_eq!(attention_kv_chunks(None, 8), (512, None));
        assert_eq!(attention_kv_chunks(Some(1024), 2), (1024, None));
    }
    #[test]
    fn varlen_profile_selects_explicit_attention_and_bounds_qualification_scope() {
        let profile = |extra: &[&str]| {
            let mut argv = vec![
                "serve",
                "--model",
                "/models/fixture",
                "--inference-profile",
                "native-bf16-varlen-v1",
            ];
            argv.extend_from_slice(extra);
            parse_arguments(argv.into_iter().map(OsString::from))
        };
        let CliCommand::Serve(options) = profile(&[]).unwrap() else {
            panic!("serve")
        };
        assert_eq!(
            options.native_attention_mode,
            Some(NativeAttentionMode::FixedTileUnsplit)
        );
        for extra in [
            // Past 8K only the measured long-context geometries are accepted.
            &["--max-sequence-tokens", "32769"][..],
            &[
                "--max-sequence-tokens",
                "8193",
                "--max-active-sequences",
                "9",
            ],
            &["--max-active-sequences", "33"],
            &[
                "--batch-token-budget",
                "4096",
                "--batch-shape-buckets",
                "1,2,4,8,16,32,64,128,256,512,1024,2048,4096",
            ],
        ] {
            assert!(
                profile(extra)
                    .unwrap_err()
                    .contains("fixed-tile-unsplit-v1")
            );
        }
        let CliCommand::Serve(page) = profile(&[
            "--native-attention-mode",
            "page-v1",
            "--max-sequence-tokens",
            "2048",
        ])
        .unwrap() else {
            panic!("serve")
        };
        assert_eq!(page.native_attention_mode, Some(NativeAttentionMode::Page));
        assert!(profile(&["--native-attention-mode", "unknown"]).is_err());
        assert!(
            profile(&[
                "--native-attention-mode",
                "page-v1",
                "--native-attention-mode",
                "page-v1"
            ])
            .is_err()
        );
        assert!(
            parse_arguments(
                [
                    "serve",
                    "--model",
                    "/a",
                    "--native-attention-mode",
                    "fixed-tile-unsplit-v1"
                ]
                .map(OsString::from)
            )
            .is_err()
        );
    }
}
