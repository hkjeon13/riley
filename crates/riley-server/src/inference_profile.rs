//! Expand opt-in serving profiles before normal option validation.
use std::{collections::BTreeSet, ffi::OsString};

/// Defaults of the measured native BF16 route. Explicit options take priority;
/// the ordinary parser and model capability checks still validate the result.
const NATIVE_BF16: &[(&str, &str)] = &[
    ("--max-sequence-tokens", "1024"),
    ("--batch-token-budget", "256"),
    ("--prefill-chunk-tokens", "256"),
    ("--gemm-reduction-policy", "first-heuristic-split-k-v1"),
    (
        "--decode-attention-backend",
        "native-bf16-paged-split-gqa-d128-two-stage",
    ),
    ("--execution-graph-policy", "disabled"),
    ("--reduction-profile", "canonical-v1"),
    ("--projection-bias-backend", "merged-qkv-strict-staged-v1"),
    ("--batch-shape-policy", "power-of-two"),
    ("--execution-completion", "iteration-batch"),
    ("--metadata-transport", "synchronous"),
    ("--residual-rmsnorm", "fused"),
    (
        "--batch-shape-buckets",
        "1,2,4,8,16,24,32,48,64,80,96,112,128,144,160,176,192,208,224,240,256",
    ),
    ("--decode-attention-merge", "global-max-v1"),
    ("--decode-step-graph", "capture-v1"),
    ("--mlp-activation", "fused-silu-multiply-v1"),
    ("--mlp-projection", "merged-gate-up-v1"),
    ("--query-key-rope", "fused-split-v1"),
    ("--gemm-algorithm-selection", "bit-equivalent-table-v1"),
    ("--mlp-residual-norm", "fused-next-norm-v1"),
    ("--lm-head-rows", "output-rows-v1"),
    ("--kv-cache-write", "fused-split-v1"),
    ("--decode-attention-producer", "tensor-core-v1"),
    ("--prefill-plateau-rows", "128,192"),
    ("--prefill-plateau-min-decode-rows", "6"),
    ("--sampling-backend", "gpu-greedy"),
    ("--event-publication", "after-submit-v1"),
    ("--startup-warmup", "step-shapes-v1"),
    ("--step-uploads", "staged-batch-v1"),
    ("--prompt-attention", "dense-v1"),
];

/// Step options of the fixed-tile profile on a long-context server (an
/// explicit `--max-sequence-tokens` above 1,024 and at most 8,192) when none
/// is given: steps of 1,024 rows while nothing decodes and of 512 while
/// requests decode, and prompts with fewer remaining tokens first. Measured
/// on an RTX 4090 against vLLM 0.27.1 (docs/latency-plan, decisions D6, D7).
/// Outputs do not change.
const LONG_CONTEXT_STEPS: &[(&str, &str)] = &[
    ("--batch-token-budget", "1024"),
    ("--prefill-chunk-tokens", "1024"),
    (
        "--batch-shape-buckets",
        "1,2,4,8,16,24,32,48,64,80,96,112,128,144,160,176,192,208,224,240,256,512,1024",
    ),
    ("--prefill-burst-steady-budget", "512"),
    ("--prefill-burst-max-decode-rows", "0"),
    ("--prefill-burst-min-prompt-tokens", "512"),
];

/// Options a caller sets to choose the step geometry themselves.
const STEP_OPTIONS: &[&str] = &[
    "--batch-token-budget",
    "--prefill-chunk-tokens",
    "--batch-shape-buckets",
    "--batch-shape-policy",
    "--prefill-burst-steady-budget",
    "--prefill-burst-max-decode-rows",
    "--prefill-burst-max-decode-percent",
    "--prefill-burst-min-prompt-tokens",
    "--prefill-plateau-rows",
];

const PREFIX_32K: &[(&str, &str)] = &[
    ("--max-sequence-tokens", "32768"),
    ("--max-active-sequences", "8"),
    ("--max-output-tokens", "2048"),
    ("--kv-blocks", "4096"),
    ("--prefix-cache-blocks", "2048"),
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Profile {
    Page,
    FixedTile,
    Prefix32k,
    /// The 32K configuration with fixed-tile attention instead of page.
    Prefix32kTile,
}

const PROFILE_ERROR: &str = "--inference-profile requires native-bf16-v1, native-bf16-varlen-v1, native-bf16-prefix-32k-v1 or native-bf16-prefix-32k-tile-v1";

pub(super) fn expand(
    arguments: impl IntoIterator<Item = OsString>,
) -> Result<Vec<OsString>, String> {
    let mut source = arguments.into_iter();
    let Some(command) = source.next() else {
        return Ok(Vec::new());
    };
    let mut result = vec![command.clone()];
    if command != "serve" {
        result.extend(source);
        return Ok(result);
    }
    let mut selected = None;
    let mut explicit = BTreeSet::new();
    while let Some(flag) = source.next() {
        if flag == "--inference-profile" {
            if selected.is_some() {
                return Err("--inference-profile may occur only once".into());
            }
            let value = source.next().ok_or(PROFILE_ERROR)?;
            selected = Some(match value.to_str() {
                Some("native-bf16-v1") => Profile::Page,
                Some("native-bf16-varlen-v1") => Profile::FixedTile,
                Some("native-bf16-prefix-32k-v1") => Profile::Prefix32k,
                Some("native-bf16-prefix-32k-tile-v1") => Profile::Prefix32kTile,
                _ => return Err(PROFILE_ERROR.into()),
            });
            continue;
        }
        if let Some(name) = flag.to_str() {
            explicit.insert(name.to_owned());
        }
        let no_value = matches!(flag.to_str(), Some("--shutdown-on-stdin" | "--help" | "-h"));
        result.push(flag);
        // Preserve values verbatim, including non-UTF8 paths and values that
        // happen to look like option names. Unknown/missing options remain
        // errors in the ordinary parser rather than being reinterpreted here.
        if !no_value {
            if let Some(value) = source.next() {
                result.push(value);
            }
        }
    }
    if let Some(profile) =
        selected.filter(|_| !explicit.contains("--help") && !explicit.contains("-h"))
    {
        let explicit_context = result
            .iter()
            .position(|flag| flag == "--max-sequence-tokens")
            .and_then(|at| result.get(at + 1))
            .and_then(|value| value.to_str())
            .and_then(|value| value.parse::<usize>().ok());
        let long_context = profile == Profile::FixedTile
            && explicit_context.is_some_and(|tokens| tokens > 1024 && tokens <= 8192)
            && !STEP_OPTIONS.iter().any(|flag| explicit.contains(*flag));
        let extra = if matches!(profile, Profile::Prefix32k | Profile::Prefix32kTile) {
            PREFIX_32K
        } else if long_context {
            LONG_CONTEXT_STEPS
        } else {
            &[]
        };
        if long_context && explicit.insert("--prefill-order".to_owned()) {
            result.extend([
                OsString::from("--prefill-order"),
                OsString::from("shortest-first-v1"),
            ]);
        }
        for &(flag, value) in extra.iter().chain(NATIVE_BF16) {
            if explicit.insert(flag.to_owned()) {
                result.extend([OsString::from(flag), OsString::from(value)]);
            }
        }
        if !explicit.contains("--native-attention-mode") {
            result.extend([
                OsString::from("--native-attention-mode"),
                OsString::from(
                    if matches!(profile, Profile::FixedTile | Profile::Prefix32kTile) {
                        "fixed-tile-unsplit-v1"
                    } else {
                        "page-v1"
                    },
                ),
            ]);
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_defaults_match_the_published_phase0_argv() {
        let expanded =
            expand(["serve", "--inference-profile", "native-bf16-v1"].map(OsString::from)).unwrap();
        let expected: Vec<String> = serde_json::from_str(include_str!(
            "../../../benchmarks/evidence/20261022-phase0/native-extra.json"
        ))
        .unwrap();
        for pair in expected.chunks_exact(2) {
            let at = expanded
                .iter()
                .position(|v| v == pair[0].as_str())
                .unwrap_or_else(|| panic!("missing published option {}", pair[0]));
            assert_eq!(expanded[at + 1], OsString::from(&pair[1]), "{}", pair[0]);
        }
    }
    #[test]
    fn long_context_fixed_tile_servers_take_the_measured_step_defaults() {
        let value = |args: &[OsString], flag: &str| {
            args.iter()
                .position(|v| v == flag)
                .map(|at| args[at + 1].clone())
        };
        let long = expand(
            [
                "serve",
                "--inference-profile",
                "native-bf16-varlen-v1",
                "--max-sequence-tokens",
                "8192",
            ]
            .map(OsString::from),
        )
        .unwrap();
        assert_eq!(value(&long, "--batch-token-budget"), Some("1024".into()));
        assert_eq!(
            value(&long, "--prefill-burst-steady-budget"),
            Some("512".into())
        );
        assert_eq!(
            value(&long, "--prefill-order"),
            Some("shortest-first-v1".into())
        );
        // The short default and an explicit step choice keep the profile's steps.
        let short =
            expand(["serve", "--inference-profile", "native-bf16-varlen-v1"].map(OsString::from))
                .unwrap();
        assert_eq!(value(&short, "--batch-token-budget"), Some("256".into()));
        assert_eq!(value(&short, "--prefill-order"), None);
        let chosen = expand(
            [
                "serve",
                "--inference-profile",
                "native-bf16-varlen-v1",
                "--max-sequence-tokens",
                "8192",
                "--batch-token-budget",
                "512",
            ]
            .map(OsString::from),
        )
        .unwrap();
        assert_eq!(value(&chosen, "--prefill-burst-steady-budget"), None);
        assert_eq!(value(&chosen, "--prefill-order"), None);
        // 32K and the page profile are unchanged.
        let page = expand(
            [
                "serve",
                "--inference-profile",
                "native-bf16-v1",
                "--max-sequence-tokens",
                "8192",
            ]
            .map(OsString::from),
        )
        .unwrap();
        assert_eq!(value(&page, "--prefill-burst-steady-budget"), None);
    }

    #[test]
    fn profile_leaves_explicit_values_and_duplicates_for_normal_validation() {
        let a = expand(
            [
                "serve",
                "--inference-profile",
                "native-bf16-v1",
                "--batch-token-budget",
                "128",
                "--batch-token-budget",
                "64",
            ]
            .map(OsString::from),
        )
        .unwrap();
        assert_eq!(a.iter().filter(|v| *v == "--batch-token-budget").count(), 2);
        assert_eq!(
            &a[1..5],
            &["--batch-token-budget", "128", "--batch-token-budget", "64"].map(OsString::from)
        );
    }
    #[test]
    fn option_like_paths_and_unselected_commands_are_preserved() {
        let a = ["serve", "--model", "--inference-profile"].map(OsString::from);
        assert_eq!(expand(a.clone()).unwrap(), a);
        let a = ["--help"].map(OsString::from);
        assert_eq!(expand(a.clone()).unwrap(), a);
        assert!(expand(["serve", "--inference-profile"].map(OsString::from)).is_err());
        assert!(expand(["serve", "--inference-profile", "unknown"].map(OsString::from)).is_err());
        assert!(
            expand(
                [
                    "serve",
                    "--inference-profile",
                    "native-bf16-v1",
                    "--inference-profile",
                    "native-bf16-v1"
                ]
                .map(OsString::from)
            )
            .is_err()
        );
    }
}
