//! Allocation-free CPU logits processing and categorical sampling.
//!
//! The sampler owns vocabulary-sized scratch and performs no resizing after
//! construction. Its normative processing order is constraints, one
//! repetition-penalty application per unique history token, temperature,
//! top-k, top-p, F64 normalization, then token-ID-ascending categorical
//! traversal. BF16 input bytes use native-endian storage, matching the CUDA
//! download boundary.

use std::cmp::Ordering;
use std::error;
use std::fmt;

/// Stable identifier for the normative PR11 logits-processing pipeline.
pub const SAMPLING_PIPELINE_ID: &str =
    "bf16ne-constraints-unique-repetition-temperature-top-k-top-p-f64-v1";
/// Version of [`SAMPLING_PIPELINE_ID`].
pub const SAMPLING_PIPELINE_VERSION: u32 = 1;
/// Stable identifier for categorical traversal and U32-to-uniform conversion.
pub const SAMPLING_ALGORITHM_ID: &str = "u32-midpoint-token-id-ascending-categorical-v1";

const BF16_BYTES: usize = 2;
const U32_UNIFORM_SCALE: f64 = 1.0 / 4_294_967_296.0;

/// Request-local random-word source used by stochastic categorical sampling.
///
/// A successful stochastic sample invokes [`Self::next_u32`] exactly once.
/// Temperature-zero greedy sampling never invokes it. The request RNG owns
/// snapshot, restore, fork, and algorithm metadata; this narrow trait keeps
/// those policies separate from logits processing.
pub trait SamplingRng {
    /// Error returned by the request-local RNG.
    type Error;

    /// Produces the next word from the request-local stream.
    ///
    /// # Errors
    ///
    /// Returns the implementation's request-local RNG failure without
    /// substituting or drawing an additional word.
    fn next_u32(&mut self) -> Result<u32, Self::Error>;
}

/// Token mask applied before every other logits transform.
#[derive(Clone, Copy, Debug, Default)]
pub enum TokenConstraints<'a> {
    /// Every vocabulary entry is eligible.
    #[default]
    AllowAll,
    /// A vocabulary-sized mask in which `true` means eligible.
    AllowedMask(&'a [bool]),
}

/// Parameters for the normative PR11 sampling pipeline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingParams {
    /// Zero selects deterministic greedy decoding; positive values scale logits.
    pub temperature: f32,
    /// Maximum number of highest-logit tokens retained, or no limit.
    pub top_k: Option<usize>,
    /// Smallest descending-probability prefix whose mass reaches this value.
    pub top_p: Option<f64>,
    /// Standard sign-aware penalty applied once per unique history token.
    pub repetition_penalty: f32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: None,
            top_p: None,
            repetition_penalty: 1.0,
        }
    }
}

impl SamplingParams {
    /// Validates request parameters against a fixed vocabulary size.
    ///
    /// This cold-path check lets generation reject a request before model
    /// execution or RNG mutation. [`SamplingWorkspace`] repeats the check at
    /// its public processing boundary so direct callers receive the same
    /// contract.
    ///
    /// # Errors
    ///
    /// Returns for an empty or non-U32-addressable vocabulary, a negative or
    /// non-finite temperature, top-k outside `1..=vocabulary_size`, top-p
    /// outside `(0, 1]`, or a non-positive/non-finite repetition penalty.
    pub fn validate(self, vocabulary_size: usize) -> Result<(), SamplingError> {
        if vocabulary_size == 0 {
            return Err(SamplingError::EmptyVocabulary);
        }
        if u32::try_from(vocabulary_size - 1).is_err() {
            return Err(SamplingError::VocabularyTooLarge { vocabulary_size });
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(SamplingError::InvalidTemperature {
                value: self.temperature,
            });
        }
        if let Some(top_k) = self.top_k {
            if top_k == 0 || top_k > vocabulary_size {
                return Err(SamplingError::InvalidTopK {
                    value: top_k,
                    vocabulary_size,
                });
            }
        }
        if let Some(top_p) = self.top_p {
            if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
                return Err(SamplingError::InvalidTopP { value: top_p });
            }
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err(SamplingError::InvalidRepetitionPenalty {
                value: self.repetition_penalty,
            });
        }
        Ok(())
    }
}

/// Checked configuration, input, or degenerate-distribution failure.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum SamplingError {
    /// A sampler cannot be built for an empty vocabulary.
    EmptyVocabulary,
    /// The last vocabulary index cannot be represented as a U32 token ID.
    VocabularyTooLarge {
        /// Requested vocabulary size.
        vocabulary_size: usize,
    },
    /// A vocabulary-sized host scratch allocation failed.
    HostAllocation {
        /// Scratch buffer being allocated.
        resource: &'static str,
        /// Requested element count.
        requested_elements: usize,
    },
    /// BF16 byte length does not match the workspace vocabulary.
    LogitsLength {
        /// Required byte length.
        expected_bytes: usize,
        /// Supplied byte length.
        actual_bytes: usize,
    },
    /// The allowed-token mask does not match the workspace vocabulary.
    ConstraintLength {
        /// Required mask length.
        expected_tokens: usize,
        /// Supplied mask length.
        actual_tokens: usize,
    },
    /// A downloaded raw logit was NaN or infinite.
    NonFiniteLogit {
        /// Token owning the invalid value.
        token_id: u32,
        /// Raw BF16 bits, before F32 expansion.
        bf16_bits: u16,
    },
    /// A history token is outside the vocabulary.
    HistoryTokenOutOfRange {
        /// Invalid token ID.
        token_id: u32,
        /// Workspace vocabulary size.
        vocabulary_size: usize,
    },
    /// Temperature was negative, NaN, or infinite.
    InvalidTemperature {
        /// Invalid value.
        value: f32,
    },
    /// Top-k was zero or larger than the vocabulary.
    InvalidTopK {
        /// Invalid value.
        value: usize,
        /// Workspace vocabulary size.
        vocabulary_size: usize,
    },
    /// Top-p was outside `(0, 1]` or was not finite.
    InvalidTopP {
        /// Invalid value.
        value: f64,
    },
    /// Repetition penalty was non-positive, NaN, or infinite.
    InvalidRepetitionPenalty {
        /// Invalid value.
        value: f32,
    },
    /// Token constraints removed the complete vocabulary.
    AllMasked,
}

impl fmt::Display for SamplingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyVocabulary => formatter.write_str("sampling vocabulary must not be empty"),
            Self::VocabularyTooLarge { vocabulary_size } => write!(
                formatter,
                "sampling vocabulary size {vocabulary_size} cannot use U32 token IDs"
            ),
            Self::HostAllocation {
                resource,
                requested_elements,
            } => write!(
                formatter,
                "could not reserve {requested_elements} elements for sampling {resource}"
            ),
            Self::LogitsLength {
                expected_bytes,
                actual_bytes,
            } => write!(
                formatter,
                "sampling logits have {actual_bytes} bytes, expected {expected_bytes} native-endian BF16 bytes"
            ),
            Self::ConstraintLength {
                expected_tokens,
                actual_tokens,
            } => write!(
                formatter,
                "sampling constraint mask has {actual_tokens} tokens, expected {expected_tokens}"
            ),
            Self::NonFiniteLogit {
                token_id,
                bf16_bits,
            } => write!(
                formatter,
                "sampling logit for token {token_id} is non-finite BF16 0x{bf16_bits:04x}"
            ),
            Self::HistoryTokenOutOfRange {
                token_id,
                vocabulary_size,
            } => write!(
                formatter,
                "history token {token_id} is outside sampling vocabulary {vocabulary_size}"
            ),
            Self::InvalidTemperature { value } => {
                write!(
                    formatter,
                    "sampling temperature must be finite and non-negative, got {value}"
                )
            }
            Self::InvalidTopK {
                value,
                vocabulary_size,
            } => write!(
                formatter,
                "sampling top-k must be in 1..={vocabulary_size}, got {value}"
            ),
            Self::InvalidTopP { value } => {
                write!(
                    formatter,
                    "sampling top-p must be finite and in (0, 1], got {value}"
                )
            }
            Self::InvalidRepetitionPenalty { value } => write!(
                formatter,
                "sampling repetition penalty must be finite and positive, got {value}"
            ),
            Self::AllMasked => formatter.write_str("sampling constraints masked every token"),
        }
    }
}

impl error::Error for SamplingError {}

/// Failure from the one-call processing-and-sampling convenience API.
#[derive(Clone, Debug, PartialEq)]
pub enum SamplingFailure<RngError> {
    /// Logits processing failed before an RNG word was requested.
    Processing(SamplingError),
    /// Request-local random-word generation failed.
    Rng(RngError),
}

impl<RngError: fmt::Display> fmt::Display for SamplingFailure<RngError> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Processing(source) => write!(formatter, "sampling processing failed: {source}"),
            Self::Rng(source) => write!(formatter, "sampling RNG failed: {source}"),
        }
    }
}

impl<RngError> error::Error for SamplingFailure<RngError>
where
    RngError: error::Error + 'static,
{
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::Processing(source) => Some(source),
            Self::Rng(source) => Some(source),
        }
    }
}

/// One categorical selection and its normalized probability information.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingResult {
    token_id: u32,
    probability: f64,
    log_probability: f64,
}

impl SamplingResult {
    /// Selected vocabulary token ID.
    #[must_use]
    pub const fn token_id(self) -> u32 {
        self.token_id
    }

    /// Selected token probability from stable F64 normalization.
    #[must_use]
    pub const fn probability(self) -> f64 {
        self.probability
    }

    /// Selected token log-probability from stable F64 log-sum-exp.
    #[must_use]
    pub const fn log_probability(self) -> f64 {
        self.log_probability
    }

    /// Plan-level optional F32 token log-probability contract.
    ///
    /// The CPU sampler always computes this value, so it is always `Some`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn token_logprob(self) -> Option<f32> {
        Some(self.log_probability as f32)
    }
}

/// Vocabulary-sized reusable scratch for CPU logits processing.
#[derive(Debug)]
pub struct SamplingWorkspace {
    processed_logits: Vec<f64>,
    probabilities: Vec<f64>,
    log_probabilities: Vec<f64>,
    candidate_ids: Vec<usize>,
    /// Packed (descending logit, ascending token ID) keys for ordering the
    /// candidates; see [`descending_candidate_key`].
    sort_keys: Vec<u128>,
    /// One counter per BF16 bit pattern for the bucket ordering.
    bucket_counts: Vec<usize>,
    /// Candidates outside the history, in bucket order.
    bucket_ids: Vec<usize>,
    /// Candidates in the history, whose penalty moved them off BF16 values.
    history_ids: Vec<usize>,
    history_seen: Vec<bool>,
    raw_logits: Vec<f32>,
}

impl SamplingWorkspace {
    /// Allocates every vocabulary-sized buffer required by the hot path.
    ///
    /// # Errors
    ///
    /// Returns for an empty or non-U32-addressable vocabulary, or when a host
    /// scratch allocation cannot be reserved.
    pub fn new(vocabulary_size: usize) -> Result<Self, SamplingError> {
        if vocabulary_size == 0 {
            return Err(SamplingError::EmptyVocabulary);
        }
        if u32::try_from(vocabulary_size - 1).is_err() {
            return Err(SamplingError::VocabularyTooLarge { vocabulary_size });
        }

        Ok(Self {
            processed_logits: allocate_filled(
                vocabulary_size,
                f64::NEG_INFINITY,
                "processed logits",
            )?,
            probabilities: allocate_filled(vocabulary_size, 0.0, "probabilities")?,
            log_probabilities: allocate_filled(
                vocabulary_size,
                f64::NEG_INFINITY,
                "log probabilities",
            )?,
            candidate_ids: allocate_filled(vocabulary_size, 0, "candidate token IDs")?,
            sort_keys: allocate_filled(vocabulary_size, 0, "candidate sort keys")?,
            bucket_counts: allocate_filled(1 << 16, 0, "logit bucket counts")?,
            bucket_ids: allocate_filled(vocabulary_size, 0, "bucketed candidate IDs")?,
            history_ids: allocate_filled(vocabulary_size, 0, "history candidate IDs")?,
            history_seen: allocate_filled(vocabulary_size, false, "history markers")?,
            raw_logits: allocate_filled(vocabulary_size, 0.0, "raw logits")?,
        })
    }

    /// Fixed vocabulary size shared by input and every scratch buffer.
    #[must_use]
    pub fn vocabulary_size(&self) -> usize {
        self.processed_logits.len()
    }

    /// Processes one native-endian BF16 vocabulary row without drawing RNG.
    ///
    /// The returned distribution borrows the workspace, preventing another
    /// processing pass from overwriting its probability and log-probability
    /// views. All input and parameter errors are reported here, before a
    /// caller can enter categorical sampling.
    ///
    /// # Errors
    ///
    /// Returns for invalid parameters, malformed or non-finite logits, a mask
    /// length mismatch, out-of-vocabulary history, or an all-masked row.
    pub fn process_bf16_native(
        &mut self,
        logits_bf16_native: &[u8],
        constraints: TokenConstraints<'_>,
        unique_history: &[u32],
        params: SamplingParams,
    ) -> Result<ProcessedDistribution<'_>, SamplingError> {
        self.validate_inputs(logits_bf16_native, constraints, unique_history, params)?;

        self.probabilities.fill(0.0);
        self.log_probabilities.fill(f64::NEG_INFINITY);
        self.processed_logits.fill(f64::NEG_INFINITY);
        self.history_seen.fill(false);

        let allowed_mask = match constraints {
            TokenConstraints::AllowAll => None,
            TokenConstraints::AllowedMask(mask) => Some(mask),
        };
        let mut candidate_count = 0;
        for (token_id, bytes) in logits_bf16_native.chunks_exact(BF16_BYTES).enumerate() {
            if allowed_mask.is_none_or(|mask| mask[token_id]) {
                let value = decode_finite_bf16(bytes);
                self.processed_logits[token_id] = f64::from(value);
                self.candidate_ids[candidate_count] = token_id;
                candidate_count += 1;
            }
        }
        if candidate_count == 0 {
            return Err(SamplingError::AllMasked);
        }

        let penalty = f64::from(params.repetition_penalty);
        for &token_id in unique_history {
            let index =
                usize::try_from(token_id).map_err(|_| SamplingError::HistoryTokenOutOfRange {
                    token_id,
                    vocabulary_size: self.vocabulary_size(),
                })?;
            if !self.history_seen[index] {
                self.history_seen[index] = true;
                let logit = &mut self.processed_logits[index];
                if logit.is_finite() {
                    if *logit > 0.0 {
                        *logit /= penalty;
                    } else if *logit < 0.0 {
                        *logit *= penalty;
                    }
                }
            }
        }

        if params.temperature == 0.0 {
            return Ok(self.prepare_greedy(candidate_count));
        }

        let inverse_temperature = 1.0 / f64::from(params.temperature);
        for &token_id in &self.candidate_ids[..candidate_count] {
            self.processed_logits[token_id] *= inverse_temperature;
        }

        let mut support_size = params.top_k.unwrap_or(candidate_count).min(candidate_count);
        if support_size == candidate_count {
            self.order_by_logit_buckets(logits_bf16_native, candidate_count);
        } else {
            self.order_candidates(candidate_count, support_size);
        }

        for &token_id in &self.candidate_ids[support_size..candidate_count] {
            self.processed_logits[token_id] = f64::NEG_INFINITY;
        }

        if let Some(top_p) = params.top_p {
            support_size = self.apply_top_p(support_size, top_p);
        }
        self.normalize(support_size);

        Ok(self.distribution(false, support_size, None))
    }

    /// Processes logits and immediately selects one token.
    ///
    /// This wrapper preserves the pre-draw error rule: processing completes
    /// successfully before [`SamplingRng::next_u32`] can be invoked.
    ///
    /// # Errors
    ///
    /// Returns [`SamplingFailure::Processing`] for any logits-processing error
    /// and [`SamplingFailure::Rng`] when stochastic word generation fails.
    pub fn sample_bf16_native<R: SamplingRng>(
        &mut self,
        logits_bf16_native: &[u8],
        constraints: TokenConstraints<'_>,
        unique_history: &[u32],
        params: SamplingParams,
        rng: &mut R,
    ) -> Result<SamplingResult, SamplingFailure<R::Error>> {
        let distribution = self
            .process_bf16_native(logits_bf16_native, constraints, unique_history, params)
            .map_err(SamplingFailure::Processing)?;
        distribution.sample(rng).map_err(SamplingFailure::Rng)
    }

    /// Log-softmax of the raw logits of the first `addressable` tokens, before
    /// temperature, top-p and any token mask, for a validated row. Returns the
    /// value of `selected` and fills `top` with the `top_count` most likely
    /// tokens, highest first and lowest token ID on ties.
    ///
    /// The normalizer uses `approximate_exp`, which vectorizes where `exp`
    /// calls would cost milliseconds per token on a large vocabulary.
    pub fn raw_logprobs_bf16_native(
        &mut self,
        logits_bf16_native: &[u8],
        addressable: usize,
        selected: u32,
        top_count: usize,
        top: &mut Vec<(u32, f64)>,
    ) -> f64 {
        top.clear();
        let values = &mut self.raw_logits[..addressable];
        for (value, bytes) in values
            .iter_mut()
            .zip(logits_bf16_native.chunks_exact(BF16_BYTES))
        {
            *value = decode_finite_bf16(bytes);
        }
        let maximum = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut lanes = [0.0_f32; LOGPROB_LANES];
        for chunk in values.chunks(LOGPROB_LANES) {
            for (lane, value) in lanes.iter_mut().zip(chunk) {
                *lane += approximate_exp(*value - maximum);
            }
        }
        if top_count != 0 {
            for (token_id, &value) in values.iter().enumerate() {
                let logit = f64::from(value);
                if top.len() < top_count || top.last().is_some_and(|last| logit > last.1) {
                    let at = top.partition_point(|entry| entry.1 >= logit);
                    top.insert(at, (u32::try_from(token_id).unwrap_or(u32::MAX), logit));
                    top.truncate(top_count);
                }
            }
        }
        finish_logprobs(maximum, &lanes, values.get(selected as usize).copied(), top)
    }

    /// [`Self::raw_logprobs_bf16_native`] from a device summary of the row
    /// (`riley_cuda::bf16_logprob_summary`): its maximum, its
    /// [`LOGPROB_LANES`] lane sums, the selected token's logit (`None` when
    /// it is not addressable) and the top tokens' logits, highest first. The
    /// summary reproduces the host's intermediate values exactly, so the
    /// result is the one the full row gives.
    pub fn logprobs_from_summary(
        maximum: f32,
        lanes: &[f32; LOGPROB_LANES],
        selected: Option<f32>,
        top_logits: &[(u32, f32)],
        top: &mut Vec<(u32, f64)>,
    ) -> f64 {
        top.clear();
        top.extend(
            top_logits
                .iter()
                .map(|&(token_id, logit)| (token_id, f64::from(logit))),
        );
        finish_logprobs(maximum, lanes, selected, top)
    }

    /// Greedy selection in one pass over the row, for requests whose
    /// distribution nobody reads. It returns exactly what
    /// [`Self::process_bf16_native`] followed by `sample` returns at
    /// temperature zero without a repetition penalty: the same validation
    /// errors in the same precedence, the largest allowed logit, and the
    /// lowest token ID on ties. `None` means the request needs the full path.
    ///
    /// # Errors
    ///
    /// Same as [`Self::process_bf16_native`].
    #[allow(clippy::float_cmp)]
    pub fn greedy_bf16_native(
        &self,
        logits_bf16_native: &[u8],
        constraints: TokenConstraints<'_>,
        unique_history: &[u32],
        params: SamplingParams,
    ) -> Result<Option<SamplingResult>, SamplingError> {
        if params.temperature != 0.0 || params.repetition_penalty != 1.0 {
            return Ok(None);
        }
        params.validate(self.vocabulary_size())?;
        let expected_bytes = self.vocabulary_size().checked_mul(BF16_BYTES).ok_or(
            SamplingError::VocabularyTooLarge {
                vocabulary_size: self.vocabulary_size(),
            },
        )?;
        if logits_bf16_native.len() != expected_bytes {
            return Err(SamplingError::LogitsLength {
                expected_bytes,
                actual_bytes: logits_bf16_native.len(),
            });
        }
        let allowed_mask = match constraints {
            TokenConstraints::AllowAll => None,
            TokenConstraints::AllowedMask(mask) => {
                if mask.len() != self.vocabulary_size() {
                    return Err(SamplingError::ConstraintLength {
                        expected_tokens: self.vocabulary_size(),
                        actual_tokens: mask.len(),
                    });
                }
                Some(mask)
            }
        };
        for &token_id in unique_history {
            if usize::try_from(token_id).map_or(true, |index| index >= self.vocabulary_size()) {
                return Err(SamplingError::HistoryTokenOutOfRange {
                    token_id,
                    vocabulary_size: self.vocabulary_size(),
                });
            }
        }
        // BF16 values order like their bit patterns once the sign is folded
        // in, so the scan runs on integer keys in branch-free passes: a
        // finiteness check, a maximum, then the first allowed index holding
        // it. Negative zero is keyed as positive zero, matching `==` on f32.
        let bits_at = |token_id: usize| {
            u16::from_ne_bytes([
                logits_bf16_native[token_id * BF16_BYTES],
                logits_bf16_native[token_id * BF16_BYTES + 1],
            ])
        };
        let mut non_finite = false;
        for bytes in logits_bf16_native.chunks_exact(BF16_BYTES) {
            non_finite |= u16::from_ne_bytes([bytes[0], bytes[1]]) & 0x7f80 == 0x7f80;
        }
        if non_finite {
            let token_id = (0..self.vocabulary_size())
                .find(|&token_id| bits_at(token_id) & 0x7f80 == 0x7f80)
                .unwrap_or(0);
            return Err(SamplingError::NonFiniteLogit {
                token_id: u32::try_from(token_id).map_err(|_| {
                    SamplingError::VocabularyTooLarge {
                        vocabulary_size: self.vocabulary_size(),
                    }
                })?,
                bf16_bits: bits_at(token_id),
            });
        }
        // Finite values never key to zero, so zero marks "not allowed".
        let mut maximum = 0_u16;
        match allowed_mask {
            None => {
                for bytes in logits_bf16_native.chunks_exact(BF16_BYTES) {
                    maximum = maximum.max(order_key(u16::from_ne_bytes([bytes[0], bytes[1]])));
                }
            }
            Some(mask) => {
                for (bytes, &allowed) in logits_bf16_native.chunks_exact(BF16_BYTES).zip(mask) {
                    let key = order_key(u16::from_ne_bytes([bytes[0], bytes[1]]));
                    maximum = maximum.max(if allowed { key } else { 0 });
                }
            }
        }
        if maximum == 0 {
            return Err(SamplingError::AllMasked);
        }
        // Ascending IDs keep the lowest token ID on ties.
        let winner = (0..self.vocabulary_size())
            .find(|&token_id| {
                allowed_mask.is_none_or(|mask| mask[token_id])
                    && order_key(bits_at(token_id)) == maximum
            })
            .ok_or(SamplingError::AllMasked)?;
        Ok(Some(SamplingResult {
            token_id: u32::try_from(winner).unwrap_or(u32::MAX),
            probability: 1.0,
            log_probability: 0.0,
        }))
    }

    fn validate_inputs(
        &self,
        logits_bf16_native: &[u8],
        constraints: TokenConstraints<'_>,
        unique_history: &[u32],
        params: SamplingParams,
    ) -> Result<(), SamplingError> {
        params.validate(self.vocabulary_size())?;

        let expected_bytes = self.vocabulary_size().checked_mul(BF16_BYTES).ok_or(
            SamplingError::VocabularyTooLarge {
                vocabulary_size: self.vocabulary_size(),
            },
        )?;
        if logits_bf16_native.len() != expected_bytes {
            return Err(SamplingError::LogitsLength {
                expected_bytes,
                actual_bytes: logits_bf16_native.len(),
            });
        }
        if let TokenConstraints::AllowedMask(mask) = constraints {
            if mask.len() != self.vocabulary_size() {
                return Err(SamplingError::ConstraintLength {
                    expected_tokens: self.vocabulary_size(),
                    actual_tokens: mask.len(),
                });
            }
        }
        for &token_id in unique_history {
            if usize::try_from(token_id).map_or(true, |index| index >= self.vocabulary_size()) {
                return Err(SamplingError::HistoryTokenOutOfRange {
                    token_id,
                    vocabulary_size: self.vocabulary_size(),
                });
            }
        }
        for (token_id, bytes) in logits_bf16_native.chunks_exact(BF16_BYTES).enumerate() {
            let bits = u16::from_ne_bytes([bytes[0], bytes[1]]);
            let value = f32::from_bits(u32::from(bits) << 16);
            if !value.is_finite() {
                return Err(SamplingError::NonFiniteLogit {
                    token_id: u32::try_from(token_id).map_err(|_| {
                        SamplingError::VocabularyTooLarge {
                            vocabulary_size: self.vocabulary_size(),
                        }
                    })?,
                    bf16_bits: bits,
                });
            }
        }
        Ok(())
    }

    fn prepare_greedy(&mut self, candidate_count: usize) -> ProcessedDistribution<'_> {
        let mut winner = self.candidate_ids[0];
        for &token_id in &self.candidate_ids[1..candidate_count] {
            let candidate = self.processed_logits[token_id];
            let current = self.processed_logits[winner];
            let ordering = finite_cmp(candidate, current);
            if ordering.is_gt() || (ordering.is_eq() && token_id < winner) {
                winner = token_id;
            }
        }
        for &token_id in &self.candidate_ids[..candidate_count] {
            if token_id != winner {
                self.processed_logits[token_id] = f64::NEG_INFINITY;
            }
        }
        self.probabilities[winner] = 1.0;
        self.log_probabilities[winner] = 0.0;
        let winner = u32::try_from(winner).unwrap_or(u32::MAX);
        self.distribution(true, 1, Some(winner))
    }

    /// Orders `candidate_ids[..support_size]` by descending logit, then
    /// ascending token ID: the order of a full sort with [`finite_cmp`] and
    /// the ID tie-break, which top-p and normalization sum in. Candidates past
    /// `support_size` are only masked afterwards, so they are selected but
    /// left unordered. Sorting packed integer keys avoids the indirect float
    /// comparisons of sorting the IDs by their logits.
    fn order_candidates(&mut self, candidate_count: usize, support_size: usize) {
        let keys = &mut self.sort_keys[..candidate_count];
        for (key, &token_id) in keys.iter_mut().zip(&self.candidate_ids[..candidate_count]) {
            *key = descending_candidate_key(self.processed_logits[token_id], token_id);
        }
        if support_size < candidate_count {
            if support_size != 0 {
                keys.select_nth_unstable(support_size - 1);
                keys[..support_size].sort_unstable();
            }
        } else {
            keys.sort_unstable();
        }
        for (token_id, &key) in self.candidate_ids[..candidate_count]
            .iter_mut()
            .zip(keys.iter())
        {
            *token_id = candidate_key_token(key);
        }
    }

    /// The order of [`Self::order_candidates`] for every candidate, without
    /// a comparison sort. Outside the history a candidate's logit is its BF16
    /// value times the inverse temperature, which keeps the BF16 order, so a
    /// stable counting sort over the 2^16 bit patterns orders those (equal
    /// patterns are equal logits and keep ascending IDs). History candidates
    /// may carry a penalty, so they are sorted by value and merged in.
    fn order_by_logit_buckets(&mut self, logits_bf16_native: &[u8], candidate_count: usize) {
        self.bucket_counts.fill(0);
        let mut history_count = 0;
        for &token_id in &self.candidate_ids[..candidate_count] {
            if self.history_seen[token_id] {
                self.history_ids[history_count] = token_id;
                history_count += 1;
            } else {
                self.bucket_counts[descending_bf16_bucket(logits_bf16_native, token_id)] += 1;
            }
        }
        let mut position = 0;
        for count in &mut self.bucket_counts {
            let start = position;
            position += *count;
            *count = start;
        }
        let bucketed_count = position;
        for &token_id in &self.candidate_ids[..candidate_count] {
            if !self.history_seen[token_id] {
                let bucket = descending_bf16_bucket(logits_bf16_native, token_id);
                self.bucket_ids[self.bucket_counts[bucket]] = token_id;
                self.bucket_counts[bucket] += 1;
            }
        }
        let logits = &self.processed_logits;
        let before = |left: usize, right: usize| {
            finite_cmp(logits[right], logits[left]).then_with(|| left.cmp(&right))
        };
        self.history_ids[..history_count].sort_unstable_by(|left, right| before(*left, *right));
        let (mut bucketed, mut history) = (0, 0);
        for slot in &mut self.candidate_ids[..candidate_count] {
            let take_bucketed = history == history_count
                || (bucketed < bucketed_count
                    && before(self.bucket_ids[bucketed], self.history_ids[history]).is_lt());
            if take_bucketed {
                *slot = self.bucket_ids[bucketed];
                bucketed += 1;
            } else {
                *slot = self.history_ids[history];
                history += 1;
            }
        }
    }

    fn apply_top_p(&mut self, support_size: usize, top_p: f64) -> usize {
        if top_p >= 1.0 {
            return support_size;
        }
        let candidates = &self.candidate_ids[..support_size];
        let maximum = self.processed_logits[candidates[0]];
        // Candidates are in descending logit order, so equal logits are
        // neighbours: each run computes its term once and adds it as often,
        // in the same order, as the per-candidate sum did.
        let mut shifted = ShiftedExp::new(maximum);
        let total = candidates.iter().fold(0.0, |sum, &token_id| {
            sum + shifted.term(self.processed_logits[token_id])
        });
        let threshold = top_p * total;
        let mut cumulative = 0.0;
        let mut retained = 0;
        for &token_id in candidates {
            cumulative += shifted.term(self.processed_logits[token_id]);
            retained += 1;
            if cumulative >= threshold {
                break;
            }
        }
        for &token_id in &self.candidate_ids[retained..support_size] {
            self.processed_logits[token_id] = f64::NEG_INFINITY;
        }
        retained
    }

    fn normalize(&mut self, support_size: usize) {
        let candidates = &self.candidate_ids[..support_size];
        let maximum = candidates
            .iter()
            .map(|&token_id| self.processed_logits[token_id])
            .fold(f64::NEG_INFINITY, f64::max);
        let mut shifted = ShiftedExp::new(maximum);
        let normalization_sum = candidates.iter().fold(0.0, |sum, &token_id| {
            sum + shifted.term(self.processed_logits[token_id])
        });
        let log_shifted_sum = normalization_sum.ln();
        let mut previous: Option<(u64, f64, f64)> = None;
        for &token_id in candidates {
            let logit = self.processed_logits[token_id];
            let (log_probability, probability) = match previous {
                Some((bits, log_probability, probability)) if bits == logit.to_bits() => {
                    (log_probability, probability)
                }
                _ => {
                    let log_probability = (logit - maximum) - log_shifted_sum;
                    (log_probability, log_probability.exp())
                }
            };
            previous = Some((logit.to_bits(), log_probability, probability));
            self.log_probabilities[token_id] = log_probability;
            self.probabilities[token_id] = probability;
        }
    }

    fn distribution(
        &self,
        greedy: bool,
        support_size: usize,
        greedy_token: Option<u32>,
    ) -> ProcessedDistribution<'_> {
        ProcessedDistribution {
            processed_logits: &self.processed_logits,
            probabilities: &self.probabilities,
            log_probabilities: &self.log_probabilities,
            greedy,
            support_size,
            greedy_token,
        }
    }
}

/// Borrowed, fully validated distribution produced by [`SamplingWorkspace`].
#[derive(Clone, Copy, Debug)]
pub struct ProcessedDistribution<'a> {
    processed_logits: &'a [f64],
    probabilities: &'a [f64],
    log_probabilities: &'a [f64],
    greedy: bool,
    support_size: usize,
    greedy_token: Option<u32>,
}

impl ProcessedDistribution<'_> {
    /// Final temperature-scaled logits, using negative infinity for masks.
    #[must_use]
    pub const fn processed_logits(&self) -> &[f64] {
        self.processed_logits
    }

    /// F64 normalized probabilities in ascending token-ID layout.
    #[must_use]
    pub const fn probabilities(&self) -> &[f64] {
        self.probabilities
    }

    /// Stable F64 log-probabilities; masked entries are negative infinity.
    #[must_use]
    pub const fn log_probabilities(&self) -> &[f64] {
        self.log_probabilities
    }

    /// Probability for one token, or `None` when it is out of vocabulary.
    #[must_use]
    pub fn probability(&self, token_id: u32) -> Option<f64> {
        usize::try_from(token_id)
            .ok()
            .and_then(|index| self.probabilities.get(index).copied())
    }

    /// Log-probability for one token, or `None` when it is out of vocabulary.
    #[must_use]
    pub fn log_probability(&self, token_id: u32) -> Option<f64> {
        usize::try_from(token_id)
            .ok()
            .and_then(|index| self.log_probabilities.get(index).copied())
    }

    /// Number of tokens retained by greedy, top-k, and top-p filtering.
    #[must_use]
    pub const fn support_size(&self) -> usize {
        self.support_size
    }

    /// Whether temperature zero selected deterministic greedy decoding.
    #[must_use]
    pub const fn is_greedy(&self) -> bool {
        self.greedy
    }

    /// Selects one token from this already validated distribution.
    ///
    /// Stochastic sampling converts its single U32 word to the open-interval
    /// midpoint `(word + 0.5) * 2^-32` and traverses tokens in ascending ID
    /// order. Greedy sampling consumes no word.
    ///
    /// # Errors
    ///
    /// Returns the request RNG error when its sole stochastic draw fails.
    pub fn sample<R: SamplingRng>(&self, rng: &mut R) -> Result<SamplingResult, R::Error> {
        if let Some(token_id) = self.greedy_token {
            return Ok(self.result(token_id));
        }

        let word = rng.next_u32()?;
        let uniform = (f64::from(word) + 0.5) * U32_UNIFORM_SCALE;
        let mut cumulative = 0.0;
        let mut last_supported = 0_u32;
        for (token_id, &probability) in self.probabilities.iter().enumerate() {
            if probability > 0.0 {
                last_supported = u32::try_from(token_id).unwrap_or(u32::MAX);
                cumulative += probability;
                if uniform < cumulative {
                    return Ok(self.result(last_supported));
                }
            }
        }
        Ok(self.result(last_supported))
    }

    fn result(&self, token_id: u32) -> SamplingResult {
        let index = usize::try_from(token_id).unwrap_or(0);
        SamplingResult {
            token_id,
            probability: self.probabilities[index],
            log_probability: self.log_probabilities[index],
        }
    }
}

fn allocate_filled<T: Clone>(
    element_count: usize,
    value: T,
    resource: &'static str,
) -> Result<Vec<T>, SamplingError> {
    let mut output = Vec::new();
    output
        .try_reserve_exact(element_count)
        .map_err(|_| SamplingError::HostAllocation {
            resource,
            requested_elements: element_count,
        })?;
    output.resize(element_count, value);
    Ok(output)
}

/// `e^x` for `x <= 0`, branch-free so that a loop over it vectorizes, with a
/// relative error below 1e-4, which moves a log probability by the same
/// amount and is well under the resolution of BF16 logits.
/// Lane count of the log-softmax normalizer's partial sums.
pub const LOGPROB_LANES: usize = 16;

fn finish_logprobs(
    maximum: f32,
    lanes: &[f32; LOGPROB_LANES],
    selected: Option<f32>,
    top: &mut [(u32, f64)],
) -> f64 {
    let sum: f64 = lanes.iter().copied().map(f64::from).sum();
    let normalizer = f64::from(maximum) + sum.ln();
    for entry in top.iter_mut() {
        entry.1 -= normalizer;
    }
    selected.map_or(f64::NEG_INFINITY, |value| f64::from(value) - normalizer)
}

const fn order_key(bits: u16) -> u16 {
    let bits = if bits == 0x8000 { 0 } else { bits };
    if bits & 0x8000 == 0 {
        bits | 0x8000
    } else {
        !bits
    }
}

#[inline]
fn approximate_exp(x: f32) -> f32 {
    let scaled = x.max(-87.0) * std::f32::consts::LOG2_E;
    let whole = scaled.floor();
    let part = scaled - whole;
    // Taylor series of 2^part on [0, 1).
    let mantissa = 1.0
        + part
            * (std::f32::consts::LN_2
                + part
                    * (0.240_226_5
                        + part * (0.055_504_11 + part * (0.009_618_13 + part * 0.001_333_55))));
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let power = f32::from_bits((((whole as i32) + 127) as u32) << 23);
    mantissa * power
}

fn decode_finite_bf16(bytes: &[u8]) -> f32 {
    let bits = u16::from_ne_bytes([bytes[0], bytes[1]]);
    f32::from_bits(u32::from(bits) << 16)
}

/// Index of `token_id`'s BF16 logit pattern, ascending as the value
/// descends. Both zeros share an index, as [`finite_cmp`] holds them equal.
fn descending_bf16_bucket(logits_bf16_native: &[u8], token_id: usize) -> usize {
    let offset = token_id * BF16_BYTES;
    let mut bits = u16::from_ne_bytes([logits_bf16_native[offset], logits_bf16_native[offset + 1]]);
    if bits == 0x8000 {
        bits = 0;
    }
    let ascending = if bits & 0x8000 != 0 {
        !bits
    } else {
        bits | 0x8000
    };
    usize::from(u16::MAX - ascending)
}

fn finite_cmp(left: f64, right: f64) -> Ordering {
    left.partial_cmp(&right).unwrap_or(Ordering::Equal)
}

/// A key whose ascending integer order is descending `logit`, then ascending
/// `token_id`, for finite logits. Negative zero is keyed as positive zero, as
/// [`finite_cmp`] holds them equal, so the ID breaks that tie too.
fn descending_candidate_key(logit: f64, token_id: usize) -> u128 {
    let value = if logit == 0.0 { 0.0 } else { logit };
    let bits = value.to_bits();
    // Ascending in the value: flip every bit of negatives, the sign of others.
    let ascending = if bits >> 63 == 1 {
        !bits
    } else {
        bits | (1 << 63)
    };
    (u128::from(!ascending) << 64) | token_id as u128
}

/// `exp(logit - maximum)`, computed once per run of bit-equal logits.
struct ShiftedExp {
    maximum: f64,
    last: Option<(u64, f64)>,
}

impl ShiftedExp {
    const fn new(maximum: f64) -> Self {
        Self {
            maximum,
            last: None,
        }
    }

    fn term(&mut self, logit: f64) -> f64 {
        let bits = logit.to_bits();
        if let Some((last_bits, value)) = self.last {
            if last_bits == bits {
                return value;
            }
        }
        let value = (logit - self.maximum).exp();
        self.last = Some((bits, value));
        value
    }
}

/// The token ID packed by [`descending_candidate_key`].
#[allow(clippy::cast_possible_truncation)]
fn candidate_key_token(key: u128) -> usize {
    key as u64 as usize
}

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests {
    use super::{
        ProcessedDistribution, SAMPLING_ALGORITHM_ID, SAMPLING_PIPELINE_ID,
        SAMPLING_PIPELINE_VERSION, SamplingError, SamplingFailure, SamplingParams, SamplingRng,
        SamplingWorkspace, TokenConstraints,
    };
    use std::convert::Infallible;

    #[derive(Debug, Eq, PartialEq)]
    struct ScriptedRng<'a> {
        words: &'a [u32],
        cursor: usize,
        calls: usize,
        fail: bool,
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    struct ScriptedError;

    impl SamplingRng for ScriptedRng<'_> {
        type Error = ScriptedError;

        fn next_u32(&mut self) -> Result<u32, Self::Error> {
            self.calls += 1;
            if self.fail {
                return Err(ScriptedError);
            }
            let word = self.words.get(self.cursor).copied().unwrap_or(0);
            self.cursor += 1;
            Ok(word)
        }
    }

    struct NeverRng {
        calls: usize,
    }

    impl SamplingRng for NeverRng {
        type Error = Infallible;

        fn next_u32(&mut self) -> Result<u32, Self::Error> {
            self.calls += 1;
            unreachable!("greedy sampling must not request RNG")
        }
    }

    fn bf16_bytes(values: &[f32]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(values.len() * 2);
        for value in values {
            let high = value.to_bits().to_ne_bytes();
            let bits = if cfg!(target_endian = "little") {
                [high[2], high[3]]
            } else {
                [high[0], high[1]]
            };
            bytes.extend_from_slice(&u16::from_ne_bytes(bits).to_ne_bytes());
        }
        bytes
    }

    fn process<'a>(
        workspace: &'a mut SamplingWorkspace,
        values: &[f32],
        params: SamplingParams,
    ) -> ProcessedDistribution<'a> {
        workspace
            .process_bf16_native(&bf16_bytes(values), TokenConstraints::AllowAll, &[], params)
            .expect("test distribution must process")
    }

    #[test]
    fn raw_logprobs_ignore_masks_and_order_ties_by_token_id() {
        let row: Vec<u8> = [1.0_f32, 3.0, 3.0, -2.0]
            .iter()
            .flat_map(|value| ((value.to_bits() >> 16) as u16).to_ne_bytes())
            .collect();
        let mut workspace = SamplingWorkspace::new(4).unwrap();
        let mut top = Vec::new();
        let value = workspace.raw_logprobs_bf16_native(&row, 4, 0, 2, &mut top);
        let exponentials = [1.0_f64, 3.0, 3.0, -2.0].map(f64::exp);
        let total: f64 = exponentials.iter().sum();
        assert!((value - (exponentials[0] / total).ln()).abs() < 1e-3);
        assert_eq!(top.iter().map(|entry| entry.0).collect::<Vec<_>>(), [1, 2]);
        assert!((top[0].1 - (exponentials[1] / total).ln()).abs() < 1e-3);
        let outside = workspace.raw_logprobs_bf16_native(&row, 3, 3, 0, &mut top);
        assert_eq!(outside, f64::NEG_INFINITY);
        assert!(top.is_empty());
    }

    #[test]
    // FP32 scaling and bounded fixture values preserve the approved numerical contract.
    #[allow(clippy::cast_precision_loss)]
    // Native rows and fixed geometry are bounded during cold preparation; preserve their bytes.
    #[allow(clippy::cast_possible_truncation)]
    fn logprobs_from_a_summary_match_the_full_row() {
        // A summary built the way the device builds it: exact maximum, lane
        // sums over residues modulo 16 in ascending order, exact top tokens.
        let values: Vec<f32> = (0..1003_u32)
            .map(|index| {
                f32::from_bits((((index * 7919) % 613) as f32 * 0.03 - 9.0).to_bits() & 0xffff_0000)
            })
            .collect();
        let row: Vec<u8> = values
            .iter()
            .flat_map(|value| ((value.to_bits() >> 16) as u16).to_ne_bytes())
            .collect();
        let mut workspace = SamplingWorkspace::new(values.len()).unwrap();
        for (addressable, selected, top_count) in [(1003, 17_u32, 5), (1000, 1001, 20), (16, 3, 0)]
        {
            let mut expected_top = Vec::new();
            let expected = workspace.raw_logprobs_bf16_native(
                &row,
                addressable,
                selected,
                top_count,
                &mut expected_top,
            );
            let used = &values[..addressable];
            let maximum = used.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut lanes = [0.0_f32; super::LOGPROB_LANES];
            for (index, value) in used.iter().enumerate() {
                lanes[index % super::LOGPROB_LANES] += super::approximate_exp(*value - maximum);
            }
            let mut order: Vec<u32> = (0..addressable as u32).collect();
            order.sort_by(|&a, &b| {
                used[b as usize]
                    .total_cmp(&used[a as usize])
                    .then(a.cmp(&b))
            });
            let top_logits: Vec<(u32, f32)> = order[..top_count]
                .iter()
                .map(|&id| (id, used[id as usize]))
                .collect();
            let mut top = Vec::new();
            let value = SamplingWorkspace::logprobs_from_summary(
                maximum,
                &lanes,
                used.get(selected as usize).copied(),
                &top_logits,
                &mut top,
            );
            assert_eq!(value.to_bits(), expected.to_bits());
            assert_eq!(top.len(), expected_top.len());
            for (left, right) in top.iter().zip(&expected_top) {
                assert_eq!((left.0, left.1.to_bits()), (right.0, right.1.to_bits()));
            }
        }
    }

    #[test]
    fn approximate_exp_tracks_exp_over_its_range() {
        let mut x = -80.0_f32;
        while x <= 0.0 {
            let exact = f64::from(x).exp();
            let error = (f64::from(super::approximate_exp(x)) - exact).abs() / exact;
            assert!(error < 1e-4, "{x}: {error}");
            x += 0.037;
        }
        assert!(super::approximate_exp(-1000.0) > 0.0);
        assert!(super::approximate_exp(-1000.0) < 1e-37);
    }

    #[test]
    fn stable_algorithm_identifiers_are_explicit() {
        assert_eq!(SAMPLING_PIPELINE_VERSION, 1);
        assert!(SAMPLING_PIPELINE_ID.contains("unique-repetition"));
        assert!(SAMPLING_ALGORITHM_ID.contains("u32-midpoint"));
        assert!(SAMPLING_ALGORITHM_ID.contains("token-id-ascending"));
    }

    #[test]
    fn empty_vocabulary_and_input_shapes_are_rejected() {
        assert_eq!(
            SamplingWorkspace::new(0).unwrap_err(),
            SamplingError::EmptyVocabulary
        );
        let mut workspace = SamplingWorkspace::new(2).unwrap();
        assert_eq!(
            workspace
                .process_bf16_native(
                    &[],
                    TokenConstraints::AllowAll,
                    &[],
                    SamplingParams::default()
                )
                .unwrap_err(),
            SamplingError::LogitsLength {
                expected_bytes: 4,
                actual_bytes: 0,
            }
        );
        assert_eq!(
            workspace
                .process_bf16_native(
                    &bf16_bytes(&[0.0, 1.0]),
                    TokenConstraints::AllowedMask(&[true]),
                    &[],
                    SamplingParams::default(),
                )
                .unwrap_err(),
            SamplingError::ConstraintLength {
                expected_tokens: 2,
                actual_tokens: 1,
            }
        );
    }

    #[test]
    fn nonfinite_bf16_and_history_bounds_are_rejected() {
        let mut workspace = SamplingWorkspace::new(2).unwrap();
        for value in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            assert!(matches!(
                workspace.process_bf16_native(
                    &bf16_bytes(&[0.0, value]),
                    TokenConstraints::AllowAll,
                    &[],
                    SamplingParams::default(),
                ),
                Err(SamplingError::NonFiniteLogit { token_id: 1, .. })
            ));
        }
        assert_eq!(
            workspace
                .process_bf16_native(
                    &bf16_bytes(&[0.0, 1.0]),
                    TokenConstraints::AllowAll,
                    &[2],
                    SamplingParams::default(),
                )
                .unwrap_err(),
            SamplingError::HistoryTokenOutOfRange {
                token_id: 2,
                vocabulary_size: 2,
            }
        );
    }

    #[test]
    fn constraints_precede_one_penalty_per_unique_history_token() {
        let mut workspace = SamplingWorkspace::new(4).unwrap();
        let distribution = workspace
            .process_bf16_native(
                &bf16_bytes(&[4.0, 3.0, -2.0, 100.0]),
                TokenConstraints::AllowedMask(&[true, true, true, false]),
                &[0, 0, 2, 2],
                SamplingParams {
                    repetition_penalty: 2.0,
                    ..SamplingParams::default()
                },
            )
            .unwrap();
        assert_eq!(distribution.processed_logits()[0], 2.0);
        assert_eq!(distribution.processed_logits()[1], 3.0);
        assert_eq!(distribution.processed_logits()[2], -4.0);
        assert_eq!(distribution.processed_logits()[3], f64::NEG_INFINITY);
    }

    #[test]
    fn all_masked_is_an_error() {
        let mut workspace = SamplingWorkspace::new(3).unwrap();
        assert_eq!(
            workspace
                .process_bf16_native(
                    &bf16_bytes(&[1.0, 2.0, 3.0]),
                    TokenConstraints::AllowedMask(&[false, false, false]),
                    &[],
                    SamplingParams::default(),
                )
                .unwrap_err(),
            SamplingError::AllMasked
        );
    }

    #[test]
    fn greedy_uses_lower_token_tie_and_zero_rng_words() {
        let mut workspace = SamplingWorkspace::new(4).unwrap();
        let distribution = process(
            &mut workspace,
            &[1.0, 5.0, 5.0, 2.0],
            SamplingParams {
                temperature: 0.0,
                ..SamplingParams::default()
            },
        );
        assert!(distribution.is_greedy());
        assert_eq!(distribution.support_size(), 1);
        let mut rng = NeverRng { calls: 0 };
        let result = distribution.sample(&mut rng).unwrap();
        assert_eq!(result.token_id(), 1);
        assert_eq!(result.probability(), 1.0);
        assert_eq!(result.token_logprob(), Some(0.0));
        assert_eq!(rng.calls, 0);
    }

    #[test]
    fn signed_zero_logits_use_the_numeric_tie_break() {
        let mut workspace = SamplingWorkspace::new(2).unwrap();
        let greedy = process(
            &mut workspace,
            &[-0.0, 0.0],
            SamplingParams {
                temperature: 0.0,
                ..SamplingParams::default()
            },
        );
        let mut rng = NeverRng { calls: 0 };
        assert_eq!(greedy.sample(&mut rng).unwrap().token_id(), 0);
        assert_eq!(rng.calls, 0);

        let top_k = process(
            &mut workspace,
            &[-0.0, 0.0],
            SamplingParams {
                top_k: Some(1),
                ..SamplingParams::default()
            },
        );
        assert_eq!(top_k.probability(0), Some(1.0));
        assert_eq!(top_k.probability(1), Some(0.0));

        let top_p = process(
            &mut workspace,
            &[-0.0, 0.0],
            SamplingParams {
                top_p: Some(0.5),
                ..SamplingParams::default()
            },
        );
        assert_eq!(top_p.support_size(), 1);
        assert_eq!(top_p.probability(0), Some(1.0));
        assert_eq!(top_p.probability(1), Some(0.0));
    }

    #[test]
    fn top_k_boundaries_and_ties_are_deterministic() {
        let mut workspace = SamplingWorkspace::new(3).unwrap();
        for top_k in [Some(0), Some(4)] {
            assert!(matches!(
                process_error(
                    &mut workspace,
                    &[1.0, 1.0, 0.0],
                    SamplingParams {
                        top_k,
                        ..SamplingParams::default()
                    }
                ),
                SamplingError::InvalidTopK { .. }
            ));
        }

        let distribution = process(
            &mut workspace,
            &[1.0, 1.0, 0.0],
            SamplingParams {
                top_k: Some(1),
                ..SamplingParams::default()
            },
        );
        assert_eq!(distribution.support_size(), 1);
        assert_eq!(distribution.probability(0), Some(1.0));
        assert_eq!(distribution.probability(1), Some(0.0));

        let distribution = process(
            &mut workspace,
            &[1.0, 1.0, 0.0],
            SamplingParams {
                top_k: Some(3),
                ..SamplingParams::default()
            },
        );
        assert_eq!(distribution.support_size(), 3);
    }

    #[test]
    fn top_p_keeps_the_minimal_sorted_prefix_and_accepts_one() {
        let mut workspace = SamplingWorkspace::new(3).unwrap();
        let distribution = process(
            &mut workspace,
            &[2.0, 1.0, 0.0],
            SamplingParams {
                top_p: Some(0.75),
                ..SamplingParams::default()
            },
        );
        assert_eq!(distribution.support_size(), 2);
        assert!(distribution.probability(0).unwrap() > 0.0);
        assert!(distribution.probability(1).unwrap() > 0.0);
        assert_eq!(distribution.probability(2), Some(0.0));

        let distribution = process(
            &mut workspace,
            &[2.0, 1.0, 0.0],
            SamplingParams {
                top_p: Some(1.0),
                ..SamplingParams::default()
            },
        );
        assert_eq!(distribution.support_size(), 3);
    }

    #[test]
    fn invalid_float_parameters_are_rejected() {
        let mut workspace = SamplingWorkspace::new(2).unwrap();
        for temperature in [-1.0, f32::INFINITY, f32::NAN] {
            assert!(matches!(
                process_error(
                    &mut workspace,
                    &[0.0, 1.0],
                    SamplingParams {
                        temperature,
                        ..SamplingParams::default()
                    }
                ),
                SamplingError::InvalidTemperature { .. }
            ));
        }
        for top_p in [0.0, -0.1, 1.1, f64::INFINITY, f64::NAN] {
            assert!(matches!(
                process_error(
                    &mut workspace,
                    &[0.0, 1.0],
                    SamplingParams {
                        top_p: Some(top_p),
                        ..SamplingParams::default()
                    }
                ),
                SamplingError::InvalidTopP { .. }
            ));
        }
        for repetition_penalty in [0.0, -1.0, f32::INFINITY, f32::NAN] {
            assert!(matches!(
                process_error(
                    &mut workspace,
                    &[0.0, 1.0],
                    SamplingParams {
                        repetition_penalty,
                        ..SamplingParams::default()
                    }
                ),
                SamplingError::InvalidRepetitionPenalty { .. }
            ));
        }
    }

    #[test]
    fn probability_and_log_probability_views_use_stable_f64_normalization() {
        let mut workspace = SamplingWorkspace::new(3).unwrap();
        let distribution = process(
            &mut workspace,
            &[10_000.0, 9_984.0, -10_000.0],
            SamplingParams::default(),
        );
        let sum: f64 = distribution.probabilities().iter().sum();
        assert!((sum - 1.0).abs() < 1.0e-15);
        assert!(distribution.probability(0).unwrap().is_finite());
        assert!(distribution.log_probability(0).unwrap().is_finite());
        assert_eq!(distribution.probability(99), None);
        assert_eq!(distribution.log_probability(99), None);
        for token_id in [0, 1] {
            let probability = distribution.probability(token_id).unwrap();
            let log_probability = distribution.log_probability(token_id).unwrap();
            assert!((probability.ln() - log_probability).abs() < 1.0e-15);
        }
    }

    #[test]
    fn categorical_walks_ascending_ids_and_consumes_exactly_one_word() {
        let mut workspace = SamplingWorkspace::new(4).unwrap();
        let distribution = process(&mut workspace, &[0.0; 4], SamplingParams::default());

        let cases = [
            (0, 0),
            (u32::MAX / 4, 0),
            (u32::MAX / 2, 1),
            (u32::MAX / 2 + 1, 2),
            (u32::MAX, 3),
        ];
        for (word, expected_token) in cases {
            let words = [word];
            let mut rng = ScriptedRng {
                words: &words,
                cursor: 0,
                calls: 0,
                fail: false,
            };
            let result = distribution.sample(&mut rng).unwrap();
            assert_eq!(result.token_id(), expected_token);
            assert_eq!(rng.calls, 1);
            assert_eq!(rng.cursor, 1);
        }
    }

    #[test]
    fn errors_happen_before_draw_and_rng_errors_propagate() {
        let mut workspace = SamplingWorkspace::new(2).unwrap();
        let mut rng = ScriptedRng {
            words: &[],
            cursor: 0,
            calls: 0,
            fail: false,
        };
        let failure = workspace
            .sample_bf16_native(
                &[],
                TokenConstraints::AllowAll,
                &[],
                SamplingParams::default(),
                &mut rng,
            )
            .unwrap_err();
        assert!(matches!(failure, SamplingFailure::Processing(_)));
        assert_eq!(rng.calls, 0);

        rng.fail = true;
        let failure = workspace
            .sample_bf16_native(
                &bf16_bytes(&[0.0, 1.0]),
                TokenConstraints::AllowAll,
                &[],
                SamplingParams::default(),
                &mut rng,
            )
            .unwrap_err();
        assert_eq!(failure, SamplingFailure::Rng(ScriptedError));
        assert_eq!(rng.calls, 1);
    }

    /// The order the workspace used before packed keys: every candidate
    /// sorted by its logit with the ID tie-break.
    fn comparator_order(logits: &[f64], candidates: &[usize]) -> Vec<usize> {
        let mut order = candidates.to_vec();
        order.sort_unstable_by(|left, right| {
            super::finite_cmp(logits[*right], logits[*left]).then_with(|| left.cmp(right))
        });
        order
    }

    /// Top-p as it was before terms were shared between equal logits.
    fn legacy_top_p(workspace: &mut SamplingWorkspace, support_size: usize, top_p: f64) -> usize {
        if top_p >= 1.0 {
            return support_size;
        }
        let candidates = &workspace.candidate_ids[..support_size];
        let maximum = workspace.processed_logits[candidates[0]];
        let total = candidates.iter().fold(0.0, |sum, &token_id| {
            sum + (workspace.processed_logits[token_id] - maximum).exp()
        });
        let threshold = top_p * total;
        let mut cumulative = 0.0;
        let mut retained = 0;
        for &token_id in candidates {
            cumulative += (workspace.processed_logits[token_id] - maximum).exp();
            retained += 1;
            if cumulative >= threshold {
                break;
            }
        }
        for &token_id in &workspace.candidate_ids[retained..support_size] {
            workspace.processed_logits[token_id] = f64::NEG_INFINITY;
        }
        retained
    }

    /// Normalization as it was before terms were shared between equal logits.
    fn legacy_normalize(workspace: &mut SamplingWorkspace, support_size: usize) {
        let candidates = &workspace.candidate_ids[..support_size];
        let maximum = candidates
            .iter()
            .map(|&token_id| workspace.processed_logits[token_id])
            .fold(f64::NEG_INFINITY, f64::max);
        let normalization_sum = candidates.iter().fold(0.0, |sum, &token_id| {
            sum + (workspace.processed_logits[token_id] - maximum).exp()
        });
        let log_shifted_sum = normalization_sum.ln();
        for &token_id in candidates {
            let log_probability =
                (workspace.processed_logits[token_id] - maximum) - log_shifted_sum;
            workspace.log_probabilities[token_id] = log_probability;
            workspace.probabilities[token_id] = log_probability.exp();
        }
    }

    struct XorShift(u64);

    impl XorShift {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    #[test]
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    fn packed_key_order_matches_the_comparator_sort() {
        let mut rng = XorShift(0x9E37_79B9_7F4A_7C15);
        for case in 0..400_usize {
            let vocabulary = 1 + (rng.next() % 600) as usize;
            let mut workspace = SamplingWorkspace::new(vocabulary).unwrap();
            // Few distinct values, both zeros and both signs, so ties are common.
            let palette = [-3.5, -1.0, -0.0, 0.0, 0.25, 1.0, 7.0, -1e-300, 1e300];
            for token_id in 0..vocabulary {
                workspace.processed_logits[token_id] = if case % 2 == 0 {
                    palette[(rng.next() % palette.len() as u64) as usize]
                } else {
                    (rng.next() % 2001) as f64 / 7.0 - 140.0
                };
            }
            // A masked subset leaves gaps in the candidate IDs.
            let mut candidate_count = 0;
            for token_id in 0..vocabulary {
                if case % 3 != 0 || rng.next() % 4 != 0 {
                    workspace.candidate_ids[candidate_count] = token_id;
                    candidate_count += 1;
                }
            }
            if candidate_count == 0 {
                continue;
            }
            let expected = comparator_order(
                &workspace.processed_logits,
                &workspace.candidate_ids[..candidate_count],
            );
            let support = match rng.next() % 3 {
                0 => candidate_count,
                1 => 1 + (rng.next() as usize % candidate_count),
                _ => 1,
            };
            workspace.order_candidates(candidate_count, support);
            let ordered = &workspace.candidate_ids[..candidate_count];
            assert_eq!(&ordered[..support], &expected[..support], "case {case}");
            let mut rest = ordered[support..].to_vec();
            let mut expected_rest = expected[support..].to_vec();
            rest.sort_unstable();
            expected_rest.sort_unstable();
            assert_eq!(rest, expected_rest, "case {case}");
        }
    }

    #[test]
    fn sampled_distributions_match_the_comparator_sort() {
        let mut rng = XorShift(0x2545_F491_4F6C_DD1D);
        for case in 0..240_usize {
            let vocabulary = 64 + (rng.next() % 3000) as usize;
            let values: Vec<f32> = (0..vocabulary)
                .map(|_| match rng.next() % 43 {
                    41 => -0.0,
                    42 => 0.0,
                    step => f32::from(u8::try_from(step).unwrap()) / 4.0 - 5.0,
                })
                .collect();
            let params = SamplingParams {
                temperature: [0.3, 0.7, 1.0, 1.7][case % 4],
                top_k: [None, Some(1), Some(5), Some(vocabulary)][(case / 4) % 4],
                top_p: [None, Some(0.5), Some(0.9), Some(1.0)][(case / 16) % 4],
                repetition_penalty: if case % 5 == 0 { 1.3 } else { 1.0 },
            };
            let history: Vec<u32> = (0..u32::try_from(vocabulary / 7).unwrap()).collect();
            let mut workspace = SamplingWorkspace::new(vocabulary).unwrap();
            let distribution = workspace
                .process_bf16_native(
                    &bf16_bytes(&values),
                    TokenConstraints::AllowAll,
                    &history,
                    params,
                )
                .unwrap();
            let processed: Vec<u64> = distribution
                .probabilities()
                .iter()
                .chain(distribution.log_probabilities())
                .chain(distribution.processed_logits())
                .map(|value| value.to_bits())
                .collect();
            let support = distribution.support_size();

            // Reference: the same processing with the comparator sort. Every
            // value is a multiple of 1/4 in [-5, 5], so BF16 holds it exactly.
            let mut reference = SamplingWorkspace::new(vocabulary).unwrap();
            let raw_logits: Vec<f64> = values
                .iter()
                .enumerate()
                .map(|(token_id, &value)| {
                    let mut logit = f64::from(value);
                    if token_id < history.len() {
                        logit = if logit > 0.0 {
                            logit / f64::from(params.repetition_penalty)
                        } else if logit < 0.0 {
                            logit * f64::from(params.repetition_penalty)
                        } else {
                            logit
                        };
                    }
                    logit * (1.0 / f64::from(params.temperature))
                })
                .collect();
            let order = comparator_order(&raw_logits, &(0..vocabulary).collect::<Vec<_>>());
            reference.processed_logits.copy_from_slice(&raw_logits);
            reference.probabilities.fill(0.0);
            reference.log_probabilities.fill(f64::NEG_INFINITY);
            reference.candidate_ids[..vocabulary].copy_from_slice(&order);
            let mut reference_support = params.top_k.unwrap_or(vocabulary).min(vocabulary);
            for &token_id in &order[reference_support..] {
                reference.processed_logits[token_id] = f64::NEG_INFINITY;
            }
            if let Some(top_p) = params.top_p {
                reference_support = legacy_top_p(&mut reference, reference_support, top_p);
            }
            legacy_normalize(&mut reference, reference_support);
            let expected: Vec<u64> = reference
                .probabilities
                .iter()
                .chain(&reference.log_probabilities)
                .chain(&reference.processed_logits)
                .map(|value| value.to_bits())
                .collect();
            assert_eq!(support, reference_support, "case {case}");
            assert!(
                processed == expected,
                "case {case}: distribution bits differ"
            );
        }
    }

    /// `cargo test -p riley-runtime --release --lib -- --ignored --nocapture
    /// candidate_ordering_speed` prints, per row at a Qwen vocabulary, the
    /// ordering step against the comparator sort it replaced, and the whole
    /// processing pass.
    #[test]
    #[ignore = "timing only"]
    #[allow(clippy::cast_precision_loss)]
    fn candidate_ordering_speed() {
        const VOCABULARY: usize = 152_064;
        const ROWS: u32 = 20;
        let mut rng = XorShift(7);
        let values: Vec<f32> = (0..VOCABULARY)
            .map(|_| (rng.next() % 4000) as f32 / 200.0 - 10.0)
            .collect();
        let bytes = bf16_bytes(&values);
        let scaled: Vec<f64> = values.iter().map(|&value| f64::from(value) / 0.7).collect();
        let all: Vec<usize> = (0..VOCABULARY).collect();
        let mut workspace = SamplingWorkspace::new(VOCABULARY).unwrap();
        let per_row =
            |start: std::time::Instant| start.elapsed().as_secs_f64() * 1e3 / f64::from(ROWS);
        for (label, top_k, top_p) in [
            ("top_p 0.9", None, Some(0.9)),
            ("top_k 50", Some(50), None),
            ("top_k 50, top_p 0.9", Some(50), Some(0.9)),
            ("neither", None, None),
        ] {
            let support = top_k.unwrap_or(VOCABULARY);
            let start = std::time::Instant::now();
            for _ in 0..ROWS {
                workspace.processed_logits.copy_from_slice(&scaled);
                workspace.candidate_ids.copy_from_slice(&all);
                workspace.order_candidates(VOCABULARY, support);
            }
            let packed = per_row(start);
            let start = std::time::Instant::now();
            for _ in 0..ROWS {
                workspace.processed_logits.copy_from_slice(&scaled);
                std::hint::black_box(comparator_order(&workspace.processed_logits, &all));
            }
            let comparator = per_row(start);
            let params = SamplingParams {
                temperature: 0.7,
                top_k,
                top_p,
                ..SamplingParams::default()
            };
            let start = std::time::Instant::now();
            for _ in 0..ROWS {
                workspace
                    .process_bf16_native(&bytes, TokenConstraints::AllowAll, &[], params)
                    .unwrap();
            }
            let whole = per_row(start);
            println!(
                "{label}: ordering {packed:.2} ms/row (comparator sort {comparator:.2}); whole pass {whole:.2} ms/row"
            );
        }
    }

    #[test]
    fn repeated_processing_preserves_all_preallocated_capacities() {
        let mut workspace = SamplingWorkspace::new(8).unwrap();
        let capacities = (
            workspace.processed_logits.capacity(),
            workspace.probabilities.capacity(),
            workspace.log_probabilities.capacity(),
            workspace.candidate_ids.capacity(),
            workspace.history_seen.capacity(),
        );
        for top_k in 1..=8 {
            let distribution = process(
                &mut workspace,
                &[0.0; 8],
                SamplingParams {
                    top_k: Some(top_k),
                    top_p: Some(0.9),
                    ..SamplingParams::default()
                },
            );
            assert!(distribution.support_size() <= top_k);
        }
        assert_eq!(
            capacities,
            (
                workspace.processed_logits.capacity(),
                workspace.probabilities.capacity(),
                workspace.log_probabilities.capacity(),
                workspace.candidate_ids.capacity(),
                workspace.history_seen.capacity(),
            )
        );
    }

    fn process_error(
        workspace: &mut SamplingWorkspace,
        values: &[f32],
        params: SamplingParams,
    ) -> SamplingError {
        workspace
            .process_bf16_native(&bf16_bytes(values), TokenConstraints::AllowAll, &[], params)
            .unwrap_err()
    }

    #[test]
    fn greedy_fast_path_matches_the_full_pipeline() {
        let vocabulary = 257;
        let mut workspace = SamplingWorkspace::new(vocabulary).expect("workspace");
        let params = SamplingParams {
            temperature: 0.0,
            top_k: None,
            top_p: Some(1.0),
            repetition_penalty: 1.0,
        };
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        for case in 0..400 {
            let mut logits = Vec::with_capacity(vocabulary * 2);
            let mut mask = vec![false; vocabulary];
            for (token, allowed) in mask.iter_mut().enumerate() {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                // A small value alphabet forces ties, signed zeros included.
                let value = [-2.5_f32, -0.0, 0.0, 1.25, 3.0][(state % 5) as usize];
                let bits = (value.to_bits() >> 16) as u16;
                logits.extend_from_slice(&bits.to_ne_bytes());
                *allowed = case % 7 == 0 || (state >> 9) % 3 != 0 || token == case % vocabulary;
            }
            for constraints in [
                TokenConstraints::AllowAll,
                TokenConstraints::AllowedMask(&mask),
            ] {
                let fast = workspace
                    .greedy_bf16_native(&logits, constraints, &[3, 5], params)
                    .expect("fast path")
                    .expect("greedy request");
                let mut rng = NeverRng { calls: 0 };
                let full = workspace
                    .sample_bf16_native(&logits, constraints, &[3, 5], params, &mut rng)
                    .expect("full path");
                assert_eq!(fast, full);
            }
        }
        // A non-finite logit is reported identically, even when it is masked.
        let mut logits = vec![0_u8; vocabulary * 2];
        logits[2 * 9..2 * 9 + 2].copy_from_slice(&0x7f80_u16.to_ne_bytes());
        logits[2 * 40..2 * 40 + 2].copy_from_slice(&0xffc1_u16.to_ne_bytes());
        let mut mask = vec![true; vocabulary];
        mask[9] = false;
        let fast = workspace
            .greedy_bf16_native(&logits, TokenConstraints::AllowedMask(&mask), &[], params)
            .expect_err("non-finite row");
        let full = workspace
            .process_bf16_native(&logits, TokenConstraints::AllowedMask(&mask), &[], params)
            .map(|_| ())
            .expect_err("non-finite row");
        assert_eq!(format!("{fast:?}"), format!("{full:?}"));
        let all_masked = vec![false; vocabulary];
        let zeros = vec![0_u8; vocabulary * 2];
        assert_eq!(
            format!(
                "{:?}",
                workspace.greedy_bf16_native(
                    &zeros,
                    TokenConstraints::AllowedMask(&all_masked),
                    &[],
                    params
                )
            ),
            format!(
                "{:?}",
                workspace
                    .process_bf16_native(
                        &zeros,
                        TokenConstraints::AllowedMask(&all_masked),
                        &[],
                        params
                    )
                    .map(|_| None::<super::SamplingResult>)
            )
        );
        let penalized = SamplingParams {
            repetition_penalty: 1.5,
            ..params
        };
        let logits = vec![0_u8; vocabulary * 2];
        assert_eq!(
            workspace
                .greedy_bf16_native(&logits, TokenConstraints::AllowAll, &[], penalized)
                .expect("declined"),
            None
        );
    }
}
