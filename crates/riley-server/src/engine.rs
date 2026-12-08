//! Bounded inference worker and request-local streaming protocol.
//!
//! The HTTP layer never owns scheduler or CUDA state.  It submits one
//! transport-independent request through a bounded command queue and receives
//! ordered events through a request-local bounded channel.  Cancellation is a
//! request-local atomic bit, so disconnect handling does not depend on finding
//! spare capacity in the command queue.

use std::collections::BTreeMap;
use std::error;
use std::fmt;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{
    self, Receiver, RecvError, RecvTimeoutError, SyncSender, TryRecvError, TrySendError,
};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use riley_runtime::host_trace;
use riley_scheduler::SchedulerMetricsSnapshot;

use crate::domain::{
    FinishReason, GenerationEvent, GenerationRequest, ModelMetadata, RequestMetadata,
    ServiceErrorClass,
};

// Complete prompt prefill preserves this profile's request GEMM geometry.
#[cfg(any(feature = "cuda", test))]
fn owned_prefill_shape_valid(owned: bool, prompt: usize, batch: usize, chunk: usize) -> bool {
    !owned || (prompt <= batch && prompt <= chunk)
}

const REQUEST_LIVE: u8 = 0;
const REQUEST_CANCELLED: u8 = 1;
const REQUEST_TERMINAL: u8 = 2;
const REQUEST_CANCELLING: u8 = 3;

const LIFECYCLE_STARTING: u8 = 0;
const LIFECYCLE_READY: u8 = 1;
const LIFECYCLE_DRAINING: u8 = 2;
const LIFECYCLE_STOPPED: u8 = 3;
const LIFECYCLE_FAILED: u8 = 4;

/// Stable worker-local request key.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct EngineRequestId(u64);

impl EngineRequestId {
    /// Numeric identity used only inside the process.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Fixed bounds and timing policy for one inference worker.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EngineConfig {
    /// Number of admission commands that may wait for the worker.
    pub command_queue_capacity: usize,
    /// Number of events buffered independently for each request.
    pub event_channel_capacity: usize,
    /// Maximum requests retained by the engine protocol at once.
    pub max_inflight_requests: usize,
    /// Maximum time a submitter waits for backend admission.
    pub admission_timeout: Duration,
    /// Worker wait between empty backend ticks.
    pub idle_poll_interval: Duration,
    /// Publish an iteration's events after the next iteration has been
    /// submitted to the GPU (or at once when no iteration follows) instead of
    /// before planning it. Same events in the same per-request order; a token
    /// reaches its stream a fraction of a millisecond later and the GPU does
    /// not wait for the publication.
    pub publish_after_submit: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            command_queue_capacity: 256,
            event_channel_capacity: 16,
            max_inflight_requests: 256,
            admission_timeout: Duration::from_secs(5),
            idle_poll_interval: Duration::from_millis(1),
            publish_after_submit: false,
        }
    }
}

impl EngineConfig {
    fn validate(self) -> Result<Self, EngineError> {
        if self.command_queue_capacity == 0 {
            return Err(EngineError::InvalidConfiguration {
                field: "command_queue_capacity",
                reason: "must be at least one",
            });
        }
        if self.event_channel_capacity == 0 {
            return Err(EngineError::InvalidConfiguration {
                field: "event_channel_capacity",
                reason: "must be at least one",
            });
        }
        if self.max_inflight_requests == 0 {
            return Err(EngineError::InvalidConfiguration {
                field: "max_inflight_requests",
                reason: "must be at least one",
            });
        }
        if self.admission_timeout.is_zero() {
            return Err(EngineError::InvalidConfiguration {
                field: "admission_timeout",
                reason: "must be non-zero",
            });
        }
        if self.idle_poll_interval.is_zero() {
            return Err(EngineError::InvalidConfiguration {
                field: "idle_poll_interval",
                reason: "must be non-zero",
            });
        }
        Ok(self)
    }
}

/// Sanitized engine failure suitable for HTTP status mapping.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum EngineError {
    /// A cold engine setting is invalid.
    InvalidConfiguration {
        /// Invalid field.
        field: &'static str,
        /// Stable explanation.
        reason: &'static str,
    },
    /// A request selected a model other than the loaded model.
    ModelNotFound,
    /// Bounded admission capacity is exhausted.
    Overloaded,
    /// The worker did not finish admission before the configured deadline.
    Timeout,
    /// Admission is disabled because shutdown has started.
    ShuttingDown,
    /// The worker stopped unexpectedly.
    WorkerUnavailable,
    /// A request violated a model/backend invariant.
    InvalidRequest,
    /// A non-sensitive internal failure classification.
    Internal,
}

impl EngineError {
    /// Stable service error class when this failure can be represented by a
    /// generation event.
    #[must_use]
    pub const fn service_class(&self) -> ServiceErrorClass {
        match self {
            Self::Overloaded => ServiceErrorClass::Overloaded,
            Self::Timeout => ServiceErrorClass::Timeout,
            Self::ShuttingDown => ServiceErrorClass::ShuttingDown,
            Self::ModelNotFound | Self::InvalidRequest => ServiceErrorClass::InvalidRequest,
            Self::InvalidConfiguration { .. } | Self::WorkerUnavailable | Self::Internal => {
                ServiceErrorClass::Internal
            }
        }
    }
}

impl fmt::Display for EngineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfiguration { field, reason } => {
                write!(formatter, "invalid engine configuration {field}: {reason}")
            }
            Self::ModelNotFound => formatter.write_str("requested model is not loaded"),
            Self::Overloaded => formatter.write_str("inference admission is overloaded"),
            Self::Timeout => formatter.write_str("inference admission timed out"),
            Self::ShuttingDown => formatter.write_str("inference engine is shutting down"),
            Self::WorkerUnavailable => formatter.write_str("inference worker is unavailable"),
            Self::InvalidRequest => formatter.write_str("generation request is invalid"),
            Self::Internal => formatter.write_str("internal inference failure"),
        }
    }
}

impl error::Error for EngineError {}

/// Internal backend failure.  `detail` is retained for server-side diagnostics
/// and is never copied into [`GenerationEvent`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BackendError {
    class: ServiceErrorClass,
    detail: String,
}

impl BackendError {
    /// Creates a backend failure with a sanitized public class and private
    /// diagnostic detail.
    #[must_use]
    pub fn new(class: ServiceErrorClass, detail: impl Into<String>) -> Self {
        Self {
            class,
            detail: detail.into(),
        }
    }

    /// Public event classification.
    #[must_use]
    pub const fn class(&self) -> ServiceErrorClass {
        self.class
    }

    /// Server-side diagnostic.  HTTP encoders must not expose this string.
    #[must_use]
    pub fn detail(&self) -> &str {
        &self.detail
    }
}

impl fmt::Display for BackendError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "backend {:?}: {}", self.class, self.detail)
    }
}

impl error::Error for BackendError {}

#[cfg(any(feature = "cuda", test))]
fn private_request_error(operation: &'static str) -> BackendError {
    BackendError::new(ServiceErrorClass::InvalidRequest, operation)
}

#[cfg(any(feature = "cuda", test))]
fn visible_utf8_prefix(bytes: &[u8]) -> &str {
    let valid_length =
        std::str::from_utf8(bytes).map_or_else(|source| source.valid_up_to(), str::len);
    std::str::from_utf8(&bytes[..valid_length]).unwrap_or("")
}

/// One event returned by a backend after its state transition is committed.
#[derive(Clone, Debug, PartialEq)]
pub struct BackendEvent {
    request_id: EngineRequestId,
    event: GenerationEvent,
}

impl BackendEvent {
    /// Associates an ordered domain event with a worker request.
    #[must_use]
    pub const fn new(request_id: EngineRequestId, event: GenerationEvent) -> Self {
        Self { request_id, event }
    }

    /// Target request.
    #[must_use]
    pub const fn request_id(&self) -> EngineRequestId {
        self.request_id
    }

    /// Borrowed domain event.
    #[must_use]
    pub const fn event(&self) -> &GenerationEvent {
        &self.event
    }

    fn into_parts(self) -> (EngineRequestId, GenerationEvent) {
        (self.request_id, self.event)
    }
}

/// Backend protocol owned and called exclusively by the inference worker.
///
/// `step` must return token events only after the backend's authoritative
/// scheduler commit succeeds.  A call must be finite so cancellation and
/// shutdown are observed at iteration boundaries.
pub trait EngineBackend: 'static {
    /// Whether this backend publishes authoritative committed model token IDs.
    /// Text-only and mock backends reject opt-in token requests by default.
    #[must_use]
    fn supports_token_ids(&self) -> bool {
        false
    }

    /// Whether grammars and log probabilities are honored. A backend that
    /// cannot honor them must refuse the request, not ignore the field.
    #[must_use]
    fn supports_token_constraints(&self) -> bool {
        false
    }

    /// Validates, tokenizes, and admits a request into backend-owned state.
    ///
    /// # Errors
    ///
    /// Returns a request-scoped admission failure without retaining the key.
    fn admit(
        &mut self,
        request_id: EngineRequestId,
        metadata: &RequestMetadata,
        request: &GenerationRequest,
    ) -> Result<(), BackendError>;

    /// Immutable tokenizer that submitters may run before admission, keeping
    /// prompt encoding off the engine thread.
    #[must_use]
    fn prompt_tokenizer(&self) -> Option<Arc<dyn riley_model::Tokenizer>> {
        None
    }

    /// Admits a request whose prompt was already encoded by `prompt_tokenizer`
    /// with the options `admit` uses.
    ///
    /// # Errors
    ///
    /// Same as `admit`.
    fn admit_tokenized(
        &mut self,
        request_id: EngineRequestId,
        metadata: &RequestMetadata,
        request: &GenerationRequest,
        prompt_token_ids: Vec<u32>,
    ) -> Result<(), BackendError> {
        let _ = prompt_token_ids;
        self.admit(request_id, metadata, request)
    }

    /// Cancels queued or active work at a safe iteration boundary.
    ///
    /// Returned events are published in vector order.
    ///
    /// # Errors
    ///
    /// Returns when backend ownership cannot be safely reclaimed.
    fn cancel(&mut self, request_id: EngineRequestId) -> Result<Vec<BackendEvent>, BackendError>;

    /// Advances at most one finite backend iteration.
    ///
    /// # Errors
    ///
    /// Returns a fatal backend error.  The worker fails all live requests and
    /// enters shutdown.
    fn step(&mut self) -> Result<Vec<BackendEvent>, BackendError>;

    /// Whether no admitted work remains.
    #[must_use]
    fn is_idle(&self) -> bool;

    /// Returns the scheduler's sanitized, bounded operational snapshot when
    /// the backend owns one.
    ///
    /// # Errors
    ///
    /// Returns when the backend cannot produce a consistent snapshot.
    fn metrics_snapshot(&self) -> Result<EngineMetricsSnapshot, BackendError> {
        Ok(EngineMetricsSnapshot::default())
    }

    /// Returns metrics captured only after a successful explicit shutdown.
    #[must_use]
    fn final_metrics_snapshot(&self) -> EngineMetricsSnapshot {
        EngineMetricsSnapshot::default()
    }

    /// Returns C02 shutdown metrics captured only after every owned native
    /// resource has closed successfully. `None` means this backend cannot
    /// prove the C02 source contract.
    #[must_use]
    fn final_c02_metrics_snapshot(&self) -> Option<C02CaptureMetrics> {
        None
    }

    /// Cancels remaining work and explicitly closes owned resources.
    ///
    /// # Errors
    ///
    /// Returns after attempting backend cleanup when an ownership or device
    /// close failed.
    fn shutdown(&mut self) -> Result<Vec<BackendEvent>, BackendError>;
}

struct RequestControl {
    cancellation: Arc<AtomicU8>,
    events: SyncSender<GenerationEvent>,
    stats: Arc<EngineStats>,
}

impl RequestControl {
    fn publish_terminal(&self, event: GenerationEvent) {
        // A cancellation can suppress committed tokens before they reach the
        // consumer. Decide which terminal result wins before sending it.
        let state = self.cancellation.swap(REQUEST_TERMINAL, Ordering::AcqRel);
        let event = match (state, event) {
            (
                REQUEST_CANCELLED | REQUEST_CANCELLING,
                GenerationEvent::Finished {
                    reason: FinishReason::Stop | FinishReason::Length,
                    usage,
                },
            ) => GenerationEvent::Finished {
                reason: FinishReason::Cancelled,
                usage,
            },
            (_, event) => event,
        };
        let _ = self.events.try_send(event);
    }
}

impl Drop for RequestControl {
    fn drop(&mut self) {
        self.stats.active_requests.fetch_sub(1, Ordering::AcqRel);
    }
}

// Keep independent protocol flags and bounded owned messages explicit.
#[allow(clippy::large_enum_variant)]
enum Command {
    Submit {
        request_id: EngineRequestId,
        metadata: RequestMetadata,
        request: GenerationRequest,
        cancellation: Arc<AtomicU8>,
        events: SyncSender<GenerationEvent>,
        admitted: SyncSender<Result<(), EngineError>>,
        prompt_token_ids: Option<Vec<u32>>,
    },
    Metrics {
        response: SyncSender<Result<EngineMetricsSnapshot, EngineError>>,
    },
    Wake,
}

struct Lifecycle {
    state: AtomicU8,
    notification_lock: Mutex<()>,
    notification: Condvar,
}

impl Lifecycle {
    fn new() -> Self {
        Self {
            state: AtomicU8::new(LIFECYCLE_STARTING),
            notification_lock: Mutex::new(()),
            notification: Condvar::new(),
        }
    }

    fn load(&self) -> u8 {
        self.state.load(Ordering::Acquire)
    }

    fn store(&self, state: u8) {
        self.state.store(state, Ordering::Release);
        self.notification.notify_all();
    }

    fn begin_shutdown(&self) {
        let _ = self.state.compare_exchange(
            LIFECYCLE_READY,
            LIFECYCLE_DRAINING,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        self.notification.notify_all();
    }

    fn wait_until(&self, deadline: Duration, predicate: impl Fn(u8) -> bool) -> bool {
        if predicate(self.load()) {
            return true;
        }
        let guard = match self.notification_lock.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        let (_guard, _) = match self
            .notification
            .wait_timeout_while(guard, deadline, |()| !predicate(self.load()))
        {
            Ok(result) => result,
            Err(poisoned) => poisoned.into_inner(),
        };
        predicate(self.load())
    }
}

struct EngineInner {
    config: EngineConfig,
    model: ModelMetadata,
    commands: SyncSender<Command>,
    lifecycle: Arc<Lifecycle>,
    next_request_id: AtomicU64,
    stats: Arc<EngineStats>,
    worker: Mutex<Option<JoinHandle<()>>>,
    prompt_tokenizer: Arc<OnceLock<Arc<dyn riley_model::Tokenizer>>>,
}

struct EngineStats {
    active_requests: AtomicUsize,
    waiting_requests: AtomicUsize,
    final_metrics: Mutex<Option<EngineMetricsSnapshot>>,
    final_c02_metrics: Mutex<Option<C02CaptureMetrics>>,
}

impl Default for EngineStats {
    fn default() -> Self {
        Self {
            active_requests: AtomicUsize::new(0),
            waiting_requests: AtomicUsize::new(0),
            final_metrics: Mutex::new(None),
            final_c02_metrics: Mutex::new(None),
        }
    }
}

impl EngineStats {
    fn store_final_metrics(&self, metrics: &EngineMetricsSnapshot) {
        *self
            .final_metrics
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(*metrics);
    }

    fn final_metrics(&self) -> Option<EngineMetricsSnapshot> {
        *self
            .final_metrics
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn store_final_c02_metrics(&self, metrics: C02CaptureMetrics) {
        *self
            .final_c02_metrics
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(metrics);
    }

    fn final_c02_metrics(&self) -> Option<C02CaptureMetrics> {
        *self
            .final_c02_metrics
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// Cloneable handle to the single inference worker.
#[derive(Clone)]
pub struct InferenceEngine {
    inner: Arc<EngineInner>,
}

/// Short compatibility name used by the service layer.
pub type Engine = InferenceEngine;

/// Lock-free lifecycle and bounded-load snapshot for readiness endpoints.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EngineStatus {
    /// Worker initialization completed successfully.
    pub ready: bool,
    /// New admissions are currently accepted.
    pub accepting: bool,
    /// Requests admitted into the backend.
    pub active_requests: usize,
    /// Submit commands waiting for backend admission.
    pub waiting_requests: usize,
}

/// Native allocation gauges sampled from the backend's owned CUDA context.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct EngineAllocationMetrics {
    /// Bytes in live device allocations.
    pub device_live_bytes: u64,
    /// Number of live device allocations.
    pub device_live_allocations: u64,
    /// Bytes in live pinned-host allocations.
    pub pinned_host_live_bytes: u64,
    /// Number of live pinned-host allocations.
    pub pinned_host_live_allocations: u64,
}

/// Maximum number of cold-prepared dense-row buckets exposed by one engine.
///
/// This mirrors the runtime executor's fixed inline capacity without making
/// the no-CUDA server API depend on CUDA-only runtime types.
pub const ENGINE_BATCH_SHAPE_BUCKET_CAPACITY: usize = 24;

/// Backend selected for one scheduler-committed sampling operation.
///
/// This is deliberately narrower than the cold runtime configuration: it
/// records the source-owned, per-iteration sampling choice only. In
/// particular, `CpuNormative` is not an executor/attention/GEMM fallback.
#[cfg(any(feature = "cuda", feature = "server", test))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum C02SamplingBackend {
    /// The normative host logits-processing and categorical sampler.
    CpuNormative,
    /// Exact device-side greedy token selection.
    GpuGreedy,
}

#[cfg(any(feature = "cuda", feature = "server", test))]
impl C02SamplingBackend {
    /// Stable C02 audit spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CpuNormative => "cpu-normative",
            Self::GpuGreedy => "gpu-greedy",
        }
    }
}

/// Typed reason why an iteration did not use device-side greedy selection.
#[cfg(any(feature = "cuda", feature = "server", test))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum C02GpuGreedyIneligibility {
    /// The cold profile configured CPU sampling rather than GPU greedy.
    GpuGreedyNotConfigured,
    /// The tokenizer cannot address every executor vocabulary token.
    AddressableVocabularyMismatch,
    /// At least one output request requested a non-zero temperature.
    NonZeroTemperature,
    /// At least one output request requested a repetition penalty.
    RepetitionPenalty,
    /// At least one output request needs a finish-token mask.
    FinishTokenMask,
    /// At least one output request has a grammar or wants log probabilities.
    RequestLogits,
}

#[cfg(any(feature = "cuda", feature = "server", test))]
impl C02GpuGreedyIneligibility {
    /// Stable C02 audit spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GpuGreedyNotConfigured => "gpu-greedy-not-configured",
            Self::AddressableVocabularyMismatch => "addressable-vocabulary-mismatch",
            Self::NonZeroTemperature => "nonzero-temperature",
            Self::RepetitionPenalty => "repetition-penalty",
            Self::FinishTokenMask => "finish-token-mask",
            Self::RequestLogits => "request-logits",
        }
    }
}

/// One typed sampling selection retained only after the scheduler commit.
#[cfg(any(feature = "cuda", feature = "server", test))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct C02CommittedSamplingSelection {
    /// Scheduler-issued immutable iteration identity.
    pub iteration_id: u64,
    /// Sampling backend configured by the cold runtime profile.
    pub configured_backend: C02SamplingBackend,
    /// Backend actually used for this committed output token.
    pub selected_backend: C02SamplingBackend,
    /// Why GPU greedy was ineligible, when CPU was selected.
    pub ineligibility_reason: Option<C02GpuGreedyIneligibility>,
    /// Always true for exported records; staged selections are never exported.
    pub committed: bool,
}

/// One committed token and its public delivery delta retained in a C02 audit record.
#[cfg(any(feature = "cuda", feature = "server", test))]
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct C02GenerationAuditToken {
    /// Token accepted by the scheduler-committed generation state.
    pub token_id: u32,
    /// Public response delta associated with this token.
    ///
    /// This is not a token-wise detokenization: delivery may suppress special
    /// tokens, withhold an incomplete UTF-8 sequence, or omit stop content.
    pub emitted_text_delta: String,
}

/// Transport mode of the source-issued request represented by an audit record.
#[cfg(any(feature = "cuda", feature = "server", test))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum C02GenerationAuditDeliveryMode {
    /// One aggregate JSON completion response.
    NonStream,
    /// An SSE completion response.
    Stream,
}

#[cfg(any(feature = "cuda", feature = "server", test))]
impl C02GenerationAuditDeliveryMode {
    /// Stable C02 audit spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NonStream => "non-stream",
            Self::Stream => "stream",
        }
    }
}

/// Complete source-owned terminal audit payload for one successful request.
#[cfg(any(feature = "cuda", feature = "server", test))]
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct C02GenerationAuditRecord {
    /// Source-issued public completion ID.
    pub server_request_id: String,
    /// Request transport mode retained for raw public-response binding.
    pub delivery_mode: C02GenerationAuditDeliveryMode,
    /// Exact tokenized prompt accepted by the runtime.
    pub prompt_token_ids: Vec<u32>,
    /// Every scheduler-committed generated token in order.
    pub committed_output_tokens: Vec<C02GenerationAuditToken>,
    /// One source-owned selection for every committed output token in order.
    pub sampling_selections: Vec<C02CommittedSamplingSelection>,
    /// True only when every audited selection was sampled from a plan with
    /// exactly one output slot. This is source-only provenance for the
    /// distinct native-fallback leaf; it is intentionally not serialized
    /// into the general generation-audit schema.
    pub native_fallback_attribution_complete: bool,
    /// Successful terminal reason; C02 records only `stop` or `length`.
    pub finish_reason: crate::domain::FinishReason,
    /// Exact terminal token accounting.
    pub usage: crate::domain::TokenUsage,
}

/// Durable sink used by the CUDA worker after an authoritative commit.
///
/// A sink error is a backend error: the worker must not publish a successful
/// C02 request whose source-owned audit record could not be created.
#[cfg(any(feature = "cuda", feature = "server", test))]
pub trait C02GenerationAuditSink: Send + Sync {
    /// Creates the terminal record without replacing an existing one.
    ///
    /// # Errors
    /// Returns an error if validation or durable record/grammar creation fails.
    fn write_record(&self, record: C02GenerationAuditRecord) -> Result<(), String>;
}

#[cfg(any(feature = "cuda", test))]
fn gpu_greedy_ineligibility(
    gpu_greedy_configured: bool,
    exact_vocabulary: bool,
    temperature: f32,
    repetition_penalty: f32,
    has_finish_token_mask: bool,
) -> Option<C02GpuGreedyIneligibility> {
    if !gpu_greedy_configured {
        Some(C02GpuGreedyIneligibility::GpuGreedyNotConfigured)
    } else if !exact_vocabulary {
        Some(C02GpuGreedyIneligibility::AddressableVocabularyMismatch)
    } else if temperature != 0.0 {
        Some(C02GpuGreedyIneligibility::NonZeroTemperature)
    } else if repetition_penalty.to_bits() != 1.0_f32.to_bits() {
        Some(C02GpuGreedyIneligibility::RepetitionPenalty)
    } else if has_finish_token_mask {
        Some(C02GpuGreedyIneligibility::FinishTokenMask)
    } else {
        None
    }
}

/// Promotes a staged selection only after `Scheduler::complete_iteration`
/// has reported success. Callers discard the `None` result on abort or commit
/// failure, so it cannot become a terminal C02 audit record.
#[cfg(any(feature = "cuda", test))]
fn selection_after_scheduler_commit(
    selection: C02CommittedSamplingSelection,
    scheduler_commit_succeeded: bool,
) -> Option<C02CommittedSamplingSelection> {
    scheduler_commit_succeeded.then_some(C02CommittedSamplingSelection {
        committed: true,
        ..selection
    })
}

/// A batch-wide CPU sampling decision is request-local only when the
/// scheduler plan has exactly one output slot. With multiple slots, another
/// request can make GPU greedy ineligible for the whole iteration.
#[cfg(any(feature = "cuda", test))]
#[must_use]
const fn c02_native_fallback_request_is_local(output_slot_count: usize) -> bool {
    output_slot_count == 1
}

/// Active and selected dense-row facts for the latest committed iteration.
#[allow(clippy::struct_field_names)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct EngineBatchShapeObservation {
    /// Flattened input-token rows executed by the runtime.
    pub active_rows: usize,
    /// Cold-prepared dense rows selected for execution.
    pub selected_dense_rows: usize,
    /// Inactive rows executed only to fill the selected dense shape.
    pub padding_rows: usize,
}

/// Committed execution counters and GPU latency for one dense-row bucket.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct EngineBatchShapeBucketMetrics {
    /// Exact dense-row count represented by this bucket.
    pub dense_rows: usize,
    /// Successfully committed iterations that selected this bucket.
    pub hit_count: u64,
    /// Committed iterations with one CUDA-event latency sample.
    pub latency_sample_count: u64,
    /// Sum of committed GPU execution durations in nanoseconds.
    pub gpu_execution_ns_total: u64,
    /// Largest committed GPU execution duration in nanoseconds.
    pub gpu_execution_ns_maximum: u64,
    /// Most recent committed GPU execution duration in nanoseconds.
    pub gpu_execution_ns_last: u64,
}

impl EngineBatchShapeBucketMetrics {
    /// Mean committed GPU execution duration in nanoseconds.
    #[must_use]
    pub const fn gpu_execution_ns_average(self) -> Option<u64> {
        if self.latency_sample_count == 0 {
            None
        } else {
            Some(self.gpu_execution_ns_total / self.latency_sample_count)
        }
    }
}

/// Cumulative work from committed iterations of one scheduling phase.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Serialize)]
pub struct IterationWork {
    /// Number of committed iterations in this phase.
    pub iterations: u64,
    /// Prompt rows processed, excluding tokens adopted from the prefix cache.
    pub prefill_tokens: u64,
    /// Decode input rows processed.
    pub decode_tokens: u64,
    /// Sum of runtime-reported GPU execution time, in nanoseconds.
    pub gpu_execution_ns: u64,
}

/// Mutually exclusive iteration groups. Mixed time covers the whole batch.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Serialize)]
pub struct IterationWorkByPhase {
    /// Iterations with only prefill input tokens.
    pub prefill_only: IterationWork,
    /// Iterations with only decode input tokens.
    pub decode_only: IterationWork,
    /// Iterations with both prefill and decode input tokens.
    pub mixed: IterationWork,
}

#[cfg(any(feature = "cuda", test))]
impl IterationWorkByPhase {
    fn record(&mut self, sample: riley_scheduler::IterationMetricSample) -> Option<()> {
        let phase = match (sample.prefill_tokens, sample.decode_tokens) {
            (0, 0) => return None,
            (_, 0) => &mut self.prefill_only,
            (0, _) => &mut self.decode_only,
            _ => &mut self.mixed,
        };
        *phase = IterationWork {
            iterations: phase.iterations.checked_add(1)?,
            prefill_tokens: phase
                .prefill_tokens
                .checked_add(u64::try_from(sample.prefill_tokens).ok()?)?,
            decode_tokens: phase
                .decode_tokens
                .checked_add(u64::try_from(sample.decode_tokens).ok()?)?,
            gpu_execution_ns: phase
                .gpu_execution_ns
                .checked_add(sample.gpu_execution_ns)?,
        };
        Some(())
    }
}

/// Fixed-capacity batch-shape metrics collected on the exclusive CUDA worker.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EngineBatchShapeMetricsSnapshot {
    /// Sticky signal that a non-authoritative shape metric could not be updated.
    pub metrics_degraded: bool,
    /// Committed input tokens and GPU time grouped by iteration phase.
    pub by_phase: IterationWorkByPhase,
    /// Latest successfully committed iteration, or none before the first hit.
    pub last: Option<EngineBatchShapeObservation>,
    /// Number of valid entries in [`Self::buckets`].
    pub bucket_count: usize,
    /// Cold-prepared buckets followed by zeroed unused entries.
    pub buckets: [EngineBatchShapeBucketMetrics; ENGINE_BATCH_SHAPE_BUCKET_CAPACITY],
}

impl Default for EngineBatchShapeMetricsSnapshot {
    fn default() -> Self {
        Self {
            metrics_degraded: false,
            by_phase: IterationWorkByPhase::default(),
            last: None,
            bucket_count: 0,
            buckets: [EngineBatchShapeBucketMetrics::default(); ENGINE_BATCH_SHAPE_BUCKET_CAPACITY],
        }
    }
}

impl EngineBatchShapeMetricsSnapshot {
    /// Cold-prepared bucket entries in ascending dense-row order.
    #[must_use]
    pub fn prepared_buckets(&self) -> &[EngineBatchShapeBucketMetrics] {
        self.buckets
            .split_at(self.bucket_count.min(ENGINE_BATCH_SHAPE_BUCKET_CAPACITY))
            .0
    }
}

#[cfg(any(feature = "cuda", test))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct BatchShapeExecutionSample {
    active_rows: usize,
    selected_dense_rows: usize,
    padding_rows: usize,
    gpu_execution_ns: u64,
}

#[cfg(any(feature = "cuda", test))]
fn prepare_batch_shape_metrics(
    dense_rows: impl ExactSizeIterator<Item = usize>,
) -> Result<EngineBatchShapeMetricsSnapshot, &'static str> {
    let bucket_count = dense_rows.len();
    if bucket_count == 0 {
        return Err("batch-shape metrics require at least one prepared bucket");
    }
    if bucket_count > ENGINE_BATCH_SHAPE_BUCKET_CAPACITY {
        return Err("batch-shape metrics exceed the fixed bucket capacity");
    }
    let mut snapshot = EngineBatchShapeMetricsSnapshot {
        bucket_count,
        ..EngineBatchShapeMetricsSnapshot::default()
    };
    let mut previous = 0_usize;
    for (index, dense_rows) in dense_rows.enumerate() {
        if dense_rows == 0 || dense_rows <= previous {
            return Err("batch-shape metric buckets must be positive and strictly increasing");
        }
        snapshot.buckets[index].dense_rows = dense_rows;
        previous = dense_rows;
    }
    Ok(snapshot)
}

/// Records only a scheduler-committed iteration. Staged execution facts are
/// intentionally discarded when sampling, result construction, or scheduler
/// commit fails before an iteration metric is produced.
#[cfg(any(feature = "cuda", test))]
fn record_committed_batch_shape(
    snapshot: &mut EngineBatchShapeMetricsSnapshot,
    staged: Option<BatchShapeExecutionSample>,
    iteration_metric_recorded: bool,
) {
    if !iteration_metric_recorded {
        return;
    }
    let Some(staged) = staged else {
        snapshot.metrics_degraded = true;
        return;
    };
    if staged.active_rows == 0
        || staged.active_rows > staged.selected_dense_rows
        || staged.selected_dense_rows - staged.active_rows != staged.padding_rows
    {
        snapshot.metrics_degraded = true;
        return;
    }
    let Some(bucket_index) = snapshot
        .prepared_buckets()
        .iter()
        .position(|bucket| bucket.dense_rows == staged.selected_dense_rows)
    else {
        snapshot.metrics_degraded = true;
        return;
    };
    let bucket = snapshot.buckets[bucket_index];
    let Some(next_hit_count) = bucket.hit_count.checked_add(1) else {
        snapshot.metrics_degraded = true;
        return;
    };
    let Some(next_latency_sample_count) = bucket.latency_sample_count.checked_add(1) else {
        snapshot.metrics_degraded = true;
        return;
    };
    let Some(next_gpu_execution_ns_total) = bucket
        .gpu_execution_ns_total
        .checked_add(staged.gpu_execution_ns)
    else {
        snapshot.metrics_degraded = true;
        return;
    };

    snapshot.buckets[bucket_index] = EngineBatchShapeBucketMetrics {
        dense_rows: bucket.dense_rows,
        hit_count: next_hit_count,
        latency_sample_count: next_latency_sample_count,
        gpu_execution_ns_total: next_gpu_execution_ns_total,
        gpu_execution_ns_maximum: bucket.gpu_execution_ns_maximum.max(staged.gpu_execution_ns),
        gpu_execution_ns_last: staged.gpu_execution_ns,
    };
    snapshot.last = Some(EngineBatchShapeObservation {
        active_rows: staged.active_rows,
        selected_dense_rows: staged.selected_dense_rows,
        padding_rows: staged.padding_rows,
    });
}

/// Cache occupancy and lifetime counters sampled by the backend worker.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Serialize)]
pub struct EnginePrefixCacheMetrics {
    /// Full KV blocks listed in the prefix cache.
    pub retained_blocks: u64,
    /// Prompt tokens adopted from cached blocks since scheduler startup.
    pub hit_tokens: u64,
    /// Blocks removed to make room in the cache or KV pool since startup.
    pub evicted_blocks: u64,
    /// Sticky signal that a non-authoritative scheduler metric update failed.
    pub metrics_degraded: bool,
}

impl From<&SchedulerMetricsSnapshot> for EnginePrefixCacheMetrics {
    fn from(snapshot: &SchedulerMetricsSnapshot) -> Self {
        Self {
            retained_blocks: u64::try_from(snapshot.gauges.prefix_cache_blocks).unwrap_or(u64::MAX),
            hit_tokens: snapshot.prefix_cache_hit_tokens,
            evicted_blocks: snapshot.prefix_cache_evicted_blocks,
            metrics_degraded: snapshot.metrics_degraded,
        }
    }
}

/// Bounded operational snapshot produced on the exclusive backend worker.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct EngineMetricsSnapshot {
    /// Scheduler counters, gauges, and fixed-window p95 values when available.
    pub scheduler: Option<SchedulerMetricsSnapshot>,
    /// Count of aging overrides, retained for the shutdown snapshot.
    pub aging_overrides: u64,
    /// Committed CUDA batch-shape counters and latency when available.
    pub batch_shapes: Option<EngineBatchShapeMetricsSnapshot>,
    /// Prefix-cache metrics retained independently of the full scheduler snapshot.
    pub prefix_cache: EnginePrefixCacheMetrics,
    /// CUDA allocation gauges when a native context is active.
    pub allocation: Option<EngineAllocationMetrics>,
}

/// Source-owned terminal and live request counters exported by the narrow C02
/// capture contract. Historical terminal counters intentionally remain
/// visible during quiescence; only live ownership is required to reach zero.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct C02RequestStateMetrics {
    pub active: u64,
    pub pending_requests: u64,
    pub completed: u64,
    pub failed: u64,
    pub cancelled: u64,
    pub capacity_rejections: u64,
}

/// Source-owned KV-pool ownership partition exported by C02.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct C02KvBlockMetrics {
    pub free: u64,
    pub reserved: u64,
    pub active: u64,
}

/// Native allocation facts captured from the exclusively owned CUDA context.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct C02AllocationMetrics {
    pub device_live_count: u64,
    pub device_live_bytes: u64,
    pub pinned_live_count: u64,
    pub pinned_live_bytes: u64,
}

/// Source-owned shutdown facts that must all prove quiescence before a C02
/// completion marker can be created.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct C02QuiescenceMetrics {
    pub completion_outbox: u64,
    pub outstanding_iterations: u64,
    pub riley_owned_live_allocations: u64,
    pub worker_accepting: bool,
    pub scheduler_accepting: bool,
}

/// Typed, source-owned C02 metrics. This type deliberately contains no
/// generic service counters or saturating conversions: it is built only from
/// the scheduler and the owned CUDA allocation context.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct C02CaptureMetrics {
    pub request_states: C02RequestStateMetrics,
    pub kv_blocks: C02KvBlockMetrics,
    pub allocation: C02AllocationMetrics,
    pub quiescence: C02QuiescenceMetrics,
}

impl C02CaptureMetrics {
    /// Maps one live engine snapshot into the closed C02 source contract.
    ///
    /// # Errors
    ///
    /// Returns when the backend did not provide source-owned scheduler and
    /// allocation facts, or when their checked ownership relationships cannot
    /// be represented faithfully.
    pub fn from_engine_snapshot(
        status: EngineStatus,
        snapshot: EngineMetricsSnapshot,
    ) -> Result<Self, &'static str> {
        let scheduler = snapshot
            .scheduler
            .ok_or("C02 metrics require a scheduler snapshot")?;
        let allocation = snapshot
            .allocation
            .ok_or("C02 metrics require an allocation snapshot")?;
        Self::from_source_snapshots(status.accepting, scheduler, allocation)
    }

    /// Maps authoritative scheduler and allocation snapshots without reading
    /// any state concurrently with their owners.
    ///
    /// # Errors
    ///
    /// Returns when a source metric is degraded, violates its checked
    /// ownership partition, or cannot be represented as a C02 counter.
    pub fn from_source_snapshots(
        worker_accepting: bool,
        scheduler: SchedulerMetricsSnapshot,
        allocation: EngineAllocationMetrics,
    ) -> Result<Self, &'static str> {
        if scheduler.metrics_degraded {
            return Err("C02 metrics refuse degraded scheduler observations");
        }
        let gauges = scheduler.gauges;
        let reserved = gauges
            .promised_kv_blocks
            .checked_sub(gauges.allocated_kv_blocks)
            .ok_or("C02 metrics saw allocated KV blocks above promised blocks")?;
        let free = gauges
            .physical_kv_blocks
            .checked_sub(gauges.promised_kv_blocks)
            .ok_or("C02 metrics saw promised KV blocks above physical blocks")?;
        let riley_owned_live_allocations = allocation
            .device_live_allocations
            .checked_add(allocation.pinned_host_live_allocations)
            .ok_or("C02 metrics allocation count overflowed")?;
        Ok(Self {
            request_states: C02RequestStateMetrics {
                active: c02_usize_to_u64(gauges.active_sequences)?,
                pending_requests: c02_usize_to_u64(gauges.waiting_requests)?,
                completed: scheduler.requests_finished,
                failed: scheduler.requests_failed,
                cancelled: scheduler.requests_cancelled,
                capacity_rejections: scheduler.requests_rejected,
            },
            kv_blocks: C02KvBlockMetrics {
                free: c02_usize_to_u64(free)?,
                reserved: c02_usize_to_u64(reserved)?,
                active: c02_usize_to_u64(gauges.allocated_kv_blocks)?,
            },
            allocation: C02AllocationMetrics {
                device_live_count: allocation.device_live_allocations,
                device_live_bytes: allocation.device_live_bytes,
                pinned_live_count: allocation.pinned_host_live_allocations,
                pinned_live_bytes: allocation.pinned_host_live_bytes,
            },
            quiescence: C02QuiescenceMetrics {
                completion_outbox: c02_usize_to_u64(gauges.pending_completions)?,
                outstanding_iterations: c02_usize_to_u64(gauges.outstanding_iterations)?,
                riley_owned_live_allocations,
                worker_accepting,
                scheduler_accepting: gauges.accepting,
            },
        })
    }

    /// Whether every source-owned live ownership gauge proves shutdown
    /// quiescence. Historical terminal request counters intentionally do not
    /// participate in this predicate.
    #[must_use]
    pub const fn is_quiescent(self) -> bool {
        self.request_states.active == 0
            && self.request_states.pending_requests == 0
            && self.kv_blocks.active == 0
            && self.kv_blocks.reserved == 0
            && self.allocation.device_live_count == 0
            && self.allocation.device_live_bytes == 0
            && self.allocation.pinned_live_count == 0
            && self.allocation.pinned_live_bytes == 0
            && self.quiescence.completion_outbox == 0
            && self.quiescence.outstanding_iterations == 0
            && self.quiescence.riley_owned_live_allocations == 0
            && !self.quiescence.worker_accepting
            && !self.quiescence.scheduler_accepting
    }
}

fn c02_usize_to_u64(value: usize) -> Result<u64, &'static str> {
    u64::try_from(value).map_err(|_| "C02 metrics counter exceeds u64")
}

impl fmt::Debug for InferenceEngine {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("InferenceEngine")
            .field("model", &self.inner.model)
            .field("config", &self.inner.config)
            .field("ready", &self.is_ready())
            .finish_non_exhaustive()
    }
}

impl InferenceEngine {
    /// Starts one worker and transfers exclusive backend ownership to it.
    ///
    /// # Errors
    ///
    /// Returns for invalid engine/model metadata or host thread creation.
    pub fn start<B: EngineBackend + Send>(
        model: ModelMetadata,
        config: EngineConfig,
        backend: B,
    ) -> Result<Self, EngineError> {
        Self::start_with_factory(model, config, move || Ok(backend))
    }

    // Construct thread-confined graph owners on the worker that replays and
    // destroys them. Only the cold resources/factory cross the thread boundary.
    fn start_with_factory<B: EngineBackend>(
        model: ModelMetadata,
        config: EngineConfig,
        factory: impl FnOnce() -> Result<B, BackendError> + Send + 'static,
    ) -> Result<Self, EngineError> {
        model
            .validate()
            .map_err(|_| EngineError::InvalidConfiguration {
                field: "model",
                reason: "model metadata is invalid",
            })?;
        let config = config.validate()?;
        let (command_tx, command_rx) = mpsc::sync_channel(config.command_queue_capacity);
        let lifecycle = Arc::new(Lifecycle::new());
        let worker_lifecycle = Arc::clone(&lifecycle);
        let stats = Arc::new(EngineStats::default());
        let worker_stats = Arc::clone(&stats);
        let prompt_tokenizer = Arc::new(OnceLock::new());
        let worker_tokenizer = Arc::clone(&prompt_tokenizer);
        let worker = thread::Builder::new()
            .name("riley-engine".to_owned())
            .spawn(move || {
                let backend = match factory() {
                    Ok(backend) => backend,
                    Err(error) => {
                        eprintln!("riley backend preparation failed: {}", error.detail());
                        worker_lifecycle.store(LIFECYCLE_FAILED);
                        return;
                    }
                };
                // Published before the worker reports ready.
                if let Some(tokenizer) = backend.prompt_tokenizer() {
                    let _ = worker_tokenizer.set(tokenizer);
                }
                worker_main(
                    backend,
                    config,
                    &command_rx,
                    &worker_lifecycle,
                    &worker_stats,
                );
            })
            .map_err(|_| EngineError::Internal)?;
        let inner = Arc::new(EngineInner {
            config,
            model,
            commands: command_tx,
            lifecycle,
            next_request_id: AtomicU64::new(1),
            stats,
            worker: Mutex::new(Some(worker)),
            prompt_tokenizer,
        });
        let engine = Self { inner };
        if !engine
            .inner
            .lifecycle
            .wait_until(config.admission_timeout, |state| {
                state != LIFECYCLE_STARTING
            })
        {
            engine.begin_shutdown();
            return Err(EngineError::Timeout);
        }
        if !engine.is_ready() {
            return Err(EngineError::WorkerUnavailable);
        }
        Ok(engine)
    }

    /// Public metadata for the loaded model.
    #[must_use]
    pub fn model_metadata(&self) -> &ModelMetadata {
        &self.inner.model
    }

    /// Whether the worker currently accepts new work.
    #[must_use]
    pub fn is_ready(&self) -> bool {
        self.inner.lifecycle.load() == LIFECYCLE_READY
    }

    /// Current lifecycle and bounded admission counts.
    #[must_use]
    pub fn status(&self) -> EngineStatus {
        let lifecycle = self.inner.lifecycle.load();
        EngineStatus {
            ready: lifecycle == LIFECYCLE_READY,
            accepting: lifecycle == LIFECYCLE_READY,
            active_requests: self.inner.stats.active_requests.load(Ordering::Acquire),
            waiting_requests: self.inner.stats.waiting_requests.load(Ordering::Acquire),
        }
    }

    /// Requests one bounded operational metrics snapshot from the worker.
    ///
    /// Backends without a scheduler or CUDA context leave those fields empty.
    /// The request shares the bounded command queue and never reads backend
    /// state concurrently with an execution iteration.
    ///
    /// # Errors
    ///
    /// Returns for overload, shutdown, worker failure, or a snapshot timeout.
    pub fn metrics_snapshot(&self) -> Result<EngineMetricsSnapshot, EngineError> {
        if !self.is_ready() {
            return Err(match self.inner.lifecycle.load() {
                LIFECYCLE_DRAINING | LIFECYCLE_STOPPED => EngineError::ShuttingDown,
                _ => EngineError::WorkerUnavailable,
            });
        }
        let (response, receiver) = mpsc::sync_channel(1);
        match self.inner.commands.try_send(Command::Metrics { response }) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) => return Err(EngineError::Overloaded),
            Err(TrySendError::Disconnected(_)) => return Err(EngineError::WorkerUnavailable),
        }
        receiver
            .recv_timeout(
                self.inner
                    .config
                    .admission_timeout
                    .min(Duration::from_millis(250)),
            )
            .map_err(|error| match error {
                RecvTimeoutError::Timeout => EngineError::Timeout,
                RecvTimeoutError::Disconnected => EngineError::WorkerUnavailable,
            })?
    }

    /// Returns the backend snapshot captured after successful explicit close.
    #[must_use]
    pub fn final_metrics_snapshot(&self) -> Option<EngineMetricsSnapshot> {
        self.inner.stats.final_metrics()
    }

    /// Returns one source-owned C02 live snapshot serialized through the
    /// exclusive backend worker.
    ///
    /// # Errors
    ///
    /// Returns when the worker is unavailable or the backend cannot provide
    /// complete, non-degraded scheduler and allocation facts.
    pub fn c02_metrics_snapshot(&self) -> Result<C02CaptureMetrics, EngineError> {
        let status = self.status();
        let snapshot = self.metrics_snapshot()?;
        C02CaptureMetrics::from_engine_snapshot(status, snapshot).map_err(|_| EngineError::Internal)
    }

    /// Returns C02 metrics captured only after a successful explicit native
    /// resource close. `None` means shutdown evidence must fail closed.
    #[must_use]
    pub fn final_c02_metrics_snapshot(&self) -> Option<C02CaptureMetrics> {
        self.inner.stats.final_c02_metrics()
    }

    /// Submits one request without blocking on generation.
    ///
    /// Command admission is non-blocking; backend admission waits only for the
    /// configured finite timeout.  Dropping the returned handle atomically
    /// cancels the request.
    ///
    /// # Errors
    ///
    /// Returns for a model mismatch, bounded overload, admission timeout,
    /// invalid backend input, or shutdown.
    pub fn submit(&self, request: GenerationRequest) -> Result<GenerationHandle, EngineError> {
        if request.model_id != self.inner.model.model_id {
            return Err(EngineError::ModelNotFound);
        }
        if !self.is_ready() {
            return Err(match self.inner.lifecycle.load() {
                LIFECYCLE_DRAINING | LIFECYCLE_STOPPED => EngineError::ShuttingDown,
                _ => EngineError::WorkerUnavailable,
            });
        }
        let raw_id = self
            .inner
            .next_request_id
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |value| {
                value.checked_add(1)
            })
            .map_err(|_| EngineError::WorkerUnavailable)?;
        let request_id = EngineRequestId(raw_id);
        let metadata = RequestMetadata::new(
            format!("cmpl-{raw_id:016x}"),
            request.model_id.clone(),
            unix_seconds(),
        )
        .map_err(|_| EngineError::Internal)?;
        self.submit_with_metadata(request_id, metadata, request)
    }

    fn submit_with_metadata(
        &self,
        request_id: EngineRequestId,
        metadata: RequestMetadata,
        request: GenerationRequest,
    ) -> Result<GenerationHandle, EngineError> {
        let cancellation = Arc::new(AtomicU8::new(REQUEST_LIVE));
        let (event_tx, event_rx) = mpsc::sync_channel(self.inner.config.event_channel_capacity);
        let (admitted_tx, admitted_rx) = mpsc::sync_channel(1);
        // Encode on the submitting thread while the engine is serving others,
        // so admission does not stall their decode rows; an idle engine encodes
        // itself. A failure is left for admission to reproduce, so request
        // validation order and errors are unchanged.
        let engine_busy = self.inner.stats.active_requests.load(Ordering::Acquire) != 0;
        let prompt_tokenizer = self.inner.prompt_tokenizer.get().filter(|_| engine_busy);
        let prompt_token_ids = prompt_tokenizer.and_then(|tokenizer| {
            tokenizer
                .encode(
                    &request.prompt,
                    riley_model::EncodeOptions {
                        add_special_tokens: request.add_special_tokens,
                    },
                )
                .ok()
        });
        let command = Command::Submit {
            request_id,
            metadata: metadata.clone(),
            request,
            cancellation: Arc::clone(&cancellation),
            events: event_tx,
            admitted: admitted_tx,
            prompt_token_ids,
        };
        self.inner
            .stats
            .waiting_requests
            .fetch_add(1, Ordering::AcqRel);
        match self.inner.commands.try_send(command) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) => {
                self.inner
                    .stats
                    .waiting_requests
                    .fetch_sub(1, Ordering::AcqRel);
                return Err(EngineError::Overloaded);
            }
            Err(TrySendError::Disconnected(_)) => {
                self.inner
                    .stats
                    .waiting_requests
                    .fetch_sub(1, Ordering::AcqRel);
                return Err(EngineError::WorkerUnavailable);
            }
        }
        match admitted_rx.recv_timeout(self.inner.config.admission_timeout) {
            Ok(Ok(())) => Ok(GenerationHandle {
                request_id,
                metadata: Some(metadata),
                cancellation: Some(Arc::new(EngineCancellation {
                    state: cancellation,
                    wake: self.inner.commands.clone(),
                })),
                events: Some(event_rx),
            }),
            Ok(Err(error)) => Err(error),
            Err(RecvTimeoutError::Timeout) => {
                cancellation.store(REQUEST_CANCELLED, Ordering::Release);
                let _ = self.inner.commands.try_send(Command::Wake);
                Err(EngineError::Timeout)
            }
            Err(RecvTimeoutError::Disconnected) => Err(EngineError::WorkerUnavailable),
        }
    }

    /// Stops accepting requests.  The worker cancels outstanding requests at
    /// safe backend iteration boundaries and explicitly closes backend state.
    pub fn begin_shutdown(&self) {
        self.inner.lifecycle.begin_shutdown();
        let _ = self.inner.commands.try_send(Command::Wake);
    }

    /// Waits for graceful cleanup and joins the worker.
    ///
    /// # Errors
    ///
    /// Returns on timeout or backend/worker failure.
    pub fn shutdown(&self, timeout: Duration) -> Result<(), EngineError> {
        self.begin_shutdown();
        if !self.inner.lifecycle.wait_until(timeout, |state| {
            matches!(state, LIFECYCLE_STOPPED | LIFECYCLE_FAILED)
        }) {
            return Err(EngineError::Timeout);
        }
        let failed = self.inner.lifecycle.load() == LIFECYCLE_FAILED;
        let handle = match self.inner.worker.lock() {
            Ok(mut worker) => worker.take(),
            Err(poisoned) => poisoned.into_inner().take(),
        };
        if let Some(handle) = handle {
            handle.join().map_err(|_| EngineError::WorkerUnavailable)?;
        }
        if failed {
            Err(EngineError::Internal)
        } else {
            Ok(())
        }
    }
}

/// Receiver and cancellation guard for one generation request.
pub struct GenerationHandle {
    request_id: EngineRequestId,
    metadata: Option<RequestMetadata>,
    cancellation: Option<Arc<EngineCancellation>>,
    events: Option<Receiver<GenerationEvent>>,
}

/// Cloneable cancellation capability detached from the event receiver.
pub struct EngineCancellation {
    state: Arc<AtomicU8>,
    wake: SyncSender<Command>,
}

impl fmt::Debug for EngineCancellation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EngineCancellation")
            .field("cancelled", &self.is_cancelled())
            .finish_non_exhaustive()
    }
}

impl EngineCancellation {
    /// Requests cancellation without depending on command-queue capacity.
    pub fn cancel(&self) {
        let _ = self.state.compare_exchange(
            REQUEST_LIVE,
            REQUEST_CANCELLED,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        let _ = self.wake.try_send(Command::Wake);
    }

    /// Whether cancellation is requested or already being applied.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        matches!(
            self.state.load(Ordering::Acquire),
            REQUEST_CANCELLED | REQUEST_CANCELLING
        )
    }
}

impl fmt::Debug for GenerationHandle {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GenerationHandle")
            .field("request_id", &self.request_id)
            .field("metadata", &self.metadata())
            .field("cancelled", &self.is_cancelled())
            .finish_non_exhaustive()
    }
}

impl GenerationHandle {
    /// Worker-local numeric request identity.
    #[must_use]
    pub const fn request_id(&self) -> EngineRequestId {
        self.request_id
    }

    /// Stable API response metadata.
    ///
    /// # Panics
    ///
    /// Panics only after internal ownership has already been transferred with
    /// [`Self::into_parts`], which consumes the handle and cannot leave a
    /// callable value behind in safe Rust.
    #[must_use]
    pub fn metadata(&self) -> &RequestMetadata {
        self.metadata
            .as_ref()
            .expect("generation metadata is present until ownership transfer")
    }

    /// Atomically requests cancellation.  This succeeds even when the bounded
    /// command queue is full; the optional wake command only reduces latency.
    pub fn cancel(&self) {
        if let Some(cancellation) = &self.cancellation {
            cancellation.cancel();
        }
    }

    /// Whether cancellation was requested before a terminal event.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancellation
            .as_ref()
            .is_some_and(|cancellation| cancellation.is_cancelled())
    }

    /// Blocks until the next ordered event or worker disconnect.
    ///
    /// # Errors
    ///
    /// Returns after the worker drops this request's event sender.
    ///
    /// # Panics
    ///
    /// Panics only after the receiver has been transferred by the consuming
    /// [`Self::into_parts`] operation.
    pub fn recv(&self) -> Result<GenerationEvent, RecvError> {
        self.events
            .as_ref()
            .expect("generation receiver is present until ownership transfer")
            .recv()
    }

    /// Blocks for at most `timeout` for the next event.
    ///
    /// # Errors
    ///
    /// Distinguishes timeout from worker disconnect.
    ///
    /// # Panics
    ///
    /// Panics only after the receiver has been transferred by the consuming
    /// [`Self::into_parts`] operation.
    pub fn recv_timeout(&self, timeout: Duration) -> Result<GenerationEvent, RecvTimeoutError> {
        self.events
            .as_ref()
            .expect("generation receiver is present until ownership transfer")
            .recv_timeout(timeout)
    }

    /// Non-blocking event receive.
    ///
    /// # Errors
    ///
    /// Distinguishes an empty live channel from disconnect.
    ///
    /// # Panics
    ///
    /// Panics only after the receiver has been transferred by the consuming
    /// [`Self::into_parts`] operation.
    pub fn try_recv(&self) -> Result<GenerationEvent, TryRecvError> {
        self.events
            .as_ref()
            .expect("generation receiver is present until ownership transfer")
            .try_recv()
    }

    /// Transfers response metadata, the sole event receiver, and the detached
    /// cancellation capability to a service adapter.  The original drop guard
    /// is disarmed by the transfer.
    ///
    /// # Panics
    ///
    /// Panics only if an internal ownership field was previously taken, which
    /// cannot happen through the public safe API.
    #[must_use]
    pub fn into_parts(
        mut self,
    ) -> (
        RequestMetadata,
        Receiver<GenerationEvent>,
        Arc<EngineCancellation>,
    ) {
        let metadata = self
            .metadata
            .take()
            .expect("generation metadata can be transferred once");
        let events = self
            .events
            .take()
            .expect("generation receiver can be transferred once");
        let cancellation = self
            .cancellation
            .take()
            .expect("generation cancellation can be transferred once");
        (metadata, events, cancellation)
    }
}

impl Drop for GenerationHandle {
    fn drop(&mut self) {
        self.cancel();
    }
}

fn unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

/// One event of a finished iteration, held back until the next iteration has
/// been submitted (`EngineConfig::publish_after_submit`). It carries its own
/// stream and cancellation handles, so delivering it needs no engine state.
struct StagedEvent {
    request_id: EngineRequestId,
    event: GenerationEvent,
    events: SyncSender<GenerationEvent>,
    cancellation: Arc<AtomicU8>,
    /// The request's control block when the event is terminal: it has already
    /// left the engine's request map and is dropped once the event is sent.
    terminal: Option<RequestControl>,
}

#[derive(Default)]
struct Outbox {
    staged: Vec<StagedEvent>,
    /// Requests whose stream was full or gone at delivery; the engine thread
    /// cancels them after the iteration returns.
    slow_consumers: Vec<EngineRequestId>,
}

thread_local! {
    static OUTBOX: std::cell::RefCell<Outbox> = std::cell::RefCell::new(Outbox::default());
}

/// Moves `events` to the outbox. A terminal event removes its request from
/// `requests` now, so admission capacity and cancellation scans see the
/// request as finished before the event is delivered.
fn stage_events(
    requests: &mut BTreeMap<EngineRequestId, RequestControl>,
    events: Vec<BackendEvent>,
) {
    OUTBOX.with(|outbox| {
        let mut outbox = outbox.borrow_mut();
        for backend_event in events {
            let (request_id, event) = backend_event.into_parts();
            if matches!(&event, GenerationEvent::TokenDelta { text } if text.is_empty()) {
                continue;
            }
            let terminal = matches!(
                event,
                GenerationEvent::Finished { .. } | GenerationEvent::Failed { .. }
            );
            if terminal {
                if let Some(control) = requests.remove(&request_id) {
                    outbox.staged.push(StagedEvent {
                        request_id,
                        event,
                        events: control.events.clone(),
                        cancellation: Arc::clone(&control.cancellation),
                        terminal: Some(control),
                    });
                }
            } else if let Some(control) = requests.get(&request_id) {
                outbox.staged.push(StagedEvent {
                    request_id,
                    event,
                    events: control.events.clone(),
                    cancellation: Arc::clone(&control.cancellation),
                    terminal: None,
                });
            }
        }
    });
}

/// Sends every staged event with the rules of [`publish_events`]: a request
/// that was cancelled or reached a terminal event in the meantime gets no
/// further token, and a stream that cannot take a token marks its request for
/// cancellation.
fn deliver_staged_events() {
    OUTBOX.with(|outbox| {
        let mut outbox = outbox.borrow_mut();
        let staged = std::mem::take(&mut outbox.staged);
        for item in staged {
            let StagedEvent {
                request_id,
                event,
                events,
                cancellation,
                terminal,
            } = item;
            if let Some(control) = terminal {
                control.publish_terminal(event);
                continue;
            }
            if matches!(
                cancellation.load(Ordering::Acquire),
                REQUEST_CANCELLED | REQUEST_CANCELLING | REQUEST_TERMINAL
            ) {
                continue;
            }
            if events.try_send(event).is_err()
                && cancellation
                    .compare_exchange(
                        REQUEST_LIVE,
                        REQUEST_CANCELLING,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_ok()
            {
                outbox.slow_consumers.push(request_id);
            }
        }
    });
}

/// Delivers what is staged and cancels the requests whose stream could not
/// take a token, as [`publish_events`] does at once.
fn flush_staged_events<B: EngineBackend>(
    backend: &mut B,
    requests: &mut BTreeMap<EngineRequestId, RequestControl>,
) {
    deliver_staged_events();
    let slow_consumers =
        OUTBOX.with(|outbox| std::mem::take(&mut outbox.borrow_mut().slow_consumers));
    for request_id in slow_consumers {
        if !requests.contains_key(&request_id) {
            continue;
        }
        match backend.cancel(request_id) {
            Ok(events) => publish_events(backend, requests, events),
            Err(error) => {
                eprintln!(
                    "riley slow-consumer cancellation failure: {}",
                    error.detail()
                );
                if let Some(control) = requests.remove(&request_id) {
                    let _ = control.events.try_send(GenerationEvent::Failed {
                        class: error.class(),
                    });
                    control
                        .cancellation
                        .store(REQUEST_TERMINAL, Ordering::Release);
                }
            }
        }
    }
}

// Keep independent protocol flags and bounded owned messages explicit.
#[allow(clippy::too_many_lines)]
fn worker_main<B: EngineBackend>(
    mut backend: B,
    config: EngineConfig,
    commands: &Receiver<Command>,
    lifecycle: &Lifecycle,
    stats: &Arc<EngineStats>,
) {
    let mut requests = BTreeMap::<EngineRequestId, RequestControl>::new();
    lifecycle.store(LIFECYCLE_READY);
    let mut failed = false;
    let publish_after_submit = config.publish_after_submit;
    if publish_after_submit {
        riley_runtime::submit_hook::set(Some(deliver_staged_events));
    }

    loop {
        if lifecycle.load() == LIFECYCLE_DRAINING {
            if publish_after_submit {
                flush_staged_events(&mut backend, &mut requests);
            }
            reject_pending_commands(commands, stats);
            match backend.shutdown() {
                Ok(events) => {
                    publish_events(&mut backend, &mut requests, events);
                    stats.store_final_metrics(&backend.final_metrics_snapshot());
                    if let Some(metrics) = backend.final_c02_metrics_snapshot() {
                        stats.store_final_c02_metrics(metrics);
                    }
                }
                Err(error) => {
                    eprintln!("riley engine shutdown failure: {}", error.detail());
                    failed = true;
                }
            }
            fail_remaining(
                &mut requests,
                if failed {
                    ServiceErrorClass::Internal
                } else {
                    ServiceErrorClass::ShuttingDown
                },
            );
            break;
        }

        process_cancellations(&mut backend, &mut requests, lifecycle, &mut failed);
        if failed {
            lifecycle.store(LIFECYCLE_DRAINING);
            continue;
        }

        let mut received_command = false;
        loop {
            match commands.try_recv() {
                Ok(command) => {
                    received_command = true;
                    process_command(
                        command,
                        &mut backend,
                        &mut requests,
                        config.max_inflight_requests,
                        lifecycle,
                        stats,
                    );
                    process_cancellations(&mut backend, &mut requests, lifecycle, &mut failed);
                    if failed || lifecycle.load() == LIFECYCLE_DRAINING {
                        break;
                    }
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    lifecycle.store(LIFECYCLE_DRAINING);
                    break;
                }
            }
        }
        if failed || lifecycle.load() == LIFECYCLE_DRAINING {
            continue;
        }

        if !backend.is_idle() {
            host_trace::lap_here(host_trace::CANCEL_COMMANDS);
            let step = backend.step();
            if publish_after_submit {
                // Delivered already when the step submitted GPU work; this
                // covers a step that returned without submitting and cancels
                // the slow consumers found at delivery.
                flush_staged_events(&mut backend, &mut requests);
            }
            match step {
                Ok(events) => {
                    if publish_after_submit {
                        stage_events(&mut requests, events);
                        if backend.is_idle() {
                            // No iteration follows to carry the delivery.
                            flush_staged_events(&mut backend, &mut requests);
                        }
                    } else {
                        publish_events(&mut backend, &mut requests, events);
                    }
                    host_trace::lap_here(host_trace::PUBLISH);
                    host_trace::step_done();
                }
                Err(error) => {
                    eprintln!("riley engine backend failure: {}", error.detail());
                    fail_remaining(&mut requests, error.class());
                    failed = true;
                    lifecycle.store(LIFECYCLE_DRAINING);
                }
            }
            continue;
        }

        if received_command {
            continue;
        }
        match commands.recv_timeout(config.idle_poll_interval) {
            Ok(command) => process_command(
                command,
                &mut backend,
                &mut requests,
                config.max_inflight_requests,
                lifecycle,
                stats,
            ),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => lifecycle.store(LIFECYCLE_DRAINING),
        }
    }

    if publish_after_submit {
        riley_runtime::submit_hook::set(None);
    }
    stats.waiting_requests.store(0, Ordering::Release);
    lifecycle.store(if failed {
        LIFECYCLE_FAILED
    } else {
        LIFECYCLE_STOPPED
    });
}

fn process_command<B: EngineBackend>(
    command: Command,
    backend: &mut B,
    requests: &mut BTreeMap<EngineRequestId, RequestControl>,
    maximum_requests: usize,
    lifecycle: &Lifecycle,
    stats: &Arc<EngineStats>,
) {
    let Command::Submit {
        request_id,
        metadata,
        request,
        cancellation,
        events,
        admitted,
        prompt_token_ids,
    } = command
    else {
        if let Command::Metrics { response } = command {
            let result = backend.metrics_snapshot().map_err(|error| {
                eprintln!("riley metrics snapshot failure: {}", error.detail());
                EngineError::Internal
            });
            let _ = response.try_send(result);
        }
        return;
    };
    stats.waiting_requests.fetch_sub(1, Ordering::AcqRel);
    if lifecycle.load() != LIFECYCLE_READY {
        let _ = admitted.try_send(Err(EngineError::ShuttingDown));
        return;
    }
    if cancellation.load(Ordering::Acquire) != REQUEST_LIVE {
        let _ = admitted.try_send(Err(EngineError::Timeout));
        return;
    }
    if requests.len() >= maximum_requests {
        let _ = admitted.try_send(Err(EngineError::Overloaded));
        return;
    }
    if (request.include_token_ids && !backend.supports_token_ids())
        || ((request.grammar.is_some() || request.logprobs_top.is_some())
            && !backend.supports_token_constraints())
    {
        let _ = admitted.try_send(Err(EngineError::InvalidRequest));
        return;
    }
    let admission = match prompt_token_ids {
        Some(ids) => backend.admit_tokenized(request_id, &metadata, &request, ids),
        None => backend.admit(request_id, &metadata, &request),
    };
    match admission {
        Ok(()) => {
            let replaced = requests.insert(
                request_id,
                RequestControl {
                    cancellation,
                    events,
                    stats: Arc::clone(stats),
                },
            );
            debug_assert!(replaced.is_none());
            stats.active_requests.fetch_add(1, Ordering::AcqRel);
            let _ = admitted.try_send(Ok(()));
        }
        Err(error) => {
            eprintln!("riley request admission failure: {}", error.detail());
            let mapped = match error.class() {
                ServiceErrorClass::Overloaded => EngineError::Overloaded,
                ServiceErrorClass::Timeout | ServiceErrorClass::Cancelled => EngineError::Timeout,
                ServiceErrorClass::ShuttingDown => EngineError::ShuttingDown,
                ServiceErrorClass::InvalidRequest => EngineError::InvalidRequest,
                ServiceErrorClass::Internal => EngineError::Internal,
            };
            let _ = admitted.try_send(Err(mapped));
        }
    }
}

fn process_cancellations<B: EngineBackend>(
    backend: &mut B,
    requests: &mut BTreeMap<EngineRequestId, RequestControl>,
    lifecycle: &Lifecycle,
    failed: &mut bool,
) {
    let cancelled: Vec<_> = requests
        .iter()
        .filter_map(|(&request_id, control)| {
            control
                .cancellation
                .compare_exchange(
                    REQUEST_CANCELLED,
                    REQUEST_CANCELLING,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_ok()
                .then_some(request_id)
        })
        .collect();
    for request_id in cancelled {
        match backend.cancel(request_id) {
            Ok(events) => publish_events(backend, requests, events),
            Err(error) => {
                eprintln!("riley cancellation failure: {}", error.detail());
                fail_remaining(requests, error.class());
                *failed = true;
                lifecycle.store(LIFECYCLE_DRAINING);
                return;
            }
        }
    }
}

fn publish_events<B: EngineBackend>(
    backend: &mut B,
    requests: &mut BTreeMap<EngineRequestId, RequestControl>,
    events: Vec<BackendEvent>,
) {
    let mut cancel_after_publish = Vec::new();
    for backend_event in events {
        let (request_id, event) = backend_event.into_parts();
        let terminal = matches!(
            event,
            GenerationEvent::Finished { .. } | GenerationEvent::Failed { .. }
        );
        if terminal {
            if let Some(control) = requests.remove(&request_id) {
                control.publish_terminal(event);
            }
            continue;
        }
        let Some(control) = requests.get(&request_id) else {
            continue;
        };
        if matches!(
            control.cancellation.load(Ordering::Acquire),
            REQUEST_CANCELLED | REQUEST_CANCELLING
        ) {
            continue;
        }
        let sent = if matches!(&event, GenerationEvent::TokenDelta { text } if text.is_empty()) {
            true
        } else {
            match control.events.try_send(event) {
                Ok(()) => true,
                Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => false,
            }
        };
        if !sent
            && control
                .cancellation
                .compare_exchange(
                    REQUEST_LIVE,
                    REQUEST_CANCELLING,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_ok()
        {
            cancel_after_publish.push(request_id);
        }
    }
    for request_id in cancel_after_publish {
        match backend.cancel(request_id) {
            Ok(events) => publish_events(backend, requests, events),
            Err(error) => {
                eprintln!(
                    "riley slow-consumer cancellation failure: {}",
                    error.detail()
                );
                if let Some(control) = requests.remove(&request_id) {
                    let _ = control.events.try_send(GenerationEvent::Failed {
                        class: error.class(),
                    });
                    control
                        .cancellation
                        .store(REQUEST_TERMINAL, Ordering::Release);
                }
            }
        }
    }
}

fn fail_remaining(
    requests: &mut BTreeMap<EngineRequestId, RequestControl>,
    class: ServiceErrorClass,
) {
    for (_, control) in std::mem::take(requests) {
        let _ = control.events.try_send(GenerationEvent::Failed { class });
        control
            .cancellation
            .store(REQUEST_TERMINAL, Ordering::Release);
    }
}

fn reject_pending_commands(commands: &Receiver<Command>, stats: &EngineStats) {
    loop {
        match commands.try_recv() {
            Ok(Command::Submit { admitted, .. }) => {
                stats.waiting_requests.fetch_sub(1, Ordering::AcqRel);
                let _ = admitted.try_send(Err(EngineError::ShuttingDown));
            }
            Ok(Command::Metrics { response }) => {
                let _ = response.try_send(Err(EngineError::ShuttingDown));
            }
            Ok(Command::Wake) => {}
            Err(TryRecvError::Empty | TryRecvError::Disconnected) => break,
        }
    }
}

impl crate::service::RequestCancellation for EngineCancellation {
    fn cancel(&self) {
        Self::cancel(self);
    }
}

impl crate::service::CompletionBackend for InferenceEngine {
    fn model_metadata(&self) -> ModelMetadata {
        InferenceEngine::model_metadata(self).clone()
    }

    fn status(&self) -> crate::service::BackendStatus {
        let status = InferenceEngine::status(self);
        crate::service::BackendStatus {
            ready: status.ready,
            accepting: status.accepting,
            active_requests: status.active_requests,
            waiting_requests: status.waiting_requests,
        }
    }

    fn metrics_snapshot(&self) -> Result<EngineMetricsSnapshot, ServiceErrorClass> {
        InferenceEngine::metrics_snapshot(self).map_err(|error| error.service_class())
    }

    fn final_metrics_snapshot(&self) -> Option<EngineMetricsSnapshot> {
        InferenceEngine::final_metrics_snapshot(self)
    }

    fn c02_metrics_snapshot(&self) -> Result<C02CaptureMetrics, ServiceErrorClass> {
        InferenceEngine::c02_metrics_snapshot(self).map_err(|error| error.service_class())
    }

    fn final_c02_metrics_snapshot(&self) -> Option<C02CaptureMetrics> {
        InferenceEngine::final_c02_metrics_snapshot(self)
    }

    fn submit(
        &self,
        request: GenerationRequest,
    ) -> Result<crate::service::SubmittedRequest, ServiceErrorClass> {
        let handle =
            InferenceEngine::submit(self, request).map_err(|error| error.service_class())?;
        let (metadata, events, cancellation) = handle.into_parts();
        let cancellation: Arc<dyn crate::service::RequestCancellation> = cancellation;
        Ok(crate::service::SubmittedRequest::new(
            metadata,
            events,
            cancellation,
        ))
    }

    fn begin_shutdown(&self) {
        InferenceEngine::begin_shutdown(self);
    }

    fn shutdown(&self, deadline: Instant) -> Result<(), ServiceErrorClass> {
        let timeout = deadline.saturating_duration_since(Instant::now());
        if timeout.is_zero() {
            return Err(ServiceErrorClass::Timeout);
        }
        InferenceEngine::shutdown(self, timeout).map_err(|error| error.service_class())
    }
}

#[cfg(feature = "cuda")]
mod cuda_backend {
    use super::c02_native_fallback_request_is_local;
    use std::collections::{HashMap, VecDeque};
    use std::sync::{Arc, Mutex};
    use std::time::Instant;

    use riley_model::{DecodeOptions, EncodeOptions, LoadedModel};
    use riley_runtime::generation::{
        FinishReason as RuntimeFinishReason, GenerationRequest as RuntimeGenerationRequest,
        GenerationState,
    };
    use riley_runtime::grammar::{Grammar, GrammarAutomaton, GrammarCursor, TokenIndex};
    use riley_runtime::llama::{
        ExecutionGraphPolicy, MAX_LLAMA_BATCH_SHAPE_BUCKETS, PreparedLlamaBatchExecutor,
        PreparedLlamaBatchExecutorConfig,
    };
    use riley_runtime::sampling::{SamplingParams, SamplingWorkspace, TokenConstraints};
    use riley_runtime::{CudaContext, CudaRuntime, CudaStream};
    use riley_scheduler::{
        ExecutionAbort, LlamaIterationCudaTimer, RequestCompletion, RequestDescriptor,
        RequestFinishReason, RequestId as SchedulerRequestId, SampledIterationToken, Scheduler,
        SchedulerConfig, SchedulerError, execute_llama_iteration_greedy_timed_with_workspace,
        execute_llama_iteration_timed,
    };

    use crate::domain::{
        FinishReason, GenerationEvent, GenerationRequest, ModelMetadata, RequestMetadata,
        ServiceErrorClass, TokenLogprob, TokenProbability, TokenUsage,
    };

    use super::{
        BackendError, BackendEvent, BatchShapeExecutionSample, C02CaptureMetrics,
        C02CommittedSamplingSelection, C02GenerationAuditDeliveryMode, C02GenerationAuditRecord,
        C02GenerationAuditSink, C02GenerationAuditToken, C02SamplingBackend,
        ENGINE_BATCH_SHAPE_BUCKET_CAPACITY, EngineAllocationMetrics, EngineBackend,
        EngineBatchShapeMetricsSnapshot, EngineConfig, EngineError, EngineMetricsSnapshot,
        EnginePrefixCacheMetrics, EngineRequestId, InferenceEngine, gpu_greedy_ineligibility,
        prepare_batch_shape_metrics, private_request_error, record_committed_batch_shape,
        selection_after_scheduler_commit, visible_utf8_prefix,
    };

    const _: () = assert!(ENGINE_BATCH_SHAPE_BUCKET_CAPACITY == MAX_LLAMA_BATCH_SHAPE_BUCKETS);

    /// Prepares every rank of a tensor-parallel group, each on its own device
    /// and host thread, links them with a peer all-reduce group and returns
    /// rank 0, which drives the others.
    #[allow(
        clippy::large_types_passed_by_value,
        reason = "Keep an owned executor configuration for each worker thread"
    )]
    fn prepare_tensor_parallel(
        model: &LoadedModel,
        runtime: &CudaRuntime,
        context: &CudaContext,
        stream: &mut CudaStream,
        executor_config: PreparedLlamaBatchExecutorConfig,
        devices: &[u32],
    ) -> Result<PreparedLlamaBatchExecutor, BackendError> {
        use riley_runtime::TensorParallelShard;
        let size = devices.len();
        let mut contexts = Vec::with_capacity(size);
        for &ordinal in &devices[1..] {
            let follower = runtime
                .device(ordinal)
                .and_then(|device| device.create_context())
                .map_err(|source| {
                    internal(format!(
                        "CUDA context for device {ordinal} failed: {source}"
                    ))
                })?;
            contexts.push(follower);
        }
        let shard = |rank| {
            TensorParallelShard::new(rank, size)
                .ok_or_else(|| internal("tensor-parallel rank out of range".to_owned()))
        };
        let leader_config = executor_config.with_tensor_parallel(shard(0)?);
        let follower_configs = (1..size)
            .map(|rank| shard(rank).map(|shard| executor_config.with_tensor_parallel(shard)))
            .collect::<Result<Vec<_>, _>>()?;
        // Every rank uploads its slice concurrently.
        let (leader, followers) = std::thread::scope(|scope| {
            let handles: Vec<_> = contexts
                .iter()
                .zip(follower_configs)
                .map(|(follower_context, follower_config)| {
                    scope.spawn(move || {
                        let mut follower_stream =
                            follower_context.create_stream().map_err(|source| {
                                internal(format!("CUDA stream creation failed: {source}"))
                            })?;
                        let executor = PreparedLlamaBatchExecutor::prepare(
                            model,
                            follower_context,
                            &mut follower_stream,
                            follower_config,
                        )
                        .map_err(|source| {
                            internal(format!("batch executor preparation failed: {source}"))
                        })?;
                        Ok::<_, BackendError>((executor, follower_stream))
                    })
                })
                .collect();
            let leader = PreparedLlamaBatchExecutor::prepare(model, context, stream, leader_config)
                .map_err(|source| internal(format!("batch executor preparation failed: {source}")));
            let followers = handles
                .into_iter()
                .map(|handle| {
                    handle.join().map_err(|_| {
                        internal("tensor-parallel preparation thread panicked".to_owned())
                    })?
                })
                .collect::<Result<Vec<_>, _>>();
            (leader, followers)
        });
        let mut leader = leader?;
        let mut followers = followers?;
        let hidden = model
            .spec()
            .blocks()
            .first()
            .map_or(0, |block| block.attention().hidden_size());
        let max_elements = u64::try_from(leader.batch_token_budget().saturating_mul(hidden))
            .map_err(|_| internal("tensor-parallel staging size overflows".to_owned()))?;
        let mut group_contexts = vec![context];
        group_contexts.extend(contexts.iter());
        let group = std::sync::Arc::new(
            riley_runtime::CudaPeerAllReduceGroup::new(&group_contexts, max_elements).map_err(
                |source| internal(format!("tensor-parallel peer group failed: {source}")),
            )?,
        );
        for (rank, (executor, _)) in followers.iter_mut().enumerate() {
            executor
                .attach_tensor_parallel(std::sync::Arc::clone(&group), devices[rank + 1], None)
                .map_err(|source| internal(format!("tensor-parallel attach failed: {source}")))?;
        }
        leader
            .attach_tensor_parallel(
                group,
                devices[0],
                Some(riley_runtime::llama::TensorParallelFollowers::spawn(
                    followers,
                )),
            )
            .map_err(|source| internal(format!("tensor-parallel attach failed: {source}")))?;
        eprintln!("RILEY_TENSOR_PARALLEL size={size} devices={devices:?}");
        Ok(leader)
    }

    /// Cold CUDA, scheduler, and fixed-batch preparation settings.
    #[derive(Clone, Debug)]
    pub struct CudaBackendConfig {
        /// Visible CUDA device ordinal.
        pub device_ordinal: u32,
        /// Tensor-parallel CUDA ordinals in rank order (rank 0 is
        /// `device_ordinal`); empty for one GPU.
        pub tensor_parallel_devices: Vec<u32>,
        /// Bounded continuous scheduler policy.
        pub scheduler: SchedulerConfig,
        /// Fixed-M runtime metadata and forward policy.
        pub executor: PreparedLlamaBatchExecutorConfig,
        /// Enables exact device-side greedy selection for eligible requests.
        pub gpu_greedy: bool,
    }

    /// Immutable C02 effective-configuration facts captured after CUDA and
    /// scheduler preparation but before ownership moves to the worker.
    ///
    /// Every value is copied from a prepared owner or the constructed
    /// scheduler. The type deliberately contains no requested CLI values and
    /// no mutable runtime counters, making it safe to serialize once as the
    /// canonical `/v1/config` payload.
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub struct CudaEffectiveRuntimeFacts {
        execution_completion_mode: &'static str,
        batch_shape_policy: &'static str,
        batch_shape_buckets: [usize; MAX_LLAMA_BATCH_SHAPE_BUCKETS],
        batch_shape_bucket_count: usize,
        metadata_transport: &'static str,
        sampling_backend: &'static str,
        attention_prefill: &'static str,
        attention_decode: &'static str,
        gemm_reduction_policy: &'static str,
        projection_bias_backend: &'static str,
        residual_rmsnorm: &'static str,
        cross_profile_fallback: &'static str,
        runtime_selection: &'static str,
        batch_token_budget: usize,
        kv_layout: &'static str,
        kv_block_tokens: usize,
        kv_physical_blocks: usize,
    }

    impl CudaEffectiveRuntimeFacts {
        fn from_prepared(
            executor: &PreparedLlamaBatchExecutor,
            scheduler: &Scheduler,
            sampling_backend: &'static str,
        ) -> Self {
            let prepared_buckets = executor.shape_bucket_hits();
            debug_assert!(!prepared_buckets.is_empty());
            debug_assert!(prepared_buckets.len() <= MAX_LLAMA_BATCH_SHAPE_BUCKETS);

            let mut batch_shape_buckets = [0; MAX_LLAMA_BATCH_SHAPE_BUCKETS];
            for (destination, source) in batch_shape_buckets.iter_mut().zip(prepared_buckets) {
                *destination = source.dense_rows();
            }

            let layout = executor.kv_layout();
            let pool = scheduler.pool_stats();
            debug_assert_eq!(
                scheduler.config().iteration_token_budget,
                executor.batch_token_budget()
            );
            debug_assert_eq!(
                prepared_buckets.last().map(|bucket| bucket.dense_rows()),
                Some(scheduler.config().iteration_token_budget)
            );
            debug_assert_eq!(pool.physical_block_count(), layout.physical_block_count());

            Self {
                execution_completion_mode: executor.execution_completion_mode_id(),
                batch_shape_policy: executor.batch_shape_policy_id(),
                batch_shape_buckets,
                batch_shape_bucket_count: prepared_buckets.len(),
                metadata_transport: executor.metadata_transport_id(),
                sampling_backend,
                attention_prefill: executor.prefill_attention_implementation_id(),
                attention_decode: executor.decode_attention_implementation_id(),
                gemm_reduction_policy: executor.gemm_reduction_policy_aggregate_id(),
                projection_bias_backend: executor.projection_bias_backend_id(),
                residual_rmsnorm: executor.residual_rmsnorm_implementation_id(),
                cross_profile_fallback: "forbidden",
                runtime_selection: executor.runtime_selection_policy_id(),
                batch_token_budget: scheduler.config().iteration_token_budget,
                kv_layout: "paged",
                kv_block_tokens: layout.block_size(),
                kv_physical_blocks: pool.physical_block_count(),
            }
        }

        /// Prepared completion boundary.
        #[must_use]
        pub const fn execution_completion_mode(&self) -> &'static str {
            self.execution_completion_mode
        }

        /// Prepared dense-row shape policy.
        #[must_use]
        pub const fn batch_shape_policy(&self) -> &'static str {
            self.batch_shape_policy
        }

        /// Exact cold-prepared bucket list in ascending dense-row order.
        ///
        /// A fixed-maximum executor exposes exactly its one effective maximum
        /// bucket; configured but unprepared active-row shapes never appear.
        #[must_use]
        pub fn batch_shape_buckets(&self) -> &[usize] {
            &self.batch_shape_buckets[..self.batch_shape_bucket_count]
        }

        /// Prepared host-to-device metadata transport.
        #[must_use]
        pub const fn metadata_transport(&self) -> &'static str {
            self.metadata_transport
        }

        /// Effective cold sampling capability.
        #[must_use]
        pub const fn sampling_backend(&self) -> &'static str {
            self.sampling_backend
        }

        /// Selected prefill attention implementation ID.
        #[must_use]
        pub const fn attention_prefill(&self) -> &'static str {
            self.attention_prefill
        }

        /// Selected continuous-batch decode attention implementation ID.
        #[must_use]
        pub const fn attention_decode(&self) -> &'static str {
            self.attention_decode
        }

        /// Stable aggregate of the prepared role-specific GEMM policy vector.
        #[must_use]
        pub const fn gemm_reduction_policy(&self) -> &'static str {
            self.gemm_reduction_policy
        }

        /// Q/K/V projection-bias mode bound to the cold-prepared executor.
        #[must_use]
        pub const fn projection_bias_backend(&self) -> &'static str {
            self.projection_bias_backend
        }

        /// Prepared residual-plus-RMSNorm mode for the C02 experimental flag map.
        #[must_use]
        pub const fn residual_rmsnorm(&self) -> &'static str {
            self.residual_rmsnorm
        }

        /// Cross-profile fallback invariant for the prepared owner.
        #[must_use]
        pub const fn cross_profile_fallback(&self) -> &'static str {
            self.cross_profile_fallback
        }

        /// Runtime selection fallback contract of the prepared profile.
        #[must_use]
        pub const fn runtime_selection(&self) -> &'static str {
            self.runtime_selection
        }

        /// Scheduler iteration token budget, verified against executor capacity.
        #[must_use]
        pub const fn batch_token_budget(&self) -> usize {
            self.batch_token_budget
        }

        /// Effective KV storage layout.
        #[must_use]
        pub const fn kv_layout(&self) -> &'static str {
            self.kv_layout
        }

        /// Tokens in one physical paged-KV block.
        #[must_use]
        pub const fn kv_block_tokens(&self) -> usize {
            self.kv_block_tokens
        }

        /// Number of physical blocks actually allocated by the scheduler pool.
        #[must_use]
        pub const fn kv_physical_blocks(&self) -> usize {
            self.kv_physical_blocks
        }
    }

    /// Fully prepared ownership bundle transferred into the engine worker.
    pub struct CudaEngineResources {
        metadata: ModelMetadata,
        model: LoadedModel,
        scheduler: Scheduler,
        context: CudaContext,
        stream: CudaStream,
        executor: PreparedLlamaBatchExecutor,
        timer: LlamaIterationCudaTimer,
        execution_graph_policy: riley_runtime::llama::ExecutionGraphPolicy,
        gpu_greedy: bool,
        generation_audit: Option<Arc<dyn C02GenerationAuditSink>>,
    }

    impl std::fmt::Debug for CudaEngineResources {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter
                .debug_struct("CudaEngineResources")
                .field("metadata", &self.metadata)
                .field("scheduler", &self.scheduler)
                .field("executor", &self.executor)
                .field("generation_audit_enabled", &self.generation_audit.is_some())
                .finish_non_exhaustive()
        }
    }

    impl CudaEngineResources {
        /// Initializes CUDA, prepares the fixed batch executor, and constructs
        /// the scheduler from the executor's exact paged-KV layout.
        ///
        /// No model execution occurs during this cold preparation.
        ///
        /// # Errors
        ///
        /// Returns a private diagnostic for invalid metadata, device/runtime
        /// initialization, executor preparation, or scheduler construction.
        #[allow(
            clippy::too_many_lines,
            reason = "Keep CUDA preparation and the allocation or setup failure path together"
        )]
        pub fn prepare(
            metadata: ModelMetadata,
            model: LoadedModel,
            config: CudaBackendConfig,
        ) -> Result<Self, BackendError> {
            if config.executor.vllm_smol_p128_batched_prefill()
                && (config.scheduler.max_active_sequences != 1
                    || config.scheduler.iteration_token_budget != 128
                    || config.scheduler.max_prefill_chunk_tokens != 128)
            {
                return Err(internal(
                    "P128 graph requires one sequence and complete 128-token prefill scheduling",
                ));
            }
            metadata
                .validate()
                .map_err(|source| internal(format!("invalid model metadata: {source}")))?;
            let model_context = model.spec().max_sequence_length();
            if metadata.context_window_tokens > model_context {
                return Err(internal(format!(
                    "public context window {} exceeds model bound {model_context}",
                    metadata.context_window_tokens
                )));
            }
            let runtime = CudaRuntime::initialize()
                .map_err(|source| internal(format!("CUDA initialization failed: {source}")))?;
            let device = runtime
                .device(config.device_ordinal)
                .map_err(|source| internal(format!("CUDA device selection failed: {source}")))?;
            let context = device
                .create_context()
                .map_err(|source| internal(format!("CUDA context creation failed: {source}")))?;
            let mut stream = context
                .create_stream()
                .map_err(|source| internal(format!("CUDA stream creation failed: {source}")))?;
            // A tokenizer that addresses fewer IDs than the logit row holds
            // keeps device-side greedy selection by bounding its candidates.
            let addressable = model.tokenizer().addressable_token_count();
            let executor_config = if config.gpu_greedy
                && addressable != 0
                && addressable < model.spec().lm_head().vocabulary_size()
            {
                config.executor.with_greedy_candidate_count(addressable)
            } else {
                config.executor
            };
            let mut executor = if config.tensor_parallel_devices.len() > 1 {
                prepare_tensor_parallel(
                    &model,
                    &runtime,
                    &context,
                    &mut stream,
                    executor_config,
                    &config.tensor_parallel_devices,
                )?
            } else {
                PreparedLlamaBatchExecutor::prepare(&model, &context, &mut stream, executor_config)
                    .map_err(|source| {
                        internal(format!("batch executor preparation failed: {source}"))
                    })?
            };
            // Complete qualified decode graph capture before accepting requests.
            if let Err(source) =
                executor.warm_owned_qwen_decode_graphs(config.gpu_greedy, &mut stream)
            {
                let _ = executor.close();
                return Err(internal(format!("decode graph warmup failed: {source}")));
            }
            if executor.config().owned_hf_eager_bf16() {
                eprintln!(
                    "RILEY_NUMERICS profile={} prefill={} decode={} qkv={} output={} mlp={} lm_head={} rms_norm={} graph=false fallback=forbidden max_prompt_tokens={}",
                    executor.numerics_profile_id(),
                    executor.prefill_attention_implementation_id(),
                    executor.decode_attention_implementation_id(),
                    executor.projection_bias_backend_id(),
                    executor.output_projection_backend_id(),
                    executor.mlp_projection_backend_id(),
                    executor.lm_head_backend_id(),
                    executor.rms_norm_backend_id(),
                    config
                        .scheduler
                        .iteration_token_budget
                        .min(config.scheduler.max_prefill_chunk_tokens)
                );
            }
            let batch_token_budget = executor.batch_token_budget();
            if config.scheduler.iteration_token_budget != batch_token_budget {
                let scheduler_budget = config.scheduler.iteration_token_budget;
                let _ = executor.close();
                return Err(internal(format!(
                    "scheduler iteration token budget {scheduler_budget} differs from prepared executor batch token budget {batch_token_budget}"
                )));
            }
            let mut scheduler = Scheduler::new(config.scheduler, executor.kv_layout())
                .map_err(|source| internal(format!("scheduler preparation failed: {source}")))?;
            if config.executor.owned_hf_eager_bf16() {
                scheduler
                    .set_atomic_prefill_chunks(true)
                    .map_err(|e| internal(format!("atomic prefill preparation: {e}")))?;
            }
            let timer = LlamaIterationCudaTimer::prepare(&context)
                .map_err(|source| internal(format!("CUDA timing preparation failed: {source}")))?;
            Ok(Self {
                metadata,
                model,
                scheduler,
                context,
                stream,
                executor,
                timer,
                execution_graph_policy: riley_runtime::llama::ExecutionGraphPolicy::Disabled,
                gpu_greedy: config.gpu_greedy,
                generation_audit: None,
            })
        }

        /// Chooses the persistent single-token graph policy before worker startup.
        /// Unsupported Auto configurations retain the existing eager executor.
        #[must_use]
        pub fn with_execution_graph_policy(
            mut self,
            policy: riley_runtime::llama::ExecutionGraphPolicy,
        ) -> Self {
            self.execution_graph_policy = policy;
            self
        }

        /// Installs the scheduler's prefill plateau policy before worker startup.
        ///
        /// # Errors
        ///
        /// Returns the scheduler's configuration error for a policy that does
        /// not fit its iteration token budget.
        pub fn with_prefill_plateau_policy(
            mut self,
            policy: Option<riley_scheduler::PrefillPlateauPolicy>,
        ) -> Result<Self, riley_scheduler::SchedulerError> {
            self.scheduler.set_prefill_plateau_policy(policy)?;
            Ok(self)
        }

        /// Installs the scheduler's prefill coalescing policy before worker startup.
        ///
        /// # Errors
        ///
        /// Returns the scheduler's configuration error for an invalid policy.
        pub fn with_prefill_coalescing_policy(
            mut self,
            policy: Option<riley_scheduler::PrefillCoalescingPolicy>,
        ) -> Result<Self, riley_scheduler::SchedulerError> {
            self.scheduler.set_prefill_coalescing_policy(policy)?;
            Ok(self)
        }

        /// Calibrates mixed-step widths using this executor's prepared buckets.
        #[must_use]
        pub fn with_step_time_target(mut self, target: Option<std::num::NonZeroU64>) -> Self {
            if let Some(target) = target {
                let facts = self.effective_runtime_facts();
                self.scheduler
                    .configure_step_time(target, facts.batch_shape_buckets());
            }
            self
        }

        /// Installs the scheduler's prefill burst policy before worker startup.
        ///
        /// # Errors
        ///
        /// Returns the scheduler's configuration error for an invalid policy.
        pub fn with_prefill_burst_policy(
            mut self,
            policy: Option<riley_scheduler::PrefillBurstPolicy>,
        ) -> Result<Self, riley_scheduler::SchedulerError> {
            self.scheduler.set_prefill_burst_policy(policy)?;
            Ok(self)
        }

        /// Plans prompts with fewer remaining tokens first (aged prompts in
        /// arrival order); see `Scheduler::set_prefill_shortest_first`.
        #[must_use]
        pub fn with_prefill_shortest_first(mut self, enabled: bool) -> Self {
            self.scheduler.set_prefill_shortest_first(enabled);
            self
        }

        /// With the prefix cache, makes a prompt wait for another prompt that
        /// is computing its next block; see `Scheduler::set_prefix_wait_inflight`.
        #[must_use]
        pub fn with_prefix_wait_inflight(mut self, enabled: bool) -> Self {
            self.scheduler.set_prefix_wait_inflight(enabled);
            self
        }

        /// Lets admission take up to `lookahead` requests that fit behind a
        /// KV-blocked head; see `Scheduler::set_admission_lookahead`.
        #[must_use]
        pub fn with_admission_lookahead(mut self, lookahead: usize) -> Self {
            self.scheduler.set_admission_lookahead(lookahead);
            self
        }

        /// Keeps up to `max_blocks` prompt KV blocks for later requests.
        ///
        /// # Errors
        ///
        /// Returns the scheduler's configuration error for an invalid bound.
        pub fn with_prefix_cache(
            mut self,
            max_blocks: Option<usize>,
        ) -> Result<Self, riley_scheduler::SchedulerError> {
            if let Some(max_blocks) = max_blocks {
                self.scheduler.enable_prefix_cache(max_blocks)?;
            }
            Ok(self)
        }

        /// Loaded model metadata copied before resources move to the worker.
        #[must_use]
        pub const fn metadata(&self) -> &ModelMetadata {
            &self.metadata
        }

        /// Captures C02 facts from the cold-prepared executor and scheduler.
        ///
        /// GPU greedy sampling is reported only when the configured mode can
        /// address every executor vocabulary token. Request-specific sampling
        /// constraints can still choose the established CPU path per iteration.
        #[must_use]
        pub fn effective_runtime_facts(&self) -> CudaEffectiveRuntimeFacts {
            CudaEffectiveRuntimeFacts::from_prepared(
                &self.executor,
                &self.scheduler,
                self.effective_sampling_backend(),
            )
        }

        /// Attaches the optional C02 terminal-audit sink before the resources
        /// transfer to the exclusive worker.
        #[must_use]
        pub fn with_c02_generation_audit(
            mut self,
            generation_audit: Arc<dyn C02GenerationAuditSink>,
        ) -> Self {
            self.generation_audit = Some(generation_audit);
            self
        }

        fn effective_sampling_backend(&self) -> &'static str {
            let addressable = self.model.tokenizer().addressable_token_count();
            if self.gpu_greedy
                && (addressable == self.executor.vocabulary_size()
                    || self.executor.config().greedy_candidate_count() == Some(addressable))
            {
                "gpu-greedy"
            } else {
                "cpu"
            }
        }
    }

    impl InferenceEngine {
        /// Starts the production CUDA backend and transfers every scheduler and
        /// CUDA owner to the worker thread.
        ///
        /// # Errors
        ///
        /// Returns for invalid engine configuration or backend scratch
        /// preparation.
        pub fn start_cuda(
            resources: CudaEngineResources,
            config: EngineConfig,
        ) -> Result<Self, EngineError> {
            let metadata = resources.metadata.clone();
            Self::start_with_factory(metadata, config, move || CudaBackend::new(resources))
        }
    }

    struct CudaRequest {
        engine_id: EngineRequestId,
        scheduler_id: SchedulerRequestId,
        state: GenerationState,
        decoded_token_bytes: Vec<u8>,
        token_decode_state: riley_model::TokenDecodeState,
        prompt_tokens: u64,
        cancellation_deferred: bool,
        pre_iteration_cancel_delta: String,
        generation_audit: Option<C02RequestAudit>,
        include_token_ids: bool,
        prompt_ids_for_delivery: Option<Vec<u32>>,
        next_delivery_index: usize,
        logprobs_top: Option<u8>,
        structured: Option<StructuredRequest>,
    }

    struct C02RequestAudit {
        server_request_id: String,
        delivery_mode: C02GenerationAuditDeliveryMode,
        output_tokens: Vec<C02GenerationAuditToken>,
        selections: Vec<C02CommittedSamplingSelection>,
        native_fallback_attribution_complete: bool,
    }

    impl C02RequestAudit {
        fn new(
            metadata: &RequestMetadata,
            stream: bool,
            maximum_output_tokens: usize,
        ) -> Result<Self, BackendError> {
            let mut output_tokens = Vec::new();
            output_tokens
                .try_reserve_exact(maximum_output_tokens)
                .map_err(|_| internal("C02 audit token staging allocation failed"))?;
            let mut selections = Vec::new();
            selections
                .try_reserve_exact(maximum_output_tokens)
                .map_err(|_| internal("C02 audit selection staging allocation failed"))?;
            Ok(Self {
                server_request_id: metadata.request_id.clone(),
                delivery_mode: if stream {
                    C02GenerationAuditDeliveryMode::Stream
                } else {
                    C02GenerationAuditDeliveryMode::NonStream
                },
                output_tokens,
                selections,
                native_fallback_attribution_complete: true,
            })
        }

        fn record_committed(
            &mut self,
            token_id: u32,
            emitted_text_delta: &str,
            selection: C02CommittedSamplingSelection,
            native_fallback_request_local: bool,
        ) -> Result<(), BackendError> {
            if !selection.committed
                || self.output_tokens.len() == self.output_tokens.capacity()
                || self.selections.len() == self.selections.capacity()
            {
                return Err(internal("C02 audit committed token staging overflowed"));
            }
            self.output_tokens.push(C02GenerationAuditToken {
                token_id,
                emitted_text_delta: emitted_text_delta.to_owned(),
            });
            self.selections.push(selection);
            self.native_fallback_attribution_complete &= native_fallback_request_local;
            Ok(())
        }

        fn into_record(
            self,
            state: &GenerationState,
            completion: &RequestCompletion,
            finish_reason: FinishReason,
            usage: TokenUsage,
        ) -> Result<C02GenerationAuditRecord, BackendError> {
            if !matches!(finish_reason, FinishReason::Length | FinishReason::Stop)
                || state.request().prompt_token_ids.is_empty()
                || self.output_tokens.is_empty()
                || self.output_tokens.len() != completion.generated_token_ids().len()
                || self.selections.len() != self.output_tokens.len()
                || state.generated_token_ids() != completion.generated_token_ids()
                || self
                    .output_tokens
                    .iter()
                    .zip(completion.generated_token_ids())
                    .any(|(recorded, expected)| recorded.token_id != *expected)
                || self.selections.iter().any(|selection| !selection.committed)
            {
                return Err(internal(
                    "C02 audit terminal record is not a committed token projection",
                ));
            }
            Ok(C02GenerationAuditRecord {
                server_request_id: self.server_request_id,
                delivery_mode: self.delivery_mode,
                prompt_token_ids: state.request().prompt_token_ids.clone(),
                committed_output_tokens: self.output_tokens,
                sampling_selections: self.selections,
                native_fallback_attribution_complete: self.native_fallback_attribution_complete,
                finish_reason,
                usage,
            })
        }
    }

    struct PendingToken {
        scheduler_id: SchedulerRequestId,
        token_id: u32,
        text_delta: String,
        logprob: Option<Box<TokenLogprob>>,
        selection: C02CommittedSamplingSelection,
        native_fallback_request_local: bool,
    }

    /// The response record of one token's log probabilities.
    fn describe_logprobs(
        model: &LoadedModel,
        display_len: usize,
        chosen: (u32, f64),
        top: &[(u32, f64)],
    ) -> TokenLogprob {
        let mut display = vec![0_u8; display_len];
        let mut describe = |token_id: u32, logprob: f64| {
            let count = model
                .tokenizer()
                .decode_token_bytes_into(
                    token_id,
                    DecodeOptions {
                        skip_special_tokens: false,
                    },
                    &mut display,
                )
                .unwrap_or(0);
            TokenProbability {
                bytes: display[..count].to_vec(),
                #[allow(clippy::cast_possible_truncation)]
                logprob: logprob as f32,
            }
        };
        let chosen = describe(chosen.0, chosen.1);
        let top = top
            .iter()
            .map(|&(token_id, value)| describe(token_id, value))
            .collect();
        TokenLogprob { chosen, top }
    }

    struct StructuredRequest {
        automaton: Arc<Mutex<GrammarAutomaton>>,
        cursor: GrammarCursor,
    }

    struct CudaBackend {
        metadata: ModelMetadata,
        model: LoadedModel,
        scheduler: Option<Scheduler>,
        context: Option<CudaContext>,
        stream: Option<CudaStream>,
        executor: Option<PreparedLlamaBatchExecutor>,
        decode_graph: Option<riley_runtime::llama::OwnedLlamaDecodeExecutor>,
        timer: Option<LlamaIterationCudaTimer>,
        sampling: SamplingWorkspace,
        allowed_tokens: Vec<bool>,
        addressable_tokens: usize,
        token_index: TokenIndex,
        automata: HashMap<Arc<Grammar>, Arc<Mutex<GrammarAutomaton>>>,
        top_logprobs: Vec<(u32, f64)>,
        row_logits: Vec<u8>,
        /// Per-thread scratch for sampling plain sampled rows in parallel.
        parallel_sampling: Vec<ParallelSamplingScratch>,
        /// Logit rows of this step's plain sampled rows, in pre-pass order.
        parallel_logits: Vec<Vec<u8>>,
        /// The output-slot span of those rows when it comes down in one copy.
        parallel_span_logits: Vec<u8>,
        /// This step's pre-pass result per output slot.
        presampled: Vec<Option<(u32, Option<f32>)>>,
        /// Opt-in device sampling (`RILEY_GPU_SAMPLING=1`): record buffer and
        /// host staging for [`riley_runtime::llama::PreparedLlamaBatchExecutor::sample_output_rows_on_device`].
        gpu_sampling: Option<(riley_runtime::CudaDeviceBuffer, Vec<u8>)>,
        logprob_summaries: Vec<u8>,
        logprob_summary_device: Option<riley_runtime::CudaDeviceBuffer>,
        gpu_greedy: bool,
        generation_audit: Option<Arc<dyn C02GenerationAuditSink>>,
        greedy_token_workspace: Vec<u32>,
        requests: Vec<CudaRequest>,
        samples: Vec<SampledIterationToken>,
        pending_tokens: Vec<PendingToken>,
        pending_events: VecDeque<BackendEvent>,
        batch_shapes: EngineBatchShapeMetricsSnapshot,
        final_metrics: EngineMetricsSnapshot,
        final_c02_metrics: Option<C02CaptureMetrics>,
        clock: Instant,
    }

    /// Distinct grammars kept between requests.
    const MAX_CACHED_AUTOMATA: usize = 64;

    /// Fewest plain sampled rows in a step worth the parallel pre-pass.
    const PARALLEL_SAMPLING_MIN_ROWS: usize = 2;
    /// Most threads the pre-pass uses.
    const PARALLEL_SAMPLING_MAX_THREADS: usize = 8;

    /// One thread's (output slot, token, log probability) results.
    type PresampledRows = Vec<(usize, u32, Option<f32>)>;

    /// One pre-pass thread's sampler and token mask.
    struct ParallelSamplingScratch {
        sampling: SamplingWorkspace,
        allowed_tokens: Vec<bool>,
    }

    /// Samples one plain row exactly as the commit loop's full path does:
    /// the finish-token mask, the greedy shortcut, then processing and one
    /// draw from the request's own stream.
    fn sample_plain_row(
        scratch: &mut ParallelSamplingScratch,
        addressable_tokens: usize,
        logits: &[u8],
        state: &mut GenerationState,
    ) -> Result<(u32, Option<f32>), String> {
        let allowed = &mut scratch.allowed_tokens;
        allowed.fill(false);
        allowed[..addressable_tokens].fill(true);
        for &masked_id in state.masked_finish_token_ids() {
            let index = usize::try_from(masked_id)
                .map_err(|_| "masked token ID cannot index vocabulary".to_owned())?;
            *allowed
                .get_mut(index)
                .ok_or_else(|| "masked token ID is outside vocabulary".to_owned())? = false;
        }
        let params = state.request().sampling_params;
        let greedy = scratch
            .sampling
            .greedy_bf16_native(
                logits,
                TokenConstraints::AllowedMask(allowed),
                state.history_token_ids(),
                params,
            )
            .map_err(|source| format!("sampling failed: {source}"))?;
        let sample = if let Some(sample) = greedy {
            state
                .pre_step()
                .map_err(|source| format!("sampling RNG failed: {source}"))?;
            sample
        } else {
            let distribution = scratch
                .sampling
                .process_bf16_native(
                    logits,
                    TokenConstraints::AllowedMask(allowed),
                    state.history_token_ids(),
                    params,
                )
                .map_err(|source| format!("sampling failed: {source}"))?;
            distribution
                .sample(
                    state
                        .sampling_rng()
                        .map_err(|source| format!("sampling RNG failed: {source}"))?,
                )
                .map_err(|source| format!("sampling RNG failed: {source}"))?
        };
        Ok((sample.token_id(), sample.token_logprob()))
    }

    fn token_index(
        model: &LoadedModel,
        vocabulary_size: usize,
    ) -> Result<TokenIndex, BackendError> {
        let tokenizer = model.tokenizer();
        let mut buffer = vec![0_u8; tokenizer.maximum_decoded_token_bytes()];
        let mut tokens = Vec::with_capacity(vocabulary_size);
        for id in 0..vocabulary_size {
            let id = u32::try_from(id).map_err(|_| internal("token ID overflowed"))?;
            // A gap in the ID space decodes to nothing, like a special token.
            let count = tokenizer
                .decode_token_bytes_into(
                    id,
                    DecodeOptions {
                        skip_special_tokens: true,
                    },
                    &mut buffer,
                )
                .unwrap_or(0);
            tokens.push(buffer[..count].to_vec());
        }
        Ok(TokenIndex::new(&tokens))
    }

    impl CudaBackend {
        #[allow(
            clippy::too_many_lines,
            reason = "Keep the admission checks and executor resource initialization together"
        )]
        fn new(resources: CudaEngineResources) -> Result<Self, BackendError> {
            let vocabulary_size = resources.executor.vocabulary_size();
            let addressable_tokens = resources.model.tokenizer().addressable_token_count();
            let token_index = token_index(&resources.model, addressable_tokens)?;
            if addressable_tokens == 0 || addressable_tokens > vocabulary_size {
                return Err(internal(format!(
                    "tokenizer addressable bound {addressable_tokens} is outside model vocabulary {vocabulary_size}"
                )));
            }
            let sampling = SamplingWorkspace::new(vocabulary_size)
                .map_err(|source| internal(format!("sampling preparation failed: {source}")))?;
            let mut allowed_tokens = Vec::new();
            allowed_tokens
                .try_reserve_exact(vocabulary_size)
                .map_err(|_| internal("allowed-token mask allocation failed"))?;
            allowed_tokens.resize(vocabulary_size, false);
            let output_capacity = resources.executor.config().metadata().max_output_slots();
            let mut greedy_token_workspace = Vec::new();
            greedy_token_workspace
                .try_reserve_exact(output_capacity)
                .map_err(|_| internal("greedy-token workspace allocation failed"))?;
            let mut samples = Vec::new();
            samples
                .try_reserve_exact(output_capacity)
                .map_err(|_| internal("sample staging allocation failed"))?;
            let mut pending_tokens = Vec::new();
            pending_tokens
                .try_reserve_exact(output_capacity)
                .map_err(|_| internal("token publication staging allocation failed"))?;
            // GPU-greedy requests with `logprobs` read a summary per output
            // row; its buffers are reserved here, not on first use.
            let summary_bytes = output_capacity * riley_runtime::BF16_LOGPROB_SUMMARY_WORDS * 4;
            let mut logprob_summaries = Vec::new();
            let logprob_summary_device = if resources.gpu_greedy && summary_bytes != 0 {
                logprob_summaries
                    .try_reserve_exact(summary_bytes)
                    .map_err(|_| internal("logprob summary staging allocation failed"))?;
                Some(
                    resources
                        .context
                        .allocate_device_buffer(summary_bytes as u64)
                        .map_err(|source| {
                            internal(format!("logprob summary allocation failed: {source}"))
                        })?,
                )
            } else {
                None
            };
            // Experimental, output-changing device sampler; off unless the
            // environment asks for it (docs/latency-plan/phase-2-host-sampling.md).
            let gpu_sampling = if resources.gpu_greedy
                && output_capacity != 0
                && std::env::var("RILEY_GPU_SAMPLING").is_ok_and(|value| value == "1")
            {
                let bytes = output_capacity * riley_runtime::BF16_SAMPLE_RECORD_WORDS * 4;
                Some((
                    resources
                        .context
                        .allocate_device_buffer(bytes as u64)
                        .map_err(|source| {
                            internal(format!("GPU sampling allocation failed: {source}"))
                        })?,
                    Vec::with_capacity(bytes),
                ))
            } else {
                None
            };
            let request_capacity = resources
                .scheduler
                .config()
                .max_waiting_requests
                .checked_add(resources.scheduler.config().max_active_sequences)
                .ok_or_else(|| internal("request capacity overflowed"))?;
            let mut requests = Vec::new();
            requests
                .try_reserve_exact(request_capacity)
                .map_err(|_| internal("request state allocation failed"))?;
            let mut pending_events = VecDeque::new();
            pending_events
                .try_reserve_exact(request_capacity)
                .map_err(|_| internal("pending event allocation failed"))?;
            let batch_shapes = prepare_batch_shape_metrics(
                resources
                    .executor
                    .shape_bucket_hits()
                    .iter()
                    .map(|bucket| bucket.dense_rows()),
            )
            .map_err(internal)?;
            if resources.executor.config().vllm_smol_p128_graph()
                && resources.execution_graph_policy != ExecutionGraphPolicy::Require
            {
                return Err(internal(
                    "vllm-smol-p128-v1 requires an explicitly required graph",
                ));
            }
            let supported = resources.executor.supports_owned_decode_graph();
            if resources.execution_graph_policy == ExecutionGraphPolicy::Require && !supported {
                return Err(internal(
                    "required full graph unsupported by prepared server configuration",
                ));
            }
            let use_graph =
                resources.execution_graph_policy != ExecutionGraphPolicy::Disabled && supported;
            let (executor, decode_graph) = if use_graph {
                let graph = resources
                    .executor
                    .into_owned_decode_graph(&resources.context)
                    .map_err(|e| internal(format!("server graph preparation failed: {e}")))?;
                (None, Some(graph))
            } else {
                (Some(resources.executor), None)
            };
            let eager_numerics = executor
                .as_ref()
                .map_or("existing", |e| e.numerics_profile_id());
            eprintln!(
                "RILEY_GRAPH prepared={} policy={:?} fallback={} gpu_iteration_timing={} numerics={}",
                use_graph,
                resources.execution_graph_policy,
                !use_graph,
                !use_graph,
                decode_graph
                    .as_ref()
                    .map_or(eager_numerics, |graph| graph.numerical_profile_id())
            );
            Ok(Self {
                metadata: resources.metadata,
                model: resources.model,
                scheduler: Some(resources.scheduler),
                context: Some(resources.context),
                stream: Some(resources.stream),
                executor,
                decode_graph,
                timer: Some(resources.timer),
                sampling,
                allowed_tokens,
                addressable_tokens,
                token_index,
                automata: HashMap::new(),
                top_logprobs: Vec::new(),
                row_logits: Vec::new(),
                parallel_sampling: Vec::new(),
                parallel_logits: Vec::new(),
                parallel_span_logits: Vec::new(),
                presampled: Vec::new(),
                gpu_sampling,
                logprob_summaries,
                logprob_summary_device,
                gpu_greedy: resources.gpu_greedy,
                generation_audit: resources.generation_audit,
                greedy_token_workspace,
                requests,
                samples,
                pending_tokens,
                pending_events,
                batch_shapes,
                final_metrics: EngineMetricsSnapshot::default(),
                final_c02_metrics: None,
                clock: Instant::now(),
            })
        }

        fn now_ns(&self) -> u64 {
            u64::try_from(self.clock.elapsed().as_nanos()).unwrap_or(u64::MAX)
        }

        fn scheduler_mut(&mut self) -> Result<&mut Scheduler, BackendError> {
            self.scheduler
                .as_mut()
                .ok_or_else(|| internal("scheduler is already closed"))
        }

        fn request_index_by_engine(&self, request_id: EngineRequestId) -> Option<usize> {
            self.requests
                .iter()
                .position(|request| request.engine_id == request_id)
        }

        fn request_index_by_scheduler(&self, request_id: SchedulerRequestId) -> Option<usize> {
            self.requests
                .iter()
                .position(|request| request.scheduler_id == request_id)
        }

        #[allow(
            clippy::too_many_lines,
            reason = "Publish terminal audit and response state from the same scheduler completion"
        )]
        fn process_completion(
            &mut self,
            completion: &RequestCompletion,
        ) -> Result<Vec<BackendEvent>, BackendError> {
            let Some(index) = self.request_index_by_scheduler(completion.request_id()) else {
                return Ok(Vec::new());
            };
            let generation_audit = self.generation_audit.clone();
            let mut request = self.requests.swap_remove(index);
            let mut events = Vec::new();
            events
                .try_reserve_exact(2)
                .map_err(|_| internal("completion event allocation failed"))?;
            if completion.reason() == RequestFinishReason::Cancelled {
                let delta = if request.cancellation_deferred {
                    request.pre_iteration_cancel_delta.as_str()
                } else if request.state.finish_reason().is_none() {
                    request.state.cancel().map_err(|source| {
                        internal(format!("cancellation flush failed: {source}"))
                    })?
                } else {
                    ""
                };
                // Cancellation flushes withheld text without a new commit.
                // The raw-token stream terminates as an error, so it omits
                // this unattributed flush; ordinary text delivery is unchanged.
                if !delta.is_empty() && !request.include_token_ids {
                    events.push(BackendEvent::new(
                        request.engine_id,
                        GenerationEvent::TokenDelta {
                            text: delta.to_owned(),
                        },
                    ));
                }
            }
            match completion.reason() {
                RequestFinishReason::Length
                | RequestFinishReason::Stop
                | RequestFinishReason::Cancelled => {
                    if let (RequestFinishReason::Stop, Some(structured)) =
                        (completion.reason(), request.structured.as_mut())
                    {
                        let mut automaton = structured
                            .automaton
                            .lock()
                            .map_err(|_| internal("grammar automaton lock poisoned"))?;
                        if !automaton.is_accepting(&mut structured.cursor) {
                            events.push(BackendEvent::new(
                                request.engine_id,
                                GenerationEvent::Failed {
                                    class: ServiceErrorClass::Internal,
                                },
                            ));
                            return Ok(events);
                        }
                    }
                    let usage = TokenUsage::new(
                        request.prompt_tokens,
                        u64::try_from(completion.generated_token_ids().len())
                            .map_err(|_| internal("completion token count overflowed"))?,
                    )
                    .map_err(|_| internal("usage arithmetic overflowed"))?
                    .with_cached_prompt_tokens(
                        u64::try_from(completion.cached_prompt_tokens())
                            .map_err(|_| internal("cached token count overflowed"))?,
                    );
                    let reason = match completion.reason() {
                        RequestFinishReason::Length => FinishReason::Length,
                        RequestFinishReason::Stop => FinishReason::Stop,
                        RequestFinishReason::Cancelled => FinishReason::Cancelled,
                        RequestFinishReason::AdmissionTimeout
                        | RequestFinishReason::ExecutorFailure => unreachable!(),
                    };
                    if matches!(reason, FinishReason::Length | FinishReason::Stop) {
                        if request.include_token_ids
                            && (request.next_delivery_index
                                != completion.generated_token_ids().len()
                                || request.prompt_ids_for_delivery.is_some())
                        {
                            return Err(internal(
                                "terminal committed token delivery count differs",
                            ));
                        }
                        if let Some(generation_audit) = generation_audit.as_ref() {
                            let audit = request.generation_audit.take().ok_or_else(|| {
                                internal("C02 audit sink has no request-local committed record")
                            })?;
                            let record =
                                audit.into_record(&request.state, completion, reason, usage)?;
                            generation_audit.write_record(record).map_err(|error| {
                                internal(format!("C02 generation audit write failed: {error}"))
                            })?;
                        }
                    }
                    events.push(BackendEvent::new(
                        request.engine_id,
                        GenerationEvent::Finished { reason, usage },
                    ));
                }
                RequestFinishReason::AdmissionTimeout => events.push(BackendEvent::new(
                    request.engine_id,
                    GenerationEvent::Failed {
                        class: ServiceErrorClass::Timeout,
                    },
                )),
                RequestFinishReason::ExecutorFailure => events.push(BackendEvent::new(
                    request.engine_id,
                    GenerationEvent::Failed {
                        class: ServiceErrorClass::Internal,
                    },
                )),
            }
            Ok(events)
        }

        fn process_completions(
            &mut self,
            completions: &[RequestCompletion],
        ) -> Result<Vec<BackendEvent>, BackendError> {
            let mut events = Vec::new();
            events
                .try_reserve(completions.len().saturating_mul(2))
                .map_err(|_| internal("completion batch allocation failed"))?;
            for completion in completions {
                events.extend(self.process_completion(completion)?);
            }
            Ok(events)
        }

        /// Samples on the device the rows of `rows` that only scale by a
        /// temperature and cut by top-p (no penalty, no masked finish tokens),
        /// drawing each row's uniform word from its request's own stream, and
        /// removes them from `rows`. Opt-in and output-changing: the device
        /// sampler does not reproduce the host sampler's bits.
        fn sample_rows_on_device(
            &mut self,
            rows: &mut Vec<(usize, usize)>,
        ) -> Result<(), BackendError> {
            let Some((device, records)) = self.gpu_sampling.as_mut() else {
                return Ok(());
            };
            records.clear();
            let mut sampled = Vec::new();
            rows.retain(|&(slot_index, request_index)| {
                let state = &self.requests[request_index].state;
                let params = state.request().sampling_params;
                let top_p = params.top_p.unwrap_or(1.0);
                let eligible = params.temperature > 0.0
                    && params.repetition_penalty.to_bits() == 1.0_f32.to_bits()
                    && state.masked_finish_token_ids().is_empty()
                    && top_p > 0.0
                    && top_p <= 1.0;
                if eligible {
                    sampled.push((slot_index, request_index));
                }
                !eligible
            });
            if sampled.is_empty() {
                return Ok(());
            }
            for &(slot_index, request_index) in &sampled {
                let state = &mut self.requests[request_index].state;
                let params = state.request().sampling_params;
                #[allow(clippy::cast_possible_truncation)]
                let top_p = params.top_p.unwrap_or(1.0) as f32;
                let word = state
                    .sampling_rng()
                    .map_err(|source| internal(format!("sampling RNG failed: {source}")))?
                    .next_u32()
                    .map_err(|source| internal(format!("sampling RNG failed: {source:?}")))?;
                let slot =
                    u32::try_from(slot_index).map_err(|_| internal("output slot overflowed"))?;
                for value in [
                    slot,
                    word,
                    (1.0_f32 / params.temperature).to_bits(),
                    top_p.to_bits(),
                ] {
                    records.extend_from_slice(&value.to_ne_bytes());
                }
            }
            let (executor, stream) = self
                .executor
                .as_mut()
                .zip(self.stream.as_mut())
                .ok_or_else(|| internal("batch executor is already closed"))?;
            executor
                .sample_output_rows_on_device(self.addressable_tokens, device, records, stream)
                .map_err(|source| internal(format!("GPU sampling failed: {source}")))?;
            let record_bytes = riley_runtime::BF16_SAMPLE_RECORD_WORDS * 4;
            for (&(slot_index, _), record) in sampled.iter().zip(records.chunks_exact(record_bytes))
            {
                let token = u32::from_ne_bytes([record[0], record[1], record[2], record[3]]);
                if token == u32::MAX {
                    return Err(internal("GPU sampling rejected a record"));
                }
                *self
                    .presampled
                    .get_mut(slot_index)
                    .ok_or_else(|| internal("output slot is outside the step"))? =
                    Some((token, None));
            }
            Ok(())
        }

        /// Samples the step's plain sampled rows (no grammar, no log
        /// probabilities, not greedy) on several threads before the ordered
        /// commit loop, which then takes their tokens. Each row belongs to a
        /// different request and draws from that request's own stream, and
        /// each thread runs the same sampler as the commit loop, so tokens are
        /// those of sampling the rows one after another.
        #[allow(
            clippy::too_many_lines,
            reason = "Select, download, sample in parallel and record the rows in one ordered pass"
        )]
        fn presample_plain_rows(
            &mut self,
            plan: &riley_scheduler::IterationPlan,
            gpu_greedy: bool,
        ) -> Result<(), BackendError> {
            self.presampled.clear();
            self.presampled.resize(plan.output_slots().len(), None);
            if !gpu_greedy {
                return Ok(());
            }
            let mut rows = Vec::new();
            for &slot in plan.output_slots() {
                let item = plan
                    .prefill_items()
                    .iter()
                    .chain(plan.decode_items())
                    .find(|item| item.output_slot() == Some(slot))
                    .ok_or_else(|| internal("output slot has no scheduler work item"))?;
                let request_index = self
                    .request_index_by_scheduler(item.request_id())
                    .ok_or_else(|| internal("iteration references unknown request"))?;
                let request = &self.requests[request_index];
                let params = request.state.request().sampling_params;
                let plain_sampled = request.structured.is_none()
                    && request.logprobs_top.is_none()
                    && gpu_greedy_ineligibility(
                        true,
                        true,
                        params.temperature,
                        params.repetition_penalty,
                        !request.state.masked_finish_token_ids().is_empty(),
                    )
                    .is_some();
                if plain_sampled {
                    let slot_index = usize::try_from(slot.get())
                        .map_err(|_| internal("output slot overflowed"))?;
                    rows.push((slot_index, request_index));
                }
            }
            if self.gpu_sampling.is_some() {
                self.sample_rows_on_device(&mut rows)?;
            }
            if rows.len() < PARALLEL_SAMPLING_MIN_ROWS {
                return Ok(());
            }
            let row_bytes = self.sampling.vocabulary_size() * 2;
            if self.parallel_logits.len() < rows.len() {
                self.parallel_logits.resize_with(rows.len(), Vec::new);
            }
            // Rows that sit close together come down in one transfer; sparse
            // rows one by one, so greedy rows between them are not copied.
            let first_slot = rows.iter().map(|&(slot, _)| slot).min().unwrap_or(0);
            let span = rows.iter().map(|&(slot, _)| slot).max().unwrap_or(0) + 1 - first_slot;
            let contiguous = span <= 2 * rows.len();
            {
                let (executor, stream) = self
                    .executor
                    .as_mut()
                    .zip(self.stream.as_mut())
                    .ok_or_else(|| internal("batch executor is already closed"))?;
                if contiguous {
                    self.parallel_span_logits.resize(span * row_bytes, 0);
                    executor
                        .download_greedy_rows_logits(
                            first_slot,
                            span,
                            &mut self.parallel_span_logits,
                            stream,
                        )
                        .map_err(|source| {
                            internal(format!("logit rows download failed: {source}"))
                        })?;
                } else {
                    for (&(slot_index, _), logits) in rows.iter().zip(&mut self.parallel_logits) {
                        logits.resize(row_bytes, 0);
                        executor
                            .download_greedy_row_logits(slot_index, logits, stream)
                            .map_err(|source| {
                                internal(format!("logit row download failed: {source}"))
                            })?;
                    }
                }
            }
            let threads = rows
                .len()
                .min(PARALLEL_SAMPLING_MAX_THREADS)
                .min(std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get));
            while self.parallel_sampling.len() < threads {
                let vocabulary_size = self.sampling.vocabulary_size();
                self.parallel_sampling.push(ParallelSamplingScratch {
                    sampling: SamplingWorkspace::new(vocabulary_size)
                        .map_err(|_| internal("parallel sampling workspace allocation failed"))?,
                    allowed_tokens: vec![false; self.allowed_tokens.len()],
                });
            }
            let mut states: Vec<Option<&mut GenerationState>> = self
                .requests
                .iter_mut()
                .map(|request| Some(&mut request.state))
                .collect();
            let mut jobs = Vec::with_capacity(rows.len());
            for (position, &(slot_index, request_index)) in rows.iter().enumerate() {
                let state = states[request_index]
                    .take()
                    .ok_or_else(|| internal("two output slots share one request"))?;
                let logits = if contiguous {
                    let start = (slot_index - first_slot) * row_bytes;
                    &self.parallel_span_logits[start..start + row_bytes]
                } else {
                    self.parallel_logits[position].as_slice()
                };
                jobs.push((slot_index, state, logits));
            }
            let per_thread = jobs.len().div_ceil(threads);
            let addressable_tokens = self.addressable_tokens;
            let outcomes: Vec<Result<PresampledRows, String>> = std::thread::scope(|scope| {
                let handles: Vec<_> = jobs
                    .chunks_mut(per_thread)
                    .zip(self.parallel_sampling.iter_mut())
                    .map(|(chunk, scratch)| {
                        scope.spawn(move || {
                            let mut sampled = Vec::with_capacity(chunk.len());
                            for (slot_index, state, logits) in chunk.iter_mut() {
                                let (token_id, logprob) =
                                    sample_plain_row(scratch, addressable_tokens, logits, state)?;
                                sampled.push((*slot_index, token_id, logprob));
                            }
                            Ok(sampled)
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|handle| {
                        handle
                            .join()
                            .unwrap_or_else(|_| Err("sampling thread panicked".to_owned()))
                    })
                    .collect()
            });
            for outcome in outcomes {
                for (slot_index, token_id, logprob) in outcome.map_err(internal)? {
                    *self
                        .presampled
                        .get_mut(slot_index)
                        .ok_or_else(|| internal("output slot is outside the step"))? =
                        Some((token_id, logprob));
                }
            }
            Ok(())
        }

        #[allow(
            clippy::too_many_lines,
            reason = "Keep selection, token constraints, and response provenance in one ordered iteration"
        )]
        fn sample_iteration(
            &mut self,
            plan: &riley_scheduler::IterationPlan,
            downloaded: &riley_scheduler::DownloadedLlamaIteration,
            selection: C02CommittedSamplingSelection,
        ) -> Result<(), BackendError> {
            const SUMMARY_BYTES: usize = riley_runtime::BF16_LOGPROB_SUMMARY_WORDS * 4;
            self.samples.clear();
            self.pending_tokens.clear();
            let gpu_greedy = selection.selected_backend == C02SamplingBackend::GpuGreedy;
            self.presample_plain_rows(plan, gpu_greedy)?;
            // `sampling_selection_for_plan` chooses one backend for the
            // entire batch. A request-induced CPU selection is attributable
            // to an individual request only when that request is the sole
            // output slot; otherwise another request may have forced the
            // batch-wide CPU path. Preserve this source fact privately so
            // the terminal fallback leaf can fail closed without changing
            // inference behavior or the general audit schema.
            let native_fallback_request_local =
                c02_native_fallback_request_is_local(plan.output_slots().len());
            // Log probabilities of the device's own choice come from a
            // few-word device summary of the row instead of the row itself.
            let mut summary_top = None;
            if gpu_greedy {
                for item in plan.prefill_items().iter().chain(plan.decode_items()) {
                    if item.output_slot().is_none() {
                        continue;
                    }
                    if let Some(index) = self.request_index_by_scheduler(item.request_id()) {
                        let request = &self.requests[index];
                        if request.structured.is_none() {
                            summary_top = summary_top.max(request.logprobs_top);
                        }
                    }
                }
            }
            if let Some(top) = summary_top {
                let bytes = plan.output_slots().len() * SUMMARY_BYTES;
                self.logprob_summaries.resize(bytes, 0);
                let (executor, stream) = self
                    .executor
                    .as_mut()
                    .zip(self.stream.as_mut())
                    .ok_or_else(|| internal("batch executor is already closed"))?;
                let device = self
                    .logprob_summary_device
                    .as_mut()
                    .ok_or_else(|| internal("logprob summary buffer is missing"))?;
                executor
                    .download_logprob_summaries(
                        self.addressable_tokens,
                        u32::from(top),
                        device,
                        &mut self.logprob_summaries,
                        stream,
                    )
                    .map_err(|source| internal(format!("logprob summary failed: {source}")))?;
            }
            for &slot in plan.output_slots() {
                let item = plan
                    .prefill_items()
                    .iter()
                    .chain(plan.decode_items())
                    .find(|item| item.output_slot() == Some(slot))
                    .ok_or_else(|| internal("output slot has no scheduler work item"))?;
                let request_index = self
                    .request_index_by_scheduler(item.request_id())
                    .ok_or_else(|| internal("iteration references unknown request"))?;
                let request = &mut self.requests[request_index];
                let mut logprob = None;
                // The device's choice stands whenever the grammar admits it:
                // the unconstrained maximum is then also the masked one, and
                // the row is not worth a download. End-of-sequence and masked
                // finishes keep their rules on the full path below.
                let device_token = if gpu_greedy {
                    let token_id = downloaded.greedy_token_for_slot(slot).map_err(|source| {
                        internal(format!("greedy token routing failed: {source}"))
                    })?;
                    // A row that samples, has a penalty or masks its finish
                    // tokens takes its logits row to the CPU sampler below.
                    let params = request.state.request().sampling_params;
                    let greedy_row = gpu_greedy_ineligibility(
                        true,
                        true,
                        params.temperature,
                        params.repetition_penalty,
                        !request.state.masked_finish_token_ids().is_empty(),
                    )
                    .is_none();
                    let admitted = greedy_row
                        && match request.structured.as_mut() {
                            None => true,
                            Some(structured) => {
                                let mut automaton = structured
                                    .automaton
                                    .lock()
                                    .map_err(|_| internal("grammar automaton lock poisoned"))?;
                                request.state.masked_finish_token_ids().is_empty()
                                    && !self.model.spec().special_tokens().eos().contains(&token_id)
                                    && automaton.allows(
                                        &mut structured.cursor,
                                        &self.token_index,
                                        token_id,
                                    )
                            }
                        };
                    admitted.then_some(token_id)
                } else {
                    None
                };
                let summarized = request
                    .logprobs_top
                    .filter(|_| summary_top.is_some() && request.structured.is_none());
                let (token_id, token_logprob) = if let (Some(token_id), None) =
                    (device_token, request.logprobs_top)
                {
                    (token_id, Some(0.0))
                } else if let (Some(token_id), Some(top)) = (device_token, summarized) {
                    let index = usize::try_from(slot.get())
                        .map_err(|_| internal("output slot overflowed"))?;
                    let record = self
                        .logprob_summaries
                        .get(index * SUMMARY_BYTES..(index + 1) * SUMMARY_BYTES)
                        .ok_or_else(|| internal("output slot has no logprob summary"))?;
                    let word = |at: usize| {
                        u32::from_ne_bytes([
                            record[4 * at],
                            record[4 * at + 1],
                            record[4 * at + 2],
                            record[4 * at + 3],
                        ])
                    };
                    let lanes: [f32; riley_runtime::sampling::LOGPROB_LANES] =
                        std::array::from_fn(|lane| f32::from_bits(word(2 + lane)));
                    let selected = (word(0) != 0).then(|| f32::from_bits(word(18)));
                    let mut top_logits = [(0_u32, 0.0_f32); 20];
                    let mut count = 0;
                    for rank in 0..usize::from(top) {
                        let token = word(19 + 2 * rank);
                        if token == u32::MAX {
                            break;
                        }
                        top_logits[count] = (token, f32::from_bits(word(20 + 2 * rank)));
                        count += 1;
                    }
                    let chosen = SamplingWorkspace::logprobs_from_summary(
                        f32::from_bits(word(1)),
                        &lanes,
                        selected,
                        &top_logits[..count],
                        &mut self.top_logprobs,
                    );
                    logprob = Some(Box::new(describe_logprobs(
                        &self.model,
                        request.decoded_token_bytes.len(),
                        (token_id, chosen),
                        &self.top_logprobs,
                    )));
                    (token_id, Some(0.0))
                } else if let Some(Some((token_id, token_logprob))) = usize::try_from(slot.get())
                    .ok()
                    .and_then(|index| self.presampled.get(index).copied())
                {
                    (token_id, token_logprob)
                } else {
                    let logits = if gpu_greedy {
                        let (executor, stream) =
                            self.executor
                                .as_mut()
                                .zip(self.stream.as_mut())
                                .ok_or_else(|| internal("batch executor is already closed"))?;
                        let index = usize::try_from(slot.get())
                            .map_err(|_| internal("output slot overflowed"))?;
                        self.row_logits
                            .resize(self.sampling.vocabulary_size() * 2, 0);
                        executor
                            .download_greedy_row_logits(index, &mut self.row_logits, stream)
                            .map_err(|source| {
                                internal(format!("logit row download failed: {source}"))
                            })?;
                        self.row_logits.as_slice()
                    } else {
                        downloaded
                            .logits_for_slot(slot)
                            .map_err(|source| internal(format!("logit routing failed: {source}")))?
                    };
                    let (sampled_id, sampled_logprob) = if let Some(token_id) = device_token {
                        (token_id, Some(0.0))
                    } else {
                        self.allowed_tokens.fill(false);
                        self.allowed_tokens[..self.addressable_tokens].fill(true);
                        for &masked_id in request.state.masked_finish_token_ids() {
                            let index = usize::try_from(masked_id)
                                .map_err(|_| internal("masked token ID cannot index vocabulary"))?;
                            let allowed = self
                                .allowed_tokens
                                .get_mut(index)
                                .ok_or_else(|| internal("masked token ID is outside vocabulary"))?;
                            *allowed = false;
                        }
                        if let Some(structured) = request.structured.as_mut() {
                            let mut automaton = structured
                                .automaton
                                .lock()
                                .map_err(|_| internal("grammar automaton lock poisoned"))?;
                            let complete = automaton.is_accepting(&mut structured.cursor);
                            let continuable = automaton.apply_mask(
                                &mut structured.cursor,
                                &self.token_index,
                                &mut self.allowed_tokens,
                            );
                            // EOS can settle an exhausted vocabulary. Completion
                            // then publishes a request-local failure if the grammar
                            // is incomplete, instead of a successful stop.
                            if complete || !continuable {
                                for &token_id in self.model.spec().special_tokens().eos() {
                                    if let Some(allowed) =
                                        self.allowed_tokens.get_mut(token_id as usize)
                                    {
                                        *allowed = true;
                                    }
                                }
                            }
                        }
                        // Greedy rows skip the vocabulary-sized distribution; the
                        // selection and its errors are those of the full path.
                        let greedy = self
                            .sampling
                            .greedy_bf16_native(
                                logits,
                                TokenConstraints::AllowedMask(&self.allowed_tokens),
                                request.state.history_token_ids(),
                                request.state.request().sampling_params,
                            )
                            .map_err(|source| internal(format!("sampling failed: {source}")))?;
                        let sample = if let Some(sample) = greedy {
                            request.state.pre_step().map_err(|source| {
                                internal(format!("sampling RNG failed: {source}"))
                            })?;
                            sample
                        } else {
                            let distribution = self
                                .sampling
                                .process_bf16_native(
                                    logits,
                                    TokenConstraints::AllowedMask(&self.allowed_tokens),
                                    request.state.history_token_ids(),
                                    request.state.request().sampling_params,
                                )
                                .map_err(|source| internal(format!("sampling failed: {source}")))?;
                            distribution
                                .sample(request.state.sampling_rng().map_err(|source| {
                                    internal(format!("sampling RNG failed: {source}"))
                                })?)
                                .map_err(|source| {
                                    internal(format!("sampling RNG failed: {source}"))
                                })?
                        };
                        (sample.token_id(), sample.token_logprob())
                    };
                    if let Some(top) = request.logprobs_top {
                        let selected = self.sampling.raw_logprobs_bf16_native(
                            logits,
                            self.addressable_tokens,
                            sampled_id,
                            usize::from(top),
                            &mut self.top_logprobs,
                        );
                        logprob = Some(Box::new(describe_logprobs(
                            &self.model,
                            request.decoded_token_bytes.len(),
                            (sampled_id, selected),
                            &self.top_logprobs,
                        )));
                    }
                    (sampled_id, sampled_logprob)
                };
                if let Some(structured) = request.structured.as_mut() {
                    let mut automaton = structured
                        .automaton
                        .lock()
                        .map_err(|_| internal("grammar automaton lock poisoned"))?;
                    if !automaton.advance(
                        &mut structured.cursor,
                        self.token_index.token_bytes(token_id),
                    ) {
                        return Err(internal("sampled token left its grammar"));
                    }
                }
                let needs_decoding = request
                    .state
                    .token_needs_decoding(token_id)
                    .map_err(|source| internal(format!("token acceptance failed: {source}")))?;
                let decoded_count = if needs_decoding {
                    self.model
                        .tokenizer()
                        .decode_token_bytes_with_state(
                            token_id,
                            DecodeOptions {
                                skip_special_tokens: true,
                            },
                            &mut request.decoded_token_bytes,
                            &mut request.token_decode_state,
                        )
                        .map_err(|source| internal(format!("token decoding failed: {source}")))?
                } else {
                    0
                };
                let decoded =
                    needs_decoding.then_some(&request.decoded_token_bytes[..decoded_count]);
                let generated = request
                    .state
                    .accept_token(token_id, token_logprob, decoded)
                    .map_err(|source| internal(format!("token acceptance failed: {source}")))?;
                let stop = matches!(
                    generated.finish_reason(),
                    Some(
                        RuntimeFinishReason::Eos
                            | RuntimeFinishReason::StopToken
                            | RuntimeFinishReason::StopString
                    )
                );
                self.samples
                    .push(SampledIterationToken::new(token_id, stop));
                self.pending_tokens.push(PendingToken {
                    scheduler_id: item.request_id(),
                    token_id,
                    text_delta: generated.text_delta().to_owned(),
                    logprob,
                    selection,
                    native_fallback_request_local,
                });
            }
            Ok(())
        }

        #[allow(clippy::float_cmp)]
        fn sampling_selection_for_plan(
            &self,
            plan: &riley_scheduler::IterationPlan,
        ) -> Result<C02CommittedSamplingSelection, BackendError> {
            let configured_backend = if self.gpu_greedy {
                C02SamplingBackend::GpuGreedy
            } else {
                C02SamplingBackend::CpuNormative
            };
            let static_ineligibility = gpu_greedy_ineligibility(
                self.gpu_greedy,
                self.addressable_tokens == self.sampling.vocabulary_size()
                    || self
                        .executor
                        .as_ref()
                        .and_then(|executor| executor.config().greedy_candidate_count())
                        == Some(self.addressable_tokens),
                0.0,
                1.0,
                false,
            );
            if let Some(reason) = static_ineligibility {
                return Ok(C02CommittedSamplingSelection {
                    iteration_id: plan.iteration_id().get(),
                    configured_backend,
                    selected_backend: C02SamplingBackend::CpuNormative,
                    ineligibility_reason: Some(reason),
                    committed: false,
                });
            }
            for &slot in plan.output_slots() {
                let item = plan
                    .prefill_items()
                    .iter()
                    .chain(plan.decode_items())
                    .find(|item| item.output_slot() == Some(slot))
                    .ok_or_else(|| internal("output slot has no scheduler work item"))?;
                let request_index = self
                    .request_index_by_scheduler(item.request_id())
                    .ok_or_else(|| internal("iteration references unknown request"))?;
                let request = &self.requests[request_index];
                // The executor can hand single rows back from an eager greedy
                // step; a graph-owned one cannot.
                if self.decode_graph.is_some()
                    && (request.structured.is_some() || request.logprobs_top.is_some())
                {
                    return Ok(C02CommittedSamplingSelection {
                        iteration_id: plan.iteration_id().get(),
                        configured_backend,
                        selected_backend: C02SamplingBackend::CpuNormative,
                        ineligibility_reason: Some(super::C02GpuGreedyIneligibility::RequestLogits),
                        committed: false,
                    });
                }
                // An eager greedy step hands rows that need the CPU sampler
                // their own logits (see `device_token` in the commit), so a
                // sampled request no longer moves the whole step, and every
                // greedy row in it, onto the CPU path. A graph-owned step
                // cannot hand rows back and keeps the per-step rule.
                if self.decode_graph.is_none() {
                    continue;
                }
                let state = &request.state;
                let params = state.request().sampling_params;
                if let Some(reason) = gpu_greedy_ineligibility(
                    true,
                    true,
                    params.temperature,
                    params.repetition_penalty,
                    !state.masked_finish_token_ids().is_empty(),
                ) {
                    return Ok(C02CommittedSamplingSelection {
                        iteration_id: plan.iteration_id().get(),
                        configured_backend,
                        selected_backend: C02SamplingBackend::CpuNormative,
                        ineligibility_reason: Some(reason),
                        committed: false,
                    });
                }
            }
            Ok(C02CommittedSamplingSelection {
                iteration_id: plan.iteration_id().get(),
                configured_backend,
                selected_backend: C02SamplingBackend::GpuGreedy,
                ineligibility_reason: None,
                committed: false,
            })
        }

        fn record_committed_audit_tokens(
            &mut self,
            token_events: &[riley_scheduler::TokenEvent],
        ) -> Result<(), BackendError> {
            if self.generation_audit.is_none() {
                return Ok(());
            }
            if token_events.len() != self.pending_tokens.len() {
                return Err(internal(
                    "scheduler committed tokens do not exactly cover C02 audit staging",
                ));
            }
            for (index, token) in token_events.iter().enumerate() {
                if token_events[..index]
                    .iter()
                    .any(|earlier| earlier.request_id() == token.request_id())
                {
                    return Err(internal(
                        "scheduler committed duplicate C02 audit request token",
                    ));
                }
                let pending_count = self
                    .pending_tokens
                    .iter()
                    .filter(|pending| pending.scheduler_id == token.request_id())
                    .count();
                if pending_count != 1 {
                    return Err(internal(
                        "C02 audit staging has missing or duplicate request token",
                    ));
                }
                let pending = self
                    .pending_tokens
                    .iter()
                    .find(|pending| pending.scheduler_id == token.request_id())
                    .ok_or_else(|| internal("C02 audit staging lookup failed"))?;
                if pending.token_id != token.token_id() {
                    return Err(internal("C02 audit token differs from scheduler commit"));
                }
                let request_index = self
                    .request_index_by_scheduler(token.request_id())
                    .ok_or_else(|| internal("C02 audit token targets unknown request"))?;
                let request_audit = self.requests[request_index]
                    .generation_audit
                    .as_ref()
                    .ok_or_else(|| internal("C02 audit sink has no request staging"))?;
                if request_audit.output_tokens.len() == request_audit.output_tokens.capacity()
                    || request_audit.selections.len() == request_audit.selections.capacity()
                {
                    return Err(internal("C02 audit request staging capacity exhausted"));
                }
            }
            for token in token_events {
                let (token_id, emitted_text_delta, selection, native_fallback_request_local) = {
                    let pending = self
                        .pending_tokens
                        .iter()
                        .find(|pending| pending.scheduler_id == token.request_id())
                        .ok_or_else(|| internal("C02 audit staging lookup failed"))?;
                    (
                        pending.token_id,
                        pending.text_delta.clone(),
                        pending.selection,
                        pending.native_fallback_request_local,
                    )
                };
                let selection =
                    selection_after_scheduler_commit(selection, true).ok_or_else(|| {
                        internal("C02 audit selection was not promoted after scheduler commit")
                    })?;
                let request_index = self
                    .request_index_by_scheduler(token.request_id())
                    .ok_or_else(|| internal("C02 audit token targets unknown request"))?;
                self.requests[request_index]
                    .generation_audit
                    .as_mut()
                    .ok_or_else(|| internal("C02 audit sink has no request staging"))?
                    .record_committed(
                        token_id,
                        &emitted_text_delta,
                        selection,
                        native_fallback_request_local,
                    )?;
            }
            Ok(())
        }

        fn snapshot_cancel_deltas(
            &mut self,
            plan: &riley_scheduler::IterationPlan,
        ) -> Result<(), BackendError> {
            for item in plan.prefill_items().iter().chain(plan.decode_items()) {
                let request_index = self
                    .request_index_by_scheduler(item.request_id())
                    .ok_or_else(|| internal("iteration references unknown request"))?;
                let request = &mut self.requests[request_index];
                request.pre_iteration_cancel_delta.clear();
                request
                    .pre_iteration_cancel_delta
                    .push_str(visible_utf8_prefix(
                        request.state.stop_state().pending_bytes(),
                    ));
            }
            Ok(())
        }

        fn settle_execution_failure(
            &mut self,
            failure: &riley_scheduler::IterationExecutionFailure,
        ) -> Result<Vec<BackendEvent>, BackendError> {
            // The affected requests only see a generic internal error; the
            // cause stays in the server log.
            eprintln!("riley iteration execution failure: {}", failure.error());
            let Some((iteration_id, abort)) = failure.abort_data() else {
                return Err(internal(format!(
                    "executor failed without proven stream quiescence: {}",
                    failure.error()
                )));
            };
            let now_ns = self.now_ns();
            let updates = self
                .scheduler_mut()?
                .abort_iteration(iteration_id, abort, now_ns)
                .map_err(|source| internal(format!("iteration abort failed: {source}")))?;
            if abort == ExecutionAbort::NotDispatched {
                return Err(internal(format!(
                    "iteration failed before dispatch: {}",
                    failure.error()
                )));
            }
            self.process_completions(updates.completions())
        }

        #[allow(
            clippy::too_many_lines,
            reason = "Finalize accounting and close every owned CUDA resource on the same path"
        )]
        fn close_resources(&mut self) -> Result<(), BackendError> {
            let mut first_error = None;
            let mut final_scheduler = None;
            let mut final_allocation = None;
            if let Some(graph) = self.decode_graph.take() {
                eprintln!("RILEY_GRAPH close replays={}", graph.replay_count());
                graph.close().map_err(|e| {
                    internal(format!("graph close failed; KV remains retained: {e}"))
                })?;
            }

            if self
                .scheduler
                .as_ref()
                .is_some_and(|scheduler| scheduler.inflight_iteration_id().is_some())
            {
                let synchronized = self
                    .stream
                    .as_mut()
                    .ok_or_else(|| internal("in-flight scheduler has no CUDA stream"))?
                    .synchronize();
                match synchronized {
                    Ok(()) => {
                        let iteration = self
                            .scheduler
                            .as_ref()
                            .and_then(Scheduler::inflight_iteration_id)
                            .ok_or_else(|| internal("in-flight iteration disappeared"))?;
                        let now_ns = self.now_ns();
                        if let Err(source) = self.scheduler_mut()?.abort_iteration(
                            iteration,
                            ExecutionAbort::DeviceQuiescedMutationUnknown,
                            now_ns,
                        ) {
                            first_error = Some(format!("final iteration abort failed: {source}"));
                        }
                    }
                    Err(source) => {
                        first_error = Some(format!(
                            "CUDA stream quiescence could not be proven during shutdown: {source}"
                        ));
                    }
                }
            }
            if first_error.is_none() {
                if let Some(scheduler) = self.scheduler.take() {
                    match scheduler.close(self.now_ns(), None) {
                        Ok(output) => {
                            final_scheduler = Some(output.final_metrics());
                        }
                        Err(source) => {
                            first_error = Some(format!("scheduler close failed: {source}"));
                        }
                    }
                }
            }
            if let Some(executor) = self.executor.take() {
                if let Err(source) = executor.close() {
                    first_error.get_or_insert_with(|| format!("executor close failed: {source}"));
                }
            }
            if let Some((buffer, _)) = self.gpu_sampling.take() {
                if let Err(source) = buffer.close() {
                    first_error
                        .get_or_insert_with(|| format!("GPU sampling close failed: {source}"));
                }
            }
            if let Some(buffer) = self.logprob_summary_device.take() {
                if let Err(source) = buffer.close() {
                    first_error
                        .get_or_insert_with(|| format!("logprob summary close failed: {source}"));
                }
            }
            if let Some(timer) = self.timer.take() {
                if let Err(source) = timer.close() {
                    first_error.get_or_insert_with(|| format!("CUDA timer close failed: {source}"));
                }
            }
            if let Some(mut stream) = self.stream.take() {
                if let Err(source) = stream.synchronize() {
                    first_error
                        .get_or_insert_with(|| format!("stream synchronize failed: {source}"));
                }
                if let Err(source) = stream.close() {
                    first_error.get_or_insert_with(|| format!("stream close failed: {source}"));
                }
            }
            if first_error.is_none() {
                match self.context.as_ref() {
                    Some(context) => match context.allocation_stats() {
                        Ok(allocation) => {
                            final_allocation = Some(EngineAllocationMetrics {
                                device_live_bytes: allocation.device_live_bytes(),
                                device_live_allocations: allocation.device_live_allocations(),
                                pinned_host_live_bytes: allocation.pinned_host_live_bytes(),
                                pinned_host_live_allocations: allocation
                                    .pinned_host_live_allocations(),
                            });
                        }
                        Err(source) => {
                            first_error = Some(format!(
                                "final allocation metrics failed before context close: {source}"
                            ));
                        }
                    },
                    None => {
                        first_error = Some("CUDA context is already closed".to_owned());
                    }
                }
            }
            if let Some(context) = self.context.take() {
                if let Err(source) = context.close() {
                    first_error.get_or_insert_with(|| format!("context close failed: {source}"));
                }
            }
            if let Some(detail) = first_error {
                return Err(internal(detail));
            }
            let allocation =
                final_allocation.expect("successful CUDA close always samples allocation metrics");
            self.final_metrics = EngineMetricsSnapshot {
                // Preserve the pre-existing generic shutdown payload;
                // C02 consumes the typed scheduler close snapshot below.
                scheduler: None,
                aging_overrides: final_scheduler.map_or(0, |s| s.aging_overrides),
                batch_shapes: Some(self.batch_shapes),
                prefix_cache: final_scheduler
                    .as_ref()
                    .map(EnginePrefixCacheMetrics::from)
                    .unwrap_or_default(),
                allocation: Some(allocation),
            };
            self.final_c02_metrics = final_scheduler.and_then(|scheduler| {
                C02CaptureMetrics::from_source_snapshots(false, scheduler, allocation).ok()
            });
            Ok(())
        }
    }

    impl EngineBackend for CudaBackend {
        fn supports_token_ids(&self) -> bool {
            true
        }

        fn supports_token_constraints(&self) -> bool {
            true
        }

        fn admit(
            &mut self,
            request_id: EngineRequestId,
            metadata: &RequestMetadata,
            request: &GenerationRequest,
        ) -> Result<(), BackendError> {
            if request.model_id != self.metadata.model_id {
                return Err(private_request_error("request selected a different model"));
            }
            if request.max_new_tokens == 0
                || request.max_new_tokens > self.metadata.max_output_tokens
            {
                return Err(private_request_error(
                    "requested output token count is outside server bounds",
                ));
            }
            let prompt_token_ids = self
                .model
                .tokenizer()
                .encode(
                    &request.prompt,
                    EncodeOptions {
                        add_special_tokens: request.add_special_tokens,
                    },
                )
                .map_err(|_| private_request_error("prompt tokenization failed"))?;
            self.admit_tokenized(request_id, metadata, request, prompt_token_ids)
        }

        fn prompt_tokenizer(&self) -> Option<Arc<dyn riley_model::Tokenizer>> {
            Some(self.model.shared_tokenizer())
        }

        #[allow(
            clippy::too_many_lines,
            reason = "Validate and reserve scheduler state before admitting the request"
        )]
        fn admit_tokenized(
            &mut self,
            request_id: EngineRequestId,
            metadata: &RequestMetadata,
            request: &GenerationRequest,
            prompt_token_ids: Vec<u32>,
        ) -> Result<(), BackendError> {
            if request.model_id != self.metadata.model_id {
                return Err(private_request_error("request selected a different model"));
            }
            if request.max_new_tokens == 0
                || request.max_new_tokens > self.metadata.max_output_tokens
            {
                return Err(private_request_error(
                    "requested output token count is outside server bounds",
                ));
            }
            let owned = self
                .executor
                .as_ref()
                .is_some_and(|e| e.config().owned_hf_eager_bf16());
            if owned {
                let c = self
                    .scheduler
                    .as_ref()
                    .ok_or_else(|| internal("scheduler unavailable"))?
                    .config();
                if !super::owned_prefill_shape_valid(
                    true,
                    prompt_token_ids.len(),
                    c.iteration_token_budget,
                    c.max_prefill_chunk_tokens,
                ) {
                    return Err(private_request_error(
                        "prompt exceeds the owned profile full-prefill token budget",
                    ));
                }
            }
            if let Some(graph) = &self.decode_graph {
                graph
                    .validate_request_shape(prompt_token_ids.len(), request.max_new_tokens)
                    .map_err(|_| {
                        private_request_error("request is outside graph numerical profile bounds")
                    })?;
            }
            let total_tokens = prompt_token_ids
                .len()
                .checked_add(request.max_new_tokens)
                .ok_or_else(|| private_request_error("request token count overflowed"))?;
            if total_tokens > self.model.spec().max_sequence_length() {
                return Err(private_request_error(
                    "request exceeds model context window",
                ));
            }
            let prompt_tokens = u64::try_from(prompt_token_ids.len())
                .map_err(|_| internal("prompt token count overflowed"))?;
            let runtime_request = RuntimeGenerationRequest {
                request_id: metadata.request_id.as_bytes().to_vec(),
                seed: request.sampling.seed.unwrap_or(0),
                prompt_token_ids: prompt_token_ids.clone(),
                sampling_params: SamplingParams {
                    temperature: request.sampling.temperature,
                    top_k: None,
                    top_p: Some(f64::from(request.sampling.top_p)),
                    repetition_penalty: 1.0,
                },
                min_new_tokens: 0,
                max_new_tokens: request.max_new_tokens,
                eos_token_ids: self.model.spec().special_tokens().eos().to_vec(),
                stop_token_ids: Vec::new(),
                stop_strings: request.stop_sequences.clone(),
            };
            let state = GenerationState::new(
                runtime_request,
                self.sampling.vocabulary_size(),
                self.model.tokenizer().maximum_decoded_token_bytes(),
            )
            .map_err(|_| private_request_error("generation request validation failed"))?;
            let mut decoded_token_bytes = Vec::new();
            let maximum_bytes = self.model.tokenizer().maximum_decoded_token_bytes();
            decoded_token_bytes
                .try_reserve_exact(maximum_bytes)
                .map_err(|_| internal("decoded-token buffer allocation failed"))?;
            decoded_token_bytes.resize(maximum_bytes, 0);
            let mut pre_iteration_cancel_delta = String::new();
            pre_iteration_cancel_delta
                .try_reserve_exact(maximum_bytes)
                .map_err(|_| internal("cancellation delta allocation failed"))?;
            let generation_audit = self
                .generation_audit
                .is_some()
                .then(|| C02RequestAudit::new(metadata, request.stream, request.max_new_tokens))
                .transpose()?;
            let now_ns = self.now_ns();
            let prompt_ids_for_delivery = if request.include_token_ids {
                let mut ids = Vec::new();
                ids.try_reserve_exact(prompt_token_ids.len())
                    .map_err(|_| internal("prompt token delivery allocation failed"))?;
                ids.extend_from_slice(&prompt_token_ids);
                Some(ids)
            } else {
                None
            };
            let submission = self
                .scheduler_mut()?
                .submit(
                    RequestDescriptor::new(prompt_token_ids, request.max_new_tokens),
                    now_ns,
                )
                .map_err(|source| scheduler_admission_error(&source))?;
            let structured = match request.grammar.as_ref() {
                Some(grammar) => {
                    if self.automata.len() >= MAX_CACHED_AUTOMATA {
                        self.automata
                            .retain(|_, automaton| Arc::strong_count(automaton) > 1);
                    }
                    let automaton =
                        Arc::clone(self.automata.entry(Arc::clone(grammar)).or_insert_with(|| {
                            Arc::new(Mutex::new(GrammarAutomaton::new(Arc::clone(grammar))))
                        }));
                    let cursor = automaton
                        .lock()
                        .map_err(|_| internal("grammar automaton lock poisoned"))?
                        .start();
                    Some(StructuredRequest { automaton, cursor })
                }
                None => None,
            };
            self.requests.push(CudaRequest {
                engine_id: request_id,
                scheduler_id: submission.request_id(),
                state,
                decoded_token_bytes,
                token_decode_state: riley_model::TokenDecodeState::default(),
                prompt_tokens,
                cancellation_deferred: false,
                pre_iteration_cancel_delta,
                generation_audit,
                include_token_ids: request.include_token_ids,
                prompt_ids_for_delivery,
                next_delivery_index: 0,
                logprobs_top: request.logprobs_top,
                structured,
            });
            Ok(())
        }

        fn cancel(
            &mut self,
            request_id: EngineRequestId,
        ) -> Result<Vec<BackendEvent>, BackendError> {
            let Some(index) = self.request_index_by_engine(request_id) else {
                return Ok(Vec::new());
            };
            let scheduler_id = self.requests[index].scheduler_id;
            let now_ns = self.now_ns();
            let outcome = self
                .scheduler_mut()?
                .cancel(scheduler_id, now_ns)
                .map_err(|source| internal(format!("scheduler cancellation failed: {source}")))?;
            if outcome.deferred_until_iteration_settles() {
                self.requests[index].cancellation_deferred = true;
                return Ok(Vec::new());
            }
            match outcome.completion().cloned() {
                Some(completion) => self.process_completion(&completion),
                None => Ok(Vec::new()),
            }
        }

        #[allow(clippy::too_many_lines)]
        fn step(&mut self) -> Result<Vec<BackendEvent>, BackendError> {
            if let Some(event) = self.pending_events.pop_front() {
                return Ok(vec![event]);
            }
            let now_ns = self.now_ns();
            let planning = self
                .scheduler_mut()?
                .plan_iteration(now_ns)
                .map_err(|source| internal(format!("iteration planning failed: {source}")))?;
            let (plan, completions) = planning.into_parts();
            let mut events = self.process_completions(&completions)?;
            let Some(plan) = plan else {
                return Ok(events);
            };
            self.snapshot_cancel_deltas(&plan)?;
            let selection = self.sampling_selection_for_plan(&plan)?;
            let gpu_greedy = selection.selected_backend == C02SamplingBackend::GpuGreedy;
            let expected_active_rows = plan.total_tokens();
            riley_runtime::host_trace::lap_here(riley_runtime::host_trace::PLAN);
            let (mut downloaded, timing, staged_shape) =
                if let Some(graph) = self.decode_graph.as_mut() {
                    let execution = riley_scheduler::execute_llama_iteration_graph(
                        &plan,
                        graph,
                        gpu_greedy.then_some(&mut self.greedy_token_workspace),
                    );
                    match execution {
                        Ok(downloaded) => (
                            downloaded,
                            riley_scheduler::IterationTiming::default(),
                            None,
                        ),
                        Err(failure) => {
                            // No eager retry and no scheduler abort on unknown completion.
                            return Err(internal(format!(
                                "graph iteration failed: {}",
                                failure.error()
                            )));
                        }
                    }
                } else {
                    let executor = self
                        .executor
                        .as_mut()
                        .ok_or_else(|| internal("batch executor is already closed"))?;
                    let stream = self
                        .stream
                        .as_mut()
                        .ok_or_else(|| internal("CUDA stream is already closed"))?;
                    let timer = self
                        .timer
                        .as_mut()
                        .ok_or_else(|| internal("CUDA timer is already closed"))?;
                    let execution = if gpu_greedy {
                        execute_llama_iteration_greedy_timed_with_workspace(
                            &plan,
                            executor,
                            stream,
                            timer,
                            &mut self.greedy_token_workspace,
                        )
                    } else {
                        execute_llama_iteration_timed(&plan, executor, stream, timer)
                    };
                    match execution {
                        Ok((downloaded, timing)) => {
                            let staged_shape = executor
                                .last_shape_observation()
                                .filter(|shape| shape.active_rows() == expected_active_rows)
                                .map(|shape| BatchShapeExecutionSample {
                                    active_rows: shape.active_rows(),
                                    selected_dense_rows: shape.selected_dense_rows(),
                                    padding_rows: shape.padding_rows(),
                                    gpu_execution_ns: timing.gpu_execution_ns(),
                                });
                            (downloaded, timing, staged_shape)
                        }
                        Err(failure) => {
                            events.extend(self.settle_execution_failure(&failure)?);
                            return Ok(events);
                        }
                    }
                };
            let sampling = self.sample_iteration(&plan, &downloaded, selection);
            riley_runtime::host_trace::lap_here(riley_runtime::host_trace::SAMPLE);
            if gpu_greedy {
                if let Err(source) =
                    downloaded.restore_greedy_token_workspace(&mut self.greedy_token_workspace)
                {
                    let (iteration, abort) = downloaded.abort_data();
                    let detail = format!("greedy-token workspace recovery failed: {source}");
                    let now_ns = self.now_ns();
                    self.scheduler_mut()?
                        .abort_iteration(iteration, abort, now_ns)
                        .map_err(|abort_source| {
                            internal(format!(
                                "workspace-recovery abort failed after {detail}: {abort_source}"
                            ))
                        })?;
                    return Err(internal(detail));
                }
            }
            if let Err(error) = sampling {
                let (iteration, abort) = downloaded.abort_data();
                let now_ns = self.now_ns();
                let _ = self
                    .scheduler_mut()?
                    .abort_iteration(iteration, abort, now_ns)
                    .map_err(|source| internal(format!("sampling abort failed: {source}")))?;
                return Err(error);
            }
            let result = match downloaded.into_result(&self.samples, timing) {
                Ok(result) => result,
                Err(failure) => {
                    let (iteration, abort) = failure.abort_data();
                    let detail = format!("iteration result construction failed: {failure}");
                    let now_ns = self.now_ns();
                    self.scheduler_mut()?
                        .abort_iteration(iteration, abort, now_ns)
                        .map_err(|source| {
                            internal(format!(
                                "result-construction abort failed after {detail}: {source}"
                            ))
                        })?;
                    return Err(internal(detail));
                }
            };
            let now_ns = self.now_ns();
            let updates = match self.scheduler_mut()?.complete_iteration(&result, now_ns) {
                Ok(updates) => updates,
                Err(source) => {
                    let detail = format!("scheduler commit failed: {source}");
                    if self
                        .scheduler
                        .as_ref()
                        .and_then(Scheduler::inflight_iteration_id)
                        == Some(result.iteration_id())
                    {
                        let now_ns = self.now_ns();
                        self.scheduler_mut()?
                            .abort_iteration(
                                result.iteration_id(),
                                ExecutionAbort::DeviceQuiescedMutationUnknown,
                                now_ns,
                            )
                            .map_err(|abort_source| {
                                internal(format!(
                                    "commit abort failed after {detail}: {abort_source}"
                                ))
                            })?;
                    }
                    return Err(internal(detail));
                }
            };
            if let Some(sample) = updates.iteration_metric() {
                if let (Some(scheduler), Some(shape)) = (&mut self.scheduler, staged_shape) {
                    scheduler.observe_step_time(shape.selected_dense_rows, sample);
                }
                record_committed_batch_shape(&mut self.batch_shapes, staged_shape, true);
                if self.batch_shapes.by_phase.record(sample).is_none() {
                    self.batch_shapes.metrics_degraded = true;
                }
            }
            self.record_committed_audit_tokens(updates.token_events())?;
            riley_runtime::host_trace::lap_here(riley_runtime::host_trace::COMMIT);

            // External publication starts only after the authoritative commit
            // above returns successfully.
            for token in updates.token_events() {
                let pending = self
                    .pending_tokens
                    .iter()
                    .find(|pending| pending.scheduler_id == token.request_id())
                    .ok_or_else(|| internal("committed token has no staged publication"))?;
                if pending.token_id != token.token_id() {
                    return Err(internal("committed token differs from staged sample"));
                }
                let request_index = self
                    .request_index_by_scheduler(token.request_id())
                    .ok_or_else(|| internal("committed token targets unknown request"))?;
                let text = pending.text_delta.clone();
                let logprob = pending.logprob.clone();
                let request = &mut self.requests[request_index];
                let event = if request.include_token_ids {
                    if token.generated_index() != request.next_delivery_index
                        || (token.generated_index() == 0)
                            != request.prompt_ids_for_delivery.is_some()
                    {
                        return Err(internal(
                            "committed token delivery metadata is inconsistent",
                        ));
                    }
                    request.next_delivery_index = request
                        .next_delivery_index
                        .checked_add(1)
                        .ok_or_else(|| internal("committed token delivery index overflowed"))?;
                    GenerationEvent::CommittedToken {
                        text,
                        token_id: token.token_id(),
                        generated_index: token.generated_index(),
                        prompt_token_ids: request.prompt_ids_for_delivery.take(),
                        logprob,
                    }
                } else {
                    GenerationEvent::TokenDelta { text }
                };
                events.push(BackendEvent::new(request.engine_id, event));
            }
            events.extend(self.process_completions(updates.completions())?);
            if !updates.settlement_failures().is_empty() {
                eprintln!(
                    "riley scheduler contained {} settlement failure(s)",
                    updates.settlement_failures().len()
                );
            }
            riley_runtime::host_trace::lap_here(riley_runtime::host_trace::EVENTS);
            Ok(events)
        }

        fn is_idle(&self) -> bool {
            self.requests.is_empty() && self.pending_events.is_empty()
        }

        fn metrics_snapshot(&self) -> Result<EngineMetricsSnapshot, BackendError> {
            let scheduler = self
                .scheduler
                .as_ref()
                .ok_or_else(|| internal("scheduler is already closed"))?
                .metrics_snapshot()
                .map_err(|source| internal(format!("scheduler metrics failed: {source}")))?;
            let allocation = self
                .context
                .as_ref()
                .ok_or_else(|| internal("CUDA context is already closed"))?
                .allocation_stats()
                .map_err(|source| internal(format!("allocation metrics failed: {source}")))?;
            Ok(EngineMetricsSnapshot {
                scheduler: Some(scheduler),
                aging_overrides: scheduler.aging_overrides,
                batch_shapes: Some(self.batch_shapes),
                prefix_cache: EnginePrefixCacheMetrics::from(&scheduler),
                allocation: Some(EngineAllocationMetrics {
                    device_live_bytes: allocation.device_live_bytes(),
                    device_live_allocations: allocation.device_live_allocations(),
                    pinned_host_live_bytes: allocation.pinned_host_live_bytes(),
                    pinned_host_live_allocations: allocation.pinned_host_live_allocations(),
                }),
            })
        }

        fn final_metrics_snapshot(&self) -> EngineMetricsSnapshot {
            self.final_metrics
        }

        fn final_c02_metrics_snapshot(&self) -> Option<C02CaptureMetrics> {
            self.final_c02_metrics
        }

        fn shutdown(&mut self) -> Result<Vec<BackendEvent>, BackendError> {
            if self.scheduler.is_none()
                && self.executor.is_none()
                && self.decode_graph.is_none()
                && self.timer.is_none()
                && self.stream.is_none()
                && self.context.is_none()
            {
                return Ok(Vec::new());
            }
            if let Some(scheduler) = self.scheduler.as_mut() {
                scheduler.begin_shutdown();
            }
            let request_ids: Vec<_> = self
                .requests
                .iter()
                .map(|request| request.engine_id)
                .collect();
            let mut events = Vec::new();
            for request_id in request_ids {
                events.extend(self.cancel(request_id)?);
            }
            self.close_resources()?;
            Ok(events)
        }
    }

    fn scheduler_admission_error(source: &SchedulerError) -> BackendError {
        let class = match source {
            SchedulerError::WaitingQueueFull { .. }
            | SchedulerError::WaitingTokenLimit { .. }
            | SchedulerError::ActiveSequenceLimit { .. }
            | SchedulerError::KvCapacityExceeded { .. } => ServiceErrorClass::Overloaded,
            SchedulerError::SchedulerClosed => ServiceErrorClass::ShuttingDown,
            SchedulerError::SequenceTokenLimit { .. } => ServiceErrorClass::InvalidRequest,
            _ => ServiceErrorClass::Internal,
        };
        BackendError::new(class, format!("scheduler admission failed: {source}"))
    }

    fn internal(detail: impl Into<String>) -> BackendError {
        BackendError::new(ServiceErrorClass::Internal, detail)
    }
}

#[cfg(feature = "cuda")]
pub use cuda_backend::{CudaBackendConfig, CudaEffectiveRuntimeFacts, CudaEngineResources};

/// Receives every logit row an exact-profile backend publishes, before the
/// row's token is sampled. An error fails the backend instead of being dropped.
#[cfg(feature = "hf-exact-probe")]
pub trait LogitObservationSink: Send + Sync {
    /// Observes the BF16 native-endian logits that select `generated_index`.
    ///
    /// # Errors
    ///
    /// Returns a private diagnostic when the row cannot be recorded.
    fn observe(
        &self,
        request_id: &str,
        generated_index: usize,
        logits_bf16_native: &[u8],
    ) -> Result<(), String>;
}

#[cfg(feature = "hf-exact-probe")]
#[path = "hf_exact_backend.rs"]
mod hf_exact_backend;
#[cfg(feature = "hf-exact-probe")]
pub use hf_exact_backend::{
    HF_EXACT_MAX_OUTPUT_TOKENS, HF_EXACT_PROFILE_ID, HF_EXACT_PROMPT_TOKENS, HfExactEngineResources,
};

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, VecDeque};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;
    use std::time::{Duration, Instant};

    use crate::domain::{
        FinishReason, GenerationEvent, GenerationRequest, ModelMetadata, RequestMetadata,
        SamplingParameters, ServiceErrorClass, TokenUsage,
    };
    use riley_scheduler::SchedulerGauges;
    use riley_scheduler::metrics::SchedulerMetrics;

    use super::{
        BackendError, BackendEvent, BatchShapeExecutionSample, C02CaptureMetrics,
        C02CommittedSamplingSelection, C02GpuGreedyIneligibility, C02SamplingBackend,
        EngineAllocationMetrics, EngineBackend, EngineBatchShapeMetricsSnapshot, EngineConfig,
        EngineError, EngineRequestId, InferenceEngine, c02_native_fallback_request_is_local,
        gpu_greedy_ineligibility, prepare_batch_shape_metrics, private_request_error,
        record_committed_batch_shape, selection_after_scheduler_commit, visible_utf8_prefix,
    };

    #[derive(Debug)]
    struct MockRequest {
        prompt_tokens: u64,
        generated: u64,
        remaining: usize,
    }

    #[derive(Default)]
    struct MockCounters {
        admitted: AtomicUsize,
        cancelled: AtomicUsize,
        shutdowns: AtomicUsize,
    }

    struct MockBackend {
        requests: BTreeMap<EngineRequestId, MockRequest>,
        pending: VecDeque<BackendEvent>,
        counters: Arc<MockCounters>,
        step_delay: Duration,
    }

    impl MockBackend {
        fn new(counters: Arc<MockCounters>, step_delay: Duration) -> Self {
            Self {
                requests: BTreeMap::new(),
                pending: VecDeque::new(),
                counters,
                step_delay,
            }
        }

        fn cancellation_events(&mut self, request_id: EngineRequestId) -> Vec<BackendEvent> {
            let Some(request) = self.requests.remove(&request_id) else {
                return Vec::new();
            };
            self.counters.cancelled.fetch_add(1, Ordering::AcqRel);
            vec![BackendEvent::new(
                request_id,
                GenerationEvent::Finished {
                    reason: FinishReason::Cancelled,
                    usage: TokenUsage::new(request.prompt_tokens, request.generated)
                        .expect("small mock usage"),
                },
            )]
        }
    }

    impl EngineBackend for MockBackend {
        fn admit(
            &mut self,
            request_id: EngineRequestId,
            _metadata: &RequestMetadata,
            request: &GenerationRequest,
        ) -> Result<(), BackendError> {
            self.counters.admitted.fetch_add(1, Ordering::AcqRel);
            self.requests.insert(
                request_id,
                MockRequest {
                    prompt_tokens: u64::try_from(request.prompt.len()).unwrap_or(u64::MAX),
                    generated: 0,
                    remaining: request.max_new_tokens,
                },
            );
            Ok(())
        }

        fn cancel(
            &mut self,
            request_id: EngineRequestId,
        ) -> Result<Vec<BackendEvent>, BackendError> {
            Ok(self.cancellation_events(request_id))
        }

        fn step(&mut self) -> Result<Vec<BackendEvent>, BackendError> {
            // Stands for the point where a GPU backend has submitted its work.
            if !self.requests.is_empty() {
                riley_runtime::submit_hook::run();
            }
            if !self.step_delay.is_zero() {
                thread::sleep(self.step_delay);
            }
            if let Some(event) = self.pending.pop_front() {
                return Ok(vec![event]);
            }
            let Some((&request_id, request)) = self.requests.iter_mut().next() else {
                return Ok(Vec::new());
            };
            if request.remaining == 0 {
                let request = self.requests.remove(&request_id).expect("request exists");
                return Ok(vec![BackendEvent::new(
                    request_id,
                    GenerationEvent::Finished {
                        reason: FinishReason::Length,
                        usage: TokenUsage::new(request.prompt_tokens, request.generated)
                            .expect("small mock usage"),
                    },
                )]);
            }
            request.remaining -= 1;
            request.generated += 1;
            let finished = request.remaining == 0;
            let usage = TokenUsage::new(request.prompt_tokens, request.generated)
                .expect("small mock usage");
            let mut events = vec![BackendEvent::new(
                request_id,
                GenerationEvent::TokenDelta {
                    text: "x".to_owned(),
                },
            )];
            if finished {
                self.requests.remove(&request_id);
                events.push(BackendEvent::new(
                    request_id,
                    GenerationEvent::Finished {
                        reason: FinishReason::Length,
                        usage,
                    },
                ));
            }
            Ok(events)
        }

        fn is_idle(&self) -> bool {
            self.requests.is_empty() && self.pending.is_empty()
        }

        fn shutdown(&mut self) -> Result<Vec<BackendEvent>, BackendError> {
            self.counters.shutdowns.fetch_add(1, Ordering::AcqRel);
            let ids: Vec<_> = self.requests.keys().copied().collect();
            let mut events = Vec::new();
            for request_id in ids {
                events.extend(self.cancellation_events(request_id));
            }
            Ok(events)
        }
    }

    fn model() -> ModelMetadata {
        ModelMetadata {
            model_id: "mock-model".to_owned(),
            created_unix_seconds: 1,
            owned_by: "riley".to_owned(),
            context_window_tokens: 1024,
            max_output_tokens: 128,
        }
    }

    fn request(max_new_tokens: usize) -> GenerationRequest {
        GenerationRequest {
            model_id: "mock-model".to_owned(),
            prompt: "hello".to_owned(),
            max_new_tokens,
            sampling: SamplingParameters {
                temperature: 0.0,
                top_p: 1.0,
                seed: Some(7),
            },
            stop_sequences: Vec::new(),
            stream: true,
            include_token_ids: false,
            expose_token_ids: false,
            logprobs_top: None,
            grammar: None,
            add_special_tokens: true,
        }
    }

    fn engine(
        counters: Arc<MockCounters>,
        event_capacity: usize,
        maximum_requests: usize,
        step_delay: Duration,
    ) -> InferenceEngine {
        engine_with_publication(
            counters,
            event_capacity,
            maximum_requests,
            step_delay,
            false,
        )
    }

    fn engine_with_publication(
        counters: Arc<MockCounters>,
        event_capacity: usize,
        maximum_requests: usize,
        step_delay: Duration,
        publish_after_submit: bool,
    ) -> InferenceEngine {
        InferenceEngine::start(
            model(),
            EngineConfig {
                command_queue_capacity: 16,
                event_channel_capacity: event_capacity,
                max_inflight_requests: maximum_requests,
                admission_timeout: Duration::from_secs(1),
                idle_poll_interval: Duration::from_millis(1),
                publish_after_submit,
            },
            MockBackend::new(counters, step_delay),
        )
        .expect("mock engine")
    }

    #[test]
    fn metrics_snapshot_is_serialized_through_the_worker() {
        let counters = Arc::new(MockCounters::default());
        let engine = engine(counters, 2, 2, Duration::ZERO);
        assert_eq!(engine.final_metrics_snapshot(), None);
        assert_eq!(engine.final_c02_metrics_snapshot(), None);
        assert_eq!(
            engine.metrics_snapshot().expect("metrics snapshot"),
            super::EngineMetricsSnapshot::default()
        );
        engine.shutdown(Duration::from_secs(1)).expect("shutdown");
        assert_eq!(
            engine.final_metrics_snapshot(),
            Some(super::EngineMetricsSnapshot::default())
        );
        assert_eq!(engine.final_c02_metrics_snapshot(), None);
    }

    #[test]
    fn c02_metrics_map_only_checked_source_owned_scheduler_and_allocation_facts() {
        let mut source = SchedulerMetrics::new(1).expect("small metric windows");
        source.record_finished().expect("finished counter");
        source.record_failed().expect("failed counter");
        source.record_rejection().expect("rejection counter");
        source.record_cancellation().expect("cancellation counter");
        source
            .set_gauges(SchedulerGauges {
                waiting_requests: 2,
                active_sequences: 3,
                promised_kv_blocks: 7,
                allocated_kv_blocks: 5,
                physical_kv_blocks: 11,
                pending_completions: 13,
                completion_capacity: 13,
                accepting: true,
                outstanding_iterations: 1,
                ..SchedulerGauges::default()
            })
            .expect("valid ownership partition");
        let metrics = C02CaptureMetrics::from_source_snapshots(
            true,
            source.snapshot().expect("snapshot"),
            EngineAllocationMetrics {
                device_live_allocations: 17,
                device_live_bytes: 19,
                pinned_host_live_allocations: 23,
                pinned_host_live_bytes: 29,
            },
        )
        .expect("map C02 source metrics");
        assert_eq!(metrics.request_states.active, 3);
        assert_eq!(metrics.request_states.pending_requests, 2);
        assert_eq!(metrics.request_states.completed, 1);
        assert_eq!(metrics.request_states.failed, 1);
        assert_eq!(metrics.request_states.cancelled, 1);
        assert_eq!(metrics.request_states.capacity_rejections, 1);
        assert_eq!(metrics.kv_blocks.free, 4);
        assert_eq!(metrics.kv_blocks.reserved, 2);
        assert_eq!(metrics.kv_blocks.active, 5);
        assert_eq!(metrics.quiescence.completion_outbox, 13);
        assert_eq!(metrics.quiescence.outstanding_iterations, 1);
        assert_eq!(metrics.quiescence.riley_owned_live_allocations, 40);
        assert!(!metrics.is_quiescent());

        let final_metrics = C02CaptureMetrics::from_source_snapshots(
            false,
            SchedulerMetrics::new(1)
                .expect("small metric windows")
                .snapshot()
                .expect("empty snapshot"),
            EngineAllocationMetrics::default(),
        )
        .expect("map final C02 metrics");
        assert!(final_metrics.is_quiescent());
    }

    #[test]
    fn gpu_greedy_ineligibility_is_typed_and_has_a_stable_precedence() {
        assert_eq!(
            gpu_greedy_ineligibility(false, false, 1.0, 2.0, true),
            Some(C02GpuGreedyIneligibility::GpuGreedyNotConfigured)
        );
        assert_eq!(
            gpu_greedy_ineligibility(true, false, 1.0, 2.0, true),
            Some(C02GpuGreedyIneligibility::AddressableVocabularyMismatch)
        );
        assert_eq!(
            gpu_greedy_ineligibility(true, true, 0.25, 2.0, true),
            Some(C02GpuGreedyIneligibility::NonZeroTemperature)
        );
        assert_eq!(
            gpu_greedy_ineligibility(true, true, 0.0, 1.5, true),
            Some(C02GpuGreedyIneligibility::RepetitionPenalty)
        );
        assert_eq!(
            gpu_greedy_ineligibility(true, true, 0.0, 1.0, true),
            Some(C02GpuGreedyIneligibility::FinishTokenMask)
        );
        assert_eq!(gpu_greedy_ineligibility(true, true, 0.0, 1.0, false), None);
    }

    #[test]
    fn complete_iteration_failure_produces_no_audit_record() {
        let staged = C02CommittedSamplingSelection {
            iteration_id: 17,
            configured_backend: C02SamplingBackend::GpuGreedy,
            selected_backend: C02SamplingBackend::CpuNormative,
            ineligibility_reason: Some(C02GpuGreedyIneligibility::NonZeroTemperature),
            committed: false,
        };
        let mut exported = Vec::new();
        if let Some(selection) = selection_after_scheduler_commit(staged, false) {
            exported.push(selection);
        }
        assert!(
            exported.is_empty(),
            "a failed scheduler commit must not export audit evidence"
        );

        let committed = selection_after_scheduler_commit(staged, true)
            .expect("successful scheduler commit promotes the staged selection");
        assert!(committed.committed);
        assert_eq!(committed.selected_backend, C02SamplingBackend::CpuNormative);
        assert_eq!(
            committed.ineligibility_reason,
            Some(C02GpuGreedyIneligibility::NonZeroTemperature)
        );
    }

    #[test]
    fn native_fallback_attribution_requires_one_output_slot() {
        assert!(c02_native_fallback_request_is_local(1));
        assert!(!c02_native_fallback_request_is_local(0));
        assert!(!c02_native_fallback_request_is_local(2));
    }

    #[test]
    fn staged_shape_metrics_count_only_committed_iterations() {
        let mut metrics =
            prepare_batch_shape_metrics([8].into_iter()).expect("fixed-maximum bucket");
        let staged = Some(BatchShapeExecutionSample {
            active_rows: 3,
            selected_dense_rows: 8,
            padding_rows: 5,
            gpu_execution_ns: 70,
        });

        // A D2H failure returns before staging. Sampling, result-construction,
        // and scheduler-commit failures may retain this local staged value, but
        // none produces the authoritative iteration metric required below.
        record_committed_batch_shape(&mut metrics, staged, false);
        assert_eq!(metrics.prepared_buckets()[0].hit_count, 0);
        assert_eq!(metrics.last, None);

        record_committed_batch_shape(&mut metrics, staged, true);
        let bucket = metrics.prepared_buckets()[0];
        assert_eq!(bucket.hit_count, 1);
        assert_eq!(bucket.latency_sample_count, 1);
        assert_eq!(bucket.gpu_execution_ns_total, 70);
        assert_eq!(bucket.gpu_execution_ns_average(), Some(70));
        assert_eq!(bucket.gpu_execution_ns_maximum, 70);
        assert_eq!(bucket.gpu_execution_ns_last, 70);
        assert_eq!(
            metrics.last,
            Some(super::EngineBatchShapeObservation {
                active_rows: 3,
                selected_dense_rows: 8,
                padding_rows: 5,
            })
        );
    }

    #[test]
    fn active_shape_buckets_route_without_hot_path_growth() {
        let mut metrics =
            prepare_batch_shape_metrics([1, 2, 4, 8].into_iter()).expect("active-row buckets");
        record_committed_batch_shape(
            &mut metrics,
            Some(BatchShapeExecutionSample {
                active_rows: 3,
                selected_dense_rows: 4,
                padding_rows: 1,
                gpu_execution_ns: 11,
            }),
            true,
        );

        assert_eq!(metrics.bucket_count, 4);
        assert_eq!(
            metrics
                .prepared_buckets()
                .iter()
                .map(|bucket| (bucket.dense_rows, bucket.hit_count))
                .collect::<Vec<_>>(),
            [(1, 0), (2, 0), (4, 1), (8, 0)]
        );
        assert!(!std::mem::needs_drop::<EngineBatchShapeMetricsSnapshot>());

        let source = include_str!("engine.rs");
        let start = source
            .find("fn record_committed_batch_shape(")
            .expect("shape recorder source");
        let end = source[start..]
            .find("/// Bounded operational snapshot")
            .map(|offset| start + offset)
            .expect("shape recorder source end");
        let hot_path = &source[start..end];
        for forbidden in ["Vec<", "Box<", "String", "format!", "collect(", "push("] {
            assert!(
                !hot_path.contains(forbidden),
                "shape hot path must not contain allocation primitive {forbidden}"
            );
        }
    }

    #[test]
    fn committed_work_by_phase_counts_mixed_gpu_time_once_and_preserves_totals_on_overflow() {
        let mut work = super::IterationWorkByPhase::default();
        let sample = |prefill_tokens, decode_tokens, gpu_execution_ns| {
            riley_scheduler::IterationMetricSample {
                batch_size: 2,
                prefill_tokens,
                decode_tokens,
                scheduler_cpu_ns: 0,
                gpu_idle_gap_ns: 0,
                gpu_execution_ns,
            }
        };
        for s in [
            sample(32, 0, 11),
            sample(0, 2, 13),
            sample(8, 1, 17),
            sample(5, 2, 19),
        ] {
            assert!(work.record(s).is_some());
        }
        assert_eq!(work.prefill_only.gpu_execution_ns, 11);
        assert_eq!(work.decode_only.gpu_execution_ns, 13);
        assert_eq!(
            work.mixed,
            super::IterationWork {
                iterations: 2,
                prefill_tokens: 13,
                decode_tokens: 3,
                gpu_execution_ns: 36
            }
        );
        let before = work;
        assert!(work.record(sample(0, 0, 1)).is_none());
        assert!(work.record(sample(1, 1, u64::MAX)).is_none());
        assert_eq!(work, before);
    }

    #[test]
    fn shape_metric_overflow_is_isolated_as_degraded_observability() {
        let mut metrics =
            prepare_batch_shape_metrics([8].into_iter()).expect("fixed-maximum bucket");
        metrics.buckets[0].hit_count = u64::MAX;
        let before = metrics.buckets[0];

        record_committed_batch_shape(
            &mut metrics,
            Some(BatchShapeExecutionSample {
                active_rows: 8,
                selected_dense_rows: 8,
                padding_rows: 0,
                gpu_execution_ns: 1,
            }),
            true,
        );

        assert!(metrics.metrics_degraded);
        assert_eq!(metrics.buckets[0], before);
        assert_eq!(metrics.last, None);
    }

    #[test]
    fn committed_shape_without_matching_flattened_rows_degrades_without_a_hit() {
        let mut metrics =
            prepare_batch_shape_metrics([8].into_iter()).expect("fixed-maximum bucket");

        // The CUDA staging boundary converts a mismatch between the runtime's
        // active rows and IterationPlan::total_tokens into a missing sample.
        record_committed_batch_shape(&mut metrics, None, true);

        assert!(metrics.metrics_degraded);
        assert_eq!(metrics.prepared_buckets()[0].hit_count, 0);
    }

    #[test]
    fn events_are_ordered_and_terminal_is_last() {
        let counters = Arc::new(MockCounters::default());
        let engine = engine(Arc::clone(&counters), 8, 4, Duration::ZERO);
        let handle = engine.submit(request(3)).expect("admitted");
        for _ in 0..3 {
            assert_eq!(
                handle.recv_timeout(Duration::from_secs(1)),
                Ok(GenerationEvent::TokenDelta {
                    text: "x".to_owned()
                })
            );
        }
        assert!(matches!(
            handle.recv_timeout(Duration::from_secs(1)),
            Ok(GenerationEvent::Finished {
                reason: FinishReason::Length,
                usage
            }) if usage.completion_tokens() == 3
        ));
        assert!(handle.recv_timeout(Duration::from_millis(10)).is_err());
        engine.shutdown(Duration::from_secs(1)).expect("shutdown");
    }

    #[test]
    fn model_mismatch_and_live_capacity_are_rejected() {
        let counters = Arc::new(MockCounters::default());
        let engine = engine(Arc::clone(&counters), 8, 1, Duration::from_millis(20));
        let mut wrong = request(1);
        wrong.model_id = "other".to_owned();
        assert!(matches!(
            engine.submit(wrong),
            Err(EngineError::ModelNotFound)
        ));
        let first = engine.submit(request(100)).expect("first admitted");
        assert!(matches!(
            engine.submit(request(1)),
            Err(EngineError::Overloaded)
        ));
        first.cancel();
        drop(first);
        engine.shutdown(Duration::from_secs(2)).expect("shutdown");
    }

    #[test]
    fn drop_guard_cancels_without_relying_on_command_capacity() {
        let counters = Arc::new(MockCounters::default());
        let engine = engine(Arc::clone(&counters), 4, 2, Duration::from_millis(5));
        let handle = engine.submit(request(100)).expect("admitted");
        drop(handle);
        let deadline = Instant::now() + Duration::from_secs(1);
        while counters.cancelled.load(Ordering::Acquire) == 0 && Instant::now() < deadline {
            thread::yield_now();
        }
        assert_eq!(counters.cancelled.load(Ordering::Acquire), 1);
        engine.shutdown(Duration::from_secs(1)).expect("shutdown");
    }

    #[test]
    fn slow_consumer_is_cancelled_when_request_channel_is_full() {
        let counters = Arc::new(MockCounters::default());
        let engine = engine(Arc::clone(&counters), 1, 2, Duration::ZERO);
        let handle = engine.submit(request(100)).expect("admitted");
        let deadline = Instant::now() + Duration::from_secs(1);
        while counters.cancelled.load(Ordering::Acquire) == 0 && Instant::now() < deadline {
            thread::yield_now();
        }
        assert_eq!(counters.cancelled.load(Ordering::Acquire), 1);
        assert!(matches!(
            handle.recv_timeout(Duration::from_secs(1)),
            Ok(GenerationEvent::TokenDelta { .. })
        ));
        engine.shutdown(Duration::from_secs(1)).expect("shutdown");
    }

    #[test]
    fn committed_empty_token_is_delivered_and_channel_overflow_cancels() {
        // Explicit committed-event fixtures exercise publication only. The
        // text-only backend never manufactures token IDs from its mock text.
        for capacity in [1, 3] {
            let counters = Arc::new(MockCounters::default());
            let mut backend = MockBackend::new(Arc::clone(&counters), Duration::ZERO);
            let request_id = EngineRequestId(1);
            backend.requests.insert(
                request_id,
                MockRequest {
                    prompt_tokens: 2,
                    generated: 2,
                    remaining: 0,
                },
            );
            let (sender, receiver) = std::sync::mpsc::sync_channel(capacity);
            let cancellation = Arc::new(std::sync::atomic::AtomicU8::new(super::REQUEST_LIVE));
            let stats = Arc::new(super::EngineStats::default());
            stats.active_requests.store(1, Ordering::Release);
            let mut requests = BTreeMap::from([(
                request_id,
                super::RequestControl {
                    cancellation: Arc::clone(&cancellation),
                    events: sender,
                    stats: Arc::clone(&stats),
                },
            )]);
            let events = (0..2)
                .map(|index| {
                    BackendEvent::new(
                        request_id,
                        GenerationEvent::CommittedToken {
                            text: String::new(),
                            token_id: 17 + u32::try_from(index).expect("small index"),
                            generated_index: index,
                            prompt_token_ids: (index == 0).then(|| vec![1, 2]),
                            logprob: None,
                        },
                    )
                })
                .collect();
            super::publish_events(&mut backend, &mut requests, events);
            assert!(
                matches!(receiver.try_recv(), Ok(GenerationEvent::CommittedToken {
                token_id:17, generated_index:0, text, prompt_token_ids:Some(ids), logprob:None,
            }) if text.is_empty() && ids == [1,2])
            );
            if capacity == 1 {
                assert_eq!(counters.cancelled.load(Ordering::Acquire), 1);
                assert!(requests.is_empty());
                assert!(receiver.try_recv().is_err());
            } else {
                assert!(matches!(
                    receiver.try_recv(),
                    Ok(GenerationEvent::CommittedToken {
                        token_id: 18,
                        generated_index: 1,
                        prompt_token_ids: None,
                        ..
                    })
                ));
                assert_eq!(counters.cancelled.load(Ordering::Acquire), 0);
                cancellation.store(super::REQUEST_CANCELLED, Ordering::Release);
                super::publish_events(
                    &mut backend,
                    &mut requests,
                    vec![
                        BackendEvent::new(
                            request_id,
                            GenerationEvent::CommittedToken {
                                text: String::new(),
                                token_id: 19,
                                generated_index: 2,
                                prompt_token_ids: None,
                                logprob: None,
                            },
                        ),
                        BackendEvent::new(
                            request_id,
                            GenerationEvent::Finished {
                                reason: FinishReason::Cancelled,
                                usage: TokenUsage::new(2, 2).expect("usage"),
                            },
                        ),
                    ],
                );
                assert!(matches!(
                    receiver.try_recv(),
                    Ok(GenerationEvent::Finished {
                        reason: FinishReason::Cancelled,
                        ..
                    })
                ));
                assert!(receiver.try_recv().is_err());
                assert!(requests.is_empty());
            }
            assert_eq!(
                cancellation.load(Ordering::Acquire),
                super::REQUEST_TERMINAL
            );
            assert_eq!(stats.active_requests.load(Ordering::Acquire), 0);
        }
    }

    #[test]
    fn graceful_shutdown_rejects_new_work_and_closes_backend() {
        let counters = Arc::new(MockCounters::default());
        let engine = engine(Arc::clone(&counters), 8, 4, Duration::from_millis(5));
        let handle = engine.submit(request(100)).expect("admitted");
        engine.begin_shutdown();
        assert!(matches!(
            engine.submit(request(1)),
            Err(EngineError::ShuttingDown)
        ));
        engine.shutdown(Duration::from_secs(2)).expect("shutdown");
        assert_eq!(counters.shutdowns.load(Ordering::Acquire), 1);
        loop {
            match handle
                .recv_timeout(Duration::from_secs(1))
                .expect("shutdown terminal event")
            {
                GenerationEvent::TokenDelta { .. } => {}
                GenerationEvent::Finished {
                    reason: FinishReason::Cancelled,
                    ..
                }
                | GenerationEvent::Failed {
                    class: ServiceErrorClass::ShuttingDown,
                } => break,
                event => panic!("unexpected shutdown event: {event:?}"),
            }
        }
    }

    #[test]
    fn text_only_backend_rejects_token_ids_before_admission() {
        let counters = Arc::new(MockCounters::default());
        let engine = engine(Arc::clone(&counters), 8, 2, Duration::ZERO);
        let mut input = request(2);
        input.include_token_ids = true;
        assert!(matches!(
            engine.submit(input),
            Err(EngineError::InvalidRequest)
        ));
        assert_eq!(engine.status().active_requests, 0);
        engine.shutdown(Duration::from_secs(1)).expect("shutdown");
    }

    #[test]
    fn concurrent_requests_finish_without_deadlock() {
        let counters = Arc::new(MockCounters::default());
        let engine = engine(Arc::clone(&counters), 8, 8, Duration::ZERO);
        let mut clients = Vec::new();
        for _ in 0..8 {
            let engine = engine.clone();
            clients.push(thread::spawn(move || {
                let handle = engine.submit(request(2)).expect("admitted");
                let mut tokens = 0;
                loop {
                    match handle
                        .recv_timeout(Duration::from_secs(2))
                        .expect("worker event")
                    {
                        GenerationEvent::TokenDelta { .. } => tokens += 1,
                        GenerationEvent::Finished { .. } => break tokens,
                        GenerationEvent::Failed { class } => {
                            panic!("unexpected failure: {class:?}")
                        }
                        GenerationEvent::CommittedToken { .. } => {
                            panic!("text-only mock produced model IDs")
                        }
                    }
                }
            }));
        }
        for client in clients {
            assert_eq!(client.join().expect("client thread"), 2);
        }
        engine.shutdown(Duration::from_secs(1)).expect("shutdown");
        assert_eq!(counters.admitted.load(Ordering::Acquire), 8);
    }

    #[test]
    fn after_submit_publication_keeps_order_and_terminal_last() {
        let counters = Arc::new(MockCounters::default());
        let engine =
            engine_with_publication(Arc::clone(&counters), 8, 4, Duration::from_millis(2), true);
        let handle = engine.submit(request(3)).expect("admitted");
        for _ in 0..3 {
            assert_eq!(
                handle.recv_timeout(Duration::from_secs(1)),
                Ok(GenerationEvent::TokenDelta {
                    text: "x".to_owned()
                })
            );
        }
        assert!(matches!(
            handle.recv_timeout(Duration::from_secs(1)),
            Ok(GenerationEvent::Finished {
                reason: FinishReason::Length,
                usage
            }) if usage.completion_tokens() == 3
        ));
        assert!(handle.recv_timeout(Duration::from_millis(10)).is_err());
        // A finished request frees its slot for the next one at once.
        let again = engine.submit(request(1)).expect("slot is free again");
        assert!(matches!(
            again.recv_timeout(Duration::from_secs(1)),
            Ok(GenerationEvent::TokenDelta { .. })
        ));
        engine.shutdown(Duration::from_secs(1)).expect("shutdown");
    }

    #[test]
    fn cancellation_before_final_output_delivery_cannot_report_success() {
        for publish_after_submit in [true, false] {
            let request_id = EngineRequestId(1);
            let state = Arc::new(std::sync::atomic::AtomicU8::new(super::REQUEST_LIVE));
            let (wake, _commands) = std::sync::mpsc::sync_channel(1);
            let cancellation = super::EngineCancellation {
                state: Arc::clone(&state),
                wake,
            };
            let (events, receiver) = std::sync::mpsc::sync_channel(2);
            let engine_stats = Arc::new(super::EngineStats::default());
            engine_stats.active_requests.store(1, Ordering::Release);
            let mut requests = BTreeMap::from([(
                request_id,
                super::RequestControl {
                    cancellation: Arc::clone(&state),
                    events,
                    stats: Arc::clone(&engine_stats),
                },
            )]);
            let usage = TokenUsage::new(5, 1).expect("usage");
            let final_events = vec![
                BackendEvent::new(
                    request_id,
                    GenerationEvent::TokenDelta {
                        text: "last".to_owned(),
                    },
                ),
                BackendEvent::new(
                    request_id,
                    GenerationEvent::Finished {
                        reason: FinishReason::Length,
                        usage,
                    },
                ),
            ];
            let counters = Arc::new(MockCounters::default());
            let mut backend = MockBackend::new(Arc::clone(&counters), Duration::ZERO);
            if publish_after_submit {
                super::stage_events(&mut requests, final_events);
                cancellation.cancel();
                super::flush_staged_events(&mut backend, &mut requests);
            } else {
                cancellation.cancel();
                super::publish_events(&mut backend, &mut requests, final_events);
            }
            assert_eq!(
                receiver.try_recv(),
                Ok(GenerationEvent::Finished {
                    reason: FinishReason::Cancelled,
                    usage,
                }),
                "publish after submit: {publish_after_submit}"
            );
            assert_eq!(
                receiver.try_recv(),
                Err(std::sync::mpsc::TryRecvError::Disconnected)
            );
            assert!(requests.is_empty());
            assert_eq!(engine_stats.active_requests.load(Ordering::Acquire), 0);
            assert_eq!(state.load(Ordering::Acquire), super::REQUEST_TERMINAL);
            assert_eq!(counters.cancelled.load(Ordering::Acquire), 0);
        }
    }

    #[test]
    fn after_submit_publication_cancels_a_slow_consumer_and_a_dropped_handle() {
        let counters = Arc::new(MockCounters::default());
        let engine = engine_with_publication(Arc::clone(&counters), 1, 2, Duration::ZERO, true);
        let slow = engine.submit(request(100)).expect("admitted");
        let deadline = Instant::now() + Duration::from_secs(1);
        while counters.cancelled.load(Ordering::Acquire) == 0 && Instant::now() < deadline {
            thread::yield_now();
        }
        assert_eq!(counters.cancelled.load(Ordering::Acquire), 1);
        assert!(matches!(
            slow.recv_timeout(Duration::from_secs(1)),
            Ok(GenerationEvent::TokenDelta { .. })
        ));
        let dropped = engine.submit(request(100)).expect("admitted");
        drop(dropped);
        let deadline = Instant::now() + Duration::from_secs(1);
        while counters.cancelled.load(Ordering::Acquire) < 2 && Instant::now() < deadline {
            thread::yield_now();
        }
        assert_eq!(counters.cancelled.load(Ordering::Acquire), 2);
        engine.shutdown(Duration::from_secs(1)).expect("shutdown");
    }

    #[test]
    fn after_submit_publication_finishes_concurrent_requests() {
        let counters = Arc::new(MockCounters::default());
        let engine = engine_with_publication(Arc::clone(&counters), 8, 8, Duration::ZERO, true);
        let mut clients = Vec::new();
        for _ in 0..8 {
            let engine = engine.clone();
            clients.push(thread::spawn(move || {
                let mut total = 0;
                for _ in 0..20 {
                    let handle = loop {
                        match engine.submit(request(2)) {
                            Ok(handle) => break handle,
                            Err(EngineError::Overloaded) => thread::yield_now(),
                            Err(error) => panic!("unexpected admission error: {error:?}"),
                        }
                    };
                    loop {
                        match handle
                            .recv_timeout(Duration::from_secs(2))
                            .expect("worker event")
                        {
                            GenerationEvent::TokenDelta { .. } => total += 1,
                            GenerationEvent::Finished { .. } => break,
                            other => panic!("unexpected event: {other:?}"),
                        }
                    }
                }
                total
            }));
        }
        for client in clients {
            assert_eq!(client.join().expect("client thread"), 40);
        }
        engine.shutdown(Duration::from_secs(1)).expect("shutdown");
        assert_eq!(counters.admitted.load(Ordering::Acquire), 160);
    }

    #[test]
    fn user_input_diagnostics_do_not_retain_prompt_text() {
        let secret = "private-customer-prompt-7c9d";
        let error = private_request_error("prompt tokenization failed");
        assert_eq!(error.detail(), "prompt tokenization failed");
        assert!(!error.detail().contains(secret));
    }

    #[test]
    fn deferred_cancel_checkpoint_excludes_current_uncommitted_token() {
        let previous_pending = "previous committed stop-prefix".as_bytes();
        let checkpoint = visible_utf8_prefix(previous_pending).to_owned();
        let mut pending_after_sample = previous_pending.to_vec();
        pending_after_sample.extend_from_slice(b" current-uncommitted-token");

        assert_eq!(checkpoint, "previous committed stop-prefix");
        assert!(!checkpoint.contains("uncommitted"));
        assert!(
            visible_utf8_prefix(&pending_after_sample).contains("uncommitted"),
            "control demonstrates why the pre-iteration checkpoint is required"
        );

        let incomplete = [b'o', b'k', 0xe2, 0x82];
        assert_eq!(visible_utf8_prefix(&incomplete), "ok");
    }
}

#[cfg(test)]
#[test]
fn owned_prefill_admission_does_not_trim_or_change_the_default_contract() {
    assert!(owned_prefill_shape_valid(true, 8192, 8192, 8192));
    assert!(!owned_prefill_shape_valid(true, 8193, 8192, 8192));
    assert!(!owned_prefill_shape_valid(true, 129, 512, 128));
    assert!(owned_prefill_shape_valid(true, 128, 512, 128));
    assert!(owned_prefill_shape_valid(false, 8193, 512, 128));
}
