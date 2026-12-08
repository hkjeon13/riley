//! Bounded, dependency-free HTTP service for the initial completion API.
//!
//! The listener owns a bounded connection queue and a fixed worker set. Each
//! connection carries one close-delimited HTTP/1.1 request, so socket lifetime
//! is also the cancellation lifetime for submitted generation work.
//! Streaming writes detect decode-time disconnects and use a one-millisecond
//! peer probe only on idle event polls. Aggregate responses additionally probe
//! every 16 deltas, bounding service-consumed work after disconnect to 16
//! deltas plus the backend's bounded channel and current execution iteration.

use std::collections::{BTreeMap, VecDeque};
use std::error;
use std::fmt;
use std::io::{self, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
#[cfg(unix)]
use std::os::fd::AsRawFd;
#[cfg(unix)]
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TryRecvError, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::Serialize;

use crate::chat::{
    ChatChunkShaper, ChatCompletionRequest, ChatRequestError, ChatTemplate, ToolStyle,
    chat_response, normalize_chat_request,
};
use crate::domain::{
    FinishReason, GenerationEvent, GenerationRequest, ModelMetadata, RequestLimits,
    RequestMetadata, ServiceErrorClass,
};
use crate::engine::{
    C02CaptureMetrics, ENGINE_BATCH_SHAPE_BUCKET_CAPACITY, EngineMetricsSnapshot,
    EnginePrefixCacheMetrics,
};
use crate::http::{
    HttpLimits, HttpMethod, HttpReadError, HttpRequest, read_request, write_response,
    write_sse_head,
};
use crate::openai::{
    ApiError, CompletionRequest, CompletionResponse, CompletionTokenCollector, ErrorObject,
    ErrorResponse, LogprobShape, ModelListResponse, ModelObject, SseStreamEncoder,
    normalize_completion_request,
};

const JSON_CONTENT_TYPE: &str = "application/json; charset=utf-8";
#[cfg(not(unix))]
const CONNECTION_POLL_INTERVAL: Duration = Duration::from_millis(10);
const EVENT_POLL_INTERVAL: Duration = Duration::from_millis(25);
const DISCONNECT_PEEK_TIMEOUT: Duration = Duration::from_millis(1);
const NON_STREAMING_PROBE_DELTA_INTERVAL: u64 = 16;

/// Terminal transport-level state recorded without prompt or generated text.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RequestObservationStatus {
    /// A successful terminal event and response were delivered.
    Completed,
    /// A sanitized backend or service error ended the request.
    Failed,
    /// The client socket closed or stopped accepting bytes.
    ClientDisconnected,
}

/// Bounded, transport-independent metadata for one admitted request.
///
/// This type intentionally has no prompt or generated-text field.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RequestObservation {
    /// Stable request identifier assigned by the backend.
    pub request_id: String,
    /// Public model identifier.
    pub model_id: String,
    /// Time spent inside backend admission.
    pub queue_wait: Duration,
    /// Time from admission completion to the first visible delta.
    pub time_to_first_token: Option<Duration>,
    /// Backend-reported generated token count, or observed deltas before error.
    pub tokens_generated: u64,
    /// Successful or backend-provided terminal reason, when available.
    pub finish_reason: Option<FinishReason>,
    /// Transport-level completion class.
    pub status: RequestObservationStatus,
    /// Stable failure class with all backend detail removed.
    pub error_class: Option<ServiceErrorClass>,
    /// Active backend requests at observation time.
    pub active_requests: usize,
    /// Waiting backend requests at observation time.
    pub waiting_requests: usize,
}

/// Snapshot of the bounded recent-observation buffer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ObservationSnapshot {
    /// Oldest-to-newest retained observations.
    pub observations: Vec<RequestObservation>,
    /// Observations evicted because the fixed buffer was full.
    pub dropped_observations: u64,
}

#[derive(Debug)]
struct ObservationBuffer {
    capacity: usize,
    state: Mutex<ObservationState>,
}

#[derive(Debug)]
struct ObservationState {
    entries: VecDeque<RequestObservation>,
    dropped: u64,
}

#[derive(Debug, Default)]
struct ServiceMetrics {
    http_worker_queue: Mutex<HttpWorkerQueueMetrics>,
    cancellations: AtomicU64,
    disconnects: AtomicU64,
    overloads: AtomicU64,
}

impl ServiceMetrics {
    fn record_worker_wait(&self, wait_ns: u64) {
        let mut queue = self
            .http_worker_queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        queue.dequeued_connections = queue.dequeued_connections.saturating_add(1);
        queue.wait_ns_total = queue.wait_ns_total.saturating_add(wait_ns);
        queue.wait_ns_max = queue.wait_ns_max.max(wait_ns);
    }

    fn record_overload(&self) {
        let _ = self
            .overloads
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |value| {
                value.checked_add(1)
            });
    }

    fn record_terminal(
        &self,
        status: RequestObservationStatus,
        error_class: Option<ServiceErrorClass>,
    ) {
        if status == RequestObservationStatus::ClientDisconnected {
            let _ = self
                .disconnects
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |value| {
                    value.checked_add(1)
                });
        }
        if matches!(
            error_class,
            Some(
                ServiceErrorClass::Cancelled
                    | ServiceErrorClass::Timeout
                    | ServiceErrorClass::ShuttingDown
            )
        ) {
            let _ = self
                .cancellations
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |value| {
                    value.checked_add(1)
                });
        }
    }
}

impl ObservationBuffer {
    fn try_new(capacity: usize) -> Result<Self, ServerStartError> {
        let mut entries = VecDeque::new();
        entries
            .try_reserve_exact(capacity)
            .map_err(|_| ServerStartError::HostAllocation {
                resource: "request observation buffer",
            })?;
        Ok(Self {
            capacity,
            state: Mutex::new(ObservationState {
                entries,
                dropped: 0,
            }),
        })
    }

    fn record(&self, observation: RequestObservation) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.entries.len() == self.capacity {
            let _ = state.entries.pop_front();
            state.dropped = state.dropped.saturating_add(1);
        }
        state.entries.push_back(observation);
    }

    fn snapshot(&self) -> ObservationSnapshot {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        ObservationSnapshot {
            observations: state.entries.iter().cloned().collect(),
            dropped_observations: state.dropped,
        }
    }

    fn dropped(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .dropped
    }
}

/// Cancellation operation attached to one admitted generation request.
pub trait RequestCancellation: Send + Sync {
    /// Requests cancellation at the backend's next safe reclamation point.
    fn cancel(&self);
}

/// Cheap, non-blocking backend state used by readiness and admission checks.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BackendStatus {
    /// Model execution is initialized and able to make progress.
    pub ready: bool,
    /// New requests may be submitted.
    pub accepting: bool,
    /// Requests currently holding active execution state.
    pub active_requests: usize,
    /// Requests admitted but waiting for execution capacity.
    pub waiting_requests: usize,
}

/// Backend boundary kept independent of all HTTP and `OpenAI` DTOs.
pub trait CompletionBackend: Send + Sync {
    /// Returns public metadata for the single loaded model.
    fn model_metadata(&self) -> ModelMetadata;

    /// Returns a non-blocking readiness and load snapshot.
    fn status(&self) -> BackendStatus;

    /// Returns a bounded operational snapshot without exposing request text.
    /// Backends without scheduler or native allocation state return empty
    /// optional fields in the snapshot.
    ///
    /// # Errors
    ///
    /// Returns a stable class when a consistent snapshot cannot be produced.
    fn metrics_snapshot(&self) -> Result<EngineMetricsSnapshot, ServiceErrorClass> {
        Ok(EngineMetricsSnapshot::default())
    }

    /// Returns the snapshot captured only after successful explicit backend
    /// close. `None` means the backend cannot prove that close completed.
    #[must_use]
    fn final_metrics_snapshot(&self) -> Option<EngineMetricsSnapshot> {
        None
    }

    /// Returns the strictly source-owned C02 live metrics contract. Backends
    /// that cannot provide all scheduler and allocation facts fail closed.
    ///
    /// # Errors
    ///
    /// Returns a stable public class when the backend cannot produce a
    /// complete source-owned snapshot.
    fn c02_metrics_snapshot(&self) -> Result<C02CaptureMetrics, ServiceErrorClass> {
        Err(ServiceErrorClass::Internal)
    }

    /// Returns C02 metrics captured only after successful native resource
    /// close. `None` means no shutdown artifact may be written.
    #[must_use]
    fn final_c02_metrics_snapshot(&self) -> Option<C02CaptureMetrics> {
        None
    }

    /// Admits a normalized request and returns its bounded event stream.
    ///
    /// # Errors
    ///
    /// Returns only a stable public failure class. Backend diagnostics must be
    /// logged internally and must not cross this boundary.
    fn submit(&self, request: GenerationRequest) -> Result<SubmittedRequest, ServiceErrorClass>;

    /// Stops new admission without waiting for active requests.
    fn begin_shutdown(&self);

    /// Reclaims backend resources no later than the supplied service deadline.
    ///
    /// # Errors
    ///
    /// Returns a stable class if shutdown could not complete cleanly.
    fn shutdown(&self, deadline: Instant) -> Result<(), ServiceErrorClass>;
}

/// One backend submission guarded by cancellation-on-drop.
pub struct SubmittedRequest {
    metadata: RequestMetadata,
    events: Receiver<GenerationEvent>,
    cancellation: Arc<dyn RequestCancellation>,
    armed: bool,
}

impl SubmittedRequest {
    /// Creates an armed submission. Dropping it before [`Self::disarm`]
    /// requests cancellation.
    #[must_use]
    pub fn new(
        metadata: RequestMetadata,
        events: Receiver<GenerationEvent>,
        cancellation: Arc<dyn RequestCancellation>,
    ) -> Self {
        Self {
            metadata,
            events,
            cancellation,
            armed: true,
        }
    }

    /// Stable metadata used by both response modes.
    #[must_use]
    pub const fn metadata(&self) -> &RequestMetadata {
        &self.metadata
    }

    /// Waits for one generation event for at most `timeout`.
    ///
    /// # Errors
    ///
    /// Returns timeout or channel-disconnection state from the bounded backend
    /// event channel.
    pub fn recv_timeout(&self, timeout: Duration) -> Result<GenerationEvent, RecvTimeoutError> {
        self.events.recv_timeout(timeout)
    }

    /// Attempts to receive an event without blocking.
    ///
    /// # Errors
    ///
    /// Returns empty or disconnected state from the backend event channel.
    pub fn try_recv(&self) -> Result<GenerationEvent, TryRecvError> {
        self.events.try_recv()
    }

    /// Marks a terminal event as observed, suppressing cancellation on drop.
    pub fn disarm(&mut self) {
        self.armed = false;
    }
}

impl fmt::Debug for SubmittedRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SubmittedRequest")
            .field("metadata", &self.metadata)
            .field("armed", &self.armed)
            .finish_non_exhaustive()
    }
}

impl Drop for SubmittedRequest {
    fn drop(&mut self) {
        if self.armed {
            self.cancellation.cancel();
        }
    }
}

/// Resource and timeout bounds for [`start_server_with_runtime_config`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ServerConfig {
    /// Listener address. Port zero is allowed for loopback tests.
    pub bind_address: SocketAddr,
    /// Fixed number of connection workers.
    pub worker_threads: usize,
    /// Maximum accepted sockets waiting for a worker.
    pub connection_queue_capacity: usize,
    /// Maximum inactivity while framing one request.
    pub read_timeout: Duration,
    /// Absolute wall-clock bound for receiving headers and the declared body.
    pub framing_timeout: Duration,
    /// Maximum inactivity while writing headers, JSON, or one SSE frame.
    pub write_timeout: Duration,
    /// End-to-end event-wait deadline after backend admission.
    pub request_timeout: Duration,
    /// Backend drain deadline used by [`ServerHandle::shutdown`].
    pub shutdown_grace: Duration,
    /// HTTP framing bounds.
    pub http_limits: HttpLimits,
    /// DTO normalization bounds.
    pub request_limits: RequestLimits,
    /// Maximum accumulated UTF-8 bytes in a non-streaming completion.
    pub maximum_non_streaming_bytes: usize,
    /// Number of recent request observations retained in memory.
    pub observation_capacity: usize,
    /// Bearer token required on every `/v1` endpoint, when set.
    pub api_key: Option<&'static str>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind_address: SocketAddr::from(([127, 0, 0, 1], 8080)),
            worker_threads: 8,
            connection_queue_capacity: 128,
            read_timeout: Duration::from_secs(10),
            framing_timeout: Duration::from_secs(15),
            write_timeout: Duration::from_secs(30),
            request_timeout: Duration::from_secs(120),
            shutdown_grace: Duration::from_secs(30),
            http_limits: HttpLimits::default(),
            request_limits: RequestLimits::default(),
            maximum_non_streaming_bytes: 16 * 1_024 * 1_024,
            observation_capacity: 1_024,
            api_key: None,
        }
    }
}

impl ServerConfig {
    fn validate(self) -> Result<Self, ServerStartError> {
        if self.worker_threads == 0 {
            return Err(ServerStartError::InvalidConfig {
                field: "worker_threads",
            });
        }
        if self.connection_queue_capacity == 0 {
            return Err(ServerStartError::InvalidConfig {
                field: "connection_queue_capacity",
            });
        }
        for (field, duration) in [
            ("read_timeout", self.read_timeout),
            ("framing_timeout", self.framing_timeout),
            ("write_timeout", self.write_timeout),
            ("request_timeout", self.request_timeout),
            ("shutdown_grace", self.shutdown_grace),
        ] {
            if duration.is_zero() {
                return Err(ServerStartError::InvalidConfig { field });
            }
        }
        if self.maximum_non_streaming_bytes == 0 {
            return Err(ServerStartError::InvalidConfig {
                field: "maximum_non_streaming_bytes",
            });
        }
        if self.observation_capacity == 0 {
            return Err(ServerStartError::InvalidConfig {
                field: "observation_capacity",
            });
        }
        if self.request_limits.max_model_bytes == 0
            || self.request_limits.max_prompt_bytes == 0
            || self.request_limits.max_output_tokens == 0
            || (self.request_limits.max_stop_sequences > 0
                && (self.request_limits.max_stop_sequence_bytes == 0
                    || self.request_limits.max_total_stop_bytes == 0))
        {
            return Err(ServerStartError::InvalidConfig {
                field: "request_limits",
            });
        }
        self.http_limits
            .validate()
            .map_err(|_| ServerStartError::InvalidConfig {
                field: "http_limits",
            })?;
        Ok(self)
    }
}

/// Failure to bind or validate an HTTP service.
#[derive(Debug)]
#[non_exhaustive]
pub enum ServerStartError {
    /// One configured resource bound cannot produce a bounded service.
    InvalidConfig { field: &'static str },
    /// Public backend model metadata is invalid.
    InvalidModelMetadata,
    /// A cold service allocation could not be reserved.
    HostAllocation { resource: &'static str },
    /// Listener creation or setup failed.
    Io(io::Error),
}

impl fmt::Display for ServerStartError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig { field } => write!(formatter, "invalid server config {field}"),
            Self::InvalidModelMetadata => formatter.write_str("invalid public model metadata"),
            Self::HostAllocation { resource } => {
                write!(formatter, "could not allocate {resource}")
            }
            Self::Io(source) => write!(formatter, "could not start HTTP listener: {source}"),
        }
    }
}

impl error::Error for ServerStartError {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::Io(source) => Some(source),
            Self::InvalidConfig { .. }
            | Self::InvalidModelMetadata
            | Self::HostAllocation { .. } => None,
        }
    }
}

impl From<io::Error> for ServerStartError {
    fn from(source: io::Error) -> Self {
        Self::Io(source)
    }
}

/// Failure observed while joining the service or draining its backend.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ServerShutdownError {
    /// A service thread panicked while processing a connection.
    ThreadPanicked,
    /// The backend did not shut down cleanly.
    Backend(ServiceErrorClass),
    /// The configured global shutdown deadline elapsed before one stage ended.
    DeadlineExceeded { stage: &'static str },
    /// The bounded backend-shutdown coordinator thread could not be started.
    CoordinatorUnavailable,
    /// The backend closed but did not publish a verified final snapshot.
    FinalMetricsUnavailable,
    /// The backend closed but did not publish a source-owned C02 snapshot.
    FinalC02MetricsUnavailable,
    /// The backend reported live or accepting state after its shutdown join.
    C02FinalStateNotQuiescent,
    /// The backend did not reach its stopped, non-accepting lifecycle state.
    C02BackendStillLive,
}

impl fmt::Display for ServerShutdownError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ThreadPanicked => formatter.write_str("an HTTP service thread panicked"),
            Self::Backend(class) => write!(formatter, "backend shutdown failed: {class:?}"),
            Self::DeadlineExceeded { stage } => {
                write!(
                    formatter,
                    "shutdown deadline exceeded while waiting for {stage}"
                )
            }
            Self::CoordinatorUnavailable => {
                formatter.write_str("could not start the backend shutdown coordinator")
            }
            Self::FinalMetricsUnavailable => {
                formatter.write_str("backend did not publish verified final metrics")
            }
            Self::FinalC02MetricsUnavailable => {
                formatter.write_str("backend did not publish verified final C02 metrics")
            }
            Self::C02FinalStateNotQuiescent => {
                formatter.write_str("final C02 metrics retain live ownership or accepting state")
            }
            Self::C02BackendStillLive => {
                formatter.write_str("backend remains live after shutdown coordination")
            }
        }
    }
}

impl error::Error for ServerShutdownError {}

/// Running listener and worker ownership.
pub struct ServerHandle {
    local_address: SocketAddr,
    stopping: Arc<AtomicBool>,
    backend: Arc<dyn CompletionBackend>,
    shutdown_grace: Duration,
    listener_wakeup: ListenerWakeup,
    listener_thread: Option<JoinHandle<()>>,
    worker_threads: Vec<JoinHandle<()>>,
    connections: Arc<ConnectionRegistry>,
    observations: Arc<ObservationBuffer>,
    metrics: Arc<ServiceMetrics>,
    joined: bool,
}

/// The wake socket is separate from the TCP backlog. Closing its sole writer
/// is persistent readiness, including when shutdown precedes the first wait.
struct ListenerWakeup {
    #[cfg(unix)]
    socket: Option<UnixStream>,
}

struct ListenerReadiness {
    #[cfg(unix)]
    socket: UnixStream,
}

impl ListenerWakeup {
    fn wake(&mut self) {
        #[cfg(unix)]
        drop(self.socket.take());
    }
}

impl ListenerReadiness {
    fn pair() -> io::Result<(Self, ListenerWakeup)> {
        #[cfg(unix)]
        {
            let (receiver, sender) = UnixStream::pair()?;
            Ok((
                Self { socket: receiver },
                ListenerWakeup {
                    socket: Some(sender),
                },
            ))
        }
        #[cfg(not(unix))]
        {
            Ok((Self {}, ListenerWakeup {}))
        }
    }

    /// Returns false on shutdown or a terminal descriptor condition. Both
    /// descriptors remain owned for the entire wait; no raw fd escapes it.
    #[cfg(unix)]
    #[allow(unsafe_code)] // poll only borrows the two live, locally owned descriptors.
    fn wait(&self, listener: &TcpListener) -> io::Result<bool> {
        let mut descriptors = [
            libc::pollfd {
                fd: listener.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            },
            libc::pollfd {
                fd: self.socket.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            },
        ];
        loop {
            // SAFETY: the initialized array is writable for exactly two pollfd
            // entries, and both borrowed sockets outlive this blocking call.
            let ready = unsafe { libc::poll(descriptors.as_mut_ptr(), 2, -1) };
            if ready < 0 {
                let error = io::Error::last_os_error();
                if error.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(error);
            }
            if ready != 0 {
                // Give shutdown priority even if the TCP backlog is readable.
                return Ok(
                    descriptors[1].revents == 0 && descriptors[0].revents & libc::POLLIN != 0
                );
            }
        }
    }

    // Preserve the existing bounded fallback on platforms without Unix poll.
    #[cfg(not(unix))]
    fn wait(&self, _listener: &TcpListener) -> io::Result<bool> {
        thread::sleep(CONNECTION_POLL_INTERVAL);
        Ok(true)
    }
}

/// C02-only shutdown evidence returned after every service and backend thread
/// has joined. The final metric is not a generic `/metrics` projection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct C02ShutdownEvidence {
    pub final_metrics: C02CaptureMetrics,
}

#[derive(Debug)]
struct ConnectionRegistry {
    slots: Mutex<Vec<Option<RegisteredConnection>>>,
}

#[derive(Debug)]
struct RegisteredConnection {
    stream: TcpStream,
    phase: ConnectionPhase,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ConnectionPhase {
    Framing,
    Serving,
}

impl ConnectionRegistry {
    fn try_new(capacity: usize) -> Result<Self, ServerStartError> {
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(capacity)
            .map_err(|_| ServerStartError::HostAllocation {
                resource: "connection registry",
            })?;
        slots.resize_with(capacity, || None);
        Ok(Self {
            slots: Mutex::new(slots),
        })
    }

    fn register(&self, stream: &TcpStream) -> io::Result<usize> {
        let duplicate = stream.try_clone()?;
        let mut slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some((slot, entry)) = slots
            .iter_mut()
            .enumerate()
            .find(|(_, entry)| entry.is_none())
        else {
            return Err(io::Error::other("connection registry capacity exhausted"));
        };
        *entry = Some(RegisteredConnection {
            stream: duplicate,
            phase: ConnectionPhase::Framing,
        });
        Ok(slot)
    }

    fn mark_serving(&self, slot: usize) {
        let mut slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(Some(connection)) = slots.get_mut(slot) {
            connection.phase = ConnectionPhase::Serving;
        }
    }

    fn unregister(&self, slot: usize) {
        let mut slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(entry) = slots.get_mut(slot) {
            *entry = None;
        }
    }

    fn shutdown_all(&self) {
        let slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for connection in slots.iter().flatten() {
            let _ = connection.stream.shutdown(Shutdown::Both);
        }
    }

    fn shutdown_framing(&self) {
        let slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for connection in slots.iter().flatten() {
            if connection.phase == ConnectionPhase::Framing {
                let _ = connection.stream.shutdown(Shutdown::Both);
            }
        }
    }
}

#[derive(Debug)]
struct ConnectionJob {
    enqueued_at: Instant,
    stream: TcpStream,
    registry_slot: usize,
}

/// Immutable endpoint configuration cloned into each HTTP worker. Keeping the
/// raw runtime body and C02 exposure policy together prevents a C02 request
/// from accidentally using the generic runtime-configuration path.
struct RuntimeEndpointConfig {
    runtime_config_body: Option<Arc<[u8]>>,
    c02_metrics_enabled: bool,
    chat_template: Option<Arc<ChatTemplate>>,
}

impl ServerHandle {
    /// Address selected by the operating system after binding.
    #[must_use]
    pub const fn local_address(&self) -> SocketAddr {
        self.local_address
    }

    /// Returns a consistent clone of recent request observations.
    #[must_use]
    pub fn observations(&self) -> ObservationSnapshot {
        self.observations.snapshot()
    }

    /// Returns the same sanitized, fixed-shape snapshot exposed at `/metrics`.
    ///
    /// # Errors
    ///
    /// Returns a stable class if the backend worker cannot produce a
    /// consistent point-in-time snapshot.
    pub fn metrics_snapshot(&self) -> Result<OperationalMetricsSnapshot, ServiceErrorClass> {
        operational_metrics(self.backend.as_ref(), &self.metrics, &self.observations)
    }

    /// Begins graceful shutdown, joins every service thread, then drains the
    /// backend through the configured deadline.
    ///
    /// # Errors
    ///
    /// Returns a stable backend shutdown class or reports a service panic.
    pub fn shutdown(mut self) -> Result<(), ServerShutdownError> {
        self.shutdown_inner()
    }

    /// Gracefully shuts down and returns the fixed-shape snapshot captured
    /// only after the backend has explicitly closed all native resources.
    ///
    /// # Errors
    ///
    /// Returns a shutdown error or fails closed when the backend cannot prove
    /// that a final snapshot was captured after close.
    pub fn shutdown_with_metrics(
        mut self,
    ) -> Result<OperationalMetricsSnapshot, ServerShutdownError> {
        self.shutdown_inner()?;
        let backend_metrics = self
            .backend
            .final_metrics_snapshot()
            .ok_or(ServerShutdownError::FinalMetricsUnavailable)?;
        Ok(operational_metrics_from_snapshot(
            self.backend.status(),
            &backend_metrics,
            &self.metrics,
            &self.observations,
        ))
    }

    /// Gracefully stops the listener, every HTTP worker, and the backend,
    /// then returns source-owned C02 evidence. Any missing final metric or
    /// remaining ownership state fails closed before an artifact writer can
    /// observe this result.
    ///
    /// # Errors
    ///
    /// Returns a shutdown error or fails closed when the backend cannot prove
    /// a stopped lifecycle and fully quiescent C02 final metrics.
    pub fn shutdown_with_c02_evidence(
        mut self,
    ) -> Result<C02ShutdownEvidence, ServerShutdownError> {
        self.shutdown_inner()?;
        let status = self.backend.status();
        if status.ready
            || status.accepting
            || status.active_requests != 0
            || status.waiting_requests != 0
        {
            return Err(ServerShutdownError::C02BackendStillLive);
        }
        let final_metrics = self
            .backend
            .final_c02_metrics_snapshot()
            .ok_or(ServerShutdownError::FinalC02MetricsUnavailable)?;
        if !final_metrics.is_quiescent() {
            return Err(ServerShutdownError::C02FinalStateNotQuiescent);
        }
        Ok(C02ShutdownEvidence { final_metrics })
    }

    fn shutdown_inner(&mut self) -> Result<(), ServerShutdownError> {
        if self.joined {
            return Ok(());
        }
        // This is a one-shot ownership transition. If a deadline expires,
        // unfinished threads are detached instead of making Drop retry an
        // unbounded join.
        self.joined = true;
        self.stopping.store(true, Ordering::Release);
        self.listener_wakeup.wake();
        self.backend.begin_shutdown();
        let deadline = Instant::now()
            .checked_add(self.shutdown_grace)
            .unwrap_or_else(Instant::now);
        self.connections.shutdown_framing();

        let (backend_sender, backend_receiver) = mpsc::sync_channel(1);
        let backend = Arc::clone(&self.backend);
        let backend_thread = thread::Builder::new()
            .name("riley-backend-shutdown".to_owned())
            .spawn(move || {
                let _ = backend_sender.send(backend.shutdown(deadline));
            })
            .map_err(|_| ServerShutdownError::CoordinatorUnavailable)?;

        let mut thread_panicked = false;
        if let Some(handle) = self.listener_thread.take() {
            if join_until(handle, deadline, "listener thread")? {
                thread_panicked = true;
            }
        }
        let force_close_reserve = self
            .shutdown_grace
            .checked_div(4)
            .unwrap_or(Duration::ZERO)
            .min(Duration::from_millis(250));
        let graceful_transport_deadline = deadline
            .checked_sub(force_close_reserve)
            .unwrap_or_else(Instant::now);
        while self
            .worker_threads
            .iter()
            .any(|handle| !handle.is_finished())
            && Instant::now() < graceful_transport_deadline
        {
            thread::sleep(Duration::from_millis(1));
        }
        self.connections.shutdown_all();
        for handle in self.worker_threads.drain(..) {
            if join_until(handle, deadline, "HTTP worker thread")? {
                thread_panicked = true;
            }
        }

        let backend_result = match backend_receiver.try_recv() {
            Ok(result) => result,
            Err(TryRecvError::Disconnected) => return Err(ServerShutdownError::ThreadPanicked),
            Err(TryRecvError::Empty) => backend_receiver
                .recv_timeout(remaining_until(deadline).ok_or(
                    ServerShutdownError::DeadlineExceeded {
                        stage: "backend shutdown",
                    },
                )?)
                .map_err(|error| match error {
                    RecvTimeoutError::Timeout => ServerShutdownError::DeadlineExceeded {
                        stage: "backend shutdown",
                    },
                    RecvTimeoutError::Disconnected => ServerShutdownError::ThreadPanicked,
                })?,
        };
        if join_until(backend_thread, deadline, "backend shutdown thread")? {
            thread_panicked = true;
        }

        if let Err(class) = backend_result {
            return Err(ServerShutdownError::Backend(class));
        }
        if thread_panicked {
            return Err(ServerShutdownError::ThreadPanicked);
        }
        Ok(())
    }
}

fn remaining_until(deadline: Instant) -> Option<Duration> {
    deadline.checked_duration_since(Instant::now())
}

fn join_until(
    handle: JoinHandle<()>,
    deadline: Instant,
    stage: &'static str,
) -> Result<bool, ServerShutdownError> {
    while !handle.is_finished() {
        let Some(remaining) = remaining_until(deadline) else {
            return Err(ServerShutdownError::DeadlineExceeded { stage });
        };
        thread::sleep(remaining.min(Duration::from_millis(1)));
    }
    Ok(handle.join().is_err())
}

impl fmt::Debug for ServerHandle {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ServerHandle")
            .field("local_address", &self.local_address)
            .field("stopping", &self.stopping.load(Ordering::Acquire))
            .field("worker_threads", &self.worker_threads.len())
            .finish_non_exhaustive()
    }
}

impl Drop for ServerHandle {
    fn drop(&mut self) {
        let _ = self.shutdown_inner();
    }
}

/// Starts a bounded HTTP service on `config.bind_address` with an optional
/// immutable runtime-configuration endpoint.
///
/// When present, `runtime_config_body` is returned verbatim by
/// `GET /v1/config`. The service does not parse or reserialize these bytes.
///
/// # Errors
///
/// Returns an error for invalid bounds, invalid public model metadata, a cold
/// host-allocation failure, or a listener bind/setup failure.
pub fn start_server_with_runtime_config(
    config: ServerConfig,
    backend: Arc<dyn CompletionBackend>,
    runtime_config_body: Option<Arc<[u8]>>,
) -> Result<ServerHandle, ServerStartError> {
    start_server_with_c02_metrics(config, backend, runtime_config_body, false)
}

/// Starts a bounded HTTP service with an optional immutable runtime
/// configuration body and the narrow source-owned C02 metrics endpoint.
///
/// The endpoint is deliberately opt-in: ordinary deployments receive a 404
/// for `/v1/c02/metrics` instead of an alternate generic metrics projection.
///
/// # Errors
///
/// Returns an error for invalid bounds, invalid public model metadata, a cold
/// host-allocation failure, or a listener bind/setup failure.
pub fn start_server_with_c02_metrics(
    config: ServerConfig,
    backend: Arc<dyn CompletionBackend>,
    runtime_config_body: Option<Arc<[u8]>>,
    c02_metrics_enabled: bool,
) -> Result<ServerHandle, ServerStartError> {
    start_server_with_chat(
        config,
        backend,
        runtime_config_body,
        c02_metrics_enabled,
        None,
    )
}

/// Starts the server like [`start_server_with_c02_metrics`] and, when a chat
/// template is given, also serves `POST /v1/chat/completions`.
///
/// # Errors
///
/// Returns an error for invalid bounds, invalid public model metadata, a cold
/// host-allocation failure, or a listener bind/setup failure.
pub fn start_server_with_chat(
    config: ServerConfig,
    backend: Arc<dyn CompletionBackend>,
    runtime_config_body: Option<Arc<[u8]>>,
    c02_metrics_enabled: bool,
    chat_template: Option<Arc<ChatTemplate>>,
) -> Result<ServerHandle, ServerStartError> {
    let config = config.validate()?;
    backend
        .model_metadata()
        .validate()
        .map_err(|_| ServerStartError::InvalidModelMetadata)?;

    let listener = TcpListener::bind(config.bind_address)?;
    listener.set_nonblocking(true)?;
    let local_address = listener.local_addr()?;
    let (listener_readiness, listener_wakeup) = ListenerReadiness::pair()?;
    let stopping = Arc::new(AtomicBool::new(false));
    let connection_capacity = config
        .worker_threads
        .checked_add(config.connection_queue_capacity)
        .ok_or(ServerStartError::InvalidConfig {
            field: "connection capacity",
        })?;
    let connections = Arc::new(ConnectionRegistry::try_new(connection_capacity)?);
    let (connection_sender, connection_receiver) =
        mpsc::sync_channel::<ConnectionJob>(config.connection_queue_capacity);
    let connection_receiver = Arc::new(Mutex::new(connection_receiver));
    let observations = Arc::new(ObservationBuffer::try_new(config.observation_capacity)?);
    let metrics = Arc::new(ServiceMetrics::default());
    let runtime_endpoints = Arc::new(RuntimeEndpointConfig {
        runtime_config_body,
        c02_metrics_enabled,
        chat_template,
    });

    let mut worker_threads = Vec::new();
    worker_threads
        .try_reserve_exact(config.worker_threads)
        .map_err(|_| ServerStartError::HostAllocation {
            resource: "HTTP worker handle table",
        })?;
    for worker_index in 0..config.worker_threads {
        let receiver = Arc::clone(&connection_receiver);
        let worker_backend = Arc::clone(&backend);
        let worker_stopping = Arc::clone(&stopping);
        let worker_observations = Arc::clone(&observations);
        let worker_metrics = Arc::clone(&metrics);
        let worker_connections = Arc::clone(&connections);
        let worker_runtime_endpoints = Arc::clone(&runtime_endpoints);
        worker_threads.push(
            thread::Builder::new()
                .name(format!("riley-http-{worker_index}"))
                .spawn(move || {
                    worker_loop(
                        &receiver,
                        worker_backend.as_ref(),
                        &worker_stopping,
                        &worker_connections,
                        &worker_observations,
                        &worker_metrics,
                        worker_runtime_endpoints.as_ref(),
                        config,
                    );
                })?,
        );
    }

    let listener_stopping = Arc::clone(&stopping);
    let listener_connections = Arc::clone(&connections);
    let listener_metrics = Arc::clone(&metrics);
    let listener_thread = thread::Builder::new()
        .name("riley-listener".to_owned())
        .spawn(move || {
            listener_loop(
                &listener,
                &listener_readiness,
                &connection_sender,
                &listener_stopping,
                &listener_connections,
                &listener_metrics,
                config.write_timeout,
            );
        })?;

    Ok(ServerHandle {
        local_address,
        stopping,
        backend,
        shutdown_grace: config.shutdown_grace,
        listener_wakeup,
        listener_thread: Some(listener_thread),
        worker_threads,
        connections,
        observations,
        metrics,
        joined: false,
    })
}

/// Starts a bounded HTTP service without a runtime-configuration body.
///
/// # Errors
///
/// See [`start_server_with_runtime_config`].
pub fn start_server(
    config: ServerConfig,
    backend: Arc<dyn CompletionBackend>,
) -> Result<ServerHandle, ServerStartError> {
    start_server_with_runtime_config(config, backend, None)
}

fn listener_loop(
    listener: &TcpListener,
    readiness: &ListenerReadiness,
    sender: &SyncSender<ConnectionJob>,
    stopping: &AtomicBool,
    connections: &ConnectionRegistry,
    metrics: &ServiceMetrics,
    write_timeout: Duration,
) {
    while !stopping.load(Ordering::Acquire) {
        match listener.accept() {
            Ok((mut stream, _peer)) => {
                // Accepted sockets inherit nonblocking mode on some platforms.
                // Workers must wait for request bytes under the read deadline,
                // even when readiness wakes us before the client writes them.
                if stream.set_nonblocking(false).is_err()
                    || stream.set_write_timeout(Some(write_timeout)).is_err()
                {
                    let _ = stream.shutdown(Shutdown::Both);
                    continue;
                }
                if stopping.load(Ordering::Acquire) {
                    let _ = write_api_error(&mut stream, &ApiError::ShuttingDown);
                    let _ = stream.shutdown(Shutdown::Both);
                    break;
                }
                let _ = stream.set_nodelay(true);
                let Ok(registry_slot) = connections.register(&stream) else {
                    metrics.record_overload();
                    let _ = write_api_error(&mut stream, &ApiError::Overloaded);
                    let _ = stream.shutdown(Shutdown::Both);
                    continue;
                };
                match sender.try_send(ConnectionJob {
                    enqueued_at: Instant::now(),
                    stream,
                    registry_slot,
                }) {
                    Ok(()) => {}
                    Err(TrySendError::Full(mut job)) => {
                        metrics.record_overload();
                        connections.unregister(job.registry_slot);
                        let _ = write_api_error(&mut job.stream, &ApiError::Overloaded);
                        let _ = job.stream.shutdown(Shutdown::Both);
                    }
                    Err(TrySendError::Disconnected(mut job)) => {
                        connections.unregister(job.registry_slot);
                        let _ = write_api_error(&mut job.stream, &ApiError::ShuttingDown);
                        let _ = job.stream.shutdown(Shutdown::Both);
                        break;
                    }
                }
            }
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                if !matches!(readiness.wait(listener), Ok(true)) {
                    break;
                }
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(_) => break,
        }
    }
}

#[allow(clippy::too_many_arguments)] // The borrowed worker state mirrors one connection lifecycle.
fn worker_loop(
    receiver: &Mutex<Receiver<ConnectionJob>>,
    backend: &dyn CompletionBackend,
    stopping: &AtomicBool,
    connections: &ConnectionRegistry,
    observations: &Arc<ObservationBuffer>,
    metrics: &Arc<ServiceMetrics>,
    runtime_endpoints: &RuntimeEndpointConfig,
    config: ServerConfig,
) {
    loop {
        // The listener owns the only sender. Once explicitly woken for
        // shutdown, its exit disconnects the queue and wakes every idle worker.
        // The mutex guard is released before a received job is processed.
        let job_result = receiver
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .recv();
        match job_result {
            Ok(mut job) => {
                let wait_ns =
                    u64::try_from(job.enqueued_at.elapsed().as_nanos()).unwrap_or(u64::MAX);
                metrics.record_worker_wait(wait_ns);
                if stopping.load(Ordering::Acquire) {
                    let _ = write_api_error(&mut job.stream, &ApiError::ShuttingDown);
                    let _ = job.stream.shutdown(Shutdown::Both);
                } else {
                    let context = ConnectionContext {
                        backend,
                        stopping,
                        connections,
                        observations,
                        metrics,
                        runtime_endpoints,
                        config,
                    };
                    handle_connection(&mut job.stream, job.registry_slot, &context);
                    let _ = job.stream.shutdown(Shutdown::Both);
                }
                connections.unregister(job.registry_slot);
            }
            Err(_) => break,
        }
    }
}

struct ConnectionContext<'a> {
    backend: &'a dyn CompletionBackend,
    stopping: &'a AtomicBool,
    connections: &'a ConnectionRegistry,
    observations: &'a Arc<ObservationBuffer>,
    metrics: &'a Arc<ServiceMetrics>,
    runtime_endpoints: &'a RuntimeEndpointConfig,
    config: ServerConfig,
}

fn handle_connection(
    stream: &mut TcpStream,
    registry_slot: usize,
    context: &ConnectionContext<'_>,
) {
    if stream
        .set_read_timeout(Some(context.config.read_timeout))
        .is_err()
        || stream
            .set_write_timeout(Some(context.config.write_timeout))
            .is_err()
    {
        return;
    }
    let framing_deadline = Instant::now()
        .checked_add(context.config.framing_timeout)
        .unwrap_or_else(Instant::now);
    let mut reader = FramingReader {
        stream,
        inactivity_timeout: context.config.read_timeout,
        deadline: framing_deadline,
    };
    let request = match read_request(&mut reader, context.config.http_limits) {
        Ok(request) => request,
        Err(error) => {
            if !is_peer_gone(&error) {
                let _ = write_http_read_error(stream, &error);
            }
            return;
        }
    };
    context.connections.mark_serving(registry_slot);
    route_request(
        stream,
        context.backend,
        context.stopping,
        context.observations,
        context.metrics,
        context.runtime_endpoints,
        context.config,
        &request,
    );
}

struct FramingReader<'a> {
    stream: &'a mut TcpStream,
    inactivity_timeout: Duration,
    deadline: Instant,
}

impl Read for FramingReader<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let remaining = self
            .deadline
            .checked_duration_since(Instant::now())
            .ok_or_else(|| io::Error::new(io::ErrorKind::TimedOut, "framing deadline elapsed"))?;
        if remaining.is_zero() {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "framing deadline elapsed",
            ));
        }
        self.stream
            .set_read_timeout(Some(self.inactivity_timeout.min(remaining)))?;
        self.stream.read(buffer)
    }
}

#[allow(clippy::too_many_arguments)] // One request dispatch needs every bounded service owner.
fn route_request(
    stream: &mut TcpStream,
    backend: &dyn CompletionBackend,
    stopping: &AtomicBool,
    observations: &Arc<ObservationBuffer>,
    metrics: &Arc<ServiceMetrics>,
    runtime_endpoints: &RuntimeEndpointConfig,
    config: ServerConfig,
    request: &HttpRequest,
) {
    let path = request.target().split('?').next().unwrap_or_default();
    if path.starts_with("/v1/") && !authorized(config.api_key, request.authorization()) {
        let _ = write_public_error(
            stream,
            401,
            "invalid_api_key",
            "a valid bearer token is required",
            None,
        );
        return;
    }
    match (request.method(), path) {
        (HttpMethod::Get, "/healthz") => write_health(stream, backend.status(), false),
        (HttpMethod::Get, "/readyz") => write_health(stream, backend.status(), true),
        (HttpMethod::Get, "/metrics") => {
            write_operational_metrics(stream, backend, metrics, observations);
        }
        (HttpMethod::Get, "/v1/c02/metrics") if runtime_endpoints.c02_metrics_enabled => {
            write_c02_metrics(stream, backend);
        }
        (HttpMethod::Get, "/v1/config") => {
            write_runtime_config(stream, runtime_endpoints.runtime_config_body.as_deref());
        }
        (HttpMethod::Get, "/v1/models") => write_model_list(stream, backend),
        (HttpMethod::Get, path) if path.starts_with("/v1/models/") => {
            write_model(stream, backend, &path["/v1/models/".len()..]);
        }
        (HttpMethod::Post, "/v1/completions") => {
            handle_completion(
                stream,
                backend,
                stopping,
                observations,
                metrics,
                config,
                request.body(),
            );
        }
        (HttpMethod::Post, "/v1/chat/completions") => {
            handle_chat_completion(
                stream,
                backend,
                stopping,
                observations,
                metrics,
                config,
                runtime_endpoints.chat_template.as_deref(),
                request.body(),
            );
        }
        (HttpMethod::Post, "/v1/c02/metrics") if runtime_endpoints.c02_metrics_enabled => {
            let _ = write_public_error(
                stream,
                405,
                "method_not_allowed",
                "the endpoint does not accept this method",
                None,
            );
        }
        (HttpMethod::Get, "/v1/completions" | "/v1/chat/completions")
        | (HttpMethod::Post, "/healthz" | "/readyz" | "/metrics" | "/v1/config" | "/v1/models") => {
            let _ = write_public_error(
                stream,
                405,
                "method_not_allowed",
                "the endpoint does not accept this method",
                None,
            );
        }
        _ => {
            let _ = write_public_error(stream, 404, "not_found", "endpoint not found", None);
        }
    }
}

/// Compares in time independent of where the keys differ.
fn authorized(expected: Option<&str>, header: Option<&str>) -> bool {
    let Some(expected) = expected else {
        return true;
    };
    let Some(presented) = header.and_then(|value| value.strip_prefix("Bearer ")) else {
        return false;
    };
    expected.len() == presented.len()
        && expected
            .bytes()
            .zip(presented.bytes())
            .fold(0_u8, |difference, (left, right)| {
                difference | (left ^ right)
            })
            == 0
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    ready: bool,
    accepting: bool,
    active_requests: usize,
    waiting_requests: usize,
}

/// Native live-allocation gauges in the operational metrics response.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub struct OperationalAllocationMetrics {
    /// Number of live CUDA device allocations.
    pub device_live_count: u64,
    /// Bytes retained by live CUDA device allocations.
    pub device_live_bytes: u64,
    /// Number of live pinned-host allocations.
    pub pinned_live_count: u64,
    /// Bytes retained by live pinned-host allocations.
    pub pinned_live_bytes: u64,
}

/// Flattened input-token shape selected for the latest committed iteration.
#[allow(clippy::struct_field_names)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub struct OperationalBatchShapeObservation {
    /// Flattened input-token rows executed by the runtime.
    pub active_rows: u64,
    /// Cold-prepared dense rows selected for execution.
    pub selected_dense_rows: u64,
    /// Inactive rows executed only to fill the selected dense shape.
    pub padding_rows: u64,
}

/// Committed count and CUDA-event execution latency for one shape bucket.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub struct OperationalBatchShapeBucketMetrics {
    /// Exact dense-row count represented by this bucket.
    pub dense_rows: u64,
    /// Successfully committed iterations that selected this bucket.
    pub hit_count: u64,
    /// Committed iterations with one latency sample.
    pub latency_sample_count: u64,
    /// Sum of committed GPU execution durations in nanoseconds.
    pub gpu_execution_ns_total: u64,
    /// Integer mean committed GPU execution duration in nanoseconds.
    pub gpu_execution_ns_average: u64,
    /// Largest committed GPU execution duration in nanoseconds.
    pub gpu_execution_ns_maximum: u64,
    /// Most recent committed GPU execution duration in nanoseconds.
    pub gpu_execution_ns_last: u64,
}

/// Fixed-capacity shape metrics exposed by `/metrics` and shutdown evidence.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct OperationalBatchShapeMetrics {
    /// Sticky signal that a non-authoritative shape metric could not be updated.
    pub metrics_degraded: bool,
    /// Cumulative time and tokens for prefill-only, decode-only and mixed iterations.
    pub by_phase: crate::engine::IterationWorkByPhase,
    /// Latest successfully committed iteration, or `null` before the first hit.
    pub last: Option<OperationalBatchShapeObservation>,
    /// Number of valid leading entries in [`Self::buckets`].
    pub bucket_count: u64,
    /// Cold-prepared buckets followed by zeroed unused entries.
    pub buckets: [OperationalBatchShapeBucketMetrics; ENGINE_BATCH_SHAPE_BUCKET_CAPACITY],
}

impl Default for OperationalBatchShapeMetrics {
    fn default() -> Self {
        Self {
            metrics_degraded: false,
            by_phase: crate::engine::IterationWorkByPhase::default(),
            last: None,
            bucket_count: 0,
            buckets: [OperationalBatchShapeBucketMetrics::default();
                ENGINE_BATCH_SHAPE_BUCKET_CAPACITY],
        }
    }
}

/// Time between submitting an accepted socket to the bounded queue and worker pickup.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub struct HttpWorkerQueueMetrics {
    /// Connections picked up by an HTTP worker, including metrics scrapes.
    pub dequeued_connections: u64,
    /// Sum of connection queue waits in nanoseconds.
    pub wait_ns_total: u64,
    /// Longest connection queue wait in nanoseconds.
    pub wait_ns_max: u64,
}

/// Monotonic service counters in the operational metrics response.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub struct OperationalCounters {
    /// Iterations in which the scheduler reserved rows for an aged prompt.
    pub aging_overrides: u64,
    /// Cancellation terminals observed by the scheduler or transport.
    pub cancellations: u64,
    /// Client disconnect terminals observed by the service.
    pub disconnects: u64,
    /// Requests or connections rejected at bounded overload boundaries.
    pub overloads: u64,
    /// Request observations evicted from the fixed-capacity ring.
    pub dropped_observations: u64,
}

/// Fixed, prompt-free JSON contract used by release and soak gates.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub struct OperationalMetricsSnapshot {
    /// Accepted connection queue timing before the worker reads the request.
    pub http_worker_queue: HttpWorkerQueueMetrics,
    /// Requests currently admitted to backend ownership.
    pub active_requests: u64,
    /// Requests waiting in bounded admission state.
    pub waiting_requests: u64,
    /// Physical KV blocks currently allocated.
    pub kv_allocated_blocks: u64,
    /// Native allocation gauges.
    pub allocation: OperationalAllocationMetrics,
    /// Committed batch-shape counters and CUDA-event latency.
    pub batch_shapes: OperationalBatchShapeMetrics,
    /// Retained shared prompt KV and cache counters.
    pub prefix_cache: EnginePrefixCacheMetrics,
    /// Monotonic service counters.
    pub counters: OperationalCounters,
}

fn operational_metrics(
    backend: &dyn CompletionBackend,
    metrics: &ServiceMetrics,
    observations: &ObservationBuffer,
) -> Result<OperationalMetricsSnapshot, ServiceErrorClass> {
    let status = backend.status();
    let backend_metrics = backend.metrics_snapshot()?;
    Ok(operational_metrics_from_snapshot(
        status,
        &backend_metrics,
        metrics,
        observations,
    ))
}

fn operational_metrics_from_snapshot(
    status: BackendStatus,
    backend_metrics: &EngineMetricsSnapshot,
    metrics: &ServiceMetrics,
    observations: &ObservationBuffer,
) -> OperationalMetricsSnapshot {
    let scheduler_cancellations = backend_metrics
        .scheduler
        .map_or(0, |snapshot| snapshot.requests_cancelled);
    let kv_allocated_blocks = backend_metrics.scheduler.map_or(0, |snapshot| {
        u64::try_from(snapshot.gauges.allocated_kv_blocks).unwrap_or(u64::MAX)
    });
    let allocation = backend_metrics.allocation.unwrap_or_default();
    let batch_shapes = operational_batch_shapes(backend_metrics);
    OperationalMetricsSnapshot {
        http_worker_queue: *metrics
            .http_worker_queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
        active_requests: u64::try_from(status.active_requests).unwrap_or(u64::MAX),
        waiting_requests: u64::try_from(status.waiting_requests).unwrap_or(u64::MAX),
        kv_allocated_blocks,
        allocation: OperationalAllocationMetrics {
            device_live_count: allocation.device_live_allocations,
            device_live_bytes: allocation.device_live_bytes,
            pinned_live_count: allocation.pinned_host_live_allocations,
            pinned_live_bytes: allocation.pinned_host_live_bytes,
        },
        batch_shapes,
        prefix_cache: backend_metrics.prefix_cache,
        counters: OperationalCounters {
            aging_overrides: backend_metrics.aging_overrides,
            cancellations: scheduler_cancellations
                .max(metrics.cancellations.load(Ordering::Acquire)),
            disconnects: metrics.disconnects.load(Ordering::Acquire),
            overloads: metrics.overloads.load(Ordering::Acquire),
            dropped_observations: observations.dropped(),
        },
    }
}

fn operational_batch_shapes(
    backend_metrics: &EngineMetricsSnapshot,
) -> OperationalBatchShapeMetrics {
    let Some(engine) = backend_metrics.batch_shapes else {
        return OperationalBatchShapeMetrics::default();
    };
    let bucket_count = engine.bucket_count.min(ENGINE_BATCH_SHAPE_BUCKET_CAPACITY);
    let mut result = OperationalBatchShapeMetrics {
        metrics_degraded: engine.metrics_degraded
            || engine.bucket_count > ENGINE_BATCH_SHAPE_BUCKET_CAPACITY,
        by_phase: engine.by_phase,
        last: engine.last.map(|last| OperationalBatchShapeObservation {
            active_rows: u64::try_from(last.active_rows).unwrap_or(u64::MAX),
            selected_dense_rows: u64::try_from(last.selected_dense_rows).unwrap_or(u64::MAX),
            padding_rows: u64::try_from(last.padding_rows).unwrap_or(u64::MAX),
        }),
        bucket_count: u64::try_from(bucket_count).unwrap_or(u64::MAX),
        ..OperationalBatchShapeMetrics::default()
    };
    for (target, source) in result
        .buckets
        .iter_mut()
        .zip(engine.buckets)
        .take(bucket_count)
    {
        *target = OperationalBatchShapeBucketMetrics {
            dense_rows: u64::try_from(source.dense_rows).unwrap_or(u64::MAX),
            hit_count: source.hit_count,
            latency_sample_count: source.latency_sample_count,
            gpu_execution_ns_total: source.gpu_execution_ns_total,
            gpu_execution_ns_average: source.gpu_execution_ns_average().unwrap_or(0),
            gpu_execution_ns_maximum: source.gpu_execution_ns_maximum,
            gpu_execution_ns_last: source.gpu_execution_ns_last,
        };
    }
    result
}

/// Exact schema label shared by the raw C02 live endpoint and shutdown
/// artifact. The C02 producer serializes only the nested fields below; it
/// never reuses the broader `/metrics` response.
pub const C02_CAPTURE_METRICS_SCHEMA_VERSION: &str = "riley.c02-capture-metrics.v2";

/// Builds the closed C02 metrics document with recursively sorted object
/// keys. It contains no service counters, request text, or generic metrics.
fn c02_capture_metrics_document(metrics: C02CaptureMetrics) -> BTreeMap<String, serde_json::Value> {
    let request_states = c02_json_object([
        (
            "active",
            serde_json::Value::from(metrics.request_states.active),
        ),
        (
            "pending_requests",
            serde_json::Value::from(metrics.request_states.pending_requests),
        ),
        (
            "completed",
            serde_json::Value::from(metrics.request_states.completed),
        ),
        (
            "failed",
            serde_json::Value::from(metrics.request_states.failed),
        ),
        (
            "cancelled",
            serde_json::Value::from(metrics.request_states.cancelled),
        ),
        (
            "capacity_rejections",
            serde_json::Value::from(metrics.request_states.capacity_rejections),
        ),
    ]);
    let kv_blocks = c02_json_object([
        ("free", serde_json::Value::from(metrics.kv_blocks.free)),
        (
            "reserved",
            serde_json::Value::from(metrics.kv_blocks.reserved),
        ),
        ("active", serde_json::Value::from(metrics.kv_blocks.active)),
    ]);
    let allocation = c02_json_object([
        (
            "device_live_count",
            serde_json::Value::from(metrics.allocation.device_live_count),
        ),
        (
            "device_live_bytes",
            serde_json::Value::from(metrics.allocation.device_live_bytes),
        ),
        (
            "pinned_live_count",
            serde_json::Value::from(metrics.allocation.pinned_live_count),
        ),
        (
            "pinned_live_bytes",
            serde_json::Value::from(metrics.allocation.pinned_live_bytes),
        ),
    ]);
    let quiescence = c02_json_object([
        (
            "completion_outbox",
            serde_json::Value::from(metrics.quiescence.completion_outbox),
        ),
        (
            "outstanding_iterations",
            serde_json::Value::from(metrics.quiescence.outstanding_iterations),
        ),
        (
            "riley_owned_live_allocations",
            serde_json::Value::from(metrics.quiescence.riley_owned_live_allocations),
        ),
        (
            "worker_accepting",
            serde_json::Value::from(metrics.quiescence.worker_accepting),
        ),
        (
            "scheduler_accepting",
            serde_json::Value::from(metrics.quiescence.scheduler_accepting),
        ),
    ]);
    BTreeMap::from([
        (
            "schema_version".to_owned(),
            serde_json::Value::String(C02_CAPTURE_METRICS_SCHEMA_VERSION.to_owned()),
        ),
        ("request_states".to_owned(), request_states),
        ("kv_blocks".to_owned(), kv_blocks),
        ("allocation".to_owned(), allocation),
        ("quiescence".to_owned(), quiescence),
    ])
}

fn c02_json_object(
    values: impl IntoIterator<Item = (&'static str, serde_json::Value)>,
) -> serde_json::Value {
    let values: BTreeMap<_, _> = values
        .into_iter()
        .map(|(key, value)| (key.to_owned(), value))
        .collect();
    serde_json::Value::Object(values.into_iter().collect())
}

/// Serializes a C02 metrics document as canonical raw JSON: recursively
/// sorted keys, compact separators, and no trailing newline.
///
/// # Errors
///
/// Returns only if JSON serialization cannot represent the closed metrics
/// document.
pub fn c02_capture_metrics_json_bytes(metrics: C02CaptureMetrics) -> Result<Vec<u8>, String> {
    serde_json::to_vec(&c02_capture_metrics_document(metrics))
        .map_err(|error| format!("could not serialize C02 metrics: {error}"))
}

/// Converts the same closed C02 metrics document into a JSON value for the
/// surrounding shutdown artifact without adding or dropping any field.
///
/// # Errors
///
/// Returns only if JSON cannot construct the document value.
pub fn c02_capture_metrics_json_value(
    metrics: C02CaptureMetrics,
) -> Result<serde_json::Value, String> {
    serde_json::to_value(c02_capture_metrics_document(metrics))
        .map_err(|error| format!("could not construct C02 metrics JSON: {error}"))
}

fn write_operational_metrics(
    stream: &mut TcpStream,
    backend: &dyn CompletionBackend,
    metrics: &ServiceMetrics,
    observations: &ObservationBuffer,
) {
    match operational_metrics(backend, metrics, observations) {
        Ok(snapshot) => {
            let _ = write_json(stream, 200, &snapshot);
        }
        Err(_) => {
            let _ = write_public_error(
                stream,
                503,
                "metrics_unavailable",
                "operational metrics are temporarily unavailable",
                None,
            );
        }
    }
}

fn write_c02_metrics(stream: &mut TcpStream, backend: &dyn CompletionBackend) {
    let result = backend.c02_metrics_snapshot().and_then(|metrics| {
        c02_capture_metrics_json_bytes(metrics).map_err(|_| ServiceErrorClass::Internal)
    });
    match result {
        Ok(body) => {
            let _ = write_response(stream, 200, JSON_CONTENT_TYPE, &body);
        }
        Err(_) => {
            let _ = write_public_error(
                stream,
                503,
                "metrics_unavailable",
                "C02 metrics are temporarily unavailable",
                None,
            );
        }
    }
}

fn write_runtime_config(stream: &mut TcpStream, body: Option<&[u8]>) {
    match body {
        Some(body) => {
            let _ = write_response(stream, 200, JSON_CONTENT_TYPE, body);
        }
        None => {
            let _ = write_public_error(
                stream,
                503,
                "config_unavailable",
                "runtime configuration is unavailable",
                None,
            );
        }
    }
}

fn write_health(stream: &mut TcpStream, backend: BackendStatus, readiness: bool) {
    let available = backend.ready && backend.accepting;
    let status = if readiness && !available { 503 } else { 200 };
    let body = HealthResponse {
        status: if available { "ok" } else { "unavailable" },
        ready: backend.ready,
        accepting: backend.accepting,
        active_requests: backend.active_requests,
        waiting_requests: backend.waiting_requests,
    };
    let _ = write_json(stream, status, &body);
}

fn write_model_list(stream: &mut TcpStream, backend: &dyn CompletionBackend) {
    let metadata = backend.model_metadata();
    let _ = write_json(stream, 200, &ModelListResponse::single(&metadata));
}

fn write_model(stream: &mut TcpStream, backend: &dyn CompletionBackend, requested_id: &str) {
    let metadata = backend.model_metadata();
    if requested_id == metadata.model_id {
        let _ = write_json(stream, 200, &ModelObject::from(&metadata));
    } else {
        let _ = write_public_error(
            stream,
            404,
            "model_not_found",
            "model not found",
            Some("model"),
        );
    }
}

#[allow(clippy::too_many_lines)]
fn handle_completion(
    stream: &mut TcpStream,
    backend: &dyn CompletionBackend,
    stopping: &AtomicBool,
    observations: &Arc<ObservationBuffer>,
    metrics: &Arc<ServiceMetrics>,
    config: ServerConfig,
    body: &[u8],
) {
    if stopping.load(Ordering::Acquire) {
        let _ = write_api_error(stream, &ApiError::ShuttingDown);
        return;
    }
    let Ok(request) = serde_json::from_slice::<CompletionRequest>(body) else {
        let _ = write_public_error(
            stream,
            400,
            "invalid_json",
            "request body must be valid completion JSON",
            None,
        );
        return;
    };
    let include_usage = request
        .stream_options
        .as_ref()
        .and_then(|options| options.include_usage)
        .unwrap_or(false);
    let request = match normalize_completion_request(request, config.request_limits) {
        Ok(request) => request,
        Err(error) => {
            let _ = write_api_error(stream, &ApiError::InvalidRequest(error));
            return;
        }
    };
    serve_generation(
        stream,
        backend,
        observations,
        metrics,
        config,
        request,
        GenerationDelivery {
            stopping,
            include_usage,
            chat: false,
            tool_style: None,
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn handle_chat_completion(
    stream: &mut TcpStream,
    backend: &dyn CompletionBackend,
    stopping: &AtomicBool,
    observations: &Arc<ObservationBuffer>,
    metrics: &Arc<ServiceMetrics>,
    config: ServerConfig,
    chat_template: Option<&ChatTemplate>,
    body: &[u8],
) {
    if stopping.load(Ordering::Acquire) {
        let _ = write_api_error(stream, &ApiError::ShuttingDown);
        return;
    }
    let Some(chat_template) = chat_template else {
        let _ = write_public_error(
            stream,
            404,
            "chat_template_unavailable",
            "this model has no usable chat template; use /v1/completions",
            None,
        );
        return;
    };
    let Ok(request) = serde_json::from_slice::<ChatCompletionRequest>(body) else {
        let _ = write_public_error(
            stream,
            400,
            "invalid_json",
            "request body must be valid chat completion JSON",
            None,
        );
        return;
    };
    let include_usage = request
        .stream_options
        .as_ref()
        .and_then(|options| options.include_usage)
        .unwrap_or(false);
    let tool_style = chat_template.tool_parsing(&request);
    let request = match normalize_chat_request(request, chat_template, config.request_limits) {
        Ok(request) => request,
        Err(ChatRequestError::Invalid(error)) => {
            let _ = write_api_error(stream, &ApiError::InvalidRequest(error));
            return;
        }
        Err(ChatRequestError::Schema { parameter, message }) => {
            let _ = write_public_error(stream, 400, "invalid_schema", &message, Some(parameter));
            return;
        }
        Err(ChatRequestError::Template(message)) => {
            let _ = write_public_error(stream, 400, "invalid_messages", &message, Some("messages"));
            return;
        }
    };
    serve_generation(
        stream,
        backend,
        observations,
        metrics,
        config,
        request,
        GenerationDelivery {
            stopping,
            include_usage,
            chat: true,
            tool_style,
        },
    );
}

/// Per-request delivery choices shared by both completion endpoints.
struct GenerationDelivery<'a> {
    stopping: &'a AtomicBool,
    include_usage: bool,
    chat: bool,
    tool_style: Option<ToolStyle>,
}

fn serve_generation(
    stream: &mut TcpStream,
    backend: &dyn CompletionBackend,
    observations: &Arc<ObservationBuffer>,
    metrics: &Arc<ServiceMetrics>,
    config: ServerConfig,
    request: GenerationRequest,
    GenerationDelivery {
        stopping,
        include_usage,
        chat,
        tool_style,
    }: GenerationDelivery<'_>,
) {
    let model = backend.model_metadata();
    if request.model_id != model.model_id {
        let _ = write_public_error(
            stream,
            404,
            "model_not_found",
            "model not found",
            Some("model"),
        );
        return;
    }
    let status = backend.status();
    if !status.accepting {
        let _ = write_api_error(stream, &ApiError::ShuttingDown);
        return;
    }
    if !status.ready {
        let _ = write_public_error(
            stream,
            503,
            "model_unavailable",
            "the model is not ready",
            None,
        );
        return;
    }
    if stream
        .set_read_timeout(Some(DISCONNECT_PEEK_TIMEOUT))
        .is_err()
    {
        return;
    }
    let streaming = request.stream;
    let delivery = DeliveryOptions {
        include_token_ids: request.include_token_ids,
        expose_token_ids: request.expose_token_ids,
        logprobs: request.logprobs_top.map(|_| {
            if chat {
                LogprobShape::Chat
            } else {
                LogprobShape::Legacy
            }
        }),
        include_usage,
        maximum_output_tokens: request.max_new_tokens,
        maximum_prompt_tokens: model.context_window_tokens,
        chat,
        tool_style,
    };
    let admission_started = Instant::now();
    let submitted = match backend.submit(request) {
        Ok(submitted) => submitted,
        Err(class) => {
            if class == ServiceErrorClass::Overloaded {
                metrics.record_overload();
            }
            let _ = write_api_error(stream, &ApiError::from(class));
            return;
        }
    };
    let queue_wait = admission_started.elapsed();
    let tracker = RequestTracker::new(
        submitted.metadata().clone(),
        queue_wait,
        Arc::clone(observations),
        Arc::clone(metrics),
    );
    let deadline = Instant::now()
        .checked_add(config.request_timeout)
        .unwrap_or_else(Instant::now);
    if streaming {
        stream_completion(
            stream, submitted, backend, stopping, deadline, tracker, delivery,
        );
    } else {
        collect_completion(
            stream,
            submitted,
            backend,
            stopping,
            deadline,
            config.maximum_non_streaming_bytes,
            tracker,
            delivery,
        );
    }
}

#[derive(Clone, Copy)]
// Keep independent protocol flags and bounded owned messages explicit.
#[allow(clippy::struct_excessive_bools)]
struct DeliveryOptions {
    include_token_ids: bool,
    expose_token_ids: bool,
    logprobs: Option<LogprobShape>,
    include_usage: bool,
    maximum_output_tokens: usize,
    maximum_prompt_tokens: usize,
    /// Re-shape responses for `/v1/chat/completions`.
    chat: bool,
    /// Parse tool calls out of chat output in this format.
    tool_style: Option<ToolStyle>,
}

struct RequestTracker {
    metadata: RequestMetadata,
    queue_wait: Duration,
    admitted_at: Instant,
    time_to_first_token: Option<Duration>,
    delta_events: u64,
    observations: Arc<ObservationBuffer>,
    metrics: Arc<ServiceMetrics>,
}

impl RequestTracker {
    fn new(
        metadata: RequestMetadata,
        queue_wait: Duration,
        observations: Arc<ObservationBuffer>,
        metrics: Arc<ServiceMetrics>,
    ) -> Self {
        Self {
            metadata,
            queue_wait,
            admitted_at: Instant::now(),
            time_to_first_token: None,
            delta_events: 0,
            observations,
            metrics,
        }
    }

    fn token_delta(&mut self) {
        if self.time_to_first_token.is_none() {
            self.time_to_first_token = Some(self.admitted_at.elapsed());
        }
        self.delta_events = self.delta_events.saturating_add(1);
    }

    fn finish(
        self,
        backend: &dyn CompletionBackend,
        status: RequestObservationStatus,
        finish_reason: Option<FinishReason>,
        error_class: Option<ServiceErrorClass>,
        tokens_generated: Option<u64>,
    ) {
        let backend_status = backend.status();
        self.metrics.record_terminal(status, error_class);
        self.observations.record(RequestObservation {
            request_id: self.metadata.request_id,
            model_id: self.metadata.model_id,
            queue_wait: self.queue_wait,
            time_to_first_token: self.time_to_first_token,
            tokens_generated: tokens_generated.unwrap_or(self.delta_events),
            finish_reason,
            status,
            error_class,
            active_requests: backend_status.active_requests,
            waiting_requests: backend_status.waiting_requests,
        });
    }
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn stream_completion(
    stream: &mut TcpStream,
    mut submitted: SubmittedRequest,
    backend: &dyn CompletionBackend,
    stopping: &AtomicBool,
    deadline: Instant,
    mut tracker: RequestTracker,
    delivery: DeliveryOptions,
) {
    if write_sse_head(stream).is_err() {
        tracker.finish(
            backend,
            RequestObservationStatus::ClientDisconnected,
            None,
            Some(ServiceErrorClass::Cancelled),
            None,
        );
        return;
    }
    let mut encoder = SseStreamEncoder::new_with_options(
        submitted.metadata().clone(),
        delivery.include_token_ids,
        delivery.include_usage,
        delivery.maximum_output_tokens,
        delivery.maximum_prompt_tokens,
    )
    .with_response_options(delivery.expose_token_ids, delivery.logprobs);
    let mut chat_shaper = delivery
        .chat
        .then(|| ChatChunkShaper::new(delivery.tool_style));
    loop {
        let Some(wait) = event_wait(stopping, deadline) else {
            if client_disconnected(stream) {
                tracker.finish(
                    backend,
                    RequestObservationStatus::ClientDisconnected,
                    None,
                    Some(ServiceErrorClass::Cancelled),
                    None,
                );
                return;
            }
            let error = if stopping.load(Ordering::Acquire) {
                ApiError::ShuttingDown
            } else {
                ApiError::Timeout
            };
            let _ = write_stream_error(stream, &mut encoder, &error);
            tracker.finish(
                backend,
                RequestObservationStatus::Failed,
                None,
                Some(if matches!(error, ApiError::ShuttingDown) {
                    ServiceErrorClass::ShuttingDown
                } else {
                    ServiceErrorClass::Timeout
                }),
                None,
            );
            return;
        };
        match submitted.recv_timeout(wait) {
            Ok(_) if stopping.load(Ordering::Acquire) => {
                if client_disconnected(stream) {
                    tracker.finish(
                        backend,
                        RequestObservationStatus::ClientDisconnected,
                        None,
                        Some(ServiceErrorClass::Cancelled),
                        None,
                    );
                    return;
                }
                let delivered =
                    write_stream_error(stream, &mut encoder, &ApiError::ShuttingDown).is_ok();
                tracker.finish(
                    backend,
                    if delivered {
                        RequestObservationStatus::Failed
                    } else {
                        RequestObservationStatus::ClientDisconnected
                    },
                    None,
                    Some(if delivered {
                        ServiceErrorClass::ShuttingDown
                    } else {
                        ServiceErrorClass::Cancelled
                    }),
                    None,
                );
                return;
            }
            Ok(event) => {
                let terminal = matches!(
                    event,
                    GenerationEvent::Finished { .. } | GenerationEvent::Failed { .. }
                );
                let (finish_reason, error_class, completion_tokens) = match &event {
                    GenerationEvent::TokenDelta { .. } | GenerationEvent::CommittedToken { .. } => {
                        (None, None, None)
                    }
                    GenerationEvent::Finished { reason, usage } => (
                        Some(*reason),
                        match reason {
                            FinishReason::Cancelled => Some(ServiceErrorClass::Cancelled),
                            FinishReason::Error => Some(ServiceErrorClass::Internal),
                            FinishReason::Stop | FinishReason::Length => None,
                        },
                        Some(usage.completion_tokens()),
                    ),
                    GenerationEvent::Failed { class } => (None, Some(*class), None),
                };
                let frame_result = match chat_shaper.as_mut() {
                    Some(shaper) => shaper.encode_event(&mut encoder, &event),
                    None => encoder.encode_event(&event),
                };
                let Ok(frame) = frame_result else {
                    let _ = write_stream_error(stream, &mut encoder, &ApiError::Internal);
                    tracker.finish(
                        backend,
                        RequestObservationStatus::Failed,
                        finish_reason,
                        Some(ServiceErrorClass::Internal),
                        completion_tokens,
                    );
                    return;
                };
                // Preserve the historical visible-text observation. Raw-token
                // arrival timing belongs to the opt-in HTTP client's clock.
                if matches!(&event, GenerationEvent::TokenDelta { .. })
                    || matches!(&event, GenerationEvent::CommittedToken { text, .. } if !text.is_empty())
                {
                    tracker.token_delta();
                }
                if stream.write_all(frame.as_bytes()).is_err() {
                    tracker.finish(
                        backend,
                        RequestObservationStatus::ClientDisconnected,
                        finish_reason,
                        Some(ServiceErrorClass::Cancelled),
                        completion_tokens,
                    );
                    return;
                }
                if terminal {
                    let Ok(done) = encoder.encode_done() else {
                        tracker.finish(
                            backend,
                            RequestObservationStatus::Failed,
                            finish_reason,
                            Some(ServiceErrorClass::Internal),
                            completion_tokens,
                        );
                        return;
                    };
                    if stream.write_all(done.as_bytes()).is_err() || stream.flush().is_err() {
                        tracker.finish(
                            backend,
                            RequestObservationStatus::ClientDisconnected,
                            finish_reason,
                            Some(ServiceErrorClass::Cancelled),
                            completion_tokens,
                        );
                        return;
                    }
                    submitted.disarm();
                    tracker.finish(
                        backend,
                        if error_class.is_some() {
                            RequestObservationStatus::Failed
                        } else {
                            RequestObservationStatus::Completed
                        },
                        finish_reason,
                        error_class,
                        completion_tokens,
                    );
                    return;
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                if client_disconnected(stream) {
                    tracker.finish(
                        backend,
                        RequestObservationStatus::ClientDisconnected,
                        None,
                        Some(ServiceErrorClass::Cancelled),
                        None,
                    );
                    return;
                }
            }
            Err(RecvTimeoutError::Disconnected) => {
                let _ = write_stream_error(stream, &mut encoder, &ApiError::Internal);
                tracker.finish(
                    backend,
                    RequestObservationStatus::Failed,
                    None,
                    Some(ServiceErrorClass::Internal),
                    None,
                );
                return;
            }
        }
    }
}

fn write_stream_error(
    stream: &mut TcpStream,
    encoder: &mut SseStreamEncoder,
    error: &ApiError,
) -> io::Result<()> {
    let frame = encoder
        .encode_error(error)
        .map_err(|_| io::Error::other("SSE error encoding failed"))?;
    stream.write_all(frame.as_bytes())?;
    let done = encoder
        .encode_done()
        .map_err(|_| io::Error::other("SSE terminal encoding failed"))?;
    stream.write_all(done.as_bytes())?;
    stream.flush()
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn collect_completion(
    stream: &mut TcpStream,
    mut submitted: SubmittedRequest,
    backend: &dyn CompletionBackend,
    stopping: &AtomicBool,
    deadline: Instant,
    maximum_bytes: usize,
    mut tracker: RequestTracker,
    delivery: DeliveryOptions,
) {
    let mut text = String::new();
    let mut received_events = 0_u64;
    let mut tokens = CompletionTokenCollector::new(
        delivery.include_token_ids,
        delivery.maximum_output_tokens,
        delivery.maximum_prompt_tokens,
    )
    .with_response_options(delivery.expose_token_ids, delivery.logprobs);
    loop {
        let Some(wait) = event_wait(stopping, deadline) else {
            if client_disconnected(stream) {
                tracker.finish(
                    backend,
                    RequestObservationStatus::ClientDisconnected,
                    None,
                    Some(ServiceErrorClass::Cancelled),
                    None,
                );
                return;
            }
            let error = if stopping.load(Ordering::Acquire) {
                ApiError::ShuttingDown
            } else {
                ApiError::Timeout
            };
            let _ = write_api_error(stream, &error);
            tracker.finish(
                backend,
                RequestObservationStatus::Failed,
                None,
                Some(if matches!(error, ApiError::ShuttingDown) {
                    ServiceErrorClass::ShuttingDown
                } else {
                    ServiceErrorClass::Timeout
                }),
                None,
            );
            return;
        };
        match submitted.recv_timeout(wait) {
            Ok(_) if stopping.load(Ordering::Acquire) => {
                if client_disconnected(stream) {
                    tracker.finish(
                        backend,
                        RequestObservationStatus::ClientDisconnected,
                        None,
                        Some(ServiceErrorClass::Cancelled),
                        None,
                    );
                    return;
                }
                let delivered = write_api_error(stream, &ApiError::ShuttingDown).is_ok();
                tracker.finish(
                    backend,
                    if delivered {
                        RequestObservationStatus::Failed
                    } else {
                        RequestObservationStatus::ClientDisconnected
                    },
                    None,
                    Some(if delivered {
                        ServiceErrorClass::ShuttingDown
                    } else {
                        ServiceErrorClass::Cancelled
                    }),
                    None,
                );
                return;
            }
            Ok(
                event @ (GenerationEvent::TokenDelta { .. }
                | GenerationEvent::CommittedToken { .. }),
            ) => {
                if tokens.observe(&event).is_err() {
                    let _ = write_api_error(stream, &ApiError::Internal);
                    tracker.finish(
                        backend,
                        RequestObservationStatus::Failed,
                        None,
                        Some(ServiceErrorClass::Internal),
                        None,
                    );
                    return;
                }
                let visible_delta = matches!(&event, GenerationEvent::TokenDelta { .. })
                    || matches!(&event, GenerationEvent::CommittedToken { text, .. } if !text.is_empty());
                let (GenerationEvent::TokenDelta { text: delta }
                | GenerationEvent::CommittedToken { text: delta, .. }) = event
                else {
                    unreachable!()
                };
                if visible_delta {
                    tracker.token_delta();
                }
                // Raw events can carry no visible text. Keep disconnect
                // polling bounded by received events, not the text metric.
                received_events = received_events.saturating_add(1);
                if received_events % NON_STREAMING_PROBE_DELTA_INTERVAL == 0
                    && client_disconnected(stream)
                {
                    tracker.finish(
                        backend,
                        RequestObservationStatus::ClientDisconnected,
                        None,
                        Some(ServiceErrorClass::Cancelled),
                        None,
                    );
                    return;
                }
                let Some(new_length) = text.len().checked_add(delta.len()) else {
                    let _ = write_api_error(stream, &ApiError::Internal);
                    tracker.finish(
                        backend,
                        RequestObservationStatus::Failed,
                        None,
                        Some(ServiceErrorClass::Internal),
                        None,
                    );
                    return;
                };
                if new_length > maximum_bytes {
                    let _ = write_api_error(stream, &ApiError::Internal);
                    tracker.finish(
                        backend,
                        RequestObservationStatus::Failed,
                        None,
                        Some(ServiceErrorClass::Internal),
                        None,
                    );
                    return;
                }
                if text.try_reserve(delta.len()).is_err() {
                    let _ = write_api_error(stream, &ApiError::Internal);
                    tracker.finish(
                        backend,
                        RequestObservationStatus::Failed,
                        None,
                        Some(ServiceErrorClass::Internal),
                        None,
                    );
                    return;
                }
                text.push_str(&delta);
            }
            Ok(GenerationEvent::Finished { reason, usage }) => {
                if matches!(reason, FinishReason::Stop | FinishReason::Length)
                    && tokens.validate_usage(usage).is_err()
                {
                    let _ = write_api_error(stream, &ApiError::Internal);
                    tracker.finish(
                        backend,
                        RequestObservationStatus::Failed,
                        Some(reason),
                        Some(ServiceErrorClass::Internal),
                        None,
                    );
                    return;
                }
                let response =
                    match CompletionResponse::new(submitted.metadata(), text, reason, usage) {
                        Ok(mut response) => {
                            tokens.attach(&mut response);
                            let body = if delivery.chat {
                                serde_json::to_value(&response).and_then(|mut value| {
                                    chat_response(&mut value, delivery.tool_style);
                                    serde_json::to_vec(&value)
                                })
                            } else {
                                serde_json::to_vec(&response)
                            };
                            match body {
                                Ok(body)
                                    if !delivery.include_token_ids
                                        || body.len() <= maximum_bytes =>
                                {
                                    write_response(stream, 200, JSON_CONTENT_TYPE, &body)
                                }
                                _ => {
                                    let _ = write_api_error(stream, &ApiError::Internal);
                                    tracker.finish(
                                        backend,
                                        RequestObservationStatus::Failed,
                                        Some(reason),
                                        Some(ServiceErrorClass::Internal),
                                        None,
                                    );
                                    return;
                                }
                            }
                        }
                        Err(_) => write_api_error(
                            stream,
                            &match reason {
                                FinishReason::Cancelled => ApiError::Cancelled,
                                FinishReason::Error | FinishReason::Stop | FinishReason::Length => {
                                    ApiError::Internal
                                }
                            },
                        ),
                    };
                if response.is_ok() {
                    submitted.disarm();
                }
                let delivered = response.is_ok();
                tracker.finish(
                    backend,
                    if delivered {
                        match reason {
                            FinishReason::Stop | FinishReason::Length => {
                                RequestObservationStatus::Completed
                            }
                            FinishReason::Cancelled | FinishReason::Error => {
                                RequestObservationStatus::Failed
                            }
                        }
                    } else {
                        RequestObservationStatus::ClientDisconnected
                    },
                    Some(reason),
                    match reason {
                        FinishReason::Cancelled => Some(ServiceErrorClass::Cancelled),
                        FinishReason::Error => Some(ServiceErrorClass::Internal),
                        FinishReason::Stop | FinishReason::Length => None,
                    },
                    Some(usage.completion_tokens()),
                );
                return;
            }
            Ok(GenerationEvent::Failed { class }) => {
                let delivered = write_api_error(stream, &ApiError::from(class)).is_ok();
                if delivered {
                    submitted.disarm();
                }
                tracker.finish(
                    backend,
                    if delivered {
                        RequestObservationStatus::Failed
                    } else {
                        RequestObservationStatus::ClientDisconnected
                    },
                    None,
                    Some(class),
                    None,
                );
                return;
            }
            Err(RecvTimeoutError::Timeout) => {
                if client_disconnected(stream) {
                    tracker.finish(
                        backend,
                        RequestObservationStatus::ClientDisconnected,
                        None,
                        Some(ServiceErrorClass::Cancelled),
                        None,
                    );
                    return;
                }
            }
            Err(RecvTimeoutError::Disconnected) => {
                let _ = write_api_error(stream, &ApiError::Internal);
                tracker.finish(
                    backend,
                    RequestObservationStatus::Failed,
                    None,
                    Some(ServiceErrorClass::Internal),
                    None,
                );
                return;
            }
        }
    }
}

fn event_wait(stopping: &AtomicBool, deadline: Instant) -> Option<Duration> {
    if stopping.load(Ordering::Acquire) {
        return None;
    }
    let remaining = deadline.checked_duration_since(Instant::now())?;
    if remaining.is_zero() {
        None
    } else {
        Some(remaining.min(EVENT_POLL_INTERVAL))
    }
}

fn write_json<T: Serialize>(stream: &mut TcpStream, status: u16, value: &T) -> io::Result<()> {
    let body = serde_json::to_vec(value).map_err(|_| io::Error::other("JSON encoding failed"))?;
    write_response(stream, status, JSON_CONTENT_TYPE, &body)
}

fn write_api_error(stream: &mut TcpStream, error: &ApiError) -> io::Result<()> {
    write_json(stream, error.status_code(), &error.response())
}

fn write_public_error(
    stream: &mut TcpStream,
    status: u16,
    code: &str,
    message: &str,
    parameter: Option<&str>,
) -> io::Result<()> {
    write_json(
        stream,
        status,
        &ErrorResponse {
            error: ErrorObject {
                message: message.to_owned(),
                kind: if status < 500 {
                    "invalid_request_error".to_owned()
                } else {
                    "server_error".to_owned()
                },
                param: parameter.map(str::to_owned),
                code: code.to_owned(),
            },
        },
    )
}

fn write_http_read_error(stream: &mut TcpStream, error: &HttpReadError) -> io::Result<()> {
    let status = match error {
        HttpReadError::Io(source)
            if matches!(
                source.kind(),
                io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
            ) =>
        {
            408
        }
        _ => error.status_code(),
    };
    let (code, message) = match status {
        405 => ("method_not_allowed", "the HTTP method is not supported"),
        408 => ("request_timeout", "request framing timed out"),
        411 => ("length_required", "Content-Length is required"),
        413 => ("request_too_large", "request body exceeds the server limit"),
        415 => (
            "unsupported_media_type",
            "Content-Type must be application/json",
        ),
        431 => (
            "headers_too_large",
            "request headers exceed the server limit",
        ),
        501 => (
            "unsupported_framing",
            "request transfer framing is unsupported",
        ),
        500 => ("internal_error", "the server encountered an internal error"),
        _ => ("malformed_request", "request framing is malformed"),
    };
    write_public_error(stream, status, code, message, None)
}

fn is_peer_gone(error: &HttpReadError) -> bool {
    match error {
        HttpReadError::UnexpectedEof { .. } => true,
        HttpReadError::Io(source) => matches!(
            source.kind(),
            io::ErrorKind::BrokenPipe
                | io::ErrorKind::ConnectionAborted
                | io::ErrorKind::ConnectionReset
                | io::ErrorKind::UnexpectedEof
        ),
        _ => false,
    }
}

fn client_disconnected(stream: &TcpStream) -> bool {
    let mut byte = [0_u8; 1];
    match stream.peek(&mut byte) {
        Ok(0) => true,
        Ok(_) => false,
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut | io::ErrorKind::Interrupted
            ) =>
        {
            false
        }
        Err(_) => true,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{Shutdown, SocketAddr, TcpStream};
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::{Duration, Instant};

    use riley_scheduler::{SchedulerGauges, metrics::SchedulerMetrics};
    use serde_json::{Value, json};

    use super::{
        BackendStatus, C02ShutdownEvidence, CompletionBackend, EngineMetricsSnapshot,
        ObservationBuffer, OperationalMetricsSnapshot, RequestCancellation, RequestObservation,
        RequestObservationStatus, ServerConfig, ServerShutdownError, SubmittedRequest,
        c02_capture_metrics_json_bytes, start_server, start_server_with_c02_metrics,
        start_server_with_chat, start_server_with_runtime_config,
    };
    use crate::chat::ChatTemplate;
    use crate::domain::{
        FinishReason, GenerationEvent, GenerationRequest, ModelMetadata, RequestLimits,
        RequestMetadata, ServiceErrorClass, TokenUsage,
    };
    use crate::engine::{
        C02AllocationMetrics, C02CaptureMetrics, C02KvBlockMetrics, C02QuiescenceMetrics,
        C02RequestStateMetrics, ENGINE_BATCH_SHAPE_BUCKET_CAPACITY, EngineBatchShapeBucketMetrics,
        EngineBatchShapeMetricsSnapshot, EngineBatchShapeObservation,
    };

    const TEST_TIMEOUT: Duration = Duration::from_secs(3);

    enum Script {
        Complete(Vec<String>),
        /// Explicit source events; never infer model identities from text.
        Events(Vec<GenerationEvent>),
        CountedEvents(Vec<GenerationEvent>, Arc<AtomicUsize>),
        EmptyTokenThenWaitForCancellation,
        WaitForCancellation,
        CancelOnShutdown,
        FloodUntilDisconnected,
        Reject(ServiceErrorClass),
    }

    struct TestCancellation {
        cancelled: AtomicBool,
        cancellation_count: Arc<AtomicUsize>,
    }

    impl TestCancellation {
        fn new(cancellation_count: Arc<AtomicUsize>) -> Self {
            Self {
                cancelled: AtomicBool::new(false),
                cancellation_count,
            }
        }

        fn is_cancelled(&self) -> bool {
            self.cancelled.load(Ordering::Acquire)
        }
    }

    impl RequestCancellation for TestCancellation {
        fn cancel(&self) {
            if !self.cancelled.swap(true, Ordering::AcqRel) {
                self.cancellation_count.fetch_add(1, Ordering::AcqRel);
            }
        }
    }

    struct TestBackend {
        model: ModelMetadata,
        scripts: Mutex<VecDeque<Script>>,
        ready: AtomicBool,
        accepting: AtomicBool,
        active: Arc<AtomicUsize>,
        waiting: AtomicUsize,
        next_id: AtomicU64,
        cancellation_count: Arc<AtomicUsize>,
        shutdown_signal: Arc<AtomicBool>,
        shutdown_called: AtomicBool,
        final_metrics_available: AtomicBool,
        final_c02_metrics_available: AtomicBool,
        shutdown_delay: Mutex<Option<Duration>>,
        engine_metrics: Mutex<EngineMetricsSnapshot>,
        c02_metrics: Mutex<C02CaptureMetrics>,
        submitted: Mutex<Vec<GenerationRequest>>,
    }

    impl TestBackend {
        fn new(scripts: impl IntoIterator<Item = Script>) -> Arc<Self> {
            Arc::new(Self {
                model: ModelMetadata {
                    model_id: "fixture-model".to_owned(),
                    created_unix_seconds: 42,
                    owned_by: "riley-tests".to_owned(),
                    context_window_tokens: 4_096,
                    max_output_tokens: 1_024,
                },
                scripts: Mutex::new(scripts.into_iter().collect()),
                ready: AtomicBool::new(true),
                accepting: AtomicBool::new(true),
                active: Arc::new(AtomicUsize::new(0)),
                waiting: AtomicUsize::new(0),
                next_id: AtomicU64::new(1),
                cancellation_count: Arc::new(AtomicUsize::new(0)),
                shutdown_signal: Arc::new(AtomicBool::new(false)),
                shutdown_called: AtomicBool::new(false),
                final_metrics_available: AtomicBool::new(true),
                final_c02_metrics_available: AtomicBool::new(true),
                shutdown_delay: Mutex::new(None),
                engine_metrics: Mutex::new(EngineMetricsSnapshot::default()),
                c02_metrics: Mutex::new(C02CaptureMetrics::default()),
                submitted: Mutex::new(Vec::new()),
            })
        }

        fn record_submission(&self, request: GenerationRequest) {
            self.submitted
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(request);
        }

        fn cancellations(&self) -> usize {
            self.cancellation_count.load(Ordering::Acquire)
        }

        fn delay_shutdown_by(&self, delay: Duration) {
            *self
                .shutdown_delay
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(delay);
        }

        fn set_engine_metrics(&self, snapshot: &EngineMetricsSnapshot) {
            *self
                .engine_metrics
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = *snapshot;
        }

        fn set_c02_metrics(&self, snapshot: C02CaptureMetrics) {
            *self
                .c02_metrics
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = snapshot;
        }
    }

    impl CompletionBackend for TestBackend {
        fn model_metadata(&self) -> ModelMetadata {
            self.model.clone()
        }

        fn status(&self) -> BackendStatus {
            BackendStatus {
                ready: self.ready.load(Ordering::Acquire),
                accepting: self.accepting.load(Ordering::Acquire),
                active_requests: self.active.load(Ordering::Acquire),
                waiting_requests: self.waiting.load(Ordering::Acquire),
            }
        }

        fn metrics_snapshot(&self) -> Result<EngineMetricsSnapshot, ServiceErrorClass> {
            Ok(*self
                .engine_metrics
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner))
        }

        fn final_metrics_snapshot(&self) -> Option<EngineMetricsSnapshot> {
            self.final_metrics_available
                .load(Ordering::Acquire)
                .then(|| {
                    *self
                        .engine_metrics
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                })
        }

        fn c02_metrics_snapshot(&self) -> Result<C02CaptureMetrics, ServiceErrorClass> {
            self.final_c02_metrics_available
                .load(Ordering::Acquire)
                .then(|| {
                    *self
                        .c02_metrics
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                })
                .ok_or(ServiceErrorClass::Internal)
        }

        fn final_c02_metrics_snapshot(&self) -> Option<C02CaptureMetrics> {
            self.final_c02_metrics_available
                .load(Ordering::Acquire)
                .then(|| {
                    *self
                        .c02_metrics
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                })
        }

        fn submit(
            &self,
            request: GenerationRequest,
        ) -> Result<SubmittedRequest, ServiceErrorClass> {
            self.record_submission(request);
            let script = self
                .scripts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .pop_front()
                .unwrap_or_else(|| Script::Complete(vec!["default".to_owned()]));
            if let Script::Reject(class) = script {
                return Err(class);
            }
            if !self.accepting.load(Ordering::Acquire) {
                return Err(ServiceErrorClass::ShuttingDown);
            }

            let id = self.next_id.fetch_add(1, Ordering::AcqRel);
            let metadata = RequestMetadata::new(format!("cmpl-{id}"), &self.model.model_id, 42)
                .expect("fixture metadata");
            let (sender, receiver) = std::sync::mpsc::sync_channel(2);
            let cancellation =
                Arc::new(TestCancellation::new(Arc::clone(&self.cancellation_count)));
            let worker_cancellation = Arc::clone(&cancellation);
            let active = Arc::clone(&self.active);
            let shutdown_signal = Arc::clone(&self.shutdown_signal);
            active.fetch_add(1, Ordering::AcqRel);
            thread::spawn(move || {
                match script {
                    Script::CountedEvents(events, delivered) => {
                        for event in events {
                            if sender.send(event).is_err() {
                                break;
                            }
                            delivered.fetch_add(1, Ordering::AcqRel);
                        }
                    }
                    Script::Events(events) => {
                        for event in events {
                            if sender.send(event).is_err() {
                                break;
                            }
                        }
                    }
                    Script::EmptyTokenThenWaitForCancellation => {
                        let _ = sender.send(GenerationEvent::CommittedToken {
                            text: String::new(),
                            token_id: 17,
                            generated_index: 0,
                            prompt_token_ids: Some(vec![1, 2]),
                            logprob: None,
                        });
                        while !worker_cancellation.is_cancelled() {
                            thread::sleep(Duration::from_millis(2));
                        }
                    }
                    Script::Complete(deltas) => {
                        let completion_tokens =
                            u64::try_from(deltas.len()).expect("test token count fits u64");
                        for text in deltas {
                            if sender.send(GenerationEvent::TokenDelta { text }).is_err() {
                                active.fetch_sub(1, Ordering::AcqRel);
                                return;
                            }
                        }
                        let usage = TokenUsage::new(2, completion_tokens).expect("fixture usage");
                        let _ = sender.send(GenerationEvent::Finished {
                            reason: FinishReason::Stop,
                            usage,
                        });
                    }
                    Script::WaitForCancellation => {
                        while !worker_cancellation.is_cancelled() {
                            thread::sleep(Duration::from_millis(2));
                        }
                    }
                    Script::CancelOnShutdown => {
                        while !shutdown_signal.load(Ordering::Acquire) {
                            thread::sleep(Duration::from_millis(2));
                        }
                        let usage = TokenUsage::new(2, 0).expect("fixture usage");
                        let _ = sender.send(GenerationEvent::Finished {
                            reason: FinishReason::Cancelled,
                            usage,
                        });
                    }
                    Script::FloodUntilDisconnected => {
                        let text = "x".repeat(4 * 1_024);
                        while !worker_cancellation.is_cancelled() {
                            if sender
                                .send(GenerationEvent::TokenDelta { text: text.clone() })
                                .is_err()
                            {
                                break;
                            }
                        }
                    }
                    Script::Reject(_) => unreachable!("rejections return before worker spawn"),
                }
                active.fetch_sub(1, Ordering::AcqRel);
            });
            let cancellation: Arc<dyn RequestCancellation> = cancellation;
            Ok(SubmittedRequest::new(metadata, receiver, cancellation))
        }

        fn begin_shutdown(&self) {
            self.accepting.store(false, Ordering::Release);
            self.shutdown_signal.store(true, Ordering::Release);
        }

        fn shutdown(&self, deadline: Instant) -> Result<(), ServiceErrorClass> {
            self.shutdown_called.store(true, Ordering::Release);
            if let Some(delay) = *self
                .shutdown_delay
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
            {
                thread::sleep(delay);
                return Ok(());
            }
            while self.active.load(Ordering::Acquire) != 0 {
                if Instant::now() >= deadline {
                    return Err(ServiceErrorClass::Timeout);
                }
                thread::sleep(Duration::from_millis(2));
            }
            self.ready.store(false, Ordering::Release);
            Ok(())
        }
    }

    #[test]
    fn bearer_tokens_are_compared_exactly() {
        assert!(super::authorized(None, None));
        assert!(super::authorized(Some("key"), Some("Bearer key")));
        assert!(!super::authorized(Some("key"), None));
        assert!(!super::authorized(Some("key"), Some("key")));
        assert!(!super::authorized(Some("key"), Some("Bearer kex")));
        assert!(!super::authorized(Some("key"), Some("Bearer keys")));
    }

    fn test_config() -> ServerConfig {
        ServerConfig {
            api_key: None,
            bind_address: SocketAddr::from(([127, 0, 0, 1], 0)),
            worker_threads: 4,
            connection_queue_capacity: 32,
            read_timeout: Duration::from_millis(500),
            framing_timeout: Duration::from_secs(1),
            write_timeout: Duration::from_millis(500),
            request_timeout: Duration::from_secs(2),
            shutdown_grace: Duration::from_secs(2),
            http_limits: crate::http::HttpLimits::default(),
            request_limits: RequestLimits {
                max_prompt_bytes: 1_024,
                max_output_tokens: 64,
                ..RequestLimits::default()
            },
            maximum_non_streaming_bytes: 1_024 * 1_024,
            observation_capacity: 64,
        }
    }

    fn post_body(body: &[u8]) -> Vec<u8> {
        post_body_to("/v1/completions", body)
    }

    fn post_body_to(path: &str, body: &[u8]) -> Vec<u8> {
        let mut request = format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            body.len()
        )
        .into_bytes();
        request.extend_from_slice(body);
        request
    }

    fn send_request(address: SocketAddr, request: &[u8]) -> Vec<u8> {
        let mut stream = TcpStream::connect(address).expect("connect loopback server");
        stream
            .set_read_timeout(Some(TEST_TIMEOUT))
            .expect("set client timeout");
        stream.write_all(request).expect("write request");
        let mut response = Vec::new();
        stream.read_to_end(&mut response).expect("read response");
        response
    }

    fn committed_fixture() -> Vec<GenerationEvent> {
        vec![
            GenerationEvent::CommittedToken {
                text: String::new(),
                token_id: 17,
                generated_index: 0,
                prompt_token_ids: Some(vec![1, 2]),
                logprob: None,
            },
            GenerationEvent::CommittedToken {
                text: "가".to_owned(),
                token_id: 18,
                generated_index: 1,
                prompt_token_ids: None,
                logprob: None,
            },
            GenerationEvent::Finished {
                reason: FinishReason::Length,
                usage: TokenUsage::new(2, 2).expect("fixture usage"),
            },
        ]
    }

    fn token_request(streaming: bool) -> Vec<u8> {
        let mut body = json!({"model":"fixture-model", "prompt":"hello", "max_tokens":2,
            "stream":streaming, "return_token_ids":true});
        if streaming {
            body["stream_options"] = json!({"include_usage":true});
        }
        post_body(&serde_json::to_vec(&body).expect("request JSON"))
    }

    #[test]
    fn committed_tokens_and_usage_survive_concurrent_http_delivery() {
        for streaming in [false, true] {
            let backend: Arc<dyn CompletionBackend> =
                TestBackend::new((0..4).map(|_| Script::Events(committed_fixture())));
            let server = start_server(test_config(), backend).expect("token server");
            let address = server.local_address();
            let clients: Vec<_> = (0..4)
                .map(|_| thread::spawn(move || send_request(address, &token_request(streaming))))
                .collect();
            let mut ids = std::collections::BTreeSet::new();
            for client in clients {
                let response = client.join().expect("client");
                assert_eq!(response_status(&response), 200);
                if streaming {
                    let body = std::str::from_utf8(response_body(&response)).expect("SSE UTF-8");
                    let frames: Vec<Value> = body
                        .lines()
                        .filter_map(|line| line.strip_prefix("data: "))
                        .filter(|data| *data != "[DONE]")
                        .map(|data| serde_json::from_str(data).expect("SSE JSON"))
                        .collect();
                    assert_eq!(frames.len(), 4);
                    assert_eq!(frames[0]["choices"][0]["text"], "");
                    assert_eq!(frames[0]["choices"][0]["token_ids"], json!([17]));
                    assert_eq!(frames[0]["choices"][0]["prompt_token_ids"], json!([1, 2]));
                    assert_eq!(frames[1]["choices"][0]["text"], "가");
                    assert_eq!(frames[1]["choices"][0]["token_ids"], json!([18]));
                    assert!(frames[1]["choices"][0].get("prompt_token_ids").is_none());
                    assert_eq!(frames[2]["choices"][0]["finish_reason"], "length");
                    assert_eq!(frames[3]["choices"], json!([]));
                    assert_eq!(frames[3]["usage"]["completion_tokens"], 2);
                    assert_eq!(body.matches("data: [DONE]").count(), 1);
                    assert!(ids.insert(frames[0]["id"].as_str().expect("id").to_owned()));
                    assert!(frames.iter().all(|frame| frame["id"] == frames[0]["id"]));
                } else {
                    let body: Value =
                        serde_json::from_slice(response_body(&response)).expect("completion JSON");
                    assert_eq!(body["choices"][0]["text"], "가");
                    assert_eq!(body["choices"][0]["token_ids"], json!([17, 18]));
                    assert_eq!(body["choices"][0]["prompt_token_ids"], json!([1, 2]));
                    assert_eq!(body["usage"]["completion_tokens"], 2);
                    assert!(ids.insert(body["id"].as_str().expect("id").to_owned()));
                }
            }
            server.shutdown().expect("token server shutdown");
        }
    }

    #[test]
    fn missing_token_metadata_fails_before_first_payload_and_bad_usage_cannot_finish() {
        let missing = vec![GenerationEvent::CommittedToken {
            text: "must not publish".to_owned(),
            token_id: 9999,
            generated_index: 0,
            prompt_token_ids: None,
            logprob: None,
        }];
        let mut bad_usage = committed_fixture();
        *bad_usage.last_mut().expect("terminal") = GenerationEvent::Finished {
            reason: FinishReason::Length,
            usage: TokenUsage::new(2, 1).expect("wrong usage"),
        };
        for events in [
            missing,
            bad_usage,
            vec![GenerationEvent::TokenDelta {
                text: "must not publish".to_owned(),
            }],
        ] {
            for streaming in [false, true] {
                let backend: Arc<dyn CompletionBackend> =
                    TestBackend::new([Script::Events(events.clone())]);
                let server = start_server(test_config(), backend).expect("malformed token server");
                let response = send_request(server.local_address(), &token_request(streaming));
                let body = std::str::from_utf8(response_body(&response)).expect("error UTF-8");
                assert!(body.contains("internal_error"));
                assert!(!body.contains("must not publish"));
                assert!(!body.contains("9999"));
                assert!(!body.contains("\"finish_reason\":\"length\""));
                assert!(!body.contains("\"usage\""));
                assert_eq!(
                    response_status(&response),
                    if streaming { 200 } else { 500 }
                );
                server.shutdown().expect("malformed server shutdown");
            }
        }
    }

    #[test]
    fn cancellation_after_invisible_token_emits_no_success_usage() {
        let mut events = committed_fixture();
        events.truncate(1);
        events.push(GenerationEvent::Finished {
            reason: FinishReason::Cancelled,
            usage: TokenUsage::new(2, 1).expect("cancelled usage"),
        });
        let backend: Arc<dyn CompletionBackend> = TestBackend::new([Script::Events(events)]);
        let server = start_server(test_config(), backend).expect("cancelled token server");
        let response = send_request(server.local_address(), &token_request(true));
        let body = std::str::from_utf8(response_body(&response)).expect("SSE UTF-8");
        assert!(body.contains("\"token_ids\":[17]"));
        assert!(body.contains("cancelled"));
        assert!(!body.contains("\"usage\""));
        assert_eq!(body.matches("data: [DONE]").count(), 1);
        server.shutdown().expect("cancelled server shutdown");
    }

    #[test]
    fn disconnect_after_invisible_token_cancels_source() {
        let backend = TestBackend::new([Script::EmptyTokenThenWaitForCancellation]);
        let backend_trait: Arc<dyn CompletionBackend> = backend.clone();
        let server = start_server(test_config(), backend_trait).expect("disconnect token server");
        let mut client = TcpStream::connect(server.local_address()).expect("connect");
        client
            .set_read_timeout(Some(TEST_TIMEOUT))
            .expect("timeout");
        client.write_all(&token_request(true)).expect("request");
        let mut received = Vec::new();
        let mut buffer = [0_u8; 512];
        while !String::from_utf8_lossy(&received).contains("\"token_ids\":[17]") {
            let count = client.read(&mut buffer).expect("first token frame");
            assert!(count > 0);
            received.extend_from_slice(&buffer[..count]);
        }
        drop(client);
        wait_until(|| backend.cancellation_count.load(Ordering::Acquire) == 1);
        server.shutdown().expect("disconnect token shutdown");
    }

    #[test]
    fn opt_in_nonstream_response_counts_serialized_token_bytes() {
        let backend: Arc<dyn CompletionBackend> =
            TestBackend::new([Script::Events(committed_fixture())]);
        let mut config = test_config();
        config.maximum_non_streaming_bytes = 32;
        let server = start_server(config, backend).expect("bounded token server");
        let response = send_request(server.local_address(), &token_request(false));
        assert_eq!(response_status(&response), 500);
        server.shutdown().expect("bounded token shutdown");
    }

    #[test]
    fn nonstream_disconnect_probe_cadence_counts_invisible_tokens() {
        let delivered = Arc::new(AtomicUsize::new(0));
        let events = (0..32)
            .map(|index| GenerationEvent::CommittedToken {
                text: String::new(),
                token_id: 17,
                generated_index: index,
                prompt_token_ids: (index == 0).then(|| vec![1, 2]),
                logprob: None,
            })
            .collect();
        let backend = TestBackend::new([Script::CountedEvents(events, Arc::clone(&delivered))]);
        let backend_trait: Arc<dyn CompletionBackend> = backend.clone();
        let server = start_server(test_config(), backend_trait).expect("probe cadence server");
        let mut client = TcpStream::connect(server.local_address()).expect("connect");
        let request = post_body(br#"{"model":"fixture-model","prompt":"hello","max_tokens":32,"return_token_ids":true}"#);
        client.write_all(&request).expect("request");
        client
            .shutdown(Shutdown::Write)
            .expect("make peer EOF observable by peek");
        wait_until(|| backend.cancellations() == 1 && backend.active.load(Ordering::Acquire) == 0);
        // A probe after the first invisible token permits at most 3 sends
        // through the bounded channel. Correct polling consumes 16 events;
        // at most two more can already be buffered before cancellation.
        assert!((16..=18).contains(&delivered.load(Ordering::Acquire)));
        server.shutdown().expect("probe cadence shutdown");
    }

    /// CPU-only transport diagnostic. Keep this opt-in: wall-clock results are
    /// evidence for a matched before/after run, never a timing assertion in CI.
    #[test]
    #[ignore = "prints loopback transport latency; run alone in release mode"]
    fn loopback_transport_timing() {
        const WARMUP: usize = 20;
        const SAMPLES: usize = 200;
        let backend = TestBackend::new([]);
        let backend_trait: Arc<dyn CompletionBackend> = backend;
        let server = start_server(test_config(), backend_trait).expect("start timing server");
        let streaming_request =
            post_body(br#"{"model":"fixture-model","prompt":"transport timing","stream":true}"#);
        for (workload, request) in [
            (
                "healthz",
                &b"GET /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n"[..],
            ),
            ("completion_sse", streaming_request.as_slice()),
        ] {
            for _ in 0..WARMUP {
                assert_eq!(
                    response_status(&send_request(server.local_address(), request)),
                    200
                );
            }
            let mut elapsed_us = Vec::with_capacity(SAMPLES);
            for _ in 0..SAMPLES {
                let started = Instant::now();
                let response = send_request(server.local_address(), request);
                elapsed_us.push(started.elapsed().as_secs_f64() * 1_000_000.0);
                assert_eq!(response_status(&response), 200);
                if workload == "completion_sse" {
                    assert!(response.ends_with(b"data: [DONE]\n\n"));
                }
            }
            let mean_us = elapsed_us.iter().sum::<f64>()
                / f64::from(u32::try_from(SAMPLES).expect("sample count fits u32"));
            elapsed_us.sort_by(f64::total_cmp);
            println!(
                "{}",
                json!({
                    "diagnostic": "loopback_transport_timing_v1",
                    "workload": workload,
                    "warmup": WARMUP,
                    "samples": SAMPLES,
                    "concurrency": 1,
                    "connections_per_request": 1,
                    "mean_us": mean_us,
                    "p50_us": elapsed_us[SAMPLES / 2 - 1],
                    "p95_us": elapsed_us[SAMPLES * 95 / 100 - 1],
                    "p99_us": elapsed_us[SAMPLES * 99 / 100 - 1],
                    "sorted_elapsed_us": elapsed_us,
                })
            );
        }
        server.shutdown().expect("shutdown timing server");
    }

    fn response_status(response: &[u8]) -> u16 {
        let head_end = response
            .windows(4)
            .position(|bytes| bytes == b"\r\n\r\n")
            .expect("response head terminator");
        let head = std::str::from_utf8(&response[..head_end]).expect("ASCII response head");
        head.split_ascii_whitespace()
            .nth(1)
            .expect("response status")
            .parse()
            .expect("numeric response status")
    }

    fn response_body(response: &[u8]) -> &[u8] {
        let head_end = response
            .windows(4)
            .position(|bytes| bytes == b"\r\n\r\n")
            .expect("response head terminator");
        &response[head_end + 4..]
    }

    fn response_content_length(response: &[u8]) -> usize {
        let head_end = response
            .windows(4)
            .position(|bytes| bytes == b"\r\n\r\n")
            .expect("response head terminator");
        let head = std::str::from_utf8(&response[..head_end]).expect("ASCII response head");
        head.lines()
            .find_map(|line| {
                line.split_once(':').and_then(|(name, value)| {
                    name.eq_ignore_ascii_case("content-length").then(|| {
                        value
                            .trim()
                            .parse::<usize>()
                            .expect("numeric content length")
                    })
                })
            })
            .expect("content-length header")
    }

    #[track_caller]
    fn wait_until(mut predicate: impl FnMut() -> bool) {
        let deadline = Instant::now() + TEST_TIMEOUT;
        while !predicate() {
            assert!(Instant::now() < deadline, "condition timed out");
            thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn observation_buffer_evicts_oldest_metadata_as_one_consistent_state() {
        let buffer = ObservationBuffer::try_new(1).expect("allocate observation buffer");
        for request_id in ["cmpl-old", "cmpl-new"] {
            buffer.record(RequestObservation {
                request_id: request_id.to_owned(),
                model_id: "fixture-model".to_owned(),
                queue_wait: Duration::ZERO,
                time_to_first_token: None,
                tokens_generated: 0,
                finish_reason: None,
                status: RequestObservationStatus::Failed,
                error_class: Some(ServiceErrorClass::Internal),
                active_requests: 0,
                waiting_requests: 0,
            });
        }
        let snapshot = buffer.snapshot();
        assert_eq!(snapshot.dropped_observations, 1);
        assert_eq!(snapshot.observations.len(), 1);
        assert_eq!(snapshot.observations[0].request_id, "cmpl-new");
    }

    #[test]
    fn streaming_and_non_streaming_text_match_and_are_observed() {
        let backend = TestBackend::new([
            Script::Complete(vec!["hello".to_owned(), " world".to_owned()]),
            Script::Complete(vec!["hello".to_owned(), " world".to_owned()]),
        ]);
        let backend_trait: Arc<dyn CompletionBackend> = backend.clone();
        let server = start_server(test_config(), backend_trait).expect("start server");

        let non_stream = serde_json::to_vec(&json!({
            "model": "fixture-model",
            "prompt": "test",
            "stream": false
        }))
        .expect("encode request");
        let response = send_request(server.local_address(), &post_body(&non_stream));
        assert_eq!(response_status(&response), 200);
        let json: Value =
            serde_json::from_slice(response_body(&response)).expect("completion JSON");
        assert_eq!(json["choices"][0]["text"], "hello world");

        let stream = serde_json::to_vec(&json!({
            "model": "fixture-model",
            "prompt": "test",
            "stream": true
        }))
        .expect("encode request");
        let response = send_request(server.local_address(), &post_body(&stream));
        assert_eq!(response_status(&response), 200);
        let body = std::str::from_utf8(response_body(&response)).expect("UTF-8 SSE");
        assert!(body.ends_with("data: [DONE]\n\n"));
        let streamed_text: String = body
            .split("\n\n")
            .filter_map(|frame| frame.strip_prefix("data: "))
            .filter(|data| *data != "[DONE]")
            .filter_map(|data| serde_json::from_str::<Value>(data).ok())
            .filter_map(|value| value["choices"][0]["text"].as_str().map(str::to_owned))
            .collect();
        assert_eq!(streamed_text, json["choices"][0]["text"]);

        let snapshot = server.observations();
        assert_eq!(snapshot.observations.len(), 2);
        assert_eq!(snapshot.dropped_observations, 0);
        for observation in snapshot.observations {
            assert_eq!(observation.model_id, "fixture-model");
            assert!(observation.request_id.starts_with("cmpl-"));
            assert!(observation.time_to_first_token.is_some());
            assert_eq!(observation.tokens_generated, 2);
            assert_eq!(observation.finish_reason, Some(FinishReason::Stop));
            assert_eq!(observation.status, RequestObservationStatus::Completed);
            assert_eq!(observation.error_class, None);
        }
        let snapshot = server.shutdown_with_metrics().expect("final metrics");
        assert_eq!(snapshot.http_worker_queue.dequeued_connections, 2);
        assert!(snapshot.http_worker_queue.wait_ns_total >= snapshot.http_worker_queue.wait_ns_max);
        assert_eq!(
            snapshot,
            OperationalMetricsSnapshot {
                http_worker_queue: snapshot.http_worker_queue,
                ..OperationalMetricsSnapshot::default()
            }
        );
    }

    #[test]
    fn disconnected_chat_preview_is_cancelled_before_first_token_and_final_still_serves() {
        let backend = TestBackend::new([
            Script::WaitForCancellation,
            Script::Complete(vec!["final answer".to_owned()]),
        ]);
        let template = ChatTemplate::compile(&riley_model::ChatTemplateSource {
            template: "{{ messages[0].content }}".to_owned(),
            bos_token: None,
            eos_token: None,
        })
        .expect("preview template");
        let server = start_server_with_chat(
            test_config(),
            backend.clone(),
            None,
            false,
            Some(Arc::new(template)),
        )
        .expect("server");
        let body = |content: &str, limit: usize| {
            post_body_to(
                "/v1/chat/completions",
                &serde_json::to_vec(&json!({
                    "model":"fixture-model","messages":[{"role":"user","content":content}],
                    "tool_choice":"none","stream":true,"max_tokens":limit
                }))
                .unwrap(),
            )
        };
        let mut preview = TcpStream::connect(server.local_address()).unwrap();
        preview.write_all(&body("known history", 1)).unwrap();
        wait_until(|| backend.active.load(Ordering::Acquire) == 1);
        preview.shutdown(Shutdown::Both).unwrap();
        drop(preview);
        let response = send_request(
            server.local_address(),
            &body("known history and tool result", 8),
        );
        assert_eq!(response_status(&response), 200);
        assert!(String::from_utf8_lossy(&response).contains("final answer"));
        assert!(String::from_utf8_lossy(&response).contains("[DONE]"));
        wait_until(|| backend.cancellations() == 1 && backend.active.load(Ordering::Acquire) == 0);
        server.shutdown().unwrap();
    }

    #[test]
    fn chat_completions_render_the_template_and_answer_in_chat_shape() {
        let backend = TestBackend::new([
            Script::Complete(vec!["Par".to_owned(), "is".to_owned()]),
            Script::Complete(vec!["Par".to_owned(), "is".to_owned()]),
        ]);
        let backend_trait: Arc<dyn CompletionBackend> = backend.clone();
        let template = ChatTemplate::compile(&riley_model::ChatTemplateSource {
            template: "{{ bos_token }}{% for m in messages %}<{{ m.role }}>{{ m.content }}\n\
{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}"
                .to_owned(),
            bos_token: Some("<s>".to_owned()),
            eos_token: None,
        })
        .expect("compile template");
        let server = start_server_with_chat(
            test_config(),
            backend_trait,
            None,
            false,
            Some(Arc::new(template)),
        )
        .expect("start server");
        let request = |stream: bool| {
            serde_json::to_vec(&json!({
                "model": "fixture-model",
                "messages": [{"role": "user", "content": "Capital of France?"}],
                "stream": stream,
                "riley_assistant_prefix": stream.then_some("The capital is ")
            }))
            .expect("encode request")
        };

        let response = send_request(
            server.local_address(),
            &post_body_to("/v1/chat/completions", &request(false)),
        );
        assert_eq!(response_status(&response), 200);
        let json: Value = serde_json::from_slice(response_body(&response)).expect("chat JSON");
        assert_eq!(json["object"], "chat.completion");
        assert_eq!(
            json["choices"][0]["message"],
            json!({"role": "assistant", "content": "Paris"})
        );
        assert_eq!(json["choices"][0]["finish_reason"], "stop");

        let response = send_request(
            server.local_address(),
            &post_body_to("/v1/chat/completions", &request(true)),
        );
        assert_eq!(response_status(&response), 200);
        let body = std::str::from_utf8(response_body(&response)).expect("UTF-8 SSE");
        assert!(body.ends_with("data: [DONE]\n\n"));
        let chunks: Vec<Value> = body
            .split("\n\n")
            .filter_map(|frame| frame.strip_prefix("data: "))
            .filter(|data| *data != "[DONE]")
            .map(|data| serde_json::from_str(data).expect("chunk JSON"))
            .collect();
        assert!(
            chunks
                .iter()
                .all(|chunk| chunk["object"] == "chat.completion.chunk")
        );
        assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
        let streamed: String = chunks
            .iter()
            .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str())
            .collect();
        assert_eq!(streamed, "Paris");

        let submitted = backend
            .submitted
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(submitted.len(), 2);
        let header = "<s><user>Capital of France?\n<assistant>";
        assert_eq!(submitted[0].prompt, header);
        assert_eq!(submitted[1].prompt, format!("{header}The capital is "));
        assert!(submitted.iter().all(|request| !request.add_special_tokens));
        drop(submitted);

        let invalid = serde_json::to_vec(&json!({
            "model": "fixture-model",
            "messages": [{"role": "user", "content": "x"}],
            "tools": [{"type": "function"}]
        }))
        .expect("encode request");
        let response = send_request(
            server.local_address(),
            &post_body_to("/v1/chat/completions", &invalid),
        );
        assert_eq!(response_status(&response), 400);
        server.shutdown_with_metrics().expect("graceful shutdown");
    }

    #[test]
    fn chat_completions_without_a_template_point_to_completions() {
        let backend: Arc<dyn CompletionBackend> = TestBackend::new([]);
        let server = start_server(test_config(), backend).expect("start server");
        let body = serde_json::to_vec(&json!({
            "model": "fixture-model",
            "messages": [{"role": "user", "content": "x"}]
        }))
        .expect("encode request");
        let response = send_request(
            server.local_address(),
            &post_body_to("/v1/chat/completions", &body),
        );
        assert_eq!(response_status(&response), 404);
        let json: Value = serde_json::from_slice(response_body(&response)).expect("error JSON");
        assert_eq!(json["error"]["code"], "chat_template_unavailable");
        server.shutdown_with_metrics().expect("graceful shutdown");
    }

    #[test]
    fn readiness_health_and_model_metadata_are_separate() {
        let backend = TestBackend::new([]);
        backend.ready.store(false, Ordering::Release);
        let backend_trait: Arc<dyn CompletionBackend> = backend.clone();
        let server = start_server(test_config(), backend_trait).expect("start server");

        let health = send_request(
            server.local_address(),
            b"GET /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(response_status(&health), 200);
        let readiness = send_request(
            server.local_address(),
            b"GET /readyz HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(response_status(&readiness), 503);

        backend.ready.store(true, Ordering::Release);
        let readiness = send_request(
            server.local_address(),
            b"GET /readyz HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(response_status(&readiness), 200);
        let metrics = send_request(
            server.local_address(),
            b"GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(response_status(&metrics), 200);
        let metrics_json: Value =
            serde_json::from_slice(response_body(&metrics)).expect("metrics JSON");
        assert_eq!(
            metrics_json
                .as_object()
                .expect("metrics object")
                .keys()
                .map(String::as_str)
                .collect::<std::collections::BTreeSet<_>>(),
            [
                "active_requests",
                "allocation",
                "batch_shapes",
                "counters",
                "http_worker_queue",
                "kv_allocated_blocks",
                "prefix_cache",
                "waiting_requests",
            ]
            .into_iter()
            .collect()
        );
        assert_eq!(metrics_json["active_requests"], 0);
        assert_eq!(metrics_json["waiting_requests"], 0);
        assert_eq!(metrics_json["kv_allocated_blocks"], 0);
        assert_eq!(
            metrics_json["prefix_cache"],
            json!({"retained_blocks": 0, "hit_tokens": 0, "evicted_blocks": 0, "metrics_degraded": false})
        );
        assert_eq!(metrics_json["allocation"]["device_live_count"], 0);
        assert_eq!(metrics_json["allocation"]["device_live_bytes"], 0);
        assert_eq!(metrics_json["allocation"]["pinned_live_count"], 0);
        assert_eq!(metrics_json["allocation"]["pinned_live_bytes"], 0);
        assert_eq!(metrics_json["batch_shapes"]["bucket_count"], 0);
        assert_eq!(metrics_json["batch_shapes"]["last"], Value::Null);
        assert_eq!(
            metrics_json["batch_shapes"]["buckets"]
                .as_array()
                .expect("fixed shape buckets")
                .len(),
            ENGINE_BATCH_SHAPE_BUCKET_CAPACITY
        );
        let snapshot = server.metrics_snapshot().expect("snapshot");
        assert_eq!(snapshot.http_worker_queue.dequeued_connections, 4);
        assert_eq!(
            metrics_json["http_worker_queue"],
            json!(snapshot.http_worker_queue)
        );
        assert_eq!(
            snapshot,
            OperationalMetricsSnapshot {
                http_worker_queue: snapshot.http_worker_queue,
                ..OperationalMetricsSnapshot::default()
            }
        );
        let models = send_request(
            server.local_address(),
            b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(response_status(&models), 200);
        let body: Value = serde_json::from_slice(response_body(&models)).expect("model JSON");
        assert_eq!(body["data"][0]["id"], "fixture-model");

        let model = send_request(
            server.local_address(),
            b"GET /v1/models/fixture-model HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(response_status(&model), 200);
        let missing = send_request(
            server.local_address(),
            b"GET /v1/models/secret HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(response_status(&missing), 404);
        server.shutdown().expect("graceful shutdown");
    }

    #[test]
    fn runtime_config_endpoint_is_immutable_and_fails_closed() {
        let unavailable_backend: Arc<dyn CompletionBackend> = TestBackend::new([]);
        let unavailable = start_server(test_config(), unavailable_backend)
            .expect("start server without runtime config");
        let response = send_request(
            unavailable.local_address(),
            b"GET /v1/config HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(response_status(&response), 503);
        let error: Value = serde_json::from_slice(response_body(&response))
            .expect("sanitized unavailable response JSON");
        assert_eq!(error["error"]["code"], "config_unavailable");
        assert_eq!(error["error"]["param"], Value::Null);
        unavailable.shutdown().expect("graceful shutdown");

        let exact_body: Arc<[u8]> = Arc::from(
            &b"{\"candidate_id\":\"riley-1.0.0-rc1\",\"schema_version\":\"riley.effective-runtime-config.v1\"}"[..],
        );
        let configured_backend: Arc<dyn CompletionBackend> = TestBackend::new([]);
        let configured = start_server_with_runtime_config(
            test_config(),
            configured_backend,
            Some(Arc::clone(&exact_body)),
        )
        .expect("start server with runtime config");
        for _ in 0..2 {
            let response = send_request(
                configured.local_address(),
                b"GET /v1/config HTTP/1.1\r\nHost: localhost\r\n\r\n",
            );
            assert_eq!(response_status(&response), 200);
            assert_eq!(response_body(&response), exact_body.as_ref());
        }
        let post = send_request(
            configured.local_address(),
            b"POST /v1/config HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 0\r\n\r\n",
        );
        assert_eq!(response_status(&post), 405);
        let post_error: Value =
            serde_json::from_slice(response_body(&post)).expect("method rejection JSON");
        assert_eq!(post_error["error"]["code"], "method_not_allowed");
        configured.shutdown().expect("graceful shutdown");
    }

    #[test]
    fn c02_metrics_endpoint_is_raw_canonical_and_explicitly_gated() {
        let snapshot = C02CaptureMetrics {
            request_states: C02RequestStateMetrics {
                active: 3,
                pending_requests: 4,
                completed: 5,
                failed: 6,
                cancelled: 7,
                capacity_rejections: 8,
            },
            kv_blocks: C02KvBlockMetrics {
                free: 9,
                reserved: 10,
                active: 11,
            },
            allocation: C02AllocationMetrics {
                device_live_count: 12,
                device_live_bytes: 13,
                pinned_live_count: 14,
                pinned_live_bytes: 15,
            },
            quiescence: C02QuiescenceMetrics {
                completion_outbox: 16,
                outstanding_iterations: 17,
                riley_owned_live_allocations: 18,
                worker_accepting: true,
                scheduler_accepting: false,
            },
        };
        let expected = c02_capture_metrics_json_bytes(snapshot).expect("canonical C02 bytes");
        assert_eq!(
            expected,
            br#"{"allocation":{"device_live_bytes":13,"device_live_count":12,"pinned_live_bytes":15,"pinned_live_count":14},"kv_blocks":{"active":11,"free":9,"reserved":10},"quiescence":{"completion_outbox":16,"outstanding_iterations":17,"riley_owned_live_allocations":18,"scheduler_accepting":false,"worker_accepting":true},"request_states":{"active":3,"cancelled":7,"capacity_rejections":8,"completed":5,"failed":6,"pending_requests":4},"schema_version":"riley.c02-capture-metrics.v2"}"#
        );
        assert!(!expected.ends_with(b"\n"));

        let backend = TestBackend::new([]);
        backend.set_c02_metrics(snapshot);
        let enabled_backend: Arc<dyn CompletionBackend> = backend.clone();
        let enabled = start_server_with_c02_metrics(test_config(), enabled_backend, None, true)
            .expect("start C02-enabled server");
        let response = send_request(
            enabled.local_address(),
            b"GET /v1/c02/metrics HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(response_status(&response), 200);
        assert_eq!(response_body(&response), expected);
        assert_eq!(response_content_length(&response), expected.len());
        enabled.shutdown().expect("graceful C02-enabled shutdown");

        let disabled_backend: Arc<dyn CompletionBackend> = TestBackend::new([]);
        let disabled = start_server_with_c02_metrics(test_config(), disabled_backend, None, false)
            .expect("start C02-disabled server");
        let response = send_request(
            disabled.local_address(),
            b"GET /v1/c02/metrics HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(response_status(&response), 404);
        disabled.shutdown().expect("graceful C02-disabled shutdown");

        let unavailable = TestBackend::new([]);
        unavailable
            .final_c02_metrics_available
            .store(false, Ordering::Release);
        let unavailable_backend: Arc<dyn CompletionBackend> = unavailable.clone();
        let unavailable =
            start_server_with_c02_metrics(test_config(), unavailable_backend, None, true)
                .expect("start C02 endpoint with unavailable source metrics");
        let response = send_request(
            unavailable.local_address(),
            b"GET /v1/c02/metrics HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(response_status(&response), 503);
        unavailable
            .shutdown()
            .expect("graceful unavailable C02 shutdown");
    }

    #[test]
    fn metrics_endpoint_consumes_committed_fixed_shape_snapshot() {
        let backend = TestBackend::new([]);
        let mut buckets =
            [EngineBatchShapeBucketMetrics::default(); ENGINE_BATCH_SHAPE_BUCKET_CAPACITY];
        buckets[0] = EngineBatchShapeBucketMetrics {
            dense_rows: 8,
            hit_count: 2,
            latency_sample_count: 2,
            gpu_execution_ns_total: 120,
            gpu_execution_ns_maximum: 70,
            gpu_execution_ns_last: 50,
        };
        backend.set_engine_metrics(&EngineMetricsSnapshot {
            aging_overrides: 7,
            batch_shapes: Some(EngineBatchShapeMetricsSnapshot {
                by_phase: crate::engine::IterationWorkByPhase::default(),
                metrics_degraded: false,
                last: Some(EngineBatchShapeObservation {
                    active_rows: 3,
                    selected_dense_rows: 8,
                    padding_rows: 5,
                }),
                bucket_count: 1,
                buckets,
            }),
            ..EngineMetricsSnapshot::default()
        });
        let backend_trait: Arc<dyn CompletionBackend> = backend.clone();
        let server = start_server(test_config(), backend_trait).expect("start server");

        let response = send_request(
            server.local_address(),
            b"GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(response_status(&response), 200);
        let metrics: Value =
            serde_json::from_slice(response_body(&response)).expect("metrics JSON");
        assert_eq!(metrics["counters"]["aging_overrides"], 7);
        let shapes = &metrics["batch_shapes"];
        assert_eq!(shapes["metrics_degraded"], false);
        assert_eq!(shapes["bucket_count"], 1);
        assert_eq!(shapes["last"]["active_rows"], 3);
        assert_eq!(shapes["last"]["selected_dense_rows"], 8);
        assert_eq!(shapes["last"]["padding_rows"], 5);
        assert_eq!(shapes["buckets"][0]["dense_rows"], 8);
        assert_eq!(shapes["buckets"][0]["hit_count"], 2);
        assert_eq!(shapes["buckets"][0]["latency_sample_count"], 2);
        assert_eq!(shapes["buckets"][0]["gpu_execution_ns_total"], 120);
        assert_eq!(shapes["buckets"][0]["gpu_execution_ns_average"], 60);
        assert_eq!(shapes["buckets"][0]["gpu_execution_ns_maximum"], 70);
        assert_eq!(shapes["buckets"][0]["gpu_execution_ns_last"], 50);

        let final_metrics = server
            .shutdown_with_metrics()
            .expect("shutdown metrics retain shape evidence");
        assert_eq!(final_metrics.batch_shapes.bucket_count, 1);
        assert_eq!(final_metrics.batch_shapes.buckets[0].hit_count, 2);
    }

    #[test]
    fn metrics_and_shutdown_publish_prefix_cache_without_mixing_kv_gauges() {
        let backend = TestBackend::new([]);
        let mut scheduler = SchedulerMetrics::new(1).expect("scheduler metrics");
        scheduler.record_prefix_cache_hit(48).expect("cache hit");
        scheduler.record_prefix_cache_eviction().expect("eviction");
        scheduler
            .set_gauges(SchedulerGauges {
                allocated_kv_blocks: 3,
                promised_kv_blocks: 4,
                physical_kv_blocks: 16,
                prefix_cache_blocks: 5,
                ..SchedulerGauges::default()
            })
            .expect("running scheduler gauges");
        let mut running = scheduler.snapshot().expect("running scheduler metrics");
        running.metrics_degraded = true;
        backend.set_engine_metrics(&EngineMetricsSnapshot {
            scheduler: Some(running),
            prefix_cache: (&running).into(),
            ..EngineMetricsSnapshot::default()
        });
        let backend_trait: Arc<dyn CompletionBackend> = backend.clone();
        let server = start_server(test_config(), backend_trait).expect("start server");
        let response = send_request(
            server.local_address(),
            b"GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(response_status(&response), 200);
        let metrics: Value =
            serde_json::from_slice(response_body(&response)).expect("metrics JSON");
        assert_eq!(metrics["kv_allocated_blocks"], 3);
        assert_eq!(
            metrics["prefix_cache"],
            json!({"retained_blocks": 5, "hit_tokens": 48, "evicted_blocks": 1, "metrics_degraded": true})
        );

        let mut closed = running;
        closed.gauges = SchedulerGauges::default();
        backend.set_engine_metrics(&EngineMetricsSnapshot {
            prefix_cache: (&closed).into(),
            ..EngineMetricsSnapshot::default()
        });
        let final_metrics = server.shutdown_with_metrics().expect("shutdown metrics");
        assert_eq!(final_metrics.kv_allocated_blocks, 0);
        assert_eq!(final_metrics.prefix_cache.retained_blocks, 0);
        assert_eq!(final_metrics.prefix_cache.hit_tokens, 48);
        assert_eq!(final_metrics.prefix_cache.evicted_blocks, 1);
        assert!(final_metrics.prefix_cache.metrics_degraded);
    }

    #[test]
    fn malformed_bounded_and_unavailable_requests_are_sanitized() {
        let backend = TestBackend::new([Script::Complete(vec!["12345".to_owned()])]);
        let backend_trait: Arc<dyn CompletionBackend> = backend.clone();
        let mut config = test_config();
        config.request_limits.max_prompt_bytes = 4;
        config.http_limits.maximum_body_bytes = 256;
        config.maximum_non_streaming_bytes = 4;
        let server = start_server(config, backend_trait).expect("start server");

        let malformed = send_request(server.local_address(), &post_body(b"{not-json}"));
        assert_eq!(response_status(&malformed), 400);
        let malformed_body = std::str::from_utf8(response_body(&malformed)).expect("error UTF-8");
        assert!(malformed_body.contains("invalid_json"));
        assert!(!malformed_body.contains("line 1"));

        let unsupported_method = send_request(
            server.local_address(),
            b"PUT /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(response_status(&unsupported_method), 405);
        assert!(
            std::str::from_utf8(response_body(&unsupported_method))
                .expect("error UTF-8")
                .contains("method_not_allowed")
        );

        let oversized_prompt = serde_json::to_vec(&json!({
            "model": "fixture-model",
            "prompt": "12345"
        }))
        .expect("encode request");
        let response = send_request(server.local_address(), &post_body(&oversized_prompt));
        assert_eq!(response_status(&response), 400);
        assert!(
            std::str::from_utf8(response_body(&response))
                .expect("error UTF-8")
                .contains("request_too_large")
        );

        let declared_too_large = b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 257\r\n\r\n";
        let response = send_request(server.local_address(), declared_too_large);
        assert_eq!(response_status(&response), 413);

        let valid = serde_json::to_vec(&json!({
            "model": "fixture-model",
            "prompt": "1234"
        }))
        .expect("encode request");
        let response = send_request(server.local_address(), &post_body(&valid));
        assert_eq!(response_status(&response), 500);
        assert!(
            std::str::from_utf8(response_body(&response))
                .expect("error UTF-8")
                .contains("internal_error")
        );
        wait_until(|| backend.cancellations() == 1);

        backend.ready.store(false, Ordering::Release);
        let response = send_request(server.local_address(), &post_body(&valid));
        assert_eq!(response_status(&response), 503);
        assert!(
            std::str::from_utf8(response_body(&response))
                .expect("error UTF-8")
                .contains("model_unavailable")
        );
        server.shutdown().expect("graceful shutdown");
    }

    #[test]
    fn backend_and_connection_queue_overload_return_429() {
        let backend = TestBackend::new([
            Script::Reject(ServiceErrorClass::InvalidRequest),
            Script::Reject(ServiceErrorClass::Overloaded),
        ]);
        let backend_trait: Arc<dyn CompletionBackend> = backend.clone();
        let mut config = test_config();
        config.worker_threads = 1;
        config.connection_queue_capacity = 1;
        config.read_timeout = Duration::from_millis(250);
        let server = start_server(config, backend_trait).expect("start server");

        let body = serde_json::to_vec(&json!({
            "model": "fixture-model",
            "prompt": "ok"
        }))
        .expect("encode request");
        let response = send_request(server.local_address(), &post_body(&body));
        assert_eq!(response_status(&response), 400);
        let public_error = std::str::from_utf8(response_body(&response)).expect("error UTF-8");
        assert!(public_error.contains("invalid_request"));
        assert!(!public_error.contains("internal"));

        let response = send_request(server.local_address(), &post_body(&body));
        assert_eq!(response_status(&response), 429);
        assert!(
            std::str::from_utf8(response_body(&response))
                .expect("error UTF-8")
                .contains("overloaded")
        );

        let first = TcpStream::connect(server.local_address()).expect("first slow connection");
        thread::sleep(Duration::from_millis(30));
        let mut second = TcpStream::connect(server.local_address()).expect("queued connection");
        second
            .write_all(b"GET /healthz HTTP/1.1\r\n")
            .expect("write partial queued request");
        thread::sleep(Duration::from_millis(30));
        let mut excess = (0..8)
            .map(|_| {
                let mut stream =
                    TcpStream::connect(server.local_address()).expect("excess connection");
                stream
                    .set_read_timeout(Some(TEST_TIMEOUT))
                    .expect("set timeout");
                stream.write_all(&post_body(&body)).expect("write request");
                stream
            })
            .collect::<Vec<_>>();
        let mut statuses = Vec::with_capacity(excess.len());
        for stream in &mut excess {
            let mut response = Vec::new();
            stream.read_to_end(&mut response).expect("read overload");
            statuses.push(response_status(&response));
        }
        assert!(statuses.contains(&429));
        assert!(
            server
                .metrics_snapshot()
                .expect("operational metrics")
                .counters
                .overloads
                >= 2
        );
        drop(first);
        drop(second);
        server.shutdown().expect("graceful shutdown");
    }

    #[test]
    fn queue_wait_times_only_connections_picked_up_by_workers() {
        let mut config = test_config();
        config.worker_threads = 1;
        config.connection_queue_capacity = 1;
        config.read_timeout = TEST_TIMEOUT;
        config.framing_timeout = TEST_TIMEOUT;
        let server = start_server(config, TestBackend::new([])).expect("start server");
        let first = TcpStream::connect(server.local_address()).expect("hold worker");
        let deadline = Instant::now() + TEST_TIMEOUT;
        while server
            .metrics_snapshot()
            .expect("metrics")
            .http_worker_queue
            .dequeued_connections
            == 0
        {
            assert!(
                Instant::now() < deadline,
                "worker did not pick up first socket"
            );
            thread::yield_now();
        }
        let mut queued = TcpStream::connect(server.local_address()).expect("queued socket");
        queued
            .set_read_timeout(Some(TEST_TIMEOUT))
            .expect("timeout");
        queued
            .write_all(b"GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .expect("write request");
        while server
            .connections
            .slots
            .lock()
            .expect("slots")
            .iter()
            .flatten()
            .count()
            < 2
        {
            assert!(
                Instant::now() < deadline,
                "second socket was not registered"
            );
            thread::yield_now();
        }
        let excess = send_request(
            server.local_address(),
            b"GET /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(response_status(&excess), 429);
        thread::sleep(Duration::from_millis(20));
        drop(first);
        let mut response = Vec::new();
        queued
            .read_to_end(&mut response)
            .expect("read queued metrics");
        assert_eq!(response_status(&response), 200);
        let live: Value = serde_json::from_slice(response_body(&response)).expect("metrics");
        let queue = server
            .shutdown_with_metrics()
            .expect("shutdown")
            .http_worker_queue;
        assert_eq!(queue.dequeued_connections, 2);
        assert!(queue.wait_ns_max >= 15_000_000);
        assert!(queue.wait_ns_total >= queue.wait_ns_max);
        assert_eq!(live["http_worker_queue"], json!(queue));
    }

    #[test]
    fn absolute_framing_deadline_rejects_trickle_and_releases_worker() {
        let backend = TestBackend::new([]);
        let backend_trait: Arc<dyn CompletionBackend> = backend.clone();
        let mut config = test_config();
        config.worker_threads = 1;
        config.connection_queue_capacity = 1;
        config.read_timeout = Duration::from_millis(500);
        config.framing_timeout = Duration::from_millis(100);
        let server = start_server(config, backend_trait).expect("start server");

        let mut trickle = TcpStream::connect(server.local_address()).expect("connect trickle");
        trickle
            .set_read_timeout(Some(TEST_TIMEOUT))
            .expect("set trickle timeout");
        // Each byte arrives well inside the 500 ms inactivity timeout, but
        // the request remains incomplete across the 100 ms absolute bound.
        for byte in b"GET /healthz HTTP/1.1\r\n".iter().take(7) {
            if trickle.write_all(std::slice::from_ref(byte)).is_err() {
                break;
            }
            thread::sleep(Duration::from_millis(15));
        }
        let _ = trickle.shutdown(Shutdown::Write);
        let mut response = Vec::new();
        if let Err(error) = trickle.read_to_end(&mut response) {
            assert_eq!(error.kind(), std::io::ErrorKind::ConnectionReset);
        }
        assert_eq!(response_status(&response), 408);

        let response = send_request(
            server.local_address(),
            b"GET /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert_eq!(response_status(&response), 200);
        server.shutdown().expect("graceful shutdown");
    }

    #[test]
    fn accepted_connection_waits_for_delayed_request_bytes() {
        let backend: Arc<dyn CompletionBackend> = TestBackend::new([]);
        let server = start_server(test_config(), backend).expect("start server");
        let mut client = TcpStream::connect(server.local_address()).expect("connect client");
        client
            .set_read_timeout(Some(TEST_TIMEOUT))
            .expect("set read deadline");
        wait_until(|| {
            server
                .connections
                .slots
                .lock()
                .expect("connection registry")
                .iter()
                .any(Option::is_some)
        });
        // Deliberately leave an accepted socket idle before sending the head.
        // Readiness must not turn this into an immediate WouldBlock/HTTP 408.
        thread::sleep(Duration::from_millis(20));
        client
            .write_all(b"GET /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .expect("write delayed request");
        let mut response = Vec::new();
        client
            .read_to_end(&mut response)
            .expect("read delayed response");
        assert_eq!(response_status(&response), 200);
        server.shutdown().expect("shutdown after delayed request");
    }

    #[test]
    fn shutdown_wakes_idle_listener_and_all_workers_without_tcp_connections() {
        for idle_time in [Duration::ZERO, Duration::from_millis(20)] {
            let backend = TestBackend::new([]);
            let backend_trait: Arc<dyn CompletionBackend> = backend.clone();
            let mut config = test_config();
            config.bind_address = SocketAddr::from(([0, 0, 0, 0], 0));
            config.worker_threads = 8;
            config.shutdown_grace = Duration::from_millis(200);
            let mut server = start_server(config, backend_trait).expect("start idle server");
            thread::sleep(idle_time);
            server
                .shutdown_inner()
                .expect("join idle threads within global grace");
            assert!(server.listener_thread.is_none());
            assert!(server.worker_threads.is_empty());
            assert!(backend.shutdown_called.load(Ordering::Acquire));
        }
    }

    #[cfg(unix)]
    #[test]
    fn listener_shutdown_wakeup_persists_and_takes_priority_over_backlog() {
        for pending_connection in [false, true] {
            let listener = std::net::TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
                .expect("bind listener");
            listener.set_nonblocking(true).expect("set listener mode");
            let pending_client = pending_connection.then(|| {
                TcpStream::connect(listener.local_addr().expect("listener address"))
                    .expect("queue TCP connection")
            });
            let (readiness, mut wakeup) = super::ListenerReadiness::pair().expect("wake pair");
            wakeup.wake();
            let (sender, receiver) = std::sync::mpsc::sync_channel(1);
            let waiter = thread::spawn(move || {
                sender
                    .send(readiness.wait(&listener))
                    .expect("publish readiness");
            });
            assert!(
                !receiver
                    .recv_timeout(TEST_TIMEOUT)
                    .expect("persistent shutdown wake")
                    .expect("wait for listener readiness")
            );
            waiter.join().expect("join readiness waiter");
            drop(pending_client);
        }
    }

    #[test]
    fn shutdown_interrupts_partial_requests_within_global_grace() {
        let backend = TestBackend::new([]);
        let backend_trait: Arc<dyn CompletionBackend> = backend.clone();
        let mut config = test_config();
        config.worker_threads = 1;
        config.connection_queue_capacity = 1;
        config.read_timeout = Duration::from_secs(30);
        config.framing_timeout = Duration::from_secs(30);
        config.shutdown_grace = Duration::from_millis(150);
        let server = start_server(config, backend_trait).expect("start server");

        let mut partial = TcpStream::connect(server.local_address()).expect("connect partial");
        partial
            .write_all(b"POST /v1/completions HTTP/1.1\r\n")
            .expect("write partial request");
        thread::sleep(Duration::from_millis(30));

        let started = Instant::now();
        server.shutdown().expect("bounded graceful shutdown");
        assert!(
            started.elapsed() < Duration::from_millis(500),
            "shutdown exceeded its bounded grace: {:?}",
            started.elapsed()
        );
        assert!(backend.shutdown_called.load(Ordering::Acquire));
    }

    #[test]
    fn shutdown_metrics_fail_closed_without_post_close_backend_evidence() {
        let backend = TestBackend::new([]);
        backend
            .final_metrics_available
            .store(false, Ordering::Release);
        let backend_trait: Arc<dyn CompletionBackend> = backend.clone();
        let server = start_server(test_config(), backend_trait).expect("start server");

        assert_eq!(
            server.shutdown_with_metrics(),
            Err(ServerShutdownError::FinalMetricsUnavailable)
        );
        assert!(backend.shutdown_called.load(Ordering::Acquire));
    }

    #[test]
    fn c02_shutdown_evidence_requires_post_close_typed_quiescence() {
        let missing = TestBackend::new([]);
        missing
            .final_c02_metrics_available
            .store(false, Ordering::Release);
        let missing_backend: Arc<dyn CompletionBackend> = missing.clone();
        let server = start_server(test_config(), missing_backend).expect("start server");
        assert_eq!(
            server.shutdown_with_c02_evidence(),
            Err(ServerShutdownError::FinalC02MetricsUnavailable)
        );
        assert!(missing.shutdown_called.load(Ordering::Acquire));

        let non_quiescent = TestBackend::new([]);
        non_quiescent.set_c02_metrics(C02CaptureMetrics {
            request_states: C02RequestStateMetrics {
                active: 1,
                ..C02RequestStateMetrics::default()
            },
            ..C02CaptureMetrics::default()
        });
        let non_quiescent_backend: Arc<dyn CompletionBackend> = non_quiescent.clone();
        let server = start_server(test_config(), non_quiescent_backend).expect("start server");
        assert_eq!(
            server.shutdown_with_c02_evidence(),
            Err(ServerShutdownError::C02FinalStateNotQuiescent)
        );
        assert!(non_quiescent.shutdown_called.load(Ordering::Acquire));

        let still_live = TestBackend::new([]);
        still_live.delay_shutdown_by(Duration::ZERO);
        let still_live_backend: Arc<dyn CompletionBackend> = still_live.clone();
        let server = start_server(test_config(), still_live_backend).expect("start server");
        assert_eq!(
            server.shutdown_with_c02_evidence(),
            Err(ServerShutdownError::C02BackendStillLive)
        );
        assert!(still_live.shutdown_called.load(Ordering::Acquire));

        let quiescent = TestBackend::new([]);
        let quiescent_backend: Arc<dyn CompletionBackend> = quiescent.clone();
        let server = start_server(test_config(), quiescent_backend).expect("start server");
        assert_eq!(
            server.shutdown_with_c02_evidence(),
            Ok(C02ShutdownEvidence {
                final_metrics: C02CaptureMetrics::default(),
            })
        );
        assert!(quiescent.shutdown_called.load(Ordering::Acquire));
    }

    #[test]
    fn shutdown_deadline_contains_a_backend_that_violates_its_contract() {
        let backend = TestBackend::new([]);
        backend.delay_shutdown_by(Duration::from_secs(1));
        let backend_trait: Arc<dyn CompletionBackend> = backend;
        let mut config = test_config();
        config.shutdown_grace = Duration::from_millis(80);
        let server = start_server(config, backend_trait).expect("start server");

        let started = Instant::now();
        assert!(matches!(
            server.shutdown(),
            Err(ServerShutdownError::DeadlineExceeded {
                stage: "backend shutdown"
            })
        ));
        assert!(
            started.elapsed() < Duration::from_millis(400),
            "misbehaving backend escaped shutdown deadline: {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn request_timeout_and_client_disconnect_cancel_backend_work() {
        let backend = TestBackend::new([
            Script::WaitForCancellation,
            Script::WaitForCancellation,
            Script::FloodUntilDisconnected,
            Script::FloodUntilDisconnected,
        ]);
        let backend_trait: Arc<dyn CompletionBackend> = backend.clone();
        let mut config = test_config();
        config.request_timeout = Duration::from_millis(80);
        config.write_timeout = Duration::from_millis(100);
        config.maximum_non_streaming_bytes = 64 * 1_024 * 1_024;
        let server = start_server(config, backend_trait).expect("start server");

        let non_stream = serde_json::to_vec(&json!({
            "model": "fixture-model",
            "prompt": "ok"
        }))
        .expect("encode request");
        let response = send_request(server.local_address(), &post_body(&non_stream));
        assert_eq!(response_status(&response), 408);
        wait_until(|| backend.cancellations() >= 1);
        wait_until(|| backend.active.load(Ordering::Acquire) == 0);

        let mut before_first_event =
            TcpStream::connect(server.local_address()).expect("connect waiting request");
        before_first_event
            .write_all(&post_body(&non_stream))
            .expect("write waiting request");
        wait_until(|| backend.active.load(Ordering::Acquire) == 1);
        before_first_event
            .shutdown(Shutdown::Both)
            .expect("disconnect before first event");
        drop(before_first_event);
        wait_until(|| backend.cancellations() >= 2);
        wait_until(|| backend.active.load(Ordering::Acquire) == 0);

        // Aggregate mode has no response write during decode, so it probes
        // every 16 consumed deltas and cancels within that documented bound.
        let mut aggregate_decode =
            TcpStream::connect(server.local_address()).expect("connect aggregate decode");
        aggregate_decode
            .write_all(&post_body(&non_stream))
            .expect("write aggregate request");
        wait_until(|| backend.active.load(Ordering::Acquire) == 1);
        aggregate_decode
            .shutdown(Shutdown::Both)
            .expect("disconnect aggregate decode");
        drop(aggregate_decode);
        wait_until(|| backend.cancellations() >= 3);
        wait_until(|| backend.active.load(Ordering::Acquire) == 0);

        let stream_body = serde_json::to_vec(&json!({
            "model": "fixture-model",
            "prompt": "ok",
            "stream": true
        }))
        .expect("encode request");
        let mut client = TcpStream::connect(server.local_address()).expect("connect stream");
        client
            .write_all(&post_body(&stream_body))
            .expect("write stream request");
        let mut reader = BufReader::new(client.try_clone().expect("clone stream"));
        let mut line = String::new();
        loop {
            line.clear();
            reader.read_line(&mut line).expect("read SSE head");
            if line == "\r\n" {
                break;
            }
        }
        client.shutdown(Shutdown::Both).expect("disconnect client");
        drop(reader);
        drop(client);
        wait_until(|| backend.cancellations() >= 4);

        let observations = server.observations();
        assert!(observations.observations.iter().any(|observation| {
            observation.error_class == Some(ServiceErrorClass::Timeout)
                && observation.status == RequestObservationStatus::Failed
        }));
        assert!(observations.observations.iter().any(|observation| {
            observation.status == RequestObservationStatus::ClientDisconnected
        }));
        let metrics = server.metrics_snapshot().expect("operational metrics");
        assert!(metrics.counters.cancellations >= 4);
        assert!(metrics.counters.disconnects >= 3);
        server.shutdown().expect("graceful shutdown");
    }

    #[test]
    fn concurrent_clients_finish_without_deadlock() {
        const CLIENTS: usize = 24;
        let scripts = (0..CLIENTS)
            .map(|index| Script::Complete(vec![format!("answer-{index}")]))
            .collect::<Vec<_>>();
        let backend = TestBackend::new(scripts);
        let backend_trait: Arc<dyn CompletionBackend> = backend.clone();
        let mut config = test_config();
        config.connection_queue_capacity = CLIENTS;
        let server = start_server(config, backend_trait).expect("start server");
        let address = server.local_address();

        let clients = (0..CLIENTS)
            .map(|_| {
                thread::spawn(move || {
                    let body = serde_json::to_vec(&json!({
                        "model": "fixture-model",
                        "prompt": "parallel"
                    }))
                    .expect("encode request");
                    response_status(&send_request(address, &post_body(&body)))
                })
            })
            .collect::<Vec<_>>();
        for client in clients {
            assert_eq!(client.join().expect("client thread"), 200);
        }
        wait_until(|| server.observations().observations.len() == CLIENTS);
        assert_eq!(backend.cancellations(), 0);
        server.shutdown().expect("graceful shutdown");
    }

    #[test]
    fn graceful_shutdown_stops_admission_cancels_active_and_joins() {
        let backend = TestBackend::new([Script::CancelOnShutdown]);
        let backend_trait: Arc<dyn CompletionBackend> = backend.clone();
        let server = start_server(test_config(), backend_trait).expect("start server");
        let address = server.local_address();
        let client = thread::spawn(move || {
            let body = serde_json::to_vec(&json!({
                "model": "fixture-model",
                "prompt": "wait"
            }))
            .expect("encode request");
            send_request(address, &post_body(&body))
        });
        wait_until(|| backend.active.load(Ordering::Acquire) == 1);

        server.shutdown().expect("graceful shutdown");
        let response = client.join().expect("client thread");
        assert_eq!(response_status(&response), 503);
        assert!(backend.shutdown_called.load(Ordering::Acquire));
        assert_eq!(backend.cancellations(), 1);
        assert_eq!(backend.active.load(Ordering::Acquire), 0);
    }
}
