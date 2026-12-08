//! Replay recorded arrivals through the real planner using measured GPU bucket costs.
use std::collections::BTreeMap;
use std::error::Error;
use std::num::NonZeroU64;

use riley_runtime::paged_kv::KvLayout;
use riley_scheduler::{
    IterationMetricSample, IterationOutput, IterationResult, OverloadPolicy, PrefillBurstPolicy,
    PrefillPlateauPolicy, RequestDescriptor, RequestState, Scheduler, SchedulerConfig, WorkItem,
};
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct Arrival {
    ns: u64,
    prompt: usize,
    output: usize,
}

#[derive(Deserialize)]
struct Trace {
    arrivals: Vec<Arrival>,
    buckets: Vec<usize>,
    warmup: Vec<(usize, usize, usize, u64)>,
    // Median GPU durations in ns, measured at each available dense width.
    costs: BTreeMap<String, BTreeMap<usize, u64>>,
}

impl Trace {
    fn cost(&self, phase: &str, rows: usize) -> Result<u64, Box<dyn Error>> {
        let costs = self.costs.get(phase).ok_or("missing phase")?;
        costs
            .range(rows..)
            .next()
            .or_else(|| costs.last_key_value())
            .map(|(_, &ns)| ns)
            .filter(|&ns| ns > 0)
            .ok_or_else(|| "empty cost table".into())
    }
}

fn prepare(input: &Trace, target: Option<NonZeroU64>) -> Result<Scheduler, Box<dyn Error>> {
    let mut scheduler = Scheduler::new(
        SchedulerConfig {
            max_waiting_requests: 256,
            max_waiting_prompt_tokens: 1_048_576,
            max_active_sequences: 32,
            max_sequence_tokens: 8192,
            iteration_token_budget: 1024,
            max_prefill_chunk_tokens: 1024,
            aging_threshold_ns: 100_000_000,
            overload_policy: OverloadPolicy::Wait,
            admission_timeout_ns: None,
            max_promised_kv_blocks: 16_384,
            metrics_window_samples: 64,
        },
        KvLayout::checked(1, 16_384, 1, 8)?,
    )?;
    scheduler.set_prefill_shortest_first(true);
    scheduler.set_prefill_burst_policy(Some(PrefillBurstPolicy {
        steady_budget: 512,
        max_decode_rows: 0,
        min_prompt_tokens: 512,
    }))?;
    scheduler.set_prefill_plateau_policy(Some(PrefillPlateauPolicy {
        boundaries: vec![128, 192],
        max_deferred_tokens: 32,
        min_decode_rows: 12,
    }))?;
    if let Some(target) = target {
        scheduler.configure_step_time(target, &input.buckets);
        for &(rows, prefill_tokens, decode_tokens, gpu_execution_ns) in &input.warmup {
            scheduler.observe_step_time(
                rows,
                IterationMetricSample {
                    batch_size: 1,
                    prefill_tokens,
                    decode_tokens,
                    gpu_execution_ns,
                    scheduler_cpu_ns: 0,
                    gpu_idle_gap_ns: 0,
                },
            );
        }
    }
    Ok(scheduler)
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 3 {
        return Err("usage: step_time_replay INPUT.json TARGET_NS (0 for fixed)".into());
    }
    let input: Trace = serde_json::from_slice(&std::fs::read(&args[1])?)?;
    let target = NonZeroU64::new(args[2].parse()?);
    let mut scheduler = prepare(&input, target)?;
    let mut now = 0;
    let mut arrivals = input.arrivals.iter().peekable();
    let mut live = Vec::new();
    let mut pending_first_token = BTreeMap::new();
    let mut first_token_delays_ns = Vec::new();
    let mut steps = Vec::new();
    let mut completed = 0;
    while arrivals.peek().is_some() || !live.is_empty() {
        if live.is_empty() {
            now = now.max(arrivals.peek().ok_or("missing next arrival")?.ns);
        }
        while let Some(row) = arrivals.next_if(|r| r.ns <= now) {
            let request = RequestDescriptor::new(vec![1; row.prompt], row.output);
            let id = scheduler.submit(request, now)?.request_id();
            live.push(id);
            pending_first_token.insert(id, row.ns);
        }
        let decoding = live
            .iter()
            .filter(|&&id| scheduler.request_state(id) == Some(RequestState::Decoding))
            .count();
        let (plan, finished) = scheduler.plan_iteration(now)?.into_parts();
        if !finished.is_empty() {
            return Err("unexpected early completion".into());
        }
        let plan = plan.ok_or("no progress")?;
        let decode = plan.decode_items().len();
        let prefill = plan.total_tokens() - decode;
        let phase = if prefill == 0 {
            "decode"
        } else if decode == 0 {
            "prefill"
        } else {
            "mixed"
        };
        let rows = *input
            .buckets
            .iter()
            .find(|&&r| r >= plan.total_tokens())
            .ok_or("uncovered width")?;
        let ns = input.cost(phase, rows)?;
        let outputs = plan
            .prefill_items()
            .iter()
            .chain(plan.decode_items())
            .filter_map(WorkItem::output_slot)
            .map(|slot| IterationOutput::new(slot, 7, false))
            .collect();
        let result = IterationResult::new(plan.iteration_id(), outputs, ns, 0)?;
        now += ns;
        for item in plan.prefill_items().iter().chain(plan.decode_items()) {
            if item.output_slot().is_some() {
                if let Some(arrived) = pending_first_token.remove(&item.request_id()) {
                    first_token_delays_ns.push(now - arrived);
                }
            }
        }
        let update = scheduler.complete_iteration(&result, now)?;
        if !update.settlement_failures().is_empty() {
            return Err("settlement failed".into());
        }
        if target.is_some() {
            scheduler.observe_step_time(rows, update.iteration_metric().ok_or("missing timing")?);
        }
        completed += update.completions().len();
        live.retain(|&id| !update.completions().iter().any(|c| c.request_id() == id));
        steps.push([prefill, decode, decoding.saturating_sub(decode), rows]);
    }
    assert_eq!(completed, input.arrivals.len());
    assert_eq!(first_token_delays_ns.len(), completed);
    println!(
        "{}",
        json!({"completed":completed,"steps":steps,"estimated_elapsed_ns":now, "estimated_ttft_ns":first_token_delays_ns,
        "step_columns":["prefill_rows","decode_rows","ready_decode_rows_skipped","dense_rows"]})
    );
    Ok(())
}
