//! GPU step costs observed since this scheduler was created.
use crate::IterationMetricSample;

#[derive(Clone, Debug, Default)]
struct RecentCosts {
    samples: [u64; 3],
    next: usize,
}

impl RecentCosts {
    fn record(&mut self, ns: u64) {
        self.samples[self.next] = ns;
        self.next = (self.next + 1) % self.samples.len();
    }

    fn median(&self) -> Option<u64> {
        let mut values = self.samples;
        if values.contains(&0) {
            return None;
        }
        values.sort_unstable();
        Some(values[1])
    }
}

#[derive(Clone, Debug, Default)]
struct Bucket {
    rows: usize,
    prefill: RecentCosts,
    mixed: RecentCosts,
}

#[derive(Clone, Debug)]
pub(crate) struct StepTimeBudget {
    target_ns: u64,
    buckets: Vec<Bucket>,
}

impl StepTimeBudget {
    pub(crate) fn new(target: std::num::NonZeroU64, rows: &[usize]) -> Self {
        Self {
            target_ns: target.get(),
            buckets: rows
                .iter()
                .map(|&rows| Bucket {
                    rows,
                    ..Bucket::default()
                })
                .collect(),
        }
    }

    pub(crate) fn observe(&mut self, rows: usize, sample: IterationMetricSample) {
        if sample.prefill_tokens == 0 || sample.gpu_execution_ns == 0 {
            return;
        }
        if let Ok(index) = self.buckets.binary_search_by_key(&rows, |b| b.rows) {
            let bucket = &mut self.buckets[index];
            if sample.decode_tokens > 0 {
                bucket.mixed.record(sample.gpu_execution_ns);
            } else if sample.prefill_tokens == rows {
                // A mostly padded prompt underestimates a full prefill step.
                bucket.prefill.record(sample.gpu_execution_ns);
            }
        }
    }

    pub(crate) fn mixed_limit(&self, ceiling: usize, decode: usize, small_chunks: u8) -> usize {
        let mut affordable = None;
        let mut measured = false;
        for bucket in self.buckets.iter().take_while(|b| b.rows <= ceiling) {
            if let Some(ns) = bucket.mixed.median().or_else(|| bucket.prefill.median()) {
                measured = true;
                if ns <= self.target_ns {
                    affordable = Some(bucket.rows);
                }
            }
        }
        if !measured {
            return ceiling;
        }
        // Preserve decode service and prompt progress when even the smallest
        // measured step exceeds the requested time. After eight tiny chunks,
        // give the first ready prompt room for a full KV block plus one row.
        let progress = if small_chunks >= 8 {
            crate::step_time::SMALL_CHUNK + 1
        } else {
            1
        };
        ceiling.min(affordable.unwrap_or(0).max(decode.saturating_add(progress)))
    }
}

pub(crate) const SMALL_CHUNK: usize = riley_runtime::paged_kv::KV_BLOCK_SIZE;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_requires_repeated_measurements_and_respects_service_floors() {
        let mut model = StepTimeBudget::new(100.try_into().unwrap(), &[8, 32, 64]);
        let sample = |prefill_tokens, decode_tokens, gpu_execution_ns| IterationMetricSample {
            batch_size: 1,
            prefill_tokens,
            decode_tokens,
            gpu_execution_ns,
            scheduler_cpu_ns: 0,
            gpu_idle_gap_ns: 0,
        };
        for _ in 0..2 {
            model.observe(32, sample(32, 0, 90));
        }
        assert_eq!(model.mixed_limit(64, 2, 0), 64);
        model.observe(32, sample(32, 0, 1000));
        assert_eq!(model.mixed_limit(64, 2, 0), 32);
        for _ in 0..3 {
            model.observe(64, sample(3, 0, 50));
            model.observe(64, sample(0, 64, 60));
            model.observe(32, sample(24, 8, 150));
        }
        assert_eq!(model.mixed_limit(64, 8, 0), 9);
        assert_eq!(model.mixed_limit(64, 8, 8), 25);
        assert_eq!(model.mixed_limit(32, 32, 8), 32);
    }
}
