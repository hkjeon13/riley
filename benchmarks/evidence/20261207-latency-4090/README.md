# Latency plan work on an RTX 4090 (2026-12-07)

Evidence for `docs/latency-plan/`. Host `ai-assistant` (one RTX 4090, i7-13700K),
model Qwen2.5-0.5B-Instruct BF16, vLLM 0.27.1 (Python 3.12 venv, torch 2.13 cu130).
Work directory on the host: `/data/psyche/riley-latency-20261207/`; the phase
documents cite its `evidence/<run>` paths, copied here under `evidence/`.

- `evidence/abN-*/<label>-r<i>-<cell>.json` — `load.py` summaries of
  `benchmarks/live/riley_ab.py` runs (binaries or options alternated);
  `evidence/abN-*.summary` — `riley_ab_digests.py`: per-request output digests
  compared across runs, and mean metrics per label.
- `evidence/vs1d-cand3`, `evidence/vs2c-gs` — `compare.py` Riley/vLLM runs (order
  rvvr); `*.table.md` the Riley/vLLM table.
- `evidence/vllm-32k` — vLLM at `--max-model-len 32768` (`vllm_cell.py`).
- `evidence/gs*.json`, `gs.summary` — first-token distributions, CPU vs GPU sampler.
- `evidence/prof/kern-c8_cuda_gpu_kern_sum.csv` — nsys kernel summary of greedy decode at 8 clients.
- `evidence/*gputest.log`, `*.status` — GPU test outcomes per candidate build.
- Shell and Python drivers at the top level (`env.sh` holds the server arguments).

The [follow-up report](../../../docs/latency-plan/4090-followup.md) links newer sampler, workspace, quality, mixed-traffic and GPU fixtures under `followup/`. These include selected request-level captures.

For the original runs above, per-request records, server logs and nsys traces stayed on the host.
Binaries: base = HEAD 6cd8a14ae; candN = the working tree at each step
(cand3: per-row sampling + parallel CPU sampling; cand4: + GPU sampler;
cand7: + 2,048-row prefill; cand8: + page producer grid; cand10/11: + scheduler
options; cand12: the committed defaults).
