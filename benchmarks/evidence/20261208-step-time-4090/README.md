# RTX 4090 mixed-step budget

The trial uses one RTX 4090 on ai-assistant and Qwen2.5-0.5B-Instruct at revision 7ae55760. The 8K varlen profile has 32 active slots. The fixed and target policies use the same binary, prompts and greedy settings, in ABBA order. The 3 ms target falls between the previously measured 256-row (2.66 ms) and 512-row (4.51 ms) prefill steps. Compare request digests in every cell. For rag-c8, examine TPOT and ITL along with the plan's TTFT p95 regression limit of 3%. Keep the existing default unless the target also protects the other cells. Server phase-counter differences include warmup requests. Run command

At 3 ms the mixed steps finished sooner, but rag-c8 TTFT p95 exceeded the 3% limit. A second screen compares 4, 5 and 6 ms on the same binary between two fixed-policy runs. Among candidates meeting the TTFT limit, prefer the lowest rag-c8 TPOT. Recheck a selected candidate in ABBA order before recommending it. Screen command

## Results on ai-assistant

The table shows rag-c8, 64 requests per run. Values are the arithmetic means of each label's run-level metrics. Each comparison uses its own fixed-policy reference. Throughput is aggregate output tokens per second. TTFT is time to first token, TPOT is time per output token, and ITL is the interval between consecutive streamed tokens.

| Batch | Mixed-step target | Runs | TTFT p95 (ms) | TPOT p50 (ms) | ITL p99 (ms) | Output tok/s |
|---|---|---:|---:|---:|---:|---:|
| Initial | Fixed | 2 | 96.10 | 3.46 | 5.68 | 1935.50 |
| Initial | 3 ms | 2 | 339.21 | 2.70 | 3.11 | 1807.12 |
| Screen | Fixed | 2 | 96.34 | 3.46 | 5.69 | 1934.02 |
| Screen | 4 ms | 1 | 157.54 | 2.87 | 3.51 | 2018.45 |
| Screen | 5 ms | 1 | 163.25 | 2.89 | 3.46 | 1999.32 |
| Screen | 6 ms | 1 | 96.60 | 3.46 | 5.68 | 1933.19 |
| Confirmation | Fixed | 2 | 96.02 | 3.45 | 5.67 | 1936.27 |
| Confirmation | 6 ms | 2 | 96.10 | 3.46 | 5.65 | 1934.58 |

The first batch completed 1,600 measured requests across five workloads. The screen and confirmation completed 1,680 and 1,344 requests across four workloads. All measured request input and output hashes matched the corresponding reference in each batch. Warmup requests succeeded. The 3, 4 and 5 ms settings exceeded the specified TTFT p95 regression limit. The confirmed 6 ms setting performed like the fixed policy on rag-c8. It also increased rag-c1 TPOT from 1.91 to 2.12 ms. Keep the time-budget option off by default. [Initial records](primary.tar.gz) · [Screen](screen.tar.gz) · [Confirmation](confirm.tar.gz)

## Replay using recorded arrivals

Fixed-policy rag-c8 and rag-r3 arrivals and token lengths were replayed through the scheduler twice, once per policy. The simulation advances using median GPU times for each phase and dense width measured in separate instrumented runs. The target uses the recorded startup observations. It omits HTTP, host processing and live timing variation. At rag-c8 the fixed and 3 ms policies planned 350 and 694 mixed steps, respectively, with 512 and 256 median active rows. At rag-r3 they planned 114 and 216 mixed steps with the same respective median widths. Both policies completed all 64 requests in each trace and skipped zero ready decode rows. Extract the initial records and diagnostic archive into the same directory, then invoke the replay script from the repository root with the extracted directory and a new output path. [Diagnostic records](diagnostics.tar.gz) · [Replay inputs and outputs](replay.tar.gz) · Replay script

The initial trials used release SHA-256 `7ab79acaeafb4a8054e92e683e7adda67d6832020c8b0359f8875656169f5d6b`. The subsequent startup-order trial used `42beed1d46d0b2b7ada553b160f9b5c05fcf57edb5be18319ca1823ec309a939`. The release cross-build from the latter source at `ai-assistant:/data/psyche/riley-latency-20261207/scheduler-1208/cross-target/release/riley` has SHA-256 `be727b38902ccb2143e3abf2faf2375e1dfbc4cfc1bfc9dea902cef3e4a3068f`. Its ELF inventory has 15 entries each for sm_90 and sm_100. Hardware execution remains pending on H200, B200 and B300. [Rental batch procedure](../../../docs/latency-plan/rented-gpu-batches.md)

## Startup-order follow-up

The final implementation warms the ordinary serving shapes first, then runs the three calibration prompts per eligible width. With that ordering, fixed → 3 ms → 6 ms → 6 ms → 3 ms → fixed completed 2,016 measured requests. All request hashes matched across repetitions. Rag-c1 TPOT p50 was 1.91 ms under all three policies. On rag-c8 the 3 ms target still raised TTFT p95 from 96.20 to 339.13 ms, with ITL p99 falling from 5.66 to 3.08 ms. At 6 ms TTFT p95 was 96.54 ms and ITL p99 was 5.67 ms. The change recovered the single-client result on this configuration. The large-model policy and duration still need measurement. Across the initial, screen, confirmation and startup-order batches, 6,640 measured requests completed. [Final records, command and digest summary](late-order.tar.gz)
