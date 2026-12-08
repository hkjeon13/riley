# vLLM 대비 TTFT·TPOT·E2E 개선 계획

12월 8일까지의 관측은 실제 실행 시점의 도구와 설정을 기록한다. 현재 엔진
비교는 [Rust HTTP 클라이언트와 vLLM 컨테이너](../../benchmarks/live/README.md)를 사용한다.
초기 실행 도구는 [기존 커밋](https://github.com/hkjeon13/riley/tree/596973bf4146a5f7615a77dcb9295ed319b3bb0f)에 있다.

작성 2026-12-07. GPU 실측 없이 저장소의 문서, 증거 표(`benchmarks/evidence/20261104-goal/*-table.md`),
소스 코드만으로 작성했다. 수치는 모두 인용한 문서의 값이다. **[V]** 는 코드에서 확인한 사실이고,
**[I]** 는 코드에서 추론했지만 측정하지 않은 영향이다.

단일 RTX 4090·Qwen2.5-0.5B에서 CPU top-p 샘플러 변경으로 sampled-c8 처리량이 983 → 2,043 tok/s, TPOT p50이 8.08 → 3.69ms가 됐다. 32K tile에서 유휴 시 512행을 쓰면 약 28K 입력 TTFT p50은 543 → 505ms, 기동 시 장치 할당량은 +209 MiB였다. Phase별 조건과 지표는 [후속 측정](4090-followup.md)에 기록했다.

12월 8일에 시간 예산 스케줄러를 구현하고 4090에서 평가했다. rag-c8의 3ms 설정은 토큰 간 지연 p99를 5.66→3.08ms로 낮췄고 첫 토큰 지연 p95를 96→339ms로 늘렸다. 기본 정책을 유지한다. [교대 측정](../../benchmarks/evidence/20261208-step-time-4090/README.md). 대형 모델은 [GPU 대여 배치](rented-gpu-batches.md)의 절차로 기준선·독립 후보·최종 확인을 분리한다.

[RTX 4090 추가 평가](../../benchmarks/evidence/20261208-remaining-4090/README.md)에서 Qwen2.5-7B BF16의 40ms 스케줄러는 긴 입력 C8 처리량을 241.76→264.60 tok/s로 높였고, ITL p99를 56.63→31.53ms로 줄였다. TTFT 중앙값은 397.48→461.45ms로 늘어 부하별 선택 옵션으로 둔다. 같은 문서에 7B 장문과 0.5B 정책 비교가 있다.

4090 측정의 증거(phase 문서의 `evidence/<run>` 경로)는 [benchmarks/evidence/20261207-latency-4090](../../benchmarks/evidence/20261207-latency-4090/README.md)에 복사해 두었다.

| 문서 | 내용 | GPU 필요 |
|---|---|---|
| [phase-0-baseline.md](phase-0-baseline.md) | 측정 기준 정리, sampled 셀 신설, 제품 기본 설정 수렴 | 등록만 불필요, 측정은 필요 |
| [phase-1-scheduler.md](phase-1-scheduler.md) | aging 수정, 스텝 시간 예산형 burst, KV 필요 시 할당·preemption, 입장 정책 | 구현·재생 검증은 불필요 |
| [phase-2-host-sampling.md](phase-2-host-sampling.md) | 행 단위 샘플링 선택, CPU sampler 개선, GPU sampler, 비동기 스케줄링 | 구현·단위 테스트는 불필요 |
| [phase-3-prefill.md](phase-3-prefill.md) | 2,048행 prefill, attention 타일, split-K 재anchor(승인 필요) | 필요 |
| [phase-4-decode-spec.md](phase-4-decode-spec.md) | decode attention·skinny GEMM, speculative decoding, TP 융합 | 필요 |
| [phase-5-long-context-agent.md](phase-5-long-context-agent.md) | 32K 장문, 동시 prefix 공유, E2E 지표 분리 | 필요 |

---

## 1. 현재 위치 (2026-11 lp16 기준으로 정정)

처음 계획 초안은 10월 8셀 표를 기준으로 했다. 검토하면서 최신 재측정(`rest16`, `full16`, `stage1t16`)과
대조해 아래처럼 고쳤다. 비율은 Riley / vLLM 0.27.1이다. 처리량은 높을수록, 나머지는 낮을수록 Riley가 좋다.

| 영역 | 현재 값 (최악 모델) | 판정 | 출처 |
|---|---|---|---|
| 짧은 프롬프트 처리량 C8–C32 | 1.03–1.72× | 우위 | full16, README |
| 짧은 프롬프트 TTFT | 0.07–0.47× (c32) | 우위 | full16 |
| closed-c1 TPOT | 0.882–1.015× (Qwen3-0.6B 1.015) | **동률** (10월의 +11–13 %는 해소됨) | rest16 |
| 짧은 프롬프트 TPOT C8–C32 | ≤1.031× (Coder-14B c32 1.031, Qwen3-8B c16/c32 1.027/1.028, Llama-3.1-8B c8/c16 1.022/1.026) | 8B 이상에서 **소폭 열세** | full16 |
| reason TPOT (긴 출력) | ≤1.061× (SmolLM2-1.7B c32), Qwen3-4B 1.026 | 대부분 동률 | full16 |
| rag-c1 TTFT p50 (1.8K/3.5K 토큰) | 0.52–1.10× (Qwen3-4B 1.10, Qwen3-8B 1.09, Llama-3.1-8B·R1-Llama-8B·Qwen3-14B 1.07) | **대형 열세** | stage1t16 |
| rag6k-c1 TTFT p50 | ≤1.19× (Qwen3-4B), Qwen3-8B 1.17 | **열세** | stage1t16 |
| rag-c8 TTFT p95 | ≤1.44× (Qwen2.5-14B), Coder-14B 1.43, Llama-3.1-8B 1.35 | **열세** | stage1t16 |
| rag-r3 TTFT p95 | ≤1.31× (Qwen3-8B) | **열세** | stage1t16 |
| rag-c8 TPOT p50 | ≤1.15× (Qwen2.5-0.5B), 1B–3B 1.05–1.10 | **열세 (burst 비용)** | stage1t16 |
| rag-c8 처리량 | 0.95–1.21× (Qwen3-4B/8B 0.95) | 대형 소폭 열세 | stage1t16 |
| mid-c32 TTFT p95 (400 토큰) | 1.96× (708 / 361 ms) | **열세, 단 11-02 측정으로 오래됨** | serving-validation |
| prefix 공유 shared-c8/c32 | TTFT p95 0.52–0.66× | 우위 | rest16 |
| 32B TP=2 TPOT | 0.981–1.021× | 동률 | rest16 |
| **temperature > 0 요청** | **측정된 적 없음** | **최대 위험** | 아래 검토 2 |
| 32K 장문 | vLLM 비교 없음 | 미측정 | agentic-serving |
| 에이전트 자연 종료 완료 p95 (7B) | 3.81 / 3.37 s, 출력 길이 차가 +391 ms 기여 | 속도 외 요인 | agentic-serving/03 |

주의: 위 rag 셀은 모두 **opt-in burst 옵션**을 켠 결과다. 기본값(256행)이면 rag-c1이 1.21×, rag-c8 p95가
1.73× 수준이다(serving-validation, Qwen2.5-7B).

**결론.** decode는 이미 경쟁력이 있다. 남은 격차는 (1) 긴 프롬프트의 토큰당 prefill 비용(Riley 약 73 µs vs
vLLM 약 66 µs, 7B), (2) prefill이 decode와 스텝을 나누는 방식, (3) 아직 측정되지 않은 sampled 요청 경로다.

---

## 2. 검토 결과

### 검토 1 — 요약 표

| 항목 | 결과 | 조치 |
|---|---|---|
| 초소형 모델 C1 TPOT +11–13 % | **오래된 수치.** 10월 8셀 표 값이고, lp16 재측정에서 0.882–1.015× | 동률로 정정. 목표 표에서 제거 |
| rag 셀 범위 | lp13 값(0.56–1.11)을 썼음 | lp16(stage1t16)으로 갱신 |
| mid-c32 p95 1.96× | 11-02 측정이다. 그 뒤 tokenizer 개선(lp13)으로 shared-c32의 같은 wave 현상이 105 → 33 ms가 됐다. mid-c32도 개선됐을 가능성이 높다 | "재측정 필요"로 표시. Phase 0에서 먼저 측정 |
| 11-26 Coder-7B TPOT 0.246× | A100 GPU 4·5에서 측정. 이 GPU들에서는 vLLM이 원인 불명으로 약 20 tok/s에 묶인다는 기록이 있음 | 경쟁 근거에서 제외 (Phase 0) |
| 짧은 프롬프트 C8–C32 TPOT | 8B 이상에서 1.02–1.03× 셀이 남아 있음 (초안에서 빠졌음) | 목표에 추가 |

### 검토 2 — 소스 병목 ([V]/[I] 재확인)

| 주장 | 결과 | 근거 |
|---|---|---|
| 샘플링 요청 하나가 스텝 전체를 CPU 샘플링으로 바꿈 | **[V] 확인** | [engine.rs:3774-3815](../../crates/riley-server/src/engine.rs) — 첫 비적격 행에서 `CpuNormative` 반환 |
| **API 기본 `temperature`가 1.0** | **[V] 새로 확인 — 영향이 초안보다 큼** | [api.md](../api.md) 필드 표. chat도 같은 경로. temperature를 지정하지 않는 클라이언트는 전부 CPU 경로로 간다 |
| CPU sampler가 vocab 전체 정렬 | [V] 확인 | [sampling.rs:458-461](../../crates/riley-runtime/src/sampling.rs) `sort_unstable_by`. 배열은 재할당이 아니라 매번 `fill`한다(초안의 "재할당"은 정정) |
| CPU 샘플링 스텝은 graph 불가 | [V] 확인 | [dispatch.rs:528-532](../../crates/riley-runtime/src/llama/executor/dispatch.rs) `produce_greedy_tokens` 조건 |
| 매 스텝 동기화, 호스트 처리 직렬 | [V] 확인 | [dispatch.rs:116](../../crates/riley-runtime/src/llama/executor/dispatch.rs) `command_batch.finish()` |
| `--metadata-transport synchronous` | [V] 확인. `packed-async` 대안이 이미 있으나 프로파일은 synchronous | [inference_profile.rs:20](../../crates/riley-server/src/inference_profile.rs), main.rs 도움말 |
| aging override가 decode를 1행으로 줄임 | [V] 확인. 발동은 decode 행이 budget을 채울 때만 | [scheduler.rs:1805-1849](../../crates/riley-scheduler/src/scheduler.rs) |
| KV를 prompt + max_new_tokens − 1 만큼 선예약, preemption 없음 | [V] 확인 | [scheduler.rs:2987](../../crates/riley-scheduler/src/scheduler.rs) `maximum_logical_length`, `can_admit` 2736 |
| FIFO 입장, head-of-line blocking | [V] 확인 | [scheduler.rs:1602-1613](../../crates/riley-scheduler/src/scheduler.rs) |
| 기본 `--max-active-sequences 8` | [V] 확인 | main.rs:90 |
| graph 256행 상한, 32개 예산 | [V] 확인. 예산 초과로 decode shape가 eager로 남는 것은 [I]. 다만 같은 현상이 문서에 기록돼 있다 | dispatch.rs:70, forward.rs:1252 |
| fixed-tile `kCtaTileQ = 64` | [V] 확인. decode 행의 padding 비율은 [I] | [fi_attention.cu:31](../../kernels/src/fi_attention.cu) |
| eager launch마다 장치 속성 조회 | [V] 확인 | fi_attention.cu:580-621 |
| page-v1 graph 캡처 시 행당 최대 페이지 수만큼 CTA | [V] 확인. 32K 프로파일에서의 낭비 규모는 [I] | [batch_primitives.cu:6461-6467](../../kernels/src/batch_primitives.cu) |
| GEMM anchor 128행 하나 | [V] 확인 | [gemm_policy.rs:61-66](../../crates/riley-runtime/src/llama/gemm_policy.rs) |
| speculative decoding 없음 | [V] 확인 (grep 결과 무관한 주석 1건뿐) | — |
| TP 스텝당 `Arc<Vec>` + 채널 왕복 | [V] 확인 | [tensor_parallel.rs:141-160](../../crates/riley-runtime/src/llama/tensor_parallel.rs) |
| grammar 거부 행마다 동기 D2H | [V] 확인 | engine.rs:3572-3587 |

새로 발견한 위험 두 가지는 각 phase 문서에 반영했다.

- **preemption 재계산은 출력이 바뀔 수 있다.** 2-KV-head 이하 모델은 생성 행과 prompt 행의 KV chunk가
  다르다(256 vs 512). 생성된 토큰을 prompt 행으로 재계산하면 KV 바이트가 달라질 수 있다.
  → [Phase 1](phase-1-scheduler.md)의 1.4.
- **speculative 검증 행도 같은 문제가 있다.** 검증 행을 "생성 행"으로 표시해야 한다.
  → [Phase 4](phase-4-decode-spec.md)의 4.4.

### 검토 3 — 목표 수치

| 지표 | 초안 목표 | 검토 결과 | 수정 목표 |
|---|---|---|---|
| 초소형 C1 TPOT | ≤1.03× | 이미 달성(≤1.015) | 제거. 회귀 금지 조건으로만 둔다 |
| 8B 이상 C8–C32 TPOT | 없음 | 1.02–1.03× 셀이 남음 | ≤1.00× |
| sampled C8–C32 TPOT | ≤1.00× | 기준선이 없어 목표가 의미 없음 | 1단계: 기준선 측정. 2단계: ≤1.00× |
| rag-c1 TTFT | ≤1.03× | 대형 모델의 잔여 격차 7–10 %는 prefill GEMM·attention 비용이다. 출력 불변 레버(2,048행, attention 타일)만으로는 ≈3–5 %로 추정 [I] | 출력 불변: ≤1.05×. 승인 레버 포함: ≤1.03× |
| rag-c8 TTFT p95 | ≤1.20× | 14B의 p95는 "wave 마지막 prompt의 대기 = 앞선 prompt들의 비용 합"이라 토큰당 비용에 비례한다. 스케줄러만으로는 줄지 않는다 | 출력 불변: ≤1.30×. 승인 레버 포함: ≤1.20× |
| rag-c8 TPOT | ≤1.00× | 스텝 시간 예산형 burst로 가능. 단 TTFT p95와 맞바꾼다 | ≤1.03×, TTFT p95 회귀 ≤3 % |
| mid-c32 TTFT p95 | ≤1.20× | 측정이 오래됨 | 재측정 후 설정 |
| 14B reason-c32 (기본 KV 설정) | ≥1.00× | KV 필요 시 할당으로 가능 | 유지 |
| 32K TTFT | ≤1.10× | vLLM 기준선이 없음 | 기준선 측정 후 설정 |

### 검토 4 — 결정 항목

| # | 결정 | 영향 | 권고 |
|---|---|---|---|
| D1 | Qwen3 split-K 재anchor 재개 (11-12에 구조적 한계로 종료) | Qwen3 5개 모델의 출력 바이트가 바뀐다. reduction이 layer·step당 약 100 µs → Qwen3-8B 1,024행 스텝(≈67 ms)의 약 5 % [I] | **보류.** Phase 3의 출력 불변 레버를 먼저 측정하고, 그 뒤에도 rag-c1 > 1.05×이면 재개를 요청한다 |
| D2 | GPU sampler를 기본값으로 | 같은 seed의 sampled 출력이 버전 간에 바뀐다(배치 불변성은 유지). seed 재현성에 의존하는 사용자에게는 호환성 변경이다 | **2단계로 나눈다.** 먼저 바이트를 유지하는 CPU 개선(2.1 행 단위 선택 + 2.3 부분 정렬)을 한다. GPU sampler는 opt-in으로 측정한 뒤 기본값 여부를 결정한다 |
| D3 | 출력이 바뀌는 커널의 채택 기준 | Phase 3·4의 B 항목 전부 | 제안: invariance 54/54 필수, GSM8K ≥ vLLM − 1.0, HF 첫 토큰 일치 ≥ 17/18, HF 32토큰 일치 ≥ 현재 − 2, api_check 40/40 |
| D5 | 샘플링 RNG 키에서 서버 요청 ID(`cmpl-N`, 도착 순서) 빼기 | 지금은 동시 요청에서 같은 seed가 다른 출력을 낸다(같은 바이너리 두 실행에서 192건 중 16–29건). 키를 `seed`(+ 요청 내 선택지)로 바꾸면 재현되지만 모든 sampled 출력이 바뀐다 | 권고: seed가 주어진 요청만 seed로 키를 잡고, seed 없는 요청은 지금처럼 둔다. 2026-12-07 발견 |
| D6 ✅ 2026-12-07 채택 | 긴 문맥 서버의 기본 step 옵션을 mid512(decode 중 512행, idle 1,024행)로 | 4090·0.5B에서 rag 지표 전부 vLLM 이상, 짧은 prompt TTFT +1 ms. 출력 불변 | 권고: A100·7B·14B에서 같은 비교 후 채택 |
| D7 ✅ 2026-12-07 채택 | 긴 문맥 서버 기본 prefill 순서를 shortest-first로 | 4090·0.5B rag-c8 TTFT p50 −31 %, p95 −17 %, TPOT +2 %, 출력 불변 | 권고: D6과 함께 A100에서 확인 후 채택 |
| D8 ✅ 2026-12-07 채택 | prefix cache 사용 시 `--prefix-cache-inflight wait-v1`을 기본으로 | 콜드 웨이브 TTFT p95 −34 %, 출력 불변 | 권고: 채택 |
| D4 | 비교 기준 vLLM 버전 | 목표 판정 자체가 바뀐다 | 0.27.1을 연속성 기준으로 유지하고, 최신 vLLM은 별도 실험으로 등록한다. 기준 교체는 결과를 본 뒤 결정한다 |

---

## 3. 진행 현황 (2026-12-07, GPU 없이 로컬에서 진행)

| Phase | 완료 | 내용 | 검증 |
|---|---|---|---|
| 0 | 0.2 | GPU 4·5의 Coder-7B 비교와 11-02 mid/rag 표에 경고·재측정 주석 | 문서 |
| 1 | 1.1 | aging override가 decode 행을 1개로 줄이던 문제 수정, `aging_overrides` 카운터 | 단위·시뮬레이션 테스트(이전 규칙이면 실패) |
| 2 | 2.3 | CPU sampler 정렬을 u128 키 정렬과 top-k 부분 정렬로 교체, 바이트 동일 | 비트 비교 테스트, M4에서 정렬 10.5 → 0.3–3.1 ms/행 |
| 2 | 2.6 | 검토 후 보류 (스텝당 약 3 µs) | — |
| 2 | 2.1, 2.3(추가) | sampled 행이 스텝 전체를 CPU·eager로 보내던 문제 수정(행 단위 선택), BF16 버킷 정렬과 exp 재사용, 병렬 사전 패스 | **RTX 4090·Qwen2.5-0.5B: sampled-c8 95 → 1,039 tok/s, sampled-c32 97 → 1,549 tok/s**, greedy 동일, 출력 바이트 동일(c1·greedy) |
| 2 | 2.2 (opt-in) | GPU sampler 커널(`RILEY_GPU_SAMPLING=1`): temperature·top-p·ID 오름차순 누적, 난수 워드는 호스트 Philox 스트림에서 | **4090·0.5B: sampled-c8 1,050 → 3,377 tok/s(TPOT 2.30 ms, greedy 1.86), sampled-c32 1,705 → 12,041 tok/s**. CPU sampler와 첫 토큰 분포 TVD 0.000–0.065, GPU 테스트 통과. 출력이 CPU sampler와 달라 기본값은 D2 결정 |
| 2 | 2.4, 2.5 | 2.4: GPU 사용률 94–98 %라 이득 상한 2–6 %로 보류. 2.5: `packed-async`는 스텝 그래프와 함께 쓸 수 없어 해당 없음 | 측정·서버 검증 |
| 1 | 1.1 검증, 1.2 분석 | 긴 prompt 셀에서 aging 수정의 효과 없음(드물게 발동). 1.2는 꺾이는 점 분석 결과 기존 burst 옵션과 거의 같아 Phase 3로 넘김 | 4090 ab3: 5셀 출력 동일 |
| 5 | 5.4 검토 | 청크마다 게시·채택이 이미 되어 256행 스텝에서는 중복이 적음 → 보류 | 코드 검토 |
| 1 | 1.3 측정 | 같은 바이너리 step 옵션 비교: burst는 긴 prompt TTFT를 vLLM보다 낮추지만 rag-c8 TPOT 1.10배. **decode 중 512행·idle 1,024행(mid512)은 rag-c1·c8의 TTFT·TPOT 모두 vLLM 이상** | 4090 ab7·ab9, 출력 동일 → 기본값 제안 D6 |
| 4 | 4.3 측정 | decode nsys: 층 GEMM이 대역폭의 약 60 %, 작은 projection이 개당 11 µs, split-K reduce 스텝당 94 µs → 작은 모델 TPOT 개선 여지 최대 약 20 % | 4090 nsys |
| 4 | 4.4 조사 | speculative는 WorkItem(토큰 1·출력 1) 스키마부터 바꿔야 하는 여러 날 작업 | 코드 조사 |
| 5 | 5.1 구현, 5.2 측정 | 32K fixed-tile 프로파일(`native-bf16-prefix-32k-tile-v1`, opt-in)과 측정 형상 검증. **TTFT page 대비 3–5배, vLLM 대비 1.03–1.11배(c1)**. 24K 검색 실패는 page도 같아 모델 한계로 정정 | 4090 ab8·vllm-32k |
| 3 | 3.1 구현 | 2,048행 prefill 스텝: 2행/스레드 플래너 + 런타임·서버 상한(fixed-tile 한정). GPU 테스트로 모든 행 바이트 동일 확인, 서버 출력 동일. 4090·0.5B에서는 속도 이득 없음(1,024행 GEMM이 이미 효율적, 2,048행 등가 표 없음) → A100·7B–14B에서 표와 함께 판정 | 4090 GPU 테스트, ab10 |
| 4 | 4.2 구현 | page-v1 tensor-core producer를 persistent grid로(바이트 동일). 32K page 서버 short-c8 처리량 +13 %, TPOT −12 % | 4090 GPU 테스트 5종, ab11 |
| 3 | 3.2 실험 | Q 타일 128(KV 타일 고정) 빌드: **출력 바이트 동일 확인**(5셀). 4090·0.5B에서는 decode +9 % 느림 → 기본 64 유지, prompt 전용 128 혼합안은 A100 과제 | 4090 ab12 |
| 1 | 1.5, 1.6 구현 | `--prefill-order shortest-first-v1`: **rag-c8 TTFT p50 55.7 → 38.7 ms(vLLM 58), p95 117 → 97 ms**, mixed-c8 p50 −33 %, 출력 동일(D7 제안). `--admission-lookahead N`: KV 압박에서 중앙값 −41 %·tail +5–16 %라 opt-in | 4090 ab13·ab14 |
| 2 | 2.7 일부 | sampled 행 logits를 연속 범위로 한 번에 다운로드: sampled-c32 +4.5 % | 4090 ab15 |
| 5 | 5.3, 5.5 | load.py에 출력 길이·decode 시간 분리 지표 추가. 32K 형상은 스텝 ≤256행이라 넓은 스텝 정책 적용 불가 | 코드·검토 |
| 5 | 5.4 구현 | `--prefix-cache-inflight wait-v1`: 같은 prefix를 계산 중인 요청을 기다렸다가 블록 채택. 공유 prefix 콜드 웨이브 TTFT p95 −34 %, 처리량 +11 %, 출력 동일(D8 제안) | 4090 ab16 |
| 0 | 발견 | API 기본 temperature 1.0 경로가 greedy 대비 44배 느렸음. sampled 출력이 동시 요청에서 재현되지 않음(RNG 키에 도착 순서 ID) → D5 | 4090 측정 |

전체: `cargo test --workspace` 879 통과, `cargo test -p riley-server --features server` 163 통과,
clippy(워크스페이스 all targets, `riley-server --features server`, 호스트의 `cuda,server` 빌드) 경고 0,
GPU 테스트 `bf16_sample_gpu` 통과(4090). A100에서의 검증은 남아 있다. 각 phase의 체크리스트에
남은 항목과 (GPU) 표시가 있다.

## 4. RTX 4090 vLLM 비교 (2026-12-07, Qwen2.5-0.5B, vLLM 0.27.1, rvvr 2회 평균)

Riley / vLLM. 처리량은 높을수록, 나머지는 낮을수록 Riley가 좋다. 4090 수치라 A100 문서 수치와 직접 비교하지 않는다.

| 셀 | 처리량 tok/s | TTFT p50 ms | TTFT p95 ms | TPOT p50 ms | E2E p50 ms |
|---|---|---|---|---|---|
| closed-c1 | 551 / 507 (1.09) | 2.6 / 8.9 | 2.7 / 97.9 | 1.8 / 1.7 (1.07) | 116 / 115 |
| closed-c8 | 4,185 / 3,660 (1.14) | 4.5 / 15.6 | 5.1 / 24.8 | 1.9 / 1.9 (0.97) | 122 / 136 |
| closed-c32 | 14,516 / 12,614 (1.15) | 5.3 / 26.3 | 8.0 / 33.0 | 2.1 / 2.1 (0.99) | 138 / 161 |
| rag-c1 | 456 / 471 (0.97) | 38.3 / 33.5 (**1.14**) | 39.9 / 113.7 | 1.9 / 1.8 (1.08) | 262 / 252 |
| rag-c8 | 1,917 / 1,738 (1.10) | 90.2 / 57.6 (**1.57**) | 166 / 277 | 2.8 / 3.4 (0.82) | 403 / 438 |
| reason-c8 | 3,706 / 3,529 (1.05) | 4.2 / 9.4 | 4.5 / 13.8 | 2.0 / 2.0 (1.01) | 1,162 / 1,163 |
| sampled-c1, CPU sampler | 322 / 431 (**0.75**) | 3.9 / 7.9 | 4.3 / 46.3 | 3.1 / 1.8 (**1.72**) | 198 / 121 |
| sampled-c8, CPU sampler | 966 / 2,869 (**0.34**) | 13.5 / 13.0 | 22.7 / 21.6 | 8.3 / 2.1 (**3.89**) | 542 / 148 |
| sampled-c32, CPU sampler | 1,653 / 6,277 (**0.26**) | 34.1 / 27.1 | 51.4 / 201.6 | 19.1 / 2.4 (**7.91**) | 1,181 / 181 |
| sampled-c1, GPU sampler (opt-in) | 448 / 448 (1.00) | 3.1 / 8.1 | 3.2 / 81.6 | 2.2 / 1.8 (**1.24**) | 143 / 121 |
| sampled-c8, GPU sampler | 3,380 / 2,066 (1.64) | 5.3 / 13.0 | 6.0 / 22.8 | 2.3 / 2.1 (**1.08**) | 151 / 147 |
| sampled-c32, GPU sampler | 11,928 / 7,180 (1.66) | 6.1 / 31.4 | 6.6 / 443.6 | 2.6 / 2.4 (**1.06**) | 167 / 184 |

- 수정 전 HEAD의 sampled-c8은 95 tok/s로 vLLM의 약 1/30이었다. 해당 측정 당시 기본 CPU sampler 경로는 1/3, GPU sampler는 처리량·TTFT에서 앞서지만 TPOT은 6–24 % 뒤진다.
- vLLM은 같은 셀에서도 실행마다 차이가 컸다(closed-c8 처리량 2,675 vs 3,660, sampled-c32 TTFT p95 444 vs 202 ms). 비율은 두 번의 rvvr 평균으로만 읽는다.
- 남은 격차: sampled TPOT(GPU sampler 커널 비용, 행당 블록 1개·18회 전체 패스), 긴 프롬프트 TTFT p50(rag-c1 1.14, rag-c8 1.57 — Phase 3의 prefill 비용).

## 남은 항목의 상태 (2026-12-07)

| 상태 | 항목 |
|---|---|
| A100 필요 — 사용자가 아직 허용하지 않음 | 0.5 기준선, 3.1·3.2의 7B–14B 판정과 혼합 타일 전제 확인, 4.3 큰 모델 측정, 5.2 7B, 5.6 |
| 출력 변경 — 사용자 결정으로 보류 | 2.2 기본값(D2), D5, 3.3, 3.4(D1), 4.1·4.3 구현(D3) |
| 여러 날 작업 — 별도 세션 카드로 분리 | 1.4 KV 필요 시 할당·preemption, 2.4 비동기 스케줄링(device 토큰 피드백), 4.4 speculative(4.5는 그 뒤) |
| GPU 2장 필요 | 4.6 텐서 병렬 |
| 측정 결과 이득이 작아 보류 | 2.6, 4.1 상한 (2.4는 상한 2–6 %로 측정, 위 세션으로 분리) |
| 계약 파일이라 해당 없음 | 0.1의 `matrix.yaml` (셀은 `compare.py`에 등록) |

## 5. 진행 순서와 의존성

```text
Phase 0 (기준) ──┬─> Phase 1 (스케줄러) ──┐
                 ├─> Phase 2 (호스트/샘플링) ─┼─> GPU 검증 묶음 1
                 │                            │
                 └─> Phase 3 (prefill) ─> Phase 4 (decode/spec) ─> Phase 5 (장문/에이전트)
```

GPU 없이 바로 착수할 수 있는 순서:

1. Phase 0의 0.1–0.4 (등록·문서)
2. Phase 1의 1.1 aging 수정
3. Phase 2의 2.3 CPU sampler 부분 정렬과 2.1 행 단위 샘플링 선택
4. Phase 1의 1.2·1.3 스텝 시간 예산형 burst
5. Phase 1의 1.4 KV 필요 시 할당 설계
6. Phase 2의 2.4 비동기 스케줄링 설계

## 6. 공통 원칙

- 기존 계약을 유지한다.
  - batch invariance 54/54
  - 승인 없는 출력 바이트 변경 금지
  - GSM8K
  - api_check 40/40
  - rvvr 교차 2회 측정
  - 사전 등록과 실패 기록 보존
- 각 작업에 **A(출력 바이트 불변)** 또는 **B(출력 변경, 사용자 승인 필요)** 를 표시한다.
- 측정 금지 GPU: aws-a100의 4·5번(vLLM 비정상). 작업은 6·7번에서 한다.
