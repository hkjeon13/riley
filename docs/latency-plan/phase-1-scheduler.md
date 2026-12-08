# Phase 1 — 스케줄러

[← 계획 개요](README.md)

## 체크리스트

4090·7B BF16의 40ms 설정은 긴 입력 C8에서 처리량이 9.4% 높고 첫 토큰 p95가 5.2% 짧았다. 첫 토큰 중앙값은 16.1% 길어 선택 옵션으로 둔다. KV swap은 8개 버퍼 복원 조건에서 바이트 보존을 확인했다. [7B 교대 측정과 KV 복사 시간](../../benchmarks/evidence/20261208-remaining-4090/README.md)

범례: `[x]` 완료, `[ ]` 미완료, `[~]` 검토 후 보류. (GPU)는 GPU가 있어야 할 수 있는 항목이다.

- 1.1 aging override 수정
  - [x] aged prompt가 decode 행이 남긴 자리만 쓰도록 변경. decode 행이 스텝을 다 채울 때만 1/8을 확보한다 — `aged_prefill_tokens`, [scheduler.rs](../../crates/riley-scheduler/src/scheduler.rs) (2026-12-07)
  - [x] 단위 테스트 `aged_prompt_takes_only_what_decoding_rows_leave`, 시뮬레이션 테스트 `aged_prompt_behind_other_prompts_keeps_every_decoding_row`. 이전 규칙(budget − 1)이면 실패함을 확인했다
  - [x] 기존 `aging_prevents_prefill_starvation_under_a_one_token_budget` 통과 (1행 스텝 굶주림 방지 유지)
  - [x] 스케줄러 지표 `aging_overrides` 카운터 추가 (`SchedulerMetricsSnapshot`)
  - [x] 서버의 `/metrics`와 종료 스냅샷이 `counters.aging_overrides`를 노출한다. 기존 soak 기록에는 이 필드가 없어도 재생할 수 있다. [API](../api.md)
  - [x] (GPU, RTX 4090, Qwen2.5-0.5B, 8K 문맥 서버, base → cand3) rag-c1/c8/r3/c32·reason-c8 모두 차이 없음: rag-c8 TPOT 2.84 → 2.83 ms, ITL p99 3.5 → 3.5 ms, rag-c32 ITL p99 3.8 → 3.7 ms. 증거: `evidence/ab3-long`
  - [x] 해석: prefill 후보는 `ready_since_ns`(스케줄될 때마다 갱신) 순으로 돌아가며 뽑히므로, 다른 prompt 뒤에서 100 ms 이상 한 번도 스케줄되지 않는 경우가 드물다. 수정은 그 드문 경우의 decode 굶주림을 막는 안전장치로 남고, 측정 가능한 지연 개선은 아니다
- 1.2 스텝 시간 예산형 prefill 폭
  - [x] 사전 분석(2026-12-07): 스텝 시간은 대략 `max(가중치 읽기 시간, 행당 비용 × 행 수)`의 꺾인 선이다. 문서 값으로 7B·A100은 decode만 ≈12 ms, 행당 ≈0.065 ms라 꺾이는 점이 약 185행이다. 지금 기본 256행이 이미 그 근처라서, decode 행이 있을 때 이보다 넓히면 TPOT가 행 수에 비례해 늘고(burst의 rag-c8 TPOT 16.6 → 19.6 ms) 좁히면 prefill만 느려진다. 그래서 1.2의 이득은 "decode 행이 있는 동안 꺾이는 점까지만, 없으면 최대"로 정리되며, 이는 `--prefill-burst-max-decode-rows 0` + 꺾이는 점 = steady budget과 거의 같다. 남은 rag-c8 tail은 토큰당 prefill 비용(Phase 3)의 문제다
  - [x] 4090·0.5B에서 1–512행 prefill 전용 `rows → step ms` 표를 11개 bucket별로 측정했다. [후속 측정](4090-followup.md#phase-1-스케줄러-관측)
  - [x] 4090에서 prefill·mixed·decode GPU 스텝 비용을 분리 측정했다. 서버는 준비 요청의 prefill 측정값을 채우고 실행 중 mixed 스텝 실측값으로 보정한다. [측정 조건](../../benchmarks/evidence/20261208-step-time-4090/README.md)
  - [x] 명시적 `--step-time-target-ms`와 CLI·스케줄러 단위/통합 테스트. 단일 GPU용으로, 순수 decode와 prefill에서는 기존 예산을 사용한다.
  - [x] 측정한 도착 시각과 토큰 길이로 실제 플래너에 rag-c8·rag-r3를 재생했다. [재생 도구](../../crates/riley-scheduler/examples/step_time_replay.rs)
  - [x] (GPU, 4090) 기준 정책과 3ms 정책을 ABBA로 비교하고 4·5·6ms를 별도 선별했다. 3·4·5ms는 스트리밍 간격을 줄였으나 rag-c8 첫 토큰 지연 p95 조건을 넘었다. 6ms 교대 재확인에서 처리량은 기준 1,936, 후보 1,935 tok/s였다. 시간 예산은 명시 옵션으로 유지한다. [교대 측정](../../benchmarks/evidence/20261208-step-time-4090/README.md)
  - [x] 일반 준비 요청 후에 비용 표를 채우도록 순서를 변경했다. 6회 교대에서 rag-c1 TPOT p50은 기준·3ms·6ms가 모두 1.91ms였고, rag-c8 첫 토큰 지연은 각각 96·339·97ms(p95)였다. [최종 확인](../../benchmarks/evidence/20261208-step-time-4090/README.md#startup-order-follow-up)
- 1.3 긴 문맥 서버 burst 기본화
  - [x] (GPU, 4090, 0.5B, 같은 바이너리 옵션만 교대 6회, 출력 6회 모두 동일) steps of 256 → burst(decode 중에도 1,024) / idle(decode 없을 때만 1,024): rag-c1 TTFT p50 38.3 → 31.8 / 31.9 ms(vLLM 33.5), rag6k-c1 67.0 → 58.0 / 58.2, rag-c8 TTFT p50·p95 96·182 → 39·96 / 85·163(vLLM 58·277), rag-c8 TPOT 2.80 → 3.74 / 2.82(vLLM 3.4), closed-c8 변화 없음. burst를 켜면 긴 prompt TTFT가 vLLM보다 앞서지만 rag-c8 TPOT가 vLLM의 1.10배가 된다. 증거: `evidence/ab7-burst`
  - [x] 중간값 측정(ab9, 같은 바이너리 교대 6회, 출력 동일): decode 중 512행·없을 때 1,024행(`--prefill-burst-steady-budget 512 --prefill-burst-max-decode-rows 0`, 버킷에 384·512 포함)이 rag-c1 TTFT 31.8 ms(vLLM 33.5), rag-c8 TTFT p50·p95 57·117 ms(vLLM 58·277), rag-c8 TPOT 3.36 ms(vLLM 3.4), ITL p99 5.7 ms(burst 9.8)로 rag 지표 전부에서 vLLM 이상이다. 대가로 closed-c8 TTFT p50이 4.5 → 5.5 ms(vLLM 15.6)가 된다. 384는 rag-c8 TTFT p95 158 ms로 덜 좋다. 증거: `evidence/ab9-mid`
  - [x] D6 채택(2026-12-07, 사용자): `native-bf16-varlen-v1`에서 `--max-sequence-tokens` 1,025–8,192이고 step 옵션이 없으면 mid512 — [inference_profile.rs](../../crates/riley-server/src/inference_profile.rs) `LONG_CONTEXT_STEPS`. CLI 테스트 추가. A100·큰 모델 확인은 남는다
  - [x] 명시 옵션과 D6·D7 기본값을 교대 4회 비교했다. rag-c1·rag-c8·closed-c8의 출력이 각각 16·64·192건 모두 일치했다. [ab17 결과](../../benchmarks/evidence/20261207-latency-4090/evidence/ab17-defaults.summary)
- 1.4 KV 필요 시 할당 + preemption
  - [~] **별도 세션으로 분리(2026-12-07, 사용자 결정)**: executor KV swap API부터 필요한 여러 날 작업. 세션 카드 "KV on-demand allocation + swap preemption (1.4)"
  - [ ] 설계 문서 (swap 우선, 재계산은 row kind 보존이 증명된 뒤)
  - [ ] 스케줄러 구현과 불변식 테스트
  - [ ] (GPU) 재계산 KV 바이트 동일 테스트, 14B reason-c32. 12월 8일 사용자 요청으로 이번 평가에서 soak 제외
- 1.5 입장 head-of-line 완화
  - [x] `Scheduler::set_admission_lookahead(n)`, CLI `--admission-lookahead N`(기본 0): KV 여유만 기다리는 맨 앞 요청 뒤에서 지금 들어갈 수 있는 요청을 최대 N개 입장시킨다. 맨 앞 요청이 aging 기준의 10배를 기다리면 건너뛰기를 멈춘다 — [scheduler.rs](../../crates/riley-scheduler/src/scheduler.rs) `next_admissible`. 시뮬레이션 테스트(0이면 건너뛰지 않음, 2면 작은 요청 입장)와 CLI 테스트 추가 (2026-12-07)
  - [x] (GPU, 4090, 0.5B, `--kv-blocks 600`으로 KV 압박, 교대 4회, 출력 동일) mixed-c8(30·3,000단어): TTFT p50 313 → 186 ms(−41 %), 처리량 +2.7 %, TTFT p95 716 → 750 ms(+5 %). rag-c8: 처리량 +4 %, TTFT p50 +2.5 %, p95 584 → 679 ms(+16 %). 중앙값과 처리량을 tail과 맞바꾸므로 opt-in으로 둔다. 증거: `evidence/ab14-lookahead`
- 1.6 prefill 순서
  - [x] `Scheduler::set_prefill_shortest_first`, CLI `--prefill-order shortest-first-v1`(기본 arrival): 남은 prompt 토큰이 적은 순, aging 기준을 넘긴 prompt는 도착 순으로 먼저. 시뮬레이션 테스트(정책에 따라 첫 prefill이 바뀜) 추가 (2026-12-07)
  - [x] (GPU, 4090, 0.5B, 8K 서버 + mid512, 교대 4회, 4셀 출력 동일) rag-c8 TTFT p50·p95 55.7·117 → **38.7·97 ms**(vLLM 58·277), 처리량 +1.3 %, TPOT 3.40 → 3.47 ms; mixed-c8 TTFT p50·p95 14.6·104 → 9.7·85 ms; mixed-r6 p95 44 → 40 ms; closed-c8 같음. 증거: `evidence/ab13-order`
  - [x] D7 채택(2026-12-07, 사용자): D6와 같은 조건에서 `--prefill-order shortest-first-v1`이 기본
  - [x] 4090 실측 도착 시각과 GPU 비용표로 조건부 공정 분배를 재생했다. 모의 C8 TTFT p95는 106→86ms, C32는 577→612ms로 부하에 따라 효과가 달라 최단 잔여 길이 우선을 유지했다. [재생 결과](../../benchmarks/evidence/20261208-remaining-4090/README.md)
- 1.7 plateau 경계 흡수
  - [~] 1.2의 비용표에서 도출한 64·128·192행 경계를 기존 128·192행과 교대 비교했다. 1,280건 출력 일치, C32·혼합 C16 모두 처리량 이득이 없어 기존 경계를 유지한다. [GPU 측정](../../benchmarks/evidence/20261208-remaining-4090/README.md)
- GPU 검증 묶음 1
  - [x] (GPU, 4090·0.5B) 통합 후보의 API 42/42, 구조화 32/32, logprobs 80/80, C8·C32 장문 불변성 각각 54/54, 30분 soak 통과. 짧은 8셀의 처리량 기준 통과. open-r6 TTFT p50은 최초 +3.26%, 추가 교대 포함 +1.89%였다. [후속 회귀 검사](4090-followup.md#출력-일치와-측정-바이너리)

## 목적

prefill과 decode가 스텝을 나누는 방식을 고친다. 대상은 다음 셋이다.

- 긴 프롬프트 부하의 TPOT: rag-c8 ≤1.15×
- 고부하 ITL 스파이크
- KV 대기로 생기는 TTFT tail: 14B reason-c32

이 phase의 모든 작업은 **출력 바이트를 바꾸지 않는다(A).** 스케줄링은 어느 행이 언제 실행되는지만 바꾸고,
배치 불변성 계약 덕분에 행의 산술은 그대로다. 예외는 1.4의 재계산 preemption으로, 별도로 검증한다.

GPU 없이 구현할 수 있다. 검증은 다음 순서로 한다.

1. `crates/riley-scheduler` 단위 테스트
2. agentic-serving에서 쓴 스케줄러 재생 도구로 도착 시각표를 재생해 스텝 구성·대기 시간 비교
3. GPU 검증 묶음

## 현재 구조 ([V])

- 스텝 계획: [scheduler.rs:1790-1970](../../crates/riley-scheduler/src/scheduler.rs).
  1. aging 후보
  2. decode 행 전부
  3. 남은 budget에 prefill
  4. plateau 경계 조정
- burst: decode 행이 `--prefill-burst-max-decode-rows` 이하이고 긴 프롬프트가 있으면 budget을 연다. 열린 뒤에는
  decode 행이 넓은 스텝을 그대로 공유한다(rag-c8 TPOT 16.6 → 19.6 ms, serving-validation).
- 입장: FIFO, KV를 `prompt + max_new_tokens − 1` 만큼 선예약([scheduler.rs:2987](../../crates/riley-scheduler/src/scheduler.rs)).
  preemption은 없다.

## 작업

| # | 작업 | 대상 지표 | 분류 | 크기 |
|---|---|---|---|---|
| 1.1 | aging override 수정 | ITL p99, rag-c8 TPOT | A | 작음 |
| 1.2 | 스텝 시간 예산형 prefill 폭 | rag-c8 TPOT, rag-c1 TTFT | A | 중간 |
| 1.3 | 긴 문맥 서버의 burst 기본화 | 기본 설정 rag 셀 | A | 작음 |
| 1.4 | KV 필요 시 할당 + preemption | 14B reason-c32, 긴 출력 TTFT p95 | A(swap) / 검증 필요(재계산) | 큼 |
| 1.5 | 입장 head-of-line 완화 | 혼합 부하 TTFT p95 | A | 작음 |
| 1.6 | prefill 순서: 남은 토큰 적은 순 + aging | mid/rag TTFT p50–p90 | A | 작음 |
| 1.7 | plateau 경계를 1.2로 흡수 | TTFT p50 | A | 작음 |

### 1.1 aging override 수정

**문제** ([scheduler.rs:1805-1849](../../crates/riley-scheduler/src/scheduler.rs)): prefill이 100 ms 이상 기다리면
`budget − 1`까지 prefill에 주고 decode는 1행만 남는다. 걸린 스텝에서 나머지 decode 행은 토큰을 내지 못한다.
이 일은 격 스텝마다 반복될 수 있다(`aging_override_last_iteration`). 발동 조건은 decode 행이 budget을 채워 prefill이
굶을 때라서, 동시 요청 수가 budget에 가까운 고부하에서만 나타난다.

**변경**:

- aged chunk 상한을 `budget − decode.len()`으로 바꾼다. decode 행은 모두 유지한다.
- prefill 굶주림은 별도 장치로 막는다. decode 행이 budget을 채우더라도 prefill에 최소
  `max(16, steady_budget / 8)` 토큰을 보장하고, 그만큼 decode 행 일부를 다음 스텝으로 미룬다.
- 대안: decode 행 수를 `max_active_sequences`로 이미 제한하고 있으므로 `budget > max_active`를 시작 시 검증하는
  것만으로 굶주림이 사라질 수 있다. 문서의 측정 설정(budget 256, active 32)에서는 aging이 거의 발동하지 않았을
  것이다 [I]. 따라서 우선 **발동 횟수 계측**(`/metrics`에 aging override 카운터)을 넣고, 0.5 기준선에서 실제
  발동 빈도를 본 뒤 정책을 고른다.

**테스트**: decode 행이 budget과 같을 때 aged prefill이 있어도 모든 decode 행이 매 스텝 포함되는지, prefill이 상한
시간 안에 시작되는지.

### 1.2 스텝 시간 예산형 prefill 폭

**문제**: burst는 행 수 기준(256 ↔ 1,024)으로 열고 닫는다. 열려 있는 동안 decode 행은 약 67 ms 스텝을 그대로
기다린다(7B 1,024행). 닫혀 있으면 긴 프롬프트가 256행 스텝으로 쪼개져 TTFT가 늘어난다.

**변경**: 스텝에 넣을 prefill 토큰 수를 "예상 스텝 시간 ≤ T"로 정한다.

- 비용 모델: 모델·GPU별 `rows → step ms` 표. 시작 시 warm-up(`--startup-warmup step-shapes-v1`)에서 bucket마다
  측정해 채운다. 문서 값 예시(7B, A100): 256행 ≈17 ms, 1,024행 ≈67–70 ms.
- T의 결정:
  - decode 행이 0개: T = ∞. 최대 폭(현재 1,024, Phase 3 이후 2,048).
  - decode 행이 있을 때: T = `decode_only_step_ms × (1 + α)`. α는 TPOT 목표에서 역산한다. 예: TPOT 목표가
    vLLM과 동률이면, vLLM이 같은 부하에서 내는 TPOT에 맞는 α를 쓴다.
  - 긴 프롬프트의 TTFT 하한을 보장하기 위해, 같은 프롬프트가 연속 k 스텝 이상 최소 폭에 묶이면 한 번은 넓힌다.
- 기존 `--prefill-burst-*` 옵션은 이 정책의 특수한 경우로 남긴다. 새 옵션 `--step-time-target-ms`를 둔다.

**기대** [I]: rag-c8에서 decode 행이 있는 스텝은 좁히고(TPOT ≈ 256행 수준 16.6 ms), decode가 비는 순간에는
넓힌다. 문서의 rag-c8 lockstep 프로파일(prompt 스텝 12–19회, 이어서 decode 스텝 105–127회)을 보면 prompt
구간과 decode 구간이 분리돼 있다. 그래서 TTFT 손실은 작고 TPOT 이득은 클 것으로 본다.

**검증(GPU 없이)**: 재생 도구로 rag-c8·rag-r3 시각표를 재생해 스텝별 행 구성과 decode 행 대기 스텝 수를 비교한다.
실제 ms는 비용 표로 추정한다.

### 1.3 긴 문맥 서버의 burst 기본화

`--max-sequence-tokens > 1024`이면 1.2의 정책(또는 문서에서 검증한 burst 묶음)을 기본으로 켠다.
`--prefill-burst-min-prompt-tokens 512`의 효과는 이미 측정됐다. 짧은 프롬프트의 비용은 약 0.6 ms였다
(configuration.md). [Phase 0](phase-0-baseline.md)의 0.3과 함께 구현한다.

### 1.4 KV 필요 시 할당 + preemption

**문제**: 입장할 때 `prompt + max_new_tokens − 1` 만큼 블록을 약속한다. `max_tokens`를 크게 잡는 클라이언트(에이전트,
reasoning)는 실제로 쓰지 않을 블록 때문에 다른 요청을 막는다. 문서의 14B reason-c32는 KV 대기로 TTFT p95가 13–27 s였다.

**변경**:

1. 입장은 prompt 블록 + 작은 여유분(예: 1블록)만 예약한다. decode 중 블록 경계에서 추가로 할당한다.
2. 할당에 실패하면 preemption을 한다. 가장 늦게 입장한 요청(LIFO, vLLM과 같은 정책)을 고른다.
   - **swap**: 해당 요청의 KV 블록을 pinned host 메모리로 복사했다가 돌려놓는다. 바이트가 그대로라 출력이
     바뀌지 않는다(A).
   - **재계산**: 블록을 해제하고 나중에 prompt + 생성 토큰을 다시 prefill한다. 메모리 대역폭을 쓰지 않지만 위험이 있다.
3. 재계산의 출력 불변성 문제:
   - 2-KV-head 이하 모델은 생성 행 KV chunk 256, prompt 행 512로 attention 수치가 다르다(main.rs:47-67, lp16).
     생성된 토큰을 prompt 행으로 재계산하면, 위치 256 이후의 그 토큰들이 쓰는 KV와 이후 layer 입력이 달라질 수 있다.
   - 해결: 재계산 행에 원래 행 종류(row kind)를 그대로 붙인다. 플래너는 이미 행 종류로 chunk를 고르므로
     ("a prompt row at position 256 or later is marked whatever step it arrives in"), 이 표식을 "생성 행"으로
     넘기는 경로를 만든다. GPU 테스트로 "decode로 만든 KV == 재계산으로 만든 KV" 바이트 동일을 확인한 뒤 재계산을 허용한다.
     그 전까지는 swap만 쓴다.
4. prefix cache 블록과 공유된 블록은 참조 카운트를 존중한다. 기존 prefix cache 불변식을 유지한다.

**검증(GPU 없이)**: 스케줄러 단위 테스트(할당·해제·preempt·재입장), 재생 도구로 reason-c32의 입장 대기 비교.
GPU 검증: 14B reason-c32를 기본 KV 설정으로 측정하고, 30분 soak에서 블록 누수 0을 확인한다.

### 1.5 입장 head-of-line 완화

`admit_waiting`([scheduler.rs:1602](../../crates/riley-scheduler/src/scheduler.rs))은 맨 앞 요청이 KV 부족이면 멈춘다.
1.4 이후에는 prompt 블록만 예약하므로 거의 사라진다. 남는 경우를 위해 bounded skip을 둔다. 맨 앞 요청이
막혀도 뒤의 요청 최대 k개를 먼저 입장시키고, 맨 앞 요청이 T_skip 이상 기다리면 skip을 멈춘다.

### 1.6 prefill 순서

같은 스텝에 들어갈 prefill 후보를 "남은 토큰 적은 순"으로 정렬하고, aging으로 굶주림을 막는다.

**판정 기준에 명시할 한계**: 한 번에 도착한 wave의 마지막 요청(p100)은 총 작업량이 같아 줄지 않는다.
p50–p90은 줄어든다. wave의 p95는 결국 토큰당 prefill 비용(Phase 3)으로만 줄어든다.

agentic-serving/03에는 관련 기록이 있다. FIFO 계속 처리는 RAG 첫 콘텐츠 p95를 1.019–1.127×까지 줄였지만,
동시에 들어온 긴 요청에서 decode 보호에 실패했다. 조건부 공정 분배 후보도 있다. 1.6은 이 후보와 함께
재생으로 비교한다.

### 1.7 plateau 경계 흡수

`--prefill-plateau-rows 128,192`는 4090에서 측정한 고정 경계다. 1.2의 비용 표가 있으면 경계는 표에서 나온다.
고정 옵션은 호환용으로만 남긴다.

## 완료 기준 (GPU 검증 묶음 1)

- 출력: api_check 40/40, 구조화 32/32·logprobs 80/80 바이트 동일, long check 54/54
- 짧은 8셀 회귀 없음(처리량 −1 % 이내, TTFT p50 +3 % 이내)
- rag-c8 TPOT ≤1.03×, rag-c8 TTFT p95 회귀 ≤3 %
- 14B reason-c32 ≥1.00× (기본 KV 설정)
- ITL p99: rag-c8에서 개선 전 대비 감소
- 30분 soak에서 오류 0, 블록 누수 0

## 위험

- 1.2의 비용 표가 공유 GPU(다른 테넌트 부하)에서 측정되면 틀린다. warm-up 측정의 분산을 기록하고, 분산이 크면
  보수적인 기본값으로 되돌린다.
- 1.4는 큰 구조 변경이다. 기존 스케줄러 불변식 테스트(완료 backlog, 블록 반환)를 먼저 보강한다.
