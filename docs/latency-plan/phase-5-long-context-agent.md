# Phase 5 — 장문 문맥과 에이전트 E2E

[← 계획 개요](README.md)

## 체크리스트

범례: `[x]` 완료, `[ ]` 미완료, `[~]` 검토 후 보류. (GPU)는 GPU가 있어야 할 수 있는 항목이다.

- 5.1 fixed-tile 32K
  - [x] 정정(2026-12-07): 24,083토큰 반복 배경 검색은 page와 fixed-tile **둘 다** 답을 찾지 못했다([02 문서](../agentic-serving/02-prefill-and-reuse.md)). fixed-tile만의 정답성 결함이 아니라 모델 한계 쪽 증거다. 같은 실험에서 211토큰 숫자 검색은 page가 한 자리를 틀리고 fixed-tile이 맞혔다. 8K 초과 fixed-tile은 커널을 바꾸지 않고 서버 검증 규칙만 바꾼 실험 패치(`experimental-long-tile.patch`, 검증 조건 한 곳)로 측정됐다
  - [x] 구현: 측정된 형상만 받는 `fixed_tile_geometry_supported`(≤8K: 스텝 ≤2,048·≤32 슬롯, ≤32K: 스텝 ≤512·≤8, ≤128K: 스텝 ≤32·≤2) — [main.rs](../../crates/riley-server/src/main.rs). opt-in 프로파일 `native-bf16-prefix-32k-tile-v1` = 기존 32K 프로파일 + fixed-tile — [inference_profile.rs](../../crates/riley-server/src/inference_profile.rs). 기존 `native-bf16-prefix-32k-v1`(page)은 그대로다. CLI 테스트 2개 추가, 경계 테스트 갱신
  - [x] 워크스페이스 점검: partial state는 행 × ⌈문맥 / 512⌉ 행이다. 32K·256행이면 16,384행이고, 7B(28 head × 128 × 4 B)에서 약 230 MB다
  - [x] (GPU, 4090, Qwen2.5-0.5B, cand5, page ↔ tile 교대 4회) TTFT p50: 약 7K 토큰 258 → 85 ms, 14K 789 → 201 ms, 28K 2,706 → 546 ms(5.0배), 14K 4동시 3,131 → 785 ms. TPOT도 2.26–4.57 → 2.13–3.89 ms로 줄었다. tile 출력은 두 실행이 서로 같고 page와는 다르다(다른 수치 경로, 예상대로). 증거: `evidence/ab8-32k`
  - [x] (GPU) vLLM 32K 기준선(4090, 0.5B, `--max-model-len 32768`, 2회): TTFT p50 7K 82 ms, 14K 182 ms, 28K 492 ms, 14K 4동시 540 ms. Riley/vLLM: page 3.1–5.5배 → **tile 1.03 / 1.10 / 1.11 / 1.45배**. 4동시 TPOT는 Riley tile 3.89 ms, vLLM 6.7 ms. 증거: `evidence/vllm-32k`
  - [x] 장문 검색 page·tile·HF BF16 SDPA 비교. 동일한 24,083토큰 숫자 검색에서 세 구현 모두 두 값을 복원하지 못했다. [입력과 출력](4090-followup.md#장문-검색과-api)
  - [x] 4090에서 HF·vLLM의 같은 두 입력과 같은 decode 이력에 대해 28개 residual을 비교했다. 네 위치 모두 첫 레이어부터 차이가 났고 top-2 ID·순서는 같았다. [직접 비교](../../benchmarks/evidence/20261208-remaining-4090/README.md#7b-장문-분기의-레이어별-비교). 기존 Qwen2.5-7B 기록에는 5,988·25,028토큰 조회 각각의 마지막 prefill 및 최초 분기 decode에 대해 page·fixed-tile·HF 28개 레이어 비교가 있다. [레이어별 결과](../../benchmarks/evidence/20261124-agentic-serving/register-layer-verified.json)
- 5.2 32K vLLM 기준선
  - [x] 4090·7B 32K 프로파일, 동일 평균 23,039.5토큰 C1 입력에서 fixed-tile의 TTFT·TPOT 중앙값은 vLLM eager의 1.14·1.09배였다. page 64행도 구동했다. [32K 결과](../../benchmarks/evidence/20261208-remaining-4090/README.md#32k-서버의-7b-장문-검색)
  - [x] (GPU, 4090) 4개 셀 측정 — 5.1 항목의 수치
  - [ ] (GPU, A100) 7B로 같은 측정 — **A100 보류**
- 5.3 E2E 지표 분리
  - [x] E2E-fixed / E2E-natural 정의 — 이 문서
  - [x] `load.py` 요약에 `completion_tokens_p50/p95`(출력 길이)와 `decode_p50/p95_ms`(E2E − TTFT)를 추가 (2026-12-07). 길이 차이로 늘어난 E2E를 속도 차이와 구분해 읽을 수 있다
  - [x] 기존 스크립트로 원자료 5회 기동 × 10개 작업을 재계산했다. 길이와 토큰당 시간의 대칭 분해가 저장된 JSON의 관측값과 집계값 모두에 일치했다. [재현 스크립트](https://github.com/hkjeon13/riley/blob/596973bf4146a5f7615a77dcb9295ed319b3bb0f/benchmarks/evidence/20261124-agentic-serving/decompose_natural_final.py) · [결과](../../benchmarks/evidence/20261124-agentic-serving/natural-final-decomposition.json)
- 5.4 진행 중 prefill 블록 공유
  - [x] 코드 검토(2026-12-07): `publish_prompt_blocks`는 prefill 청크가 커밋될 때마다 블록을 게시하고, `adopt_cached_prefixes`는 아직 시작하지 않은(`Admitted`) 요청이 게시된 블록을 가져간다([scheduler.rs](../../crates/riley-scheduler/src/scheduler.rs)). 256행 스텝에서는 같은 prefix의 다음 요청이 앞 요청의 첫 청크 결과를 이미 재사용한다. 중복 계산은 한 스텝에 같은 prefix의 prompt 둘 이상이 함께 들어가는 넓은 스텝(burst 1,024행)에서만 생긴다. 문서상 shared-c32 TTFT p95는 이미 vLLM보다 낮다(33 vs 73 ms, lp13)
  - [x] 구현: `Scheduler::set_prefix_wait_inflight`, CLI `--prefix-cache-inflight wait-v1`(기본 compute). prefix cache가 켜진 상태에서 시작 전 prompt의 다음 전체 블록을, 이미 prefill 중이거나 같은 스텝에서 먼저 뽑힌 prompt가 계산하려 하면 한 스텝 기다렸다가 게시된 블록을 채택한다. aging 기준을 넘기면 기다리지 않으므로, 계산하던 요청이 취소돼도 굶지 않는다 — `waits_for_inflight_prefix`, [scheduler.rs](../../crates/riley-scheduler/src/scheduler.rs). 시뮬레이션 테스트(기다리면 32토큰 채택, 아니면 0)와 CLI 테스트 추가 (2026-12-07)
  - [x] (GPU, 4090, 0.5B, mid512 + prefix cache, 매번 새 서버, 공유 2,000단어 prefix 16개 동시 도착, 교대 6회, 출력 동일) TTFT p50 36.2 → 30.7 ms, p95 59.0 → 38.9 ms(−34 %), 처리량 +11 %, ITL p99 6.1 → 3.5 ms. 증거: `evidence/ab16-inflight`
  - [x] D8 채택(2026-12-07, 사용자): `--prefix-cache-blocks`가 있으면 `wait-v1`이 기본, `--prefix-cache-inflight compute`로 끌 수 있다
- 5.5 장문 prefill 청크 정책
  - [x] 검토(2026-12-07): 최초 32K 측정에서는 256행이 상한이었다. 후속 측정에서 decode가 없을 때만 512행을 쓰는 설정을 검증했다. 8K 서버에서는 Phase 1의 mid512가 이 역할을 한다(rag 지표 전부 vLLM 이상)
  - [x] 32K tile의 명시적 스텝 상한을 512행으로 확장했다. 프로파일 기본 스텝은 256행이다. 256행과 idle 512행의 할당량, 긴 입력 TTFT, 출력 동일성을 측정했다. [형상별 결과](4090-followup.md#phase-5-32k-prefill)
- 5.6 출력 길이 차이 조사
  - [~] 관찰된 차이(Riley가 32–40토큰 더 생성)는 Qwen 7B·Coder-7B·3B의 에이전트 최종 답변에서 나왔다. 12월 8일에는 7B와 HF·vLLM 환경으로 등록된 두 조회 분기를 대조했다. 전체 에이전트 자연 종료 재현과 원인 규명 결과는 수치 변경 제안(출력 변경, 보류)으로 이어진다 — **A100·결정 보류**
  - [ ] (GPU) 분기 위치 top-2 logit 분포, layer별 hidden 비교

## 목적

1. 32K 이상 장문에서 vLLM과 비교할 수 있는 상태를 만든다. 지금은 vLLM 기준선이 없고 page-v1이 느리다.
2. 에이전트 워크로드의 E2E를 속도 요인과 출력 길이 요인으로 나눠 측정한다.
3. 동시에 도착한 같은 prefix의 prefill 작업을 공유한다.

## 근거 (문서)

- `native-bf16-prefix-32k-v1`(page attention, 활성 슬롯 8, KV 4,096블록, prefix 2,048블록)
  ([configuration.md](../configuration.md#execution-options)):
  - Qwen 30,828토큰 요청의 첫 콘텐츠: page 21.90 s, fixed-tile 3.71 s
  - Llama 112,106토큰: 339.51 s → 97.39 s
  - fixed-tile 장문은 Qwen 24K 반복 문맥에 넣은 두 값을 찾지 못해 승격이 보류됐다
    ([agentic-serving README](../agentic-serving/README.md))
- 30,256토큰을 재사용하면 30,828토큰 후속 요청의 첫 콘텐츠가 21.89 s에서 0.74 s로 줄었다. prefix 재사용이 장문에서 결정적이다.
- 에이전트 자연 종료(Qwen 7B, 긴 이력): 완료 p95 Riley 3.81 s vs vLLM 3.37 s. 분해하면 출력 길이 기여 +391 ms, 토큰당 시간
  기여 −15 ms다. 최종 요청의 첫 콘텐츠도 448 vs 377 ms(+72 ms)로, prefill 격차가 남아 있다
  ([03-mixed-scheduling.md](../agentic-serving/03-mixed-scheduling.md)).
- 출력 길이 차이의 배경: 긴 문맥 HF 일치가 Riley 12/18, vLLM 16/18(Qwen2.5-7B, serving-validation)로, 원인은 밝혀지지 않았다.

## 작업

| # | 작업 | 분류 | 대상 |
|---|---|---|---|
| 5.1 | fixed-tile 32K 승격 (정답성 원인 규명) | A 또는 B | 32K TTFT |
| 5.2 | 32K vLLM 기준선 | 측정 | 판정 가능성 |
| 5.3 | E2E 지표 분리 | 측정 정의 | 보고 정확성 |
| 5.4 | 진행 중 prefill 블록 공유 | A | 동시 도착 shared/agent TTFT |
| 5.5 | 장문 prefill 청크 정책 | A | 32K TTFT, 다른 사용자 TPOT |
| 5.6 | 출력 길이 차이 조사 (품질 트랙) | 조사 | 자연 종료 E2E |

### 5.1 fixed-tile 32K 승격

- fixed-tile은 현재 8,192 문맥에서 검증됐다(`FIXED37_MAX_SEQUENCE_TOKENS = 8_192`, main.rs:44).
- 24K 반복 문맥 실패의 원인 후보:
  - (a) 모델 자체의 장문 한계. 같은 입력의 HF/vLLM 결과와 비교하면 판별된다.
  - (b) 8K를 넘는 위치의 RoPE·chunk 경계 처리 오류
  - (c) partial-state merge의 수치 문제(많은 chunk)
- 순서:
  1. GPU 없이 확인할 수 있는 것부터 본다. 8K 초과 위치에서 RoPE 위치 계산, chunk 수 상한, merge 누적 형식(FP32)을 코드에서 점검한다.
  2. GPU에서 같은 입력을 HF(SDPA, BF16)·vLLM·Riley page·Riley fixed-tile로 돌린다. 마지막 layer hidden의 차이를 위치별로 기록한다.
  3. (a)이면 문서화하고 승격한다. (b)·(c)이면 수정한다. 수정이 출력을 바꾸면 B로 처리한다.
- 승격 후 32K 프로파일의 기본 attention을 fixed-tile로 바꾸고, page-v1은 비교용으로 남긴다.

### 5.2 32K vLLM 기준선

- 같은 KV 예산(토큰 수), 같은 활성 슬롯, prefix cache를 양쪽 다 켠다. vLLM chunked prefill 기본값을 기록한다.
- 셀:
  - cold 30K 1건
  - 30K + 재사용 후속 요청
  - 8개 세션 교대(agentic 재생)
  - Copilot 표본 재집계 셀(agentic-serving/05)
- 이 결과로 [README](README.md)의 32K 목표(현재 "측정 후 설정")를 확정한다.

### 5.3 E2E 지표 분리

모든 보고에서 E2E를 둘로 나눈다.

| 지표 | 정의 | 용도 |
|---|---|---|
| E2E-fixed | 출력 길이를 고정(`ignore_eos`, 같은 max_tokens)한 요청의 완료 시간 | 엔진 속도 비교 |
| E2E-natural | 자연 종료 완료 시간 + 출력 토큰 수 분포 | 사용자 경험, 품질 포함 |

E2E-natural에는 agentic-serving/03의 대칭 분해(길이 기여 / 토큰당 시간 기여)를 함께 싣는다. 길이 기여는 속도 작업의
목표에서 뺀다.

### 5.4 진행 중 prefill 블록 공유

- 현재 prefix cache는 prefill 스텝이 끝난 블록만 게시한다(scheduler.rs:1652-1732, `publish_prompt_blocks` 1695).
  같은 시스템 프롬프트로 동시에 도착한 요청 N개는 각자 prefill한다.
- 변경: 입장 시 아직 계산 중인 블록과 prefix가 일치하면, 그 블록이 게시될 때까지 해당 요청의 prefill을 기다리게 한다
  (해당 위치만). 기다리는 시간과 재계산 시간 중 작은 쪽을 고른다.
- 출력: prefix cache는 이미 "재사용 블록 = 같은 바이트"를 보장한다(prefix-cache.md). A다.
- 대상: shared-c32 cold-start wave, 에이전트 다중 세션이 같은 도구 설명을 공유하는 경우.

### 5.5 장문 prefill 청크 정책

- 30K 프롬프트 하나가 다른 사용자의 decode를 막지 않도록 [Phase 1](phase-1-scheduler.md)의 1.2 스텝 시간 예산을 적용한다.
- 32K tile 프로파일의 기본 budget은 256행이다. 4090에서 decode 행이 없을 때 512행을 쓰는 설정을 측정했다. 2,048행 적용은 추가 workspace와 장문 검증이 필요한 계획 항목이다.
- agentic-serving에서 측정한 "다른 사용자의 콘텐츠 간격 p95 5 % 보호 한도"를 판정 기준으로 쓴다.

### 5.6 출력 길이 차이 조사 (품질 트랙, 속도 목표 아님)

- 자연 종료에서 Riley가 더 길게 쓰는 사례(185 vs 153, 176 vs 136 토큰)는 greedy 경로의 near-tie 분기에서 시작된다.
- agentic-serving/03에는 관련 기록이 있다. 7B 생성 행 점수 반올림 한 곳을 바꾸면 독립 모델 일치가 3 → 9건으로 늘었지만,
  기존 정답 한 건을 잃어 승격에 실패했다.
- 조사 범위:
  - 분기 위치에서 Riley/HF/vLLM의 top-2 logit 차이 분포
  - 분기 원인이 attention, GEMM, norm 중 어디인지 layer별 hidden 비교로 확인
- 결과가 수치 변경 제안으로 이어지면 D3 기준과 사용자 승인으로 처리한다. 이 항목의 성공 기준은 속도가 아니라
  "원인 구간 특정"이다.

## 완료 기준

- 32K: fixed-tile 정답성 원인 특정, vLLM 기준선 확보, 32K TTFT·TPOT 비율 보고
- E2E: 모든 보고서에 E2E-fixed / E2E-natural 분리 적용
- 5.4: shared-c32 cold-start TTFT p95 개선, 출력 바이트 동일
- 5.6: 분기 원인 구간 보고서

## 위험

- 32K vLLM 기준선은 A100 40GB에서 메모리 설정에 민감하다. 양쪽의 KV 토큰 수를 시작 로그로 확인하고 기록한다.
- 5.4의 대기 정책이 잘못되면, 계산 중인 요청이 취소될 때 기다리던 요청이 굶는다. 취소 시 즉시 재계산으로 전환한다.
