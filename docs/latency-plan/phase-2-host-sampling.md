# Phase 2 — 호스트 오버헤드와 샘플링

[← 계획 개요](README.md)

## 체크리스트

범례: `[x]` 완료, `[ ]` 미완료, `[~]` 검토 후 보류. (GPU)는 GPU가 있어야 할 수 있는 항목이다.

- 2.1 행 단위 샘플링 선택
  - [x] 구현: 스텝은 GPU greedy(그래프 재생)로 두고, 샘플링·penalty·종료 토큰 마스크가 있는 행만 자기 logits 행을 `download_greedy_row_logits`로 받아 CPU sampler로 보낸다. graph-owned `decode_graph` 모드는 행을 돌려받을 수 없어 기존 스텝 단위 규칙을 유지한다 — `sampling_selection_for_plan`, `device_token`, [engine.rs](../../crates/riley-server/src/engine.rs) (2026-12-07)
  - [x] 부수 효과: C02 감사 레인의 "요청 때문에 스텝 전체가 CPU로 간 경우(request-induced fallback)" 이벤트가 더 이상 생기지 않는다. 스텝이 CPU로 가지 않기 때문이다
  - [x] (GPU, RTX 4090, Qwen2.5-0.5B, base → cand2) sampled-c1 출력 64건 × 4회 바이트 동일, greedy-c8 192건 × 4회 동일. sampled-c1 81 → 322 tok/s, sampled-c8 96 → 654 tok/s(TPOT 82 → 12 ms), sampled-c32 98 → 735 tok/s(TPOT 324 → 43 ms). 증거: 호스트 `/data/psyche/riley-latency-20261207/evidence/ab2-short`
  - [x] 요청 순번 8개당 1개에만 temperature 0.7, top_p 0.9 및 seed를 지정하는 `mixed-sampled-c8` 셀 추가. 초기 Riley / vLLM TPOT p50은 3.17 / 2.11 ms였다. [4090 교차 측정](4090-followup.md)
- 발견: sampled 출력의 재현성
  - [x] 같은 바이너리를 두 번 돌려도 sampled-c8/c32 출력이 192건 중 16–29건 다르다. 원인: 샘플링 RNG 키가 `(seed, request_id)`이고, `request_id`는 서버가 도착 순서대로 매기는 `cmpl-N`이다([service.rs:3047](../../crates/riley-server/src/service.rs)). 동시 요청의 도착 순서가 바뀌면 같은 seed도 다른 스트림을 받는다. 배치 불변성 문제는 아니다(c1은 항상 같다). [api.md](../api.md)의 `seed` 설명을 실제 동작에 맞게 고쳤다. 키를 바꾸면 sampled 출력이 바뀌므로 사용자 결정 사항(D5)으로 남긴다
- 2.2 GPU sampler (opt-in)
  - [~] 사용자 결정 D2 (기본값 여부) — **보류(2026-12-07 사용자)**. opt-in 구현·검증은 끝남
  - [x] 커널 `bf16_sample_kernel` + C export `riley_cuda_bf16_sample_execute`([batch_primitives.cu](../../kernels/src/batch_primitives.cu)), 안전 래퍼 `riley_cuda::bf16_sample`, executor `sample_output_rows_on_device`, 엔진 `sample_rows_on_device`. `RILEY_GPU_SAMPLING=1`일 때만 켜진다. 대상은 temperature > 0, penalty 1, 종료 토큰 마스크·문법·logprobs 없는 행이다. 균등 난수 워드는 요청의 Philox 스트림에서 스텝마다 한 번 뽑아 넘긴다(CPU 경로와 같은 소비량) (2026-12-07)
  - [x] (GPU, 4090) 분포 비교: 같은 서버 요청 ID(같은 난수 워드)로 프롬프트당 600 seed의 첫 토큰. CPU vs GPU 총변동거리 0.003(temperature 1.0), 0.000(0.7, top_p 0.9), 0.065(1.3, top_p 0.95, 긴 꼬리). 상위 토큰 빈도는 모두 같다. 대조군 CPU vs CPU는 0. 증거: `evidence/gs.summary`
  - [x] GPU 테스트 `bf16_sample_gpu`([tests](../../crates/riley-cuda/tests/bf16_sample_gpu.rs)): 누적 규칙(ID 오름차순), top-p 컷, `addressable` 밖 제외, 잘못된 레코드 → `u32::MAX`, 같은 레코드는 다른 행과 함께 보내도 같은 토큰. 4090에서 통과 (`cargo test --release -p riley-cuda --features cuda --test bf16_sample_gpu -- --ignored`)
  - [x] (GPU, 4090, 0.5B, cand3 CPU sampler → GPU sampler) sampled-c1 314 → 447 tok/s(TPOT 3.16 → 2.22 ms), sampled-c8 1,050 → 3,377 tok/s(7.43 → 2.30 ms), sampled-c32 1,705 → 12,041 tok/s(18.2 → 2.54 ms). greedy-c8 출력 4회 동일. sampled-c1에서 CPU sampler와 다른 응답 24/64(예상된 수치 차이), GPU sampler 두 실행은 서로 같다. 증거: `evidence/ab5-short`
- 2.3 CPU sampler
  - [x] 간접 비교자 정렬을 정렬 순서를 보존하는 u128 키(logit 내림차순, ID 오름차순; −0.0은 +0.0으로) 정렬로 교체. `top_k`가 있으면 `select_nth_unstable` 뒤 상위 k개만 정렬 — `order_candidates`, [sampling.rs](../../crates/riley-runtime/src/sampling.rs) (2026-12-07)
  - [x] 바이트 동일 테스트: `packed_key_order_matches_the_comparator_sort`(동점·±0·마스크 400케이스), `sampled_distributions_match_the_comparator_sort`(temperature·top_k·top_p·penalty 60조합, 확률·로그확률·logit 비트 비교)
  - [x] 기존 샘플링 테스트 전부 통과 (signed zero 동점, top-k 경계, 사전 할당 용량)
  - [x] CPU 측정 (Apple M4, release, 152,064 vocab, 행당). 정렬 단계: top-k 없음 10.4–10.7 → 1.9–3.1 ms, top_k 50 10.5 → 0.3 ms. 처리 전체: top_k 50 0.6 ms, top-k 없음 2.7–3.1 ms. 재현: `cargo test -p riley-runtime --release --lib -- --ignored --nocapture candidate_ordering_speed`
  - [x] 정렬 2단계: 히스토리 밖 후보는 BF16 비트 패턴 2^16개 버킷의 안정 counting sort(온도 스케일은 단조라 순서 보존), 히스토리 후보만 비교 정렬 후 병합 — `order_by_logit_buckets`. LSD radix sort도 시도했으나 u128 키 8패스가 `sort_unstable`보다 느려(4.6 vs 3.1 ms/행) 기각
  - [x] 같은 logit 값이 정렬 후 인접하므로 `exp(logit − max)`를 값마다 한 번만 계산 — top-p 합·누적, normalize (`ShiftedExp`). 더하는 순서와 항이 같아 비트가 같다
  - [x] 처리 전체(M4, 152,064 vocab, 행당): top_p 0.9 ≈13 → 0.95 ms, top_p 1.0(API 기본) ≈13 → 1.42 ms, top_k 50 ≈11 → 0.63 ms. 비트 비교 테스트 240조합(±0, 동점, penalty 히스토리 포함) 통과
  - [x] (GPU) 4090 sampled 셀 전후 TPOT — 2.1 항목의 수치 (2.1과 함께 측정)
  - [x] 스텝 안의 plain sampled 행(문법·logprobs 없음)을 스레드(최대 8)로 병렬 샘플링하는 사전 패스 — `presample_plain_rows`, `sample_plain_row` (engine.rs). 행마다 다른 요청·다른 RNG 스트림이라 순서와 무관하게 결과가 같다
  - [x] (GPU, 4090, 0.5B, base → cand3 = 2.1 + 정렬 2단계 + 병렬 사전 패스) sampled-c8 95 → 1,039 tok/s(TPOT 83 → 7.9 ms), sampled-c32 97 → 1,549 tok/s(TPOT 324 → 21 ms), sampled-c1 81 → 322 tok/s. greedy-c8 4,193 → 4,196 tok/s. greedy-c8·sampled-c1 출력 4회 모두 동일. 증거: `evidence/ab4-short`
  - [x] CPU top-p 개선 후 4090 sampled-c8 TPOT는 3.69ms, greedy는 1.86ms였다. 인접 sampled 행의 D2H 복사는 2.7에서 묶었고 GPU sampler는 2.2에서 별도 측정했다. [교대 측정](4090-followup.md)
  - [x] top-p CPU 경로에서 전체 후보를 정렬 배열에 쓰는 비용을 줄였다. 4090·0.5B sampled-c8 처리량 983 → 2,043 tok/s, sampled-c32 1,647 → 2,813 tok/s. [검증과 적용 조건](4090-followup.md)
- 2.4 비동기 스케줄링
  - [x] 크기 측정(4090, 0.5B, greedy, `/metrics`의 GPU 실행 시간 대 벽시계): c8 GPU 사용률 97.9 %(1.86 ms GPU / 1.90 ms 반복), c32 93.9 %. 호스트 쪽 틈이 2–6 %라 가장 작은 모델에서도 이득 상한이 그 정도다. 큰 모델은 스텝이 길어 더 작다
  - [~] 구현은 별도 세션으로 분리(2026-12-07): device 토큰 피드백과 실행 루프 순서 변경이 필요한 여러 날 작업. 세션 카드 "Async scheduling with device token feedback (2.4)"
  - [ ] 설계 문서 (lookahead 불변식, 취소·stop 경로)
  - [ ] 구현과 host_trace 측정
- 2.5 메타데이터·장치 속성
  - [~] (GPU) `--metadata-transport packed-async` 측정: 서버가 `--decode-step-graph capture-v1 requires iteration-batch completion and synchronous metadata transport`로 거부한다. 프로파일 기본 경로는 스텝 그래프와 staged 업로드라 메타데이터 전송 방식이 해당되지 않는다. 그래프 없는 경로 전용 옵션으로 남긴다
  - [x] fixed-tile dispatch에서 현재 장치의 읽기 전용 속성 3개를 호출 스레드에 캐시한다. 장치가 달라지면 다시 조회한다. 4090에서 CUDA release 빌드와 FlashInfer 불변성·넓은 스텝 테스트 2개를 통과했다. [GPU 테스트 로그](../../benchmarks/evidence/20261207-latency-4090/followup/flashinfer-gpu.log)
- 2.6 호스트 자잘한 비용
  - [x] 슬롯별 출력 요청 인덱스 재사용을 같은 컴파일러로 교대 4회 평가했다. 1,728건 출력 동일, C32 TPOT 양쪽 2.09ms로 현재 경로 유지. [시험 패치와 측정](../../benchmarks/evidence/20261208-remaining-4090/README.md#05b-호스트의-출력-행-조회)
  - [~] 출력 슬롯별 `.find()`·`request_index_by_scheduler` 선형 탐색: 32행 기준 스텝당 수천 번 비교, 약 3 µs. 12 ms 스텝의 0.1 % 미만이라 서버 코드 변경 위험 대비 이득이 없어 보류. 2.4 구현 때 함께 정리한다
  - [ ] 스텝당 `Vec` 할당 재사용
- 2.7 grammar 거부 행 D2H 묶기
  - [x] executor에 연속 슬롯 범위를 한 번에 받는 `download_greedy_rows_logits` 추가(단일 행 함수는 그 특수형) — [batch_executor.rs](../../crates/riley-runtime/src/llama/batch_executor.rs). 병렬 사전 패스는 sampled 행의 슬롯 폭이 행 수의 2배 이하이면 한 번에 받는다 (2026-12-07)
  - [x] (GPU, 4090, 0.5B, cand8 → cand10) sampled-c32 1,553 → 1,623 tok/s(+4.5 %), sampled-c8 같음, sampled-c1·greedy-c8 출력 동일. 증거: `evidence/ab15-span`
  - [~] grammar 거부 행 자체의 묶음: 거부 판정이 순서 루프 안의 automaton 검사에 있어, 미리 모으려면 automaton을 두 번 검사해야 한다. 거부는 드물고 행당 한 번의 동기 복사(≈수십 µs)라 보류

## 목적

1. **sampled 요청의 TPOT.** API 기본 `temperature`가 1.0이다([api.md](../api.md)). 그런데 이 경로는 한 번도 vLLM과
   비교되지 않았다. 샘플링 요청이 하나만 섞여도 스텝 전체가 CPU 샘플링과 eager 실행으로 바뀐다.
2. **스텝 사이 GPU 유휴 제거.** 소형 모델과 C32의 TPOT 대상이다.

## 현재 구조 ([V])

| 위치 | 동작 |
|---|---|
| [engine.rs:3774-3815](../../crates/riley-server/src/engine.rs) | 출력 행을 순회하다 첫 비적격 행(temperature ≠ 0, repetition_penalty ≠ 1, EOS 마스킹, graph 사용 중 logprobs·grammar)을 만나면 스텝 전체를 `CpuNormative`로 정한다 |
| [dispatch.rs:528-532](../../crates/riley-runtime/src/llama/executor/dispatch.rs) | graph 캡처 조건에 `produce_greedy_tokens`가 있어, CPU 샘플링 스텝은 eager로 실행된다 |
| [sampling.rs:398-470](../../crates/riley-runtime/src/sampling.rs) | 행마다 vocab 크기 배열 4개를 `fill`하고, 후보를 f64로 바꾼 뒤 vocab 전체를 정렬한다(top-k/top-p가 있어도) |
| [dispatch.rs:95-124](../../crates/riley-runtime/src/llama/executor/dispatch.rs) | 매 스텝 `command_batch.finish()`로 동기화한다 |
| [engine.rs:4311-4525](../../crates/riley-server/src/engine.rs) | 계획 → 실행·동기화 → 샘플링(detokenize, grammar) → commit → 이벤트가 직렬이다. `submit_hook`의 이벤트 발행만 GPU와 겹친다 |
| [inference_profile.rs:20](../../crates/riley-server/src/inference_profile.rs) | `--metadata-transport synchronous`. `packed-async` 대안이 있으나 쓰지 않는다 |
| engine.rs:3572-3587 | grammar가 거부한 행마다 동기 D2H로 logits 한 행을 받는다 |

## 작업

| # | 작업 | 대상 | 분류 | GPU 없이 가능한 범위 |
|---|---|---|---|---|
| 2.1 | 샘플링 경로를 행 단위로 선택 | mixed-sampled TPOT | A | 구현, 단위 테스트 |
| 2.2 | GPU sampler (opt-in) | sampled TPOT | B (README D2) | 설계, CPU 참조 구현과 분포 테스트 |
| 2.3 | CPU sampler 부분 정렬 | sampled TPOT | A | 전부 (단위 테스트 + CPU 벤치) |
| 2.4 | 비동기 스케줄링 (1-step lookahead) | 소형 모델·C32 TPOT | A | 설계, 구현, host_trace CPU 측정 |
| 2.5 | `packed-async` 메타데이터 전송, 장치 속성 캐시 | TPOT | A | 구현 |
| 2.6 | 호스트 자잘한 비용 제거 | C32 TPOT | A | 전부 |
| 2.7 | grammar 거부 행 D2H 묶기 | structured TPOT | A | 구현 |

### 2.1 행 단위 샘플링 선택

- 스텝 판정을 "모든 행 GPU 또는 모든 행 CPU"에서 "행마다"로 바꾼다.
  - greedy 행은 지금처럼 GPU greedy 커널의 결과를 쓴다.
  - 비-greedy 행만 logits를 내려받아 CPU sampler로 보낸다.
- graph 캡처 조건을 "greedy 토큰 버퍼를 만들고, 추가로 내려받을 행 목록이 device에 있다"로 바꾼다.
  - 비-greedy 행이 있어도 forward는 graph로 재생한다.
  - logits 다운로드는 graph 밖의 비동기 복사 하나로 처리한다(행 목록 기반 gather).
- 출력: greedy 행은 바이트 그대로다. 비-greedy 행은 같은 logits로 같은 CPU sampler를 쓰므로 그대로다. → A.
- 테스트: 같은 요청 묶음을 (a) 현재 경로와 (b) 행 단위 경로로 실행해 출력 바이트를 비교한다. 단위
  테스트에서는 CPU 백엔드 mock으로 확인할 수 있다.

### 2.2 GPU sampler (opt-in, 결정 D2)

- 커널: temperature → top-k(임계값 탐색) → top-p(누적 임계) → 요청별 Philox(seed, 위치) 기반 선택. repetition
  penalty와 마스크는 device에서 적용한다.
- 배치 불변성: 난수는 요청 seed와 토큰 위치만으로 정하고, 행 단위 연산만 쓴다. 같은 seed면 배치 구성과 무관하게
  같은 토큰이 나온다.
- CPU sampler와의 바이트 동일은 목표가 아니다. 그래서 seed 재현성이 버전 간에 깨진다. **opt-in으로 넣고, 측정
  후 기본값 여부를 결정한다.**
- 검증: 분포 테스트(χ², 10⁶ 샘플, 고정 logits), 배치 불변성 테스트(같은 seed, 다른 배치), sampled 셀 성능.

#### 2.2 설계 초안 (2026-12-07)

- 입력: greedy 스텝이 이미 만든 `gathered_logits`(출력 행 × vocab, BF16), 행별 파라미터 배열 `{output_slot, inv_temperature(f32), top_p(f32), uniform_word(u32)}`. `uniform_word`는 **호스트의 요청별 Philox 스트림에서 한 번 뽑아** 넘긴다. 요청당 스텝마다 한 번 뽑는 규칙을 그대로 지킨다.
- 커널: 행당 1블록(1,024 스레드). 모든 리덕션은 행 안에서 고정된 트리 순서로 하므로 배치와 무관하다.
  1. `m = max(x · inv_t)`
  2. `S = Σ exp(x · inv_t − m)` (FP32, 고정 순서)
  3. top_p < 1이면 임계값 `t`를 이분 탐색(24회): `mass(≥t) ≥ top_p · S`를 만족하는 가장 큰 `t`. 같은 값 묶음은 모두 포함한다(CPU는 묶음 안에서 ID 순으로 잘라 결과가 조금 다를 수 있음)
  4. `target = (word + 0.5) / 2^32 × mass(≥t)`. 토큰 ID 오름차순으로 `exp` 누적을 1,024개씩 블록 prefix scan으로 진행해, 처음으로 `target`을 넘는 토큰을 고른다. CPU sampler의 "ID 오름차순 누적" 규칙과 같다
- 대상 행: temperature > 0이고 penalty = 1, 종료 토큰 마스크·문법·logprobs가 없는 행. 나머지는 CPU 경로를 유지한다.
- 결과는 CPU sampler와 비트가 같지 않다(FP32 exp, 묶음 처리). 그래서 `--sampling-backend gpu-sample`처럼 opt-in으로 넣고, 분포 테스트(χ²)·배치 불변성·sampled 셀 성능을 확인한 뒤 기본값 여부를 D2로 결정한다.

### 2.3 CPU sampler 부분 정렬

현재 [sampling.rs:458-461](../../crates/riley-runtime/src/sampling.rs)는 후보 전체를 (logit 내림차순, id 오름차순)으로
정렬한다. 같은 결과를 더 적은 비용으로 얻는다.

- `top_k = k`: `select_nth_unstable_by`로 상위 k개를 고르고, 그 k개만 같은 비교자로 정렬한다. 비교자가
  전순서(동점은 id)이므로 결과 순서가 전체 정렬과 같다.
- top-p만 있을 때: 확률 질량이 큰 쪽부터 필요한 만큼만 확장한다. 상위 m개를 고르고 누적합이 top_p 미만이면 2m개로
  늘린다. 확장을 반복하면 최종 순서가 전체 정렬의 접두사와 같다.
- softmax의 합산 순서가 바뀌면 f64 결과가 달라질 수 있다. 기존 합산 순서(정렬된 후보 순)를 그대로 따라 바이트
  동일을 유지한다. 단위 테스트에서 기존 구현과 무작위 logits 10⁴개를 비교한다.
- 행 사이 병렬화: 스텝 안의 비-greedy 행을 rayon 같은 스레드 풀로 나눈다. 행마다 독립이라 출력이 바뀌지 않는다.
- CPU 벤치: 152K vocab, top_p 0.9 / top_k 50 / 둘 다 없음의 행당 시간(전후 비교).

### 2.4 비동기 스케줄링 (1-step lookahead)

vLLM V1의 async scheduling과 같은 방식이다.

1. greedy 커널이 다음 스텝 입력 id를 device 버퍼에 쓰고, N+1 스텝의 embedding이 그 버퍼를 읽는다
   (staged step uploads가 이미 embedding을 graph 안으로 옮겼다. dispatch.rs:771-773).
2. N 실행 중에 N+1을 계획하고 메타데이터를 올린다. 이때 위치·KV 슬롯은 "모든 decode 행이 한 토큰 진행"이라는
   가정으로 정한다.
3. N 완료 후 결과 commit·detokenize·stop 검사·이벤트는 N+1 실행과 겹쳐 처리한다.
4. N에서 끝난 요청(EOS, stop, max_tokens)은 N+1에서 1행을 낭비한다. 그 행의 토큰은 버린다. 사용자 출력은 그대로다.
5. 비-greedy 행(2.1)과 grammar 행은 CPU 결과가 필요하다. 이런 행이 있는 스텝은 lookahead를 끄거나, 해당 행만
   한 스텝 쉬게 한다(첫 단계에서는 끈다).
6. 주의: dispatch.rs의 "Host token admission is authoritative before KV mutation" 불변식. 토큰을 host에서 확정하기
   전에 KV를 쓰게 된다. 버려지는 행의 KV는 해당 요청 블록이 해제될 때 같이 사라지므로 다른 요청에 영향이 없다.
   이 점을 불변식 문서와 테스트에 반영한다.

기대 [I]: 스텝당 호스트 시간(계획 + 샘플링 commit + 이벤트)만큼 TPOT가 줄어든다. 측정은 `host_trace`의 UPLOAD/SUBMIT/WAIT
랩으로 한다. 7B 이상은 GPU 스텝이 10 ms 이상이라 효과가 작고, 1B 이하에서 크다.

### 2.5 메타데이터 전송과 장치 속성

- `--metadata-transport packed-async`를 측정하고, 바이트 동일·성능 확인 후 프로파일 기본값으로 올린다.
- [fi_attention.cu:580-621](../../kernels/src/fi_attention.cu): eager launch마다 하는 `cudaGetDevice`와 속성 조회 3회,
  `cudaFuncSetAttribute`를 장치별 1회 캐시로 바꾼다. graph 재생에는 영향이 없고 eager 스텝(256행 초과 prefill)에서만 줄어든다.

### 2.6 호스트 자잘한 비용

- engine.rs:3482-3491, 3774-3784, 4476-4487: 출력 슬롯마다 plan 항목 `.find()`와 `request_index_by_scheduler`
  선형 탐색을 한다(O(n²)). 슬롯 → 항목 인덱스 표를 스텝마다 한 번 만든다.
- `plan_iteration`과 `PreparedLlamaIteration::prepare`의 스텝당 `Vec` 할당은 재사용 버퍼로 바꾼다.
- `process_cancellations`가 매 루프에서 모든 요청을 순회한다. 취소 플래그 집합만 보게 한다.

### 2.7 grammar 거부 행

engine.rs:3572-3587은 거부된 행마다 `download_greedy_row_logits`를 동기로 호출한다. 스텝 안의 거부 행을 모아 한 번의
gather 복사로 받는다.

## 완료 기준

- 출력: 2.1·2.3·2.4·2.5·2.6·2.7 적용 빌드에서 api_check 40/40, 구조화 32/32·logprobs 80/80 바이트 동일, long check
  54/54. sampled 요청은 같은 seed로 개선 전 빌드와 바이트 동일(2.2 제외).
- 성능:
  - mixed-sampled-c8 TPOT이 greedy c8 TPOT의 1.05× 이내
  - sampled-c8/c32 TPOT ≤ vLLM (2.2 없이 달성 못 하면 2.2 결정 자료로 쓴다)
  - 0.5B·1.5B closed-c32 TPOT 개선(2.4)
- CPU 벤치: 2.3의 행당 시간 감소율 기록

## 위험

- 2.4는 실행 루프의 순서를 바꾼다. 취소·연결 끊김·stop 문자열이 lookahead와 겹치는 경로를 테스트로 먼저 고정한다.
- 2.2는 seed 재현성 호환성 변경이다. 릴리스 노트와 옵션 이름으로 구분한다.
