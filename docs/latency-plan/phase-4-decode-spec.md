# Phase 4 — decode 커널, speculative decoding, 텐서 병렬

[← 계획 개요](README.md)

## 체크리스트

범례: `[x]` 완료, `[ ]` 미완료, `[~]` 검토 후 보류. (GPU)는 GPU가 있어야 할 수 있는 항목이다.

- 4.1 decode attention
  - [x] 4090·7B 짧은 C4 부하의 Nsight 구간에서 GEMM 96.9%, paged attention·merge 1.47%였다. [측정 구간과 분모](../../benchmarks/evidence/20261208-remaining-4090/README.md#7b-gpu-커널-시간)
  - [x] 분석(2026-12-07): FlashInfer의 16행 타일은 Q warp 1·KV warp 4라서 KV를 warp 사이에 나눠 합친다. 64 타일(KV warp 1)과 리덕션 순서가 달라 출력이 바뀐다(B). 4090·0.5B decode nsys에서 attention은 스텝의 약 8 %(144 µs / 1.86 ms)라 상한도 작다. 반면 3.2 실험에서 Q 타일 64 ↔ 128은 KV 타일을 고정하면 바이트가 같았으므로, 타일 크기 자체보다 KV warp 분할이 출력을 정한다
  - [~] 구현 보류: B 항목이고 이득 상한이 작다. D3 기준이 정해지면 A100·긴 문맥 decode에서 다시 본다
  - [ ] 16행 Q 타일 커널, (GPU) 바이트 테스트
  - [ ] 문맥 길이 기반 split 표 (B, D3)
- 4.2 page-v1 32K
  - [x] persistent grid: tensor-core producer의 본문을 `tensor_core_partial_state_page`(device 함수)로 옮기고, 커널은 `launch_extent` 페이지를 grid 첫 축으로 stride한다. 페이지 축 grid는 `tensor_core_producer_page_grid` = min(extent, ⌈SM 수 × 16 / (KV head × 행)⌉) — [batch_primitives.cu](../../kernels/src/batch_primitives.cu). 페이지마다 따로 계산·저장하므로 바이트가 같다 (2026-12-07, A)
  - [x] (GPU, 4090) GPU 테스트 5종 통과: `tensor_core_producer_gpu`, `fused_decode_attention_gpu`, `segment_decode_attention_gpu`, `prompt_direct_attention_gpu`, `flashinfer_attention_gpu`
  - [x] (GPU, 4090, 0.5B, 32K page 프로파일, 교대 4회, 4셀 출력 동일) short-c8 3,619 → 4,100 tok/s, TPOT 2.13 → 1.87 ms, ITL p99 2.73 → 2.15 ms; short-c1 TTFT 3.18 → 2.84 ms; long7k TTFT 257 → 248 ms; long14k-c4 거의 같음. 32K 서버의 짧은 요청이 층마다 2,048 × head × 행 개의 빈 CTA를 띄우던 비용이 사라졌다. 증거: `evidence/ab11-page`
  - [x] 4090 D128 합성 attention 호출 측정. 16개 형상 중 13개에서 segment가 빨랐고 segment/page 시간비 중앙값은 0.846이었다. BF16 값은 일부 달라졌다. [측정 조건과 원자료](4090-followup.md#phase-4-d128-segment-decode)
  - [x] RTX 4090·7B D128 서빙에서 긴 입력 C4의 TPOT p50은 page 20.82ms, segment 21.54ms였고 두 경로는 48개 입력 중 31건에서 출력이 달랐다. 기존 경로를 유지한다. [교대 측정](../../benchmarks/evidence/20261208-remaining-4090/README.md)
- 4.3 skinny GEMM
  - [~] 구현은 **보류(B, 2026-12-07 사용자)**. 측정만 진행:
  - [x] (GPU, 4090, Qwen2.5-0.5B, greedy 8동시, nsys, decode 스텝 1,173개) 스텝당 GPU 1.86 ms: cutlass 64×64 split-K GEMM 층당 3개(평균 11.0 µs) 792 µs(42 %), ampere 128×64 GEMM 층당 1개(13.3 µs) 320 µs(17 %), LM head 303 µs(272 MB, ≈900 GB/s, 피크의 약 89 %), split-K reduce 94 µs(5 %), attention 144 µs(8 %), 나머지 ≈230 µs. 층 GEMM은 층당 가중치 29.8 MB를 ≈50 µs에 읽어 4090 대역폭의 약 60 %다. 1–2 MB짜리 q/k/v·o projection이 지연 시간에 묶여 개당 11 µs가 걸린다. 모든 GEMM이 피크 대역폭이면 ≈0.98 ms이므로, 작은 모델 TPOT의 개선 여지는 스텝당 0.3–0.5 ms(최대 약 20 %)다. 큰 모델은 projection이 커서 피크에 더 가깝다. 증거: `evidence/prof/kern-c8_cuda_gpu_kern_sum.csv`
  - [ ] (GPU, A100) 8B·14B에서 같은 측정 → B 항목 착수 여부 결정 (D3)
- 4.4 prompt-lookup speculative
  - [~] **별도 세션으로 분리(2026-12-07, 사용자 결정)**: 세션 카드 "Prompt-lookup speculative decoding (4.4)"
  - [x] 통합 지점 조사(2026-12-07): `WorkItem`은 decode면 토큰 하나, 출력 슬롯 하나만 허용한다([plan.rs](../../crates/riley-scheduler/src/plan.rs) `WorkItem::new`). 필요한 변경: (1) "검증" work kind 또는 decode 항목의 다중 입력·다중 출력 슬롯, (2) executor의 `output_token_indices`에 항목당 k+1 행, (3) 커밋에서 수락 길이만큼 토큰을 받고 나머지 위치의 KV를 무효화(블록 `valid_tokens` 축소), (4) 검증 행의 row kind를 생성 행으로 표시(2-KV-head 모델의 chunk 256), (5) 수락 전 블록을 prefix cache에 게시하지 않기. 스케줄러·executor·엔진·커널 메타데이터에 걸친 여러 날 작업이다
  - [ ] 설계 문서 (검증 행 = 생성 행 종류, KV 되돌리기, prefix cache 게시 제외)
  - [ ] n-gram 후보 생성기(CPU)와 단위 테스트
  - [ ] 스케줄러의 1 + k행 검증 항목과 수락 처리
  - [ ] (GPU) spec on/off 바이트 동일, 에이전트 재생 측정
- 4.5 EAGLE/draft
  - [~] 4.4 이후 (4.4 세션 결과에 따름)
- 4.6 텐서 병렬
  - [~] 4090 호스트는 GPU가 1장이라 측정할 수 없다. 문서상 TP 32B 스텝 28.5 ms 중 all-reduce 0.66 ms, norm 0.72 ms(A100 2장)라 상한은 스텝의 약 2–4 %
  - [ ] follower 상주 상태 (A)
  - [ ] all-reduce + norm 융합 (B, 낮은 우선순위)

## 목적

decode는 이미 대부분 동률 이상이다. 남은 대상은 다음과 같다.

- 8B 이상 C8–C32 TPOT 1.02–1.03× 셀 (Coder-14B c32 1.031, Qwen3-8B c16/c32 1.027/1.028, Llama-3.1-8B c8/c16 1.022/1.026)
- reason TPOT 일부 셀 (SmolLM2-1.7B c32 1.061, Qwen3-4B 1.026)
- 32K 장문 decode (vLLM 기준선 없음)
- 출력 길이가 긴 요청 전반의 E2E. speculative decoding이 vLLM 대비 가장 큰 차별화 지점이 될 수 있다.

## 현재 구조 ([V])

| 위치 | 동작 |
|---|---|
| [fi_attention.cu:31](../../kernels/src/fi_attention.cu) | fixed-tile `kCtaTileQ = 64`. decode 행도 같은 커널 |
| [main.rs:47-67](../../crates/riley-server/src/main.rs) | KV chunk 512, ≤2 KV head 모델의 생성 행은 256. SM 수와 무관 |
| [batch_primitives.cu:6461-6467](../../kernels/src/batch_primitives.cu) | page-v1 producer는 graph 캡처 시 행당 최대 페이지 수만큼 CTA를 띄우고, 넘는 CTA는 즉시 종료 |
| batch_primitives.cu:5997-6019 | fused/segment decode 경로가 env var(`RILEY_NATIVE_D128_*`) 뒤에만 있음 |
| [gemm_policy.rs:61-66](../../crates/riley-runtime/src/llama/gemm_policy.rs) | 128행에서 고른 anchor 하나를 모든 bucket에 사용 |
| — | speculative decoding 없음 |
| [tensor_parallel.rs:141-160](../../crates/riley-runtime/src/llama/tensor_parallel.rs) | 스텝마다 `Arc<Vec<OwnedRow>>`를 만들고 follower마다 채널로 보내고 받음. all-reduce는 별도 커널 |

## 작업

| # | 작업 | 분류 | 대상 |
|---|---|---|---|
| 4.1 | decode 행 전용 16행 Q 타일, 문맥 길이 기반 split 수 | A(타일) / B(split) | 소형·장문 decode |
| 4.2 | page-v1 persistent grid, segment decode 기본화 | A/B | 32K decode |
| 4.3 | M ≤ 8 batch-invariant skinny GEMM | B | 8B 이상 C1–C8 TPOT |
| 4.4 | speculative 1단계: prompt-lookup (n-gram) | A (설계로 보장) | 에이전트·RAG TPOT, E2E |
| 4.5 | speculative 2단계: EAGLE/draft 모델 | A | 대형 C1 TPOT |
| 4.6 | TP: all-reduce + residual + RMSNorm 융합, follower 상주 상태 | B(융합) / A(상주) | 32B TP C8–C32 |

### 4.1 decode attention 타일과 split

- 16행 Q 타일:
  - GQA group 2–8인 decode 행은 64행 타일의 대부분이 padding이다.
  - FlashInfer는 decode에 작은 Q 타일을 고른다. decode 행만 있는 작업 항목에 16행 타일 커널을 쓴다.
  - 행 산술 불변 여부는 [Phase 3](phase-3-prefill.md)의 3.2와 같은 방법(`kNumMmaKv` 고정, 바이트 테스트)으로 판정한다.
- split 수:
  - 현재 chunk는 고정 토큰 수다(512/256). 불변성을 유지하려면 split이 "그 행의 문맥 길이만의 함수"여야 한다.
    배치 크기나 SM 수에 따라 바꾸면 안 된다.
  - 후보: 문맥 길이 구간별 고정 chunk 표(예: ≤2K → 256, ≤8K → 512, 그 이상 → 1,024). 출력이 바뀌므로 B다.
- 대상 셀: reason-c8/c32, rag-c1 TPOT.

### 4.2 page-v1 (32K 프로파일)

- `native-bf16-prefix-32k-v1`은 page attention을 쓴다. 30.8K 토큰 TTFT가 21.9 s(fixed-tile 3.71 s)다.
- producer는 graph 캡처 시 2,048페이지 × KV head × 행 수의 CTA를 띄운다. 대부분은 즉시 종료한다 [I].
- 변경:
  - fixed-tile처럼 resident CTA 수만큼 띄우는 persistent grid로 바꾸고, device 작업 목록을 순회한다
    (fi_attention.cu:604-605 방식). 작업 순서와 merge 순서를 그대로 두면 A다.
  - env var 뒤의 segment decode를 측정해 프로파일 기본값으로 올린다(출력이 바뀌면 B).
- 장기적으로는 32K도 fixed-tile로 옮긴다([Phase 5](phase-5-long-context-agent.md)의 5.1). 4.2는 그 전까지의 개선이다.

### 4.3 M ≤ 8 skinny GEMM (B)

- 128행용 anchor 타일은 M = 1–8에서 CTA 수가 N/128 수준이라 좁은 projection(o_proj 등)에서 SM을 다 쓰지 못할 수 있다 [I].
  코드 주석에는 2048/11008 폭에서 "메모리 하한 근처"라는 측정이 있다. 그래서 먼저 **8B·14B의 decode nsys로 projection별
  달성 대역폭을 확인한다.** 하한의 90 % 이상이면 이 항목은 버린다.
- 구현 시: split-K 수와 reduction 순서를 M과 무관하게 고정한 batch-invariant GEMV/GEMM 커널을 만든다. 같은 커널을 모든 bucket이
  쓰거나, 큰 bucket이 같은 바이트를 내야 한다. 실질적으로는 anchor 교체라 B다.

### 4.4 speculative decoding 1단계: prompt-lookup

**왜 먼저인가**: draft 모델이 필요 없고, 에이전트·RAG·코드 편집처럼 출력이 입력을 복사하는 작업에서 수락률이 높다.
agentic-serving의 최종 답변(도구 결과 수치·출처 인용)이 그런 예다.

**설계**:

1. 후보 생성: 요청의 prompt + 생성 이력에서 마지막 n-gram(n = 3..1)과 일치하는 위치를 찾고, 그 뒤 k 토큰(k ≤ 4)을 제안한다.
   CPU에서 하며, 요청 하나당 µs 단위다.
2. 검증 forward: 요청당 1 + k 행을 한 스텝에 넣는다. 기존 multi-token prompt-row 경로를 쓰며, 이 경로는 이미 "batch와 chunk
   분할에 무관하게 같은 바이트"다.
3. greedy 수락: 각 위치의 argmax가 제안과 같으면 수락하고, 처음 어긋난 위치의 argmax를 다음 토큰으로 낸다. 버린 위치의
   KV 슬롯은 되돌린다(블록 내 길이만 줄임).
4. **출력 불변 조건**: 검증 행의 logits가 "그 토큰을 1행 decode로 만들었을 때"와 바이트가 같아야 한다.
   - GEMM: anchor 계약상 행 수와 무관하게 같다.
   - attention: 2-KV-head 이하 모델은 생성 행 chunk 256, prompt 행 512로 다르다. 검증 행은 **생성 행 종류**로 표시해야 한다.
     lp16의 row_kinds 전달 경로를 확장한다.
   - LM head: `output-rows-v1`의 bucket이 달라지는 것도 anchor 계약 안이다.
   - 위 조건을 GPU 테스트로 확인한다. "spec on/off에서 32/32·80/80·54/54 바이트 동일"을 채택 조건으로 한다.
5. sampled 요청: 1단계는 greedy 요청만 대상으로 한다. sampled 요청은 rejection sampling이 필요하고, 2.2의 GPU sampler와 같이 설계한다.
6. 스케줄러: 검증 행은 decode 행 1개 대신 1 + k행을 쓴다. 고부하(C32)에서는 budget을 잡아먹어 처리량이 떨어질 수 있다.
   decode 행 수가 임계값을 넘으면 spec을 끈다([Phase 1](phase-1-scheduler.md)의 1.2 비용 표 활용).

**측정**: agentic-serving의 최종 답변 재생, reason-c1/c8, rag-c1, sampled 제외. 수락률·TPOT·E2E를 기록한다.
vLLM도 같은 `--speculative-config` n-gram 설정으로 비교 열을 추가한다(공정성).

### 4.5 speculative 2단계: EAGLE/draft

- Qwen2.5-7B·14B, Llama-3.1-8B의 공개 EAGLE 헤드나 같은 계열 소형 모델(0.5B)을 draft로 쓴다.
- 검증 경로는 4.4와 같다. draft 실행은 별도 forward owner(graph 예산 분리)로 둔다.
- 대형 C1 TPOT에서 1.5–2× 이득이 일반적이다 [I]. 다만 메모리(draft 가중치 + KV)를 KV 예산과 맞바꾼다.

### 4.6 텐서 병렬

- follower 상주 상태: 스텝마다 행을 `Arc<Vec<OwnedRow>>`로 복사하고 채널을 왕복하는 대신, 공유 링 버퍼에 스텝 기술자를 쓰고
  follower가 polling한다. A다.
- all-reduce + residual + RMSNorm 융합: 문서상 TP 32B 스텝 28.5 ms 중 all-reduce 0.66 ms, norm 0.72 ms다. LL 프로토콜의 블록별
  epoch 때문에 "안전하지 않음"으로 보류된 항목이다. one-shot 융합(NVLink P2P 읽기 + 고정 순서 합산 + norm)은 합산 순서가 바뀌면
  B다. 기대 이득이 스텝의 약 2–4 %이므로 우선순위는 낮다.

## 완료 기준

- 8B 이상 C8–C32 TPOT ≤1.00× (4.1·4.3 측정 결과에 따라)
- 4.4: spec on/off 출력 바이트 동일. 에이전트 재생에서 TPOT·E2E 개선. C32 처리량 회귀 ≤1 %(자동 비활성 포함)
- 32K: vLLM 기준선 대비 TPOT ≤1.05× (기준선은 [Phase 0](phase-0-baseline.md)/[Phase 5](phase-5-long-context-agent.md)에서 측정)

## 위험

- 4.4의 KV 되돌리기가 prefix cache 게시와 겹치면 잘못된 블록이 게시될 수 있다. 검증되지 않은 위치를 포함한 블록은 게시하지 않는다.
- 16행 타일이 바이트 동일에 실패하면 4.1 전체가 B가 된다. 이때는 D3 기준으로 판정한다.
