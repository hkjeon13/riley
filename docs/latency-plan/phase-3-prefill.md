# Phase 3 — prefill 연산 효율

[← 계획 개요](README.md)

## 체크리스트

- 4090 상태(2026-12-07, Qwen2.5-0.5B): 기존 커널과 step 옵션(mid512, [Phase 1](phase-1-scheduler.md) 1.3)만으로 rag-c1 TTFT 0.95배, rag-c8 TTFT p50·p95 0.98·0.42배(vLLM 대비)로 목표를 넘었다. 32K는 tile 프로파일로 1.03–1.11배([Phase 5](phase-5-long-context-agent.md)). 이 phase의 커널 작업(2,048행, attention 타일, split-K)은 격차가 남은 A100·7B–14B를 대상으로 한다

범례: `[x]` 완료, `[ ]` 미완료, `[~]` 검토 후 보류. (GPU)는 GPU가 있어야 할 수 있는 항목이다.

- 3.1 2,048행 prefill
  - [x] 4090·7B BF16에서 유휴 시 최대 2,048행을 별도 평가했다. 4K·동시 4개 긴 요청의 첫 토큰 p95가 258.64→309.12ms로 늘었고 처리량은 162.99→163.23 tok/s였다. [6회 교대 측정](../../benchmarks/evidence/20261208-remaining-4090/README.md#스케줄러-선별)
  - [x] 플래너: 1,024행 이하는 기존 `plan_kernel` 그대로, 1,025–2,048행은 새 `plan_kernel_wide`(스레드당 연속 2개의 가상 스레드, prefix sum을 가상 순서로 계산해 2,048-스레드 CTA와 같은 목록을 쓴다) — [fi_attention.cu](../../kernels/src/fi_attention.cu). 행 상한 `riley_fi::kMaxPlannedRows = 2048`을 fixed-tile 게이트([batch_primitives.cu](../../kernels/src/batch_primitives.cu)), 런타임(`NATIVE_FIXED_TILE_MAX_DENSE_ROWS`, fixed-tile일 때만 행×토큰 envelope 생략 — [owner.rs](../../crates/riley-runtime/src/llama/executor/owner.rs)), 서버(fixed-tile일 때 budget ≤2,048)에 반영 (2026-12-07)
  - [x] GPU 테스트 `wide_steps_keep_every_rows_bytes`([flashinfer_attention_gpu.rs](../../crates/riley-cuda/tests/flashinfer_attention_gpu.rs)): 2,000행 한 스텝과 ≤1,024행 두 스텝의 모든 행 바이트가 같다(헤드 형상 3종 × KV chunk 0·512), NaN 없음, 패딩 0. 기존 불변성 테스트도 통과(풀 생성은 `make_pools`로 분리). 4090에서 통과
  - [x] (GPU, 4090, 0.5B, cand7) 1,024 ↔ 2,048행 burst 교대 4회: 출력 4셀 모두 동일. rag-c1 TTFT 31.9 → 33.9 ms(+6 %), rag6k-c1 58.0 → 56.6 ms(−2.6 %), rag-c8 p50 52.6 → 56.0·p95 115 → 113 ms. 작은 모델은 1,024행 GEMM이 이미 효율적이고 sm_89 등가 표에 2,048행 항목이 없어(anchor 알고리즘으로 실행) 이득이 없다. 기본값은 바꾸지 않는다. 증거: `evidence/ab10-2048`
  - [ ] 다중 블록 플래너 (1,024행 이하는 기존 단일 블록 유지) — 2,048행까지는 위 방식으로 대체
  - [ ] 2,048행 A100 등가 표 항목 (`gemm_anchor_search K N wide` 결과 반영; 7B–14B에서 이득 확인)
  - [ ] (GPU) 계획 바이트 동일 테스트, rag 셀 측정
- 3.2 prefill attention Q 타일 128
  - [x] 사전 분석(2026-12-07): FlashInfer의 `get_num_mma_q`는 64 타일 1, 128 타일 2이고 warp 배치(Q 4, KV 1)는 같다. 행 산술이 같으려면 KV 타일(`kNumMmaKv`)을 64 타일 값으로 고정해야 한다. 지금 선택식 `min(smem 여유, 8 / kNumMmaQ)`대로면 128 타일에서 값이 줄어(4090 기준 head 64: 8 → 4, head 128: 4 → 2) 바이트가 바뀐다. 고정하면 CTA당 shared memory가 늘어 head 128 모델은 SM당 1 CTA가 된다. smem 예산이 A100(164 KB)과 4090(100 KB)에서 달라 4090 결과를 옮길 수 없으므로 A100에서 실험한다
  - [x] `kNumMmaKv` 고정 변형: 컴파일 시 `RILEY_FI_CTA_TILE_Q=128`(기본 64)이면 KV 타일을 64 타일의 선택으로 고정한다(레지스터 규칙 NUM_MMA_Q × (8·D_VO + 8·KV) < 256을 head 64·128 모두 만족) — [fi_attention.cu](../../kernels/src/fi_attention.cu). 기본 빌드의 선택식은 바뀌지 않는다
  - [x] (GPU, 4090, 0.5B, 64 ↔ 128 교대 4회) **가설 확인: 5셀(rag-c1, rag6k-c1, rag-c8, reason-c8, closed-c8) 출력 모두 바이트 동일**. Q 타일 크기는 출력 바이트를 바꾸지 않는 매개변수다. 속도는 4090·0.5B에서 128이 느렸다: decode TPOT 1.89 → 2.06 ms(+9 %), rag-c1 TTFT 31.9 → 32.7 ms, reason-c8 처리량 −11 %. GPU 테스트에서 128 빌드의 "full grid = strided" 비교가 실패한 것은 FlashInfer 자체 디스패처(테스트 전용 경로)가 128 타일에서 다른 KV 타일을 골랐기 때문이고, wide-step 바이트 테스트는 통과했다. 증거: `evidence/ab12-tile`
  - [~] 혼합 계획(prompt 항목 128, decode 64): 전제는 "128 타일이 prompt에서 빠르다"인데 4090·0.5B에서는 prompt 셀(rag-c1 +2.6 %, rag6k-c1 +1.3 %)도 128이 느렸다. 이 하드웨어에서는 이득이 없어 구현하지 않는다. A100·head 128·긴 prompt에서 전제를 먼저 확인한다 — **A100 보류**
  - [x] (GPU, 4090) Q 타일 64·128 전체 fixture 출력 비교. Riley·대조 경로 3,049버퍼는 동일했다. 128의 정규 테스트는 full-grid 참조와의 비교에서 실패했고, full-grid 참조 자체는 76버퍼 중 65개가 빌드 간 달랐다. 기본값 64 유지. [정규 실패와 진단 결과](4090-followup.md#phase-3-fixed-tile-dispatch)
- 3.3 FA2/FA3 계열 커널 (B)
  - [~] 사용자 결정 D3 기준 확정 후 착수 — **출력 변경 항목 전부 보류(2026-12-07 사용자)**
- 3.4 Qwen3 split-K 재anchor (B)
  - [~] 3.1·3.2 측정 후 사용자 결정 D1 — **보류(2026-12-07 사용자)**. 대상 모델(Qwen3)도 4090 호스트에 없다
- 3.5 GEMM epilogue 융합
  - [x] 분석(2026-12-07): 지금 경로는 GEMM 출력을 BF16으로 한 번 반올림한 뒤 residual을 더해 다시 반올림한다(두 번). cuBLASLt `beta·C` epilogue는 FP32에서 `A·B + C`를 더해 한 번만 반올림한다. 반올림 횟수가 달라 일반적으로 바이트가 다르므로 B 항목이다 → **출력 변경 항목 보류(2026-12-07 사용자)**
  - [~] 우선순위 낮음: decode nsys(4090)에서 norm·residual·SiLU·RoPE 합이 스텝의 약 12 %(≈230 µs)이고 이미 vLLM 수준 커널이다. 융합 이득 상한이 작고, epilogue 반올림이 다르면 B가 된다. Phase 3의 GEMM 효율 문제가 정리된 뒤 본다
  - [x] RTX 4090의 3B QKV projection 12개 형상에서 standalone과 cuBLASLt BIAS를 비교했다. BF16 5,347,840개 원소 중 933,229개가 달라 동일 바이트 계약의 후보에서 제외했다. [연산별 결과](../../benchmarks/evidence/20261208-remaining-4090/epilogue-cross.log)

## 목적

긴 프롬프트의 토큰당 prefill 비용을 vLLM 수준으로 낮춘다. 남은 rag-c1(대형 1.07–1.10×), rag6k-c1(≤1.19×),
rag-c8 TTFT p95(≤1.44×), rag-r3 p95(≤1.31×) 격차의 공통 원인이다. Phase 1의 스케줄러 변경으로는 wave의 tail이
줄지 않는다. wave 마지막 요청의 대기가 앞선 프롬프트들의 비용 합이기 때문이다.

## 근거 (문서)

Qwen2.5-7B, 2,629 토큰 요청, nsys ([serving-validation.md](../serving-validation.md#prompt-speed)):

| 구간 | 256행 초기 | 현재 (1,024행 burst) | vLLM |
|---|---:|---:|---:|
| GEMM | 213 ms | ≈161 ms | ≈173 ms (2,048행 분해) |
| prefill attention + merge | 34 ms | ≈14–27 ms | 14 ms |
| Norm/SiLU/RoPE/KV write | 25 ms | 12 ms | 12 ms |
| 토큰당 | 96 µs | ≈73 µs | ≈66 µs |

- GEMM 효율은 행 수에 크게 좌우된다. 256행에서 QKV 151, o_proj 129 TFLOP/s이고 2,048행에서 244, 194 TFLOP/s다.
  2,048행 anchor 등가 구성은 약 250 TFLOP/s다(`gemm_anchor_search K N wide`).
- Qwen3 계열은 anchor가 split-K라서 1,024행 등가 구성도 split-K다. layer·step당 reduction이 약 100 µs이고,
  projection은 약 233 TFLOP/s(Qwen2.5-7B는 248)다.
- prefill attention은 7B에서 약 146 TFLOP/s, 0.6B에서 약 90 TFLOP/s로 FA2의 절반 수준이다.
- 이미 기각한 것:
  - o_proj split-K anchor (decode 악화)
  - prefill용 작은 KV chunk (TTFT 악화)
  - 384–896 세분 bucket (<2 %)
  - 마지막 chunk burst 유지 (<2 %)

## 작업

| # | 작업 | 분류 | 기대 [I] |
|---|---|---|---|
| 3.1 | 2,048행 prefill 스텝 | A | GEMM 효율 상승, 3.5K 프롬프트 스텝 수 4 → 2 |
| 3.2 | prefill attention Q 타일 확대 | A (바이트 테스트로 확인 필요) | attention 시간 감소 |
| 3.3 | FA2/FA3 계열 prefill attention 커널 | B | attention ≈146 → 200+ TFLOP/s |
| 3.4 | Qwen3 split-K 재anchor | B, **결정 D1** | Qwen3 prefill ≈5 % |
| 3.5 | GEMM epilogue 융합 | A/B (조사) | 소폭 |

### 3.1 2,048행 prefill 스텝

**제약** ([V]):

- fixed-tile 플래너가 1,024 thread 단일 블록이라 스텝 1,024행이 상한이다(serving-validation "Prompt steps of 1,024 rows").
- 256행을 넘는 스텝은 graph로 기록하지 않는다(`MAX_RECORDED_STEP_ROWS = 256`). 2,048행 커널은 140 ms 안팎이라 graph
  이득이 없으므로 문제가 아니다.
- 2,048행 GEMM workspace: 256행 초과 계획은 cap을 ⌈rows/256⌉배로 늘린다. 2,048행이면 8배이므로 메모리를 확인한다.
- attention partial-state workspace는 fixed-tile에서 플래너 크기로 줄였다(lp10). 2,048행에서 다시 계산한다.

**변경**:

1. 플래너를 다중 블록으로 바꾼다. 행 → 작업 항목 계획을 블록별로 나누고 prefix sum으로 합친다. 계획 결과(작업 항목 배열)는
   1,024행일 때와 같은 순서·같은 경계를 만들어야 한다. 그래야 기존 행의 바이트가 그대로다.
2. 2,048행 A100 등가 표: 이미 탐색한 51개 shape의 `wide` 결과에서 2,048행 항목을 넣는다. 서버 프로파일로 확인한 뒤 채택한다
   (문서 교훈: 탐색의 무작위 입력은 커널 순위를 틀리게 매긴다).
3. 2,048행은 decode 행이 없을 때만 쓴다([Phase 1](phase-1-scheduler.md)의 1.2 비용 표와 결합).

**검증(GPU)**:

- GPU 테스트: 2,048행 계획의 작업 항목이 1,024행 두 번과 같은 행 결과를 내는지 바이트 비교한다.
- 서버: rag-c1, rag6k-c1, rag-c8 / 7B·Qwen3-8B·14B, rvvr 2회.
- 출력: 32/32, 80/80, 54/54.

### 3.2 prefill attention Q 타일

**가설**: fixed-tile 커널에서 한 행의 결과는 그 행의 Q와, KV chunk 안에서 KV 타일을 도는 순서로만 정해진다. Q 타일
크기(`kCtaTileQ`, 현재 64. [fi_attention.cu:31](../../kernels/src/fi_attention.cu))는 같은 CTA에 묶이는 행 수만 바꾼다.
KV 타일 크기(`kNumMmaKv`)와 순회 순서를 그대로 두고 Q 타일만 128로 늘리면 행 산술이 같을 수 있다.

**위험**: `kNumMmaKv`는 shared memory 여유로 정한다(fi_attention.cu:596-607, `min(mma_kv_smem, 8 / kNumMmaQ)`). Q 타일을
늘리면 이 값이 바뀔 수 있다. KV 타일 크기가 바뀌면 online softmax의 rescale 지점이 바뀌어 바이트가 달라진다. 따라서
**`kNumMmaKv`를 현재 값으로 고정하는 변형**을 만든다.

**검증**: `flashinfer_attention_gpu`의 불변성 케이스 전체를 Q 타일 64와 128로 돌려 바이트를 비교한다. 같으면 A로 채택하고,
다르면 3.3(B)으로 넘긴다.

### 3.3 FA2/FA3 계열 prefill attention (B)

- warp-specialized, 더 큰 KV 타일, 비동기 복사(cp.async) 파이프라인. A100에서 FA2 수준인 약 190–220 TFLOP/s를 목표로 한다.
- KV chunk 경계(512)는 유지한다. 그러면 배치 불변성은 그대로다. KV 타일 안의 누적 순서가 바뀌므로 출력 바이트는 바뀐다.
- 채택 기준은 README의 D3이다.

### 3.4 Qwen3 split-K 재anchor (B, 결정 D1)

- 11-12에 사용자가 "구조적 한계"로 닫은 항목이다.
- 내용: Qwen3 projection의 anchor를 split-K가 아닌 알고리즘으로 바꾸고, 모든 row bucket의 등가 표를 새로 찾는다. 이후
  Qwen3 5개 모델 출력이 바뀌고, 그 모델들의 HF 일치·GSM8K·불변성 재검증이 필요하다.
- 권고: 3.1·3.2를 먼저 측정한다. 그 뒤에도 Qwen3 rag-c1 > 1.05×이면 수치(예상 이득, 바뀌는 모델, 재검증 비용)를 정리해
  재개를 요청한다.

### 3.5 GEMM epilogue 융합 (조사)

- 후보:
  - o_proj·down 출력 + residual add를 cuBLASLt epilogue로 합치기
  - RMSNorm을 다음 GEMM의 prologue로 넣기
- 바이트 유지 조건: epilogue의 덧셈 순서·반올림이 현재 별도 커널과 같은지. cuBLASLt `BIAS`/`DEFAULT` epilogue의 반올림 지점을
  확인하는 GPU 테스트로 판정한다.
- 현재 norm/SiLU/RoPE가 vLLM 수준(12 ms)이라 이득은 작다. Phase 3의 마지막 순서로 둔다.

## 완료 기준

- 출력 불변 레버(3.1·3.2): 대형 모델 rag-c1 ≤1.05×, rag-c8 TTFT p95 ≤1.30×. 짧은 셀 회귀 없음.
- 승인 레버(3.3·3.4)까지: rag-c1 ≤1.03×, rag-c8 TTFT p95 ≤1.20×.
- 각 레버마다 nsys 커널별 시간(전후)과 서버 셀 결과를 함께 기록한다.

## 위험

- 다중 블록 플래너가 1,024행 이하에서도 계획을 바꾸면 기존 모든 출력이 바뀐다. 1,024행 이하는 기존 단일 블록 경로를 유지한다.
- 2,048행 workspace가 14B의 KV 공간을 줄일 수 있다(lp10 이전에 14B가 burst로 OOM났던 기록). 시작 시 메모리 표를 기록한다.
