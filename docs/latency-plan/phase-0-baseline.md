# Phase 0 — 측정 기준 정리

[← 계획 개요](README.md)

## 체크리스트

4090·7B BF16에서도 같은 세 셀로 vLLM 0.27.1 기준선을 두 번 측정했다. [엔진별 결과](../../benchmarks/evidence/20261208-remaining-4090/README.md#같은-rtx-4090에서-vllm과-비교)

범례: `[x]` 완료, `[ ]` 미완료, `[~]` 검토 후 보류(사유 기재). (GPU)는 GPU가 있어야 할 수 있는 항목이다.

- 0.1 목표 매트릭스
  - [x] 새 셀(sampled, mixed-sampled, default, mid-c32 재측정)과 지표(ITL p99 추가) 정의 — 이 문서
  - [x] `compare.py`에 `sampled-c1/c8/c32` 셀 추가(temperature 0.7, top_p 0.9, 요청마다 seed), `load.py`에 `--request-seeds` 추가. top_k 셀은 Riley API가 `top_k`를 받지 않아(400) 뺐다 (2026-12-07)
  - [x] 버그 수정: `compare.py`의 `--extra {...}` JSON이 `shlex.split`에서 따옴표를 잃어 `load.py`가 JSON을 못 읽었다. 기존 `logprobs-c8/c32` 셀도 HEAD에서 같은 문제가 있었다. JSON을 작은따옴표로 감쌌다
  - [x] Riley 바이너리끼리 교대 측정하고 요청별 출력 해시를 비교하는 `benchmarks/live/riley_ab.py`, `riley_ab_digests.py` 추가(`--label-args`로 같은 바이너리의 옵션 비교 가능)
  - [~] `benchmarks/matrix.yaml`에 새 셀 반영: 이 파일은 SmolLM2-135M·4090 계약(`matrix_id smollm2-135m-rtx4090-bf16-v1`)이고 `validate_contract.py`와 lane manifest가 검증한다. 새 셀을 넣으면 그 계약이 깨진다. 현재 서빙 비교의 셀 목록은 `benchmarks/live/compare.py`의 `SCENARIOS`라 그곳에 넣었다
  - [x] RTX 4090 후속 셀의 판정 기준, 반복 수, 모델과 서버 설정 등록. [후속 측정](4090-followup.md)
- 0.2 신뢰할 수 없는 증거 정리
  - [x] 11-26 Coder-7B 비교(GPU 4·5)에 경고 추가: [README](../../README.md), [agentic-serving README](../agentic-serving/README.md), [03-mixed-scheduling](../agentic-serving/03-mixed-scheduling.md#aws-a100의-coder-7b-riley와-vllm-교차-결과) (2026-12-07)
  - [x] mid-* / rag-* 표가 11-02 측정이라 재측정이 필요하다는 주석 추가: [serving-validation](../serving-validation.md#load) (2026-12-07)
  - [ ] (GPU) GPU 6·7에서 Coder-7B 교차 비교 재측정
- 0.3 제품 기본 설정 수렴
  - [ ] 프로파일 미지정 시 `native-bf16-varlen-v1` 기본화 (사용자 영향이 있어 결정 필요)
  - [x] D6 조건에서 긴 문맥 서버의 mid512 자동 적용 및 명시 옵션과의 출력 비교 완료. [Phase 1](phase-1-scheduler.md)
  - [ ] `--max-active-sequences` 기본값 32
  - [ ] `--kv-blocks` 자동 산정
- 0.4 vLLM 기준선 정책
  - [x] 정책 초안(0.27.1 유지, 최신 vLLM은 별도 실험) — 이 문서
  - [ ] 사용자 결정 D4
- 0.5 기준선 측정
  - [x] (GPU, 4090) 프로파일 기본 슬롯 8, 컨텍스트 1,024에서 default-c1/c8/c32의 Riley·vLLM RVVR 측정 완료. [처리량·지연](4090-followup.md#프로파일-기본값으로-실행한-riley와-vllm)
  - [x] (GPU, 4090) mid-c32 및 8건당 1건 샘플링하는 mixed-sampled-c8를 RVVR로 측정했다. [후속 기준선](4090-followup.md#phase-0-기준선)
  - [x] (GPU) RTX 4090 호스트(`ai-assistant`)에 vLLM 0.27.1 설치(측정 실행 파일 `/data/psyche/riley-latency-20261207/vllm312/bin/vllm`). 첫 기동은 모델 검사 하위 프로세스에서 600초 시간 초과로 실패했고, 다음 기동부터 정상(최초 1회 초기화로 추정)
  - [x] (GPU) Qwen2.5-0.5B 4090 비교(rvvr 2회): `evidence/vs1d-cand3`(기본 CPU sampler), `evidence/vs2c-gs`(GPU sampler). 결과는 README 4절. vLLM 첫 기동은 컴파일 캐시가 비어 약 10분 걸려 600초 제한을 넘었고, `--startup-timeout 1500`으로 다시 쟀다
  - [ ] (GPU, A100) 5개 모델 × 새 셀 rvvr 2회 — **보류: 사용자가 A100 사용을 아직 허용하지 않음(2026-12-07)**

## 목적

이후 phase의 효과를 판정할 기준을 먼저 고정한다. 지금 기준에는 세 가지 빈틈이 있다.

1. temperature > 0 요청이 한 번도 측정되지 않았다. 그런데 API 기본 temperature는 1.0이다.
2. 일부 수치가 오래됐거나(mid-c32), 신뢰할 수 없는 GPU에서 측정됐다(11-26, GPU 4·5).
3. 문서 수치가 "프로파일 + opt-in burst + 수동 `--kv-blocks`" 조합에서 나왔다. 기본 설정으로 띄운 서버는
   다른 성능을 낸다.

## 작업

| # | 작업 | 산출물 | GPU |
|---|---|---|---|
| 0.1 | 목표 매트릭스 확정 | `benchmarks/matrix.yaml` 갱신안, 등록 문서 | 불필요 |
| 0.2 | 신뢰할 수 없는 증거 정리 | 문서 정정 | 불필요 |
| 0.3 | 제품 기본 설정 수렴 | 설정 설계안 (구현은 Phase 1) | 불필요 |
| 0.4 | vLLM 기준선 정책 | 등록 문서 | 불필요 |
| 0.5 | 기준선 측정 | 증거 디렉터리 | **필요** |

### 0.1 목표 매트릭스

기존 셀(짧은 8셀, mid, rag, reason, logprobs, shared, TP)에 아래를 더한다.

| 새 셀 | 정의 | 이유 |
|---|---|---|
| `sampled-cN` (N = 1, 8, 32) | 짧은 프롬프트, 64 출력, `temperature 0.7, top_p 0.9`, 요청마다 다른 seed | API 기본 temperature 1.0 경로의 실제 비용 |
| `mixed-sampled-c8` | 8개 중 1개만 temperature 0.7, 나머지 greedy | 샘플링 요청 하나가 배치 전체를 CPU로 바꾸는 현상([engine.rs:3774](../../crates/riley-server/src/engine.rs)) |
| `default-cN` | 프로파일만 지정하고 burst·`--kv-blocks`는 지정하지 않은 서버 | 사용자가 실제로 받는 성능 |
| `mid-c32` 재측정 | 기존 정의 그대로, lp16 빌드 | 11-02 이후 tokenizer 개선 반영 여부 확인 |

지표는 TTFT p50·p95·p99, TPOT p50, **ITL p99**(신규: decode 스파이크 탐지), 처리량, E2E p50·p95다.
E2E는 "출력 길이 고정"과 "자연 종료"를 분리해 보고한다([Phase 5](phase-5-long-context-agent.md)의 5.3).

vLLM 쪽 공정성 조건:

- sampled 셀에서는 vLLM이 `generation_config.json`의 기본 샘플링 값을 쓰지 않도록 `--generation-config vllm`으로
  고정한다. 두 엔진 모두 요청 본문의 값만 쓴다.
- 출력 길이가 다르면 TPOT만 비교하고 E2E는 참고로만 둔다.

### 0.2 신뢰할 수 없는 증거 정리

- 11-26 Coder-7B 비교(TPOT 0.246–0.260×)는 A100 4·5번에서 측정됐다. 이 GPU들은 vLLM이 약 20 tok/s에 묶이는
  기록이 있다([serving-validation.md](../serving-validation.md) 첫 단락). agentic-serving README와 03 문서에서
  해당 수치를 "경쟁 비교 아님"으로 표시하고 6·7번 재측정 항목으로 등록한다.
- mid-c32의 1.96×는 "11-02 측정, 재측정 대기"로 표시한다.

### 0.3 제품 기본 설정 수렴

현재 관찰([V]):

- 프로파일 없이 `riley serve`를 띄우면 측정되지 않은 느린 경로가 된다. `fixed-max` 패딩, CPU 샘플링,
  graph 비활성, 비융합 커널(main.rs 도움말 기본값).
- `--max-active-sequences` 기본값이 8이다.
- 긴 문맥 서버의 burst는 opt-in이다.
- `--kv-blocks`를 자동으로 정하지 않는다. 문서상 14B reason-c32가 이 때문에 0.80–0.87×였다.

설계안:

1. `--inference-profile` 미지정 시 `native-bf16-varlen-v1`을 기본으로 쓴다. 기존 동작은 `--inference-profile none`으로 유지한다.
2. `--max-sequence-tokens > 1024`이면 문서에서 검증한 burst 묶음을 자동 적용한다. 명시한 옵션이 우선한다.
3. `--max-active-sequences` 기본값을 32로 올린다. KV 예산과 함께 검증한다.
4. `--kv-blocks` 미지정 시 시작 후 남은 메모리에서 예약분을 빼고 블록 수를 계산한다(vLLM의 utilization 방식).
   문서의 `kvb.py` 공식(여유 0.4 GiB)을 서버 안으로 옮긴다.

모두 출력 바이트에 영향이 없다(A). 구현은 Phase 1과 함께 한다.

### 0.4 vLLM 기준선 정책

- 판정 기준은 계속 vLLM 0.27.1로 둔다(연속성).
- 최신 vLLM은 별도 실험으로 등록한다. 결과는 참고 열에만 두고, 기준 교체는 사용자가 결정한다(README의 D4).
- 두 엔진 모두 prefix cache off를 기본으로 하고, shared 셀에서만 둘 다 on으로 둔다.

### 0.5 기준선 측정 (GPU 확보 후)

- 대상: Qwen2.5-0.5B, Qwen2.5-7B, Qwen3-8B, Qwen2.5-14B, Llama-3.1-8B. 소형부터 14B까지, Qwen3 split-K
  anchor와 Llama tokenizer 차이를 모두 포함하는 묶음이다.
- 셀: 0.1의 새 셀과 rag 셀. rvvr 순서로 2회 측정한다.
- GPU: aws-a100 6·7번만 쓴다. 다른 테넌트가 학습 중이면(11-07 이후 기록 있음) `kvfree.py`로 대기하고,
  대기 기록을 남긴다.

## 완료 기준

- 새 셀 정의와 공정성 조건이 사전 등록됐다.
- 0.2의 문서 정정이 끝났다.
- 기준선 결과에 sampled·default 셀의 Riley/vLLM 비율이 있다. 이후 Phase 1·2의 목표값을 이 결과로 확정한다.

## 위험

- sampled 셀에서는 두 엔진의 출력 길이가 서로 다르다. TPOT 중심으로 판정하고 출력 길이 분포를 함께 기록한다.
- 기본 설정을 바꾸면 기존 사용자의 메모리 사용량이 바뀐다. 릴리스 노트에 적는다.
