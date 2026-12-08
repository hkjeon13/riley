# RTX 4090 후속 측정

## 사전 등록

- 서버는 ai-assistant의 단일 RTX 4090, 모델은 Qwen2.5-0.5B-Instruct (7ae55760)다. 기존 cand12를 기준으로 한다. 각 실행에서 동일한 프롬프트와 요청 순번별 seed를 쓴다.
- Phase 0에서는 Riley와 vLLM 0.27.1을 RVVR 순으로 기동한다. 두 엔진 모두 prefix cache를 끄고 활성 요청을 32개로 제한한다. vLLM은 generation-config vllm을 쓴다. mid-c32와 mixed-sampled-c8은 준비 요청 32건, 측정 192건이다. 혼합 셀은 요청 순번 8개당 1개가 temperature 0.7, top_p 0.9이고 나머지는 greedy다. 출력 상한은 64토큰이며 EOS를 허용한다.
- Phase 2의 CPU 샘플러 후보는 같은 서버 설정에서 기준·후보·후보·기준 순으로 비교한다. sampled-c1/c8/c32와 mixed-sampled-c8, greedy-c8에서 처리량, TTFT, TPOT, ITL, E2E와 완료 건수를 기록한다. RNG가 서버 요청 ID에 의존하므로 바이트 비교는 동일 요청 순서를 보장하는 sampled-c1과 greedy-c8에서 수행한다. 분포 배열은 CPU 참조와 비트 단위로 비교한다.
- 모든 준비·측정 요청이 성공해야 한다. 각 실행의 지표를 먼저 구하고 엔진별 두 실행을 산술평균한다. 후보 채택 기준은 sampled-c8/c32의 처리량 개선, 동일 출력 검증 통과다. mid-c32는 현황 측정이며 A100 목표와 별도로 해석한다. 자연 종료 E2E는 출력 길이와 함께 읽는다.

- Phase 3·5에서는 동일 32K fixed-tile 후보에서 256행과 512행을 ABBA 순서로 비교한다. 512행은 decode 행이 없을 때만 허용하고 steady budget은 256으로 둔다. 입력 6천·1만2천·2만4천 단어 C1과 1만2천 단어 C4에서 출력 해시, TTFT, ITL p99를 비교하고 기동 직후 장치 할당량을 기록한다. 넓은 스텝의 사용 범위는 이 측정으로 판정하며 프로파일 기본값 변경은 별도로 다룬다.
- Phase 4에서는 D128 테스트 fixture의 page/segment 모드에 같은 입력을 주고 CUDA event로 attention 호출 시간을 잰다. 4090 서버의 두 모델은 모두 head dimension 64이므로 이 결과는 D128 커널 측정으로 기록한다.
- 별도 default-c1/c8/c32 셀은 동일한 closed 요청을 Riley에 프로파일 하나만 지정해 보낸다. 현재 프로파일의 컨텍스트 1,024와 기본 슬롯 8에 맞춰 vLLM의 두 한도를 설정한다. 두 엔진 모두 prefix cache off, TP=1이며 RVVR로 비교한다. 이 셀은 명시한 슬롯 32개를 쓰는 short 셀과 구별한다.

512행 설정의 다른 사용자 지연은 기존 스트림 3개를 먼저 시작하고 80ms 뒤 약 14K 입력을 넣는 12개 wave로 별도 측정한다. 4회 ABBA 모두에서 긴 요청 도착 당시 이미 decode 중인 동일 요청을 분석한다. 전체 콘텐츠 간격 p95와 긴 prefill 시간에 겹친 간격 p95를 각각 구해 계획의 +5% 한도와 비교한다.

## Phase 0 기준선

각 값은 같은 엔진을 두 번 기동해 얻은 실행별 지표의 평균이다. 두 셀 모두 매번 준비 32건과 측정 192건이 성공했다.

| 셀 | 엔진 | 출력 tok/s | TTFT p50 / p95 ms | TPOT p50 ms | ITL p99 ms | E2E p50 ms | 평균 출력 토큰 |
|---|---|---:|---:|---:|---:|---:|---:|
| mid-c32 | Riley 기준 | 9,189 | 19.06 / 90.12 | 2.73 | 3.50 | 192.5 | 62.67 |
| mid-c32 | vLLM | 5,962 | 44.93 / 113.57 | 2.90 | 13.93 | 225.0 | 62.41 |
| mixed-sampled-c8 | Riley 기준 | 2,469 | 7.09 / 8.02 | 3.17 | 3.91 | 206.4 | 64.00 |
| mixed-sampled-c8 | vLLM | 1,840 | 14.85 / 285.90 | 2.11 | 2.89 | 149.1 | 64.00 |

초기 Riley의 mixed-sampled-c8 TPOT는 vLLM의 1.50배였다. vLLM의 같은 셀 TTFT p95는 두 실행에서 28.2ms와 543.6ms로 변동이 컸다. [실행별 원자료 및 명령](../../benchmarks/evidence/20261207-latency-4090/followup/mixed-mid.tar.gz)

## 프로파일 기본값으로 실행한 Riley와 vLLM

동시성 1은 준비 8건·측정 64건, 동시성 8과 32는 준비 32건·측정 192건으로 실행했다. 12회 모두 준비와 측정 요청에 성공했다. 아래 셀은 두 엔진의 활성 슬롯을 8개로 맞췄다.

| 동시성 | 출력 tok/s, Riley / vLLM | TTFT p50 ms | TPOT p50 ms | E2E p50 ms |
|---:|---:|---:|---:|---:|
| 1 | 551 / 447 | 2.65 / 9.15 | 1.80 / 1.68 | 115.9 / 115.4 |
| 8 | 4,200 / 3,329 | 4.53 / 13.12 | 1.86 / 1.91 | 121.5 / 133.4 |
| 32 | 4,198 / 3,933 | 369.78 / 391.15 | 1.86 / 1.94 | 486.8 / 513.9 |

C32에서는 슬롯을 기다리는 시간이 TTFT에 포함된다. 표의 C32 수치는 32슬롯을 명시한 짧은 부하 표와 구분해야 한다. [실행별 요약과 검증 해시](../../benchmarks/evidence/20261207-latency-4090/followup/profile-default.tar.gz)

## Phase 1 스케줄러 관측

서버가 반환하는 `/metrics`의 `counters.aging_overrides`에서 aging 때문에 prompt에 스텝 예산을 배정한 횟수를 읽을 수 있다. 실행 중·종료 시점에 같은 스케줄러 카운터를 사용한다. 기존 mid512와 shortest-first 조합의 A/B 출력 비교는 [스케줄러 체크리스트](phase-1-scheduler.md)에 있다.

프로파일의 모든 bucket을 한 번씩 사용하는 별도 준비 부하를 구성했다. 길이 N의 단일 prompt에서 토큰 하나를 생성하고 `/metrics` 차이로 정확히 N행의 GPU 스텝 1회였는지 확인했다. 11개 행 크기를 무작위 순서로 2회 준비하고 12회 측정했다. 단일 prefill GPU 시간 중앙값은 1행 1.797ms, 32행 1.888ms, 128행 2.133ms, 256행 2.664ms, 512행 4.511ms였다. 이 값에는 긴 KV를 갖는 decode나 mixed 스텝 비용이 포함되지 않는다. 자동 스케줄러의 비용 표로 쓰려면 해당 스텝도 측정해야 한다. [실행 코드 및 154개 관측값](../../benchmarks/evidence/20261207-latency-4090/followup/open-r6-and-row-cost.tar.gz)

## Phase 2 CPU top-p 샘플러

penalty가 1이고 top-k가 없으며 0 < top-p < 1인 요청에서 BF16 값별 빈도로 누적 질량을 구한다. F64 덧셈 순서와 경계에서 같은 로짓을 가진 토큰의 ID 순서를 유지하며 top-p에 남은 후보만 정렬된 배열에 쓴다. 152,064개 로짓을 사용한 단일 행 CPU 측정은 1.07 → 0.71ms였다.

| 셀 | 출력 tok/s 기준 → 변경 | TPOT p50 ms 기준 → 변경 | ITL p99 ms 기준 → 변경 | E2E p50 ms 기준 → 변경 |
|---|---:|---:|---:|---:|
| sampled-c1 | 321 → 415 | 3.09 → 2.38 | 3.56 → 2.86 | 198.9 → 153.5 |
| sampled-c8 | 983 → 2,043 | 8.08 → 3.69 | 14.15 → 7.19 | 522.2 → 240.8 |
| sampled-c32 | 1,647 → 2,813 | 18.54 → 10.97 | 31.64 → 19.44 | 1203.5 → 710.7 |
| mixed-sampled-c8 | 2,487 → 3,188 | 3.15 → 2.45 | 3.90 → 3.14 | 204.8 → 159.8 |
| closed-c8 | 4,196 → 4,191 | 1.86 → 1.86 | 2.52 → 2.54 | 121.6 → 121.6 |

모든 준비·측정 요청이 성공했다. sampled-c1 64건과 closed-c8 192건, 혼합 셀의 greedy 168건은 네 실행에서 각각 입력·출력 해시가 모두 같았다. 동시 sampled-c8은 첫 기준 실행과 비교해 기준 재실행에서 18건, 후보에서 15·14건이 달랐다. sampled-c32는 각각 28건과 36·29건이었다. 서버 도착 순서가 RNG 키에 들어가는 기존 D5 제약이 있어 이 두 셀의 출력 동일성은 판정하지 않았다. [교대 실행 집계](../../benchmarks/evidence/20261207-latency-4090/followup/cpu-ab.txt) · [요청별 기록](../../benchmarks/evidence/20261207-latency-4090/followup/cpu-ab.tar.gz)

## Phase 3 fixed-tile dispatch

호출 스레드에서 현재 CUDA 장치의 최대 opt-in shared memory, SM당 shared memory 및 SM 수를 캐시한다. CUDA graph 재생 외의 dispatch에서 반복 속성 조회를 줄였다. 커널별 동적 shared memory를 설정하는 cudaFuncSetAttribute는 계속 호출한다. 이 변경만의 처리량 효과는 분리 측정하지 않았다. 4090 release 빌드에서 13개 헤드 형상을 포함한 불변성 테스트와 넓은 스텝 테스트가 통과했다. [테스트 로그](../../benchmarks/evidence/20261207-latency-4090/followup/flashinfer-gpu.log)

Q 타일 64와 실험용 128을 별도로 빌드했다. 64는 원래 GPU 테스트 2/2, 128은 1/2였다. 128에서 실패한 단언은 strided dispatch와 FlashInfer의 full-grid 참조가 같아야 한다는 조건이다. Riley의 128 변형은 64에서 선택한 KV 타일을 고정하고, full-grid 참조는 FlashInfer의 128용 선택식을 사용한다.

진단 전용 빌드에서 해당 단언 한 곳을 일치 여부 기록으로 바꿔 나머지 사례까지 실행했다. full-grid 참조를 제외한 Riley·대조 경로의 출력 버퍼 3,049개(1,149,962,496바이트)는 64·128 빌드에서 모두 같은 SHA-256이었다. full-grid 참조 자체는 76개 중 65개가 달랐다. 기본 Q 타일은 64이며, 정규 테스트는 그대로 유지했다. [버퍼별 비교 집계](../../benchmarks/evidence/20261207-latency-4090/followup/tile-parity.json) · [정규 실패·진단 로그와 재현 코드](../../benchmarks/evidence/20261207-latency-4090/followup/tile-gpu.tar.gz)

## Phase 4 D128 segment decode

Qwen2.5-0.5B의 head dimension은 64다. D128은 GPU fixture에서 별도로 측정했다. 생성 31행, 헤드 형상 8종, 20·120페이지 조합에 동일 입력을 사용했다. page, segment, segment, page 순서로 각각 5회 준비한 뒤 64회 호출했다. CUDA event 시간에 호스트가 다음 호출을 제출하는 간격이 포함된다.

16개 조합에서 segment/page 시간비는 0.620–1.114, 중앙값 0.846이었다. segment가 빠른 조합은 13개였고 page와의 최대 절대 출력 차이는 0.00024414였다. 수치 경로 변경에 해당하므로 기본값 승격은 보류했다. [측정 패치](../../benchmarks/evidence/20261207-latency-4090/followup/segment-timing.patch) · [실행 로그](../../benchmarks/evidence/20261207-latency-4090/followup/segment-gpu.log)

## Phase 5 32K prefill

| 실제 입력과 동시성 | TTFT p50 ms, 256 → idle 512행 | TTFT p95 ms | ITL p99 ms |
|---|---:|---:|---:|
| 약 7K, C1 | 85.06 → 76.36 | 85.71 → 76.73 | 2.41 → 2.34 |
| 약 14K, C1 | 200.44 → 183.83 | 201.49 → 185.36 | 2.47 → 2.55 |
| 약 28K, C1 | 542.78 → 504.76 | 544.41 → 507.10 | 2.93 → 2.96 |
| 약 14K, C4 | 786.35 → 728.19 | 799.85 → 739.43 | 5.80 → 5.79 |

4회 기동에서 셀별 4·4·4·8개 요청의 입력·출력 해시가 각각 일치했다. 서버 준비 직후 Riley가 추적한 장치 할당량은 2,023,017,024 → 2,241,815,616바이트로 208.66 MiB 증가했다. 두 설정의 수치는 각각 두 기동에서 같았다. [셀별 집계](../../benchmarks/evidence/20261207-latency-4090/followup/wide-ab.txt) · [명령 및 원자료](../../benchmarks/evidence/20261207-latency-4090/followup/wide-ab.tar.gz)

유휴 512행의 교차 부하에서 12개 wave의 기존 스트림 36개 모두 긴 입력 도착 당시 생성 중이었다. 기준 대비 기존 사용자의 전체 콘텐츠 간격 p95는 +0.037%, 긴 요청의 prefill과 겹친 간격 p95는 +0.007%였다. 두 지표 모두 +5% 기준을 통과했다. 48건 전체의 입력·출력 해시도 네 실행 모두 일치했다. 32K tile의 명시적 최대 스텝을 512행으로 확대하고 기본 budget은 256행으로 두었다. [다른 사용자 지연 집계](../../benchmarks/evidence/20261207-latency-4090/followup/wide-fair.json) · [재현 코드 및 원자료](../../benchmarks/evidence/20261207-latency-4090/followup/wide-fair.tar.gz)

## 장문 검색과 API

숫자 두 개를 그대로 반환하는 조회에서 page·tile·HF BF16 SDPA에 동일한 입력 토큰 ID를 주었다. 짧은 대조 입력(83토큰)에서는 세 구현 모두 두 번째 값만 맞히고 같은 출력을 냈다. 24,083토큰에서는 세 구현 모두 두 값을 복원하는 데 실패했다. HF와 처음 다른 출력 위치는 page가 2번째, tile이 24번째 토큰이었다. 이 과제만으로 장문 정답성 저하를 tile 구현에 귀속할 수 없다. 도구 호출과 인증을 포함한 현재 버전의 api_check는 42/42를 통과했다. [입력 ID·생성 ID·응답·API 검사표](../../benchmarks/evidence/20261207-latency-4090/followup/needle-api.tar.gz)

추가 대조에서는 blue·green 중 한 단어를 문서의 처음 또는 끝에 넣었다. 세 구현 모두 짧은 입력(48토큰)에서는 각각 4/4, 장문(24,048–24,049토큰)에서는 각각 0/4였다. 정답 단어 하나만 반환할 때 성공으로 채점했다. 장문 tile 한 건은 정답 색을 포함한 JSON을 생성했지만 지정 형식을 충족하지 못했다. [대조 입력·응답·재현 코드](../../benchmarks/evidence/20261207-latency-4090/followup/needle-control.tar.gz)

## 출력 일치와 측정 바이너리

Qwen2.5-0.5B의 GSM8K 정답 수는 기준과 후보 모두 59/1,319(4.47%)였다. 데이터셋 해시를 확인했고, HTTP 오류 0건, 문항별 응답 텍스트·출력 토큰 ID 해시·종료 사유·점수를 포함한 전체 1,319개 결과 행이 일치했다. 구조화 출력 32/32와 logprobs 테스트 80/80도 양쪽이 일치했다. 후보를 단독 실행한 장문 배치 불변성 검사는 C8·C32에서 각각 54/54였다. [문항별 집계 해시 및 테스트 결과](../../benchmarks/evidence/20261207-latency-4090/followup/output-parity.json)

| 실행 파일 | SHA-256 | 범위 |
|---|---|---|
| riley-cand12 | `a0d912c0552c9f4a039257397f41526b9bc81e6b3197e2e74b76ed4c05503605` | 이전 기준 |
| riley-cpu | `6229787867d8a8fac4e65e52d85611c527ce972ecb1a3666f80ebbc89302e1cb` | HEAD 596973bf4 + 샘플러 |
| followup-mixed-cpu/src/target/release/riley | `32cf65ebb1b349d1d9f3b39845a62045a64cac45a2aa7d412ced03d898500977` | 샘플러·스케줄러 지표·장치 속성 캐시, 32K 실험용 512행 허용 |

서버에서는 커밋 596973bf4에서 별도 소스 디렉터리를 만들어 측정 대상 변경만 적용했다. 로컬에 진행 중이던 speculative scheduler 변경은 이 바이너리에 포함되지 않았다.

짧은 greedy 8셀의 ABBA에서 요청별 입력·출력 해시가 8셀 모두 같았고, 처리량은 모두 계획의 −1% 기준 안이었다. TTFT p50 기준(+3%)은 7/8셀에서 통과했다. open-r6는 3.28 → 3.39ms였다. 이 셀에 대해 동일 조건으로 ABBA·BAAB를 한 번씩 더 측정하고, 최초 및 후속 실행의 지표를 함께 보존한다. [8셀 교대 측정](../../benchmarks/evidence/20261207-latency-4090/followup/short-ab.txt) · [요청별 기록](../../benchmarks/evidence/20261207-latency-4090/followup/short-ab.tar.gz)

로컬에서 Rust workspace 테스트 886개가 통과하고 9개가 ignored였다. server feature 테스트는 167개 통과·1개 ignored였다. runtime strict Clippy와 서버의 격리된 CUDA release strict Clippy가 통과했다. 로컬 서버 strict Clippy는 기존 speculative scheduler 작업의 두 진단(too_many_lines, needless_pass_by_value)에서 중단됐다.

추가 open-r6 교대 8회에서 192건씩의 입력·출력 해시가 동일했다. 후속 TTFT p50은 3.556 → 3.601ms(+1.26%), 최초 4회를 포함한 12회는 3.464 → 3.529ms(+1.89%)로 +3% 이내였다. [추가 교대 측정](../../benchmarks/evidence/20261207-latency-4090/followup/open-r6-and-row-cost.tar.gz)

## 30분 연속 부하

0.5B 통합 후보에서 8req/s Poisson 혼합 부하를 1,800초 실행했다. 13,619건이 완료되고 의도적 연결 해제 758건이 처리됐다. 오류 0건, overload 0건, aging override 0건이었다. 종료 시 대기·활성 요청이 비었고 장치 할당량이 안정화됐다. 시작 구간 → 종료 구간 TTFT p95는 40.54 → 39.26ms, E2E p95는 549.67 → 259.54ms였다. 서로 다른 시간대의 부하 구성도 바뀌므로 이 차이를 코드 변경의 효과로 해석하지 않는다. 후반 호스트 RSS 증가량은 0.48 MiB였다. 서버의 고정 길이 요청 관측 버퍼가 오래된 관측값 13,353건을 밀어냈고, 클라이언트 기록에서 실패한 요청은 0건이었다. [검사 결과와 카운터](../../benchmarks/evidence/20261207-latency-4090/followup/soak.json)
