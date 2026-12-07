# Recurrence-aware scheduling for Stream-HLS — 결과 (2026-11-29, 자동화 2026-11-30)

course project의 최종 결과 정리. 모든 수치는 이 폴더(`experiments/compiler_gaps/recii/`)와 `../results/`의 파일에서 왔다.
성능 지표는 원 논문처럼 **cycle 수**가 기준이고, 클록은 HLS 추정치를 참고로만 적는다.

## 0. 요약

Stream-HLS(FPGA'25)의 cost model은 II를 고정 규칙(4 아니면 1)으로 정해서, unroll로 길어진 덧셈 누적 경로(recurrence)를 모른다.
세 가지를 구현하고 측정했다.

| | 내용 | 대표 결과 |
|---|---|---|
| ① Score | cost model에 RecMII = ⌈L(U)/D⌉ 추가 (MINLP 제약) | 설계 67개 예측 오차 기하평균 **1.275× → 1.049×**, Opt3 **3.48× → 1.09×**; 모델만 바꿔 고른 설계 3/5에서 1.5–2.0× |
| ② Build | tree-first codegen 패스 + argmax/max(dim) 지원 | mvt@9024 RTL **555 → 307**; Opt3 7개 **II 16 → 4, 3.4–4.0×** |
| ③ Search | partial accumulator P를 최적화기 선택지로 추가 + codegen | atax Opt5 RTL **1.56× (9024), 1.67× (220)**; Opt3 codegen 9.9–12× (자원 초과 주의) |
| 자동화 (§10) | 상수 자동 보정 + 예측식·codegen 일치 + 합성 피드백 루프 + accumulator 축소 | 12개 설계 모두 예측 II = 실제 II, **예측 vs RTL 1–10%**; atax@220 예산 안 **1.15×**, atax@9024 **1.58×**, Opt3 tree-first 대비 1.6–3.5×, 모두 장치 안 |

§5의 ③ 숫자는 상수를 손으로 정한 버전이고(atax@220 1.67×는 DSP 예산 초과), **§10이 자동화 후의 최종 결과**다.

가장 중요한 관찰은 ③에 있다. atax(y = Aᵀ(Ax))에서 P가 없으면 최적화기는 루프 순서를 바꿔(G) recurrence를 피하는데,
그러면 중간 결과가 끝에 한꺼번에 나와 다음 노드와 겹치지 못한다. P를 허용하면 순서를 유지해 스트리밍하고 P로 II=1을 맞춘다.
**G냐 P냐가 이웃 노드의 스트림 순서에 달려 있고, 전역 최적화기가 이를 골랐다.** (제안서의 핵심 주장)

## 1. 실험 환경

- 컴파일러: Stream-HLS commit 00c6219 + 우리 변경 (커밋 안 함, `bin-frozen-*/source.diff`에 단계별 diff).
  기본값(환경변수 없음)은 원래 동작이며 출력이 아티팩트와 바이트 단위로 같다.
- 솔버: AMPL (amplpy 0.18.1, AMPL for Academics) + Gurobi 14.0.0.
- HLS: Vitis HLS 2025.1, xcu55c, 3.33 ns, `-unsafe_math_optimizations` (아티팩트 hls.tcl과 같고 part만 xcu280 → xcu55c).
  아티팩트의 RTL cycle은 Vitis 2023.2 cosim 값이다 (`../results/all_designs.csv`).

## 2. 재현 (T1)

- 원래 모델 재실행 예측이 아티팩트와 일치: **83/89** (나머지 6개는 0.002–2.3% 차이이고, 그중 MultiHeadSelfAttention1 Opt4/Opt5 2개는
  아티팩트 실행과 우리 실행 모두 20분 solver 시간제한에서 멈춘다).
- **아티팩트 버전 차이 발견**: 89개 중 41개(CNN/MLP/transformer/synthetic 전부 + PolyBench 2560의 atax/bicg/gesummv/k3mm/mvt Opt3–5)는
  공개 코드와 다른 DSP 계산(reduction lane당 1, 연산 계수 없음)으로 만들어졌다. `STREAMHLS_DSP_LEGACY=1`로 되살렸고,
  `repro_all.py --legacy-auto`가 아티팩트 .mod를 보고 설계별로 자동 판별한다.

## 3. ① RecMII cost model

구현 (`lib/Support/DFG.cpp`): `STREAMHLS_RECII=1`(현재 codegen, L = 4·⌈log2(U+1)⌉) / `=2`(tree-first, L 상수).
노드·permutation마다 AMPL 변수 `ii`를 두고 `ii · D ≥ L` (D = reduction loop 안쪽 tile loop trip의 곱, U = unroll된 reduction lane 수).
`STREAMHLS_FIX_SOLUTION`으로 주어진 설계를 고정해 점수만 매길 수 있다.

**루프 단위** (II가 HLS 실제값과 일치하는 루프 수)

| 데이터 | 원래 규칙 | RecMII |
|---|---|---|
| 2023.2 아티팩트, 누적 루프 261개 (포트 제한 설계 제외) | 226 (최대 4.0× 오차) | **252** (최대 2.0×) |
| 2025.1 보정 커널 63개, D ≥ 8 | 29/42 | **42/42** |
| 2025.1 보정 커널, D ≤ 4 | 7/21 | 2/21 |

D ≤ 4에서는 HLS가 타이밍 위반(200-887)을 감수하고 덧셈을 같은 cycle에 몰아 넣어 어떤 공식도 맞지 않는다 (cycle은 적지만 클록 실패).
tree-first codegen은 L = 8 하나로 D ≥ 8에서 42/42.

**설계 단위** (같은 설계를 고정해 예측, RTL은 아티팩트 2023.2; `prediction_error.md`)

| | n | 원래 모델 | RecMII |
|---|---|---|---|
| 전체 기하평균 / 최대 / 10% 이내 | 67 | 1.275× / 4.02× / 53 | **1.049× / 2.63× / 61** |
| Opt3 | 10 | 3.484× / 4.02× | **1.091× / 1.24×** |
| Opt4 | 9 | 1.253× / 2.96× | **1.034× / 1.08×** |
| Opt5 | 27 | 1.055× / 2.16× | 1.066× / 2.63× |

예: gemm Opt3 95,996 → **383,984** (RTL 384,038), mvt@9024 255 → **510** (RTL 550).

**회귀/한계**
- MHSA Opt5: 원래 예측이 정확(35,135 vs 35,143)했는데 RecMII는 92,472. U=2, D=1에서 HLS는 II=4를 냈지만 공식은 8 (2023.2의 U=2 예외),
  그리고 node9는 HLS가 루프 구조를 바꿔 어떤 모델도 못 맞춘다.
- RecMII 모델이 스스로 고른 mvt@9024 설계(D = L = 20 경계)는 2025.1에서 II=2 → 690 cycles로 원래(555)보다 느렸다.
  모델이 스스로 고른 설계(f1)의 결과는 §6.

## 4. ② codegen

**tree-first 패스** `-streamhls-tree-first-reduction` (`lib/Transforms/TreeFirstReduction.cpp`):
unroll된 reduction loop을 안쪽으로 옮겨 펼치고, 곱 U개를 명시적 균형 트리로 더한 뒤 accumulator에 덧셈 한 번
(`old = first ? init : acc; acc = old + tree(...)`), 함수에 `#pragma HLS expression_balance off`.
조건문(init/final)이 첫/마지막 reduction 반복에서만 참인지 열거로 검사하고, 스트림 read 순서가 보존될 때만 적용한다.

| 설계 (2025.1) | 원래 | tree-first | 비고 |
|---|---|---|---|
| mvt@9024 Opt5 | II 2, **555 (RTL)** | II 1, **307 (RTL)** | 손으로 고친 v2와 동일, 추정 클록 4.91 → 2.39 ns |
| gemm Opt3 | II 16, 384,019 | II 4, 96,056 | 4.0× (csynth) |
| k2mm Opt3 | 574,614 | 143,742 | 4.0× |
| k3mm Opt3 | 1,276,845 | 319,297 | 4.0× |
| bicg Opt3 | 17,079 | 4,310 | 4.0× |
| gesummv Opt3 | 10,018 (RTL 10,030) | 2,552 (RTL 2,553) | 3.9× |
| atax Opt3 | 18,152 | 5,384 | 3.4× |
| mvt Opt3 | 10,655 | 3,172 | 3.4× |

Opt5 설계들은 이미 II=1이라 cycle은 같고(예: atax@9024 2,180 → 2,199 RTL) 추정 클록만 좋아진다.
모든 변형은 g++로 원래 설계 출력과 비교했다(상대 오차 ≤ 1e-6).

**argmax / max(dim)** (원래 crash): 원인 3곳 수정 — cost model의 "load 사용처 1개" assert,
노드가 자기 밖의 load/store까지 수집하던 문제, 출력 load가 없는 accumulator의 초기화 병합(SPSC `StoreLoadStore` 패턴).
이제 O1/O5 컴파일, csim golden 일치, argmax O5 **RTL cosim PASS (261 cycles)**.

## 5. ③ 탐색 공간 확장: partial accumulator P

> 이 절은 상수를 손으로 정한 첫 버전(L = 4, codegen P = 16)이다. 예측식과 codegen이 어긋나 atax@220이 예산을 넘었다.
> 자동 보정·피드백 이후의 결과는 §10.

**모델**: `STREAMHLS_RECII_P=1`, 노드별 P ∈ {1,2,4,8,16} (one-hot), `ii · D · P ≥ L`, 합치기 DSP 2·(P−1)·출력 lane.
tree-first 모델로 P 없음(q2) vs P 허용(q3) 최적화:

| 설계 | P 없음 | P 허용 | 예측 개선 |
|---|---|---|---|
| Opt3 PolyBench 7개 | | | 3.1–4.0× |
| atax@220 / @2560 / @9024 Opt5 | 15,794 / 2,105 / 2,105 | 8,034 / 1,105 / 1,105 | 1.97× / 1.90× / 1.90× |
| k2mm@220, k3mm@2560 Opt5 | | | 1.02–1.04× |
| 나머지 Opt5 | | | 변화 없음 (G로 충분) |

**codegen** (tree-first 패스 옵션 `partial-latency=16`): reduction loop r\*를 순서 그대로 (kk, p)로 나누고(나누어떨어지지 않으면 guard),
accumulator를 `acc[idx][p]`로 늘리고, 마지막 iteration에서 P개를 트리로 합친다. HLS에서 세 가지를 실측으로 찾았다 (`calib_p/`).
1. `acc[k % P]`나 partial마다 bank를 두면 HLS가 의존 거리를 못 봐서 II가 오히려 나빠진다 (II 4 → 6).
2. lane이 여러 개면(실제 설계) 어떤 배치도 HLS가 거리를 못 봐서 II=6. `#pragma HLS dependence inter distance=P true`가 필요하다.
   그런데 pragma만 붙이면 마지막 합치기가 최근에 쓴 partial을 일찍 읽어 **RTL 결과가 틀린다** (cosim 오차 2.35).
   → 합치기는 매 iteration 갱신하는 shadow 배열 `fin`에서 읽고, pragma는 recurrence 전용 `acc`에만 붙인다.
3. recurrence 경로가 8 cycle을 조금 넘어서 P=8로는 II=2, **P=16에서 II=1** (cosim PASS).

**HLS 결과** (2025.1)

| 설계 | 원래 | P 없음 | **P (q3 / tfp16)** | DSP | 비고 |
|---|---|---|---|---|---|
| atax@9024 Opt5 (RTL) | 2,180 | 2,199 | **1,394 (1.56×)** | 1,502 → 1,921 | 예측 1.90×, 예산 안 |
| atax@220 Opt5 (RTL) | 15,855 | 15,861 | **9,484 (1.67×)** | 202 → 255 | 예측 1.97×, **예산 220 초과** |
| gesummv Opt3 (RTL) | 10,030 | 2,553 | **877 (11.4×)** | 142 → 1,620 | 셋 다 cosim PASS |
| gemm Opt3 | 384,019 | 96,056 | 32,084 | 474 → 3,842 | 예산 2,560 초과 |
| k2mm Opt3 | 574,614 | 143,742 | 57,756 | 307 → 3,478 | 예산 초과 |
| k3mm Opt3 | 1,276,845 | 319,297 | 124,469 | 200 → 6,659 | **BRAM 6,500 > 장치 4,032** |
| atax / bicg / mvt Opt3 | 18,152 / 17,079 / 10,655 | 5,384 / 4,310 / 3,172 | 3,773 / 2,700 / 2,307 | | 루프 하나 II=2 남음; atax RTL 3,949 PASS |

Opt3 행은 아티팩트 설계(원래 II=16을 가정한 unroll)에 codegen만 적용한 것이라 자원 제약을 지키지 않는다.
원래 설계는 II=16이어서 HLS가 연산기를 시분할했고, II=1이 되면서 모두 실체화되고 합치기 덧셈(P−1개 × lane)과
partial 저장소(×P, shadow ×2)가 붙는다. 자원까지 맞춘 비교는 P를 고른 모델 설계(atax 행)이며, 이 경우
모델은 P=4 기준으로 비용을 셌는데 codegen은 HLS 때문에 P=16을 써서 DSP를 과소 추정했다 (220 예산 초과의 원인).

## 6. ①만으로 고른 설계 (f1)

RecMII 모델로 다시 최적화하면 12개 설계에서 다른 설계를 고르고 예측이 1.14–2.19× 좋아진다(대부분 루프 순서를 못 바꾸는 Opt3/Opt4).
그중 5개를 HLS로 확인했다 (`hls/results.csv`).

| 설계 (2025.1 csynth) | 원래 설계 | RecMII 모델이 고른 설계 | 실측 | 예측 |
|---|---|---|---|---|
| gemm Opt3 | 384,019 (II 16) | 256,029 (II 8) | **1.50×** | 1.50× |
| k2mm Opt3 | 574,614 | 334,439 | **1.72×** | 1.73× |
| FeedForward Opt4 | 131,169 (II 2) | 65,628 (II 1) | **2.00×** | 1.99× |
| mvt Opt3 | 10,655 | 10,903 | 0.98× | 1.21× |
| mvt@9024 Opt5 | 555 (RTL) | 690 | 0.80× | 1.60× |

codegen을 바꾸지 않아도 모델만 고치면 5개 중 3개에서 예측대로 1.5–2.0× 빨라졌다 (출력은 원래 설계와 비트 단위로 같음).
mvt 두 경우는 L ≈ D 경계에서 모델이 낙관적이었다. 같은 Opt3 설계라도 ② tree-first를 적용하면 훨씬 더 빠르다
(gemm 96,056, k2mm 143,742): ①만으로는 깊은 덧셈 트리 아래에서 덜 나쁜 설계를 고를 뿐이고, ②가 원래 계획한 병렬화를 살린다.

## 7. 한계

- csynth latency는 dataflow 설계에서 RTL과 크게 다를 수 있다 (atax: csynth 1,141 vs RTL 2,180; atax@9024 P 설계는 csynth상 느리지만 RTL에선 1.56× 빠름).
  결론은 cosim 값으로 냈다.
- D ≤ 4에서 HLS의 연산 압축(타이밍 위반) 때문에 RecMII의 cycle 예측이 보수적이다.
- P 설계의 자원 모델: 합치기 덧셈과 partial 저장소(BRAM)를 정확히 반영하지 않는다. → §10에서 accumulator를 진행 중인
  출력만큼으로 줄였고(k3mm BRAM 7,680 → 740), BRAM은 합성 피드백으로 확인한다. 합치기 덧셈 공유는 아직 남은 일.
- 아티팩트 RTL은 Vitis 2023.2, 우리 측정은 2025.1 (part도 다름). 같은 표 안에서는 같은 도구로만 비교했다.
- 20분 시간제한이 걸린 설계(MHSA, ResidualBlock)는 솔버 결과가 실행마다 다를 수 있다.

## 8. 재현

- 평가 체인: `run_chain.sh` (r0 원래 모델 → r1/r2 아티팩트 설계 고정 RecMII/tree-first → f1/f2 새 최적화),
  PolyBench legacy 15개는 `run_legacy_poly.sh` (`*L` 폴더). 분석 `python3 analyze.py --md prediction_error.md`.
- P 모델 비교: `run_p_study.sh` (q2/q3, legacy는 q2L/q3L).
- HLS: `hls/tf_setup.py`, `hls/f_setup.py`, 큐 `hls/queue_worker.sh`, 수집 `hls/collect.py`.
- 보정: `calib/` (126 csynth), `calib_p/` (P 마이크로벤치마크, cosim 포함).
- 루프 단위 검사: `../scripts/recmii_check.py`.

## 9. 상태 (2026-11-29 19:05; 11-30 자동화는 §10)

- 위 수치는 모두 측정 완료. 평가 체인의 마지막 단계 f2(tree-first 모델로 89개 전체 재최적화, P 없음)도 끝났다:
  89개 중 **1개(MHSA Opt5, 예측 1.43×)만** 다른 설계를 골랐다. 즉 tree-first codegen을 쓰면 원래 최적화기가 고른 설계가
  이미 (고친 모델 기준으로도) 거의 최적이고, 이득은 ②가 계획한 병렬화를 살리는 데서, 그리고 스트림 순서가 걸린 경우 ③의 P에서 나온다.
- 소스와 스크립트는 GitHub `gaeunchae/Stream-HLS` 브랜치 `recurrence-aware`에 있다(12-02). 단계별 바이너리 사본은 `bin-frozen-*/source.diff`.
- `RESULTS_SO_FAR.md`는 이 문서로 대체되었다.

## 10. 자동화: 자동 보정 → 예측식·코드 생성기 일치 → 합성 피드백 (2026-11-30)

§5까지의 ③은 상수를 사람이 정했다(덧셈 왕복 L = 4, 코드 생성기의 장부 수 P = 16, 서로 따로).
그래서 예측식은 장부 4권, 실제 코드는 16권을 써서 atax@220이 DSP 예산을 넘었다(255 / 220).
이를 세 단계로 자동화했다. 모든 숫자는 Vitis HLS 2025.1, xcu55c, 3.33 ns.

### 10.1 자동 보정 (`tools/streamhls-calibrate/streamhls_calibrate.py`)

- 시험 커널: 최적화 직후 형태(타일링된 band, 파이프라인 tile loop, unroll된 point loop, init/final if, 스트림 출력)의
  reduction 노드를 MLIR로 만들고, **컴파일러 자신의** tree-first 패스와 C++ 생성기로 C++을 만든 뒤 csynth해서 II를 읽는다.
  손으로 쓴 C++이 아니므로 코드 생성기가 바뀌면 시험 커널도 따라 바뀐다.
- 캐시: (HLS 버전, part, clock, config_compile, 시험 커널 C++ hash)마다 JSON 하나. 생성 코드가 바뀌면 바뀐 커널만 다시
  합성한다(커널별 결과 재사용). 컴파일러는 `STREAMHLS_RECII_CALIB`로 읽는다. `--ensure`는 있으면 재사용, 없으면 보정.
- 결과(시험 커널 46개, 처음 30개 합성 약 15분): 축소 전 코드는 다음 규칙에 모두 맞는다.

| 형태 | 왕복 L (II = ⌈L / 거리⌉) | 맞은 커널 |
|---|---|---|
| 원래 codegen (합계 1개) | 4·⌈log2(U+1)⌉ + **2·[D ≥ 2]** | 16/16 |
| tree-first, P = 1 | 4 + **2·[D ≥ 2]** | 8/8 |
| partial accumulator P > 1 (거리 P·D), accumulator 축소 전(메모리) | 6 + 4·⌈log2 U⌉ | 17/17 |
| 위에서 P가 반복 수를 못 나눔 (guard) | 추가 0 (빈 반복은 남음) | 5/5 |
| partial, accumulator 축소 후(레지스터, 10.2의 5번) | 4 + 4·⌈log2 U⌉ (가장 많이 맞는 값) | 12/17, guard 4/5 |

  - [D ≥ 2] 항: 같은 합계를 연속 반복에서 갱신하면(D = 1) HLS가 레지스터에 두고, 아니면 메모리 read-modify-write라 2 cycle 더 걸린다.
    상수 하나로 맞추면 원래 codegen 10/16, tree-first 6/8. §3–§5에서 헷갈렸던 "4 cycle"(gemm tree-first, D = 1)과
    "8 넘음"(P = 8에서 II 2)은 이 표의 서로 다른 칸이었다.
  - partial: HLS가 accumulator를 일찍 읽어서 곱셈 트리 깊이가 경로에 들어간다(레인 수 2 vs 10은 무관).
    accumulator를 레지스터로 줄이면 HLS가 timing을 깎아 압축하느냐에 따라 P별 II가 들쭉날쭉해진다(U = 4: P = 4 → II 1, P = 8 → II 2).

### 10.2 예측식과 코드 생성기를 하나로

- 최적화기가 고른 P를 파이프라인 루프에 `hls.partials`로 붙이고 tree-first 패스가 그대로 쓴다. 커널 파이프라인 옵션
  `tree-first=1`로 컴파일 한 번에 끝난다. 노드마다 `recii-node {...}`(예측 II, P, U, D, L)를 출력하고 루프에
  `hls.dfg_node`를 붙여 HLS 함수를 모델 노드로 되짚는다.
- 이 과정에서 찾아 고친 문제:
  1. 의존 거리 pragma가 P였는데 실제 거리는 P·D (D > 1이면 HLS가 거리를 짧게 보고 II를 키운다). 이전 측정은 모두 D = 1이라 영향 없음.
  2. P가 지연을 줄이지 않아도 예산이 남으면 아무 P나 골랐다 → 목적함수에 (P−1) tie-breaker.
  3. P가 반복 수를 못 나누면(atax 41, 소수) 마지막 pass가 guard되고 빈 반복이 남는데 모델에 없었다 →
     kk = ⌈x / P⌉, 시간식의 x를 kk·P로 치환. 처음엔 II에 비율을 곱했다가, 시간 변수가 정수라 padding이 있는 P가 전부
     infeasible이 되는 버그를 만들었다(Gurobi IIS로 찾음). 이 버그 때문에 한동안 atax에서 P가 사라졌었다.
  4. tree depth 변수에 하한만 있어서 솔버가 depth를 부풀려 다른 설계점의 보정을 끌어다 썼다 → 정확한 depth 제약.
  5. **accumulator 크기**: partial accumulator와 shadow 배열을 (출력 전체 × P)로 잡아 k3mm이 BRAM 7,680(장치 4,032)을 썼다.
     reduction loop 바깥의 출력 tile loop가 돌기 전에 그 tile의 누적이 끝나므로, 진행 중인 출력만큼(lane × D × P)이면 된다.
     tree-first 패스가 바깥 tile IV를 index에서 빼고 크기를 남은 index의 범위로 줄인다(k3mm [180][210][32] → [4][10][32];
     g++ 출력은 원래 설계와 상대 오차 ≤ 6e-7). §7의 "남은 일"이었던 항목.

### 10.3 합성 피드백 루프 (`autocal/feedback4.py`)

작은 시험 커널이 실제 노드를 다 대표하지는 못한다(예: U = 10–15 노드는 P = 16에서 II 1, 시험 커널 규칙은 II 2;
accumulator를 줄인 뒤에는 HLS가 timing을 깎아 압축하느냐에 따라 P별 II가 들쭉날쭉). 그래서 설계 자체를 합성해 맞춘다.

1. 보정된 모델로 설계를 고르고 csynth → 노드별 실제 II.
2. 예측과 다르면 그 노드의 L을 고친다. 측정 하나가 L의 구간 ((II−1)·거리, II·거리]을 주고, 노드별 공통 shift 하나 +
   측정점(P, tree depth)별 보정으로 지금까지의 측정을 모두 재현한다(`STREAMHLS_RECII_NODE_ADJ`). 다시 최적화.
3. 모델이 버린 선택지는 합성되지 않으므로, 낙관적 모델(트리 항 없음)이 고르는 설계가 10% 이상 이득이면 그것도 합성한다.
4. 장치 자원(BRAM / DSP / LUT)을 넘으면 P를 절반으로 제한한다(원래 Stream-HLS 모델에 BRAM 항이 없다).
5. 모든 노드의 예측 II = 실제 II이고 장치 안이면 끝. 설계마다 csynth 1–6번(수 분, k3mm은 수십 분).

**결과** (12개 설계; RTL은 cosim, 빈 칸은 csynth만. Opt3 설계는 csynth ≈ RTL: gesummv 885 / 876, bicg 2,697 / 2,693, mvt 1,178 / 1,170.
단계별 기록(노드별 예측/실제 II, 보정)은 `autocal/fb4_summary.md`)

| design | original (2025.1) csynth / RTL | tree-first P=1 csynth / RTL | first calibrated choice: pred / csynth | **final: pred / csynth / RTL** | RTL/pred | final DSP / BRAM | steps |
|---|---|---|---|---|---|---|---|
| 220_opt5_atax | 8,055 / 15,855 | 8,061 / 15,861 | 12,768 / 24,790 | **13,723 / 13,598 / 13,799** | 1.01 | 205 / 196 | 4 |
| 2560_opt3_atax | 18,152 /  | 5,384 /  | 4,223 / 2,456 | **2,527 / 2,456 / 2,662** | 1.05 | 2222 / 0 | 5 |
| 2560_opt3_bicg | 17,079 /  | 4,310 /  | 2,622 / 2,697 | **2,622 / 2,697 / 2,693** | 1.03 | 1433 / 0 | 6 |
| 2560_opt3_gemm | 384,019 /  | 96,056 /  | 43,999 / 44,081 | **28,159 / 28,241 / 28,241** | 1.00 | 2428 / 200 | 3 |
| 2560_opt3_gesummv | 10,018 / 10,030 | 2,552 / 2,553 | 1,598 / 885 | **799 / 885 / 876** | 1.10 | 1620 / 0 | 4 |
| 2560_opt3_k2mm | 574,614 /  | 143,742 /  | 95,070 / 95,186 | **84,541 / 84,622 / 85,802** | 1.01 | 1939 / 240 | 6 |
| 2560_opt3_k3mm | 1,276,845 /  | 319,297 /  | 96,430 / 96,563 | **90,046 / 90,172 / 90,159** | 1.00 | 4981 / 740 | 4 |
| 2560_opt3_mvt | 10,655 /  | 3,172 /  | 1,599 / 1,665 | **1,119 / 1,178 / 1,170** | 1.05 | 2905 / 1280 | 5 |
| 2560_opt5_atax | 1,141 / 2,180 | 1,160 / 2,199 | 1,703 / 1,785 | **1,287 / 1,361 / 1,393** | 1.08 | 1921 / 600 | 3 |
| 2560_opt5_k3mm | 49,285 / 50,350 | 49,526 / 50,591 | 49,019 / 49,526 | **49,019 / 49,526 / 50,591** | 1.03 | 2506 / 540 | 1 |
| 9024_opt5_atax | 1,141 / 2,180 | 1,160 / 2,199 | 1,703 / 1,785 | **1,287 / 1,361 / 1,393** | 1.08 | 1921 / 600 | 3 |
| transformers_opt5_FeedForward | 65,605 / 65,998 | 65,611 / 66,004 | 65,550 / 65,645 | **65,550 / 65,645 / 65,813** | 1.00 | 3648 / 896 | 1 |

- **예측 정확도**: 루프가 끝난 설계는 12개 모두 노드별 예측 II = 실제 II이고, 예측 cycle이 csynth와 0.1–10% 안에서 맞는다.
  RTL로 확인한 설계는 RTL/예측 220 opt5 atax 1.01, opt3 atax 1.05, opt3 bicg 1.03, opt3 gemm 1.00, opt3 gesummv 1.10, opt3 k2mm 1.01, opt3 k3mm 1.00, opt3 mvt 1.05, opt5 atax 1.08, opt5 k3mm 1.03, 9024 opt5 atax 1.08, transformers opt5 FeedForward 1.00.
  보정된 모델이 처음 고른 설계는 맞지 않는 경우가 많았다: gemm(예측 43,999, 실제 II 1이라 csynth 44,081은 맞지만 더 좋은 설계를 놓침),
  gesummv(예측 1,598, csynth 885), atax@220(P 설계를 II 1로 봤지만 실제 II 2, csynth 24,790).
- **루프가 더 좋은 설계를 찾음**: 처음 선택 대비 csynth gemm 44,081 → 28,241, k2mm 95,186 → 84,622, mvt 1,665 → 1,178,
  k3mm 96,563 → 90,172, atax Opt5 1,785 → 1,361. 시험 커널 규칙이 실제 노드에서 P를 비관적으로 봐서 놓쳤던 선택지를
  낙관적 탐색 + 측정으로 되찾았다.
- **보정의 크기**: 실제 노드의 왕복은 시험 커널보다 대개 짧다(공통 shift −4 … −16). 즉 시험 커널은 사전값이고,
  최종 숫자는 설계 자체의 합성이 정한다.
- **자원**: accumulator 축소 후 12개 모두 장치 안(BRAM 최대 1,280 / 4,032). 현재 DSP 계산을 쓰는 설계는 예산 안이다
  (atax@220 205 / 220, atax@9024 1,921 / 9,024, gemm 2,428 / 2,560, k2mm 1,939 / 2,560). legacy 계산(lane당 1)으로
  만든 아티팩트 설계(PolyBench 2560의 atax/bicg/gesummv/mvt/k3mm, FeedForward)는 "예산 512"가 실제 DSP를 뜻하지 않는다
  (HLS 1,433–4,981).

### 10.4 ③ 결론 갱신

- **atax@220**: 예산 220 안에서 P 설계를 찾았다. RTL 15,861(P 없음) → **13,799 (1.15×)**, DSP 205, 예측 13,723 (오차 0.6%).
  §5의 1.67×(9,484)는 DSP 255로 예산 밖이었다.
- **atax@9024**: 자동으로 고른 설계 = 16권 설계(accumulator 축소판). RTL 1,393 (1.58× vs P 없음 2,199, 예측 대비 1.08), 예측 1,287.
  손으로 정한 모델의 예측은 1,105였다(RTL 1,394 대비 26% 낮음).
- **Opt3**: tree-first(P = 1) 대비 추가 이득 — gemm 96,056 → 28,241 (RTL, 3.4×), k3mm 319,297 → 90,172 (3.5×),
  gesummv 2,553 → 876 (RTL, 2.9×), mvt 3,172 → 1,170 (RTL, 2.7×), atax 5,384 → 2,662 (RTL, 2.0×), k2mm 143,742 → 85,802 (RTL, 1.7×),
  bicg 4,310 → 2,693 (RTL, 1.6×). 원래 설계 대비로는 6.3–14×. 단 원래 Opt3 설계는 II 16이라 HLS가 연산기를 시분할해서
  DSP를 적게 썼다(예: gemm 474 vs 최종 2,428, 둘 다 예산 2,560 안).
- **Opt5 나머지** (RTL): k3mm@2560은 최종 설계가 tree-first(P = 1)와 같은 설계다(최적화기가 아티팩트와 같은 루프 순서·tiling을 고름). RTL 50,591로 원래 설계 50,350보다 0.5% 느리다(tree-first codegen의 비용, 설계 선택은 같음). FeedForward는 한 노드에 P = 16을 골랐고 RTL 65,813으로 원래 설계 65,998, tree-first 66,004 대비 1.003×(예측 이득 0.3%와 일치). 두 경우 모두 G(루프 순서)로 충분해 P로 얻는 게 거의 없다.
- 핵심은 이 숫자들이 **모델이 예측한 대로** 나온다는 점이다. §5에서는 P 설계의 예측이 실제와 26%(atax@9024)–2.5×(Opt3 bicg, II 2) 어긋났다.

### 10.5 한계

- 시험 커널 규칙만으로는 실제 노드를 다 못 맞춘다. 피드백 루프가 설계마다 csynth 3–6번(수 분, 큰 설계는 수십 분)을 쓴다.
- 보정은 설계·노드별이라 다른 설계로 옮겨지지 않는다. 보정이 일관되게 음수이므로 실제 노드에 더 가까운 시험 커널
  (출력이 큰 배열, 실제 스트림 입력)이 다음 단계다.
- accumulator를 레지스터로 줄인 뒤에는 HLS가 timing을 깎아 압축하느냐에 따라 P별 II가 들쭉날쭉하다(U = 4에서 P = 4 → II 1,
  P = 8 → II 2). 시험 커널 규칙의 맞은 수도 partial 12/17로 떨어졌고, 루프가 이를 설계별로 메운다.
- BRAM은 모델에 없고 사후 확인(P 절반 제한)으로만 다룬다. legacy DSP 계산 설계의 예산은 의미가 약하다.
- csynth는 dataflow 설계에서 RTL과 다를 수 있어(atax: csynth 1,361) 최종 비교는 cosim으로 했다.
- 루프는 csynth II로만 맞춘다. 클록(추정 2.4–3.6 ns)과 배치·배선은 확인하지 않았다(원 논문과 같은 cycle 기준).

### 10.6 재현

- 보정: `python3 tools/streamhls-calibrate/streamhls_calibrate.py --bin <bin> --cache <dir>` (`--ensure`: 있으면 재사용).
  결과 `autocal/cache/recii_2025.1_xcu55c-fsvh2892-2L-e_3.33ns_30cfac.json`, 실행 스크립트 `autocal/run_calib.sh`.
- 컴파일: `STREAMHLS_RECII=2 STREAMHLS_RECII_P=1 STREAMHLS_RECII_CALIB=<json> streamhls-opt ... -streamhls-kernel-pipeline="... tree-first=1"`.
- 전체 탐색: `run_q3c4.sh` (보정 모델 q3c4, 낙관적 q3opt2; 비교 `qc_compare.py`).
- 합성 피드백: `autocal/feedback4.py --rel <artifact path> --out fb4/<tag>` (배치 `autocal/run_fb4_worker.sh`, 요약 `autocal/fb_summary.py`),
  최종 설계 cosim `autocal/stage_final.py --fb fb4 --stage fbfinal4 --enqueue`, 표 `autocal/final_table.py --fb fb4`.
- 바이너리: `bin-frozen-1130k` (source.diff 포함). 중간 단계: fb(노드별 상수 보정), fb2(설계점 보정 + 자원), fb3(정확한 depth),
  fb4(accumulator 축소). 결론은 fb4로만 냈다.

### 10.7 상태

- 모든 최종 설계의 측정이 끝났다.
- 소스와 스크립트는 GitHub `gaeunchae/Stream-HLS` 브랜치 `recurrence-aware`에 있다(12-02). 단계별 바이너리 사본은 `bin-frozen-1130*/source.diff`.
