# Synthesis-in-the-loop check (Vitis HLS 2025.1 csynth)

Each step: the model's predicted cycles, csynth cycles, and per node the model's II / the II HLS achieved (P = partial accumulators). Corrections are per-node changes of the loop-carried latency.

## 220_opt5_atax

| step | model | predicted | csynth | DSP (model/HLS) | node II pred/meas (P) |
|---|---|---|---|---|---|
| it0 | calibrated | 12,768 | 24,790 | 208/139 | n1:1/1, n0:1/2 (P=4) |
| it1 | calibrated | 15,794 | 8,061 | 200/202 | n1:1/1, n0:1/1 |
| explore1 | optimistic | 11,520 | 22,963 | 192/130 | n1:1/1, n0:3/2 (P=8) |
| it2 | calibrated | 13,723 | 13,598 | 204/205 | n1:1/1, n0:1/1 (P=8) |

corrections: {'0': {'single': 0, 'partial': 0, 'points': [{'P': 4, 'lvl': 0, 'delta': 1}]}}; final: it2 (predicted 13,723, csynth 13,598)

## 2560_opt3_atax

| step | model | predicted | csynth | DSP (model/HLS) | node II pred/meas (P) |
|---|---|---|---|---|---|
| it0 | calibrated | 4,223 | 2,456 | 300/2732 | n1:2/1 (P=16), n0:1/1 (P=32) |
| it1 | calibrated | 2,943 | 2,456 | 300/2732 | n1:1/1 (P=16), n0:1/1 (P=32) |
| explore1 | optimistic | 2,183 | 4,683 | 300/457 | n1:8/3 (P=2), n0:5/4 (P=4) |
| it2 | calibrated | 2,527 | 3,767 | 300/1615 | n1:1/2 (P=8), n0:1/1 (P=16) |
| it3 | calibrated | 2,527 | 2,456 | 300/2222 | n1:1/1 (P=16), n0:1/1 (P=16) |

corrections: {'0': {'single': 0, 'partial': -4, 'points': []}, '1': {'single': 0, 'partial': -4, 'points': [{'P': 2, 'lvl': 4, 'delta': -10}]}}; final: it3 (predicted 2,527, csynth 2,456)

## 2560_opt3_bicg

| step | model | predicted | csynth | DSP (model/HLS) | node II pred/meas (P) |
|---|---|---|---|---|---|
| it0 | calibrated | 2,622 | 2,697 | 300/1692 | n2:2/2 (P=16), n0:2/1 (P=16) |
| it1 | calibrated | 2,622 | 2,697 | 300/1482 | n2:2/2 (P=16), n0:2/1 (P=8) |
| it2 | calibrated | 2,622 | 4,636 | 300/726 | n2:2/2 (P=16), n0:2/4 (P=4) |
| it3 | calibrated | 2,622 | 2,697 | 280/1433 | n2:2/2 (P=16), n0:1/1 (P=8) |
| explore3 | optimistic | 1,147 | 7,687 | 300/273 | n2:5/5 (P=4), n0:8/7 (P=2) |
| it4 | calibrated | 2,622 | 2,697 | 280/1433 | n2:2/2 (P=16), n0:1/1 (P=8) |

corrections: {'0': {'single': 0, 'partial': -6, 'points': [{'P': 8, 'lvl': 4, 'delta': -6}]}}; final: it4 (predicted 2,622, csynth 2,697)

## 2560_opt3_gemm

| step | model | predicted | csynth | DSP (model/HLS) | node II pred/meas (P) |
|---|---|---|---|---|---|
| it0 | calibrated | 43,999 | 44,081 | 2496/2469 | n0:1/1 (P=16) |
| explore0 | optimistic | 26,399 | 52,874 | 2560/1443 | n0:5/2 (P=4) |
| it1 | calibrated | 28,159 | 28,241 | 2425/2428 | n0:1/1 (P=8) |

corrections: {'0': {'single': 0, 'partial': -12, 'points': []}}; final: it1 (predicted 28,159, csynth 28,241)

## 2560_opt3_gesummv

| step | model | predicted | csynth | DSP (model/HLS) | node II pred/meas (P) |
|---|---|---|---|---|---|
| it0 | calibrated | 1,598 | 885 | 200/1620 | n2:2/1 (P=16), n0:2/1 (P=16) |
| it1 | calibrated | 799 | 885 | 200/1620 | n2:1/1 (P=16), n0:1/1 (P=16) |
| explore1 | optimistic | 649 | 4,597 | 200/230 | n2:8/7 (P=2), n0:8/7 (P=2) |
| it2 | calibrated | 799 | 885 | 200/1620 | n2:1/1 (P=16), n0:1/1 (P=16) |

corrections: {'0': {'single': 0, 'partial': -6, 'points': []}, '2': {'single': 0, 'partial': -6, 'points': []}}; final: it2 (predicted 799, csynth 885)

## 2560_opt3_k2mm

| step | model | predicted | csynth | DSP (model/HLS) | node II pred/meas (P) |
|---|---|---|---|---|---|
| it0 | calibrated | 95,070 | 95,186 | 2560/2534 | n1:1/1 (P=16), n0:1/1 (P=16) |
| explore0 | optimistic | 39,642 | 158,529 | 2520/1056 | n1:5/4 (P=4), n0:4/2 (P=4) |
| it1 | calibrated | 74,231 | 217,633 | 2360/1934 | n1:1/1 (P=16), n0:1/3 (P=2) |
| it2 | calibrated | 75,307 | 215,567 | 2460/1935 | n1:1/1 (P=16), n0:1/3 (P=2) |
| it3 | calibrated | 76,062 | 152,181 | 2500/2074 | n1:1/2 (P=4), n0:1/1 (P=16) |
| it4 | calibrated | 84,541 | 84,622 | 2550/1939 | n1:1/1 (P=16), n0:2/2 (P=4) |

corrections: {'0': {'single': 0, 'partial': -2, 'points': [{'P': 2, 'lvl': 0, 'delta': 3}, {'P': 4, 'lvl': 3, 'delta': -6}]}, '1': {'single': 0, 'partial': -4, 'points': [{'P': 4, 'lvl': 1, 'delta': 1}]}}; final: it4 (predicted 84,541, csynth 84,622)

## 2560_opt3_k3mm

| step | model | predicted | csynth | DSP (model/HLS) | node II pred/meas (P) |
|---|---|---|---|---|---|
| it0 | calibrated | 96,430 | 96,563 | 500/5781 | n1:1/1 (P=16), n2:1/1 (P=16), n0:1/1 (P=16) |
| explore0 | optimistic | 80,218 | 304,091 | 490/1257 | n1:2/2 (P=4), n2:5/3 (P=4), n0:4/4 (P=4) |
| it1 | calibrated | 90,046 | 134,853 | 500/3931 | n1:1/1 (P=16), n2:1/2 (P=4), n0:1/1 (P=16) |
| it2 | calibrated | 90,046 | 90,172 | 500/4981 | n1:1/1 (P=16), n2:1/1 (P=8), n0:1/1 (P=16) |

corrections: {'2': {'single': 0, 'partial': -4, 'points': [{'P': 4, 'lvl': 4, 'delta': -4}]}}; final: it2 (predicted 90,046, csynth 90,172)

## 2560_opt3_mvt

| step | model | predicted | csynth | DSP (model/HLS) | node II pred/meas (P) |
|---|---|---|---|---|---|
| it0 | calibrated | 1,599 | 1,665 | 500/3296 | n3:3/1 (P=8), n0:1/1 (P=16) |
| it1 | calibrated | 1,278 | 1,982 | 500/2229 | n3:1/2 (P=4), n0:2/1 (P=16) |
| it2 | calibrated | 1,119 | 1,178 | 480/2905 | n3:1/1 (P=8), n0:1/1 (P=8) |
| explore2 | optimistic | 999 | 7,042 | 480/346 | n3:6/7 (P=2), n0:8/7 (P=2) |
| it3 | calibrated | 1,119 | 1,178 | 480/2905 | n3:1/1 (P=8), n0:1/1 (P=8) |

corrections: {'0': {'single': 0, 'partial': -10, 'points': []}, '3': {'single': 0, 'partial': -10, 'points': [{'P': 4, 'lvl': 4, 'delta': -2}, {'P': 8, 'lvl': 5, 'delta': -6}]}}; final: it3 (predicted 1,119, csynth 1,178)

## 2560_opt5_atax

| step | model | predicted | csynth | DSP (model/HLS) | node II pred/meas (P) |
|---|---|---|---|---|---|
| it0 | calibrated | 1,703 | 1,785 | 300/2431 | n1:1/1, n0:1/1 (P=32) |
| explore0 | optimistic | 1,183 | 4,672 | 300/955 | n1:1/1, n0:5/4 (P=4) |
| it1 | calibrated | 1,287 | 1,361 | 300/1921 | n1:1/1, n0:1/1 (P=16) |

corrections: {'0': {'single': 0, 'partial': -4, 'points': []}}; final: it1 (predicted 1,287, csynth 1,361)

## 2560_opt5_k3mm

| step | model | predicted | csynth | DSP (model/HLS) | node II pred/meas (P) |
|---|---|---|---|---|---|
| it0 | calibrated | 49,019 | 49,526 | 500/2506 | n2:1/1, n0:1/1 |

corrections: none; final: it0 (predicted 49,019, csynth 49,526)

## 9024_opt5_atax

| step | model | predicted | csynth | DSP (model/HLS) | node II pred/meas (P) |
|---|---|---|---|---|---|
| it0 | calibrated | 1,703 | 1,785 | 2430/2431 | n1:1/1, n0:1/1 (P=32) |
| explore0 | optimistic | 1,183 | 4,672 | 1590/955 | n1:1/1, n0:5/4 (P=4) |
| it1 | calibrated | 1,287 | 1,361 | 1950/1921 | n1:1/1, n0:1/1 (P=16) |

corrections: {'0': {'single': 0, 'partial': -4, 'points': []}}; final: it1 (predicted 1,287, csynth 1,361)

## transformers_opt5_FeedForward

| step | model | predicted | csynth | DSP (model/HLS) | node II pred/meas (P) |
|---|---|---|---|---|---|
| it0 | calibrated | 65,550 | 65,645 | 512/3648 | n4:1/1, n0:1/1 (P=16) |

corrections: none; final: it0 (predicted 65,550, csynth 65,645)

