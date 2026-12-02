# Recurrence-Aware Scheduling for Stream-HLS

This branch (`recurrence-aware`) extends [Stream-HLS](https://github.com/UCLA-VAST/Stream-HLS)
(FPGA'25, base commit `00c6219`) so that its global optimizer knows about loop-carried
recurrences. The original cost model assumes a fixed initiation interval (II) per loop and
does not see that an unrolled floating-point accumulation cannot start its next update
before the previous add has finished. The bound it misses is the recurrence-constrained II,
RecMII = ceil(L / D): L is the latency of the loop-carried path and D the number of
pipeline iterations between two updates of the same accumulator element.

The work has four parts:

| Part | What it does | Code |
|---|---|---|
| Score | RecMII as integer constraints in the MINLP cost model | `lib/Support/DFG.cpp` |
| Build | tree-first reduction code generation; argmax / max-over-a-dimension kernels compile | `lib/Transforms/TreeFirstReduction.cpp`, `lib/Support/DFG.cpp`, `lib/Transforms/ConvertToSingleProducerSingleConsumer.cpp`, `lib/Translation/EmitVivadoHLS.cpp` |
| Search | partial accumulators P as optimizer variables, chosen jointly with loop order and unrolling | `lib/Support/DFG.cpp` (`declareRecurrenceVariables`) |
| Automate | latency constants measured by a calibration tool; synthesis-in-the-loop corrections | `tools/streamhls-calibrate/`, `experiments/compiler_gaps/recii/autocal/` |

## Where things are

**Compiler (C++, built into `streamhls-opt` / `streamhls-translate`)**

| File | Contents |
|---|---|
| `lib/Support/DFG.cpp` | Recurrence analysis (`collectRecurrences`), numeric RecMII (`numericRecII`), AMPL constraints for II and P (`declareRecurrenceVariables`), calibration and feedback inputs, solver-output parsing (`readPartials`), per-node report (`reportNodeDesign`). The comment block above `envInt` lists every environment variable and the flow through the file. |
| `include/streamhls/Support/DFG.h` | New per-node fields: `recs`, `loopTrips`, `partials`, `solII`, `IIExpr`. |
| `lib/Transforms/TreeFirstReduction.cpp` | New pass `-streamhls-tree-first-reduction`: sums the unrolled products in a balanced tree and updates the accumulator once; with P > 1, strip-mines the reduction loop into P partial accumulators with a final merge. The file header explains the rewrite. |
| `include/streamhls/Transforms/Passes.td`, `Passes.h`, `lib/Passes.cpp` | Pass registration and pass options; pipeline option `tree-first=1` of `-streamhls-kernel-pipeline`. |
| `lib/Transforms/ConvertToSingleProducerSingleConsumer.cpp` | `StoreLoadStore` pattern for accumulators read only by their own update (argmax). |
| `lib/Translation/EmitVivadoHLS.cpp` | Emits `#pragma HLS dependence ... inter distance=P*D` and `#pragma HLS expression_balance off` from the pass's attributes. |

**Tools and experiment scripts (Python / bash)**

| Path | Contents |
|---|---|
| `tools/streamhls-calibrate/streamhls_calibrate.py` | Calibration: compiles probe kernels through the compiler's own pass and emitter, runs Vitis HLS csynth, fits the loop-carried latencies. Writes the JSON read through `STREAMHLS_RECII_CALIB`. |
| `experiments/compiler_gaps/recii/autocal/cache/recii_2025.1_xcu55c-fsvh2892-2L-e_3.33ns_30cfac.json` | The calibration used for all results (Vitis HLS 2025.1, xcu55c-fsvh2892-2L-e, 3.33 ns). |
| `experiments/compiler_gaps/recii/autocal/feedback4.py` | Synthesis-in-the-loop: compile, csynth, compare per-node II with the model, correct, re-optimize. |
| `experiments/compiler_gaps/recii/autocal/stage_final.py`, `hls/f_setup.py`, `hls/queue_worker.sh`, `hls/collect.py` | Set up HLS projects for the final designs (artifact testbench and data, g++ check against the artifact), run csynth and C/RTL co-simulation, collect cycles and resources. |
| `experiments/compiler_gaps/headroom/scripts/` | `run.sh`, `setup_variant.py`, `gcc_csim.sh`, `hls_template.tcl`: the HLS project template and runner used by the scripts above. |
| `experiments/compiler_gaps/repro/repro_all.py` | Re-runs FPGA'25 artifact designs with the options in each design's `cmd.sh` (optionally with the new model) and compares with the artifact. |
| `experiments/compiler_gaps/scripts/recmii_check.py` | Checks RecMII against the II that Vitis HLS reported for every pipelined loop of the artifacts. |
| `experiments/compiler_gaps/recii/analyze.py`, `qc_compare.py`, `run_*.sh` | Prediction-error and search-space studies. |
| `experiments/compiler_gaps/recii/autocal/final_table.py`, `fb_summary.py`, `build_section10.py`, `report_package/figures/make_figures.py` | Result tables and figures. |

**Input programs.** The benchmark inputs are the FPGA'25 artifact designs in
`FPGA2025_Artificats/` (PolyBench kernels at DSP budgets 220 / 2560 / 9024, and the
transformer FeedForward block). Each design directory holds the input MLIR
(`mlir/input/<model>.mlir`), the original compiler options (`cmd.sh`), the original
generated code, and the testbench and data used for co-simulation (`hls/`).

**Results.**

| Path | Contents |
|---|---|
| `experiments/compiler_gaps/recii/RESULTS.md` | Full write-up (in Korean); §10 holds the final results of the automated flow. |
| `experiments/compiler_gaps/recii/report_package/data/*.csv` | Tables behind the report (final designs, prediction error, calibration probes, tree-first codegen). |
| `experiments/compiler_gaps/recii/report_package/figures/*.png` | Report figures. |
| `experiments/compiler_gaps/recii/hls/results.csv` | Every HLS run: csynth and co-simulation cycles, worst II, DSP / BRAM / LUT / FF. |
| `experiments/compiler_gaps/recii/fb4/<design>/summary.json` | Feedback-loop history per design: predicted vs measured II per node, corrections, final design. |

## Requirements

- LLVM/MLIR and the Stream-HLS build, as in the upstream [README](README.md#installation)
  (we used LLVM 18.1.2).
- AMPL and Gurobi for the optimization levels that solve the MINLP (-O2 to -O5), as
  upstream. We used `amplpy` 0.18.1 with the `base` and `gurobi` modules and Gurobi 14.0.0.
  `python -m amplpy.modules path` prints the directories to add to `PATH`.
- Vitis HLS 2025.1, only for calibration, csynth and C/RTL co-simulation (not needed to run
  the compiler).
- Python 3 with `numpy` (and `matplotlib` for the figures).

## Build

```bash
./build-streamhls.sh /path/to/llvm-project      # as upstream; binaries in build/bin
```

The new pass and options are compiled in; nothing changes until they are enabled. Without
the environment variables below, the compiler behaves as the original.

## Example: compile atax (PolyBench, 9024 DSPs) three ways

Run from the repository root. The options are those of the artifact's `cmd.sh`.

```bash
export PATH=$PWD/build/bin:$(python -m amplpy.modules path):$PATH
A=FPGA2025_Artificats/polybench/streamhls/9024_DSPs/opt5/atax
OPTS="top-func=forward optimize-schedule=true parallelize-nodes=true combined-optimization=true \
board-dsps=9024 tiling-limit=16 time-limit-minutes=1 bufferize-func-args=0 optimize-conv-reuse=0 debug-point=14"
CAL=experiments/compiler_gaps/recii/autocal/cache/recii_2025.1_xcu55c-fsvh2892-2L-e_3.33ns_30cfac.json

# 1) Baseline: the original cost model and code generator
mkdir -p out/base/graphs out/base/intermediates
streamhls-opt $A/mlir/input/atax.mlir \
  -streamhls-kernel-pipeline="$OPTS graph-file=out/base/graphs/graph report-file=out/base/intermediates/atax" \
  > out/base/atax.mlir 2> out/base/log.txt
streamhls-translate out/base/atax.mlir -emit-vivado-hls -o out/base/atax.cpp

# 2) Recurrence-aware: RecMII and partial accumulators in the model, calibrated
#    constants, tree-first code generation
mkdir -p out/recii/graphs out/recii/intermediates
STREAMHLS_RECII=2 STREAMHLS_RECII_P=1 STREAMHLS_RECII_CALIB=$CAL \
streamhls-opt $A/mlir/input/atax.mlir \
  -streamhls-kernel-pipeline="$OPTS graph-file=out/recii/graphs/graph report-file=out/recii/intermediates/atax tree-first=1" \
  > out/recii/atax.mlir 2> out/recii/log.txt
streamhls-translate out/recii/atax.mlir -emit-vivado-hls -o out/recii/atax.cpp

# 3) As 2), plus the per-node corrections that the synthesis feedback loop learned for
#    this design (reproduces the final design of the evaluation)
mkdir -p out/final/graphs out/final/intermediates
STREAMHLS_RECII=2 STREAMHLS_RECII_P=1 STREAMHLS_RECII_CALIB=$CAL \
STREAMHLS_RECII_NODE_ADJ=experiments/compiler_gaps/recii/fb4/9024_opt5_atax/it1.adj.json \
streamhls-opt $A/mlir/input/atax.mlir \
  -streamhls-kernel-pipeline="$OPTS graph-file=out/final/graphs/graph report-file=out/final/intermediates/atax tree-first=1" \
  > out/final/atax.mlir 2> out/final/log.txt
streamhls-translate out/final/atax.mlir -emit-vivado-hls -o out/final/atax.cpp
```

What to look for in `log.txt` and the generated C++:

| Run | `Combined Latency` (predicted cycles) | Other output | RTL co-simulation (Vitis HLS 2025.1) |
|---|---|---|---|
| 1) baseline | 2,105 | | 2,180 |
| 2) recurrence-aware | 1,703 | node 0 gets P = 32 partial accumulators; `recii-node {...}` lines give each node's II, P, U, D and L; `tree-first: ... rewrote 1 loop(s)` | (csynth 1,785) |
| 3) with feedback corrections | 1,287 | node 0 gets P = 16 | 1,393 |

In the C++ of runs 2 and 3, the node with partial accumulators has an accumulator array with
a trailing P dimension (`float v103[15][32]` in run 2, `[15][16]` in run 3), its shadow copy
for the merge, and `#pragma HLS dependence variable=v103 inter distance=32 true` (P × D;
16 in run 3). Every rewritten node function has `#pragma HLS expression_balance off`.

The pass can also be run alone on the kernel MLIR that Stream-HLS produced (no solver
needed), for example on the artifact's gemm design:

```bash
G=FPGA2025_Artificats/polybench/streamhls/2560_DSPs/opt3/gemm
streamhls-opt $G/mlir/kernel/gemm.mlir -streamhls-tree-first-reduction > gemm_tf.mlir
#   prints "tree-first: node2 rewrote 1 loop(s)"
streamhls-opt $G/mlir/kernel/gemm.mlir -streamhls-tree-first-reduction="partial-latency=8" > gemm_tfp.mlir
#   prints "tree-first: node2 partial accumulators P=8"
streamhls-translate gemm_tf.mlir -emit-vivado-hls -o gemm_tf.cpp
```

Pass options are listed in `include/streamhls/Transforms/Passes.td`.

## Environment variables

All are read in `lib/Support/DFG.cpp`; unset means the original behavior.

| Variable | Meaning |
|---|---|
| `STREAMHLS_RECII` | II model. `0` original rule; `1` RecMII for the original code generator (L grows with the adder-tree depth ceil(log2(U+1))); `2` RecMII for tree-first code generation (one add on the loop-carried path). |
| `STREAMHLS_RECII_P` | `1`: partial accumulators P become optimizer variables (requires mode 2). `STREAMHLS_RECII_PMAX` caps P (default 16 or the calibration's `pmax`). |
| `STREAMHLS_RECII_CALIB` | Calibration JSON from `streamhls-calibrate`. |
| `STREAMHLS_RECII_LAT`, `_PLAT`, `_PLVL`, `_GEXTRA`, `_MEMLAT` | Override single latency constants (experiments). |
| `STREAMHLS_RECII_NODE_ADJ` | Per-node latency corrections from the feedback loop (JSON). |
| `STREAMHLS_FIX_SOLUTION` | Fix loop order / unroll variables to score a given design. |
| `STREAMHLS_DSP_LEGACY` | Older DSP accounting used by some artifact designs (needed to reproduce them). |
| `STREAMHLS_DISPLAY_PRECISION0` | Print exact integers in the solver output. |

## Reproducing the evaluation

These scripts drive Vitis HLS and run for hours. Each one sets the repository path, the
Python of the environment with `amplpy` (`PY`) and the Vitis install (`HLS`) as constants at
the top; edit those for another machine. Some studies ran with intermediate compiler
binaries (`bin-frozen-*`, not in the repository; RESULTS.md records which); the final flow
corresponds to the committed source, so pass `--bin build/bin` where a script defaults to a
frozen binary.

1. **Calibration** (once per HLS version, part and clock):
   `python3 tools/streamhls-calibrate/streamhls_calibrate.py --bin build/bin --cache <dir>`
   (see `experiments/compiler_gaps/recii/autocal/run_calib.sh`).
2. **Prediction error of the cost model** on the artifact designs:
   `experiments/compiler_gaps/recii/run_chain.sh`, then `python3 analyze.py --md prediction_error.md`;
   per-loop check: `python3 experiments/compiler_gaps/scripts/recmii_check.py`.
3. **Synthesis-in-the-loop** for the 12 designs in `autocal/fb_list.txt`:
   `python3 autocal/feedback4.py --rel <artifact design path> --out fb4/<tag> --bin <bin dir>`
   (batch: `autocal/run_fb4_worker.sh`; summary: `autocal/fb_summary.py`).
4. **RTL co-simulation** of the final designs: `python3 autocal/stage_final.py --fb fb4 --stage fbfinal4 --enqueue`,
   then `bash hls/queue_worker.sh` (one job per worker), then `python3 hls/collect.py`.
5. **Tables and figures**: `python3 autocal/final_table.py --fb fb4`, `python3 report_package/figures/make_figures.py`.

Paths in steps 2 to 5 are relative to `experiments/compiler_gaps/recii/`.

## Main results

Cycles are the metric, as in the Stream-HLS paper (RTL = Vitis HLS 2025.1 C/RTL
co-simulation).

- Prediction error on 67 identical designs (geometric mean of RTL / predicted):
  1.275× with the original model, 1.049× with RecMII; Opt3 designs 3.48× → 1.09×.
- Tree-first code generation: mvt@9024 RTL 555 → 307 cycles; seven Opt3 designs run at
  II 4 instead of 16 (3.4–4.0× fewer csynth cycles).
- Automated flow (calibration + feedback), 12 designs: predicted II equals the synthesized
  II for every node; all designs fit the device; predicted cycles are within 0–10% of RTL
  for the 11 designs co-simulated so far (FeedForward co-simulation is running).
  atax@220 1.15× within its DSP budget, atax@9024 1.58×, Opt3 designs 1.6–3.5× over
  tree-first alone.

## Known behavior

The order of stream arguments in the generated node functions can differ between runs of
the compiler on the same input (both the original and the extended compiler). The designs
are identical up to value names.
