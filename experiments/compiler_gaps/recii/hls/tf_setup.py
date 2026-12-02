#!/usr/bin/env python3
"""Set up 2025.1 HLS projects for artifact designs: as-is (base) and tree-first (tf).

For each artifact design path (relative to FPGA2025_Artificats):
  <tag>_base : the artifact's own HLS C++ (2025.1 re-synthesis of the same design)
  <tag>_tf   : artifact kernel MLIR -> streamhls-tree-first-reduction -> HLS C++
Both reuse the artifact testbench and data (setup_variant.py also patches the tb
copy to dump every forward() argument to $HR_OUT). The tf variant is checked with
a g++ software run against the base variant's outputs before it is queued.
usage: tf_setup.py [--enqueue modes] <artifact rel path> ...
"""
import argparse, os, subprocess, sys
import numpy as np

ROOT = '/home/gaeunchae/Stream-HLS'
ART = f'{ROOT}/FPGA2025_Artificats'
H = f'{ROOT}/experiments/compiler_gaps/recii/hls'
SETUP = f'{ROOT}/experiments/compiler_gaps/headroom/scripts/setup_variant.py'
GCC = f'{ROOT}/experiments/compiler_gaps/headroom/scripts/gcc_csim.sh'
BIN = f'{ROOT}/build-dev/bin'
ENV = dict(os.environ, XILINX_HLS='/tool/Program/Xilinx/2025.1/Vitis')


def tag_of(rel):
    return rel.replace('polybench/streamhls/', '').replace('/', '_').replace('_DSPs', '')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--enqueue', default='', help='HLS modes to queue, e.g. "syn" or "syn cosim"')
    ap.add_argument('--pass-opt', default='', help='options of streamhls-tree-first-reduction, e.g. partial-latency=4')
    ap.add_argument('--suffix', default='tf', help='variant name suffix')
    ap.add_argument('--no-base', action='store_true', help='do not (re)create/queue the base variant')
    ap.add_argument('--kernel-from', default='', help='take <dir>/<rel>/mlir/kernel/<model>.mlir (a re-optimized design) instead of the artifact kernel')
    ap.add_argument('--bin', default=BIN, help='directory with streamhls-opt / streamhls-translate')
    ap.add_argument('paths', nargs='+')
    a = ap.parse_args()
    for rel in a.paths:
        d = f'{ART}/{rel}'
        model = [f[:-5] for f in os.listdir(f'{d}/mlir/input') if f.endswith('.mlir')][0]
        tag = tag_of(rel)
        base, tf = f'{H}/{tag}_base', f'{H}/{tag}_{a.suffix}'
        for v in ((tf,) if a.no_base and os.path.exists(f'{base}/out_gcc.bin') else (base, tf)):
            subprocess.run([sys.executable, SETUP, f'{d}/hls', model, v], check=True, capture_output=True)
        tfm = f'{tf}/{model}_tf.mlir'
        popt = '-streamhls-tree-first-reduction' + (f'={a.pass_opt}' if a.pass_opt else '')
        kin = f'{a.kernel_from}/{rel}/mlir/kernel/{model}.mlir' if a.kernel_from else f'{d}/mlir/kernel/{model}.mlir'
        r = subprocess.run([f'{a.bin}/streamhls-opt', '--mlir-disable-threading', kin, popt],
                           capture_output=True, text=True)
        if r.returncode:
            print(f'{tag}: tree-first pass failed\n{r.stderr[-500:]}')
            continue
        open(tfm, 'w').write(r.stdout)
        rewrote = [l for l in r.stderr.splitlines() if l.startswith('tree-first:') and 'rewrote' in l]
        partials = [l.split('tree-first: ')[1] for l in r.stderr.splitlines() if 'partial accumulators' in l]
        subprocess.run([f'{a.bin}/streamhls-translate', tfm, '-emit-vivado-hls', '-o',
                        f'{tf}/src/{model}.cpp'], check=True)
        ok = True
        for v in ((tf,) if a.no_base and os.path.exists(f'{base}/out_gcc.bin') else (base, tf)):
            g = subprocess.run(['bash', GCC, v, model], capture_output=True, text=True, env=ENV, timeout=3600)
            if 'rc=0' not in g.stdout:
                print(f'{tag}: g++ run failed for {os.path.basename(v)}: {g.stdout[-300:]}')
                ok = False
        if ok:
            x = np.fromfile(f'{base}/out_gcc.bin', dtype=np.float32)
            y = np.fromfile(f'{tf}/out_gcc.bin', dtype=np.float32)
            err = float(np.max(np.abs(x - y))) if x.shape == y.shape else float('inf')
            rel_err = err / max(1e-30, float(np.max(np.abs(x))))
            ok = rel_err < 1e-4
            print(f'{tag}_{a.suffix}: {len(rewrote)} node(s) rewritten {partials}, max|tf-base| = {err:.3g} (rel {rel_err:.2g}) -> {"OK" if ok else "MISMATCH"}')
        if ok and a.enqueue:
            with open(f'{H}/queue.txt', 'a') as q:
                if not a.no_base:
                    q.write(f'{tag}_base|{model}|{a.enqueue}\n')
                q.write(f'{tag}_{a.suffix}|{model}|{a.enqueue}\n')


if __name__ == '__main__':
    main()
