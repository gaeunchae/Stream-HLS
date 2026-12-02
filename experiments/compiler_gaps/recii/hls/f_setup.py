#!/usr/bin/env python3
"""HLS project for a design chosen by a re-run of the optimizer (e.g. f1 = RecMII model),
with the code generator unchanged: the kernel C++ is the run's own <stage>/<rel>/hls/src/<model>.cpp.
The artifact testbench and data are reused (same inputs); the result is checked with g++
against the artifact design (<tag>_base, created if missing) before it is queued.
usage: f_setup.py --stage f1 [--enqueue syn] <artifact rel path> ...
"""
import argparse, os, subprocess, sys
import numpy as np

ROOT = '/home/gaeunchae/Stream-HLS'
ART = f'{ROOT}/FPGA2025_Artificats'
R = f'{ROOT}/experiments/compiler_gaps/recii'
H = f'{R}/hls'
SETUP = f'{ROOT}/experiments/compiler_gaps/headroom/scripts/setup_variant.py'
GCC = f'{ROOT}/experiments/compiler_gaps/headroom/scripts/gcc_csim.sh'
ENV = dict(os.environ, XILINX_HLS='/tool/Program/Xilinx/2025.1/Vitis')


def tag_of(rel):
    return rel.replace('polybench/streamhls/', '').replace('/', '_').replace('_DSPs', '')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True)
    ap.add_argument('--enqueue', default='')
    ap.add_argument('paths', nargs='+')
    a = ap.parse_args()
    for rel in a.paths:
        d = f'{ART}/{rel}'
        model = [f[:-5] for f in os.listdir(f'{d}/mlir/input') if f.endswith('.mlir')][0]
        tag = tag_of(rel)
        base, var = f'{H}/{tag}_base', f'{H}/{tag}_{a.stage}'
        todo = [var] if os.path.exists(f'{base}/out_gcc.bin') else [base, var]
        for v in todo:
            subprocess.run([sys.executable, SETUP, f'{d}/hls', model, v], check=True, capture_output=True)
        src = None
        for st in (a.stage + 'L', a.stage):  # legacy-accounting rerun first
            p = f'{R}/{st}/{rel}/hls/src/{model}.cpp'
            if os.path.exists(p):
                src = p
                break
        subprocess.run(['cp', '-f', src, f'{var}/src/{model}.cpp'], check=True)
        ok = True
        for v in todo:
            g = subprocess.run(['bash', GCC, v, model], capture_output=True, text=True, env=ENV, timeout=3600)
            if 'rc=0' not in g.stdout:
                print(f'{tag}: g++ run failed for {os.path.basename(v)}: {g.stdout[-300:]}')
                ok = False
        if ok:
            x = np.fromfile(f'{base}/out_gcc.bin', dtype=np.float32)
            y = np.fromfile(f'{var}/out_gcc.bin', dtype=np.float32)
            err = float(np.max(np.abs(x - y))) if x.shape == y.shape else float('inf')
            rel_err = err / max(1e-30, float(np.max(np.abs(x))))
            ok = rel_err < 1e-4
            print(f'{tag}_{a.stage} (from {src.split("/recii/")[1].split("/")[0]}): max|var-base| = {err:.3g} (rel {rel_err:.2g}) -> {"OK" if ok else "MISMATCH"}')
        if ok and a.enqueue:
            with open(f'{H}/queue.txt', 'a') as q:
                if base in todo:
                    q.write(f'{tag}_base|{model}|{a.enqueue}\n')
                q.write(f'{tag}_{a.stage}|{model}|{a.enqueue}\n')


if __name__ == '__main__':
    main()
