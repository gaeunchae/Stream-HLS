#!/usr/bin/env python3
"""Calibrated search-space study: tree-first model without (q2c) and with (q3c) partial
accumulators, predicted cycles, DSPs vs budget and the P each node got in the generated code.
Earlier uncalibrated runs (q2/q3, P model with L = 4 and codegen P chosen separately) for reference.
usage: qc_compare.py [--md out.md]"""
import argparse, csv, glob, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
import sys
STAGE = os.environ.get('QC_STAGE', 'q3c')


def load(name):
    rows = {}
    for n in (name, name + 'L'):
        p = f'{HERE}/{n}/results.csv'
        if os.path.exists(p):
            rows.update({r['path']: r for r in csv.DictReader(open(p))})
    return rows


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def code_info(stage, path):
    """P per node chosen by the model (rp<n> in the solver output) and the partial
    accumulators in the generated HLS C++ (one dependence pragma each)"""
    d = f'{HERE}/{stage}/{path}'
    rp = {}
    for f in glob.glob(f'{d}/mlir/intermediates/*.mod.out'):
        for n, v in re.findall(r'^rp(\d+) = (\d+)', open(f).read(), re.M):
            rp[int(n)] = int(v)
    model = sorted(v for v in rp.values() if v > 1)
    cpp = ''.join(open(f).read() for f in glob.glob(f'{d}/hls/src/*.cpp'))
    code = len(re.findall(r'#pragma HLS dependence variable=\w+ inter distance=\d+ true', cpp))
    log = open(f'{d}/run.log', errors='replace').read() if os.path.exists(f'{d}/run.log') else ''
    warn = log.count('tree-first: warning')
    return model, code, warn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--md', default='')
    a = ap.parse_args()
    q2c, q3c, q2, q3 = load('q2c'), load(STAGE), load('q2'), load('q3')
    out = ['# Calibrated P study (predicted cycles; tree-first code generation follows the model)\n',
           '| design | budget | q2c pred (no P) | q3c pred (P) | gain | q3c DSP | model P (= code) | old q2 / q3 pred |',
           '|---|---|---|---|---|---|---|---|']
    changed = []
    for path in sorted(q3c):
        r2, r3 = q2c.get(path, {}), q3c[path]
        p2, p3 = num(r2.get('pred')), num(r3.get('pred'))
        dsp, budget = num(r3.get('dsp')), num(r3.get('dsps'))
        model, code, warn = code_info(STAGE, path)
        ps = model
        pstr = ('P=' + ','.join(map(str, model)) if model else '') + \
               ('' if code == len(model) else f' **code has {code}**') + (f' ({warn} warn)' if warn else '')
        gain = p2 / p3 if p2 and p3 else None
        o2, o3 = num(q2.get(path, {}).get('pred')), num(q3.get(path, {}).get('pred'))
        old = f'{o2:,.0f} / {o3:,.0f}' if o2 and o3 else ''
        over = ' **over**' if dsp and budget and dsp > budget else ''
        f = lambda v: '' if v is None else f'{v:,.0f}'
        if ps or (gain and abs(gain - 1) > 1e-9):
            changed.append(path)
        out.append(f"| {path.replace('polybench/streamhls/', '')} | {f(budget)} | {f(p2)} | {f(p3)} | "
                   f"{'' if gain is None else f'{gain:.2f}x'} | {f(dsp)}{over} | {pstr} | {old} |")
    out.append(f'\ndesigns where P is used or the prediction changes: {len(changed)}')
    text = '\n'.join(out)
    print(text)
    if a.md:
        open(a.md, 'w').write(text + '\n')


if __name__ == '__main__':
    main()
