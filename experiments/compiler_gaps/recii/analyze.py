#!/usr/bin/env python3
"""Prediction error of the original cost model vs the recurrence-aware model.

Inputs (this directory):
  r0/results.csv  original model re-run (mode 0)
  r1/results.csv  RecMII model scoring the artifact's own design (mode 1, b/u fixed)
  r2/results.csv  tree-first RecMII model scoring the same design (mode 2), for reference
  f1/results.csv  RecMII model choosing the design (mode 1, free)
  ../results/all_designs.csv  artifact RTL cycles (Vitis 2023.2 cosim) and predictions

A design counts for r1 only if the fixed run regenerated the artifact's HLS C++
(up to value names), i.e. the model scored exactly the design whose RTL cycles we have.
usage: analyze.py [--md out.md]
"""
import argparse, csv, math, os, statistics
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    """Rows of <name>/results.csv, overridden by <name>L/results.csv (designs redone
    with the artifact's own DSP accounting, --legacy-auto)."""
    rows = {}
    for n in (name, name + 'L'):
        p = os.path.join(HERE, n, 'results.csv')
        if os.path.exists(p):
            rows.update({r['path']: r for r in csv.DictReader(open(p))})
    return rows


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def summary(ratios):
    if not ratios:
        return 'n=0'
    logs = [abs(math.log(r)) for r in ratios]
    within = sum(1 for r in ratios if 1 / 1.1 <= r <= 1.1)
    return (f"n={len(ratios)}  geo-mean |err| {math.exp(statistics.mean(logs)):.3f}x  "
            f"max {math.exp(max(logs)):.2f}x  within 10%: {within}/{len(ratios)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--md', default='')
    a = ap.parse_args()
    art = {r['path']: r for r in csv.DictReader(open(os.path.join(HERE, '..', 'results', 'all_designs.csv')))}
    r0, r1, r2, f1, f2 = load('r0'), load('r1'), load('r2'), load('f1'), load('f2')
    rows = []
    for path, ar in sorted(art.items()):
        rtl, pa = num(ar['rtl']), num(ar['pred'])
        x1, x2 = r1.get(path, {}), r2.get(path, {})
        same1 = x1.get('hls_cpp_norm') == 'same'
        p1 = num(x1.get('pred')) if same1 else None
        p2 = num(x2.get('pred')) if x2.get('hls_cpp_norm') == 'same' else None
        rows.append({
            'path': path, 'opt': ar['opt'], 'rtl': rtl, 'pred_orig': pa,
            'pred_rec': p1, 'pred_tree': p2,
            'r_orig': rtl / pa if rtl and pa else None,
            'r_rec': rtl / p1 if rtl and p1 else None,
            'r0_reproduced': r0.get(path, {}).get('hls_cpp_norm') == 'same',
        })
    out = []
    out.append('# Prediction error: original model vs RecMII (artifact designs, RTL cycles from Vitis 2023.2)\n')
    scored = [r for r in rows if r['r_rec'] and r['r_orig']]
    out.append(f"designs with RTL cycles: {len(rows)}; scored by the RecMII model on the identical design: {len(scored)}\n")
    for label, sel in (('all', lambda r: True), ('excl. opt2', lambda r: r['opt'] != 'opt2')):
        s = [r for r in scored if sel(r)]
        out.append(f"- **{label}** original: {summary([r['r_orig'] for r in s])}")
        out.append(f"- **{label}** RecMII:   {summary([r['r_rec'] for r in s])}")
    out.append('\n## By optimization level\n')
    out.append('| opt | n | original geo-mean / max | RecMII geo-mean / max |')
    out.append('|---|---|---|---|')
    by = defaultdict(list)
    for r in scored:
        by[r['opt']].append(r)
    for opt in sorted(by):
        s = by[opt]
        go = math.exp(statistics.mean(abs(math.log(r['r_orig'])) for r in s))
        gr = math.exp(statistics.mean(abs(math.log(r['r_rec'])) for r in s))
        mo = math.exp(max(abs(math.log(r['r_orig'])) for r in s))
        mr = math.exp(max(abs(math.log(r['r_rec'])) for r in s))
        out.append(f'| {opt} | {len(s)} | {go:.3f}x / {mo:.2f}x | {gr:.3f}x / {mr:.2f}x |')
    out.append('\n## Per design (RTL / predicted)\n')
    out.append('| design | RTL | orig pred | RTL/orig | RecMII pred | RTL/RecMII | tree-first pred |')
    out.append('|---|---|---|---|---|---|---|')
    for r in rows:
        f = lambda v: '' if v is None else f'{v:,.0f}'
        g = lambda v: '' if v is None else f'{v:.2f}'
        out.append(f"| {r['path']} | {f(r['rtl'])} | {f(r['pred_orig'])} | {g(r['r_orig'])} | "
                   f"{f(r['pred_rec'])} | {g(r['r_rec'])} | {f(r['pred_tree'])} |")
    unscored = [r['path'] for r in rows if not r['r_rec']]
    out.append(f"\nnot scored ({len(unscored)}): " + ', '.join(unscored))
    if f1:
        out.append('\n## Designs the RecMII model chooses itself (mode 1, free) vs the artifact design\n')
        out.append('Both columns are RecMII-model predictions, so the ratio is the predicted gain under the new model.\n')
        out.append('| design | artifact design (RecMII pred) | RecMII-chosen (pred) | DSP chosen | same design? |')
        out.append('|---|---|---|---|---|')
        for r in rows:
            x = f1.get(r['path'])
            if not x:
                continue
            p = num(x.get('pred'))
            pr = '' if r['pred_rec'] is None else f"{r['pred_rec']:,.0f}"
            pc = '' if p is None else f'{p:,.0f}'
            out.append(f"| {r['path']} | {pr} | {pc} | {x.get('dsp','')} | {x.get('hls_cpp_norm')} |")
    text = '\n'.join(out)
    print(text)
    if a.md:
        open(a.md, 'w').write(text + '\n')


if __name__ == '__main__':
    main()
