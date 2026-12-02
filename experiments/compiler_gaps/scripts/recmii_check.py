#!/usr/bin/env python3
"""Check the recurrence bound RecMII = ceil(L(U) / D) against the II that Vitis HLS achieved,
for every pipelined loop in the FPGA2025 artifact designs.

From the generated HLS C++ of each design (hls/src/<model>.cpp):
  * the pipelined nest P = loops enclosing `#pragma HLS pipeline` (flattened, outer -> inner),
  * the unrolled loops Q = loops nested inside the pipelined loop,
  * an accumulation = `vM[idx] = vB` where `vB = vA + vC` and `vA = vM[idx]` (same array, same idx text),
  * reduction loops = loops whose induction variable does not appear in idx,
  * U = product of trip counts of the unrolled reduction loops,
  * D = product of trip counts of the pipelined loops inside the innermost pipelined reduction loop
        (1 if that loop is the innermost pipelined loop; no recurrence if no pipelined loop is a reduction loop),
  * L(U) = LADD * ceil(log2(U + 1))   (HLS balances acc + p0 + ... + p(U-1) into a tree over U+1 leaves),
  * RecMII = ceil(L / D).
The achieved II comes from the csynth reports (solution1/syn/report/*_csynth.rpt).

Usage: recmii_check.py [--ladd 4] [--root FPGA2025_Artificats] [--csv out.csv]
"""
import argparse, csv, glob, math, os, re, sys

LOOP_RE = re.compile(r'^\s*(loop\d+):\s*for\s*\(int\s+(v\d+)\s*=\s*(-?\d+);\s*\2\s*<\s*(-?\d+);\s*\2(\+\+|\s*\+=\s*(\d+))\)\s*\{')
LOAD_RE = re.compile(r'^\s*float\s+(v\d+)\s*=\s*(v\d+)((?:\[[^\]]+\])+);')
ADD_RE = re.compile(r'^\s*float\s+(v\d+)\s*=\s*(v\d+)\s*\+\s*(v\d+);')
STORE_RE = re.compile(r'^\s*(v\d+)((?:\[[^\]]+\])+)\s*=\s*(v\d+);')
FUNC_RE = re.compile(r'^void\s+(\w+)\s*\(')


def parse_cpp(path):
    """Yield one record per pipelined loop: name, P [(label, iv, trip)], Q [...], accs [(array, idx)]."""
    lines = open(path).read().splitlines()
    out = []
    func = None
    stack = []        # [(label, iv, trip, depth_at_open)]
    depth = 0
    pipe = None       # index into stack of the pipelined loop
    body = None       # current record being filled
    for ln in lines:
        m = FUNC_RE.match(ln)
        if m:
            func = m.group(1)
        m = LOOP_RE.match(ln)
        if m:
            lb, ub = int(m.group(3)), int(m.group(4))
            step = int(m.group(6)) if m.group(6) else 1
            stack.append((m.group(1), m.group(2), max(0, (ub - lb + step - 1) // step), depth))
        if '#pragma HLS pipeline' in ln and stack:
            pipe = len(stack) - 1
            body = {'func': func, 'P': list(stack[:pipe + 1]), 'Q': [], 'loads': {}, 'adds': {}, 'stores': []}
            out.append(body)
        if body is not None and pipe is not None:
            if m and len(stack) - 1 > pipe:
                body['Q'].append(stack[-1])
            lm = LOAD_RE.match(ln)
            if lm:
                body['loads'][lm.group(1)] = (lm.group(2), lm.group(3))
            am = ADD_RE.match(ln)
            if am:
                body['adds'][am.group(1)] = (am.group(2), am.group(3))
            sm = STORE_RE.match(ln)
            if sm:
                body['stores'].append((sm.group(1), sm.group(2), sm.group(3)))
        depth += ln.count('{') - ln.count('}')
        while stack and depth <= stack[-1][3]:
            stack.pop()
            if pipe is not None and len(stack) <= pipe:
                pipe = None
                body = None
    recs = []
    for b in out:
        accs = []
        for arr, idx, val in b['stores']:
            if val in b['adds']:
                for opnd in b['adds'][val]:
                    if b['loads'].get(opnd) == (arr, idx):
                        accs.append((arr, idx))
        recs.append({'func': b['func'], 'P': b['P'], 'Q': b['Q'], 'accs': sorted(set(accs))})
    return recs


def recmii(rec, ladd):
    """Return (U, D, L, RecMII) for the worst accumulation in the record, or None if none."""
    best = None
    for arr, idx in rec['accs']:
        ivs = set(re.findall(r'v\d+', idx))
        red = lambda loop: loop[1] not in ivs and loop[2] > 1
        U = 1
        for q in rec['Q']:
            if red(q):
                U *= q[2]
        P = rec['P']
        rpos = [i for i, p in enumerate(P) if red(p)]
        if not rpos:
            continue  # accumulator not revisited inside the pipeline: no loop-carried dependence
        D = 1
        for p in P[rpos[-1] + 1:]:
            D *= max(1, p[2])
        L = ladd * math.ceil(math.log2(U + 1))
        r = (U, D, L, math.ceil(L / D))
        if best is None or r[3] > best[3]:
            best = r
    return best


def csynth_loops(design_dir):
    """Map loop row name -> (achieved II, target II, trip, iteration latency) from csynth reports."""
    res = {}
    for f in glob.glob(f'{design_dir}/hls/hls_*/solution1/syn/report/*_csynth.rpt'):
        for ln in open(f, errors='replace'):
            m = re.match(r'^\s*\|\s*-\s*(\S+)\s*\|\s*([\d?]+)\|\s*([\d?]+)\|\s*([\d?]+)\|\s*([\d?\-]+)\|\s*([\d?\-]+)\|\s*([\d?]+)\|\s*(\w+)\|', ln)
            if m and m.group(8) == 'yes':
                def num(s):
                    try:
                        return int(s)
                    except ValueError:
                        return None
                res[m.group(1)] = (num(m.group(5)), num(m.group(6)), num(m.group(7)), num(m.group(4)))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ladd', type=int, default=4)
    ap.add_argument('--root', default='/home/gaeunchae/Stream-HLS/FPGA2025_Artificats')
    ap.add_argument('--csv', default='')
    a = ap.parse_args()
    rows = []
    for cmd in sorted(glob.glob(f'{a.root}/**/cmd.sh', recursive=True)):
        d = os.path.dirname(cmd)
        rel = os.path.relpath(d, a.root)
        cpps = [c for c in glob.glob(f'{d}/hls/src/*.cpp') if not c.endswith('_tb.cpp')]
        if not cpps:
            continue
        loops = csynth_loops(d)
        for rec in parse_cpp(cpps[0]):
            name = '_'.join(p[0] for p in rec['P'])
            ach = loops.get(name)
            r = recmii(rec, a.ladd)
            rows.append({
                'design': rel, 'func': rec['func'], 'loop': name,
                'trips_P': 'x'.join(str(p[2]) for p in rec['P']),
                'n_acc': len(rec['accs']),
                'U': r[0] if r else '', 'D': r[1] if r else '', 'L': r[2] if r else '',
                'recmii': r[3] if r else 1,
                'hls_ii': ach[0] if ach else '', 'hls_tgt': ach[1] if ach else '',
                'hls_depth': ach[3] if ach else '',
            })
    have = [r for r in rows if r['hls_ii'] not in ('', None)]
    acc = [r for r in have if r['n_acc']]
    def tally(rs, label):
        exact = sum(1 for r in rs if r['recmii'] == r['hls_ii'])
        under = sum(1 for r in rs if r['recmii'] < r['hls_ii'])
        over = sum(1 for r in rs if r['recmii'] > r['hls_ii'])
        print(f'{label}: {len(rs)} loops | RecMII == HLS II: {exact} | RecMII < HLS II: {under} | RecMII > HLS II: {over}')
    print(f'parsed {len(rows)} pipelined loops, {len(have)} matched to a csynth row (LADD={a.ladd})')
    tally(have, 'all matched loops')
    tally(acc, 'loops with an accumulation')
    print('\nmismatches on accumulation loops:')
    for r in acc:
        if r['recmii'] != r['hls_ii']:
            print(f"  {r['design']:55s} {r['func']:8s} {r['loop']:28s} P={r['trips_P']:14s} U={r['U']!s:4s} D={r['D']!s:6s} L={r['L']!s:3s} RecMII={r['recmii']:<3} HLS={r['hls_ii']}")
    print('\nnon-accumulation loops with HLS II > 1:')
    for r in have:
        if not r['n_acc'] and r['hls_ii'] and r['hls_ii'] > 1:
            print(f"  {r['design']:55s} {r['func']:8s} {r['loop']:28s} P={r['trips_P']:14s} HLS={r['hls_ii']}")
    if a.csv:
        with open(a.csv, 'w', newline='') as fo:
            w = csv.DictWriter(fo, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == '__main__':
    main()
