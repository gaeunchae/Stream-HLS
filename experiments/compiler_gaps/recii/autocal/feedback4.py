#!/usr/bin/env python3
"""Synthesis-in-the-loop check of the recurrence model for one design.

The calibrated model (streamhls_calibrate.py) is fitted on small probe kernels; real nodes
can schedule differently. This driver closes the loop on the design itself:

  1. compile with the calibrated model (+ per-node corrections), tree-first code generation
     following the model's P;
  2. csynth the generated C++ and read the achieved II of every node (HLS functions are
     mapped back to model nodes through the hls.dfg_node loop attribute);
  3. where a node's II differs from the model's, correct that node's loop-carried latency
     (STREAMHLS_RECII_NODE_ADJ: the smallest change that reproduces the measured II at the
     measured distance) and re-optimize; repeat until model and synthesis agree.
  4. exploration: a node option the model rejects is never synthesized, so the design an
     optimistic model would choose (partial accumulators without the reduction-tree term)
     is also synthesized when it promises a gain; its measured IIs correct those nodes too.

Output: <out>/summary.json (every iteration: predicted cycles, csynth cycles, node IIs,
corrections) and the final design (the last design whose node IIs all match).
usage: feedback.py --rel polybench/streamhls/9024_DSPs/opt5/atax --out DIR [--iters 4]
"""
import argparse, csv, glob, hashlib, json, os, re, shutil, subprocess, sys, time

ROOT = '/home/gaeunchae/Stream-HLS'
R = f'{ROOT}/experiments/compiler_gaps/recii'
REPRO = f'{ROOT}/experiments/compiler_gaps/repro/repro_all.py'
PY = '/home/gaeunchae/.conda/envs/streamhls/bin/python'
HLS = '/tool/Program/Xilinx/2025.1/Vitis'
# xcu55c-fsvh2892-2L-e
DEVICE = {'bram': 4032, 'dsp': 9024, 'lut': 1303680}
TCL = """open_project prj
set_top forward
add_files {src}
open_solution "solution1" -flow_target vivado
set_part {{xcu55c-fsvh2892-2L-e}}
create_clock -name ap_clk -period 3.33
config_compile -unsafe_math_optimizations
csynth_design
exit
"""


def log(out, msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(f'{out}/feedback.log', 'a') as f:
        f.write(line + '\n')


def compile_design(a, out, tag, adj, extra_env=()):
    d = f'{out}/{tag}'
    adjf = f'{out}/{tag}.adj.json'
    json.dump({str(k): v for k, v in adj.items()}, open(adjf, 'w'))
    cmd = [PY, REPRO, '--jobs', '1', '--only', a.rel, '--bin', a.bin, '--legacy-auto', '--pipe-extra', 'tree-first=1',
           '--env', 'STREAMHLS_RECII=2', '--env', 'STREAMHLS_RECII_P=1', '--env', f'STREAMHLS_RECII_CALIB={a.calib}',
           '--env', f'STREAMHLS_RECII_NODE_ADJ={adjf}', '--out', d]
    for e in extra_env:
        cmd += ['--env', e]
    subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
    rows = list(csv.DictReader(open(f'{d}/results.csv')))
    pred = float(rows[0]['pred']) if rows and rows[0].get('pred') not in (None, '', 'None') else None
    dd = f'{d}/{a.rel}'
    txt = open(f'{dd}/run.log', errors='replace').read()
    recs = {}
    for m in re.finditer(r'recii-node (\{.*\})', txt):
        r = json.loads(m.group(1))
        recs[r['node']] = r
    kern = glob.glob(f'{dd}/mlir/kernel/*.mlir')[0]
    fmap, cur = {}, None
    for line in open(kern):
        m = re.search(r'func\.func @(\w+)', line)
        if m:
            cur = m.group(1)
        m = re.search(r'hls\.dfg_node = (\d+)', line)
        if m and cur and cur not in fmap:
            fmap[cur] = int(m.group(1))
    src = glob.glob(f'{dd}/hls/src/*.cpp')[0]
    return dict(dir=dd, pred=pred, recs=recs, fmap=fmap, src=src, dsp=rows[0].get('dsp') if rows else None)


def norm_cpp(path):
    t = open(path).read()
    t = re.sub(r'\bv\d+\b', 'v', t)
    return re.sub(r'\s+', ' ', re.sub(r'//.*', '', t))


def synth(d, src, cache):
    """csynth (cached by normalized C++): {func: max achieved II}, forward latency, DSP"""
    key = hashlib.sha1(norm_cpp(src).encode()).hexdigest()
    if key in cache:
        return cache[key]
    s = f'{d}/syn'
    shutil.rmtree(s, ignore_errors=True)
    os.makedirs(s)
    open(f'{s}/hls.tcl', 'w').write(TCL.format(src=src))
    env = dict(os.environ, PATH=f'{HLS}/bin:' + os.environ.get('PATH', ''))
    with open(f'{s}/syn.log', 'w') as f:
        subprocess.run([f'{HLS}/bin/vitis-run', '--mode', 'hls', '--tcl', 'hls.tcl'], cwd=s, env=env,
                       stdout=f, stderr=subprocess.STDOUT, timeout=4 * 3600)
    rep = f'{s}/prj/solution1/syn/report'
    iis = {}
    for f in glob.glob(f'{rep}/*_csynth.rpt'):
        fn = os.path.basename(f)[:-len('_csynth.rpt')]
        vals = []
        for line in open(f, errors='replace'):
            m = re.match(r'\s*\|- (\S+)\s*\|\s*([\d?]+)\|\s*([\d?]+)\|\s*([\d?]+)\|\s*(\d+)\|\s*(\d+|-)\|\s*([\d?]+)\|\s*yes\|', line)
            if m:
                vals.append(int(m.group(5)))
        if vals:
            iis[fn] = max(vals)
    lat, dsp, bram, lut = None, None, None, None
    top = f'{rep}/forward_csynth.rpt'
    if os.path.exists(top):
        t = open(top, errors='replace').read()
        m = re.search(r'\+ Latency:.*?\|\s*(\d+)\|\s*(\d+)\|', t, re.S)
        lat = int(m.group(2)) if m else None
        m = re.search(r'\|Total\s*\|\s*(\d+)\|\s*(\d+)\|\s*(\d+)\|\s*(\d+)\|', t)
        if m:
            bram, dsp, ff, lut = (int(m.group(i)) for i in (1, 2, 3, 4))
    r = dict(ii=iis, lat=lat, dsp=dsp, bram=bram, lut=lut, ok=bool(iis))
    cache[key] = r
    return r


def compare(c, s):
    """per model node: predicted vs measured II"""
    out = []
    for fn, node in c['fmap'].items():
        rec = c['recs'].get(node)
        if not rec or fn not in s['ii']:
            continue
        out.append(dict(node=node, func=fn, pred=rec['pred_ii'], meas=s['ii'][fn], form=rec['form'],
                        P=rec['P'], U=rec['U'], D=rec['D'], L=rec['L'], kk=rec['kk'], x=rec['x']))
    return out


def lvl_of(U):
    return (U - 1).bit_length() if U > 1 else 0


def partial_L0(r, cal):
    """calibrated loop-carried latency of a partial-accumulator node, without corrections"""
    return cal['partial_lat'] + cal['partial_lvl_lat'] * lvl_of(r['U']) + \
        (cal.get('partial_guard_extra', 0) if r['kk'] * r['P'] > r['x'] else 0)


def clamp_shift(lo, hi, s=0):
    """closest value to s inside [lo, hi]"""
    return lo if s < lo else (hi if s > hi else s)


class Corrector:
    """Every synthesized point of a node gives an interval for its loop-carried latency
    ((II-1)*D+1 .. II*D). Partial-accumulator points: one shift per node fits as many points
    as possible (prior for unmeasured points), and points it misses get their own correction
    (keyed by P and the reduction-tree level). P = 1 points: one shift per node."""

    def __init__(self, cal):
        self.cal, self.part, self.single, self.pmax = cal, {}, {}, {}

    def add(self, cmp, adj):
        for r in cmp:
            if r['form'] == 'none':
                continue
            if r['form'] == 'partial':
                deff = r['D'] * r['P']
                L0 = partial_L0(r, self.cal)
                self.part.setdefault(r['node'], {})[(r['P'], lvl_of(r['U']))] = \
                    ((r['meas'] - 1) * deff + 1 - L0, r['meas'] * deff - L0)
            else:
                deff = r['D']
                L0 = r['L'] - adj.get(r['node'], {}).get('single', 0)
                self.single[r['node']] = ((r['meas'] - 1) * deff + 1 - L0, r['meas'] * deff - L0)

    def apply(self, adj):
        changed = []
        for node in set(self.part) | set(self.single) | set(self.pmax):
            a = {'single': 0, 'partial': 0, 'points': []}
            if node in self.pmax:
                a['pmax'] = self.pmax[node]
            if node in self.single:
                a['single'] = clamp_shift(*self.single[node])
            if node in self.part:
                ivs = self.part[node]
                lo = min(l for l, h in ivs.values())
                hi = max(h for l, h in ivs.values())
                best = max(range(min(lo, 0), max(hi, 0) + 1),
                           key=lambda s: (sum(1 for l, h in ivs.values() if l <= s <= h), -abs(s)))
                a['partial'] = best
                for (P, lv), (l, h) in sorted(ivs.items()):
                    d = clamp_shift(l, h, best) - best
                    if d:
                        a['points'].append({'P': P, 'lvl': lv, 'delta': d})
            old = adj.get(node, {'single': 0, 'partial': 0, 'points': []})
            if json.dumps(a, sort_keys=True) != json.dumps({**{'points': []}, **old}, sort_keys=True):
                changed.append((node, a))
            adj[node] = a
        return changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rel', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--bin', default=f'{R}/bin-frozen-1130k')
    ap.add_argument('--calib', default=f'{R}/autocal/cache/recii_2025.1_xcu55c-fsvh2892-2L-e_3.33ns_30cfac.json')
    ap.add_argument('--iters', type=int, default=8)
    ap.add_argument('--explore-gain', type=float, default=1.1, help='synthesize the optimistic design if it promises this much')
    ap.add_argument('--halve-all', action=argparse.BooleanOptionalAction, default=True, help='over the device: halve P of every node at once')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    adj, hist, cache = {}, [], {}
    corr = Corrector(json.load(open(a.calib))['model'])
    explored, final = False, None
    for it in range(a.iters):
        c = compile_design(a, a.out, f'it{it}', adj)
        log(a.out, f'it{it}: predicted {c["pred"]}, P = {[(n, r["P"]) for n, r in c["recs"].items() if r["P"] > 1]}')
        s = synth(c['dir'], c['src'], cache)
        cmp = compare(c, s)
        log(a.out, f'it{it}: csynth {s["lat"]} cycles, DSP {s["dsp"]}, BRAM {s.get("bram")}; node II pred/meas ' +
            ', '.join(f"n{r['node']}:{r['pred']}/{r['meas']}" for r in cmp))
        hist.append(dict(tag=f'it{it}', kind='calibrated', pred=c['pred'], csynth=s['lat'], dsp=s['dsp'],
                         bram=s.get('bram'), lut=s.get('lut'),
                         model_dsp=c['dsp'], nodes=cmp, adj=json.loads(json.dumps(adj)), src=c['src']))
        corr.add(cmp, adj)
        ch = corr.apply(adj)
        mism = [r for r in cmp if r['pred'] != r['meas']]
        if ch and not mism:
            log(a.out, f'it{it}: consistent; refined corrections {ch}')
            ch = []  # the design itself is consistent: refinements only matter for other points
        if ch:
            log(a.out, f'it{it}: corrections {ch}')
            continue  # re-optimize with the corrected nodes
        if mism:
            log(a.out, f'it{it}: mismatch the corrections do not resolve '
                       f'{[(r["node"], r["pred"], r["meas"]) for r in mism]}; keeping the last consistent design')
            break
        over = [k for k, lim in DEVICE.items() if s.get(k) and s[k] > lim]
        if over:
            # resource feedback: the model has no BRAM/LUT terms; halve the largest P
            big = max((r for r in cmp if r['P'] > 1), key=lambda r: r['P'], default=None)
            hist[-1]['over'] = over
            if big is not None:
                cut = [r for r in cmp if r['P'] > 1] if a.halve_all else [big]
                for r in cut:
                    corr.pmax[r['node']] = r['P'] // 2
                corr.apply(adj)
                log(a.out, f'it{it}: over the device ({over}): ' +
                    ', '.join(f'node {r["node"]} limited to P <= {r["P"] // 2}' for r in cut))
                continue
            log(a.out, f'it{it}: over the device ({over}) without partial accumulators')
        final = hist[-1]  # model and synthesis agree (up to non-recurrence causes)
        if explored:
            break
        explored = True
        # a rejected option is never synthesized: try the optimistic model's design
        e = compile_design(a, a.out, f'explore{it}', adj, ['STREAMHLS_RECII_PLVL=0'])
        log(a.out, f'explore: optimistic design predicted {e["pred"]} (optimistic), '
                   f'P = {[(n, r["P"]) for n, r in e["recs"].items() if r["P"] > 1]}')
        if not (e['pred'] and c['pred'] and c['pred'] / e['pred'] >= a.explore_gain and
                norm_cpp(e['src']) != norm_cpp(c['src'])):
            break
        se = synth(e['dir'], e['src'], cache)
        ce = compare(e, se)
        # score the optimistic design with the calibrated latency before correcting
        cal = json.load(open(a.calib))['model']
        for r in ce:
            if r['form'] == 'partial':
                aj = adj.get(r['node'], {})
                r['L'] = partial_L0(r, cal) + aj.get('partial', 0) + sum(
                    p['delta'] for p in aj.get('points', []) if p['P'] == r['P'] and p['lvl'] == lvl_of(r['U']))
                r['pred'] = max(1, -(-r['L'] // (r['D'] * r['P'])))
        log(a.out, f'explore: csynth {se["lat"]}; node II calibrated-pred/meas ' +
            ', '.join(f"n{r['node']}:{r['pred']}/{r['meas']}" for r in ce))
        hist.append(dict(tag=f'explore{it}', kind='optimistic', pred=e['pred'], csynth=se['lat'], dsp=se['dsp'],
                         bram=se.get('bram'), lut=se.get('lut'),
                         model_dsp=e['dsp'], nodes=ce, adj=json.loads(json.dumps(adj)), src=e['src']))
        corr.add(ce, adj)
        ch = corr.apply(adj)
        log(a.out, f'explore: corrections {ch}')
        if not ch:
            break
    summary = dict(rel=a.rel, history=hist, final=final, adj=adj)
    json.dump(summary, open(f'{a.out}/summary.json', 'w'), indent=1)
    if final:
        log(a.out, f'final: {final["tag"]} predicted {final["pred"]}, csynth {final["csynth"]}')
    else:
        log(a.out, 'no consistent design within the iteration limit')


if __name__ == '__main__':
    main()
