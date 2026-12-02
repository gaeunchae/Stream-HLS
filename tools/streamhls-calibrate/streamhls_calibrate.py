#!/usr/bin/env python3
"""Calibrate the recurrence (RecMII) constants of the Stream-HLS cost model for one target.

The cost model bounds the II of a reduction loop by RecMII = ceil(L / D), where D is the
number of pipeline iterations between two updates of one accumulator and L is the latency
of the loop-carried path. L depends on the HLS tool, the part, the clock and on the form of
the code the compiler emits, so it is measured here instead of being set by hand.

Measured on Vitis HLS 2025.1 (xcu55c, 3.33 ns) the loop-carried path is one register update
when the same accumulator element is updated in consecutive iterations (D = 1) and a memory
read-modify-write otherwise (D >= 2), which costs mem_lat more cycles; partial accumulators
always live in memory. The model fitted here is therefore
  chain    L = chain_add_lat * ceil(log2(U+1)) + mem_lat * [D >= 2]
  tree     L = tree_lat + mem_lat * [D >= 2]
  partial  L = partial_lat + partial_lvl_lat * ceil(log2 U)   (distance P * D)
  guard    the same + partial_guard_extra       (P does not divide the reduction tile trip:
                                                 the last pass is guarded by an if)
With partial accumulators HLS reads the accumulator as early as possible, so the
loop-carried span covers the multiply and the U-input reduction tree.

Probe kernels are small reduction nodes written in the form the optimizer leaves them
(tiled band, pipelined tile loop, unrolled point loops, init/final ifs, stream output). They
go through the compiler's own code generation (streamhls-tree-first-reduction with the
optimizer's `hls.partials` attribute, streamhls-translate) and are synthesized with the
target HLS tool. Four forms, the cases of the model:
  chain    current code generator: U unrolled in-memory updates
  tree     tree-first, one accumulator (P = 1)
  partial  tree-first with P partial accumulators, P divides the trip
  guard    the same with a guarded last pass (trip 41, prime)
The constants are the values that reproduce the most measured IIs (ties: the larger values).
pmax is the smallest power of two P that reaches II = 1 at D = 1.

The result is cached per (HLS version, part, clock, compile config, probe code): a later
call with --ensure only regenerates the probe C++ (no synthesis) and reuses the cache if the
code generator still emits the same code. Use it with
  export STREAMHLS_RECII_CALIB=$(streamhls_calibrate.py --ensure)
usage: streamhls_calibrate.py [--ensure] [--part P] [--clock NS] [--hls DIR] [--bin DIR] [--jobs N]
"""
import argparse, concurrent.futures as cf, hashlib, json, math, os, re, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

I_LANES = 2      # output lanes (unrolled parallel point loop): real nodes have several
KT = 64          # trip count of the reduction tile loop
NT = 4           # outer tile loop trips in the D = 1 form


def probes():
    """dicts: name, form, U, D, P, I (lanes), KT (reduction tile trip)"""
    out = []
    pr = lambda name, form, U, D, P, I=I_LANES, kt=KT: out.append(dict(name=name, form=form, U=U, D=D, P=P, I=I, KT=kt))
    for U in (1, 3, 7, 15):
        for D in (1, 2, 4, 8):
            pr(f'chain_u{U}_d{D}', 'chain', U, D, 1)
    for U in (4, 16):
        for D in (1, 2, 4, 8):
            pr(f'tree_u{U}_d{D}', 'tree', U, D, 1)
    for D, Ps in ((1, (2, 4, 8, 16)), (2, (4, 8))):
        for P in Ps:
            pr(f'partial_u4_d{D}_p{P}', 'partial', 4, D, P)
    # wide node (10 lanes, 15 reduction lanes, as the PolyBench Opt3 matvecs)
    pr('partial_w_u15_d1_p16', 'partial', 15, 1, 16, I=10)
    # reduction-tree depth (U) and lane count (I) separately
    for U in (1, 2, 8, 16):
        for P in (4, 8):
            pr(f'partial_u{U}_d1_p{P}', 'partial', U, 1, P)
    pr('partial_u15_d1_p16', 'partial', 15, 1, 16)
    pr('partial_w_u4_d1_p8', 'partial', 4, 1, 8, I=10)
    # guarded last pass: reduction tile trip 41 (prime), as atax
    for P in (4, 8, 16):
        pr(f'guard_u4_d1_p{P}', 'guard', 4, 1, P, kt=41)
    pr('guard_u4_d2_p8', 'guard', 4, 2, 8, kt=41)
    pr('guard_w_u15_d1_p16', 'guard', 15, 1, 16, I=10, kt=41)
    return out


def probe_mlir(U, D, P, I=I_LANES, KT=KT):
    """A reduction node out[i] = c + sum_k A[i][k] * x[k] after tiling: lanes I, reduction
    lanes U, reduction tile loop of KT trips; the accumulator is revisited every D pipeline
    iterations (D = 1: reduction tile loop innermost; D > 1: D parallel tiles inside it)."""
    K = KT * U
    N = I * (NT if D == 1 else D)
    attr = f', hls.partials = {P} : i64' if P > 1 else ''
    directive = ('{loop_directive = #dataflow.pipeline_ii<pipeline=true, targetII=1, '
                 f'dataflow=false, flatten=false>{attr}}}')
    body = f"""        affine.for %ip = 0 to {I} {{
          affine.for %kp = 0 to {U} {{
            %a = affine.load %A[%ip + %it * {I}, %kp + %kt * {U}] : memref<{N}x{K}xf32, #mA>
            %b = affine.load %x[%kp + %kt * {U}] : memref<{K}xf32, #mx>
            affine.if #init(%kp, %kt) {{
              affine.store %c, %acc[%ip + %it * {I}] : memref<{N}xf32, #my>
            }}
            %o = affine.load %acc[%ip + %it * {I}] : memref<{N}xf32, #my>
            %m = arith.mulf %a, %b : f32
            %s = arith.addf %o, %m : f32
            affine.store %s, %acc[%ip + %it * {I}] : memref<{N}xf32, #my>
            affine.if #fin(%kp, %kt) {{
              %v = affine.load %acc[%ip + %it * {I}] : memref<{N}xf32, #my>
              dataflow.aofs_write %out[%ip], %v {{map = #m1}} : tensor<{I}x!dataflow.stream<f32, {N // I}>>, f32
            }}
          }}
        }}"""
    if D == 1:
        loops = f"""    affine.for %it = 0 to {NT} {{
      affine.for %kt = 0 to {KT} {{
{body}
      }} {directive}
    }}"""
    else:
        loops = f"""    affine.for %kt = 0 to {KT} {{
      affine.for %it = 0 to {D} {{
{body}
      }} {directive}
    }}"""
    return f"""#mA = affine_map<(d0, d1) -> (d0 mod {I}, d1 mod {U}, d0 floordiv {I}, d1 floordiv {U})>
#mx = affine_map<(d0) -> (d0 mod {U}, d0 floordiv {U})>
#my = affine_map<(d0) -> (d0 mod {I}, d0 floordiv {I})>
#m1 = affine_map<(d0) -> (d0)>
#init = affine_set<(d0, d1) : (d0 + d1 * {U} == 0)>
#fin = affine_set<(d0, d1) : (d0 + d1 * {U} - {K - 1} == 0)>
module {{
  func.func @probe(%A: memref<{N}x{K}xf32, #mA>, %x: memref<{K}xf32, #mx>, %out: tensor<{I}x!dataflow.stream<f32, {N // I}>>, %c: f32) {{
    %acc = memref.alloc() {{alignment = 64 : i64}} : memref<{N}xf32, #my>
{loops}
    return
  }}
}}
"""


TCL = """open_project prj
set_top probe
add_files probe.cpp
open_solution "solution1" -flow_target vivado
set_part {{{part}}}
create_clock -name ap_clk -period {clock}
config_compile {config}
csynth_design
exit
"""


def gen_cpp(d, pr, binDir):
    form, U, D, P = pr['form'], pr['U'], pr['D'], pr['P']
    os.makedirs(d, exist_ok=True)
    open(f'{d}/probe.mlir', 'w').write(probe_mlir(U, D, P, pr['I'], pr['KT']))
    src = f'{d}/probe.mlir'
    if form != 'chain':
        r = subprocess.run([f'{binDir}/streamhls-opt', '--mlir-disable-threading', src,
                            '-streamhls-tree-first-reduction'], capture_output=True, text=True)
        if r.returncode:
            sys.exit(f'{d}: tree-first pass failed\n{r.stderr[-800:]}')
        if 'warning' in r.stderr or ('rewrote' not in r.stderr):
            sys.exit(f'{d}: the code generator did not rewrite the probe as intended\n{r.stderr}')
        if P > 1 and f'P={P}' not in r.stderr:
            sys.exit(f'{d}: expected P={P}\n{r.stderr}')
        open(f'{d}/probe_tf.mlir', 'w').write(r.stdout)
        src = f'{d}/probe_tf.mlir'
    subprocess.run([f'{binDir}/streamhls-translate', src, '-emit-vivado-hls', '-o', f'{d}/probe.cpp'], check=True)
    return open(f'{d}/probe.cpp').read()


def hls_version(hlsDir):
    r = subprocess.run([f'{hlsDir}/bin/vitis-run', '--version'], capture_output=True, text=True, timeout=300)
    m = re.search(r'v(\d{4}\.\d)', r.stdout + r.stderr)
    return m.group(1) if m else 'unknown'


def synth(d, hlsDir, tcl):
    """II of the probe in <d>; reused when the probe C++ and the HLS script are unchanged"""
    tag = hashlib.sha1((open(f'{d}/probe.cpp').read() + tcl + hlsDir).encode()).hexdigest()
    if os.path.exists(f'{d}/result.json'):
        old = json.load(open(f'{d}/result.json'))
        if old.get('tag') == tag and old.get('ii'):
            return dict(old, reused=True)
    open(f'{d}/hls.tcl', 'w').write(tcl)
    env = dict(os.environ, PATH=f'{hlsDir}/bin:' + os.environ.get('PATH', ''))
    shutil.rmtree(f'{d}/prj', ignore_errors=True)
    with open(f'{d}/syn.log', 'w') as log:
        subprocess.run([f'{hlsDir}/bin/vitis-run', '--mode', 'hls', '--tcl', 'hls.tcl'], cwd=d, env=env,
                       stdout=log, stderr=subprocess.STDOUT, timeout=3600)
    txt = open(f'{d}/syn.log', errors='replace').read()
    iis = [int(m) for m in re.findall(r'Pipelining result : Target II = \d+, Final II = (\d+)', txt)]
    r = {'ii': max(iis) if iis else None, 'warn887': txt.count('200-887]'), 'warn880': txt.count('200-880]'), 'tag': tag}
    json.dump(r, open(f'{d}/result.json', 'w'))
    return r


FIT_VERSION = 4


def lvlp(U):
    return math.ceil(math.log2(U)) if U > 1 else 0


def lvl(U):
    return max(1, math.ceil(math.log2(U + 1)))


def best_of(points, pred, grid):
    """parameter tuple reproducing the most IIs (ties: largest tuple), and its score"""
    best, bestScore = None, -1
    for v in grid:
        score = sum(1 for p in points if pred(v, p) == p['ii'])
        if score > bestScore or (score == bestScore and v > best):
            best, bestScore = v, score
    return best, bestScore


def fit_all(pts):
    chain = [p for p in pts if p['form'] == 'chain']
    tree = [p for p in pts if p['form'] == 'tree']
    part = [p for p in pts if p['form'] == 'partial']
    guard = [p for p in pts if p['form'] == 'guard']
    cdiv = lambda a, b: max(1, -(-a // b))
    mem = lambda v, p: v * (p['D'] >= 2)
    # chain and tree share the memory term
    grid = [(c, t, m) for c in range(1, 17) for t in range(1, 33) for m in range(0, 17)]
    pred = lambda v, p: cdiv(v[0] * lvl(p['U']) + mem(v[2], p), p['D']) if p['form'] == 'chain' \
        else cdiv(v[1] + mem(v[2], p), p['D'])
    (c, t, m), sct = best_of(chain + tree, pred, grid)
    # partial accumulators: base + slope * ceil(log2 U), guarded form + extra
    pg = [(b, k, e) for b in range(0, 33) for k in range(0, 9) for e in range(0, 17)]
    ppred = lambda v, p: cdiv(v[0] + v[1] * lvlp(p['U']) + (v[2] if p['form'] == 'guard' else 0), p['P'] * p['D'])
    if not guard:
        pg = [(b, k, 0) for b in range(0, 33) for k in range(0, 9)]
    # ties: smallest guard extra, then the largest base/slope
    best, bs = None, -1
    for v in pg:
        sc = sum(1 for p in part + guard if ppred(v, p) == p['ii'])
        key = (sc, -v[2], v[0], v[1])
        if best is None or key > best[0]:
            best = (key, v)
    pb, pk, ge = best[1]
    scp = sum(1 for p in part if ppred(best[1], p) == p['ii'])
    scg = sum(1 for p in guard if ppred(best[1], p) == p['ii'])
    pl = pb + pk * 4  # U = 16, for pmax
    sc_c = sum(1 for p in chain if pred((c, t, m), p) == p['ii'])
    pmax = 1
    while pmax < pl:
        pmax *= 2
    # single-constant model (no memory term), for reference
    (c0,), s0c = best_of(chain, lambda v, p: cdiv(v[0] * lvl(p['U']), p['D']), [(x,) for x in range(1, 17)])
    (t0,), s0t = best_of(tree, lambda v, p: cdiv(v[0], p['D']), [(x,) for x in range(1, 33)])
    model = {'chain_add_lat': c, 'tree_lat': t, 'mem_lat': m, 'partial_lat': pb, 'partial_lvl_lat': pk,
             'partial_guard_extra': ge, 'pmax': pmax}
    fitinfo = {'chain': [sc_c, len(chain)], 'tree': [sct - sc_c, len(tree)], 'partial': [scp, len(part)],
               'guard': [scg, len(guard)],
               'without_mem_term': {'chain_add_lat': c0, 'chain': [s0c, len(chain)], 'tree_lat': t0, 'tree': [s0t, len(tree)]},
               'version': FIT_VERSION}
    return model, fitinfo


def summary(model, fitinfo):
    f = fitinfo
    return (f"chain_add_lat={model['chain_add_lat']} tree_lat={model['tree_lat']} mem_lat={model['mem_lat']} "
            f"partial_lat={model['partial_lat']}+{model.get('partial_lvl_lat')}*ceil(log2 U) "
            f"guard_extra={model.get('partial_guard_extra')} pmax={model['pmax']}  "
            f"matched: chain {f['chain'][0]}/{f['chain'][1]}, tree {f['tree'][0]}/{f['tree'][1]}, "
            f"partial {f['partial'][0]}/{f['partial'][1]}, guard {f.get('guard', [0, 0])[0]}/{f.get('guard', [0, 0])[1]} "
            f"(without the memory term: chain {f['without_mem_term']['chain'][0]}/{f['chain'][1]}, "
            f"tree {f['without_mem_term']['tree'][0]}/{f['tree'][1]})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--part', default='xcu55c-fsvh2892-2L-e')
    ap.add_argument('--clock', default='3.33', help='target clock period in ns')
    ap.add_argument('--config', default='-unsafe_math_optimizations', help='config_compile options of the flow')
    ap.add_argument('--hls', default=os.environ.get('XILINX_HLS', '/tool/Program/Xilinx/2025.1/Vitis'))
    ap.add_argument('--bin', default=f'{ROOT}/build/bin', help='directory with streamhls-opt / streamhls-translate')
    ap.add_argument('--cache', default=os.path.expanduser('~/.cache/streamhls'))
    ap.add_argument('--jobs', type=int, default=3)
    ap.add_argument('--ensure', action='store_true', help='reuse a matching cached calibration; calibrate only if missing')
    ap.add_argument('--force', action='store_true', help='re-synthesize even if a matching calibration exists')
    a = ap.parse_args()

    ver = hls_version(a.hls)
    key = f'{ver}_{a.part}_{a.clock}ns_' + hashlib.sha1(a.config.encode()).hexdigest()[:6]
    work = f'{a.cache}/work_{key}'
    out = f'{a.cache}/recii_{key}.json'
    plist = probes()
    # probe C++ from the current code generator (cheap): the cache is valid only for this code
    h = hashlib.sha1()
    for pr in plist:
        h.update(gen_cpp(f"{work}/{pr['name']}", pr, a.bin).encode())
    codeHash = h.hexdigest()[:12]
    if os.path.exists(out) and not a.force:
        old = json.load(open(out))
        if old.get('key', {}).get('probe_code') == codeHash:
            if old.get('fit', {}).get('version') != FIT_VERSION:
                # same measurements, newer model form: refit without synthesis
                old['model'], old['fit'] = fit_all(old['points'])
                json.dump(old, open(out, 'w'), indent=1)
                print('refitted: ' + summary(old['model'], old['fit']), file=sys.stderr)
            print(out)
            return
        print(f'calibration {out} is for other probe code; recalibrating', file=sys.stderr)
    elif a.ensure:
        print(f'no calibration for {key}; calibrating (one-time, ~{len(plist)} small csynth runs)', file=sys.stderr)

    tcl = TCL.format(part=a.part, clock=a.clock, config=a.config)
    t0 = time.time()
    res = {}
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        futs = {ex.submit(synth, f"{work}/{pr['name']}", a.hls, tcl): pr for pr in plist}
        for f in cf.as_completed(futs):
            pr = futs[f]
            r = f.result()
            res[pr['name']] = dict(pr, **{k: v for k, v in r.items() if k != 'tag'})
            print(f"  {pr['name']:22s} II={r['ii']}  (200-887 x{r['warn887']}){'  reused' if r.get('reused') else ''}",
                  file=sys.stderr)
    pts = [res[pr['name']] for pr in plist]
    bad = [p for p in pts if p['ii'] is None]
    if bad:
        sys.exit(f'csynth failed for {len(bad)} probe(s), see {work}/*/syn.log')
    model, fitinfo = fit_all(pts)
    cal = {
        'key': {'hls': ver, 'part': a.part, 'clock_ns': float(a.clock), 'config_compile': a.config,
                'probe_code': codeHash, 'compiler_bin': os.path.realpath(a.bin)},
        'model': model,
        'fit': fitinfo,
        'points': pts,
        'created': time.strftime('%Y-%m-%d %H:%M:%S'),
        'synth_seconds': round(time.time() - t0),
    }
    json.dump(cal, open(out, 'w'), indent=1)
    print(summary(model, fitinfo), file=sys.stderr)
    print(out)


if __name__ == '__main__':
    main()
