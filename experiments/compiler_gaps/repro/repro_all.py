#!/usr/bin/env python3
"""Re-run every FPGA2025 artifact design with the options in its own cmd.sh and compare.

For each FPGA2025_Artificats/**/cmd.sh:
  * run streamhls-opt on the artifact's mlir/input/<model>.mlir with the same
    -streamhls-kernel-pipeline options (only the /home/suhail/... paths are replaced),
  * translate the kernel MLIR to HLS C++,
  * compare kernel MLIR, HLS C++ and AMPL .mod files byte-for-byte with the artifact,
  * compare the predicted cycles / DSPs with the artifact's streamhls_*.json.

Usage: repro_all.py [--jobs 3] [--only SUBSTR] [--out DIR] [--bin BUILD_BIN_DIR]
                     [--env KEY=VAL ...] [--fix none|auto] [--fixsrc DIR]
  --fix auto  score the artifact's own design: opt5 fixes b/u from the artifact's
              <model>_combined.py; opt2-4 fix b/u from the solver dumps (*.mod.out)
              of a previous mode-0 run in --fixsrc; opt1 has no solver (default.py).
Results: <out>/results.csv, per-design logs in <out>/<group path>/run.log
"""
import argparse, csv, glob, itertools, json, os, re, shlex, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = '/home/gaeunchae/Stream-HLS'
ART = f'{ROOT}/FPGA2025_Artificats'
SP = '/home/gaeunchae/.conda/envs/streamhls/lib/python3.11/site-packages'
CFG = {'bin': f'{ROOT}/build/bin', 'env': {}, 'fix': 'none', 'fixsrc': '', 'legacy_nonpoly': False, 'legacy_auto': False}


def make_env():
    env = dict(os.environ)
    env['PATH'] = ':'.join([CFG['bin'], f'{SP}/ampl_module_base/bin',
                            f'{SP}/ampl_module_gurobi/bin', env.get('PATH', '')])
    env.pop('STREAMHLS_RECII', None)
    env.pop('STREAMHLS_FIX_SOLUTION', None)
    env['STREAMHLS_DISPLAY_PRECISION0'] = '1'  # exact integers in the AMPL output
    env.update(CFG['env'])
    return env


def artifact_solution(comb_py):
    """b/u lines of an artifact <model>_combined.py, renamed to the AMPL variable names.

    The python model names the unroll factor of AMPL variable u<n>_<i> as u<n>_<perm[i]>,
    where perm is the chosen loop permutation (permutation number b of range(k) in
    lexicographic order, as enumerated by std::next_permutation)."""
    b, u = {}, {}
    for ln in open(comb_py):
        m = re.match(r'^b(\d+)_(\d+) = 1\s*$', ln)
        if m:
            b[int(m.group(1))] = int(m.group(2))
        m = re.match(r'^u(\d+)_(\d+) = (\d+)\s*$', ln)
        if m:
            u.setdefault(int(m.group(1)), {})[int(m.group(2))] = int(m.group(3))
    lines = [f'b{n}_{p} = 1' for n, p in sorted(b.items())]
    for n, uf in sorted(u.items()):
        k = len(uf)
        perm = list(itertools.permutations(range(k)))[b.get(n, 0)]
        lines += [f'u{n}_{i} = {uf[perm[i]]}' for i in range(k)]
    return '\n'.join(lines) + '\n'


def artifact_dsp_legacy(art_dir):
    """True if the artifact's own AMPL model used the old DSP accounting
    (DSP_n == u*u*...; without the per-lane DSP factor)."""
    for m in glob.glob(f'{art_dir}/mlir/intermediates/*.mod'):
        lines = open(m).read().split('\n')
        for i, ln in enumerate(lines):
            if ln.startswith('subject to c_DSP') and i + 1 < len(lines):
                rhs = lines[i + 1].split('==', 1)[-1].strip().rstrip(';').strip()
                if rhs != '0' and 'u' in rhs:
                    return not re.search(r'\*\s*\d+$', rhs)
    return False


def norm_cpp(path):
    """Lines of an HLS C++ file with value names erased, sorted (ignores argument order)."""
    return sorted(re.sub(r'\bv\d+\b', 'v', ln).strip() for ln in open(path))


def parse_cmd(cmd_path):
    txt = open(cmd_path).read()
    m = re.search(r'streamhls-kernel-pipeline="([^"]*)"', txt)
    opts = dict(kv.split('=', 1) for kv in m.group(1).split())
    model = re.search(r'/mlir/input/([^/\s]+)\.mlir', txt).group(1)
    return model, opts


def parse_log(text):
    def first(pat, conv=int):
        m = re.search(pat, text)
        return conv(m.group(1)) if m else None
    return {
        'seq': first(r'(?:^|\s)latency: (\d+)'),
        'par': first(r'Parallel Latency: (\d+)'),
        'comb': first(r'Combined Latency: (\d+)'),
        'dsp': first(r'Total DSPs: (\d+)'),
    }


def run_one(art_dir, out_root):
    rel = os.path.relpath(art_dir, ART)
    model, opts = parse_cmd(f'{art_dir}/cmd.sh')
    P = f'{out_root}/{rel}'
    for d in ('mlir/input', 'mlir/graphs', 'mlir/intermediates', 'mlir/kernel', 'hls/src'):
        os.makedirs(f'{P}/{d}', exist_ok=True)
    subprocess.run(['cp', f'{art_dir}/mlir/input/{model}.mlir', f'{P}/mlir/input/'], check=True)
    opts = dict(opts)
    opts['graph-file'] = f'{P}/mlir/graphs/graph'
    opts['report-file'] = f'{P}/mlir/intermediates/{model}'
    order = ['top-func', 'graph-file', 'report-file', 'optimize-schedule', 'parallelize-nodes',
             'combined-optimization', 'board-dsps', 'tiling-limit', 'time-limit-minutes',
             'bufferize-func-args', 'optimize-conv-reuse', 'debug-point']
    keys = [k for k in order if k in opts] + [k for k in opts if k not in order]
    pipe = ' '.join(f'{k}={opts[k]}' for k in keys)
    if CFG.get('pipe_extra'):
        pipe += ' ' + CFG['pipe_extra']  # e.g. tree-first=1 (code generation follows the model)
    tl = int(opts.get('time-limit-minutes', 1))
    timeout = 3 * tl * 60 + 600
    ENV = make_env()
    if (CFG['legacy_auto'] and artifact_dsp_legacy(art_dir)) or \
       (CFG['legacy_nonpoly'] and not rel.startswith('polybench/')):
        # the non-PolyBench artifacts were sized with the old DSP accounting
        ENV['STREAMHLS_DSP_LEGACY'] = '1'
    fixfile = ''
    if CFG['fix'] == 'auto':
        comb = f'{art_dir}/mlir/intermediates/{model}_combined.py'
        if os.path.exists(comb):
            fixfile = f'{P}/fix_solution.txt'
            with open(fixfile, 'w') as fo:
                fo.write(artifact_solution(comb))
        else:
            dumps = sorted(glob.glob(f"{CFG['fixsrc']}/{rel}/mlir/intermediates/*.mod.out"))
            if dumps:
                fixfile = f'{P}/fix_solution.txt'
                with open(fixfile, 'w') as fo:
                    for d in dumps:
                        fo.write(open(d).read())
        if fixfile:
            ENV['STREAMHLS_FIX_SOLUTION'] = fixfile
    t0 = time.time()
    with open(f'{P}/mlir/kernel/{model}.mlir', 'w') as fo, open(f'{P}/run.log', 'w') as fe:
        fe.write(f'# streamhls-opt {model}.mlir -streamhls-kernel-pipeline="{pipe}"\n')
        fe.flush()
        try:
            r = subprocess.run(['streamhls-opt', f'{P}/mlir/input/{model}.mlir',
                                f'-streamhls-kernel-pipeline={pipe}'],
                               stdout=fo, stderr=fe, env=ENV, cwd=P, timeout=timeout)
            rc = r.returncode
        except subprocess.TimeoutExpired:
            rc = 'timeout'
    secs = time.time() - t0
    trc = None
    if rc == 0:
        trc = subprocess.run(['streamhls-translate', f'{P}/mlir/kernel/{model}.mlir',
                              '-emit-vivado-hls', '-o', f'{P}/hls/src/{model}.cpp'],
                             env=ENV, capture_output=True).returncode
    got = parse_log(open(f'{P}/run.log').read())
    dflt = f'{P}/mlir/intermediates/{model}_default.py'
    if os.path.exists(dflt) and opts.get('optimize-schedule') == 'false' and opts.get('parallelize-nodes') == 'false':
        r = subprocess.run([sys.executable, dflt], capture_output=True, text=True)
        try:
            got['seq'] = int(r.stdout.split()[0])
        except (ValueError, IndexError):
            pass
    js = sorted(glob.glob(f'{art_dir}/streamhls_*.json'))
    ref = json.load(open(js[-1])) if js else {}

    def same(a, b):
        if not (os.path.exists(a) and os.path.exists(b)):
            return 'missing'
        strip = lambda t: b''.join(l for l in t.splitlines(True) if b'display_precision' not in l)
        return 'same' if strip(open(a, 'rb').read()) == strip(open(b, 'rb').read()) else 'diff'
    mods = sorted(os.path.basename(p) for p in glob.glob(f'{art_dir}/mlir/intermediates/*.mod'))
    mod_cmp = ';'.join(f'{m}:{same(f"{art_dir}/mlir/intermediates/{m}", f"{P}/mlir/intermediates/{m}")}'
                       for m in mods)
    row = {
        'path': rel, 'model': model,
        'dsps': opts.get('board-dsps'), 'tiling': opts.get('tiling-limit'), 'tl_min': tl,
        'perm': opts.get('optimize-schedule'), 'par': opts.get('parallelize-nodes'),
        'comb': opts.get('combined-optimization'), 'debug': opts.get('debug-point'),
        'rc': rc, 'translate_rc': trc, 'secs': round(secs, 2),
        'ref_secs': ref.get('Compilation Time (s)'),
        'seq': got['seq'], 'ref_seq': ref.get('Sequential Cycles'),
        'par_lat': got['par'], 'ref_par': ref.get('Parallel Cycles'),
        'comb_lat': got['comb'], 'ref_comb': ref.get('Combined Cycles'),
        'dsp': got['dsp'], 'ref_dsp': ref.get('DSP Utilization'),
        'kernel_mlir': same(f'{art_dir}/mlir/kernel/{model}.mlir', f'{P}/mlir/kernel/{model}.mlir'),
        'hls_cpp': same(f'{art_dir}/hls/src/{model}.cpp', f'{P}/hls/src/{model}.cpp'),
        'hls_cpp_norm': ('same' if os.path.exists(f'{P}/hls/src/{model}.cpp') and
                         norm_cpp(f'{art_dir}/hls/src/{model}.cpp') == norm_cpp(f'{P}/hls/src/{model}.cpp')
                         else 'diff'),
        'mods': mod_cmp,
        'fixfile': fixfile,
        'pred': got['comb'] if got['comb'] is not None else (got['par'] if got['par'] is not None else got['seq']),
    }
    if opts.get('combined-optimization') == 'true':
        row['ref_pred'] = ref.get('Combined Cycles')
    elif opts.get('parallelize-nodes') == 'true':
        row['ref_pred'] = ref.get('Parallel Cycles')
    else:
        row['ref_pred'] = ref.get('Sequential Cycles')
    # the artifact's AMPL printed 6 significant digits (no display_precision 0)
    row['dsp_legacy'] = ENV.get('STREAMHLS_DSP_LEGACY', '0')
    row['pred_match'] = (row['pred'] is not None and row['ref_pred'] is not None and
                         abs(row['pred'] - row['ref_pred']) <= max(1, 1e-5 * row['ref_pred']))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=3)
    ap.add_argument('--only', default='')
    ap.add_argument('--out', default=f'{ROOT}/experiments/compiler_gaps/repro/all')
    ap.add_argument('--bin', default=f'{ROOT}/build/bin')
    ap.add_argument('--env', action='append', default=[])
    ap.add_argument('--pipe-extra', default='', help='extra -streamhls-kernel-pipeline options, e.g. "tree-first=1"')
    ap.add_argument('--fix', default='none', choices=['none', 'auto'])
    ap.add_argument('--fixsrc', default='')
    ap.add_argument('--legacy-auto', action='store_true',
                    help='STREAMHLS_DSP_LEGACY=1 where the artifact model used the old DSP accounting')
    ap.add_argument('--legacy-nonpoly', action='store_true',
                    help='STREAMHLS_DSP_LEGACY=1 for designs outside polybench/')
    a = ap.parse_args()
    CFG['bin'] = a.bin
    CFG['env'] = dict(kv.split('=', 1) for kv in a.env)
    CFG['fix'] = a.fix
    CFG['fixsrc'] = a.fixsrc
    CFG['legacy_nonpoly'] = a.legacy_nonpoly
    CFG['legacy_auto'] = a.legacy_auto
    CFG['pipe_extra'] = a.pipe_extra
    print(f"pipe_extra={a.pipe_extra!r}", flush=True)
    print(f"bin={CFG['bin']} env={CFG['env']} fix={CFG['fix']} fixsrc={CFG['fixsrc']} legacy_nonpoly={CFG['legacy_nonpoly']}", flush=True)
    dirs = sorted(os.path.dirname(p) for p in glob.glob(f'{ART}/**/cmd.sh', recursive=True))
    dirs = [d for d in dirs if a.only in d]
    tl = {d: int(parse_cmd(f'{d}/cmd.sh')[1].get('time-limit-minutes', 1)) for d in dirs}
    dirs.sort(key=lambda d: -tl[d])  # long solver limits first so they overlap with the short ones
    os.makedirs(a.out, exist_ok=True)
    out_csv = f'{a.out}/results.csv'
    rows = []
    # keep rows of designs from earlier runs into the same --out that this run does not redo
    redo = {os.path.relpath(d, ART) for d in dirs}
    kept = []
    if os.path.exists(out_csv):
        kept = [r for r in csv.DictReader(open(out_csv)) if r.get('path') not in redo]
    print(f'{len(dirs)} designs, jobs={a.jobs}', flush=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        futs = {ex.submit(run_one, d, a.out): d for d in dirs}
        for f in as_completed(futs):
            try:
                r = f.result()
            except Exception as e:  # keep going; record the failure
                r = {'path': os.path.relpath(futs[f], ART), 'rc': f'exc:{e!r}'}
            rows.append(r)
            print(f"[{len(rows)}/{len(dirs)}] {r.get('path')} rc={r.get('rc')} "
                  f"pred={r.get('pred')} ref={r.get('ref_pred')} match={r.get('pred_match')} cpp_norm={r.get('hls_cpp_norm')} "
                  f"mlir={r.get('kernel_mlir')} {r.get('secs')}s", flush=True)
            allrows = kept + rows
            keys = sorted({k for x in allrows for k in x}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
            with open(out_csv, 'w', newline='') as fo:
                w = csv.DictWriter(fo, fieldnames=keys, restval='')
                w.writeheader()
                for x in sorted(allrows, key=lambda x: x['path']):
                    w.writerow(x)
    n = len(rows)
    print(f"DONE: {sum(1 for r in rows if r.get('pred_match'))}/{n} prediction match, "
          f"{sum(1 for r in rows if r.get('hls_cpp_norm') == 'same')}/{n} same HLS C++ up to value names", flush=True)


if __name__ == '__main__':
    main()
