#!/usr/bin/env python3
"""Stage the final design of every synthesis-in-the-loop run for RTL co-simulation.

For each <fb dir>/<tag>/summary.json with a final design: copy its C++ to
<stage>/<rel>/hls/src/<model>.cpp, and if no earlier HLS variant with the same C++ (up to value
names) already has a cosim result in hls/results.csv, set it up with hls/f_setup.py (artifact
testbench and data, g++ check against the artifact design) and queue "syn cosim".
usage: stage_final.py [--fb fb2] [--stage fbfinal] [--enqueue] [--skip tag,...]
"""
import argparse, csv, glob, hashlib, json, os, re, shutil, subprocess, sys

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H = f'{R}/hls'


# Lines whose order the compiler does not fix: function parameters (the order of stream
# arguments varies between runs on the same input) and per-array directives.
_REORDERABLE = re.compile(r'^((hls::stream<[^>]*>|float|double|int|bool|ap_\w+(<[^>]*>)?) v(\[\d+\])*,?'
                          r'|#pragma HLS (array_partition|interface|stream|bind_storage|dependence)\b.*)$')


def norm(path):
    """Hash of the HLS C++ up to value names and the order of parameters / array directives;
    loops, statements and loop directives keep their order."""
    t = re.sub(r'\bv\d+\b', 'v', re.sub(r'//.*', '', open(path).read()))
    lines = [l for l in (re.sub(r'\s+', ' ', l).strip() for l in t.splitlines()) if l]
    fixed = [l for l in lines if not _REORDERABLE.match(l)]
    loose = sorted(l for l in lines if _REORDERABLE.match(l))
    return hashlib.sha1(('\n'.join(fixed) + '\n--\n' + '\n'.join(loose)).encode()).hexdigest()


def tag_of(rel):
    return rel.replace('polybench/streamhls/', '').replace('/', '_').replace('_DSPs', '')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fb', default='fb2')
    ap.add_argument('--stage', default='fbfinal')
    ap.add_argument('--enqueue', action='store_true')
    ap.add_argument('--skip', default='')
    a = ap.parse_args()
    cos = {r['variant']: r for r in csv.DictReader(open(f'{H}/results.csv')) if r.get('cosim_lat')}
    known = {}
    for v in cos:
        for f in glob.glob(f'{H}/{v}/src/*.cpp'):
            if not f.endswith('_tb.cpp'):
                known[norm(f)] = v
    skip = set(a.skip.split(',')) if a.skip else set()
    for f in sorted(glob.glob(f'{R}/{a.fb}/*/summary.json')):
        s = json.load(open(f))
        tag = os.path.basename(os.path.dirname(f))
        fin = s.get('final')
        if not fin:
            print(f'{tag}: no final design')
            continue
        src = fin['src']
        model = os.path.basename(src)[:-4]
        dst = f"{R}/{a.stage}/{s['rel']}/hls/src"
        os.makedirs(dst, exist_ok=True)
        shutil.copy(src, f'{dst}/{model}.cpp')
        h = norm(src)
        if h in known:
            v = known[h]
            print(f"{tag}: same C++ as {v} (cosim {cos[v]['cosim_lat']} cycles), predicted {fin['pred']}")
            continue
        var = f"{tag_of(s['rel'])}_{a.stage}"
        queued = any(l.startswith(var + '|') for l in open(f'{H}/queue.txt')) if os.path.exists(f'{H}/queue.txt') else False
        log = open(f'{H}/queue.log').read() if os.path.exists(f'{H}/queue.log') else ''
        if queued or (f' {var} ' in log.replace('start ', 'start  ') and os.path.exists(f'{H}/{var}')):
            print(f'{tag}: already queued or synthesized as {var}')
            continue
        if tag in skip:
            print(f'{tag}: skipped (cosim not queued)')
            continue
        print(f'{tag}: new design, predicted {fin["pred"]}')
        if a.enqueue:
            r = subprocess.run([sys.executable, f'{H}/f_setup.py', '--stage', a.stage, '--enqueue', 'syn cosim', s['rel']],
                               capture_output=True, text=True)
            print('   ', (r.stdout + r.stderr).strip().replace('\n', '\n    '))


if __name__ == '__main__':
    main()
