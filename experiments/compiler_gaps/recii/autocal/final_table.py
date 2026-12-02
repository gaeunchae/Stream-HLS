#!/usr/bin/env python3
"""Final table of the automated flow: for every synthesis-in-the-loop design (fb3/), the
artifact design in Vitis 2025.1 (<tag>_base), tree-first without P (<tag>_tf / _q2tf), the
model's first calibrated choice (it0) and the final consistent design, with predicted,
csynth and RTL (cosim) cycles. RTL of a design is taken from any HLS variant with the same C++.
Run hls/collect.py first. usage: final_table.py [--md out.md]"""
import argparse, csv, glob, hashlib, json, os, re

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--md', default='')
    ap.add_argument('--fb', default='fb3')
    a = ap.parse_args()
    res = {r['variant']: r for r in csv.DictReader(open(f'{H}/results.csv'))}
    by_hash = {}
    for v in res:
        for f in glob.glob(f'{H}/{v}/src/*.cpp'):
            if not f.endswith('_tb.cpp'):
                by_hash.setdefault(norm(f), []).append(v)

    def rtl_of(src):
        for v in by_hash.get(norm(src), []):
            if res[v].get('cosim_lat'):
                return int(res[v]['cosim_lat']), v
        return None, None

    def lat(v, key):
        r = res.get(v)
        return int(r[key]) if r and r.get(key) else None

    def rtl_var(v):
        # RTL of variant v, or of another variant with the same C++ (e.g. a duplicate cosim not run)
        r = lat(v, 'cosim_lat')
        if r is None and v:
            for src in glob.glob(f'{H}/{v}/src/*.cpp'):
                if not src.endswith('_tb.cpp'):
                    r = rtl_of(src)[0]
        return r

    f = lambda x: '' if x is None else f'{x:,.0f}'
    out = ['| design | original (2025.1) csynth / RTL | tree-first P=1 csynth / RTL | first calibrated choice: pred / csynth | '
           '**final: pred / csynth / RTL** | RTL/pred | final DSP / BRAM | steps |',
           '|---|---|---|---|---|---|---|---|']
    for p in sorted(glob.glob(f'{R}/{a.fb}/*/summary.json')):
        s = json.load(open(p))
        tag = os.path.basename(os.path.dirname(p))
        base = f'{tag}_base'
        tf = next((v for v in (f'{tag}_q2Ltf', f'{tag}_q2tf', f'{tag}_tf') if v in res), None)
        h0, fin = s['history'][0], s.get('final')
        if fin:
            rtl, _ = rtl_of(fin['src'])
            ratio = f'{rtl / fin["pred"]:.2f}' if rtl and fin['pred'] else ''
            fin_s = f"**{f(fin['pred'])} / {f(fin['csynth'])} / {f(rtl)}**"
            res_s = f"{fin['dsp']} / {fin.get('bram')}"
        else:
            fin_s, ratio, res_s = 'no consistent design', '', ''
        out.append(f"| {tag} | {f(lat(base, 'csynth_lat'))} / {f(rtl_var(base))} | "
                   f"{f(lat(tf, 'csynth_lat'))} / {f(rtl_var(tf))} | {f(h0['pred'])} / {f(h0['csynth'])} | "
                   f"{fin_s} | {ratio} | {res_s} | {len(s['history'])} |")
    text = '\n'.join(out)
    print(text)
    if a.md:
        open(a.md, 'w').write(text + '\n')


if __name__ == '__main__':
    main()
