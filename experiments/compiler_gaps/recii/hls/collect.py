#!/usr/bin/env python3
"""Collect Vitis HLS 2025.1 results of every variant directory in this folder.

Per variant: csynth latency of forward(), worst achieved II over pipelined loops
(and how many loops have II > 1), csynth resources, estimated clock, and the
C/RTL cosim latency when cosim ran. Variants of one design share a prefix:
<budget>_<opt>_<kernel>_{base, tf, tfp, q2tf, q3tfp, ...}.
usage: collect.py [--csv out.csv]
"""
import argparse, csv, glob, os, re

H = os.path.dirname(os.path.abspath(__file__))


def num(s):
    try:
        return int(s)
    except (TypeError, ValueError):
        return None


def one(d):
    r = {'variant': os.path.basename(d.rstrip('/'))}
    rep = glob.glob(f'{d}/hls_*/solution1/syn/report')
    if not rep:
        return r
    rep = rep[0]
    top = f'{rep}/forward_csynth.rpt'
    if os.path.exists(top):
        txt = open(top, errors='replace').read()
        m = re.search(r'Latency \(cycles\).*?\n.*?\n.*?\n\s*\|\s*(\d+)\|\s*(\d+)\|', txt, re.S)
        if m:
            r['csynth_lat'] = int(m.group(1))
        m = re.search(r'\|ap_clk\s*\|\s*([\d.]+) ns\|\s*([\d.]+) ns\|', txt)
        if m:
            r['est_clk'] = float(m.group(2))
        m = re.search(r'^\|Total\s*\|\s*(\d+)\|\s*(\d+)\|\s*(\d+)\|\s*(\d+)\|\s*(\d+)\|', txt, re.M)
        if m:
            r['bram18k'], r['dsp'], r['ff'], r['lut'], r['uram'] = map(int, m.groups())
    worst, nbad = 1, 0
    for f in glob.glob(f'{rep}/*_csynth.rpt'):
        for ln in open(f, errors='replace'):
            m = re.match(r'^\s*\|\s*-\s*(\S+)\s*\|\s*([\d?]+)\|\s*([\d?]+)\|\s*([\d?]+)\|\s*([\d?\-]+)\|\s*([\d?\-]+)\|\s*([\d?]+)\|\s*yes\|', ln)
            if m and num(m.group(5)):
                ii = num(m.group(5))
                worst = max(worst, ii)
                nbad += ii > 1
    r['worst_ii'], r['loops_ii_gt1'] = worst, nbad
    cos = glob.glob(f'{d}/hls_*/solution1/sim/report/forward_cosim.rpt')
    if cos:
        m = re.search(r'\|\s*Verilog\|\s*Pass\|\s*(\d+)\|\s*(\d+)\|\s*(\d+)\|', open(cos[0]).read())
        if m:
            r['cosim_lat'] = int(m.group(2))
    st = f'{d}/run_status.txt'
    if os.path.exists(st):
        r['status'] = open(st).read().strip().splitlines()[-1]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default=os.path.join(H, 'results.csv'))
    a = ap.parse_args()
    rows = [one(d) for d in sorted(glob.glob(f'{H}/*/')) if glob.glob(f'{d}/src/*.cpp')]
    rows = [r for r in rows if len(r) > 1]
    keys = ['variant', 'csynth_lat', 'cosim_lat', 'worst_ii', 'loops_ii_gt1', 'dsp', 'bram18k', 'lut', 'ff', 'est_clk', 'status']
    with open(a.csv, 'w', newline='') as fo:
        w = csv.DictWriter(fo, fieldnames=keys, extrasaction='ignore', restval='')
        w.writeheader()
        w.writerows(rows)
    print(f"{'variant':32s} {'csynth':>9s} {'cosim':>9s} {'II':>4s} {'#II>1':>5s} {'DSP':>6s} {'BRAM':>6s} {'clk':>6s}")
    for r in rows:
        print(f"{r['variant']:32s} {r.get('csynth_lat', ''):>9} {r.get('cosim_lat', ''):>9} {r.get('worst_ii', ''):>4} "
              f"{r.get('loops_ii_gt1', ''):>5} {r.get('dsp', ''):>6} {r.get('bram18k', ''):>6} {r.get('est_clk', ''):>6}")


if __name__ == '__main__':
    main()
