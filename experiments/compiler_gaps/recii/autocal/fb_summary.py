#!/usr/bin/env python3
"""Summary of the synthesis-in-the-loop runs (fb/<design>/summary.json).
usage: fb_summary.py [--md out.md]"""
import argparse, glob, json, os

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FB = os.environ.get('FB_DIR', 'fb')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--md', default='')
    a = ap.parse_args()
    out = ['# Synthesis-in-the-loop check (Vitis HLS 2025.1 csynth)\n',
           'Each step: the model\'s predicted cycles, csynth cycles, and per node the model\'s II / the II HLS achieved '
           '(P = partial accumulators). Corrections are per-node changes of the loop-carried latency.\n']
    for f in sorted(glob.glob(f'{R}/{FB}/*/summary.json')):
        s = json.load(open(f))
        name = os.path.basename(os.path.dirname(f))
        out.append(f'## {name}\n')
        out.append('| step | model | predicted | csynth | DSP (model/HLS) | node II pred/meas (P) |')
        out.append('|---|---|---|---|---|---|')
        for h in s['history']:
            nodes = ', '.join(f"n{r['node']}:{r['pred']}/{r['meas']}" + (f" (P={r['P']})" if r['P'] > 1 else '')
                              for r in h['nodes'])
            pred = '' if h['pred'] is None else f"{h['pred']:,.0f}"
            cs = '' if h['csynth'] is None else f"{h['csynth']:,}"
            out.append(f"| {h['tag']} | {h['kind']} | {pred} | {cs} | {h.get('model_dsp')}/{h['dsp']} | {nodes} |")
        adj = {k: v for k, v in s['adj'].items() if v.get('single') or v.get('partial') or v.get('points')}
        fin = s.get('final')
        out.append(f"\ncorrections: {adj or 'none'}; final: "
                   + (f"{fin['tag']} (predicted {fin['pred']:,.0f}, csynth {fin['csynth']:,})" if fin else 'none') + '\n')
    text = '\n'.join(out)
    print(text)
    if a.md:
        open(a.md, 'w').write(text + '\n')


if __name__ == '__main__':
    main()
