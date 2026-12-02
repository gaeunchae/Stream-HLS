#!/usr/bin/env python3
"""Figures for the report (static PNG, 300 dpi). Data from ../data/final_designs.csv and the text.
python make_figures.py  (needs matplotlib)"""
import csv, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'   # categorical slots 1-3 (validated)
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False})

rows = list(csv.DictReader(open(os.path.join(HERE, '..', 'data', 'final_designs.csv'))))
num = lambda x: float(x) if x not in ('', None) else None

# Fig 1: speedup over the original Stream-HLS design (same DSP budget)
sel = [('gemm', 'Opt3', '2560'), ('k2mm', 'Opt3', '2560'), ('k3mm', 'Opt3', '512(legacy)'), ('atax', 'Opt3', '512(legacy)'),
       ('bicg', 'Opt3', '512(legacy)'), ('gesummv', 'Opt3', '512(legacy)'), ('mvt', 'Opt3', '512(legacy)'),
       ('atax', 'Opt5', '220'), ('atax', 'Opt5', '9024')]
labels, tf, fin = [], [], []
for d, o, b in sel:
    r = next(r for r in rows if r['design'] == d and r['opt_level'] == o and r['dsp_budget'] == b)
    orig = num(r['original_rtl']) or num(r['original_csynth'])
    t = num(r['treefirst_rtl']) or num(r['treefirst_csynth'])
    f = num(r['final_rtl']) or num(r['final_csynth'])
    labels.append(f"{d}\n{o}" + (f"\n@{b}" if o == 'Opt5' else ''))
    tf.append(orig / t); fin.append(orig / f)
fig, ax = plt.subplots(figsize=(6.5, 2.9))
x = range(len(labels)); w = 0.38
b1 = ax.bar([i - w / 2 - 0.01 for i in x], tf, w, color=BLUE, label='tree-first only (P = 1)')
b2 = ax.bar([i + w / 2 + 0.01 for i in x], fin, w, color=ORANGE, label='final: calibrated model + P + synthesis feedback')
for i, v in enumerate(fin):
    ax.text(i + w / 2 + 0.01, v + 0.2, f'{v:.1f}×', ha='center', va='bottom', fontsize=7, color=INK)
ax.axhline(1, color=INK2, lw=0.8)
ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=7.5)
ax.set_ylabel('speedup over original\nStream-HLS design (cycles)')
ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=7.5, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2)
ax.set_ylim(0, 16)
fig.tight_layout(); fig.savefig(os.path.join(HERE, 'fig_speedup.png'), dpi=300); plt.close(fig)

# Fig 2: predicted vs measured cycles
hand = [(1105, 1394), (8034, 9484)]                        # hand-set constants (first version), RTL
first = [(num(r['first_calibrated_pred']), num(r['first_calibrated_csynth'])) for r in rows
         if r['dsp_budget'] not in ('2560(legacy 512)',)]   # calibrated model alone, csynth
final = [(num(r['final_pred']), num(r['final_rtl']) or num(r['final_csynth'])) for r in rows
         if r['dsp_budget'] not in ('2560(legacy 512)',)]   # after synthesis feedback, RTL (csynth if no cosim)
fig, ax = plt.subplots(figsize=(3.4, 3.2))
lo, hi = 500, 2e5
ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.8)
ax.fill_between([lo, hi], [lo / 1.1, hi / 1.1], [lo * 1.1, hi * 1.1], color=GRID, lw=0)
ax.scatter(*zip(*[(p, m) for p, m in hand]), s=55, marker='s', color=AQUA, edgecolor='white', lw=1.5, label='hand-set constants', zorder=5)
ax.scatter(*zip(*first), s=40, marker='^', color=BLUE, edgecolor='white', lw=1.5, label='calibrated model, first choice', zorder=3)
ax.scatter(*zip(*final), s=40, marker='o', color=ORANGE, edgecolor='white', lw=1.5, label='after synthesis feedback', zorder=4)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ax.set_xlabel('predicted cycles'); ax.set_ylabel('measured cycles')
ax.text(hi / 1.4, hi / 1.25, 'y = x ±10%', ha='right', va='top', fontsize=7, color=INK2)
ax.legend(frameon=False, fontsize=7, loc='upper left')
fig.tight_layout(); fig.savefig(os.path.join(HERE, 'fig_pred_vs_measured.png'), dpi=300); plt.close(fig)
print('ok')
