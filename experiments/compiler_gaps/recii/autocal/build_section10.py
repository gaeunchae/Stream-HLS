#!/usr/bin/env python3
"""Assemble RESULTS.md §10 from the drafts and the current final table (autocal/final_table.py)."""
import csv, json, os, re, subprocess, sys

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = f'{R}/autocal'
subprocess.run([sys.executable, f'{R}/hls/collect.py'], capture_output=True)
table = subprocess.run([sys.executable, f'{A}/final_table.py', '--fb', 'fb4'], capture_output=True, text=True).stdout.strip()
ratios = []
for line in table.splitlines()[2:]:
    cells = [c.strip() for c in line.strip('|').split('|')]
    if cells[5]:
        ratios.append((cells[0], cells[5]))
ratio_s = ', '.join(f"{n.replace('2560_', '').replace('_', ' ')} {r}" for n, r in ratios)
res = {r['variant']: r for r in csv.DictReader(open(f'{R}/hls/results.csv'))}
a9 = res.get('9024_opt5_atax_fbfinal4', {}).get('cosim_lat')
a9s = f'{int(a9):,} ({2199 / int(a9):.2f}× vs P 없음 2,199, 예측 대비 {int(a9) / 1287:.2f})' if a9 else '(cosim 진행 중)'
p1 = open(f'{A}/section10_draft.md').read()
p2 = open(f'{A}/section10_part2.md').read()
p2 = p2.replace('TABLE_PLACEHOLDER', table).replace('RTL_RATIOS', ratio_s).replace('ATAX9024_RTL', a9s)
p2 = p2.replace('RTL 1,393, 예측 1,287.', '')
pending = [n for n in ('2560_opt3_gemm_fbfinal4', '2560_opt3_k2mm_fbfinal4', '2560_opt3_k3mm_fbfinal4', '2560_opt5_k3mm_fbfinal',
                                 'transformers_opt5_FeedForward_fbfinal4')
           if not res.get(n, {}).get('cosim_lat')]
status = ('- 모든 최종 설계의 측정이 끝났다.' if not pending else
          '- cosim 진행 중(표의 빈 RTL 칸): ' + ', '.join(pending) + '. Opt3 설계는 csynth ≈ RTL이라 결론은 바뀌지 않는다.')
p2 = p2.replace('STATUS_PLACEHOLDER', status)
out = p1.rstrip() + '\n' + p2
# replace §10 in RESULTS.md
rp = f'{R}/RESULTS.md'
txt = open(rp).read()
i = txt.find('## 10. 자동화')
if i >= 0:
    open(rp, 'w').write(txt[:i] + out.lstrip())
open(f'{A}/section10.md', 'w').write(out)
print(out)
