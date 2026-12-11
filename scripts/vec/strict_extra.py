"""Extra paired bootstraps on the strict test from saved per-question ranks (no recomputation of any list):
Final vs A+ and D+ vs A+ (not in personal_test.COMPARE). Usage (from work3/): .venv/Scripts/python scripts/vec/strict_extra.py"""
import csv, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import personal as pp
from personal_test import bootstrap

OUT = Path('analysis/strict')
q = []
for x in csv.DictReader(open(OUT / 'test_ranks_final.csv', encoding='utf-8')):
    x['group'], x['new_to_user'] = int(x['group']), int(x['new_to_user'])
    for m in ('final', 'D+', 'A+', 'A_id'):
        for k, v in zip(('R@10', 'R@100', 'NDCG@10', 'MRR'), pp.metrics(int(x[f'{m}_r10']), int(x[f'{m}_r100']))):
            x[f'{m}:{k}'] = float(v)
    q.append(x)
rows = []
for g in pp.GROUPS:
    qg = [x for x in q if x['group'] == g]
    for a, b in (('final', 'A+'), ('D+', 'A+')):
        for mt in ('R@10', 'NDCG@10'):
            d, lo, hi = bootstrap(qg, a, b, mt, 'all')
            rows.append(dict(group=g, a=a, b=b, category='all', metric=mt, diff=round(d, 4), ci_low=round(lo, 4), ci_high=round(hi, 4),
                             significant=int(lo > 0 or hi < 0)))
    # consistency: A_id vs A+ here must equal test_bootstrap.csv's A+ vs A_id with the sign flipped
ref = {(int(r['group']), r['metric']): r for r in csv.DictReader(open(OUT / 'test_bootstrap.csv', encoding='utf-8'))
       if r['a'] == 'A+' and r['b'] == 'A_id' and r['category'] == 'all'}
for g in pp.GROUPS:
    qg = [x for x in q if x['group'] == g]
    d, lo, hi = bootstrap(qg, 'A+', 'A_id', 'R@10', 'all')
    assert (round(d, 4), round(lo, 4), round(hi, 4)) == tuple(float(ref[(g, 'R@10')][k]) for k in ('diff', 'ci_low', 'ci_high'))
pp.write_csv(OUT / 'test_bootstrap_extra.csv', rows)
for r in rows:
    print(r)
