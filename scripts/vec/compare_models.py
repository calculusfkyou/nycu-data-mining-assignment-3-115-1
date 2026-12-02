"""Print val/test Recall@K by model, method and category side by side.
Usage: .venv/Scripts/python scripts/vec/compare_models.py [split] [K]
"""
import sys
from pathlib import Path
import pandas as pd

split = sys.argv[1] if len(sys.argv) > 1 else 'val'
K = int(sys.argv[2]) if len(sys.argv) > 2 else 100
base = Path('analysis/vector_recall')
dirs = {'clip': base, **{p.name: p for p in base.iterdir() if p.is_dir()}}
rows = []
for name, d in dirs.items():
    f = d / f'{split}_summary.csv'
    if f.exists():
        x = pd.read_csv(f); x = x[(x.K == K) & (x.method != 'check_hist_only')]; x['model'] = name; rows.append(x)
d = pd.concat(rows)
t = d.pivot_table(index=['group', 'method'], columns=['category', 'model'], values='recall') * 100
pd.set_option('display.width', 250)
print(f'{split} Recall@{K} (%)'); print(t[['all', 'new', 'once', 'common']].round(1).to_string())
