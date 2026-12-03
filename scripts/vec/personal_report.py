"""Markdown tables for dm3_personal_result.md, read straight from analysis/personal/*.csv (changes nothing).

Usage (from work3/): .venv/Scripts/python scripts/vec/personal_report.py > reports/personal_tables.md  (set PYTHONIOENCODING=utf-8)
Val numbers come from the stage 0-3 csvs at the chosen settings; test numbers from test_summary.csv.
"""
import csv
from pathlib import Path

D = Path('analysis/personal')
CFG_VAL = {  # report name -> (csv, filter) at the settings fixed in configs/personal.json
    'Random': ('baselines_val', dict(method='Random')),
    'MostPop': ('baselines_val', dict(method='MostPop')),
    'UserFreq': ('baselines_val', dict(method='UserFreq')),
    'A_id': ('baselines_val', dict(method='A_id')),
    'V1': ('baselines_val', dict(method='V1')),
    'V2': ('baselines_val', dict(method='V2')),
    'D_mixed': ('baselines_val', dict(method='D_mixed')),
    'A+': ('val_A+', dict(tau='7', h='100', v2='60', p='10', method='A+')),
    'D_A+': ('val_A+', dict(tau='7', h='100', v2='60', p='10', method='D_A+')),
    'V2-k': ('val_visual', dict(method='V2-k|3')),
    'S(alpha=4)': ('val_visual', dict(method='S|4')),
    'F(L1,lambda=0.1)': ('val_visual', dict(method='F|L1|0.1|3')),
    'D+': ('val_Dplus', dict(method='D+')),
    'final': ('rerank_val', dict(model='(c) lightgbm', params='leaves=15,trees=100')),
}
ORDER = list(CFG_VAL)
MET = ('R@10', 'R@100', 'NDCG@10', 'MRR')


def rows(name):
    return list(csv.DictReader(open(D / f'{name}.csv', encoding='utf-8')))


def pick(rs, **kw):
    out = [r for r in rs if all(r[k] == v for k, v in kw.items())]
    assert len(out) == 1, (kw, len(out))
    return out[0]


def pct(x):
    return f'{100 * float(x):.1f}'


def val(method, g, cat):
    f, kw = CFG_VAL[method]
    return pick(rows(f), group=str(g), category=cat, **kw)


TEST = rows('test_summary')


def test(method, g, cat):
    return pick(TEST, method=method, group=str(g), category=cat)


def side_by_side(cat):
    print(f'\n#### 答案類別：{cat}（val / test，單位 %，15 號 ｜ 40 號）\n')
    print('| 方法 | ' + ' | '.join(f'{m} val' + ' | ' + f'{m} test' for m in MET) + ' |')
    print('|---' * (1 + 2 * len(MET)) + '|')
    for m in ORDER:
        cells = []
        for mt in MET:
            for get in (val, test):
                try:
                    cells.append(' ｜ '.join(pct(get(m, g, cat)[mt]) for g in (15, 40)))
                except AssertionError:
                    cells.append('–')
        print(f'| {m} | ' + ' | '.join(cells) + ' |')
    n = ' / '.join(f"{g} 號 val {val('A_id', g, cat)['n']}、test {test('A_id', g, cat)['n']}" for g in (15, 40))
    print(f'\n題數：{n}')


def slices():
    print('\n#### test 活躍程度切片（出題前傳過幾次貼圖；R@10 / R@100，%）\n')
    ms = ('A_id', 'D_mixed', 'A+', 'D+', 'final')
    for g in (15, 40):
        print(f'\n{g} 號\n')
        print('| 活躍程度 | 題數 | ' + ' | '.join(ms) + ' |')
        print('|---' * (2 + len(ms)) + '|')
        for b in ('0-4', '5-19', '20-99', '100+'):
            c = f'act_{b}'
            print(f'| {b} | {test("A_id", g, c)["n"]} | ' +
                  ' | '.join(f"{pct(test(m, g, c)['R@10'])} / {pct(test(m, g, c)['R@100'])}" for m in ms) + ' |')
    print('\n#### test 使用者沒傳過的答案，依活躍程度（Recall@100，%）\n')
    ms = ('V2', 'V2-k', 'S(alpha=4)', 'F(L1,lambda=0.1)', 'D_mixed', 'D+', 'final')
    print('| 群組 | 活躍程度 | 題數 | ' + ' | '.join(ms) + ' |')
    print('|---' * (3 + len(ms)) + '|')
    for g in (15, 40):
        for b in ('0-4', '5-19', '20-99', '100+'):
            c = f'nu_act_{b}'
            print(f'| {g} | {b} | {test("V2", g, c)["n"]} | ' + ' | '.join(pct(test(m, g, c)['R@100']) for m in ms) + ' |')
    print('\n#### test 其他答案類別（Recall@100，%；15 號 ｜ 40 號）\n')
    ms = ('A_id', 'V2', 'V2-k', 'D_mixed', 'D+', 'final')
    print('| 類別 | 題數 | ' + ' | '.join(ms) + ' |')
    print('|---' * (2 + len(ms)) + '|')
    for c in ('common', 'once', 'new', 'others_used'):
        print(f"| {c} | {test('A_id', 15, c)['n']} ｜ {test('A_id', 40, c)['n']} | " +
              ' | '.join(' ｜ '.join(pct(test(m, g, c)['R@100']) for g in (15, 40)) for m in ms) + ' |')


def boot():
    print('\n#### test 配對 bootstrap（以使用者為單位重抽 1,000 次，seed 0；差距單位：百分點，[95% 信賴區間]，* = 不含 0）\n')
    B = rows('test_bootstrap')
    print('| 比較 | 類別 | 群組 | ' + ' | '.join(MET) + ' |')
    print('|---' * (3 + len(MET)) + '|')
    pairs = list(dict.fromkeys((r['a'], r['b']) for r in B))
    for a, b in pairs:
        for cat in ('all', 'new_to_user'):
            for g in (15, 40):
                cells = []
                for mt in MET:
                    r = pick(B, a=a, b=b, category=cat, group=str(g), metric=mt)
                    s = '*' if r['significant'] == '1' else ''
                    cells.append(f"{100 * float(r['diff']):+.1f}{s} [{100 * float(r['ci_low']):+.1f}, {100 * float(r['ci_high']):+.1f}]")
                print(f'| {a} vs {b} | {cat} | {g} | ' + ' | '.join(cells) + ' |')


def cost():
    print('\n#### test 計算時間（RTX 4070，2,525 題）\n')
    print('| 步驟 | 秒 | 每題毫秒 |\n|---|---|---|')
    for r in rows('test_cost'):
        print(f"| {r['step']} | {r['seconds']} | {r['ms_per_question']} |")


if __name__ == '__main__':
    for cat in ('all', 'new_to_user'):
        side_by_side(cat)
    slices()
    boot()
    cost()
