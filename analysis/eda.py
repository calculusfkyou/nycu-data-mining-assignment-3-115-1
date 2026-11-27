"""Basic EDA for the U-Sticker dataset.

Usage: python analysis/eda.py [data_dir]   (default: data/u-sticker)

A. per-group overview of every group with >= MIN_SENDS sticker sends (all domains)
B. user / sticker overlap between Game groups
C. detail for the chosen groups (15, 40)
D. time-split check for the chosen groups
"""
import collections, json, os, re, statistics, sys
from datetime import datetime

ROOT = sys.argv[1] if len(sys.argv) > 1 else 'data/u-sticker'
MIN_SENDS = 3000
CHOSEN = [15, 40]
GAME = [1, 13, 15, 17, 22, 35, 40, 44, 47, 53, 60]
SPLIT_A = ('2024-07-01', '2024-10-01')  # train < val_start <= val < test_start <= test
SPLIT_B = ('2024-09-01', '2024-11-01')
SCRIPTS = {k: re.compile(v) for k, v in {
    'CJK': r'[一-鿿]', 'Kana': r'[぀-ヿ]', 'Hangul': r'[가-힯]',
    'Arabic/Persian': r'[؀-ۿ]', 'Cyrillic': r'[Ѐ-ӿ]', 'Thai': r'[฀-๿]',
    'Latin': r'[A-Za-z]'}.items()}


def norm(s):
    return os.path.basename(s)  # JSON sometimes has "pack/id.ext"; image files are flat


def load(g):
    d = json.load(open(os.path.join(ROOT, f'{g:02d}.json'), encoding='utf-8'))
    d.sort(key=lambda m: m.get('datetime') or '')  # stable: keeps file order within a second
    return d


def stickers(d):
    """Real sticker sends: has a sticker file (not the offensive placeholder) and a sender."""
    return [m for m in d if m.get('sticker') and 'detects' not in m['sticker'] and m.get('from_id')]


def pct(a, b):
    return f'{a / b:.1%}' if b else '-'


def lang(texts):
    c = collections.Counter()
    for t in texts[:20000]:
        for k, rx in SCRIPTS.items():
            if rx.search(t):
                c[k] += 1
                break
    n = sum(c.values()) or 1
    return ', '.join(f'{k} {v / n:.0%}' for k, v in c.most_common(2))


def repeat_rate(stk):
    seen, rep = collections.defaultdict(set), 0
    for m in stk:
        s = norm(m['sticker'])
        rep += s in seen[m['from_id']]
        seen[m['from_id']].add(s)
    return rep / len(stk) if stk else 0


def new_in_test(stk, cuts):
    """Share of test sends whose sticker never appeared before the test period; also test size."""
    before = {norm(m['sticker']) for m in stk if m['datetime'] < cuts[1]}
    te = [m for m in stk if m['datetime'] >= cuts[1]]
    tr = sum(m['datetime'] < cuts[0] for m in stk)
    return tr, len(te), (sum(norm(m['sticker']) not in before for m in te) / len(te) if te else None)


def overview():
    dom = {}
    for line in open(os.path.join(ROOT, 'idx_to_domain.txt'), encoding='utf-8'):
        if ',' in line:
            k, v = line.split(',', 1)
            dom[int(k.split('.')[0])] = v.strip()
    print(f'## A. Groups with >= {MIN_SENDS} sticker sends (all domains); split A for train/test columns')
    print('grp\tdomain\tsends\tuniqStk\tsends/stk\tusers\t>=10\t>=20\ttop10%share\tselfRepeat\toffensive\ttrain\ttest\tnewStkInTest\ttext script')
    rows = []
    for g in range(1, 68):
        d = load(g)
        stk = stickers(d)
        if len(stk) < MIN_SENDS:
            continue
        off = sum(1 for m in d if m.get('sticker') and 'detects' in m['sticker'])
        users = collections.Counter(m['from_id'] for m in stk)
        uv = sorted(users.values(), reverse=True)
        uniq = len({norm(m['sticker']) for m in stk})
        tr, te, new = new_in_test(stk, SPLIT_A)
        rows.append((g, dom.get(g, '?'), len(stk), uniq, f'{len(stk) / uniq:.1f}', len(users),
                     sum(v >= 10 for v in uv), sum(v >= 20 for v in uv), pct(sum(uv[:max(1, len(uv) // 10)]), len(stk)),
                     f'{repeat_rate(stk):.1%}', pct(off, off + len(stk)), tr, te, '-' if new is None else f'{new:.1%}',
                     lang([m['text'] for m in d if m.get('text')])))
    for r in sorted(rows, key=lambda r: -r[2]):
        print(*r, sep='\t')


def game_overlap():
    print('\n## B. Overlap between Game groups (sticker senders / stickers)')
    stk = {g: stickers(load(g)) for g in GAME}
    us = {g: {m['from_id'] for m in stk[g]} for g in GAME}
    st = {g: {norm(m['sticker']) for m in stk[g]} for g in GAME}
    total = sum(len(v) for v in stk.values())
    print('chosen groups share of Game sticker sends:', pct(sum(len(stk[g]) for g in CHOSEN), total))
    big = sorted(GAME, key=lambda g: -len(stk[g]))[:6]
    for i, a in enumerate(big):
        print(a, 'users:', ' '.join(f'{b}:{len(us[a] & us[b])}' for b in big[i + 1:]),
              '| stickers:', ' '.join(f'{b}:{len(st[a] & st[b])}' for b in big[i + 1:]))


def detail(g):
    d = load(g)
    stk = stickers(d)
    print(f'\n## C. Group {g} detail')
    pos = {m['message_id']: i for i, m in enumerate(d)}
    users = collections.Counter(m['from_id'] for m in stk)
    items = collections.Counter(norm(m['sticker']) for m in stk)
    pairs = {(m['from_id'], norm(m['sticker'])) for m in stk}
    U, I, N = len(users), len(items), len(stk)
    ids = [m['message_id'] for m in d]
    print(f'users {U}, stickers {I}, sticker sends {N}, unique (user,sticker) pairs {len(pairs)}, '
          f'sparsity {1 - len(pairs) / (U * I):.4%}, duplicate message_ids {len(ids) - len(set(ids))}')
    for k in (5, 10, 20):
        keep = {u for u, v in users.items() if v >= k}
        n = sum(1 for m in stk if m['from_id'] in keep)
        print(f'  keep users with >= {k} sends: {len(keep)} users ({pct(len(keep), U)}), {n} sends ({pct(n, N)})')
    uv = sorted(users.values(), reverse=True)
    print(f'user sends: median {statistics.median(uv)}, mean {N / U:.1f}, max {uv[0]}; '
          f'top 10% users make {pct(sum(uv[:max(1, U // 10)]), N)}; users with 1 send {pct(sum(v == 1 for v in uv), U)}')
    iv = sorted(items.values(), reverse=True)
    print(f'sticker uses: median {statistics.median(iv)}, max {iv[0]}; top 5% stickers get {pct(sum(iv[:max(1, I // 20)]), N)}, '
          f'top 20% get {pct(sum(iv[:max(1, I // 5)]), N)}; used once {pct(sum(v == 1 for v in iv), I)}; '
          f'used <5 times {pct(sum(v < 5 for v in iv), I)}')
    print('formats:', dict(collections.Counter(os.path.splitext(k)[1] for k in items)))
    seen_any, rep_any = set(), 0
    for m in stk:
        rep_any += norm(m['sticker']) in seen_any
        seen_any.add(norm(m['sticker']))
    print(f'sends repeating a sticker the same user sent before: {repeat_rate(stk):.1%}; '
          f'sticker already used by anyone in group before: {pct(rep_any, N)}')
    prev_text = within5 = same_user = reply_real = has_reply = 0
    gaps = []
    roots = collections.Counter(m.get('reply_to') for m in d if m.get('reply_to')).most_common(1)
    root = roots[0][0] if roots else None  # many groups point every reply_to at one thread root
    for m in stk:
        i = pos[m['message_id']]
        p = next((d[j] for j in range(i - 1, max(-1, i - 50), -1) if d[j].get('text')), None)
        if p:
            prev_text += 1
            same_user += p.get('from_id') == m['from_id']
            gap = (datetime.fromisoformat(m['datetime']) - datetime.fromisoformat(p['datetime'])).total_seconds()
            gaps.append(gap)
            within5 += gap <= 300
        r = m.get('reply_to')
        if r:
            has_reply += 1
            reply_real += r != root and r in pos and bool(d[pos[r]].get('text'))
    print(f'sticker sends with a text msg in previous 50 msgs: {pct(prev_text, N)}; within 5 min: {pct(within5, N)}; '
          f'median gap {statistics.median(gaps) if gaps else "-"} s; previous text by same user: {pct(same_user, N)}')
    print(f'reply_to set: {pct(has_reply, N)}; reply_to points to a real text msg (not the thread root): {pct(reply_real, N)}')
    mon = collections.Counter(m['datetime'][:7] for m in stk)
    print('monthly sends:', ' '.join(f'{k}:{v}' for k, v in sorted(mon.items())))
    return stk


def split_check(stk, name, cuts):
    t_val, t_test = cuts
    tr = [m for m in stk if m['datetime'] < t_val]
    va = [m for m in stk if t_val <= m['datetime'] < t_test]
    te = [m for m in stk if m['datetime'] >= t_test]
    tr_u, tr_i = {m['from_id'] for m in tr}, {norm(m['sticker']) for m in tr}
    trv_u, trv_i = tr_u | {m['from_id'] for m in va}, tr_i | {norm(m['sticker']) for m in va}
    print(f'\n## D. Time split for {name}: train < {t_val} <= val < {t_test} <= test')
    for lab, part, su, si in (('train', tr, None, None), ('val', va, tr_u, tr_i), ('test', te, trv_u, trv_i)):
        line = f'{lab}: {len(part)} sends, {len({m["from_id"] for m in part})} users, {len({norm(m["sticker"]) for m in part})} stickers'
        if su is not None and part:
            wu = [m for m in part if m['from_id'] in su]
            line += (f'; sends by warm users {pct(len(wu), len(part))}; sticker seen before '
                     f'{pct(sum(norm(m["sticker"]) in si for m in part), len(part))}; warm user AND seen sticker '
                     f'{pct(sum(norm(m["sticker"]) in si for m in wu), len(part))}')
        print(line)


if __name__ == '__main__':
    overview()
    game_overlap()
    chosen = sorted((m for g in CHOSEN for m in detail(g)), key=lambda m: m['datetime'])
    for cuts in (SPLIT_A, SPLIT_B):
        split_check(chosen, '+'.join(map(str, CHOSEN)), cuts)
