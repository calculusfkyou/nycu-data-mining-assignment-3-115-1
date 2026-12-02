"""How often do the ID-based recall routes (user history, group popularity) hit the answer?
Measured on the validation period only (test is untouched).
Usage: python -I scripts/recall_stats.py data/u-sticker/raw 15 40
"""
import json, random, sys
from collections import Counter, defaultdict
from pathlib import Path

TRAIN_END, VAL_END = '2024-07-01', '2024-10-01'  # split A from dm3_decision.md
EXT = ('.png', '.webm', '.gif')
raw = Path(sys.argv[1])


def top(counter, k):
    return [s for s, _ in counter.most_common(k)]


for gid in sys.argv[2:]:
    msgs = json.loads((raw / f'{int(gid):02d}.json').read_text(encoding='utf-8'))
    ev = sorted((m['datetime'], m['from_id'], m['sticker'].split('/')[-1]) for m in msgs
                if m.get('from_id') and isinstance(m.get('sticker'), str) and m['sticker'].lower().endswith(EXT))
    user_hist, user_train, group = defaultdict(Counter), defaultdict(Counter), Counter()
    recent, day, pop_all, pop_30 = [], None, [], []
    rows = []  # one row per validation event
    for t, u, s in ev:
        if t >= VAL_END: break
        if t >= TRAIN_END:
            if t[:10] != day:  # recompute group popularity once per day
                day = t[:10]
                pop_all = top(group, 50)
                cutoff = f'{int(day[:4]) - (day[5:7] == "01")}-{(int(day[5:7]) - 2) % 12 + 1:02d}{day[7:]}'  # ~30 days back
                pop_30 = top(Counter(x for d, x in recent if d >= cutoff), 50)
            h = top(user_hist[u], 50)
            last = list(dict.fromkeys(x for _, x in reversed(recent[-30:])))  # distinct stickers from the last 30 sticker events, newest first
            rows.append(dict(
                user=u,
                new_group=s not in group,           # never seen in this group before t
                new_user=s not in user_hist[u],     # this user never sent it before t
                hist_size=len(user_hist[u]),
                h_rank=h.index(s) + 1 if s in h else 99,
                h_train_rank=(top(user_train[u], 50).index(s) + 1) if s in top(user_train[u], 50) else 99,
                p_rank=pop_all.index(s) + 1 if s in pop_all else 99,
                p30_rank=pop_30.index(s) + 1 if s in pop_30 else 99,
                recent_rank=last.index(s) + 1 if s in last else 99,
                union=lambda hk, pk, h=h, p=pop_30, s=s: s in set(h[:hk]) | set(p[:pk])))
        else:
            user_train[u][s] += 1
        user_hist[u][s] += 1; group[s] += 1; recent.append((t[:10], s))

    random.seed(0)
    per_user = defaultdict(list)
    for r in rows: per_user[r['user']].append(r)
    capped = [r for rs in per_user.values() for r in random.sample(rs, min(20, len(rs)))]

    for name, R in (('all val events', rows), ('capped 20/user', capped)):
        n = len(R); f = lambda c: f'{sum(map(c, R)) / n:.1%}'
        print(f'\n== group {gid} | {name}: {n} events, {len({r["user"] for r in R})} users')
        print(f'  new to group: {f(lambda r: r["new_group"])}   new to this user: {f(lambda r: r["new_user"])}')
        print(f'  users with <20 distinct stickers in history: {f(lambda r: r["hist_size"] < 20)} of events')
        for k in (10, 20, 30, 50):
            print(f'  @{k:<2} history(rolling) {f(lambda r: r["h_rank"] <= k)}  history(train-only) {f(lambda r: r["h_train_rank"] <= k)}'
                  f'  pop(all) {f(lambda r: r["p_rank"] <= k)}  pop(30d) {f(lambda r: r["p30_rank"] <= k)}'
                  f'  recent-in-group {f(lambda r: r["recent_rank"] <= k)}')
        print(f'  history30 + recent10 (no pop): {f(lambda r: r["h_rank"] <= 30 or r["recent_rank"] <= 10)}'
              f'   history30 + pop10 + recent10: {f(lambda r: r["union"](30, 10) or r["recent_rank"] <= 10)}'
              f'   new-to-user but recent10 hit: {f(lambda r: r["new_user"] and r["recent_rank"] <= 10)}')
        for hk, pk in ((20, 10), (30, 10), (30, 20), (40, 10)):
            print(f'  union history{hk}+pop30d{pk}: {f(lambda r: r["union"](hk, pk))}')
        old = [r for r in R if not r['new_group']]
        if old:
            print(f'  among stickers already seen in group ({len(old)}): history@20 {sum(r["h_rank"] <= 20 for r in old) / len(old):.1%},'
                  f' union h30+p20 {sum(r["union"](30, 20) for r in old) / len(old):.1%}')
