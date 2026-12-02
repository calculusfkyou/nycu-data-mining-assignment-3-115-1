"""Exploratory stats for the downloaded U-Sticker subset.
Usage: python -I scripts/analyze_usticker.py data/u-sticker/raw analysis
"""
import csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(exist_ok=True)
domain = {int(l.split(',')[0].split('.')[0]): l.split(',')[1].strip()
          for l in (raw / 'idx_to_domain.txt').read_text(encoding='utf-8').splitlines() if l.strip()}

STICKER_EXT = ('.png', '.webp', '.webm', '.gif', '.tgs', '.jpg')
def is_sticker(s):  # real sticker file vs placeholder text like "U-Sticker detects this as offensive image."
    return isinstance(s, str) and s.lower().endswith(STICKER_EXT)

sticker_cnt, user_stk = Counter(), Counter()
stk_convs, user_convs = defaultdict(set), defaultdict(set)
ext_cnt, placeholder_cnt = Counter(), Counter()
rows, bad, anon_stk = [], [], [0]
ctx_hits = ctx_total = 0      # sticker messages with a text message in the previous 5 messages
reply_hits = reply_total = 0  # reply_to pointing to a message inside the file

for f in sorted(raw.glob('*.json')):
    cid = int(f.stem)
    try:
        msgs = json.loads(f.read_bytes().decode('utf-8'))
    except Exception as e:  # HF viewer reported a utf-8 decode error on some file
        bad.append((f.name, repr(e)[:120])); continue
    ids = {m['message_id'] for m in msgs}
    n_stk = n_txt = n_empty = 0
    users, stk_users, stks = set(), set(), set()
    recent_text, c_hits = [], 0
    for m in msgs:
        s, t, u = m.get('sticker'), m.get('text'), m.get('from_id')
        users.add(u)
        if m.get('reply_to'):
            reply_total += 1; reply_hits += m['reply_to'] in ids
        if is_sticker(s):
            n_stk += 1; stks.add(s); stk_users.add(u)
            sticker_cnt[s] += 1; stk_convs[s].add(cid)
            if u: user_stk[u] += 1; user_convs[u].add(cid)  # from_id is null for anonymous/channel posts
            else: anon_stk[0] += 1
            ext_cnt[Path(s).suffix.lower()] += 1
            ctx_total += 1; h = any(recent_text[-5:]); ctx_hits += h; c_hits += h
            recent_text.append(False)
        elif isinstance(s, str) and s:
            placeholder_cnt[s] += 1; recent_text.append(False)
        elif t:
            n_txt += 1; recent_text.append(True)
        else:
            n_empty += 1; recent_text.append(False)
    dts = sorted(m['datetime'] for m in msgs if m.get('datetime'))
    rows.append(dict(conv=cid, domain=domain.get(cid, '?'), messages=len(msgs), text_msgs=n_txt,
                     sticker_msgs=n_stk, empty_msgs=n_empty, sticker_ratio=round(n_stk / max(len(msgs), 1), 4),
                     users=len(users), sticker_users=len(stk_users), unique_stickers=len(stks),
                     text_ctx_ratio=round(c_hits / max(n_stk, 1), 3),
                     start=dts[0][:10] if dts else '', end=dts[-1][:10] if dts else ''))

with open(out / 'usticker_per_conversation.csv', 'w', newline='', encoding='utf-8') as fh:
    w = csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
with open(out / 'usticker_sticker_freq.csv', 'w', newline='', encoding='utf-8') as fh:
    w = csv.writer(fh); w.writerow(['sticker', 'count', 'n_conversations'])
    for s, c in sticker_cnt.most_common(): w.writerow([s, c, len(stk_convs[s])])

def pct(xs, q): xs = sorted(xs); return xs[min(len(xs) - 1, int(q * len(xs)))]
tot = lambda k: sum(r[k] for r in rows)
S, U = list(sticker_cnt.values()), list(user_stk.values())
top1 = sum(sorted(S, reverse=True)[:max(1, len(S) // 100)])
dom = defaultdict(lambda: [0, 0, 0, 0.0])
for r in rows:
    d = dom[r['domain']]; d[0] += 1; d[1] += r['messages']; d[2] += r['sticker_msgs']
    d[3] += r['text_ctx_ratio'] * r['sticker_msgs']

print(f"files parsed: {len(rows)}, failed: {bad}")
print(f"messages: {tot('messages'):,}  text: {tot('text_msgs'):,}  sticker: {tot('sticker_msgs'):,}  empty(photo/admin): {tot('empty_msgs'):,}")
print(f"unique stickers: {len(S):,}  sticker-using users: {len(U):,}  sticker msgs with null from_id: {anon_stk[0]:,}")
print(f"sticker freq: median {pct(S,.5)}, p90 {pct(S,.9)}, max {max(S)}; used once: {sum(c==1 for c in S)/len(S):.1%}; top1% stickers = {top1/sum(S):.1%} of uses")
print(f"stickers seen in >1 conversation: {sum(len(v)>1 for v in stk_convs.values()):,}")
print(f"user sticker uses: median {pct(U,.5)}, p90 {pct(U,.9)}, max {max(U)}; users with >=5 uses: {sum(c>=5 for c in U):,}; >=20: {sum(c>=20 for c in U):,}")
print(f"users in >1 conversation (sticker users): {sum(len(v)>1 for v in user_convs.values()):,}")
print(f"sticker msgs with text in previous 5 msgs: {ctx_hits/max(ctx_total,1):.1%}")
print(f"reply_to resolvable within file: {reply_hits/max(reply_total,1):.1%} of {reply_total:,}")
print("sticker file types:", dict(ext_cnt.most_common()))
print("placeholders:", dict(placeholder_cnt.most_common(5)))
print("by domain (files, msgs, sticker msgs, text-context ratio):")
for k, v in sorted(dom.items(), key=lambda x: -x[1][2]):
    print(f"  {k:15s} {v[0]:3d} {v[1]:>10,} {v[2]:>8,}  {v[3] / max(v[2], 1):.1%}")
