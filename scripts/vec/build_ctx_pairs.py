"""Stage 0 of the contrastive V1 round: find bots, build train-period (context, sticker) pairs and negative pools.

Usage (from work3/): .venv/Scripts/python scripts/vec/build_ctx_pairs.py 15 40
Writes data/ctx_pairs/{bots.json, train_pairs.jsonl, train_pool_g<g>.csv} and reports/ctx_clean_rules.md.
A pair = a train-period (< 2024-07-01) sticker message whose sticker has an image, with its previous
10 cleaned text messages (same window as recall_vec.contexts); pairs whose cleaned context is empty are dropped.
"""
import csv, json, random, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import ctx_clean
from recall_vec import EXT, RAW, context_lists

OUT, IMG_INDEX = Path('data/ctx_pairs'), Path('embeddings/siglip2-so400m-patch14-384_img_index.csv')
NCTX = 10


def main(groups):
    OUT.mkdir(parents=True, exist_ok=True)
    img_row = {r['sticker']: int(r['row']) for r in csv.DictReader(open(IMG_INDEX, encoding='utf-8'))}
    bots, stats, report = {}, {}, []
    pairs_out = open(OUT / 'train_pairs.jsonl', 'w', encoding='utf-8')
    for g in groups:
        msgs = json.loads((RAW / f'{int(g):02d}.json').read_text(encoding='utf-8'))
        bots[str(int(g))] = ctx_clean.find_bots(msgs)
        botset = set(bots[str(int(g))])
        keep = lambda m: ctx_clean.drop_reason(m['text'], m.get('from_id'), botset) is None
        # filter statistics on train-period text messages
        reasons, dropped = Counter(), Counter()
        for m in msgs:
            t = m.get('text')
            if isinstance(t, str) and t.strip() and (m.get('datetime') or '') < ctx_clean.TRAIN_END:
                r = ctx_clean.drop_reason(t, m.get('from_id'), botset)
                reasons[r or 'kept'] += 1
                if r:
                    dropped[t.strip()[:80]] += 1
        ev = [m for m in msgs if m.get('from_id') and isinstance(m.get('sticker'), str)
              and m['sticker'].lower().endswith(EXT) and m['datetime'] < ctx_clean.TRAIN_END]
        ev.sort(key=lambda m: m['datetime'])
        with_img = [m for m in ev if m['sticker'].split('/')[-1] in img_row]
        mids = [m['message_id'] for m in with_img]
        clean = context_lists(msgs, mids, NCTX, keep)
        raw = context_lists(msgs, mids, 5)
        n_pairs = 0
        for m, c in zip(with_img, clean):
            if c:
                pairs_out.write(json.dumps(dict(group=int(g), message_id=m['message_id'], user=m['from_id'],
                                                sticker=m['sticker'].split('/')[-1], t=m['datetime'], ctx=c),
                                           ensure_ascii=False) + '\n')
                n_pairs += 1
        pool = sorted({m['sticker'].split('/')[-1] for m in with_img})
        with open(OUT / f'train_pool_g{g}.csv', 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f); w.writerow(['sticker', 'img_row'])
            for s in pool:
                w.writerow([s, img_row[s]])
        stats[g] = dict(events=len(ev), with_image=len(with_img), empty_ctx=sum(not c for c in clean), pairs=n_pairs,
                        pool=len(pool), bots=len(botset), text_msgs=sum(reasons.values()), **reasons)
        random.seed(0)
        sample = random.sample(range(len(mids)), 30)
        report.append((g, stats[g], dropped.most_common(30), [(raw[i], clean[i][-5:]) for i in sample]))
        print(g, stats[g], flush=True)
    pairs_out.close()
    (OUT / 'bots.json').write_text(json.dumps(bots, indent=1), encoding='utf-8')
    write_report(report)


def write_report(report):
    L = ['# 前文清理規則與訓練配對（階段 0）', '',
         '> 由 `scripts/vec/build_ctx_pairs.py` 產生。規則寫在 `scripts/vec/ctx_clean.py`，訓練和評估共用。', '',
         '## 規則', '',
         '一則文字訊息符合下面任一條，就不放進前文：', '',
         '1. 資料集佔位文字："U-Sticker detects a link."、"U-Sticker detects this as offensive text."（原訊息被資料集換掉）',
         '2. 只有匿名化標記（`@#USER`、`#USER_ID`、`#SENSITIVE-INFO`）和空白',
         '3. `/` 開頭的機器人指令',
         f'4. 機器人帳號：train 期文字訊息 ≥ {ctx_clean.MIN_MSGS} 則，而且不重複的句子（取前 40 字）比例 < {ctx_clean.MAX_DISTINCT}。'
         '被抓到的帳號比例在 0.05–0.27；訊息量大的真人帳號大多在 0.58 以上，但也有 0.38–0.57 的。名單只用 train 期的訊息決定，存在 `data/ctx_pairs/bots.json`。'
         '人工看過：15 號 5 個都是機器人（抽卡、配對、群管）；40 號 3 個中 1 個是入群歡迎機器人，'
         '另外 2 個是真人但幾乎只貼固定句子：一個一直貼組隊句 "Anyone want classic up wr -3?"，一個是賣東西的帳號（510 / 553 則被換成佔位文字）', '',
         '**已知的限制**（階段 0 驗收時發現，影響很小，沒有改規則）：', '',
         '- 上面 40 號那 2 個真人帳號，約 100 則有內容的訊息也被一起濾掉，約佔 40 號文字訊息的 0.01%。別人發的類似組隊句沒有被濾掉，所以這條規則對組隊句的處理前後不一致',
         '- 有 2 個機器人比例略高於 0.35，沒被抓到：15 號 `7e398fd0`（0.39，AFK / 錯誤訊息）、40 號 `072b8d5d`（0.38，群管機器人）。另外還有一些訊息量少於 500 則的小機器人。它們的訊息仍留在前文裡', '',
         '被濾掉的訊息仍算在「往前 50 則」的範圍內，和 `recall_vec.py` 原本的取法相同。', '']
    L += ['## 統計（train 期）', '',
          '| 群組 | 機器人帳號 | 文字訊息 | 佔位 | 只有匿名標記 | 指令 | 機器人 | 濾掉比例 | 貼圖訊息 | 答案有圖 | 前文清理後是空的 | 訓練配對 | 負例貼圖池 |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for g, s, _, _ in report:
        drop = s['text_msgs'] - s.get('kept', 0)
        L.append(f"| {g} | {s['bots']} | {s['text_msgs']:,} | {s.get('placeholder', 0):,} | {s.get('anon_only', 0):,} | "
                 f"{s.get('command', 0):,} | {s.get('bot', 0):,} | {drop / s['text_msgs']:.1%} | {s['events']:,} | "
                 f"{s['with_image']:,} ({s['with_image'] / s['events']:.1%}) | {s['empty_ctx']:,} | {s['pairs']:,} | {s['pool']:,} |")
    for g, _, dropped, ex in report:
        L += ['', f'## {g} 號：被濾掉最多的 30 種句子', '', '| 次數 | 句子（前 80 字） |', '|---|---|']
        L += [f"| {n} | {t!r} |".replace('\n', ' ') for t, n in dropped]
        L += ['', f'## {g} 號：清理前後的前文（隨機 30 筆，各取最後 5 則）', '']
        for k, (a, b) in enumerate(ex, 1):
            L += [f'{k}. 清理前：`{" ‖ ".join(a)[:300]}`'.replace('\n', ' '),
                  f'   清理後：`{" ‖ ".join(b)[:300]}`'.replace('\n', ' ')]
    Path('reports/ctx_clean_rules.md').write_text('\n'.join(L) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main(sys.argv[1:])
