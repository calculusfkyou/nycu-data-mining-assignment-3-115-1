"""Shared context cleaning for the contrastive V1 round (used by training and by recall_vec.py --model *-ctx*).

A text message is dropped from the context if it is
  1. a dataset placeholder ("U-Sticker detects a link." / "... offensive text."),
  2. only anonymisation tokens (@#USER, #USER_ID, #SENSITIVE-INFO) and whitespace,
  3. a bot command (starts with '/'),
  4. sent by a bot account: a sender with >= 500 text messages in the train period whose messages are mostly
     templates (distinct 40-char prefixes / messages < 0.35). Bots are found from train-period messages only.
"""
import json, re
from collections import Counter, defaultdict
from pathlib import Path

TRAIN_END = '2024-07-01'
BOTS_FILE = Path('data/ctx_pairs/bots.json')
PLACEHOLDERS = {'U-Sticker detects a link.', 'U-Sticker detects this as offensive text.'}
ANON = re.compile(r'@?#USER(_ID)?|#SENSITIVE-INFO')
MIN_MSGS, MAX_DISTINCT = 500, 0.35


def find_bots(msgs):
    per = defaultdict(Counter)
    for m in msgs:
        t = m.get('text')
        if isinstance(t, str) and t.strip() and (m.get('datetime') or '') < TRAIN_END:
            per[m.get('from_id')][t.strip()[:40]] += 1
    return sorted(u for u, c in per.items()
                  if u and sum(c.values()) >= MIN_MSGS and len(c) / sum(c.values()) < MAX_DISTINCT)


def drop_reason(text, sender, bots):
    t = text.strip()
    if t in PLACEHOLDERS:
        return 'placeholder'
    if not ANON.sub('', t).strip():
        return 'anon_only'
    if t.startswith('/'):
        return 'command'
    if sender in bots:
        return 'bot'
    return None


def load_bots(group):
    return set(json.loads(BOTS_FILE.read_text(encoding='utf-8'))[str(int(group))])


def keep_fn(group):
    bots = load_bots(group)
    return lambda m: drop_reason(m['text'], m.get('from_id'), bots) is None


if __name__ == '__main__':  # self-check
    b = {'botid'}
    assert drop_reason('U-Sticker detects a link.', 'x', b) == 'placeholder'
    assert drop_reason(' @#USER  #USER_ID ', 'x', b) == 'anon_only'
    assert drop_reason('/wish@#USER', 'x', b) == 'command'
    assert drop_reason('hello', 'botid', b) == 'bot'
    assert drop_reason('hello @#USER', 'x', b) is None
    print('ok')
