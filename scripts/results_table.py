"""Collect every experiment's Recall numbers into one markdown file (RESULTS.md).

Usage (from the repo root): python scripts/results_table.py [out=RESULTS.md]
Reads analysis/vector_recall/*/{val,test}_summary.csv, analysis/llm_query/pilot_summary.csv and
analysis/personal/*.csv (through scripts/vec/personal_report.py); computes nothing new.
"""
import csv, json, sys
from pathlib import Path

sys.path.insert(0, 'scripts/vec')
import personal_report as pr  # noqa: E402  personal-round tables, same csv readers as the result report

VR = Path('analysis/vector_recall')
# (label, folder, methods to show); A (ID only) is the same in every folder and shown once
VERSIONS = [
    ('CLIP ViT-L/14', VR, ('B_v1', 'C_v2', 'D_mixed')),
    ('SigLIP 2 so400m', VR / 'siglip2-so400m-patch14-384', ('B_v1', 'C_v2', 'D_mixed')),
    ('Qwen3-VL-Embedding-2B（中間一幀）', VR / 'Qwen3-VL-Embedding-2B', ('B_v1', 'C_v2', 'D_mixed')),
    ('Qwen3-VL-Embedding-2B（8 幀）', VR / 'Qwen3-VL-Embedding-2B-mf', ('B_v1', 'C_v2', 'D_mixed')),
    # fine-tuning changes only the text side, so V2 equals SigLIP 2's (checked below)
    ('SigLIP 2 + 前文清理（L0，不訓練）', VR / 'siglip2-ctx-L0', ('B_v1', 'D_mixed')),
    ('SigLIP 2 + 微調投影層（L1）', VR / 'siglip2-ctx-L1', ('B_v1', 'D_mixed')),
    ('SigLIP 2 + 微調文字端後 4 層（L2）', VR / 'siglip2-ctx-L2', ('B_v1', 'D_mixed')),
]
NAME = {'A_id': 'A 只用 ID', 'B_v1': 'V1 前文找圖', 'C_v2': 'V2 歷史找相似圖', 'D_mixed': 'D 混合'}
COLS = [(15, 'all', 10), (15, 'all', 100), (15, 'new', 100), (15, 'once', 100),
        (40, 'all', 10), (40, 'all', 100), (40, 'new', 100), (40, 'once', 100)]
HEAD = ('| 版本 | 方法 | 15 R@10 | 15 R@100 | 15 新 R@100 | 15 一次 R@100 '
        '| 40 R@10 | 40 R@100 | 40 新 R@100 | 40 一次 R@100 |\n|' + '---|' * 10)


def load(path):
    return {(int(r['group']), r['method'], r['category'], int(r['K'])): r for r in csv.DictReader(open(path, encoding='utf-8'))}


def cells(s, method, key='recall'):
    return ' | '.join(f"{100 * float(s[(g, method, c, k)][key]):.1f}" for g, c, k in COLS)


def split_table(split):
    found = [(lab, load(d / f'{split}_summary.csv'), ms) for lab, d, ms in VERSIONS if (d / f'{split}_summary.csv').exists()]
    base = found[0][1]
    for lab, s, _ in found:  # same questions and same ID-only method in every version
        assert all(s[(g, 'A_id', c, k)]['recall'] == base[(g, 'A_id', c, k)]['recall'] for g, c, k in COLS), lab
    sig = dict((lab, s) for lab, s, _ in found)['SigLIP 2 so400m']
    for lab, s, ms in found:
        if 'C_v2' not in ms:
            assert all(s[(g, 'C_v2', c, k)]['recall'] == sig[(g, 'C_v2', c, k)]['recall'] for g, c, k in COLS), lab
    n = {g: base[(g, 'A_id', 'all', 100)]['n'] for g in (15, 40)}
    rows = [HEAD, f"| 隨機 | 隨機挑 K 張 | {cells(base, 'A_id', 'random_baseline')} |",
            f"| （不用向量） | {NAME['A_id']} | {cells(base, 'A_id')} |"]
    rows += [f"| {lab} | {NAME[m]} | {cells(s, m)} |" for lab, s, ms in found for m in ms]
    return f"題數：15 號 {n[15]}、40 號 {n[40]}。\n\n" + '\n'.join(rows)


def params_table():
    out = ['| 版本 | N | H | h | v2 | p | 設定檔 |', '|---|---|---|---|---|---|---|']
    for lab, d, _ in VERSIONS:
        f = Path('configs') / ('vec_recall.json' if d == VR else f'vec_recall_{d.name}.json')
        c = json.loads(f.read_text(encoding='utf-8'))
        assert c['tuned_on'] == 'val', f
        out.append(f"| {lab} | {c['N']} | {c['H']} | {c['h']} | {c['v2']} | {c['p']} | `{f.as_posix()}` |")
    return '\n'.join(out)


def pilot_table():
    s = {(r['method'], int(r['group']), r['category']): r for r in csv.DictReader(open('analysis/llm_query/pilot_summary.csv', encoding='utf-8'))}
    methods = list(dict.fromkeys(m for m, _, _ in s))
    cols = [(15, 'new'), (15, 'all'), (40, 'new'), (40, 'all')]
    out = ['| 方法 | 15 新貼圖 | 15 全部 | 40 新貼圖 | 40 全部 |', '|---|---|---|---|---|',
           '| 隨機 100 張 | ' + ' | '.join(f"{100 * float(s[(methods[0], g, c)]['random']):.2f}%" for g, c in cols) + ' |']
    label = {'zero-shot V1': '零樣本 V1（SigLIP 2）', 'L1': '微調 V1（L1）'}
    for m in methods:
        out.append(f'| {label.get(m, m)} | ' + ' | '.join(f"{s[(m, g, c)]['hits']} / {s[(m, g, c)]['n']}（{100 * float(s[(m, g, c)]['recall100']):.2f}%）"
                                            for g, c in cols) + ' |')
    return '\n'.join(out)


PERSONAL = [
    ('MostPop', '群組前 30 天熱門'), ('UserFreq', '使用者完整歷史依次數'), ('A_id', 'A 只用 ID（上一輪）'),
    ('V2', 'V2 歷史找相似圖（上一輪）'), ('D_mixed', 'D 混合（上一輪）'),
    ('A+', 'A+ 完整歷史 + 時間衰減'), ('D_A+', 'D，歷史換成 A+'),
    ('V2-k', 'V2-k 多興趣視覺池'), ('S(alpha=4)', 'S 個人向量偏移前文向量'), ('F(L1,lambda=0.1)', 'F V2-k + 前文分數融合'),
    ('D+', 'D+ 混合（A+、V2-k）'), ('final', '最終：D+ + LightGBM 重排'),
]


def personal_table(split):
    get = pr.test if split == 'test' else pr.val
    sig = load(VR / 'siglip2-so400m-patch14-384' / f'{split}_summary.csv')
    for m in ('A_id', 'D_mixed'):  # the personal round reproduces last round's A and D exactly
        for g in (15, 40):
            for k, mt in ((10, 'R@10'), (100, 'R@100')):
                assert abs(float(sig[(g, m, 'all', k)]['recall']) - float(get(m, g, 'all')[mt])) < 1e-4, (split, m, g, k)
    out = ['| 方法 | ' + ' | '.join(f'{g} {h}' for g in (15, 40) for h in ('R@10', 'R@100', 'NDCG@10', 'MRR', '沒傳過 R@100')) + ' |',
           '|' + '---|' * 11]
    for m, lab in PERSONAL:
        out.append(f'| {lab} | ' + ' | '.join(
            ' | '.join(pr.pct(get(m, g, 'all')[mt]) for mt in pr.MET) + ' | ' + pr.pct(get(m, g, 'new_to_user')['R@100'])
            for g in (15, 40)) + ' |')
    return '\n'.join(out)


def personal_params():
    c = json.loads(Path('configs/personal.json').read_text(encoding='utf-8'))
    s1, s2, s3 = c['stage1'], c['stage2'], c['stage3']
    assert all(x['tuned_on'] == 'val' for x in (s1, s2, s3))
    alpha = Path('analysis/personal/test_run.log').read_text(encoding='utf-8').split('S alpha ')[1].split()[0]
    return '\n'.join([
        '| 方法 | 參數 |', '|---|---|',
        f"| A+ | τ = {s1['tau']} 天 |",
        f"| D_A+ | h = {s1['h']}、v2 = {s1['v2']}、p = {s1['p']} |",
        f"| V2-k | k_max = {s2['k_max']} |",
        f'| S | α = {alpha}（val 上使用者沒傳過的答案 R@100 最高） |',
        f"| F | 前文 {s2['fusion_ctx']}、λ = {s2['fusion_lambda']} |",
        f"| D+ | 歷史 {s2['history']}、視覺 {s2['d_plus_route']}、h = {s2['h']}、v2 = {s2['v2']}、p = {s2['p']} |",
        f"| 最終 | LightGBM lambdarank（{s3['params'].replace('leaves=', '葉子 ').replace(',trees=', '、樹 ')}），訓練題目 {s3['train_split']}（2024-04-01～06-30） |",
    ])


def main(out):
    text = f"""# 全部實驗結果

> 由 `python scripts/results_table.py` 從 `analysis/` 的結果檔產生，不要手改。數字是 Recall@K（%）；第 4 節另有 NDCG@10、MRR。
> 第 1–3 節是**第一層召回**：從整個候選池（15 號 9,178 張、40 號 4,912 張）挑出前 K 張，看答案在不在裡面。
> 「新」= 答案在群組裡第一次出現；「一次」= 以前出現過 1 次。只用 ID 的方法對新貼圖一定是 0。
> 每個版本的參數都只在 val 上調，test 只跑一次。L0、L1、L2 在 val 的 D 只差 0.1 個百分點，照規則只拿最高的 L1 跑 test。

## 0. 實驗設定

### 0.1 所有實驗共用

| 項目 | 設定 |
|---|---|
| 資料 | U-Sticker 的 Game 類 15 號（原神，英文，484 人）和 40 號（Mobile Legends 新加坡群，767 人）。兩群沒有共同使用者，分開評估。資料清單見 [dataset/](dataset/README.md) |
| 切分 | 依時間：train < 2024-07-01 ≤ val < 2024-10-01 ≤ test |
| 一題 | 一次有傳送者的貼圖傳送；答案是 offensive（圖已被資料集移除）的不算。每人每期最多 20 題（seed 0）：val 1,226 / 1,433 題，test 1,214 / 1,311 題 |
| 模型看得到的 | 這則訊息之前的文字訊息（前文），以及這位使用者到當下為止的貼圖紀錄。不看當下及之後的訊息 |
| 候選池 | 該群組在整個資料期間出現過、而且有圖片向量的貼圖：15 號 9,178 張、40 號 4,912 張。池裡含有「題目之後才第一次出現」的貼圖，算是輕微洩漏，報告要說明 |
| 指標 | Recall@K（K = 10、50、100）：答案在前 K 名就算對。答案不在候選池的題目一律算錯，仍算進分母。隨機的 Recall@K = K / 候選池大小 |
| 答案類別 | 新：該題以前群組沒用過；一次：用過 1 次；常見：用過 2 次以上 |
| 調參 | 只在 val：N 選 V1 的 Recall@100 最高者，H 選 V2 的 Recall@100 最高者，h / v2 / p 選 D 的 Recall@100 最高者（都是兩群平均）。搜尋範圍 N ∈ {{3, 5, 10}}、H ∈ {{3, 5, 10, 30}}、h ∈ {{10, 20, 30, 40, 50}}、v2 ∈ {{0, 10, …, 60}}、p ∈ {{0, 5, 10}}。參數固定後 test 只跑一次 |

### 0.2 四種召回方法

| 方法 | 做法 | 參數 |
|---|---|---|
| A 只用 ID | 使用者自己的歷史貼圖（依使用次數）排前面，不足再補群組前 30 天的熱門貼圖 | 無 |
| V1 前文找圖 | 這則訊息之前的 N 則文字訊息（往前最多找 50 則訊息）接起來，經文字編碼器轉成向量，和每張貼圖的圖片向量比相似度 | N：用幾則前文 |
| V2 歷史找相似圖 | 使用者最常用的前 H 張貼圖，各自找圖片最像的貼圖，取最大相似度（不含這 H 張本身） | H：用幾張歷史貼圖 |
| D 混合 | 依序放入：歷史前 h 張、V2 前 v2 張、熱門前 p 張，去重後剩下的名額用 V1 補。K 小於 100 時 h、v2、p 按 K / 100 縮小 | h、v2、p |

### 0.3 各輪實驗

| 輪次 | 實驗 | 改了什麼 | 其他固定不變的 |
|---|---|---|---|
| 1 | 圖片向量召回、換模型 | 圖片和文字編碼器：CLIP ViT-L/14（fp16，768 維）、SigLIP 2 so400m-patch14-384（fp16，1152 維）、Qwen3-VL-Embedding-2B（2048 維）。動態貼圖（gif / webm）預設取中間一幀；Qwen 另跑一版取 8 幀當影片輸入。透明背景一律合成白底。13,851 張貼圖的向量各算一次，不訓練 | 題目、候選池、方法、搜尋範圍 |
| 2 | 對比學習微調 V1 | 只換 V1 的文字端，圖片向量沿用 SigLIP 2（所以 A、V2 和第 1 輪 SigLIP 2 完全相同）。前文先清理：去掉佔位文字、只有匿名標記的訊息、`/` 指令、8 個機器人或廣告帳號 | 同上，加上 SigLIP 2 的圖片向量 |
| 3 | LLM 產生檢索文字（試驗） | 用 LLM 讀前文、寫出 5 個「接下來可能的貼圖」描述，再用 SigLIP 2 文字端拿描述找圖 | SigLIP 2 的圖片向量、候選池 |
| 4 | 個人化召回與排序 | 使用者完整歷史 + 時間衰減（A+）、個人歷史分群找相似圖（V2-k）、個人向量偏移前文（S）、分數融合（F）、新的混合清單（D+）、LightGBM 第二層排序；指標加上 NDCG@10、MRR | 題目、候選池、SigLIP 2 圖片向量 |

**第 2 輪的三個版本**（訓練資料：train 期 47,285 筆「前文 → 貼圖」配對，15 號 33,239、40 號 14,046）：

| 版本 | 訓練什麼 | 設定 |
|---|---|---|
| L0 | 不訓練，只清理前文（對照組） | — |
| L1 | SigLIP 2 文字編碼器鎖住，只訓練一層殘差投影 | batch 256、學習率 1e-3。val 從 N ∈ {{3, 5, 10}} × 每張貼圖配對上限 ∈ {{不設, 20}} 選出 N = 5、不設上限；第 3 個 epoch 最好 |
| L2 | 解凍文字編碼器最後 4 層 + 投影 | batch 64、投影學習率 1e-3、文字端 1e-5，沿用 N = 5、不設上限；第 1 個 epoch 最好，第 3 個 epoch 提早停止 |

共同：InfoNCE 損失，負例是該群組 train 期出現過的全部貼圖（15 號 6,614 張、40 號 3,558 張），溫度可學；最多 10 個 epoch，val 連續 2 個 epoch 沒進步就停，seed 0；epoch 依 val 上 V1 的 Recall@100 挑。三個版本都進 D 重新調參，test 只跑 val 上 D 最高的版本。另外有一條判斷規則：微調後 V1 對新貼圖的 val Recall@100 要在兩群都 ≥ 隨機的 3 倍，才放進第一層；L1、L2 都沒有通過（1.1–1.4 倍）。

**第 3 輪的設定：**

| 項目 | 設定 |
|---|---|
| 題目 | val 題目中每群再隨機抽 300 題（`random.Random(0)`），共 600 題；新貼圖 126 / 85 題 |
| LLM | Qwen3-4B-Instruct-2507，bf16，不抽樣（greedy）解碼，每批 16 題 |
| 輸入 | 群組簡介 + 前 10 則清理後的文字訊息 |
| 提示詞 | p1：描述 5 張貼圖的畫面；p2：先判斷反應（情緒、意圖），再寫 5 個通用的畫面描述；p3：寫 5 個貼圖想表達的短句（1–4 個字），套上模板 `a reaction sticker meaning "…"`。全文見 [試驗報告](reports/llm_query_pilot.md) |
| 檢索 | 5 個描述各自經 SigLIP 2 文字端轉向量；max = 每張貼圖取 5 個相似度的最大值，mean = 先把 5 個向量平均再比 |
| 格式解析失敗 | 改用前 10 則清理後的前文直接檢索（p1 9 題、p2 0 題、p3 1 題） |
| 比較對象 | 同樣 600 題上的零樣本 V1（SigLIP 2）和微調 V1（L1） |

### 0.4 各版本在 val 調出的參數

{params_table()}

## 1. test（主要結果）

{split_table('test')}

## 2. val（調參用，含沒進 test 的版本）

{split_table('val')}

## 3. LLM 產生檢索文字（val 抽 600 題，Recall@100，命中 / 題數）

Qwen3-4B 讀前 10 則清理後的前文，寫 5 個貼圖描述，用 SigLIP 2 文字端找圖；p1–p3 是三版提示詞，max / mean 是 5 個描述的分數取最大或取平均向量。
最後兩列是同樣 600 題上的 V1，用來比較。這輪只做試驗，沒有跑 test。

{pilot_table()}

## 4. 個人化召回與排序（第 4 輪，數字 %）

「沒傳過」= 答案是使用者出題前沒傳過的貼圖（15 號 test 663 題、40 號 599 題；val 571 / 630 題）。
混合清單（D、D_A+、D+）的 R@10 用 K = 10 的名額另外產生。最終方法只重排 D+ 的前 100 名，R@10 是重排後的前 10 名，R@100 和 D+ 相同。
V2-k、F 排除使用者傳過的貼圖，只負責找新貼圖，所以全部題目的分數很低。信賴區間、切片和案例見 [個人化結果](docs/dm3_personal_result.md)。

### 4.1 參數（只在 val 上調）

{personal_params()}

### 4.2 test

{personal_table('test')}

### 4.3 val

{personal_table('val')}

詳細分析見 [向量召回結果](docs/dm3_vector_recall_result.md)、[對比學習結果](docs/dm3_ctx_contrastive_result.md)、[LLM 試驗報告](reports/llm_query_pilot.md)、[個人化結果](docs/dm3_personal_result.md)。
"""
    Path(out).write_text(text, encoding='utf-8')
    print('wrote', out)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'RESULTS.md')
