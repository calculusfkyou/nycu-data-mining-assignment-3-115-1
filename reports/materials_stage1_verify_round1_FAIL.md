# 論文補充材料 階段 1 驗收報告

> 驗收者：獨立 agent（2026-12-04）。沒有執行 `materials.py`、`personal_test.py` 或任何訓練，也沒有改動任何既有檔案。
> 重算腳本放在暫存區：`v1.py`（1-1、1-2、1-4）、`v2.py`（百分比逐格比對）、`v3.py`（1-3 原始資料核對），位置是 `C:\Users\USER\AppData\Local\Temp\claude\fe14cbff555e6f57\d373308c-18f8-473c-b611-205a919fdee1\scratchpad\`。

## 結果

| 標準 | 結果 | 證據 |
|---|---|---|
| C-1 | PASS | 系統時鐘驗收時約 04:35（不是任務說明寫的 09:00 之後），本輪輸出 `analysis/materials/*`、`reports/materials/errors.md`、`data/materials/*` 都在 04:31:05–04:31:23 產生。既有檔案都比這更早：`configs/personal.json` 00:28:40、`models/rerank/reranker.pkl` 00:28:33、`analysis/personal/` 24 個檔案最新 00:50:35、`embeddings/*` 最新 11/30 15:44。`analysis/personal/test_run.log` 只有一份（00:50:35）；其他同名檔在 `analysis/vector_recall/` 和 repo 副本裡，屬於前幾輪 |
| C-2 | PASS（附註） | 01:00 之後修改的檔案（不含 `.venv`、`__pycache__`、`data/u-sticker`）：輸出只在 `analysis/materials/`、`reports/materials/`、`data/materials/`。其他：`dm3_materials_*.md`、`scripts/vec/materials.py`（准許）；`reports/personal_stage4_verify*.md`、`scripts/results_table.py`、repo 副本（01:03–01:31，上一輪）；repo 的 `README.md`/`PROGRESS.md` 04:21，git 最後一筆 commit 04:21:53「Update README and PROGRESS for the personalization round」，屬上一輪收尾。**但 `scripts/vec/rerank.py` 在 04:34:53 被修改**（在階段 1 輸出之後、驗收進行中），見「發現的問題」第 2 點 |
| 1-1 | PASS | 自己載入 `reranker.pkl`（`(c) lightgbm`、`leaves=15,trees=100`、100 棵樹，`features == rerank.NAMES`）。24 個特徵的 gain、split、gain_share、群組都和 `feature_importance.csv` 相同（0 筆不符）。另外從 `dump_model()` 逐節點加總 split_gain 和分裂次數，結果和 `feature_importance()` 一致。總 gain 132081.6164 = csv 24 列加總 132081.6165 = 5 個群組加總 132081.6164（差異只來自四捨五入）；split 總數 1400。群組加總（id 51685.341 / 563、group 4815.0344 / 282、visual 5801.2111 / 312、ctx 477.6314 / 49、other 69302.3985 / 194）正確 |
| 1-2 | PASS | 自己寫的程式從存檔重算。val：`rerank_val_ranks.csv` 的 `r_rerank` 依群組算出的 R@10 / R@100（15：0.4927 / 0.5832；40：0.5345 / 0.6211；new_to_user 0.0508 / 0.0302）和 `rerank_val.csv` 的 `(c) lightgbm`、`leaves=15,trees=100` 完全相同，確認就是選定模型。val 2659 題、test 2525 題，五類互斥，加總等於題數，四個活躍區間加起來等於 all。`errors_val.csv`、`errors_test.csv` 各 10 列，題數差距 **0 題**，share 欄也相同；逐題 kind 和 `data/materials/errors_*_questions.csv` 0 題不同。所有「在 D+ 前 100」的判定和 `D+_r100`/`r100_dplus` 一致；活躍區間和 `test_ranks_final.csv` 的 `bucket` 欄一致 |
| 1-3 | PASS | 從 `data/u-sticker/raw/{15,40}.json` 用 (datetime, from_id, sticker, message_id) 排事件，對**全部** 5184 題（不只抽樣）重算：答案、使用者、時間、`new_to_user`、`category`（出題前群組次數 0/1/≥2）、`prior_sends`、`hist_{split}.jsonl` 的歷史序列都和存檔相同，0 題不符；歷史時間都不晚於出題時間。抽 20 題（seed 0，val、test 各 10）逐題列在下方。若改用整段資料，每一題的群組次數都會不同，262（val）/ 237（test）題的「群組第一次出現」判定會改變，可見存檔用的確實是出題前的紀錄 |
| 1-4 | **FAIL** | 表格 100 個次數、20 個題數、細節的 11–20 / 21–50 / 51–100、只傳過 1 次、天數中位數（146 / 194 / 241）都和重算相同。**有 5 格百分比差 0.1 個百分點**（先把比例四捨五入到 4 位、再轉成 1 位百分比，兩次四捨五入造成），見下 |

### 1-3 抽樣明細（存檔值 = 原始資料出題前重算值，全部一致）

| split | 群組 | message_id 前 10 碼 | 出題時間 | category | new_to_user | prior_sends | 答案出題前被該使用者用過 | 群組出題前 / 整段次數 |
|---|---|---|---|---|---|---|---|---|
| val | 40 | 14b33b6677 | 2024-09-15 | common | 0 | 232 | 5 | 12 / 29 |
| val | 40 | 2d400ca99e | 2024-07-27 | once | 0 | 27 | 1 | 1 / 3 |
| val | 15 | 44e39f1ba2 | 2024-07-01 | new | 1 | 66 | 0 | 0 / 1 |
| val | 15 | ba26a5c513 | 2024-09-01 | common | 0 | 60 | 6 | 8 / 27 |
| val | 40 | 86a0459bfe | 2024-07-19 | common | 1 | 2 | 0 | 26 / 31 |
| val | 40 | 49c02d16cd | 2024-08-26 | common | 0 | 234 | 4 | 10 / 18 |
| val | 40 | b664080e47 | 2024-07-15 | new | 1 | 158 | 0 | 0 / 2 |
| val | 40 | 3a510fed79 | 2024-08-09 | common | 0 | 593 | 10 | 11 / 22 |
| val | 40 | e8528eaaef | 2024-09-03 | new | 1 | 53 | 0 | 0 / 1 |
| val | 40 | a5e66cca8c | 2024-07-22 | new | 1 | 1376 | 0 | 0 / 1 |
| test | 40 | edb36d7e42 | 2024-12-09 | common | 0 | 18 | 6 | 6 / 13 |
| test | 15 | 1489c2f72a | 2024-12-06 | common | 0 | 7 | 3 | 33 / 38 |
| test | 40 | e24477be67 | 2024-10-19 | common | 1 | 36 | 0 | 29 / 50 |
| test | 15 | c4f8f3ac9c | 2024-12-17 | common | 0 | 196 | 13 | 68 / 85 |
| test | 15 | 9ba7a46406 | 2025-01-05 | new | 1 | 0 | 0 | 0 / 1 |
| test | 15 | 25df5e1066 | 2024-11-20 | common | 0 | 56 | 8 | 36 / 42 |
| test | 15 | f4c3f89f17 | 2024-10-19 | new | 1 | 67 | 0 | 0 / 1 |
| test | 15 | 4b69a4842f | 2024-12-19 | common | 1 | 3 | 0 | 340 / 350 |
| test | 40 | dac7198d4c | 2024-10-22 | new | 1 | 2 | 0 | 0 / 1 |
| test | 40 | 7204493865 | 2024-12-22 | new | 1 | 5 | 0 | 0 / 2 |

## 發現的問題

1. **`reports/materials/errors.md` 有 5 格百分比錯 0.1 個百分點**（1-4 FAIL 的原因）。`materials.py errors()` 用 `pct(r[k + '_share'])`，share 已先四捨五入到 4 位，再取 1 位百分比就變成兩次四捨五入。改成 `pct(r[k] / r['n'])` 重跑即可，次數都不用改。

   | 段落 | 列 | 欄 | 錯誤文字 | 正確值 |
   |---|---|---|---|---|
   | val | 15 all | 在候選裡，排 11–100 | `111（9.0%）` | 111/1226 = 9.054% → `111（9.1%）` |
   | val | 40 all | 前 10 名命中 | `766（53.4%）` | 766/1433 = 53.454% → `766（53.5%）` |
   | val | 40 all | 在候選裡，排 11–100 | `124（8.6%）` | 124/1433 = 8.653% → `124（8.7%）` |
   | test | 15 0-4 | 不在候選：使用者沒傳過、群組出現過 | `47（16.9%）` | 47/279 = 16.846% → `47（16.8%）` |
   | test | 40 all | 不在候選：使用者傳過 | `2（0.1%）` | 2/1311 = 0.153% → `2（0.2%）` |

   `errors_{val,test}.csv` 的 4 位 share 本身沒有錯。

2. **`scripts/vec/rerank.py` 在階段 1 輸出之後被修改（04:34:53）**。和 repo 副本（01:12:48）比對，只多了 `dplus(split, cfg, keep=None)`、`features(split, keep=None)` 的 `keep` 參數，供 M6 候選池檢查使用。`keep=None` 時走原本的路徑，`Lgb`/`LogReg` 類別沒變，所以不影響階段 1 的數字，也不影響 pickle 載入。不過計畫寫「程式放 `scripts/vec/materials.py`」，改動既有模組超出這個範圍。建議在階段 3 驗收時確認 `keep=None` 下重算的 val 特徵和 `rerank_feats_val.npz` 相同（3-5 也會順帶檢查），並在階段 4 同步 repo 時一併記錄。`materials.py` 也在 04:33:52 改過（加了 cost/pipeline 等），但 `importance`、`errors`、`question_rows`、`kind`、`pct` 的內容和產生輸出時一樣。

3. （文字小問題）`errors.md` val 細節「40 號」那句以「答案以前只傳過 1 次的有 0 題；」結尾，分號後面沒有內容（沒有可算的天數）。建議改成句號，或寫「無此類題目」。

## 備註（不影響判定）

- **分類定義大致合理。** 先看排名（命中 → 候選內 11–100），沒進候選的再依答案的性質分三類。這樣每題只歸一類，「候選內但排錯」和「根本沒召回」分得開，適合 §8.2 說明「第一個要改的是召回還是排序」。數字顯示主要瓶頸是群組第一次出現的貼圖（val 15：33.7%，test 15：39.2%），其次是群組出現過但使用者沒用過，使用者自己用過卻沒召回的極少（≤ 0.9%）。論文可以直接寫這個結論。
- **「群組第一次出現」的詮釋要小心。** 目前候選池含整段資料的貼圖（M6 要檢查的洩漏），所以這類答案理論上仍可能被 V1/V2-k 召回；它在表裡是「沒進候選」的子類，不代表「不可能答對」。建議文中寫成「答案在群組中首次出現，且未被候選召回」，並引用 M6 的結果說明在嚴格候選池下這些題目本來就答不到。
- **天數中位數的基準點。** 目前量的是「答案最後一次被這個使用者傳」到「使用者出題前最後一次傳任何貼圖」，報告裡也有寫明。若改量到出題時間，val 15 是 171 天（現為 146），test 15 是 198（194），test 40 是 242（241）。量到出題時間比較直觀；若保留現在的定義，論文要照樣寫清楚。另外這三個中位數分別只基於 9、11、2 題，test 40 的「241 天」只是 2 題的中位數，論文應附上題數。
- 「排 11–100」用最終排名，「在候選裡」用 D+ 前 100，兩者逐題一致（重排只在 D+ 100 張內換順序），定義沒有矛盾。

未檢查：沒有重新跑 LightGBM 預測（1-1 只要求重要度）。也沒有逐一審查 `materials.py` 新增的 cost/pipeline 等程式，那些屬於後續階段。
