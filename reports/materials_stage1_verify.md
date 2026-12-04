# 論文補充材料 階段 1 驗收報告（第 2 輪）

> 驗收者：獨立 agent（2026-12-04，系統時間約 04:45）。沒有執行 `materials.py`、`personal_test.py` 或任何訓練，沒有改動任何既有檔案。
> 重算腳本：`C:\Users\USER\AppData\Local\Temp\claude\fe14cbff555e6f57\d373308c-18f8-473c-b611-205a919fdee1\scratchpad\v_s1.py`（1-1、1-2、1-4）、`C:\Users\USER\AppData\Local\Temp\claude\fe14cbff555e6f57\d373308c-18f8-473c-b611-205a919fdee1\scratchpad\v_s1_raw.py`（1-3）。
> 第 1 輪報告 `reports/materials_stage1_verify_round1_FAIL.md` 是在自己的檢查做完之後才讀的，只用來確認它列的問題已經修好。

## 結果

| 標準 | 結果 | 證據 |
|---|---|---|
| C-1 | PASS | 本輪輸出的時間：`feature_importance.csv` 04:31:05，`errors_{val,test}.csv`、`reports/materials/errors.md`、`data/materials/*` 04:39:08。既有檔案都更早：`configs/personal.json` 00:28:40，`models/rerank/reranker.pkl` 00:28:33，`analysis/personal/` 24 個檔案最晚 00:50:35，`embeddings/*` 最晚 11/30 15:44。`analysis/personal/test_run.log` 只有一份（00:50:35），裡面也只有一行 `test run started`。其他同名的 log 在 `analysis/vector_recall/` 和 repo 副本裡，是前幾輪留下的 |
| C-2 | PASS | 在 `analysis/ configs/ models/ embeddings/ reports/ scripts/ data/ctx_pairs data/personal data/materials` 和根目錄找 01:32 之後改過的檔案（排除 `__pycache__`），結果是：`analysis/materials/` 3 個、`reports/materials/errors.md`、`data/materials/` 2 個、`scripts/vec/materials.py`（新檔）、`scripts/vec/rerank.py`、`dm3_materials_{plan,acceptance,checklist}.md`、`reports/materials_stage1_verify_round1_FAIL.md`，都在准許範圍內。`rerank.py` 和 repo 副本（01:12:48）比對，只差 `dplus(split, cfg, keep=None)` 和 `features(split, keep=None)`。`keep=None` 時 `mask=None`，`v1t = d['v1_top'][k]` 和原本相同，`if mask is not None` 那一段跳過，傳給 `mixed_list` 的參數也和原本相同，所以程式路徑不變。`data/u-sticker` 目錄的時間是 11/30，沒有逐檔掃（見備註） |
| 1-1 | PASS | 自己載入 `reranker.pkl`：name 是 `(c) lightgbm`，params 是 `leaves=15,trees=100`，100 棵樹，`features == rerank.NAMES`（24 個）。用 `feature_importance()` 算一次，再從 `dump_model()` 逐節點加總 split_gain 和分裂次數算一次，兩種結果相同。csv 24 列的 feature、group、gain、gain_share、split 都對，0 列不符。群組那 5 列的 gain、split、share 也都對。總 gain 132081.6164，csv 24 列加總 132081.6165，差異只來自 4 位四捨五入。5 個群組的 share 加總 1.0。特徵依 gain 由大到小排列 |
| 1-2 | PASS | 用自己的程式重算。test 讀 `test_ranks_final.csv`：命中看 `final_r10 ≤ 10`，候選看 `D+_r100 ≤ 100`。val 讀 `rerank_val_ranks.csv` 再接上 `rerank_meta_val.json`，答案在 `cands` 裡的條件和 `r100_dplus ≤ 100` 完全一致，位置也相同。不在候選的題 `r_rerank` = 1e9，共 1054 題。val 依群組算出的 R@10（15：0.4927，40：0.5345）和 `rerank_val.csv` 裡 `(c) lightgbm`、`leaves=15,trees=100`、all 那兩列相同，可以確認 val 用的是選定的模型。五類互斥，加總等於題數；四個活躍區間加起來等於 all；活躍區間也和 `test_ranks_final.csv` 的 `bucket` 欄一致。`errors_val.csv` 和 `errors_test.csv` 各 10 列，題數和各類次數**差距 0 題**，4 位的 share 也全部相同 |
| 1-3 | PASS | 每個 split 抽 10 題，每類各抽 2 題（seed 20261204，共 20 題）。從 `data/u-sticker/raw/{15,40}.json` 用 (datetime, from_id, sticker, message_id) 排序，只取題目之前的事件重算：答案、出題時間、使用者、`hist_{split}.jsonl` 的歷史序列、`prior_sends`、`new_to_user`、`category`（群組出題前出現 0／1／≥2 次）、答案出題前被這個使用者用過的次數、距上次使用的天數，都和存檔（`test_ranks_final.csv`／`rerank_meta_val.json`／`data/materials/errors_*_questions.csv`）一致，20 題 0 題不符。如果改用整段資料，很多題的數字會變。例如 test 40 `a239028c5a`：出題前使用者沒用過答案，整段資料卻有 3 次，`new_to_user` 會從 1 變成 0；test 15 `ba66137545`：群組出題前 129 次，整段 168 次。可見存檔用的確實是出題前的紀錄 |
| 1-4 | PASS | `errors.md` 的兩張表都核對過：20 個題數、100 格次數、100 格百分比（從次數直接算，只四捨五入一次到 1 位）都和重算相同，0 格不符。細節段落全部相符：val 15 是 11–20／21–50／51–100 = 55／45／11，val 40 是 59／45／20，test 15 是 63／21／13，test 40 是 61／27／14。「只傳過 1 次」的題數：val 15 是 3（共 9 題），test 15 是 3（共 11 題），test 40 是 1（共 2 題）。從使用者上一次傳這張到出題時間 `t` 的天數中位數：val 15 是 170.6 → 171（9 題），test 15 是 197.9 → 198（11 題），test 40 是 241.7 → 242（2 題）。val 40 沒有這類題目，報告寫成完整的一句「沒有……的題目。」，沒有只剩一半的句子 |

## 發現的問題

沒有會造成 FAIL 的問題。第 1 輪的問題都已修正：

1. 5 格百分比多了一次四捨五入：已改成從次數直接算。val 15 all 現在是 `111（9.1%）`；val 40 all 是 `766（53.5%）` 和 `124（8.7%）`；test 15 0-4 是 `47（16.8%）`；test 40 all 是 `2（0.2%）`。
2. `rerank.py` 改了既有模組：計畫現在已經把這項改動列為准許。本輪也確認 `keep=None` 時程式路徑不變。
3. val 40 那句話以分號結尾、後面沒有內容：已改成「沒有『使用者傳過卻不在候選』的題目。」
4. 天數中位數原本量到使用者最後一次發送：現在量到出題時間 `t`，括號裡也寫了題數。

## 備註（不影響判定）

- `errors.md` 第 5 行寫「同一秒用 message 順序」，但實際的排序鍵是 (datetime, from_id, sticker, message_id)，同一秒內先比 from_id，再比 sticker，最後才比 message_id。建議改成「同一秒依 (from_id, sticker, message_id) 排序，和評估相同」，或直接寫「和評估相同的事件順序」。
- 表裡的「活躍程度」是使用者出題前傳過幾次（`prior_sends`），分成 0-4／5-19／20-99／100+。`errors.md` 沒有寫出這個定義，寫論文時要補上。
- test 40 的 242 天只是 2 題的中位數，val 15 是 9 題，test 15 是 11 題。論文引用時要附上題數。
- `feature_importance.csv` 在 04:31 產生，之後 `materials.py` 改過，但重算結果和 csv 完全相同，所以不受影響。
- repo 副本的 `.git` 在 04:21（commit「Update README and PROGRESS for the personalization round」）和 04:29–04:30（config、FETCH_HEAD）有變動，屬於 git 操作，不是本輪的輸出。工作樹裡的檔案最晚是 04:21 的 README/PROGRESS，在本輪開始（04:28）之前。
- 沒有逐檔掃 `data/u-sticker`（影像很多，掃描逾時後停止）。這個目錄本身 11/30 之後沒有變動，本輪的程式也不寫到那裡。
