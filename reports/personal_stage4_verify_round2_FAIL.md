# 個人化召回與排序：階段 4 獨立驗收（第 2 輪）

> 驗收日期 2026-12-04。依據 [驗收標準](../dm3_personal_acceptance.md) 4-1～4-6、[執行計畫](../dm3_personal_plan.md) 階段 4、[確認清單](../dm3_personal_checklist.md)。
> 沒有重跑 `personal_test.py`、`personal.py`、`rerank.py`，沒有重新訓練。只載入 `models/rerank/reranker.pkl` 對存好的 test 特徵做預測。`personal_report.py`、`results_table.py` 只輸出到 scratchpad。
> 檢查程式都在 scratchpad（`v43.py`、`boot2.py`、`ties.py`、`prose.py`、`cases.py`、`res4.py`），沒有改動任何既有檔案。第 1 輪報告是在自己的檢查全部做完之後才讀的，只用來確認它列的問題有沒有修好。

## 結果

| # | 結果 | 證據 |
|---|---|---|
| 4-1 | PASS | `configs/personal.json` 修改時間 00:28:40.313，`reranker.pkl` 00:28:33.012，都早於 log 記錄的開始時間 00:39:33（`test_run.log` 本身 00:50:35.719）。log 裡的 config 解析後和 `configs/personal.json` 完全相同。模型檔是 `(c) lightgbm`、`leaves=15,trees=100`，特徵名單等於 `rr.NAMES`。新方法的 test 結果只有一份：`test_ranks_final.csv`、`test_summary.csv`、`test_bootstrap.csv`、`test_cost.csv`，時間都是 00:50:35。`rerank_feats_test.npz`、`rerank_meta_test.json` 是 00:50:28，L1 前文向量 test 檔是 00:44 和 00:45，都在這次執行之內。`baselines_test.csv`、`test_ranks_g{15,40}.csv` 是 12-03 23:13 階段 0 的舊方法補算，不算第二次 test。`personal_test.py` 的行為：log 存在就拒絕執行；從 config 讀參數，assert 模型名稱、參數、特徵和 config 一致；S 的 α 從 `val_visual.csv` 選（S\|4 = 0.1375，S\|2 = 0.13735）；沒有讀 test 結果來調任何東西。`analysis/personal_stage4_test.log` 只記錄了一次執行（2,525 題，候選含答案 0.5592）。 |
| 4-2 | **FAIL**（表格全對；文字有 3 處錯誤、1 處說法不精確，見「發現的問題」） | `personal_report.py` 重跑到 scratchpad 後，輸出和 `reports/personal_tables.md` 逐 byte 相同。輸出的 92 行表格每一行都原樣出現在 `dm3_personal_result.md`。反過來，結果報告裡不是腳本產生的表格只有第 1 節的結論表和第 5 節的案例表。選列正確，每次選列都有唯一性 assert：val_A+ 取 τ=7、h=100、v2=60、p=10；val_visual 取 `V2-k\|3`、`S\|4`、`F\|L1\|0.1\|3`；val_Dplus 取 `D+`；rerank_val 取 `(c) lightgbm` / `leaves=15,trees=100`。用 `test_ranks_final.csv` 自己重算 `test_summary.csv` 全部 364 列（Random 除外）：題數 0 處不同，指標最大差 5e-5（csv 四捨五入到 4 位）。活躍程度分組依 `prior_sends` 重算，0 處不同。文字裡的數字逐一用未四捨五入的 csv 值重算，例如：A+−A R@10 為 9.80 / 13.35；D_mixed→D_A+ 的 R@100 兩群平均 50.58→55.08；第 3 節輕度使用者 final−A 為 7.89 / 6.52；val NDCG@10 0.3519→0.3652；val 40 號沒傳過的答案 R@10 3.81→3.02、NDCG@10 1.42→1.26、MRR 0.85→1.16；D+ 前 100 名含答案的比例 test 1412/2525 = 55.92%、val 1605/2659 = 60.36%、rtrain 1637/2791 = 58.65%，分別對應報告的 55.9 / 60.4 / 58.7。以上都對，只有下面列出的幾處有錯。 |
| 4-3 | PASS | 用 `random.Random(20261204)` 抽 100 題。答案在 `final_top10` 的位置和 `final_r10` 0 題不一致，全部 2,525 題也是 0 題。各群全部題目重算的 final/all：15 號 R@10 0.4217、R@100 0.5016、NDCG@10 0.2834、MRR 0.2441；40 號 0.5347、0.6125、0.3865、0.3432。和 `test_summary.csv` 的最大差是 4.7e-5，小於 0.001。另外載入 `reranker.pkl`，對 `rerank_feats_test.npz` 做預測（只預測）。同分時名次用「嚴格大於的個數 + 1」計算（和 `ranks_from_scores` 相同），2,525 題的名次和 csv 完全相同。同分問題見備註 1。 |
| 4-4 | PASS | 自己寫程式重跑 96 列（2 群 × 6 組比較 × 2 類別 × 4 指標；以使用者為單位、配對、1,000 次；R@10、NDCG@10 用 r10，R@100、MRR 用 r100；差距 = 抽到的使用者差距總和 ÷ 題數總和）。用 `np.random.default_rng(0)`：CI 端點和 csv 最大差 0.005 個百分點（四捨五入），點估計最大差 5e-5，顯著標記 0 處不同。用另一個亂數來源 `np.random.RandomState(0)`：最大差 0.545 個百分點（15 號 final vs A_id / new_to_user / R@100：[4.09, 11.76] 對 csv [4.05, 12.30]）。這一列信賴區間很寬，而 `default_rng` 換 seed 1～20 時，同一份資料的端點最大也會差 0.63 個百分點，所以這是 1,000 次重抽本身的隨機誤差，不是演算法不同。依規定的 seed 0 判 PASS。每群使用者數：15 號 135 人，40 號 226 人。 |
| 4-5 | PASS | 照 `personal_cases.py` 的條件重算，符合條件的題數是 119、173、22、14、29、32，和案例檔相同。6 題的時間在 2024-10-09～2025-01-05 之間，都 ≥ 2024-10-01。答案、類別、使用者有沒有傳過、出題前傳過幾次、7 個方法的名次都和 `test_ranks_final.csv` 一致。6 題全部回 `data/u-sticker/raw/{15,40}.json` 檢查（用 `EXT` 過濾貼圖，只看出題前的紀錄）：message_id、時間、使用者、答案都相符。出題前傳過幾次是 9 / 166 / 75 / 794 / 165 / 6；答案在群組出現過的次數 1 / 3 / 3 / 31 / 0 / 0，對應類別 once / common / common / common / new / new；答案在使用者次數排行的名次是 9 / 31 / 8 / 7，和 A_id 名次相同。6 張圖都用 Read 看過。每張圖依序是：加紅框的答案、使用者最近 5 張、最終方法前 5 名。helped_g15 和 helped_g40 的答案就是最近 5 張的第 1 張，在前 5 名中分別排第 1 和第 2，都有紅框，符合最終名次 1 / 2。hurt_g15 和 hurt_g40 的答案不在最近 5 張，也不在前 5 名。hurt_g15 的前 5 名有 4 張是最近剛用過的貼圖，符合案例說明「排序模型把最近剛用過的貼圖排到前面」。differs_g15 的答案是漫畫風格的男性角色，最近 5 張裡有 3 張是同一部漫畫的角色，符合「風格相同」的說明。第 5 節案例表 6 列的題目 ID、類別、次數、A→A+→D+→最終名次，以及 V2→V2-k→D+→最終名次，都和案例檔一致。說明欄「最近剛傳過」「不在最近 5 張」「只傳過 6 次」也都和原始資料相符。 |
| 4-6 | PASS（數字）。第 4 節的說明文字有一處錯誤，見問題 1 | 在 repo 根目錄執行 `../.venv/Scripts/python scripts/results_table.py <scratchpad>/RESULTS_check.md`，和 `RESULTS.md` 的 diff 為空。第 4 節 4.2 test 和 4.3 val 各 12 列 × 10 格，共 240 格，和 csv 0 處不同。4.1 參數表和 `configs/personal.json` 以及 log 裡的 `S alpha 4` 一致。repo 的 `analysis/personal/` 有 24 個檔，和 work3 的逐 byte 相同，兩邊都沒有多出或缺少的檔。 |

## 發現的問題

1. **說最終方法的 R@10 來自 K = 10 清單，這是錯的**
   - `dm3_personal_result.md` 第 2 節（repo 的 `docs/dm3_personal_result.md` 同一處）寫：「只有混合清單（D_mixed、D_A+、D+、final）的 R@10 是另外用 K = 10 的名額產生的清單」。
   - `RESULTS.md` 第 4 節（由 `scripts/results_table.py` 的固定文字產生）寫：「混合清單（D、D_A+、D+、最終）的 R@10 用 K = 10 的名額另外產生。」
   - 實際上 final 的 R@10 是重排後的 D+ 前 100 名取前 10 名。`personal_test.py` 寫的是 `R['final'] = (rnk, rnk)`，`test_ranks_final.csv` 2,525 題的 `final_r10` 也全部等於 `final_r100`。真正另外用 K = 10 產生的只有 D_mixed、D_A+、D+；例如 D+ 有 255 題 r10 ≠ r100。
   - 應改成：「D_mixed、D_A+、D+ 的 R@10 另外用 K = 10 的名額產生；final 的 R@10 是重排後 D+ 前 100 名的前 10 名。」第 2 節和 `results_table.py` 兩處都要改，改完要重新產生 `RESULTS.md`。
2. **S 的定義寫錯**
   - `dm3_personal_result.md` 第 2 節寫：「S(alpha=4)：q = normalize(normalize(前文向量) + 4 × 最大那群的中心)」。
   - 程式（`personal.py` 的 `visual_routes`）用的是 `c1 = kmeans(X, w, 1)[0]`，也就是所有歷史貼圖加權後的**單一中心（k = 1）**。計畫第 3 節的定義也是「個人平均向量 = V2-k 在 k = 1 時的中心」。
   - 應改成：「4 × 個人平均向量（k = 1 的加權中心）」。
3. **數字錯誤：F 在 test 的增益**
   - 第 1 節 Q3 寫「test 多 0.4 / 0.7 個百分點」。
   - 15 號使用者沒傳過的答案，F 命中 91 / 663 題、V2-k 命中 88 / 663 題，差距是 3 / 663 = **0.45** 個百分點，四捨五入到一位小數是 **0.5**。報告的 0.4 是用四捨五入後的 13.7 − 13.3 算出來的，和第 1 輪問題 1 是同一種錯。40 號是 0.66，寫 0.7 正確。
   - 應改成「0.5 / 0.7」，或寫「0.45 / 0.67」。
4. **說法不精確：「最明顯的是 15 號的重度使用者」**
   - 第 1 節 Q2 寫：「最明顯的是 15 號的重度使用者：傳過 20–99 次的人 4.7% → 11.6%，100 次以上 6.9% → 12.9%。」
   - 從未四捨五入的值算，進步最多的是 **40 號傳過 20–99 次的人：10.71% → 19.29%，+8.58 個百分點**。15 號兩組分別是 +6.98 和 +6.03。只有用倍數看，15 號 20–99 組（約 2.5 倍）才是最大。
   - 建議改成：「最明顯的是傳過 20–99 次的人（15 號 4.7% → 11.6%、40 號 10.7% → 19.3%），15 號 100 次以上也從 6.9% 升到 12.9%。」

### 第 1 輪問題的修正情況（讀第 1 輪報告確認）

| 第 1 輪問題 | 現況 |
|---|---|
| 1. 第 3 節「7.9 / 6.6」 | 已改成 7.9 / 6.5，正確（7.89 / 6.52） |
| 2. 限制第 2 點「還變差」不精確 | 已改成「R@10（3.8% → 3.0%）和 NDCG@10 還變差（MRR 變好）」，正確 |
| 3. 案例 `4475b265222a` 寫「輕度使用者」 | 已改成「只傳過 6 次的使用者」，正確 |
| 4. repo 的 checklist 沒同步 | 已同步，和 work3 版逐行相同 |

## 備註

1. **同分算法的註解寫反了**
   - `rerank.ranks_from_scores` 和 `recall_vec.rank_of` 的註解都寫「同分算悲觀」，但實作 `(s > s_ans).sum() + 1` 會把答案排在同分候選的**最前面**，其實是樂觀算法。第 1 輪報告沿用了「悲觀」的說法。
   - test 有 33 題的答案和其他候選同分。如果改成真正的悲觀算法（`(s >= s_ans).sum()`），15 號 final 的 R@10 會從 0.4217 變成 0.4209（報告上 42.2 → 42.1），NDCG@10 從 0.2834 變成 0.2832，40 號 MRR 從 0.3432 變成 0.3431。只有 `465d579e58c0` 一題跨過第 10 名的界線（10 → 11）。
   - 案例 `31f5142d6549` 的最終名次 16 也是同分題，悲觀算法下是 20。
   - 這套算法前幾輪都在用，`final_top10` 用穩定排序，和名次也一致，所以不算錯誤。但註解應改成「樂觀」，或在報告裡註明。
2. **F 的增益「全部來自冷啟動題目」（test）**：以淨值來看成立。把「V2-k 沒有名次、F 有名次」當作沒有視覺池：15 號冷啟動題目淨增 +5 題命中，其他題目淨值 −2（F 贏 1 題、輸 3 題）；40 號冷啟動 +4，其他題目 0（贏 5、輸 5）。有視覺池的題目也有增減，只是互相抵消。
3. **案例表的名次說明**：表頭寫「前 100 名清單中的名次」，但「方法間不同」兩列的 V2 名次（4080、154）是全部候選池中的名次，不是 100 名清單裡的位置。建議表頭改成「名次（A、A+、D+、最終是 100 名清單中的位置；V2、V2-k 是全庫名次）」。
4. **bootstrap 的邊緣顯著**：V2-k vs V2 / all / 15 號 / NDCG@10，csv 的信賴區間是 [+0.02, +0.93]，用 RandomState(0) 算出來是 [−0.03, +0.92]。報告寫「+0.4* [+0.0, +0.9]」沒有錯，但這個顯著性不穩。
5. **repo 文件**
   - `docs/dm3_personal_plan.md`、`docs/dm3_personal_result.md`、`docs/dm3_data_analysis_summary.md` 和 work3 根目錄版本的差別只有相對連結前綴：`nycu-data-mining-assignment-3-115-1/RESULTS.md` ↔ `../RESULTS.md`、`reports/…` ↔ `../reports/…`、`scripts/…` ↔ `../scripts/…`、`…/analysis/eda.py` ↔ `../analysis/eda.py`。
   - `docs/dm3_personal_checklist.md` 和根目錄版完全相同。
   - `docs/dm3_personal_acceptance.md` 只有換行字元不同：根目錄是 LF，repo 是 CRLF（`core.autocrlf=true`）。忽略 CR 後完全相同。
   - repo `docs/dm3_personal_result.md` 的相對連結都找得到檔案：`dm3_personal_{plan,acceptance,checklist}.md`、`../reports/personal_cases.md`。案例檔的 6 張圖在 repo 裡存在，而且和 work3 逐 byte 相同。
   - `personal*.py`、`rerank.py`、`configs/personal.json`、`reports/personal_tables.md` 和 work3 版本相同（忽略換行字元）。
   - work3 的 `scripts/results_table.py`（12-03 21:47）比 repo 版舊，沒有第 4 節。正式版本是 repo 那份，不影響本次驗收。
6. **資料分析總覽**：`dm3_data_analysis_summary.md` 第 80 行的數字（9.8 / 13.4、10.6 / 14.0 → 13.3 / 16.0、+1.7 / 1.8、42.2 / 53.5、25.7 / 32.7）和 csv 一致。
7. **沒有逐題驗證的部分**：限制第 5 點「少數題目的 V2-k 只有 1–2 個中心」沒有逐題驗證（屬於階段 2 的範圍）。第 3 節的兩個解釋（「視覺名單被 h = 80 擠壓」「A 的熱門補位會帶到這些貼圖」）是推論；後者在邏輯上必然成立，因為 A 對使用者沒傳過的答案只能靠熱門補位命中。限制第 6 點的候選池大小和 Random 列一致（100 / 9,178 = 0.0109）。
8. **確認清單**：階段 4 最後兩項（驗收報告、結果已交給你看過）仍是未勾，符合預期。
