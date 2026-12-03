# 個人化召回與排序：階段 4 獨立驗收（第 3 輪）

> 驗收日期 2026-12-04。依據 [驗收標準](../dm3_personal_acceptance.md) 4-1～4-6、[執行計畫](../dm3_personal_plan.md) 階段 4、[確認清單](../dm3_personal_checklist.md)。
> 沒有重跑 `personal_test.py`、`personal.py`、`rerank.py`，沒有重新訓練。只載入 `models/rerank/reranker.pkl` 對存好的 val / test 特徵做預測。`personal_report.py`、`results_table.py` 只輸出到 scratchpad。沒有改動任何既有檔案。
> 檢查程式放在 scratchpad（`v1.py`～`v9.py`、`pyc_cmp.py`）。第 1、2 輪報告是在自己的檢查全部做完以後才讀的，只用來確認它們列的問題有沒有修好。

## 結果

| # | 結果 | 證據 |
|---|---|---|
| 4-1 | PASS | `configs/personal.json` 的修改時間是 00:28:40.31，`reranker.pkl` 是 00:28:33.01，都早於 `test_run.log` 記錄的開始時間 00:39:33。log 裡的 config 解析後和 `configs/personal.json` 完全相同。`personal_test.py` 的修改時間是 00:39:21，也早於開始時間；它的 pyc 是用 00:39:21 的原始碼編譯的，和現在的原始碼 bytecode 相同。新方法的 test 結果只有一份：`test_{ranks_final,summary,bootstrap,cost}.csv` 都是 00:50:35，`rerank_feats_test.npz` 和 `rerank_meta_test.json` 是 00:50:28，L1 前文向量是 00:44 和 00:45。`analysis/personal_stage4_test.log` 裡只有一次 `test done 2525`。`baselines_test.csv` 和 `test_ranks_g{15,40}.csv` 是 12-03 23:13 階段 0 補算的舊方法；`analysis/test_run_stdout.log` 是 11-30 更早一輪的檔案。兩者都不算第二次 test。`personal_test.py` 的行為：log 存在就拒絕執行；從 config 讀參數；assert 模型名稱、參數、特徵都和 config 一致；S 的 α 從 `val_visual.csv` 選（S\|4 = 0.1375，S\|2 = 0.1374）；沒有讀 test 結果來調任何東西。test 之後的改動：repo 的 git diff 顯示 `recall_vec.rank_of` 只改了 docstring（rtrain 相關的改動是階段 0 的功能，早於 test）。`rerank.ranks_from_scores` 的那一行讀起來只有行尾註解（`# ties optimistic ...`）。用現在的程式重算模型分數的名次，test 2,525 題和 `final_r10` 0 處不同，val 2,659 題和 `rerank_val_ranks.csv` 0 處不同，所以程式行為沒有變。 |
| 4-2 | **FAIL**（表格和文字裡的數字全部正確；方法說明有 3 處和程式不符，另有 2 處用詞不一致，見「發現的問題」） | 在 scratchpad 重跑 `personal_report.py`，輸出和 `reports/personal_tables.md` 逐 byte 相同。輸出的 92 行表格和「題數」行，每一行都原樣出現在 `dm3_personal_result.md`。選列正確，而且每次選列都有唯一性 assert：val_A+ 取 τ=7、h=100、v2=60、p=10（這也是 D_A+ R@100 最高的設定）；val_visual 取 `V2-k\|3`、`S\|4`、`F\|L1\|0.1\|3`（V2-k\|3 = 0.1501 最高，S\|4 = 0.1375 最高）；val_Dplus 取 D+，它和 rerank_val 的 (a) 相同；rerank_val 取 `(c) lightgbm` / `leaves=15,trees=100`（NDCG@10 平均 0.3652，最高）。用 `test_ranks_final.csv` 自己重算 `test_summary.csv` 的 1,456 格（Random 除外），題數 0 處不同，數值最大差 5e-5（四捨五入）。文字裡的數字逐一用未四捨五入的值重算，全部正確，例如：A+−A R@10 為 9.80 / 13.35，其中 20 次以上的使用者貢獻了 113/119、172/175 題；D_mixed→D_A+ 的 R@100 兩群平均 50.575→55.075；V2→V2-k 沒傳過的答案增幅最大是 40 號 20–99 次（+8.58），倍數最大是 15 號 20–99 次（2.50 倍），其次是 15 號 100 次以上（1.87 倍）；F−V2-k 為 0.46 / 0.66，15 號冷啟動題目 +5、其他題目 −2，40 號冷啟動 +4、其他題目 0，有命中的冷啟動題目出題前都傳過 0 次；final−A 為 12.68 / 15.71（R@10）、9.79 / 12.78（NDCG@10）；final−D 為 16.47 / 20.75；final−D+ 為 1.73 / 1.83、0.92 / 0.50；0–4 次組 final−A 為 7.89 / 6.52；答案在 D+ 前 100 名的比例（兩群合併）：test 1412/2525 = 55.92%，val 1605/2659 = 60.36%，rtrain 1637/2791 = 58.65%；限制 7 的 rtrain、val 出題前傳過次數中位數是 26、41；限制 5 只有 10/2525 題的 3 個初始中心有完全相同的向量；GPU 是 RTX 4070。限制 8 用悲觀算法重算：同分 33 題（15 號 14 題、40 號 19 題），15 號 final R@10 從 42.175% 變成 42.092%，`31f5142d6549` 從 16 名變成 20 名，都和報告相符。 |
| 4-3 | PASS | 用 `random.Random(12345)` 抽 100 題（15 號、40 號各 50 題）。R@10、NDCG@10、MRR 自己重算，和程式公式的最大差 0。答案在 `final_top10` 的位置和 `final_r10` 0 題不一致，全部 2,525 題也是 0 題。全部題目的 final/all：15 號 0.42175 / 0.50165 / 0.28341 / 0.24412，40 號 0.53471 / 0.61251 / 0.38646 / 0.34318（R@10 / R@100 / NDCG@10 / MRR），和 `test_summary.csv` 的差距都小於 5e-5。`final_r10` 全部等於 `final_r100`。final 有名次的題目，就是 D+ 前 100 名有答案的題目。 |
| 4-4 | PASS | 96 列全部自己重跑：以使用者為單位、配對、1,000 次；R@10、NDCG@10 用 r10，R@100、MRR 用 r100；差距 = 抽到的使用者的差距總和 ÷ 題數總和。用 `np.random.default_rng(0)`：點估計最大差 5e-5，CI 端點最大差 0.005 個百分點，顯著標記 0 處不同。用另一種寫法和亂數來源（`random.Random(0)`、逐一抽使用者）：CI 端點最大差 0.39 個百分點，小於 0.5。只有 V2-k vs V2 / all / 15 號 / NDCG@10 一處顯著標記會翻轉（csv 是 [+0.02, +0.93]，我的是 [−0.01, +0.90]），屬於邊緣值。每群使用者數：15 號 135 人，40 號 226 人。 |
| 4-5 | PASS | 照 `personal_cases.py` 的條件和 `random.Random(0)` 重抽，抽到的 6 題相同，符合條件的題數也相同（119、173、22、14、29、32）。2,525 題的時間都 ≥ 2024-10-01；6 個案例在 2024-10-09～2025-01-05 之間。ID、答案、類別、使用者有沒有傳過、出題前傳過幾次、7 個方法的名次，都和 `test_ranks_final.csv` 一致。6 題全部回 `data/u-sticker/raw/{15,40}.json` 檢查（用 `EXT` 過濾，依時間排序）：message_id、時間、使用者、答案都相符。出題前傳過 9 / 166 / 75 / 794 / 165 / 6 次。答案在群組出現過 1 / 3 / 3 / 31 / 0 / 0 次，對應類別 once / common / common / common / new / new。答案在使用者次數排行的名次是 9 / 31 / 8 / 7，自己算的 A+ 名次是 1 / 3 / 9 / 45，都和 csv 一致。helped 兩題的答案是最近一張（6 分鐘、7 分鐘前）。hurt_g40 的答案 22 天前才用過，不在最近 5 張。6 張 PNG 都用 Read 看過。另外用原始 json 重算最近 5 張，再用 `personal_cases.strip` 重畫，6 張和存檔逐像素相同。結果報告第 5 節案例表的表頭、ID、類別、次數、名次都對；說明欄除了問題 1 以外都和資料相符（hurt_g15 的最終前 10 名裡，第 1、2、3、5 名是最近 5 張裡的貼圖）。 |
| 4-6 | PASS | 在 repo 根目錄執行 `../.venv/Scripts/python scripts/results_table.py <scratchpad>/RESULTS_check.md`，和 `RESULTS.md` 逐 byte 相同。第 4 節 4.2、4.3 共 24 列 × 10 格，用自己的選列程式（不經過 `personal_report`）直接讀 csv 比對，0 處不同。4.1 參數表和 `configs/personal.json` 以及 log 的 `S alpha 4` 一致；「rtrain（2024-04-01～06-30）」和 `RTRAIN_START`、`TRAIN_END` 一致。說明文字（沒傳過的題數 663 / 599 / 571 / 630；只有 D、D_A+、D+ 用 K = 10 另外產生；最終 R@100 等於 D+；V2-k、F 排除傳過的貼圖）都和程式、csv 相符。和 HEAD 比，`RESULTS.md` 只新增第 4 節，並改了一行開頭說明。repo 的 `analysis/personal/` 有 24 個檔，和 work3 逐 byte 相同。 |

## 發現的問題

1. **案例表對 V2 的描述和程式不符**
   - 位置：`dm3_personal_result.md` 第 5 節案例表，「方法間不同 / 15 / `31f5142d6549`」的說明欄（repo `docs/dm3_personal_result.md` 同一處）。
   - 現在寫的：「V2 用單一平均向量找不到」。
   - 實際上：V2 是上一輪的 `recall_vec.v2_scores`，取候選和使用者**最常用 5 張**（H = 5）各自相似度的**最大值**，不是平均向量。計畫第 15 行也寫「V2（最常用 5 張找相似圖）」。「單一平均向量」在計畫第 46 行指的是 V2-k 在 k = 1 時的中心。
   - 應改成：「V2 只看使用者最常用的 5 張找相似圖，答案排在第 4080 名；V2-k 用完整歷史分 3 群，其中一群的中心找到了」。
2. **限制第 4 點對 F 的描述和程式不符**
   - 位置：`dm3_personal_result.md` 第 7 節第 4 點。
   - 現在寫的：「F 的增益只來自冷啟動題目（使用者沒有視覺池時才用到前文）」。
   - 實際上：`personal.visual_routes` 裡，有視覺池的題目，F = z(V2-k) + 0.1 × z(L1 前文)，前文一樣有用到；只有沒有視覺池時，F 才只剩 z(前文)。test 上有視覺池的題目確實因為前文而改變名次：15 號多命中 1 題、少命中 3 題，40 號多 5 題、少 5 題，增減互相抵消。前半句「增益只來自冷啟動題目」是對的。
   - 應改成：「F 的增益只來自冷啟動題目：沒有視覺池時，F 只剩前文分數；有視覺池時，前文的權重是 0.1，test 上增減互相抵消（15 號 +1 / −3 題，40 號 +5 / −5 題）。」
3. **「正式系統不需要前文編碼」不對**
   - 位置：`dm3_personal_result.md` 第 6 節第 1 點。
   - 現在寫的：「正式系統只用 V2-k，不需要前文編碼」。
   - 實際上：D+ 名單剩下的名額用 V1（零樣本 SigLIP 2 前文向量）補，排序特徵 `ctx_sim` 也用同一個向量（`rerank.dplus`、`rerank.features`）。test 平均每題 100 個候選中有 24.8 個來自 V1 補位，70.7% 的題目有用到，17 題的答案就是 V1 補進來的。正式系統不需要的只有 **L1** 前文編碼。零樣本 SigLIP 2 前文向量在階段 0 已經快取，沒有算進這張時間表。
   - 應改成：「正式系統不需要 L1 前文編碼，但 D+ 的 V1 補位和排序特徵 ctx_sim 仍要用零樣本 SigLIP 2 的前文向量（階段 0 已快取，沒有算進這張表）。」
4. **用詞不一致：「重度使用者」**（輕微）
   - 第 1 節 Q2 寫「以倍數看是 15 號的重度使用者（20–99 次 …，100 次以上 …）」，這裡的「重度」包含 20–99 次。第 3 節「重度使用者的歷史中心佔走名額」說的是 100 次以上。報告只定義了 0-4 / 5-19 / 20-99 / 100+ 四組，第 1 節 Q1 用的是「傳過 20 次以上」。
   - 建議 Q2 改成「以倍數看是 15 號傳過 20 次以上的人」。
5. **說法不清楚：「歷史中心佔走名額」**（輕微）
   - 位置：第 3 節「切片重點」第 2 點：「重度使用者的歷史中心佔走名額，視覺名單又被 h = 80 擠壓」。
   - 佔走 D+ 名額的是 A+ 的**歷史清單**，不是 k-means 中心。從 `rerank_feats_test.npz` 的 `from_hist` / `from_v2k` 來看，40 號 100 次以上組的 D+ 名單平均有 60.7 張來自歷史，V2-k 只剩 35.3 張；5–99 次組的 V2-k 幾乎都有 50 張。
   - 建議改成：「重度使用者的 A+ 歷史清單平均佔走約 61 個名額，V2-k 只剩約 35 張」。另外，這句話沒有解釋 V2 → V2-k 本身為什麼從 10.2% 降到 7.0%。

### 前兩輪問題的修正情況（自己的檢查做完後才讀前兩輪報告）

| 前輪問題 | 現況 |
|---|---|
| 第 1 輪 1：第 3 節「7.9 / 6.6」 | 已改成 7.9 / 6.5，正確（7.89 / 6.52） |
| 第 1 輪 2：限制第 2 點「還變差」不精確 | 已改成「R@10（3.8% → 3.0%）和 NDCG@10 還變差（MRR 變好）」，正確 |
| 第 1 輪 3：`4475b265222a` 寫成「輕度使用者」 | 已改成「只傳過 6 次的使用者」，正確 |
| 第 1 輪 4：repo checklist 沒同步 | 已同步，和根目錄版逐 byte 相同 |
| 第 2 輪 1：說 final 的 R@10 來自 K = 10 清單 | 結果報告第 2 節和 `RESULTS.md` 第 4 節都已改成只有 D_mixed、D_A+、D+ 用 K = 10，final 是重排後的前 10 名，正確 |
| 第 2 輪 2：S 的定義寫成「最大那群的中心」 | 已改成 k = 1 的加權中心，和程式一致 |
| 第 2 輪 3：F 在 test 的增益寫 0.4 | 已改成 0.5 / 0.7（0.46 / 0.66），正確 |
| 第 2 輪 4：「最明顯的是 15 號的重度使用者」 | 已改成「以百分點看是 40 號 20–99 次；以倍數看是 15 號……」，數字正確。用詞見本輪問題 4 |
| 第 2 輪備註 1：同分註解寫反 | `rank_of` 的 docstring 和 `ranks_from_scores` 的行尾註解都已改成「樂觀」，只動到註解（見 4-1）；報告新增限制第 8 點，數字經過重算，正確 |
| 第 2 輪備註 3：案例表表頭的名次說明 | 已加上「V2、V2-k 是全部候選中的名次」，正確 |

## 備註

1. **repo 文件**
   - `docs/dm3_personal_checklist.md` 和根目錄版逐 byte 相同。
   - `docs/dm3_personal_acceptance.md` 只有換行字元不同（根目錄 LF，repo CRLF）。
   - `docs/dm3_personal_plan.md`、`docs/dm3_personal_result.md`、`docs/dm3_data_analysis_summary.md` 忽略 CR 後，只差相對連結前綴：`nycu-data-mining-assignment-3-115-1/RESULTS.md` ↔ `../RESULTS.md`、`reports/…` ↔ `../reports/…`、`scripts/…` ↔ `../scripts/…`、`…/analysis/eda.py` ↔ `../analysis/eda.py`。總覽第 86 行的連結文字仍保留 `nycu-data-mining-assignment-3-115-1/` 前綴，但連結目標是對的。
   - repo 裡 `docs/dm3_personal_*.md`、`docs/dm3_data_analysis_summary.md`、`reports/personal_cases.md` 的 27 個相對連結都找得到檔案，包括 result 的 `dm3_personal_{plan,acceptance,checklist}.md`、`../reports/personal_cases.md`，以及案例檔的 6 張圖。
   - repo 的 `configs/personal.json`、6 個腳本、`reports/personal_cases.md`、`reports/personal_tables.md`、6 張 PNG 都和 work3 逐 byte 相同。
2. **確認清單**：階段 4 最後兩項（驗收報告、結果已交給你看過）仍未勾選，符合預期。
3. **資料分析總覽第 80 行**的數字（9.8 / 13.4、10.6 / 14.0 → 13.3 / 16.0、1.7 / 1.8、42.2 / 53.5、25.7 / 32.7）都和 csv 一致。
4. **報告開頭說「表格全部由 `personal_report.py` 產生，沒有手抄數字」**：第 1 節的結論表和第 5 節的案例表是手寫的，裡面的數字經過核對都正確。建議改成「第 2–4、6 節的表格由 … 產生」。
5. **計畫要求「各方法的建置和推論時間」**：報告只有 test 推論時間，並寫明建置時間沒有計時。這不在 4-1～4-6 的範圍內，請你決定是否接受。
6. **rerank.py 的「只改註解」**：沒有 test 前的原始碼可以直接 diff（`__pycache__/rerank.cpython-39.pyc` 是 12-03 23:37 的舊版，那之後階段 3 還改過程式）。所以這一點是用兩種方式確認的：讀程式碼，以及用現在的程式重算 val、test 名次，結果完全相同。
7. **其他推論已用資料確認**：A 的熱門補位帶到 others_used（15 號 A 命中的 17 題全部在 MostPop 前 100 名）；「40 號 100 次以上是唯一明顯變差的地方」在沒傳過的答案的切片中成立。
