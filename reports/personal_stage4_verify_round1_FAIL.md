# 個人化召回與排序：階段 4 獨立驗收

> 驗收日期 2026-12-04。依據 [驗收標準](../dm3_personal_acceptance.md) 4-1～4-6、[執行計畫](../dm3_personal_plan.md) 階段 4、[確認清單](../dm3_personal_checklist.md)。
> 沒有重跑 `personal_test.py`、`personal.py`、`rerank.py`，沒有重新訓練。只載入 `models/rerank/reranker.pkl` 對存好的 test 特徵做預測。
> 自己寫的檢查程式都放在 scratchpad（`v43_44.py`、`vmodel.py`、`vprose.py`、`vcases.py`、`vres.py`），沒有改動任何既有檔案。

## 結果

| # | 結果 | 證據 |
|---|---|---|
| 4-1 | PASS | `configs/personal.json` 修改時間 00:28:40、`reranker.pkl` 00:28:33，都早於 `test_run.log` 記錄的開始時間 00:39:33（log 檔 00:50:35）。`test_ranks_final.csv`、`test_summary.csv`、`test_bootstrap.csv`、`test_cost.csv` 在 work3 只有一份，時間 00:50:35，和 log 結束時間相同；`rerank_feats_test.npz` 00:50:28 在這次執行中產生。repo 裡的副本和 work3 逐 byte 相同，沒有其他重複的 test 結果。`personal_test.py` 只讀 config 和模型檔（assert 模型名稱、參數、特徵名稱和 config 一致），S 的 α 從 `val_visual.csv` 選（val 上 S\|4 = 0.1375，S\|2 = 0.1374），沒有用 test 調任何東西；log 存在時會拒絕執行。 |
| 4-2 | **FAIL（輕微，1 個數字錯、2 處說法不精確）** | 用 `personal_report.py` 重新產生表格（輸出到 scratchpad），和 `reports/personal_tables.md` 完全相同，而且每一行都原樣出現在 `dm3_personal_result.md`。腳本選的列正確：A+、D_A+ 取 τ=7、h=100、v2=60、p=10；V2-k\|3、S\|4、F\|L1\|0.1\|3；val_Dplus 的 D+；rerank_val 的「(c) lightgbm / leaves=15,trees=100」。每次選列都有唯一性 assert。val 平均和 config 對得上：D_A+ R@100 (57.9+59.9)/2=58.9 對 0.5893，D+ 60.2 對 0.6021，final NDCG@10 (0.3415+0.3889)/2=0.3652。文字裡的數字逐一手動比對，只有下面「發現的問題」列出的幾處有出入。「答案在 D+ 前 100 名」的比例：test 0.5592、val 0.6036、rtrain 0.5865，對應報告的 55.9 / 60.4 / 58.7%。 |
| 4-3 | PASS | 用 `random.Random(20261204)` 抽 100 題：答案在 `final_top10` 中的位置和 `final_r10` 一致，不一致 0 題（全部 2,525 題也是 0 題）。用自己的程式重算全部題目，兩群 final/all：15 號 R@10 0.4217、R@100 0.5016、NDCG@10 0.2834、MRR 0.2441；40 號 0.5347、0.6125、0.3865、0.3432，和 `test_summary.csv` 完全相同。另外把全部方法 × 全部類別共 1,456 格重算一次，最大差距 5e-5（csv 四捨五入到 4 位）。載入 `reranker.pkl`，對 `rerank_feats_test.npz` 做預測，再用自己的程式算名次（同分算悲觀），2,525 題的名次和 `final_r10` 完全相同；D+ 名次和 meta 中的 `r10_dplus` / `r100_dplus` 也全部相同。 |
| 4-4 | PASS | `test_bootstrap.csv` 共 96 列，用自己的程式全部重跑（以使用者為單位、配對、1,000 次；R@10、NDCG@10 用 r10，R@100、MRR 用 r100）。用 `np.random.default_rng(0)`：diff、下界、上界和 csv 的最大差距都是 0.005 個百分點（只是四捨五入），顯著標記 0 處不同。另外用完全不同的亂數來源（`random.Random(0)`）再跑一次：下界最大差距 0.39、上界 0.355 個百分點，都 ≤ 0.5。每群使用者數：15 號 135 人、40 號 226 人。 |
| 4-5 | PASS | 照 `personal_cases.py` 的條件和 `random.Random(0)` 重新抽，6 個案例都抽到同一題，各類「符合條件」題數（119、173、22、14、29、32）也相同。6 題的時間都在 2024-10-09 到 2025-01-05 之間（≥ 2024-10-01），答案、類別、使用者有沒有傳過、出題前傳過幾次、7 個方法的名次（r100）都和 `test_ranks_final.csv` 一致。6 題都回 `data/u-sticker/raw/{15,40}.json` 查過：message_id 存在，datetime、from_id、sticker 都相符；出題前傳過幾次用原始資料自己算（9、166、75、794、165、6），也一致。歷史全部早於出題時間。開了 `helped_g40.png`、`hurt_g15.png`、`differs_g15.png` 三張圖：第 1 張是加紅框的答案，接著是最近 5 張，最後是最終方法的前 5 名。helped_g40 的答案在前 5 名的第 2 位，也有紅框，和最終名次 2 一致。`dm3_personal_result.md` 第 5 節的案例表（題目 ID、類別、次數、A → A+ → D+ → 最終的名次）和案例檔一致。「最近剛傳過」「不在最近 5 張」「排序模型把最近用過的貼圖排到前面」這些說明，用 `hist_test.jsonl` 檢查都成立。 |
| 4-6 | PASS | 在 repo 根目錄跑 `../.venv/Scripts/python scripts/results_table.py <scratchpad>/RESULTS_check.md`，輸出和 `RESULTS.md` 的 diff 為空。第 4 節 4.2 test 和 4.3 val 共 24 列，每列 10 格，用自己的程式對照 repo 的 `analysis/personal/*.csv` 重算，0 處不同。4.1 參數表和 `configs/personal.json` 以及 log 中的 S alpha 4 一致。repo 的 `analysis/personal/` 共 24 個檔，和 work3 的逐 byte 相同。`configs/personal.json`、`scripts/vec/{personal,personal_test,personal_report,personal_cases,rerank,recall_vec}.py`、`reports/personal_cases.md`、6 張案例圖、`reports/personal_tables.md` 也都逐 byte 相同。 |

## 發現的問題

1. **錯的數字**：`dm3_personal_result.md` 第 3 節「切片重點」第 1 點（repo 的 `docs/dm3_personal_result.md` 同一處）寫「最終方法的 R@10 比 A 多 7.9 / 6.6 個百分點」。從 csv 算，40 號 act_0-4 是 final 0.2717 − A_id 0.2065 = **6.5**（6.52）個百分點。6.6 是用四捨五入後的 27.2 − 20.6 算出來的。15 號 7.9（7.89）正確。
2. **說法不精確**：第 7 節限制第 2 點寫「val 上 40 號使用者沒傳過的答案還變差」。`rerank_val.csv` 中 40 號 new_to_user 從 (a) D+ 原順序換成 (c) lightgbm：R@10 0.0381 → 0.0302、NDCG@10 0.0142 → 0.0126 確實變差，但 MRR 0.0085 → 0.0116 是變好。建議改成「R@10、NDCG@10 變差」。
3. **說法和報告自己的定義不一致**：第 5 節案例表「方法間不同 / 40 號 / `4475b265222a`」的說明寫「輕度使用者」，但這位使用者出題前傳過 6 次，屬於 5-19 組。第 3 節把「輕度使用者」定義成傳過 0–4 次。建議改成「傳過 6 次的使用者」或「歷史很短的使用者」。
4. **repo 文件沒同步**：`nycu-data-mining-assignment-3-115-1/docs/dm3_personal_checklist.md` 第 49–51、57–59 行，階段 4 的項目還是 `[ ]`，也缺少 work3 版本中的說明（執行時間、6 組比較等）。work3 根目錄版本已經是 `[x]`。其他三份文件（acceptance、plan、result）除了換行字元（CRLF）和相對連結前綴（`nycu-data-mining-assignment-3-115-1/RESULTS.md` ↔ `../RESULTS.md`、`reports/…` ↔ `../reports/…`），內容完全相同。

## 備註

- **F 的增益「全部來自冷啟動題目」**：這個說法以淨值來看成立。我用「V2-k 沒有名次」近似「沒有視覺池」來拆分 test 使用者沒傳過的題目：15 號冷啟動題目淨增 +5 次命中，其他題目淨值 −2（贏 1、輸 3）；40 號冷啟動 +4，其他題目 0（贏 5、輸 5）。所以有視覺池的題目並不是完全沒有變化，只是增減互相抵消。val 增益 0.11 個百分點和 `val_visual.csv` 一致：F (0.1436+0.1587)/2 − V2-k (0.1366+0.1635)/2 = +0.0011。
- 第 3 節的兩個解釋沒有在資料中直接驗證，屬於推論：「視覺名單又被 h = 80 擠壓」和「A 的熱門補位會帶到這些貼圖」。另外，「40 號傳過 100 次以上的人是唯一明顯變差的地方」只有在 V2 → V2-k 的使用者沒傳過切片裡成立；15 號 others_used 在 D+ 也從 A 的 13.7% 降到 4.8%，而這點報告下一句就寫了。
- 「答案在 D+ 前 100 名」55.9 / 60.4 / 58.7% 是兩群合併的比例，不是兩群平均（test 分群是 50.2 / 61.3%，平均 55.7%）。
- test 有 33 題的答案和其他候選同分，名次一律算悲觀，`ranks_from_scores` 和我的重算一致。
- 用不同亂數來源重跑 bootstrap 時，只有一處顯著標記會翻轉：V2-k vs V2 / all / 15 號 / NDCG@10，csv 是 [+0.02, +0.93]，我的是 [−0.01, +0.90]。這是邊緣值，報告寫成「+0.4* [+0.0, +0.9]」沒有錯，只是這個顯著性不穩。
- `baselines_test.csv`、`test_ranks_g15.csv`、`test_ranks_g40.csv` 的時間是 2026-12-03 23:13，來自階段 0（標準 0-6，只補算上一輪固定方法的 test 指標），不是新方法的第二次 test。`analysis/test_run_stdout.log`（11-30）是更早一輪的檔案。
- 結果報告裡的相對連結在兩個位置都能找到檔案：work3 根目錄的 plan / acceptance / checklist / `reports/personal_cases.md`，以及 repo `docs/` 下的同名檔和 `../reports/personal_cases.md`。案例檔的 6 張圖連結也都存在。RESULTS.md 新增的連結 `docs/dm3_personal_result.md` 也存在。
- 限制第 5 點（k-means 初始中心重複）和第 6 點（候選池 9,178 / 4,912 張）沒有逐題驗證；池大小和 `analysis/test_run_stdout.log` 一致。
- work3 版的 `dm3_personal_acceptance.md`、`dm3_personal_result.md` 是 LF，repo 版是 CRLF（git `core.autocrlf=true`），不影響內容。
