# 論文補充材料 階段 4 驗收報告（彙整報告、repo 同步）

> 驗收者：全新的 agent（2026-12-04，約 05:45 之後）。沒有訓練，沒有跑 `materials.py cost / pool / example` 或 `personal_test.py`，沒有讀寫 test 結果，沒有改任何既有檔案。這份報告是唯一新寫入 work3 的檔案。
> 驗收腳本（暫存）：`C:\Users\USER\AppData\Local\Temp\claude\fe14cbff555e6f57\d373308c-18f8-473c-b611-205a919fdee1\scratchpad\v4_check.py`（數字重算、`pipeline()` 和 `pool_report()` 改寫到 scratchpad 後比對）、`v4_links.py`（repo 連結、README 段落）、`v4_feat.py`（gain 為 0 的特徵）。重新產生的圖和 md 放在同一個 scratchpad 的 `v4out\`。

## 結果

| 標準 | 結果 | 證據 |
|---|---|---|
| 4-1 每個數字對到 csv，說明和程式一致 | **FAIL**（只差文字，資料沒問題） | 逐一比對了 M1～M6 共約 120 個數字，大多數都對得上。**有 2 個數字和規則不符、1 句說法和 csv 矛盾**（見「發現的問題」1～3）。**對得上的部分：** M1 的 8 列都等於 `cost_by_method.csv`；871.04 = 259.576 + 611.464；919.32 = 871.04 + 42.742 + 1.267 + 4.27；16.668 / 0.33 = 50.5，所以「約 50 倍」成立；15.1、0.036、11.4、44.1 等於 `cost.csv`；`cost_checks.json` 的 3 個檢查值（1.0、0.0、0.0）一致；LLM 780 / 9.2、S/F 192.2 等於 `cost_by_method.csv` 和 `analysis/personal/test_cost.csv`。M2 消融表 10 格等於 `ablation_val.csv`（取 4 位小數 ×100 再四捨五入）；52.5 / 39.1 / 4.4 / 0.4、51.4 / 27.8 / 8.0 都對；前三名合計 87.2%，寫 87% 正確；gain 為 0 的 7 個特徵正確；id 的 −1.1 / −0.5 正確。M3 test 表 10 格等於 `errors_test.csv`；60.9 / 23.9 對；198 / 242 天對（第 1 階段已驗）；15 號 97 題中有 63 題、40 號 102 題中有 61 題在 11–20 名（`errors.md`）；val 的 33.7 / 21.7 對；V1 new_to_user 的 test R@10 0.1 / 0.8 等於 `reports/personal_tables.md` 第 31 行。M4：2,791 題和 1,637 題自己重算過（`rerank_meta_rtrain.json` 的 `r100_dplus ≤ 100` 有 1,637 題，`rr.keep_answered` 也留下 1,637 題、163,700 列）。M5：1,645 題、2024-09-07、338 / 112、第 54 名、0.1 天、群大小 1 / 94 / 17（合計 112 = 不同的貼圖數）、歷史 80 + V2-k 20，都和 `example.json`、`example.md` 一致；4 張重複貼圖的原始檔 `images/*.webm` md5 都是 203ee1e0…，取出的影格 png 也逐位元組相同。M6 表 12 格等於 `pool_size_val.csv` 和 `pool_sensitivity_val.csv`；掉 2.3 / 0.9（實際差 2.29 / 0.90）正確。百分比的換算和 `personal_tables.md` 一致（49.3｜53.4、42.2｜53.5、58.3｜62.1）。 |
| 4-2 每項材料標出論文章節 | PASS | 一覽表裡 M1～M6 都有章節，正文的小標也有。和計畫表、HW3 規格（scratchpad `hw3_spec.txt` 第 125–136、225、275–303、316、419–452 行）一致：M1 → §8.1（比較建置和推論成本）；M2 → §8.1；M3 → §8.2（錯誤分析、第一個要試的改進）；M4 → §5（規格要求流程圖，而且要分「built in advance / at each」兩段）；M5 → §4（處理後的實例）；M6 → §3.1 的規則和 §6 的「No leakage」，另外加了 §9 限制。另外補充的 M1→§6（硬體）、M2→§5（特徵說明）、M6→§9 都合理。M2 對應 §8.1「可解釋性」有一點需要注意，見備註。 |
| 4-3 repo 和 work3 一致，沒有 commit | PASS | `git status`：branch `exp/sticker-recall`，HEAD 是 `6823d01`，改動都還沒 commit（M：PROGRESS.md、README.md、scripts/vec/README.md、scripts/vec/rerank.py；??：analysis/materials/、docs/dm3_materials_*.md、reports/materials/、reports/materials_stage*_verify*.md、scripts/vec/materials.py）。用 `cmp` / `diff -rq` 比對，`materials.py`、`rerank.py`（`personal.py` 也比了）、整個 `analysis/materials/`、`reports/materials/`、6 份 `materials_stage*_verify*.md` 都逐位元組相同。4 份 docs 忽略換行符號後，只有 result.md 第 4 行的連結從 `](scripts/vec/README.md)` 改成 `](../scripts/vec/README.md)`，其他相同（換行符號的差異見問題 6）。檢查了 repo 裡 4 份 docs、`scripts/vec/README.md`、`README.md`、`PROGRESS.md` 的 48 個相對連結，全部指到存在的檔案。repo 的 `scripts/vec/README.md`「論文補充材料」一節，和 work3 版本只差兩個連結（`../../dm3_…` 改成 `../../docs/dm3_…`）。PROGRESS.md 的評分表：第 4 列引用處理後實例，第 5 列引用流程圖，第 6 列引用候選池敏感度（「掉 2.3 / 0.9 個百分點」正確），第 8 列引用成本、特徵重要度、錯誤分解和結果報告，原本的「建置時間沒有計時」已經拿掉，引用都正確。 |
| 階段 3 之後的修改（流程圖、說明文字） | PASS | 看過 `pipeline.png`（3200×1540）：編碼器已經沒有指向「Reranker training questions」的箭頭；編碼器方塊寫「used by V2-k, V1 and the features」；訓練方塊寫「2,791 questions, 1,637 with the answer in D+ (used)」，和自己重算的結果相同；D+ 方塊寫「history 80 + V2-k 50 + popular 10 in order, dedupe, cut at 100, fill gaps with V1」，和 `personal.mixed_list`（`dict.fromkeys(hist[:80]+v2k[:50]+pop[:10])[:100]`，再用 V1 補）一致；LightGBM 到「LightGBM score」方塊有虛線箭頭；字都清楚，沒有重疊。把 `materials.REP` 指到 scratchpad 後重跑 `pipeline()` 和 `pool_report()`，`pipeline.svg`、`pipeline.png`、`pool_sensitivity.md` 都和發表的版本**逐位元組相同**，表示圖和 md 確實是由目前的程式從存檔產生的。`example.md` §4 寫「依序串接…去重後截到 100，不足 100 再用 V1 補滿」，而且說明歷史 ≥ 80 張時 V2-k 只剩 20 個名額、熱門進不來，和 `mixed_list` 一致（V2-k 已經排除歷史，所以不會和歷史重複）。§7 寫「前 50 張，後面接 30 天熱門，去重後取 100 張」，和 `dict.fromkeys(r['hist'][:50] + r['pop'])[:100]` 一致（`r['pop']` 是前 50 名熱門）。名次那一行寫「A / MostPop / D+ / 最終都不在前 100 名」，和 `stage3_run.log` 的 1e9 一致。`pool_sensitivity.md` 結論的數字等於 csv；「answerable 幾乎不變，下降來自答不到的題目」成立（15 號：all 的命中 604 → 576 題，answerable 575 → 576 題；40 號：766 → 753，750 → 753）。V2 / V2-k 的 R@100 上升是因為候選池變小，這個解釋也正確。`pool_sensitivity_val.csv`、`pool_size_val.csv` 的修改時間是 05:24:56，早於階段 3 驗收（05:34），之後沒有改過。`example.json` 在 05:37:16 重新產生；這是唯一的一份，沒有舊版本可以逐位元組比對。不過它的內容和階段 3 報告寫的每一個值都相同（(40, 44)、d252226a…、338 / 112、A+ 前 10 名、1 / 94 / 17、名次都是 None），所以判斷內容沒有變。 |
| C-1 既有檔案沒被改 | PASS | `configs/personal.json` 00:28:40、`models/rerank/reranker.pkl` 00:28:33、`analysis/personal/*` 最晚 00:50:35、`data/personal/*` 最晚 00:50:28、`embeddings/*` 11-30，都早於本輪開始的 04:30。這幾個資料夾在 01:00 之後沒有任何檔案變動。work3 的 `analysis/personal/test_run.log` 只有一份（其他同名檔在 `analysis/vector_recall/` 和 repo 副本）。 |
| C-2 新輸出位置 | PASS | 05:34 之後 work3 改過的檔案（不含 .venv、`__pycache__`、repo 的 .git）只有：`analysis/materials/example.json`、`reports/materials/`（example*、pipeline.*、pool_sensitivity.md）、`scripts/vec/materials.py`、`scripts/vec/README.md`、`dm3_materials_{checklist,result}.md`、`reports/materials_stage3_verify.md`，以及 repo 副本。這些都在准許範圍或屬於彙整步驟；`data/materials/` 沒有變動。 |

## 發現的問題

會讓 4-1 FAIL 的是 1～3，只需要改 `dm3_materials_result.md`（改完要同步到 repo 的 `docs/`）：

1. **M2 表「group 3.7%」應該是 3.6%。** csv 的 gain_share 是 0.0365，照報告自己的規則（4 位小數 ×100，四捨五入到 1 位；Python 輸出 `3.6`）是 3.6；用 gain 直接算是 4815.03 / 132081.62 = 3.645%，也是 3.6。3.7 是把 3.65 再四捨五入一次，多進了一位。改成 3.6 後，5 個群組加起來是 100.0（目前是 100.1）。
2. **M2 最後一點「拿掉整個群組只掉 0.4 / 0.3 個百分點」：15 號應該是 0.3。** `ablation_val.csv` 的 0.4927 − 0.4894 = 0.33 個百分點。0.4 是表內兩個已經四捨五入的值相減（49.3 − 48.9）。M6 的「2.3 / 0.9」是用原始值算的，兩處的算法要統一，建議改成「0.3 / 0.3」。（id 的 40 號 −0.5 實際是 0.55，用哪種算法都可以寫 0.5 或 0.6，不算錯誤。順便提一下，15 號拿掉 group 掉 0.49，比拿掉 other 還多。）
3. **M6「最終方法在 val 的 R@10 掉 2.3 / 0.9 個百分點，排序不變」的「排序不變」和 csv 不完全一致。** 最終 > D+ > D_mixed 的順序在兩組都沒變，但 40 號的 V2 和 V2-k 對調了：full 是 V2 1.6 < V2-k 2.4，seen 是 V2 0.7 > V2-k 0.6。另外 A+、D_A+ 等 baseline 沒有在 seen 池下重算，所以「排序」的範圍不清楚。建議改成「最終 > D+ > D_mixed 的順序不變」，並寫出和 A+ 的差距（見備註第 1 點）。

不影響 PASS/FAIL、但建議一起改的說法：

4. M1「新貼圖只要增量編碼一張約 44 毫秒」：44.1 毫秒是 13,851 張用 batch 32 的平均（含 PIL 讀檔和合成白底）。單張編碼的延遲沒有量過，batch 1 會比較慢。建議寫「平均每張約 44 毫秒（批次編碼）」。
5. M2「7 個特徵 gain 是 0……它們的資訊已經包含在其他特徵裡」：`from_hist` 和 `used_before` 完全相同，`used_before` 等於 `user_count > 0`，`seen_in_group` 等於 `group_count > 0`（rtrain 訓練資料逐列確認），這幾個說法成立。但 `has_vec` 在 163,700 列裡只有 190 列是 0，幾乎是常數；`near_dup` 只有 2.3% 是 1。這兩個比較適合寫成「幾乎沒有變化」，而不是「資訊包含在其他特徵裡」。
6. repo 的 `docs/dm3_materials_{acceptance,checklist,result}.md` 是 CRLF，work3 原檔是 LF，所以不是逐位元組相同（內容相同）。repo 設了 `core.autocrlf=true`，commit 時會統一，不影響結果；同一資料夾的 `dm3_personal_*` 也是 CRLF。
7. M3「test 15 號傳過 0–4 次的使用者是 60.9%」：60.9% 是「出題前傳過 0–4 次的使用者，他們的題目中答案是群組第一次出現」的比例，不是使用者的比例。建議改成「出題前傳過 0–4 次的題目中，60.9% 的答案是群組第一次出現」。
8. M5「A+ 分數把最近兩天用的貼圖排在前面」不精確：第 1、2 名是 0.1、0.2 天前用的，但第 7、9、10 名（0.3、1.2、1.3 天）排在第 3～6 名（4.0、8.6、8.1、2.8 天）後面，因為 A+ 也看次數。建議改成「A+ 把最近用過的貼圖往前排：第 1 名只傳過 2 次（依次數排第 54），但距上次使用 0.1 天」。
9. `scripts/vec/materials.py` 開頭的 docstring 只列了 `importance` 和 `errors`，沒有 `cost`、`cost_summary`、`pipeline`、`example`、`pool`、`pool_report`（README 有完整列出）。

## 備註（論文讀者要注意的地方）

- **候選池洩漏和「贏 A+ 多少」放在一起看。** A+ 只用歷史和群組熱門，候選池的限制不影響它（val 45.5 / 51.8）。full 池下最終方法比 A+ 高 3.8 / 1.6 個百分點；seen 池下只剩 47.0 − 45.5 = 1.5 和 52.5 − 51.8 = 0.7。整體 R@10 只掉 2.3 / 0.9，但 15 號超過 A+ 的部分大約有 6 成來自原本候選池裡「未來才出現」的貼圖。「洩漏的影響很小」在論文裡建議改成這種相對的寫法；seen 池下最終方法是否仍顯著勝過 A+，沒有做 bootstrap，不能下結論。
- **M2 對應 §8.1「可解釋性」**：規格的 §8.1 是檢查「推薦理由是否有輸入資料支持」（faithfulness）。我們的方法沒有產生推薦理由，特徵重要度只能說明模型靠什麼排序，論文要說清楚這兩件事的差別，或說明本方法沒有推薦理由，所以不適用。
- **gain 不等於貢獻**：報告已經寫了，引用時要和消融一起列。`dplus_pos` 佔 51% 的 gain，但拿掉 other 群組只掉 0.3 個百分點。
- **成本每步只量一次**，模型載入 259.6 秒是冷啟動。D+ 和最終方法的推論時間是上限，原因寫在 `cost_by_method.csv` 的 note 和階段 2 報告。
- **M3 的天數中位數 198 / 242 天只有 11 / 2 題**，引用時要附題數。
- **處理後實例是一題全部沒命中的題目**（答案是群組第一次出現）。流程圖的「1,637 題」和實例 cluster2 的 4 張重複貼圖（資料集本身重複上傳，原始檔 md5 相同），放進論文時圖說都要註明。
