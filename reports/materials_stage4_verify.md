# 論文補充材料 階段 4 驗收報告（彙整報告、repo 同步）第 4 輪

> 驗收者：全新的獨立 agent（2026-12-04）。沒有訓練，沒有跑 `materials.py cost / pool / example` 或 `personal_test.py`，沒有讀寫 test 結果，沒有改任何既有檔案。這份報告是唯一新寫入 work3 的檔案。
> 驗收腳本（暫存）：`C:\Users\USER\AppData\Local\Temp\claude\fe14cbff555e6f57\d373308c-18f8-473c-b611-205a919fdee1\scratchpad\` 下的 `s4r4_data.py`（特徵、常數、實例）、`s4r4_regen.py`（重新產生到暫存資料夾再比對）、`s4r4_repo.py`、`s4r4_readme.py`（repo 比對和連結）。
> 前三輪的 FAIL 報告是在自己的檢查全部做完之後才讀，只用來確認舊問題已修。

## 結果

| 標準 | 結果 | 證據 |
|---|---|---|
| 4-1 每個數字對得到出處，說明和程式一致 | PASS | 逐項重算見下一節。M1：15 列、871.04 = 259.576 + 611.464、919.32 = 871.04 + 42.742 + 1.267 + 估計 4.27、各方法毫秒和 GPU 峰值、16.668 / 0.33 = 50.5 倍，都和 `cost.csv`、`cost_by_method.csv` 相同；LLM 0.78 秒、9.2 GB 對得到 `dm3_llm_query_plan.md` 第 103 行；192.2 對得到 `analysis/personal/test_cost.csv`。M2：gain 佔比（group 4815.03 / 132081.62 = 3.6%）、前 3 名 87%、7 個 gain 為 0 的特徵、消融表 10 格都對；「掉幾個百分點」用命中題數算：id 13/1226 = 1.1、8/1433 = 0.6；other 4/1226 = 0.3、5/1433 = 0.3。M3 表 10 格和活躍程度比例都對。M6：R@10 掉 28/1226 = 2.3、13/1433 = 0.9；A+（`val_A+.csv` τ = 7：0.4551、0.5185，命中 558 / 743 題）差距 46/1226 = 3.8 → 18/1226 = 1.5、23/1433 = 1.6 → 10/1433 = 0.7；(46 − 18) / 46 = 0.61，「約 6 成」成立。說明文字的核對見下面。有 3 個不影響判定的小問題（見「發現的問題」）。 |
| 4-2 每項材料標出論文章節 | PASS | 一覽表和每節標題都有章節。M1 §8.1、§6（硬體）；M2 §8.1、§5；M3 §8.2；M4 §5；M5 §4；M6 §3 / §6，§9 只引用。和計畫的「對應評分」欄一致（M2 計畫寫 §8.1，報告多加 §5，合理）。和 HW3 規格一致：§3 的 Rule 和 §6 的 No leakage 都是 test 期資訊不能進處理後資料；§4 要 processed example；§5 要 pipeline diagram；§8（1/2）是 Cost & Interpretability，§8（2/2）是 error analysis 和第一個要試的改進；§9 寫「No new results」，所以 M6 表不放 §9 是對的。 |
| 4-3 repo 副本和 work3 一致、沒有 commit | PASS | repo `exp/sticker-recall` 的 HEAD 仍是 6823d01（2026-12-04 04:21:53），`git status` 只有修改和未追蹤的檔案，沒有新 commit，沒有被 .gitignore 擋掉的材料檔。逐位元組比對 36 個檔：`scripts/vec/materials.py`、`scripts/vec/rerank.py`、`analysis/materials/` 全部、`reports/materials/` 全部、9 份 `reports/materials_stage*_verify*.md`（不含本報告），全部相同，repo 這幾個資料夾也沒有多出來的檔。`docs/dm3_materials_{plan,acceptance,checklist,result}.md` 去掉 CR 後，把 work3 版的非 `dm3_` 相對連結加上 `../`，4 份都完全相同。連結：4 份 docs（共 10 個）、repo `README.md`（12 個）、`PROGRESS.md`（21 個）、`scripts/vec/README.md`（6 個）全部指到存在的檔案。`scripts/vec/README.md` 的「論文補充材料」一節，把 work3 的 `../../dm3_materials_` 換成 `../../docs/dm3_materials_` 後完全相同。`PROGRESS.md` 評分表第 4、5、6、8 列引用的材料和數字（實例含 A、MostPop 同一題；流程圖另有 SVG；R@10 掉 2.3 / 0.9、超過 A+ 3.8 / 1.6 → 1.5 / 0.7；成本、特徵重要度、錯誤分解、LLM 0.78 秒 / 9.2 GB）都正確。 |
| 流程圖和產生的報告 | PASS | 看過 `pipeline.png`（3200 × 1540，300 dpi）：「Sticker images」方塊現在是「13,851 encoded; pools 15: 9,178, 40: 4,912; animated: middle frame」，4 行都在框內，沒有重疊，箭頭沒有穿過文字，兩段標題清楚。在暫存資料夾重新跑 `pipeline()`、`pool_report()`、`cost_summary()`，`pipeline.png`、`pipeline.svg`、`pool_sensitivity.md`、`cost_by_method.csv` 都和存檔逐位元組相同。`example.md` §4 寫「依序串接歷史前 80、V2-k 前 50、熱門前 10，去重後截到 100，不足 100 再用 V1 補滿」，和 `pp.mixed_list` 相同，這一題的來源 history 80、V2-k 20 和存檔特徵的 `from_*` 相同；§7 寫「後面接 30 天熱門，去重後取 100 張」，和 `example()` 的 `dict.fromkeys(hist[:50] + pop)[:100]` 相同；名次那一行 4 個都是「不在前 100 名」，和 json 的 None 一致。`pool_sensitivity.md` 結論兩點都和 csv 一致。`example.json` 和階段 3 驗收前的備份（scratchpad `example_old.json`）雜湊相同，「資料檔不變」成立。 |
| C-1 既有檔案沒被改 | PASS | `configs/personal.json` 00:28:40、`models/rerank/reranker.pkl` 00:28:33、`analysis/personal/` 最新是 `test_run.log` 00:50:35、`data/personal/` 最新是 `rerank_meta_test.json` 00:50:28、`embeddings/` 最新是 11/30 15:44，都早於本輪（約 04:30）。`analysis/personal/test_run.log` 只有一份（其他同名檔在前幾輪的 `analysis/vector_recall/` 和 repo 副本）。`scripts/vec/__pycache__` 在 04:30 之後沒有寫入。 |
| C-2 新輸出位置 | PASS | work3（不含 `.venv` 和 repo 副本）04:30 之後改過的檔案只有：`analysis/materials/`、`reports/materials/`、`data/materials/`（含 `seenpool/`）、`dm3_materials_{plan,checklist,result}.md`、`reports/materials_stage*_verify*.md`、`scripts/vec/{materials.py,rerank.py,README.md}`，都在允許範圍內。 |

## 4-1 說明文字的核對

- **M4 那一點的說法正確。** `pipeline()` 從設定檔讀 τ（stage1）、h / v2 / p / k_max（stage2）、葉數和樹數（stage3.params），從程式讀各群組特徵數（`rr.GROUPS_OF`）和 N = 3（`SIG_CFG`），從存檔讀 2,791（`rerank_meta_rtrain.json` 題數）和 1,637（`r100_dplus <= 100` 的題數）。1,637 也等於對 `rerank_feats_rtrain.npz` 跑 `rr.keep_answered` 留下的題數。報告說是常數的那幾個，確實是寫在字串裡，而且都正確：索引 csv 13,851 列、向量 (13851, 1152)、`pool_size_val.csv` 的 full_pool 9,178 / 4,912、`RTRAIN_START = 2024-04-01` 到 `TRAIN_END = 2024-07-01`（不含）、val 到 `VAL_END = 2024-10-01`、熱門是 `pop_cutoff` 的一個月視窗。9,178 + 4,912 = 14,090 > 13,851，所以兩群一定有共用的貼圖，報告的說法成立。
- **M6 的順序：** R@10 的最終 > D+ > D_mixed，兩組、兩種池都成立（15 號 49.3 > 45.5 > 27.5、47.0 > 43.6 > 25.8；40 號 53.4 > 51.9 > 30.9、52.5 > 50.6 > 30.3）。40 號 MRR 最終低於 D+（full 0.3465 < 0.3471，seen 0.3434 < 0.3446），15 號沒有這個例外。40 號 V2 / V2-k 1.6 / 2.4 → 0.7 / 0.6 正確，15 號沒有對調。answerable 的 V2 / V2-k R@100 4 個都上升、all 的 4 個都下降。final 在 answerable 題目上 575 → 576 題（15 號），下降幾乎都來自答不到的題目，正確。
- **gain 為 0 的特徵：** 在 val（265,900 列）和 rtrain（279,100 列）上逐列確認 `used_before` = `user_count` > 0、`seen_in_group` = `group_count` > 0、`from_hist` = `used_before`、`near_dup` = `nn_hist_sim` ≥ 0.98；`has_vec` 平均 0.9988（99.9%）；val 的 `from_pop` 6.9%、`from_v1` 22.3%（報告寫約 7%、22%，並註明四捨五入到整數）。
- **M3：** 15 號 0–4 次 60.9%、100 次以上 23.9%，4 段遞減；40 號 37.7、19.2、23.8、17.8 不是單調，報告有寫。11–20 名 63/97、61/102，中位數 198 / 242 天，都和 `errors.md` 相同。V1 在 new_to_user 的 test R@10 0.1 / 0.8 和 `reports/personal_tables.md` 相同。
- **M5：** val 出題前傳過 ≥ 20 次的題目從 `hist_val.jsonl` 數是 1,645；338 次、112 張；A+ 第 1 名 2 次、依次數第 54、0.1 天；依次數第 9（8 次、8.1 天）在 A+ 第 5；3 群 1 / 94 / 17（合計 112）；D+ 來源 80 + 20；答案類別 new，不在候選。第 2 群右邊 4 張的檔案 md5 相同，大小相同。
- **其他：** `embed_images.py` 確實沒有增量模式，報告寫「不要寫成已經實作」，正確。M1 的「D+ 衰減分數算兩次（約 0.2 毫秒/題）」對應 A+ 步驟 0.244 毫秒/題，合理。A+ 只由歷史和 30 天熱門組成，兩者都是出題前群組出現過的貼圖，所以 seen 池不影響 A+，說法成立。

## 發現的問題（都不影響 PASS，建議寫論文時修正）

1. **M5「熱門和 V1 沒進來，因為歷史已經佔滿 80 個名額」的原因只講了一半。** 歷史 80 張之後還有 20 個名額，是 V2-k（排除使用者傳過的貼圖，所以 50 張都不重複）把它們填滿，清單在 100 截斷，熱門排在 V2-k 後面所以進不來。`example.md` §4 的寫法是對的。建議改成「歷史 80 張加上 V2-k 20 張已經填滿 100 張」。
2. **M4 列出的常數不是全部。** 圖上的「cut at 100」「top-10」「animated: middle frame」也是寫在 `pipeline()` 字串裡的常數（值都正確）。報告沒有說兩份清單是完整的，所以不算錯，但如果要寫得精確，可以加上「100 張、前 10 名」。
3. **`from_hist` = `used_before` 是資料上的等價，不是定義上的等價。** `from_hist` 是「候選在歷史前 80 張」，`used_before` 是「使用者傳過」。使用者傳過、但排在歷史第 80 名之後的貼圖，如果剛好從熱門路線進來，兩者就會不同。val 和 rtrain 都沒有出現這種情況，所以 gain 為 0 的解釋成立。論文要寫的話，建議寫成「在資料上相同」。

## 前三輪的問題是否修好

- 第 1 輪：group 3.6%、other 0.3 / 0.3、「排序不變」改成明確的順序並加上和 A+ 的差距、44 毫秒、has_vec / near_dup、60.9% 的指涉、A+ 例子、docstring：都已修，這次重算一致。
- 第 2 輪：15 列、開頭的出處說明、40 號不是單調、R@100 略升的指涉、`from_pop` / `from_v1` / `near_dup`：都已修。
- 第 3 輪：M4「數字都從設定檔讀出」已改成分開列出讀出的值和常數（見上面第 2 點的小補充）；開頭已註明 gain 佔比和候選比例另外標示；M6 順序已加上「R@10」和 40 號 MRR 的例外；流程圖已改成「13,851 encoded; pools 15: 9,178, 40: 4,912」，報告也說明兩組有共用的貼圖、不要相加；§9 只引用。

## 備註（給論文讀者的說明建議）

- **流程圖要用兩欄寬度（`figure*`）。** 圖原寬 10.7 英寸（3200 px、300 dpi），一般字是 9.1 pt。縮到 ACL 單欄（約 3.0 英寸）只剩約 2.6 pt，看不清楚；放兩欄寬（約 6.3 英寸）約 5.4 pt，粗體標題約 6.2 pt，勉強可讀。如果一定要放單欄，要把字放大或把圖改成直的。階段 3 報告說「單欄寬度沒問題」，這一點不正確。
- **「30 days」實際上是一個日曆月。** `pop_cutoff` 從上個月的同一天算到出題當天 0 點（不含出題當天），所以是 28–31 天。論文可以寫「出題日之前一個月」，或註明約 30 天。
- **M6 要用相對的寫法。** 整體 R@10 只掉 2.3 / 0.9 個百分點，但超過 A+ 的幅度從 3.8 / 1.6 縮到 1.5 / 0.7（18 / 10 題），seen 池下是否仍顯著勝過 A+ 沒有做 bootstrap。表放 §3 或 §6，§9 只寫一句限制。
- **M3「這是目前方法的上限」**：指的是依賴歷史和熱門的路線。最終方法的視覺路線偶爾能猜中「群組第一次出現」的答案（val 15 號有 29 題），所以不是完全答不到。「改進重排就能直接變成命中」是改進空間，不是保證的收益。198 / 242 天的中位數只有 11 / 2 題，引用時要附題數。
- **M2 和 §8.1 的「可解釋性」**：規格的例子是檢查推薦理由是否忠於輸入資料，我們的方法不產生推薦理由。特徵重要度只能說明模型靠什麼排序，而且 gain 不等於貢獻（15 號拿掉 group 群組掉 0.5 個百分點，比 other 的 0.3 多，但 gain 只有 3.6%），引用時要和消融並列。
- **M1 每一步只量一次**，259.6 秒是冷啟動載入，D+ 和最終方法的推論時間是上限，論文要寫成單次量測。
- **M5 的實例是一題所有方法都沒命中的題目**，第 2 群有 4 張是資料集裡重複上傳的同一個檔案，圖說要註明。要展示重排的效果，請引用 `reports/personal_cases.md`。
