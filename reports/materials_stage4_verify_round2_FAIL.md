# 論文補充材料 階段 4 驗收報告（第 2 次：彙整報告、repo 同步）

> 驗收者：全新的 agent（2026-12-04，約 05:50 之後）。沒有訓練，沒有跑 `materials.py cost / pool / example` 或 `personal_test.py`，沒有讀寫 test 結果，沒有改任何既有檔案；這份報告是唯一新寫入 work3 的檔案。
> 自己的檢查全部做完後，才讀第 1 次的報告 `materials_stage4_verify_round1_FAIL.md`，確認它列的問題有沒有修好。
> 驗收腳本（暫存，scratchpad `C:\Users\USER\AppData\Local\Temp\claude\fe14cbff555e6f57\d373308c-18f8-473c-b611-205a919fdee1\scratchpad\`）：`s4_nums.py`（重算報告裡的數字）、`s4_data.py`（gain 為 0 的特徵、rtrain 題數、處理後實例、重複貼圖 md5）、`s4_route.py`（答不到的題目是哪條路線命中）、`s4_repo.py`（work3 和 repo 逐位元組比對、連結檢查）、`s4_regen.py`（把 `materials.OUT/REP` 指到 scratchpad 的 `regen\`，重跑 `pipeline()`、`pool_report()` 後比對）。

## 結果

| 標準 | 結果 | 證據 |
|---|---|---|
| 4-1 每個數字對到 csv，說明和程式一致 | **FAIL**（只有 1 個數字錯，其餘都對） | **錯的數字：** M1 寫「完整 14 列」，但 `cost_by_method.csv` 有 **15 列**（表裡 8 列，加上括號列的 Random、V2、D、D_A+、S/F、LLM、L1 共 7 列，合計也是 15）。**對得上的部分：** M1 表 8 列（建置秒數、每題毫秒、顯示卡記憶體）都等於 `cost_by_method.csv`；871.04 = 259.576 + 611.464；44.1 毫秒/張、15.1、0.036、11.4 等於 `cost.csv`；919.32 = 871.04 + 42.742 + 1.267 + 4.267（rtrain 前文編碼估計 = 4.065 / 2659 × 2791）；只用 ID 的方法最多 0.33 毫秒/題（< 0.5）；16.668 / 0.33 = 50.5，「約 50 倍」成立；D+ 衰減分數重複約 0.2 毫秒（A+ 步驟 0.244）；`cost_checks.json` 的 1.0 / 0 / 0 一致；LLM 780 毫秒、9.2 GB 等於 `dm3_llm_query_plan.md` 第 103 行（0.78 秒/題）；S/F 192.2 等於 `analysis/personal/test_cost.csv`。M2：群組 gain 佔比由原始 gain 重算是 52.5 / 39.1 / 4.4 / 3.6 / 0.4，特徵數 7 / 6 / 5 / 5 / 1；前三名 51.4 / 27.8 / 8.0，合計 87.2%（寫 87%）；消融表 12 格等於 `ablation_val.csv`；用命中題數重算的下降：id −1.1 / −0.6、other −0.3 / −0.3，和報告一致；visual（15 號反而 +0.3）、ctx（0.1 / 0.0）「幾乎不變」成立。M3：test 表 10 格等於 `errors_test.csv`；60.9% / 23.9%；中位數 198 / 242 天、63/97 和 61/102 等於 `errors.md`；val 33.7 / 21.7；V1 在 new_to_user 的 test R@10 0.1 / 0.8 等於 `personal_tables.md` 第 31 行。M4：rtrain 2,791 題，`rerank_meta_rtrain.json` 中 `r100_dplus ≤ 100` 有 1,637 題，`keep_answered` 的條件（y > 0 的 qid）也得到 1,637 題。M5：1,645 題、2024-09-07、338 / 112、A+ 第 1 名傳 2 次（次數排第 54）、0.1 天；次數第 9 名（8 次、8.1 天）在 A+ 第 5；群大小 1 / 94 / 17；歷史 80 + V2-k 20；四個名次都是 None（答案是群組第一次出現）；第 2 群右邊 4 張貼圖原始檔 md5 都相同（`74247ab577…`）。M6：池大小、474 / 360 題等於 `pool_size_val.csv`；R@10 49.3 → 47.0、53.4 → 52.5、answerable 76.5 → 76.6、69.9 → 70.2、D+ R@100 58.3 → 53.3、62.1 → 58.8 等於 `pool_sensitivity_val.csv`；用命中題數重算（15 號 604 → 576、40 號 766 → 753；A+ τ=7 的 558 / 743 題）：下降 2.3 / 0.9、領先 A+ 3.8 / 1.6 → 1.5 / 0.7、15 號失去的領先佔 28 / 46 = 60.9%（「約 6 成」）；15 號在答不到的題目上命中 29 題、40 號 16 題，全部來自 V2-k（`s4_route.py`），所以「視覺路線偶爾猜中」成立；final > D+ > D_mixed（R@10）在兩種池都成立；40 號 V2 / V2-k 1.6 / 2.4 → 0.7 / 0.6 對調。**說明和程式一致：** D+ 組法等於 `personal.mixed_list`（`dict.fromkeys(hist[:80] + v2k[:50] + pop[:10])[:100]`，再用 V1 補），h / v2 / p = 80 / 50 / 10、τ = 7、k ≤ 3 等於 `configs/personal.json`；A 清單等於 `dict.fromkeys(hist[:50] + pop50)[:100]`；A+ 清單是 `a_plus(歷史) + pop100`，沒有任何候選池過濾，所以「A+ 不受候選池影響」成立；`used_before ≡ user_count > 0`、`seen_in_group ≡ group_count > 0`、`from_hist ≡ used_before` 在 rtrain（279,100 列）和 val（265,900 列）逐列成立；`has_vec` 99.9% 是 1；`near_dup` 只有 1.9%（rtrain）/ 2.3%（val）是 1。「44 毫秒是批次平均」和 `materials.cost`、`embed_images.py`（siglip2 batch 32，含 PIL 讀檔、白底合成）一致。 |
| 4-2 每項材料標出論文章節 | PASS | 一覽表和每節小標都有章節。和計畫、HW3 規格（`hw3_spec.txt` 第 125–136 行章節表、225 行和 316 行的 test 期資訊規則、269 行處理後實例、277 行流程圖、419–452 行 §8 的兩頁）一致：M1 → §8.1 成本；M2 → §8.1 可解釋性、§5 特徵；M3 → §8.2 錯誤分析和第一個改進；M4 → §5 流程圖；M5 → §4 處理後實例；M6 → §3 / §6 洩漏、§9 限制。規格本身把 §8 分成「(1/2) Cost & Interpretability」「(2/2) Case Study & Error Analysis」，報告叫 §8.1 / §8.2，對得上。M1 → §6（硬體）不是規格要求的項目，只是放置建議，不算錯。 |
| 4-3 repo 和 work3 一致，沒有 commit | PASS | repo `exp/sticker-recall`，HEAD 仍是 `6823d01`；`git status`：M `PROGRESS.md`、`README.md`、`scripts/vec/README.md`、`scripts/vec/rerank.py`，其餘都是 untracked，沒有 commit。`materials.py`、`rerank.py`、`analysis/materials/` 11 個檔、`reports/materials/` 15 個檔、6 份 `materials_stage{1,2,3}_verify*.md` 和第 1 次的 stage 4 FAIL 報告，共 34 個檔逐位元組相同，repo 沒有多出的檔案。4 份 `docs/dm3_materials_*.md` 統一換行符號後，plan / acceptance / checklist 相同，result 只差第 4 行連結 `scripts/vec/README.md` → `../scripts/vec/README.md`。4 份 docs、`scripts/vec/README.md`、`README.md`、`PROGRESS.md` 的相對連結全部指到存在的檔案。`scripts/vec/README.md` 的「論文補充材料」一節，把 work3 的 `../../dm3_` 換成 `../../docs/dm3_` 後完全相同。`rerank.py` 相對 HEAD 只多了預設 None 的 `keep` 參數。PROGRESS.md 第 4、5、6、8 列引用的處理後實例、流程圖、候選池敏感度、成本、特徵重要度、錯誤分解都正確；第 6 列「val 最終 R@10 掉 2.3 / 0.9 個百分點，但超過 A+ 的幅度從 3.8 / 1.6 縮到 1.5 / 0.7」和重算一致；舊的「建置時間沒有計時」已經拿掉。`materials.py` 的 docstring 列出全部 8 個子指令，和程式結尾的對照表相同。 |
| 階段 3 之後的修改 | PASS | 看過 `pipeline.png`（3200 × 1540，300 dpi）：分「Built in advance」「At each recommendation」兩段；編碼器寫「used by V2-k, V1 and the features」，沒有指向訓練題目的錯誤箭頭；訓練方塊寫「2,791 questions, 1,637 with the answer in D+ (used)」；D+ 方塊的描述和 `mixed_list` 一致；LightGBM 到分數方塊是虛線；字清楚，沒有重疊。重跑 `pipeline()`、`pool_report()` 到 scratchpad，`pipeline.svg`、`pipeline.png`、`pool_sensitivity.md` 和發表版逐位元組相同。`example.md` §4（「依序串接…去重後截到 100，不足再用 V1 補滿」，歷史 ≥ 80 時 V2-k 只剩 20 個名額）、§7（前 50 張接 30 天熱門，去重取 100）、名次那一行（四個方法都不在前 100 名）都和程式、`example.json` 一致。`pool_sensitivity.md` 結論的數字等於 csv。 |
| C-1 既有檔案沒被改 | PASS | `configs/personal.json` 00:28:40、`models/rerank/reranker.pkl` 00:28:33、`analysis/personal/*` 最晚 00:50:35（`test_run.log`）、`data/personal/*` 最晚 00:50:28、`embeddings/*` 最晚 11-30，都早於本輪開始（約 04:30）。work3 的 `analysis/personal/test_run.log` 只有一份（其他同名檔在 `analysis/vector_recall/` 底下，是前幾輪的）。 |
| C-2 新輸出位置 | PASS | 04:30 之後 work3 改過的檔案（不含 `.venv`、repo 副本、`analysis/materials/`、`reports/materials/`、`data/materials/`）只有 `dm3_materials_{plan,checklist,result}.md`、`reports/materials_stage*_verify*.md`、`scripts/vec/{materials.py,README.md,rerank.py}`，都是計畫裡的文件和程式，不是輸出。`materials.py` 在 05:48:07 改過（晚於 result.md），但 repo 副本相同，重跑 `pipeline()` / `pool_report()` 的結果也和發表版相同。 |

## 發現的問題

會讓 4-1 FAIL 的只有第 1 點，只要改 `dm3_materials_result.md`（改完同步到 repo 的 `docs/`）：

1. **M1「完整 14 列」應該是 15 列。** `cost_by_method.csv` 有 15 列：Random、MostPop、UserFreq、A (ID only)、V1、V2、D (last round)、A+、D_A+、V2-k、D+、final、S/F、LLM、L1。

不影響 PASS/FAIL，但建議一起改的說法：

2. **開頭「所有數字都來自 `analysis/materials/` 的 csv」不精確。** A+ 的 45.5 / 51.8 來自 `analysis/personal/val_A+.csv`，消融來自 `ablation_val.csv`，V1 的 0.1 / 0.8 來自 `reports/personal_tables.md`，LLM 和 S/F 的時間來自前幾輪的檔案。正文都有註明出處，建議開頭改成「來自 `analysis/materials/` 的 csv，或文中註明的檔案」。
3. **M3「出題者越不活躍，這類題目比例越高」在 test 40 號不是單調的。** `errors_test.csv`：0–4 次 37.7%、5–19 次 19.2%、20–99 次 23.8%、100 次以上 17.8%。test 15 號和 val 兩組都是單調的。建議寫「大致越高」，或限定 15 號。
4. **M6 最後一點「seen 池下 V2 / V2-k 在這類題目的 R@100 反而略升」的「這類題目」沒有明確的指涉。** 前一句講的是全部題目的 R@10，但 R@100 略升只發生在 answerable 題目（15 號 V2 5.9 → 7.0、V2-k 1.9 → 2.1；40 號 9.2 → 10.3、3.6 → 3.9）。全部題目的 R@100 是下降的（例如 15 號 V2 7.8 → 4.3）。建議改成「答案出題前在群組出現過的題目」，和 `pool_sensitivity.md` 的寫法一致。
5. **M2 gain 為 0 的 7 個特徵只解釋了 5 個。** `from_pop`、`from_v1` 沒有說明，而且它們不是常數（val 有 6.9% / 22.3% 的列是 1）。四個 `from_*` 是 one-hot（每列剛好一個是 1），`from_hist` 又等於 `used_before`，所以這兩個的資訊大多能由 `dplus_pos` 和其他特徵推出。另外 `near_dup` 的定義就是 `nn_hist_sim ≥ 0.98`（`rerank.features`），說它「被 `nn_hist_sim` 涵蓋」會比「幾乎沒有變化」更準確。

## 第 1 次驗收的問題是否修好

讀了 `materials_stage4_verify_round1_FAIL.md`：
- 問題 1（group 3.7% → 3.6%）：已修。
- 問題 2（拿掉 other「0.4 / 0.3」→「0.3 / 0.3」）：已修，報告也寫明「命中題數相減再除以題數」的算法。
- 問題 3（「排序不變」）：已改成「最終 > D+ > D_mixed 的順序在兩種候選池下都不變；40 號的 V2 和 V2-k 在新規則下順序對調」，也加上了和 A+ 的差距。
- 建議 4（44 毫秒）：已改成「批次編碼的平均是每張 44 毫秒，單張沒有另外量」。
- 建議 5（has_vec、near_dup）：已改成「幾乎沒有變化」（另見上面第 5 點）。
- 建議 7（60.9% 的指涉）、建議 8（A+ 的例子）、建議 9（docstring）：都已修。
- 建議 6（CRLF）：不需要修，比對時已統一換行符號。

## 備註（論文讀者要注意的地方）

- **候選池洩漏要用相對的寫法。** 整體 R@10 只掉 2.3 / 0.9，但超過 A+ 的幅度從 3.8 / 1.6 縮到 1.5 / 0.7，15 號的領先約 6 成來自群組裡第一次出現、只有 V2-k 猜得到的答案（29 題，全部由 V2-k 帶進候選）。seen 池下是否仍顯著勝過 A+ 沒有做 bootstrap，不能寫「顯著」。
- **M2 和 §8.1「可解釋性」：** 規格的例子是檢查推薦理由是否忠於輸入資料，我們的方法不產生推薦理由。特徵重要度只能說明模型靠什麼排序，論文要說清楚。gain 不等於貢獻，引用時要和消融並列。
- **成本每一步只量一次。** 模型載入 259.6 秒是冷啟動；44 毫秒/張含 PIL 讀檔和合成白底；D+ 和最終方法的推論時間是上限。「新貼圖只要增量編碼」是做法上可行，但 `embed_images.py` 目前沒有增量模式（siglip2 會重新編碼全部貼圖），論文不要寫成已經實作。
- **M3 的天數中位數 198 / 242 天只有 11 / 2 題**，40 號只有 2 題，「多半很久沒用」對 40 號的支持很弱，引用時要附題數。
- **處理後實例是一題全部方法都沒命中的題目**（答案是群組第一次出現）。cluster 2 的 4 張貼圖是資料集裡重複上傳的同一個檔案（md5 相同），圖說要註明。流程圖的「1,637 題」是答案在 D+ 裡、真正拿來訓練的 rtrain 題目，圖說也要寫清楚。
- PROGRESS.md 把候選池敏感度放在 §6 那一列，結果報告寫 §3 / §6 / §9，兩者不衝突，寫論文時選一處詳寫、其他地方引用即可。
