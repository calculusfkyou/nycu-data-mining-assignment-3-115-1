# 論文補充材料 階段 4 驗收（第 3 次）

> 驗收對象：`dm3_materials_result.md`、repo 同步（`nycu-data-mining-assignment-3-115-1`，branch `exp/sticker-recall`）。
> 方法：只讀檔案、重算統計。沒有跑訓練、`materials.py cost / pool / example`、`personal_test.py`。重算用的暫存程式都在 scratchpad（`s4r3_nums.py`、`s4r3_model.py`、`s4r3_ex.py`、`s4r3_dup.py`、`s4r3_regen.py`、`s4r3_links.py`）。自己的檢查做完後，才讀第 1、2 次的 FAIL 報告。

## 結果

| 驗收標準 | 結果 | 證據 |
|---|---|---|
| 4-1 每個數字對到 csv，說明和程式一致 | **FAIL**（數字全部正確，只有 1 句對程式的說明不對，見「發現的問題」1） | **M1**：8 列表格等於 `cost_by_method.csv`。`cost_by_method.csv` 有 15 列，文中寫 15 列，列名也對。871.04 = 259.576 + 611.464；919.32 = 871.04 + 42.742 + 1.267 + 4.27（估計值 = 4.065 / 2659 × 2791 = 4.267）。A+ 0.330 = (0.012 + 0.202 + 0.65 + 0.014) / 2659；D+ 13.538、最終 16.668 = (4.065 + 40.159 + 0.095) / 2659，都由 `cost.csv` 逐步加總重算得到。15.1、0.036、11.4、44.1 毫秒/張、259.6 / 611.5 秒都對。16.668 / 0.33 = 50.5，「約 50 倍」成立。`cost_checks.json` 的 1.0 / 0 / 0 正確。LLM 780 毫秒、9.2 GB 對到 `dm3_llm_query_plan.md` 第 103 行（0.78 秒）；192.2 對到 `analysis/personal/test_cost.csv`。`embed_images.py` 確實沒有「只編碼新貼圖」的模式（只有 qwen3vl-mf 會重算動態貼圖），文中「不要寫成已經實作」正確。重新產生 `cost_by_method.csv` 到 scratch，和存檔逐位元組相同。**M2**：gain 佔比 52.5 / 39.1 / 4.4 / 3.6 / 0.4（group 用 gain 直接算是 3.645%）；前三名 51.4 + 27.8 + 8.0 = 87.2%；7 個 gain 為 0 的特徵正確；各群組特徵數 7 / 6 / 5 / 5 / 1 等於 `rerank.GROUPS_OF`。消融表 10 格等於 `ablation_val.csv` ×100。用命中題數相減：id 1.06 / 0.56 → 寫 1.1 / 0.6 正確；other 0.33 / 0.35 → 寫 0.3 / 0.3 正確；visual 15 號 −0.33（上升）、40 號 0，ctx 0.08 / 0，「幾乎不變」成立。gain 為 0 的特徵在 `rerank_feats_val.npz`（265,900 列）和 `rerank_feats_rtrain.npz`（279,100 列）逐列檢查：`used_before` = `user_count`>0、`seen_in_group` = `group_count`>0、`from_hist` = `used_before`，不一致都是 0 列；`has_vec` 平均 0.9988 → 99.9%；`near_dup` = `nn_hist_sim` ≥ 0.98，0 列不一致（定義在 `rerank.py` 第 131 行）；val 的 `from_pop` 6.86%、`from_v1` 22.29%，寫 7% / 22% 正確。模型 `reranker.pkl` 是 (c) lightgbm，num_trees = 100、num_leaves = 15。**M3**：test 表 10 格等於 `errors_test.csv`；60.9 / 23.9 正確；15 號 60.9 → 42.2 → 33.9 → 23.9 是單調遞減；40 號 37.7、19.2、23.8、17.8 不是單調遞減，文中也這樣寫。198 / 242 天：從 `data/materials/errors_test_questions.csv` 重算，15 號 11 題的中位數是 197.9（11 題都超過 30 天，10 題超過 100 天，「多半很久沒用」成立），40 號 2 題是 311.3 和 172.1，中位數 241.7。63/97、61/102 等於 `errors.md`。V1 new_to_user 的 test R@10 0.1 / 0.8 等於 `reports/personal_tables.md` 第 31 行。val 33.7 / 21.7 正確。**M4**：2,791 題；`rerank.keep_answered` 留下 1,637 題（自己跑過）；15 葉、100 棵樹；h 80、v2 50、p 10、k ≤ 3、τ 7 等於 `configs/personal.json`；D+ 的描述和 `personal.mixed_list` 一致（`dict.fromkeys(hist[:80] + v2k[:50] + pop[:10])[:100]`，再用 V1 補）。看過 PNG，大小 3200×1540。**M5**：`rerank_meta_val.json` 中 prior_sends ≥ 20 的有 1,645 題；這一題 cat = new、338 次、112 張；A+ 第 1 名 2 次、依次數第 54、0.1 天；依次數第 9（8 次、8.1 天）排 A+ 第 5；3 群 1 / 94 / 17 張；存檔特徵的 from_* 加總是歷史 80、V2-k 20、熱門 0、V1 0。第 2 群右邊 4 張的原始 `images/*.webm` md5 都是 203ee1e0…，取出的影格 png 也都相同（74247ab5…），確實逐位元組相同。**M6**：表格 12 格等於 `pool_size_val.csv` 和 `pool_sensitivity_val.csv`（40 號 0.5255 顯示為 52.5，和 `pool_sensitivity.md` 相同）。命中題數：15 號 final 604 → 576，A+（`val_A+.csv` τ = 7：0.4551 → 558）；40 號 766 → 753，A+ 0.5185 → 743。所以下降 28/1226 = 2.28、13/1433 = 0.91 → 2.3 / 0.9；超過 A+ 46/1226 = 3.75、23/1433 = 1.61 → 3.8 / 1.6；seen 池下 18/1226 = 1.47、10/1433 = 0.70 → 1.5 / 0.7；15 號 (46−18)/46 = 0.609 → 「約 6 成」成立（40 號是 0.565）。full 池中答不到的題目命中 29 / 16 題，seen 池是 0；answerable 題目 +1 / +3，所以「下降幾乎都來自答不到的題目」成立。R@10 的最終 > D+ > D_mixed 在兩組、兩種池下都成立；40 號 V2 / V2-k 由 1.6 / 2.4 變成 0.7 / 0.6，15 號沒有對調。R@100 在 answerable 類別 4 格都上升（15 號 5.9→7.0、1.9→2.1；40 號 9.2→10.3、3.6→3.9），all 類別 4 格都下降，和文中說法一致。A+ 不受候選池影響：A+ 只用 decay 歷史和 30 天熱門，不經過候選池。 |
| 4-2 每項材料標出論文章節 | PASS | 一覽表和每節標題都有章節：M1 §8.1、§6；M2 §8.1、§5；M3 §8.2；M4 §5；M5 §4；M6 §3 / §6、§9。和計畫表一致，也和 HW3 規格一致（`hw3_spec.txt` 第 128–134 行的章節表；§4「processed example」第 129、253 行；§5「pipeline diagram、built in advance / at each」第 130、277、291 行；§6「No leakage」第 316–328 行；§3 的扣分項第 240 行；§8.1 成本和可解釋性第 419–441 行；§8.2 錯誤分析和第一個要試的改進第 446–452 行）。規格沒有提到 §6 的硬體，但寫在 §6 是合理的補充。 |
| 4-3 repo 和 work3 一致、沒有 commit | PASS | HEAD 還是 `6823d01`，branch `exp/sticker-recall`，改動都沒有 commit（4 個 M、其餘是 ??）。`scripts/vec/materials.py`、`rerank.py`、`analysis/materials/` 13 個檔、`reports/materials/` 14 個檔、`reports/materials_stage{1,2,3}_verify*.md` 6 個檔、`materials_stage4_verify_round{1,2}_FAIL.md`，共 35 個檔用 `cmp` 比對，全部相同；repo 這兩個資料夾沒有多出的檔案。`docs/dm3_materials_{plan,acceptance,checklist}.md` 去掉 CR 後和 work3 完全相同；`result.md` 只差一個連結（`scripts/vec/README.md` → `../scripts/vec/README.md`）。repo `scripts/vec/README.md` 和 work3 只差 4 行，都是文件連結加上 `docs/`；materials 這一節除了連結以外完全相同。7 個文件（4 個 docs、`scripts/vec/README.md`、`README.md`、`PROGRESS.md`）共 48 個相對連結，都指向 repo 裡存在的檔案，沒有指到 repo 外面，也沒有被 `.gitignore` 忽略。`PROGRESS.md` 的評分表：§4 連到 example.md（主方法和 A、MostPop 同一題，正確）；§5 連到 pipeline.png；§6 的 2.3 / 0.9、3.8 / 1.6 → 1.5 / 0.7 和上面重算的結果一致；§8 連到成本、特徵重要度、錯誤分解和這份結果報告。`README.md` 加了這份結果報告的連結。 |
| 階段 3 之後的修改 | PASS | 看過 `pipeline.png`：上段的編碼器不再有箭頭指到訓練題目（改成「used by V2-k, V1 and the features」）；訓練題目的方塊寫了「2,791 questions, 1,637 with the answer in D+ (used)」；D+ 方塊寫了「in order, dedupe, cut at 100, fill gaps with V1」；新增了「LightGBM score -> top-10」方塊，模型用虛線連到這個方塊；V2-k 改寫成「nearest stickers u never sent」。example.md §4 寫了截斷的規則和這一題的來源（history 80、V2-k 20）；§7 改成「前 50 張，後面接 30 天熱門，去重後取 100 張」，和 `materials.example` 的 `dict.fromkeys(r['hist'][:50] + r['pop'])[:100]`、`recall_vec` 的 A_id 一致；答案名次那一行的「不在前 100 名」對應 `example.json` 的 ranks 全是 null（不在該方法的 100 張清單裡）。`pool_sensitivity.md` 加了「結論」兩點，數字正確。在 scratch 重新執行 `pipeline()`、`pool_report()`、`cost_summary()`，產生的 `pipeline.png`、`pipeline.svg`、`pool_sensitivity.md`、`cost_by_method.csv` 和存檔逐位元組相同。 |
| C-1 既有檔案沒被改 | PASS | `configs/personal.json` 00:28:40、`models/rerank/reranker.pkl` 00:28:33；`analysis/personal/`、`embeddings/`、`data/personal/` 最新的檔案是 00:50。這些路徑下沒有任何檔案晚於 04:30。`analysis/personal/test_run.log` 只有一份。 |
| C-2 新輸出只在允許的位置 | PASS | work3 裡晚於 04:25 的檔案（不含 .venv、__pycache__、.git）只有：`analysis/materials/`、`reports/materials/`、`data/materials/`，4 個 `dm3_materials_*.md`、`reports/materials_stage*_verify*.md`、`scripts/vec/{materials.py,rerank.py,README.md}`，以及 repo 的同步副本。這些都是計畫允許的位置。`rerank.py` 的改動就是計畫寫的 `keep=None` 參數。 |

## 發現的問題

會讓 4-1 FAIL 的只有第 1 點。只要改 `dm3_materials_result.md` 的一句話，再同步到 repo 的 `docs/`：

1. **M4 最後一句「數字都從 `configs/personal.json` 和程式讀出來，不是手抄的」不正確。** 圖上有一部分數字是直接寫在 `materials.pipeline()` 字串裡的常數，包括：`'15: 9,178  40: 4,912'`（第 348 行）、`'1152-d'`（第 349 行）、`'2024-04-01 ~ 06-30'`（第 350 行）、`'tuned on val (2024-07 ~ 09)'`、`'30 days before t'`、`'cut at 100'`。這些值我都核對過，是正確的（等於 `pool_size_val.csv` 的 full_pool、`RTRAIN_START` / `TRAIN_END`、SigLIP 2 的維度），但它們是手抄進程式的。真正從設定檔和程式讀出來的是 τ、k、h / v2 / p、葉數、樹數、特徵數、N = 3、2,791 / 1,637。建議改成：「超參數（τ、k、h / v2 / p、葉數和樹數、各群組特徵數）和 2,791 / 1,637 是從 `configs/personal.json`、程式和存檔讀出來的；候選池大小、向量維度和日期範圍是寫在程式裡的常數，已核對正確。」

不影響 PASS / FAIL，建議一起改：

2. **開頭說「百分比都是『題目比例 × 100』」，但 M2 的百分比不是題目比例。** 「gain 佔比 52.5%」是 gain 的比例；「99.9% 的候選」「7% 和 22% 的候選」是候選列的比例，而且 7% 和 22% 是四捨五入到整數。建議把開頭改成「除非另外註明」，或在 M2 註明單位。
3. **M6「最終 > D+ > D_mixed 的順序在兩種候選池下都不變」沒有寫是哪個指標。** R@10 和 NDCG@10 都成立。R@100 是最終 = D+（重排不改變候選）。MRR 在 40 號兩種池下都是最終略低於 D+（full 0.3465 < 0.3471，seen 0.3434 < 0.3446）。建議加上「（R@10）」。
4. 流程圖左上「Sticker images 15: 9,178 40: 4,912」是兩組各自的候選池大小（整段期間），不是編碼器處理的 13,851 張。階段 3 已經提過這一點，圖沒有改，結果報告也沒有說明。建議在 M4 或圖說加一句，而且不要把兩個數字相加（兩組有共用的貼圖）。

## 前兩次驗收的問題是否修好

自己的檢查做完後才讀 `materials_stage4_verify_round1_FAIL.md` 和 `round2_FAIL.md`：
- 第 1 次的 1～3（group 3.6%、other 0.3 / 0.3、「排序不變」改成明確的順序並加上和 A+ 的差距）：都已修，這次重算結果一致。
- 第 2 次的 1（15 列）：已修。2（開頭的數字出處）：已改成「主要來自……引用其他檔案的數字會在該處註明」。3（40 號不是單調遞減）：已修。4（R@100 略升的指涉）：已改成「答案出題前在群組出現過的題目」，並寫出全部題目是下降。5（`from_pop`、`from_v1`、`near_dup`）：已補上說明，數字正確。
- 階段 3 報告的問題 1、2、3、4(a)(b)、5 和 pool_sensitivity 的結論都已修；4(c) 沒有修（見上面第 4 點）。

## 備註（寫論文時要注意的地方）

- **M6 要放在 §6 或 §7，§9 只引用。** HW3 規格的 §9 寫「No new results」。結果報告建議「在 §3 或 §9 說明……並引用這張表」：表格和數字放在 §6（leakage）比較安全，§9 只寫一句限制。
- **M6 的 A+ 差距縮小沒有顯著性檢定。** seen 池下最終方法比 A+ 只多 1.5 / 0.7 個百分點（18 / 10 題），報告已經註明沒有做 bootstrap。論文不要寫成「在 seen 池下仍顯著較好」。40 號的「約 6 成」是 0.565，報告只寫了 15 號，這是正確的。
- **M3「改進重排就能直接變成命中」**：前提是這些答案已經在 D+ 候選裡。這是改進的空間，不是保證的收益。
- **M1 每一步只量了一次**，D+ 和最終方法的推論時間是上限，SigLIP 2 的 259.6 秒是冷啟動載入。論文要寫成「單次量測」。
- **M2 的 gain 不等於貢獻**（報告已經寫了）。另外，15 號拿掉 group 群組掉 0.49 個百分點，比拿掉 other（0.33）還多，但 group 的 gain 只有 3.6%。用 gain 排序來說明「哪個群組重要」要很小心。
- **M5 的實例是一題全部沒命中的題目**，而且第 2 群有 4 張重複上傳的貼圖。放進論文時圖說要註明；要展示重排的效果，請用 `reports/personal_cases.md`。
- 結果報告如果依第 1 點修改，要重新同步 `docs/dm3_materials_result.md`，保留 `../scripts/vec/README.md` 這個連結改寫。
