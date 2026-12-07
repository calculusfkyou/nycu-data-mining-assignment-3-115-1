# 論文補充材料：結果

> 對應 [計畫](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/blob/exp/sticker-recall/docs/dm3_materials_plan.md)、[驗收標準](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/blob/exp/sticker-recall/docs/dm3_materials_acceptance.md)、[確認清單](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/blob/exp/sticker-recall/docs/dm3_materials_checklist.md)。
> 這一輪只補材料，沒有改任何已有的模型、設定和結果，test 沒有重跑。數字主要來自 `analysis/materials/` 的 csv 和 json（產生指令見 [scripts/vec/README.md](../scripts/vec/README.md)）；引用其他檔案的數字會在該處註明出處。
> 召回、命中和錯誤類別的百分比都是「題目比例 × 100」，四捨五入到小數 1 位；gain 佔比和候選比例另外註明。

## 一覽

| # | 材料 | 論文章節 | 檔案 |
|---|---|---|---|
| M1 | 建置和推論成本 | §8.1（成本比較）、§6（硬體） | `analysis/materials/cost.csv`、`cost_by_method.csv`、`cost_checks.json` |
| M2 | 排序模型特徵重要度 | §8.1（可解釋性）、§5（特徵說明） | `analysis/materials/feature_importance.csv` |
| M3 | 錯誤分解 | §8.2（錯誤分析、第一個要試的改進） | `analysis/materials/errors_{val,test}.csv`、`reports/materials/errors.md` |
| M4 | 流程圖 | §5（必備流程圖）、簡報 | `reports/materials/pipeline.{png,svg}` |
| M5 | 處理後實例 | §4（主方法和 baseline 各一個處理後的實例） | `reports/materials/example.md`、`example_*.png`、`analysis/materials/example.json` |
| M6 | 候選池敏感度 | §3 / §6（test 期資訊不能進處理後資料；表放這裡）、§9 只引用（作業規定 §9 不放新結果） | `analysis/materials/pool_sensitivity_val.csv`、`pool_size_val.csv`、`reports/materials/pool_sensitivity.md` |

§8 要求的 3 個案例（幫到、害到、和 baseline 不同）在上一輪已經做好：`reports/personal_cases.md`。

## M1 建置和推論成本（§8.1）

同一台電腦（RTX 4070），每一步只量一次，沒有誤差範圍。推論是 val 2,659 題的平均。

| 方法 | 建置（秒） | 推論（毫秒/題） | 顯示卡記憶體峰值（GB，建置 / 推論） |
|---|---|---|---|
| MostPop | 0 | 0.076 | 0 / 0 |
| UserFreq | 0 | 0.022 | 0 / 0 |
| A（只用 ID） | 0 | 0.101 | 0 / 0 |
| A+ | 0 | 0.33 | 0 / 0 |
| V1 | 871.04 | 1.767 | 2.75 / 2.38 |
| V2-k | 871.04 | 11.442 | 2.75 / 2.3 |
| D+ | 871.04 | 13.538（上限） | 2.75 / 2.38 |
| 最終（D+ + LightGBM） | 919.32 | 16.668（上限） | 2.75 / 2.45 |

完整 15 列（上表 8 列，加上 Random、V2、D、D_A+、S/F、LLM、L1）在 `cost_by_method.csv`。

- **建置幾乎都是貼圖向量化。** 871.04 秒 = 載入 SigLIP 2 259.6 秒（冷啟動，從硬碟讀）+ 13,851 張貼圖向量 611.5 秒（44.1 毫秒/張）。最終方法再加排序特徵 42.7 秒、LightGBM 訓練 1.3 秒，和估計的 rtrain 前文編碼 4.27 秒（標明是估計）。
- **推論：** 只用 ID 的方法都在 0.5 毫秒/題以下，而且不用顯示卡。視覺路線的主要成本是 V2-k 的 k-means（11.4 毫秒/題）。最終方法 16.7 毫秒/題，其中排序特徵 15.1、LightGBM 預測 0.036。D+ 和最終方法是上限：D+ 的衰減分數算了兩次（約 0.2 毫秒/題），排序特徵那一步也重建了歷史和候選，還寫了檔案。
- **重現檢查**（`cost_checks.json`）：重新向量化的貼圖向量和存檔的 cosine 最小值是 1.0。重算的排序特徵和存檔完全相同。重新訓練的 LightGBM 在 val 上的預測和存檔差 0。
- **沒進最終系統的方法：** LLM 改寫 780 毫秒/題、9.2 GB（前一輪的量測，只算生成）。S/F 和 V2-k 一起在 test 上量是 192.2 毫秒/題，沒有單獨計時。L1 微調沒有記錄訓練時間。
- 論文可以寫：最終方法比 A+ 多花約 50 倍推論時間（0.33 → 16.7 毫秒/題），還是即時可用。建置的主要成本是一次性的貼圖向量化；新貼圖原則上可以只編碼新的那幾張（批次編碼的平均是每張 44 毫秒，單張沒有另外量），但目前的程式 `embed_images.py` 沒有增量模式，不要寫成已經實作。

## M2 特徵重要度（§8.1）

從存好的 `reranker.pkl`（15 葉、100 棵樹）讀 LightGBM 的 gain，下表和 val 的特徵群組消融（`analysis/personal/ablation_val.csv`）並列。

| 群組 | 特徵數 | gain 佔比 | 拿掉後 R@10：15 號 | 拿掉後 R@10：40 號 |
|---|---|---|---|---|
| （全部保留） | 24 | — | 49.3 | 53.4 |
| other | 7 | 52.5% | 48.9 | 53.1 |
| id | 6 | 39.1% | 48.2 | 52.9 |
| visual | 5 | 4.4% | 49.6 | 53.4 |
| group | 5 | 3.6% | 48.8 | 53.3 |
| ctx | 1 | 0.4% | 49.2 | 53.4 |

（R@10 和主結果表一樣，由 csv 的 4 位小數換算成百分比。下文的「掉幾個百分點」都用命中題數相減再除以題數，不用表裡已經四捨五入的值相減。）

- 前三個特徵佔 gain 的 87%：`dplus_pos`（在 D+ 清單的位置）51.4%、`hist_rank`（A+ 名次）27.8%、`days_since_use` 8.0%。7 個特徵 gain 是 0（`used_before`、`seen_in_group`、`has_vec`、`near_dup`、`from_hist`、`from_pop`、`from_v1`）。其中 `used_before`、`seen_in_group`、`from_hist` 和別的特徵等價（`used_before` = `user_count` > 0、`seen_in_group` = `group_count` > 0、在 val 和 rtrain 上 `from_hist` = `used_before`，這是資料上成立，不是定義上必然）；`has_vec` 幾乎都是 1（99.9% 的候選有向量）；`near_dup` 的定義是 `nn_hist_sim` ≥ 0.98，資訊已經包含在 `nn_hist_sim` 裡。`from_pop`、`from_v1` 有變化（val 分別約有 7% 和 22% 的候選是 1，候選比例四捨五入到整數），但樹沒有用到它們；D+ 是依路線順序串接的，來源路線大致可以從 `dplus_pos` 推出來。
- 和消融一致：拿掉 id 群組掉最多（15 號 −1.1、40 號 −0.6 個百分點）；拿掉 visual 或 ctx 幾乎不變。排序模型主要在調整「D+ 原本的順序」和「最近用過什麼」，視覺特徵的貢獻在候選階段（V2-k 帶進來的候選），不在重排。
- 注意 gain 不等於貢獻：`dplus_pos` 本身就編碼了 A+ 的順序，所以 other 群組的 gain 高，但拿掉整個群組只掉 0.3 / 0.3 個百分點，id 特徵可以補回來。

## M3 錯誤分解（§8.2）

最終方法在 test 上（只讀已存的每題結果）：

| | 15 號（1,214 題） | 40 號（1,311 題） |
|---|---|---|
| 前 10 名命中 | 42.2% | 53.5% |
| 在 D+ 候選裡，排 11–100 | 8.0% | 7.8% |
| 不在候選：使用者傳過 | 0.9% | 0.2% |
| 不在候選：使用者沒傳過、群組出現過 | 9.7% | 14.9% |
| 不在候選：答案在群組第一次出現 | 39.2% | 23.7% |

- **最大的錯誤是「群組第一次出現」的貼圖**（15 號 39.2%、40 號 23.7%）。任何依賴歷史或群組熱門的路線都不可能推薦它們，這是目前方法的上限。最不活躍的出題者這類題目比例最高：test 15 號出題者出題前傳過 0–4 次的題目中有 60.9%，100 次以上的題目中是 23.9%（15 號隨活躍程度遞減；40 號是 37.7、19.2、23.8、17.8%，不是單調遞減）。
- **歷史路線幾乎不漏：** 使用者傳過卻不在候選的只有 0.9% / 0.2%，而且多半是很久沒用的（距上次使用的中位數 198 / 242 天）。
- **排序還有空間：** 在候選裡但排 11–100 的 8.0% / 7.8% 中，大多數排在 11–20 名（15 號 97 題中 63 題、40 號 102 題中 61 題），改進重排就能直接變成命中。
- **第一個要試的改進：** 針對「使用者沒傳過」的答案（群組出現過的 9.7% / 14.9%，以及第一次出現的 39.2% / 23.7%）加強內容路線，例如用前文和貼圖向量選新貼圖，或者用貼圖包推薦同一包裡的其他貼圖。目前的前文路線（V1，零樣本 SigLIP 2）在「使用者沒傳過」的答案上，test R@10 只有 0.1 / 0.8%（`reports/personal_tables.md`）。
- val 的分解方向相同（15 號第一次出現 33.7%、40 號 21.7%），見 `reports/materials/errors.md`。

## M4 流程圖（§5）

`reports/materials/pipeline.png`（3200 × 1540 像素，300 dpi）和可編輯的 `pipeline.svg`，英文標籤，論文和簡報共用。

- 上段「Built in advance」：貼圖圖片 → SigLIP 2 向量（V2-k、V1 和特徵都會用到）；rtrain 2,791 題（答案在 D+ 裡、真正拿來訓練的 1,637 題）→ LightGBM（15 葉、100 棵樹）。
- 下段「At each recommendation」：輸入（使用者、群組、出題前的傳送紀錄、前 3 則文字）→ A+、V2-k、熱門、V1 四條路線 → D+ 100 張（依序串接歷史 80、V2-k 50、熱門 10，去重後截到 100，不足用 V1 補）→ 24 個特徵 → LightGBM 分數 → 前 10 名。
- 超參數（h、v2、p、k、τ、葉數、樹數、特徵數）和 2,791 / 1,637 由 `materials.pipeline()` 從設定檔、程式和存檔讀出；貼圖張數（13,851、9,178、4,912）、向量維度、日期範圍、30 天熱門是程式裡的常數，已由驗收核對正確。圖上的 9,178 / 4,912 是兩群各自的候選池大小，13,851 是實際編碼的張數（兩群有共用的貼圖）。

## M5 處理後實例（§4）

從 val 中「使用者出題前傳過 ≥ 20 次」的 1,645 題，用 `random.Random(0)` 抽到 40 號群組的一題（2024-09-07）。

- 這位使用者出題前傳過 338 次、112 張不同的貼圖。A+ 分數同時看次數和時間，最近用的貼圖會往前：A+ 第 1 名只傳過 2 次（依次數排第 54），但距上次使用 0.1 天；依次數排第 9 的貼圖（8 次，8.1 天前）排在 A+ 第 5。
- V2-k 分出 3 個興趣群（1、94、17 張歷史貼圖），各自帶出使用者沒傳過的相似貼圖。
- D+ 100 張的來源是歷史 80 + V2-k 20；熱門和 V1 沒進來，因為歷史 80 張加上 V2-k 20 張已經填滿 100 張。
- **這一題所有方法都沒命中：** 答案是群組第一次出現的貼圖，正好是 M3 最大的錯誤類別。放進論文時可以當作說明這類錯誤的例子；排序模型把答案往前移的效果，請引用 `reports/personal_cases.md` 的案例。
- 第 2 群右邊 4 張看起來一樣的貼圖是不同 ID，原始檔逐位元組相同，是資料集裡同一張貼圖被重複上傳。放進論文時圖說要註明。

## M6 候選池敏感度（§3 / §6）

主結果的候選池是「群組整段期間出現過、有圖片向量的貼圖」，包含題目之後才第一次出現的貼圖，這算是 test 期資訊。這裡只在 val 上，把候選池改成「出題當下群組已經有人傳過的貼圖」，排序模型不重訓。

| | 15 號 | 40 號 |
|---|---|---|
| 候選池大小（原本 → 平均） | 9,178 → 7,238.0 | 4,912 → 3,926.9 |
| 新規則下答不到的題數（答案在群組第一次出現） | 474 / 1,226 | 360 / 1,433 |
| 最終方法 R@10（原本 → 新規則） | 49.3 → 47.0 | 53.4 → 52.5 |
| 最終方法 R@10，答案出題前在群組出現過的題目 | 76.5 → 76.6 | 69.9 → 70.2 |
| D+ R@100（原本 → 新規則） | 58.3 → 53.3 | 62.1 → 58.8 |

- **對絕對數字的影響小，對「比 A+ 好多少」的影響不小。** 最終方法的 R@10 掉 2.3 / 0.9 個百分點，下降幾乎都來自新規則下答不到的題目；答案出題前在群組出現過的題目，結果幾乎不變。但 A+ 只用歷史和群組熱門，不受候選池影響（val R@10 45.5 / 51.8，`analysis/personal/val_A+.csv`，τ = 7），所以最終方法超過 A+ 的幅度從 3.8 / 1.6 縮到 1.5 / 0.7 個百分點：15 號的領先約 6 成來自「未來才出現」的貼圖（視覺路線偶爾猜中它們）。新規則下最終方法是否仍顯著勝過 A+，沒有做 bootstrap。
- 論文的寫法：主結果沿用原本的候選池（和前幾輪及 baseline 一致），在 §3 / §6 說明候選池含未來貼圖並放這張表（§9 只引用），寫出上面兩個數字（R@10 掉 2.3 / 0.9；超過 A+ 的幅度 3.8 / 1.6 → 1.5 / 0.7）。R@10 的順序最終 > D+ > D_mixed 在兩種候選池下都不變（40 號的 MRR 在兩種候選池下都是最終略低於 D+）；40 號的 V2 和 V2-k 在新規則下順序對調（R@10 1.6 / 2.4 → 0.7 / 0.6）。
- 只看答案出題前在群組出現過的題目，seen 池下 V2 / V2-k 的 R@100 反而略升（全部題目則是下降），是因為候選池變小、未來的貼圖不再佔名額，不代表方法變好。

## 驗收

| 階段 | 報告 | 結果 |
|---|---|---|
| 1（M2、M3） | [reports/materials_stage1_verify.md](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/blob/exp/sticker-recall/reports/materials_stage1_verify.md) | PASS（第 2 次；第 1 次 FAIL 保留） |
| 2（M1） | [reports/materials_stage2_verify.md](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/blob/exp/sticker-recall/reports/materials_stage2_verify.md) | PASS（第 3 次；前兩次 FAIL 保留） |
| 3（M4、M5、M6） | [reports/materials_stage3_verify.md](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/blob/exp/sticker-recall/reports/materials_stage3_verify.md) | PASS；驗收後依建議修了流程圖和說明文字，資料檔不變 |
| 4（本報告、repo 同步） | [reports/materials_stage4_verify.md](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/blob/exp/sticker-recall/reports/materials_stage4_verify.md) | PASS（第 4 次；前三次 FAIL 保留）；驗收後依建議改了兩句說明 |

## 還沒做的事

- 論文和簡報本身、Related Work 的逐篇查證、組員資訊，都不在這一輪。
- 成本每一步只量一次。如果論文要放誤差範圍，需要再量幾次。
- 流程圖的字在 ACL 單欄寬度下太小（約 2.6 pt），論文要用跨兩欄的 `figure*`（約 5.4 pt），或把圖改得更精簡。
- 「30 天熱門」實際是出題日前一個日曆月（28–31 天，不含出題當天），寫論文時照實際定義寫。
- seen 池下最終方法是否仍顯著勝過 A+ 沒有做 bootstrap。
