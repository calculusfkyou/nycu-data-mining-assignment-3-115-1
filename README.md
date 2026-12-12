# NYCU Data Mining HW3：情境感知的個人化貼圖推薦

Telegram 遊戲群組裡，有人要回一張貼圖時，根據前文和他自己傳過的貼圖，推薦他接下來最可能傳的那張。資料用 U-Sticker（SIGIR 2025）的 Game 類 15 號、40 號群組。

最終方法分兩層：先從使用者歷史、視覺相似的貼圖和群組熱門湊出 100 張候選，再用 LightGBM 重排。test 上 Recall@10 是 **42.2%（15 號）/ 53.5%（40 號）**，第 1 輪的混合方法是 25.7% / 32.7%。候選池只用出題當下已出現過的貼圖時是 39.4% / 51.5%，和只用時間衰減歷史的 A+ 打平。照作業規定把所有處理資料凍結在 test 開始時（嚴格版，重新調參和訓練）是 **7.2% / 18.2%**，仍顯著贏 A（+1.2 / +2.7）。

> 全部實驗的數字在 [RESULTS.md](RESULTS.md)，每一輪的計畫、事前定的判斷規則、結果和驗收經過在 [實驗紀錄](docs/EXPERIMENT_LOG.md)。原始的計畫、驗收標準、確認清單、32 份驗收報告和組員進度備忘保留在 [`exp/sticker-recall`](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/tree/exp/sticker-recall) 分支。

## 任務設定

| 項目 | 定義 |
|---|---|
| 資料 | [U-Sticker](https://huggingface.co/datasets/metchee/u-sticker)（MIT 授權），只用 **15 號**（原神，英文）和 **40 號**（Mobile Legends 新加坡群，英文夾馬來語）。兩群沒有共同使用者，分開評估 |
| 規模 | 15 號 484 人、9,202 張貼圖、48,740 次傳送；40 號 767 人、4,929 張貼圖、21,542 次傳送（只算有傳送者、沒被移除的貼圖） |
| 一題 | 一次「某人傳貼圖」。輸入是之前的對話和這個人到當下為止的貼圖紀錄，答案是他實際傳的那張 |
| 候選池 | 群組出現過、有圖片向量的貼圖：15 號 9,178 張、40 號 4,912 張 |
| 切分 | 依時間：train < 2024-07-01 ≤ val < 2024-10-01 ≤ test。參數只在 val 上調，test 每個設定只跑一次 |
| 題數 | 每人最多 20 題（seed 0）。val 1,226 / 1,433 題，test 1,214 / 1,311 題 |
| 指標 | Recall@10、Recall@100、NDCG@10、MRR；答案不在候選池的題目也算進分母。顯著性用以使用者為單位的配對 bootstrap（1,000 次） |
| 排除 | 答案被資料集標為 offensive、已移除圖片的題目，以及匿名傳送者 |

難的地方：test 期約一半的答案是這個使用者以前沒傳過的貼圖，很多還是群組裡第一次出現的（15 號 539 題、40 號 366 題）。只看貼圖 ID 的方法（使用者歷史、熱門）幾乎答不到使用者沒傳過的貼圖，對群組第一次出現的貼圖一定是 0 分，所以要用到貼圖的圖片內容。

## 方法

![流程圖](reports/materials/pipeline.png)

1. **貼圖向量**：用凍結的 SigLIP 2（`siglip2-so400m-patch14-384`）把每張貼圖轉成向量，動態貼圖取中間一幀。
2. **第一層召回（D+，100 張）**，依序放入：
   - **A+ 使用者歷史 80 張**：使用者傳過的每張貼圖依 Σ exp(−距今天數 / 7) 計分，最近常用的排前面。
   - **V2-k 視覺相似 50 張**：把使用者歷史的貼圖向量做加權球面 k-means（最多 3 群），每群找最相似的貼圖，可以推到使用者沒傳過的貼圖。
   - **群組熱門 10 張**。
   - 去重後不足 100 張，用 V1（前文的 SigLIP 2 文字向量找最相似的貼圖）補滿。
3. **第二層排序**：LightGBM lambdarank（15 片葉子、100 棵樹），24 個特徵，包括 D+ 原本的名次、歷史排名、距上次使用天數、視覺相似度、群組熱門度和候選來源（[特徵重要度](analysis/materials/feature_importance.csv)）。訓練資料是 train 期最後 3 個月（2024-04～06）的 2,791 題，其中答案在 D+ 裡的 1,637 題真正拿來訓練；模型在 val 上選。

參數都在 val 上調出，存在 [configs/personal.json](configs/personal.json)。每一輪的設計和取捨寫在 [個人化結果](docs/dm3_personal_result.md)。

## 主要結果（test，%）

| 方法 | 15 R@10 | 15 R@100 | 15 NDCG@10 | 40 R@10 | 40 R@100 | 40 NDCG@10 |
|---|---|---|---|---|---|---|
| 隨機 | 0.1 | 1.1 | 0.1 | 0.2 | 2.0 | 0.1 |
| MostPop（群組熱門） | 3.0 | 15.8 | 1.4 | 6.7 | 21.7 | 3.3 |
| A 只用 ID（歷史前 50 + 30 天熱門） | 29.5 | 41.3 | 18.6 | 37.8 | 51.0 | 25.9 |
| D 混合（第 1 輪） | 25.7 | 44.4 | 17.4 | 32.7 | 56.8 | 24.4 |
| A+ 完整歷史 + 時間衰減 | 39.3 | 46.1 | 26.9 | 51.1 | 55.8 | 37.8 |
| D+ 混合（A+、V2-k） | 40.4 | 50.2 | 27.4 | 51.6 | 61.3 | 38.1 |
| **最終：D+ + LightGBM** | **42.2** | **50.2** | **28.3** | **53.5** | **61.3** | **38.6** |

來源：[analysis/personal/test_summary.csv](analysis/personal/test_summary.csv)，含 MRR 和各類題目的完整表在 [RESULTS.md](RESULTS.md) 第 4 節。

- 最終方法比 D：R@10 多 16.5 / 20.8 個百分點，兩群都顯著（[test_bootstrap.csv](analysis/personal/test_bootstrap.csv)）。
- **進步主要來自 A+。** 從「最常用的 50 張」改成「完整歷史 + 最近用得多的排前面」，R@10 就多了 9.8 / 13.3 個百分點。
- 排序模型比 D+ 原本的順序多 R@10 1.7 / 1.8 個百分點（顯著）；40 號的 NDCG@10 不顯著。
- 最終方法比 A+ 多 R@10 2.9 [1.4, 4.7] / 2.4 [1.2, 3.6] 個百分點（test 跑完後補算的 bootstrap）；候選池只用出題當下已出現過的貼圖時只多 0.1 / 0.4，CI 跨 0（見下一節）。
- 使用者沒傳過的答案仍然很難：最終方法前 10 名只命中 5.1 / 6.3%。
- 從前文推貼圖的四種做法（換編碼器、對比學習微調、LLM 改寫查詢、用個人向量偏移前文）都只幫一點或沒幫助。

### 其他評估方式的對照：為什麼主結果用「更新到出題前」

評審指出主結果有兩個問題：候選池含有出題之後才出現的貼圖；作業規定處理後的資料不能含 test 期的互動，但我們每題的歷史、熱門度和特徵都更新到出題前。所以我們在 test 上補跑了三個版本，每個都只跑一次，不拿結果選任何東西（規則和完整數字在 [實驗紀錄](docs/EXPERIMENT_LOG.md) 第 6–8 節）。

| 評估方式 | 歷史、熱門度、特徵 | 候選池 | 參數和模型 | A | A+ | 最終方法 |
|---|---|---|---|---|---|---|
| **主結果**（第 4 輪） | 更新到出題前 | 群組整段期間出現過的貼圖 | 在 val 上調 | 29.5 / 37.8 | 39.3 / 51.1 | **42.2 / 53.5** |
| 受限池（第 6 節） | 更新到出題前 | 只留出題前已出現的貼圖 | 沿用主結果，不重調 | 29.5 / 37.8 | 39.3 / 51.1 | 39.4 / 51.5 |
| 凍結歷史，只有 ID 方法（第 7 節） | 凍結在 2024-10-01 | 凍結前出現過的貼圖 | τ 在凍結版 val 上重選（τ = 7） | 6.1 / 15.6 | 6.5 / 18.8 | — |
| 嚴格版（第 8 節） | 凍結在各段開始時（test 是 2024-10-01） | 凍結前出現過的貼圖 | 全部在凍結版 val 上重調，排序模型重訓（τ = 30，邏輯迴歸） | 6.1 / 15.6 | 6.2 / 18.9 | 7.2 / 18.2 |

表中是 test 的 R@10（%），寫成 15 號 / 40 號。A 和 A+ 只用歷史和熱門，不受候選池影響，所以前兩列相同。

| 比較（R@10 差，[95% CI]） | 主結果 | 受限池 | 嚴格版 |
|---|---|---|---|
| 最終 vs A | +12.7 [9.0, 17.2] / +15.7 [12.4, 18.8] | +9.9 [6.2, 14.2] / +13.7 [10.3, 16.8] | +1.2 [0.2, 2.3] / +2.7 [0.6, 5.1] |
| 最終 vs A+ | +2.9 [1.4, 4.7] / +2.4 [1.2, 3.6] | +0.1 [−0.8, 1.0] / +0.4 [−0.3, 1.1] | +1.1 [0.4, 1.9] / −0.7 [−1.9, 0.3] |
| A+ vs A | +9.8 [6.2, 14.1] / +13.3 [10.0, 16.7] | 同主結果 | +0.1 [−0.6, 0.8] / +3.4 [1.2, 5.9] |

**三種方式都成立的結論：**

- 最終方法在兩群都顯著贏只用 ID 的 A，也就是處理過的資料確實有幫助。
- 40 號的提升主要來自時間衰減（A+）。
- 池子裡沒有未來貼圖時（受限池、嚴格版），興趣中心 V2-k 對使用者沒傳過的答案沒有幫助；前文也都沒有過 1 個百分點的門檻。

**會變的：** 幅度差很多；最終方法贏 A+ 在受限池變成打平；嚴格版 15 號的時間衰減沒有幫助，提升改由混合候選和排序模型帶來。

**為什麼主結果仍用「更新到出題前」：**

1. **任務本身是「這個人現在要傳哪張」。** 實際上線時，推薦系統看得到使用者到剛剛為止傳過的貼圖。test 從 2024-10-01 到 2025-01-15，把歷史凍結在 10/1，後面的題目等於用 3 個多月前的歷史推薦。貼圖使用很看最近（R1），凍結後答案在使用者歷史裡只剩 9.6 / 20.7%，所有方法都掉到原本的約 1/6 到 2/5。這時分數量到的主要是歷史有多舊，不是方法好不好。
2. **更新到出題前沒有用到答案。** 每題只用出題前的事件，答案本身和之後的事件都看不到。這是開題時（[實驗紀錄](docs/EXPERIMENT_LOG.md)第 0 節）就定的設定，理由同上，不是看了 test 結果才選的。
3. **候選池的未來資訊是真的洩漏。** 所以同時報受限池。它讓「最終 vs A+」從顯著變成打平，我們的結論採保守說法：主結果的提升幾乎都來自 A+。
4. **嚴格版是照作業規定的對照。** 所有處理資料凍結、整個流程重新調參和訓練之後，「處理過的資料贏 ID baseline」仍然成立，只是幅度小很多。兩種結果並列，讀者可以自己判斷。

### 限制

- **val 數字偏樂觀。** 名額、時間衰減、k、排序模型和超參數都在同一份 val 上選。15 號最終方法的 R@10 從 val 的 49.3% 降到 test 的 42.2%（40 號 53.4% → 53.5%）。
- **候選池包含之後才出現的貼圖。** 主結果的候選池含有出題之後才出現的貼圖；只用出題前已出現的貼圖時，最終方法 R@10 是 39.4 / 51.5，和 A+ 打平（[test](reports/materials/pool_sensitivity_test.md)、[val](reports/materials/pool_sensitivity.md)、上一節）。
- **歷史用到 test 期資料，和作業規定不同。** 照規定把所有處理資料凍結的嚴格版，最終方法 R@10 是 7.2 / 18.2，仍顯著贏 A（上一節、[實驗紀錄第 8 節](docs/EXPERIMENT_LOG.md)）。
- 約 10% 的「新貼圖」和舊貼圖幾乎是同一張圖（向量相似度 ≥ 0.98），只是 ID 不同，沒有合併。
- 只評估了兩個群組，結論不一定適用其他領域。

完整的限制清單在 [個人化結果](docs/dm3_personal_result.md) 第 7 節。

## 重現

### 環境

- Python 3.9.1，套件版本見 [requirements-vec.txt](requirements-vec.txt)（PyTorch 2.8.0 + CUDA 12.6、transformers 4.57.6、LightGBM 4.6.0）。
- 動態貼圖取幀要用 `ffmpeg` 和 `ffprobe`，不在 requirements 裡，要另外安裝並放進 PATH。
- 我們用一張 RTX 4070。最終方法推論每題約 17 毫秒（[成本](analysis/materials/cost_by_method.csv)）。

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-vec.txt
```

### 資料和模型

原始資料（約 33 GB）、模型（約 18 GB）和貼圖向量不在 repo 裡，放在 repo 根目錄的 `data/`、`models/`、`embeddings/`（已列在 `.gitignore`）。

1. 依 [dataset/README.md](dataset/README.md) 下載 U-Sticker（可以用 `scripts/vec/download_parallel.py` 平行下載），只解出 15、40 號用到的 13,892 張貼圖。下載的檔案可以和 [raw_files.csv](dataset/raw_files.csv) 的 hash 比對。
2. 把 [google/siglip2-so400m-patch14-384](https://huggingface.co/google/siglip2-so400m-patch14-384) 下載到 `models/siglip2-so400m-patch14-384/`。`personal.py stage2` 也比較了用微調前文編碼器的融合方法 F，所以需要第 2 輪的權重 `models/ctx_ft/L1/`，先跑 `scripts/vec/build_ctx_pairs.py 15 40`，再由 `scripts/vec/train_ctx.py l1grid` 產生。執行前設定離線讀取：

   ```powershell
   $env:HF_HOME = "models"; $env:HF_HUB_OFFLINE = "1"
   ```

### 執行順序

每一步的指令和產出列在 [scripts/vec/README.md](scripts/vec/README.md)。所有指令都在 repo 根目錄用 `.venv` 的 Python 執行；那份文件寫的「`work3/`」和 `HF_HOME=D:/dataMining/work3/models` 是作者電腦上的路徑，對應這裡的 repo 根目錄和 `models`。最終方法的流程：

| 步驟 | 指令 |
|---|---|
| 解壓、取幀 | `scripts/vec/extract_stickers.py data/u-sticker 15 40`、`scripts/vec/make_frames.py data/u-sticker` |
| 貼圖向量 | `scripts/vec/embed_images.py data/u-sticker embeddings siglip2` |
| baseline 和共用快取 | `scripts/vec/personal.py stage0` |
| A+、V2-k、D+ 調參 | `scripts/vec/personal.py stage1`、`stage2` |
| 排序模型 | `scripts/vec/rerank.py features rtrain val`、`scripts/vec/rerank.py train` |
| test | `scripts/vec/personal_test.py` |

**test 只能跑一次。** `analysis/personal/test_run.log` 存在時，`personal_test.py` 會拒絕執行；repo 裡已經有這次的結果。

## Repo 結構

```
nycu-data-mining-assignment-3-115-1/
├── dataset/                           # 用了哪些資料（原始資料不在 repo 裡）
│   ├── README.md                      # 來源、授權、欄位說明、數字核對
│   ├── raw_files.csv                  # 下載的 11 個原始檔：大小、hash、和 HF 是否相同
│   ├── sticker_events_g15.csv         # 15 號每一則貼圖訊息（65,113 則）
│   ├── sticker_events_g40.csv         # 40 號每一則貼圖訊息（31,981 則）
│   ├── questions_val.csv              # val 評估題目和答案類別
│   ├── questions_test.csv             # test 評估題目和答案類別
│   ├── stickers.csv                   # 兩群用過的 13,892 張貼圖
│   └── processed/                     # 機器人帳號清單、對比學習的負例貼圖池
├── scripts/                           # 全部程式，在 repo 根目錄執行
│   ├── analyze_usticker.py            # 全部 67 群的統計
│   ├── recall_stats.py                # 只用 ID 的召回命中上限
│   ├── build_dataset_manifest.py      # 產生 dataset/ 的清單
│   ├── results_table.py               # 產生 RESULTS.md
│   └── vec/                           # 向量、召回、排序（執行順序見 README.md）
│       ├── download_parallel.py       # 平行下載 U-Sticker
│       ├── extract_stickers.py        # 只解出 15、40 號的貼圖
│       ├── make_frames.py             # 動態貼圖取中間一幀
│       ├── make_frames8.py            # 動態貼圖取 8 幀（Qwen3-VL-Embedding 用）
│       ├── encoders.py                # CLIP / SigLIP 2 / Qwen3-VL-Embedding / 微調版的共同介面
│       ├── embed_images.py            # 算出全部貼圖的向量
│       ├── stage2_analysis.py         # 近似重複貼圖和抽樣檢查
│       ├── domain_probe.py            # 模型認不認得遊戲角色
│       ├── recall_vec.py              # 第 1 輪：ID 和向量路線的召回
│       ├── compare_models.py          # 第 1 輪：各模型並列比較
│       ├── ctx_clean.py               # 第 2 輪：前文清理規則
│       ├── build_ctx_pairs.py         # 第 2 輪：「前文 → 貼圖」訓練配對
│       ├── train_ctx.py               # 第 2 輪：對比學習訓練文字端
│       ├── ctx_examples.py            # 第 2 輪：檢查例子
│       ├── llm_query.py               # 第 3 輪：Qwen3-4B 讀前文寫貼圖描述
│       ├── llm_pilot.py               # 第 3 輪：val 試驗
│       ├── personal.py                # 第 4 輪：baseline、A+、V2-k、D+ 和調參
│       ├── rerank.py                  # 第 4 輪：排序特徵和 LightGBM
│       ├── personal_test.py           # 第 4 輪：test（只能跑一次）
│       ├── personal_cases.py          # 第 4 輪：案例
│       ├── personal_report.py         # 第 4 輪：結果報告的表格
│       └── materials.py               # 論文材料：成本、特徵重要度、錯誤分解、流程圖、候選池敏感度
├── configs/                           # 在 val 調出的參數
│   ├── personal.json                  # 最終方法（stage1 A+、stage2 D+、stage3 排序模型）
│   ├── vec_recall.json                # 第 1 輪 CLIP
│   └── vec_recall_<模型>.json         # 其他編碼器和第 2 輪微調版本（siglip2-ctx-L0/L1/L2）
├── analysis/                          # 實驗產出
│   ├── eda.py                         # 資料分析：各群概況、使用者重疊、時間切分檢查
│   ├── usticker_*.csv                 # 67 群的統計和貼圖頻率
│   ├── vector_recall/                 # 第 1 輪：根目錄是 CLIP，子資料夾是其他模型和第 2 輪版本
│   │   └── <模型>/                    # *_summary.csv、每題結果 *_events_g*.csv、val_tuning.csv、test_run.log
│   ├── ctx_contrastive/               # 第 2 輪：L1 超參數結果 l1_grid.csv、訓練紀錄
│   ├── llm_query/                     # 第 3 輪：LLM 輸出快取 cache_p*.jsonl、每題排名、pilot_summary.csv
│   ├── personal/                      # 第 4 輪
│   │   ├── val_*.csv                  # val 調參：A+、視覺路線、D+
│   │   ├── rerank_val*.csv            # 排序模型在 val 的結果；ablation_val.csv 是特徵消融
│   │   ├── test_summary.csv           # test 主表
│   │   ├── test_bootstrap.csv         # 配對 bootstrap 信賴區間
│   │   ├── test_ranks_*.csv           # test 每題排名
│   │   ├── train_questions.csv        # 排序模型的訓練題目
│   │   └── test_run.log               # test 的執行紀錄；存在時 test 不能再跑
│   └── materials/                     # 論文材料：成本、特徵重要度、錯誤分解、候選池敏感度
├── reports/                           # 案例、圖表、各輪的補充報告
│   ├── vec_stage2_neardup*.md         # 第 1 輪：各模型的近似重複貼圖統計
│   ├── domain_probe/                  # 用角色名字查貼圖的結果
│   ├── ctx_clean_rules.md             # 第 2 輪的前文清理規則
│   ├── ctx_examples.md                # 第 2 輪：前文找貼圖的例子
│   ├── llm_query_pilot.md             # 第 3 輪試驗報告
│   ├── personal_cases.md              # 第 4 輪的 6 個案例（圖在 personal_cases/）
│   ├── personal_tables.md             # 第 4 輪結果報告的全部表格
│   └── materials/                     # 流程圖、處理後實例、錯誤分解、候選池敏感度
├── docs/
│   ├── EXPERIMENT_LOG.md              # 實驗紀錄：前期決策、每輪的規則和結果、驗收經過
│   ├── dm3_*_result.md                # 各輪結果報告（vector_recall / ctx_contrastive / personal / materials）
│   ├── dm3_data_analysis_summary.md   # 資料分析總覽
│   └── dm3_related_overlap.md         # 和相關研究的重疊分析
├── references/                        # 參考文獻
│   ├── README.md                      # 每篇引用的查證狀態和來源
│   └── references.bib                 # 書目核對過的條目
├── data/                              # （不在 repo）U-Sticker 原始檔、貼圖、幀、實驗快取，約 33 GB
├── models/                            # （不在 repo）預訓練模型、微調權重、排序模型，約 18 GB
├── embeddings/                        # （不在 repo）貼圖向量 <模型>_img.npy，約 279 MB
├── RESULTS.md                         # 全部實驗的結果表
├── requirements-vec.txt               # Python 套件版本
├── .gitignore                         # 排除 data/、models/、embeddings/、.venv/
└── README.md                          # 本檔案
```

## 文件索引

| 想看什麼 | 文件 |
|---|---|
| 資料分析、選群組和切分的理由 | [資料分析總覽](docs/dm3_data_analysis_summary.md)、[analysis/eda.py](analysis/eda.py) |
| 第 1 輪：CLIP、SigLIP 2、Qwen3-VL-Embedding 的向量召回 | [向量召回結果](docs/dm3_vector_recall_result.md) |
| 第 2 輪：前文編碼器的對比學習微調 | [對比學習結果](docs/dm3_ctx_contrastive_result.md) |
| 第 3 輪：LLM 改寫查詢的試驗 | [試驗報告](reports/llm_query_pilot.md) |
| 第 4 輪：個人化召回和排序（最終方法） | [個人化結果](docs/dm3_personal_result.md) |
| 論文補充：成本、特徵重要度、錯誤分解、流程圖、候選池敏感度 | [論文補充材料](docs/dm3_materials_result.md) |
| 案例 | [個人化案例](reports/personal_cases.md)、[處理後實例](reports/materials/example.md) |
| 方法怎麼決定的、每輪事前定的規則、驗收經過 | [實驗紀錄](docs/EXPERIMENT_LOG.md) |
| 相關研究和重疊程度 | [dm3_related_overlap.md](docs/dm3_related_overlap.md)、[references/](references/README.md) |

## 引用

資料集請引用 SIGIR 正式版（BibTeX 在 [references.bib](references/references.bib) 的 `chee2025usticker`）：

> Heng Er Metilda Chee, Jiayin Wang, Zhiqiang Guo, Weizhi Ma, Qinglang Guo, and Min Zhang. 2025. U-Sticker: A Large-Scale Multi-Domain User Sticker Dataset for Retrieval and Personalization. In *Proceedings of the 48th International ACM SIGIR Conference on Research and Development in Information Retrieval*, pp. 3772–3781. https://doi.org/10.1145/3726302.3730311
