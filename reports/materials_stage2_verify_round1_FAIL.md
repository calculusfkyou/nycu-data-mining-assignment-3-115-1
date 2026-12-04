# 論文補充材料 階段 2（M1 成本計時）驗收報告

> 驗收者：獨立新 agent（2026-12-04）。沒有重跑 `materials.py cost`、沒有重新訓練、沒有跑 `personal_test.py`；只載入存檔比對，另外用 SigLIP 2 對 20 張貼圖做推論。
> 驗收程式：`C:\Users\USER\AppData\Local\Temp\claude\fe14cbff555e6f57\d373308c-18f8-473c-b611-205a919fdee1\scratchpad\check_stage2.py`（暫存）。

## 結果

| 標準 | 結果 | 證據 |
|---|---|---|
| C-1 既有檔案沒被改 | PASS | `configs/personal.json` 00:28:40；`models/rerank/reranker.pkl` 00:28:33.012（未變）；`embeddings/siglip2-so400m-patch14-384_img.npy` 2026-11-30 14:41:30；`data/personal/rerank_feats_val.npz` 00:27:44、`rerank_feats_rtrain.npz` 00:27:05、`rerank_feats_test.npz` 00:50:28；`analysis/personal/*` 最晚 00:50:35。全部早於本輪（計畫 04:28 起、計時 04:45–05:02）。`analysis/personal/test_run.log` 只有一份（其他 `test_run.log` 在 `analysis/vector_recall/` 和 repo 副本，屬前幾輪）。 |
| C-2 新輸出位置 | PASS | 04:20 之後修改的檔案（排除 `.venv`、`data/u-sticker`）只有：`analysis/materials/*`（7 個）、`data/materials/*`（6 個）、`reports/materials/errors.md`、`reports/materials_stage1_verify*.md`、`dm3_materials_{plan,acceptance,checklist}.md`、`scripts/vec/materials.py`、`scripts/vec/rerank.py`（04:34，`dplus`/`features` 多 `keep=None`，不傳時走原路徑）。`models/`、`embeddings/`、`configs/`、`data/personal/` 沒有新檔。 |
| 2-1 涵蓋每一步、每個方法有建置和推論 | **FAIL** | 計畫列的步驟全部在 `cost.csv`（18 列）。`cost_summary` 的對應大致正確，但有三處缺漏，見「發現的問題」1–3：主結果表裡的 Random、D_A+、S(α=4)、F(L1, λ=0.1) 沒有列也沒寫原因；final 的建置漏了 rtrain 的前文編碼；只用 CPU 的方法 gpu_peak_gb 寫 2.27。LLM 改寫 0.78 秒/題、9.2 GB 和 `dm3_llm_query_plan.md` 第 103 行相符（12.5 秒 ÷ 16 題 = 0.781 秒）。 |
| 2-2 重新向量化等於存檔 | PASS | `cost_checks.json`：13,851 列，min/mean cosine 1.0。比對程式 `(E*saved).sum(1)/‖E‖/‖saved‖` 是逐列 cosine，正確。重新編碼的順序 = `siglip2-so400m-patch14-384_img_index.csv` 逐列（`row` 0..13850 連續），路徑 `data/u-sticker/<path>`，白底合成和 batch 32 都和 `embed_images.py` 相同。我自己抽 20 張（seed 20261204，含 7 張動態貼圖的中間影格）用 `encoders.get('siglip2')` 編碼：cosine 最小 1.0，最大絕對差 0.0；另把第 128 列所在的原 batch（32 張）重編，最大絕對差 0.0。 |
| 2-3 重訓的 LightGBM 等於存檔 | PASS | `cost_checks.json`：重訓模型對 val 預測與存檔模型最大差 0.0。我比對 `data/materials/` 和 `data/personal/` 的 `rerank_feats_{val,rtrain}.npz`：X（265,900×24 / 279,100×24）、y、qid、names 全部 `array_equal`；`rerank_meta_{val,rtrain}.json` 也完全相同。存檔模型（100 棵、15 葉）對兩份 val 特徵的預測最大差 0.0，排出的名次和 `analysis/personal/rerank_val_ranks.csv` 的 `r_rerank` 2,659 題差 0 題。`reranker.pkl` 修改時間仍是 00:28:33。 |
| 2-4 每題毫秒與題數 | PASS | 18 列 `ms_per_item` 全部等於 `1000 × seconds ÷ n`（誤差 ≤ 0.001）。n：val 2,659（meta 2,659 題）、rtrain 2,791（meta 2,791 題）、貼圖 13,851（index 13,851 列），一次性步驟 n=0、每題毫秒留空。`cost_by_method.csv` 10 個方法的 build_seconds、inference_ms_per_question、gpu_peak_gb 都和從 `cost.csv` 依步驟重算的一致。 |

## 對各方法步驟對應的檢查（2-1 細節）

讀過 `materials.py cost`、`rerank.dplus/features`、`personal.load_split/stage0/stage1`：

- MostPop = 30 天熱門；UserFreq = 歷史 + 次數排序；A = 歷史 + 熱門 + 合併：和 `personal.stage0` 定義相同。
- D（上一輪）= `mixed_list(hist50, pop50, V1, V2)`。對應寫了 A list 合併這一步，但 D 不呼叫 A 的合併（直接用 hist50 和 pop50），多算 0.003 毫秒/題，可忽略。
- D+ = A+ 歷史、熱門、V1、V2-k、組合，不含 A+ 補熱門：和 `rerank.dplus` 相同，`cost_checks.json` 的 `dplus_lists_equal: true` 也證實。V2-k 步驟內部會自己重算衰減分數，和 A+ 步驟各算一次，這是 D+ 實際的做法，不算重複計算。
- final 推論 = 前文編碼 + 排序特徵 + 預測。`features` 讀的是快取的前文向量，不會自己編碼，所以前文編碼另外算一次是對的，沒有重複。「排序特徵」這一步確實已包含歷史、A+ 衰減、V1、V2-k、D+，所以 final 沒有再加這些步驟，也沒有重複。不過這一步也包含一些 D+ 分步計時沒有的工作：讀原始 JSON 和向量檔、`load_split` 會順便算 final 用不到的 V2 top-200（約 1.4 秒）、多組一次 K=10 的 D+、以及寫出約 37 MB 的 npz/json。所以 final 的 16.67 毫秒/題是偏高的上限，見備註。

## 發現的問題

1. **`analysis/materials/cost_by_method.csv`（由 `materials.py cost_summary` 的 `METHODS` 產生）缺方法。** `dm3_personal_result.md` 主結果表（第 39–52 行）有 Random、D_A+、S(alpha=4)、F(L1,lambda=0.1)，這四個在 `cost_by_method.csv` 沒有列，也沒寫原因，違反 2-1「每個 baseline 都有建置和推論兩欄（不適用的寫明原因）」。不用重新計時就能補：
   - Random：建置 0、推論約 0（解析式，沒有實際排名單），寫明原因。
   - D_A+ = `mixed_list(A+ 歷史, 熱門, V1, V2)`（`personal.py` 第 276–277 行）：建置 = 載入模型 + 貼圖向量 = 871.04 秒；推論可由已計時步驟組成：user history lookup + MostPop + A+ list + UserFreq + context encoding + V1 + V2 + 一次清單組合（用 D list assembly 0.024 秒代替）= 7.046 秒 ÷ 2,659 ≈ 2.650 毫秒/題（備註寫「組合時間借用 D」）。
   - S(α=4)、F(L1, λ=0.1)：寫「沒有計時，沒進最終系統」；F 還需要 L1 前文編碼器，和 L1 那一列同理。
2. **final 的建置漏了 rtrain 的前文編碼。** `cost_by_method.csv` 的 `final (D+ + LightGBM)` 列 `build_seconds = 915.05`，步驟是「load + 貼圖向量 + rtrain 排序特徵 + LightGBM 訓練」。但 `rerank.features('rtrain')` 讀的是 `data/personal/ctx_siglip2_N3_rtrain_g*.npy` 快取（V1 路線和 ctx_sim 特徵都要用），這 2,791 題的前文編碼沒有計時。依 val 的速度（4.065 秒 / 2,659 題）估計約 4.27 秒，正確值約 919.3 秒（差 0.5%）。要嘛另外計時，要嘛在 note 寫明「不含 rtrain 前文編碼，約 4.3 秒（用 val 速度估）」。
3. **只用 CPU 的方法 gpu_peak_gb 寫 2.27，容易誤讀。** `cost_by_method.csv` 的 MostPop、UserFreq、A (ID only)、A+ 四列 `gpu_peak_gb = 2.27`。`timed` 用 `reset_peak_memory_stats` 之後的 `max_memory_allocated`，數字包含常駐的 SigLIP 2 模型（載入步驟 2.14 GB）和貼圖向量，不是這些方法本身需要的量。這四個方法完全不用顯示卡，應寫 0（或「不需要」），或在 note 寫明「2.27 GB 是常駐 SigLIP 2 模型，不是方法本身的需求」。同理，V1、V2、D、V2-k、D+、final 的 2.75 GB 是建置時向量化的峰值（取建置和推論步驟的最大值），推論時的峰值是 2.28–2.45 GB；論文引用時要分清楚。

## 備註（給論文讀者）

- **只跑一次，沒有暖機或重複。** 每個數字都是單次的 `perf_counter` 時間，沒有誤差範圍。毫秒級的步驟（例如 user history lookup 0.012 秒）受雜訊影響大，只能看數量級。
- **模型載入 259.6 秒是冷磁碟讀取**（從 `models/` 的 HF 快取載入 fp16 SigLIP 2）。檔案已在記憶體快取時會快很多，不應當成模型本身的成本。貼圖向量化 611.5 秒（44 毫秒/張）也包含 PIL 讀圖和白底合成，主要是 CPU 和磁碟的時間，不只是 GPU 推論。
- **gpu_peak_gb 是 PyTorch 分配的記憶體**（`torch.cuda.max_memory_allocated`），包含常駐張量（模型、貼圖向量），不包含 CUDA context 和 allocator 保留的部分。`nvidia-smi` 看到的值會更高。
- **final 的推論時間偏高。** 「排序特徵」這一步包含讀檔、解析原始 JSON、用不到的 V2 top-200、K=10 的 D+、寫出 npz/json，所以 final − D+ 的差（約 3.1 毫秒/題）高估了特徵計算和 LightGBM 的成本。LightGBM 預測本身只有 0.036 毫秒/題。
- **建置成本不含調參。** A+ 的 τ、D+ 的配額、排序模型的選擇都在前幾輪的網格搜尋決定，這裡只計時「用最終設定建一次」。
- 所有方法的推論都會先做一次按天快取的 30 天熱門計數（`Group.pop`），MostPop 步驟的時間包含填快取。
- LLM 改寫 780 毫秒/題只是 Qwen3-4B 的生成步驟（batch 16，前一輪量的），不是完整方法的推論成本；L1 微調的訓練時間確實沒有記錄（`models/ctx_ft/*/train_log.csv` 只有 loss 和 R@100，沒有時間欄）。
- `scripts/vec/materials.py` 的修改時間（05:02:36）晚於 `cost.csv`（05:02:10），應該是之後加了 `cost_summary`。我無法證明目前的 `cost()` 和實際執行的版本一字不差，但 `cost_run.log` 的輸出格式、步驟名稱、`cost_checks.json` 的鍵都和目前程式一致。
- repo 副本的 `PROGRESS.md`、`README.md`（04:21）是上一輪收尾時的 commit（04:21:53），早於本輪計畫，跟這次計時無關。
