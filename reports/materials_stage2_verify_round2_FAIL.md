# 論文補充材料 階段 2（M1 成本計時）驗收報告（第 2 輪）

> 驗收者：獨立新 agent（2026-12-04）。沒有重跑 `materials.py cost`、沒有重新訓練、沒有跑 `personal_test.py`。只載入存檔比對，另外用 SigLIP 2 對 100 張貼圖做推論，並在 CPU 上單獨量了一次 `decay_scores`（只為了估重複計算的大小）。
> 第 1 輪報告（`materials_stage2_verify_round1_FAIL.md`）是在自己的檢查做完之後才讀的。
> 驗收程式（暫存）：`C:\Users\USER\AppData\Local\Temp\claude\fe14cbff555e6f57\d373308c-18f8-473c-b611-205a919fdee1\scratchpad\` 下的 `c1c2.py`、`check234.py`、`enc22.py`、`decay.py`。

## 結果

| 標準 | 結果 | 證據 |
|---|---|---|
| C-1 既有檔案沒被改 | PASS | `models/rerank/reranker.pkl` 00:28:33.012（和預期相同，`models/rerank/` 只有這一個檔）；`configs/personal.json` 00:28:40；`analysis/personal/` 最新的是 `test_run.log` 00:50:35；`embeddings/` 最新的是 11/30 15:44；`data/personal/` 最新的是 `rerank_meta_test.json` 00:50:28。全部早於本輪（計時在 04:45–05:03）。`test_run.log` 在 `analysis/personal/` 只有一份；其他同名檔在 `analysis/vector_recall/`（前幾輪）和 repo 副本。 |
| C-2 新輸出位置 | PASS | 整個 work3（排除 `.venv`、`__pycache__`、`.git`，`data/u-sticker` 有逐檔掃）在階段 1 驗收（04:44:53）之後改過的檔案只有：`data/materials/rerank_{feats,meta}_{val,rtrain}.*`（4 個）、`analysis/materials/cost.csv`、`cost_checks.json`、`cost_run.log`、`cost_by_method.csv`、`dm3_materials_checklist.md`、`reports/materials_stage2_verify_round1_FAIL.md`、`scripts/vec/materials.py`，都在准許範圍內。`scripts/vec/rerank.py` 仍是 04:34:53，和 repo 副本 diff 只差 `dplus(..., keep=None)`、`features(..., keep=None)`；`keep=None` 時 `v1t = d['v1_top'][k]`、遮罩那段跳過，走原本的路徑。 |
| 2-1 涵蓋每一步、每個方法有建置和推論 | **FAIL**（只差一處小的重複計算，見問題 1） | 計畫列的步驟（貼圖向量化、前文編碼、MostPop / UserFreq / A / A+、V1、V2、V2-k、D / D+ 組合、排序特徵、LightGBM 訓練和預測）在 `cost.csv` 18 列裡都有。`cost_by_method.csv` 涵蓋主結果表全部 14 個方法：Random（寫明是解析式）、MostPop、UserFreq、A、V1、V2、D、A+、D_A+、V2-k、D+、final 都有建置和推論；S、F 合成一列並寫明「沒有單獨計時」。步驟對應我逐一對過 `personal.stage0/stage1/load_split`、`rerank.dplus/features`、`personal_test.py`：沒有缺的步驟（D 不再算 A 的合併；D_A+ 含 UserFreq，因為 V2 吃次數前 5 名；V2-k 和 D+ 不含 UserFreq）。final 推論 = 前文編碼 + 排序特徵 + 預測：`features` 讀快取的前文向量，不會自己編碼，所以沒有重複。rtrain 前文估計 4.065 ÷ 2,659 × 2,791 = 4.267 秒，note 寫明是 estimated，build 919.316 → 919.32 正確。GPU 欄：只用 CPU 的 10 個步驟算 0；建置峰值取向量化 2.75，final 推論取特徵步驟 2.45（預測是 CPU），都對。S/F 的 192.2 毫秒/題和 `analysis/personal/test_cost.csv` 相同；LLM 0.78 秒/題（12.5 秒 ÷ 16 題）和 9.2 GB 和 `dm3_llm_query_plan.md` 第 103 行相同。**唯一的問題：D+ 列把衰減分數算了兩次**（見問題 1）。 |
| 2-2 重新向量化等於存檔 | PASS | `cost()` 的比對是對 13,851 列逐列算 cosine（`(E*saved).sum(1)/‖E‖/‖saved‖`），順序是 index csv 的順序；`cost_checks.json` 記錄 min / mean cosine 1.0。我確認 index csv 的順序和路徑與 `embed_images.py` 的 `needed_stickers.csv` 篩選結果完全相同，白底合成也相同。自己用 `encoders.get('siglip2')`（HF_HOME=models、HF_HUB_OFFLINE=1）抽 100 列（seed 0，含 42 張動態貼圖的影格；前 10 列是 3653、304、4676、9955、1230、7260、462、10540、11191、6633）每批 10 張重編：最小 cosine 0.99999，平均 0.999999，最大絕對差 0.00094（批次大小不同造成的 fp16 差異），全部 ≥ 0.999。 |
| 2-3 重訓的 LightGBM 等於存檔 | PASS | `data/materials/rerank_feats_{val,rtrain}.npz` 和 `data/personal/` 的 X（265,900×24 / 279,100×24）、y、qid、names 全部 `array_equal`；`rerank_meta_{val,rtrain}.json` 也完全相同。存檔模型（`(c) lightgbm`、leaves=15,trees=100）對新舊兩份特徵的預測最大差 0.0（val 和 rtrain 都是）；用新特徵排出的 val 名次和 `analysis/personal/rerank_val_ranks.csv` 2,659 題全部相同。`cost_checks.json` 的 `retrained_vs_saved_val_pred_max_abs_diff = 0.0`；程式是 `new.predict(Xs) - m.predict(Xs)`，`new` 用 `keep_answered` 後的 rtrain 和 `Lgb(15, 100)`，和 `rerank.train` 相同，而且只在記憶體裡，沒有寫檔。`reranker.pkl` 仍是 00:28:33。 |
| 2-4 每題毫秒與題數 | PASS | n：val 2,659（1,226 + 1,433，和 `rerank_meta_val.json` 相同）、rtrain 2,791、貼圖 13,851（index 和 npy 都是 13,851 列）；載入和訓練 n=0，毫秒留空。18 列裡 17 列 `ms_per_item` 用 csv 的秒數重算完全相同；V1 那列 0.634 ÷ 2,659 × 1000 = 0.2384，csv 寫 0.239，因為程式用的是沒四捨五入的秒數（落在 0.63448–0.6345 之間就會得到 0.239），屬於四捨五入，不是錯。`cost_by_method.csv` 12 個有數字的方法，build_seconds、inference_ms_per_question、兩個 GPU 欄全部用 `cost.csv` 重算一致。 |

## 發現的問題

1. **D+ 的推論時間把衰減分數算了兩次（2-1 的「不重複計算」）。**
   - 檔案：`analysis/materials/cost_by_method.csv` 的 `D+` 列（由 `scripts/vec/materials.py` `cost_summary` 的 `'D+': ([load, emb], [hist, mp, ap, ctx, v1, v2k, dpasm], '')` 產生）。
   - 錯誤：`inference_ms_per_question = 13.538`，同時包含「A+ list (7-day decay)」（`pp.a_plus`，內部呼叫 `decay_scores`）和「V2-k top-200」（`v2k_route` 裡又呼叫一次 `pp.decay_scores`）。實際做 D+ 的 `rerank.dplus` 只算一次 `sc = pp.decay_scores(...)`，A+ 順序（`sorted(sc, ...)`）和 V2-k 都用這份。第 1 輪報告說「這是 D+ 實際的做法」，這點不對：`rerank.dplus` 只算一次（只有 `personal.stage2` 調參時算兩次）。
   - 大小：我在 CPU 上單獨量 `decay_scores` 跑 val 2,659 題 3 次，是 0.561–0.618 秒，也就是 0.21–0.23 毫秒/題，幾乎就是整個 A+ 步驟（0.65 秒）。
   - 正確值：D+ 推論約 13.538 − 0.21～0.24 ≈ **13.30–13.33 毫秒/題**（多算了約 1.6–1.8%）。不用重新計時就能修：在 `cost_summary` 的 D+ note 寫明「A+ 和 V2-k 兩步各算一次衰減分數，實際只算一次；A+ 步驟 0.244 毫秒/題是重複部分的上限」；或是把 D+ 的推論步驟去掉衰減那一份，改用「A+ list − decay」的估計值並標明是估計。
   - 其他方法沒有這個問題：V2-k 本身要算衰減；D_A+ 的 V2 用次數不用衰減；final 只算「排序特徵」一步。

2. **`cost.csv` 的 `used_by` 欄不完整**（小問題，不影響數字；`cost_by_method.csv` 的對應才是對的）。
   - `UserFreq list (counts)` 寫「UserFreq, A, D」，漏了 V2 和 D_A+（V2 取次數前 5 名）。
   - `MostPop list (30-day counts)` 寫「MostPop, A, D, A+, D+」，漏了 D_A+ 和 final。
   - `A+ list (7-day decay)`、`context encoding`、`V1 top-200`、`V2 top-200` 都漏了 D_A+。
   - 這欄由 `cost()` 寫出，`cost()` 這次沒重跑，所以只要在結果報告裡說「方法和步驟的對應以 `cost_by_method.csv` 為準」，或由 `cost_summary` 另外補一份就好。

3. **V2、V2-k 的推論 GPU 峰值含常駐的 SigLIP 2 模型**（建議加註，不影響判定）。
   - `cost_by_method.csv` V2 = 2.28 GB、V2-k = 2.3 GB。這兩條路線推論時只需要貼圖向量（13,851 × 1,152 float32 ≈ 0.06 GB）和中間結果，不需要 SigLIP 2 模型；2.14 GB 是「load SigLIP 2 model」那一步留在顯示卡上的權重。CPU 步驟已改成 0，但這兩列和 CPU 步驟原本的問題是同一類，建議在 note 寫「含常駐的 SigLIP 2 權重約 2.14 GB，本方法推論本身不需要」。V1、D、D_A+、D+、final 推論要編碼前文，模型確實需要常駐，數字合理。

## 第 1 輪問題是否已修正

- 問題 1（缺 Random、D_A+、S、F）：已修正。Random 寫明是解析式；D_A+ 有建置 871.04 秒、推論 2.65 毫秒/題，note 寫明組合時間借用 D；S、F 寫明沒有單獨計時，附 test 上 192.2 毫秒/題。
- 問題 2（final 建置漏 rtrain 前文編碼）：已修正，919.32 秒，note 寫明是用 val 速度估計的 4.27 秒。
- 問題 3（CPU 方法的 GPU 寫 2.27）：已修正，MostPop、UserFreq、A、A+、Random 都是 0。
- 第 1 輪細節提到 D 多算了 A 的合併：已修正，D 不再含 A list。

## 備註（給論文讀者）

- **只跑一次。** 每個數字都是單次 `perf_counter`，沒有暖機、沒有重複、沒有誤差範圍。毫秒以下的步驟（例如 user history lookup 0.012 秒）只能看數量級。
- **模型載入 259.6 秒是冷啟動**（從磁碟的 HF 快取讀 fp16 SigLIP 2），檔案已在記憶體快取時會快很多，不應當成模型本身的成本。貼圖向量化 611.5 秒（44 毫秒/張）也包含 PIL 讀圖、動態貼圖影格和白底合成，不只是 GPU 推論。
- **GPU 欄是 PyTorch 分配的記憶體**（`torch.cuda.max_memory_allocated`），包含常駐張量（模型權重、貼圖向量），不含 CUDA context 和 allocator 保留的部分，`nvidia-smi` 看到的會更高。LightGBM 在 CPU 上，不算進去。
- **final 的推論是上限。** 「排序特徵」這一步（40.16 秒）還包含讀原始 JSON、建立事件索引、`load_split` 順便算的 V2 top-200（final 用不到）、多組一次 K=10 的 D+、寫出 npz/json。其他方法的資料載入沒有計時，所以 final 和 D+ 的差（約 3.1 毫秒/題）高估了特徵計算的成本；LightGBM 預測本身只有 0.036 毫秒/題。
- **建置不含調參**：τ、配額、k、排序模型的網格搜尋都不算，只算「用最終設定建一次」。
- D_A+ 的清單組合時間借用 D 的（同一個 `mixed_list`，只是配額不同）。
- S/F 的 192.2 毫秒/題是 test 上 V2-k + S + F 一起量的，而且 L1 前文向量的快取（`ctx_siglip2-ctx-L1_N5_test_g40.npy` 00:45:37）是在那次 test 執行中才產生，所以這個時間也包含 L1 模型的載入，note 只寫「incl. L1 context encoding」。
- LLM 改寫的 780 毫秒/題只是 Qwen3-4B 生成那一步（每批 16 題），不是完整方法的推論成本。L1 微調的訓練時間確實沒有記錄（`analysis/ctx_contrastive/l1grid.log` 只有每個 epoch 的 loss / R@100 和結束時間 `trained_at`）。
- `scripts/vec/materials.py` 的修改時間（05:13:46）晚於 `cost.csv`（05:02:10），因為 `cost_summary` 之後改寫過。我無法證明目前的 `cost()` 和實際跑的版本一字不差，但 `cost_run.log` 的步驟名稱、輸出順序和 `cost_checks.json` 的鍵都和目前的程式一致。
