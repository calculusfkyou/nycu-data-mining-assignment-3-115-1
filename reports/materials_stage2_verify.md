# 論文補充材料 階段 2（M1 成本計時）驗收報告（第 3 輪）

> 驗收者：獨立新 agent（2026-12-04）。沒有重跑 `materials.py cost`、沒有重新訓練、沒有跑 `personal_test.py`，也沒有改任何既有檔案。只載入存檔比對，另外用 SigLIP 2 對 100 張貼圖做推論。`cost_summary` 是在記憶體裡跑的（把 `write_csv` 換成只收集結果，不寫檔），用來確認目前程式的輸出和存檔一致。
> 第 1、2 輪報告（`materials_stage2_verify_round{1,2}_FAIL.md`）是在自己的檢查全部做完之後才讀，只用來確認舊問題已修正。
> 驗收程式（暫存）：`C:\Users\USER\AppData\Local\Temp\claude\fe14cbff555e6f57\d373308c-18f8-473c-b611-205a919fdee1\scratchpad\` 下的 `v3_files.py`、`v3_embed.py`、`v3_summary.py`。

## 結果

| 標準 | 結果 | 證據 |
|---|---|---|
| C-1 既有檔案沒被改 | PASS | `models/rerank/reranker.pkl` 00:28:33.012；`configs/personal.json` 00:28:40；`analysis/personal/` 最新的是 `test_run.log` 00:50:35；`data/personal/` 最新的是 `rerank_meta_test.json` 00:50:28；`embeddings/` 最新的是 11/30 15:44。全部早於本輪（計時 04:45–05:03）。`models/` 底下 04:00 之後沒有任何新檔或改動。`test_run.log` 在 `analysis/personal/` 只有一份，其他同名檔在 `analysis/vector_recall/`（前幾輪）和 repo 副本。 |
| C-2 新輸出位置 | PASS | 整個 work3（排除 `.venv`）在 04:30 之後改過的檔案只有：`analysis/materials/`（feature_importance、errors_{val,test}、cost、cost_checks、cost_run.log、cost_by_method）、`data/materials/`（errors_*_questions、rerank_{feats,meta}_{val,rtrain}）、`reports/materials/errors.md`、`reports/materials_stage{1,2}_verify*.md`、`dm3_materials_{plan,checklist}.md`、`scripts/vec/rerank.py`（04:34:53）、`scripts/vec/materials.py`（05:21:36），都在准許範圍內。`rerank.py` 和 repo 副本 diff 只差 `dplus(..., keep=None)`、`features(..., keep=None)`：`keep=None` 時 `mask=None`、`v1t = d['v1_top'][k]`、V2-k 不加遮罩，走原本的路徑。 |
| 2-1 涵蓋每一步、每個方法有建置和推論 | PASS | 計畫 M1 列的步驟（貼圖向量化、前文編碼、MostPop / UserFreq / A / A+、V2、V2-k、D / D+ 組合、排序特徵、LightGBM 訓練和預測，外加 V1）在 `cost.csv` 18 列裡都有。`cost_by_method.csv` 涵蓋主結果表 14 個方法：Random（寫明是解析式）、MostPop、UserFreq、A、V1、V2、D、A+、D_A+、V2-k、D+、final 都有建置和推論；S、F 合成一列，寫明沒有單獨計時，附 `test_cost.csv` 的 192.2 毫秒/題（相符）；L1 微調、LLM 改寫各一列寫明原因。步驟對應見下一節，我依 `personal.py`、`rerank.py`、`personal_test.py` 自己列了一份，12 個有數字的方法和 `cost_summary` 的步驟清單逐字相同。重複計算只有 D+ 一處（衰減分數），note 有寫，而且大小寫得對。估計值都有標明。GPU 欄：10 個只用 CPU 的步驟算 0；建置峰值取向量化 2.75 GB；推論峰值 V1 / D / D_A+ / D+ 取前文編碼 2.38、V2 2.28、V2-k 2.30、final 取特徵步驟 2.45，都對。V2、V2-k 的常駐權重 note 正確。LLM 0.78 秒/題、9.2 GB 和 `dm3_llm_query_plan.md` 第 103 行相同（12.5 秒 ÷ 16 題）。 |
| 2-2 重新向量化等於存檔 | PASS | `cost()` 對 13,851 列逐列算 cosine（`(E*saved).sum(1)/‖E‖/‖saved‖`），E 的順序就是 `siglip2-so400m-patch14-384_img_index.csv` 的順序，白底合成和 batch 32 與 `embed_images.py` 相同；`cost_checks.json`：rows 13,851，min / mean cosine 1.0。我自己用 `encoders.get('siglip2')`（HF_HOME=models、HF_HUB_OFFLINE=1，同樣白底合成）抽 100 列（seed 20261204，含 42 張動態貼圖的影格）。前 5 列 17、41、89、253、338（3 張 png、2 張 gif）cosine 都是 1.0；100 列最小 0.9999968，全部 ≥ 0.999。 |
| 2-3 重訓的 LightGBM 等於存檔 | PASS | `data/materials/rerank_feats_{val,rtrain}.npz` 和 `data/personal/` 的 X（265,900×24 / 279,100×24）、y、qid、names 全部相同；`rerank_meta_{val,rtrain}.json` 也完全相同。`reranker.pkl` 仍是 00:28:33；存檔模型是 `(c) lightgbm`、100 棵樹、15 葉，對新舊兩份 val 特徵的預測最大差 0.0。`cost_checks.json` 的 `retrained_vs_saved_val_pred_max_abs_diff = 0.0`；程式是 `new.predict(Xs) - m['model'].predict(Xs)`，`new = rr.Lgb(15, 100).fit(...)` 用 `keep_answered` 後的 rtrain 特徵，和 `rerank.train` 選出模型的做法相同，只留在記憶體，沒有寫檔。 |
| 2-4 每題毫秒與題數 | PASS | n：val 2,659（`rerank_meta_val.json` 2,659 題）、rtrain 2,791（meta 和 `train_questions.csv` 都是 2,791）、貼圖 13,851（index 13,851 列）；模型載入和 LightGBM 訓練 n=0，毫秒留空。18 列 `ms_per_item` 用 csv 秒數重算，差距都 ≤ 0.0015（程式用沒四捨五入的秒數）。`cost_by_method.csv` 12 個方法的 build_seconds、inference_ms_per_question、兩個 GPU 欄全部從 `cost.csv` 重算一致，最大差 0.004（final 建置 919.316 → 919.32，四捨五入）。另外在記憶體裡跑目前的 `cost_summary`，15 列和存檔逐格相同。 |

## 各方法的步驟對應（2-1 細節）

依實作程式核對（`personal.stage0/stage1/load_split/visual_routes`、`rerank.dplus/features`、`personal_test.main`）：

| 方法 | 實作 | 推論步驟（cost_by_method） | 結論 |
|---|---|---|---|
| MostPop | `G.pop(t, 100)` | MostPop | 正確 |
| UserFreq | 歷史 → `Counter.most_common(100)` | history + UserFreq | 正確 |
| A | `dict.fromkeys(hist50 + pop50)[:100]` | history + MostPop + UserFreq + A | 正確 |
| V1 | 前文編碼 → `T @ Pg.T` top-200 | ctx + V1 | 正確；建置 = 載入 + 向量化 |
| V2 | 次數前 H=5 → `v2_scores` | history + UserFreq + V2 | 正確 |
| D | `mixed_list(hist50, pop50, V1, V2)` | history + MostPop + UserFreq + ctx + V1 + V2 + D 組合 | 正確（不再含 A 的合併） |
| A+ | `a_plus(τ=7)` + 熱門補滿 | history + MostPop + A+ + 補熱門 | 正確 |
| D_A+ | `mixed_list(A+ 歷史, pop100, V1, V2(次數前 5))` | 再加 UserFreq（V2 要用）、A+ | 正確；組合時間借 D，note 有寫 |
| V2-k | `decay_scores` → k-means（k=3）→ 排除歷史 | history + V2-k | 正確（V2-k 步驟本身含衰減分數） |
| D+ | `rerank.dplus`：衰減分數算一次，A+ 順序和 V2-k 共用 | history + MostPop + A+ + ctx + V1 + V2-k + D+ 組合 | 衰減分數算兩次，note 寫明「約 0.2 毫秒/題重複」；A+ 步驟 0.244 毫秒/題含排序，所以 0.2 是合理的估計 |
| final | 前文向量讀快取 → `features`（內含 D+）→ LightGBM | ctx + 排序特徵 + 預測 | 沒有重複（`features` 不編碼前文）；建置 = 載入 + 向量化 + rtrain 特徵 + 訓練 + 估計 4.27 秒的 rtrain 前文編碼（note 標明是估計） |
| S、F | `visual_routes` | 沒有單獨計時，引用 test 上 V2-k + S + F 一起量的 192.2 毫秒/題 | 原因有寫；數字和 `analysis/personal/test_cost.csv` 相同 |

`cost_checks.json` 的 `dplus_lists_equal: true` 也證明分步計時組出來的 D+ 名單就是存檔裡的候選（2,659 題）。

## 發現的問題

沒有會讓任何一項 FAIL 的問題。

第 1、2 輪的問題都已修正：
- 第 1 輪：缺 Random、D_A+、S、F → 已補（Random 寫明解析式；D_A+ 有數字；S/F 寫明原因）。final 建置漏 rtrain 前文 → 已加估計 4.27 秒並標明。CPU 方法 GPU 寫 2.27 → 已改 0。D 多算 A 的合併 → 已移除。
- 第 2 輪：D+ 衰減分數重複計算 → note 已寫明，大小（約 0.2 毫秒/題）和實測相符。V2、V2-k 推論 GPU 含常駐權重 → note 已加。`used_by` 欄不完整 → 依這輪的驗收說明只列在備註。

## 備註（給論文讀者）

- **`cost.csv` 的 `used_by` 欄仍不完整**（只是說明用，數字以 `cost_by_method.csv` 為準）：`UserFreq list` 寫「UserFreq, A, D」，漏了 V2、D_A+；`MostPop list` 漏了 D_A+、final；`A+ list`、`context encoding`、`V1 top-200`、`V2 top-200` 漏了 D_A+；`user history lookup` 寫「all personal methods」，但 MostPop 和 V1 不用。論文引用時請以 `cost_by_method.csv` 的步驟欄為準。
- **每個數字只量一次。** 單次 `perf_counter`，沒有暖機、沒有重複、沒有誤差範圍。毫秒以下的步驟只能看數量級。
- **模型載入 259.6 秒是冷啟動**（從磁碟讀 fp16 SigLIP 2，含第一次 CUDA 初始化），佔建置 871 秒的 30%，換一次執行可能差很多。向量化 611.5 秒（44 毫秒/張）也含 PIL 讀圖、白底合成，不只是 GPU。
- **GPU 欄是 `torch.cuda.max_memory_allocated`**，包含常駐張量（模型權重約 2.14 GB、貼圖向量），不含 CUDA context 和 allocator 保留的部分，`nvidia-smi` 會看到更多。只用 CPU 的步驟寫 0 是「方法不需要 GPU」的意思。
- **final 的推論 16.67 毫秒/題是上限。** 「排序特徵」這一步（40.16 秒）除了 note 列的歷史、A+、V1、用不到的 V2、V2-k、D+ 和寫檔之外，還包含讀群組原始 JSON、建事件索引（`build_rows`）、把貼圖向量載到 GPU、多組一次 K=10 的 D+。其他方法的資料載入都沒有計時，所以 final − D+ 的差（約 3.1 毫秒/題）高估了特徵計算的成本；LightGBM 預測本身只有 0.036 毫秒/題。note 只寫 upper bound，沒有列出資料載入這部分。
- **S/F 的 192.2 毫秒/題**是在 test（2,525 題）上量的，F 同時算了 SigLIP 2 和 L1 兩種前文來源，也包含 L1 模型載入和 L1 前文編碼（快取檔在那次執行中才產生）；但 S 要用的 zero-shot SigLIP 2 前文向量是讀快取，不在這個時間裡。
- **建置不含調參**：τ、配額、k、排序模型的網格搜尋都不算，只算「用最終設定建一次」。
- **L1 微調的訓練時間確實沒有記錄**：`models/ctx_ft/*/train_log.csv` 只有 loss 和 R@100；`analysis/ctx_contrastive/l1grid.log` 的 `trained_at` 只有結束時間（6 組 19:26:19–19:26:44），沒有開始時間，算不出時長。計畫文件只有「每組約 1–3 分鐘」的事前估計。
- LLM 改寫 780 毫秒/題只是 Qwen3-4B 生成那一步（每批 16 題），不是完整方法的推論成本。
- `scripts/vec/materials.py` 的修改時間（05:21:36）晚於 `cost.csv`（05:02:10）和 `cost_by_method.csv`（05:20:07）。我確認目前的 `cost_summary` 輸出和存檔逐格相同；`cost()` 無法證明和實際執行的版本一字不差，但 `cost_run.log` 的步驟名稱、順序和 `cost_checks.json` 的鍵都和目前程式一致。
- repo 副本（`nycu-data-mining-assignment-3-115-1/`）04:17–04:30 有 git commit / fetch 的改動，早於階段 1 的第一個輸出（04:31），是上一輪收尾，跟這次計時無關。
