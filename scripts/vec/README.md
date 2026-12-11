# 圖片向量召回程式

對應 [執行計畫](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/blob/exp/sticker-recall/docs/dm3_vector_recall_plan.md)。所有指令都在 `work3/` 底下執行。

## 環境

- 虛擬環境：`work3/.venv`（Python 3.9.1；套件版本見 `work3/requirements-vec.txt`）
- 模型：`work3/models/`。執行前請設定以下環境變數，模型才會從本地讀取、不連網：

```bash
export HF_HOME=D:/dataMining/work3/models
export HF_HUB_OFFLINE=1
```

PowerShell：

```powershell
$env:HF_HOME = "D:/dataMining/work3/models"; $env:HF_HUB_OFFLINE = "1"
```

## 執行順序

| 階段 | 指令 | 產出 |
|---|---|---|
| 1 下載 | `python -I scripts/vec/download_parallel.py data/u-sticker/zips 24 u-sticker.z01 u-sticker.z02 u-sticker.z03 u-sticker.z04 u-sticker.z05 u-sticker.z06 u-sticker-patch.zip` | `data/u-sticker/zips/` |
| 1 解壓 | `python -I scripts/vec/extract_stickers.py data/u-sticker 15 40` | `needed_stickers.csv`、`images/`、`missing_stickers.csv` |
| 1 取幀 | `.venv/Scripts/python scripts/vec/make_frames.py data/u-sticker` | `frames/` |
| 2 向量化 | `.venv/Scripts/python scripts/vec/embed_images.py data/u-sticker embeddings` | `embeddings/clip-vit-large-patch14_img.npy`、`_img_index.csv` |
| 3 val | `.venv/Scripts/python scripts/vec/recall_vec.py val 15 40` | `configs/vec_recall.json`、`analysis/vector_recall/val_*.csv` |
| 4 test | `.venv/Scripts/python scripts/vec/recall_vec.py test 15 40`（只能跑一次，已有結果會拒絕執行） | `analysis/vector_recall/test_*.csv`、`test_run.log` |

## 階段 5：其他模型

模型放在 `work3/models/siglip2-so400m-patch14-384/`、`work3/models/Qwen3-VL-Embedding-2B/`（另需 `qwen-vl-utils`、`torchvision`，已記錄在 `requirements-vec.txt`）。`--model` 可選 `siglip2`、`qwen3vl`（動態貼圖取中間一幀）、`qwen3vl-mf`（動態貼圖取 8 幀當影片）。

| 步驟 | 指令 | 產出 |
|---|---|---|
| 8 幀 | `.venv/Scripts/python scripts/vec/make_frames8.py data/u-sticker` | `data/u-sticker/frames8/<貼圖>/0..7.png` |
| 向量化 | `.venv/Scripts/python scripts/vec/embed_images.py data/u-sticker embeddings <model>`（`qwen3vl-mf` 要先跑 `qwen3vl`） | `embeddings/<tag>_img.npy` |
| 抽樣檢查 | `.venv/Scripts/python scripts/vec/stage2_analysis.py 15 40 --model <model>` | `reports/vec_stage2_neardup_<tag>.md`、`reports/vec_stage2_samples/<tag>/` |
| val | `.venv/Scripts/python scripts/vec/recall_vec.py val 15 40 --model <model>` | `configs/vec_recall_<tag>.json`、`analysis/vector_recall/<tag>/val_*.csv` |
| test | `.venv/Scripts/python scripts/vec/recall_vec.py test 15 40 --model <model>`（只能跑一次） | `analysis/vector_recall/<tag>/test_*.csv` |
| 比較 | `.venv/Scripts/python scripts/vec/compare_models.py test 100` | 印出各模型的 Recall@100 |

## 對話找貼圖（V1）對比學習微調

對應 [執行計畫](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/blob/exp/sticker-recall/docs/dm3_ctx_contrastive_plan.md)。圖片向量沿用 SigLIP 2 的 `embeddings/siglip2-so400m-patch14-384_img.npy`，只訓練文字端。前文清理規則在 `ctx_clean.py`，訓練和評估共用。

| 步驟 | 指令 | 產出 |
|---|---|---|
| 訓練配對 | `.venv/Scripts/python scripts/vec/build_ctx_pairs.py 15 40` | `data/ctx_pairs/{bots.json, train_pairs.jsonl, train_pool_g*.csv}`、`reports/ctx_clean_rules.md` |
| L1（6 組） | `.venv/Scripts/python scripts/vec/train_ctx.py l1grid` | `models/ctx_ft/L1_N*_cap*/`、選出的 `models/ctx_ft/L1/`、`analysis/ctx_contrastive/l1_grid.csv` |
| L2 | `.venv/Scripts/python scripts/vec/train_ctx.py l2`（沿用 L1 選出的 N 和上限） | `models/ctx_ft/L2/` |
| val | `.venv/Scripts/python scripts/vec/recall_vec.py val 15 40 --model siglip2-ctx-L0`（L1、L2 同理） | `analysis/vector_recall/siglip2-ctx-L*/`、`configs/vec_recall_siglip2-ctx-L*.json` |
| test | `.venv/Scripts/python scripts/vec/recall_vec.py test 15 40 --model <選出的版本>`（只能跑一次） | `analysis/vector_recall/<版本>/test_*.csv` |

每個版本的資料夾 `models/ctx_ft/<版本>/` 裡有：權重 `head.pt`（L2 另有 `text_layers.pt`）、`config.json`（seed、超參數、訓練配對檔的 SHA256、被保留的 epoch）、`train_log.csv`（每個 epoch 的 train loss 和 val V1 Recall@100）。

## 個人化召回與排序

對應 [執行計畫](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/blob/exp/sticker-recall/docs/dm3_personal_plan.md)、[結果報告](../../docs/dm3_personal_result.md)。圖片向量沿用 SigLIP 2，L1 前文向量用 `models/ctx_ft/L1/` 的權重；需要 LightGBM（已列在 `requirements-vec.txt`）。

| 步驟 | 指令 | 產出 |
|---|---|---|
| 階段 0：baseline、共用快取 | `.venv/Scripts/python scripts/vec/personal.py stage0` | `analysis/personal/baselines_{val,test}.csv`、`{val,test}_ranks_g*.csv`、`train_questions.csv`、`data/personal/hist_*.jsonl`、`ctx_siglip2_N3_*.npy` |
| 階段 1：A+（完整歷史 + 時間衰減） | `.venv/Scripts/python scripts/vec/personal.py stage1` | `analysis/personal/val_A+*.csv`、`val_activity_stage1.csv`、`configs/personal.json` 的 `stage1` |
| 階段 2：V2-k、S、F、D+ | `.venv/Scripts/python scripts/vec/personal.py stage2` | `analysis/personal/val_visual*.csv`、`val_Dplus*.csv`、`configs/personal.json` 的 `stage2` |
| 階段 3：排序特徵 | `.venv/Scripts/python scripts/vec/rerank.py features rtrain val` | `data/personal/rerank_feats_*.npz`、`rerank_meta_*.json` |
| 階段 3：訓練排序模型 | `.venv/Scripts/python scripts/vec/rerank.py train` | `models/rerank/reranker.pkl`、`analysis/personal/rerank_val*.csv`、`ablation_val.csv`、`configs/personal.json` 的 `stage3` |
| 階段 4：test | `.venv/Scripts/python scripts/vec/personal_test.py`（只能跑一次；`test_run.log` 存在時拒絕執行） | `analysis/personal/test_{summary,ranks_final,bootstrap,cost}.csv`、`test_run.log` |
| 案例 | `.venv/Scripts/python scripts/vec/personal_cases.py` | `reports/personal_cases.md`、`reports/personal_cases/*.png` |
| 報告表格 | `PYTHONIOENCODING=utf-8 .venv/Scripts/python scripts/vec/personal_report.py > reports/personal_tables.md` | 結果報告裡的全部表格 |

需要前文向量的步驟（stage0、stage2、personal_test）要設 `HF_HOME=models HF_HUB_OFFLINE=1`。

## 論文補充材料

對應 [執行計畫](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/blob/exp/sticker-recall/docs/dm3_materials_plan.md)、[結果報告](../../docs/dm3_materials_result.md)。只讀已存的模型和結果，不改 `configs/`、`models/`、`analysis/personal/`，test 不重跑。輸出在 `analysis/materials/`、`reports/materials/`，暫存在 `data/materials/`。

| 材料 | 指令 | 產出 |
|---|---|---|
| M2 特徵重要度 | `.venv/Scripts/python scripts/vec/materials.py importance` | `analysis/materials/feature_importance.csv` |
| M3 錯誤分解 | `.venv/Scripts/python scripts/vec/materials.py errors` | `analysis/materials/errors_{val,test}.csv`、`reports/materials/errors.md` |
| M1 成本計時（約 15 分鐘 GPU；重新向量化和重訓只用來比對） | `.venv/Scripts/python scripts/vec/materials.py cost`，再 `materials.py cost_summary` | `analysis/materials/cost.csv`、`cost_checks.json`、`cost_by_method.csv` |
| M4 流程圖 | `.venv/Scripts/python scripts/vec/materials.py pipeline` | `reports/materials/pipeline.{png,svg}` |
| M5 處理後實例 | `.venv/Scripts/python scripts/vec/materials.py example` | `reports/materials/example.md`、`example_*.png`、`analysis/materials/example.json` |
| M6 候選池敏感度（只在 val） | `.venv/Scripts/python scripts/vec/materials.py pool`（只重寫報告：`materials.py pool_report`） | `analysis/materials/pool_sensitivity_val.csv`、`pool_size_val.csv`、`reports/materials/pool_sensitivity.md`、`data/materials/seenpool/` |
| 受限候選池 test（評審後補跑，只跑一次） | `.venv/Scripts/python scripts/vec/materials.py pool_test`（結果檔已存在時拒絕執行） | `analysis/materials/pool_{sensitivity,size,ranks,bootstrap}_test.csv`、`pool_test_run.log`、`reports/materials/pool_sensitivity_test.md`、`data/materials/seenpool_test/` |
| 凍結歷史檢查（評審後補跑，只用 CPU；test 只跑一次） | `.venv/Scripts/python scripts/vec/frozen_check.py val`，再 `frozen_check.py test`（log 已存在時拒絕執行） | `analysis/materials/frozen_{val,test,ranks_test,bootstrap_test}.csv`、`frozen_tau.json`、`frozen_test_run.log` |
| 完整嚴格版（評審後補跑；test 只跑一次） | 設 `HF_HOME=models HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8`，依序 `.venv/Scripts/python scripts/vec/strict.py selfcheck`、`stage0`、`stage1`、`stage2`、`features val rtrain`、`train`、`test`（`analysis/strict/test_started.txt` 存在時拒絕執行）；之後 `strict_extra.py` 補算最終 vs A+ | `analysis/strict/`、`configs/strict.json`、`data/strict/`（特徵和前文向量快取）、`models/strict/reranker.pkl` |

cost、example、pool 要設 `HF_HOME=models HF_HUB_OFFLINE=1`；輸出含中文時加 `PYTHONIOENCODING=utf-8`。`rerank.py` 的 `dplus` / `features` 多了預設為 None 的 `keep` 參數（M6 用來限制候選池），不傳時行為不變。
