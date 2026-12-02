# 圖片向量召回：完成確認清單

> 對應 [執行計畫](dm3_vector_recall_plan.md) 和 [驗收標準](dm3_vector_recall_acceptance.md)。
> 用途：每個階段做完時逐項打勾，確認**該做的都做了、該交的檔案都在**。品質門檻（數字要多少才算過）寫在驗收標準，這裡只檢查有沒有完成。
> 每一階段最後一項都是「新 agent 驗收報告全部 PASS」，沒有勾這一項不進下一階段。

---

## 階段 0：本地環境

- [x] 建好虛擬環境 `work3/.venv`
- [x] 安裝 PyTorch（CUDA 版）、transformers 等套件
- [x] OpenAI CLIP ViT-L/14 已下載到 `work3/models/`
- [x] 套件版本已記錄在 `requirements-vec.txt`
- [x] 環境啟用方式（含 `HF_HOME` 設定）已寫進 `scripts/vec/README.md`
- [x] 新 agent 驗收報告存到 `reports/vec_stage0_verify.md`，驗收標準 0-1～0-4 全部 PASS

## 階段 1：取得 15 號、40 號群組的貼圖圖片

- [x] 壓縮檔 `u-sticker.z01`～`z06`、`u-sticker-patch.zip` 下載完成，大小和 Hugging Face 上一致；另從舊版本 `bed2a268` 補回 `u-sticker.zip`，8 個檔的 SHA256 都和 HF 記錄相同
- [x] 15、40 號群組要用的貼圖清單已產生（`data/u-sticker/needed_stickers.csv`）
- [x] 貼圖已解到 `data/u-sticker/images/`
- [x] 動態貼圖（gif / webm）的中間幀已轉到 `data/u-sticker/frames/`
- [x] 缺圖清單已存成 `data/u-sticker/missing_stickers.csv`，並記錄缺圖比例（缺 15 張；另有 26 張動態貼圖取不出幀，列在 `frame_failed.csv`；可用 99.70%）
- [x] 新 agent 驗收報告存到 `reports/vec_stage1_verify.md`，驗收標準 1-1～1-4 全部 PASS

## 階段 2：貼圖向量化

- [x] 貼圖向量 `embeddings/<模型名>_img.npy` 和對照表 `embeddings/<模型名>_img_index.csv` 已產生
- [x] 近似重複分析完成（每張貼圖最像的另一張的相似度分布，以及「一次貼圖」中有近似重複的比例）
- [x] 文字查圖、以圖查圖的抽樣結果已存成縮圖拼貼（`reports/vec_stage2_samples/`）
- [x] 新 agent 驗收報告存到 `reports/vec_stage2_verify.md`，驗收標準 2-1～2-4 全部 PASS

## 階段 3：向量召回實驗（只用 val）

- [x] 方法 A（只用 ID）、B（V1）、C（V2）、D（混合）都在 val 跑完
- [x] 結果表依「群組 × 方法 × 答案類別（新 / 一次 / 常見）× K」輸出到 `analysis/vector_recall/val_*.csv`
- [x] 隨機底線（K ÷ 候選池大小）已一併列出
- [x] 前文則數、各路名額等參數已調完，寫入 `configs/vec_recall.json`
- [x] 抽 50 則訊息人工確認語言，結果記錄在報告中
- [x] 新 agent 驗收報告存到 `reports/vec_stage3_verify.md`，驗收標準 3-1～3-4 全部 PASS

## 階段 4：測試集跑一次 ＋ 一次貼圖分析

- [x] 用 `configs/vec_recall.json` 在 test 跑一次，結果輸出到 `analysis/vector_recall/test_*.csv`
- [x] 結果報告 `dm3_vector_recall_result.md` 完成，含 val / test 並列表、新貼圖與一次貼圖的救回比例、隨機底線倍數、近似重複比例
- [x] 報告中依「判斷方向的規則」寫出結論：繼續用向量方向，或改評估 VLM 文字描述
- [x] [資料分析總覽](dm3_data_analysis_summary.md) 的「還沒做或還沒確認的」表已更新
- [x] 新 agent 驗收報告存到 `reports/vec_stage4_verify.md`，驗收標準 4-1～4-3 全部 PASS
- [x] baseline 結果已交給你看過，你確認可以進行第二輪

## 階段 5：模型比較（第二輪）

- [x] SigLIP 2 so400m、Qwen3-VL-Embedding-2B 已下載到 `work3/models/`，套件版本更新到 `requirements-vec.txt`
- [x] 兩個模型各自的貼圖向量檔已產生
- [x] Qwen3-VL-Embedding 的「多幀輸入」和「中間一幀」比較完成
- [x] 兩個模型各自在 val 調好參數，寫入各自的參數檔（`configs/vec_recall_<模型名>.json`）
- [x] 兩個模型各在 test 跑一次
- [x] `dm3_vector_recall_result.md` 加上三個模型的比較表和選模型的結論
- [x] 新 agent 驗收報告存到 `reports/vec_stage5_verify.md`，驗收標準 5-1～5-5 全部 PASS
