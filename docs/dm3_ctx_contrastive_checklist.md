# 對話找貼圖（V1）對比學習微調：完成確認清單

> 對應 [執行計畫](dm3_ctx_contrastive_plan.md) 和 [驗收標準](dm3_ctx_contrastive_acceptance.md)。
> 用途：每個階段做完時逐項打勾，確認**該做的都做了、該交的檔案都在**。數字要多少才算過，寫在驗收標準；這裡只檢查有沒有完成。
> 每一階段最後一項都是「新 agent 驗收報告全部 PASS」，沒有勾這一項不進下一階段。

---

## 階段 0：前文清理與訓練資料

- [x] 清理規則寫成共用函式，訓練和評估都呼叫同一個
- [x] 清理規則、被濾掉的比例、清理前後各 30 筆前文範例已寫進 `reports/ctx_clean_rules.md`
- [x] 訓練配對檔 `data/ctx_pairs/train_pairs.jsonl` 已產生（含前 10 則清理後的前文）
- [x] 各群負例貼圖池 `data/ctx_pairs/train_pool_g{15,40}.csv` 已產生
- [x] 配對數、前文是空的比例、答案有圖的比例已記錄（15 號 33,239 筆、40 號 14,046 筆；前文清理後是空的 14 / 0 筆；答案有圖 99.7% / 99.9%）
- [x] 新 agent 驗收報告存到 `reports/ctx_stage0_verify.md`，驗收標準 0-1～0-5 全部 PASS

## 階段 1：訓練

- [x] L1 的 6 組（N × 每張貼圖配對上限）訓練完成，結果存到 `analysis/ctx_contrastive/l1_grid.csv`，選出的 N 和上限已記錄（選出 N = 5、不設上限，val V1 Recall@100 兩群平均 6.33%）
- [x] L2 用選出的 N 和上限訓練完成（第 1 個 epoch 最好，val V1 Recall@100 兩群平均 5.65%，低於 L1）
- [x] 每個版本的權重、訓練設定（含 seed、超參數、訓練配對檔的 SHA256）、`train_log.csv` 存在 `models/ctx_ft/<版本>/`
- [x] `encoders.py` 加入 L0 / L1 / L2；`recall_vec.py` 已支援指定圖片向量檔和前文清理
- [x] 訓練用的套件版本有變動的話，已更新 `requirements-vec.txt`（沒有新增或更新套件，不需修改）
- [x] `scripts/vec/README.md` 已加上這一輪的執行指令
- [x] 新 agent 驗收報告存到 `reports/ctx_stage1_verify.md`，驗收標準 1-1～1-5 全部 PASS

## 階段 2：val 評估與選版本

- [x] L0、L1、L2 都在 val 跑完，結果在 `analysis/vector_recall/<版本>/val_*.csv`
- [x] 各版本調好的名額寫入 `configs/vec_recall_<版本>.json`
- [x] 比較表（各版本 × V1 / D × 群組 × 答案類別 × K，和上一輪 SigLIP 2 並列）已完成
- [x] 已依 val 選出要跑 test 的版本，並寫下理由（L1，見 `dm3_ctx_contrastive_result.md` 第 3 節）
- [x] 新 agent 驗收報告存到 `reports/ctx_stage2_verify.md`，驗收標準 2-1～2-4 全部 PASS

## 階段 3：測試集跑一次 ＋ 結果報告

- [x] 選出的版本（L1）在 test 跑一次，結果在 `analysis/vector_recall/<版本>/test_*.csv`
- [x] 結果報告 `dm3_ctx_contrastive_result.md` 完成，內容包括：
  - val / test 並列表
  - 學過的 V1 和零樣本 V1 的比較
  - 新貼圖救回的比例
  - 隨機底線的倍數
  - 20 個例子
- [x] 報告中依「判斷方向的規則」寫出結論：V1 放進第一層，或改做 VLM 貼圖描述
- [x] [資料分析總覽](dm3_data_analysis_summary.md) 和 [上一輪結果](dm3_vector_recall_result.md) 的結論已更新
- [x] 新 agent 驗收報告存到 `reports/ctx_stage3_verify.md`，驗收標準 3-1～3-5 全部 PASS
- [ ] 結果已交給你看過
