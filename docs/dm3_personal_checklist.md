# 個人化召回與排序：完成確認清單

> 對應 [執行計畫](dm3_personal_plan.md) 和 [驗收標準](dm3_personal_acceptance.md)。
> 用途：每個階段做完時逐項打勾，確認**該做的都做了、該交的檔案都在**。數字要多少才算過，寫在驗收標準；這裡只檢查有沒有完成。
> 每一階段最後一項都是「新 agent 驗收報告全部 PASS」，沒有勾這一項不進下一階段。

---

## 階段 0：指標和共用資料

- [x] NDCG@10、MRR 已加入，所有方法輸出每題的答案名次
- [x] `analysis/personal/baselines_{val,test}.csv` 已產生：隨機、MostPop、UserFreq、A、D × 4 個指標 × 群組 × 答案類別
- [x] A、D 的 Recall 和 `RESULTS.md` 相同
- [x] train 期題目 `analysis/personal/train_questions.csv` 已產生（2,791 題）
- [x] 個人歷史快取已產生（`data/personal/hist_{rtrain,val,test}.jsonl`；另存 SigLIP 2 前文向量 `data/personal/ctx_siglip2_N3_*.npy`）
- [x] 新 agent 驗收報告存到 `reports/personal_stage0_verify.md`，驗收標準 0-1～0-6 全部 PASS

## 階段 1：個人 ID 池

- [x] `scripts/vec/personal.py` 已實作 A+（`stage1`）
- [x] `analysis/personal/val_A+.csv` 已產生（每個 τ 的指標；名額搜尋紀錄在 `val_A+_tuning.csv`）
- [x] D 用 A+ 重調名額，結果已存（`configs/personal.json` 的 `stage1`，每題名次在 `val_ranks_stage1.csv`）
- [x] 活躍程度分組表完成（`val_activity_stage1.csv`）
- [x] 依「採用規則」寫出決定：τ = 7 天、h = 100、v2 = 60、p = 10，D 的 Recall@100 兩群平均 58.93%，比上一輪 53.65% 高 5.3 個百分點 → **採用 A+**
- [x] 新 agent 驗收報告存到 `reports/personal_stage1_verify.md`，驗收標準 1-1～1-5 全部 PASS

## 階段 2：多興趣視覺池、向量偏移、分數融合

- [x] V2-k、S、F 已實作（`personal.py` 的 `stage2`、`visual_routes`、`kmeans`）
- [x] 零樣本前文向量已用 SigLIP 2 算好並存檔；L1 的前文向量用存好的權重算出（`data/personal/ctx_siglip2-ctx-L1_N5_val_g*.npy`）
- [x] `analysis/personal/val_visual.csv` 已產生（V2-k 各 k_max、S 各 α、F 各 λ × 前文來源 × k_max；每題名次在 `val_visual_ranks.csv`）
- [x] 分「使用者沒傳過 / 群組也沒出現過 / 別人用過」和活躍程度的表完成（`val_visual.csv` 的 category：`new_to_user`、`new`、`others_used`、`act_*`（全部題目）、`nu_act_*`（只看使用者沒傳過的答案））
- [x] D+ 重調名額，參數寫入 `configs/personal.json`（`stage2`：歷史 A+、視覺路線 V2-k、h = 80、v2 = 50、p = 10，Recall@100 兩群平均 60.21%；搜尋紀錄 `val_Dplus_tuning.csv`，結果 `val_Dplus.csv`、`val_Dplus_ranks.csv`）
- [x] 依 Q2、Q3 的判斷規則寫出結論：Q2 k_max = 3，使用者沒傳過的答案 Recall@100 15.0% > V2 的 10.9% → **換成 V2-k**；Q3 最佳融合（L1、λ = 0.1）只多 0.11 個百分點 < 1 → **前文在個人化之後沒有幫助**；S（向量偏移）最好是 α = 4 的 13.7%（α = 2 也是 13.7%），低於 V2-k 單獨使用；F 的 0.11 個百分點全部來自沒有視覺池的冷啟動題目
- [x] 新 agent 驗收報告存到 `reports/personal_stage2_verify.md`，驗收標準 2-1～2-6 全部 PASS（第 3 次驗收；前兩次 FAIL 的報告保留為 `personal_stage2_verify_round{1,2}_FAIL.md`）

## 階段 3：第二層排序

- [x] `scripts/vec/rerank.py` 已實作，train 期題目的特徵已存檔（`data/personal/rerank_feats_{rtrain,val}.npz`、`rerank_meta_{rtrain,val}.json`；rtrain 2,791 題，答案在 D+ 前 100 名的 1,637 題用來訓練）
- [x] LightGBM 是否安裝成功已記錄：4.6.0 安裝成功（連帶 SciPy 1.13.1），`requirements-vec.txt` 已更新。因為沒有 scikit-learn，改用 LightGBM 原生的 `lgb.train`
- [x] 邏輯迴歸（和 LightGBM，如果有裝）已訓練，模型存到 `models/rerank/`（只存 val 上最好的那個：`reranker.pkl`）
- [x] `analysis/personal/rerank_val.csv`、`analysis/personal/ablation_val.csv` 已產生（每題名次在 `rerank_val_ranks.csv`）
- [x] 依「採用規則」寫出決定：LightGBM（15 片葉子、100 棵樹）val NDCG@10 兩群平均 0.3652 > D+ 原順序 0.3519 → **採用排序模型**；寫入 `configs/personal.json` 的 `stage3`
- [x] 新 agent 驗收報告存到 `reports/personal_stage3_verify.md`，驗收標準 3-1～3-5 全部 PASS
- [x] val 結果已交給你看過，再跑 test（2026-12-04 確認）

## 階段 4：測試集跑一次 ＋ 結果報告

- [x] test 跑一次，結果在 `analysis/personal/test_*.csv`，有 `test_run.log`（2026-12-04 00:39–00:50，`scripts/vec/personal_test.py`）
- [x] bootstrap 信賴區間已算好（`test_bootstrap.csv`：6 組比較 × 全部 / 使用者沒傳過 × 4 個指標 × 2 群）
- [x] 結果報告 `dm3_personal_result.md` 完成（表格由 `scripts/vec/personal_report.py` 從 csv 產生；案例在 `reports/personal_cases.md`，由 `personal_cases.py` 產生），內容包括：
  - val / test 並列表（全部 baseline 和新方法 × R@10、R@100、NDCG@10、MRR）
  - 活躍程度、答案類別切片
  - 信賴區間
  - ≥ 3 個案例（有幫助、有傷害、方法間不同），附縮圖
  - 各方法的推論時間（建置時間沒有計時，報告第 6 節已註明）
- [x] `results_table.py` 已加入新結果（第 4 節），`RESULTS.md` 重新產生（在 repo 裡；本輪檔案已同步到 repo，尚未 commit）
- [x] [資料分析總覽](dm3_data_analysis_summary.md) 已更新
- [x] `scripts/vec/README.md` 已加上這一輪的執行指令
- [x] 新 agent 驗收報告存到 `reports/personal_stage4_verify.md`，驗收標準 4-1～4-6 全部 PASS（第 4 次驗收；前三次 FAIL 的報告保留為 `personal_stage4_verify_round{1,2,3}_FAIL.md`，問題都是報告文字，數字和程式沒有錯）
- [ ] 結果已交給你看過
