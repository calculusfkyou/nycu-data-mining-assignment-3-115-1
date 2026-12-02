# LLM 產生檢索文字：完成確認清單

> 對應 [執行計畫](dm3_llm_query_plan.md) 和 [驗收標準](dm3_llm_query_acceptance.md)。
> 用途：每個階段做完時逐項打勾，確認**該做的都做了、該交的檔案都在**。數字要多少才算過，寫在驗收標準；這裡只檢查有沒有完成。
> 每一階段最後一項都是「新 agent 驗收報告全部 PASS」，沒有勾這一項不進下一階段。

---

## 階段 0：LLM 環境

- [x] Qwen3-4B-Instruct-2507 已下載到 `work3/models/`（固定版本 `cdbee75f`，12 個檔都和 HF 記錄相同：4 個大檔比對大小和 SHA256，其餘 8 個比對大小和 git SHA1）
- [x] 不連網載入、生成文字都正常
- [x] 每題生成時間已量測，計畫中的預估時間已更新（每題 0.78 秒）
- [x] 套件有變動的話，已更新 `requirements-vec.txt`（沒有新增套件，不需修改）
- [x] 新 agent 驗收報告存到 `reports/llm_stage0_verify.md`，驗收標準 0-1～0-4 全部 PASS

## 階段 1：試驗（val 600 題）

- [x] 試驗題目清單 `analysis/llm_query/pilot_questions.csv` 已產生（每群 300 題）
- [x] 每版提示詞的 LLM 輸出已存到 `analysis/llm_query/cache_<版本>.jsonl`
- [x] 試驗結果表 `analysis/llm_query/pilot_summary.csv` 已產生（版本 × 合併方式 × 群組 × 答案類別）
- [x] 試驗報告 `reports/llm_query_pilot.md` 完成，內容包括：
  - 提示詞全文
  - 結果表（和零樣本 V1 並列）
  - 20 題範例（附答案縮圖）
  - 解析失敗的比例
- [x] 已選出提示詞版本和合併方式，並依「要不要繼續」的規則寫出決定（p2、取最大值；兩群都不到隨機的 2 倍 → 停在階段 1）
- [x] 新 agent 驗收報告存到 `reports/llm_stage1_verify.md`，驗收標準 1-1～1-7 全部 PASS
- [ ] 試驗結果已交給你看過（如果決定停在這裡，就跳過階段 2、3）

## 階段 2：完整 val

- [ ] val 全部題目的 LLM 輸出已存檔
- [ ] `encoders.py`、`recall_vec.py` 已接上 V1-LLM，上一輪各模型的結果不受影響
- [ ] val 跑完，結果在 `analysis/vector_recall/<版本>/val_*.csv`，名額寫入 `configs/vec_recall_<版本>.json`
- [ ] 比較表完成：V1-LLM、零樣本 V1、L1，以及各自的混合方法
- [ ] `scripts/vec/README.md` 已加上這一輪的執行指令
- [ ] 新 agent 驗收報告存到 `reports/llm_stage2_verify.md`，驗收標準 2-1～2-5 全部 PASS

## 階段 3：測試集跑一次 ＋ 結果報告

- [ ] test 題目的 LLM 輸出已存檔，test 跑一次，結果在 `analysis/vector_recall/<版本>/test_*.csv`
- [ ] 結果報告 `dm3_llm_query_result.md` 完成，內容包括：
  - val / test 並列表
  - 新貼圖救回的比例
  - 隨機底線的倍數
  - 和零樣本 V1、L1 的比較
  - 20 個例子
- [ ] 報告中依「判斷方向的規則」寫出結論
- [ ] [資料分析總覽](dm3_data_analysis_summary.md) 已更新
- [ ] 新 agent 驗收報告存到 `reports/llm_stage3_verify.md`，驗收標準 3-1～3-5 全部 PASS
- [ ] 結果已交給你看過
