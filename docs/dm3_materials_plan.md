# 論文補充材料：執行計畫

> 狀態：**完成（2026-12-04）**，結果見 [dm3_materials_result.md](dm3_materials_result.md)
> 對應 [驗收標準](dm3_materials_acceptance.md)、[確認清單](dm3_materials_checklist.md)。
> 目的：補齊 HW3 評分表裡「實驗材料還不夠」的 6 項，讓論文 §3–§8 每一節都有能引用的數字和圖。這一輪**不寫論文和簡報**，也不改已有的結果。

## 共同規則

- **test 不重跑。** 錯誤分解（M3）只讀已存的 `analysis/personal/test_ranks_final.csv`；候選池敏感度（M6）只在 val 上做。
- **不覆蓋任何已有的模型、設定和結果。** 新的輸出都放在 `analysis/materials/`、`reports/materials/`、`data/materials/`（暫存）。計時時重新訓練的模型存到暫存資料夾，只用來比對，不取代 `models/rerank/reranker.pkl`。
- 程式放 `scripts/vec/materials.py`，用子指令分開執行。唯一改到的既有程式是 `scripts/vec/rerank.py`：`dplus` / `features` 多一個預設為 None 的 `keep` 參數，給 M6 限制候選池用；不傳時行為不變（M1 會比對重算的特徵和存檔完全相同）。需要前文編碼的步驟設 `HF_HOME=models HF_HUB_OFFLINE=1`。
- 所有隨機抽樣固定 seed 0。
- 每個階段做完，開**全新的 agent** 驗收（不重算訓練，只重算統計和比對檔案），全部 PASS 才進下一階段。

## 要補的 6 項

| # | 材料 | 對應評分 | 做法 | 產出 |
|---|---|---|---|---|
| M1 | **建置和推論成本** | §8.1（7 分）「比較主方法和 baseline 的建置、推論成本」 | 在同一台電腦（RTX 4070）重新計時每一步：貼圖向量化（SigLIP 2，13,851 張）、前文編碼、MostPop / UserFreq / A / A+ 名單、V2 和 V2-k（k-means）、D / D+ 名單、排序特徵、LightGBM 訓練和預測。向量化和訓練的結果只用來和已存檔比對（向量最大差、預測是否相同），不覆蓋。L1 微調和 LLM 改寫沒進最終系統，引用前幾輪已有的數字或註明沒有計時 | `analysis/materials/cost.csv`（步驟、方法、建置或推論、秒、每題毫秒、顯示卡記憶體） |
| M2 | **排序模型的特徵重要度** | §8.1 可解釋性 | 從存好的 `reranker.pkl` 讀 LightGBM 的 gain 和 split 次數，依特徵和特徵群組加總；和階段 3 的消融結果並列 | `analysis/materials/feature_importance.csv` |
| M3 | **錯誤分解** | §8.2（7 分）「錯誤分析、共同模式、第一個要試的改進」 | 最終方法沒在前 10 名命中的題目分成：(a) 答案在 D+ 前 100 名但排在 11–100、(b) 不在候選裡。(b) 再分成：使用者傳過（歷史路線漏掉）、使用者沒傳過但群組出現過、群組第一次出現。val、test 各做一份，再按活躍程度切 | `analysis/materials/errors_{val,test}.csv`、`reports/materials/errors.md` |
| M4 | **流程圖** | §5（13 分）「必須有流程圖」 | 分「事先建好」（貼圖向量、排序模型訓練）和「每次推薦」（使用者歷史 → A+、V2-k、熱門、V1 → D+ 100 張 → 24 個特徵 → LightGBM → 前 10 名）兩段，標出每一步的輸入和輸出。用 PIL 畫成 PNG（300 dpi，論文和簡報共用），另存可編輯的 SVG | `reports/materials/pipeline.{png,svg}` |
| M5 | **處理後實例** | §4（12 分）「主方法和 baseline 各一個處理後的實例」 | 從 val 隨機抽一題（seed 0，限定使用者出題前傳過 ≥ 20 次，才有 3 個興趣群）。主方法：答案貼圖縮圖和最像的 5 張、使用者歷史前 10 張的次數 / 最後使用 / A+ 分數、3 個興趣中心各自最像的貼圖、D+ 前 10 名和來源路線、排序模型輸入（答案和前 3 名的 24 個特徵）。baseline：同一題 A 的前 10 名（依次數）、MostPop 前 10 名 | `reports/materials/example.md`、`reports/materials/example_*.png`、`analysis/materials/example.json` |
| M6 | **候選池敏感度（只在 val）** | §3 / §6「test 期資訊不能進入處理後資料」 | 目前候選池含「題目之後才第一次出現」的貼圖。改成**只保留出題當下群組已經出現過的貼圖**，重算 val 的 V2、V2-k、D、D+ 和最終方法（排序模型不重訓，只用新候選重算特徵再預測）。另外報告有多少題答案在新規則下根本答不到（群組第一次出現的貼圖） | `analysis/materials/pool_sensitivity_val.csv`、`reports/materials/pool_sensitivity.md` |

## 階段

| 階段 | 內容 | 預計時間 |
|---|---|---|
| 1 | M2 特徵重要度、M3 錯誤分解（只讀已存檔） | 約 15 分鐘 |
| 2 | M1 成本計時（含重新向量化和重新訓練，約 10–20 分鐘 GPU） | 約 40 分鐘 |
| 3 | M4 流程圖、M5 處理後實例、M6 候選池敏感度 | 約 1 小時 |
| 4 | 彙整報告 `dm3_materials_result.md`（每項 1–2 段結論，標明對應論文哪一節）、同步到 repo（不 commit） | 約 20 分鐘 |

每階段最後由新 agent 驗收；FAIL 就修正後再開新 agent 驗收，舊報告保留為 `*_roundN_FAIL.md`。

## 不做的事

- 不寫論文、簡報、相關研究（Related Work 需要逐篇查證，之後另外做）。
- 不重跑 test，不改 `configs/personal.json` 和 `models/rerank/`。
- M6 不重新調參、不重訓排序模型；它只回答「候選池的洩漏影響有多大」，不取代主結果。
- 不新增套件（圖用 PIL 畫，不裝 matplotlib）。
