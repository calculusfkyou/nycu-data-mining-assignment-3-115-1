# HW3 目前進度（2026-12-04）

> 給組員確認用。分支：`exp/sticker-recall`（已 push 到 GitHub）。
> 截止：**12/14（一）23:59** 交報告 PDF 和簡報，12/15（二）上台 8 分鐘。還剩 10 天。
> 詳細數字和過程都在 [docs/](docs/)，這份只放重點和要大家決定的事。全部實驗的數字整理在 [RESULTS.md](RESULTS.md)。

---

## 1. 題目（已定）

**情境感知的個人化貼圖推薦。** 在 Telegram 遊戲群組裡，使用者要回一張貼圖時，根據前文和他自己的使用紀錄，推薦他接下來最可能傳的貼圖。

| 項目 | 定義 |
|---|---|
| 資料 | U-Sticker（Hugging Face `metchee/u-sticker`，SIGIR'25，MIT 授權），只用 Game 類的 **15 號**（原神，英文）和 **40 號**（Mobile Legends 新加坡群，新加坡英文夾馬來語） |
| 使用者 / 貼圖 | 15 號 484 人、9,202 張；40 號 767 人、4,929 張。兩群沒有共同使用者，分開評估 |
| 一題 | 一次「某人傳貼圖」的事件。輸入是前 N 則文字訊息加上這個人到當下為止的貼圖紀錄；答案是他實際傳的那張 |
| 候選池 | 該群組出現過、而且有圖的貼圖（15 號 9,178 張、40 號 4,912 張） |
| 切分 | 依時間：train < 2024-07-01 ≤ val < 2024-10-01 ≤ test。參數只在 val 上調，test 每個設定只跑一次 |
| 題數 | 每人最多 20 題（seed 0）。val 1,226 / 1,433 題，test 1,214 / 1,311 題。第二層排序另用 train 期最後 3 個月（2024-04-01～06-30）的 2,791 題訓練 |
| 指標 | Recall@10、Recall@100、NDCG@10、MRR；顯著性用以使用者為單位的配對 bootstrap（1,000 次） |
| 排除 | 答案是 offensive 的題目（資料集已移除圖片）、匿名傳送者 |

**為什麼難：** test 期約一半的答案是「這個使用者以前沒傳過的貼圖」，其中很多是群組裡第一次出現的新貼圖。只靠貼圖 ID 的方法（使用者歷史、熱門、BPR-MF 這類）對新貼圖一定是 0 分，所以要讓模型看懂貼圖的**圖片內容**。

## 2. 做完的實驗

第 1–3 輪是**第一層召回**（從幾千張裡挑出 100 張候選）。第 4 輪把召回改成個人化，再加上**第二層排序**，指標也補上 NDCG@10 和 MRR。

| 輪次 | 做了什麼 | 結果 | 文件 |
|---|---|---|---|
| 0 資料分析 | 全部 67 群統計、選群組、時間切分、只用 ID 的召回上限 | 只靠 ID，Recall@100 最多約 50%；另一半是使用者沒用過的貼圖 | [資料分析總覽](docs/dm3_data_analysis_summary.md) |
| 1 圖片向量召回 | CLIP、SigLIP 2、Qwen3-VL-Embedding 把貼圖轉成向量，比較兩條路：V1「前文找圖」、V2「使用者常用的圖找相似的圖」 | **SigLIP 2 最好。V2 有用，V1 幾乎沒用** | [向量召回結果](docs/dm3_vector_recall_result.md) |
| 2 微調 V1 | 用 train 期 4.7 萬筆「前文 → 貼圖」做對比學習 | V1 只對常見貼圖變好，新貼圖還是推不出來，混合方法沒有變好 | [對比學習結果](docs/dm3_ctx_contrastive_result.md) |
| 3 LLM 產生檢索文字 | Qwen3-4B 讀前文，寫 5 個「接下來可能的貼圖描述」，再用描述找圖（類似 HyDE） | val 600 題試驗：新貼圖只有隨機的 1.2–1.5 倍，照計畫停在試驗 | [試驗報告](reports/llm_query_pilot.md) |
| 4 個人化召回與排序 | A+：使用者完整歷史 + 7 天時間衰減；V2-k：個人歷史分 3 群各自找相似圖；S：用個人向量偏移前文向量；F：V2-k 和前文分數融合；D+：新的混合清單；最後用 LightGBM 重排前 100 名 | **最大進步來自 A+**；V2-k 對使用者沒傳過的貼圖小幅有用；S、F 幫助很小；排序模型再多一點 | [個人化結果](docs/dm3_personal_result.md) |

### 主要結果：test，SigLIP 2（%）

「沒傳過」= 答案是使用者出題前沒傳過的貼圖（15 號 663 題、40 號 599 題）。隨機挑 100 張的命中率：15 號 1.09%、40 號 2.04%。

| 方法 | 15 R@10 | 15 R@100 | 15 NDCG@10 | 15 MRR | 15 沒傳過 R@100 | 40 R@10 | 40 R@100 | 40 NDCG@10 | 40 MRR | 40 沒傳過 R@100 |
|---|---|---|---|---|---|---|---|---|---|---|
| A 只用 ID（使用者歷史前 50 + 30 天熱門） | 29.5 | 41.3 | 18.6 | 15.7 | 2.6 | 37.8 | 51.0 | 25.9 | 22.8 | 2.5 |
| V2 歷史找相似圖 | 2.7 | 8.2 | 1.6 | 1.5 | 10.6 | 3.0 | 10.7 | 1.8 | 1.7 | 14.0 |
| D 混合（第 1 輪） | 25.7 | 44.4 | 17.4 | 16.1 | 9.8 | 32.7 | 56.8 | 24.4 | 23.2 | 14.9 |
| A+ 完整歷史 + 時間衰減 | 39.3 | 46.1 | 26.9 | 23.3 | 2.9 | 51.1 | 55.8 | 37.8 | 33.8 | 3.3 |
| V2-k 多興趣視覺池 | 3.4 | 7.2 | 2.1 | 1.8 | 13.3 | 2.9 | 7.3 | 1.7 | 1.5 | 16.0 |
| D+ 混合（A+、V2-k） | 40.4 | 50.2 | 27.4 | 23.8 | 10.4 | 51.6 | 61.3 | 38.1 | 34.3 | 15.5 |
| **最終：D+ + LightGBM 重排** | **42.2** | **50.2** | **28.3** | **24.4** | 10.4 | **53.5** | **61.3** | **38.6** | **34.3** | 15.5 |

來源：`analysis/personal/test_summary.csv`（完整表含 val、S、F 等方法，見 [RESULTS.md](RESULTS.md) 第 4 節）。

**怎麼讀：**
- 最終方法比第 1 輪的 D：R@10 多 16.5 / 20.8 個百分點，NDCG@10 多 10.9 / 14.3，R@100 多 5.8 / 4.5，全部顯著。
- **進步主要來自 A+。** 把「只看最常用 50 張」改成「完整歷史 + 最近用得多的排前面」，R@10 就多了 9.8 / 13.4 個百分點，好處集中在傳過 20 次以上的使用者。
- V2-k 讓使用者沒傳過的答案 R@100 從 10.6 / 14.0% 升到 13.3 / 16.0%（15 號顯著，40 號不顯著）。
- 排序模型本身只比 D+ 原順序多 R@10 1.7 / 1.8 個百分點（顯著），NDCG@10 在 40 號不顯著。
- 「從前文推貼圖」四種做法（換模型、微調、LLM 改寫、用個人向量偏移前文）都只幫一點或沒幫助。目前最可能的解釋是：使用者傳哪張貼圖主要看習慣，和前文的關係很弱。
- 使用者沒傳過的貼圖還是很難：最終方法前 10 名只命中 5.1 / 6.3%。

### 其他發現

- 約 10% 的「新貼圖」和舊貼圖幾乎是同一張圖（相似度 ≥ 0.98），只是 ID 不同。還沒合併。
- SigLIP 2 認得原神角色，認不太得 Mobile Legends 英雄（[探針結果](reports/domain_probe/)）。
- 動態貼圖（約 4 成）取 8 幀對 V2 有幫助，但整體分數沒變（向量召回結果第 8.3 節）。
- 7 天的時間衰減對「很久以前常用、最近沒用」的貼圖不利，40 號有個傳過 794 次的使用者因此從第 7 名掉到第 61 名（[案例](reports/personal_cases.md)）。

## 3. 對照作業要求：每一節現在有什麼

| 報告章節（配分） | 現有材料 | 還缺 |
|---|---|---|
| 1 Abstract & Intro（7） | 題目、動機（冷啟動）都有 | 定研究問題和 2–3 個貢獻 |
| 2 Related Work（6） | 候選：U-Sticker、PerSRV、IGSR（AAAI 2025）、StickerConv、CLIP、SigLIP 2、LiT、HyDE；整理在 [模型選項](docs/dm3_embedding_model_options.md)。查過：找到的論文都沒有在 U-Sticker 上提出自己的推薦系統並評估（XAlign-SR 拿不到全文，無法確認） | PinnerSage、MIND、PerSRV 已讀原文查證，重疊分析在 [dm3_related_overlap.md](docs/dm3_related_overlap.md)；所有引用記在 [references/](references/README.md)。SigLIP 2、CLIP、LightGBM、LambdaMART、U-Sticker 正式版（SIGIR 2025）、SRS、PESRS、MOD 的書目也已核對，U-Sticker 原論文只評估 MOD 和 SRS、沒有評估個人化模型（已讀第 6 節確認）；IGSR、HyDE、LiT、Qwen3、Qwen3-VL-Embedding、StickerQueries（ACM MM 2025）、PEARL（Findings of EMNLP 2025，資料是微信，不是 U-Sticker）、StickerConv（ACL 2024）、Sticker820K、GSE、XAlign-SR（WWW 2026，全文拿不到）的書目也已核對 |
| 3 Task & Data（12） | 統計表、清理規則、長尾、題目定義都有 | 整理成論文的表格 |
| 4 Data Processing（12） | 前文清理規則（[ctx_clean_rules.md](reports/ctx_clean_rules.md)）、貼圖取幀和向量化、LLM 改寫的提示詞全文、[處理後實例](reports/materials/example.md)（主方法和 A、MostPop 同一題） | 整理成論文的圖和表 |
| 5 Method（13） | 程式都在 `scripts/vec/`；兩層架構（A+、V2-k、D+ 召回 → LightGBM 排序）已定，特徵和消融在 [個人化結果](docs/dm3_personal_result.md)；[流程圖](reports/materials/pipeline.png)（另有可編輯的 SVG） | 寫成段落 |
| 6 Setup（10） | 時間切分、val 調參、test 只跑一次、每人 20 題；4 個指標；baseline：隨機、MostPop、UserFreq、只用 ID（A）、上一輪混合（D） | baseline 選擇理由寫成段落；候選池含未來才出現的貼圖，[候選池敏感度](reports/materials/pool_sensitivity.md)：val 最終 R@10 掉 2.3 / 0.9 個百分點，但超過 A+ 的幅度從 3.8 / 1.6 縮到 1.5 / 0.7，要寫進論文 |
| 7 Results（18） | 主表（val / test 並列）、活躍程度和答案類別切片、bootstrap 信賴區間 | 整理成論文的表格 |
| 8 Analysis（14） | [建置和推論成本](analysis/materials/cost_by_method.csv)、[特徵重要度](analysis/materials/feature_importance.csv)、[錯誤分解](reports/materials/errors.md)、6 個案例（有幫助、有傷害、方法間不同，各兩群一個）、特徵消融；LLM 每題 0.78 秒、顯示卡 9.2 GB；整理在 [論文補充材料](docs/dm3_materials_result.md) | 寫成段落 |
| 9 Conclusion（5） | 第 2 節的結論 | 寫成段落 |
| 組員貢獻（3） | | 每人的分工、AI 工具使用聲明 |

## 4. 需要大家決定的事

1. **報告的主軸。** 我的建議：主方法 = 第 4 輪的兩層架構（個人化召回 A+ / V2-k / D+，加上 LightGBM 排序）；「從前文推貼圖」的四次嘗試當作「資料處理有沒有幫助」的分析，結論是在這個資料上幫助很小。大家同意嗎？
2. **LLM 改寫要不要再試一版不放範例的提示詞（p4）。** 約 8 分鐘生成，但超出原計畫的 3 版上限。考慮到第 4 輪已經顯示前文幫助很小，我傾向不做。
3. **要不要合併幾乎同一張的貼圖 ID**（約 10% 的新貼圖）。合併後歷史路線就答得到，但要重跑前面所有結果，時間可能不夠。
4. **分工**：論文各節、簡報、Related Work 查證、上台報告各由誰負責。
5. **Repo 公開方式。** 分支已 push 到 GitHub。作業規定報告第一頁要放 repo 連結，所以最後要公開或給助教權限。

## 5. 這個分支裡有什麼

```
dataset/     資料集來源、引用、原始檔 hash，以及兩群的貼圖傳送紀錄、val/test 題目、貼圖清單（CSV）
RESULTS.md   全部實驗的結果表（scripts/results_table.py 產生）
docs/        計畫、驗收標準、確認清單、各輪結果報告（dm3_*.md）
scripts/     全部程式；scripts/vec/README.md 有每一步的執行指令
configs/     在 val 調出的參數（vec_recall_*.json、personal.json）
analysis/    結果表（*_summary.csv）、每題排名、bootstrap、計算時間、LLM 輸出快取、執行紀錄
reports/     各階段的驗收報告（含沒通過的回合）、例子和縮圖
requirements-vec.txt   Python 套件版本
```

**沒有放進來的**（太大，都在 `.gitignore`）：原始資料 `data/`（33 GB，從 Hugging Face 下載；個人化的快取 `data/personal/` 也在這裡）、模型 `models/`（18 GB，包括排序模型 `models/rerank/reranker.pkl`）、貼圖向量 `embeddings/`（279 MB）。要確認用了哪些資料，看 [dataset/README.md](dataset/README.md)：原始檔都有和 Hugging Face 紀錄比對過的 hash，兩群的每一則貼圖訊息、每一道評估題目也都列成 CSV。要重跑的話，照 `scripts/vec/README.md` 的順序從下載開始，或跟我拿向量檔。

注意：程式預設在 repo 根目錄執行，`scripts/vec/README.md` 裡的 `HF_HOME` 是我電腦上的路徑，要改成自己的。
