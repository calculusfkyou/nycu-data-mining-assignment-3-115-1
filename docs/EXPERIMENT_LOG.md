# 實驗紀錄

> 這份紀錄取代原本每輪各一組的計畫、驗收標準、確認清單（15 份）、前期討論文件（3 份）和 32 份驗收報告。原檔都保留在 [`exp/sticker-recall`](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/tree/exp/sticker-recall) 分支，連結列在最後一節。
> 數字照原檔抄錄，val / test 都有標明；各輪的完整數字在各輪的結果報告。
>
> 整個專案遵守三條規則：參數只在 val 上調；每個設定在 test 只跑一次；每個階段做完，由一個全新的 agent 驗收，驗收時不重新訓練。

## 總覽

| 輪次 | 日期 | 問的問題 | 事前定的主要規則 | 結果 | 決定 |
|---|---|---|---|---|---|
| 0 前期決策 | 11/27–11/30 | 任務、資料、切分、指標、候選池 | — | 見第 0 節 | Game 類 15、40 號，時間切分，每人最多 20 題 |
| 1 圖片向量召回 | 11/30 | 貼圖向量能不能推出新貼圖？哪個編碼器最好？ | 向量路線對新貼圖的 val R@100 ≥ 隨機的 3 倍，才繼續走向量方向 | CLIP 的 V2 在 15 號 8.7 倍、40 號 2.7 倍；換成 SigLIP 2 後兩群都過（9.9 / 4.8 倍）。V1 只有約 2 倍 | 保留 V2，改用 SigLIP 2；V1 不放第一層 |
| 2 前文編碼器微調 | 11/30 | 用 train 期「前文 → 貼圖」訓練文字端，V1 能不能推出新貼圖？ | 學過的 V1 對新貼圖的 val R@100 兩群都 ≥ 隨機的 3 倍 | L1 只有 1.2 / 1.4 倍；混合方法沒有變好 | 不放第一層 |
| 3 LLM 改寫查詢 | 12/01 | LLM 先把前文寫成貼圖描述，再用描述找圖，有沒有用？ | 試驗中最好的版本對新貼圖至少一群 ≥ 隨機的 2 倍，才跑完整 val | 最好的 p2 只有 1.5 / 1.2 倍 | 停在試驗 |
| 4 個人化召回與排序 | 12/03–12/04 | 完整歷史 + 時間衰減、多興趣視覺池、第二層排序能不能讓結果變好？ | Q1–Q4 各有門檻，全部只看 val（見第 4 節） | test R@10 42.2 / 53.5，比 A 多 12.7 / 15.7 | 成為最終方法 |
| 5 論文補充材料 | 12/04–12/05 | 成本、特徵重要度、錯誤分解、流程圖、處理後實例、候選池洩漏有多大 | test 不重跑；不覆蓋任何既有結果 | 候選池洩漏在 val 讓 R@10 多 2.3 / 0.9 | 主結果沿用原候選池，論文說明洩漏 |

## 0. 前期決策（11/27–11/30）

### 時間線

- **11/27 決策摘要：** 選題、選資料和群組、暫定切分。這時還沒打開過任何貼圖圖片。
- **11/28 討論回應：** 回應待討論的 8 點，決定候選池、召回方式和 baseline。用 `scripts/recall_stats.py` 在 val 上量過只用 ID 的召回上限。
- **11/30 編碼器選項：** 第 1 輪開始前選編碼器。文件後面的兩段補充寫於第 2 輪微調失敗之後。

### 已決定的事

| 決定 | 理由 |
|---|---|
| 任務：給前文和使用者傳過的貼圖，推 Top-10；答案是實際傳出的那張 | 支援「現在要傳哪張」這個決定 |
| 資料：U-Sticker Game 類 15、40 號 | Game 類最大、活躍使用者多、重複使用率 68–76%。不選 32 號，因為 offensive 被移除 40%、test 新貼圖 75% |
| 兩群分開評估、各自建候選池 | 兩群沒有共同使用者 |
| 依時間切分：train < 2024-07-01 ≤ val < 2024-10-01 ≤ test | 切點只用 val 決定，沒看 test |
| 每人最多 20 題（隨機，seed 0） | 前 10% 使用者包辦 82–87% 的傳送量 |
| 情境用前 N 則訊息，不用 `reply_to` | 只有 21–25% 的 `reply_to` 指向文字訊息 |
| 指標 Recall@10、NDCG@10、MRR | 作業要求至少 2 個指標；每題只有一個答案時 Recall@10 等於 Hit Rate |
| 答案被判為 offensive 的題目排除 | 資料集已移除圖片 |
| 候選池用「群組整段期間出現過、有圖的貼圖」 | 新貼圖要推得到，才看得出主方法的價值；洩漏只限「知道貼圖存在」。洩漏大小在第 5 輪量化 |
| 使用者歷史算到出題當下 | 凍結在 train 結束時，命中率會從 43–49% 掉到 11–16%；用的是出題前的事件，沒有用到答案 |
| 召回以歷史和語意為主，熱門只補位 | 熱門只多約 0.5 個百分點 |
| Baseline：MostPop、使用者最常用、內容式；不放 BPR-MF | BPR-MF 推不出新貼圖，舊貼圖上「最常用」已能代表 ID 方法 |
| 先不依賴 LLM、不做 KG | API 預算未定、顯卡跑不動 LLM 排序；時間只剩約兩週半 |
| 編碼器先用 CLIP ViT-L/14 跑完整流程，再比 SigLIP 2 和 Qwen3-VL-Embedding-2B | CLIP 是文獻常用的基準，多比兩個模型成本低 |

### 後來改掉或沒做的想法

- **VLM「貼圖 Wiki」描述當主方法：** 沒做。最終方法只用 SigLIP 2 的圖片向量。
- **LLM 重排前 50 張：** 沒做。第 3 輪改讓 Qwen3-4B 讀前文寫查詢，停在試驗。
- **召回 50 張、名額「歷史 ≤ 30 / 語意 ≥ 20 / 熱門 0–5」：** 第 4 輪改成 D+ 100 張（A+ 80、V2-k 50、熱門 10，V1 只補空位）。原因是語意路線 V1 在第 1、2 輪都接近隨機。
- **排序用 `a × 情境 + b × 偏好 + c × 熱門`：** 第 4 輪換成 LightGBM lambdarank，也就是當時文件列出的「學習式排序」選項。
- **偏好向量取使用者貼圖向量的平均：** 第 4 輪改成 V2-k，用加權球面 k-means 取最多 3 個興趣中心。
- **「使用者最常用」排名：** 第 4 輪改成 A+，用完整歷史加 7 天時間衰減。
- **動態貼圖先人工比較 30 張的三種取幀方式：** 沒照做，直接取中間一幀。第 1 輪另外比過 Qwen 的 8 幀輸入，對 V2 有幫助，但整體分數沒變。
- **候選池的其他選項：** 「整包擴充」沒做；「只用出題當下已出現的貼圖」改成第 5 輪在 val 上做的敏感度分析。
- **BPR-MF、LightGCN、KG、異質圖 GNN、只給 ID 的 LLM：** 都沒做。
- **消融「拿掉歷史 / 前文 / 用 ID 取代描述」：** 沒照原樣做，最後只有排序模型的特徵消融（`analysis/personal/ablation_val.csv`）。

### 編碼器和 LLM 選項

| 模型 | 結果 |
|---|---|
| CLIP ViT-L/14 | 試過（第 1 輪基準），沒選 |
| SigLIP 2 so400m-patch14-384 | **選用**：val 混合方法 D 的 R@100 兩群平均 53.7，四個版本中最高 |
| Qwen3-VL-Embedding-2B（中間一幀 / 8 幀） | 試過，沒選（53.2 / 53.1） |
| Qwen3-VL-Embedding-8B | 沒試：12 GB 顯卡要量化 |
| MetaCLIP 2、jina-clip-v2、clip-ViT-B-32-multilingual | 只列為選項，沒試 |
| GSE、StickerCLIP、Int-RA、IGSR、PEARL | 沒有找到公開權重 |
| GenshinCLIP、DanbooruCLIP、WD tagger v3、CCIP | 找到但沒試 |
| sticker-query-generator-en、PerSRV 的 LoRA（LLaVA-1.5-7B） | 沒試 |
| SigLIP 2 文字端微調 L0 / L1 / L2 | 第 2 輪，沒過門檻；L1 之後只在融合方法 F 裡用到 |
| Qwen3-4B-Instruct-2507 | 第 3 輪改寫查詢，只做到試驗 |

### 前期文件裡過時或錯誤的說法

- **PEARL：** 編碼器選項文件說 PEARL 用 VLM 產生的描述，這是錯的。正確內容見 [references/README.md](../references/README.md)。
- **顯卡：** 11/27–28 寫「8 GB 顯卡」，實際是 RTX 4070 12 GB。
- **「test 約 53% 是新貼圖」：** 這是全部傳送的比例。抽題後，答案在群組第一次出現的題目是 44.4% / 27.9%。
- **「以英文為主」：** 只對 15 號成立。40 號是新加坡英文夾雜馬來語和遊戲用語。
- **候選池大小：** 9,202 / 4,929 是不重複貼圖數，有圖片向量、實際用的候選池是 9,178 / 4,912 張。
- **「看懂貼圖內容就能解決冷啟動」：** 沒有實現。最終方法對使用者沒傳過的答案，test R@10 只有 5.1 / 6.3%；進步主要來自只用 ID 的 A+。

## 1. 圖片向量召回（11/30）

結果報告：[dm3_vector_recall_result.md](dm3_vector_recall_result.md)

**目的：** 把貼圖圖片轉成向量後，第一層召回能把多少新貼圖放進候選？比只用 ID 好多少？

**設定：**

- 題目：val 1,226 / 1,433 題，test 1,214 / 1,311 題。
- 候選池：9,178 / 4,912 張。
- 答案類別：新貼圖（出題前群組裡 0 次）、一次（1 次）、常見（≥ 2 次）。
- 指標與底線：Recall@K，K = 10 / 50 / 100 / 200；隨機底線 = K ÷ 候選池大小。
- 模型：CLIP ViT-L/14（階段 0–4），再加 SigLIP 2 和 Qwen3-VL-Embedding-2B（階段 5）。動態貼圖取中間一幀。
- 方法：A 只用 ID（歷史 + 熱門）、V1 前文找圖、V2 用歷史找相似圖、D 混合。
- 只在 val 上調的參數：前文則數 N ∈ {3, 5, 10}、V2 取歷史前幾張 H、各路名額。

**事前定的判斷規則：**

- 方向：「若向量路（V1 或 V2）對『新貼圖』的 Recall@100 在 val 上 ≥ 隨機底線的 3 倍，就繼續用向量方向；不到的話，改評估 VLM 文字描述。」
- 選模型：「每個模型各自在 val 調好參數後各跑一次 test；選哪個模型只看 val。」
- 缺圖：缺圖超過 2% 就跟組員拿 `final_stickers`。

**階段：**

- 0 環境
- 1 取得貼圖圖片：HF 的 `main` 缺 `u-sticker.zip`，從舊版本 `bed2a268` 補回，覆蓋率 99.70%
- 2 向量化與近似重複分析
- 3 val 調參
- 4 test 一次
- 5 加入 SigLIP 2、Qwen3-VL-Embedding 重做 2–4

**結果與決定：**

- **方向規則（val，新貼圖 R@100 ÷ 隨機）：** CLIP 的 V2 在 15 號 8.7 倍，通過；40 號 2.7 倍，沒通過。V1 只有 2.1 / 2.2 倍。決定保留 V2，V1 用 CLIP 不行。後來選用的 SigLIP 2，V2 是 10.8 / 9.7%，即隨機的 9.9 / 4.8 倍，兩群都通過（結果報告第 8.2 節）。
- **選模型（val，D 的 R@100 兩群平均）：** SigLIP 2 53.7 > Qwen 53.2 > Qwen 8 幀 53.1 > CLIP 52.6，選 SigLIP 2。test 也是 SigLIP 2 最好（50.6，CLIP 48.9）。
- 三個模型的 V1 都只有隨機的 0.7–3.5 倍。建議第一層用「使用者歷史 + SigLIP 2 的 V2 + 熱門」。
- test 的新貼圖中，約 9.5% / 10.9% 和更早出現的貼圖相似度 ≥ 0.98，幾乎是同一張圖。

## 2. 前文編碼器的對比學習微調（11/30）

結果報告：[dm3_ctx_contrastive_result.md](dm3_ctx_contrastive_result.md)

**目的：** 用 train 期「前文 → 實際傳的貼圖」訓練 SigLIP 2 的文字端，V1 能不能推出新貼圖？放進混合方法會不會變好？進步是來自訓練，還是只來自清理前文？

**設定：**

- 圖片端鎖住不訓練（LiT 式），A、V2、熱門和上一輪完全相同。
- 損失與負例：InfoNCE；負例是該群 train 期出現過、有圖的全部貼圖（約 6,600 / 3,600 張）。
- 訓練資料：train 期配對 47,285 筆（33,239 / 14,046）。
- 版本：L0 不訓練、只清理前文；L1 只訓練投影層；L2 解凍最後 4 層加投影層。
- 網格：N ∈ {3, 5, 10} × 每張貼圖的配對上限 ∈ {不設, 20}，用 L1 在 val 上選。
- 提早停止：連續 2 個 epoch 沒進步就停，最多 10 個 epoch；seed 0。

**事前定的判斷規則：**

- 「學過的 V1 對新貼圖的 Recall@100 在 val 上兩群都 ≥ 隨機的 3 倍 → V1 放進第一層，並在第二層排序當特徵。不到的話 → 下一步改做 VLM 貼圖描述（文字對文字比對）。」
- 「val 上混合方法 D 的 Recall@100（兩群平均）高於上一輪 SigLIP 2 的 53.66%。」
- 選版本只看 val：D 的 R@100 兩群平均最高的版本。

**結果與決定：**

- L1 選出 N = 5、不設上限。L2 最好的是第 1 個 epoch，仍比 L1 差。
- **新貼圖（val V1 R@100）：** L1 1.27% / 2.78%，是隨機的 1.2 / 1.4 倍，沒通過；L2 1.2 / 1.1 倍。訓練只讓常見貼圖變好：R@100 從 1.62 / 1.66 升到 10.71 / 9.08。
- **D 的 R@100（val 兩群平均）：** L1 53.64 > L0 53.63 > L2 53.54，都沒超過 53.66。照規則選 L1 跑 test，D 的兩群平均 50.2，上一輪是 50.6。
- **test：** L1 的 V1 在新貼圖上沒有進步，40 號反而比零樣本差（命中 10 vs 26 題，McNemar p = 0.011）。
- **決定：** 學過的 V1 不放第一層。

## 3. LLM 改寫查詢（12/01，停在試驗）

試驗報告：[llm_query_pilot.md](../reports/llm_query_pilot.md)

**目的：** 讓 LLM 先把前文寫成「接下來可能出現的貼圖描述」，再用描述找圖，能不能推出新貼圖？

**設定：**

- LLM：Qwen3-4B-Instruct-2507，bf16，greedy 解碼。
- 輸入：群組簡介加前 10 則清理後的訊息。LLM 看不到答案、貼圖和使用者歷史。
- 輸出：每題 5 個英文描述，用 SigLIP 2 文字端比對圖片向量，合併方式取最大值或平均。
- 試驗題目：val 每群抽 300 題（seed 0），其中新貼圖 126 / 85 題。提示詞最多 3 版。

**事前定的判斷規則：**

- 繼續的門檻：「最好的版本對新貼圖的 Recall@100 至少一群 ≥ 隨機的 2 倍，就進階段 2；兩群都不到，就停在這裡寫報告，不跑完整 val 和 test。」
- 方向（階段 3）：兩群都 ≥ 隨機的 3 倍才放進第一層。
- 解析失敗的比例 ≤ 2%。

**結果與決定：**

- **新貼圖 R@100：** 最好的是 p2 取最大值，15 號 2 / 126（1.59%）、40 號 2 / 85（2.35%），是隨機的 1.5 / 1.2 倍。同樣的 600 題上，零樣本 V1 是 4 / 126、1 / 85。
- **照抄範例：** p3 有 84.4% 的短句照抄提示詞裡的範例，p2 的「a robot blinking slowly」出現在 176 / 600 題。所以這次只能算對這個方向的初步否定。
- **只在使用者歷史的前 50 張裡排序：** LLM 描述的前 5 名命中 33.1–39.4%，照使用次數排是 51.3%，隨機是 36.7%。
- **決定：** 兩群都不到 2 倍，停在階段 1，不跑完整 val 和 test，轉向個人化。
- 成本（階段 0）：每題 0.78 秒、9.2 GB。驗收時用合成短對話重測是 0.56–0.58 秒、已配置 9.65 GB。

## 4. 個人化召回與排序（12/03–12/04，最終方法）

結果報告：[dm3_personal_result.md](dm3_personal_result.md)

**目的：** 前三輪「從前文推貼圖」都不成功，改從使用者自己的歷史下手。要回答四個問題：

- Q1：完整歷史加時間衰減（A+）比 A 好多少？
- Q2：多興趣視覺池（V2-k）能不能比 V2 更會找使用者沒傳過的貼圖？
- Q3：向量偏移（S）或分數融合（F）能不能讓前文多幫一點？
- Q4：第二層排序能不能把前 10 名排好？

**設定：**

- 沿用前幾輪：題目、候選池、SigLIP 2 向量都和前幾輪相同。
- 指標：新增 NDCG@10 和 MRR；答案不在前 100 名算 0。
- Baseline：隨機、MostPop、UserFreq、A、上一輪的 D。舊方法用已固定的參數補算，不重調。
- 只在 val 上調的網格：
  - A+：τ ∈ {不衰減, 7, 30, 90, 365} 天
  - V2-k：k_max ∈ {1, 3, 5, 10, 20}
  - S：α ∈ {0, 0.25, 0.5, 1, 2, 4}
  - F：λ ∈ {0, 0.1, 0.25, 0.5, 1} × 前文來源 {零樣本, L1}
  - D+ 名額：h ∈ {10, …, 100}、v2 ∈ {0, …, 60}、p ∈ {0, 5, 10}
- 排序模型：
  - 訓練題目：2024-04-01～06-30 的 rtrain 2,791 題，其中答案在 D+ 前 100 名的 1,637 題用來訓練。
  - 比較的模型：(a) D+ 原順序、(b) 邏輯迴歸、(c) LightGBM LambdaRank。
- 顯著性：以使用者為單位的配對 bootstrap，1,000 次，seed 0。

**事前定的判斷規則：**

- Q1：「D 的 Recall@100 兩群平均比上一輪 53.66% 高 ≥ 0.5 個百分點才換成 A+；否則沿用 A。」
- Q2：「V2-k 最好的 k_max 在『使用者沒傳過』的 Recall@100 比 V2 高才換掉 V2。」
- Q3：「F 的最佳 λ > 0 且比 λ = 0 多 ≥ 1 個百分點（兩群平均），才算『前文在個人化之後還有幫助』；否則報告寫『沒有幫助』。S 的結果無論好壞都列出。」
- Q4：「val 上 NDCG@10（兩群平均）比 (a) 原順序高才採用；否則最終方法用 (a)。」
- 排序訓練：「答案不在裡面的題目不進訓練，但評估時照算（算錯）」；val 只用來選模型和參數，不拿來訓練。
- 時間不夠時的取捨：先砍 LightGBM，再砍 F 的 L1 前文來源。

**結果與決定（val 決定，test 跑一次）：**

- **Q1：** τ = 7 天，D 的 R@100 兩群平均 58.93%，高出 5.3 個百分點，採用 A+。
- **Q2：** k_max = 3，使用者沒傳過的答案 R@100 15.0% > V2 10.9%，換成 V2-k。
- **Q3：** 最好的 F（L1、λ = 0.1）只多 0.11 個百分點，低於 1，所以前文在個人化之後沒有幫助。S 最好的是 α = 2 和 4（都是 13.7%），低於 V2-k。
- **D+：** A+ 80、V2-k 50、熱門 10，R@100 兩群平均 60.21%。
- **Q4：** LightGBM（15 片葉子、100 棵樹）的 NDCG@10 0.3652，高於原順序 0.3519，採用。
- **test：**
  - 最終方法 R@10 42.2 / 53.5、R@100 50.2 / 61.3、NDCG@10 28.3 / 38.6、MRR 24.4 / 34.3。
  - 比 A：R@10 +12.7 / +15.7。
  - 比上一輪 D：R@10 +16.5 / +20.7。
  - 比 D+：R@10 +1.7 / +1.8，以上都顯著。
  - 比 A+：+2.9 / +2.4。

## 5. 論文補充材料（12/04–12/05）

結果報告：[dm3_materials_result.md](dm3_materials_result.md)

**目的：** 補齊作業評分表要求、但還缺的 6 項材料，讓論文 §3–§8 有能引用的數字和圖。這一輪不寫論文，也不改已有的結果。

**事前定的規則：** 這一輪沒有方向判斷，只有執行規則：

- 「test 不重跑。錯誤分解只讀已存的 `analysis/personal/test_ranks_final.csv`；候選池敏感度只在 val 上做。」
- 「不覆蓋任何已有的模型、設定和結果。」
- 「M6 不重新調參、不重訓排序模型；它只回答『候選池的洩漏影響有多大』，不取代主結果。」
- 「不新增套件。」

**結果與決定：**

- **M1 成本（val 2,659 題）：** A+ 每題 0.33 毫秒。最終方法建置 919 秒，其中 SigLIP 2 向量化 871 秒；推論每題 16.7 毫秒。
- **M2 特徵重要度：** LightGBM gain 前三名是 D+ 名次 51.4%、歷史名次 27.8%、距上次使用天數 8.0%。
- **M3 錯誤分解（test）：** 前 10 名命中 42.2% / 53.5%。最大的錯誤是「答案在群組第一次出現」，佔 39.2% / 23.7%。
- **M4 流程圖、M5 處理後實例：** 存在 `reports/materials/`。
- **M6 候選池敏感度（val）：** 只留出題當下已出現的貼圖時，最終方法 R@10 從 49.3 掉到 47.0、從 53.4 掉到 52.5；超過 A+ 的幅度從 3.8 / 1.6 縮到 1.5 / 0.7。
- **決定：** 主結果沿用原候選池，論文 §3 / §6 說明洩漏並附上 M6 的數字。

## 驗收經過

每個階段做完，由一個全新的 agent 照事前寫好的驗收標準檢查。驗收時不重新訓練、不重跑 test，只重算統計、比對檔案和看圖。總共 21 個階段、驗收 32 次，其中 11 次 FAIL，修正後重驗，21 個階段最後都是 PASS。

| 階段 | 驗收內容 | 次數 | 結果 |
|---|---|---|---|
| 1-0 環境 | 離線載入 CLIP、套件版本和 pip freeze 一致 | 1 | PASS |
| 1-1 貼圖圖片 | 覆蓋率 ≥ 98%（實測 99.70%）、抽 30 張目視 | 1 | PASS（附註：2 個 webm 是空檔，原因欄寫錯） |
| 1-2 向量化 | 13,851 × 768、抽 20 張重算 cosine ≥ 0.999 | 1 | PASS |
| 1-3 val 召回 | 方法 A 重現、V1 抽 200 題重算、沒偷看未來 | 1 | PASS |
| 1-4 test | 凍結參數只跑一次、重算 test 新貼圖 R@100 | 1 | PASS |
| 1-5 模型比較 | 四個版本同題同池、只用 val 選模型 | 1 | PASS（一個倍數 0.6 → 0.7、一個差距 5.8 → 5.7 要改四捨五入） |
| 2-0 訓練配對 | 配對都來自 train 期、清理沒誤刪真人訊息 | 1 | PASS |
| 2-1 訓練 | 有學到（train 抽樣是隨機的 13.8 / 12.1 倍）、沒讀到 val / test 答案 | 1 | PASS |
| 2-2 val 選版本 | 同題同池、A 和 V2 不變、選版本只看 val | 1 | PASS |
| 2-3 test | 只跑一次、報告 154 個數字對 csv | 1 | PASS（一個數字 56.03 應為 56.02） |
| 3-0 LLM 環境 | 離線載入、greedy 解碼可重現、模型檔雜湊對 HF | 1 | PASS |
| 3-1 試驗 | LLM 輸入不含答案、快取可重現、解析失敗 ≤ 2% | 1 | PASS（保留：p3 大多照抄提示詞範例） |
| 4-0 指標和共用資料 | NDCG@10 / MRR 算法、個人歷史沒有洩漏 | 1 | PASS |
| 4-1 A+ | 衰減分數正確、τ 不衰減時等於 A、只用 val 選 | 1 | PASS |
| 4-2 V2-k、S、F、D+ | 自行重做 k-means 名次一致、S(α=0) = V1、F(λ=0) = V2-k | **3** | PASS（第 3 次） |
| 4-3 排序模型 | 只用 rtrain 訓練、24 個特徵全部重算、消融表一致 | 1 | PASS |
| 4-4 test | 只跑一次、bootstrap 96 列重跑、6 個案例回原始資料核對 | **4** | PASS（第 4 次） |
| 5-1 特徵重要度、錯誤分解 | 錯誤類別互斥、題數重算差 0 | **2** | PASS（第 2 次） |
| 5-2 成本 | 每個方法都有建置和推論時間、重新向量化和重訓等於存檔 | **3** | PASS（第 3 次） |
| 5-3 流程圖、實例、候選池敏感度 | 圖上數字對設定檔、實例從原始資料重算 | 1 | PASS（6 個說明問題，第 5-4 階段確認已修） |
| 5-4 彙整報告 | 每個數字對得到出處 | **4** | PASS（第 4 次） |

**改到結果數字或方法的 FAIL（4 次）：**

1. **4-2 第 1 次：** k-means 更新中心時，權重極小的群中心不是單位向量。改寫後重跑階段 2，「使用者沒傳過」的 R@100 小幅變動（V2-k k_max = 3：14.93% → 15.00%；S：13.6% → 13.7%），選擇和結論都沒變。
2. **4-2 第 2 次：** FAIL 本身只是清單上的舊數字。但同一份報告指出 float32 會下溢，所以 k-means 再改成 float64。彙總數字到小數第 5 位都沒變，只有逐題名次變。
3. **5-1 第 1 次：** 百分比被四捨五入兩次，`errors.md` 有 5 格差 0.1 個百分點；天數中位數也改成量到出題時間。
4. **5-2 第 1 次：** 成本表缺 4 個方法、最終方法的建置時間漏算 4.27 秒（915.05 → 919.32 秒），只用 CPU 的方法 GPU 欄誤寫 2.27 GB（改成 0）。

其他 7 次 FAIL 只改了文件裡的文字或推導數字，沒有改到結果數字（例如 4-4 有「比 A 多 6.6」應為 6.5、方法說明和程式不一致）。

**驗收提出、但沒有修的事項：**

- **V2-k 的初始中心可能重複（4-2）：** 40 號有一批使用者的歷史裡有 95–105 張向量完全相同的貼圖，會讓 k-means 的初始中心重複。4-4 統計 test 有 10 題受影響，列為結果報告的限制，沒有修。
- **A+ 的 τ 其實打平（4-1）：** τ = 7 和 τ = 30 實際上打平（58.93% vs 58.92%，不到一題）。選出的名額 h = 100、v2 = 60 落在網格上限。
- **排序模型的 val 增益偏樂觀（4-3）：** 增益主要來自微調 D+ 的順序，而 D+ 的名額、τ、k_max 也都是在 val 上調的。另外 `reranker.pkl` 存成 `__main__.Lgb`，從其他腳本載入會失敗。
- **第 2 輪選版本其實平手（2-2）：** L1 和 L0 只差 0.006 個百分點，約 1 題。
- **程式在產生結果之後才改過（1-5、2-3、4-1 等）：** 包括 `recall_vec.py`、`encoders.py`、`embed_images.py`、`train_ctx.py`、`personal.py`、`rerank.py`、`materials.py`。驗收用目前的程式重算過的部分都一致；`train_ctx.py` 只加了一行 `@torch.no_grad()`，沒有重新訓練核對。
- **同一秒的歷史紀錄（4-0）：** 同一使用者同一秒傳的幾張貼圖，先後由檔名和 message_id 決定。所以有些題目的答案本身（同一秒連傳兩次）會出現在歷史裡：val 13 題、test 29 題。這些題目的 A+ 會多算一次「距今 0 天」的使用。驗收建議在報告中提一句，目前沒有寫進結果報告。
- **一個顯著性判定不穩（4-4）：** 結果報告的「V2-k vs V2，15 號 NDCG@10 +0.4*」，驗收換一個亂數來源重跑 bootstrap 時，信賴區間跨 0（[−0.01, +0.90]）。
- **同分處理偏樂觀（4-4）：** 同分時答案排在前面。已列為結果報告的限制 8；test 有 33 題同分，改成悲觀算法時，15 號的 R@10 從 42.2 變 42.1。

驗收報告原文：[exp/sticker-recall 的 reports/](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/tree/exp/sticker-recall/reports)，檔名是 `<輪>_stage<N>_verify.md`，沒通過的回合是 `*_roundN_FAIL.md`。表裡的階段編號 1–5 依序對應 `vec`、`ctx`、`llm`、`personal`、`materials`。

## 計畫和實際做法的差異

以下是對照計畫和結果時發現的差異，原檔都有記載。

1. **第 1 輪的方向規則沒寫「兩群都」。** CLIP 的 V2 只有 15 號通過（8.7 倍），40 號 2.7 倍沒過，仍決定保留 V2（後來選用的 SigLIP 2 兩群都過）。第 2、3 輪的規則才明寫「兩群都」。
2. **第 1 輪計畫沒定選模型用哪個指標。** 計畫只寫「只看 val」，實際用的是「D 的 R@100 兩群平均」。
3. **第 2 輪的前文則數 N。** 計畫寫 L2 直接沿用 L1 選出的 N。實際上各版本調名額時又各自重選了 N（L0 N = 3、L1 N = 5、L2 N = 10），所以 L2 訓練用 N = 5、評估用 N = 10。結果報告第 2.4 節有寫。
4. **第 2 輪定的下一步沒有照做。** 規則寫不通過就改做「VLM 貼圖描述（文字對文字比對）」，第 3 輪實際做的是 LLM 改寫前文。第 3 輪規則裡的備案「貼圖端描述」也一直沒做。
5. **第 3 輪解析失敗的退回方式。** 計畫寫退回零樣本 V1，實際改用「前 10 則清理後的前文接在一起」，影響 10 題，試驗報告有註明。
6. **第 3 輪沒有換模型。** 計畫寫 4B 的輸出「明顯不合理」時改用 Qwen3-8B 4-bit。驗收判 20 個例子中 7 個不合理，p2、p3 也大多照抄範例，但沒有換模型；因為沒過「至少一群 2 倍」的門檻，直接停在階段 1。
7. **第 4 輪的基準數字寫法不一。** 計畫寫 53.66%，確認清單寫 53.65%，不影響結論。
8. **第 4 輪結果報告引用的數字。** 第 1 節回答 Q1–Q4 時引用的是 test 數字；採用與否的決定確實都依 val，方向一致。
9. **「30 天熱門」。** 實作是「出題日前一個日曆月（28–31 天，不含出題當天）」。第 5 輪 stage 4 驗收時才提出，之後的文件照實際定義寫。
10. **第 2 輪的訓練配對數。** 計畫寫 33,366 / 14,062，實際是 33,239 / 14,046，差在沒有圖或前文清空的配對。驗收時確認過。
11. **第 4 輪沒有記錄建置時間。** 第 4 輪只量了推論時間，建置時間到第 5 輪的 M1 才補上。

確認清單裡沒打勾的項目：

- 第 2、4 輪各剩一項「結果已交給你看過」。
- 第 3 輪停在試驗，所以「試驗結果已交給你看過」和階段 2、3 的項目都沒勾。
- 第 1、5 輪全部已勾。

## 原檔（在 `exp/sticker-recall` 分支）

| 輪次 | 計畫 | 驗收標準 | 確認清單 |
|---|---|---|---|
| 1 | [plan](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/blob/exp/sticker-recall/docs/dm3_vector_recall_plan.md) | [acceptance](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/blob/exp/sticker-recall/docs/dm3_vector_recall_acceptance.md) | [checklist](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/blob/exp/sticker-recall/docs/dm3_vector_recall_checklist.md) |
| 2 | [plan](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/blob/exp/sticker-recall/docs/dm3_ctx_contrastive_plan.md) | [acceptance](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/blob/exp/sticker-recall/docs/dm3_ctx_contrastive_acceptance.md) | [checklist](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/blob/exp/sticker-recall/docs/dm3_ctx_contrastive_checklist.md) |
| 3 | [plan](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/blob/exp/sticker-recall/docs/dm3_llm_query_plan.md) | [acceptance](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/blob/exp/sticker-recall/docs/dm3_llm_query_acceptance.md) | [checklist](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/blob/exp/sticker-recall/docs/dm3_llm_query_checklist.md) |
| 4 | [plan](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/blob/exp/sticker-recall/docs/dm3_personal_plan.md) | [acceptance](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/blob/exp/sticker-recall/docs/dm3_personal_acceptance.md) | [checklist](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/blob/exp/sticker-recall/docs/dm3_personal_checklist.md) |
| 5 | [plan](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/blob/exp/sticker-recall/docs/dm3_materials_plan.md) | [acceptance](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/blob/exp/sticker-recall/docs/dm3_materials_acceptance.md) | [checklist](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/blob/exp/sticker-recall/docs/dm3_materials_checklist.md) |

- 前期文件：
  - [決策摘要](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/blob/exp/sticker-recall/docs/dm3_decision.md)
  - [討論回應](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/blob/exp/sticker-recall/docs/dm3_discussion_response.md)
  - [編碼器選項](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/blob/exp/sticker-recall/docs/dm3_embedding_model_options.md)
- 驗收報告：[reports/](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/tree/exp/sticker-recall/reports)，檔名 `<輪>_stage<N>_verify.md`；沒通過的回合是 `*_roundN_FAIL.md`。
- 組員進度備忘：[PROGRESS.md](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/blob/exp/sticker-recall/PROGRESS.md)。
