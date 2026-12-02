# 轉向量模型選項（2026-11-30）

> 給 [執行計畫](dm3_vector_recall_plan.md) 的「向量模型」選擇用。
> 我們需要的模型要能做兩件事：**V1** 把對話文字和貼圖圖片放進同一個向量空間來比，**V2** 比較兩張貼圖像不像。只能做 V2 的模型會另外標出來。
> 本機限制：RTX 4070 12 GB、Python 3.9（最高可裝 transformers 4.57.6、PyTorch 2.8）。下表的模型都在這個範圍內。

---

## 1. 選項總表

| 類型 | 模型 | 大小 | 文字長度上限 | 語言 | 授權 | 優點 | 缺點 |
|---|---|---|---|---|---|---|---|
| 一般 CLIP | **OpenAI CLIP ViT-L/14**（`openai/clip-vit-large-patch14`，2021） | 約 0.4B，1.7 GB | 77 token | 英文 | MIT | 最常見的基準，論文比較都用它 | 舊；已有論文指出它在貼圖上表現差（見第 2 節） |
| 一般 CLIP | **SigLIP 2**（`google/siglip2-so400m-patch14-384`，2025） | 約 1B | 64 token | 多語訓練 | Apache 2.0 | 同大小下檢索比 OpenCLIP、MetaCLIP 好（SigLIP 2 論文）；多語 | 文字上限最短，前文要截得更多 |
| 一般 CLIP | **MetaCLIP 2**（`facebook/metaclip-2-worldwide-l14` 等，NeurIPS 2025） | L/14 到 giant 多種 | 77 token | 用全球多語資料從頭訓練 | 依版本不同，部分為 CC BY-NC | 多語能力強，用法和 CLIP 一樣 | 部分版本是非商用授權（作業可用）；需要較新的 transformers |
| 多語長文字 | **jina-clip-v2**（`jinaai/jina-clip-v2`，2024） | 0.87B | 8,192 token | 89 種語言 | CC BY-NC 4.0 | 文字可以很長，前 5～10 則訊息不用截斷 | 非商用授權（作業可用）；要開 `trust_remote_code` |
| VLM 向量模型 | **Qwen3-VL-Embedding-2B**（2026-01） | 2B，fp16 約 5 GB | 很長（數千 token 以上） | 多語 | Apache 2.0 | 建在視覺語言模型上，看得懂貼圖裡的文字和梗；**可以直接吃影片**，動態貼圖不必只取一幀；作者報告在 MMEB-V2 多模態檢索排行領先 | 比 CLIP 慢好幾倍；分數是作者自己跑的，沒看到獨立比較 |
| VLM 向量模型 | Qwen3-VL-Embedding-8B | 8B | 同上 | 多語 | Apache 2.0 | 比 2B 更強 | 12 GB 顯卡要量化才放得下，不建議 |
| 貼圖專用 | **GSE**（General Sticker Encoder，2025-11，U-Sticker 的同一組作者） | 以 CLIP 微調，確切大小論文沒寫 | — | — | 未註明 | 用 MultiChat 的貼圖訓練；以圖找圖比 CLIP 好（WXChallenge 的 R@5 是 0.543，CLIP 是 0.371） | **只驗證過 V2（以圖找圖）**，沒評估文字找貼圖；權重放在匿名審稿用的網址，我打不開檔案清單，**拿不拿得到還不確定** |
| 貼圖專用 | StickerCLIP（2023，Sticker820K） | — | — | 中文 | — | 在中文貼圖檢索上比 CLIP 好很多 | 文字端是中文，我們的訊息是拉丁字母，不適用 |
| 多語小模型 | `sentence-transformers/clip-ViT-B-32-multilingual-v1` | 小 | 128 token | 50+ 種語言 | Apache 2.0 | 快、輕 | 圖片端是舊的 B/32，品質最差，只適合當備案 |

---

## 2. 和我們任務相關的發現

| 發現 | 來源 | 對我們的意義 |
|---|---|---|
| 一般 CLIP 在貼圖檢索上表現差，主因是預訓練資料和貼圖差很多；StickerCLIP 微調後，文字找圖的 mean recall 比 CLIP 高 66% | Sticker820K 論文 | 用現成 CLIP 做 V1 可能效果有限，要準備比較其他模型 |
| CLIP、DINOv2、ViT 在判斷「兩張貼圖意思是否相近」時，表現幾乎一樣差（Triple-S 準確率約 0.44） | GSE 論文 | V2 用一般模型也可能抓不到「意思相近、長相不同」的貼圖，只能抓到「長得像」的 |
| 個人化貼圖檢索的論文（PerSRV、PEARL）都用 VLM 或 VLM 產生的描述，不是只用 CLIP | PerSRV、PEARL 論文 | 和暫定方法中「VLM 描述」那條路一致 |

---

## 3. 已決定的做法（2026-11-30）

先用 **OpenAI CLIP ViT-L/14** 當 baseline 跑完整流程，結果看過後再加測 **SigLIP 2 so400m** 和 **Qwen3-VL-Embedding-2B**（計畫的階段 5）。

### 原本的建議

**階段 2、3 同時比較 3 個模型，在 val 上選最好的再跑 test**：

| 模型 | 為什麼選它 |
|---|---|
| OpenAI CLIP ViT-L/14 | 基準，報告上要有它才能和文獻比 |
| SigLIP 2 so400m | 目前雙塔模型（圖片、文字各一個編碼器）中檢索較強的開源選擇，授權寬鬆 |
| Qwen3-VL-Embedding-2B | 代表「VLM 向量」路線，看得懂貼圖上的字，也能處理動態貼圖；4070 跑得動 |

- 約 1.4 萬張圖，前兩個模型各幾分鐘就跑完，Qwen3-VL-2B 預估幾十分鐘，所以多比兩個模型的成本不高。
- GSE 如果之後拿得到權重，可以加進 V2 比較，但不列入主計畫。
- 如果只想用一個模型，建議用 **SigLIP 2**。

---

## 參考來源

- [Sticker820K / StickerCLIP](https://arxiv.org/abs/2306.06870)
- [GSE: General Sticker Encoder](https://arxiv.org/abs/2511.04977)
- [SigLIP 2](https://arxiv.org/abs/2502.14786)
- [MetaCLIP 2](https://arxiv.org/abs/2507.22062)、[Transformers 文件](https://huggingface.co/docs/transformers/model_doc/metaclip_2)
- [jina-clip-v2](https://huggingface.co/jinaai/jina-clip-v2)
- [Qwen3-VL-Embedding](https://arxiv.org/abs/2601.04720)
- [PerSRV](https://arxiv.org/abs/2410.21801)、[PEARL](https://arxiv.org/abs/2509.17749)

---

## 補充（2026-11-30）：遊戲、動漫領域的模型

> 起因：對比學習微調 V1 失敗後，懷疑通用模型缺乏遊戲、動漫的背景知識。下面是找到的領域模型，以及一個直接檢查「SigLIP 2 認不認得遊戲角色」的小實驗。

### 先檢查：SigLIP 2 認不認得這些角色？

用角色名稱當文字查詢，在各群組的貼圖中找最像的 8 張（`scripts/vec/domain_probe.py`，結果圖在 `reports/domain_probe/`）。

| 群組 | 查詢 | 結果 |
|---|---|---|
| 15（原神） | 鍾離、胡桃、可莉、派蒙、七七 | **幾乎全對**，前 8 名大多是該角色的貼圖 |
| 15（原神） | 芙寧娜 | 錯，找到的是納西妲等白髮角色 |
| 40（MLBB） | Layla、Miya、Alucard、Nana | **認不得**，幾個查詢都找到同一批 MLBB 風格的人物圖，分不出是哪位英雄 |
| 40 | a hamster、a crying cat | 全對（40 號常用的是這類動物梗圖） |

**結論：** 圖片端對原神角色和常見梗圖的知識已經夠用；MLBB 英雄比較弱，但 40 號常用的貼圖大多是動物梗圖，不是英雄圖。另外，有廣泛知識的 Qwen3-VL-Embedding 在 V1 也接近隨機。所以 V1 失敗的主因比較可能是「對話 → 回應用的貼圖」這層關係，而不是模型不認得遊戲內容。

### 找到的領域模型

| 模型 | 類型 | 訓練資料 | 可用性 | 適合我們嗎 |
|---|---|---|---|---|
| [GenshinCLIP](https://huggingface.co/mrzjy/GenshinImpact-5.0-ViT-SO400M-14-SigLIP-384)（mrzjy） | 圖文雙塔，SigLIP so400m 微調；另有 [CLIP ViT-B/16 版](https://huggingface.co/mrzjy/GenshinImpact-CLIP-ViT-B-16-laion2B-s34B-b88K) | 約 1.5 萬組原神 Fandom Wiki 的圖片和說明文字 | 開放下載，OpenCLIP 格式（要另裝 `open_clip_torch`） | 只適用 15 號。文字端學的是 Wiki 描述，不是聊天，對 V1 幫助應該有限；作者自己也說效果還不完美 |
| [DanbooruCLIP](https://huggingface.co/OysterQAQ/DanbooruCLIP)（OysterQAQ） | 圖文雙塔，CLIP ViT-L/14 微調 | danbooru2021 動漫插圖 + 標籤 | 開放下載，Transformers 格式，1.7 GB | 動漫插圖的標籤（角色、表情、動作），可能讓 V2 對動漫貼圖更準；文字端是標籤，不是對話 |
| [WD tagger v3（含向量輸出）](https://huggingface.co/deepghs/wd14_tagger_with_embeddings)（SmilingWolf / deepghs） | 只有圖片端，輸出 Danbooru 標籤 + 768/1024 維向量 | Danbooru | 開放下載，ONNX | 可以替動漫貼圖打標籤（角色名、表情），當第二層特徵或 VLM 描述的補充；不能直接做文字找圖 |
| [CCIP](https://huggingface.co/deepghs/ccip)（deepghs） | 只有圖片端，比較兩張圖是不是同一個動漫角色 | 動漫角色圖 | 開放下載，透過 `dghs-imgutils` 使用 | 可用在 V2（找同角色的貼圖），以及合併「同一張圖不同 ID」 |
| StickerCLIP（[Sticker820K](https://arxiv.org/abs/2306.06870)） | 貼圖專用的圖文模型 | 82 萬張中文貼圖 | 沒找到公開權重 | 論文說 text-to-image 平均召回比 CLIP 高 66%，但拿不到 |
| GSE（[General Sticker Encoder](https://arxiv.org/abs/2511.04977)） | 貼圖專用的圖片編碼器 | Triple-S 等貼圖資料 | 權重據稱放在審稿用的匿名連結，沒有確認 | 和之前的評估相同，拿得到權重再試 |
| MemeCLIP（[EMNLP 2024](https://arxiv.org/abs/2409.14703)） | 迷因**分類**框架（凍結的 CLIP + 分類頭） | PrideMM 等迷因資料 | 程式碼公開 | 不是檢索用的向量模型，不適合 |
| MLBB 專用模型 | — | — | 沒找到，只有英雄頭像分類器和 Roboflow 的偵測資料集 | 無 |

另外，[StickerQueries](https://arxiv.org/abs/2506.01668)（ACM MM 2025）公開了英文、中文的「使用者會用什麼字搜這張貼圖」資料集，以及兩個產生查詢的微調模型，可以當 VLM 描述方向的參考。

### 建議

- **不建議再換一個領域向量模型做 V1。** 上面的檢查顯示圖片端已經認得原神角色，問題不在這裡；GenshinCLIP 的文字端也只學過 Wiki 描述。
- **領域知識比較適合用在 VLM 描述路線。** 讓 VLM 寫出「可莉，開心地比讚」這種同時有角色和情緒的描述，再和對話比對；WD tagger 的角色、表情標籤可以當補充。
- **CCIP 可以用來合併近似重複的貼圖 ID**，或加強 V2 找同角色貼圖。
- 如果還是想驗證，成本最低的是在 15 號用 GenshinCLIP 重跑一次 V1 / V2（要裝 `open_clip_torch` 並下載約 3.5 GB 模型）。

---

## 補充（2026-11-30）：貼圖專用模型

> 逐一查了貼圖相關論文是否公開模型。下面的「可用性」都是實際打開 Hugging Face 或 GitHub 頁面確認的，但都還沒有實際下載或執行過。

### 拿得到、而且和我們的任務直接相關

| 模型 | 做什麼 | 底層模型 | 可用性 | 為什麼值得試 |
|---|---|---|---|---|
| [sticker-query-generator-en](https://huggingface.co/metchee/sticker-query-generator-en)（StickerQueries，ACM MM 2025） | **貼圖 → 使用者會用來搜它的短句**，例如 "whatever"、"ugh not again"、"mood"、"shrug" | LLaVA-1.5-7B + LoRA | 開放下載 LoRA 權重；授權標示為 "other"；另有[中文版](https://huggingface.co/metchee/sticker-query-generator-zh) | 產生的文字**很像聊天時會說的話**，不像一般的圖片說明。拿前文和這些短句做文字比對，正好補上「對話 ↔ 貼圖」的落差 |
| [PerSRV](https://huggingface.co/metchee/persrv)（WWW 2025） | **貼圖 → 搜尋關鍵字**（提示詞是中文，要模型把貼圖的感覺轉成關鍵字） | LLaVA-1.5-7B + LoRA | 開放下載 LoRA 權重，頁面沒寫授權；[程式碼](https://github.com/metildachee/persrv)有公開（召回、個人化排序），但不含資料 | 原本就是為貼圖檢索設計的描述模型；論文的召回 + 個人化排序架構和我們的兩層設計很像 |
| [StickerQueries 資料集](https://huggingface.co/datasets/metchee/sticker-queries) | 貼圖和人工標的搜尋句（英文 1,115、中文 615 句） | — | MIT 授權，331 MB，含貼圖圖片 | 可以拿來檢查描述模型在我們這種貼圖上的品質，或當微調資料 |

### 拿得到，但比較不適合

| 模型 | 做什麼 | 可用性 | 問題 |
|---|---|---|---|
| [SER30K 的 LORA 模型](https://github.com/nku-shengzheliu/SER30K)（ACM MM 2022） | 貼圖 → 情緒類別 | 程式碼 Apache-2.0，權重放在 Baidu / Google Drive；資料集要填申請表 | 環境很舊（PyTorch 1.10）；只輸出幾種情緒，資訊量不如描述 |
| [MGHFT](https://github.com/cccccj-03/MGHFT_ACMMM2025)（ACM MM 2025） | 貼圖 + MLLM 描述 → 情緒類別 | 只有程式碼，沒有訓練好的權重 | 要自己用 SER30K 訓練 |
| [StickerConv](https://github.com/ZhangYiqun018/StickerConv)（ACL 2024） | 產生帶貼圖的同理回應 | 程式碼和[對話資料](https://huggingface.co/datasets/NEUDM/StickerConv)（英文，約 1.3 萬段）公開；貼圖圖片要另外向 SER30K 申請 | 任務是生成回應，不是檢索 |

### 拿不到或沒確認

| 模型 | 狀況 |
|---|---|
| GSE（General Sticker Encoder） | 論文說已公開，但只有審稿用的匿名連結（名稱是 triple-s），沒確認裡面有沒有權重 |
| [Int-RA](https://github.com/HITSZ-HLT/Int-RA)（StickerInt） | README 寫「程式碼即將釋出」，沒有權重；用的是中文 CLIP |
| StickerCLIP、IGSR / MultiChat、PEARL | 沒找到公開的程式碼或權重 |
| Hugging Face 搜 "sticker" | 116 個結果大多是貼圖**生成**的 LoRA 或小分類器，沒有檢索或描述用的模型 |
| U-Sticker 本身 | 只公開資料集，沒有模型 |

### 建議

**最值得試的是 `sticker-query-generator-en`**，可以當「VLM 貼圖描述」這條路的描述模型：
1. 為每張貼圖產生 5–10 句「使用者會怎麼搜它」的短句。
2. 用文字向量模型比對前文和這些短句，得到新的 V1。
3. 和通用 VLM（例如 Qwen3-VL）產生的描述比較，看貼圖專用的描述是不是比較好。

**限制：**
- LLaVA-1.5-7B 用 fp16 約要 14 GB 顯示卡記憶體，4070 只有 12 GB，要用 4-bit 或 8-bit 量化跑（需要另外安裝 `peft`、`bitsandbytes`）。
- 1.4 萬張貼圖逐張生成，預估要幾個小時。
- 它是用英文和中文的貼圖訓練的，對 40 號的新加坡英文和遊戲梗效果未知。
