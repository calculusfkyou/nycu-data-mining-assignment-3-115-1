# 參考文獻紀錄

專案用到或比較過的論文、模型和工具都記在這裡，寫論文時從這裡挑引用。

- [references.bib](references.bib)：**只放書目已經核對過的條目**（狀態 ✅），可以直接給 LaTeX 用。
- 下表的「狀態」：
  - ✅ 讀過原文或 DOI / 資料集卡片，書目已核對
  - 🔗 只有專案文件記錄的連結，書目（作者、出處、年份）**還沒核對**，不能直接寫進論文
- 新增引用的流程：先查原文或 DOI 記錄（Crossref、arXiv 頁、ACL Anthology），核對作者、標題、出處、年份，再加進 `references.bib`，狀態改成 ✅。arXiv 頁沒寫會議時，用 DOI 的 Crossref 記錄確認，不要用 PDF 頁首（可能是範本預設值）。
- 和我們方法重疊程度的分析：[dm3_related_overlap.md](../docs/dm3_related_overlap.md)

## 1. 資料集（一定要引用）

| 狀態 | BibTeX key | 文獻 | 我們怎麼用 |
|---|---|---|---|
| ✅ | `chee2025106kmultitopicmultilingualconversational` | Chee et al., *A 106K Multi-Topic Multilingual Conversational User Dataset with Emoticons*, arXiv 2502.19108 | U-Sticker 資料集，用 Game 類 15、40 號群組。書目取自資料集卡片（[metchee/u-sticker](https://huggingface.co/datasets/metchee/u-sticker)，MIT 授權）。專案文件記錄為 SIGIR 2025，**會議出處還沒用 DOI 核對**，目前 bib 是 arXiv 版 |

## 2. 實驗實際用到的模型和工具（論文 §5、§6 要引用）

| 狀態 | 文獻 | 我們怎麼用 | 連結 |
|---|---|---|---|
| ✅ `tschannen2025siglip2` | Tschannen et al., *SigLIP 2*, arXiv 2025（只有預印本，沒有會議版） | 主要的圖片和文字編碼器（貼圖向量、V1、V2、V2-k），`siglip2-so400m-patch14-384`，凍結不訓練 | [arXiv 2502.14786](https://arxiv.org/abs/2502.14786) |
| ✅ `radford2021clip` | Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021（PMLR 139） | 向量召回輪的 baseline 編碼器（OpenAI CLIP ViT-L/14） | [PMLR](https://proceedings.mlr.press/v139/radford21a.html) |
| 🔗 | Qwen3-VL-Embedding-2B | 向量召回輪比較的第三個編碼器（含 8 幀動態貼圖版本） | [arXiv 2601.04720](https://arxiv.org/abs/2601.04720) |
| 🔗 | Qwen3-4B-Instruct-2507 | 第 3 輪 LLM 改寫查詢的試驗（沒進最終系統） | 專案文件沒有記錄論文連結 |
| ✅ `ke2017lightgbm` | Ke et al., *LightGBM*, NeurIPS 2017（NIPS 30） | 第二層排序模型 | [NeurIPS](https://papers.nips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html) |
| ✅ `burges2010lambdamart` | Burges, *From RankNet to LambdaRank to LambdaMART: An Overview*, MSR-TR-2010-82, 2010 | 排序模型的訓練目標（`objective='lambdarank'`） | [Microsoft Research](https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/) |
| 🔗 | LiT（Locked-image Tuning） | 第 2 輪前文編碼器微調的做法（鎖住圖片端、只訓練文字端；沒進最終系統） | 專案文件沒有記錄論文連結 |
| 🔗 | Bootstrap 信賴區間 | test 結果的 95% 信賴區間 | 專案文件沒有記錄引用 |

## 3. 方法相關研究（論文 §2 Related Work）

| 狀態 | BibTeX key | 文獻 | 和我們的關係 |
|---|---|---|---|
| ✅ | `pal2020pinnersage` | Pal et al., *PinnerSage*, KDD 2020 | 和 V2-k 最接近：固定預訓練向量、每人分群、最大相似度；群重要度用 exp(−λ×時間)，和 A+ 同一種形式 |
| ✅ | `li2019mind` | Li et al., *MIND*, CIKM 2019 | 多興趣使用者表示的代表作；端到端訓練，沒有時間衰減 |
| ✅ | `chee2025persrv` | Chee et al., *PerSRV*, WWW 2025 | 貼圖檢索的個人化：對使用者用過貼圖的 CLIP 向量做 k-means 得到風格中心；任務是文字查詢檢索，隨機切分 |
| 🔗 | — | IGSR（AAAI 2025） | 先用 LLM 推測意圖再找貼圖；第 3 輪 LLM 改寫的相關做法。專案文件沒有記錄連結 |
| 🔗 | — | HyDE | 先讓 LLM 生成假想答案再檢索；第 3 輪 LLM 改寫的相關做法 |
| 🔗 | — | StickerQueries（ACM MM 2025） | 「使用者會用什麼字搜這張貼圖」的資料集和查詢生成模型 | 
| 🔗 | — | Sticker820K / StickerCLIP | 貼圖專用圖文模型（中文），沒有公開權重 |
| 🔗 | — | PEARL | 個人化貼圖檢索，用 VLM 描述 |
| 🔗 | — | StickerConv（ACL 2024） | 產生帶貼圖的同理回應（生成任務，不是檢索） |
| 🔗 | — | GSE: General Sticker Encoder | 貼圖專用圖片編碼器，權重沒確認拿得到 |
| 🔗 | — | XAlign-SR | 拿不到全文，無法確認是否在 U-Sticker 上評估 |

連結：[StickerQueries](https://arxiv.org/abs/2506.01668)、[Sticker820K](https://arxiv.org/abs/2306.06870)、[PEARL](https://arxiv.org/abs/2509.17749)、[StickerConv](https://github.com/ZhangYiqun018/StickerConv)、[GSE](https://arxiv.org/abs/2511.04977)。

## 4. 評估過但沒採用（論文通常不必引用，提到時再查證）

| 狀態 | 名稱 | 為什麼沒用 | 連結 |
|---|---|---|---|
| 🔗 | MetaCLIP 2 | 候選編碼器，最後選了 SigLIP 2 | [arXiv 2507.22062](https://arxiv.org/abs/2507.22062) |
| 🔗 | jina-clip-v2 | 候選編碼器（長文字），沒有測 | [Hugging Face](https://huggingface.co/jinaai/jina-clip-v2) |
| 🔗 | MemeCLIP（EMNLP 2024） | 迷因分類框架，不是檢索向量 | [arXiv 2409.14703](https://arxiv.org/abs/2409.14703) |
| 🔗 | SER30K（ACM MM 2022）、MGHFT（ACM MM 2025） | 貼圖情緒分類，資訊量不如描述 | [SER30K](https://github.com/nku-shengzheliu/SER30K)、[MGHFT](https://github.com/cccccj-03/MGHFT_ACMMM2025) |
| 🔗 | GenshinCLIP、DanbooruCLIP、WD tagger、CCIP | 動漫 / 原神領域的模型，評估後沒採用 | [GenshinCLIP](https://huggingface.co/mrzjy/GenshinImpact-5.0-ViT-SO400M-14-SigLIP-384)、[DanbooruCLIP](https://huggingface.co/OysterQAQ/DanbooruCLIP)、[WD tagger](https://huggingface.co/deepghs/wd14_tagger_with_embeddings)、[CCIP](https://huggingface.co/deepghs/ccip) |
| 🔗 | PerSRV 的 LLaVA LoRA、sticker-query-generator | VLM 描述路線的候選，沒採用 | [persrv](https://huggingface.co/metchee/persrv)、[sticker-query-generator-en](https://huggingface.co/metchee/sticker-query-generator-en) |

## 查證紀錄

| 日期 | 查證了什麼 | 來源 |
|---|---|---|
| 2026-12-06 | PinnerSage、MIND、PerSRV 的書目和方法 | arXiv HTML 全文；MIND 會議出處用 Crossref（DOI 10.1145/3357384.3357814） |
| 2026-12-06 | SigLIP 2、CLIP、LightGBM、LambdaMART 的書目 | SigLIP 2：arXiv API（沒有會議版，Crossref 沒有記錄）；CLIP：PMLR 頁和 BibTeX，和 arXiv 2103.00020 一致；LightGBM：NeurIPS 頁和 BibTeX（來源沒有頁碼）；LambdaMART：Microsoft Research 頁和 BibTeX（來源沒有 institution 欄，由網站和報告編號補上） |
| （之前） | U-Sticker 書目 | 資料集卡片的 BibTeX |
