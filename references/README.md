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
| ✅ | `chee2025usticker` | Chee et al., *U-Sticker: A Large-Scale Multi-Domain User Sticker Dataset for Retrieval and Personalization*, SIGIR 2025, pp. 3772–3781 | U-Sticker 資料集，用 Game 類 15、40 號群組（[metchee/u-sticker](https://huggingface.co/datasets/metchee/u-sticker)，MIT 授權）。arXiv v1 的標題是 *A 106K Multi-Topic Multilingual Conversational User Dataset with Emoticons*，論文要引用 SIGIR 正式版 |

## 2. 實驗實際用到的模型和工具（論文 §5、§6 要引用）

| 狀態 | 文獻 | 我們怎麼用 | 連結 |
|---|---|---|---|
| ✅ `tschannen2025siglip2` | Tschannen et al., *SigLIP 2*, arXiv 2025（只有預印本，沒有會議版） | 主要的圖片和文字編碼器（貼圖向量、V1、V2、V2-k），`siglip2-so400m-patch14-384`，凍結不訓練 | [arXiv 2502.14786](https://arxiv.org/abs/2502.14786) |
| ✅ `radford2021clip` | Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021（PMLR 139） | 向量召回輪的 baseline 編碼器（OpenAI CLIP ViT-L/14） | [PMLR](https://proceedings.mlr.press/v139/radford21a.html) |
| ✅ `li2026qwen3vlembedding` | Li et al., *Qwen3-VL-Embedding and Qwen3-VL-Reranker*, arXiv 2026（只有預印本） | 向量召回輪比較的第三個編碼器 Qwen3-VL-Embedding-2B（含 8 幀動態貼圖版本） | [arXiv 2601.04720](https://arxiv.org/abs/2601.04720) |
| ✅ `yang2025qwen3` | Yang et al., *Qwen3 Technical Report*, arXiv 2025（只有預印本） | 第 3 輪 LLM 改寫查詢的試驗用 Qwen3-4B-Instruct-2507（沒進最終系統）；這個模型屬於 Qwen3 系列，引用技術報告 | [arXiv 2505.09388](https://arxiv.org/abs/2505.09388) |
| ✅ `ke2017lightgbm` | Ke et al., *LightGBM*, NeurIPS 2017（NIPS 30） | 第二層排序模型 | [NeurIPS](https://papers.nips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html) |
| ✅ `burges2010lambdamart` | Burges, *From RankNet to LambdaRank to LambdaMART: An Overview*, MSR-TR-2010-82, 2010 | 排序模型的訓練目標（`objective='lambdarank'`） | [Microsoft Research](https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/) |
| ✅ `zhai2022lit` | Zhai et al., *LiT: Zero-Shot Transfer with Locked-image text Tuning*, CVPR 2022 | 第 2 輪前文編碼器微調的做法（鎖住圖片端、只訓練文字端；沒進最終系統） | [arXiv 2111.07991](https://arxiv.org/abs/2111.07991) |
| 🔗 | Bootstrap 信賴區間 | test 結果的 95% 信賴區間 | 專案文件沒有記錄引用 |

## 3. 方法相關研究（論文 §2 Related Work）

| 狀態 | BibTeX key | 文獻 | 和我們的關係 |
|---|---|---|---|
| ✅ | `pal2020pinnersage` | Pal et al., *PinnerSage*, KDD 2020 | 和 V2-k 最接近：固定預訓練向量、每人分群、最大相似度；群重要度用 exp(−λ×時間)，和 A+ 同一種形式 |
| ✅ | `li2019mind` | Li et al., *MIND*, CIKM 2019 | 多興趣使用者表示的代表作；端到端訓練，沒有時間衰減 |
| ✅ | `chee2025persrv` | Chee et al., *PerSRV*, WWW 2025 | 貼圖檢索的個人化：對使用者用過貼圖的 CLIP 向量做 k-means 得到風格中心；任務是文字查詢檢索，隨機切分 |
| ✅ | `wang2025igsr` | Wang et al., *A New Formula for Sticker Retrieval: Reply with Stickers in Multi-Modal and Multi-Session Conversation*, AAAI 2025, 39(24), pp. 25327–25335 | 提出 MultiChat 資料集和 IGSR（Intent-Guided Sticker Retrieval）：從多段對話的記憶庫推測當下意圖，再依意圖找貼圖；和第 3 輪「先改寫查詢再檢索」相關。摘要沒說用 LLM，全文沒讀到 |
| ✅ | `gao2023hyde` | Gao et al., *Precise Zero-Shot Dense Retrieval without Relevance Labels*（HyDE），ACL 2023 | 先讓 LLM 生成假想答案再檢索；第 3 輪 LLM 改寫的相關做法 |
| ✅ | `chee2025stickerqueries` | Chee et al., *Small Stickers, Big Meanings: A Multilingual Sticker Semantic Understanding Dataset with a Gamified Approach*, ACM MM 2025, pp. 13457–13463 | 提出 StickerQueries 資料集（英文 1,115、中文 615 個「使用者會用什麼字搜這張貼圖」的查詢）、遊戲化標註框架 Sticktionary，並公開兩個查詢生成模型。論文標題裡沒有 StickerQueries，引用時要寫正式標題 |
| ✅ | `zhao2023sticker820k` | Zhao et al., *Sticker820K: Empowering Interactive Retrieval with Stickers*, arXiv 2023（只有預印本） | 82 萬組中文貼圖圖文資料（描述、圖中文字、情緒、風格），提出貼圖專用的 StickerCLIP。專案先前查過沒找到公開權重 |
| ✅ | `zhou2025pearl` | Zhou et al., *A Generative Framework for Personalized Sticker Retrieval*（PEARL），Findings of EMNLP 2025, pp. 13995–14009 | 個人化貼圖檢索的生成式檢索方法：用年齡、性別和點擊紀錄學使用者表示，再用依意圖排序的訓練目標生成貼圖代號。資料是微信的離線資料集、百萬張貼圖的線上貼圖庫和線上測試，不是 U-Sticker。**沒有用 VLM 產生的描述文字**：貼圖用 OCR 文字和標籤等屬性表示，預訓練的視覺語言模型只用來取得角色 IP 屬性，以及補上缺少的意義、實體和風格標籤 |
| ✅ | `zhang2024stickerconv` | Zhang et al., *STICKERCONV: Generating Multimodal Empathetic Responses from Scratch*, ACL 2024, pp. 7707–7733 | 產生帶貼圖的同理回應（生成任務，不是檢索） |
| ✅ | `chee2025gse` | Chee et al., *GSE: Evaluating Sticker Visual Semantic Similarity via a General Sticker Encoder*, arXiv 2025（只有預印本） | 定義貼圖語意相似度任務，提出 Triple-S 基準（905 組人工標註的貼圖配對）和貼圖專用圖片編碼器 GSE。論文說 Triple-S 和 GSE 都已公開，但 Hugging Face 上的 `metchee/triple-s` 只有 `.gitattributes`、沒有資料檔，作者帳號下也找不到 GSE 權重 |
| ✅ | `liu2026xalignsr` | Liu et al., *Déjà Vu of Strange Stickers! Enhancing Out-of-Distribution Robustness in Sticker Retrieval via Cross-Modal Intent Alignment*（XAlign-SR），WWW 2026, pp. 1983–1992 | 貼圖檢索在分布外資料上的穩健性，用跨模態意圖對齊。書目已核對；沒有 arXiv 版，OpenReview 要瀏覽器驗證，**全文沒讀到，無法確認是否在 U-Sticker 上評估**。XAlign-SR 這個名稱不在標題裡，是先前搜尋時看到的方法名 |
| ✅ | `gao2020srs` | Gao et al., *Learning to Respond with Stickers*（SRS），WWW 2020 | 從多輪對話挑貼圖的經典方法（給定候選清單排序） |
| ✅ | `gao2021pesrs` | Gao et al., *Learning to Respond with Your Favorite Stickers*（PESRS），ACM TOIS 39(2), 2021 | SRS 加上使用者偏好。U-Sticker 論文評估的「SRS」引用的是這一篇（其參考文獻 [18]） |
| ✅ | `fei2021mod` | Fei et al., *Towards Expressive Communication with Internet Memes*（MOD），arXiv 2021（只有預印本） | 迷因對話資料集和模型；U-Sticker 論文的另一個 baseline，只支援中英文 |

連結：[StickerQueries](https://arxiv.org/abs/2506.01668)、[Sticker820K](https://arxiv.org/abs/2306.06870)、[PEARL](https://arxiv.org/abs/2509.17749)、[StickerConv](https://aclanthology.org/2024.acl-long.417/)（[程式碼](https://github.com/ZhangYiqun018/StickerConv)）、[GSE](https://arxiv.org/abs/2511.04977)、[XAlign-SR](https://doi.org/10.1145/3774904.3792177)。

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
| 2026-12-06 | Sticker820K、GSE、XAlign-SR 的書目 | Sticker820K、GSE：arXiv API（沒有會議版，Crossref 用標題查不到），GSE 的公開資源查 Hugging Face API；XAlign-SR：Crossref（DOI 10.1145/3774904.3792177，沒有摘要），arXiv 用標題查不到，OpenReview 要瀏覽器驗證，沒有讀到全文 |
| 2026-12-06 | StickerQueries、PEARL、StickerConv 的書目 | StickerQueries：Crossref（DOI 10.1145/3746027.3758310）和 arXiv API；PEARL：ACL Anthology BibTeX、Crossref 和 arXiv API，方法和資料讀 arXiv HTML 全文確認；StickerConv：ACL Anthology BibTeX 和 Crossref（Crossref 的第五作者名字是亂碼，以 ACL Anthology 為準） |
| 2026-12-06 | PinnerSage、MIND、PerSRV 的書目和方法 | arXiv HTML 全文；MIND 會議出處用 Crossref（DOI 10.1145/3357384.3357814） |
| 2026-12-06 | IGSR、HyDE、LiT、Qwen3、Qwen3-VL-Embedding 的書目 | IGSR：Crossref（含摘要，AAAI 網站擋自動抓取，沒有 arXiv 版）；HyDE、LiT：Crossref 和 arXiv API；兩篇 Qwen：arXiv API（沒有會議版） |
| 2026-12-06 | U-Sticker 正式版、SRS、PESRS、MOD 的書目 | U-Sticker：arXiv API 和 Crossref（DOI 10.1145/3726302.3730311）；SRS、PESRS：arXiv 頁和 Crossref；MOD：arXiv 頁（arXiv API 被限流，沒讀到） |
| 2026-12-06 | SigLIP 2、CLIP、LightGBM、LambdaMART 的書目 | SigLIP 2：arXiv API（沒有會議版，Crossref 沒有記錄）；CLIP：PMLR 頁和 BibTeX，和 arXiv 2103.00020 一致；LightGBM：NeurIPS 頁和 BibTeX（來源沒有頁碼）；LambdaMART：Microsoft Research 頁和 BibTeX（來源沒有 institution 欄，由網站和報告編號補上） |
| （之前） | U-Sticker 書目 | 資料集卡片的 BibTeX |

## U-Sticker 原論文的實驗（2026-12-06 讀 PDF 第 6 節查證）

寫論文時可以直接引用的事實：

- 只評估了兩個 baseline：**MOD**（參考文獻 [16]）和 **SRS**（參考文獻 [18]，其實是 PESRS 那篇 TOIS 2021 論文；論文沒說有沒有用到使用者偏好的部分）。
- 任務格式：給 1 張正確貼圖加上負樣本的清單排序，負樣本比例 1:4、1:9、1:19。三種設定：中英文子集（MOD 只支援中英文）、各領域、完整資料集。
- 指標：MRR、R@1/3/5/10（完整資料集另有 R@20）。完整資料集 1:9 時 SRS 的 MRR 0.294、R@1 0.102（表 6）；Game 領域 SRS 的 MRR 0.293（表 5，沒寫負樣本比例）。
- **論文沒有說明資料怎麼切分**，也**沒有量化評估任何使用使用者歷史的個人化模型**；個人化只在第 5 節做質性分析，第 7.1 節列為未來方向（Personalized Sticker Retrieval）。
- 和我們的設定不能直接比較：他們在 10 或 20 張候選裡排序，我們是在整個群組的貼圖池（9,178 / 4,912 張）裡推薦，而且照時間切分。
- 表格有內部不一致，引用數字時要小心：表 4 英文 1:9 的 MOD R@5（0.224）比 R@3（0.495）還低；1:9 只有 10 張候選，R@10 必然是 1.0。
