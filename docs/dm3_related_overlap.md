# 相關研究查證：PinnerSage、MIND、PerSRV 和我們方法的重疊程度

> 查證日期 2026-12-06。三篇都讀了原文（arXiv HTML 版）。方法章節是逐字讀的，評估章節的後半部分是摘要讀的，引用那些數字前要再對一次原文。
> 對照的是第 4 輪的最終系統：A+、V2-k、群組熱門、V1 四條路線 → D+ 100 張 → LightGBM lambdarank 重排（見 [個人化結果](dm3_personal_result.md)）。

## 書目

| 簡稱 | 書目 | 查證來源 |
|---|---|---|
| PinnerSage | Aditya Pal, Chantat Eksombatchai, Yitong Zhou, Bo Zhao, Charles Rosenberg, Jure Leskovec. *PinnerSage: Multi-Modal User Embedding Framework for Recommendations at Pinterest.* KDD 2020. DOI 10.1145/3394486.3403280. arXiv 2007.03634 | arXiv 摘要頁、HTML 全文 |
| MIND | Chao Li, Zhiyuan Liu, Mengmeng Wu, Yuchi Xu, Huan Zhao, Pipei Huang, Guoliang Kang, Qiwei Chen, Wei Li, Dik Lun Lee. *Multi-Interest Network with Dynamic Routing for Recommendation at Tmall.* CIKM 2019, pp. 2615–2623. DOI 10.1145/3357384.3357814. arXiv 1904.08030 | Crossref 記錄（arXiv 頁沒有寫會議，HTML 版的會議欄是範本預設值，不能用）、HTML 全文 |
| PerSRV | Heng Er Metilda Chee, Jiayin Wang, Zhiqiang Guo, Weizhi Ma, Min Zhang. *PerSRV: Personalized Sticker Retrieval with Vision-Language Model.* WWW 2025. DOI 10.1145/3696410.3714772. arXiv 2410.21801（v2 = WWW 版） | arXiv 摘要頁、HTML v2 全文、GitHub README |

## 三篇各自做什麼

**PinnerSage（Pinterest）**：把使用者 90 天內互動過的 pin，用**固定、預先訓練好**的 PinSage 向量表示（論文明說不聯合訓練）。用 Ward 階層式分群，群數依距離門檻自動決定（輕度使用者 3–5 群，重度 75–100 群）。每群用 **medoid**（群裡的一個真實 pin）代表，不用中心點，理由是中心點容易受離群值影響，而且 medoid 只要存一個 id。群的重要度 = 群內每次互動的 **exp(−λ × 距今時間)** 加總，λ = 0.01，同時反映次數和新近程度。推薦時依重要度抽 3 個 medoid，各自做近似最近鄰搜尋再合併。離線評估把候選依「和任一使用者向量的最大 cosine」排序。論文的流程沒有學習式的第二層排序。

**MIND（阿里巴巴 Tmall）**：用膠囊網路的動態路由（B2I routing）把使用者行為分成多個興趣向量。興趣數有上限 K，每人實際用 max(1, min(K, log2(行為數)))。商品向量和整個網路一起訓練（sampled softmax、訓練時用 label-aware attention）。打分是「對各興趣向量內積取最大值」。用在召回階段。讀到的部分沒有時間衰減。

**PerSRV（貼圖檢索）**：任務是**使用者輸入一段文字查詢**，找出貼圖，不是從對話預測下一張。資料是 WeChat（2024 CCIR Cup），8 位使用者，隨機 80/20 切分。用 LoRA 微調的 LLaVA 為每張貼圖產生關鍵字，加上 OCR，用 BM25 召回 100 張，再加上熱門度等「效用」分數。個人化：對每位使用者點過的貼圖的 **CLIP 圖片向量做 k-means**，得到「風格中心」，用候選到最近中心的距離調整分數：最終分數 = 召回分數 × (1 + α × 偏好)。k、α 沒寫出來，也沒有時間衰減，沒有學習式排序模型。論文內文的消融百分比和表 5 對不上（例如內文說拿掉個人化 M-MRR@20 掉 9.06%，表上約 6.8%），引用它的數字要以表格為準並註明。

## 重疊程度

| 我們的元件 | PinnerSage | MIND | PerSRV |
|---|---|---|---|
| **V2-k**：把使用者歷史分成幾群、每群一個代表向量、候選取對各群的最大相似度 | **高度相似**：同樣用固定的預訓練向量、每人分群、多個代表向量、最大 cosine 排序。不同：Ward 自動群數 vs 我們 k ≤ 3；medoid vs 中心點；依重要度抽 3 群做 ANN vs 我們全部候選直接打分 | **概念相同**（多興趣、取最大值），**做法不同**：MIND 是端到端學出來的，我們完全不訓練 | **相似**：同樣對使用者用過的貼圖做圖片向量 k-means，得到風格中心。不同：CLIP vs SigLIP 2；我們是球面、加權；PerSRV 拿中心距離乘回召回分數，我們把中心當成一條獨立的召回路線 |
| **時間衰減**：exp(−天數 / 7) | **公式相同**（exp(−λ × 時間)），用法不同：PinnerSage 拿來算**群的重要度**，我們拿來當 **A+ 的排序分數**和 **k-means 每張貼圖的權重**；衰減快很多（λ = 1/7 ≈ 0.14 / 天，半衰期約 4.9 天；PinnerSage 0.01，約 69 天，論文正文沒寫時間單位，圖說寫天） | 沒有 | 沒有（列為未來工作） |
| **排除使用者已經傳過的貼圖**（交給 A+） | 沒寫 | 沒寫 | 沒寫 |
| **多路召回 + 固定名額合併**（歷史 80、V2-k 50、熱門 10、V1 補滿到 100） | 沒有 | 沒有（單一模型召回） | 部分相似：也是先取 100 張候選，但只有 BM25 一路，熱門度是加分項不是一條路線 |
| **LightGBM lambdarank 重排**（24 個人工特徵） | 沒有 | 沒有（MIND 是召回模型，排序交給後續系統） | 沒有學習式排序，用固定公式 |
| **任務和評估**：群組聊天裡預測使用者下一張貼圖；照時間切分；U-Sticker | 不同領域（pin 推薦），有線上 A/B | 不同領域（電商），隨機切分 | 同是貼圖，但任務是文字查詢檢索、WeChat 資料、隨機切分 |

## 結論

1. **V2-k 不是新想法。** 「把使用者歷史分群、用多個向量代表多種興趣」是 MIND 和 PinnerSage 的核心；「用固定的預訓練向量分群、取最大相似度、再用指數時間衰減」和 PinnerSage 最接近；「在貼圖上對使用者歷史的圖片向量做 k-means」PerSRV 已經做過。論文必須把 V2-k 寫成「採用 PinnerSage / MIND 的多興趣表示，並參考 PerSRV 在貼圖上的做法」，不能寫成我們提出的方法。
2. **A+ 的時間衰減公式也是既有的**（PinnerSage 的重要度公式是同一種形式）。我們可以說的是：在這個資料上，衰減要快得多（τ = 7 天是在 val 上調出來的），而且它本身就是最大的進步來源。
3. **真正屬於我們的部分：**
   - 問題設定：群組聊天的「下一張貼圖」推薦，在 U-Sticker 上照時間切分評估（三篇都是隨機切分或線上測試）。
   - 組合方式：衰減分數同時當作歷史排序和 k-means 權重；四條路線依固定名額合併；再用 LightGBM 重排。三篇都沒有學習式的第二層排序。
   - 實驗發現：個人歷史加時間衰減是主要進步；前文和圖片特徵幫助很小；「群組第一次出現的貼圖」是方法的上限；候選池洩漏讓「贏過 A+ 的幅度」縮小約一半以上（15 號）。
4. **論文 Related Work 的建議寫法**（一段）：多興趣使用者表示（MIND、PinnerSage）→ PinnerSage 的時間衰減重要度 → 貼圖檢索的個人化（PerSRV：文字查詢、隨機切分、BM25 + 風格中心）→ 我們的差別：從群組對話預測下一張、照時間切分、多路召回加學習式重排，以及在 U-Sticker 上的系統性評估。

## 沒有確認的地方

- PinnerSage 第 5.2 節以後、MIND 第 4.2 節以後是摘要讀的，不是逐字；那些評估數字引用前要對原文。
- PinnerSage 的 Ward 門檻值、每個 medoid 取幾個近鄰沒找到。
- PerSRV 的 k、α、效用權重論文沒寫；GitHub 的參數（hyp1–3）沒有說明。
- U-Sticker 原論文已讀第 6 節查證（只評估 MOD、SRS，沒有個人化模型），記錄在 references/README.md。IGSR、StickerCLIP（Sticker820K）、XAlign-SR 的書目已核對，但 IGSR 和 XAlign-SR 的全文都沒讀到；XAlign-SR 仍無法確認是否在 U-Sticker 上評估。
