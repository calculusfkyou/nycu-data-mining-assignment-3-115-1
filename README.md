# NYCU Data Mining HW3：情境感知的個人化貼圖推薦

在 U-Sticker 資料集（[Hugging Face metchee/u-sticker](https://huggingface.co/datasets/metchee/u-sticker)）的 Game 類 15 號、40 號 Telegram 群組上，根據前文和使用者的貼圖紀錄，推薦他接下來會傳的貼圖。

目前的方法是兩層：先用使用者的完整歷史（時間衰減）、個人歷史分群找相似圖和群組熱門，不足的名額用前文找圖補滿，混合成 100 張候選，再用 LightGBM 重排。test 上 Recall@10 為 42.2%（15 號）/ 53.5%（40 號）。

- 目前進度和結果：[PROGRESS.md](PROGRESS.md)
- 全部實驗的結果表：[RESULTS.md](RESULTS.md)
- 各輪結果報告：[向量召回](docs/dm3_vector_recall_result.md)、[對比學習微調](docs/dm3_ctx_contrastive_result.md)、[LLM 試驗](reports/llm_query_pilot.md)、[個人化召回與排序](docs/dm3_personal_result.md)、[論文補充材料](docs/dm3_materials_result.md)
- 參考文獻紀錄：[references/](references/README.md)（書目已核對的條目在 [references.bib](references/references.bib)）；和相關研究的重疊分析：[dm3_related_overlap.md](docs/dm3_related_overlap.md)
- 資料集來源、引用和我們用到的資料清單：[dataset/README.md](dataset/README.md)
- 執行步驟：[scripts/vec/README.md](scripts/vec/README.md)
- 資料分析：[analysis/eda.py](analysis/eda.py)、[docs/dm3_data_analysis_summary.md](docs/dm3_data_analysis_summary.md)

原始資料、模型和貼圖向量不放進 repo，請依 `scripts/vec/README.md` 下載並重建。
