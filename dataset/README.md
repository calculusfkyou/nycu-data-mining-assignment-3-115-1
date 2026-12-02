# 資料集說明

我們用的是 **U-Sticker**。原始資料約 33 GB，不放進 repo；這個資料夾放的是「我們用了哪些檔、哪些訊息、哪些題目」的清單，讓別人可以核對。

## 來源

| 項目 | 內容 |
|---|---|
| 資料集 | U-Sticker，[Hugging Face `metchee/u-sticker`](https://huggingface.co/datasets/metchee/u-sticker) |
| 授權 | MIT（資料集卡片標示） |
| 版本 | 對話檔和壓縮檔用 `main` 的 commit `c136ba9c`；`u-sticker.zip` 在目前的 `main` 已經不存在，改從舊版本 `bed2a268` 下載 |
| 論文 | Chee et al., *A 106K Multi-Topic Multilingual Conversational User Dataset with Emoticons*, SIGIR 2025, [arXiv:2502.19108](https://arxiv.org/abs/2502.19108) |
| 內容 | 67 個 Telegram 群組的對話紀錄（`01.json`～`67.json`）、群組領域對照表、約 10 萬張貼圖圖片 |
| 我們用的部分 | Game 類的 **15 號**和 **40 號**群組，以及這兩群用到的 13,892 張貼圖 |

引用格式（取自資料集卡片）：

```bibtex
@misc{chee2025106kmultitopicmultilingualconversational,
  title={A 106K Multi-Topic Multilingual Conversational User Dataset with Emoticons},
  author={Heng Er Metilda Chee and Jiayin Wang and Zhiqiang Guo and Weizhi Ma and Qinglang Guo and Min Zhang},
  year={2025}, eprint={2502.19108}, archivePrefix={arXiv}, primaryClass={cs.IR},
  url={https://arxiv.org/abs/2502.19108}
}
```

## 這個資料夾的檔案

| 檔案 | 每列是什麼 | 列數 |
|---|---|---|
| [raw_files.csv](raw_files.csv) | 從 Hugging Face 下載的檔案：大小、hash，以及本機檔案和 HF 紀錄是否相同 | 11 |
| [sticker_events_g15.csv](sticker_events_g15.csv) | 15 號群組每一則有貼圖欄位的訊息 | 65,113 |
| [sticker_events_g40.csv](sticker_events_g40.csv) | 40 號群組，同上 | 31,981 |
| [questions_val.csv](questions_val.csv) | val 的評估題目（每人最多 20 題，seed 0） | 2,659 |
| [questions_test.csv](questions_test.csv) | test 的評估題目，同上 | 2,525 |
| [stickers.csv](stickers.csv) | 兩群用過的每一張貼圖 | 13,892 |
| [processed/bots.json](processed/bots.json) | 清理前文時排除的 8 個機器人帳號（匿名 ID） | |
| [processed/train_pool_g15.csv](processed/train_pool_g15.csv)、[g40](processed/train_pool_g40.csv) | 對比學習用的 train 期貼圖池 | 6,614 / 3,558 |

### 欄位

**sticker_events_g\*.csv**

| 欄位 | 說明 |
|---|---|
| `message_id`、`user` | 資料集提供的匿名 ID（64 位十六進位）。`user` 空白代表匿名傳送者 |
| `datetime` | 傳送時間 |
| `split` | `train`（< 2024-07-01）、`val`（< 2024-10-01）、`test` |
| `kind` | `sticker`：正常貼圖；`removed_offensive`：資料集作者判定為 offensive、已移除圖片，只剩一行說明文字 |
| `sticker` | 貼圖檔名（只取檔名，去掉少數紀錄前面的貼圖包路徑） |
| `has_image` | 本機有沒有這張貼圖的圖片 |

**questions_\*.csv**：一題就是一次傳貼圖。模型看得到這則訊息之前的對話，以及這位使用者到當下為止的貼圖紀錄；答案是 `answer`。

| 欄位 | 說明 |
|---|---|
| `answer` | 使用者實際傳的貼圖 |
| `category` | 答案在該題時間點以前，在群組裡用過幾次：`new` 0 次、`once` 1 次、`common` 2 次以上 |
| `n_before_in_group` | 同上，實際次數 |
| `new_to_user` | 這位使用者以前沒傳過這張貼圖 |
| `answer_in_pool` | 答案在候選池裡（有圖、有向量）。不在的題目任何向量方法都答不到，但仍算進分母 |

**stickers.csv**：`format`（png / webm / gif）、`sends_g15`、`sends_g40`（有傳送者的傳送次數）、`first_seen`（第一次出現的時間）、`has_image`、`embedded`（有沒有算出圖片向量）。

## 數字核對

這些清單是用 [scripts/build_dataset_manifest.py](../scripts/build_dataset_manifest.py) 從原始資料產生的。程式會檢查題目清單和實驗結果檔 `analysis/vector_recall/siglip2-so400m-patch14-384/*_events_*.csv` 完全相同（題目、答案、類別、是否在候選池）。

| 項目 | 15 號 | 40 號 |
|---|---|---|
| 貼圖訊息（含 offensive） | 65,113 | 31,981 |
| offensive 被移除的比例 | 25.1% | 32.6% |
| 有傳送者的正常貼圖傳送 | 48,740 | 21,542 |
| 使用者 | 484 | 767 |
| 不重複貼圖 | 9,202 | 4,929 |
| train / val / test 傳送數 | 33,366 / 8,274 / 7,100 | 14,062 / 4,308 / 3,172 |
| val / test 題數 | 1,226 / 1,214 | 1,433 / 1,311 |
| test 題目：新 / 一次 / 常見 | 539 / 146 / 529 | 366 / 163 / 782 |

13,892 張貼圖中，13,877 張找得到圖片，13,851 張成功算出向量。

## 怎麼重建原始資料

1. 依 `raw_files.csv` 下載檔案。對話檔放到 `data/u-sticker/raw/`，壓縮檔放到 `data/u-sticker/zips/`。可以用 [scripts/vec/download_parallel.py](../scripts/vec/download_parallel.py) 平行下載。
2. 用 [scripts/vec/extract_stickers.py](../scripts/vec/extract_stickers.py) 只解出 15、40 號用到的貼圖到 `data/u-sticker/images/`。
3. 在 repo 根目錄執行 `python scripts/build_dataset_manifest.py dataset`，比對 `raw_files.csv` 的 `match` 欄和各清單的列數。這個程式另外需要圖片向量的索引 `embeddings/siglip2-so400m-patch14-384_img_index.csv`（由 `scripts/vec/embed_images.py` 產生），以及 `data/ctx_pairs/`（由 `scripts/vec/build_ctx_pairs.py` 產生）。加 `--no-hash` 可以跳過約 29 GB 的 hash 計算。

說明：資料集卡片把 hash 欄寫成「MD5 Hash」，但除了 patch 檔以外，那些值其實是 64 位的 SHA256，和 HF 的 LFS 紀錄相同；`raw_files.csv` 用的是 HF 的 LFS 紀錄。
