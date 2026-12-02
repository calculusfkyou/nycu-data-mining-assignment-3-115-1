# 對比學習微調 階段 1（訓練）驗收報告

> 驗收時間：2026-11-30 19:3x。驗收者沒有看實作者的結論，所有數字都用自己寫的程式重算。
> 驗收程式和輸出放在暫存資料夾 `C:/Users/USER/AppData/Local/Temp/claude/fe14cbff555e6f57/d373308c-18f8-473c-b611-205a919fdee1/scratchpad/ctx_verify1/`：
> `verify_stage1.py`（1-1、1-2、1-3 資料檢查、1-4）、`verify_stage1_result.json`、`recall_vec_copy.py` 與 `recall_vec_copy.diff`（1-5）、`out/`（1-5 重跑的輸出）。
> 驗收過程沒有寫入 `analysis/vector_recall/`、`configs/`、`models/`、`data/`（驗收前後對這些檔案算 SHA256，完全相同）。

## 總表

| # | 結果 | 重點數字 |
|---|---|---|
| 1-1 | **PASS** | 離線（`HF_HUB_OFFLINE=1`）用 `encoders.get` 載入 L1、L2；5 段前文的向量都是 5×1152，長度全部 1.000000 |
| 1-2 | **PASS** | 8 個資料夾的 train loss 每個 epoch 都下降。自己抽 1,000 筆訓練配對（seed 20261130）：L1 Recall@100 = 25.8%、L2 = 22.6%，隨機底線 1.87%，分別是 **13.8 倍**、**12.1 倍**（> 10 倍） |
| 1-3 | **PASS** | 梯度只來自 `train_pairs.jsonl` 和 train 期貼圖池；val 只在每個 epoch 結束時算 Recall@100。配對最晚時間 2024-06-30T23:56:46；0 筆配對的訊息 ID 落在 val / test 期；貼圖池裡每張貼圖第一次出現都在 2024-07-01 前 |
| 1-4 | **PASS** | (a) L1、L2 和 6 個 L1 網格資料夾全部重算，和 `train_log.csv` 保留 epoch 的差距最大 0.000044（門檻 0.001）。(b) 每份 config.json 都有 seed、超參數、配對檔 SHA256，雜湊值 `d878b176…a707434` 和目前檔案相同 |
| 1-5 | **PASS** | `analysis/vector_recall/` 和 `configs/vec_recall*.json` 最後修改時間都在 16:25:08 以前，這一輪最早改的程式是 17:59。改過的 `recall_vec.py`（只改輸出路徑的副本）跑 `val 15 40 --model siglip2`，4 個 csv 和原檔**逐位元組相同**，config 只有 `tuned_at` 不同 |

## 各項細節

### 1-1 離線載入

- 設定 `HF_HOME=D:/dataMining/work3/models HF_HUB_OFFLINE=1`，呼叫 `encoders.get('siglip2-ctx-L1')` 和 `encoders.get('siglip2-ctx-L2')`，預設路徑是 `models/ctx_ft/L1`、`models/ctx_ft/L2`。
- 5 段前文（英文、俄文、中文混合）：兩個版本輸出都是 `[5, 1152]`，每列長度四捨五入到小數 6 位都是 1.0。

### 1-2 有學到東西

- **train loss**（`train_log.csv`，epoch 1 起）每個 epoch 都比上一個小，8 個資料夾都一樣。例如 L1（=L1_N5_cap0）：8.628 → 8.151 → 8.026 → 7.891 → 7.778；L2：8.333 → 8.008 → 7.783。
- **自己重算訓練資料命中率**：從 47,285 筆配對用自己的 seed 隨機抽 1,000 筆，前文 = `' '.join(ctx[-N:])`（N 從 config.json 讀，L1、L2 都是 5），向量和該配對所屬群組的 train 期貼圖池（15 號 6,614 張、40 號 3,558 張）比對，排名 = 1 + 分數嚴格大於答案的貼圖數。

| 版本 | 抽樣 Recall@100 | 隨機底線（100 / 池大小，依抽樣加權） | 倍數 |
|---|---|---|---|
| L1 | 25.8% | 1.87% | 13.8 |
| L2 | 22.6% | 1.87% | 12.1 |

實作者自己記錄的數字（L1 25.5%、L2 22.6%）和我的接近，抽樣不同所以不完全一樣。

### 1-3 沒讀到 val / test 答案

讀 `scripts/vec/train_ctx.py`、`build_ctx_pairs.py`、`ctx_clean.py`：

- 梯度只來自 `train()` 裡的 `for g, idx in epoch_batches(...)` 迴圈，資料是 `train_pairs.jsonl`（`load_train`），負例是 `train_pool_g{15,40}.csv`。`log_scale`、head、L2 解凍的文字層都只在這個迴圈裡 `backward()` / `step()`。
- val 資料（`load_val`）只在 `val_r100()` 用到：L2 走 `encode()`（有 `torch.no_grad()`）；L1 直接呼叫 `enc.head(val_feats)`，沒有包 `no_grad`，會建立計算圖，但之後沒有對它 `backward()`，下一步的 `opt.zero_grad(); loss.backward()` 只從訓練損失往回傳，所以不會進到梯度（見「疑慮」第 3 點）。
- val 的用途只有：每個 epoch 結束算 Recall@100，決定保留哪一個 epoch（提早停止），以及在 L1 網格選 N 和 cap。這和計畫一致。
- 時間過濾：`build_ctx_pairs.py` 只取 `datetime < '2024-07-01'` 的貼圖訊息；前文用 `context_lists` 只往前取，所以也都在該訊息之前。機器人名單（`find_bots`）只用 train 期訊息決定。
- 自己檢查資料：配對最晚時間 2024-06-30T23:56:46；兩群配對的訊息 ID 都不在 2024-07-01 以後的訊息裡（0 筆）；兩群貼圖池裡每張貼圖的第一次出現時間最晚分別是 2024-06-30T18:42 和 2024-06-30T17:04。

### 1-4 存下的權重就是報告數字那一版

(a) 不重新訓練，只做推論。自己寫的評估：每群 val 題目 = `recall_vec.build_rows(msgs, 'val')`；候選池 = 圖片索引 CSV 順序中出現在 `first_seen` 的貼圖（15 號 9,178 張、40 號 4,912 張）；前文 = `recall_vec.contexts(..., keep=ctx_clean.keep_fn(g))`；每 64 筆編碼一次；分數 T @ Pg.T；排名 = 1 + 嚴格大於答案的數量；答案不在池中算沒中。L1 網格資料夾用 `encoders.Siglip2CtxL1(path=...)` 載入。

| 資料夾 | N | 保留 epoch | 我算的 15 號 | 我算的 40 號 | 我算的平均 | train_log 平均 | 差距 |
|---|---|---|---|---|---|---|---|
| L1 | 5 | 3 | 0.06036 | 0.06629 | 0.06333 | 0.0633 | 0.000027 |
| L2 | 5 | 1 | 0.05302 | 0.06001 | 0.05652 | 0.0565 | 0.000016 |
| L1_N3_cap0 | 3 | 5 | 0.05628 | 0.06211 | 0.05919 | 0.0592 | 0.000006 |
| L1_N3_cap20 | 3 | 3 | 0.03263 | 0.04466 | 0.03864 | 0.0386 | 0.000044 |
| L1_N5_cap0（被選中） | 5 | 3 | 0.06036 | 0.06629 | 0.06333 | 0.0633 | 0.000027 |
| L1_N5_cap20 | 5 | 3 | 0.02447 | 0.04466 | 0.03457 | 0.0346 | 0.000034 |
| L1_N10_cap0 | 10 | 4 | 0.05220 | 0.06839 | 0.06030 | 0.0603 | 0.000005 |
| L1_N10_cap20 | 10 | 6 | 0.02936 | 0.05583 | 0.04260 | 0.0426 | 0.000005 |

差距都只是 train_log 四捨五入到小數 4 位造成的。另外：`models/ctx_ft/L1` 的 3 個檔案和 `L1_N5_cap0` 的 SHA256 完全相同；`l1_grid.csv` 裡 val 平均最高的就是 L1_N5_cap0（0.0633），選法正確。

(b) 每份 config.json 都有 `seed: 0`、`batch`、`lr_head`、`lr_text`、`unfreeze`、`max_epochs`、`patience`、`weight_decay`、`N`、`cap`、`best_epoch`、`pairs_sha256`。我自己算 `data/ctx_pairs/train_pairs.jsonl` 的 SHA256 = `d878b17619c464188bf8e655d5f52774ecd773d7248c0ba568c72a025a707434`，8 份 config 全部相同。配對檔修改時間 18:06:32，早於所有訓練（19:26 起）。

### 1-5 上一輪結果沒被改掉

- **修改時間**：`analysis/vector_recall/`（頂層 CLIP 檔和 3 個子資料夾）與 `configs/vec_recall*.json` 共 36 個檔案，最後修改時間落在 14:03:58–16:25:08。說明：任務說明寫上一輪約 15:57 結束，但實際上 Qwen3-VL-Embedding-2B-mf 的檔案是 16:16–16:25（上一輪 stage 5 驗收報告 16:34），仍屬上一輪。這一輪最早改動的程式是 `ctx_clean.py` 17:59、`recall_vec.py` 18:04，沒有任何上述檔案比 17:59 新。
- **重跑比對**：把 `scripts/vec/recall_vec.py` 複製到暫存資料夾，只改了 3 行（`sys.path` 指向 `D:/dataMining/work3/scripts/vec`，讓它用專案的 encoders 和 ctx_clean；兩處 OUT / CONFIG 路徑改到暫存資料夾），diff 存在 `recall_vec_copy.diff`。在 work3 目錄執行 `val 15 40 --model siglip2`：
  - 題數 15 號 1,226、40 號 1,433，和原檔相同。
  - `val_summary.csv`、`val_events_g15.csv`、`val_events_g40.csv`、`val_tuning.csv` 和原檔逐位元組相同（SHA256 一樣）。
  - config：N=3、H=5、h=50、v2=60、p=10 全部相同，只有 `tuned_at` 不同。
- 跑完後重算 `analysis/vector_recall/`、`configs/` 所有檔案的 SHA256，和跑之前一樣，確認重跑沒有寫到原位置。

## 疑慮與風險（不影響本階段判定）

1. **L2 比 L1 差**：L2 的 val 平均 5.65%，低於 L1 的 6.33%；最好的是第 1 個 epoch，之後連 2 個 epoch 下降就停了，只訓練 3 個 epoch。訓練資料命中率也比 L1 低（22.6% vs 25.8%），表示 L2 在 train 上也沒學得比 L1 好，可能是文字層學習率、batch 64 或解凍層數的設定問題，不只是過度擬合。階段 2 選版本時要留意；如果要再調 L2，要重新訓練並重新驗收。
2. **學到的量不大**：train 抽樣只有約 23–26%，倍數 12–14，剛超過 10 倍門檻；val 約 6%。cap=20 的四組都明顯比不設上限差，最後選的是 cap=0，所以模型可能偏向推熱門貼圖。階段 2 應分開看新 / 一次 / 常見貼圖。
3. **L1 的 val 計算沒包 `torch.no_grad()`**（`train_ctx.py` 第 115 行 `enc.head(val_feats[g])`）：會多建立一個計算圖、多用一點記憶體，但沒有 backward，所以不影響梯度，也不影響數字。建議包起來，比較乾淨。
4. **epoch 0（不訓練）不能被選為最好**：`best` 初始值 -1，只比較 epoch 1 以後。這次每個版本訓練後都比 epoch 0 好，沒有影響。
5. `weight_decay=0.01` 也套用在溫度參數 `log_scale` 上；溫度不影響排名，只影響訓練過程，影響很小。
6. 配對檔 SHA256 是訓練**結束時**才算的。如果訓練中途檔案被改，config 不會發現；但配對檔修改時間（18:06）早於訓練，這次沒有問題。
7. val 同時用來提早停止和選 N / cap，所以 val 數字會偏樂觀（計畫已列這個風險），最後要以 test 為準。
8. 小事：config 裡 `pairs_file` 存成 Windows 反斜線路徑 `data\\ctx_pairs\\train_pairs.jsonl`；L1 用 fp16 推論、L2 用 bf16 autocast，兩者 epoch 0 的 val 數字相同，沒有看到差異。
