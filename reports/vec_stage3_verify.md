# Stage 3 驗收報告：第一層向量召回（只看驗證期）

驗證者用自己寫的程式重算，沒有沿用 `scripts/vec/recall_vec.py` 的函式。程式在 scratchpad：
`C:\Users\USER\AppData\Local\Temp\claude\fe14cbff555e6f57\d373308c-18f8-473c-b611-205a919fdee1\scratchpad\verify3\verify.py`（結果存在同目錄 `result.json`）。
重算時，歷史、群組次數、熱門度、答案只用 datetime < '2024-10-01' 的事件。測試期只讀了「整段期間出現過的貼圖 ID 集合」來組候選池（方案 B，已約定）。主程式沒有用 `test` 模式跑。

## 結果

| 標準 | 結果 | 證據 |
|---|---|---|
| 3-1 方法 A 重現（滾動歷史 top-30，capped val） | PASS | 自算：g15 = 42.74%（1226 筆），g40 = 48.92%（1433 筆），與 42.7% / 48.9% 差距 < 0.05 個百分點。`val_summary.csv` 的 `check_hist_only`：g15 0.4274、g40 0.4892，一致。另外全量比對：自算的 capped 事件集合與 `val_events_g15/g40.csv` 的 message_id 完全相同，`n_before`、`hist_rank`、`category`、`in_pool` 在 2659 筆中 0 筆不符。 |
| 3-2 V1 獨立重算（200 筆） | PASS | 抽樣種子 `random.Random(2024)`，從兩個 csv 合併後抽 200 筆（g15 92 筆、g40 108 筆），N = 10（取自 config）。Recall@100：檔案 3.0%，自算 fp32 3.0%，自算 fp16 3.0%，差 0 個百分點。逐筆 rank 完全相同：fp16 190/200，fp32 58/200；fp32 有 197/200 的差距在 max(2, 1%) 以內。最大差距 447（自算 1973，檔案 2420），兩者都遠在 100 名以外，不影響 Recall@100。不完全相同的原因是主程式用 fp16 推論，分數差一點點，名次就跟著動。 |
| 3-3 無偷看未來 | PASS | 讀碼：`build_rows` 先寫入列（`n_before=group[s]`、`hist=top(user_hist[u],50)`），之後才 `user_hist[u][s]+=1; group[s]+=1`，所以只用到排序在前的事件。`pop_30` 只在每天第一筆事件時重算，那時 `recent` 只含前幾天的事件；cutoff 是上個月同一天，跨年處理正確。手查 3 筆（種子 `random.Random(7)`），從原始 JSON 暴力重算：g15 `7e8e298f…`（2024-09-03）n_before 1/1、hist_rank 1/1；g40 `38ac0a3c…`（2024-09-15）13/13、12/12；g15 `9af32727…`（2024-07-15）4/4、21/21。三筆都和檔案相同，用嚴格時間先後（datetime <）重算的 n_before 也相同。 |
| 3-4 val 模式不洩漏測試期 | PASS | 讀碼：`build_rows` 在 `t >= VAL_END` 時 `break`，所以歷史、群組次數、熱門度、答案都不含測試期。`tune()` 只用 val 的結果。`contexts()` 只往前取 50 則訊息，都在 val 事件之前。val 列的最大時間：g15 2024-09-30T14:19、g40 2024-09-30T14:58。測試期資料只進了 `first_seen`，用在兩處：(a) 方案 B 的候選池，已約定；(b) `nn_prev`，但它用 `bisect` 只取 t 之前首次出現的貼圖，所以沒有洩漏。 |
| 附註：summary 完整性 | 符合 | 兩群組各有 A_id/B_v1/C_v2/D_mixed × all/new/once/common × K=10/50/100/200，全部齊全，另加 `check_hist_only` 兩列。有 `random_baseline` 欄（@100：g15 0.0109，池 9178；g40 0.0204，池 4912）。 |
| 附註：tuning 與 config | 符合 | `val_tuning.csv` 存在。argmax：N=10、H=5、配額 h=50,v2=60,p=10（0.5260），和 `configs/vec_recall.json` 相同。 |

## 需要注意的地方（不算 FAIL）

1. V1 很弱。Recall@100 在 g15 是 2.0%，g40 是 2.9%，大約只有隨機基準（1.1% / 2.0%）的 1.5 到 2 倍。N 的三個候選值分數差不到 0.15 個百分點（0.0243 / 0.0235 / 0.0249），選 N=10 跟雜訊差不多。
2. 配額的最佳值落在網格上限（h、v2 兩個軸都是最大值）。K=100 時 h+v2+p = 120 > 100，V1 在 K=100 幾乎分不到名額，所以 D_mixed 在 @100 基本上是「歷史 + V2 + 熱門」。要再加大網格範圍，或者在報告裡說明這點。
3. 調參和 val_summary 用的是同一批 val 事件，所以 val 上的數字偏樂觀。乾淨的評估要看 test。

**總結：PASS（3-1、3-2、3-3、3-4 全部通過）**

沒做的檢查：沒有重算圖片向量本身（直接用 `clip-vit-large-patch14_img.npy`），C_v2 和 D_mixed 的數字也沒有獨立重算。
