# 階段 5（模型比較）獨立驗收報告

驗收日期：2026-11-30。所有數字都由驗收者自己寫的程式重算，沒有沿用專案的結論。
驗收程式放在 scratchpad（`verify5/data_checks.py`、`tables.py`、`verify_gpu.py`），沒有修改任何專案檔案，也沒有用 `test` 模式執行 `recall_vec.py`。
隨機種子：抽貼圖和抽題都用 `20261130`（題目用 `DataFrame.sample(100, random_state=20261130)`，每群 100 題，共 200 題）。

**總結：PASS**（5-1 到 5-5 全部通過；另有 4 個不影響結論的小問題，見最後一節）

## 驗收表

| 標準 | 結果 | 證據 |
|---|---|---|
| 5-1(a) 模型離線從本機資料夾載入 | PASS | 設定 `HF_HUB_OFFLINE=1` 後，SigLIP 2 用 `AutoModel/AutoProcessor.from_pretrained('models/siglip2-so400m-patch14-384', local_files_only=True)` 載入成功；Qwen 用 `models/Qwen3-VL-Embedding-2B/scripts/qwen3_vl_embedding.py` 的 `Qwen3VLEmbedder`（bf16、sdpa、num_frames=max_frames=8、`local_files_only=True`）載入成功。程式碼 `encoders.py` 也是讀 `models/<資料夾>`。 |
| 5-1(b) 向量檔數量、順序、數值 | PASS | 可用貼圖 = needed 13,892 − missing 15 − frame_failed 26（兩者沒有重疊）= **13,851**。四個模型的 `_img.npy` 都是 13,851 列（CLIP 768、SigLIP 2 1152、Qwen / Qwen-mf 2048 維，float32）。四個 `_img_index.csv` 跟 CLIP 的逐字相同（`DataFrame.equals` = True），而且順序就是 needed_stickers.csv 去掉不可用後的順序。全部是有限值，L2 長度跟 1 的最大差距：SigLIP 2 1.26e-7、Qwen 1.26e-7、Qwen-mf 1.27e-7。Qwen-mf 的 7,950 張靜態貼圖跟 Qwen 單幀版逐位元相同；5,901 張動態貼圖全部重算過（兩版平均 cosine 0.746），而這 5,901 張在 frames8/ 下都有 8 幀。 |
| 5-1(c) 自己重算向量 | PASS | SigLIP 2：隨機 10 張，cosine 全部 ≥ 0.999997。Qwen 單幀：隨機 10 張，cosine 0.9982–0.9995（bf16 誤差）。Qwen-mf：隨機 3 張動態貼圖，用 frames8/<name>/ 的 8 幀當影片，跟 mf 檔的 cosine 是 0.9994–0.9996；同樣 3 張跟單幀檔只有 0.71–0.77，代表 mf 檔確實是用多幀算的。 |
| 5-1(d) 看樣本圖 | PASS | SigLIP 2 `text2img_g15.png`：crying、laughing、thumbs up、angry cat、good night 的前 5 名幾乎都對題。`img2img_g40.png`：同一系列的倉鼠、橘貓、白色小人、真人寶寶都排在一起。Qwen `text2img_g15.png` 比較弱（laughing 的前兩名是嘆氣臉，good night 混進兩張聊天截圖），但大部分仍對題；`img2img_g40.png` 跟 SigLIP 2 差不多好（同系列、同主題）。兩個模型都算大致合理。 |
| 5-2 題目和候選池相同 | PASS | val g15 1,226 題、val g40 1,433 題、test g15 1,214 題、test g40 1,311 題（合計 val 2,659、test 2,525，跟報告一致）。四個模型的 message_id 清單**順序和內容都相同**，而且 message_id、user、sticker、category、n_before、new_to_user、in_pool、hist_rank 這幾欄四個模型完全相同。in_pool 總數：val 1,220 / 1,427、test 1,210 / 1,311。四個模型用同一份 index，所以候選池大小也一樣：g15 9,178、g40 4,912（我自己從 raw 算出來，跟 random_baseline 1.09% / 2.04% 對得上）。GRID：`recall_vec.py` 只有一份 `GRID`（N 3/5/10、H 3/5/10/30、h 5 個值 × v2 7 個值 × p 3 個值）；四個模型的 `val_tuning.csv` 都是 112 列，(param, value) 組合跟 CLIP 完全相同，所以 CLIP 跑完後 `recall_vec.py` 雖然有改過（14:17），參數搜尋範圍沒有變。 |
| 5-3 test 用凍結的參數、只跑一次 | PASS | 三個新模型的 config 修改時間都早於 test_run.log：SigLIP 2 14:50:54 < 14:51:31、Qwen 15:57:13 < 16:22:01、Qwen-mf 16:16:20 < 16:25:08。每份 log 都只有一行，裡面的參數 dict 跟 config JSON 完全相同（用 `ast.literal_eval` 比對）。程式碼：`test` 模式只從 CONFIG 讀參數，搜尋範圍也只放 config 的 N、H；如果 `OUT/test_summary.csv` 已經存在，就 `SystemExit('test already run once; refusing to run again')`。每個模型的 OUT 是自己的子資料夾，所以三個模型各自只能跑一次。 |
| 5-4 選模型只用 val 數字 | PASS | 第 8 節寫明「選模型（只看 val）」。我重算的 val D_mixed / all / K=100 兩群平均：SigLIP 2 **53.66** > Qwen 53.20 > Qwen-mf 53.10 > CLIP 52.61，跟報告寫的 53.7 > 53.2 > 53.1 > 52.6 一致。test 數字（SigLIP 2 50.58、CLIP 48.86）只放在選完之後當參考。 |
| 5-5 自己重算 V1 名次 | PASS | 依照規格自己寫：穩定排序訊息、往前最多 50 則找 N 則非空文字、由舊到新用空格接起來，候選池是群組內有向量的貼圖，名次 = 1 + 分數嚴格比較高的數量。**SigLIP 2**（N=3）：200 題中我算的 Recall@100 = 0.5%，檔案 = 0.5%（差 0.0 個百分點）；in_pool 判斷 0 題不同；66/200 題名次完全相同，其餘名次中位差 1–2（max 17），是 fp16 批次大小不同造成的。**Qwen 單幀**（N=5，instruction 取自 encoders.py 的 QWEN_QUERY）：我算的 1.5%，檔案 1.5%（差 0.0）；in_pool 0 題不同；52/200 名次完全相同，名次中位差 4–18（max 214，在九千多張的池子裡，bf16 誤差）。注意：V1 的命中本來就很少，200 題只有 1 和 3 題命中，所以這一項主要靠「名次幾乎一樣」來支持。 |
| 第 8 節數字抽查（10 個以上） | PASS | 我把 8.1、8.2、8.3 三張表全部重算，每一格跟報告的差距都 ≤ 0.1。例子：8.1 g15 SigLIP 2 全部 val 50.65→50.6、test 44.40→44.4、新貼圖 test 10.39→10.4；g40 SigLIP 2 新貼圖 test 12.84→12.8；g40 Qwen 新貼圖 val 8.61→8.6；8.2 g40 SigLIP 2 V1 新貼圖 test 7.10→7.1、V2 全部 test 10.68→10.7；g15 Qwen V1 新貼圖 test 0.74→0.7；8.3 動態題數 534 / 490 / 841 / 663 完全相同，g40 val V2 一幀 / 8 幀 5.23 / 10.82→5.2 / 10.8；A 方法 46.41 / 41.27 / 54.50 / 51.03→46.4 / 41.3 / 54.5 / 51.0。 |
| 「0.6–3.5 倍」 | PASS（容許範圍內） | 三個新模型的 V1 新貼圖 Recall@100 ÷ 隨機基準（1.09% / 2.04%），val 和 test 一起看，最小 0.679（Qwen g15 test），最大 3.480（SigLIP 2 g40 test）。最大值寫 3.5 正確；最小值四捨五入應該是 0.7，報告寫 0.6，差 0.08，在 0.1 的容許範圍內。 |
| 「1.3–2.1 倍」 | PASS | 動態題目的 V2@100 8 幀 ÷ 一幀：1.310、2.000、2.068、1.585，範圍 1.31–2.07。 |
| 「高 3.1 和 5.8 個百分點」 | PASS（容許範圍內） | SigLIP 2 D test 全部 − A test 全部：g15 44.40 − 41.27 = 3.13；g40 56.75 − 51.03 = **5.72**。用原始數字算應該寫 5.7；報告的 5.8 是用表中已經四捨五入的 56.8 − 51.0 算的，差 0.08，在容許範圍內。 |

## 小問題（不影響 PASS）

1. 「0.6–3.5 倍」的下限用原始數字算是 0.68，寫「0.7–3.5 倍」比較準。
2. 「高 5.8 個百分點」用原始數字算是 5.72，寫 5.7 比較準。
3. 程式在跑完之後才修改：`recall_vec.py` 14:17 修改，晚於 CLIP 的 val / test（14:03 / 14:07）；`encoders.py`、`embed_images.py` 14:53 修改，晚於 SigLIP 2 的向量（14:41）和 val / test（14:50 / 14:51）。我用目前規格重算的 SigLIP 2 向量和 V1 名次都跟檔案一致，題目欄位和調參組合四個模型也都相同，看不出結果受影響；但嚴格來說，SigLIP 2 和 CLIP 的結果不是用目前這版程式產生的。
4. 「拒絕重跑」只檢查 `test_summary.csv` 存不存在：手動刪掉這個檔案就可以再跑，而且 test 跑完後再跑 val 還是會覆寫 config。目前的修改時間沒有出現這種情況。另外，CLIP 的 config `model` 欄位是 `openai/clip-vit-large-patch14`，其他模型是資料夾名稱，只是寫法不一致。
