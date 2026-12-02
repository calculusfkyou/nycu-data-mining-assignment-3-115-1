# 階段 1 獨立驗證：群組 15、40 貼圖影像取得

驗證日期：2026-11-30。所有數字皆由驗證者自寫腳本重新計算，未採用任何既有報告的宣稱。
腳本與輸出：`C:\Users\USER\AppData\Local\Temp\claude\fe14cbff555e6f57\d373308c-18f8-473c-b611-205a919fdee1\scratchpad\verify1\`（`check.py`、`check_out.txt`、`sheet.py`、`sheet1.png`、`sheet2.png`）。

| 標準 | 結果 | 證據 |
|---|---|---|
| 1-1 可用影像覆蓋率 ≥ 98%，缺漏清單一致 | **PASS** | 由 `raw/15.json`（727,120 則）、`raw/40.json`（999,786 則）自行計算：貼圖傳送 70,282 次，唯一貼圖 13,892 個（png 7,964、webm 4,678、gif 1,250；群組 15 有 9,202 個、群組 40 有 4,929 個）。10,439 則「offensive image」佔位訊息已排除。此集合與 `needed_stickers.csv` **完全相同**（13,892 筆，groups 欄 0 筆不符）。可用（靜態檔可開啟／動態檔的 frame png 存在且可開啟）13,851 / 13,892 = **99.70%**；以傳送次數加權為 70,134 / 70,282 = **99.79%**。缺 41 個 = `missing_stickers.csv` 15 筆 + `frame_failed.csv` 26 筆。缺少影像卻未列入清單的：0 個；列入清單但其實可用的：0 個；清單中不屬於本集合的：0 個。 |
| 1-2 解出的檔案沒有損毀 | **PASS（附註）** | `images/` 共 13,877 檔，每一檔都屬於所需集合。Pillow 開啟並 `load()` 9,199 個 png/gif，失敗 0 個。ffprobe 檢查 4,678 個 webm：4,676 個回報 vp9 video stream，**2 個失敗**（`5794324689518071695.webm`、`6292013800287635629.webm`），兩者都是 0 位元組檔。抽取腳本會核對 CRC 與解壓後長度，而且 patch zip 中沒有這兩個檔，所以 0 位元組來自原始 split zip 的內容，並非抽取時損壞。兩者已列在 `frame_failed.csv`，只是 reason 寫成 `ffmpeg_decode_failed`，實際原因是空檔。 |
| 1-3 動態貼圖皆有 frame 或列入 frame_failed | **PASS** | `images/` 有 5,927 個動態檔（gif 1,249 + webm 4,678）；5,901 個有 `frames/<name>.png`，其餘 26 個全部在 `frame_failed.csv` 中，沒有遺漏。`frames/` 沒有孤兒檔。5,901 個 frame png 全部可開啟，全部為 RGBA，寬 265–512、高 150–512，沒有異常尺寸。frame_failed 中另外 24 個 webm 經 ffprobe 確認是正常的 vp9 512px 影片，失敗原因是 ffmpeg 7.0.1 的「Invalid color range」濾鏡錯誤（加上 `-c:v libvpx-vp9` 或 `vp9_metadata` bsf 也一樣失敗）。換用其他解碼器（PyAV、較新版 ffmpeg）也許救得回來，但目前覆蓋率已達標，不影響判定。 |
| 1-4 隨機抽 30 張目視檢查 | **PASS** | 亂數種子 `20261130`，依比例抽出靜態 17 張、動態 frame 13 張（12 webm + 1 gif），貼到淺灰底拼成兩張 contact sheet 後逐張檢視。30 張都是真實貼圖（貓、動漫角色、迷因、emoji、真人等），沒有全空白、全透明、雜訊或錯位。第 12 張 `6093647553151111420.png` 是一張聊天截圖，但仍是正常圖片，應是使用者本來就拿它當貼圖。 |

**整體判定：PASS**（4 項全部通過）。需要留意兩點：

1. 原始資料集裡有 2 個 webm 是 0 位元組，無法救回，已正確列為缺漏，但 reason 欄標錯。
2. 24 個 webm 因 ffmpeg 7.0.1 的 color range 問題沒能取出 frame，之後若要追求更高覆蓋率可以再試別的解碼器。
