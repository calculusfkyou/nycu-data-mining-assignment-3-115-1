# 階段 0 驗收報告：前文清理與訓練配對

> 驗收方式：沒有呼叫 `build_ctx_pairs.py`，也沒有用 `recall_vec.context_lists`。我自己寫了程式（放在 scratchpad 的 `ctx_verify0/v.py`、`dump.py`），直接讀原始 JSON 重算，再和產出檔比對。清理規則也照文字說明自己重寫一次，再拿去和 `ctx_clean.drop_reason` 逐則比對。

## 總表

| 項目 | 結果 | 關鍵數字 |
|---|---|---|
| 0-1 配對全部來自 train 期 | **PASS** | 47,285 筆配對，時間不合格 0 筆；回原始 JSON 查 message_id，找不到或時間 ≥ 2024-07-01 的 0 筆；時間、使用者、貼圖檔名和原始訊息不一致的 0 筆；重複 message_id 0 筆 |
| 0-2 配對數和獨立重算一致 | **PASS** | 15 號：33,366 → 有圖 33,253 → 扣前文空 14 → 33,239（檔案 33,239）；40 號：14,062 → 14,046 → 扣 0 → 14,046（檔案 14,046）。差距 0% |
| 0-3 前文只取之前的訊息，取法和 `recall_vec.py` 相同 | **PASS** | 全部 47,285 筆的前文和我自己重算的完全相同（不一致 0 筆）；另外抽 20 筆（每群 10 筆）印出往前 50 則的原始訊息逐則人工核對，都正確 |
| 0-4 清理沒有誤刪真人訊息 | **PASS** | 兩群前 30 種被濾句子都是機器人輸出、指令、佔位文字或匿名標記；隨機抽 50 則被濾訊息，誤刪 0 則（1 則勉強算疑似） |
| 0-5 負例貼圖池正確 | **PASS** | 15 號 6,614 張、40 號 3,558 張，和我重算的集合完全相同；`img_row` 和 SigLIP 索引對照錯 0 筆 |

## 0-1 配對全部來自 train 期

做法：
- 讀 `train_pairs.jsonl`，檢查每筆 `t < '2024-07-01'`：0 筆不合格。時間範圍：15 號 2023-01-01 ～ 2024-06-30T18:51，40 號 2023-09-20 ～ 2024-06-30T23:56。
- 用 message_id 回查 `15.json`、`40.json`：每個 ID 都找得到，原始訊息的 datetime 都 < 2024-07-01，而且和配對裡的 `t`、`user`（from_id）、`sticker`（路徑最後一段）都一致。
- 原始 JSON 內 message_id 沒有重複，datetime 沒有空值，所以用 ID 回查是可靠的。

## 0-2 配對數重算

我自己從 JSON 重算：train 期、from_id 不是空的、`sticker` 是字串且結尾（不分大小寫）是 .png / .webm / .gif 的訊息，取檔名後查 `siglip2-so400m-patch14-384_img_index.csv`，再用自己寫的取前文程式算清理後前文，空的扣掉。

| 群組 | 貼圖訊息 | 有圖 | 清理後前文是空的 | 重算配對數 | 檔案配對數 | 差距 |
|---|---|---|---|---|---|---|
| 15 | 33,366 | 33,253 | 14 | 33,239 | 33,239 | 0 |
| 40 | 14,062 | 14,046 | 0 | 14,046 | 14,046 | 0 |

和 `reports/ctx_clean_rules.md` 的統計表數字也完全相同。另外確認了 message_id 集合一樣：檔案多出的 0 筆、少掉的 0 筆。

## 0-3 前文取法

做法：
- 先把整群訊息依 datetime 做 Python 穩定排序（時間相同保持 JSON 原順序），從貼圖訊息的前一則開始往前看最多 50 則，挑「strip 後非空、沒被清理規則濾掉」的文字，最多 10 則，最後反轉成由舊到新。被濾掉的訊息照樣佔 50 則的名額。這和 `recall_vec.py` 的 `context_lists`（`range(i-1, max(-1, i-51), -1)`）一致。
- 用這個獨立實作算出全部 47,285 筆的前文，和檔案的 `ctx` 逐字比對：0 筆不同。這比抽 20 筆更強。
- 照驗收標準另外抽 20 筆（seed 2039 / 2064，每群 10 筆），把往前 50 則的原始訊息（時間、發話者、文字、是否被濾、原因）全部印出來人工看。確認：前文每則都在貼圖訊息之前；被濾掉的是 `/wish`、`/protecc`、抽卡機器人回覆、"U-Sticker detects a link."、單獨的 `@#USER` 等；保留的是一般聊天；超過 50 則的訊息沒有被拿進來；沒有用到貼圖之後的訊息。
- 同一秒的訊息：例如 15 號抽樣第 1 筆，貼圖之後有同秒的文字，沒有被放進前文，符合「JSON 順序在前才算之前」的規則。

## 0-4 清理有沒有誤刪

先確認規則本身：我照文字說明重寫的規則，和 `ctx_clean.drop_reason` 在兩群 train 期全部 110 萬則文字訊息上的判斷完全相同（不一致 0 則）。機器人名單也用 train 期訊息自己重算一次（≥ 500 則、前 40 字不重複比例 < 0.35），結果和 `bots.json` 相同。

train 期被濾掉的數量：

| 群組 | 文字訊息 | 佔位 | 只有匿名標記 | 指令 | 機器人帳號 | 濾掉比例 |
|---|---|---|---|---|---|---|
| 15 | 402,132 | 6,875 | 848 | 43,517 | 40,021 | 22.7% |
| 40 | 698,012 | 11,703 | 12,983 | 1,171 | 3,657 | 4.2% |

### 前 30 種被濾掉的句子

- **15 號**：`/wish@#USER`、`/wish`、`/truth`、`/dare`、`/mycharacter@#USER`、`/hharem@#USER` 等指令；"A husbando has appeared!…"、"A qt waifu appeared!…"、"rip, that's not quite right..."、"Come back tommorow to do daily pulls" 等抽卡機器人回覆；兩種 U-Sticker 佔位文字；單獨的 `@#USER`。全部都是機器人、指令或佔位文字。
- **40 號**：單獨或多個 `@#USER` / `#USER_ID`；兩種佔位文字；入群歡迎機器人 "Welcome to Mobile Legends Singapore!…"、"Message already reported."、"#USER_ID, I have sent you a PM."；`/report`、`/rules`、`/stat@#USER` 等指令；一個帳號一直重複貼的 "Anyone want classic up wr -3?" 等組隊招募句。全部屬於可接受的濾除（最後一類是重複模板，見下方疑慮）。

### 隨機抽 50 則被濾訊息（兩群合併，`random.Random(7)`）

判斷：O = 該濾（機器人、指令、佔位、匿名標記、重複模板），? = 疑似誤刪。

| # | 群 | 原因 | 內容（節錄） | 判斷 |
|---|---|---|---|---|
| 1 | 15 | 指令 | /protecc ruby | O |
| 2 | 15 | 機器人 | #USER_ID's harem in Genshin 0.4% Page 1/3 … | O |
| 3 | 15 | 指令 | /wish | O |
| 4 | 15 | 機器人 | OwO you protecc'd Chika Takami … | O |
| 5 | 15 | 指令 | /wish@#USER | O |
| 6 | 15 | 指令 | /lyney | O（指令形式查角色） |
| 7 | 40 | 匿名 | @#USER | O |
| 8 | 15 | 機器人 | rip, that's not quite right... | O |
| 9 | 15 | 指令 | /wish@#USER | O |
| 10 | 15 | 機器人 | ❌ Rip, that's not quite right... | O |
| 11 | 15 | 機器人 | OwO you protecc'd Usada Pekora … | O |
| 12 | 15 | 指令 | /wish@#USER | O |
| 13 | 40 | 機器人 | Welcome to Mobile Legends Singapore! … | O |
| 14 | 15 | 指令 | /protecc@#USER Fiona | O |
| 15 | 15 | 指令 | /wish@#USER | O |
| 16 | 15 | 指令 | /wish@#USER | O |
| 17 | 15 | 指令 | /inv@#USER | O |
| 18 | 15 | 機器人 | ✔️ OwO you protecc'd Anos Voldigoad … | O |
| 19 | 15 | 指令 | /abyss@#USER | O |
| 20 | 15 | 指令 | /inv@#USER | O |
| 21 | 15 | 機器人 | ❌ Rip, that's not quite right... | O |
| 22 | 15 | 指令 | /wish@#USER | O |
| 23 | 15 | 指令 | /Truth | O |
| 24 | 15 | 指令 | /abyss | O |
| 25 | 15 | 指令 | /last@#USER | O |
| 26 | 40 | 匿名 | @#USER | O |
| 27 | 15 | 指令 | /mynotes@#USER | O |
| 28 | 15 | 機器人 | （暱稱）ɪs ɴᴏᴡ ᴀᴡᴀʏ! | O |
| 29 | 15 | 機器人 | A qt waifu appeared! … | O |
| 30 | 15 | 指令 | /dare | O |
| 31 | 15 | 指令 | /truth | O |
| 32 | 15 | 指令 | /protecc@#USER mori | O |
| 33 | 15 | 指令 | /wish@#USER | O |
| 34 | 15 | 佔位 | U-Sticker detects a link. | O |
| 35 | 15 | 機器人 | A qt waifu appeared! … | O |
| 36 | 15 | 機器人 | ❌ Rip, that's not quite right... | O |
| 37 | 15 | 機器人 | You haven't protecc'd any waifus yet... | O |
| 38 | 15 | 機器人 | ✔️ OwO you protecc'd Yagi Shizusumi … | O |
| 39 | 15 | 機器人 | Couple of the day: … | O |
| 40 | 15 | 指令 | /protecc@#USER galaxea | O |
| 41 | 40 | 佔位 | U-Sticker detects a link. | O |
| 42 | 15 | 指令 | /yea miko | ?（像是打錯的指令或玩笑，勉強算） |
| 43 | 15 | 指令 | /protecc galaxia | O |
| 44 | 15 | 機器人 | There is no guaranteed way to win a 50/50 in Genshin Impact … | O（多功能機器人的 AI 回答） |
| 45 | 15 | 指令 | /wish@#USER | O |
| 46 | 15 | 指令 | /protecc Guillotine Cutter | O |
| 47 | 15 | 機器人 | Sanya🌿 ɪs ɴᴏᴡ ᴀᴡᴀʏ! | O |
| 48 | 15 | 機器人 | What do you have in your room that your parents don't know about? | O（真心話大冒險機器人出題） |
| 49 | 15 | 機器人 | You havent logged in yet. Use /hoyo_login | O |
| 50 | 15 | 機器人 | Do you have a special project you're currently working on? | O（同 #48） |

結果：明確誤刪 0 則，疑似 1 則（#42），遠低於上限 5 則。

## 0-5 負例貼圖池

我用 0-2 的「train 期、有 from_id、副檔名對、有圖」貼圖訊息，取檔名集合：15 號 6,614 張、40 號 3,558 張。和 `train_pool_g15.csv`、`train_pool_g40.csv` 的集合完全相同（多 0、少 0），每列的 `img_row` 和 `siglip2-so400m-patch14-384_img_index.csv` 的 `row` 都一致。

## 疑慮（不影響本階段判定）

1. **以帳號為單位濾掉，會連帶刪掉少量真人訊息（40 號）。** 被列為機器人的 `f01414ac…` 其實是賣東西的真人：553 則中 510 則是 "U-Sticker detects a link."（廣告連結被換成佔位文字），把不重複比例拉低才被判成機器人；剩下 42 則有不少是真人對話（例如 "Eh don't clown la. My ads are authorised lol"）。`2352f5cc…` 的 958 則裡約 56 則不是組隊招募模板，是一般提問（例如 "Hi everyone, Is misbender Nana or Brody collector better?"）。合計約 100 則，佔 40 號文字訊息 0.01%，影響很小。
2. **"Anyone want classic up wr -3?" 比較像組隊招募，不一定是「代打廣告」。** 其他真人也會打類似句子（例如 "-3 cls up wr pm fast"、"LF mythic rg"），這些都被保留。另一個常發組隊句的帳號 `7e10d2c4…`（907 則，比例 0.43）也沒被濾。所以這條規則等於只濾掉某一個重複發同句的人，前後並不一致，但因為是重複模板，依標準算可接受。`ctx_clean_rules.md` 裡「代打上分」的描述是推測。
3. **有機器人沒被抓到（少濾，不是誤刪）。** 15 號 `7e398fd0…`（1,385 則，比例 0.39）是 AFK／管理機器人（"Ran into an error."、"➲ Kyroz is now away!"），40 號 `072b8d5d…`（803 則，比例 0.38）是群管機器人（"You need to start the bot first…"、"I have sent you the message to our private chat"），都剛好超過門檻 0.35 而留在前文裡。另外抽樣時也看到少量訊息的機器人沒濾，例如 "❗ __Unable to download requested content.__"、使用者資訊卡片。這些會給前文帶來一點雜訊。
4. **`ctx_clean_rules.md` 說「真人帳號這個比例都在 0.58 以上」不正確。** 我重算時，15 號有 0.39、0.57，40 號有 0.38、0.43、0.48、0.52、0.53 等帳號，其中 0.39 和 0.38 那兩個就是上一點沒抓到的機器人。這只是報告描述錯誤，不影響產出檔。
5. 隨機抽樣是兩群合併抽，15 號被濾的訊息多（約 9.1 萬 vs 2.9 萬），所以 50 則裡只有 5 則來自 40 號。40 號的帳號級誤刪已在第 1 點另外查過。
