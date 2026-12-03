# 個人化召回與排序：test 案例

> 由 `scripts/vec/personal_cases.py` 在 test 只跑一次之後產生，不影響任何參數。每類每群隨機抽 1 題（`random.Random(0)`）。
> 縮圖每列：第 1 張是答案；中間 5 張是使用者出題前最近傳的 5 張貼圖（新到舊）；最後 5 張是最終方法（D+ + LightGBM）的前 5 名。紅框是答案。
> 名次 1000000000 代表不在該方法的名單裡。

## 有幫助：最終方法前 3 名命中，上一輪 D 前 10 名沒有

### 15 號（符合條件 119 題）

- 題目 `b861a8281a92`，時間 2024-12-14T12:35，答案 `5325563059660410509.png`，類別 once，使用者傳過，出題前傳過 9 次
- 各方法名次：A_id 9、D_mixed 9、V2 4700、A+ 1、V2-k 1000000000、D+ 1、最終 1
- 前 5 則文字訊息：`My dad will say that's a very bad grade😡` / `Yk slap and stuff` / `My father also says that he does not accept anything less than 100.` / `Fr😭` / `Thx`

![helped 15](personal_cases/helped_g15.png)

### 40 號（符合條件 173 題）

- 題目 `961baab30e69`，時間 2024-11-05T07:47，答案 `2737268664460902471.gif`，類別 common，使用者傳過，出題前傳過 166 次
- 各方法名次：A_id 31、D_mixed 31、V2 1647、A+ 3、V2-k 1000000000、D+ 3、最終 2
- 前 5 則文字訊息：`Rabs` / `The funny thing is idk her she block me` / `roam lf mh rg` / `YA BRO SHE BLK ME OSO` / `new one`

![helped 40](personal_cases/helped_g40.png)

## 有傷害：上一輪 A 前 10 名命中，最終方法前 10 名沒有

### 15 號（符合條件 22 題）

- 題目 `c0ea98cd049c`，時間 2024-11-19T11:10，答案 `5395748030777398847.png`，類別 common，使用者傳過，出題前傳過 75 次
- 各方法名次：A_id 8、D_mixed 8、V2 425、A+ 9、V2-k 1000000000、D+ 9、最終 18
- 前 5 則文字訊息：`I have kazuha weapon and engulfing from event weapons` / `Really` / `I also have it` / `Yes ok..))` / `This little brat bit me hard.`

![hurt 15](personal_cases/hurt_g15.png)

### 40 號（符合條件 14 題）

- 題目 `90234c5d3b4b`，時間 2024-10-22T23:02，答案 `5816857917608956668.webm`，類別 common，使用者傳過，出題前傳過 794 次
- 各方法名次：A_id 7、D_mixed 7、V2 1863、A+ 45、V2-k 1000000000、D+ 45、最終 61
- 前 5 則文字訊息：`HAHAHAHAHA` / `mayb he upgraded.. from cherry to straeberry` / `how to die 18 times………. 🥲` / `@#USER shud send the` / `magic phov`

![hurt 40](personal_cases/hurt_g40.png)

## 方法間不同：使用者沒傳過的答案，V2-k 前 100 名找到、上一輪 V2 沒找到

### 15 號（符合條件 29 題）

- 題目 `31f5142d6549`，時間 2024-10-09T12:51，答案 `5368327503565828794.png`，類別 new，使用者沒傳過，出題前傳過 165 次
- 各方法名次：A_id 1000000000、D_mixed 1000000000、V2 4080、A+ 1000000000、V2-k 20、D+ 48、最終 16
- 前 5 則文字訊息：`Someone else login ig` / `/mycharacter@#USER` / `Enka.Network doing maintenance server. Please wait  5-8 hours or 1 day` / `Yes but i cut him from google` / `How can someone login to your account`

![differs 15](personal_cases/differs_g15.png)

### 40 號（符合條件 32 題）

- 題目 `4475b265222a`，時間 2025-01-05T18:40，答案 `541175087705898936.png`，類別 new，使用者沒傳過，出題前傳過 6 次
- 各方法名次：A_id 1000000000、D_mixed 1000000000、V2 154、A+ 1000000000、V2-k 48、D+ 53、最終 12
- 前 5 則文字訊息：`oh wow got gf alrd` / `I abstinence` / `I start sfresh` / `No drinking!` / `im gay as fuck bro`

![differs 40](personal_cases/differs_g40.png)
