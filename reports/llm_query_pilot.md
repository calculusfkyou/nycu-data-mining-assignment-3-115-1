# LLM 產生檢索文字：試驗報告（階段 1，val 600 題）

> 對應 [執行計畫](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/blob/exp/sticker-recall/docs/dm3_llm_query_plan.md) 階段 1。程式：`scripts/vec/llm_query.py`（生成與快取）、`scripts/vec/llm_pilot.py`（抽題、計分、範例、歷史重排檢查）。
> 數字來源：`analysis/llm_query/pilot_summary.csv`、`pilot_ranks_<版本>.csv`、`pilot_rerank_<版本>_max.csv`；LLM 輸出在 `analysis/llm_query/cache_<版本>.jsonl`；題目清單在 `analysis/llm_query/pilot_questions.csv`。

## 結論

**三版提示詞都和隨機差不多，依計畫的規則停在這裡，不跑完整 val 和 test。** 但要注意：驗收時發現 p2、p3 的輸出大多照抄提示詞裡的範例（見第 4 節第 3 點），所以這兩版其實沒有好好測到「LLM 讀懂前文」的效果，這次試驗只能算對這個方向的**初步否定**。 最好的是 p2（取最大值）：新貼圖的 Recall@100 是隨機的 1.5 倍（15 號）和 1.2 倍（40 號），沒有達到「至少一群 2 倍」的門檻。另外檢查發現，就算只在使用者自己用過的貼圖裡排序，LLM 的描述也只比隨機好一點，遠不如單純照使用次數排序。

## 1. 設定

| 項目 | 設定 |
|---|---|
| 題目 | val，每人最多 20 題（seed 0）後，每群再隨機抽 300 題（`random.Random(0)`），共 600 題；新貼圖 126 題（15 號）、85 題（40 號） |
| LLM | Qwen3-4B-Instruct-2507，bf16，不抽樣解碼，每批 16 題 |
| 輸入 | 群組簡介 + 前 10 則清理後的文字訊息 |
| 檢索 | 每個描述用 SigLIP 2 文字編碼器轉向量，和候選池 B（9,178 / 4,912 張）的圖片向量比對；5 個描述取最大值或取平均向量 |
| 比較對象 | 同樣 600 題上的零樣本 V1（上一輪 SigLIP 2）和學過的 V1（L1），排名讀自之前的 `val_events` 檔 |

群組簡介：

- 15 號：an English-speaking Telegram group of Genshin Impact (anime-style game) players
- 40 號：a Telegram group of Mobile Legends: Bang Bang players in Singapore; members write in Singlish, Malay and game slang

## 2. 提示詞全文

### p1

系統訊息：

```
You help a sticker recommender. Given the latest messages of a group chat, you predict which sticker a member is most likely to send next, and describe what that sticker looks like.
```

使用者訊息（`{intro}` 換成群組簡介，`{ctx}` 換成前 10 則清理後的訊息，每則一行）：

```
Chat: {intro}.
Latest messages (oldest first):
{ctx}

A member is about to reply with a sticker. Think about how people would react to this conversation, then give 5 different guesses of the sticker. Describe each one by its visual appearance in at most 12 words (who or what is shown, facial expression, action, any text on it). Make the 5 guesses cover different possible reactions.
Answer only with JSON: {"reaction": "<one short phrase>", "stickers": ["...", "...", "...", "...", "..."]}
```

### p2

系統訊息：

```
You help a sticker recommender. Given the latest messages of a group chat, you predict which reaction sticker a member is most likely to send next.
```

使用者訊息（`{intro}` 換成群組簡介，`{ctx}` 換成前 10 則清理後的訊息，每則一行）：

```
Chat: {intro}.
Latest messages (oldest first):
{ctx}

A member is about to reply with a reaction sticker. First decide how members would most likely react (the emotion or intent). Then give 5 guesses of the sticker. Each guess is a short generic visual description in at most 8 words: a subject plus its expression or action, for example "an anime girl crying loudly", "a cat staring in shock", "a cartoon blob laughing", "a man facepalming". Do NOT copy names, objects or words from the chat; describe only the reaction. Cover different plausible reactions.
Answer only with JSON: {"reaction": "<one short phrase>", "stickers": ["...", "...", "...", "...", "..."]}
```

### p3

系統訊息：

```
You help a sticker recommender. Given the latest messages of a group chat, you predict what the next sticker sent by a member would express.
```

使用者訊息（`{intro}` 換成群組簡介，`{ctx}` 換成前 10 則清理後的訊息，每則一行）：

```
Chat: {intro}.
Latest messages (oldest first):
{ctx}

A member is about to reply with a sticker. Give 5 different short phrases (1 to 4 words each) that the sticker would express, like what the sender means by it, for example "lol", "no way", "so sad", "good night", "bruh", "i am dead". Cover different plausible reactions.
Answer only with JSON: {"reaction": "<one short phrase>", "stickers": ["...", "...", "...", "...", "..."]}
```

送進 SigLIP 2 前，每個短句套上模板：`a reaction sticker meaning "{}"`

## 3. 結果：Recall@100（命中題數 / 題數）

隨機抽 100 張的命中率：15 號 1.09%、40 號 2.04%。

| 方法 | 15 號 新貼圖 | 15 號 全部 | 40 號 新貼圖 | 40 號 全部 |
|---|---|---|---|---|
| p1-max | 2 / 126（1.59%） | 3 / 300（1.00%） | 1 / 85（1.18%） | 3 / 300（1.00%） |
| p1-mean | 1 / 126（0.79%） | 2 / 300（0.67%） | 1 / 85（1.18%） | 3 / 300（1.00%） |
| p2-max | 2 / 126（1.59%） | 2 / 300（0.67%） | 2 / 85（2.35%） | 6 / 300（2.00%） |
| p2-mean | 1 / 126（0.79%） | 3 / 300（1.00%） | 2 / 85（2.35%） | 4 / 300（1.33%） |
| p3-max | 1 / 126（0.79%） | 2 / 300（0.67%） | 2 / 85（2.35%） | 5 / 300（1.67%） |
| p3-mean | 1 / 126（0.79%） | 1 / 300（0.33%） | 1 / 85（1.18%） | 3 / 300（1.00%） |
| 零樣本 V1（上一輪 SigLIP 2） | 4 / 126（3.17%） | 5 / 300（1.67%） | 1 / 85（1.18%） | 3 / 300（1.00%） |
| 學過的 V1（L1） | 3 / 126（2.38%） | 14 / 300（4.67%） | 1 / 85（1.18%） | 19 / 300（6.33%） |

各版本最好的設定，新貼圖是隨機的幾倍：p1（最大值）1.5 / 0.6 倍、**p2（最大值）1.5 / 1.2 倍**、p3（最大值）0.7 / 1.2 倍。題數很少，1 題就差 0.8–1.2 個百分點，各版本之間的差距都在誤差內。

**答案排名的中位數**（答案在候選池裡的題目）：

| 版本 | 群組 | 候選池 | 全部題目 | 新貼圖 |
|---|---|---|---|---|
| p1（取最大值） | 15 | 9,178 | 4,279 | 4,788 |
| p1（取最大值） | 40 | 4,912 | 2,674 | 2,971 |
| p2（取最大值） | 15 | 9,178 | 4,166 | 4,119 |
| p2（取最大值） | 40 | 4,912 | 2,499 | 2,907 |
| p3（取最大值） | 15 | 9,178 | 4,408 | 4,096 |
| p3（取最大值） | 40 | 4,912 | 2,514 | 2,813 |

中位數都在候選池的一半左右，也就是和隨機一樣。

**格式解析失敗**：p1 9 / 600（1.5%）、p2 0 / 600、p3 1 / 600（0.2%），都在 2% 以內；失敗的題目改用「前 10 則清理後的前文接在一起」檢索。計畫原本寫的是退回零樣本 V1（上一輪是前 3 則、不清理），兩者略有不同，因為只影響 10 題，沒有改。

## 4. 為什麼不行：觀察

1. **檢索這一步是正常的。** 描述「a cat staring in shock」找出來的就是震驚的貓（見範例縮圖），問題不在 SigLIP 2。
2. **p1 照抄對話內容。** 例如 "a clock with 'Hella long' written on it"、"Traveler holding a broken spoon"，這種貼圖不存在。
3. **p2、p3 大多照抄提示詞裡的範例**（階段 1 驗收時統計）。p3 有 84.4% 的短句和提示詞的 6 個範例（"lol"、"no way"、"so sad"、"good night"、"bruh"、"i am dead"）一字不差，543 / 600 題至少用了其中 3 個，同一組 5 個短句出現在 110 題。p2 的 "a robot blinking slowly" 出現在 176 / 600 題，34 題至少抄了 1 個範例。所以 p2、p3 的結果主要反映「固定的幾個描述」，不代表 LLM 讀懂前文後的推測。範例中 15 號的第 1、5 題就是這種情況，兩題找出的前 5 名完全相同。
4. **LLM 推測的反應和實際的答案常常對不上。** 答案多半是使用者常用的固定反應圖（骷髏頭、白色小人、特定動漫角色），和對話的情緒關係不大。40 號的新加坡英文和遊戲黑話，LLM 也常誤判情緒。

## 5. 額外檢查：只在使用者的歷史貼圖裡排序

如果 LLM 的描述在 9,000 張裡找不到答案，那在「使用者自己最常用的 50 張」這種小範圍裡，能不能把答案排到前面？這可以看出它適不適合當第二層排序的特徵。只看答案在使用者歷史前 50 張裡的題目。

| 版本 | 題數 | 平均歷史張數 | 照使用次數 前 5 名命中 | 照 LLM 描述 前 5 名命中 | 隨機 前 5 名命中 | 平均排名：次數 | 平均排名：LLM | 平均排名：隨機 |
|---|---|---|---|---|---|---|---|---|
| p1 | 269 | 28.4 | 51.3% | 33.1% | 36.7% | 10.1 | 13.5 | 14.7 |
| p2 | 269 | 28.4 | 51.3% | 39.4% | 36.7% | 10.1 | 13.7 | 14.7 |
| p3 | 269 | 28.4 | 51.3% | 38.7% | 36.7% | 10.1 | 14.7 | 14.7 |

**LLM 描述和隨機差不多（p1 比隨機低 3.6 個百分點，p2、p3 比隨機高 2.0–2.7 個百分點），比單純照使用次數低 12–18 個百分點。** 也就是說，在這兩個群組裡，「接下來傳哪張貼圖」主要由使用者的習慣決定，和前文內容的關係很弱。

## 6. 範例（p2，取最大值；每群隨機 10 題，seed 0）

縮圖每列：第 1 張是答案，後 5 張是 LLM 描述找出的前 5 名。

### 15 號

![](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/raw/exp/sticker-recall/reports/llm_query_pilot/g15.png)

1. 類別 new，排名 2439，答案 `5962809612225745869.png`
   - 前文：`And er ‖ Holy crap ‖ Pray for me to get a cryo cup ‖ Chef needs catch ‖ Oh wait ‖ Lemme ‖ Let's farm together ‖ Do not ‖ I need a cup too ‖ I have seen enough`
   - LLM 推測的反應：someone overwhelmed by excitement
   - LLM 描述："a person jumping in joy"；"a cat staring in shock"；"a cartoon blob laughing"；"an anime girl crying loudly"；"a man facepalming"
2. 類別 common，排名 5448，答案 `5199897028158579142.webm`
   - 前文：`I see ‖ Is the new update already in? ‖ The banners i mean ‖ I didnt turn on genshin today yet ‖ Nah ‖ 😑😑😑 ‖ Waiting is boring ‖ FICK ‖ YEDD ‖ YUPIEEE`
   - LLM 推測的反應：frustration at waiting
   - LLM 描述："a person facepalming"；"a storm cloud exploding"；"a robot grinding teeth"；"a dog barking angrily"；"a person slamming hands"
3. 類別 new，排名 2631，答案 `5251523501424139000.webm`
   - 前文：`You’re gold my appreciation ‖ I coughed and then this ‖ Everything looks normal ‖ Believe me, I’m crying now too, and I cried at night. And here's the thing: Doctors said I have a brain tumor I have a couple of months left, I'm serious I didn't leave anywhere, I didn't love another How could I stop loving you, my dear? Could I forget your smile, your hugs? Sorry I didn't try on a white dress for y`
   - LLM 推測的反應：deep emotional pain
   - LLM 描述："a person holding their head in sorrow"；"a tearful anime character with closed eyes"；"a heart breaking into pieces"；"a shadowed figure weeping silently"；"a person staring at the sky in grief"
4. 類別 new，排名 8726，答案 `6123025597607186592.png`
   - 前文：`Scaraa ‖ Idkr ‖ Yesp ‖ Where are u from? ‖ *bully ‖ Hell ‖ ...from sa*ans belly? Omg ‖ What do you expect? ‖ Ottawa ‖ Delulu yuki  He's asking your country not the world`
   - LLM 推測的反應：someone laughing nervously
   - LLM 描述："a cat rolling eyes"；"a person facepalming"；"an anime girl gasping"；"a dog wagging tail excitedly"；"a robot blinking slowly"
5. 類別 common，排名 897，答案 `5291729596520074989.png`
   - 前文：`It goes for raiden ‖ Yea If you get it ‖ What the.... Hell ‖ Then catch goes for xiangling ‖ I will check it out ‖ china is cringe ‖ Then favonious lance goes for chevresuse ‖ **Losing Capturing Radiance be like..**  ➜ r/genshinmemepact **|** @#USER ‖ japan is not real ‖ **Archon reunion**  ➜ r/genshin_memepact **|** @#USER`
   - LLM 推測的反應：someone laughing nervously
   - LLM 描述："a cat staring in shock"；"an anime girl crying loudly"；"a man facepalming"；"a cartoon blob laughing"；"a dog doing a thumbs up"
6. 類別 new，排名 2077，答案 `5420290663612689096.png`
   - 前文：`Bruh ‖ She don't use na ‖ Skill is the main in her kit ‖ Her personalty ‖ Ohh ‖ Okayy ‖ I understand ‖ Thats gonna hurt in the morning ‖ I've always been here ‖ Oh i didnt see that`
   - LLM 推測的反應：someone realizing a mistake
   - LLM 描述："a person blushing suddenly"；"a character gasping in surprise"；"a robot blinking slowly"；"a dog wagging tail happily"；"a student scratching head"
7. 類別 new，排名 5347，答案 `5854960101500131054.png`
   - 前文：`Me 2 ‖ Sorry atk buff ‖ As long as u have him it's fine U blnever know if u will get jean or not  Like me I now want dehya that I don't have but I don't get her ‖ Inazuma only 10 rep ‖ So no one likes the Aranara quest:( ‖ No one ‖ I see ‖ Has alot of primos but long ‖ Hella long ‖ Yep`
   - LLM 推測的反應：someone sighing in disappointment
   - LLM 描述："a person staring at the sky"；"a robot blinking slowly"；"a cloud breaking into pieces"；"a cat yawning widely"；"a person facepalming gently"
8. 類別 new，排名 595，答案 `6120648397633356769.png`
   - 前文：`is that ur wishes or others ‖ Mine ‖ That's how I got C2 neuvillette and kazuha ‖ Just random luck ‖ ohhh ‖ Yup yup ‖ **Thanks I Love It.**  ➜ r/genshinmemepact **|** @#USER ‖ Thank you ‖ *Yawns* Good morning ‖ Ehehehe`
   - LLM 推測的反應：happy surprise
   - LLM 描述："a girl jumping with joy"；"a dog waggling tail"；"a sun shining brightly"；"a person clapping enthusiastically"；"a balloon popping happily"
9. 類別 new，排名 5684，答案 `1860749763008266256.gif`
   - 前文：`How's your breakfast today ‖ Rip ‖ Traveler cooked delicious food ‖ That music ‖ What will be the max damage of c0 raiden burst with r5 catch ‖ *kazuha and yelan as support ‖ Why yelan?? ‖ Depends according to your build ‖ Use benny kazuha mona ‖ I don't have mona`
   - LLM 推測的反應：someone confused by a complex build question
   - LLM 描述："a person scratching their head"；"a robot blinking slowly"；"a student looking up in surprise"；"a character facepalming"；"a thought bubble with question marks"
10. 類別 common，排名 7375，答案 `2193800188773013514.gif`
   - 前文：`Fine wby ‖ I'm fine .. ‖ Almost no one writes here, where did everyone go? ‖ Maybe sleeping ‖ maybe ‖ pity 84 ‖ Wow ‖ Standard? ‖ i wanna die ‖ I wanted Mulani`
   - LLM 推測的反應：disappointment at group's silence
   - LLM 描述："a sad anime girl looking away"；"a person facepalming in frustration"；"a cloud with a tear falling"；"a robot blinking slowly"；"a dog whining softly"

### 40 號

![](https://github.com/calculusfkyou/nycu-data-mining-assignment-3-115-1/raw/exp/sticker-recall/reports/llm_query_pilot/g40.png)

1. 類別 common，排名 2366，答案 `1307127503596290063.png`
   - 前文：`Why U not inside mpl and get banned instead ‖ Ur acc 2268 which mpl player UK ‖ Lol idiot one I pity his parents ‖ Ask them come out voice for U ‖ You say you beat them in stars yes but skill? ‖ I think his parents gonna disown him ‖ Clap guys ‖ Clap for him ‖ Haha buy acc ‖ U buy the account?`
   - LLM 推測的反應：someone laughing bitterly
   - LLM 描述："a person rolling eyes"；"a cat laughing wildly"；"a robot shaking head"；"a dog panting in disbelief"；"a child pointing with shock"
2. 類別 common，排名 2669，答案 `5197174040367745544.webm`
   - 前文：`you think you birthday got privilege? ‖ hbd ‖ Claim from @#USER ‖ Maybe his cock will be crazy big when hard don’t underestimate the small ones ‖ happy bd ‖ Diam la hahaha wan picgend @ 9 ‖ oh yeah sorry go from holding w his thumb to holding w both thumbs ‖ -3 cls exp roam mid ‖ Rite #USER_ID  don’t feel down ok ‖ No I quit this game`
   - LLM 推測的反應：someone sighing in relief
   - LLM 描述："a person relaxing with closed eyes"；"a dog panting happily"；"a robot smiling softly"；"a cloud floating peacefully"；"a person rubbing their forehead"
3. 類別 common，排名 3225，答案 `6190302326108980041.png`
   - 前文：`anyone have friends that broke up / family passed away let me know i want laugh at them ‖ anyone have friends that broke up / family passed away let me know i want laugh at them ‖ Uw ur car kena whole thing this time ah ‖ mai gwgb inv ‖ cb dont say this type of suey thing ‖ Eh i fk, u cursing me ah ‖ aft 12 is 7month alr ☠️ ‖ um maybe ltr abit ps ‖ Hey babe ‖ u lose money i lose we tgt happy bro`
   - LLM 推測的反應：someone realizing a joke went too far
   - LLM 描述："a person facepalming in disbelief"；"a dog wagging tail in confusion"；"a robot blinking slowly"；"a group of friends laughing nervously"；"a phone dropping with shock"
4. 類別 common，排名 243，答案 `6037184615997770340.webm`
   - 前文：`Come ah i counting birds in the sky now ‖ Cuz they are free to express what they feel ‖ which station i go ‖ genuinely ‖ Nabei u skiving ‖ Anywhere i ride there ‖ But lazy la gg to rain ‖ okay i carry u to mh ‖ u play minecraft ‖ I just washed my uniform`
   - LLM 推測的反應：someone sighing in relief
   - LLM 描述："a person relaxing with closed eyes"；"a cloud floating peacefully"；"a phone screen showing a checkmark"；"a sun setting slowly"；"a person smiling softly"
5. 類別 common，排名 2800，答案 `5782807927987376193.webm`
   - 前文：`-2 mid/roam mythic/mh pm AUTO WIN ‖ bro... gas with u i ok uwu ‖ Uwu ‖ Uncle carry u ‖ U wait gimme 15min ‖ I be ur xmm angela ‖ Lf brawl -4 ‖ lf brawl up wr 85%^ ‖ Ok uncle carry ‖ Ltr i disc uwu for u`
   - LLM 推測的反應：happy relief
   - LLM 描述："a sun shining warmly"；"a balloon popping joyfully"；"a child jumping excitedly"；"a heart floating happily"；"a smiley face glowing brightly"
6. 類別 common，排名 3736，答案 `6134034513614865094.png`
   - 前文：`Yea... ‖ Omg truamatising ‖ Cb u ‖ Knn ‖ thats a lie proof? ‖ ??? ‖ Nice sticker ‖ not proof enuf ‖ u cnt mm nor xp either ‖ I can jg`
   - LLM 推測的反應：disbelief
   - LLM 描述："a person gaping in shock"；"a dog wagging tail excitedly"；"a robot blinking slowly"；"a face with wide eyes"；"a monkey holding a sign"
7. 類別 new，排名 3543，答案 `2391666583320657948.png`
   - 前文：`#USER_ID online ‖ now ‖ - 1 exp & jg mg 5man ‖ Epic/legend smurf -2 (role core) ‖ lf cls ‖ lf chill mh rg ! ‖ lf epic/legend cls ‖ sirius sirius ‖ whr chill mh rg ‖ ppl whr`
   - LLM 推測的反應：a person sighing in relief
   - LLM 描述："a person relaxing with closed eyes"；"a person facepalming softly"；"a person smiling slightly"；"a person shrugging calmly"；"a person blinking slowly"
8. 類別 common，排名 3357，答案 `6339091005538566818.png`
   - 前文：`STOP CASH GAME ‖ WADUH ‖ ml? ‖ pls. ‖ haha cute eh this one ‖ see how ‖ u cute ‖ r u single ‖ can help me buy chewing gum ‖ think u single no give $100`
   - LLM 推測的反應：teasing friend with a playful smirk
   - LLM 描述："a puppy wiggling its tail"；"a person blushing softly"；"a monkey holding a banana"；"a dog barking happily"；"a girl laughing with eyes closed"
9. 類別 new，排名 4770，答案 `5264837028163360653.webm`
   - 前文：`u try say again ‖ -1 master-epic rank ‖ no sir it is a praise ‖ uwu ‖ AHAHAHAH ITS MEANT TO BE ‖ Ello boss😘 ‖ meee ‖ @#USER uw rank smurf ‖ ask #USER_ID ‖ -1 Angela I fanny ling`
   - LLM 推測的反應：someone realizing a joke was meant seriously
   - LLM 描述："a person facepalming in confusion"；"a cartoon blob laughing uncontrollably"；"a dog wagging tail in disbelief"；"a robot blinking slowly"；"a child pointing with wide eyes"
10. 類別 new，排名 1174，答案 `366699243966038535.png`
   - 前文：`Ohhh bro is pro ‖ No ‖ Took me 1200 matches ‖ Man from cambodia ‖ Yes man ‖ For real? ‖ Er ‖ Yes? ‖ 😭😭 ‖ lf mh rg`
   - LLM 推測的反應：someone realizing it's a joke
   - LLM 描述："a person facepalming"；"a dog wagging tail happily"；"a robot blinking slowly"；"a child gasping in surprise"；"a person laughing nervously"


## 7. 決定與建議

- **依「要不要繼續」的規則：停在階段 1。** 最好的版本兩群都不到隨機的 2 倍。
- **這次試驗能說的和不能說的：**
  - 能說的：用這個 4B 模型和這三版提示詞，LLM 描述在 9,000 張中找新貼圖，和隨機差不多；在使用者自己的歷史貼圖裡排序，也遠不如照使用次數排序。
  - 不能說的：「前文完全推不出新貼圖」。同樣這 600 題上，零樣本 V1 在 15 號命中 4 / 126 題新貼圖（隨機的 2.9 倍），L1 是 2.2 倍，雖然題數少、可能是運氣，但不是零。而且只試了一個 4B 模型，p2、p3 又大多照抄範例，所以「前文本身不太決定要傳哪張貼圖」只是目前最可能的解釋，還沒有被證實。
- **建議的選項：**
  1. **再試一版不放範例的提示詞（p4）。** 只描述要求、不給具體例子，避免照抄。這超出計畫寫的「最多 3 版」，需要你同意；成本約 8 分鐘生成。
  2. **把重心移到第一層的其他部分和第二層排序。** 第一層維持「使用者歷史 + SigLIP 2 的 V2 + 熱門」，處理近似重複的貼圖 ID；第二層做個人化排序（使用次數、最近使用時間、相似使用者）。前文只當第二層的弱特徵。
  3. 計畫原本寫的「貼圖端描述（query generator）」也可以做，但第 5 節顯示前文的訊號偏弱，預期改善有限，建議同樣先小樣本試。

**第 5 節的補充說明：** 照使用次數排序時，次數相同的貼圖依第一次使用的先後排；LLM 排序則把同分算成對自己不利。這對結果略有影響，但不足以解釋 12–18 個百分點的差距。
