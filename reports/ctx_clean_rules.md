# 前文清理規則與訓練配對（階段 0）

> 由 `scripts/vec/build_ctx_pairs.py` 產生。規則寫在 `scripts/vec/ctx_clean.py`，訓練和評估共用。

## 規則

一則文字訊息符合下面任一條，就不放進前文：

1. 資料集佔位文字："U-Sticker detects a link."、"U-Sticker detects this as offensive text."（原訊息被資料集換掉）
2. 只有匿名化標記（`@#USER`、`#USER_ID`、`#SENSITIVE-INFO`）和空白
3. `/` 開頭的機器人指令
4. 機器人帳號：train 期文字訊息 ≥ 500 則，而且不重複的句子（取前 40 字）比例 < 0.35。被抓到的帳號比例在 0.05–0.27；訊息量大的真人帳號大多在 0.58 以上，但也有 0.38–0.57 的。名單只用 train 期的訊息決定，存在 `data/ctx_pairs/bots.json`。人工看過：15 號 5 個都是機器人（抽卡、配對、群管）；40 號 3 個中 1 個是入群歡迎機器人，另外 2 個是真人但幾乎只貼固定句子：一個一直貼組隊句 "Anyone want classic up wr -3?"，一個是賣東西的帳號（510 / 553 則被換成佔位文字）

**已知的限制**（階段 0 驗收時發現，影響很小，沒有改規則）：

- 上面 40 號那 2 個真人帳號，約 100 則有內容的訊息也被一起濾掉，約佔 40 號文字訊息的 0.01%。別人發的類似組隊句沒有被濾掉，所以這條規則對組隊句的處理前後不一致
- 有 2 個機器人比例略高於 0.35，沒被抓到：15 號 `7e398fd0`（0.39，AFK / 錯誤訊息）、40 號 `072b8d5d`（0.38，群管機器人）。另外還有一些訊息量少於 500 則的小機器人。它們的訊息仍留在前文裡

被濾掉的訊息仍算在「往前 50 則」的範圍內，和 `recall_vec.py` 原本的取法相同。

## 統計（train 期）

| 群組 | 機器人帳號 | 文字訊息 | 佔位 | 只有匿名標記 | 指令 | 機器人 | 濾掉比例 | 貼圖訊息 | 答案有圖 | 前文清理後是空的 | 訓練配對 | 負例貼圖池 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 15 | 5 | 402,132 | 6,875 | 848 | 43,517 | 40,021 | 22.7% | 33,366 | 33,253 (99.7%) | 14 | 33,239 | 6,614 |
| 40 | 3 | 698,012 | 11,703 | 12,983 | 1,171 | 3,657 | 4.2% | 14,062 | 14,046 (99.9%) | 0 | 14,046 | 3,558 |

## 15 號：被濾掉最多的 30 種句子

| 次數 | 句子（前 80 字） |
|---|---|
| 6560 | '/wish@#USER' |
| 4978 | 'U-Sticker detects a link.' |
| 4683 | '/wish' |
| 3994 | 'A husbando has appeared!\nAdd him to your harem by sending\n/protecc `name`' |
| 3747 | '**A qt waifu appeared!**\nAdd them to your harem by sending **/protecc** __charac' |
| 2709 | '/truth' |
| 2534 | "rip, that's not quite right..." |
| 1897 | 'U-Sticker detects this as offensive text.' |
| 1608 | '/dare' |
| 1455 | "❌ Rip, that's not quite right..." |
| 1373 | '/mycharacter@#USER' |
| 1035 | '/hharem@#USER' |
| 890 | 'rip, the waifu has run away already...' |
| 772 | '@#USER' |
| 766 | 'Come back tommorow to do daily pulls' |
| 717 | '/myc' |
| 714 | '/harem@#USER' |
| 705 | '/shipping@#USER' |
| 648 | '/myinfo@#USER' |
| 640 | '/protecc@#USER' |
| 559 | '/mynotes@#USER' |
| 549 | '/abyss@#USER' |
| 467 | '/inv@#USER' |
| 442 | 'Couple of the day:\n#USER_ID + #USER_ID = ❤️\n\nNew couple of the day may be chosen' |
| 392 | '/dailylogin@#USER' |
| 359 | '/afk' |
| 356 | '/top@#USER' |
| 329 | '/pp' |
| 236 | '/htop@#USER' |
| 216 | '/couples@#USER' |

## 15 號：清理前後的前文（隨機 30 筆，各取最後 5 則）

1. 清理前：`Yes yes I will do my best ‖ 37552 ‖ use wink. ‖ /play rick roll ‖ U-Sticker detects a link.`
   清理後：`I'm learning how to make smoth transition those days between scenes ‖ It must be more wonderful ‖ Yes yes I will do my best ‖ 37552 ‖ use wink.`
2. 清理前：`Of course ‖ Karma comes back ‖ Yup ‖ punch a lady ? ‖ cruel`
   清理後：`Of course ‖ Karma comes back ‖ Yup ‖ punch a lady ? ‖ cruel`
3. 清理前：`HAPPY BIRTHDAY TO YOUUU ‖ happy birthday ⭐️ ‖ /wish@#USER ‖ /wish@#USER ‖ /wish@#USER`
   清理後：`HAPPY BIRTHDAY TO YOUU ‖ HAPPY BIRTHDAY TO YOUUU ‖ HAPPY BIRTHDAYY DEAR AMAAN ‖ HAPPY BIRTHDAY TO YOUUU ‖ happy birthday ⭐️`
4. 清理前：`/protecc@#USER musubi ‖ OwO you protecc'd Musubi (Sekirei). This waifu has been added to your harem. ‖ I have connections ‖ Yea but get beaten up by touma ‖ I watched accelerator pov before main story`
   清理後：`Accelerator is also mc in his pov ‖ so act like knowing that ‖ I have connections ‖ Yea but get beaten up by touma ‖ I watched accelerator pov before main story`
5. 清理前：`I am just a human ‖ Well it's just a game don't need to make it like this tbh ‖ Sorry if anyone got hurt by this ‖ Zhongli ‖ Neuvilette`
   清理後：`I am just a human ‖ Well it's just a game don't need to make it like this tbh ‖ Sorry if anyone got hurt by this ‖ Zhongli ‖ Neuvilette`
6. 清理前：`No problemos ‖ It's your choice luce ‖ why my net gone ‖ This pfp kinda weird and feel uncomfy ‖ Because the night ended`
   清理後：`No problemos ‖ It's your choice luce ‖ why my net gone ‖ This pfp kinda weird and feel uncomfy ‖ Because the night ended`
7. 清理前：`Keep it to yourself ‖ I keep it to my melon ‖ /protecc asami ‖ OwO you protecc'd Asami Yuuki (Hige wo Soru. Soshite Joshikousei wo Hirou). This waifu has been added to your harem. ‖ She's cute`
   清理後：`u even get here!! ‖ Size not matter But flat is cute ‖ Keep it to yourself ‖ I keep it to my melon ‖ She's cute`
8. 清理前：`How are you ‖ Fin and u? ‖ Glad to hear   I'm fine ‖ cute ‖ Nico Nico niiii`
   清理後：`How are you ‖ Fin and u? ‖ Glad to hear   I'm fine ‖ cute ‖ Nico Nico niiii`
9. 清理前：`But it's decent ‖ the pic has it, like yanfei ‖ Lewd ‖ Pic... ‖ I meant`
   清理後：`But it's decent ‖ the pic has it, like yanfei ‖ Lewd ‖ Pic... ‖ I meant`
10. 清理前：`XʏNx 月 ɪs ʙᴀᴄᴋ ᴏɴʟɪɴᴇ!  ʏᴏᴜ ᴡᴇʀᴇ ɢᴏɴᴇ ғᴏʀ 8ᴍ 9 sᴇᴄ.. ‖ I saw ‖ that ‖ Time for cleansing ‖ Ohh`
   清理後：`ik ‖ I saw ‖ that ‖ Time for cleansing ‖ Ohh`
11. 清理前：`ALSO ‖ NOT UR SIS ‖ YES ‖ Why tho ‖ Okay`
   清理後：`ALSO ‖ NOT UR SIS ‖ YES ‖ Why tho ‖ Okay`
12. 清理前：`3 o for mikoto ‖ Still I'm kiroz ‖ jealous ? ‖ but u don't like kyrooz ‖ :(`
   清理後：`3 o for mikoto ‖ Still I'm kiroz ‖ jealous ? ‖ but u don't like kyrooz ‖ :(`
13. 清理前：`you don't have eyes to see ‖ /protecc chisaki ‖ U been admin for so long ‖ OwO you protecc'd Chisaki Hiradaira (Nagi no Asu kara). This waifu has been added to your harem. ‖ Explain how am I talking to u`
   清理後：`Wht U planning ‖ I am learning ‖ you don't have eyes to see ‖ U been admin for so long ‖ Explain how am I talking to u`
14. 清理前：`OwO you protecc'd Kirin Toudou (Gakusen Toshi Asterisk). This waifu has been added to your harem. ‖ .. ‖ fjeoejtoejrofjeorj ‖ jdsinotejie ‖ Precise kiroz precise.`
   清理後：`Again ‖ .. ‖ fjeoejtoejrofjeorj ‖ jdsinotejie ‖ Precise kiroz precise.`
15. 清理前：`It is Morning again ‖ And cycle going further ‖ Tomorrow abyss ‖ And probably pre download ‖ U-Sticker detects this as offensive text.`
   清理後：`try it ‖ It is Morning again ‖ And cycle going further ‖ Tomorrow abyss ‖ And probably pre download`
16. 清理前：`✔️ OwO you protecc'd Snake (Black Butler). This husbando has been added to your harem. ‖ Bruh what ‖ I was ‖ I lost 5 50/50 in starrail then deleted the game ‖ I closed one part of Mondstad 100% today😼😼😼`
   清理後：`Can you please bring my luck back ‖ Bruh what ‖ I was ‖ I lost 5 50/50 in starrail then deleted the game ‖ I closed one part of Mondstad 100% today😼😼😼`
17. 清理前：`Indeed as it is ‖ lol ‖ waifu ‖ Ok ‖ kay pe es`
   清理後：`Indeed as it is ‖ lol ‖ waifu ‖ Ok ‖ kay pe es`
18. 清理前：`U-Sticker detects a link. ‖ /wish ‖ U-Sticker detects a link. ‖ /pity ‖ Your Pity:  `4✦ Pity: 7 ` `5✦ Pity: 68` `Remaining Wishes: 0 Daily: Done``
   清理後：`yes ‖ congratsss ‖ No ‖ Fr ‖ Not bad`
19. 清理前：`**A qt waifu appeared!** Add them to your harem by sending **/protecc** __character name__ ‖ Call of duty better ‖ /protecc@#USER yuina ‖ /protecc@#USER yuina ‖ OwO you protecc'd Yuina Wakura (Hanasaku Iroha). This waifu has been added to your harem.`
   清理後：`which game do you play as battle royal ‖ For that left and right sounds huh ‖ Pubg.  FF..  Farlight 84 . ‖ Yah. ‖ Call of duty better`
20. 清理前：`sad ‖ I'm a random messages on the internet ‖ sad ‖ Even tho I'm not a peot i still can slay you with my tongue ‖ In bed`
   清理後：`sad ‖ I'm a random messages on the internet ‖ sad ‖ Even tho I'm not a peot i still can slay you with my tongue ‖ In bed`
21. 清理前：`Aranara quest ain't allat bruh ‖ So easy and simple ‖ Yeah ‖ Gn everyone  See you all tomorrow if i survived ‖ Gn`
   清理後：`Aranara quest ain't allat bruh ‖ So easy and simple ‖ Yeah ‖ Gn everyone  See you all tomorrow if i survived ‖ Gn`
22. 清理前：`18-19 ‖ 18 ig ‖ damn 6 years ‖ Okay so let's say 6 years ‖ I am half of yours`
   清理後：`18-19 ‖ 18 ig ‖ damn 6 years ‖ Okay so let's say 6 years ‖ I am half of yours`
23. 清理前：`later ‖ noo ‖ ok ok ill watch ‖ mama power ‖ Yaa`
   清理後：`later ‖ noo ‖ ok ok ill watch ‖ mama power ‖ Yaa`
24. 清理前：`Wanderer ‖ Coz father weapon worth 2 5 star weapon ‖ We see ‖ yeah i guess ‖ I have r5 khazuha weapon you can get one of those r`
   清理後：`Wanderer ‖ Coz father weapon worth 2 5 star weapon ‖ We see ‖ yeah i guess ‖ I have r5 khazuha weapon you can get one of those r`
25. 清理前：`/afk oh I wish I could die~ ‖ Yuki˘⁠*.⁠｡⁠*🌷 ɪs ɴᴏᴡ ᴀᴡᴀʏ! ‖ In dm ‖ Yuki˘⁠*.⁠｡⁠*🌷 ɪs ᴀғᴋ. ʀᴇᴀsᴏɴ: oh I wish I could die~  ʟᴀsᴛ sᴇᴇɴ 8ᴍ 52 sᴇᴄ. ᴀɢᴏ. ‖ Monuk29 ɪs ɴᴏᴡ ᴀᴡᴀʏ!`
   清理後：`Ikr ‖ weirdly ‖ please tell ‖ I remember proteccing her by mistake ‖ In dm`
26. 清理前：`Same ‖ Tartagila ‖ /hharem@#USER ‖ Damn ‖ When I get it, I promise`
   清理後：`Idk who is that guy ‖ Same ‖ Tartagila ‖ Damn ‖ When I get it, I promise`
27. 清理前：`Bro its an anime style game ‖ an anime * ‖ lmaoooo ‖ dark ‖ I just want wriothesleys`
   清理後：`Bro its an anime style game ‖ an anime * ‖ lmaoooo ‖ dark ‖ I just want wriothesleys`
28. 清理前：`/truth ‖ Would you ever get a tattoo? ‖ /truth ‖ What has been your biggest financial mistake? ‖ Actually I don't have any famous person who I like so my crush would be that person in my eyes so yes`
   清理後：`sjdowjsodskeodkspej ‖ Hmmm Idk ‖ Ohh kiss. ‖ Where ‖ Actually I don't have any famous person who I like so my crush would be that person in my eyes so yes`
29. 清理前：`Hmmmmmm... There was something but I don't remember ‖ Fr ‖ I need some air ‖ Back? ‖ I'll play w u next time yuki`
   清理後：`Hmmmmmm... There was something but I don't remember ‖ Fr ‖ I need some air ‖ Back? ‖ I'll play w u next time yuki`
30. 清理前：`/wish@#USER ‖ Come back tommorow to do daily pulls ‖ I luv u ‖ Welcome ‖ U cute`
   清理後：`@#USER  daa ‖ Yes ‖ I luv u ‖ Welcome ‖ U cute`

## 40 號：被濾掉最多的 30 種句子

| 次數 | 句子（前 80 字） |
|---|---|
| 10547 | '@#USER' |
| 6654 | 'U-Sticker detects a link.' |
| 5049 | 'U-Sticker detects this as offensive text.' |
| 1667 | '#USER_ID' |
| 1379 | 'Welcome to Mobile Legends Singapore!         \n——————————————————        \nName: #' |
| 795 | 'Welcome to Mobile Legends Singapore!         \n——————————————————        \nName: \u200e' |
| 409 | '@#USER @#USER' |
| 369 | '/report' |
| 171 | 'Anyone want classic up wr -3?' |
| 159 | 'Anyone want classic up wr -2?' |
| 136 | 'Anyone want classic up wr -3 epic or legend?' |
| 133 | '/rules' |
| 116 | '/stat@#USER' |
| 93 | '@#USER @#USER @#USER' |
| 92 | 'Anyone want classic up wr -1?' |
| 81 | '/rules@#USER' |
| 77 | 'Anyone want classic up wr -2 epic or legend?' |
| 59 | '#USER_ID, I have sent you a PM.' |
| 44 | '@#USER #USER_ID' |
| 42 | '#USER_ID @#USER' |
| 35 | '@#USER @#USER @#USER @#USER' |
| 29 | 'Anyone want classic up wr -2' |
| 28 | 'Message already reported.' |
| 24 | 'Anyone want classic up wr -1 epic or legend?' |
| 23 | '/report foreigner' |
| 19 | '@#USER \n\n@#USER' |
| 19 | '/me@#USER' |
| 19 | '/imo' |
| 18 | 'Anyone want classic up wr -3' |
| 15 | '@#USER @#USER @#USER @#USER @#USER' |

## 40 號：清理前後的前文（隨機 30 筆，各取最後 5 則）

1. 清理前：`your family indian ‖ Okay idw play HOK alr ‖ lf rg epic/legend mm ‖ U-Sticker detects this as offensive text. ‖ p`
   清理後：`diam la pig ‖ your family indian ‖ Okay idw play HOK alr ‖ lf rg epic/legend mm ‖ p`
2. 清理前：`Ikr cant relate ‖ I go camp everyday ‖ Im upz ‖ Wtf cb power ‖ Same bro`
   清理後：`Ikr cant relate ‖ I go camp everyday ‖ Im upz ‖ Wtf cb power ‖ Same bro`
3. 清理前：`y ‖ dont talk sm ‖ knn ‖ wkwkwkwkwk ‖ laoahpeh`
   清理後：`y ‖ dont talk sm ‖ knn ‖ wkwkwkwkwk ‖ laoahpeh`
4. 清理前：`retri gap anjg ‖ Lf mh/mg game roam here 60%+ ‖ why got ppl roam udw @#USER ‖ confirm dodger ‖ huh what`
   清理後：`retri gap anjg ‖ Lf mh/mg game roam here 60%+ ‖ why got ppl roam udw @#USER ‖ confirm dodger ‖ huh what`
5. 清理前：`@#USER like this tag ‖ Until ‖ Van tell me ‖ the one i tag u ‖ BAHAHAHAHA`
   清理後：`@#USER like this tag ‖ Until ‖ Van tell me ‖ the one i tag u ‖ BAHAHAHAHA`
6. 清理前：`Lf mh rg ‖ Mg duo 80*^ ‖ -1 mh rg mm/core ‖ @#USER ‖ Noisy`
   清理後：`Kerrect ‖ Lf mh rg ‖ Mg duo 80*^ ‖ -1 mh rg mm/core ‖ Noisy`
7. 清理前：`bro ur malay bro ‖ ramadan ‖ cmon ‖ Yalam meh ‖ Looks white`
   清理後：`bro ur malay bro ‖ ramadan ‖ cmon ‖ Yalam meh ‖ Looks white`
8. 清理前：`How ‖ this one go rank is skin on skill off ‖ AHAHAHAHAH ‖ like u ‖ 24%`
   清理後：`How ‖ this one go rank is skin on skill off ‖ AHAHAHAHAH ‖ like u ‖ 24%`
9. 清理前：`can rub my balls? ‖ since when i have 🫠😁 ‖ Ya but sat lepak bro ‖ Continue... ‖ Fk la`
   清理後：`can rub my balls? ‖ since when i have 🫠😁 ‖ Ya but sat lepak bro ‖ Continue... ‖ Fk la`
10. 清理前：`stupid dog break up w u alr ‖ siao ‖ @#USER do then send him vid ‖ too big ‖ ltr painful`
   清理後：`stupid dog break up w u alr ‖ siao ‖ @#USER do then send him vid ‖ too big ‖ ltr painful`
11. 清理前：`What this austus work with what synergy best ‖ My synergy liddat ‖ no synergy ‖ Didn't lose a single ‖ noisy`
   清理後：`What this austus work with what synergy best ‖ My synergy liddat ‖ no synergy ‖ Didn't lose a single ‖ noisy`
12. 清理前：`Wtt/wts mobile legend accounts  1) lf $300+  Super high wr account 👇  Top 4 heroes has 90 percent ^^ wr ( many matches)  -collector pharsa  -collector yuzhong  -collector yss  -collector badang -collector ling -transformers xborg -sanrio change -legend lunox -sanrio floryn  -msc claude   2) lf $200+`
   清理後：`Wtt/wts mobile legend accounts  1) lf $300+  Super high wr account 👇  Top 4 heroes has 90 percent ^^ wr ( many matches)  -collector pharsa  -collector yuzhong  -collector yss  -collector badang -collector ling -transformers xborg -sanrio change -legend lunox -sanrio floryn  -msc claude   2) lf $200+`
13. 清理前：`who flexes border ‖ 💀💀💀💀 ‖ wtf ‖ U-Sticker detects this as offensive text. ‖ adminnnnnn`
   清理後：`@#USER boy wear hoodie in his photo because he below no hoodie ‖ who flexes border ‖ 💀💀💀💀 ‖ wtf ‖ adminnnnnn`
14. 清理前：`YO ‖ RELAX ‖ CUH ‖ ??? ‖ ?`
   清理後：`YO ‖ RELAX ‖ CUH ‖ ??? ‖ ?`
15. 清理前：`mythic lf rg ‖ yalam ‖ Lf core main trio ‖ Wow gay is back ‖ im still bewildered by how u even managed to kill everything cb`
   清理後：`mythic lf rg ‖ yalam ‖ Lf core main trio ‖ Wow gay is back ‖ im still bewildered by how u even managed to kill everything cb`
16. 清理前：`Gg ‖ my Karina too pro alrd ‖ Ur screen put bronze right? Is I give you chance one ‖ Actually I MVP ‖ LOL`
   清理後：`Gg ‖ my Karina too pro alrd ‖ Ur screen put bronze right? Is I give you chance one ‖ Actually I MVP ‖ LOL`
17. 清理前：`18388272 ‖ inv ‖ -1 roamer 5m rg ex mi ‖ Lf legend rg ‖ lf any games push wr`
   清理後：`18388272 ‖ inv ‖ -1 roamer 5m rg ex mi ‖ Lf legend rg ‖ lf any games push wr`
18. 清理前：`Sam sad alr sia ‖ Which girl this time ‖ @#USER Sam angry u cheat on him ‖ Fuck you la ‖ 💀`
   清理後：`Sam sad alr sia ‖ Which girl this time ‖ @#USER Sam angry u cheat on him ‖ Fuck you la ‖ 💀`
19. 清理前：`yaa ‖ whats ur ign ‖ Lost edi the acc ‖ ah ‖ Idw say later everyone know me`
   清理後：`yaa ‖ whats ur ign ‖ Lost edi the acc ‖ ah ‖ Idw say later everyone know me`
20. 清理前：`He wants start practical soon ‖ No need theory ‖ 😞😞😞 ‖ I'm a natural ‖ U-Sticker detects this as offensive text.`
   清理後：`Can give @#USER theory also? ‖ He wants start practical soon ‖ No need theory ‖ 😞😞😞 ‖ I'm a natural`
21. 清理前：`#USER_ID wow mg alr ‖ -1 roamer mi ‖ fking finally ‖ why no tq ‖ thku boss`
   清理後：`#USER_ID wow mg alr ‖ -1 roamer mi ‖ fking finally ‖ why no tq ‖ thku boss`
22. 清理前：`-2 epic rg 90%^ ‖ U Choco all the way? ‖ Hi me too ‖ Thats my go to ‖ can lower the wr abit for me to join`
   清理後：`-2 epic rg 90%^ ‖ U Choco all the way? ‖ Hi me too ‖ Thats my go to ‖ can lower the wr abit for me to join`
23. 清理前：`send mine ‖ lf legends rg ‖ lf mythic rg ‖ -1 cls wr 90^ roam mage xp ‖ y i alw see u send when i not free to play`
   清理後：`send mine ‖ lf legends rg ‖ lf mythic rg ‖ -1 cls wr 90^ roam mage xp ‖ y i alw see u send when i not free to play`
24. 清理前：`why u alws so noisy ‖ Lf mythic Smurf rank ‖ u cn pm me i play w u ‖ SHUTUP PIG ‖ pm le`
   清理後：`why u alws so noisy ‖ Lf mythic Smurf rank ‖ u cn pm me i play w u ‖ SHUTUP PIG ‖ pm le`
25. 清理前：`i need u carry also ‖ mai anyhow ‖ come back or gone very diff ‖ HAHAHAP ‖ poke backside`
   清理後：`i need u carry also ‖ mai anyhow ‖ come back or gone very diff ‖ HAHAHAP ‖ poke backside`
26. 清理前：`U-Sticker detects this as offensive text. ‖ stop shitting cme bk ‖ LOL u rlly got issues ‖ KNN I CONTEMPLATE STEALING HIS AUNTY TEH KOR ‖ so dont start next time w me`
   清理後：`oi beef eater ‖ stop shitting cme bk ‖ LOL u rlly got issues ‖ KNN I CONTEMPLATE STEALING HIS AUNTY TEH KOR ‖ so dont start next time w me`
27. 清理前：`ask the who ‖ Welcome to Mobile Legends Singapore!          ——————————————————         Name: #SENSITIVE-INFO  Username: @#USER  User ID: #USER_ID  ——————————————————         All invite links are in the description. Enjoy your stay and have a blast!              Hit the button below and solve a captc`
   清理後：`rn ‖ ask the who ‖ hi ‖ come plei skii ‖ i lazy`
28. 清理前：`U-Sticker detects this as offensive text. ‖ U-Sticker detects this as offensive text. ‖ 😂 ‖ not bad can pay for me ‖ ?????`
   清理後：`If wan sugar daddy find @#USER ‖ Got sugar mummy ‖ 😂 ‖ not bad can pay for me ‖ ?????`
29. 清理前：`Mythic legend rg -1 girl ‖ 18388272 ‖ ni bu pa lai ‖ nga what’s ur user i think u unadd me ‖ slot mm/mage/jungle/exp wr 80% ranked. Now mythic 15*`
   清理後：`Mythic legend rg -1 girl ‖ 18388272 ‖ ni bu pa lai ‖ nga what’s ur user i think u unadd me ‖ slot mm/mage/jungle/exp wr 80% ranked. Now mythic 15*`
30. 清理前：`if it was me I ask money ‖ first ‖ I saw the police report irl edi ‖ $300 sry ‖ Anyone rank? mythic placement rn`
   清理後：`if it was me I ask money ‖ first ‖ I saw the police report irl edi ‖ $300 sry ‖ Anyone rank? mythic placement rn`
