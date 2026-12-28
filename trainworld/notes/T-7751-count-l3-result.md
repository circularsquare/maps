# T-7751 landing 3: the count (12-28)

Counted on master 91faa1fde in tree t7751c with a temporary function, from the brief in `T-7751-count-l3.md`. No production code lands and no save was written. Scripts and raw rows: `artifacts/trainworld/scratch/t7751c/` (`rows/`, `rows4/`). The temporary code is uncommitted in the tree, marked `L3-TEMP`.

## In short

- **Part 1:** 29 lines in 7 games gain over 20 s for each crossover a stop click would lay (68 rows on 23 of the 43 saves). 27 of the 29 turn past their last stop now, mostly 26-225 m past; three of them 1 to 17 km past.
- **No save says which version it was started on.** 11 of the 29 lines are in games that were certainly started before the 0.5 beta was published (Helsinki, New York, Delhi, Sydney). The other 18 can't be told: the big player's save (14), Sao Paulo (2), Shanghai (2). So no line here is proven to come from a game started on 0.5 or later.
- **Refused:** another 75 rows on 15 saves were promised a crossover and got none. In 52 of them the spot the search counted is on track that turn's train never runs on; in 22 a crossover is laid and the line doesn't use it; 1 is a turn past the stop (traced step by step, last part; it corrects the first count's 58 and 16).
- **Three scenes on today's code:** nothing left for a stop click to lay after any of the three edits.
- **Part 2:** 2 lines, both with the same cause: the search counts on a turn before the stop, the placer has no room there and lays one somewhere else.
- **Part 3:** both Warsaw saves get two crossovers now (36.0 to 14.6 km). The other five lines still get nothing.
- **Part 4:** no line loses its route, on the 8 saves with something planned, crossovers on or off. No running line there turns past anything unbuilt, so these saves hardly test it.
- **Part 5:** the laying is at 80.5 G, so T-7970's 77 G is nearly met. The whole click is 239.6 G; two thirds of it is outside the laying.

## How it was counted

- Every rail and tram line with a route, on all 41 held saves and the two players' saves: 2,339 lines, of which 225 have no route. The middle of `check_detour_offer` on a sketch that is taken back, automatic crossovers on. No save went over 5 minutes in the count itself (longest 19 s). United Korea takes 7 minutes and `game-day-324` 4 minutes to load; I didn't count loading against the limit.
- **Automatic crossovers:** the save doesn't hold that setting (it is a display setting in the browser), so there is no column for it. No line in the table has a crossover the player took away (`xo_drops` is empty on all).
- **Version:** the header only has the save level of the build that last wrote it. 41 is 0.4.7, about 90 is the first 0.5 beta (12-11), 93 is 0.5.0.1. A game with any save under 90 was started before the beta was out. Levels 42-89 are master between the two, so those games may have been started with the new track rules all the same (Sydney is on day 3).
- **"s promised" includes 20 s for each crossover** (`XO_TIE_S`) and about a second for platform sides. Without those, the promise and the trip after laying agree within 1.5 s on the typical row.
- **Not included:** the two legs at a Terminal (`terminal_scissors`), which a stop click also lays, since `check_detour_offer` doesn't.
- Several saves are the same game on other days or the same file twice. "Lines" below counts a line once per game.

## Part 1: what a stop click would lay

| Game | Lines gaining over 20 s a crossover | Turn past the last stop now | Started before the 0.5 beta |
|---|---|---|---|
| player-big | 14 | 14 | can't be told (level 105, day 2305) |
| Helsinki | 4 | 2 | yes (level 48 on day 5) |
| New York (boblovespi) | 4 | 4 | yes (level 80 on day 489) |
| Sao Paulo | 2 | 2 | can't be told (level 90, day 925) |
| Shanghai | 2 | 2 | can't be told (level 90, day 8) |
| Sydney | 2 | 2 | yes (level 88 on day 3) |
| Delhi | 1 | 1 | yes (level 80) |
| All | 29 of 869 | 27 | 11 yes, 18 unknown |

All of these crossovers go at an end of the line, none partway. Only Helsinki Line 4 has exact stops. The two that don't turn past a stop are Helsinki Lines 4 and 36. The usual gain is 65-105 s; TX in New York gains 922 s, Yellow Line in Sao Paulo 181 s, AX 164 s. None of the seven 0.4.7 saves gets a crossover laid: their lines are the refused ones below, or have nothing to gain.

| Save | Last saved by level | Line | Running or planned | Exact stops | s now | s promised | s after | Laid | Where | Turns past its last stop now | Refused |
|---|---|---|---|---|---|---|---|---|---|---|---|
| delhi, day 244 | 80 | Line 2a | running | no | 2089 | 2049 | 2028 | 1 | end, 105 m from Loni | Loni 30 m | - |
| helsinki, day 97-106 | 82-83 | Line 36 | running | no | 639 | 638 | 617 | 1 | end, 65 m from Kadaka | no | - |
| helsinki, day 99-121 | 82-93 | Line 34 | running | no | 648 | 584 | 562 | 1 | end, 65 m from Luku | Luku 63 m | - |
| helsinki, day 105-114 | 83-88 | Line 46 | running | no | 753 | 714 | 671 | 2 | end, 65 m from Vatslaserva AÜ; end, 65 m from Vilja AÜ | Vilja AÜ 63 m; Vatslaserva AÜ 63 m | - |
| helsinki, day 106-113 | 83-88 | Line 4 | running | yes | 1273 | 1125 | 1102 | 1 | end, 264 m from Müürivahe | no | - |
| helsinki, day 114-118 | 88-90 | Line 4 | running | yes | 708 | 422 | 400 | 1 | end, 284 m from Kaubamaja | no | - |
| helsinki, day 121 | 93 | Line 4 | running | yes | 580 | 518 | 496 | 1 | end, 264 m from Müürivahe | no | - |
| helsinki, day 99 | 82 | Line 46 | planned | no | 753 | 714 | 671 | 2 | end, 65 m from Vatslaserva AÜ; end, 65 m from Vilja AÜ | Vilja AÜ 63 m; Vatslaserva AÜ 63 m | - |
| new-york-boblovespi, day 489-511 | 80-90 | TX | running | no | 4234 | 3236 | 3312 | 1 | end, 105 m from Norfolk St | Norfolk St 17346 m | Norfolk St |
| new-york-boblovespi, day 489-511 | 80-90 | SEPTA Wawa | running | no | 2886 | 2835 | 2813 | 1 | end, 213 m from Trenton | Trenton 73 m | - |
| new-york-boblovespi, day 506-511 | 87-90 | Line 2 | running | no | 395 | 337 | 316 | 1 | end, 70 m from Cromakill Creek Walk Path | Cromakill Creek Walk Path 124 m | - |
| new-york-boblovespi, day 511 | 90 | AX | running | no | 2633 | 2490 | 2469 | 1 | end, 171 m from Fulton St | Fulton St 1041 m | - |
| player-big, day 2305 | 105 | Line 18 | running | no | 1750 | 1680 | 1658 | 1 | end, 85 m from المنطقة الصناعية الاولى | المنطقة الصناعية الاولى 63 m | - |
| player-big, day 2305 | 105 | Tutankhamun's Rail | running | no | 21795 | 21732 | 21711 | 1 | end, 62 m from RS El-Minya | RS El-Minya 52 m | - |
| player-big, day 2305 | 105 | T1C Birkat El-Sab | running | no | 2459 | 2396 | 2374 | 1 | end, 92 m from RS Banha | RS Banha 52 m | - |
| player-big, day 2305 | 105 | T3E Bilbeis | running | no | 2769 | 2684 | 2663 | 1 | end, 65 m from Gamal Abd Al Naser St | Gamal Abd Al Naser St 225 m | - |
| player-big, day 2305 | 105 | T7A North Coast | running | no | 4098 | 4036 | 4014 | 1 | end, 62 m from RS Gamasa | RS Gamasa 52 m | - |
| player-big, day 2305 | 105 | T5B Kafr El-Sheikh | running | no | 2163 | 2098 | 2077 | 1 | end, 96 m from RS Tanta | RS Tanta 63 m | - |
| player-big, day 2305 | 105 | T4B Ismailiya | running | no | 7889 | 7824 | 7889 | 1 | on the line's own tracks, but no train crosses over it | قريه القطاويه 62 m | - |
| player-big, day 2305 | 105 | T7B Shubra Khit | running | no | 3596 | 3516 | 3495 | 1 | end, 65 m from Kafr Esam St | Kafr Esam St 185 m | - |
| player-big, day 2305 | 105 | T5C Sidi Salim | running | no | 2171 | 2109 | 2087 | 1 | end, 62 m from RS Borj El-Burullos | RS Borj El-Burullos 52 m | - |
| player-big, day 2305 | 105 | T2G Tala | running | no | 2979 | 2916 | 2894 | 1 | end, 72 m from RS Shibin El-Kawm | RS Shibin El-Kawm 52 m | - |
| player-big, day 2305 | 105 | Line 6 | running | no | 2391 | 2326 | 2305 | 1 | end, 65 m from Magdiel | Magdiel 63 m | - |
| player-big, day 2305 | 105 | X8 Askhelon–Be'er Sheva | running | no | 1822 | 1757 | 1736 | 1 | end, 82 m from RS Ashkelon | RS Ashkelon 63 m | - |
| player-big, day 2305 | 105 | Desert Rail | running | no | 17316 | 17255 | 17233 | 1 | end, 62 m from RS Asyut | RS Asyut 52 m | - |
| player-big, day 2305 | 105 | N6 | running | no | 1901 | 1837 | 1817 | 1 | end, 65 m from North Atlit | North Atlit 63 m | - |
| player-big, day 2305 | 105 | KSA2 Riyadh–Damman | running | no | 11028 | 10962 | 10939 | 1 | end, 102 m from RS Riyadh | RS Riyadh 52 m | - |
| sao-paulo, day 925 | 90 | Yellow Line | running | no | 1205 | 1044 | 1023 | 1 | end, 65 m from República | República 1290 m | - |
| sao-paulo, day 925 | 90 | Airport Link | running | no | 615 | 589 | 567 | 1 | end, 25 m from Gru TPS3 | Gru TPS3 26 m | - |
| shanghai-metro-reality-dalex, day 8 | 90 | 市域嘉闵线 马桥支线 | running | no | 2421 | 2375 | 2354 | 1 | end, 147 m from 马桥 | 马桥 109 m | - |
| shanghai-metro-reality-dalex, day 8 | 90 | 市域嘉闵线 马桥-博学路 | running | no | 1995 | 1949 | 1928 | 1 | end, 147 m from 马桥 | 马桥 109 m | - |
| sydney, day 3 | 88 | Line 1 | running | no | 2026 | 1981 | 1961 | 1 | end, 105 m from Macquarie Park | Macquarie Park 75 m | - |
| sydney, day 3 | 88 | Line 1a | running | no | 2457 | 2412 | 2392 | 1 | end, 105 m from Macquarie Park | Macquarie Park 75 m | - |

### Promised, and none laid

75 rows: `game-day-324` 46, Helsinki 13 (12 of them the same line), `game-day-212` 10, world-sandbox 6.

(The first two sums are by the last offer the log showed. "The refused turns, step by step" at the end goes by the first offer, and is the one to use: 52, 22 and 1.)

- **58: the search says there is a spot, the placer finds none.** `turn_has_spot` accepts a spot on any way on from the stop; the placer walks only the way the line's own trip takes. Traced on four lines (the first one in `game-day-212`, world-sandbox Lines 4 and 5, and ifh2gg37 L7 from part 3): each time the spot the search counted was on the next piece, not on the arrival piece. Why the line's own way doesn't count there I didn't trace.
- **16: a crossover fits only on another piece than promised, and it is taken back.** Helsinki Line 31 (12 rows: 429 s promised, 462 now) and four lines at Asahikawa in `game-day-324`. The promise is priced for a crossover right by the stop.
- **1:** Helsinki Line 18, a turn past the stop with no spot.
- 66 of the 75 rows turn past their last stop now, mostly by 37 to 98 m.

| Save | Last saved by level | Line | Running or planned | Exact stops | s now | s promised | s after | Laid | Where | Turns past its last stop now | Refused |
|---|---|---|---|---|---|---|---|---|---|---|---|
| game, day 212 | 41 | 美斜北線 | running | no | 4278 | 4203 | - | 0 | - | 東相内 63 m | 東相内 |
| game, day 212 | 41 | 美斜北線市内 | running | no | 1246 | 1171 | - | 0 | - | 東相内 63 m | 東相内 |
| game, day 212 | 41 | 佐呂間線 | running | no | 2841 | 2766 | - | 0 | - | 浜佐呂間 63 m | 浜佐呂間 |
| game, day 212 | 41 | 白滝芭露線 | running | no | 3945 | 3870 | - | 0 | - | 芭露 63 m | 芭露 |
| game, day 212 | 41 | 特急きたみ | running | no | 8125 | 8005 | - | 0 | - | no | 遠軽東町 to 遠軽北 |
| game, day 212 | 41 | 留帯線 | running | no | 5743 | 5668 | - | 0 | - | 留辺蘂 65 m | 留辺蘂 |
| game, day 212 | 41 | 紋別帯広特急 | running | no | 10465 | 10225 | - | 0 | - | no | 開盛 to 遠軽北; 西留辺蘂 to 留辺蘂 |
| game, day 212 | 41 | ふるさと銀河線 | running | no | 7341 | 7263 | - | 0 | - | 北見中央 80 m | 北見中央 |
| game, day 212 | 41 | 置戸留辺蘂線 | running | no | 1488 | 1413 | - | 0 | - | 留辺蘂 65 m | 留辺蘂 |
| game, day 212 | 41 | 清里線 | running | no | 4999 | 4923 | - | 0 | - | 中標津中央 63 m | 中標津中央 |
| game, day 324 | 41 | 美斜線 北見斜里間 | running | no | 4275 | 4206 | - | 0 | - | 東相内 37 m | 東相内 |
| game, day 324 | 41 | 美斜線 北見市内 | running | no | 1243 | 1174 | - | 0 | - | 東相内 37 m | 東相内 |
| game, day 324 | 41 | 佐呂間線 遠軽浜佐呂間間 | running | no | 2838 | 2766 | - | 0 | - | 浜佐呂間 37 m | 浜佐呂間 |
| game, day 324 | 41 | 旭紋・芭露線 白滝芭露間 | running | no | 3945 | 3871 | - | 0 | - | 芭露 63 m | 芭露 |
| game, day 324 | 41 | 特急キタキツネ 紋別-遠軽-北見-網走 | running | no | 8121 | 8007 | - | 0 | - | no | 遠軽東町 to 遠軽北 |
| game, day 324 | 41 | 西丸線 西興部丸瀬布間 | running | no | 3366 | 3217 | - | 0 | - | 西興部 37 m; 丸瀬布 98 m | 丸瀬布; 西興部 |
| game, day 324 | 41 | 石北本線 北見旭川間 | running | no | 6790 | 6718 | - | 0 | - | 旭川 98 m | 旭川 |
| game, day 324 | 41 | 特急大雪 旭川-留辺蘂-網走-斜里 | running | no | 11089 | 11017 | - | 0 | - | 旭川 98 m | 旭川 |
| game, day 324 | 41 | 旭紋線 旭川紋別間 | running | no | 8329 | 8255 | - | 0 | - | 旭川 98 m | fits only on another piece: taken back |
| game, day 324 | 41 | 石北本線 旭川上川間 | running | no | 2197 | 2124 | - | 0 | - | 旭川 98 m | 旭川 |
| game, day 324 | 41 | 愛別線 旭川上川間 | running | no | 2608 | 2535 | - | 0 | - | 旭川 98 m | fits only on another piece: taken back |
| game, day 324 | 41 | 留帯線 留辺蘂帯広間 | running | no | 5833 | 5766 | - | 0 | - | 帯広 37 m; 留辺蘂 37 m | 留辺蘂 |
| game, day 324 | 41 | 紋別帯広特急 | running | no | 10556 | 10324 | - | 0 | - | 帯広 37 m | 開盛 to 遠軽北; 西留辺蘂 to 留辺蘂 |
| game, day 324 | 41 | 池北線 北見帯広間 | running | no | 7341 | 7264 | - | 0 | - | 北見中央 80 m | 北見中央 |
| game, day 324 | 41 | 池北線 陸別池田間 | running | no | 3808 | 3736 | - | 0 | - | 池田 37 m | 池田 |
| game, day 324 | 41 | 留帯線 留辺蘂勝山間 | running | no | 1485 | 1414 | - | 0 | - | 留辺蘂 37 m | 留辺蘂 |
| game, day 324 | 41 | 標津線 士幌標津間 | running | no | 9462 | 9386 | - | 0 | - | 士幌 98 m | 士幌 |
| game, day 324 | 41 | 屈斜路線 北見弟子屈間 | running | no | 3797 | 3725 | - | 0 | - | 弟子屈 37 m | 弟子屈 |
| game, day 324 | 41 | 根室本線・池北線 本別浦幌間 | running | no | 3727 | 3602 | - | 0 | - | no | 池田旭町 to 池田 |
| game, day 324 | 41 | 特急阿寒 北見-津別-阿寒-釧路 | running | no | 6488 | 6413 | - | 0 | - | 北見中央 80 m | 北見中央 |
| game, day 324 | 41 | 特急くっしゃろ 北見-津別-弟子屈-中標津-標津 | running | no | 6386 | 6309 | - | 0 | - | 北見中央 80 m | 北見中央 |
| game, day 324 | 41 | 根北線 斜里標津間 | running | no | 2945 | 2795 | - | 0 | - | 斜里 98 m; 標津 37 m | 標津; 斜里 |
| game, day 324 | 41 | 釧路南北線 釧路空港接続 | running | no | 2568 | 2496 | - | 0 | - | 釧路河畔 37 m | 釧路河畔 |
| game, day 324 | 41 | 厚茶線 厚岸標茶間 | running | no | 2495 | 2417 | - | 0 | - | 標茶 98 m | 標茶 |
| game, day 324 | 41 | 根室北線 厚床納沙布間 | running | no | 3301 | 3222 | - | 0 | - | 厚床 98 m | 厚床 |
| game, day 324 | 41 | 宗谷本線 旭川-比布間 | running | no | 1543 | 1465 | - | 0 | - | 旭川 98 m | fits only on another piece: taken back |
| game, day 324 | 41 | 特急サロベツ 稚内-名寄-旭川 | running | no | 12491 | 12421 | - | 0 | - | 旭川 98 m | fits only on another piece: taken back |
| game, day 324 | 41 | 天北線 浜頓別音威子府間 | running | no | 2996 | 2925 | - | 0 | - | 音威子府 37 m | 音威子府 |
| game, day 324 | 41 | 美幸線 美深枝幸間 | running | no | 4134 | 4063 | - | 0 | - | 美深 37 m | 美深 |
| game, day 324 | 41 | 下川線 旭川愛別間 | running | no | 2065 | 1987 | - | 0 | - | 旭川 98 m | 旭川 |
| game, day 324 | 41 | 下川線 愛別下川間 | running | no | 3391 | 3313 | - | 0 | - | 下川 98 m | 下川 |
| game, day 324 | 41 | 特急しもかわ 雄武-下川-朝日-愛別-旭川 | running | no | 8296 | 8104 | - | 0 | - | 旭川 98 m | 沢木 to 興部; 旭川 |
| game, day 324 | 41 | 特急さろま 網走-佐呂間-遠軽-滝上-士別-名寄 | running | no | 12922 | 12806 | - | 0 | - | no | 士別東丘 to 士別 |
| game, day 324 | 41 | 東神楽・鷹栖線 旭川空港鷹栖間 | running | no | 2157 | 2079 | - | 0 | - | 旭川空港 98 m | 旭川空港 |
| game, day 324 | 41 | 旭川地下鉄緑が丘線 | running | no | 1586 | 1514 | - | 0 | - | 旭川緑が丘東 37 m | 旭川緑が丘東 |
| game, day 324 | 41 | 特急ぬかびら 旭川釧路間 | running | no | 12162 | 12090 | - | 0 | - | 旭川 98 m | 旭川 |
| game, day 324 | 41 | 新得線 | running | no | 2279 | 2201 | - | 0 | - | 新得 98 m | 新得 |
| game, day 324 | 41 | 豊頃線 浦幌更別間 | running | no | 5023 | 4953 | - | 0 | - | 更別 37 m | 更別 |
| game, day 324 | 41 | 特急おおぞら 札幌釧路間 | running | no | 15682 | 15612 | - | 0 | - | 札幌 63 m | 札幌 |
| game, day 324 | 41 | 特急ひろお 札幌広尾間 | running | no | 14427 | 14359 | - | 0 | - | 札幌 63 m | 札幌 |
| game, day 324 | 41 | 滝川線 滝川赤平間 | running | no | 1386 | 1307 | - | 0 | - | 滝川 98 m | 滝川 |
| game, day 324 | 41 | 歌志内線 砂川赤平間 | running | no | 1741 | 1662 | - | 0 | - | 砂川 98 m | 砂川 |
| game, day 324 | 41 | 上砂川線 砂川芦別間 | running | no | 2027 | 1948 | - | 0 | - | 砂川 98 m | 砂川 |
| game, day 324 | 41 | 夕張線 岩見沢新夕張間 | running | no | 3214 | 3139 | - | 0 | - | 新夕張 63 m | 新夕張 |
| game, day 324 | 41 | 函館本線（仮） | running | no | 3494 | 3418 | - | 0 | - | 札幌 63 m | 札幌 |
| game, day 324 | 41 | 室蘭本線 岩見沢苫小牧間 | running | no | 4052 | 3981 | - | 0 | - | 岩見沢 37 m | 岩見沢 |
| helsinki, day 97-121 | 82-93 | Line 31 | running | yes | 462 | 429 | - | 0 | - | Koidu 134 m | fits only on another piece: taken back |
| helsinki, day 97 | 82 | Line 18 | running | yes | 513 | 510 | - | 0 | - | no | Nõmme tee |
| world-sandbox, day 73 | 41 | Line 4 | running | no | 4426 | 4351 | - | 0 | - | San Nicasio 63 m | San Nicasio |
| world-sandbox, day 73 | 41 | Line 5 | running | no | 5355 | 5309 | - | 0 | - | no | Avenida de Burgos to Virgen del Cortijo |
| world-sandbox, day 73 | 41 | Line 6 | running | no | 1852 | 1717 | - | 0 | - | La Granjilla 212 m; San Fermín 37 m | San Fermín; La Granjilla |
| world-sandbox, day 73 | 41 | Line 7 | running | no | 2670 | 2555 | - | 0 | - | no | Sanchinarro to East Las Tablas |
| world-sandbox, day 73 | 41 | Line 9 | running | no | 2390 | 1705 | - | 0 | - | no | Portazgo to Fontarrón; West Palomeras Sureste to Fontarrón |
| world-sandbox, day 73 | 41 | Line 10 | running | no | 2809 | 2659 | - | 0 | - | Las Tablas 98 m; Coslada 37 m | Coslada; Las Tablas |

## Part 2: the promise against the result

Two lines are over 20 s slower than promised, both at a turn at the last stop. Everywhere else the two agree.

| Line | s now | s promised | s after | What differs |
|---|---|---|---|---|
| New York TX | 4,234 | 3,236 | 3,312 | The turn at Norfolk St. Promised before the stop, on a 108 m piece with 1.2 m free (needs 19.6). The placer refuses it, and a second search lays one past the stop: trains run 1.7 km out and back there (40 s, plus the turn). That second promise was 3,331, so it was kept. |
| player-big T4B Ismailiya | 7,889 | 7,824 | 7,889 | The turn at the first stop (node 1573). Promised before the stop, on a 64 m piece with no room at all (needs 28.0). The placer lays it 410 m into the next piece (1791), which the line runs on both ways, but the trip doesn't cross over it. The trip is the same as before and the crossover stays. |

- TX is the same as the 52 refusals: the spot is on track the trip never runs on. T4B is the same as the 22: laid on the trip's own way, and not used.
- T4B is the case of a crossover nobody needs: laid, not used by the line, not taken away.
- The example in `T-8078-plan.md` section 4 (462 promised, 516 real) is a test scene, not a save. I didn't run it. Same shape, so perhaps the same cause.

## Part 3: cases by name

| Line | Offered now | Which question says no |
|---|---|---|
| Warsaw line 4 ("Line 1", Rembertow to Warsaw East), days 357 and 378 | 2 crossovers, one at each end: 1,527 to 724 s, 36.0 to 14.6 km | None. Under the 20.0 km the trial thought possible. |
| C19 L19 | nothing | Room for a crossover ending at a joint (`join_room`, node 509): the single joins one track of the double one way only, and 18.4 m of the 19.6 is there. It counts the 23 m piece alone, though the double runs on. |
| C19 L42 | nothing | No lane change is tried at stop 1254: trains stand there on the track that runs the other way, and `build_cands` starts none from such a track. With room for it, it would still be short: 17.6 of 19.6 m. |
| S29 L29 (Tarnow - Kielce) | nothing | `join_room` at node 1152, just past Debica Wschodnia: 15.0 of 28.0 m, the platform takes the rest. The other joint it needs has 358 m. |
| ifh2gg37 L7 | 1 promised (5,472 to 3,772 s), refused at Adisutjipto | The placer: 13.5 m of 16.5 on the arrival piece. The search said yes for a spot on the next piece. |
| world-sandbox Line 4 (id 3) | nothing for its detour (28.0 km where 16.3 would do, South Los Molinos to Urbanizacion "la Princesa"). For the turn at San Nicasio 1 promised (4,426 to 4,351 s), refused | Detour: the shorter way turns back at junction 44, where the two tracks it uses both come in from the same side. That is no stop between these two, and the search lays no turnback away from a stop (T-7961). This is from the joints, not from a print in the search. San Nicasio: the placer, 13.5 of 19.6 m; the search counted a spot on the next piece. |

- Landing 2's tight fit cured none of the four from T-7960.
- "With room ignored" (`any_room`, what names a refusal to the player) finds nothing either for C19 L19, C19 L42 and S29 L29. For C19 L19 and S29 L29 that is because `build_joins` doesn't look at that switch; for C19 L42 the first question isn't about room. So these three get no reason at all.
- `assert_price` is test-only code and isn't in the game's build, so this count can't meet it and nothing had to be skipped. I didn't run it. What is known is in T-8021: Sao Paulo, taking any of 10 stops off line 17 (1,150.53 against 1,151.74 s), and Warsaw line 5 (2,174.1 against 2,178.7 s).

## Part 4: lines that Construct would stop

Construct all, on a fresh load each time, once with automatic crossovers on (the default; the save doesn't say) and once off. The result was the same both ways.

| Save | Pieces / stations planned | Running rail lines | Lost their route, on | off |
|---|---|---|---|---|
| United Korea, day 1737 | 567 / 15 | 159 | 0 | 0 |
| Helsinki, day 121 (1) | 11 / 4 | 56 | 0 | 0 |
| Sydney, day 3 | 11 / 4 | 2 | 0 | 0 |
| Seoul, day 26 | 6 / 0 | 2 | 0 | 0 |
| New York (boblovespi), day 506 | 4 / 0 | 85 | 0 | 0 |
| Helsinki, day 50 | 2 / 0 | 14 | 0 | 0 |
| Helsinki, day 99 | 2 / 0 | 38 | 0 | 0 |
| Helsinki, day 105 | 1 / 0 | 40 | 0 | 0 |

Everything was constructed each time, and no line was refused. `waited_ends` names no running line whose turn passes an unbuilt station or single track, on any of the 8. So nothing here was constructed across a turn: the zero says the case is rare in saves we hold, and nothing about what happens when it does come up. The other 35 saves have nothing planned.

## Part 5: T-7970, the five clicks on master

`count.mjs`, Boston day 1287, G = billions of WASM instructions.

| Click | Laying | Whole click | Searches with crossovers | `existing_cycle` calls |
|---|---|---|---|---|
| 60:5515:1:0 | 80.5 | 239.6 | 11 | 6 |
| 60:5515:0:3 | 31.7 | 139.8 | 10 | 5 |
| 50:4991 | 48.0 | 59.2 | 11 | 17 |
| 52:12481 | 32.1 | 85.1 | 9 | 11 |
| 245:4961 | 35.1 | 99.1 | 5 | 9 |

The laying was 83.3 and 33.6 G after landing 1; the goal is about 77. The three largest parts of the rest:

| Part | 60:5515:1:0 (159.1 G outside the laying) | 60:5515:0:3 (108.1 G) |
|---|---|---|
| Choosing between the possible runs (`pick_best_runs`) | 71.4 (69.8 in 3 searches with crossovers) | 35.1 (33.6 in 3) |
| Choosing the stop's platform (`stop_pick`) | 43.6 (33.5 in 4 searches with crossovers) | 43.6 (same) |
| One search with crossovers in `commit_line_in`, outside the laying | 24.4 | 11.9 |

Of the 80.5 G of laying, 51.7 is its 3 searches with crossovers.

## The refused turns, step by step

Every piece on every way on from `arrival_start`, up to 450 m, for the first turn each of the 75 rows was promised, plus T4B and TX. Raw: `steps/<save>.jsonl` in the scratch folder; `own.mjs` sums them, `show.mjs <save> <line id>` prints one. Tried on `game-day-212` line 6 first: the same start, 13.5 m free of 19.6 and spot on piece 125 as the earlier trace.

| Reason | Rows | What happens |
|---|---|---|
| 1. The turn's own train is on one track of the piece with the spot, or on neither | 52 | None laid. |
| 2. It runs on both, and the walk still stops | 0 | |
| 3. The walk gets to the search's spot, and there is no room | 0 | |
| 4a. The placer's walk finds a spot on the trip's own way and lays it, and the line doesn't use it | 22 | Taken back. 12 are Helsinki Line 31; 10 are lines in `game-day-324`, nine at stop 493 and one at stop 599. |
| 4b. A turn past the stop | 1 | Helsinki day 97 Line 18: 108.7 m free of 32.5 and still no spot. I didn't trace which later test says no. |

**The 52.**

- In 50 the train comes in from one piece and goes out onto another, straight from the piece at the stop. In 74 of the 75 rows the promise itself is on the piece at the stop, where 2 to 21 m are left behind the platform. `any_steps` pairs the two tracks onto a third way that this train doesn't take, and the search's spot is there. `game-day-212` line 6: in over 129, out over 130, spot on 125.
- In the other 2 the train does run on both tracks of another piece, `PastJunction` gets there, and that piece has no room: world-sandbox Line 4 (piece 159, 0 m free, then a station 102 m on) and `game-day-324` line 101 (piece 2560, 1 m free, 636 m on). So the placer is right there too.
- **The whole trip is the wrong thing to ask.** In 8 of the 50 (`game-day-212` 23, 33; `game-day-324` 23, 33, 51, 91, 92; world-sandbox Line 7) the line turns at that stop on its way between two branches. The trip as a whole runs on both tracks of both branches, so "is it on the trip" says yes to a spot there. But each turn comes in over one branch and leaves over the other, so no crossover there helps. The test has to be about the pieces just before and just after this turn. `on_trip` asks the whole trip; in these 8 it leaves two or three targets for each track, so `connected_pair` returns none, which is the right answer by luck.
- `turn_step_clear` dropped no target at the step where the walk stopped, in any of the 75 rows.

**The 22, and T4B.** The placer lays it on the trip's own way, and the route afterwards is the same as before. For `game-day-324` six of the ten were counted as "no spot" before: the first crossover is laid and unused, the search offers another, that is laid beyond it, and the last offer runs out of room.

- In 18 of the 22 a single track that is there already joins in on the way from the spot back to the stop (`turn_step_clear` says no at that step). `pair_on`, which both the placer and `any_steps` use first, doesn't ask that. The walk that decides whether a train may turn there (`stub_walk`) does. That is by reading, and only one of the two tracks is stopped in the steps I looked at, so it may not be the whole cause.
- At stop 493 there are already four crossovers in a row on the way out (pieces 4615 to 4624), and at stop 599 as many. I didn't look at where they come from.
- The other 4 (`game-day-324` lines 28, 31, 77, 80) have no such single. Not traced.

**T4B** (stop 1573):

- `PastJunction` took the placer to piece 1791; `Throat` and `PastMerge` return none at node 1559, 4 m past the platform, where three ends meet.
- The line runs on past 1485 over 1791 and 1792, out on one track and back on the other. So the crossover is on its own track; what I wrote before, "where the line never runs", was wrong. No train crosses over it.
- Perhaps why (by reading, not tested): the placer counts its 450 m from the platform's end (4 + 410 = 414 m), and `stub_walk` from the crossover to the stop itself (410 + 64 = 474 m), which it refuses over 450 m past a fork.

**TX** (stop 1322, all five saves): reason 1. In over 841, out over 1271; the search's spot is on 1737, by way of 1735, where the line never runs.

**For the plan:** asking about this turn's own way in and out settles the 52 and TX. It does nothing for the 22 and T4B, where the train is on both tracks.

## Three scenes on today's code

Laid with the player's tools in a temporary test (`l3_scene_a` to `_c`, taken out again; kept as `scenes-with-l3-tests.rs` in the scratch folder; b and c are West - Mid - East, auto crossovers on, no Terminals), constructed, then the edit, then constructed again. Seconds are a round trip.

| Scene | s before the edit | s after it, constructed | Promised | Laid by a stop click | Metres past the last stop |
|---|---|---|---|---|---|
| a. Last stop on single track, a second track added beside it (`single_loop`, 6 km) | 603.0 | 603.0 | 0 | 0 | 0 |
| b. Last stop at the end of a double, the double drawn 2 km on | 483.7 | 483.7 | 0 | 0 | 0 |
| c. Last station moved 220 m along the double, away from the line | 473.0 | 482.9 | 0 | 0 | 0 |

- **a:** East keeps its one platform when the track is added, and the train goes on turning on its own track.
- **b, c:** the line got its crossover just before East when it was made, and still turns over it. In c that is now 225 m from the platform (5 m before); the 9.9 s are the longer way, and a nearer crossover isn't offered.
- **c was first tried the other way**, 350 m back towards Mid. The game doesn't take a station past the crossover: it stopped 4 m on (2,700 to 2,696 m), the line at 472.8 s and nothing to lay.
- The same row between the drawing and Construct is no different: nothing to lay in any.

## Why T4B keeps its crossover

`spares` is right: the line neither uses the crossover (single 7967) nor waits for it. `lay_used` puts it back because laying again gives the same crossover, or in the detour offer's case can't lay with none at all.

| | Print |
|---|---|
| `line_crossovers` | [2499, 2746, 2751, 2758, 2772]: not 7967, and no entry of the stored path runs over it |
| `waits_for` | empty (`waited_ends` none) |
| `singles`, `specs` in `lay_used` | 1 and 1 |
| `spares` | [7967] |
| Round trip with it | 7,888.651691 s |
| Round trip without it | 7,888.652908 s, 0.0012 s more |

Two ways in, both on a sketch, with the line's stops as they are. The numbers above are the same in both:

- **A line edit (`lay_edit`):** `lay_used` takes the crossover off and calls `lay_line` again. That searches from the start, gets the same promise (7,824.0 s) and lays 7967 again. `spares` isn't empty the second time either, so the first laying goes back. `lay_edit` leaves [7967].
- **The detour offer (what the count copies):** the second time `sketch_pending` answers false, because there is no crossover left to sketch the line over. The first laying goes back. No player gets this one: `check_detour_offer` offers only what saves over 1 s.

So a click that edits this line would leave the crossover. By reading, nothing later in that edit takes it off: `run_line_turnbacks_core` cleans up only the crossovers the line had before (`old_xos`). I didn't run a real click with a changed stop.

**Why it is laid at all** (by reading, with the two round trips above): `lay_input` keeps a laid crossover when the trip gets over 0.001 s quicker (`must_save`). Cutting piece 1791 in three changes the sum by 0.0012 s, though the trains run the same way.
