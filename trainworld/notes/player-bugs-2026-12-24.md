# Bug reports after 0.5.1 went live (12-23 22:50)

Continues `player-bugs-2026-12-23.md`. Times are local. Verdicts mean the same as there. Causes were read from the code; nothing was run.

## Discord

| Player | What | Ids | Verdict |
|---|---|---|---|
| BlackSyX | "latest update make save game broken?", then the map goes white while the panels still work (big Indonesia save, Opera, 3.3 GB) | 1585517269641863310, 1585521518958481493, 1585522099898810522, 1585521794935296022 | New in 0.5.1, probably the graphics loss below. The save itself opened |
| tengen | The save update card runs off the screen at 120% UI size, buttons included | 1585546250231488545, 1585546300622110803 | New for 0.4 players. Cause by reading: `.confirmation` in `ui/style.css` is capped at the window's height, then scaled up by the UI size |
| J | Intercity lines stopped earning after going from 0.4 to 0.5; riders the same. Chart: daily income falls to about a tenth at one date, expenses steady | 1585535804074233920, 1585535863193083915, 1585535939650789479, 1585535981166264413, 1585536044617703494, 1585536092004941835, 1585543816172142653, 1585543852150890619 | Looks new in 0.5, cause unknown. J also turned inter-city trips off and on. Guess to check: the new fare limit (T-6532), only if J's fares were very high. May explain J's points drop in the 12-23 file |
| Demi | After updating to 0.5 none of the commuter lines make a profit (10 lines, all negative) | 1585524308946714634 | Same as J's, or not: not settled |
| myworld3, Amberley | Unsure whether to pick "Redraw all"; what "do not take up space" means | 1585546035453890590, 1585546196896841769 | Not a bug: the card's wording is unclear to two players. myworld3's card also lists 1 stopped line, "Island" |
| riley | Copying lines doesn't work for large networks | 1585512694121758761 | Not settled: no detail. T-7623 is bus lines only |
| thejmfc | All bus lines that made a profit "have suddenly gone deep red" | 1585567529269600451 | Not settled: version not said, probably 0.5.1. No cause found |
| tengen | From 0.4.7 to 0.5.1: about 1% fewer riders, 10M less profit, 14M fewer points | 1585576435635191839 | Not a bug report. T-7634 only if the save is in Finland or Russia |
| HWTra | Opening the Paris save in 0.5.1 made a level crossing at Chatelet that wasn't there; +5:28 delay in the picture. Single track onto a double looks fixed there | 1585578643503980645 | Not settled: probably from converting old stations, not checked. The fix is T-7401 |
| myworld3 | How to join an old station's passing tracks to new extra tracks (picture) | 1585552816519381002 | A question. Near T-7631 and T-7434 |
| myworld3 | One line can't turn back; another on the same track can | 1585549068057182219, 1585549104996425850 | Not settled. Nearest is T-7497 |
| tengen | Can trains use crossovers past their terminal? | 1585549663086313575 | A question, asked by three players now with thedanxx1 and Dale X |
| mnemosynova, Amberley | What redrawing legacy stations does | 1585554112454332518, 1585568685270114337 | Not a bug: four players now unsure about the card's wording. natteru explained it |
| kabayanagi/S. | Riders and profit don't change any more, after deleting and rebuilding track and stations and changing routes (video, phone, Tokyo, 4 lines). In the video the game is paused, a train is added, trips calculate in about 2 seconds, then riders are 146 as before and profit is back to the same figure | 1585593208639856690 | Not settled: version not said. Riders today can't move while paused, so the video doesn't show the fault by itself. T-7606 is the nearest |
| Rai, Dale X | One line using two platforms at a station: expected in this update, not found | 1585585479615783064, 1585587572443451560 | A question. With 1798104458, two players want to pick several platforms |
| Baltin | After the update profit fell to a third and riders by 25%, in a world of 200+ hours | 1585645323576016957, 1585645417360527371, 1585645474465980467, 1585646223279525924 | Not settled. No task fits for sure; T-7630 only if their inter-city trips got turned off. Fourth player whose income fell, with J, Demi and thejmfc |
| NewModelArmy | "Another broken region border", in Turkmenistan: part of the north is drawn light with ragged straight edges (picture). A wide gray diagonal band crosses the same picture | 1585644921417629808 | No task fits the border; T-5059 collects border fixes. The band looks like T-5907 |
| Dale X | Built a turnback track past the terminal, and the alert still says to build one (picture: line 1 turns past Xinzhuang, at most 15 trains an hour; two tail tracks, the line drawn on one). Since then "everyone on the train won't get off after arriving" | 1585666673426571407, 1585674679715102764 | T-7671. Not checked in the code or on a save; version not said |
| Amberley | After converting the save, city metro lines earn less and the Singapore to Batam lines "are now all gone" as earners | 1585676377837797457, 1585677329412268187, 1585677547839033536, 1585678106314809345 | Anita has answered in the channel: city commutes got shorter, trips abroad are to be retuned. T-7630 not ruled out |
| Baltin | Where the income fell: mainly Lausanne and nearby Swiss and French cities | 1585664946971345049 | Adds to the row above. T-7634 is about Finland and Russia only |
| Amberley | What do more platforms do in this update? | 1585677785140170774 | A question, as Rai's and Dale X's |
| HWTra | The Luxembourg save after converting: three lines take very long detours (RE70, a line L, RB65: 171.7 km for 17 stops) and S2 runs on past its terminal. HWTra thinks single track on a branch is behind it (6 pictures) | 1585695425115988202, 1585696743180345364, 1585696855046750311, 1585698234821779588, 1585699782184280097 | T-7558 (old lines with long detours); S2 may be T-7506 or T-7497. Not in 0.5.1.1. A real save with four cases. |
| weik! | City metros "got nerfed pretty hard", then "profit change seems minimal"; Batam lines still do fine | 1585689557494403083, 1585690291510321174, 1585687714194395251 | As Amberley's row. One of the two finds Batam fine |
| mnemosynova | At a shared terminal each of two lines takes one platform, so neither has both directions (picture) | 1585696589337333952, 1585696627937648773, 1585696864400056463, 1585696949074399375 | A question, near the wish for several platforms a line |
| nikobe_12 | Some trains of a line turning back halfway | 1585690471395762319 | A question. T-5456 (line variants) |

## In the game

| Id | What | Verdict |
|---|---|---|
| 1798090655 | Broke the moment a station's track direction was changed. Graphics lost 3 times, then refused (360 lines, 16 GB, Chrome 159) | New in 0.5.1: graphics loss, cause unknown |
| 1798091500 | "Help". The browser refuses the page graphics, so the game doesn't start (8 GB, Edge 159) | New in 0.5.1: graphics loss, cause unknown |
| 1798091666 | "Tried to build and it didn't move". Graphics lost 4 times, no save yet (4 GB, Chrome 126) | New in 0.5.1: graphics loss, cause unknown |
| 1798091740 (takamaru_87) | Passing track built, but one end isn't joined; joining it makes the station count as four tracks, not passing tracks (iPad, 0.5.1) | Not settled. T-7434 and T-6195 are near it, neither is the same |
| 1798079712 (thedanxx1) | A short track from a platform end bulges sideways, 18 and 31 km/h on the labels (picture). Sent 21:35 on beta 0.5.0.6, missed by the 12-23 file | T-7617, judged from the picture |
| 1798079712 (thedanxx1) | Turn trains back on a track past the terminal, so both platforms are used | Design wish. 0.5 already allows crossovers past a terminal (T-4863); T-7460 covers drawn lines turning at a bare track end |
| 1798101244 (Satria M.) | "Chrome keeps crashing when doing a new train track" | T-7628 |
| 1798101009 | "Version 0.5 barely works" (picture: graphics message) | T-7628 |
| 1798099453 | The graphics message comes up again and again, so the game can't start; changing settings doesn't help (picture) | T-7628 |
| 1798095069 | "Gaan" (dismay), nothing else | T-7628. Its page error in `map/realSnap.ts` (`nearestDrawn`) is probably from the lost map |
| 1798101613 | iPhone runs out of memory loading a 76 line Osaka game | Out of memory. T-7599 is the nearest, but this is at load |
| 1798098835 | Crashes often now, loads slower; some lines stopped for want of a turnback and the player can't tell how to fix them (Safari on a Mac, 4,868 stations, 294 lines) | Crash: out of memory is likely, not shown. Stopped lines: T-7506, T-7497 |
| 1798094486 | On an upright phone, drawing track shows no advanced settings; sideways it does (picture) | T-6368: by reading, on a narrow screen they open from the speed button ("160") |
| 1798095414 | Re-laying track and doubling a single are harder than before | A complaint about 0.5, no detail. T-7434 is near |
| 1798097103 | Trains that add or drop cars at a stop partway | Design wish |
| 1798108502 | Lines on the map stop being visible soon after just clicking around (0.5.1, Edge 159, Intel UHD, 16 GB, 79 lines, open 4 min; graphics not lost) | New in 0.5.1, cause unknown. Guess: the new line drawing (T-7362); a short read of its texture code found no fault. Hidden by a setting or key isn't ruled out |
| 1798103564 | Stutters with many lines, and often errors on a phone | T-7628: graphics refused at the start (Chrome 159, 4 GB, 11 saves) |
| 1798104419 (twdiscordjp) | Let trains wait to be passed on the shared middle track of a 3-track station | Design wish. Passing tracks, near T-7193 |
| 1798104458 (twdiscordjp) | Pick several platforms manually at a terminal with a turnback track | Design wish, as Rai's |
| 1798103248 (Pau) | Place new homes or a hospital to see how many riders a station would get | Design wish |
| 1798108824 (natsuii) | How to make a branch line (0.4.7.4) | A question |
| 1798119781 | Track and lines keep vanishing suddenly (0.5.1, Brave, 16 GB, 4 lines, open 8 min; graphics not lost) | T-7650, second player. Track goes too, which a clicked line fading the others doesn't explain |
| 1798117644 | The map's graphics message; "mainly happens when I set the platforms a line stops at" (picture: editing stops) | T-7628 |
| 1798119411 | "aaa" | T-7628 |
| 1798118861 | The top speed shown while laying track differs from the one after it is built | Probably T-7617: its notes say the labels are read off another curve than the track |
| 1798113797 (mizuho_kokuzou) | On a line shaped like a racket (a stem with a loop, 16 stops), the stops chosen only work partway and it doesn't run well (3 pictures, Fukuoka tram). The timetable lists the stops to the seventh | Not settled, no task fits. May be only how the timetable splits the two ways |
| 1798119653 (mondevel) | Departure boards at stations. "Absolutely love this game" | Design wish, praise |
| 1798116488 | Sell trains no longer used | Design wish |
| 1798115800 (bzhc) | Groups of lines, shown separately on the map and schematic | Design wish. Line groups exist; showing one group alone may be the new part |
| 1798115594 | Stops and departure times set for each train (beta 0.5.0.6) | Design wish |
| 1798122381 | Out of memory on opening the save; "crashes right away very often since the update" (0.5.1, Safari 27.2, Tokyo, 4,868 stations, 294 lines) | Same save size as 1798098835, so probably the same player; that one is now shown as out of memory too. T-7630 offers to open without intercity trips; T-7599 (master) only makes the failure cleaner. T-5382 is the long-term one |
| 1798120031 (naonao) | A placed station's box doesn't draw; selecting the station fills it black, with a torn white triangle (2 pictures, 0.5.1, Android, Chrome 159, PowerVR D-Series graphics) | T-7670, in 0.5.1.1: likely the cause, not tried on such a phone |
| 1798121235 | Built track's top speed changes: laid at 120 km/h, it becomes 119 | Probably T-7617. Same graphics card as 1798118861, may be the same player |
| 1798120143 | Wants the old stations as a choice: "it got complicated and boring" | Design wish, a complaint about 0.5 |
| 1798127386 (rasyo-mon) | Passing got harder: a train that should wait on the side track takes the main one, so the faster train goes through on the side track (3 pictures, Shinkansen, 4 tracks; Android, 302 lines). The page also died once while playing, and one copy of a save is kept aside as unreadable | T-7193 is near, but that is about both lines stopping. Not settled. When the copy went bad, and in which version, isn't in the report; the game itself was open and synced |
| 1798128301 | The map lags on zooming and dragging each time blueprints are placed (0.5.1, Chrome, 116 lines, three cities; one save failed to open once, the game was open at the time) | T-6946 is the nearest |
| 1798128385 (eaglelord) | "Please remove", with a picture of Vancouver: dark angular areas over the sea | Probably T-5907, on master, not in 0.5.1.1 |
| 1797775221 (tsubaki) | Follow-up to a beta report from 12-20: "fixed in v5.1, thanks for fix" | Done |

## The graphics loss

- 3 of the 4 in-game reports from 0.5.1 have lost or refused graphics. Of the 67 before them (back to about 12-20), 1 did: 1797872062 on an 0.5 beta, 12-21. None of the 21 from 0.4.7.4 did.
- Small numbers, and a release brings new players and devices, so 0.5.1 as the cause is likely, not shown.
- New between 0.5.0.6 and 0.5.1, both on by default: the new line drawing (T-7362) and the day and night tint of the base map (6677d79d7). Neither is shown to be the cause.
- Against the line drawing: 1798091666 had no save and no trips, so few lines or none to draw.
- Undo for the line drawing: `!== "0"` to `=== "1"` in `map/linePlace.ts` (notes/T-7362.md). Adding `?places=0` to the address does it for one page.

Four more by 03:47, all 0.5.1 (T-7628). All are refused graphics after a loss.

| Id | Device | Lost / restored | Doing what |
|---|---|---|---|
| 1798101244 | Chrome 159, 8 GB, 975x627 | 6 / 3 | Drawing track, 114 lines, open 22 min. An earlier loss came back |
| 1798101009 | Android phone, Chrome 159, 4 GB, 970x1128 | 3 / 0 | First trip calculation, open 2 min, 123 lines, 1 worker, 1.6 GB used of 3 |
| 1798099453 | Android phone, Chrome 159, 8 GB, 720x804 | 3 / 0 | First trip calculation, open 2 min, 267 lines, 5 workers, 2 GB used. Every time |
| 1798095069 | Chrome 158, 4 GB, 1028x590, kind not known | 3 / 0 | 4 lines, open 14 min, trips done |

- Two are the first known phones, and both lost graphics about 2 minutes in, during the first trip calculation of a big save.
  Memory running short is a guess that fits those two. It doesn't fit 1798095069, with 4 lines.
- 7 of the 13 in-game reports from 0.5.1 are graphics losses.

One more by 06:23: 1798103564, on a phone by its text. In all, 8 of the 18 in-game reports from 0.5.1.

Two more by 08:46, both 0.5.1. In all, 10 of the 26 in-game reports from 0.5.1, plus BlackSyX on Discord.

| Id | Device | Lost / restored | Doing what |
|---|---|---|---|
| 1798117644 | Windows, Chrome 159 as an app, 8 GB, 1421x939 | 3 / 0 | Editing a line's stops while trips calculated, 239 lines, 6 workers, open 7 min |
| 1798119411 | Chrome 159, 16 GB, 1603x926 | 6 / 3 | 260 lines, open 7 min. A shader failed to compile with an empty message 40 s before the report, by its page error |

- Setting stops or platforms comes up three times: 1798117644 says so, 1798090655 changed a station's track direction, and BlackSyX's
  white map shows Pick platforms on. T-7599 (huge saves crash when stops are set) may be the same moment.

None new by 11:46: still 10, now of 33 in-game reports from 0.5.1.

## Wishes

Dale X: crossover past the terminal, and a named depot between or after stations (1585527249875112029). riley: merge two saves (1585512912213254237). Rai: another way to set which platform is which at big stations (1585575505938227362, picture of Manggarai).

## Where the last look stopped

Looked at 11:46 on 12-24.

| Source | Last id | Time |
|---|---|---|
| bug-reports | 1585699782184280097 | 12-24 11:44 |
| general | 1585695921914777772 | 12-24 11:29 |
| screenshots | 1585698984188706978 | 12-24 11:41 |
| suggestions | 1585628525224787971 | 12-24 07:01 |
| In the game | 1798128385 | 12-24 11:06 |

## Second look, 15:31 (11:46 to 15:31)

Hotfix 0.5.1.1 (build my1szh8z) went live about 13:15 to 13:20 local (18:15 to 18:20 UTC). No names here; ids only. Discord gives no version.
8 in-game reports: 3 from 0.5.1.1, 5 from 0.5.1 (two of those written after the hotfix). The same hours on 12-23: none in the game.
Discord: 56 messages (13 the day before), 1 of them a new bug report.

### In the game, 0.5.1.1

| Id | What | Verdict |
|---|---|---|
| 1798140188 | Lines show after loading, then vanish on any click or when building (picture: stops and trains drawn, no lines, Traffic colouring on). Chrome 159, Intel Iris Xe, 8 GB, 4 lines, graphics not lost, no page error | T-7650, **not fixed by 0.5.1.1** (its plainer drawing shipped). Third player. The report has no map line (T-7665 isn't in 0.5.1.1). Cause still unknown |
| 1798137745 | Saving the line map as a picture: the map's graphics go, then it crashes (16 GB; page open 3 min, still loading) | New. By reading, unsure: `picture()` in `diagram/view.ts` draws up to 120 million pixels (`PICTURE_MAX_AREA`, about 480 MB) |
| 1798141644 (player of 1797775221) | Turning trains now use one platform, also with "any platform" chosen | Not a bug: 0.5's change (turn over real crossovers, one platform by default, two with the Terminal upgrade) |

### In the game, 0.5.1

| Id | What | Verdict |
|---|---|---|
| 1798142854 | Bus routes that differ by direction, with their own stop lists | Design wish |
| 1798137901 | Very slow response when changing which platform boards or alights, on a big save (563 lines, 17 workers) | Edit speed. T-7639 is the nearest (stops, not platforms) |
| 1798136285 | Changing a platform by hand: the graphics go and the game crashes (Edge, 8 GB, 13:18) | T-7628, lighter settings in 0.5.1.1 |
| 1798136152 | Since the update far fewer riders and less income; so much memory it can't be played (iPhone, still loading) | Income: T-7693, no bug. Memory: T-5382 is the long-term one |
| 1798132095 | "please fix this bug" (picture: Hong Kong, two selected lines drawn thick and straight from stop to stop, dashed links, some names doubled) | Not settled: no detail |

### Discord

| What | Ids | Verdict |
|---|---|---|
| The schematic doesn't show some detours that the map does; a missing switch on track from before 0.5 (pictures) | 1585726302558883840 | Near T-7681 and T-7558. Not checked whether the schematic should draw them |
| Lines that earned now lose, mostly intercity, riders unchanged; a second player's rural Swiss lines lost riders | 1585734047026385008, 1585735366399229994, 1585748167583072298 | Anita answered in the channel: a 15 minute car penalty at zone borders was removed, and she will tune car speed. Not fixed |
| "why does it look like a spider built a spiderweb on my network there are so many lines?" | 1585708776906952797 | A question, unanswered, no picture: not settled |
| How to bring a beta save to the normal game | 1585725479522926673, 1585725494693863516 | A question, unanswered |
| Why metro dwell is 25 s | 1585739292674629645, 1585740075541594253 | A question |
| The build panel covers the map; let it dock in the side panel or be dragged | 1585744170805362840 | Design wish (suggestions) |
| Trolleybuses; faster intercity, car capacities, light metro, signalling levels, merging train and intercity | 1585703997182840913, 1585725906020732939 to 1585754757614796813 | Design wishes and discussion |

### The three older ones with no task

| Id | Verdict |
|---|---|
| 1798101613 (iPhone, out of memory while playing; the save had opened (notes/T-7717.md), 500 stations, 76 lines, Osaka) | Not fixed in 0.5.1.1 or master. It dies 36 s in, in the trips calculation on 1 worker, so fewer workers can't help. The "big for a phone" warning starts at 1,600 stations. `oomRetry` reopens a game in a slot; a file that isn't one may get nothing lighter (by reading, unsure) |
| 1798127386 (train waits on the main track; 4 tracks, Shizuoka) | No task for sure. The pictures show both lines on the two outer tracks and none on the middle two. T-7193 covers only two lines that both stop. `outer_plat_ops` (`track/passing.rs`) sets this when passing tracks enter service; whether it failed here can't be told without the save |
| 1798128301 (map lags on pan and zoom with blueprints placed; 116 lines) | Not found. T-6946 is the nearest, but it was traced without blueprints. T-6936 to T-6938 (tool panning) are done |

### Where this look stopped

Looked at 15:31 on 12-24.

| Source | Last id | Time |
|---|---|---|
| bug-reports | 1585726302558883840 | 12-24 13:30 |
| general | 1585754757614796813 | 12-24 15:23 |
| screenshots | 1585741636313288816 | 12-24 14:31 |
| suggestions | 1585744170805362840 | 12-24 14:41 |
| In the game | 1798142854 | 12-24 15:07 |

## Third look, 17:23 (15:31 to 17:23)

7 in-game reports, all from 0.5.1.1, by 3 players (5 are one player's). Discord: 23 messages; one player's 7 in bug-reports hold 5 faults.
Causes were read from the code and pictures; nothing was run. No names here; ids only. Discord gives no version.

None in this window: lines vanishing (T-7650), lost graphics, out of memory, a line suddenly losing money (T-7640), a refused waypoint (T-7727).
Lost graphics from 0.5.1.1 so far: 1 of 10 in-game reports, 1798137745 (saving the line map as a picture; T-7716, on master).

### In the game, 0.5.1.1

| Id | What | Verdict |
|---|---|---|
| 1798150300 | Four tracks as blueprints, laid as two up then two down (New York style): a new local line says "No route near Changzhong Road", then "near W Yanchang Rd", so it can't run (4 pictures, Shanghai, 86 lines). The player says building four tracks gives up, down, up, down | Not settled, no task fits for sure. The stops do go in (13, 22 and 23 of them) and the line is broken, so it isn't the refusal T-7726 took out, and T-7726 wouldn't make it run. Whether the drawn track really joins there can't be told from the pictures |
| 1798146556 | Changing which platform side boards or alights takes 2.3 to 3.6 s a click (their own profile) | Edit speed, no task. Same complaint as 1798137901, which had a like-sized save (563 lines) and is no longer in the inbox; probably the same player |
| 1798147307 | New line about 3 s, Construct 3.7 to 5 s, a line's color about 1.9 s | Edit speed, no task. Master has two landings 0.5.1.1 lacks that may help part (3737fc986, cc993f3ce); not measured |
| 1798148803 | Changing a blueprint's level takes 3.4 to 5 s; cost quotes queue in the same worker | Edit speed, no task |
| 1798149558 | Moving the map while laying track: each batch of terrain that arrives prices the whole network twice; 9 batches took 16 s | Edit speed, no task. True by reading, on master too: `ensureBlocks` (`workers/clockGround.ts`) calls `blueprint_cost` before and after, and each call walks every track and station (`net/costs.rs` `tally`) |
| 1798148399 | Zoomed out, moving the mouse stutters: 11 moves over 0.5 s in a 9.5 s recording, worst 0.85 s | T-6946 is the nearest, but it is about panning, on a smaller save. Finding what is under the pointer is the cost, by their profile; not checked |
| 1798149245 | "Do the developers think a terminal has only one platform?" (in Japanese; picture of Omiya, 173 lines, 3 broken lines in the alert) | Not a bug: 0.5's change, as 1798141644. Second player in the game to complain; the 3 broken lines aren't mentioned |

The five speed reports are one save: a China network of 572 to 574 lines, 17 workers, Firefox 163, an old AMD card. The timings are the player's own,
from the Firefox profiler. The names of functions in them exist; only the terrain one was followed through the code.

### Discord

| What | Ids | Verdict |
|---|---|---|
| A station with two-way track can't be reached: "Unreachable stop" at Coney Island, where 3 + 3 one-way tracks from West 8th Street meet two-way track at the platforms (picture; the player attached the save) | 1585781106605564137, 1585784217147539597 | Not settled. T-7134 (a platform on a two-way track serves one way) is near, not the same. May share a cause with 1798150300: both are wide track with chosen directions. The save was not downloaded |
| A line ending at a station other lines run through goes on past it, here two stations further, to turn (picture, Coney Island) | 1585778466278604830, 1585778511476433107 | Probably T-7497 or T-7506, as HWTra's S2: no room for a crossover at the last station. Not checked on the save |
| Trains and headways stay at 0 after the player clears what stopped the line; they must be set again (picture) | 1585778745485037669 | By the rule: a line gets the room there is and the panel holds what runs (wiki, line capacity), so the old numbers aren't kept. No task. A design question |
| "Junction near Coney Island-Stillwell Avenue is full" doesn't say where (picture) | 1585778367364468818 | No task. The hover names the station only; a broken line's alert has a go-to button |
| The schematic's choice of regions is gone (picture: the button is missing) | 1585784642299236432 | Probably not a bug: the button only shows with stations in two zones or more, and it is still in the code. Not checked how many zones the save has |
| An island station can't be placed over a station: "No room to spread out tracks here." (picture, San Francisco) | 1585759850246438952, 1585761523698245695, 1585761717584003286 | Not settled. Anita asked back in the channel; the player thinks there is enough track at the ends |
| Rural Swiss lines earn less, intercity more | 1585768624776286310 | As 1585735366399229994. T-7693, no bug |
| "Why did my money multiply by 100x" | 1585763327529848872, 1585763431997509663 | Settled by the player: the game was left running |
| Does an express lose riders because its wait is counted on its own trains only? | 1585759689608794236 | A question, unanswered |
| Bring back double click to split track, now P | 1585760338723479683 | Design wish. T-5541 took it out on purpose |

### Where this look stopped

Looked at 17:23 on 12-24.

| Source | Last id | Time |
|---|---|---|
| bug-reports | 1585784642299236432 | 12-24 17:22 |
| general | 1585773740187451464 | 12-24 16:38 |
| screenshots | 1585741636313288816 | 12-24 14:31 |
| suggestions | 1585760338723479683 | 12-24 15:45 |
| In the game | 1798150300 | 12-24 17:13 |

## Fourth look, 19:18 (17:23 to 19:18)

Anita asked about players who can't "download game graphics". 4 in-game reports, all from 0.5.1.1, by 3 players. Discord: 21 messages from players.
Causes were read from the code, the server's failure counts and older messages; nothing was run. No names here; ids only.

### "Game graphics being unable to download"

| Id | What | Verdict |
|---|---|---|
| 1585804752044691549 | "the game stopped working on my laptop due to game graphics being unable to download after the last two releases"; 1.8k stations; new games load, older and smaller ones don't | Lost map graphics (T-7628), nearly sure: the same player wrote on 12-21 "Mine is not loading after the update (tried on several browsers)" and "it is map's graphics that stopped working" (1584612216743796757, 1584625769865416867), on the day 0.5.0.5 was the newest. So T-7382 (0.5.0.6) didn't fix it |
| 1585785851206697135 | Asks what the map's graphics message means | T-7628, refused graphics. The wording is 0.5.1.1's. Says on 12-23 the laptop has 3 GB for the game and 2 cores; which device showed the message isn't said |

- No text in the game speaks of downloading graphics. The nearest are "The map's graphics stopped working in this browser..." and "The game's files did not finish downloading..."
- Since 0.5.1: 12 in-game reports (11 from 0.5.1, 1 from 0.5.1.1) and 3 on Discord (with BlackSyX), so at most 15 players.
- Failure counts (`GET /trainworld/stats`, 12-21 to 12-24 19:15). A page that fails again counts again, so these are not players.

| Version | Plays | Graphics lost or refused: computer, phone | Computer, per 1,000 plays | The game's files didn't download at the start |
|---|---|---|---|---|
| 0.5.0.5 | 4,375 | 58, 8 | 13.3 | 6 |
| 0.5.0.6 | 2,729 | 10, 5 | 3.7 | 2 |
| 0.5.1 | 9,794 | 150, 25 | 15.3 | 17 |
| 0.5.1.1 | 1,889 | 16, 2 | 8.5 | 4 |

- 0.5.0.5 was as bad as 0.5.1, so 0.5.1's new line drawing isn't needed for it. 0.4.7.4 doesn't send counts. T-7628's goal is 4 per 1,000.
- The live page, its scripts, both WebAssembly files, the stylesheet, the map style and the map tile address all answered 200 at 19:15. Failed downloads are few and didn't rise.
- 16 "worker N: its code could not be downloaded" on 0.5.1, all computers: probably pages open while 0.5.1.1 was published. Not checked.
- **The gap, by reading, on 0.5.1.1 and master alike**: after a loss a phone goes back to 1 worker, and after two it opens the game without trips. A computer only
  loses the logo and antialiasing, unless it already runs 1 worker (`coresPicked` in demandClientCores.ts, `lightEnough` in oomRetry.ts). A laptop whose saved game kills the graphics
  does the same work again each time. New games working fits this. That the work is what kills them is a guess: the counts file "calculating" under "game".
- **General fix, not filed**: a lost map takes the same steps down as running out of memory (`retryPlan`: fewer workers, no intercity trips, less detail, no trips), on every device.
  T-7628-plan2.md has it as "Next update"; it was left out. Small: the steps exist.

#### What the in-game reports' system info says (added 19:46)

Every report since 0.5.0.5 (111) was read again with its data, and the 834 older ones (from 10-28) for the same players' cards and for how common this was before.
11 of them are about lost graphics by their data (the table has a 12th, below), plus 1798137745 by its words (saving a picture, T-7716; left out below). 1798095069 is no longer in the inbox; its row is from the tables above.
"Others" are the reports without a loss, one per player and device.

| Id | Version | Browser | Card | Memory | Map canvas | Lines | Workers | Open | Lost / back | What it was doing |
|---|---|---|---|---|---|---|---|---|---|---|
| 1797872062 | 0.5.0.5 | Chrome 150, Mac | Intel Iris 6100 | 8 GB | 1722x1280 | 345 | 2 | 22 min | 5 / 2 | Trips finished; lost about 12 min before the report |
| 1798090655 | 0.5.1 | Chrome 159 | AMD Radeon 15E7 * | 16 GB | 1308x940 | 360 | 6 | 3 min | 3 / 0 | Calculating again after a change to a station's track direction |
| 1798091666 | 0.5.1 | Chrome 126 | ? | 4 GB | 1920x920 | none | 2 | 4 min | 4 / 0 | No save, no trips yet; lost as they started to build |
| 1798095069 | 0.5.1 | Chrome 158 | ? | 4 GB | 1028x590 | 4 | ? | 14 min | 3 / 0 | Trips finished; probably laying track |
| 1798099453 | 0.5.1 | Chrome 159, phone | Mali-G68 * | 8 GB | 720x804 | 267 | 5 | 2 min | 3 / 0 | First calculation |
| 1798101009 | 0.5.1 | Chrome 159, phone | ? | 4 GB | 970x1128 | 123 | 1 | 2 min | 3 / 0 | First calculation |
| 1798101244 | 0.5.1 | Chrome 159 | ? | 8 GB | 975x627 | 114 | 2 | 22 min | 6 / 3 | Calculating again after laying track |
| 1798117644 | 0.5.1 | Chrome 159, Windows | AMD Radeon 15E7 * | 8 GB | 1421x939 | 239 | 6 | 7 min | 3 / 0 | Calculating again after a change to a line's stops |
| 1798119411 | 0.5.1 | Chrome 159 | ? | 16 GB | 1603x926 | 260 | 3 | 7 min | 6 / 3 | Trips finished; lost within seconds of a change |
| 1798091500 | 0.5.1 | Edge 159 | ? | 8 GB | none | ? | ? | 0 min | - | Refused at the start, from an earlier page's loss |
| 1798103564 | 0.5.1 | Chrome 159, phone by its text | ? | 4 GB | none | ? | ? | 1 min | - | The same |
| 1798136285 | 0.5.1 | Edge 159 | ? | 8 GB | none | ? | ? | 2 min | - | The same; the text says: after changing a platform |

\* From an older report by the same account with the same memory, so probably the same device. No report has the driver version, the pixel ratio, the station count or the page's memory;
the system is read from the card's name.

**What stands out**
- **Memory**: 10 of 12 have 4 or 8 GB, against 12 of the 40 others on 0.5 whose browser says. None of the 13 with 32 GB lost it. Unlikely to be chance (p 0.002).
- **Version**: 10 of the 36 inbox reports from 0.5.1 have a loss, 0 of 78 from 0.4.7.4, 2 of 186 from the 0.5 betas. Older reports carry the same data, so the rise is real.
  The failure counts disagree on 0.5.0.5, which they put level with 0.5.1.
- **Save size**: 7 of the 9 with a known moment have 114 to 360 lines, against 15 of 44 others with 100 or more. Probably real (p 0.03). The two small ones both have 4 GB.
- **Browser**: all are Chrome or Edge, none of 17 others on Firefox or Safari (p 0.03). Partly how it is seen: iPhones kill the whole tab instead.

**What could be chance**
- **Card**: known for 4 of 12, and all 4 share the computer's or phone's memory: Intel, ARM, and twice the same AMD chip (15E7, laptop chips). That chip is 4 of the 187 Windows players whose chip we know.
  A lead, from two reports. No other card family repeats.
- **Window**: not bigger than the others' (middle 1.3 million pixels against 1.5).

**The open guess isn't settled.** 5 of the 9 were calculating trips, but so were 13 of 27 others with 100 or more lines. 4 of the 9 weren't, so calculating can't be the only cause.
A big network is drawn and calculated at the same time, so those can't be told apart. The two small ones rule out a big network as the only cause. What fits all 9 is graphics running short on a
device with little memory, or a big save. No report measures graphics memory, so that is still a guess.

**For T-7759's plan**
- Supported: stepping down on computers too, by save, and plain drawing at once.
- Not supported: "none of T-7628's seven reports shows" drawing as the cause. 1797872062 and 1798119411 had finished their trips, with 345 and 260 lines. Fewer cores and no trips may not help those.
- So drawing at pixel ratio 1 is worth adding to the plain drawing after a loss, not leaving for later. It cuts every canvas, on screens above 1 only. How many of these had such a screen isn't known.

**The Discord player** (1585804752044691549): 1797872062 is probably theirs. It came at 11:54 on 12-21, between their two Discord messages (11:43 and 12:37), with the same error, every suggested fix tried, and a network
just rebuilt. No name or station count confirms it. It gives the message ("Maps graphics topped working in this browser", their typing), the browser and the Mac above. Trips were finished. It says nothing about 12-24.

**One more field**: the card's name in the line kept from a loss. 0.5.1.1 names the card only if the same page had graphics before, so a page refused at the start still says nothing (3 of the 12).
Master's kept line already has memory, cores, pixel ratio and the tool, but not the card. The plan's section 4 adds whether trips were being calculated again.

### In the game, 0.5.1.1

| Id | What | Verdict |
|---|---|---|
| 1798151770 | Built and planned rails don't show; ferries and bus lines do (Turkish; Istanbul, Opera 142, Intel UHD, 39 lines, graphics not lost; in the picture stations and trains are drawn, no track) | T-7650, fourth player; second on 0.5.1.1. Fix on master, not proven |
| 1798157074 | Since moving to 0.5 the Mettmann/Viersen region doesn't load: no trips, nobody waiting, empty buses, its name never in the top bar (438 lines, 8 GB, 3 workers, open 22 min) | Not settled, no task. The report shows no failed city; one worker was 184 s into a calculation |
| 1798151281 | Station previews take seconds on a big network; cost quotes hold up the same worker (577 lines; the player of the five speed reports above) | Edit speed, no task. Same cause as 1798148803 and 1798149558 |
| 1798152127 | Six ideas for speed, from reading the source; same player | Suggestions, not measured |

### Discord

| What | Ids | Verdict |
|---|---|---|
| A line between Eixo and Aveiro (Portugal) goes the long way, 100+ km, though all is rebuilt and can turn (picture) | 1585799175000428756, 1585799249956966462, 1585797735792251011 | Near T-7558. Not settled |
| A rebuilt terminal still says unreachable | 1585796851745955862 | Second player with 1585781106605564137. Not settled |
| Edited lines take the built track and ignore blueprints | 1585797179430146171, 1585805342552625335 | By the rule; Anita answered. The player calls it a tip, not a bug |
| Got the Luxembourg lines working; one only ran after removing and adding all its stops, and some schedules went to zero | 1585793463906074637 | Schedules: as 1585778745485037669, second player. The stuck line: not settled |
| Make everyone leave the train at the terminal | 1585806917975146559 | A wish; the same player's fault is T-7671 |
| Does schedule spacing count in the trip figures? | 1585806890913374233 | A question, unanswered |
| What the map tile cache is | 1585786134288404591 | A question; Anita answered |
| Open Weizhou island (Beihai, China; picture: outside the playable area) | 1585788567349760000 | A wish |
| Trams should turn tighter than 60 ft, to 50 ft or less | 1585798552410394754 | A wish |
| Commuter trains and the share of riders in thinly settled regions | 1585808828455325756 to 1585809717379465357 | Discussion |

### Where this look stopped

Looked at 19:18 on 12-24.

| Source | Last id | Time |
|---|---|---|
| bug-reports | 1585805342552625335 | 12-24 18:44 |
| general | 1585809717379465357 | 12-24 19:01 |
| screenshots | 1585809855132733643 | 12-24 19:02 |
| suggestions | 1585798552410394754 | 12-24 18:17 |
| In the game | 1798157074 | 12-24 19:04 |

## Fifth look, 21:45 (19:18 to 21:40)

2 in-game reports, both from 0.5.1.1, by 2 players. Discord: 14 messages from players. Found with `requests.py fetch`, then read whole by id.
Causes were read from the code, the notes and the pictures; nothing was run. No names here; ids only. Discord gives no version.
None in this window: lines vanishing, lost graphics, out of memory, slow edits, money falling, missing trips.

### In the game, 0.5.1.1

| Id | What | Verdict |
|---|---|---|
| 1798161855 | 0.4 saves don't convert completely, and it isn't clear why one station converts and a similar one doesn't (Japanese; 494 lines) | A complaint about 0.5's conversion, no place named. T-7506 and T-7554 are the open conversion tasks; neither explains the choice to a player |
| 1798165866 | Thanks for the update; wants to choose which train uses which platform (Japanese; 338 lines) | A wish that Pick platforms and Exact stops partly cover; the player may not have found them |

### Discord

| What | Ids | Verdict |
|---|---|---|
| The Eixo to Aveiro detour (1585799175000428756) goes on. The tracks to the platforms were one way; fixing that made the next station work, but the third one still sends the line the long way (picture: north to the coast and back). Single track, stations rebuilt | 1585841515069182126, 1585842441704046594, 1585843453655523529, 1585844183732723754 | Not settled. T-7681 (names a detour and offers to shorten it) is planned, not built. T-7618, on master, may help: 0.5.1.1's route search stops at a limit, and on one save that gave 105 km where 50 was possible. T-7764 is a second candidate |
| The same player: stations are dots on the laptop and dots with arrows on the desktop, so is the save broken by using two devices? (photo) | 1585846038252486798, 1585848104677019719 | Not a bug: Pick platforms is remembered per browser (`platformButtons`, `game/ui.ts`). Another player answered so |
| The red "Unusable converging one-way track" badge where every track looks usable (picture: Boston, two tracks each way beside Boylston, crossovers on both pairs) | 1585837567801298994 | Not settled. The arrows in the picture agree on both sides. By the rule (`node_unusable`, `track/compile.rs`) some track there has no way through; tracks are joined by place, never by direction (`net/conns.rs`), which is T-7736 (open): the same two up, two down layout. A false badge isn't ruled out |
| After forcing two platforms at a terminal, a round trip counts as the whole trip, the line's length doubled and trains come rarely, even with turnback tracks | 1585815945169866855, 1585816008462041209, 1585816270920753276 | Known: group A in two-way-stations-2026-12-24.md. T-7766 (open) says why one platform is used and to build a terminal |
| Luxembourg network, now reaching Metz and Switzerland (3 pictures) | 1585842328088617071 | Shows it off, no fault |

### People since 0.5.1.1 (13:20 to 21:40)

10 players at most in the game (16 reports, all from 0.5.1.1). Discord doesn't say the version, so its people are counted by time.

| Complaint | People | Who | Task |
|---|---|---|---|
| Long waits adding stops or waypoints | 0 | One player with about 575 lines waits 2 to 5 s on other edits: platform sides, new line, Construct, levels, station previews (7 reports) | T-7735, T-7618, T-7639 on master are about stops and waypoints, not these |
| Detours | 2 | 1585799175000428756; 1585726302558883840. A third player's line runs two stations past its last stop to turn (1585778466278604830) | T-7681, T-7558; T-7769 for the third. All open |
| Lost map graphics | 3 | 1585804752044691549, 1585785851206697135 (asks what the message means); 1798137745, on saving the schematic as a picture | T-7759 and T-7716 on master; T-7765 being built |
| Schedules or train counts dropping | 2 | 1585778745485037669 (after clearing what stopped the line), 1585793463906074637 (after taking all stops off and putting them back). Neither says it happened with no edit | T-7739, open; it covers the first, maybe not the second |
| Missing trips in an area | 1 | 1798157074, Mettmann: the district is in no region since 0.5 | T-7774, open: the rebuild is for the next update |

For comparison: lines vanishing, 2 (1798140188, 1798151770; T-7650 on master, not proven). One platform at a terminal, 3 (1798141644, 1798149245, 1585815945169866855; T-7766).

**Proposed tasks: none.** To add to open ones: the Boston picture to T-7736, the Eixo line to T-7681 as a case to try, the second schedule case to T-7739.

### Where this look stopped

Looked at 21:45 on 12-24.

| Source | Last id | Time |
|---|---|---|
| bug-reports | 1585849242684100722 | 12-24 21:38 |
| general | 1585841311959875596 | 12-24 21:07 |
| screenshots | 1585842328088617071 | 12-24 21:11 |
| suggestions | 1585798552410394754 | 12-24 18:17 |
| In the game | 1798165866 | 12-24 21:31 |

## Sixth look, 12-25 20:45

Discord reports since the fifth look, matched to TASKS, ARCHIVE, `changelog/next.json` (0.5.2, not live) and these notes. Read only; nothing run.
In-game reports not looked at. javer's messages were handled separately. No version is given by any player.
Save and pictures' source ids below; the save is in `artifacts/trainworld/scratch/orchestrator/reports-2026-12-25/` (not opened).

**Fixed in 0.5.2 already: none found.**

### Open task covers it, or is near

| Report | Id | Task | Adds |
|---|---|---|---|
| Single platform station is fine, a bypass one breaks (see new 4) | 1586039416109928615 | T-7134 or T-7434, near only | - |
| Blueprint segments "less willing" to change height in a multiple pick (tengen) | 1586143058641027263 | T-7806, near only, not settled: no detail | "did anything change regarding selecting multiple sections and then changing the height?" |
| Parallel tracks: a station can't be expanded or the alignment bends at it, since 0.5 (김민석) | 1586134138644336732, 1586135677148594366 | T-7619 (P4) for the bend, near only; the rest is a wish to split quad from parallel | "either the station cannot be expanded or the track alignment becomes distorted at the station" |

### New, proposed

| # | P | Title | Context | Goal | Ids |
|---|---|---|---|---|---|
| 1 | P2 | Points stay blank, saying calculating trips | One player, "no matter how long I wait" (New York, 136 lines; trips and profit show). Points are a dash from a load until the first whole calculation (`game/points.ts` `scoreSettled`). Which of its conditions never holds is unknown. | Points appear once trips are calculated | 1585987799491027014 |
| 2 | P2 | One bus stop adds minutes to a long bus line | 20 km line: 22 min with no stop, 26 with one. See "The bus stop" below. Likely the written rule, so a change is Anita's call. | A stop costs about its stand and braking time | 1586123671695786127 |
| 3 | P2 | Bypass station on single track breaks a running line | fanassymic: only with a bypass, only with trains running. Save is from 22:04 on 12-24, before they named the bypass, so it may not hold the case. | Adding the station leaves the line running | 1586039153613602880, 1586039416109928615, save 1585855694140219402 |
| 4 | P3 | Single track says 1/1 trains an hour at Sinnae | Seoul line 6 end, Bonghwasan to Sinnae (pictures). The stretch looks short for that limit; its full length isn't shown, so it may be right. | The limit is right for the stretch, or the fault is fixed | 1585931586791018577 |
| 5 | P3 | Ferry-only schematic drops transfer stations | 김민석. The schematic leaves out a station when every line stopping there is hidden (`docs/ui-diagram.md` "Mode buttons"); where a ferry meets it at a port, that may lose the transfer. Not checked. | Stations where shown ferries meet stay drawn | 1586167698503635091, picture 1586167501631524926 |
| 6 | P3 | Schematic city choice ignores blueprint stations | ttcm: blueprint lines draw on the schematic, but the choice lists only built stations (`ui/DiagramButton.tsx` `listedCities`) and stops. Explains 1585784642299236432 (third look), probably. | Every city drawn on the schematic can be chosen | 1586176374450954323, 1586176465144123467, 1586176589568282796 |
| 7 | P3 | Staggered pair counts as a station passed | Boston, Coolidge Corner: the line panel offers "1 station passed" for the other half; automatic stops aren't accepted and it asks for two one-way stops (pictures). | A staggered pair is one stop for a line both ways | 1586159164327985172, 1586159248356937830, 1586159295236677776 |
| 8 | P3 | Island station over a double leaves four tracks | tengen: the inner lines can't be deleted one by one (picture: San Francisco, Castro, blueprint). T-5430 allowed this for added station tracks. Intended or not isn't known. | The station takes the existing tracks, or the spare ones can be deleted | 1585959547212664923 |
| 9 | P3 | A hover keeps the old language | 눅눅한밀크티: after a language change, a tooltip (probably the single track one) doesn't update. | Hovers follow the language at once | 1585931714239275050 |

### The bus stop (arithmetic from `docs/track-and-service.md` "Run", not run)

- A stop itself costs 28 s (`streets::BUS_STOP_S`).
- Road class is set per hop: first and last 2 km local, next 8 km each end main roads, the middle highway.
- 20 km in one hop: 4 km local, 16 km main. In two hops: 8 km local, 12 km main.
- Open country, bus speeds 37 local and 75 main: 4 km more local is about 3.3 min, plus 28 s, about 3.8 min. The player saw 4.

### Not settled, no task

| Report | Id | Why |
|---|---|---|
| Tram line issue; less service on the other lines on that track helps (Future SF27 Glazer) | 1585967391916167249, 1586040355353264360, 1586040494025085050 | Only a video, not watched. May be track capacity |
| Bus riders down since 0.5, France to Luxembourg; train riders up (HWTra) | 1586142800079102034 | Not shown to be a fault: riders may have moved to the train. Cross-border figures changed (12-24 rows, T-7693), and Anita said on 12-25 that EU trips abroad are high and will be retuned |

### Wishes and questions

| What | Id |
|---|---|
| Ferry ports have no names on the schematic (김민석 calls it a bug). Stops of ferry and bus lines are unnamed by Anita's 11-17 rule | 1586166664221692037 |
| Car trips far too cheap in Portugal (tolls). No open task found; see T-270 (closed) | 1586151710014054565, 1586151065324101769 |
| Industrial areas treated as homes in "quite a few towns"; no place named | 1586129536792141835 |
| ttcm's two pictures with no fault named ("I appreciate the new feature") | 1586156999446368450, 1586160415849586851 |

### Where this look stopped

Looked at 20:45 on 12-25. Newest read: bug-reports 1586176589568282796, general 1586189980261159135, screenshots 1586170087893631016, suggestions 1586165323072020651.
