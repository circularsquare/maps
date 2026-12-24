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

## Wishes

Dale X: crossover past the terminal, and a named depot between or after stations (1585527249875112029). riley: merge two saves (1585512912213254237). Rai: another way to set which platform is which at big stations (1585575505938227362, picture of Manggarai).

## Where the last look stopped

Looked at 06:23 on 12-24.

| Source | Last id | Time |
|---|---|---|
| bug-reports | 1585593208639856690 | 12-24 04:41 |
| general | 1585610046631444644 | 12-24 05:48 |
| screenshots | 1585611606669140040 | 12-24 05:54 |
| suggestions | 1585527249875112029 | 12-24 00:19 |
| In the game | 1798108824 | 12-24 05:40 |
