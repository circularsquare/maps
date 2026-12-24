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

## In the game

| Id | What | Verdict |
|---|---|---|
| 1798090655 | Broke the moment a station's track direction was changed. Graphics lost 3 times, then refused (360 lines, 16 GB, Chrome 159) | New in 0.5.1: graphics loss, cause unknown |
| 1798091500 | "Help". The browser refuses the page graphics, so the game doesn't start (8 GB, Edge 159) | New in 0.5.1: graphics loss, cause unknown |
| 1798091666 | "Tried to build and it didn't move". Graphics lost 4 times, no save yet (4 GB, Chrome 126) | New in 0.5.1: graphics loss, cause unknown |
| 1798091740 (takamaru_87) | Passing track built, but one end isn't joined; joining it makes the station count as four tracks, not passing tracks (iPad, 0.5.1) | Not settled. T-7434 and T-6195 are near it, neither is the same |
| 1798079712 (thedanxx1) | A short track from a platform end bulges sideways, 18 and 31 km/h on the labels (picture). Sent 21:35 on beta 0.5.0.6, missed by the 12-23 file | T-7617, judged from the picture |
| 1798079712 (thedanxx1) | Turn trains back on a track past the terminal, so both platforms are used | Design wish. 0.5 already allows crossovers past a terminal (T-4863); T-7460 covers drawn lines turning at a bare track end |

## The graphics loss

- 3 of the 4 in-game reports from 0.5.1 have lost or refused graphics. Of the 67 before them (back to about 12-20), 1 did: 1797872062 on an 0.5 beta, 12-21. None of the 21 from 0.4.7.4 did.
- Small numbers, and a release brings new players and devices, so 0.5.1 as the cause is likely, not shown.
- New between 0.5.0.6 and 0.5.1, both on by default: the new line drawing (T-7362) and the day and night tint of the base map (6677d79d7). Neither is shown to be the cause.
- Against the line drawing: 1798091666 had no save and no trips, so few lines or none to draw.
- Undo for the line drawing: `!== "0"` to `=== "1"` in `map/linePlace.ts` (notes/T-7362.md). Adding `?places=0` to the address does it for one page.

## Wishes

Dale X: crossover past the terminal, and a named depot between or after stations (1585527249875112029). riley: merge two saves (1585512912213254237).

## Where the last look stopped

Looked at 01:39 on 12-24.

| Source | Last id | Time |
|---|---|---|
| bug-reports | 1585546300622110803 | 12-24 01:34 |
| general | 1585546196896841769 | 12-24 01:34 |
| screenshots | 1585524308946714634 | 12-24 00:07 |
| suggestions | 1585527249875112029 | 12-24 00:19 |
| In the game | 1798091740 | 12-24 00:55 |
