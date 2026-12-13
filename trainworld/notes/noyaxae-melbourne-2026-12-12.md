# noyaxae's Melbourne save (Discord, 2026-12-12)

Save: `C:\Users\anita\projects\maps\artifacts\trainworld\feedback\discord\bug-reports\1581374730730999848-1-trainsworld-melbourne-sandbox-day-336.save`
(68,263 bytes, attachment `trainsworld-melbourne-sandbox-day-336.save`).

Message: bug-reports, 13:18, author Noyaxae, id 1581374730730999848
(https://discord.com/channels/@me/1569342418342387864/1581374730730999848 style link; channel id 1569342418342387864).
It replies to a message from Anita asking for a save. The save is a 0.4 sandbox that they converted to the 0.5 beta.
They say they had lines "fixed from doing the passing thing" before the update, and are comparing both releases.

## What the file is (read 12-13, T-6419 planner)

Not a 0.4 save: header level 90, TWT7 body level 15, LRS1 runs, no LOS1 or LLT1 block. It is the 0.4 game after the
published beta (96ab62b68) converted and re-saved it, so it holds the conversion's result, not its input, and a master
load converts nothing (T-6337: all 9 rail lines run, none mended, none stopped). To test a conversion fix we need the
0.4 file itself, which the 0.4 game keeps untouched.

Network: 1,587 pieces; 881 singles (203 one way, 11 pinned two-way, 667 unset), 706 doubles; no automatic turnback
crossovers stored. 598 singles have a parallel single within 30 m (player double drawn as two singles): 233 pairs both
unset (two-way), 69 pairs one set and one unset, 50 pairs set opposite ways, 24 set the same way. 107 of 193 stations
have one platform; 61 of those sit on an unset single whose twin is unset too (same-name pairs such as Ormond, McKinnon,
Bentleigh, Epping, Keon Park), and each line uses one of each pair per run. No run stop carries a one-way mark.
Read with scripts in the T-6419 planner's scratchpad (`t6419/melb.py`, `twins.py`, `bothruns.py`, `ends.py`).

## Lines described

| Line(s) | What they see | What the save shows | Task match |
|---|---|---|---|
| Eltham, Hurstbridge (terminus lines) | "re-broke with the update"; had been fixed in 0.4 | Both run on master. Eltham turns on its single at Eltham (one platform, unset single) and goes around the City Loop on one-way track at Flinders Street. Hurstbridge ends at a one-platform station on an unset single; its stored path reverses once partway; its out and back runs share 24 km of singles (126 unset). | What broke happened in the beta's conversion: T-6299, T-6332, T-6400 (landed) change that step; can't be re-checked without the 0.4 file |
| Craigieburn, Upfield | "mad about no turnbacks upon update conversion"; turning a station off and on fixed both | Both run on master. Craigieburn turns at its end on one track of the double (slot 1 both ways, one way against that track's way; no crossover stored). Upfield ends at a one-platform station on an unset single; both share the city end at Bourke St Footbridge (one platform, unset single). | T-6299 (legacy turnback where no crossover fits) and T-6400; same caveat |
| Mernda | fine | Runs; its 16 paired stations are each in one run, as built | none needed |
| Frankston | "hates me in both releases"; Caulfield double track treated as single track | Caulfield is on a double (piece 999) between parallel singles; the suburban stretch is mostly unset twin singles, so runs can share one twin both ways (T-6337: 19-39 km both ways on one track after a master load). Stored path reverses 3 times partway. | Not the conversion: the unset twins were two-way under 0.4's way rule too ("both releases"). No task (proposed in the T-6419 report) |
| Werribee | will not take both Southern Cross platforms; fixed itself on reload (not the passing) | The save's "Southern Cross" (one platform, one-way track) is served only by Hurstbridge. Werribee stops at Bourke St Footbridge, using node 1360 out and 1359 back (both one-way track). Stored path reverses once partway. Nothing left to show: fixed on reload. | none open |
| Williamstown | takes both platforms but "passes on itself somewhere" | Its stop list runs Williamstown ... Sandringham, then back to Degraves St Subway as the last stop; the stored path reverses 4 times partway on single track. | T-6283 (quickest stop order on a normal line, landed 12-13) re-orders it on the next edit; unconfirmed |
| Sandringham | listed as breaking, no detail | Sandringham is a one-platform end on an unset single, shared by the Werribee and Williamstown lines | no task |
| North Melbourne | double track read as "singletrack" | Three North Melbourne stations, each on a double (pieces 644, 1281, 1282) between parallel singles: the Caulfield shape | Same as Frankston: no task (proposed in the T-6419 report) |

## Notes
- One-way stations on one-way track (City Loop, CBD subway stations, Gowrie, Richmond x2) converted intact: every run
  that stops there arrives the track's way. weik's report (T-6419) can't be checked on this file: no line is a loop and
  no stop is marked one way (notes/T-6419-plan.md).
- T-6285, T-6304, T-6166, T-6300 do not clearly match anything they wrote.
