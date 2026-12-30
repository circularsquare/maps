# Fewer trains at line ends in rebuilt real networks (2026-12-30)

Plan: `T-8486-plan.md`. Scripts and outputs: `artifacts/trainworld/scratch/trains28/`. M = measured, R = read in the code, G = guess.

## 1. The commit (M)
`realsave` on the shipped cities' own inputs, high demand:

| Build | Mexico City trains | Tokyo trains | Terminal ends on two platforms | Pieces, Mexico City |
|---|---|---|---|---|
| shipped (12-29 16:02) | 232 | 2,346 | 28 of 28, 259 of 260 | 149 |
| 124c8e4e9, the commit before | 232 | 2,346 | 28 of 28, 259 of 260 | 149 |
| 35a29a950 (T-7911, 12-29 18:48) | 169 | 1,693 | 0 of 28, 0 of 260 | 149 |
| world data's build of today | 169 | 1,693 | 0 of 28, 0 of 260 | 121 |

So 35a29a950 does all of it. The fewer pieces come later, from c428247a8 (G: from its subject; between the two builds I only read) and cost no trains: 28
crossovers fewer, one at each of the 28 ends, because an end on one platform needs one leg of the X. `fit_trains` works as meant: it cuts to what the
ends can turn. T-8370 and T-8373 have no part in it.

## 2. The mechanism
- R: before, an automatic end at a Terminal used its own platform and the one paired with it. Since 35a29a950 it uses only the platforms in its list
  (`RunStop::lit`), its own alone where the list is empty.
- R: `pick_free_platforms` fills the list, only for ends `EditFrom::gave_end` calls new. That needs `EditFrom::turned`, which a player's edit gets from
  `edit_from`. `realsave` lays its lines with `wasm/mend.rs#cycle_line`, whose `Laid::default()` leaves it None, so no end is new.
- R: the save is written at the new level, so `light_old_ends` doesn't mend it on opening. M: it opens with one platform per end.
- R: T-7911's landing 3 note says tests that count on two platforms "click A first". That fixture change (`tests.rs#lit_line`) sits around `cycle_line` itself,
  so no test saw it.

**Ginza line, both ends (M).** Two platform tracks, a Terminal, no other line, before and after. Before: both platforms listed. After: one.
A turn holds its places max(standing + 60 s, 240 s) / platforms (`upgrades::pooled_turn_s`, rule E7):

| | One turn every | Most an hour | 90% (`fit_trains`) | Whole trains on a 3,664 s round trip | An hour |
|---|---|---|---|---|---|
| two platforms | 120 s | 30 | 27 | 27.5 -> 27 | 26.5 |
| one platform | 240 s | 15 | 13.5 | 13.7 -> 13 | 12.8 |

The first figure, 12.6, is the same line with the round trip the pipeline reports. Mexico City line 2 (4,791 s): 18.0 -> 17 trains, 12.8 an hour. Its
shipped 18.8 was below 27, so nothing cut it. That is why busy lines all stop near 13.

## 3. Wrong, or was the old figure too generous?
Wrong. E30 lets trains use any listed platform at a Terminal, and the rules' top part gives a new end its platforms. T-7911 set out to give players more
than 15 an hour, and for lines laid by hand it kept 26.7. Real lines: Ginza runs 28 (the brief's figure), and two-platform ends at about 30 an hour are ordinary
(the note at `POOLED_TURN_MIN_S` uses Toronto).

## 4. Who is hit
Opened on a build from before (`held-saves/wasm-f920e6e4…`, 12-29 13:33; its commit isn't identified, but it lacks T-7911's functions) and on master of 16:31 (M):

| | Running lines | Fewer trains an hour | Lost a Terminal platform |
|---|---|---|---|
| player-typical | 50 | 0 | 0 |
| player-big | 335 | 0 | 0 |
| all 63 city saves in data/packs/real | 2,234 | 0 | 0 |

The 63 saves are all at level 129, so they were built before the fault, those of 12-30 04:10 included. Any city built since is hit.

Lines laid by hand with automatic crossovers (`byhand.mjs`, peak trains an hour, before -> now) (M):

| Case | |
|---|---|
| Terminals then line; line then Terminals; third stop clicked on | 26.7 -> 26.7 |
| built and running, then Terminals | 18.4 -> 18.4 |
| two lines on one track, each | 13.4 -> 13.4 |
| copied line's original; pasted track and line | 26.7 -> 26.7 |
| running line, its track deleted and laid again | 26.7 -> 26.7 |
| **stops clicked first, the gap in the track closed after** | **26.7 -> 15.0** |
| no Terminals | 15.0 -> 15.0 |

The gap case is a player fault of the same kind: `relay_broken` lays the line with `turned` None (R). How often players do this: not known.

Other callers (R): a copied line and a paste carry their lists with them. A real start is an ordinary save opening. Starts from other kinds of save go through the same
load. The remaining `Laid::default()` callers lay lines that have a way and a list already, or repair on opening, where `light_old_ends` follows.

Released: no. v0.5.2.1 is 56ff0943c (12-27) and holds neither 35a29a950 nor c428247a8 (`git merge-base`).

## 5. The fix
A line without a way has turned back nowhere, so its ends are new when it is laid. In `cycle_line` and `relay_broken`; steps in the plan.
Before the next update: yes.

TRIAL

## For whoever builds next
Two agent trees built into one target folder: cargo takes their crates for one and goes by file times, so the second build hands back the first tree's
program, or its save level. My first build of 35a29a950 was a copy of the one before it, found by its hash. Touch `src`, `build.rs` and `save-levels` first.
