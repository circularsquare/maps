# The 46 held-save differences of 12-31: none is a fault

Diagnosis on 7 saves and up to 8 kept builds; outputs in artifacts/trainworld/scratch/heldsaves/ (run1, run3, run4, run5 .txt). Master's WASM of 12-31 12:50; later landings aren't covered.
No line in them stops and no rail a player laid is lost.

| Rows | Saves | Cause | What a player sees |
|---|---|---|---|
| 9 rail | Helsinki 97, 105-108, 112-114 (6.6 m); 95 (64.7 m) | T-7911 landing 6, c428247a8 | Nothing: two crossovers our own opening used to add for free are no longer added; not in the file, no line on them |
| 10 route | Helsinki Line 31: the same 8 days, 118, 121 (1) | T-8370, c20035e68 | Turns at the last platform, not 530 m past it: 537 to 492 s, the way stored in the file |
| 4 route | Helsinki 50 and 75, Lines 11 and 12 | T-8476, 1cc01d375 | 478 to 425 s, back to the file's own way |
| 2 stop count | Helsinki 118, 121 (1), Line 36: 2 to 4 | T-8252, b802a722e | Two stops only the way back makes are in the list |
| 18 route | game-day-324 | T-7193, a834b352d | Slower lines move to the outer platforms once, on opening; all 18 gain trains |
| 3 trains | 324 L150 2.29 to 2.23; Polska L63 6.99 to 6.75; Korea L51 9.92 to 9.70 | T-7193 | 2 to 3% fewer trains, same way |

**Decided (orchestrator, 12-31):** the reference takes the new state for all 46. L63 was accepted in T-7193-plan.md. L150 (-2.6%) and L51 (-2.2%) were not in that plan's comparison; accepted since the
whole networks gain (324: 253.7 to 260.6 trains an hour, Korea 556.0 to 556.7). The track lead is told and may object.

**How to pin:** after the round with T-8371 landing 1 is on master, one save per run, with main's WASM: `--lines` first, then `--rail-loss`, `--stop-count` or `--fewer-trains` (they refuse while other
failures remain). Line 31 is id 36 on day 97, else 35. For 324: 26,27,28,30,31,32,33,34,36,37,55,77,80,89,91,124,125,126. `--lines` keeps the old trains an hour, so 324's gains aren't guarded.

**Outside the 46: Polska L29 (Tarnow - Kielce) stops on opening.** Its round trip is 9.9 h; the one hour limit (T-8418, 2ed6764f7) stops it, which Anita's yes a-2026-12-30-26 covers, and the opening card
lists it. held-saves can't see it: the reference lacks lines that were stopped when it was made and ran later. Also missing: Helsinki 75 and 77 L23, New York day 1 L1.
