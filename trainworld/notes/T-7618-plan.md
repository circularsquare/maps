# T-7618 plan: adding a station doesn't stop a running line

Cause proved on 12-23 on Connor's own save, with the 0.5.1 track module (tree r051) run in node. Scripts and outputs:
`artifacts/trainworld/scratch/orchestrator/orch15/connor7618/`. The fix below is designed from reading; nothing of it has been built or measured.

## In plain words

Nothing is wrong with his track. The game looks for a line's whole round trip in one search and gives up after 200,000 steps. The Vermonter
needs between 200,000 and 250,000 once it ends at Montreal. The game takes "gave up" for "no way", stops the line and says "No track joins
these stations in this order", which is false. When a stop is clicked, a place in the order whose search gave up is passed over too, so
the stop lands in an odd place that happens to be quicker to search. That is his "it lines them up weirdly".

## What the game answers (his save, day 1287, written by beta 0.5.0.6; automatic crossovers on)

| Click | At 200,000 (0.5.1) | Only the limit raised to 250,000 or more |
|---|---|---|
| As saved: Montreal first, 34 stops | stopped, `LinePath` | |
| Add Windsor VT to that | runs, but Windsor is put first, before Montreal | runs, Montreal first |
| Take Montreal off | runs from Saint-Jean | same |
| Add Montreal back, without Saint-Lambert | runs, but goes Saint-Jean, Montreal, Swanton | runs, Montreal first |
| Add Saint-Lambert, then Montreal | runs, Saint-Lambert first, then Montreal | not tried |
| Take Saint-Lambert off that | stopped, `LinePath` | not tried |

New York to Quebec City via New Haven, tried as new lines (his own attempt isn't in the save, so its stops are guesses):

| Line | 200,000 | 1,000,000 |
|---|---|---|
| New York, New Haven | runs | runs |
| New Haven, Portland; New York, New Haven, Portland | stopped | runs |
| New York to St Albans or to Montreal with the Vermonter's stops | stopped | runs |
| Portland to Quebec, all stops or only the ends | runs | runs |
| New York, New Haven, Quebec (3, 4 or 8 stops) | stopped | still stopped, after 27 to 37 s against 10 s |

The last row shows a bigger number alone isn't the fix. Whether those three have a way at all isn't proved.

## The place and the rule

- `sim/src/track/params.rs` 684 `CYCLE_SETTLE_MAX`, used in `net/cycle.rs` `Pass::search` (1222): at the limit the search ends with nothing.
  `route_cycle_bounded` returns `None` and drops the `capped` flag, so `price_slots` and the commit read it as no route.
- Proof: a scratch copy of the module with only that number changed (22 places in the file) lets the line run. No station or track blocks it.
- **Ruled out:** turning at Montreal (Montreal to Saint-Lambert, Swanton, Brattleboro and Greenfield all run); one-way track; entering the stops
  from the other end (Washington has 14 both-way tracks, and it fails too).
- **What uses up the steps** (lowest limits tried at which each part runs, crossovers off):
  - Montreal to Hartford needs 30,000 to 60,000, Saint-Jean to Hartford under 17,000, for the same railway plus one stop. The search keeps every start
    track apart to the very end, and Montreal has six, each usable both ways.
  - Springfield to Washington alone needs 60,000 to 110,000: four to six parallel tracks that cost the same.
  - Trains reverse at Springfield. The estimate of the time left (`rest`, `build_aim`) doesn't know that, so everything within two reversals of the best is looked at. (Inferred from the code.)
  - On the hop it is on, the estimate is a straight line at the top speed of the fastest track anywhere in the game, which is poor on a long hop. (Read.)
- **0.4.7.4 would have let it run, by reading:** it went stop by stop (`net/paths.rs` `search_paths`), with no limit, and trains could turn at any stop. The limit came with the
  whole-trip search on 12-03 (T-5415). Not run: that version can't open this save.
- **Known before, for other lines:** notes/korea-lines-2026-12-12.md group B (8 to 10 lines) and notes/T-7103.md (Seoul). T-7216 kept 200,000 since no *lower* limit gave the
  same picks. Nobody had asked whether 200,000 refuses good lines.
- **T-7460 doesn't fix it** (its tree has the same limit), and T-7497 is about ends with no crossover room, which Montreal has.
- **How common:** the 41 real networks and five big saves have 6 stopped lines, none from this. It hits very long lines and long hops.

## The general rule

**Running out of steps is never an answer.** A line is stopped, refused or put in another order only when its search has finished.
Propose it as a new row in docs/track-rules.md beside D4, naming what is left if a hard limit stays.

## The fix, in this order

1. **A better estimate, same answers** (`net/cycle.rs`). `HopBounds::hop_time` already walks the track from stop to stop and throws its table away. Keep the times
   per node: `rest` reads a node's own time to the next stop from it. For a node the walk never reached, use the larger of the straight line and "the hop's time minus the straight line from the hop's
   start". It never overestimates, so routes stay the same; only the count falls. This helps every stop click, Seoul's too.
2. **Count again** on this line, the last table's rows and the four Seoul clicks of T-7103. If the Vermonter is still over 100,000, add the reversal to `build_aim`: work each hop's
   time out per side of its two stations, and charge a reversal where a train must leave a stop by the side it came in on.
   That is only safe if no turn can be cheaper than the charge, so check `TurnCosts::change_ends` and lent turns first.
3. **A search that ran out goes on where it could still matter.** Return "ran out", with the best time it could still have, apart from "no way". `price_slots` prices the others first, then goes on with each that ran
   out whose best possible time beats the best found, limited by that price (`ub` does this already). Keep the open search and
   go on with it; don't start again. With nothing found, go on to a hard limit chosen from step 2's counts.
4. **At the hard limit,** a click changes nothing: the line keeps its stops and runs, and the answer isn't "No track joins these stations in this order". That needs one new
   sentence, proposed: "This route is too long to work out". It is new player text.

**Not the fix:** only raising the number. At 1,000,000 three of the four Seoul hovers got slower (4.7 to 10.0 s, 7.4 to 9.3, 2.2 to 3.2; the fourth went from 5.6 to 4.3), and picks changed (one run each, on a busy machine).
If a stopgap is wanted before all this, 300,000 covers the Vermonter; the Seoul clicks weren't tried at that number.

## Production files

- trainworld/sim/src/track/net/cycle.rs
- trainworld/sim/src/track/net/propose.rs
- trainworld/sim/src/track/params.rs
- trainworld/sim/src/track/wasm/platforms.rs
- trainworld/sim/src/track/wasm/lines.rs
- trainworld/docs/track-rules.md
- for step 4 only: trainworld/sim/src/track/net.rs (`Issue`), trainworld/app/src/game/issues.ts, trainworld/app/src/i18n/messages/en.json

## How to prove it

- Step 1 changes no route: `with_bound(Bound::Check)` style comparison of old and new estimate on New York and the Seoul save; count of states before and after.
- Rust test: a long line whose end station has six both-way tracks and a middle stop where trains reverse, with a small limit passed in. It runs, and a stop clicked beside its end goes at the end.
- On Connor's save: `connor7618/a4.mjs` (the clicks) and `q1.mjs` (New York to Quebec) with the new module. Montreal comes first in every row, with Windsor too. A failed click leaves the line running.
- The four Seoul clicks: no slower than now. The two edit counts of `edit-work.mjs` on New York: no more states.

## What could go wrong

- An estimate that is ever too high loses the quickest route without a sign. The hop table must allow wrong-way stub legs and both directions, as `hop_time` does.
- Seoul's clicks have good but slower places in the order that run out today (T-7103). Going on with them costs time unless the price limit cuts them early: measure step 3 there first.
- Picks change where the limit used to decide. That is the point, but list the changed ones on the Seoul save.
- The clicks are slow either way: 12 to 37 s each on this save in node, on a busy machine and with this tree's module. Windsor took 37 s at 200,000 and 13 to 16 s at 250,000 or more, since a search that gives up sets off further tries.
