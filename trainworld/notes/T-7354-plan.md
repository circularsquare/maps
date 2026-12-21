# T-7354 plan: Add a track works on a box with a crossover

**Call made mid-build, 12-21 12:54 (orchestrator, to t7354):** Review passed with no findings: artifacts/trainworld/review/t7354-neon-review-1249.md. Finish the task: full Rust suite, WASM, typecheck, the one game run from the plan with its screenshot of the + on a boxed pick with a crossover in it, notes, gates. The cores are busy, so expect waits. Then report.

**From the check (12-21, T-7354-check.md, passed with these fixes; they win over the steps below):** `edgeSame` compares the crossover mark as a boolean on both sides, so a missing mark and false never rebuild a row. T-7345 is on master; its helper `t7345_crossovers_left_alone` runs from the test that calls it, so it needs no `#[test]` of its own.

Written 12-21 by a read-only planner against master e41f93a0b plus T-7345's finished tree (907ae29e7, landing now). Read from the code; nothing was run. Paths are from `trainworld/`.

**At the top**
- Track rules: 0 rows added, removed or reworded. R13 (crossovers survive track additions) already covers it.
- Goals: none made less true. No refusal, rollback or undo is added.
- Same as she asked: "yes it should show up and leave the crossover alone".
- **One limit she will probably meet:** a box that also holds a station still shows no +, crossover or not. That is T-7157's approved rule (no + with a station picked). See "Not asked for", first item.

## Cause
- **Only the app hides the +.** `pickStretch` (app/src/game/blueprintPick.ts) returns null once three picked pieces meet at a node. A crossover cuts the double at both its ends, so each of those nodes has the track before, the track after and the crossover. With no stretch and more than one piece there is no track picture, so no +.
- **The simulation doesn't refuse.** After T-7345, `segments_of` leaves crossovers out of the pick, and the new track goes on the pieces around them.
- **Why the app can't skip them itself:** its track rows don't say which piece is a crossover. The simulation stores that mark (`Tracks::is_crossover`), but it never reaches `TrackEdge`.

## Invariant
**The + shows for a pick with crossovers in it exactly when it would show with them left out.** A pick of nothing but crossovers stays as it is.

The app reads the simulation's stored mark, one more field on the track row. Nothing simpler works:
- Guessing from the drawn shape (`isXo` in app/src/map/trackSnap.ts: a single that swaps sides) also matches an ordinary single joining opposite sides of two doubles.
- Dropping any single at a three-way node would drop real branches.
- Leaving crossovers out of the box itself would change what Remove, Copy and dragging take.

## Changes
- **sim/src/track/wasm/oneway.rs `edge_crossover` (new, beside `edge_infer`):** whether a live piece carries the stored mark. The stored mark, not the shape test `is_crossover_single`, so the app and `segments_of` always agree.
- **app/src/workers/stateRowsParts.ts:**
  - `edgeOwn` asks for it on single track, beside the way calls.
  - `edgeRow` writes it only when true, and `edgeSame` compares it.
  - Pass `edgeOwn`'s answer to both as one object, in place of the three loose arguments, so this isn't a fourth.
- **app/src/workers/stateRows.ts:** the three places that call those functions (the scoped read, `walkEdges`, `touchedEnds`).
- **app/src/workers/protocolState.ts `ClockEdge`, app/src/game/types.ts `TrackEdge`, app/src/workers/clockSnapshot.ts (`viewOf`):** the optional field `crossover`, copied through.
- **app/src/game/blueprintPick.ts:**
  - `withoutCrossovers` (new): the pick with crossover pieces taken out of `edges`, or the same pick when nothing else is left. Leave out the box's `nodes`: `withoutPicked` would keep them and scan every piece in the world on each render.
  - `wayGround`: crossovers are not steps on a way. The comment on `pathTo` already says "never through a crossover", but nothing enforces it. A crossover runs between the same two nodes as the track under it, so a Shift+click past one can pick the crossover in place of that track. The pick then has a gap and shows no +. Take them out of `adj` only, so a picked crossover still counts as a start.
  - The comments on `oneWayPieces`, `limitPieces` and `canBeHsr` say "no crossover", which the code doesn't do. Make the comments true; don't change what they pick.
- **app/src/ui/TrackPicture.tsx `TrackPicture`:** use `withoutCrossovers` of the pick for everything it works out (place, stretch, highlights, what + sends). `edges[0]` is then always real track, so the side is right without T-7345's turn for a leading crossover.
- **docs/ui-building.md**, the selection bar's top row: a few words, crossovers in the pick are left out.

## What happens to the crossover, the price and the line
All from T-7345, already tested by its `t7345_crossovers_left_alone`:
- **Crossover:** its record, single track and cost stay the same. It still joins the two tracks it joined, and the new track goes on the outside.
- **Price:** what the main pieces rise by, 0.4 of the double for each added track. Nothing for the crossover.
- **Line:** keeps its status, running or planned. On built track the new track is blueprint until Construct.
- **Hover count:** a double with one crossover counts as 3 segments, since the simulation counts between crossover ends. T-7345's behaviour, unchanged.

## Cases beside this one
| Case | Result |
|---|---|
| Crossover partly inside the box | A box takes a piece only when both ends are inside. The crossover and the track under it share both ends, so both stay out, and the rest shows a + today |
| Blueprint double, blueprint crossover | Same fix, same mark |
| Built double, blueprint crossover | The box keeps only blueprint (T-829), so it picks the crossover alone: grey + with its reason. "Built track only" picks the double and shows a + today. See "Not asked for" |
| Three tracks or more | Same nodes, same mark: fixed too |
| Two crossovers crossing (scissors), or several in one box | All left out |
| The double and its crossover, by Shift+click | Becomes one piece: + shows |
| Crossover between two separate singles | Two stretches side by side, so no +, as without the crossover |
| Only crossovers picked | Unchanged: one shows a grey + with its reason, several show none |

## Readers (grep)
| Thing | Owner | Readers |
|---|---|---|
| stored mark `is_crossover()` | sim/src/track/tracks.rs:339 | drawn.rs:290, ends.rs:301, net/edit.rs:15, save/encode.rs:332, wasm/polylines.rs:445, wasm/rebuild.rs:484; T-7345 adds addtrack.rs (`segment_step`, `can_add_track`) and wasm/crossings.rs (`segments_of`, `add_track_plan`) |
| `edgeOwn` | stateRowsParts.ts:534 | stateRows.ts:487, :514, :763 |
| `edgeRow` | stateRowsParts.ts:526 | stateRows.ts:491, :516, :764 |
| `edgeSame` | stateRowsParts.ts:541 | stateRows.ts:489, :515 |
| `pickStretch` | blueprintPick.ts:711 | blueprintPick.ts:772, TrackPicture.tsx:70 |
| `pickPlace` | blueprintPick.ts:766 | TrackPicture.tsx:71, inspector/TrackInspector.tsx:121 (narrowed picks only, never a crossover) |
| `onePlace` | blueprintPick.ts:692 | blueprintPick.ts:713, :770, :782, :805, :810; TrackPicture.tsx:69 |
| `wayGround` | blueprintPick.ts:240 | `pathTo` :262, `trackPathTo` :279 (already steps only onto pieces of 2 tracks or more) |

Left alone, name it in the report: `isXo` in trackSnap.ts still guesses by shape. It could read the new field, but that changes what the track tool snaps to.

## Deletes
None. Nothing is replaced.

## What the player will see
Box select double track with a crossover inside, and the track picture appears with a + above and below, as it does without the crossover. A click adds a track along the whole stretch on that side. The crossover isn't changed or charged.

No new or changed strings. Changelog, one track fix: "Add a track also works when the selection has a crossover in it".

## Not asked for
- **A box that also holds a station shows no +.** Stations are picked from zoom 9 up, and turnback crossovers sit next to stations, so many boxes around a crossover will catch one. Should the + show there too, and add the track past the station? I'd say yes, as its own task.
- **A blueprint crossover on built track:** should a box pick the built track when crossovers are the only blueprint in it? I'd say no: Remove on the same box would then take built track.
- **A double-click on track stops at a crossover, as at a junction.** Should it carry on past? I'd say yes, but it changes what a double-click picks everywhere.

## Edit time and derived state
- **Edit time:** one small call per single-track piece that is read again, beside the two already made there. The pick filter is linear in the pick. No whole-world scan and no whole-save work.
- **Derived state:** none. The field is a copy of the stored mark, made in `edgeRow` with the rest of the row.

## Tests and done command
- **Rust, inside `t7345_crossovers_left_alone`** (no new test function, so no rule row changes). It must show:
  - `edge_crossover` is true for the crossovers and false for the main pieces, before and after each add;
  - each added track is joined to the added track in the next piece at both crossover nodes, so it runs through;
  - a third setup, the double built first and the crossovers drawn after as blueprint, gives the same results as the other two.
- **One game run** (`checks/play.mjs`, sandbox, own Vite): draw a double away from stations, draw a crossover on it, then box select with the Select tool. One screenshot, of the + on the boxed pick. It must show:
  - + enabled on both sides; after a click every main piece has one more track, and the crossover has 1 track at the same cost;
  - the same again on the now three-track piece, and after Construct;
  - Shift+click from the piece before the crossover to the piece after it picks the track between, and shows a +;
  - the crossover clicked alone still shows a grey + with "A crossover stays single track."
- **Stop rule:** if the added track doesn't run through a crossover node, or the third setup changes the crossover or the line, that is another fault in the simulation. Report it; don't patch round it in the app. No existing test's expected result may change.
- **Done:** `agent_cargo.py test`, `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, the game run above, `node trainworld/checks/gates.mjs --change fix`. No benchmark.
- **Fixture:** `scenes::straight` with `draw_xo`, as the T-7345 helper has it.

## Production files
- sim/src/track/wasm/oneway.rs#edge_crossover (new)
- sim/src/track/wasm/addtrack_tests.rs#t7345_crossovers_left_alone
- app/src/workers/stateRowsParts.ts#edgeOwn#edgeRow#edgeSame
- app/src/workers/stateRows.ts#edges#walkEdges#touchedEnds
- app/src/workers/protocolState.ts#ClockEdge
- app/src/workers/clockSnapshot.ts#viewOf
- app/src/game/types.ts#TrackEdge
- app/src/game/blueprintPick.ts#withoutCrossovers#wayGround#oneWayPieces#limitPieces#canBeHsr
- app/src/ui/TrackPicture.tsx#TrackPicture
- docs/ui-building.md

## Order and estimate
After T-7345 is on master: the helper and the skipping are its work. No running tree edits these code files; t7357 edits docs/ui-building.md and lands with T-7345.

**About 40 minutes, Astra** (the task says 30): app and Rust 15, Rust tests 10, WASM and game run 15. T-7345 was estimated at 45 and took about 80, launch to finished tree, with a longer game check than this one.

VERDICT: simplest
