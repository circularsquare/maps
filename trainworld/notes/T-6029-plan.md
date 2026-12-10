# T-6029 plan: one-way stops, platform picks and one-way waypoints are stored once and never flip

**Calls made mid-build for landing B / T-6040 (orchestrator, 12-10; part of the plan):**
1. A reorder that reverses a line keeps an unpaired one-way waypoint on its run at the nearest hop only when a route
   passes it in one lap in the stop order the player gave. Anything else is refused: the stored stops never change to
   another order or a doubled lap (the close check caught `[na, nb, nc, na, nb, nc, na]` for a reversed one-way loop,
   12-10, artifacts/trainworld/review/close-check-T-6040-2026-12-10.md; this replaces the earlier call that accepted it).
   Diagnosis of the first test: artifacts/trainworld/review/t6040-spin-diagnosis-2026-12-10.md.
2. T-6022's `settle_runs_once_vias` move folds into `set_via_runs` (one owner; wasm/lines.rs' caller renamed, net.rs
   re-exports `run_stop_nodes`), and `run_stop_nodes` and `CycleInput::of` decide "runs once" with one shared test.

Written 12-10 against master f52ae5bf2 (T-6017, T-6019, T-6021 landed; T-6022, the waypoint half, building in its own
tree, not read). Base: notes/T-6022-plan.md's split "One-way stops and circle picks stay on normal lines", T-6029's goal,
and T-6025 as the Opus review asked (artifacts/trainworld/review/t6022-code-written-opus.md: set the run once at the
reorder edit). Rule: the top of docs/track-rules.md (on a normal line what she sets by hand counts as set). Paths are
under `trainworld/sim/src/track/`. Nothing here was run.

## Simplest model and invariant
- **Invariant:** a stop's one-way setting is a flag on the stop (`RunStop::one`), saved with it. Only the player's
  one-way acts set it and only her two-way acts clear it; every place that asks "did the player make this one-way" reads
  it. A pin means only that she picked the platform (or, on an exact line, that the stop is fixed). A one-way waypoint's
  run is set once, at the edit that reorders the stops.
- **Why this shape.** Today "player one-way" is not stored. It is guessed from where pins sit, four different ways:
  `autofill_in` (Pinned, in one run), `simple_asymmetric` (Pinned, no platform, a side), `sync_stops` (Pinned, no
  platform, by-track station, exact lines), `routes_simply` (Pinned, no platform, one run), plus `turned_ones`. Because
  one field holds two facts, the five one-way writers clear a picked platform when they mark a stop one-way and un-pin
  it when they clear the mark (T-6022's fault list), and T-6017 had to gate the guess off exact lines, where every stop
  is pinned. Two fields, each written by its own act, make all of that disappear.
- **The direction is the run.** A one-way stop is in one run only; `one` says the player put it there. It no longer
  pins the arrival side: its platform follows cost (the 0.05 s lean keeps it put) unless she picked one.
- **Waypoints (T-6025).** In `settle_edit`, where both new runs are known: an unpaired one-way waypoint whose own run
  no longer passes its two stops in its order moves to the other run when that run does; else it stays, the route
  can't pass it, and the edit is refused (T-6022's refusal). `hop_vias` stays one-run for every router.
- **Nothing simpler:** T-6022's `mark_one_way` helper keeps one field for two facts and still guesses ("un-pin only
  where the place is None"), which misreads a pick at a station with sided, unnumbered platforms. Re-deriving the
  waypoint's run on every route (the reviewed T-6025) needed a second run passed to six routers and a repair in
  `vias_now`.

## Two landings (the whole is about 420 changed lines, over the cap)
- **A, T-6029 "One-way stops and platform picks are stored, never flipped"**: the flag, its save, writers, readers,
  `turned_ones`. About 100 min, Gemini Neon. Needs nothing from T-6022 (no shared code file).
- **B, T-6040** (filed; T-6025's part): the `settle_edit` step, `hop_vias`, Guard W, as "Changes, landing B" below.
  About 45 min, Gemini Neon, {after:T-6022}. Independent of A, but both edit
  wasm/platforms.rs, so one at a time.

## Changes, landing A
- **runs.rs**
  - `RunStop` gains `one: bool` (doc: "the player set this stop one-way; its station's other run doesn't stop
    here"). `auto`, `pinned` and every literal write `one: false`.
  - `autofill_in`: `player_one` reads `s.one` where it read `is_pinned()`; its `!exact` term goes, and so does the
    `exact` parameter. `keep_role` clears `one` on a stop that becomes an end (an end is never one-way), outside its
    `!rs.is_pinned()` test, since a one-way stop with a picked platform is Pinned.
  - `share_new_end`'s `fresh` and `seed_empty_lap1`'s reversed copy write `one: false`.
  - `simple_asymmetric`'s `player_one` and `sync_stops`' `one_side` read `s.one`.
  - New `ones_from_old_pins(net, runs, exact, one_way)`, used only on load below `ONES_LEVEL`. Open two-way line, run 1
    non-empty. Normal line: an interior stop that is Pinned and whose station the other run doesn't stop at gets
    `one`; if it has no platform it also turns Auto (its pin only marked it one-way). Exact line: a run-1-only stop,
    Pinned, side under 2, no platform, at a by-track station gets `one` (today's `sync_stops` test, so old exact lines
    list the same stations).
- **wasm/lines.rs**
  - `best_runs`: the turned-candidate block goes, and `turned_ones` with it.
  - `one_way_stop` writes `one` and leaves pin and place alone on a normal line: stand-in made its own stop
    (`one = can_one_stop`); the stand-in copy dropped (`one = can_one_stop`, the `!d.exact` gate goes); `keep_in`'s kept
    copy (`one = pin`, i.e. `can_one_stop`, as the stand-in branches; never on a leg's station); made two-way again (`one = false` on any line; the un-pin goes); a new station, inner branch
    (Auto, its side, `one = true`); the else branch (`one = can_one_stop && inner`; pin Pinned on an exact line, else
    Auto).
  - `served_both_ways` writes `one: false`. Callers of `autofill_in` drop the argument.
- **wasm/platforms.rs**
  - `plan_click` Off branch: the stop left in one run gets `one = true` and keeps its pin and place; the `!d.exact`
    gate goes, and the guard becomes `!d.one_way && !runs_off[1 - r].is_empty()` beside the closed-loop test, so a
    one-way line with a station twice never gets the flag. Step 3's `pinned` closure (a platform click adding one
    direction only) sets `one` on the stop it keeps only where it actually took the station out of `c[1 - r]` (never on
    a one-way line or closed loop).
    Step 4's `shortlist_run`, inserting the other direction's platform, clears `one` on the station's copy in the
    other run.
  - `routes_simply`: `!d.exact` and no Pinned stop (one-way stops are no longer pins). Callers drop `autofill_in`'s
    argument.
- **wasm/standin.rs `swap_in`:** clears `one` beside its un-pin (its doc already says it drops one-way status).
- **save/migrate_runs.rs `derive_legacy_runs`:** a saved one-way station gets its side and `one = true`, pin left
  Auto. Literals write `one: false`.
- **Save.** encode.rs `LRS1`: flag bit 16 is `one` (doc comment lists it). decode.rs `LRS1`: bit 16 read and allowed
  (`bad_flags` from bit 5 up); below `ONES_LEVEL`, each line's runs go through `ones_from_old_pins`
  (`line_exact`, `line_one_way` and the platforms are read in earlier blocks; `plat_place` already reads them there).
  save.rs: `ONES_LEVEL` with its doc, the level `save-levels/T-6029.level` makes (BASE plus the count of `.level` files
  with it; recheck at rebase). The file's first line: "T-6029: LRS1 flag 16, a player's one-way stop (ONES_LEVEL);
  older saves set it once from their pins on load". No new block. Pasted clips go through the same decode.
- **Other callers:** onetrack.rs, world/impact.rs, world/load.rs, runs_tests.rs drop `autofill_in`'s argument;
  cycle_tests.rs, remap_tests.rs, stopchip.rs, decode.rs literals write `one: false`.
- **Tests**
  - **Guard B** (runs_tests.rs; fixture `corridor(4, A, B, C)` as `t5416_auto_not_wiped_and_pinned_stays`): on a
    normal line A-B-C, a circle pick pins run 0's B to its alternative side-0 platform. A click on run 1's B platform
    takes that stop off: run 0's B keeps side, platform and pin, and has `one`. A shift-click on B serves it both ways:
    `one` clears, run 0's B is still Pinned on the picked platform. On unfixed code it must fail at the platform check.
  - **Guard E** (exact_tests.rs; fixture `scenes::double_line()` as save/tests.rs's one-way part): the line set exact,
    `one_way_stop` on `mid`, then `order_stops` with the same order: `mid` stays in one run. On unfixed code `mid` is
    back in both runs (T-6017's gate).
  - **Save** (save/tests.rs, beside the T-5677 one-way part; old-level pattern of the balloon test, `decode_read_at`):
    a one-way stop round-trips with `one`, bytes equal. The same line in the old form (Pinned, no platform, flag off)
    decoded at `ONES_LEVEL - 1` loads with `one` set and the pin Auto, and the line runs; and `paste(old_bytes,
    ONES_LEVEL - 1)` into `api_rich()` keeps the flag (3 lines, as the balloon test's paste part).
  - **Rewritten to the new encoding** (assert `one`, pin Auto): runs_tests.rs
    `t5416_migrated_one_way_stop_is_pinned_without_place` (renamed), save/tests.rs the T-5677 one-way assert.
  - Must pass unchanged: vias_tests.rs `stop_twice_stop_insert_keeps_waypoint_on_second_occurrence` (the case T-6017's
    gate was added for; `drop_stop` sets no `one`).
- **Docs:** track-rules.md: drop "(target: T-6029)" from the top paragraph; new row (next free R, R49 today) "A stop the
  player sets one way stays in its run until she sets it both ways or it becomes an end." (code `runs.rs` `RunStop`,
  `autofill_in`; `wasm/lines.rs` `one_way_stop`; check Guards B and E). track-and-service.md "One-way stops the player
  sets": the flag in place of "a pinned stop in one run"; the sentence "Every stop edit weighs it again ... turns to the
  other way once that station is a stop" becomes "No later edit changes its way"; "Saved in the runs (`LRS1`, flag 16;
  older saves take it from their pins)"; an end loses the setting. DECISIONS.md Track: one line (the flag, the
  direction is the run, old saves from pins). notes/T-6029.md: results and premises. One changelog item (routing,
  `--fix`).

## Changes, landing B (T-6040's plan)
- **net/cycle.rs:** `CycleInput::of`'s run-node block (run 0's nodes; run 1 empty one way, run 0 reversed on a loop
  with no run 1, else run 1's nodes) becomes `run_stop_nodes(d)`, read by `of` and the new step: one owner.
- **vias.rs:** new `Network::set_via_runs(&self, d: &mut LineData)`: for each live waypoint without a partner track
  (`via_has_partner` false), if its run's nodes have its hop's first stop before its second, nothing; else if the
  other run's do, `run` and `hop_idx` move there; else nothing. `hop_vias`: an own-run unpaired waypoint whose hop now
  runs reversed is kept on its run at the nearest hop (the closing fallback), not left out, so the route must pass it.
  The opposite-run branch is unchanged.
- **wasm/platforms.rs `settle_edit`:** calls `set_via_runs` last. Every stop edit and every priced candidate passes
  here, so the priced click is the commit.
- **Test, Guard W** (vias_tests.rs; fixture `single_bypass_line`, its bypass set one-way east as T-6022's Guard C): a
  run-0 waypoint placed with `add_line_via_at` on the bypass; `order_stops` with the stops reversed. The waypoint is in
  `line_vias` with run 1, the line runs, and its return path passes the waypoint's track. Premise on the T-6022 base:
  the waypoint stays listed on run 0 and no path passes it.
- **Docs:** track-rules.md new row "A reorder that runs a one-way waypoint's stops the other way moves it to the run
  that passes them in its order, else the reorder is refused." (code `vias.rs` `set_via_runs`, `wasm/platforms.rs`
  `settle_edit`; check Guard W). track-and-service.md "Waypoints": the same sentence.

## What landing B assumes from T-6022 (master today has none of it)
- `net/paths.rs` `find_hop_in` without the pass-over: a waypoint no train reaches fails the hop.
- `vias.rs` `vias_now` keeps a live waypoint its path misses.
- `wasm/crossovers.rs` `broken` closures without `line_exact`: a stop edit that leaves a normal line unable to run is
  refused.
- T-6022 lands **without** `hop_vias_in` and `vias_now`'s cross-run transfers (the reviewed T-6025 code). If either is
  on master when B starts, B deletes it. If its fix 1 (runs-once lines) moves a waypoint between runs anywhere but at
  an edit, that move becomes part of `set_via_runs` (run 1 has no nodes on a line that runs once) and the other copy
  goes. If T-6022 landed `runs::mark_one_way` or deleted `turned_ones`, landing A replaces the helper with the `one`
  writes and skips that delete.

## Readers, from a search
| Thing | Owner | Readers |
|---|---|---|
| "Player one-way" guessed from pins | runs.rs (`one` after) | runs.rs:419-421 `player_one` (used :432, :494, :496); runs.rs:853-854 `simple_asymmetric` (from :830, :896); runs.rs:898-901 `sync_stops` `one_side`; wasm/platforms.rs:410-411 `routes_simply` (from platforms.rs:429, crossovers.rs:2301, lines.rs:1431, onetrack.rs:254); wasm/lines.rs:1339-1356 `turned_ones` (from :1108-1120) |
| One-way writes | wasm/lines.rs `one_way_stop` | lines.rs:464, :478-481, :495-498, :520, :546, :552-553; platforms.rs:807-819, :909-917, :987-991; standin.rs:62-72; migrate_runs.rs:93-99; runs.rs:379-381 `keep_role`, :322 `share_new_end`, :357 `seed_empty_lap1` |
| `RunStop` literals | runs.rs:26 | runs.rs:69, :70, :99, :398; migrate_runs.rs:22, :25, :27, :38, :62, :67, :78, :83, :131, :133; decode.rs:1252; lines.rs:546, :553, :1392; stopchip.rs:62; cycle_tests.rs:582; remap_tests.rs:135-230 (10) |
| `autofill_in`'s `exact` | runs.rs:366 | lines.rs:80, :112, :1095; onetrack.rs:258; platforms.rs:907, :928; runs.rs:356, :363, :777; runs_tests.rs:750; world/impact.rs:349; world/load.rs:66 |
| Run-stop save bytes | save/encode.rs:1186-1199 | save/decode.rs:1228-1252; save/tests.rs:2222-2240 |
| Pin shown | wasm/lines.rs `line_visits` | app exactRows.ts:63 `platPin` -> stopMarkers.ts:892 (the circle's `.auto` look) and :1129-1130 (circle hover "You chose this platform") |
| `ones_of` / `line_ones` (unchanged) | runs.rs:674 | runs.rs:919, :962; lines.rs:565 `line_one_stops` -> app stopMarkers.ts:1143 (shift hint: what a shift-click would do, so where the stop sits is right); lines.rs:1341 (goes), :1367; tests/util.rs:108; legacy.rs:289; world/ops.rs:71 |
| `hop_vias` (B) | vias.rs:136 | net/cycle.rs:95; net/paths.rs:808, :1123, :1167; perdir.rs:487, :519; wasm/route_search.rs:192 |
| `settle_edit` (B) | wasm/platforms.rs:477 | lines.rs:1137; platforms.rs:543, :563, :581, :663 |

## Deletes
- wasm/lines.rs: `turned_ones`; `best_runs`' turned-candidate block; the pin and place writes in `one_way_stop` that
  marked a stop one-way (:464, :480, :497, :546's pin) and the un-pin (:520).
- runs.rs: `autofill_in`'s `exact` parameter and `!exact` term (T-6017's gate); the pin and place tests in
  `simple_asymmetric`, `sync_stops`' `one_side`.
- wasm/platforms.rs: the Off branch's pin and place write and its `!d.exact` gate; `routes_simply`'s place clause.
- B: vias.rs `hop_vias`' two `continue`s that leave an unpaired waypoint off its run; the run-node block in
  `CycleInput::of` (moved, not copied); T-6022's `hop_vias_in` and `vias_now` transfers if they landed.
- docs/track-and-service.md: "Every stop edit weighs it again ..." and "a pinned stop".

## What the player will see
On a normal line, a stop you shift-clicked to serve one way keeps that direction. Adding stops, reordering them and
track edits never move it to the other direction; before, a later click could flip it when that was quicker. The game
picks its platform like any other stop's, unless you picked one by its circle, and that circle now looks and hovers as
chosen automatically (before, it showed as chosen by you). A platform you picked stays picked when you click that
station's other-direction platform off, or shift-click the station either way; before, the pick was forgotten. On an
exact line, a stop you made one way stays one way when you reorder the stops in the line panel; before, it went back to
both directions. Old saves load with their one-way stops as they were, with one difference: on a normal line, a
one-way stop on the return only, whose platform you picked by its circle and which sits on track the outward trains
don't pass, now counts as a stop of the line (in its stop list and in trips), where before the line ran as two
separate one-way lines. New saves don't open in older builds. Landing B (T-6040):
when a reorder or Sort stops turns a line around, a waypoint on one-way track moves to the direction that runs over it
and stays on the route; if neither direction can, the reorder is refused. Before, it was dropped. No new player text.
One changelog item per landing (routing, fix). Ack: this changes how lines route.

## Edit time
No new scan. A click on a line with one-way stops prices one cycle fewer (`turned_ones` goes). `set_via_runs` is
waypoints times stops, once per candidate (at most about 6 per click). Load: one pass over each line's stops, old
saves only. No whole-save work per edit or preview.

## Derived state
None new: `one` is stored and saved, and the run a waypoint is on is stored as before. `line_ones` (`ones_of`) stays
a cache of where stops sit, for the old router and the shift hint, until T-5687 deletes it.

## Production files
A: runs.rs, wasm/lines.rs, wasm/platforms.rs, wasm/standin.rs, wasm/onetrack.rs, wasm/stopchip.rs, world/impact.rs,
world/load.rs, save/encode.rs, save/decode.rs, save/migrate_runs.rs, save.rs, sim/save-levels/T-6029.level,
runs_tests.rs, wasm/exact_tests.rs, save/tests.rs, net/cycle_tests.rs, world/remap_tests.rs, docs/track-rules.md,
docs/track-and-service.md, DECISIONS.md, changelog/next.json (`tools/changelog.py add`), notes/T-6029.md.
B (T-6040): net/cycle.rs, vias.rs, wasm/platforms.rs, wasm/vias_tests.rs, docs/track-rules.md,
docs/track-and-service.md, changelog/next.json, notes/T-6040.md.

## Done command, stop rules, fixtures
- **Before any edit:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`;
  record its NYC and Tallinn lines.
- **Premises first** (Guards B and E for A, W for B) on unfixed code, as above. If a shape doesn't show in 2 runs,
  stop and report the shape needed.
- `agent_cargo.py test --full`. A failing test that asserts a one-way stop is Pinned or has no platform encodes the
  old form: rewrite it to `one`, reason in notes/T-6029.md. One that asserts a one-way stop moved to the other run
  after a later click encodes `turned_ones`: rewrite it the same way. Any other failure: stop and report.
- **End:** `t5531_...` again; its running and stopped counts equal the first run's.
- `node trainworld/checks/gates.mjs --change fix`.
- **Budget:** "Trip figures, sim" with `--full` (routes move on lines with one-way stops); the save tests are in the
  suite, no standing check. No WASM build or app typecheck. The orchestrator's NYC figure diff at landing: total rail
  trips, the lines that move most; a line with a picked platform on a one-way stop may now list it as a stop where it
  ran as two one-way lines (the widest old guess is now the flag).
- **Overlap:** T-5686 rewrites `one_way_stop`'s fresh-station branch and calls `autofill_in` (rebase whichever lands
  second; if T-5686 is first, only `keep_in` writes the flag there). Its plan's "a shift-clicked stop is written Pinned
  with the side its route takes" becomes "keeps its run (`one`)". T-6023 edits `autofill_in`; T-6030 (after this)
  `share_new_end`.

## Estimate
- **Similar runs:** t6017 70 min (+93/-91), t5684 113 min (+49/-171), t6021 83 min (+57/-72), t6019 46 min
  (+7/-67), t5978c 40 min (+114/-52) (launches.jsonl:605-615, landings.jsonl:415-426).
- **A:** about +190/-130 (25 mechanical literal edits, a save level, 3 tests, docs), 2 full-suite runs: **about 100
  min**. **B:** about +60/-20, 1 test: **about 45 min**. Gemini Neon for both.

## Neon's check (notes/T-6029-check.md), folded in
The four writer guards (Off branch, step 3's `pinned` closure, `keep_role`, `keep_in`), the old-save difference in
"What the player will see", the circle's `.auto` look as a `platPin` reader, and the paste assert in the save test.

edit time ok
derived state: none new
visible: shift-clicked one-way stops and circle picks stay as set on every line; a one-way waypoint follows a reversed stop order or the reorder is refused (T-6040)
gaps: B is T-6040 after T-6022; `ones_of` stays a cache of where stops sit until T-5687; a one-way stop's arrival side now follows cost; old saves' picked one-way return stops off the outward track now list on the line
VERDICT: simplest
