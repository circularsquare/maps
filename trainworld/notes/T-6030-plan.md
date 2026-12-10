# T-6030 plan: opening a loop keeps the way back's stops, and a shared end's pin is stored once

**Orchestrator 14 call (12-10, after the close check; design read notes/T-6030-design.md):** a 2-stop exact line that loses a stop is left with one
platform in both runs, run 0's copy Auto (it is no longer a departing copy: `departing` needs both runs 2 stops or
more). That is one stop stored twice, so R22 covers it: in `share_ends`' open-line branch, when both runs are one
stop on the same platform (`same_plat`), run 0 keeps the Pinned copy (Pinned beats Auto, else run 0's) and run 1
empties, the shape a first click makes (platforms.rs `place` first click). Two different platforms of one station (a 1-station line
on both sides) are untouched. The builder's branch in `remove_at` goes; `drop_station` and loaded saves get the same
rule through `share_ends`. t5416 `exact_clicks_from_zero_stops_as_the_app_reads_them` stays as it is (it checks the
panel's rows). One pure test in runs_tests.rs: `share_ends` turns `[[A Auto], [A Pinned]]` and `[[A P], [A P]]` into
`[[A Pinned], []]`, and leaves `[[A side 0], [A side 1]]` alone. track-rules.md R22 adds "a line of one stop stores it
once, in run 0". Not a back-out under the stop rule: the shared-end model held; the plan missed this shape.

Written 12-10 against master 6960061d8 (T-6029 landed: `RunStop::one`). T-5988 is folded in (merge G4). Rules: the top
of docs/track-rules.md (what the player set stays; on an exact line every stop is set), R22, E21, R48. Paths are under
`trainworld/sim/src/track/`. Nothing here was run. Builds after T-5916 lands (see Overlap).

## Simplest model and invariant
- **Invariant 1 (loop opening):** opening a loop turns its stored copies into the open line's runs: run 0 is the lap up
  to where it starts coming back, run 1 is the copies that come back (a balloon's way back down its stem in its own lap;
  a two-way ring's run 1). A station only the open line visits on the way back (a balloon's loop stops) is a fresh Auto
  stop. Today `open_loop` hands `autofill` the lap as run 0 and an empty run 1, so a balloon's way back is rebuilt from
  nothing and `settle_auto` pins it wherever the router goes.
- **Invariant 2 (T-5988):** at a shared end of an open line the pin is stored once, on the arriving copy (run r's last).
  The departing copy (the other run's first) mirrors its station and platform and is never Pinned. `share_ends`, the
  one writer of shared ends (every `set_line` through `sync_stops`, and load), writes it so. So an edit that pushes a
  departing copy inside its run (an end becomes a through stop) carries no pin there, and `free_passed_ends` (E21), the
  after-edit repair that un-pins it, goes.
- **Why this is enough.** The router never reads a departing copy: `Pass::new` skips each run's first stop
  (cycle.rs:435 `.skip(1)`). Its pin is only a second copy of the arriving copy's, and the one stored fact that goes
  wrong when it moves. The other readers of an end's pin read the end as one stop through one helper.
- **Nothing simpler.** (a) Dropping the departing copy from storage altogether (truly one copy) breaks every reader that
  matches the two copies by platform: `remove_at`'s twin branches, `plan_click`'s shared start/end (platforms.rs:866-884),
  `matches_plat` (a blank side matches any platform, so a click on an end's other platform would take the end off),
  `exactRows` row merging. (b) Blanking the copy's platform too: the same readers. (c) Fixing `open_loop` alone leaves
  E21's repair. (d) For opening, a direct run builder without `autofill` loses its split of one-way stations on normal
  lines; feeding `autofill` the right old copies is less code.
- **The stale platform.** A departing copy moved inside its run keeps the end's platform as an Auto stop until it
  routes. The router ignores it (wrong arrival side, so no lean), `settle_auto` overwrites it, and `autofill`'s
  `keep_role` blanks it already. The one reader that would count it is the duplicate check, which changes (below).

## Changes
- **runs.rs**
  - New `opened(runs, p, kind) -> Runs`: the loop's copies as an open line's old runs, for `autofill`. Run 0:
    `runs[0][..=p]`, its first copy made Auto with no platform on a circle (a circle's first stop stores the side it
    leaves by, no arrival of the open line). Run 1: a balloon's `[runs[0][p]]` then `runs[0][p + 1..]`; a ring's
    `runs[1][1..]` (its first copy is a leave copy); empty when the ring ran one way.
  - `share_ends`, open-line branch: where the departing copy is Pinned and the arriving one is not (a stand-in tap,
    stopchip.rs:47-52, pins one run's copy), the arriving copy takes its node, side, place and pin first; then the
    departing copy becomes the arriving one with `pin: Auto`. The balloon branch is unchanged. Doc says "stored once".
  - New `end_pin(runs, r, i) -> Pin`: a departing copy's pin is its arriving copy's; any other stop's its own. One
    position test, `departing(runs, r, i)`, shared by `end_pin` and the count: `i == 0`, `!exact_closed(&runs[0])`,
    both runs 2 stops or more, the other run's last on the same node (the guards `share_ends` uses; without them a
    two-way ring would count `a` zero times and a 1-stop exact line, platforms.rs:894, would count its lone stop as a copy).
  - `exact_platform_counts`: counts Pinned stops only, skipping departing copies (`departing`), so candidates where
    `pin_with_twin` pinned both copies count the end once. The `same_plat` subtraction block goes (it existed because
    both copies were counted). `exact_stops_has_new_dup`'s dead-end subtraction filters both `es` and `b` by
    `is_pinned()`, so an uncounted Auto stop with a stale platform takes nothing off a Pinned stop's count.
  - `drop_station`: a departing copy is kept exactly when its arriving copy is (decided before the `retain`), so a
    shared end is dropped or kept whole whatever `keep` says of each copy. This covers both onetrack calls (:273 with
    `stop_valid`, whose `!rs.is_pinned()` at :246 keeps the Auto copy when the pinned platform went; :310) without
    `end_pin` there.
  - `free_passed_ends`: deleted.
- **Loading:** `share_ends` runs on every decoded rail line, not only on lines that pass `invariant_line`
  (world/load.rs:163-169 skips the rest): in save/decode.rs after `line_kind` is decoded (the LBL1/LKU1 block, which
  paste also goes through) and in save/migrate_runs.rs after `derive_legacy_runs`. Else a broken old exact line keeps a
  Pinned departing copy, which stays pinned when extended now E21 is gone, and makes `undo_worse` (mend.rs:140,
  `pins(&now) != pins(d)`) roll back a load repair.
- **net/cycle.rs `CycleRuns::stop_nodes`:** skips each run's first stop, as `Pass::new` and `is_mid_stop` do (an Auto
  departing copy of a pinned stand-in end would add its `serves` there).
- **wasm/lines.rs**
  - `open_loop`: computes `p` once (`open_prefix` on run 0's `serves`), takes `open` from it, and passes
    `runs::opened(&d.runs, p, d.loop_kind)` to `autofill` as the old runs.
  - `line_visits`: the pin column reads `end_pin`, so a departing copy shows as the stop it is (the panel's first row in
    `exactRows` is a departing copy: ExactStops.tsx:58's "auto" look must not change).
- **wasm/platforms.rs**: `settle_edit` drops its `free_passed_ends` call and the doc's E21 clause; the end-extension
  comment ("E21 frees its departing copy") says the departing copy holds no pin.
- **wasm/onetrack.rs**: no edit (`drop_station` keeps ends whole, above).
- **passing.rs** (the place move at :449) and **wasm/polylines.rs** (stand rows' pin, :754): read `end_pin`.

## Readers, from a search
| Thing | Owner | Readers |
|---|---|---|
| `open_loop` | wasm/lines.rs:926 | app clockEdits.ts:505 (LineInspector.tsx:677, :921; lineTool.ts:315); save/tests.rs:2089; wasm/turn_tests.rs:103, :318; bin/edit_fuzz.rs:384 |
| `open_prefix` | wasm/route_search.rs:397 | lines.rs:931; route_search.rs:343 (`turn_offers`, unchanged) |
| `free_passed_ends` (goes) | runs.rs:216 | platforms.rs:488 `settle_edit` (from :549, :569, :587, :669; lines.rs:1128) |
| `share_ends` | runs.rs:896 | runs.rs:924 `sync_stops` (every `set_line`); net/cycle.rs:98 `CycleInput::of` (routing view); world/load.rs:169 (lines passing `invariant_line` only); new: save/decode.rs after :1290, save/migrate_runs.rs after :195 |
| Writers of a departing copy's pin (all reach `share_ends` before storage) | runs.rs:896 | platforms.rs:348 `pin_with_twin`; runs.rs:618-631 `settle_auto` fill0; lines.rs:154-158 `set_line_exact`; stopchip.rs:47-52, :61-67; perdir.rs:879; save/migrate_runs.rs:187; save/decode.rs:1232 |
| A departing copy's pin, read | runs.rs (`end_pin` after) | lines.rs:179, :190 `line_visits` -> app stateRowsParts.ts:643 -> exactRows.ts:32 (rows, ExactStops.tsx:58) and :63 `platPin` (max over copies, unchanged); polylines.rs:754; onetrack.rs:246 -> :273 and :308-310 (through `drop_station`, runs.rs:297; other callers lines.rs:1400, runs_tests.rs:289); passing.rs:449; runs.rs:129-187 counts; cycle.rs:284 `stop_nodes`. Unaffected: cycle.rs:435-442 and :276 (skip firsts); onetrack.rs:253, :276; validate.rs:340; invariants.rs:228; mend.rs:53 (both sides normalised); platforms.rs:847 (moves both copies) |
| `route_exact_hops` first-stop pin | net/paths.rs:1159-1199 | platforms.rs:390-391 `route_runs` only, which T-5916 deletes |
| Duplicate check | runs.rs:162 | runs.rs:210 `new_dup_refused` -> crossovers.rs:1870, :2308; platforms.rs:461, :570, :588; exact_tests.rs:1398-1416, :1919 |

## Deletes
- runs.rs: `free_passed_ends`; `exact_platform_counts`' `same_plat` subtraction; `share_ends`' copy of the pin onto the
  departing copy.
- wasm/platforms.rs: `settle_edit`'s `free_passed_ends` call and doc clause.
- docs/track-rules.md: row E21; "(target: T-6030, ...)" in the top paragraph.

## What the player will see
On an exact stops line, opening a loop (right click "Open loop", or the line panel's button) keeps the way back as it
was: each stop the trains made coming back down a turned line's stem keeps its platform. Before, those platforms were
forgotten and the game picked new ones, so trains could come back on another track. The loop's far stop, where the
trains now turn, keeps the platform the lap arrived on; the stops only reached going round get platforms picked by the
game on the way back, as before. On a ring set both ways,
the first stop of the opened line now turns trains on the platform the way back arrived on, not the one the ring left
from. On a normal line, a platform picked by its circle on the way back of a turned line stays picked when it is opened.
The shared-end change has nothing to see: platforms, circles and the stop list look as now. No new player text. One
changelog item (lines, `--fix`). No ack.

## Edit time
Less work: `free_passed_ends`' pass per candidate goes; `share_ends` and the duplicate count cost the same. `opened` is
one pass over one line's stops, at the open click only. No new scan, no skipped cache, no whole-save work.

## Derived state
None new. The departing copy's platform stays the mirror `share_ends` writes at every `set_line`, as today; its pin
is no longer copied. `CycleInput::of` keeps its `share_ends` view.

## Tests
- **Guard L** (wasm/turn_tests.rs; fixture `teardrop()` as `t6017_exact_loop_turn_keeps_return_pins`): exact line
  a0-b-m-k; pin run 1's m to a platform the router would not choose (a platform click on the open line, or the stored
  runs written through `Op::Line`); `turn_end(id, m)`; `open_loop(id)` returns 0. Run 0 equals the lap's first four
  copies; run 1's m, b and a0 equal the lap's way-back copies (node, side, place, Pinned). Premise on master: fails at
  m. If the shape needs a station with two platforms that way and teardrop has none, pick one from docs/test-scenes.md;
  no premise in 2 tries: stop and report the shape needed.
- **Guard S** (wasm/exact_tests.rs; fixture `straight_on(api_no_auto(), 2, ...)` with West, Mid, East as
  `t6019_exact_end_click_keeps_far_end`, East added by a platform click past Mid): run 0's Mid keeps its side, place
  and pin; run 1's Mid is Pinned on the side its route arrives at from East; run 0's first and run 1's first are Auto.
  Premise on master: the last assert fails (both copies are stored Pinned).
- **Rewritten** (assert "every stop but a departing copy", reason in notes/T-6030.md): runs_tests.rs:300,
  exact_tests.rs:550, mend_tests.rs:116, world/impact_tests.rs:795-796, and any other full-suite failure that asserts
  a run's first stop on an open line is Pinned or equals `RunStop::pinned(..)`.
- **Load** (save/tests.rs, old-level pattern of the T-6029 one-way part, `decode_read_at`): an exact line saved not
  running with both end copies Pinned loads with its departing copies Auto and its arriving copies Pinned.
- **Must pass unchanged:** stop_edit_tests.rs `t5685_click_path_is_the_commit` (E21's check), exact_tests.rs
  `t6019_exact_end_click_keeps_far_end`, the duplicate tests at :1377-1416 and :1919, wasm/tests.rs
  `t5545_pin_with_twin_moves_both_copies_of_shared_end`, turn_tests.rs `t6017_exact_loop_turn_keeps_return_pins` (a
  balloon, unchanged branch), stand_in_tests (the stand-in tap at an end).

## Docs
- track-rules.md: R22 "At a shared end of an open line, the pin is stored on the arriving copy; the departing copy
  mirrors it unpinned." (code `runs.rs` `share_ends`, `end_pin`; check adds Guard S). E21 goes. R48 "every stop of it is
  pinned (a shared end once, R22), and opening or turning a loop keeps its way-back pins" (check adds Guard L).
- track-and-service.md: "Exact stops" (:1654-1656), the E21 sentence becomes the R22 one; "A loop stops at every pass"
  (:1809-1810), `open_loop` "keeping the way back's stops as stored".
- DECISIONS.md Track: one line (pin stored on the arriving copy; E21 gone). notes/T-6030.md: premises and results.

## Production files
runs.rs, wasm/lines.rs, wasm/platforms.rs, passing.rs, wasm/polylines.rs, net/cycle.rs, save/decode.rs,
save/migrate_runs.rs, wasm/turn_tests.rs, wasm/exact_tests.rs, save/tests.rs, runs_tests.rs, wasm/mend_tests.rs, world/impact_tests.rs, docs/track-rules.md,
docs/track-and-service.md, DECISIONS.md, changelog/next.json (`tools/changelog.py add`), notes/T-6030.md.

## Overlap
- **T-5916 (building):** wasm/platforms.rs (it deletes `route_runs`, the one production reader of a first stop's pin in
  `route_exact_hops`, and rewrites `choose_runs`, which calls `settle_edit`) and wasm/lines.rs (`best_runs` only; this
  plan edits `open_loop` and `line_visits`). Order decided: T-6030 builds after T-5916 lands.
- **T-6040** adds a step to `settle_edit`; this deletes one line there. One at a time, rebase.
- **T-6023** edits `autofill_in`; this plan does not.

## Done command, stop rules, fixtures
- Premises first (Guards L and S) on unfixed code, as above.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` once at the end; failures in the "Rewritten"
  kind are rewritten; any other: stop and report the first failing assert. If the shared-end half (Invariant 2) fails
  outside that kind, back it out, land Guard L's half alone, and report T-5988 as left with what failed.
- `agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture` before and after: running and stopped
  counts equal (old saves load with departing copies un-pinned).
- `node trainworld/checks/track-rules.mjs --enforce`; `node trainworld/checks/gates.mjs --change fix`.
- Budget: "Trip figures, sim" with `--full`. No WASM build or app typecheck (no app edit). The NYC figure diff at
  landing should show no change (no route moves except opened loops); it can be skipped.

## Estimate and builder
- Similar landings, launch to landing: t6029 59 min (+126/-109); t6017 70 min (+93/-91); t6019 46 min (+7/-67)
  (launches.jsonl:630, landings.jsonl:421-439).
- This: about +130/-60 (three helpers, one deleted repair, a few one-line readers, two load calls, three guards,
  about six rewritten asserts, docs), two full-suite runs: **about 85 min**, one landing. Gemini Neon.

edit time ok
derived state: none new
visible: opening a loop keeps its way back's platforms; nothing visible from storing the end's pin once
gaps: a balloon's first and closing copies stay two pinned copies (no edit makes them a through stop but opening, which this covers); a departing copy moved inside its run carries a stale platform until it routes, which the duplicate count and its dead-end subtraction now skip
VERDICT: simplest

## Neon's check, folded in
notes/T-6030-check.md (PASS WITH FIXES), all five taken:
1. onetrack.rs:246 via `drop_station` at :273 also splits a shared end: fixed once in `drop_station` (a departing copy
   follows its arriving copy), which covers :310 too, instead of passing `end_pin` to both callers.
2. Broken old lines and pastes skip `share_ends` (load.rs:163): `share_ends` on every decoded line in decode.rs and
   migrate_runs.rs, with a load test.
3. The departing-copy test carries `share_ends`' guards (not a closed loop, both runs 2 stops or more), in one helper.
4. The dead-end subtraction in `exact_stops_has_new_dup` counts Pinned stops only.
5. `CycleRuns::stop_nodes` skips first stops. Plus the "What the player will see" slip: the far stop keeps its pin on
   run 0.
