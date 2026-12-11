# T-6170 plan: a branch clicked on a station's curve moves past it

**Orchestrator 13's call mid-build (12-11 ~14:20, after the close check refused the `pushed_at_node` retry):** the
retry is gone; instead `wasm/stroke.rs` `locate_or_stop` takes the slide's direction and snaps a slid landing to a
joint only forward, away from the station, never back into the curve it was moved out of. That is the one-reach rule
applied to the snap (the landing the reach picked is not undone by a snap), not a new placement rule; part of this plan.

**Orchestrator 11's call before build (12-11; notes/T-6170-check.md, PASS WITH FIXES):** fix every gap the check lists,
and use its text pass's wording for the new string: `issues.stationCurve` = "Track can't split or narrow where a
station's tracks curve apart." (one sentence; a refusal says what is in the way).

Written 12-11 against master 917cc6953 from notes/branch-near-station-2026-12-11.md. Paths are under `trainworld/sim/src/track/` unless they start with `app/` or `docs/`. Nothing here was run. Rows enforced: R59 (refusal kept for what can't move), new E29 (exception to R59), R5 (its check column).

## Simplest model and invariant
- **One reach owns "where a branch near a station lands"**: `branch_end` lands a branch at the nearest point on the side `toward` lies that is at least `PLAT_TURNOUT_CLEAR` past the platform **and** where no station pushes a branching track (`spread_push_at` within 1e-6 of 0, the same test `opened_spreads` refuses on), plus `PLAT_TURNOUT_CLEAR`. A click anywhere inside that reach (platform, the 5 m, the S, a plain joint in the S) moves there. A click outside it is left alone.
- Today the slide target already adds the stored S (draw.rs, T-5880), but only on the anchor's own piece and only in the anchor arm, and the trigger window is platform + 5 m. Same rule, two windows: that is the fault, not the refusal.
- What still can't move keeps a refusal with its true cause: blocked past the curve -> `BranchNoRoom` (unchanged); a narrowing off an island's dead end (extended as is, never moved) -> a new `StationCurve` issue instead of `NoRoomToSpread`.
- Nothing stored changes; R59 itself stays until T-6121.

## Changes
- **wasm/draw.rs `branch_end`**
  - One local reach for station `n`, side and branching keys: platform reach + 5 m, or the far end of any of `n`'s pushes on those keys along the walk out (`platform_walk_from`), on every piece the walk crosses (the S carries onto the next piece one to one, T-6115), + 5 m, whichever is farther. Used by all of: the node-end filter and `anchors_near` (trigger window), the anchor arm's slide distance, the node-station arm (today platform + 5 only, so a node station's branch lands inside its S), and the clearance check after `locate_or_stop` (another station's reach, so a moved branch never lands in a second station's S and gets `BranchNoRoom` instead).
  - Owner lookup for a click on a plain joint or past the platform's margin: the station whose push on a branching key is non-zero at the clicked chainage (`spread_all().on(e)`), not only `platforms_on(e, 5 m)`. `End::Node` on a plain joint gets this lookup (today it returns unchanged).
  - `branch_slots` (closure) is read, not changed. Update the doc comment above `branch_end`.
- **net.rs `Issue`**: new `StationCurve { node }` (doc: a turnout or narrowing a station's pushed track meets on its curve, R59). Add it to the node arms of **wasm/copy.rs `named`** and **wasm/rebuild.rs** (the `at_node` match beside `BranchNoRoom`).
- **world/ops.rs `apply_spread_updates`**: `plan.refused` pushes `StationCurve`, not `NoRoomToSpread`. Update `refused`'s doc on the plan struct (same file).
- **app/src/game/issues.ts**: `StationCurve: () => t("issues.stationCurve")`. Not in `ROOM` (issues.ts) nor `LAYOUT_ISSUES` (toolParts.ts): those are station-tool placement.
- **app/src/i18n/messages/en.json, context.json**: the new key and its note; `issues.noRoomToSpread`'s note widened to also cover `bundle_ends` (a route of several tracks parting onto tracks not side by side, too short to ease apart). Other languages follow the usual pass (docs/localization.md); `node trainworld/checks/i18n.mjs` says if sources need the key.
- **wasm/route.rs `bundle_ends`**: no code change; its text "No room to spread out tracks here." fits (its tracks do spread apart).
- **Docs**: track-rules.md R59 unchanged; new row **E29** (exception to R59): "A branch drawn from track inside a station's curve is laid just past the curve." Code `wasm/draw.rs` `branch_end`; check `wasm/spread_tests.rs` `t5880_branch_on_station_s_moves_past_it`. R59's check column takes the new t5880 name; R5's drops t6113. track-and-service.md "Branching from a station": replace "5 m ... past the track's own platform end ... no blanket S-zone ban" with the one reach, and add the dead-end `StationCurve` refusal beside `BranchNoRoom`. DECISIONS.md, track area: one entry (orchestrator's call, acked): curve clicks move like platform clicks until T-6121. test-scenes.md "Her saves": the Sydney row below.

## Readers, from a search (owner in brackets)
- `branch_end` [wasm/draw.rs]: route.rs:699, :701 (`drawn_tail_merge`), :1129, :1137 (`route_op_as`). They take the moved end as now; no edit.
- `opened_spreads` refused list [ends.rs, unchanged]: reroute.rs:106 (edit plan), world/load.rs:209, :219, :232 (keeps refused turnouts as saved), wasm/mend.rs:124, spread_tests.rs:3472. No edit.
- Issue at ops.rs:209 [net.rs `Issue`]: issues.ts:41 (text), issues.ts:204 `ROOM`, toolParts.ts:55 `LAYOUT_ISSUES`, copy.rs:92, rebuild.rs:977.
- Tests that assert the refused path (all others asserting `NoRoomToSpread` are station placement, spread.rs, and keep it): spread_tests.rs:1528-1545 (`t5880_turnout_on_station_s_refused`), :3223-3226 (`t6115` step 4), offset_tests.rs:2618, :2633 (`t6113`), :2664 (`t6114`). Comments at offset_tests.rs:638, spread_tests.rs:2037 name the old refusal.

## Deletes
- `offset_tests.rs` `t6113_a_refused_ghost_starts_on_the_drawn_rails`: its branch from the joint in the S now moves, so there is no refused ghost left there; R5's refused-ghost claim stays with `t6114`. Its fixture's moved case is the new t5880.
- The two stale comments above; `NoRoomToSpread` from `apply_spread_updates`.

## What the player will see
- Her North Sydney case: a double (or single) drawn from track on the island's curve, or from a plain joint there, lays a plain junction just past the curve, as a click on the platform already does. No refusal; nothing existing moves.
- A single drawn off a double island's dead end is still refused, with the true reason. Where a junction or station blocks the spot past the curve: `BranchNoRoom`, unchanged.
- Strings (one new, none reworded):
  - new `issues.stationCurve` (refusal notice): "Track can't branch off where the station's tracks curve apart. Draw it farther from the platform." (reworks the diagnosis draft's "here: ..." colon into one sentence, per her no two-part lines; shown today as "No room to spread out tracks here.")
  - `issues.noRoomToSpread` unchanged; only its translator note.
- Changelog: one item, area track, `--fix`: "Track drawn from a station's curve branches just past the curve instead of being refused."

## Edit time and derived state
- **Edit time ok.** `branch_end` runs per pointer move (`drawn_tail_merge`) and per edit; the extra work is the station's stored pushes on the walked pieces (a handful) and `spread_all()`, which is cached. No new pass over the network.
- **Derived state: none.** Read from stored spreads and platforms on each call.

## Production files
- trainworld/sim/src/track/wasm/draw.rs#branch_end
- trainworld/sim/src/track/net.rs#Issue
- trainworld/sim/src/track/world/ops.rs#apply_spread_updates
- trainworld/sim/src/track/wasm/copy.rs#named
- trainworld/sim/src/track/wasm/rebuild.rs (the issue-to-node match beside `BranchNoRoom`)
- trainworld/app/src/game/issues.ts
- trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json
- Docs: docs/track-rules.md, docs/track-and-service.md, docs/test-scenes.md, DECISIONS.md

## Tests (written to these claims; a first unexpected failure stops and asks)
- **Rename and rewrite `t5880_turnout_on_station_s_refused` -> `t5880_branch_on_station_s_moves_past_it`** (deliberate: the refusal becomes a move). Same fixture. For 1 and 2 tracks, from the joint `j` and from an edge click 60 m past the platform end (her case): preview and edit accepted with no issue; the new junction is at least platform reach + 5 m out and every branching track's `spread_push_at` there is under 1e-6; the station's spread and all placed rails unchanged (`assert_rails_unchanged`). Second half (1-track off the island's dead end): still refused, now `StationCurve`, spread unchanged.
- **`t6115` step 4**: the pushed-slot branch from `nb` now moves. Before running, read the extension's length per tag and write the expectation: accepted with zero push at the junction where it fits past the S, else `BranchNoRoom`; never `StationCurve`/`NoRoomToSpread`.
- **`t6114`**: asserts `StationCurve`; the ghost claims unchanged.
- **Fixture**: the t5880 shape (double in two pieces, island at 900, joint 80 m past the platform), which matches her save; `api()` from the test file's start helpers. Game check: her save `artifacts/trainworld/scratch/t6170/fetched/trainsworld-sydney-day-3.save` (Victoria Cross, North Sydney): a double branched off the double about 60 m past the platform end lands past the curve; add it to test-scenes.md "Her saves" ("Victoria Cross island: a double branched 60 m past the platform was refused as No room to spread", T-6170).

## Done command and budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `npm run check --prefix trainworld/app`; `node trainworld/checks/i18n.mjs`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then one `play.mjs` run on the Sydney save (if refused for Neon, the orchestrator's builder runs it)
- `node trainworld/checks/gates.mjs --change fix`
- Budget: "App logic" (typecheck + 1 game run); no benchmarks, no figure diff (no routes or capacity change).

## Overlap
- **T-6150** (planned, not started) edits `branch_slots` inside `branch_end` (draw.rs:968-978, the opposite-way extra slot). Same function, different lines: whichever lands second rebases; T-6170 reads `branch_slots`' keys and must not change it.
- **T-6146** (tree t6146, running) edits net/conns.rs, which this plan doesn't touch.

## Estimate and builder
- Similar landings: T-6114b 54 min (+74 -111, a refusal and ghost fix in the same tests), T-6114 33 min (+64 -34), T-6115 30 min (+10 -8); T-5880's slide itself 68 min over two runs (+274 -181).
- About 150 lines changed plus one WASM build and game run: **75-90 min**. **Builder: Gemini Neon.**

VERDICT: simplest
edit time ok
derived state: none
visible: a branch on a station's curve lands just past it; the island dead-end narrowing refusal gets its own reason
gaps: R59 itself (T-6121, after 0.5); a curve click whose `toward` points back over the station moves to the far end, as platform clicks already do
