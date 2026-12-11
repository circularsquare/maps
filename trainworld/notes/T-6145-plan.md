# T-6145 plan, second landing: her 1.4 cm banner, and the ramp-hold lead

Written 12-11 against master 8016afa9a, read only; nothing run. Replaces the first landing's plan (git c04e64396, checked
in notes/T-6145-check.md), which landed as fa56ecc1e: both 0.05% radius-shaving loops are gone (`net/paths.rs`
`split_plan_in`, `bridge.rs` `settle`). Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/`.

## What is left, and the explanation from code
- **Her banner is the deleted loop.** Her 8800 build at 08:53 was 0a5fb3ce2, an ancestor of fa56ecc1e that still has
  both loops (`git show 0a5fb3ce2:.../net/paths.rs` line 670, `bridge.rs` line 619). Ids: a save renumbers pieces
  densely (`save.rs` line 1), so her live piece 894 with end node 998 is most likely the save's `e882` (a=998).
- **Why her save didn't reproduce it.** One loop round takes 0.05% off the radius: 0.555 m on R 1110. With the PI and
  legs fixed, the arc's middle moves dR x (sec(turn/2) - 1). On a corner turning 0.45 rad (26 degrees) that is 1.43 cm,
  her figure. The saved `e882` is 11 tangent arcs of R about 1110 in 1,164 m, about 0.095 rad each: 0.6 mm a round.
  The 11 equal arcs are what repeated splits inside one wide arc leave behind (each `Op::Split` inside an arc gives
  two PIs at the arc's radius; a join keeps them). So before her edit the curve had fewer, wider corners. The save was
  written after the edit and its later rejoins, which is why the T-6145 step 1 printout (notes/T-6145.md) moved under 1 mm.
- **The orchestrator's lead, read:** `bridge.rs` `settle` accepts a rebuilt alignment up to 25 cm off the old one.
  With `along` false (only `hold_ramps`, bridge.rs:307 and :311) that is a lateral distance, 25 times I3's 1 cm. But
  nothing in `build` should come near it: kept corners keep their PI and `floor_mm` of their fitted radius
  (bridge.rs:533), and `slice` gives each cut of an arc a quantised PI with ground radius `rp / merc_k(arc middle)`
  (bridge.rs:602-604). That matches the scale the fit reads a radius at (geom.rs `fit_capped` 322-333, the arc's
  middle), so a hold should move a rail about 1 mm. No test runs a split through `hold_ramps` any more: since R41,
  stations don't split pieces, so `t4112_a_station_far_from_a_ramp_leaves_it_where_it_was` and
  `anchor_tests.rs` `t4112_a_station_on_a_curve_keeps_the_ramp_where_it_was` never reach it.

## Simplest model and invariant
- **Invariant (R7, checked by I3):** a split keeps the parent's alignment. Each part's PIs are quantised points of
  the parent, and each corner's radius goes through the fit's own scale rule. Every rebuilt part therefore lies within
  the 1 mm grid of the parent. The 25 cm in `settle` is a guard nothing reaches; it is not a tolerance anything uses.
- **Store once:** already true since fa56ecc1e. Radii are stored once on the PIs. The fit narrows a set radius by
  exactly the room it lacks (T-1895). No repair step is left on the split path. So this landing changes no
  production code. It runs the one claim still open (a ramp hold moves no rail) and writes the explanation down.
- **Why not tighten `settle` to 1 cm now:** if a hold failed the tighter check, `split_plan_in` (paths.rs:668) would
  keep the unheld part, and its ramp would slide along the track. That is T-4112's fault (track at ground level over
  water), worse than a hidden centimetre. Change it only if step 2 shows a hold moving a rail. Then stop and report.

## Steps
1. **Her save, one print (2 min).** In `wasm/mend_tests.rs` `t6145_her_moigu_curve_split`, also print `e882`'s
   `ramp_spans`, the `edge_a` of `e873`, `e878` and `e882`, and `frame.scaled()`. Expected: no ramp on `e882`, so
   `hold_ramps` was never on her path, and scaled true (her coordinates are Web Mercator metres). Record in notes/T-6145.md.
2. **The lead as a test.** New `wasm/t4112_tests.rs` `t6145_a_point_on_a_ramped_curve_moves_no_rail`, using the
   scene from `t4112_a_station_far_from_a_ramp_leaves_it_where_it_was` (Mercator, high-speed curve onto a bridge,
   ramp held by the curve's PI). It runs at two places: that test's own (-73.985, 40.758) and Tallinn (24.75, 59.42).
   Make `api` and `base` take the lon and lat (test-local helpers only).
   - At each of s = 900, 3000, 5000, 6900, call `a.add_point(p, x, y)` (one `Op::Split`, under I3 like every test
     edit: invariants_tests.rs lines 9-10), then undo.
   - It must show: the add returns 0; no I3 (a break fails the edit by itself); the ramp's height moved less than 5 cm
     (the file's `moved`); and the worst lateral move of the old alignment, sampled every 10 m against the nearest
     live piece (`project(...).1` over `k_at(y)`), under 0.01 m ground. Print the worst lateral move per latitude and s.
   - Check once, with a temporary `eprintln!` in `bridge.rs` `hold_ramps` that you remove before reporting, that each
     latitude reaches `hold_ramps` at least once. If one never does, scale that latitude's plane offsets by
     `merc_k(y) / merc_k(y at 40.758)`, so the ground shape matches.
   - **Stop rule:** if any case breaks I3 or moves a rail 1 cm or more, stop and report the printout. The lead is
     then real, and the fix (inside `build`/`slice`, not the tolerance) needs its own plan.
3. **Docs and notes.** `trainworld/docs/track-rules.md` R7: no change to the rule; add the step 2 test to the Check
   column. notes/T-6145.md gets a short "Her banner" section (copy the first section above, with the step 1
   printout). `trainworld/docs/test-scenes.md`, day-107 row: add "written after the banner edit and its rejoins; the
   curve's wide corners were already cut into 11, so it can't reproduce a loop-sized move".

## Readers, from a search (master 8016afa9a)
| Thing | Readers | Owner |
|---|---|---|
| `hold_ramps` | net/paths.rs:667 only (`split_plan_in`) | bridge.rs |
| `build(.., along = false)` | bridge.rs:307 and :311 (both in `hold_ramps`) | bridge.rs |
| `settle`'s 0.25 m | bridge.rs:550 (`build`); `along` true from bridge.rs:226 and :252 (bridges, chainage drift on Mercator arcs) | bridge.rs |
| `RAIL_KEPT_M` (1 cm) | invariants.rs:498 only | invariants.rs |
| `split_plan` parts | unchanged from the first plan's table (world/ops.rs:804 and the node-only readers) | net/paths.rs |

Nothing moves in this landing; the table only shows the test covers every way into the hold.

## Deletes
None. The two loops went in fa56ecc1e. The temporary `eprintln!` from step 2 is removed before the report.

## What the player will see
Nothing. The banner was 8800 only and its cause is already gone from master. No player text, no changelog item.

## Edit time
Unchanged; no production code.

## Derived state
None added. Radii stay stored once on the PIs.

## Production files
- None changed. Test and docs files: trainworld/sim/src/track/wasm/t4112_tests.rs#t6145_a_point_on_a_ramped_curve_moves_no_rail#api#base,
  trainworld/sim/src/track/wasm/mend_tests.rs#t6145_her_moigu_curve_split, trainworld/docs/track-rules.md (R7 Check),
  trainworld/docs/test-scenes.md (Her saves), trainworld/notes/T-6145.md.

## Done command and tests
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6145_her_moigu_curve_split -- --ignored --nocapture`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6145_a_point_on_a_ramped_curve_moves_no_rail -- --nocapture`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (the t4112, t6111 and t6145 tests, `merc_tests.rs` included).
- `node trainworld/checks/gates.mjs --change tooling` (tests and docs only). No WASM build, no typecheck, no benchmarks.
- Fixtures: her day-107 save (`artifacts/trainworld/scratch/t6145/fetched/trainsworld-helsinki-day-107.save`, already
  read by the ignored test); the T-4112 scene in `wasm/t4112_tests.rs`.
- Expected to change: no existing test.
- Budget: the "Trip figures, sim" row without `--full` (no routes or capacity move); 0 game minutes.

## Estimate and builder
About 30 min, Gemini Neon. Nearest finished: this task's own runs (step 1 on her save, 47 min including a stop and a
question; the fix landing, 2 min continued) and T-6111c (37 min for +46/-23 lines). This is one test of about 40 lines,
a 4-line print and 3 doc lines.

## Also seen (not this task)
- `split_plan_in` works out a half's radius at three scales: the parent arc's mean (`ground_radius`, paths.rs:561), the
  PI's own `k_at` (`fits`, paths.rs:585-586), and the fit's arc middle when read back. On a wide Mercator arc that
  leaves a millimetre or two, inside the 1 cm goal (her save: 0.46-0.99 mm). One helper for the fit's scale rule would
  fold it. A player would see nothing, so no task.
- A join that undoes a split inside an arc keeps both split PIs, so every crossover laid and cleaned up adds corners
  (her `e882`: 11). A player sees nothing; worth a look only if edit time on long-played saves shows it.

VERDICT: simplest. It is a check-only landing because the store-once model already holds since fa56ecc1e. The only
simpler path is closing T-6145 on the explanation above with no landing, which leaves the orchestrator's `settle` lead
unrun and the ramp-hold path with no test under I3.
