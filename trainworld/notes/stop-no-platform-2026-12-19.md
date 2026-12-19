# Stops with no platform (2026-12-19)

Read-only answer to her 12-19 question, against master. Nothing run. Related: notes/T-7152-plan.md (landing A),
notes/exact-stops-add-2026-12-19.md, T-7164 (circles from further out).

## For Anita

- A stop has no platform only while its line has no route. When a line routes, the game writes in the platform the
  trains use during the same edit, so on a running line you never see it. On a line with no route it stays until the
  line routes or you click a platform circle.
- How you get one: clicking a station's merged circle zoomed out (platform circles not showing), as a plain click or
  after "Add a stop after"; adding a station the line passes from the line panel or the group grid; shift-clicking a
  one-way stop to make it both ways again; turning on "Use exact stops" for a line that has no route yet; the first stop
  of a new line clicked zoomed out (a one-stop line can't route); taking out an end stop so the line stops routing (the
  new end has none); old saves of lines that weren't routed.
- Deleting a platform's track doesn't do it: the stops on that platform are taken out with it. A station with no track
  can't be a train stop (only ports and bus stations are off track, and train lines can't stop there).
- Circles from 2 zoom levels further out (T-7164) remove the commonest case, a zoomed-out click at middle zooms. The
  merged circle further out, the panel adds, the shift-click, the toggle, the removal and old saves remain.
- Proposal: a stop always has a platform. When you click a station rather than a platform, the game picks one at
  once, the platform facing the way the line comes from the previous stop, and shows it as chosen automatically
  (dashed ring, as today). The first route that uses the other platform moves it there and fixes it; clicking the other
  circle moves it too. You'd see a number on one platform right after a zoomed-out click, never on both.
- Cost: one landing, about 60-80 minutes, no change to the save format. It makes T-7152's first landing unneeded.

## Where blanks come from (master)

"No platform" = side 2 (`EXACT_ONLY`) at a station with two sides, or no place at a `by_track` station. Side 2 also
means a true one-way-only station (`platform_sides` gives `[ONLY]`); there it is the right value.

| Player act | Writer | Fixed by |
|---|---|---|
| "+ after", click on the merged station circle (side null) | app `map/lineTool.ts` onClick :60, :67 sends side 2, place 255; `wasm/platforms.rs#add_exact_stop_after` stores `RunStop::pinned(st, 2, None)` | `runs.rs#settle_auto` Pinned-blank branches (:815, :836), same commit, only if that run routes |
| Plain click on the merged circle, exact line | `lineTool.ts:113` toggleStop, `wasm/lines.rs#add_stop` / `best_runs` / `slot_cands` give Auto blanks via `runs.rs#autofill_in` | `settle_auto` Auto branch (pins it); unrouted adds are refused today except one-stop lines (`platforms.rs#commit_order` one_station branch, stays blank) |
| Line panel / group grid "add passed station" | `wasm/lines.rs#stop_passed` pins `EXACT_ONLY, None` | `settle_auto`, same commit |
| Shift-click a one-way stop back to both ways | `wasm/lines.rs#served_both_ways` | `settle_auto` |
| "Use exact stops" on an unrouted line | `wasm/lines.rs#set_line_exact` pins every Auto blank (settles only if `path` non-empty) | next routed commit |
| End stop taken out | `runs.rs#share_new_end`, `#reclose_exact_loop`, `#opened` (new end, loop copies) | `settle_auto` / `net/cycle.rs#apply_runs` `fill_first_exact_stop`; stays if the removal leaves no route (`platforms.rs#commit_order` removal fallback, `#unrouted`) |
| Role change in autofill, new return lap | `runs.rs#autofill_in` keep_role (:539), `#seed_empty_lap1` | `settle_auto`, same commit |
| Old save | `save/migrate_runs.rs#derive_run_exact_stops` (unrouted lines) | `world/load.rs` settle_auto at load, if the line routes |
| Normal line, tap at a complex node both sides serve | `wasm/lines.rs#add_stop` -> `platforms.rs#pin_with_twin` side 2 | never (normal lines: "this node, any side"; out of scope) |

`settle_auto` skips a run with an empty path, a run whose other run is unrouted (`in_unknown`), and stops the route
doesn't serve. So "transitory" holds exactly on routed lines. Track removal: R88/R35 (`wasm/links.rs#delete_pick`,
`wasm/lines.rs#removal_runs`) drop the stops, never blank them.

## Proposal: no exact stop is ever blank

Invariant: on an exact line every stop names a side (and a place at a `by_track` station), except at a station whose
only side is `ONLY`.

- One picker in runs.rs (`provisional_platform(net, run, i)`): the side whose `platforms.rs#heading` best matches the
  straight-line bearing from the previous stop (the next stop for a first stop), first place on that side
  (`side_places`). Stored as `Pin::Auto` with that side and place, so routing stays free and the existing `settle_auto`
  Auto branch replaces and pins it on the first route. No new state, no second flag.
- Click writers call it instead of writing blanks: `add_exact_stop_after` (side 2 given), `stop_passed`,
  `served_both_ways`, `set_line_exact`, the one-stop `commit_order` branch.
- Structural writers (`share_new_end`, `reclose_exact_loop`, `opened`, `autofill_in` keep_role, `seed_empty_lap1`)
  blank on purpose, since the right platform there is the route's (a circle's first copy is its leave side). Every
  commit ends in `settle_auto` (routed) or `platforms.rs#unrouted` (not routed): the picker goes in `unrouted` for exact
  lines, so those are filled in the same commit either way. T-7152 B's `commit_unrouted` goes through `unrouted` too.
- Load: `world/load.rs` runs the picker beside its `settle_auto` for exact lines still blank. No save format change;
  only unrouted exact lines in old saves change, so `checks/held-saves.mjs` runs at landing.
- Then delete `settle_auto`'s Pinned-blank branches (:815-820, :836-841) and the blank case of `runs.rs#matches_plat`
  (`s.side == EXACT_ONLY` matching both sides, the `first_place` fallback) for exact lines. T-7152 A's "no platform yet
  lights nothing" predicate has nothing to test; A shrinks to the `platOn` guess change in `stopMarkers.ts` or goes.
- Lights: `wasm/platforms.rs#lights` and `app/src/map/stopMarkers.ts#platsFrom` need no change; an Auto stop with a side
  lights that side only, with the dashed "chosen automatically" ring.
- Risk: on an unrouted line the bearing pick can be the wrong side; it is Auto, so the first route moves it, and a
  platform click moves it (`platforms.rs#move_target`). Normal lines are untouched.
- Tests: plats_tests.rs, a zoomed-out "+ after" on an unrouted exact line at a two-sided station lights one side with
  one number; exact_tests.rs `t6017_exact_station_click_pins_and_breaks` and the ignored `t6205_...` real-save invariant.
- Files: `sim/src/track/runs.rs`, `wasm/platforms.rs`, `wasm/lines.rs`, `world/load.rs`, tests, docs/track-rules.md R48
  and R71, docs/ui-building.md "Exact stops". About 60-80 min, one landing, best in place of T-7152 A and before B.

## T-7164: circle zoom

The minimum zoom is `PLAT_BUTTON_ZOOM = 14.5` in `app/src/map/stopCircleLayout.ts`, read only by
`stopCircleLayout.ts#platsFit` (exact: one circle shows at every zoom, more need zoom >= 14.5), called from
`stopMarkers.ts` marker layout (:809). `lineTool.ts:109` (`StopMarkers#hasPlats`) refuses a station click wherever
circles show, so lowering it for exact lines (12.5) moves the zoomed-out blank click below 12.5. Platform rectangles
fade in at 14.5-15.5 separately (`map/rendererDraw.ts:584`, `map/stationCull.ts`), so circles at 12.5 sit on a station
drawn without platforms; ui-building.md "Exact stops" says "from zoom 14.5" and changes with it.
