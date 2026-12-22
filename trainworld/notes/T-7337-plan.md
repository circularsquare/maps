# T-7337 plan: a running line takes drawn track when it is constructed

**Built in tree t7404 with T-7404 (orchestrator, 12-21 22:45), and lands with it.** 'Start after T-7404 lands' no longer holds.

**Plan check 12-21 (notes/T-7337-check.md): pass with the fixes listed there, which win over the steps below.** Starts after T-7404 lands, never beside T-7339.

Read against master (last sim commit 8f9a31402), by reading only: no test, build or game run was done. Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/`.

**It does what she asked and makes no goal less true.** Goal T2, "Laying or deleting a track only affects that track", becomes truer. It adds no refusal, no undone edit and no track rule.

**Start after T-7404 lands**, because it changes the same comparison in `rederive_ops`. Don't run it beside T-7339, which also edits wasm/links.rs.

## 1. Is it still true on master? Yes
- A passing test asserts it. `t7334_kept_quickest_drawn_xo` (wasm/tram_tests.rs:1628) draws a crossover on a running line's track. At :1645 it expects "running line moves onto quicker drawn crossover".
- **Cause:** in `rederive_ops` (world/impact.rs:358), a line that may be shortened (`Why::Bridged`) is routed with `View::of_quickest`, which counts blueprint track as usable. Every other reason uses `View::of_built`. Nothing there asks whether the line is running.
- **Changing the view alone isn't enough.** Construct never asks the question: `manual_xo` is only set by drawing (wasm/draw.rs:720), and a crossover already drawn is not a new piece. The line would never take it.

## 2. Simplest model
**Invariant: drawn track counts for a planned line when it is drawn, and for a running line when it is constructed.** Each line is asked "does this save a second or more?" once, in the edit where the track becomes usable for it.

- Nothing is stored or repaired. Whether a crossover was laid as one is already saved on its track record (`Tracks::is_crossover`), and automatic ones are already known (`is_auto_turnback`).
- **Why nothing simpler works**
  - Changing only the view: the line never takes the crossover.
  - Dropping the question: planned lines stop taking drawn crossovers (`t7319_drawn_crossover_moves_planned_line_off_past_turn`).
  - Asking every running line at each Construct: lines would move onto new bypasses, against T2.
- **Track rules:** 0 rows added, removed or reworded. R33 already says "a built line keeps its route until they are constructed". Its check column is full at five tests, one of them `t7334_built_route_first_through_construct_and_delete`, so the new cases go inside that test.

## 3. Changes
**world/impact.rs**
- `rederive_ops`: one view for every reason, `View::of_built`. Keep T-7404's plain seconds on both sides of the comparison.
- `Frozen::capture`: `cycle_s` uses `View::of_built` too, and is filled when the crossover list below isn't empty.
- `OpInfo` and `op_info`: add `built_up`, the existing pieces whose count of built tracks rises in this edit. Compare with `built_tracks`. `follow_cuts` carries it across splits as it does `laid`. Remove `new_edges`.
- `affected_lines`, the `Bridged` block:
  - Crossovers come from the list the edit passes in. The existing one-track and `crossover(..)` filter stays.
  - A crossover counts for a line only when "the crossover is built" equals "the line was running before the edit".
  - For grown pieces, a running line reads `built_up` and a planned line reads `laid`.

**`manual_xo` becomes a list** of the player-drawn crossovers this edit lays or builds, renamed `drawn_xos`.
- Declared in world.rs and passed through `apply_checked_core` (world/history.rs) and `apply_rerouted_inner` (world/reroute.rs).
- `add_route` (wasm/draw.rs) sets it to `route_pieces` when the route is a crossover.
- `construct_run_ops` (wasm/links.rs) sets it just before its commit and clears it after. It holds the unbuilt pieces in the ops that are marked `is_crossover` and are not `is_auto_turnback`. Work it out before `construct_batch` takes the ops, and leave `construct_batch` alone.

**Left as they are**
- Automatic crossovers never move another line, at the draw or at Construct (T-5417). Leaving Edit stops builds them through its own commit (`finalize_line_crossovers`), so they are never on the list.
- Dry runs ignore the list, as they ignore the flag today. The Construct quote is unaffected because a route change costs nothing.

## 4. Readers (searched on master; search again after T-7404)

| Thing | Owner | Readers |
|---|---|---|
| `manual_xo` | world.rs:774 | wasm/draw.rs:720, :722; world/history.rs:1531, :1535, :1564; world/reroute.rs:144, :189, :261; world/impact.rs:40, :60, :242, :311; set at start in world/load.rs:35 |
| `new_edges` (goes) | world/impact.rs:120 | impact.rs:163, :173, :199, :312 |
| `laid` | world/impact.rs:121 | impact.rs:133, :138-139, :160, :199, :317-318, :329 |
| `cycle_s` | world/impact.rs:36 | impact.rs:59, :63, :365 |
| `Why::Bridged` | world/impact.rs:20 | impact.rs:330, :358, :370, :406, :430 |
| `Impact::Bridged` | world/impact.rs:12 | impact.rs:430, :450, :454; wasm/links.rs:786 |
| `View::of_quickest` | net.rs:50 | go: impact.rs:61, :358. Stay: wasm/route_search.rs:126; wasm/saves.rs:84, :169; world/load.rs:134, :193 |
| `is_auto_turnback` | wasm/crossovers.rs:815 | wasm/crossovers.rs:812; wasm/gap.rs:579, :779-780; wasm/lines.rs:624; wasm/saves.rs:577; new: `construct_run_ops` |

No reader of the `Bridged` row was found in `trainworld/app/src`.

## Deletes
- `OpInfo::new_edges` and both places that fill it.
- The special view for `Bridged` in `rederive_ops`, and `of_quickest` in `Frozen::capture`.
- The true/false `manual_xo`.
- The old expected result and name of `t7334_kept_quickest_drawn_xo`.

No old path stays beside the new one, and there is no follow-up landing. The save format doesn't change. A save made while a line was already waiting on a drawn crossover opens as it was, and starts at Construct as today.

## What the player will see
**Before:** you draw a crossover that would save a running line time. The line switches to it at once and its trains stop until you construct it. The line panel's round trip is the one over the unbuilt crossover.

**After:** trains keep running. While the crossover is only planned, the round trip shown stays the one trains run now. When you construct it, the line switches and the shorter round trip shows. Added track works the same way. Planned lines still take a drawn crossover at once.

No new text in the game. Changelog (track, `--fix`): "Drawing a crossover or adding track no longer stops a running line. The line uses it once it's constructed."

## Not asked for
1. Should the game show how many seconds a planned crossover would save a running line?
2. Should a running line take a quicker bypass when you construct it? Today it stays on its route.
3. Should a running line look again when you construct track that only continues from the end of its track? Today drawing that can move the line and stop it. After this plan the line stays put until edited, unless a drawn crossover it can use is constructed too.

## 5. Edit time and derived state
- **Drawing** does fewer route searches, since running lines are skipped.
- **Construct** gains searches only for running lines on a piece that gains a built track, or using both tracks a drawn crossover joins. There is no new whole-world scan and no whole-save work. Previews are unchanged.
- **Derived state:** none.

## 6. Tests
All new cases go in wasm/tram_tests.rs, called from `t7334_built_route_first_through_construct_and_delete`.

1. **Drawn crossover** (the scene of `t7334_kept_quickest_drawn_xo`, renamed). This is the one approved change of expected result.
   - After the draw: same route both ways, still running, all its track built, same round trip.
   - After Construct all: it runs on the drawn crossover with a shorter round trip, and the quote equals the spend.
2. **Saved and reloaded** between the draw and Construct: same result.
3. **Automatic crossover:** same scene, with the crossover registered as automatic (as wasm/turns_tests.rs:652 does). Construct leaves the line on its route.
4. **Added track:** a running line whose piece gains a track with `add_track`. The line runs throughout, and after Construct it runs on built track.

**Must pass unchanged**
- `t7319_drawn_crossover_moves_planned_line_off_past_turn`
- `t7403_locals_use_passing_tracks_built_later`
- The exact impact rows at overtake/tests.rs:638
- `t6565_drawn_crossover_on_running_line_owes_nothing`
- `t5417_no_silent_change`
- The loaded-loop tests in wasm/passloop_tests.rs

**Stop and report if**
- any other test's expected result would have to change;
- `held-saves.mjs` shows a route that differs from master's in the same run. On load, running lines are now asked only where a piece gains a built track, not where it only gains a join;
- test 4's scene doesn't work in 2 tries (report its shape).

## 7. Done command
1. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
2. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
3. `node trainworld/checks/held-saves.mjs --landing --new trainworld/app/src/wasm/track`
4. `npm run check --prefix trainworld/app`
5. One game run with one screenshot: a running line with a planned quicker crossover, trains moving
6. `node trainworld/checks/gates.mjs --change fix`

Budget row: "Trip figures, sim", with the full suite because routes move. The orchestrator runs the New York figure comparison at landing.

**For plan-check question 6:** on master, test 1's new expectation fails, as :1645 shows. I expect test 3 to pass on master. Test 4 hasn't been tried there.

## Production files
- `trainworld/sim/src/track/world/impact.rs#capture#follow_cuts#op_info#affected_lines#rederive_ops#frozen_past` (also the `OpInfo` and `Frozen` structs)
- `trainworld/sim/src/track/world.rs#TrackWorld` (the field)
- `trainworld/sim/src/track/world/load.rs` (the field's starting value; name the function from the search)
- `trainworld/sim/src/track/world/history.rs#apply_checked_core`
- `trainworld/sim/src/track/world/reroute.rs#apply_rerouted_inner`
- `trainworld/sim/src/track/wasm/draw.rs#add_route`
- `trainworld/sim/src/track/wasm/links.rs#construct_run_ops`
- `trainworld/sim/src/track/wasm/tram_tests.rs#t7334_built_route_first_through_construct_and_delete#t7334_kept_quickest_drawn_xo` (renamed), plus new functions for tests 3 and 4
- `trainworld/docs/track-rules.md` (R33's code column only: add `construct_run_ops`)
- `trainworld/notes/T-7339-plan.md` (drop its warning that drawing the bypass crossover "moves the line at once (T-7337)")

## Estimate
**About 75 min, Opus, one landing.** The closest finished task is T-7334: planned at 70 min, +134/-61 lines, nine test runs. This one is smaller but touches the load path. If it runs over, land tests 1-3 with the crossover part first, and make added track (`built_up`, test 4) its own task.

VERDICT: simplest
