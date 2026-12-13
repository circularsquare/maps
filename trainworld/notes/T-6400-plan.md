# T-6400 plan: lines the load routes get the edit's crossover choice

**Mid-build call (orchestrator 6, 12-13 09:20, design round notes/T-6400-design2.md):** a two-way rail line keeps its return through a load only if that return passes the route and gap checks at the fill; every other two-way rail line the mend did not lay is laid again by the edit's writer at the end of the load. One push site: add the line to `load_routed` right after `if kept { continue; }` in world/load.rs `reload_with`, before any write. The worker's widening to every partner return is rejected (a passing return stays put). `load_routed` must be empty on a current save: assert it on the test's line 1 and print NYC's count in the step-1 redo (stop if not empty); relayed lines keep their pinned stops.

**Mid-build call (orchestrator 9, 12-13 09:45, r-c333a8f2):** the NYC fixture is an old save (its TWG1 header has no level field, so it loads as level 0), so 109 selected lines there is expected, not a failure. The "empty on a current save" check runs on a second load: load NYC, save it in the current format, load that save again, and `load_routed` must be empty there. Go on to the relay and its pinned-stop assertions.

**Mid-build call (orchestrator 9, 12-13 11:20, review claude-reviews/t6400-review.md):** with Auto-build crossovers off, the relay does only the forced existing-track write (no crossovers laid), the same as an edit with it off. The failing fixture compares against midday/afternoon counts real saves don't keep for three-row lines (encode.rs is correct): compare what a save round-trip keeps.

**Mid-build call (orchestrator 9, 12-13 09:55, notes/T-6400-diag.md):** the relay is right; the test's fixed crossover interval was wrong (a fresh edit lays this fixture's crossover on the arrival side, between the stations). The crossover assertion compares against a fresh edit of the same line on the same track: crossover end positions within 5 m. That is the task's own invariant (the load gives a re-routed line the crossovers an edit gives). Other assertions stay.

Written 12-13 against master 5e0759c3e (T-6333 landed as 151bb4b89). Paths are under `trainworld/sim/src/track/`.
Nothing here was run. Rule rows: R21 (one router, the quickest full round trip, stored once), D1 (a new crossover
must save more than 20 s), D6 (the load's mend).

## What the code says, plainly
- **A fresh edit and the load's mend already use the same search.** Both reach `lay_line` -> `lay_input` ->
  `Network::propose_cycle` (wasm/turns.rs). An edit passes `MidRun::UntilClosed` (wasm/crossovers.rs
  `run_line_turnbacks_core`); the mend passes `MidRun::Never` (wasm/mend.rs `mend_cycles`). For a line that already
  closes on existing track the two are the same: `UntilClosed` turns to turns-only as soon as a cycle closes.
- **The gap is which lines reach that search at load.** Only lines failing the strict check (or stopped, or broken by
  old links) go to `mend_one`. Every other load write is existing track only, through `CycleInput::on_track`:
  - world/load.rs `reload_with`, the fill for a two-way line with no passing stored return (writes at the
    `set_line` after `d = routed`). It runs **before** the mend, so before other lines' mend crossovers exist.
  - wasm/saves.rs `load`: `reroute_against_ways`, `stop_every_pass`, then `write_cycle_runs(l, false, ..)`.
- **Line 105 on Korea fits the first.** T-6333's trace shows only existing-track searches for it (E76081, E187222,
  E193642, no P) and it is not in the mended list. Its stored cycle (32,489 s) is dearer than the existing-track
  reroute on the final network (21,708 s, via crossover 9783, laid later in the load), which is dearer than the
  proposal with candidates (18,293 s). So it was written once, early, on a network that later changed, and never
  offered the candidates. Step 1 confirms this before any code.

## Simplest model and invariant
- **Invariant (T-6400):** every rail line whose runs the load writes (world fill or a repair) is written last, on the
  loaded network, by the edit's writer: `lay_line` with `MidRun::UntilClosed`, the runs forced to the cheapest cycle
  over what it laid, kept only where the mend's keep test (`keeps_mend`) passes. A line the load leaves as saved is
  not touched.
- **Why nothing simpler:** moving the fill into the mend still lays in id order, before later lines' crossovers
  (9783 here), and the world fill cannot lay track (it has no `TrackApi`). Re-laying every line on load breaks
  "other lines' routes staying put" (precedence 2) for player-saved returns, and costs every load.
- **Why a forced write:** `write_cycle_runs` skips a line whose runs already join. The load's early write is the
  stale thing, so the relay forces it, as `try_turns` already does by passing the stored ends. With no candidate
  worth 20 s, line 105 still moves to its 21,708 s existing-track cycle.

## Step 1 (gate, about 6 min, temporary print)
In `t6332_korea_old_lines`, print whether line 105 is in the new relay list and its `route_cycle` and
`propose_cycle` (turns-only) costs after load. **Stop and report** if line 105 is not in the list (another step wrote
it: name it), or if both of T-6333's candidates are lane changes (the relay then lays nothing; the line still moves to
its existing cycle, and a fresh edit would make them a detour offer). Remove the print.

## Changes
- **world.rs `TrackWorld`** gains `load_routed: Vec<u32>`, the lines the load's fill wrote on existing track.
  **world/load.rs** `loaded` (the struct literal) starts it empty; `reload_with` pushes the line at the fill's
  `set_line` after `d = routed`, only when `load` (both load reloads push; a plain `reload` never does).
- **wasm/mend.rs**
  - `mend_one` takes its trial sets from the caller (`trials: Option<Vec<Vec<u32>>>`) instead of calling
    `legacy_trials` itself; `mend_cycles` passes `self.legacy_trials(l)`. Nothing else in it changes, so the relay
    gets its keep block (sketches kept, `end_ops`, `auto_turnbacks`) and its rollback for free. The rollback
    matters: when a laid crossover breaks a neighbour or opens a spread (`keeps_mend` false), `mend_one` falls back
    to `try_turns(l, sets, None, ..)`, the forced existing-track write, so line 105 still reaches its 21,708 s cycle
    via 9783 instead of staying on its stale early route (Neon check, gap 1).
  - `undo_worse` returns the lines it put back instead of a bool.
  - `relay_load_lines(lines)`: new. Lines = given lines minus `mend.mended`, those with `line_ok`, not broken and
    `check_line` ok, sorted and deduped. `ok` = every line passing that same test now. Save the fleet
    (`SavedFleet::of`). Per line in id order: `mend_one(l, &mut ok, MidRun::UntilClosed, Some(vec![stored legacy
    ends]))`. Then restore the fleet and `reload_as_saved(kept)` when any kept. Kept lines do not join `mended`.
  - Module doc: "Valid lines are not touched" becomes the invariant above in one sentence.
- **wasm/saves.rs `load`**: after the "line repairs" block, before "trains and stops" (which reads
  `auto_turnbacks`): take `self.w.load_routed`, add the repair lines that stayed changed (`changed` minus what
  `undo_worse` put back), call `relay_load_lines`.
- **docs/track-and-service.md** "so loading moves no route" (section near `keep_backs`): add that a line the load had
  to route is laid again once the load is done, as an edit lays it. **docs/track-rules.md** D6: code column adds
  `wasm/mend.rs relay_load_lines`, test column the new test. **DECISIONS.md**: one entry (why last and forced).

## Readers, from a search
| Thing | Owner | Readers |
|---|---|---|
| `TrackWorld::load_routed` (new) | world/load.rs `reload_with` | wasm/saves.rs `load` only |
| `mend_one` (gains `trials`) | wasm/mend.rs:170 | mend.rs:152 (`mend_cycles`), new `relay_load_lines` |
| `legacy_trials` (unchanged) | wasm/turns.rs:456 | mend.rs:171 (moves to `mend_cycles`); mend_tests.rs:106 |
| `undo_worse` | wasm/mend.rs:228 | saves.rs:234 |
| `try_turns` (unchanged) | wasm/turns.rs:475 | mend.rs:180, :203, :279; mend_tests.rs:108 |
| `keeps_mend` (unchanged) | wasm/mend.rs:158 | mend.rs:177, :203, :279; mend_tests.rs:55, :108 |
| `SavedFleet`, `reload_as_saved` | wasm/mend.rs:24, :130 | mend.rs:90, :96, :97 |
| `MendOut::mended` (read, not changed) | wasm/mend.rs:14 | saves.rs:280 (`load_mended`), whose readers are bin/demand_mem.rs:371, loop_way_tests.rs:52-57, load_timing_tests.rs:36, mend_tests.rs:25, :41, :128, :139, :144, :149, :619, :666 and more in that file |
| `auto_turnbacks` (pushed by `mend_one`'s keep block) | net | saves.rs:242 |
| world fill write | world/load.rs:93-104 | `set_line` only |

## Deletes
- Nothing removed. `undo_worse`'s bool goes (its only reader takes the list); `mend_one`'s own `legacy_trials` call
  moves to its caller; mend.rs's module-doc sentence is rewritten. Step 1's print is gone before the report.

## What the player will see
Only when an older save loads: a line the load had to give a way back, or move off a track's way, runs the round trip
a fresh edit would give it on the loaded track, with free turnback crossovers laid where they save more than 20 s.
On Korea, line 105's round trip should fall from about 32,500 s to about 18,300 s (or about 21,700 s if no candidate
fits), close to its 18,244 s before T-6333. Current saves keep their stored returns, so nothing moves. No new text. One
changelog item (fix): "When an older save loads, lines it re-routes get turnback crossovers like a new line."

## Edit time
No edit or preview path changes. Load only, older saves only: one `lay_line` per relayed line (one existing and one
candidate search; T-6333 measured about 4,000 states a line on Korea with the new estimate, line 105 16,479), against
66M states for the whole load. No whole-world scan inside a loop; `ok` is one `check_line` per line once.

## Derived state
One take-once handoff, `TrackWorld::load_routed`. Nothing else is kept in sync.
- **Set:** starts empty in `TrackWorld::loaded`'s struct literal (world/load.rs, the only literal), so every load
  begins with none. `reload_with` pushes a line only when `load` is true, at the fill's `set_line` after
  `d = routed`. Both load reloads push (the one in `loaded` and saves.rs's `reload_with(false, true)` for old
  station ways); a plain `reload` (edits, tests, resettles) never does.
- **Cleared:** `TrackApi::load` takes it with `std::mem::take` right after the "line repairs" block, inside the same
  load, so no line id in it can go stale. Nothing reads it anywhere else.
- **Why a field and not a return value:** the list is made two calls deep (`TrackApi::load` -> `TrackWorld::loaded`
  -> `reload_with`, plus the second `reload_with` at saves.rs:181). Returning it would change `loaded`'s signature,
  which `TrackWorld::new` and many tests call, and `reload_with`'s, which every `reload` calls, all for one reader.
  `net.auto_turnbacks` is handed from load to `TrackApi::load` the same way.

## Production files
- trainworld/sim/src/track/world.rs#TrackWorld
- trainworld/sim/src/track/world/load.rs#loaded#reload_with
- trainworld/sim/src/track/wasm/mend.rs#mend_one#mend_cycles#undo_worse#relay_load_lines
- trainworld/sim/src/track/wasm/saves.rs#load
- trainworld/sim/src/track/wasm/mend_tests.rs#t6400_load_routed_line_gets_the_edit_crossovers#t6332_korea_old_lines
- trainworld/docs/track-and-service.md, trainworld/docs/track-rules.md, trainworld/DECISIONS.md

## Tests and done command
- **New `t6400_load_routed_line_gets_the_edit_crossovers`** (mend_tests.rs), through the real load path.
  Fixture: `old_save()`'s pattern in the same file. With auto-crossovers off, `double_at` (lengthened so each end
  station has track running on past it), and one manual crossover far past **each** end station (`draw_xo`, in
  wasm/tests/util.rs:80), so line 0 closes on existing track only through them, with room for a crossover near each
  platform to save more than 20 s. Line 0 is `old_line` (saved without a return); line 1 is built by today's game
  (saved with one). Save, then `load` at `OLD_CYCLES` with auto-crossovers on. Must show: line 0 was in
  `load_routed` and runs; a new crossover single lies between an end station and its far crossover; line 0's
  `route_cycle` cost is below what the far crossovers alone give; `propose_cycle` (turns-only) on it lays nothing
  more; line 1's data equals its saved data; t6209's `assert_settled` holds. If line 0 cannot be saved without its
  return (the game's own reload fills it before saving) or the shape does not reproduce in 2 runs, stop and report
  the shape needed.
- **`t6332_korea_old_lines`** gains: line 105 runs and `propose_cycle` (turns-only) on it lays nothing more.
- Commands:
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --save ../../artifacts/trainworld/scratch/t6243/fetched/trainsworld-a-realistic-united-korea-gloomilktea-day-1737.save t6332_korea_old_lines -- --ignored --nocapture`
  - the same `--save` with `t6179_day324_loads_in_time` (`T6179_SECS=1800`), on this tree and on master in the same
    session: load seconds, mended and stopped lists, broken lines. Stop rule: no line broken or stopped that master
    runs, and every relayed line's stored cycle no dearer than master's same-session figure.
  - `t6299_old_save_end_without_room_runs` (same `--save`, `#[ignore]`) asserts line 24's exact tph. If a relayed
    line shares track with line 24 and the tph moves, stop and report old and new values and the shared line. Do not
    change the expected values first.
  - `node trainworld/checks/gates.mjs --change fix`
- Budget: "Trip figures, sim" with `--full`. NYC is a current save (no fill lines), so its figure diff should be nil.

## Overlap with running agents
- **t6340** holds wasm/saves.rs and mend.rs `mend_one`: **launch after t6340 lands.**
- **t6348** changes net/cycle.rs pricing (`Pass`, `cycle_cost`, `lap_price`) and platforms.rs `price_slots`. This
  plan only calls `propose_cycle`/`route_cycle` through `lay_line`; no shared function is edited. Its pricing moves
  line 105's seconds, so the stop rule uses master's same-session figure, never T-6333's.
- **t6394** (net/spread.rs) and **t6397** (wasm/route.rs): no overlap. `keeps_mend` reads `opened_spreads` in ends.rs.

## Estimate and builder
About 70 lines of code plus the test. Similar: T-6332 (+50/-17, Astra 9 and 20 min runs), T-6353 (+70/-54); add
three Korea loads (about 3 min each, master and tree). **About 60-75 min, Astra.**
Ack (big design, what track is laid at load): "ack: an older save's re-routed lines get the edit's crossovers at load".

VERDICT: simplest
edit time ok
derived state: one take-once handoff (`load_routed`)
visible: older saves only; Korea line 105 about 44% shorter round trip
gaps: mended lines keep `MidRun::Never` (turns only), as T-6299 set; not changed here
