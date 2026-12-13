# T-6324 plan: a load doesn't search again for lines saved broken

Written 12-13 against master 5e0759c3e, after T-6333 (151bb4b89). Paths are under `trainworld/sim/src/track/` unless
they start with `trainworld/`. Nothing here was run. Builder: Astra.

## Is the Context's first cheap read still needed? Yes, as step 1 of the same run
- T-6333 changed every cycle search, not only the retries. `Pass::new` now returns None before searching when a hop has
  no track between its stops at all (`HopBounds::between` is None), and searches that close settle about 10x fewer
  states (Korea: 6.07M to 0.66M over 156 reroutes, notes/T-6333.md).
- A line that can't close because of a turn or a one-way stretch still settles everything it can reach, up to the
  200,000 cap, whatever the estimate. Korea still made 237 capped searches per load after T-6333.
- A re-save also differs from the first load: the mend (19.7 s) and the passing tracks (28 s) don't run again (mend needs
  `older` or an old level, saves.rs:212; the passing bits are cleared once laid). The lines the first load mended are no
  longer broken.
- So the diagnosis's figures (102 lines, 7.6 s fill) don't carry over. Step 1 measures them on master in the same run as
  the change (see the stop rule).

## Simplest model and invariant
- **Invariant: a load of a save written by this release runs no cycle search the save has already answered.** A rail
  line saved broken keeps its saved route, unless the load itself rewrites that line or lays track.
- **The save already stores the verdict.** A line saved broken by this release has already had its search:
  - the edit that broke it searched it (impact.rs:220-221, `Why::Broken`);
  - every later edit that added track or touched its stations searched it again (impact.rs:194-199, :211-212);
  - edits that only removed track took ways away, so the answer stands. The edit path makes the same assumption.
  - The same release runs the same search code, so a this-release load would get the same answer.
- **The load holds that verdict once**: `Network::saved_no_cycle`, per line the search input (`CycleInput`) of each rail
  line broken right after the load's first derive. It is filled only when the save is this release's, read in one place
  (`CycleInput::on_track_with`), and dropped at the end of `TrackApi::load`.
  - It is keyed by the input, so a load repair that rewrites the line (`set_line`) no longer matches and searches as now.
  - It is dropped if the load lays track (`lay_old_loops` / `lay_old_passing` returning non-zero).
- **Why nothing simpler works:**
  - Skipping at each search site would be three copies of one rule: the fill (load.rs:93), `settle_lines` (:346) and
    `reroute_against_ways` (saves.rs:71). A future load search would also miss it.
  - A bit stored in the save would need clearing on every change to the network. Hover trials, undo and load-time
    layers all change it outside the affected-lines pass, so there is no single place to clear it. For a this-release
    save, the bit would only repeat what the saved broken route already says.
  - A cheaper failing search was tried in T-6282 (the pinned run 0) and saved nothing.
- **What becomes slightly untrue (DECISIONS.md, loading):** undo and redo, and ops applied without the affected-lines pass
  (`apply_rerouted(_, false)`, `apply_and_derive`), don't search broken lines. A line they leave broken is no longer
  retried by saving and reloading. As during play now, the next edit that adds track, or an edit to the line, retries it.

## Changes
- **net.rs, net/store.rs:** two `Network` fields, defaulted where `cycle_lenient` is (store.rs:90):
  - `saved_this_release: bool`, an input about the save, set by `TrackApi::load` as `cycle_lenient` is;
  - `saved_no_cycle: Vec<Option<CycleInput>>`, indexed by line.
- **world/load.rs `TrackWorld::reload_with`:**
  - When `load && net.saved_this_release`, right after the first `derive` (:38-39): fill `saved_no_cycle` with
    `CycleInput::line(net, l)` for each line whose `line_broken` is set, else None. Then clear `saved_this_release`.
  - If `lay_old_loops()` or `lay_old_passing()` (:113, :115) returns non-zero, clear `saved_no_cycle`. Today both return
    their count unused.
- **net/cycle.rs `CycleInput::on_track_with`:** return false, without searching, when
  `net.saved_no_cycle.get(l as usize).and_then(|s| s.as_ref())` is Some and equals `CycleInput::of(net, l, d, true)`.
  Use `get`, never `[l]`: the vec is empty outside a this-release load. Leave `d` untouched, as for a search that fails. Don't touch
  `route_with`/`route_under`: slot pricing (wasm/route.rs) and edits must not see it.
- **wasm/saves.rs `TrackApi::load`:**
  - Beside `net.cycle_lenient` (:167), set `net.saved_this_release = !older && level >= save::LEVEL`.
  - At the end of the `Ok` branch (after "trains and stops"), `self.w.net.saved_no_cycle.clear()`, so no edit, reload or
    `flip_right_hand` ever reads it.
- **No track-rules row in this task.** New rows wait on Anita, and T-6394 and T-6389 have each proposed their own R82.
  The worker writes the proposed row wording in notes/T-6324.md only: "A save from this release loads each broken line
  as saved, with no new search for it; a save from an older release searches again." Code: `net/cycle.rs`
  `on_track_with`, `world/load.rs` `reload_with`. Test: the unit test below.
- **DECISIONS.md** (loading): the lie above, and why no save block.
- **notes/T-6324.md:** step 1 and step 2 figures, and the proposed row.

## Readers, from a search (one owner each)
- **`CycleInput::on_track` / `on_track_with`** (owner net/cycle.rs:272, :276). Inside a load, so they see the verdict:
  world/load.rs:93 (fill), :314 (resplit trial: its runs differ, so it searches as now), :346 (`settle_lines`);
  wasm/saves.rs:71 (`reroute_against_ways`); passing.rs:417 and wasm/mend.rs:250 (only on old saves, where the verdict
  is empty). Outside a load, so the verdict is empty: wasm/crossovers.rs:1716, wasm/turns.rs:409, world/load.rs:825
  (`flip_right_hand`, via `reload`, `load` false).
- **`line_broken`**, read once by the capture. Owner net/derive.rs:306 (`check_line` per touched line).
- **The load input on `Network` follows the `cycle_lenient` pattern:** net.rs:1191, store.rs:90, saves.rs:167, read at
  load.rs:344 and validate.rs:428.
- **`saved_no_cycle`**: written by `reload_with` only, read by `on_track_with` only, cleared by `reload_with`
  (lay_old_*) and `TrackApi::load`. No app reader, no save bytes.
- **Shared functions with running trees:**
  - t6348 rewrites the body of `CycleInput::on_track_with` (`route_with` returns a `Cycle`). **This task launches after
    t6348 lands.**
  - t6340 edits `TrackApi::load` in wasm/saves.rs (near :240). This plan's two lines there are separate hunks.
  - t6394 (net/spread.rs) and t6397 (wasm/route.rs, which calls `route_under`): nothing shared.

## Deletes
None.

## What the player will see
A game saved by this version loads faster when it has lines that can't run. Those lines stay broken as they were saved.
That is what happens today too, after the load's search fails again. A game from an older version loads as now: it
searches once, and saving it in this version gives the faster load from then on. Lines that run are not touched. No new
text. A changelog item ("Games saved with lines that can't run load faster", `--area loading`) only if step 2 shows a
gain a player would notice on day-324 or Korea. When in doubt, none.

## Edit time
No edit work. The verdict is empty outside a load. A load adds one pass over the lines and one `CycleInput` per broken
line. `on_track_with` adds one index and one compare while a load holds the verdict. No whole-world scan in a loop, no
cache skipped.

## Derived state
`saved_no_cycle`, derived once from the save at load. It is keyed by search input and held for one load only.
- When the player edits the line: nothing to clear. No edit can run while it is held, because it is dropped at the end
  of `TrackApi::load`.
- Inside the load, a repair that rewrites the line (`Network::set_line`) changes the input, so it no longer matches.
- Track laid by the load clears it whole.

## Production files
- trainworld/sim/src/track/net.rs#Network
- trainworld/sim/src/track/net/store.rs#Network::new
- trainworld/sim/src/track/net/cycle.rs#CycleInput::on_track_with
- trainworld/sim/src/track/world/load.rs#TrackWorld::reload_with
- trainworld/sim/src/track/wasm/saves.rs#TrackApi::load
- trainworld/sim/src/track/wasm/loop_way_tests.rs#t6324_resaved_broken_ring_is_not_searched
- trainworld/sim/src/track/wasm/load_timing_tests.rs#t6324_resaved_load#load_resaved
- trainworld/DECISIONS.md, trainworld/notes/T-6324.md (no docs/track-rules.md edit)

## Tests, stop rules, done command
- **Unit test, `t6324_resaved_broken_ring_is_not_searched` (loop_way_tests.rs).**
  - Fixture: the first lines of `t6122_both_ways_ring_on_one_way_track_is_broken` (loop_way_tests.rs:65-74): a
    both-ways ring on a triangle, with AB set one way, is broken and its forward lap passes, so the fill searches it.
  - Save it with `a.save()`. Load the bytes into two fresh `TrackApi`s at `save::LEVEL`: one with
    `set_load_older_update(false)`, one with `true`.
  - It must show:
    - the this-release load counts fewer `scans::Scan::RouteCycle` (`crate::track::scans::take`) than the older-release
      one;
    - the ring is broken after both loads, with `line_data` equal to the saved one;
    - `saved_no_cycle` is empty after `load` returns.
  - If the older-release load counts no route search for the ring in 2 tries, stop and report what shape is needed.
- **Real-save test, `t6324_resaved_load` (load_timing_tests.rs, `#[ignore]`).**
  - Load the save as the game first does (`mend_tests::load_real`, which is an older-release load), then `a.save()`.
  - Load those bytes through `load_resaved`: `TrackApi::new`, `set_load_level(save::LEVEL)`,
    `set_load_older_update(false)`, `load`. Time that second load only.
  - Print: the broken rail lines before the save; after the second load, the broken lines and per-line digests (as
    `load_timed` does); each step's seconds from `progress::take_log`; and `Network::take_search_counts()` (settled,
    capped, proposals) for the second load. Call `take_search_counts()` once right before `load_resaved` to zero it.
  - Read the save path and wait from `T6179_SAVE` / `T6179_SECS`, as t6179 does (`agent_cargo.py --save` / `--secs`
    set them). Default save is day-324 (as t6179). `--save` takes Korea day 1737
    (artifacts/trainworld/scratch/t6243/fetched/trainsworld-a-realistic-united-korea-gloomilktea-day-1737.save).
- **Step 1 (the cheap read), before any production edit:**
  - Add the real-save test and run it on both saves.
  - If the re-saved day-324 and Korea have no broken rail line, stop and report the figures: nothing to skip.
- **Step 2, after the change, same session:**
  - Run the real-save test again on both saves.
  - The second load's broken lines and digests must equal step 1's. Any difference: stop and report the line.
  - Report "deriving the network", "settling lines", "line repairs" and the whole second load, each as seconds and as a
    percent of the whole load, beside step 1's, with the settled and capped counts.
- **Done command:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6324_resaved_load --ignored --nocapture --secs 900`,
    once plain and once with `--save <Korea path>`
  - `node trainworld/checks/gates.mjs --change fix`
- **Budget:** "Loading, memory": Rust tests, plus one `perf_bench` NYC run if the orchestrator wants it. NYC likely has
  no broken lines, so the real-save test is the measure. No route changes, so no NYC figure diff. No WASM build or game
  run needed: no app change.

## Estimate
- About 40 lines of code, two tests and docs, plus four real-save loads in each of the two steps (day-324 and Korea,
  each loaded twice). Similar work:
  - T-6363: a load-scoped field, save plumbing and tests, +79/-34, one Astra run;
  - T-6209: a load step, +59/-20;
  - T-6332: about 30 Astra minutes over two runs.
- **50-70 min, Astra.** About 20 min if step 1 stops it.

## For the orchestrator (not this task)
On a save with many broken lines, every edit that adds track re-searches all of them (`affected_lines`, impact.rs:194-199
and :211-212). That is the same cost per such edit as this load skip saves per load. It may be part of T-6320's wait on
day-324-like saves. Worth reading in T-6320's split.

Ask Anita: none.

VERDICT: simplest
edit time ok
derived state: one load-scoped verdict keyed by search input, dropped at the end of the load
visible: faster loads of this-release saves with broken lines; those lines stay broken as saved
