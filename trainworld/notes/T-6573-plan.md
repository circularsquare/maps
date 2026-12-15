# T-6573 plan: one table of track edits runs at every track landing

Read-only plan, 12-15, on master 726d0dd72 (T-6551, T-6554, T-6571 in; T-6519 building in .tw-trees/t6519). Sources: notes/berlin-add-platform-2026-12-14.md, notes/refusals-2026-12-14.md, artifacts/trainworld/scratch/orchestrator/simplify-track/rework-plan.md section 3, the hotfix check (artifacts/trainworld/scratch/hotfix0503/check.mjs, s2-s4.mjs, compare.mjs, common.mjs; their scenes in scratch/berlinadd/table.mjs and scratch/passinglook/shape.mjs, room.mjs). Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/`. Nothing was built or run. No T-6605 plan existed when this was written.

## Plan check findings, folded
Neon's check (notes/T-6573-check.md, PASS WITH FIXES), each point read against master:
- **test_agent_cargo.py callers** (right): both tests feed a `modules` map without the table. Change 4 now adds the table's module only when `sim_modules()` lists `track/wasm/edit_table_tests.rs`, taking its module path from that map, so both pass unchanged; one new case covers it.
- **`Drop for TrackWorld` asserts line breaks** (right, invariants_tests.rs:55-72): a held row's world dropped outside the collector would panic before the group's summary. Change 2 now drops each row's `TrackApi` inside `collect_breaks`.
- **agents.md point number** (not changed): point 5 is the one that asks "does the plan remove a penalty, rule or test limit", so the refusal line belongs there; point 6 is the readers and gaps list.
- **Wording** (right): the save is `trainsworld-berlin-day-2.save`; the overlap sampling excludes each new rail's first and last 5 m (table.mjs keeps samples `0 < i < last`).

## Model and invariant
**Invariant: every row of one table (a layout laid with the player's tools, then edits) either holds after each edit (no I3 or I6 break, no line that ran stops, no new I5 gap, no new rail nearer a placed one than the game lays them, the outcome it expects: laid, or refused with a named kind), or names the open task that removes its fault and still shows that fault.** The table is the only list of edits every landing must survive; a fixed fault clears its row's mark, a removed refusal turns its row into a laid layout that then gets the follow-on edits.

**A Rust test suite in sim/, not a game run.** Why:
- Every sim/ landing already runs `agent_cargo.py test --full` in the tree (`agent-tree.mjs` `rustStep`). A test file in the lib is in that run: no landing hook, no WASM build, nothing to keep in step with T-6605's hook (T-6605 checks old saves loading; this table never loads one).
- Every Rust test edit already runs T-6519's I3, I6 and the line checks I1/I2 (`test_noted_clean`, `test_lines_clean`, world/history.rs). The table reads those breaks: no second copy of "moved". In Node, the hotfix's `movedBy` is that second copy.
- The hotfix check calls `TrackApi` directly, as Rust tests do, so nothing the browser adds is lost.
- A game-run check would need the tree's WASM (`agent_cargo.py wasm`, several minutes) before each landing, a new step in `agent-tree.mjs`, and a Node script the builders can't run (worker_allowlist refuses scratch scripts to Gemini rules).

**Why nothing simpler works.**
- Keeping the hotfix scripts as they are: they sit in ignored scratch, load her old Berlin save (her 12-14: old saves test only conversion), and judge "better or worse than the build before", so a fault present on master never fails anything.
- One test per row with plain asserts: the first faulty row stops its test, and a known fault held by a later task (T-6576 to T-6580) would keep master red. The `held` mark is T-6519's `moves_placed_rails` idea for every fault kind.
- A baseline file of faulty rows: a second copy of the table that must be refreshed by hand.

**Old saves.** No row loads a save. Her Berlin save's 23 step rows run on a copy of Berlin Central laid with the tools (shape read once from the save); her 20 per-station passing rows are dropped (T-6579's plan owns the Berlin station count; T-6576 owns stations 37 and 41, see "Not asked for"). So the passing group is 96 rows, not 116.

## Three landings (one task each)
The whole port is about 400 rows, 9 layouts and 5 measures, with a 10-15 minute test build per try (T-6587). Over 150 minutes in one run, so split by landing:
- **T-6573, landing 1, about 85 min:** the runner, the break collector, the measures, the Berlin steps (49) and the add-a-track table (225). Goal kept, minus memory and passing.
- **New (L:checks, {after:T-6573}), about 70 min: "Passing tracks and four new layouts join the track edit table".** The 96 passing rows; lengthening after a middle delete, two close stations, a double off a held island quad's end, one of two side-by-side stations deleted, each with the follow-on edits.
- **New (L:checks, {after:T-6573}), about 50 min: "An edit at day 4,000 uses no more memory than at day 10".** The memory row and the per-thread heap figures it reads.

### For filing (the orchestrator's calls of 12-15: split OK, "Not asked for" stays out)
**T-6573 Goal, 29 words** (her meaning kept; "memory that grows with the game's age" becomes "more memory in older games"):
A landing fails if an edit moves placed track, overlaps it, breaks a line or uses more memory in older games; removing a refusal adds the layout it allowed

**New task 1**, L:checks, {goal:T1}, {after:T-6573}
- Title: Passing tracks and four new layouts join the edit table
- Context: Landing 2 of notes/T-6573-plan.md, about 70 min, Astra. Adds the hotfix check's 96 passing rows laid with the tools, plus lengthening after a middle delete, two close stations, a double off a held island quad's end, and deleting one of two side-by-side stations, each followed by follow-on edits. Rows still faulty name the rework task that fixes them.
- Goal: Passing tracks and the four layouts run in the table at every landing; each row either holds or names the open task that fixes it

**New task 2**, L:checks, {after:T-6573} (no goal tag fits)
- Title: Edits in old games use no more memory
- Context: Landing 3 of notes/T-6573-plan.md, about 50 min, Astra. T-6569's crash: one edit at day 3,684 needed over 4 GB. Moves the counting allocator to the crate root with per-thread figures and adds one table row: the same edits at day 10 and day 4,000. Its first run, with T-6569's fix undone, must fail.
- Goal: A landing fails if an edit at day 4,000 needs more than twice the memory of the same edit at day 10

## Changes, landing 1 (T-6573)
1. **invariants_tests.rs**: a thread-local collector. `TrackApi::collect_breaks(f)` runs `f` and returns what it noted; while it runs, `test_noted_clean`, `test_lines_clean` and `Drop for TrackWorld` push their breaks to it instead of asserting. Fold T-6519's `EXPECT_MOVE` into it: `moves_placed_rails` becomes `collect_breaks` plus "exactly one I3, else panic `<task> no longer moves placed rails`". One thread-local, one way.
2. **wasm/edit_table_tests.rs** (new), declared in wasm/tests.rs:
   - `Row`: an id (the hotfix id text, so the JSON compares), a layout builder, steps, the expected outcome per step (`Laid`, or `Refused(kind)` as `issue_kinds` prints it), and `held: Option<&'static str>`.
   - `run_rows(group, rows)`: builds each row on a fresh `TrackApi`, runs each step and finally the drop of that `TrackApi` under `collect_breaks` (the drop asserts line breaks too), records the row's faults, then asserts once for the whole group with every mismatch listed: an unheld row with a fault; a held row with none ("T-x no longer faults here: clear `held`"); a row expected refused that was laid ("a refusal went: make this row Laid and give it the follow-on edits").
   - Faults per step: (a) I3 breaks (placed track moved, T-6519's rule); (b) I6 breaks (joins); (c) I1/I2 breaks, a line that ran before the row's first step and no longer runs (`line_running`), an `i5_breaks` entry the layout didn't have (the line's drawn path apart at a joint); (d) overlap: on each piece, a rail new since the layout (its key on no piece it was cut from, as the hotfix's `movedBy` judged it), sampled every 5 m excluding its first and last 5 m, nearer than `TRACK_PITCH_M` minus 0.5 m to another rail on that piece, or than `TRACK_PITCH_M + PLATFORM_STRIP_M` minus 0.1 m where a platform of a station on that piece lies between them (the hotfix's 3.5 m and 0.1 m, which master meets on all 225 add rows); (e) a step refused that the row expects laid.
   - Layouts, in the test helpers' frame, ground metres:
     - `station_table(n, past, tmpl, at)`: table.mjs `scene` (n tracks; through, plain joint or fork 30 or 220 m past the platforms; side, island or outer; built).
     - `six_track_three_lines()`: s2.mjs's "station built by hand" (three pieces, stations A, B, C, three lines).
     - `plain_pieces(n)`: two n-track pieces end to end.
     - `berlin_central(crossover)`: her station's shape (six tracks, side platforms of her 10-car length, a joint 13 m past the platforms, three pieces on the stretch, four tracks straight on and two curving away at the fork south, the crossover between, lines 1 to 3 through). Read the numbers once from `trainsworld-berlin-day-2.save` (artifacts/trainworld/scratch/orchestrator/berlin/) with `mend_tests::load_real` in a throwaway test, deleted before the report.
   - Groups, one `#[test]` each so they run in parallel: `berlin_steps` (s2.mjs's 23 sequences on `berlin_central`, 6 on `six_track_three_lines`, 20 on `plain_pieces`); `add_a_track` (table.mjs's 90: add, delete it, add again); `delete_at_station` (s3.mjs's 135).
3. **wasm/spread_tests.rs**: `t6554_berlin_save_add_and_delete` goes (edits on her old save; its adds and deletes are `berlin_steps` rows).
4. **tools/agent_cargo.py `changed_test_filters`**: any changed file under `trainworld/sim/src/track/` adds the table's module, so a track builder's own test run includes it. The module path is read from `modules` (`track/wasm/edit_table_tests.rs`), and nothing is added when the map lacks it. **tools/test_agent_cargo.py** `test_changed_test_filters`: one case with the table in the map; the existing cases stay as they are.
5. **docs/track-rules.md**: the Check cells of R3, R87 and R90 name the table. **docs/orchestrator/agents.md** plan check point 5 gains: "A refusal removed or loosened: the table row with the layout it allowed." (Whether a change loosens a refusal is a judgement; removing one is caught by the row.)

## Changes, the two later landings (in brief; each gets its plan check)
- **Passing and new layouts.** edit_table_tests.rs gains s4.mjs's layouts (`joints`, `shape` straight and curved, made longer, more into fewer, branch near the platforms, single-track loop) and the four rows. Follow-on edits for each new row and any row later flipped from refused: add a track each side, delete it, undo, add passing tracks, lengthen 20 m, extend the station's end 200 m, branch a single 30 m past the platforms, place a station beside it (refusals note: 6 of 8 bugs needed extending, branching or a station beside). Lengthening after a delete and deleting a side-by-side station are their station's own edits, which I3 forgives, so those rows also check "the gap stays" and "the other station's rails stay" with the measure in `offset_tests.rs` `assert_rails_kept`, split into `rails_moved_mm` (returns) and the assert (unchanged readers). Held marks from the rework plan: rows of "too close beside the platform", "made longer after" and "branch near the platforms" to T-6579; "2 tracks into 1, island" to T-6576; the gap and side-by-side rows to T-6578 and T-6577.
- **Day 4,000.** `demand/alloc.rs` moves to the crate root (`src/alloc.rs`, native builds, as now) and keeps per-thread live and peak bytes beside the process ones (libtest runs tests on parallel threads). One row: T-6569's two-line shared corridor (gap_pass_tests.rs `mixed_era_group_late_in_game_keeps_one_day_table`'s setup) plus a track added on the shared piece, the same edits at day 10 and at day 4,000 on two copies; the day-4,000 edit's peak over its starting heap is at most twice day 10's (her 12-14 "step-sized, about 2x"). Its first run, with T-6569's change to gap_pass.rs undone in the tree, must fail; then put back.

## Readers, from a search
```
test_noted_clean        invariants_tests.rs:16 (owner)  world/history.rs:1157 ; invariants_tests.rs:47 ; t6519 tree: EXPECT_MOVE inside it
test_lines_clean        invariants_tests.rs:27 (owner)  world/history.rs:1103
Drop for TrackWorld     invariants_tests.rs:55 (owner)  every test world
moves_placed_rails      t6519 tree invariants_tests.rs (owner, new)  its stop-rule wraps in *_tests.rs, listed in notes/T-6519.md
i5_breaks               wasm/polylines_tests.rs:130 (owner)  :301 :937 ; wasm/mend_tests.rs:815 :1143 :1166 (read only here)
line_running            wasm/turns.rs:182 (owner)  :838 :859 ; copy_tests.rs:117 ; blueprint_tests.rs:66 ... (read only here)
snapshot_rails          wasm/offset_tests.rs:1192 (owner)  read only (which rails existed)
assert_rails_kept       wasm/offset_tests.rs:1270 (owner)  spread_tests.rs t6554 tests and others; split only in the passing landing
TRACK_PITCH_M, PLATFORM_STRIP_M  params.rs:54, :66 (owner)  read only
changed_test_filters    tools/agent_cargo.py:835 (owner)  :934 ; tools/test_agent_cargo.py:192 :215
t6554_berlin_save_add_and_delete  wasm/spread_tests.rs:6165 (owner)  notes/T-6519-plan.md:102 (T-6519's done command, finished first)
demand::alloc (day 4,000 landing)  demand/mod.rs:18 (owner)  bin/boarding_bench.rs:47 ; bin/demand_mem.rs:29 ; demand/bench.rs:3
```
**Callers that break:** none by signature; `moves_placed_rails` keeps its. T-6519's own tests run unchanged on the folded collector.

## Deletes
symbols: t6554_berlin_save_add_and_delete, EXPECT_MOVE
(also gone after landing: the hotfix check's sections 2 to 4 in ignored scratch, artifacts/trainworld/scratch/hotfix0503/s2.mjs, s3.mjs, s4.mjs; the orchestrator may delete them. s1.mjs is T-6605's.)

## What the player will see
Nothing. A landing whose edit moves placed track, overlaps it, stops a line, or removes a refusal without its layout fails its full Rust run, naming the row.

## Not asked for
None of these is in the build (orchestrator, 12-15); none is something a player sees. Stations 37 and 41 go with T-6576.
- Should the stations 37 and 41 shapes from her Berlin save (refused "can't join both tracks" today) become rows now, held by T-6576, instead of in T-6576's own landing?
- Should the table hold one row for each "the code can't work out a shape" refusal still in the game (about 15 kinds), so removing any is caught even when its task forgets the doc line?
- Should every row also run at day 4,000, not just one (about twice the table's time)?
- Should the board show held rows per rework task, as a count that falls as T-6576 to T-6580 land?

## Edit time
Test and tooling code only. No game code path changes; the day-4,000 landing's counting allocator is native-only (the WASM keeps `heap.rs`). Edit time ok.

## Derived state
None. `held` and the expected outcomes are stored in the rows; the collector holds one edit's breaks.

## Time per landing
The hotfix's sections 2 to 4 ran in 14-15 s on one core in release WASM (t6551-234-check.log, t6571-check.log), her save loads included. At opt-level 1 with I3 and I4 on every edit, guessed 3x that, about 45 CPU-s for all three landings' rows, in four or five tests in parallel: **about half a minute, under 1 minute, added to each landing's full Rust run**, and the same to a track builder's own run. The new file adds seconds to an incremental test build. The worker times `agent_cargo.py test edit_table` and reports it; no limit.

## Production files (landing 1)
```
trainworld/sim/src/track/wasm/edit_table_tests.rs#*
trainworld/sim/src/track/wasm/tests.rs#edit_table_tests
trainworld/sim/src/track/invariants_tests.rs#TrackWorld::test_noted_clean#TrackWorld::test_lines_clean#Drop#TrackApi::collect_breaks#TrackApi::moves_placed_rails
trainworld/sim/src/track/wasm/spread_tests.rs#t6554_berlin_save_add_and_delete
trainworld/tools/agent_cargo.py
trainworld/tools/test_agent_cargo.py
trainworld/docs/track-rules.md
trainworld/docs/orchestrator/agents.md
trainworld/notes/T-6573.md
```
Read only: invariants.rs, wasm/polylines_tests.rs, wasm/offset_tests.rs, wasm/turns.rs, wasm/spread_tests.rs (`route`, `place`, `station`), wasm/mend_tests.rs (`load_real`), params.rs. **Overlap:** t6519 edits invariants_tests.rs: this launches after it lands ({after:T-6519}).

## Done command, fixture, stop rule
- Before launch, the orchestrator runs `node artifacts/trainworld/scratch/hotfix0503/check.mjs trainworld/app/src/wasm/track/ artifacts/trainworld/scratch/t6573/master.json 2,3` on the main tree's WASM for the master the tree starts from and names the JSON in the brief (the worker may read it, not run it).
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test edit_table`, then `... test --full`
- `venv/Scripts/python.exe trainworld/tools/test_agent_cargo.py`
- `node trainworld/checks/gates.mjs --change tooling --deletes trainworld/notes/T-6573-plan.md`
- All allowed for Gemini-rule and Claude workers (worker_allowlist.py). Budget: "Trip figures, sim" with no figure diff, no WASM, no game run, no benchmarks.
- **Fixtures:** table.mjs `scene`, s2.mjs's scenes, spread_tests.rs `route`/`place`/`station`, wasm/tests/scenes.rs `straight`. If a hotfix layout doesn't lay in 2 tries, stop and report the shape.
- **Stop rule.** First run: each row's laid or refused outcome equals master.json's for the 202 rows that aren't her save's; the 23 `berlin_central` rows are compared and differences listed, not stopped on. A row master.json calls clean that faults here: read its I3 detail (owner, step). If the rework plan names that step for T-6576 to T-6580 (T-6519's mapping), mark it `held` and list it in notes/T-6573.md with its rule row. Anything else, or more than about 5 such rows, stop and report the list (row, edit, fault, owner, step) without marking. Never loosen a measure or mark a row whose cause isn't named.

## Estimate and builder
- Similar: T-6443 (+177/-51) 84 min launch to landing; T-6439 (Astra, +34/-15) 63 min; T-6554 (+661/-249) about 180 min (launches.jsonl, landings.jsonl). Each test build is 10-15 min (T-6587); count on three.
- Landing 1, about 420 lines of test code: collector 10, runner and measures 25, layouts 25, groups 10, builds and the comparison 30: **about 85 min**. Passing and new layouts: about 70 min. Day 4,000: about 50 min (two builds, one with T-6569's fix undone).
- Builder: **Astra (GPT)**, per the brief.

goal T1 still untrue: edits the held rows show still move placed track (passing tracks near joints, branches past the platforms, station re-fits, gaps closing on a lengthen); held by T-6576, T-6577, T-6578, T-6579, T-6580. After this plan no landing can make T1 less true without failing its full run.
edit time ok
derived state: none
visible: as asked (nothing a player sees)
gaps: memory and passing rows are separate landings; loosening a refusal partway is caught only where a row sits at that layout (the agents.md line covers the rest); the I3 rows that T-6519's stricter rule adds are unknown until the first run
VERDICT: simplest
