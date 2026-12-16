# T-6722 plan: train counts settle the same however many passes ran

**Call made mid-build, 12-16 09:48 (orchestrator, to t6603):** Review: artifacts/trainworld/gemini/t6722-review.md. Mid-build call on its PLAN CHANGE: accepted. Remove t6722_load_counts_ignore_repair_passes (it passes on master) with its stray eprintln!, and revert the vias_tests/detour_line visibility widenings. Instead add a regression test that loads the real World Sandbox day-73 save via load_real, the way load_timing_tests.rs does (marked #[ignore] like those), and asserts line 22's counts equal the one-pass load, not master's 2/2/2; show it fails on master. Then the plan's native comparison (master and tree in the same run: load rounds and the station removal's rounds and time), the full Rust suite, held-saves.mjs (this changes the load path) and check. Report the numbers. Ask with question.py before changing any existing test's expected result.

**Call made mid-build, 12-16 09:50 (orchestrator, answering t6603's question 1):** Accepted: a temporary test switch that runs master's load and mend path and yours back to back on the same sim code under one agent_cargo claim. Remove the switch before you report, and give the numbers from both sides. The landing rebases onto current master and runs the full suite there. Question: "Master has changed 56 track files from this worktree base, but its load and mend files match that base. Only t6603 can be edited. For the same-run native comparison I would reproduce the master load and mend code in this tree via a temporary test switch, so both paths run back to back on identical sim code under one agent_cargo claim as in the T-6603 diagnosis. Is that accepted or do you need a separate current master binary from the orchestrator?"

**Call made mid-build, 12-16 09:55 (orchestrator, to t6603):** Clash: you changed settle.rs settle_counts, which T-6723 (tree t6723) owns and lands first. If that change is your temporary master-vs-tree switch, take it out of settle_counts before you report. If it's a real change, say why in your report and keep it as small as possible: after T-6723 lands you rebase onto it (agent-tree.mjs rebase t6603) and resolve settle_counts there.

Design round, 12-16. Written against master c2cc29130 and T-6603's tree patch (artifacts/trainworld/scratch/p6722/fetched/).
Paths are under `trainworld/sim/src/track/` unless they start otherwise. Nothing here was run.

## 1. Why the result depends on the number of passes
Master's `TrackApi::load` (wasm/saves.rs:184-294) builds service and settles four times on World Sandbox day 73:
`TrackWorld::loaded` -> `resettle` (pass 1, before any repair), then `mend_old_cycles` -> `reload_as_saved` (2), the line
repairs' `resettle` (3), the join mend's `reload_as_saved` (4). Each settle starts from what the last one wrote:
- **Counts.** `trim_auto` (world/settle.rs:671) and `cap_counts` (:621) only ever lower `net.line_trains`. Pass 1 runs on
  the unrepaired network and cuts line 22 from 9/10/11 to 2/2/2.
- **Rates, on full track.** A line short of its fleet on full track is settled as it stands (settle.rs:1037, T-517). So any
  share of a full track with every line at or under its fleet is a rest. A headway line's `auto_counts` asks for 8 trains
  again in pass 2, its held low rate keeps it short, and `trim_auto` (:684) cuts it back to 2. Lines 0, 1 and 16 lose a few
  trains each pass the same way (T-6603.md table), and line 21 takes the room.
- **The "saved" fleet is pass 1's.** `SavedFleet::of` (wasm/mend.rs:139, :196) is taken after pass 1, so the mend's
  "put back as saved" puts back pass 1's cut counts and rates.
- **Flags.** `reload_as_saved` (mend.rs:156-157) sets `rates_from_save`/`pace_from_save` from `rates_settled`, which
  pass 1's `settle_counts` set (settle.rs:957). From pass 2 on, a save without rates gets an edit's settle with saved pacing
  adopted (`pace_merges(true)`, world/load.rs:165-171) instead of a full one.
- **End waits.** `update_all` keeps each line's `end_wait` when its ends didn't change (service/build.rs:834-837), and
  `own_ends` rests on the old value within `keep_end_wait` (timing.rs:552). A fresh service starts at 0.
- **Caps.** `SETTLE_ROUNDS` 80 (settle.rs:12), `AUTO_ROUNDS` 5 with the last round only lowering (:161, :658),
  `OWN_END_ROUNDS` 2 (:173, load.rs:363). A pass that stops at a cap leaves the rest to the next pass or the next edit.
- **`lowered`** (world.rs:424) is not cleared between passes, so a cut on the unrepaired network still sets the
  load's "counts lowered" flag (clockMain.ts:792).

**Is settling meant to reach a fixed point?** Yes. `settle_counts` stops when a round changes nothing (T-747), or keeps the
lines that circle so that a reload lands on the same phase (T-3233, T-3972), and docs/track-and-service.md:1562 says a load
from saved rates "changes nothing". It does reach a rest. The rest just isn't unique: T-517 makes every under-fleet share of
full track a rest, and the trims write that share into the counts. Which rest you reach depends on where you start, and
master's intermediate passes move the start onto a network the save never ran on.

## 2. Simplest model
**Invariant: a load settles once, from the fleet the save stores, on the network the repairs leave.**
- The save already stores the settle's results once: counts, headways, rates, `settle_kept` and pacing (`LPC1`). A load reads
  them once. Nothing between decoding and the last repair builds service or settles, so nothing can overwrite them.
- Edits keep their incremental settle from the stored rates (T-1787). That path dependence is intended and saved, so a reload
  reproduces it. A settle from a canonical start (every line at its fleet's rate, then one `fill`) would remove it, but it
  would re-derive on every edit what the save stores, slow every edit, and move every save's figures. Rejected.
- This is T-6603's structure: one `rebuild_service` after the last repair, `SavedFleet` taken before any settle, and no flag
  override. The model adds no special cases. Saved pacing, cycle conversion and headway rail all come out of "settle once".
- **Line 22: 8/8/9** (T-6603's column), which is 9/10/11 settled once on the mended network. Master's 2/2/2 comes from pass 1.
  Lines 0, 1 and 16 come out at 3/5/5, 10/9/4 and 9/9/4, against master's 2/2/4, so they stay closer to what was saved.
- **Figures against master.** World Sandbox rail trips per day go up 2.9% (2,325,694 -> 2,392,821, T-6603's bench).
  Korea and day 324 are within 0.2%, and NYC is unchanged. A save whose load repairs nothing already had one pass, so it
  doesn't move. Expect movement only on held saves whose load mends or repairs lines.

## 3. Landing
Revised 12-16 after Neon's check (notes/T-6722-check.md): L2 (the `retime` cap) is dropped, the stop rules compare
against master in the same run, and the readers and the t6305 change are added.

**One landing: T-6722 "A load settles once" = T-6603's sim diff + the test and doc below.** Landing it separately would mean
writing "restore the decoded fleet before every pass" into master, and T-6603 would then delete it. That is a repair written
to be thrown away. So T-6603 lands as this landing (§4).

### Changes
- **world/load.rs:** T-6603's `loaded` = `opened` + `rebuild_service`; `reload` = `reload_with` + `rebuild_service`;
  `resettle` splits into `settle_net` (network only) and `rebuild_service` (service, settle, departures, `retime`). Add
  `self.lowered.clear()` at the top of `rebuild_service`, so the load flag reports only the one settle.
- **wasm/saves.rs `load`:** `TrackWorld::opened`. The three repair `resettle`s become `settle_net`. One `rebuild_service`
  after the join mend. The two late `resettle`s stay (`allocate_unallocated` with water, and the bare kept stops at :294).
  The first settles on the same network. The second needs built bus stops and moves only bus lines, which share no rail track.
- **wasm/mend.rs:** `running_before_repairs` reads `build_line` instead of `svc`. `reload_as_saved` becomes
  `settle_mended` (touch + `settle_net`) with no flag writes.
- **service/build.rs / service.rs:** `build_line` becomes `pub(crate)` and is re-exported.
- **docs/track-and-service.md:1562-1564:** one sentence: a load that repairs lines settles once, after the last repair, from
  the saved counts and rates.
- **wasm/mend_tests.rs `t6305_partway_turn_that_loses_service_is_reported`:** after its direct `b.mend_old_cycles(...)`
  (:119), call `b.w.rebuild_service()` before `record_stopped`, as T-6603's patch does. The mend no longer builds service,
  and the test checks the repaired network's service. No assertion changes.
- **Tests:** below.

## Readers, from a search
- `resettle()`: world/load.rs:129; wasm/mend.rs:158; wasm/saves.rs:234, :245, :250, :286, :294.
- `TrackWorld::loaded(`: wasm/saves.rs:184 (and the test fixtures T-6603 kept on `loaded`).
- `.reload()`: bin/demand_mem.rs:386; bin/realsave.rs:548; wasm/world_data.rs:295; world/load.rs:413, :742, :756, :778.
- `reload_as_saved`: wasm/mend.rs:148, :153, :211. `SavedFleet`: wasm/mend.rs:24, :33-48, :139, :196.
- `lowered`: world.rs:424; world/settle.rs:627-630; world/history.rs:108, :117, :156; wasm/service.rs:13 ->
  app/src/workers/clockMain.ts:792.
- `reload_with(`: world/load.rs:18 (`loaded`), :24 (`reload`); wasm/saves.rs:200 (the pin reload, now network only and
  before the one `rebuild_service`, so safe).
- `running_before_repairs(`: wasm/saves.rs:186; wasm/mend_tests.rs:111 (t6305). It now reads `build_line`, because no
  service exists yet when it runs.
- `mend_old_cycles(`: wasm/saves.rs:226, :260; wasm/mend_tests.rs:119 (t6305, which gets `rebuild_service` as above), :572
  (t6270, which checks routes only and needs no change).

## Deletes
- Three service builds and settles per repaired load (saves.rs:234/245/250 as service passes, and `loaded`'s build in `load`).
- The flag override in `reload_as_saved` (mend.rs:156-157), and the name `reload_as_saved`.
- `running_before_repairs`' read of `self.w.svc` (mend.rs:99-102).

## What the player will see
An old save that the load repairs keeps train counts closer to what was saved. On World Sandbox, lines 0, 1, 16 and 22 run
3-10 trains where master's load cut them to 2. The "counts were lowered" notice after a load shows only when the repaired
network really lowers them. Loads of such saves are faster (T-6603's bench: Korea -23%, day 324 -42%). A save that needs no
repair loads exactly as now. No new player text. Changelog: T-6603's speed item, with `--note "T-6722: old saves keep
their train counts"`.

## Edit time
**The Embajadores removal on World Sandbox stays about 3x master's (native: 16.0 s against 5.5 s; bench 16.5 s against
4.0 s) after this landing. The extra is a convergence cost, not more work for the extra trains.**
- **Same lines, same work per round.** The edit settles the sharing closure of the lines it touched
  (world/history.rs:1379, `sharing_closure`, settle.rs:291). That closure is built from which lines use which capacity
  resources, not from how many trains they run. A line at 8 trains is in it just as one at 2 is, so master and the tree
  step the same set of lines.
- **The rounds are what grew.** Each round does one `update_scoped` in both: 390 updates in 407 rounds on master, 1,443 in
  1,459 on the tree. A round is no dearer on the tree: 7.9 ms an update on master against 6.7 ms on the tree (T-6603.md
  probe). Honest work for more trains would show up as dearer rounds. Here it shows up as 3.6x the rounds.
- **Why more rounds.** With lines 0, 1, 16 and 22 at 3-10 trains, that track runs near full. Near full, a line's round trip
  rises steeply with its rate. The damped step (settle.rs:1118-1126) then overshoots or crawls, and a circling line is only
  caught after `SWING_TURNS` (3) turns at the same size (settle.rs:103-133). `hold_circles` (:141) holds one line at a time
  among lines that share track, so more circling lines on one track take more rounds. When several lines circle with
  different periods, the whole state repeats late or not at all, so `settle_counts` runs to its 80-round cap
  (settle.rs:993-1005). The `AUTO_ROUNDS` and pacing loops then start it again: 29 settles averaging 50 rounds, against 19
  averaging 21 on master.
- **This model can't remove it.** The fault is in how the edit's settle steps lines on nearly full track, and master hid it
  only by cutting four lines to 2 trains. Removing it means changing the step for full-track groups, for example by sharing
  them out with one `fill` from their fleets as `reshare_full` (settle.rs:1218) already does for edited lines. That moves
  figures on every save with full track and is a design round of its own. I'd file it as a follow-up: "Settling on nearly
  full track reaches rest in fewer rounds", serving P2, with this save's removal as its fixture.
- **Why landing anyway is right.** Master's 4 s comes from wrong counts: four lines running 2 trains that the player saved
  at 5-17. Only old saves whose load repairs lines can lose their cuts, so the slowdown is limited to them. But it is over
  2x in an edit, against a Performance goal (P2). Under CLAUDE.md that is Anita's call unless the orchestrator judges that
  well under 10% of players hit it. So the report carries an `Ask Anita:` line: land the right counts now and take the
  slower edit on repaired old saves until the follow-up, or hold T-6603 until the follow-up lands.
- **L2 is dropped.** Raising `retime`'s `OWN_END_ROUNDS` from 2 to 80 doesn't serve the invariant: settling once from the
  stored fleet doesn't depend on it. `own_ends` on full track isn't monotonic, so a debug stop at 80 could stall or panic.
  The 2.5 s `rt.own_end_settle` is the same contended track seen through end waits: what it costs is measured, not changed.
- **Stop rules, same run.** Check 3 runs master and the tree on the same save and the same edit, back to back under the
  same core hold, and compares the two.
  - Stop and report, without tuning, if the tree's edit rounds are more than 3.6x master's in that run (T-6603's ratio,
    so worse than explained).
  - Stop and report if the tree's rounds per update are more than 1.2x master's (then the cost is not only rounds).
  - Stop and report if line 22 is not 8/8/9.

## Derived state
None added. Rates, counts and pacing are still stored in the save and read once. The `end_wait` that the load takes from a fresh
service starts at 0, which is a defined start. Storing it in the save would make even an unchanged load exact, but it is a
save-format change that wouldn't help old saves. Not needed here.

## Production files
- `trainworld/sim/src/track/world/load.rs#loaded#opened#reload#reload_with#resettle#settle_net#rebuild_service`,
  `trainworld/sim/src/track/wasm/saves.rs#load`, `trainworld/sim/src/track/wasm/mend.rs#running_before_repairs#mend_old_cycles#settle_mended#relay_load_lines`,
  `trainworld/sim/src/track/service/build.rs#build_line`, `trainworld/sim/src/track/service.rs`, `trainworld/docs/track-and-service.md`.
- Tests: `trainworld/sim/src/track/wasm/mend_tests.rs` (the new test, t6305's setup, T-6603's `t6603_join_mend_builds_service_once`).

## Tests and done command
1. **`t6722_load_counts_ignore_repair_passes`** (wasm/mend_tests.rs, next to T-6603's `t6603_join_mend_builds_service_once`):
   - Use T-6603's 2-4-2 fan fixture, plus a headway line B on the same double track. Before the join repair, line A's
     route crowds B's track and cuts it; after the repair it doesn't.
   - Save at `STORED_JOINS_LEVEL - 1` and `b.load` it. On master that runs four passes.
   - Then put the decoded fleet back on b's repaired network (`line_trains`, `line_auto`, `line_tph`, `settle_kept`,
     `line_pace` from `save::decode_at`), save at the current level, and load into c. That is one pass.
   - Assert b's counts and rates equal c's. Run it on master first: it must fail there.
   - If no shape cuts B within 2 runs, stop and report the shape. T-6603's one-"service" assert and check 3 then stand as
     the pass test.
2. **T-6603's `t6603_join_mend_builds_service_once`** stays: one "service" step per load. It fails on master, where there
   are four.
3. **Native, World Sandbox, master against the tree in the same run.** A one-off ignored test, added to
   load_timing_tests.rs in the tree and in a master tree (`checks/agent-tree.mjs`), removed before landing. Numbers go in
   notes/T-6722.md.
   - Load `artifacts/trainworld/held-saves/saves/trainsworld-world-sandbox-day-73.save` (`T6179_SAVE`) and print every rail
     line's counts.
   - Then `remove_station(520)` + `settle_owed` with `scans::take_steps`. Print `sc.calls`, `sc.rounds`,
     `sc.update_scoped` (calls and seconds), `stc.unpaced`, `rt.own_end_settle`, and how many settles ended at the
     80-round cap.
   - Run both binaries back to back under one core hold. Judge them by the same-run stop rules in Edit time.
- Done:
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (counts move capacity use)
  - `agent_cargo.py wasm`, then `node trainworld/checks/held-saves.mjs --new <tree wasm>` (the load path changed: 0 failures,
    as T-6603 got on 40 saves)
  - `node trainworld/checks/gates.mjs --change fix`
- Budget: "Trip figures, sim". The orchestrator runs the NYC figure diff plus World Sandbox (rail/day, and lines 22, 1, 16,
  0 and 21), and asks a builder for the same 4-save `perf_bench compare` T-6603 ran.

## 4. How T-6603 lands
T-6603's single rebuild is this landing, so it gives **the model's counts, not master's**. World Sandbox moves +2.9% for the reason in
§2, and that shift is accepted. It is not pinned as a route change: held-saves checks routes and rail length, and T-6603
passed it. Proof at landing:
- held-saves passes with 0 failures and no new pins.
- Check 1 passes and failed on master. Check 2 passes.
- Check 3 shows line 22 at 8/8/9, and the edit's rounds and rounds per update against master's from the same run, within
  the stop rules.
- The bench compares against the `base` column of the same `perf_bench compare` run, not earlier figures. The World Sandbox
  edit row is expected at about 3-4x base until the follow-up, and goes to Anita as the `Ask Anita:` line in Edit time.
  Korea, day 324 and NYC are expected no slower than base.

## Track rules
docs/track-rules.md: no rows added, removed or changed (service settling, not track).

## Estimate
- T-6603's code is written and reviewed. A rebase, one new test (it needs a fixture shape), the t6305 line, a doc line, and
  the native run on two trees. About 75 min, Astra (gpt-6.3-astra). T-6603's own run took about 2 h with its bench.
- The follow-up on settling near full track is not estimated here: it needs its own design round.

VERDICT: simplest for the load. "Settle once from the stored fleet" is T-6603's own structure, and a separate master landing
would only write a fleet restore that T-6603 then deletes. Nothing simpler removes the edit slowdown: it lives in the edit's
settle, which master's wrong counts only hid. That is the follow-up, and Anita's call meanwhile.
