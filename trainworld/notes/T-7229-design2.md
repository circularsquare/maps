# T-7229 design round: automatic turnbacks wait as planned junctions

**Calls made 12-22 (orchestrator):** option 1. T-7443 lands first. `t7227`'s changed expected result is approved. Comparing `t6565`'s cash within the 1e-6 the test already uses for its price is approved if only the last digit differs. `kept_money` keeps all its asserts. Steps 2 and 3 (the window compared last) land alone if the rest runs past 90 minutes. If edit-work.mjs shows no less work for `busy-turnback`, stop. If another real fault of this kind turns up after this, option 2 is reopened: no third round of closing gaps.

Written from master and tree t7229 by reading only. Nothing was run, no file was changed, and plan mode gave me no Write tool, so the plan is only in this message. Short paths are under `trainworld/sim/src/track/`.

**At the top**
- **Recommendation: option 1, finish landing 2, with two causes fixed at the source instead of reader by reader.** T-7443 (drop the dead-end exception) lands first.
- **The second reader's case for a real split does not hold up in code.** Of eight "missed readers", one causes a failing test (T-7443 removes it) and one is a small price error.
- **I disagree with both notes on the 13 timing tests.** They blame piece numbers. By reading, the cause is the order of planned windows, a fix of a few lines.
- **The task's goal line promises slightly too much.** If the clicked line already runs, its own edit still settles the lines sharing its track (`world/history.rs:1720-1722`). What stops is rebuilding the other lines because their track was cut. The full gain is for a line that isn't running yet.
- No refusal, rollback or undone edit is added. No goal gets less true.

## The three options

| | 1. Finish landing 2 | 2. Real split, trains moved in place | 3. Stop at master |
|---|---|---|---|
| Landings | 1, after T-7443 | 4-5 (my estimate; the reader says 2-3) | 0 |
| Lines | about 350 fewer in three production files already (crossovers 1829 to 1683, manual_crossover 688 to 489, turns 1335 to 1324); reroute.rs +8; about 20 more to add | rough guess: 600-900 added, 1,000-1,500 deleted | 0 |
| Player gets the goal | yes, within the limit above | yes, same limit | no |
| Main risk | two tests not yet traced | every store of a train's place must be moved, forwards and back | none |

**Why not option 2**
- **It was turned down on 12-14:** "the cost grows with the lines on the trunk, and each store missed is a bug" (notes/edit-independent-of-save-size-2026-12-14.md:88). T-6551 stored which tracks join and never touched trains. T-7314 was folded into T-7313, which narrows settling. Neither tried this.
- **A split is not a renaming.** It rounds the junction to the millimetre (up to 0.71 mm along the track, `net/paths.rs:578`) and refits both halves (R7). A moved run would differ in its last digits from a rebuilt one, and the test-only checks compare the two.
- **What it changes:**
  - **Stored routes:** already follow a split.
  - **Runs:** `Run` has about ten fields that count entries (service.rs:57-113). Capacity, the weekend service, the kept pre-edit lines, eras and the app's copies also name pieces. Run-entry terms appear on 343 lines in 31 non-test files.
  - **Undo, redo, taking back a click, dropping the crossover:** each needs the reverse move.
  - **Saves:** those since 12-16 holding planned junctions need converting on load.
  - **Piece numbers:** every split takes a new one, so ties move more, not less.
- **Its real gain:** one kind of junction for every track walk. That is worth having, but not at this price.

**Why not option 3**
- Owed train work cannot simply be held until Edit stops ends. Every ordinary edit, undo, priced trial and save finishes it first (`wasm/edits.rs:177-186`, `clockFollowUp.ts:148-153`).
- Holding it would also freeze the edited line's own figures.
- Holding only the other lines' share needs their old runs to read cut track, which is option 2.
- T-7313 makes the settle and timing cheaper either way. It does not stop the rebuild.

## The reader's claims, checked

**Count:** 150 mentions of `host_at`, `blueprint_host`, `blueprint_nodes` or `bp_hosts` in 32 non-test files, against its "50 in 20". Most are the code that makes, stores or draws junctions. Track walks mostly use `ports_at` and `port_s`, which need no branch.

| Claimed missed reader | Verdict |
|---|---|
| `shunt_back`, `far_turn_run` (shunt.rs:247, :316) | **Real**, causes `t7401`. Only the dead-end test reads the difference, so T-7443 removes it with no new reader |
| `corridor_run` in `build_cands` (net/propose.rs:226) | **Real, small.** Room is read over the whole piece, so a second crossover can be priced slightly too quick. `turn_fits` still checks the place |
| `stub_walk`, `push_shunt_legs` (stubturn.rs:267, :382) | **Partly.** A planned branch is passed without a fork. At a crossover the cut track also goes straight on |
| ways.rs `branch_through`, `merged_pair` (:658, :923) | **Partly.** `port_count` includes the host and `node_ports` doesn't. It matters only where two planned branches share a junction, not for crossovers |
| throat.rs `to_first_stop` (:124) | **Right as it is for running trains:** they shouldn't read an unbuilt crossover |
| `end_kept_op` (wasm/stations.rs:1357) | **Covered** by `bp_crossover_hits_span` (net/stations.rs:1172, :1251) and `reached_crossovers` (wasm/stations.rs:1447) |
| spread.rs, spread/way.rs | **Wrong as stated:** they use `ports_at` and `port_s` (spread.rs:851; way.rs:391, :436). I didn't prove every room case |
| 0.1 mm against 1 mm | **Real and unavoidable** for planned lines. A running line should not see it |

`build_sections` already ignores a branch no train uses (`live_ports`, capacity.rs:422, :477), so that part of its option 2 isn't needed.

## 1. The model
**A planned junction becomes real only when a piece ending at it is built. Until then, running lines read nothing of it, and a planned line picks the route it would pick after the cut.**
- `apply_host_edit` stays the one owner of the first half.
- **Second half, new:** a path entry keeps its planned window in bits above its track key (`with_span`, net.rs:1634). `cycle_starts` (net/cycle.rs:1762) and `app_order` (net.rs:1585) therefore compare windows before tracks. Two equal routes can swap when a junction is planned instead of cut.
- **Evidence:** 13 of the 15 timing tests passed with "cut at once", although that run handed out different piece numbers from master.
- **Fix:** the window is compared last. With no planned junction every window is 0, so the order is exactly today's.
- **Nothing simpler:** ordering all ties by slot (the reader's idea) would move routes on every save.
- **Rule rows: 0 added, 0 removed.** The opening "Ties" line, R13 and R33 cover it.

## 2. What changes
1. **Rebase tree t7229** onto master with T-7443. Keep all of its production code.
2. **net.rs, `app_order` and `from_app_order`:** the window becomes the lowest part. The two must stay exact inverses, since `net/paths.rs` decodes the key.
3. **net/cycle.rs, `cycle_starts`:** sort by piece, part, key, direction, then window.
4. **Run the full suite once**, then handle what is left:

| Test | Do |
|---|---|
| 13 timing tests | Expected to pass. If the `shinkansen` ones still fail, my reading is wrong: stop and report |
| `t7401…` | Expected to pass after T-7443. If not, stop |
| `t7106…`, `t7412_a_shifted…` | Not traced. If they still fail, print both routes and costs, then stop and report |
| `t7231…` | **Don't loosen it.** It times a running line, which must not move at all. Find which reader sees the planned window |
| `t7326…`, `t6565…` | Setup: draw the twin's crossover with the same tool call as the other copy, then commit `planned_splits` |
| `kept_money…` | Setup: commit the crossover's `planned_splits` as well, so the old track really goes. All asserts stay |
| `t7227…` (Terminal part) | **Expected result changes:** from "no planned junction anywhere" to "none under East's built crossovers" |

5. If `t6565…` still differs only in the cash's last digit, compare the cash within the 1e-6 that test already uses for its price. **This loosens a check, so it needs your yes with the plan.**

## 3. Readers (grep on master)

| Thing | Where | Owner |
|---|---|---|
| `app_order` | net/cycle.rs:1037; net/paths.rs:91 | net.rs:1585 |
| `from_app_order` | net/paths.rs:108 | net.rs:1588 |
| `cycle_starts` | net/cycle.rs:1278, :1531 | net/cycle.rs:1762 |
| `apply_host_edit` | world/reroute.rs:30 | world/ops.rs:602 |
| `planned_splits` | world/ops.rs:651; wasm/turns.rs:620 (goes); wasm/addtrack_tests.rs:815 | world/ops.rs:5 |
| `plan_crossover` | wasm/turns.rs:441, :572; wasm/crossovers.rs:1634, :1811; tests.rs:1568; oneleg_tests:60; plats_tests:263; tram_tests:1715; answer_tests:307, :385, :389, :405, :546, :646, :747, :750, :798, :802, :1189, :1266, :1270 | wasm/crossovers.rs:363 |
| `plan_crossover_across` | wasm/turns.rs:583; wasm/crossovers.rs:1636 | wasm/crossovers.rs:427 |
| `plan_manual_crossover` | wasm/turns.rs:463, :601; wasm/route.rs:630 | wasm/manual_crossover.rs:148 |
| `lay_plan` | wasm/turns.rs:442, :473, :573, :584; wasm/crossovers.rs:1638 | wasm/turns.rs:327 |
| `split_point_ok` | wasm/crossovers.rs:293, :436, :437, :748, :752 | wasm/crossovers.rs:139 |
| `halves`, `halves_data` | wasm/crossovers.rs:52, :54, :164-180, :392-422, :1813, :1816; wasm/manual_crossover.rs:684-685; oneleg_tests:61, :64 | go |

## Deletes
- `assemble_crossover`, `crossover_s`, `halves`, `halves_data`, `split_planned`, and the separate splits and sketches in `plan_crossover` and `plan_crossover_across`.
- The five near-identical cutting blocks in `plan_manual_crossover`.
- All debug prints and switches from the tree's reruns.
- **Old saves:** nothing to convert. An unbuilt crossover on track that was really cut is an ordinary junction. No old path is kept.

## 5. What the player will see
Adding a stop or line that needs a crossover on busy built track no longer rebuilds the other lines there because their track was cut. That happens once, when you leave Edit stops and the crossover is built. If you undo or remove the crossover first, it never happens. While a crossover is still planned, a new line picks the same one of two equally quick routes as it would once built. There is no new in-game text.

Changelog, area track, draft: "Adding a stop or line that needs a crossover no longer recalculates other lines on that track until you leave Edit stops." Its author should check it against the running-line limit above.

## Not asked for
Nothing.

## 6-7. Edit time and derived state
- No whole-world scan, skipped cache or whole-save work is added. The new sort covers one station's starts.
- **Count:** `edit-work.mjs`, New York, tree against master in the same run. `busy-turnback` must do less than master and no other step more. **If it isn't less, stop:** T-7313 may already have taken the gain, and what is left is a cleanup.
- **Derived state: none new.**

## 8. Production files
- trainworld/sim/src/track/net.rs#app_order#from_app_order
- trainworld/sim/src/track/net/cycle.rs#cycle_starts
- trainworld/sim/src/track/wasm/crossovers.rs#plan_crossover#plan_crossover_across#split_point_ok#snapped_cut (new)#PlannedCrossover#assemble_crossover#crossover_s#lay_test_turnback#commit_test_turnback (new)
- trainworld/sim/src/track/wasm/manual_crossover.rs#plan_manual_crossover#wire_crossover_end#XoCuts (new)#cut_ends (new)#cut_end (new)#join_crossover (new)
- trainworld/sim/src/track/wasm/turns.rs#lay_plan#lay_join#lay_input#split_planned
- trainworld/sim/src/track/world/reroute.rs#apply_repair (new)
- trainworld/sim/src/track/wasm/tests/answer_tests.rs#lay_split#t7229_auto_turnback_waits_for_edit_stops (new)#t7326_line_planned_first_then_blueprint_scissors#t6565_drawn_crossover_on_running_line_owes_nothing#t7227_one_drawn_leg_gets_its_x
- trainworld/sim/src/track/wasm/turns_tests.rs#t7229_dropping_a_planned_turnback_restores_the_host (new)
- trainworld/sim/src/track/wasm/kept_tests.rs#kept_money_is_what_a_whole_rebuild_gives_after_each_edit
- trainworld/sim/src/track/wasm/oneleg_tests.rs#lay_tb
- trainworld/checks/lib/edit-steps.mjs#runCity
- trainworld/docs/track-rules.md

The tree's own diff decides if another test file belongs here. I couldn't run git to list it.

## 9. Tests and done commands
- **`t7229_auto_turnback_waits_for_edit_stops`** (in the tree, from `built_terminal_corridor`): the host stays whole and no train work is owed. Save and load keep both. After Edit stops, routes, runs and cash equal the cut twin. **Add:** the planned line's route equals the twin's before building too, at a Terminal with two equal routes. That is the window order's test.
- **`t7229_dropping_a_planned_turnback_restores_the_host`** (in the tree): dropping, cleaning up and undoing each restore the host's record.
- **Rule rows:** the tree already names these tests at R80 and R63, within five each.
- **Commands:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
  - `node trainworld/checks/edit-work.mjs t7229`
  - `node trainworld/checks/held-saves.mjs` (loading can lay crossovers; compare with master's result)
  - `npm run check --prefix trainworld/app`
  - `node trainworld/checks/gates.mjs --change feature`
- Check these with `worker_allowlist.py` before launch. I had no master result for `held-saves` beyond the old plan's "five lines already failing", so take a fresh one.

## 10. Order and estimate
- **Order:** T-7435, then T-7443 (before or after T-7438, not beside it), then this. T-7244 follows.
- **About 100 minutes, one Opus builder,** started fresh from this plan and the tree's notes. Similar: T-7411 93, T-7401 103, T-7228 120. T-7422 was planned at 90 and took 200, and this tree has already used 180.
- **If it runs over 90 minutes, split it:** steps 2 and 3 with their test can land alone. They already help crossovers players draw today.
- **Not worth a task now:** the small price error in `build_cands`, and two planned branches at one junction. I found no case a player would notice.

**On the edge:** planned junctions remain a second kind of junction, and a new track walk can still forget them. I'd accept that. If another real fault of this kind turns up after T-7443, reopen option 2.

VERDICT: simplest
