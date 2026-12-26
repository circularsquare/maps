# T-7738 plan: an edit pays only for what it touched

**Call made mid-build, 12-25 10:01 (orchestrator, to t7738):** The counter now has steps for your three edits (tree t7812, landing soon). Master's counts on the typical save, so you know what you are cutting: line color 801 M instructions, constructed platform sides 738 M, blueprint platform sides 731 M, blueprint level 709 M. Don't copy that tree's scripts; count as your plan says, and the landing gives the after figures for these.

**Call made mid-build, 12-25 10:14 (orchestrator, to t7738):** The review found no wrong price, charge or refusal. One fix: the comment on kept_check in wasm/money.rs:115-116 now says something false; say that edits and the HUD both read the kept figures and the whole sum checks them. Then rebase once onto master (T-7752 and T-7799 are in; wasm/rebuild.rs changed), agent_cargo.py test --full, wasm, the typecheck, the count on the typical save as your plan says, gates --change fix, and report ready to land with before and after for the steps that got cheaper and any that got dearer. reach-known.json is regenerated at landing, leave it.

**Call made mid-build, 12-26 01:57 (orchestrator, to t7738c):** Review of T-7738 landing 3: FIX 1 to 4. Read C:/Users/anita/projects/maps/artifacts/trainworld/review/t7738c-T-7738-final-20261226014933083530-opus.md in full, check each against the code, fix the real ones and name any that is not. (1) The network diagram keeps a line's old color after a recolor: diagramIn is set only when a full network is built. (2) The station picture has two owners, so after a platform change followed by a rename or recolor before the network arrives, the panel shows the old sides and the next click undoes the first change. Keep one latest picture per station, written by the edit's answer and by the query, the newer replacing the older. (3) Undoing a recolor no longer shows at the click: let the answer to undo and redo name the lines whose color changed. (4) The selection bar's length hover adds up upkeep from the old level: sum over limitPieces(bpPicked.value). For (2) and (3), try the exact steps in the game on the typical save and say what you saw. App only; typecheck and gates; at most 3 cores; no timing on the big save, that comes after. Update the task's notes in your tree and end with Fate.

**Call made mid-build, 12-26 02:27 (orchestrator, to t7738c):** Second look at your fixes: three hold, one gap is left in the station picture. Read C:/Users/anita/projects/maps/artifacts/trainworld/review/t7738c-T-7738-final-20261226022126314213-opus.md. Undoing a platform change (or any other edit that changes a station) sends no new picture, so the panel keeps the undone sides until the state is in, and the next click puts them back; a reopened panel can also open on an old picture. Fix it with one rule, as the review says: a picture goes with the station's patched record whatever the edit was, undo and redo included (the platformEdges test in clock.worker.ts goes), and the page drops a station's stored picture when its panel closes. Not needed: the copied line's color. Try it in the game on the typical save: change a side, undo at once, click the other side; and close, undo, reopen. App only; typecheck and gates; at most 3 cores. Update the task's notes, end with Fate.

Written 2026-12-25 against master e914aa960, by reading. Nothing was built or run; counts are from saved `edit-work` reports and notes/T-7737.md. Rust paths are under `trainworld/sim/src/track/`.

- **Differs from what was asked:** the goal is in seconds (under 1 s on the big save). These landings are judged on instructions; whether it is under 1 s is only known from her machine or the release timing.
- **Goals:** none further away. No new refusal and no rollback. Track-rule rows: 0 added, 0 removed.

## The rule
**An edit owes work only for what it changed.**
1. **Money:** the price comes from the records (pieces, stations, lines) the edit changed. Landing 1.
2. **Trains:** a line whose service comes out the same as before is not settled or timed again. Landing 2.
3. **Screen:** the answer waits only for what is drawn differently. Landing 3.

What each edit has to touch:

| Edit | Money | Trains | Screen |
|---|---|---|---|
| Line name or color | nothing | nothing | the line's row, its color on the map |
| Platform sides, constructed station (held until Construct) | that station's blueprint part | nothing until Construct | that station |
| Platform sides, blueprint station; blueprint level | the pieces and stations moved | planned lines there | those pieces and stations |

Today all three go `run` -> `commit` -> `commit_edit`, which prices the whole network twice and times lines again that did not change.

**Cousins on the same path, quicker with landing 1:** line groups, station names, own names and fares, joins, kept stops, speed limits, all schedule edits, bus and ferry edits, dragging a blueprint point, every blueprint kind or level change, move plans, one-track, upgrades, crossings, copy, Construct, new line.

## Where the time goes (master, WASM instructions)

| Step | Big save | Typical save |
|---|---|---|
| `drag` (blueprint point moved; same path as our three) | 6.60G | 0.705G |
| its undo (no pricing) | 3.10G | 0.083G |
| one whole price sum (notes/T-7737.md) | 1.69G | 0.332G |
| `open` undo (track far from every line) | 2.93G | 0.020G |

- Two price sums are 3.38G on big and 0.66G on typical: about **51%** and **90%+** of `drag`. That matches drag minus its undo.
- Most of the rest on big is train timing, even for track far from any line (`overtake::conflicts` 1.35G and `timing::cluster` 0.41G in the `open` undo).
- `drag` stands in for our three. None of them has been counted itself.

## Landing 1 (full plan): an edit is priced from the kept figures

### Model
`Kept` (wasm/kept.rs) already holds every piece's and station's part of the cost as exact whole-number sums, and renews only records an edit names. Invariant: **an edit's price is the change in the kept sums across it, plus the same corrections as today.**

- **Why it is safe:** the HUD already reads these sums, and `kept_check` holds them to the whole sum within 1e-9. The parts no piece or station holds (crossings, passages, buses, buildings) come from `other_cost_parts`, which stays a fresh read.
- **Undo and redo:** already unpriced. They name what they touched and `Kept` follows at the next read. No change.
- **Refused for a problem:** the network is as it was, nothing is named. No change.
- **Refused for money:** the one new case. `Kept` was already renewed for the edit, so what the put-back touched must be named too, or the HUD would show the refused edit's cost.
- **Why not simpler:** pricing only the named records before and after (`partial_cost`, as `trial_light` does) needs the full list before the edit is applied. A platform change can re-price neighbors found only afterwards; `Kept::refresh` already finds them. Skipping the price for names and colors would be a special case and leave the cousins slow.

### Changes
- **world/history.rs, `commit_with`, `commit_recorded`:** the bill argument becomes one pricing choice (new type): none, whole sum, itemized bill, or a reader the caller hands in. `forward` stays for the checks and impact it also drives.
- **`commit_edit`:** takes the reader. When it refuses for money, it hands the reader what `restore` touched.
- **`restore`, `make_again`:** none. `make_again` prices today and `step_paid` then sets the charge to 0.
- **`apply`:** whole sum (tests and tools, which have no `Kept`). **`trial_with_bill`:** bill, or whole sum without one, as today.
- **wasm/kept.rs:** the reader (new). First call: bring `Kept` up to the model, read the sums. After the services: name the edit's records, take re-priced pieces and noted lines as `kept_with` does, renew, read again. The rise is subtracted in the exact sums, then turned into a float, so a huge network can't round a small price.
- **wasm/touched.rs, `kept_with`:** shares that step with the reader, so there is one way to bring `Kept` up to date. Re-priced pieces are still named to the rows as well.
- **wasm/edits.rs, `commit`; wasm/rebuild.rs, `rebuild_parts`:** hand in the reader, made after `pay_owed`.
- `held_spreads`, `held_refund`, `move_plan_before` and `move_plan_adjust` stay: they read only what the edit names.

### Readers and owners

| Thing | Read at | Owner after |
|---|---|---|
| `total_and_built_cost` | world/history.rs:307,316 (`trial_light`), 1422,1445 (`commit_with`); wasm/links.rs:336,354; wasm/money.rs:128 (`kept_check`), 476 (test only); tests | net/costs.rs. The two in `commit_with` stay for `apply` and unbilled trials only |
| `commit_recorded` | world/history.rs:85,121,270,445,644 | world/history.rs |
| `commit_edit` | wasm/edits.rs:117,118,119; wasm/rebuild.rs:1940; tests.rs:1211,1259 | world/history.rs |
| `EditResult` costs before and after | wasm/crossings.rs:76,124; wasm/edits.rs:750,1084,1100; wasm/money.rs:448; wasm/stations.rs:445; wasm/upgrades.rs:150 (all trials); world/ops.rs:109,110 | trials keep their own sums |
| `rise`, `charge` | world/history.rs:27,122,129; wasm/edits.rs:373; wasm/money.rs:295,306,501,510; wasm/move_plan.rs:432,456; wasm/snapshot.rs:17 | `commit_with` |
| `Kept::refresh` | wasm/touched.rs `kept_with` | one shared step, used by `kept_with` and the reader |
| `Service::take_kept` | wasm/touched.rs `kept_with` | same step. Separate from the rows' own list, so taking it early hides no line from the page |

### Overlap
- **T-7739** changes `commit_edit`, `step_paid`, `trial_with_bill` and `services_begin`/`services_settle` in history.rs, and `commit` and `settle` in wasm/edits.rs. Shared with landing 1: `commit_edit`, `trial_with_bill`, `commit`. Landing 1 is built first and T-7739 rebases onto it (orchestrator, 12-25). T-7739's settle.rs functions are not touched here.
- **T-7799** edits rebuild.rs, links.rs and money.rs; `rebuild_parts` still calls `commit_edit` in its tree. **T-7749** edits touched.rs. Rebase on both. T-7744, T-7800 and T-7801 share no file.

### Tests (no new track test; two are extended)
- **Every edit in the whole suite:** in test builds `commit_with` also takes the whole sum, outside the scan counts (`scans::without_counting`), and asserts the two rises agree to 1e-9 of the network's cost. Tests already do these sums, so they get no slower.
- **`kept_tests.rs` `kept_money_is_what_a_whole_rebuild_gives_after_each_edit`** (its `rail` fixture is the one to copy) also shows: a paid edit does no whole sum (`Scan::TotalCost` is 0); an edit refused for money leaves `kept_check` empty and `costs()` as before; so do its later undo and redo; a platform side change and a blueprint level change charge what they did.
- **`world_tests.rs` `restoring_a_stop_edit_skips_construction_pricing`** stays as it is: a quote still does 2 sums, undo and redo 0.
- No expected result changes. If a charge differs, stop and report it with both figures.

## Deletes
- The whole price sum before and after every player edit.
- Pricing of off-history edits made again after an undo (`make_again`).
- The bill-or-nothing argument of `commit_recorded` and `commit_with`. No fallback to the old sum is kept in the game.

## What the player will see
The same prices, charges and refusals. Small edits answer sooner, most of all on networks with few one-way platforms. No strings. Changelog: one item, only once a count shows the drop.

## Edit time
Adds no whole-network scan. Renewing `Kept` is work the state after the edit does today, so it moves earlier; the state's own read then finds almost nothing left. `Kept::refresh` has a pass over the lines and one over the stored platform pushes. On the typical save a `ground` step including a state read is 13M in all, against 664M for the two sums. A refusal for money renews twice.

## Derived state
None new. `Kept` exists; it gets one more place to be brought up to date (the refusal for money).

## Count and stop rule
One run, `edit-work.mjs t7738 --saves typical`, tree against master. The orchestrator runs the big save at landing, or after T-7775.
- `drag`, `planned`, `construct` and `new-line` must each fall; their undos must not rise.
- If `drag` does not fall by most of the gap between master's `drag` and `drag-undo` in that run, or any other step rises, stop and report.

**Steps for T-7812 to add to the script** (each with its undo; not in this landing's files): line color on the busiest line (`set_line_look`), line rename, platform sides on a constructed and on a blueprint station (`set_platform_edges`), level of one blueprint piece (`set_edges_level`), and the blueprint price asked after a side change (`blueprint_quote`). Landing 1 can land on `drag`; landing 2 needs these.

## Files of landing 1 (on master)
- trainworld/sim/src/track/world/history.rs#commit_edit#commit_recorded#commit_with#restore#make_again#apply#trial_with_bill
- trainworld/sim/src/track/wasm/kept.rs#costs#refresh and the price reader (new)
- trainworld/sim/src/track/wasm/touched.rs#kept_with#drain_priced
- trainworld/sim/src/track/wasm/edits.rs#commit
- trainworld/sim/src/track/wasm/rebuild.rs#rebuild_parts
- trainworld/sim/src/track/tests.rs (the two direct `commit_edit` calls)
- trainworld/sim/src/track/wasm/kept_tests.rs#kept_money_is_what_a_whole_rebuild_gives_after_each_edit
- trainworld/docs/architecture.md (the kept-money paragraph: edits charge from it)

## Done
`agent_cargo.py test --full`, `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, the count above, `node trainworld/checks/gates.mjs --change fix`.

## Estimate
About 90 minutes. T-7737 (same file, 106 lines added) was estimated at 60-80 and took about 2.5 hours from launch to landing. Builder: Neon; prices are checked against the whole sum on every edit in the suite, so a wrong one fails loudly.

## Landing 2: a line that comes out the same is left alone (about 90 min, Opus)

**Checked 12-25**: `T-7738-l2-check.md` (VERDICT: simplest, pass with fixes) and three reads (`T-7738-l2-read-*.md`). Two fixes to what follows:
1. **Turning Space trains evenly on or off is not idle.** `Op::AutoSpace` touches nothing in `n.touch`, and `nudge::lines_of` doesn't list it, so `Begun::idle` in `services_after` would skip the spacing, its undo and its redo. Add `Op::AutoSpace { id, .. }` to `nudge::lines_of` (sim/src/track/nudge.rs), and one assertion that the switch through `edits` moves the trains and undo puts them back.
2. `cap_nodes` adds `t.stations` to `der.nodes` unsorted: don't `binary_search` it unless it is sorted first.
T-7852 (T-7739 comes out) changes `services_begin` and `settle.rs` first; start this landing on master after it, and read those functions again.
Written 12-25 on master 2d9a80efe (sim 483046dcb). By reading, plus one scratch count on the main tree's own WASM (`artifacts/trainworld/scratch/t7738-l2/probe.mjs`, `probe-big-count.log`). No product code was changed and no Rust test was run.

**Rule:** a rail line an edit lists is left out of the edit's train work when its new build equals the one it has, nothing set for it changed, and it runs over none of the track the edit touched. Otherwise it is done exactly as today. There is no third case.

### The prize: worth building
The big save (336 lines) has three lines stopping at one-way platforms (97, 102, 103). `Network::back_watch` lists them after every track edit anywhere, and each time their whole timing groups are timed again.

| Scratch count, big save | Instructions | Time in node, this machine |
|---|---|---|
| Track laid far from every line | 2,777 M | about 380 ms |
| The same with those three lines deleted (the control) | 39 M | 11 ms |

So 98% of an edit far from every line is this. From the saved `edit-work` counts of master after landing 1, M instructions, big / typical save:

| Edit | Now | Of it, timing (big) | What goes |
|---|---|---|---|
| Line color | 4,078 / 186 | 2,327 | nearly all, on both saves |
| Line rename | 4,078 / 190 | same work as color | nearly all, on both saves |
| Platform sides, constructed station | 3,273 / 121 | 2,323 | 2,300 to 2,700 on big, little on typical |
| Blueprint level | 3,211 / 94 | 2,323 | 2,300 to 2,700 on big, little on typical |
| Platform sides, blueprint station | 3,270 / 116 | 2,323 | 2,300 to 2,700 on big, little on typical |
| A stop added on an ordinary line | 3,273 / 67 | 2,277 | 2,300 to 2,700 on big, little on typical |
| A stop on the busiest line | 69,418 / 774 | 24,973 | under 5% |

- "What goes" is worked out from the control and the timing column, not counted on built code; the stop rule below checks it.
- Typical has no such line: laying track far away is 14 M there. Its gain is color and rename.
- The line with the most trains costs more to recolor than the script's: 10,896 M and 1.5 s for the first, 5,593 M and 0.8 s for its undo.
- **What stays:** sides held on a constructed station that lines stop at. At one with 7 lines it is 7,223 M (1.0 s) now, and about 4,400 M (0.6 s) after: the station is touched, so its lines are done as today. See "Left for later".

### What a line's service and waits depend on
Paths under `sim/src/track/`. "Build" is compared by `same_build` (service/build.rs); "table" by `RunSnap::line_moved` (world.rs), which exists and is not used here yet.

| Input | Read at | Compared by |
|---|---|---|
| Exists, broken, constructed, runs (blueprint, inactive city) | build.rs `build_line`, inactive.rs `stops_inactive` | build: `ok`, `built`, `running` |
| Stops, route, way back, waypoints, platform picks, exact line | build.rs `rail_line`, `build_run` | build: `stops`, `segs`, `nodes`, `node_s`, `shunts`, `stop_s`, `stop_idx`, `jump`, `pass`, `revisits` |
| Return with other stops; stop served again on the way back; count of stops with a dwell | build.rs 502, 136, 454 | **not today: add `asymmetric`, `end_back`, `dwell_stops`** |
| Loop kind, one way, turns at the ends, runs on into the return | build.rs `rail_line`, `with_ends` | build: `kind`, `loop_meet`, `one_way`, `ends`, `turn`, `carries_on` |
| Speed limits: track, the line's own, express, tram | build.rs `build_run` | build: `limits`, `tram`, `free` |
| Cars, train length | build.rs `rail_line` | build: `cars`, `train_len` |
| Boarding restrictions, hours shift, BRT | build.rs | build: `only`, `shift`, `brt` |
| Dwell, turnaround | capacity.rs `build_nodes`, service.rs `close_stand`, build.rs `profile_with_plan`, timing.rs `cluster_key` | **not by `same_build`** (dwell shows in `free` only with a stop between the ends, turnaround only where a train turns midway). Table |
| Trains, headways, rates, rows and hours, weekend, daily list, period slots | capacity.rs solve, settle.rs, service/lattice.rs | **not by `same_build`.** Table |
| Departures: phase, split, held offset, moved trains, own end wait (`line_end_k`) | timing.rs `cluster_key` | **not by `same_build`.** Table, and `svc.moves` in `line_moved`. `line_offset` is in neither: a nudged line is never left alone |
| Rates kept from a settle | settle.rs | **not by `same_build`.** Table (`settle_kept`) |
| Holds, profiles, timetable versions, round trip, trains needed | build.rs `update_from`, timing.rs `retime` | not compared: results of the rows above and below |
| Track places, crossings and neighbors on the same track | capacity.rs `update` | not compared: it rebuilds what is on touched track and tells every line whose waits moved, listed or not. A line on touched track is never left alone |
| Lines timed together with it | timing.rs `cluster_key`, `res_key` | not compared: the group's key holds the shared places, their users and each line's timetable, so it is timed again when any moves |

Name, symbol, color, group, fare by distance and build day are read by none of these. Demand asks for fares by its own flag (`lineFareDist: snapshot` in editTraits.ts).

### Model
1. **`service/build.rs`:** `same_build` becomes product code, with the three fields added. Keep its two full destructurings, so a new field in `LineSvc` or `Run` does not compile until someone decides on it. New `Service::builds_same(&self, net, l) -> bool`: `same_build(&self.lines[l], &build_line(net, l))`.
2. **`world/history.rs#services_begin`:** once `schedules` is complete and before `changed` is worked out, drop from `lines` each line for which all of these hold, cheapest first, so the build comes last:
   - it is a rail line. Buses and ferries stay as today: they share no track and are in no timing group;
   - it is not in `prev.lines` (a click owed before this one rebuilt it and still owes its settle), nor in `schedules` (which holds the lines an undo puts back), `t.weekend`, `t.route_lines`, `t.backs` or `edit.nudged`;
   - neither of its runs passes a piece in `der.edges`, `der.rails` or `der.moved`, or a node in `cap_nodes`;
   - `snap.line_moved(self, l)` is `(false, false)`;
   - `self.svc.builds_same(&self.net, l)`.
   With `rebuild_all` on nothing is dropped: that is the full way the tests compare with.
3. **Everything after follows with no change:** `changed`, waiting lines, what is settled, `update_scoped`, the weekend copy, first come first served, placing, `owe_end_k`. A dropped line stands where any line the edit never named stands today.
4. **One skip for both paths:** `settle_owed_step_at` already ends early when nothing settles, nothing is put back and no weekend or end wait is owed. Move that condition to `Begun::idle` and use it in `services_after` too; without it a color change still reads every timing group's key. `edit.nudged` must be empty as well there.

**Cost against saving:** the old service is already kept (`svc.lines`), and the settings before the edit are in `RunSnap`, taken by every edit. Nothing new is stored. All builds in a small edit on the big save come to 0.7 to 1.7 M of 3,000 to 4,000 M, so building a line a second time where it did change costs about nothing.

### Paths
- **Undo, redo:** the same function (`commit_recorded`, `step_local`). Lines whose rates are put back are in `schedules`, so never dropped. An undone color puts back no rates and ends early.
- **Quick clicks owed together:** `prev.lines` covers them. `line_moved` also sees a line whose service was replaced since the run began.
- **Hover quotes:** `trial` and `trial_light` run no train work. `trial_with_bill` (the blueprint price) uses the same function for the trial and its rollback. `timing_held` takes a line's timetable only in `update_from`, so a dropped line keeps its own. Its closing `retime()` still reads every key.
- **Loading a save, changed periods, bus rework:** `update_all`, `reslot` and `rework_buses` don't pass `services_begin`, so every line is built and timed as today.
- **Stops and waypoints:** both arrive as `Op::Line` with a new route, so both take the same path. No difference.

### Readers
- `Dirty.lines`, `service.rebuilt`: wasm/edits.rs `note_dirty_with`, wasm/invariants.rs, wasm/snapshot.rs `dirty_demand_lines`. A dropped line leaves these, so the page's "a train runs otherwise" goes false and it skips the trips and boarding pass. That is right: none does. `service.demand` never held a line only for being rebuilt.
- The line's row: `note_lines` notes `der.lines` when the edit is applied, before the train work, so a new color or name is still sent. Don't move the drop there.

### Behavior that differs
- A line at a one-way platform far from the edit was treated as set by it: its counts were snapped to what runs and its departures placed again. Now it is left. On the big save the first edit after loading changed the times of 3 of 336 lines; 0 is right.
- A color or name no longer makes other lines' waiting trains come back (`raise_waiting`).
- If a test expects the old way, report it with both values. Don't change it.

### Tests
- **In every Rust test (`#[cfg(test)]` in `services_begin`, after `update_scoped`):** each dropped line passes `laid_afresh` (a fresh build and the profiles its holds give), and its holds equal `holds_for` of the updated capacity. This runs on every edit in the suite; report the suite's time against master's.
- **Extend `wasm/scope_tests.rs#t7237_open_ground_click_does_no_train_work`** (no new test, so the count of track tests stays): add a line on `loop_past` from `oneway_tests.rs` (made `pub(super)`), and assert `back_watch(&[])` names it, so the fixture shows the fault. The far click, undo and redo must still finish early. Then recolor the express: no `tw.settle`, `tw.place_week` or `tw.retime`, and its row is noted.
- **In the same test, one change at a time against a twin with `set_rebuild_all(true)`:** dwell, turnaround, trains, cars, speed limit, boarding restriction, each through the player's call. Assert that `figures` and `line_end_k` match the twin's, and that the line was not dropped. Take dwell and turnaround on a line with only two stops, where `same_build` alone misses them. Break the table condition once by hand and see it fail.
- **At its end:** `forget_timing()`, `gap_cache` cleared and `retime()` change nothing, as in `t7315_former_mates_are_timed_again`.
- **Already there:** `scope_tests` (every twin with `rebuild_all`), `t7315_*`, `t7314_*`, `oneway_tests`, `the_weekend_service_takes_the_weekdays_rebuilt_lines`, the T-7739 tests, `invariants_tests`.
- **One game run:** on the typical save recolor and rename a running line, undo both; the list, the map and its trains follow each time.

### Overlap
None of T-7727's or T-7847's files are needed. T-7852 (being planned) changes `raise_waiting` and `Begun::waiting`, so it also touches `services_begin`: land one, then rebase the other.

### Deletes
`#[cfg(test)]` on `same_build`; the copy of the skip condition in `settle_owed_step_at`. Closes T-7792: those lines are still compared after each edit, at under 1 M.

### Edit time, derived state, visible
- Edit time: falls or stays. Added per listed line: a pass over its own pieces and one build. No scan of the network.
- Derived state: none.
- Visible: small edits answer sooner on a network with one-way platforms, color and rename everywhere. Changelog: one item.

### Count and stop rule
`node trainworld/checks/edit-work.mjs t7738b --saves typical`, then once `--saves big` before the report, tree against master in the same run.
1. **After steps 1 to 3, before the tests are written:** the typical count. `line-color` and `line-rename` must fall by more than half. If not, stop and report which function is left.
2. **On big:** `open`, `blueprint-level`, `built-platform-sides`, `blueprint-platform-sides` and `running-stop` must each fall by at least half of master's figure in that run. Below that the landing isn't worth its risk: stop and report.
3. No other step rises by more than the script's noise. Watch `new-line`, `construct` and `busy-stop`.
4. The count of lines retimed by the first far edit must not be above master's.
5. If a dropped line fails the test-build check and the cause is an input missing from the table above, add it once. A second missing input: stop and report, because the list can't be trusted.

### Done
`agent_cargo.py test --full`, `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, both counts, the game run, `node trainworld/checks/gates.mjs --change fix`. In docs/track-and-service.md, where the timetable is "redone only for the lines joined by such waits to what the edit moved", add the rule in one sentence.

### Estimate
About 90 minutes for an agent, Opus, plus landing. Most of it is the full Rust run and the test, not the code (about 60 lines).

### Left for later
Platform sides held on a constructed station with lines: nothing is laid until Construct, yet its lines are timed again. Skipping them needs a sound "nothing a train reads changed"; `trains_read` says yes today, because `StationData::built_view` compares the planned sides too, and riders already follow planned sides (`face_only`). Its own small task if 0.6 s at a 7-line station is still too slow.

## Production files
(landing 3, the one left; landing 2 is on master as ac1dae8ff)
- trainworld/app/src/workers/clock.worker.ts#*
- trainworld/app/src/workers/editTraits.ts#TRAITS
- trainworld/app/src/game/quotes.ts#refreshBlueprintQuote
- trainworld/docs/architecture.md (one sentence)

## Landing 3: the answer goes before the full state (about 60 min, app only)
Platform sides and blueprint level are answered only after the whole network state is built (`{}` in `TRAITS`, editTraits.ts). A map click is answered once its patch is sent (`patched` in clock.worker.ts, which needs `msg.click`); let these two use that. A color already answers after its rows, but a full network still follows and holds up the next click; its color is already sent on its own (`lineWord`), so send no network, as a rename does. Each platform click also asks for the whole blueprint's price at once (`refreshBlueprintQuote`), a trial Construct of everything on the same worker; ask only after clicks pause. The price would then update a moment later than today. The saving is JavaScript, which `edit-work` doesn't count, so the proof is one game run showing the order: answer, then network, then price. Check first that the station panel reads nothing from the network that the patch lacks.

## Not asked for
- Hover quotes that run `trial` price what they can by record but fall back to the whole sum (`trial_light`), and Construct sums twice more when a platform clears crossovers (wasm/links.rs:336,354). Worth moving to the kept figures later?

VERDICT: simplest
