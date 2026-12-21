# T-7237 plan: train work after an edit reads only the lines it reached (landing 12c)

Written 12-20 against master 41c26fe54 by a read-only planner. Nothing was built, run or timed. Paths are under
`trainworld/sim/src/track/` unless they start with `trainworld/`. Background: notes/edit-independent-of-save-size-2026-12-14.md
sections 2, 4, 5; notes/T-6567-plan.md "12c"; notes/T-4133.md (why `before_edit` stayed whole).

**Differs from the task as filed. Read first.**
- **Four landings, not two.** The seven loops the task names are only the before and after readings. A search finds as many again in the
  settle, the capacity walks and the timing (table below). T-7237 becomes landing 1; 2, 3 and 4 are new tasks.
- **`cars_needed` stays one pass over the lines** (see "Stays"). Bounding it needs a kept total every fleet writer must update.
- **Schedule edits, undo of built edits and Construct still read every line**: they take the whole path (`TrackApi::commit`,
  `step_paid`), not the owed one. T-7236 moves Construct and New line onto it. The rest gain only from landings 2-4.
- No goal gets less true, no refusal added. Performance 1 gets truer and is not finished by this.

## Simplest model and invariant
**I-12c: a line's train record (its rates, headway row, departures, service, moves, running trains) is read into the run's
"before" just ahead of its first write in the run. Everything after the run compares only the lines held there.**
- Today `Before` (service/eras.rs), `Part.before` and `Part.ahead` hold every line, because which lines an edit reaches is not known
  when it starts (T-4133). It is known at each write: every writer already has its list. So the reading moves to the writes, keyed
  by line. `Owed.pre` (T-6567) already does this for the edit's own lines; it becomes the one store for rates and `Ahead` rows.
- The writes, and the list each has: `services_begin` (rebuilt, rescheduled, put back); `Service::update_from` (`affected`, known after
  `cap.update` and before the first profile is overwritten); `services_settle` (`settle_scope`, which also covers `place`, whose
  other lines share a resource with the edited ones); `TrackWorld::retime` (the scope of `own_ends`' lines); `timing::retime` (`redone`);
  `gap_moves` and `clamp_moves` (the line given to `set_eff`).
- **Does the settle move a line outside `settle_scope`? No** (T-4785: the scope is closed under sharing a resource, and every settle loop filters by it)
  **with two exceptions.** (1) `pace_merges`, `trains_from_counts` and `sync_daily_rates` don't filter, so they can finish work an earlier
  settle left on an unrelated line. (2) `settle_weekend` turning `rest_solved` on or off changes how every line's weekend is read. **The gap pass and
  the timing do reach further:** they join lines by a shared stop-to-stop hop or an overtake plan, not by a resource. So a reach worked out up front would be wrong, and holding at the write is right.
- **Why nothing simpler:** one closure at the start misses the gap pass's lines and the sharing a rebuild creates. A snapshot kept between
  edits holds only while the clock is paused (T-4133). Making the whole reads faster leaves them growing with the save.
- **Proof, in every sim test:** a test build also takes today's whole reading at the start, and at the end asserts that each line *not* held
  still reads the same (rates, `Ahead` row, lattice, moves, trip lengths, demand view). A forgotten write fails the suite and names the line it moved.
- Track rules: 0 rows added, removed or rewritten.

## Every whole-save loop on the path, from a search
Path: `pay_owed_step` (wasm/edits.rs:189) -> `settle_owed_step` (world/history.rs:948) -> `services_begin`, `_weekend`, `_settle`, `_time`.
L = landing that ends it.

| Loop | file:line | L |
|---|---|---|
| `before_edit`: lattices, trips, lengths, moves of all lines | service/eras.rs:180, :184 (service.rs:1248), :203, :206 | 1 |
| `note_changes` over all lines | service/eras.rs:251 | 1 |
| `line_rates_all`: at begin, `put_back_run`, `owed_worked` | world/history.rs:984, :915, :1029 (body :1155) | 1 |
| `ahead` | world/history.rs:985 (body :1464) | 1 |
| `demand_view` | world/history.rs:1650 (body :1882) | 1 |
| `line_car_value`, before and after | wasm/edits.rs:201, :1336 (body :1329) | 1 |
| place and retime run for an edit that reached no line | world/history.rs:1780, :1801 | 1 |
| who shared track before the edit | world/history.rs:1641 | 2 |
| `sharing_closure`, every resource per pass | world/settle.rs:286 | 2 |
| resources the edit touched | world/history.rs:1805 | 2 |
| `bottlenecks`, `line_limits_at`, `fill_pass`, `probe` | capacity.rs:207, :247, :1961; capacity/fill.rs:22 | 2 |
| `sharing_mates`, `reshare_full`'s group walk | world/settle.rs:1187, :1258 | 2 |
| `passing_timed`; `place`, `place_pass` | overtake.rs:303; spacing.rs:148, :298 | 2 |
| `crossover_diamonds`, all flat crossings, `owners` in `Capacity::update` | capacity.rs:1868 (body :881), :1862-1867, :1874 | 2 |
| settle's per-line loops and table copies | world/settle.rs:526, :535, :585, :625, :659, :942, :958, :1278-1344 | 3 |
| `pace_merges` | world/settle.rs:318-358 | 3 |
| weekend: `weekend_own`, `swap_in_weekend`, `settle_weekend`, `place_weekend` | world/settle.rs:741, :760, :828-924; world/load.rs:640-681 | 3 |
| `sync_daily_rates` (three calls a settle) | world/load.rs:773 | 3 |
| `limits_kept`'s key check and copy | capacity/limits.rs:149, :163 | 3 |
| lines touched: stations, return runs, `back_watch`, `any_one_way` | world/history.rs:1076, :1849, :1856; net/paths.rs:321, :346, :362 | 3 |
| `note_moved` over lines not rebuilt | service/build.rs:1096 | 3 |
| `timing::clusters`, `retime`, `spaced_pairs`, `own_ends`, `tail_follow` | timing.rs:162, :176, :345, :441, :459-503, :571, :1360 | 4 |
| `gap_moves`, `occ_table`, `components`, `shared_lines`, `shared_hops` | gap_pass.rs:433, :505, :876, :919; span/gaps.rs:186 | 4 |

T-6558's guard list (tree t6558, checks/reach-known.json) names these functions independently, for running stops, deletes and line deletes. It
also shows the largest growth on a click is in the apply and the row reads (`net.rs#at`, `node_platforms`), which this task doesn't touch.

**Stays, and why**
- `cars_needed` (wasm/money.rs:619): one small stored read per line, `weekend_own` inside it bounded by its early exit. Same for `refresh_slots` and `refresh_mix` (net/service.rs:34, :47).
- Flags sized to the line, piece or node count (`vec![false; n]`): one zeroed block, no record read.
- `Rates.out` (world/history.rs:1030), only for a run of several clicks: its undo must know that no other line moved since.
- `reslot` and game hours: every line by nature.
- A line stopping at a one-way platform is rebuilt after every edit anywhere (T-3348), with its closure. Its own rule, not this task.
- The kept money (wasm/kept.rs:986 `lines_moved`) runs when the rows are read, after this path. Worth its own task if the guard still names it.

## T-7267: not folded in; landing 1 shrinks it
It asks for `LineRates` to be passed through service/eras.rs, service/lattice.rs and service.rs instead of the swap in `before_edit_owed`. Those files are
mid-change in t7192b, and the reading goes through about ten functions (`lattice`, `spare`, `reach_over`, `trip_len_var`). After landing 1 the swap
covers only the edit's own lines, inside the one function that holds a line. Keep T-7267 at P3 after landing 1. Reading those lines at the click instead was looked at and
dropped: trains are noted when the work runs, and an earlier time would make departures in between vanish.

## Landing 1 (T-7237): the before reading is per line. 90 min, Gemini Neon, Opus review
- **service/eras.rs:** `Before` becomes the time plus a map from line to its lattice, moves, trip lengths, running trains and cars value. `before_edit` fills it for a given list,
  first reading wins; the whole path passes every line, so it acts as today. `note_changes` walks the held lines only.
- **service.rs, service/build.rs, timing.rs, move_train.rs, gap_pass.rs:** the open `Before` sits on the weekday `Service` during a run and each write
  listed above fills it first. The weekend copy never carries one: `settle_weekend` clones `svc`, so the clone drops it.
- **world.rs, world/history.rs:** `Owed.pre` holds rates, `Ahead` row and demand view per line, filled by `commit_local` before the apply (as now) and by the same
  writes. `Part.before`, the per-line tables in `Part.ahead`, and the overlay go. `put_back_run`, `rates_moved`, `demand_moved`, `none_at`, `reshare_at` and `found` read the held
  lines, or the lines the undo entry names. A run begun again keeps what it holds.
- **world/settle.rs `settle_weekend`:** where `rest_solved` is about to change, every line is held first (the first or last line with weekend trains; rare).
- **`settle_owed_step`:** when nothing settles, no weekend row and no nudge is set, the run ends after `services_begin`: no placing, no timing.
- **wasm/edits.rs:** `pay_owed_step` opens the reading at the game time it starts, as today; `by_rise` compares held lines.
- **service/check.rs:** the full walk needs a whole `Before`; it takes one when `TW_TRAINS_CHECK` is set.

**Production files**
- trainworld/sim/src/track/service/eras.rs#Before#before_edit#note_changes#touched_since
- trainworld/sim/src/track/service/check.rs#shadow#after
- trainworld/sim/src/track/service.rs#Service
- trainworld/sim/src/track/service/build.rs#update_from
- trainworld/sim/src/track/timing.rs#retime#own_ends
- trainworld/sim/src/track/move_train.rs#clamp_moves
- trainworld/sim/src/track/gap_pass.rs#gap_moves
- trainworld/sim/src/track/world.rs#Owed#PreLine#Part#Begun#Ahead
- trainworld/sim/src/track/world/history.rs#commit_local#before_edit_owed#put_back_run#settle_owed_step#owed_worked#found#ahead#services_begin#services_settle#demand_view#demand_moved
- trainworld/sim/src/track/world/settle.rs#settle_weekend
- trainworld/sim/src/track/world/load.rs#retime
- trainworld/sim/src/track/wasm/edits.rs#commit#pay_owed_step#settle#line_car_value#by_rise
- trainworld/sim/src/track/wasm/rebuild.rs#rebuild_parts
- trainworld/sim/src/track/wasm/tests/answer_tests.rs#t7237_owed_work_holds_only_reached_lines
- trainworld/docs/architecture.md (the "Blueprint track, stations..." paragraph)

**Tests.** Fixtures: `line_and_blueprint()` (wasm/tests/answer_tests.rs:21) and `copied_city` (wasm/tests/util.rs:708).
1. The new test must show: the same stop click and line delete in the first city hold the same number of lines at one and two copies; an open-ground blueprint click holds none.
2. The not-held assertion above, on in every sim test.
3. Existing and unchanged: the T-4442 run test (world_tests.rs from :540; its `settled` helper keeps the whole reading), `a_stop_added_at_an_end_moves_no_train`,
   `t6567_line_delete_and_new_are_answered`, `t6560_blueprint_undo_and_redo_are_answered`.

**Done when:** `agent_cargo.py test --full` passes with no expected result changed; `agent_cargo.py wasm` builds; one `play.mjs` run on NYC (stop click, line delete, undo) without error;
`gates.mjs --change refactor`. For the builder: her North America save, seven open-ground clicks, `settle_owed` median below master's in the same session (master was 9.7-10.3 ms, notes/T-6560.md).
**Stop if** the not-held assertion names a line no write on the list explains: report the writer, don't widen the list to every line.

## Landing 2 (new task): capacity is read by the lines' own resources. 75 min, Neon
**Invariant: a capacity question about some lines reads only the resources those lines use** (`Capacity::resources_of_lines`, kept by `update` since T-4444). No new index.
- `sharing_closure` spreads through it. `bottlenecks`, `line_limits_at`, `fill_pass`, `probe`, `sharing_mates`, `passing_timed` and `place` take the lines they are asked about; whole callers pass all.
  Resources are visited in ascending order, as now, so ties resolve the same.
- `services_begin`'s and `services_time`'s scans become that lookup plus `resources_at` for touched pieces and nodes.
- `Capacity::update` finds crossover diamonds and flat crossings at the hot pieces and nodes only. A build from nothing keeps the whole pass.

**Production files**
- trainworld/sim/src/track/capacity.rs#bottlenecks#line_limits_at#each_limit#update#probe#crossover_diamonds
- trainworld/sim/src/track/capacity/fill.rs#fill#fill_pass
- trainworld/sim/src/track/capacity/places.rs#resources_at#resources_of_lines
- trainworld/sim/src/track/world/settle.rs#sharing_closure#sharing_mates#reshare_full#settle_counts#trim_auto#auto_counts
- trainworld/sim/src/track/world/history.rs#services_begin#services_time
- trainworld/sim/src/track/overtake.rs#passing_timed
- trainworld/sim/src/track/spacing.rs#place#place_pass
- trainworld/sim/src/track/wasm/service.rs (the `bottlenecks` caller at :516)

**Tests.** `update_is_whole` (capacity/places.rs) passes unchanged. In test builds each scoped answer is compared with the whole pass, as `line_limits` already does. New
`t7237b_capacity_reads_follow_the_edit`: resources read by one stop click are equal at one and two copies. **Done when** those and the full suite pass with no figure changed.

## Landing 3 (new task): the settle loops over its scope. 90 min, Neon, Opus review
**Invariant: during an edit the settle reads and writes only lines in `settle_scope`; a load's scope is every line.** The scope becomes a sorted list with its flags, set once, and is what every loop in the table walks.
- `pace_merges` groups and re-paces in-scope lines only: a merge's lines share it, so a group is wholly in or out. Lines outside keep their pace.
- Weekend: the scope's own weekend lines are swapped in and put back, not whole tables copied. `sync_daily_rates` takes the scope.
- `limits_kept` checks the lines asked about. `any_one_way` is asked only when some line is flagged beside a one-way platform and not already listed.
- **May move a figure:** master can finish an unrelated line's leftover pacing on any edit; after this it waits for an edit that reaches it. That is goal P1 and matches T-4785, but the
  orchestrator's NYC figure run at landing must show it. An existing test that changes: stop and ask.

**Production files**
- trainworld/sim/src/track/world/settle.rs#settle_train_counts#settle_unpaced#settle_counts#pace_merges#trains_from_counts#over_cap_counts#auto_counts#trim_auto#weekend_own#swap_in_weekend#put_back_weekdays#settle_weekend#mirror_weekend#in_scope
- trainworld/sim/src/track/world/load.rs#sync_daily_rates#place_weekend#retime
- trainworld/sim/src/track/world/history.rs#services_settle#lines_touched_with#lines_ending_over
- trainworld/sim/src/track/world.rs#TrackWorld
- trainworld/sim/src/track/capacity/limits.rs#line_limits#limits_kept
- trainworld/sim/src/track/net/paths.rs#back_watch#back_over
- trainworld/sim/src/track/service/build.rs#note_moved

**Tests.** New `t7237c_settle_leaves_other_lines_alone`: two unconnected networks, one with weekend trains and one with a paced merge; editing one leaves the other's rates, pace, weekend rates
and phases the same to the bit, and lines stepped are equal at one and two copies. **Done when** it and the full suite pass, and the NYC figure run's shift is reported.

## Landing 4 (new task, after T-7192 lands): timing and gap pass keep unreached groups. 90 min, Neon
**Invariant: a timing cluster or gap component is looked at only if one of its lines was held in this run.** Both already keep each group's answer by a key (`timing_keys`, `gap_cache`); the cost left is working out every group and key to find that nothing moved.
- Groups are found from the held lines outwards (shared waits, following losses, plans, shared hops); the others keep their entry unread. `own_ends` and `tail_follow` walk the lines timed again.
- T-7192 rewrites `own_ends`, `retime`, `passing_waits` and `TrackWorld::retime`. Re-read this section against it before launch.

**Production files**
- trainworld/sim/src/track/timing.rs#clusters#retime#spaced_pairs#own_ends#tail_follow
- trainworld/sim/src/track/gap_pass.rs#gap_moves#occ_table#components#shared_lines
- trainworld/sim/src/track/span/gaps.rs#shared_hops
- trainworld/sim/src/track/world/load.rs#retime#gap_and_time

**Tests.** `gap_pass::CHECK` and `timing/check.rs` already compare with a whole pass: on for this landing's new test, which counts groups looked at (equal at one and two copies). **Done when** they and the full suite pass, and one guard run lists none of the functions in the table above for `open`, `delete`, `running-stop` and `delete-line`.

## Files shared with trees yet to land (from their diffs, 12-20)
| Tree | Shared files | Meets |
|---|---|---|
| t7192b (T-7192) | world/history.rs (`line_rates_of`, `put_rates`, `services_begin`, `services_time`), world.rs, world/load.rs `retime`, world/settle.rs `settle_weekend`, service.rs, service/build.rs `update_from`, timing.rs, capacity/limits.rs, world_tests.rs, docs/architecture.md | 1, 2, 3, 4 |
| t7192 (older tree of T-7192) | service.rs, service/build.rs, service/lattice.rs, timing.rs, capacity.rs, capacity/limits.rs, world/load.rs, world_tests.rs | superseded by t7192b |
| t4485 | wasm/edits.rs (`pay_owed_step`, `line_car_value`), wasm/money.rs `cars_needed`, capacity.rs, world/history.rs (`recheck_issues`) | 1, 2 |
| t4484 | capacity.rs (`Tag`, `push_crossing_tracks`), world/history.rs (`recheck_issues`) | 1, 2: rebase only |
| t7288 | wasm/edits.rs, wasm/rebuild.rs, net/paths.rs (other functions in all three) | 1, 3: rebase only |
| t7219, t7286 | wasm/rebuild.rs; world/load.rs (t7219, `reload_with`) | 1, 3: rebase only |
| t7287 | world/load.rs (`merge_old_stations`) | 1, 3: rebase only |
| t7294 | no production file; test files only | rebase only |

**Order:** T-7192 and T-4485 first, then 1, 2, 3, 4. T-7192 adds a field to `LineRates` and a set of owed lines in `services_time`; landing 1 written before it would be redone. T-7236 also edits `commit_local`: not beside landing 1. T-6558 (ready) should land before landing 4.

## Deletes
- Landing 1: `Part.before`, the per-line tables of `Ahead`, the overlay in `settle_owed_step`, `line_rates_all` and `demand_view` as readings of every line on the owed path.
- Landings 2-3: the whole-resource loops in the table; the table copies in `swap_in_weekend` and `settle_weekend`. No old path is kept as a fallback; whole callers pass every line to the same code.

## What the player will see
Nothing new to look at. On big saves the catching up after a station, a delete or a blueprint click ends sooner, so the next click waits less and new train times show up faster. Trains keep their places and the same trains are bought.
From landing 3, an edit no longer nudges a line elsewhere that an earlier edit had left half settled. Landing 1 alone mostly helps blueprint clicks and undo; a stop on a busy trunk still waits for the settle and timing until 2-4 land. No player text, no changelog item until a bench shows a difference a player would notice.

## Edit time and derived state
- Edit time: only takes work off. No scan added inside a loop, no cache skipped.
- Derived state: none new. The per-line "before" lives for one run, is written once per line and dropped at the end; it replaces three whole copies. Landings 2 and 4 use indexes and caches that exist.

## Estimate
Nearest: T-6567 (same functions, +158/-48) took about 117 min from launch to landing with its review and questions; T-6560 (+122/-16) 43 min. 90 + 75 + 90 + 90, about 5 h 45 min of one agent.

## For the orchestrator to decide
1. File landings 2, 3 and 4 as tasks and set T-7237's goal to landing 1's.
2. The guard is hand-run only when Anita says release planning has begun (a-2026-12-20-45). Allow one run at landing 4, or judge it on the copy tests alone.

VERDICT: simplest
