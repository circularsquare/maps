# Code health review: track, 2026-12-13

Area: `sim/src/track/`, `sim/src/bin/`, `clock.rs`, `heap.rs`, `lib.rs` (322 files, 190,462 lines; about 109k
production lines without tests). First look at this area: the 11-28 run skipped it for the track rework (T-4521).
Read-only, no runs. Metrics: the "## track" section of
`artifacts/trainworld/scratch/orchestrator/code-health-metrics-2026-12-13.txt`.

**Overall state.** The area is hot (589 commits in two weeks, 88 titled as fixes) and most of the churn lands in the
TrackApi layer (`wasm/*.rs`) and `net.rs`. The model itself is reasonable: one `Network` of plain arrays, edits as
`Op`s with inverses, a strong test suite. What slows the next agent down is not one giant file but the same thing
worked out several ways: an edit committed through about 25 wrapper functions with positional bool flags, cached
("kept") reads checked against hand-copied pre-cache versions of themselves, three sibling timetable passes that each
carry their own copy of the per-train fitting loop, and the crossover single recognised and walked in five places.
A 6-line clone scan over the production files (scratch script, not kept) found the two biggest verbatim copies
(boarding hour, timing) in seconds; worth adding to `code_health.py`.

Sizes are minutes of one agent, from `tools/agent_tokens.py stats` (Trip figures, sim median 28; App logic 16; Edit
speed 37). Each fix is one landing with no behaviour change: Rust tests pass and, where marked sim, the NYC figure diff
is identical. Lines are production lines removed, estimated from the functions named.

---

## 1. An edit is committed through about 25 wrappers with positional bool flags

- **What**: one player edit passes down a ladder of near-identical entry points, each adding one bool:
  - TrackApi (`wasm/edits.rs`): `run`, `run_answered`, `run_unrecorded`, `run_off_history(with_edit)`,
    `run_free_off_history`, `commit_off_history(with_edit, free)`, `run_free(final_)`, `run_priced(charge, final_)`,
    `run_charged`, `run_charged_with(moved)`. Four of them repeat the same six-line prologue (dry check, `pay_owed`,
    fleet, `edit_start`, `before_edit`, `spendable`).
  - TrackWorld (`world/history.rs`): `apply_paid`, `apply_priced`, `apply_off_history`, `apply_off_history_priced`,
    `commit_priced(off_history)`, `commit`, `commit_off_history` (sets and clears `self.off_history` around `commit`),
    `commit_recorded(checked, back)`, `commit_with(checked, service)`, `apply_checked`, `apply_checked_inner(trial)`,
    `apply_checked_core`.
  - `world/reroute.rs`: `apply_and_derive`, `apply_and_derive_trial`, `apply_and_derive_with(check_back_watch, note)`,
    `apply_rerouted(rerouted)`, `apply_rerouted_checked(rerouted, manual_xo)`, `apply_rerouted_trial(.., mend)`,
    `apply_rerouted_inner(rerouted, trial, manual_xo, allow_mend)`.
  - Mode also travels in struct fields set around calls: `self.join`, `self.dry`, `self.off_history`, `self.manual_xo`.
- **Cost**: a rule about committing lands in one rung and not the others. f1fc40b25 (12-12) added "an edit buying
  nothing must not fill a fleet shortfall for free" to `commit_off_history` only; `run`, `run_priced` and
  `run_charged_with` don't have it. The `TrackFull` refusal lives only on the history path of `commit_priced`. A new kind
  of edit means picking a rung by reading all of them.
- **Fix**: one `EditMode { history: Recorded | Join | Off, price: Paid | Free | Fixed(f64) | Replacement(f64), final_ }`
  passed to one `TrackApi::commit(op, mode)` (one prologue, one epilogue, the fleet rule applied by mode, not by path)
  and one `TrackWorld::commit(op, mode)`; an `ApplyOpts { checked, trial, mend, manual_xo, note }` for the lower rungs.
  `run(op)` stays as the common call (258 callers); the other wrappers go. Land after T-6441 (running, deletes stations
  with track, likely in `edits.rs`).
- **Lines**: about 90. **Size**: 60 min. **P2.**

## 2. Kept reads are checked against hand-copied pre-cache versions of themselves

- **What**: when a read was made incremental (T-4299 kept money, T-4456 boarding hour per line), the old whole walk was
  kept beside it for `?patch=check` and the tests, as a second copy of the rule:
  - `Boarding::hour_whole` (`boarding.rs` 1017-1157, 140 lines) is the per-line `line_platforms` in
    `boarding/hour.rs` copied out: the clone scan matches 47 six-line windows between them.
  - `guard_conflicts_whole`, `guard_platforms_whole`, `profile_meta_whole` (`wasm/service.rs`), `crossings_whole`
    (`wasm/snapshot.rs`), `self_whole_upkeep`, `shares_whole`, `upgrade_upkeep_whole` (`wasm/money.rs`). `kept_check`
    compares three columns: kept, `Kept::from_whole` (the same code with nothing kept), and these copies. The flat
    crossing part of `guard_conflicts_whole` is verbatim `Kept::conflicts`.
  - The good pattern already exists beside them: `line_periods_whole`, `past_day_whole`, `trips_whole` call the same
    code with the cache off.
- **Cost**: a05fb72fb (T-5903, 12-09: riders waiting before the first train) had to edit both `boarding.rs` and
  `boarding/hour.rs`; any upkeep or guard rule change must be made twice or `kept_check` fails.
- **Fix**: every `*_whole` becomes the same code with nothing kept: `hour_whole` calls `hour_blocks(.., None)`;
  `kept_check` compares kept against `Kept::from_whole` only and drops its third column and the seven copies. Judgement
  call for the lander: the third column also checks that per-part sums add up to an independent total; T-4299 has run
  for two weeks with it agreeing, and the part sums keep their own unit tests.
- **Lines**: about 270. **Size**: 45 min. **P2.**

## 3. Three timetable passes each carry their own copy of the per-train fitting loop

- **What**: `timing.rs` `lead_in` (171 lines), `following` (147) and `tail_follow` (200) each: group follow resources by
  owner run, build the slower trains, then per level the same steps: fit each train behind the one ahead
  (`follow_one`), cap by room minus `lost_at`, bucket into `starts`, key by steps, `cluster_follow`, then the same
  hold-building retry loop that shortens stand and delay until the profile fits the slack. The clone scan matches 25
  windows between `lead_in` and `following`. `passing_waits` (108 lines) shares the grouping and the `Timed` build.
- **Cost**: d8d637554 (T-4546) counted a moved train's lost stand "in lead-in, following and the cluster key", three
  edits for one rule (133 lines into timing.rs). The copies have already drifted: `lead_in` finds the train ahead with
  `slow_ahead` (shared-terminal aware), the other two with `partition_point`; `lead_in` retries 8 times with T-5527's
  `want` target, the others 4 times without. Whether `following` should also be shared-terminal aware is now a question
  nobody asked.
- **Fix**: one `fit_behind(deps, e_at, slow, room, lost)` for the `each` vector and one `variants(reps, base holds,
  stand_at, span_end, tries, want)` for the retry loop; the three passes keep only what differs (where the stretch
  starts and ends, which slow trains). Keep today's differences as parameters so the NYC figure diff stays identical;
  note the `slow_ahead` drift as a question in the report. Sim.
- **Lines**: about 130. **Size**: 60 min. **P2.**

## 4. The crossover single is recognised and walked in five places

- **What**: "a single-track piece with linked ends joining two slots of a bundle, and the host slots it lands on" is
  worked out separately in:
  - `compile.rs` `is_crossover_single` (by `linked_onto`) and `parallel_host_chain` (by the linked ends' offsets);
  - `capacity.rs` `crossover_diamonds`, which calls `crossover_host_chain` and then recomputes the same two offsets with
    the same loop, then walks the chain again;
  - `wasm/crossovers.rs` `is_crossover_host` and `crossover_host_piece` (the same node-pair test from either side),
    `crossover_at_node_info`, and the host-slot lookup `map_to_mid` (in `parallel_host_slot_free`) and `mid_slot` (in
    `reconstruct_turnback_record`);
  - `net/stations.rs` `map_to_host` (anchor platform check, T-5294), a verbatim copy of `map_to_mid`;
  - `wasm/route.rs` `drawn_tail_merge` walks a one-track chain its own way where `tail_merge_host_chain` exists.
- **Cost**: `crossovers.rs` is the area's top file for fix commits (12 in two weeks): c9b21673e (4-track terminal
  turnback crossovers), 3ce93bf0f (2-track crossover side checks), c88eeaf64 (12-13, making placement and the wrong-way
  walk share one step rule after they disagreed).
- **Fix**: one `Network::crossover(e) -> Option<Crossover { chain, offs: [f64; 2], host_slot: [usize; 2] }>` in
  `compile.rs` beside `parallel_host_chain`, and `Network::host_slot(single, end, host)`; the others read it.
  `crossover_diamonds` drops its own offset loop and chain walk.
- **Lines**: about 90. **Size**: 60 min. **P3.**

## 5. The save's two longest functions read each block 1,000 lines from where it is written

- **What**: `save/decode.rs` `decode_read_at` (1,369 lines) and `save/encode.rs` `encode_as` (1,235) are the area's two
  longest functions: about 70 trailing blocks, each written in one file and read in the other. 60 blocks open with
  `if r.0.get(r.1..r.1 + 4) == Some(b"XXX1") { r.1 += 4;` where the newer 10 use `take_tag`. About 10 blocks are "count,
  then line indexes" (`LOW1`, `LFD1`, `LBR1`, `LBQ1`, `LXS1`, `LHO1`, `LMN1` ...), each with its own read and write loop.
  The `old` model writer (`encode_old`, `old_body`, the `old` flag in `encode_as`) is only called by tests.
- **Cost**: the most changed save files (decode 51 commits, encode 37, `save.rs` 60); every save-level bump reads both
  long functions. fe6e53036 (LXS2, level 69) landed with "Opus review fixes" of its own.
- **Fix**: `take_tag` everywhere, `r.indices(n)` and `w.indices(tag, iter)` for the index-list blocks, and each block's
  body moved into a `read_xxx1` / `write_xxx1` pair (the pattern `read_lpd1` and `read_lmv1` already follow), so both
  top functions become ordered lists of calls. No format change: the save tests' round trips guard it.
- **Lines**: about 110. **Size**: 60 min. **P3.**

## 6. The tight crossover fit is a bool threaded through nine functions

- **What**: `wasm/crossovers.rs`: `aggressive: bool` (T-5208) is passed through `free_spans_ex`, `anchor_obstacle_ex`,
  `crossover_span_ex`, `plan_crossover_ex`, `spot_on_piece_ex`, `spot_on_side_ex`, `parallel_host_slot_free`,
  `plan_parallel_crossover`, and `turns.rs` `lay_alongside`; each `_ex` has a plain wrapper passing `false`. The
  clearances are set in two near-copies, `busy_spans` and `busy_spans_aggressive`, and again inline as
  `if aggressive { AGGRESSIVE_PLAT_CLEAR } else { PLAT_TURNOUT_CLEAR }` and two `least` computations.
- **Cost**: fc9a6a935 (12-13) had to thread "normal then tight fits" through the turnback walk again; a clearance change
  must find every `if aggressive`.
- **Fix**: `enum Fit { Normal, Tight }` with `plat_clear()`, `least_s(gap, v_cap, kind)` and one
  `busy_spans(net, e, slots, fit, for_auto)`; the `_ex` names and their wrappers fold into one function each.
- **Lines**: about 50. **Size**: 30 min. **P3.**

## 7. A station's spread has a dozen entry points around one 12-argument function

- **What**: `net/spread.rs`: `station_spread`, `station_spread_as`, `compute_station_spread_full`,
  `compute_station_spread_excluding`, `compute_station_spread_in`, `compute_station_spread_with`,
  `refresh_stored_spread_s`, `refresh_stored_spread_s_with`, `spread_of`, `spread_of_with_nodes`,
  `spread_shifts_with_nodes`, `spread_of_members`, all ending in `spread_groups_raw` (12 positional arguments, three
  bools in a row). The "gather each member's platforms, dedupe nodes, sort, take plen" block is copied in
  `refresh_stored_spread_s_with` and `spread_of_members`; the `with_len` build in `spread_of_with_nodes` and
  `spread_shifts_with_nodes`. `world/ops.rs` `apply_spread_updates` has `process_full` and `process_s_only`, two
  closures differing in one call.
- **Cost**: three open spread tasks (T-6234, T-6304, T-6447) will each read the ladder to find which entry they need;
  `net/spread.rs` had 46 commits in the window.
- **Fix**: a `SpreadAsk { planned, built_only, check_others, skip_clear, allowed }` and a `gather_members(members,
  planned)` helper; the wrappers that only set flags go. Land after T-6447 (running, in `spread_clear`).
- **Lines**: about 70. **Size**: 45 min. **P3.**

## 8. route.rs holds the drawn crossover and tail merge, 760 lines of crossover code

- **What**: `wasm/route.rs` (2,623 lines, TrackApi's biggest impl block at 2,597) mixes the drawing tool's route with
  `drawn_crossover` (378 lines) and `drawn_tail_merge` (379), which belong with the crossover planner they call
  (`plan_manual_crossover`). The route result `(Op, Vec<Pi>, Vec<u32>, Vec<u32>)` is spelled out in 12 signatures, and
  "release the nodes and edges of a rejected try" is written out 11 times in route.rs alone.
- **Cost**: route.rs has 8 fix commits in the window; every agent changing the route reads past 760 lines of crossover
  code to reach it.
- **Fix**: move both functions into `wasm/drawn_xo.rs` beside `crossovers.rs`; a `Routed` struct with `release(self,
  api)` and a `try_or_release` helper for the rejected-try pattern.
- **Lines**: about 40 (and route.rs down to about 1,850). **Size**: 45 min. **P3.**

## 9. Small twins

- **What**, each a short fold:
  - `StationData` and `Station` (`net.rs`) declare the same ten fields; `station_data` and `set_station` copy them one by
    one. A shared `StationInfo` struct embedded in both.
  - `MovePlan::subset` and `without_roots` (`net/move_plan.rs`) are the same 30-line copy with the filter inverted;
    the "planned faces become built" block is in both `net/move_plan.rs` and `wasm/move_plan.rs`.
  - `apply_spread_updates`' `process_full` and `process_s_only` (`world/ops.rs`), one closure with the compute call as
    a parameter (if not folded into finding 7).
- **Lines**: about 70. **Size**: 30 min. **P3.**

---

## Covered or left out

- `bin/realsave.rs` `main` (680 lines): T-6451 (running, real network packs run their lines) is in it now.
- `net/spread.rs` `spread_clear`: T-6447 (running); finding 7 waits for it.
- The legacy by-axis station (`PlatformPlace::Axis`, `StationData::one`, 85 references) is a second station model, but
  live: 0.4 saves load with it and get the redraw offer. Not dead; T-5489 (someday) is the larger track model change.
- `bin/joint_gravity.rs` `solve` (911 lines, the area's third longest function) is demand pipeline code; see the
  procedure note.

## For the procedure next time

- `sim/src/bin/` sits in track's AREAS row, but about 4,300 of its lines are demand tools (`joint_gravity`,
  `pack_gravity`, `trip_bands`, `calib`, `demand_mem`, `demand_bench`, `frontier`, `market_pack`, `pack_walk`,
  `cross_everyday`, `start_difficulty`, `zone_summary`). Split the row by file or move those to demand.
- A clone scan (6 normalised lines, tests and comments dropped) found findings 2 and 3 at once. Worth a section in
  `code_health.py`: the top pairs of files sharing windows.
- Track is too big for one agent's careful read; next time split it into model (`net/`, `world/`, `save/`, `compile.rs`,
  `capacity.rs`), service and timing (`service*`, `timing.rs`, `boarding*`, `runs.rs`), and TrackApi (`wasm/`).

Total: 9 findings, about 920 production lines, about 435 agent minutes.

---

## Neon's check

Checked against master (`13489b6d8`):

1. **Keep** (waits for T-6441): verified 9 `run_*` + `commit_off_history` in `wasm/edits.rs`, 12 `commit*`/`apply_*` in `world/history.rs`, 7 `apply_*` in `world/reroute.rs`; the 6-line prologue is copied 4 times and the `no_purchase` fleet shortfall rule sits in `commit_off_history` alone.
2. **Change** (picked as first landing): verified `Boarding::hour_whole` (137 lines) duplicates `boarding/hour.rs`, and all 7 `*_whole` copies are called only by `kept_check`; however `hour_whole` and `TrackApi::boarding_hour_whole` take `&self` while `hour_blocks` takes `&mut self`, so share a `&self` `fill_trip_loads` + `line_hour` + `assemble` path instead of calling `hour_blocks(.., None)` (keeps the WASM signature unchanged).
3. **Keep**: verified `lead_in`, `following`, and `tail_follow` in `timing.rs` duplicate the follow-fitting, clustering, and retry loop, and have drifted (`slow_ahead` vs `partition_point`, 8 tries + `want` vs 4 tries without).
4. **Keep**: verified all five places (`compile.rs`, `capacity.rs` `crossover_diamonds`, `wasm/crossovers.rs` including `mid_slot_for` and `reconstruct_turnback_record`'s `mid_slot`, `net/stations.rs` `map_to_host`, `wasm/route.rs` `drawn_tail_merge`).
5. **Keep**: verified 54 blocks in `decode_read_at` still match `r.0.get(r.1..r.1 + 4)` instead of `r.take_tag`, and `encode_old` / `old_body` is called only by tests.
6. **Keep**: verified `aggressive: bool` is threaded through 6 `*_ex` functions + wrappers, `TurnbackSpot`, `busy_spans_aggressive`, and `turns.rs` `lay_alongside`.
7. **Keep** (waits for T-6447): verified 12 entry points in `net/spread.rs` funnel into the 12-argument `spread_groups_raw`.
8. **Keep**: verified `drawn_crossover` (379 lines) and `drawn_tail_merge` (380 lines) sit inside `wasm/route.rs` alongside 9 repeats of `(Op, Vec<Pi>, Vec<u32>, Vec<u32>)`.
9. **Change**: verified `MovePlan::subset`/`without_roots` and the `face_plan` -> `face_planned` loop are verbatim twins, and `StationData`/`Station` share 10 fields; fold `world/ops.rs` `process_full`/`process_s_only` into Finding 7 (spread plumbing), and note `StationInfo` touches many callers across `sim/` unless `Deref` is used.

No new findings added.
