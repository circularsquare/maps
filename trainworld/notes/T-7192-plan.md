# T-7192 plan: lines set by train count overtake in both directions

**Call made mid-build, 12-20 17:15 (orchestrator, to t7192b):** Review findings: artifacts/trainworld/claude-reviews/t7192b.md (Opus, FAIL; read it whole). Main finding: an edit's search moves a count line's k, but the weekend service and weekend rates keep the old k (load.rs:477-529 runs no weekend re-solve or settle), so a reload re-settles weekends differently from the edit. Fix it so weekend service follows the same stored k after an edit, with one writer. The old-save point is not a change: the plan's 'search once on first load, saved by the next save' stands. Fix the other real findings too, then run your full tests (agent_cargo.py test --full), held-saves.mjs --landing --new trainworld/app/src/wasm/track after agent_cargo.py wasm, and the gates, and report. Ask before any expected result, a loosened check or a rule changes.

**Call made mid-build, 12-21 02:11 (orchestrator, to t7192b):** Your finished work is being landed and its rebase onto master stopped. Master deleted net/copy.rs (T-6837) and timing/check.rs (T-7307); I took both deletions. What your branch had changed in them is in artifacts/trainworld/scratch/t7192b/fetched/changes-in-deleted-files.diff: the network copy now lives in wasm/tests/util.rs, so carry line_end_k over there if that copy still needs it, and drop the check.rs part if nothing reads it. Left for you: sim/src/track/timing.rs. Settle it, then agent-tree.mjs continue t7192b until the rebase is done, and change nothing else beyond what the rebase needs. Report what you settled by hand.

Neon check findings folded in (orch 14 helper, 12-20).
Each checked against master (history.rs, timing.rs, load.rs, net/edit.rs): all hold. One more of the same kind found:
`spaced_pairs` also calls `timing::fit`, so it must pass no owed lines.

**Call made mid-build, 12-20 14:28 (orch 12):** the two circle tests in world_tests.rs that used the unmerged 10/12 shinkansen pair change only their setup (a line sharing a merge, so the averaged-wait circle still applies); every expected result stays. The unmerged 10/12 local no longer circles at all, which is the whole-gaps change working.

**Call made mid-build, 12-20 14:30 (orch 12, after the Opus design round notes/T-7192-design.md), replacing the k sizing below:** on eligible count-line slots, size the round trip, return offset and mean trip length from the run profile without the line's own averaged passing waits (stored once per run and slot), so RT = base0*N/(N-k), with k from one pure upward search computed once per retime; passing_waits' station and cluster setup is shared, not copied; floor and own_ends read that one result.

**Call made mid-build, 12-20 13:40 (orchestrator, answering t7192's question 1):** (1) Yes, on one condition: end_wait for count lines is written only where round_trip_at solves k, every solve, and nothing else ever writes or edits it, so it is a solve output, not a second copy to keep in sync. Say so in a comment at that write. (2) A, but decided in one place: own_end_slot returns no own end when k0+k1 >= N, so floor is used; no per-line or per-slot flag. (3) A: count lines that share a merge with another line don't get an own end slot, so nothing oscillates (her standing preference is conservative behaviour). Record all three at the top of your notes as mid-build calls. Question: "Implementing Anita 12-20 whole-gaps call and review findings on T-7192. Three details to confirm before editing: (1) Storage: keep LineSvc::end_wait in seconds for headway lines untouched (bit-exact master, T-7202 unifies later), add end_wait_k: [[u32; 2]; SLOTS] for count lines, solve RT = base*N/(N-k) in round_trip_at and mirror k*hw into end_wait so readers (boarding/day, spacing, tests) see seconds, and revert lattice.rs off_at. OK? (2) When k0+k1 >= N on a count line: option A leave k=[0,0] and fall back to floor on that slot (e.g. via a per-line/slot flag or checking in floor); option B "

**Call made mid-build, 12-20 13:56 (orchestrator, answering t7192's question 2):** Neither. Option 1 makes k depend on edit history, so an edited line can differ from the same line after a reload. Make k a function of the layout alone: each time, search from k=[0,0] upward (both ends, smallest total first, then the order you already use) and take the first k whose own check passes (no run misses at that k's headway); never start from or compare with the current k. Then it can't cycle, and edit and reload agree. If no k below N passes, use floor as decided. If the search costs more than a few own_ends calls per slot, stop and report with the numbers instead. Question: "Whole-gaps count-line test t7192_count_pairs_wait_both_ways_at_every_phase at 11/12 phase 0/24 passed vars, good, bad, lost==0, and slot 0 settled at k=[1,1], but failed second own_ends on slot 3 (MEDIUM): end_wait_k cycled [1,0] -> [1,1] -> [1,0]. Cause: even with whole headways k, changing k on a count line changes hw = base/(N-k), which shifts local-vs-express phases; at k=[1,0] run 1 misses (want [1,1]), while at k=[1,1] run 1 happens not to miss (want [1,0]). Options: (1) On count lines in own_ends, do not shrink end_wait_k while the run still has passing-station variants (want_k = cur_k."

**Call made mid-build, 12-20 14:05 (orchestrator, to t7192):** The watch saw agent_cargo.py test t7192 fail 3 times in a row. Stop retrying. Report now with the failing test's name, what it expected and got, what you changed between the runs, whether the k search from zero is in, and your read of the cause. No further runs before that report.

**Call made mid-build, 12-20 00:19 (orchestrator, to t7192):** You've run agent_cargo.py test t7192 3 times without a pass. Before the next run, write 3-5 lines in notes/T-7192.md: what the test expects, what it got, the premise your last change assumed, and what you change now. If the test itself might expect the wrong thing, stop and ask (question.py) with that read. If the next run still fails, stop and report Fate: left with that note.

**Call made mid-build, 12-20 00:21 (orchestrator, answering t7192's question 1):** Option 3: stop and report Code written with this failure and your read of the loop (on a count line end_wait changes line_tph, which moves the overtake phases, which changes the wanted end_wait, so 2 rounds don't settle). Don't loosen the test (1) or widen keep_end_wait (2): the invariant is that settled end waits are a fixed point, and both options would hide that they aren't. The code-written review will decide the model (for example whether a count line's headway should be read with end_wait held, so the loop goes away). Question: "In t7192_count_pairs_wait_both_ways_at_every_phase at 11/12 phase 0/24, vars, good >= 4, bad.is_empty(), and lost == 0 all pass, but calling own_ends(&w.net, &mut w.svc) right after w.retime() fails: moved [0] ([174.0, 178.0] -> [160.0, 140.0]). Cause: on a count line, changing end_wait in round 2 of OWN_END_ROUNDS (2) changes line_tph (headway), so round 2 gap_and_time shifts overtake phases and wants [160, 140], which is more than 5 percent below [174, 178] so keep_end_wait shrinks it on the post-retime call. Options: (1) check end_wait idempotence by asserting end_waits returns the same wan"

**Her call, 12-20 09:55 (a-2026-12-20-1):** 'ok we can do whole gaps'. On a line set by train count, an end that needs to wait for an express waits whole gaps between trains (as headway lines do), never exact seconds; that settles at once. Plain account she read: artifacts/trainworld/review/timetables-explained-2026-12-20.md.

**Her call, 12-20 (a-2026-12-20-43), settling the model:** a count line's whole-gap end waits are part of its timetable. They are worked out when the player edits that line or a line sharing its passing stations, stored in the save, and read back unchanged on load; nothing works them out again on its own.

Rewritten 12-20 against master 87cd3a70c and tree t7192 (its diff read in full). Paths are under `trainworld/sim/src/track/`
unless they start with `trainworld/`. Nothing was run.

**Where this differs from the calls above, said plainly.**
- **The 13:56 "layout alone" and the 14:30 delay-free sizing are superseded.** Diagnosis (notes/T-7192-diagnosis.md): k's
  inputs (the line's own capacity holds, the faster line's settled rate) are settle outputs, so no layout-only k exists;
  it 2-cycles. Her 12-20 call stores k instead. With k stored, the delay-free duration (`Run::sched_dur`) has no job left,
  so it goes: count lines size the round trip on `prof.duration` plus k whole headways, exactly as headway lines already
  do (T-7202 unifies the two next). This also undoes the design round's side effect (k = 0 count lines at passing stations
  running a little more often): those lines now come out as master's.
- The upward search from [0,0], merge-sharing lines on floor, `k0 + k1 >= N` on floor, and "end_wait is a solve output"
  all stay. Goals: none made less true; no refusal or rollback added.

## Simplest model and invariant
- **Invariant: a count line's end stand `k` (whole headways per slot and run, or none = floor) is stored on the network,
  written only by the search an edit triggers, and read unchanged by everything else, the load included.** So an edit's
  timetable and the same save reloaded are worked out from the same stored k and agree. (Undo, redo and a trial's
  rollback put it back as it was; deleting a line clears it. Neither works anything out.)
- Store, not derive: the search reads settle outputs, so deriving it per retime can't settle (the tree's slot 3 cycle).
  Run once per edit, it can't loop: nothing that reads k feeds back into a second search.
- Why nothing simpler: deriving with a damper (keep k while it still fits) is the repair pattern of her 12-07 rule and still
  differs between edit and reload; the load-order change in the tree only moved where the cycle stopped (diagnosis).
- **Track rules: rows added 0, removed 0.** None covers end stands; the rule lives in docs/track-and-service.md.

## The model in detail
- **Stored:** `Network::line_end_k`, per line and slot `Option<[u32; 2]>` (k per run). `None` = the slot runs as master
  (floor where its stand is short). Weekday only: weekends read the same k (the search is over the reference weekday, as
  `own_ends` is), and `round_trip_at`'s `k < N` guard drops it where a weekend runs too few trains.
- **Eligibility is judged only by the search** (`LineSvc::count_own_end_slot`, as in the tree: count line, unpaced, not
  daily, not mixed, N > 1, no merge shared with another line). Ineligible slots are stored `None`. Readers never re-judge.
- **Which edits search:** the lines the edit changed (`Begun::changed`, plus nudged lines), and every line that shares a
  passing station (`Capacity::wait_point`) or a merge (`wire_kind == 12`) with one of them, before or after the edit (a
  removed express must free its local's stand; a new merge partner must put the local on floor). Before: one condition
  more in `services_begin`'s existing `was_sharing` scan. After: the changed lines' own resources (`resources_of_line`), scoped.
  Settle-moved lines that share only plain track are not searched.
- **What never searches:** a trial or preview (`trial_with_bill` sets `timing_held`): `services_time` owes no line while
  `timing_held` is set, so the trial's closing `retime` finds nothing owed; and an undo or redo that found its state
  (`b.restored`). Both guards sit where the owed set is built in `services_time`, nowhere else.
- **Where it runs:** in `timing::fit`, where the tree's `count_want_ks` sits, for the owed lines only; `timing::retime`
  returns the results instead of keeping them on `LineSvc`. `spaced_pairs` also calls `fit`: it passes no owed lines.
  `gap_and_time` takes the owed set (`std::mem::take`) for its `timing::retime`, so later rounds search nothing.
  `TrackWorld::retime` writes the results into `line_end_k`, re-solves those lines' round trips, and adds the lines whose
  k moved to the first `OWN_END_ROUNDS` round's `moved` (settle on `sharing_closure`, then `gap_and_time` without a search).
- **Undo, redo, rollback:** k goes back with the rates: `LineRates.end_k`, put back by `put_rates`, which runs in
  `services_begin` before `update_scoped` sizes the round trips (`put_phases` runs after the settle, too late; no
  re-solve follows it). A trial's rollback is an undo (`restore`), so the same path. `phases`/`set_phases` don't carry
  it. `seed_slots` seeds it as it seeds phases; `reslot` searches nothing (a load with saved rates). Mend's `SavedFleet`
  keeps and restores it.
- **A deleted line:** `write_line_with_service`'s `None` branch clears its `line_end_k` with its other per-line fields,
  so a new line reusing the id (`line_free`) starts on `None`.
- **Which slots k applies to:** `round_trip_at`/`solve_round_trip` use k only on a slot set by train count (the formula
  needs N). A line just switched to headways still holds its old k until its search clears it; its headway slots ignore it.
- **Who writes `end_wait`:** per slot, one writer. Headway slots: `own_ends` (master's `own_end_slot`, unchanged), which
  skips count slots. Count slots: `solve_round_trip`, from k. `floor` alone uses the wider test
  (`own_end_slot || end_k_of(l)[lev].is_some()`).
- **Save:** new block `LEK1` (late.rs, written always, even empty: count, then line index, slot, k0, k1 for each `Some`),
  `save-levels/T-7192.level` with `blocks: LEK1`. A save without the block (older level) sets `Network::end_k_old`;
  `rebuild_service` takes it (`std::mem::take`) and owes every line one search in its last `retime`, so a later
  `reslot` -> `reload` doesn't search again; the next save stores the result. No other
  load change: `update_all` already reads k through `round_trip_at`, so the saved rates match and the tree's extra load
  retime goes.

## What the player will see
On a line set by number of trains that shares track with a faster line, the slow trains wait at passing stations in
both directions and the fast trains pass them both ways. Where a slow train's own waits would make it late for its next
departure, that end gets whole gaps of extra stand: the round trip grows and the line runs a little less often with the
same trains (panel's round trip and trains an hour). This is worked out when you edit the line, or a line it shares
passing stations or a merge with, and is part of the save: saving and loading gives the same timetable, to the second.
An older save works it out once on its first load, so such lines may run a little less often after that load. If
something else shifts the timing later (a line sharing only plain track moves), the stand stays until you edit the line;
a train that no longer fits leaves service at the end, as count-line trains can today. Headway lines don't change. No
new control or text. Changelog, area trains, `--fix`: "On lines set by number of trains, express trains pass local trains
at passing stations in both directions."

## Not asked for
1. A moved train whose own waits don't fit still runs average waits, so an express can still be drawn through it. Should
   a train's move stop where its own waits still fit?
2. A count line sharing a merge, or with a daily timetable, still runs average waits one way. Give them the stand too?
3. Idea for T-7202: store headway lines' end waits the same way (today derived each retime and kept within 5%), so both
   kinds read one stored value and the 5% rest rule goes.

## Changes
- **net.rs `Network`**: `line_end_k`, `end_k_old`. **net/service.rs**: `end_k_of(l)` (None past the end); `seed_slots`
  adds it to its `fix` list. **net/store.rs `new`**, **net/copy.rs `copy_network`**: the field (workers size round trips
  from it).
- **net/edit.rs `write_line_with_service`**: the `None` branch clears `line_end_k[i]`.
- **service.rs**: `LineSvc::end_wait_k`, `count_want_k`, `Run::sched_dur` go. `round_trip_at` / `solve_round_trip` read
  `net.end_k_of(l)[lev]` on count slots only (`Some(k)`, `k < N`: `base * N / (N - k)`; else as master). `solve_round_trip` stays the
  only writer of a count line's `end_wait` (13:40 comment kept). `trip_len` back to `prof.duration`. `count_own_end_slot`
  stays, called only by the search. New `LineSvc::resolve(net, l)`: the per-slot solve `own_ends` ends with, shared.
- **service/build.rs**: `update_from` back to master's `end_wait` keep and `prof.duration` sizing (no `wait_d`);
  `probe_trips` back to master's sum plus `round_trip_at(net, ..)`; `same_build` drops the two fields.
- **timing.rs**: `own_end_slot` stays master's (headway only); `own_ends` and `end_waits` back to master on it, but for
  `resolve`, and `own_ends` writes headway slots only. `floor` skips `own_end_slot` slots and slots with `Some` k.
  `count_want_ks` becomes `search_end_k(.., owed)`, returning results; `count_end_wait_k` keeps its search with `base_rt`
  and window from `prof.duration`. `retime`/`fit` take the owed lines and return the results; `spaced_pairs` passes none;
  the `redo` line and `clear` back to master. `cluster_key` hashes `end_k_of` in place of `end_wait_k`/`sched_dur`.
  `stations_of`, `cluster_waits`, `wait_resources_of` stay.
- **world.rs**: `TrackWorld::end_k_owed`; `LineRates` gains `end_k`. **world/load.rs**: `retime`, `gap_and_time` (take
  owed; apply results), `rebuild_service` (take `end_k_old`, owe all on it; delete the T-7192 retime block).
- **world/history.rs**: `services_begin` (passing/merge sharers before), `services_time` (owed set before `retime`,
  nudged included; none while `timing_held` or on `b.restored`), `line_rates_of`, `put_rates`. **wasm/mend.rs
  `SavedFleet`**: the field.
- **save.rs `BLOCKS`**; **save/blocks/late.rs** `write_lek1`, `read_lek1`; **trainworld/sim/save-levels/T-7192.level**.
- **capacity.rs `wait_delays`** goes; **capacity/limits.rs `shares_merge`** stays. **boarding/day.rs** back to master.
- **Tests.** timing/tests.rs `t7192_count_pairs_wait_both_ways_at_every_phase`: each phase step owes both lines (as an
  edit would) before `retime`; same asserts, the last one becomes "a second `retime` with nothing owed changes neither
  `line_end_k` nor the local's round trip and rate". `counted_expresses_never_run_through_locals` as in the tree. New
  `t7192_end_k_survives_a_reload` (11/12 pair, passing stations, a phase where k > 0): save, load, `line_end_k`,
  `round_trip`, `line_tph` and save bytes equal; the same bytes with `LEK1` cut out load with k worked out once and equal
  to the edit's; a `trial_with` of an edit to the local leaves `line_end_k` and its round trip as they were; an undo of
  a step that moved k puts back k and the round trip. overtake/tests.rs `same_as_global`: copy nothing (k is on the net). world_tests.rs: keep
  `shinkansen_merged`. wasm/trackplat_tests.rs: drop the eprintln block.
- **Docs.** trainworld/docs/track-and-service.md "Round trips on the trains' own waits": count lines stand `k` whole
  headways, searched from [0,0] when an edit touches the line or a line sharing its passing stations or a merge, saved
  (`LEK1`), never worked out on load; drop the `Run::sched_dur` and "derived, never saved" wording for count lines.
  trainworld/docs/architecture.md block list: `LEK1`. wiki/slower-trains.md as the tree has it, plus "worked out when you
  edit the line"; rebuild read/. trainworld/DECISIONS.md T-3346 entry: count lines too, k stored per edit (T-7192).

## Readers, from a search (owner first)
- k (was `LineSvc::end_wait_k`, owner the search via `TrackWorld::retime`): service.rs:582, :593; timing.rs:232, :720-744;
  overtake/tests.rs:90; timing/tests.rs:318, :320; wasm/trackplat_tests.rs:120-121; service/build.rs:763, :892, :919.
- `count_want_k` (deleted): timing.rs:466, :590, :713, :856, :896; service/build.rs:763, :893, :920; trackplat_tests.rs:120.
- `Run::sched_dur` / `wait_delays` (deleted): boarding/day.rs:109, :141; service.rs:530; service/build.rs:770, :972,
  :1017-1034, :1146, :1158; timing.rs:237, :617, :630-631, :749; overtake/tests.rs:93; capacity.rs:2088.
- `round_trip_at` / `solve_round_trip` (owner service.rs): service/build.rs:1034, :1165; timing.rs:750; overtake/tests.rs:93.
- `LineSvc::end_wait` (owner `own_ends` headway, `solve_round_trip` count): boarding/day.rs:106, :141; gap_pass.rs:543;
  spacing.rs:236, :241; timing.rs:231, :872; service.rs:550; tests as listed by the grep (timing/tests.rs:281-725).
- Per-line stores k joins (owner the search): net/service.rs:108 (`seed_slots`); net/copy.rs:170, :524;
  world/history.rs:1139-1149 (`line_rates_of`), :1158-1186 (`put_rates`); net/edit.rs:576-612 (delete); wasm/mend.rs:39,
  :47; save/blocks/early.rs:1267.
- Callers of `timing::fit`: timing.rs:398 (`spaced_pairs`, no owed), :494 (`retime`). Trials: history.rs:453-472.

## Deletes
- `Run::sched_dur`, `capacity::wait_delays`, the `no_wait` branches in `update_from` and `probe_trips`, boarding/day.rs's
  change; `LineSvc::end_wait_k`, `LineSvc::count_want_k`, `count_want_ks`' per-retime run and `clear`'s reset; the
  `redo` clause in `timing::retime`; the `own_ends` count-line branch and `end_waits_headway` rename; load.rs's T-7192
  retime + `own_ends` block; trackplat_tests.rs's eprintln block; the docs' `sched_dur` sentence.
- Old saves: converted once on first load (searched, then stored); no unconverted path is kept.

## Edit time and derived state
- Edit time: the search runs only for owed lines (changed plus passing/merge sharers), once per edit, against the tree's
  every redone line every retime. No whole-save scan added: the before-edit sharers ride `services_begin`'s existing
  resource loop; after-edit uses the changed lines' own resources. Previews, trials, and undo/redo that find their state
  search nothing. Loads lose the tree's extra full retime. An old save's first load searches every eligible count line
  once (NYC: none timed, notes/T-3931.md); `reslot` after it doesn't.
- Derived state: `end_wait` on count slots. Fine to keep: it is a solve output of stored k, written only in
  `solve_round_trip`, every time that line's round trip is solved, so there is no second copy to keep in sync.
  `own_ends` writes headway slots only, so no slot has two writers.

## Production files
- trainworld/sim/src/track/net.rs#Network
- trainworld/sim/src/track/net/service.rs#seed_slots#end_k_of
- trainworld/sim/src/track/net/store.rs#new
- trainworld/sim/src/track/net/copy.rs#copy_network
- trainworld/sim/src/track/net/edit.rs#write_line_with_service
- trainworld/sim/src/track/service.rs#Run#LineSvc#trip_len#round_trip_at#solve_round_trip#resolve#count_own_end_slot
- trainworld/sim/src/track/service/build.rs#same_build#update_from#probe_trips
- trainworld/sim/src/track/timing.rs#cluster_key#fit#spaced_pairs#retime#search_end_k#count_end_wait_k#own_ends#end_waits#clear#floor
- trainworld/sim/src/track/capacity.rs#wait_delays
- trainworld/sim/src/track/boarding/day.rs#*
- trainworld/sim/src/track/world.rs#TrackWorld#LineRates
- trainworld/sim/src/track/world/load.rs#rebuild_service#retime#gap_and_time
- trainworld/sim/src/track/world/history.rs#services_begin#services_time#line_rates_of#put_rates
- trainworld/sim/src/track/wasm/mend.rs#SavedFleet
- trainworld/sim/src/track/save.rs#BLOCKS
- trainworld/sim/src/track/save/blocks/late.rs#write_lek1#read_lek1
- trainworld/sim/save-levels/T-7192.level
- trainworld/sim/src/track/timing/tests.rs#t7192_count_pairs_wait_both_ways_at_every_phase#t7192_end_k_survives_a_reload
- trainworld/sim/src/track/overtake/tests.rs#same_as_global
- trainworld/sim/src/track/wasm/trackplat_tests.rs#t4035_station_on_home_piece_on_three_tracks
- trainworld/docs/track-and-service.md, trainworld/docs/architecture.md, trainworld/wiki/slower-trains.md, trainworld/DECISIONS.md

## Done command, tests, stop rules
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7192 -- --nocapture`, then `... test t4035`, then
  `agent_cargo.py test --full`. `node trainworld/checks/held-saves.mjs` (load path). `node trainworld/checks/gates.mjs
  --change fix`. Budget row "Trip figures, sim"; no WASM build. Fixture: `shinkansen()`, `set_passing` (overtake/tests.rs).
- **Stop and report** if `t4035_station_on_home_piece_on_three_tracks` still differs after a reload: give the first
  differing line's `line_end_k`, rate and round trip before and after.
- **Stop and report** if any headway-line timing test moves (`every_local_waits_for_its_express`,
  `headway_pairs_wait_both_ways_at_every_phase`, `headway_locals_make_their_next_departure`,
  `own_ends_rests_across_edits_and_small_headway_drift`): headway lines must come out as master's.
- **Stop and report** if the sweep shows a local leaving service at a phase (stored k no longer enough after its
  settle): the phase, k, and the miss. Don't search again after the settle.
- **Stop and ask** before changing any expected result (test, expected, got, your read).

## Estimate
- Mostly deletions back to master plus one stored field: about +110 / -200 on the tree's diff. Similar: t6029 (a stored
  flag with a once-on-load conversion, +126/-109) 59 min (launches.jsonl:630, landings.jsonl:439); t7119 about 100 min
  (:1260). **85-95 min, Gemini Neon**, one landing, continuing tree t7192. If it runs long, the cut is after the save
  block (storage, search per edit, `LEK1`) with the doc/wiki/DECISIONS text as the remainder, not a second model.

VERDICT: simplest
