# T-7202 plan: end waits stored once for headway and train count lines

**Call made mid-build, 12-21 04:41 (orchestrator, to t7202):** T-7294 (track networks always in Mercator) and T-7331 landed on master just now; T-7294 changed world/load.rs, tests and save files you also touch. Before you go further, commit nothing by hand but run node trainworld/checks/agent-tree.mjs rebase t7202, settle any conflict by keeping both intents, then carry on with the plan.

**Call made mid-build, 12-21 05:20 (orchestrator, to t7202):** Opus review: artifacts/trainworld/review/t7202-opus-review.md, PASS WITH FIXES; the model holds and is simpler than master. The two Helium reads (review/t7202-helium-leftovers.md, -readers.md) found leftovers only. Check each against the code, then: (1) weekend edits (t.weekend) join the lines passed to owe_end_k, for both kinds of line; restore the test setup you changed before reruns 1 and 2, where only one line of the pair has its own weekends, and test it both ways. A test whose setup must change to pass is worth a question next time: it had found this fault. (2) ACCEPTED: reslot (a change of periods or game hours) owes every line one search before its reload, and its undo puts the stored waits back; this replaces T-7192's 'reslot searches nothing'. Test 5 periods to 3 and undo. (3) trips_key hashes trip_len_var(.., 0) for trains on the slot's own timetable. (4) the leftovers: delete t7202_dump_real_saves after its comparison, fix the stale comments, and extend the DECISIONS T-3346 line to headway lines too. Then do the plan's comparison on the real New York save before and after (every line bit for bit the same, or report which moved), rebase (node trainworld/checks/agent-tree.mjs rebase t7202: T-7310, station complexes in the simulation, is landing now), and run the closing steps in full. Changelog: none needed unless a player would notice something; say which way you judged. End with Fate: done.

Written 12-21 by a read-only planner against master d5fc3cbca (T-7192 landed), revised the same day after the plan check and
the three reads (notes/T-7202-check.md, T-7202-read-*.md). Nothing was built or run. Paths are under
`trainworld/sim/src/track/` unless they start with `trainworld/`. "Gap" = the time between two trains of the line.

**What T-7192 left.** Still three parts: the turnaround (`close_stand`), the line's share of its spare time, and the
overtake wait (`LineSvc::end_wait`). The survey's six adding places are not the same six now, and there are more, not fewer:
`trip_len_var`, `round_trip_at`, `solve_round_trip` (a second copy of `round_trip_at`), boarding/day.rs, `stand_at_end`, and
`spacing::end_room` twice (new, T-7106). `floor` no longer adds its own. T-7192 solved the storing for count lines only:
whole gaps in `Network::line_end_k`, searched by an edit, saved in `LEK1`. It left two things worse:
- a count line's wait is held twice (`line_end_k`, and `end_wait` in seconds), a headway line's only in seconds;
- `end_wait` has a writer per kind (`own_ends`, `solve_round_trip`), and a headway-only rounding in `trip_len_var`.

**Where this differs from the task, said plainly.**
- The task says once "per line, level and kind of day". One number for both kinds of day is simpler: weekend trains of a line
  with its own weekends run the weekday's timetable, so there is nothing of their own to size a wait on. See "Weekends".
- **Headway lines get T-7192's rule for when the wait is worked out:** when you edit the line, or one sharing its passing
  stations or a merge. Today it is worked out again after every nearby edit. Anita left that choice to the orchestrator for
  count lines (a-2026-12-20-43); this applies it to the other kind. For her to know, not a question.
- No goal gets less true. No refusal, rollback or undone edit is added.

## Simplest model and invariant
- **Invariant: a line's overtake wait is a whole number of gaps per slot and end, stored only in `Network::line_end_k` for
  both kinds of line, written only by the search an edit owes; its seconds are always that number times the line's
  weekday gap now, worked out by one function (`LineSvc::gaps_s`) and kept nowhere.**
- Why it is enough: a headway drifting by 0.5% leaves the whole number alone, so the "rest within 5%" rule
  (`keep_end_wait`, T-4442), the carry-over across a rebuild, the second settle round and the rounding all lose their job.
- Why nothing simpler:
  - One adding function over `end_wait` keeps two writers, two roundings and a value that is re-derived and then held still.
  - Storing seconds goes stale when the gap moves, which is what the 5% rule repairs.
- **Track rules: 0 rows added, 0 removed.** None covers end waits; the rule lives in trainworld/docs/track-and-service.md.

## The model in detail
- **`gaps_s(net, l, lev, r)`** (service.rs): stored gaps at run `r`'s end x 3600 / the slot's weekday rate; exactly 0.0 with none
  stored or no rate. Two sums sit on it and nobody else adds:
  - `LineSvc::end_stand`: turnaround + gaps. Read by day.rs and `spacing::end_room`'s own-line sum.
  - `timing::whole_stand`: `stand_at` (turnaround + spare share, unchanged) + gaps. Read by `stand_at_end` and
    `end_room`'s other-lines sum.
  - `trip_len_var` is `trip_len + gaps_s`; its rounding goes. `loss_slack` and spacing.rs:422 leave the wait out on purpose
    and stay as they are.
- **Round trip, one function, `round_trip_at`:** run + turn, plus gaps x one gap. The gap is the kept headway on a headway
  slot, else `base / (N - k)` as T-7192 has it, with its `k < N` guard for count slots. This is the settle's only by-kind
  line. `solve_round_trip` goes: `resolve` and `update_from` store `round_trip_at`'s answer. With no gaps it returns `base`
  itself, untouched. Don't use the slot's current rate here: with too few trains the rate and the round trip would chase
  each other down.
- **`trim_auto`:** on full track the gap really run is longer than the kept headway, so its `fit` must count the standing
  trains whole: (round trip minus the gaps) x rate / 3600, plus k. Without that it could drop a train the wait needs. New
  `LineSvc::busy_trains` holds that sum, and with no gaps it is today's expression. The panel's count of trains held back by
  full track (`waiting`, wasm/service.rs) reads it too: today it counts part of the standing trains as held.
- **Which slots:** `timing::own_end_slot` (headway) and `count_own_end_slot` (count) stay as they are, and so does `floor`. On a
  headway slot nothing stored means no gaps, so only gaps above 0 are stored there. On a count slot `None` still means "use
  `floor`".
- **The search (`search_end_k`, owed lines only):**
  - Count slots: `count_end_wait_k`, unchanged, before `floor`.
  - Headway slots: measured after `tail_follow`, on the timetables the trains really got. That is today's `end_waits`,
    returning gaps, not seconds. Measuring there keeps a line that both waits and follows as master has it.
  - Where a departure's own gap differs from the slot's (hours shared between rows), convert to slot gaps, rounded up.
  - A headway line in no timing cluster (`lats[l]` is `None`), or with nothing to fit, gets nothing stored. That is right,
    not a miss: it has no overtake wait, `floor` skips its slots anyway, and an old number is cleared. It also means a line
    without gaps never counts as moved, so a load or a new headway line pays no extra settle.
  - The loop "which departure does this train take next, and by how many gaps does it miss" is in both today: one helper.
- **`TrackWorld::retime`:** time, write what the search found, `resolve` those lines, and if any moved: settle their
  `sharing_closure`, settle their weekends, time once more. One pass, not `OWN_END_ROUNDS`.
- **Weekends, one rule: a weekend train stands the same seconds as a weekday one, so everything about the wait on a weekend
  reads the weekday's round trip and gap.** This is what master does:
  - The weekend settle, its pacing and `weekend_places` all size on the weekday round trip (`drawn_trip`), which has the wait in.
    Only tests read the round trip on the weekend service (`svc_rest`), so what it adds there moves no rate. Example: 1800 s
    of running and turning, every 10 min, one gap, weekends every 20 min: 2400 s on weekdays, so 2 weekend trains and 3 an
    hour, before and after this task. The check's and the saves read's slowdown (2.4 an hour) does not happen.
  - The first version of this plan broke the rule in one place: `place_weekend` swaps the weekend rates in, so `end_room` would
    have measured the wait in weekend gaps. `gaps_s` takes its rate from `Network::weekday_tph`, which reads
    the other table while `placing_rest` is set, as `offset_at` does.
  - After an edit, lines whose gaps moved settle their weekends again, headway lines too (T-7192 did it for count lines).
  - **On an old save's one search, only count lines do.** A headway line's saved weekend rate stays as saved, as on master,
    unless a count line sharing its track settles again (as on master too). `rebuild_service` tells `retime` it is that search by an argument, not a stored flag.
- **Undo of one of several quick clicks.** Clicks made before the train work is done are worked out as one run, so the run's
  search can size line L's gaps with click 2's change to M in it. Undoing click 2 settles as an edit of M, and if M shares only
  plain track with L, L is not searched and keeps that number. The right number was never worked out, so nothing can be put back.
  - Fix, where the number is written: when a run's search writes its gaps, the lines it searched are written on each of the
    run's undo steps (`Rates::searched`, in `owed_worked`). A step that settles as an edit owes its own lines and those.
    `commit_recorded` starts `end_k_owed` from the step's list when `found` finds nothing, and `owe_end_k` adds to it instead
    of replacing it. Clear it if the commit fails.
  - It also covers count lines, which have had this since T-7192. A run of one click needs no list.
- **Already right, no change:** `LineRates::end_k` with `put_rates` (undo, rollback, and `before_edit_owed`,
  which matters now that trip lengths read the network), `seed_slots`, a deleted line, `SavedFleet`, `write_lek1`.
- **Old saves:** `LEK1`'s bytes don't change. trainworld/sim/save-levels/T-7202.level (no `blocks:` line) and
  `save::END_GAPS_LEVEL` mark the first level whose rows include headway lines. A save below it sets `Network::end_k_old` in
  `decode_read_at`, and `rebuild_service` owes every line one search, as now. `read_lek1` stops setting the flag. The few
  saves made between the two tasks search their count lines once more.
  - Headway lines get back the round trip they had, so they run as on master after the load.
  - The level is 59 + the `.level` files: 48 today, so 108. If another level lands first, raise the constant.

## Shape for T-7203 (not planned here)
After this, `round_trip_at` has one line that says how long a line's gap is. A full-track limit can enter there for both
kinds. The two cut-backs, `trim_auto` and `over_cap_counts`, stay apart until then.

## What the player will see
Nothing on New York. A headway line's local still stands whole gaps at an end where an express needs it, with the same
trains and round trip. That wait is now part of the save, so loading can't change it, and weekends run as they do today.

An edit to a line that shares only plain track with a headway line can make one of its trains too late for its next
departure. That train then leaves service at the end and a fresh one takes the departure, where today the line would buy a
train. The line still runs as often, and editing it, or a line sharing its passing stations or a merge, sizes the wait again.

On full track, the panel no longer counts trains standing for an express as held back. No new control or text, no changelog
item.

## Not asked for
None. T-7200 (the panel shows each end's wait) can later read `gaps_s` for both kinds.

## Changes not already named above
- **service/build.rs:** `update_from` loses the `end_wait` keep (`old_end_wait`, `same_ends` and what only they read);
  `same_build` loses the field. **net/service.rs `weekday_tph`** is new.
  **timing.rs `cluster_key`** and **gap_pass.rs `line_words`**: `gaps_s` or the stored gaps in place of `end_wait`. **boarding/day.rs `day_key`, `read`, `window`** take stands per slot and run.
- **world.rs `Rates`**: `searched`. Comments only: net.rs `line_end_k`, `end_k_old`; world.rs `LineRates`, `end_k_owed`.
- **Docs:** trainworld/docs/track-and-service.md "Round trips on the trains' own waits" (one rule for both kinds; the 5%,
  two-round and never-saved sentences go) and the end room formula; trainworld/docs/architecture.md `LEK1`;
  trainworld/wiki/slower-trains.md "Averages in the figures" ("worked out when you edit the line" holds for both kinds; rebuild
  read/); trainworld/DECISIONS.md T-3346 entry.

## Readers, from a search (owner first)
- `end_wait` (deleted; readers move to `gaps_s`, owner service.rs): service.rs:240, :537, :572, :585, :590, :593;
  service/build.rs:763, :891, :917; timing.rs:229, :733-745, :863; spacing.rs:236, :241; boarding/day.rs:106, :140; gap_pass.rs:543.
  Tests: overtake/tests.rs:89, :425, :429; timing/tests.rs:281, :520, :523, :528, :661, :676, :694, :728-746, :797.
- `line_end_k` / `end_k_of` (owner `TrackWorld::retime`): service.rs:563, :580; timing.rs:230, :883; world/load.rs:524-533;
  world/history.rs:1165, :1185; net/service.rs:117, :384; net/edit.rs:599; net/store.rs:170; save/blocks/late.rs:743, :767-770;
  wasm/mend.rs:42, :51.
- `round_trip_at` / `solve_round_trip`: service.rs:560, :576, :601; service/build.rs:1018, :1146; overtake/tests.rs:92.
- `resolve`: world/load.rs:535; world/settle.rs:872; timing.rs:748 (goes with `own_ends`).
- `trip_len_var` (changes inside only): service.rs:1063, :1159-1160; service/eras.rs:226; service/lattice.rs:542; service/tripkey.rs:84; wasm/kept.rs:511.
- `stand_at` / `slot_stand`: timing.rs:549, :556, :863; spacing.rs:236; timing/tests.rs:694.
- `waiting` (reads `busy_trains`): wasm/service.rs:520, :757. `Rates` built at world/history.rs:677, :723, :798, :1059.
- `own_ends`: world/load.rs:548; timing/tests.rs:735, :747.
- `end_k_old`: net/store.rs:171; save/blocks/late.rs:761; world/load.rs:270.

## Deletes
- `LineSvc::end_wait`, `solve_round_trip`; `timing::own_ends`, `end_waits`, `keep_end_wait`,
  `OWN_END_KEEP`; `OWN_END_ROUNDS`; `trip_len_var`'s rounding; `update_from`'s `end_wait` carry-over;
  the test `own_ends_rests_across_edits_and_small_headway_drift` (it tests the deleted 5% rule; its purpose moves to the new test).
- Old saves are converted on load. There is no unconverted path: on a headway line nothing stored means no gaps.

## Edit time and derived state
- Edit time: less. `own_ends` looks at every line after every timing, up to twice; that goes. The search covers owed lines
  only; trials, previews and found undos search nothing. No whole-save scan is added.
- The undo list holds the ids one run searched, copied once per step of that run.
- Derived state: `round_trip` only, as today, stored by `resolve` and `update_from` from one function.

## Tests
- Fixture for all: `shinkansen()` + `set_passing` (overtake/tests.rs), as the T-7192 tests use it.
- New `t7202_headway_end_gaps_are_stored` (timing/tests.rs), 10/30 headway pair, must show: the local has gaps > 0; a retime
  with nothing owed moves no stored gap, round trip or train count, also after a rebuild with the same ends; save and load
  give the same gaps, round trip, trains, trips and save bytes; the same save read below `END_GAPS_LEVEL` works out the same
  gaps once; undo of an edit that moved the gaps puts them back without a search; `busy_trains` at the line's own headway is
  round trip / headway, and at a lower rate still counts every standing train whole.
- The same test, weekends: the local at a slower weekend headway. Its weekend rate, trains and end stand in seconds are the same
  after an edit, after a load, and after a load below `END_GAPS_LEVEL`; the wait `end_room` sees while placing weekends is the
  weekday's seconds.
- New `t7202_undo_of_a_later_click_sizes_the_wait_again` (timing/tests.rs, clicks through `commit_local` as world_tests.rs's T-4442
  test does): click 1 owes the local, click 2 changes a line sharing only plain track with it, both before the train work runs;
  undoing click 2 leaves the same gaps, round trip and rates as click 1 alone.
- `headway_pairs_wait_both_ways_at_every_phase`: setup only, each phase owes both lines, as the count test does.
- `t7192_end_k_survives_a_reload`: setup only. The stripped save is read below `END_GAPS_LEVEL`. The edit that must clear the
  local's number becomes one train a slot (a count slot needs two): a switch to a headway may now store a number of its own.
- Other tests that read `end_wait` read `gaps_s`, same expectations. `same_as_global` drops its copy line.

## No figure may change on New York: how to show it
- **Why it can't:** NYC has no headway line and no line timed at passing stations (survey; T-4442 notes), so nothing is stored,
  `gaps_s` is exactly 0.0, and every sum keeps its order of additions. Keep that order: NYC lines paced at merges do have
  spare time, so a reordered sum could move a last digit.
- **Builder, first and last step:** before any edit, a throwaway test in the tree loads `trainworld/T-007-real-nyc.save` and
  writes to scratch, per line, the bits of round trips, weekday and weekend rates, train counts, phases, splits and `trips_key`,
  plus how many slots have gaps. After the edits, run it again: the files must be identical and the count 0. Then delete the
  test. Same run on `artifacts/trainworld/perfbench/saves/asianita-day633.save`: list the lines that differ, headway or count,
  before and after. That one is a report, not a gate.
- **Orchestrator, at landing:** the usual NYC figure diff. Total and every line must be the same, not just close.

## Done command and stop rules
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7202`, then `t7192`, then `timing`, then `test --full`;
  `agent_cargo.py wasm`; `node trainworld/checks/held-saves.mjs --landing --new trainworld/app/src/wasm/track` (load path);
  `node trainworld/checks/gates.mjs --change refactor`. Budget row "Trip figures, sim".
- **Stop and report** if the NYC files differ in any bit: the first line and field that differ.
- **Stop and report** if the fleets and stands `headway_pairs_wait_both_ways_at_every_phase` prints differ from master's
  (run it once before editing), or a local leaves service at any phase. Don't add a second search.
- **Stop and ask** before changing any expected result other than the deleted test above.

## Overlaps
- **T-4485** (tree t4485: params.rs and docs so far): shares only docs/track-and-service.md (another section); its plan also
  touches `build_line` in service/build.rs and wasm/money.rs, neither edited here. Can run beside.
- **T-7294** (tree t7294): shares save.rs, other functions. Can run beside. **T-7310** (tree t7310): shares only
  docs/architecture.md, another paragraph. Can run beside.
- **T-7237, then T-7316, T-7313:** same functions (`update_from`, `timing::retime`, `TrackWorld::retime`, `owed_worked`). Land T-7202
  first: it deletes `own_ends`, which two of their landings rework. When T-7316 swaps old rate tables in to read old trains,
  `line_end_k` must be one of them. T-7313's `own_ends` item then falls away.
- **T-7203, T-7200:** after this.

## Production files
- trainworld/sim/src/track/service.rs#LineSvc#trip_len_var#round_trip_at#solve_round_trip#resolve#gaps_s#end_stand#busy_trains
- trainworld/sim/src/track/service/build.rs#same_build#update_from
- trainworld/sim/src/track/timing.rs#cluster_key#fit#retime#keep_end_wait#search_end_k#count_end_wait_k#own_ends#end_waits#stand_at_end#whole_stand
- trainworld/sim/src/track/spacing.rs#end_room
- trainworld/sim/src/track/boarding/day.rs#day_key#read#window
- trainworld/sim/src/track/gap_pass.rs#line_words
- trainworld/sim/src/track/world.rs#LineRates#Rates#TrackWorld
- trainworld/sim/src/track/world/load.rs#retime#gap_and_time#owe_end_k#rebuild_service
- trainworld/sim/src/track/world/history.rs#commit_recorded#owed_worked#services_time
- trainworld/sim/src/track/wasm/service.rs#waiting
- trainworld/sim/src/track/net/service.rs#weekday_tph
- trainworld/sim/src/track/world/settle.rs#OWN_END_ROUNDS#trim_auto
- trainworld/sim/src/track/net.rs#Network
- trainworld/sim/src/track/save.rs#END_GAPS_LEVEL
- trainworld/sim/src/track/save/decode.rs#decode_read_at
- trainworld/sim/src/track/save/blocks/late.rs#read_lek1
- trainworld/sim/save-levels/T-7202.level
- trainworld/sim/src/track/timing/tests.rs#*
- trainworld/sim/src/track/overtake/tests.rs#same_as_global (and the test reading `end_wait` at :425)
- trainworld/docs/track-and-service.md, trainworld/docs/architecture.md, trainworld/wiki/slower-trains.md, trainworld/DECISIONS.md

## Estimate
About +210 / -250 lines. Similar: t5536 (the same functions) 94 min; t6029 (a stored value converted once on load) 59 min.
**About 105 min (90 before the checks: 10 for the undo list and its test, 5 for weekends), Gemini Neon, one landing**, with an Opus review of the diff: a wrong stand here is quiet. No smaller cut
leaves one model, so if it runs long, continue it; don't land half.

VERDICT: simplest
