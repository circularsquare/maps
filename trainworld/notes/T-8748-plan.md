# T-8748 plan: weekday trains are timed whatever the lines run on weekends

**Call made mid-build, 01-02 01:21 (orchestrator, to weekwaits):** I read the diff: right, go on. Now the counts of steps 1 and 2 of the plan: waiting lines, late trains (missed turns at the ends) and bad_passes on weekday and Saturday, on all five saves, before and after. Your report doesn't say whether step 1's 'before' counts were taken: if not, take them with a WASM of the same code without your change, built the way the plan and worker_copy.py allow, and say how. Then the filtered timing tests, held-saves, edit-work typical and big, gates. Give one table per save in the report, before and after. Stop rules as in the plan: Saturday bad_passes up overall, or edit work over 3%, comes back to me before anything else. No test --full, the landing runs it. Build queue: the cores ledger is full until about 03:30, just wait for it.

**Call made mid-build, 01-02 02:33 (orchestrator, to weekwaits):** Very good counts, and right to stop. Accepted: the branch steps on the typical save may cost a third more, because lines 17, 26 and 33 are now timed like every other line, and their work per line is what any timed line costs; the other steps are the same. Write that reason in notes/T-8748.md. Go on: edit-work --saves big (must be the same, it has no skipped line: if not, stop), gates, the final check. In the report also say what one branch edit on the typical save costs in G instructions before and after beside an edit of a line that was timed already, so the 'same as any timed line' is shown and not claimed. Nothing else, at most 10 lines.

**Call made mid-build, 01-02 02:39 (orchestrator, to weekwaits):** Opus reviewed it: artifacts/trainworld/review/weekwaits-T-8748-final-20270102023734747362-opus.md. The four deletions are right; fix its two findings as it says. (1) owe_end_k loses its weekend argument, since a weekend edit no longer changes a weekday wait; t.weekend stays in the settle conditions. Test: END_K_SEARCHES doesn't rise on a weekend edit, on the headway line of t7202 and on a line set by number of trains, whose line_end_k and weekday rates also stay; seen to fail first. You may touch world/load.rs, world/history.rs and that test. (2) The two stale reasons, in load.rs and docs/track-and-service.md. Also correct notes/T-7202.md's line in one sentence. Then the filtered tests, held-saves --landing, edit-work typical (weekend edits should cost less; give the figure) and big, gates. At most 10 lines.

Planner: fastfirst, 2027-01-02, on master f98380961. [M] = measured on that build, [R] = read in the code, [E] = estimate.
**Lands before T-8704's step 0** (its plan says so): it changes which lines wait, so T-8704 must count master with it in. Typical L17, one of the two lines T-8704 can't help, is one of the lines skipped here.

## The fault
A slow line gets no timed waits at all when one faster line it waits for differs from it in `rest_on` ("lays out its weekends apart"). [R] `timing::stations_of`; `lead_in`, `following` and `tail_follow` skip the same pairs one by one.

[M] `artifacts/trainworld/scratch/fastfirst/rest.mjs`, which reads rates, departures and timed trains:

| Save | Lines that wait | Skipped | Why they differ |
|---|---|---|---|
| 54wwcscq | 17 | 8: L2, L3, L25, L33, L62, L63, L64, L67 | rates a hair off, no weekend set on either line |
| Typical | 5 | 2: L17, L26 (both for L33) | the same |
| Korea | 35 | 2: L8, L55 (both for L105), **not rechecked** | a weekend really set on L8 and L55 |
| 2zx44bbq | 26 | 0 | |
| Big | 42 | 0 | |

- Nine of the ten on the first two saves have no timed train on a Monday, where most other waiting lines have them. The tenth, L33, has 160 of 255, I think from the steps that skip pair by pair.
- Korea is from the probe's first version, which rounds departures to half a second. On big that version named 5 pairs that turned out to have equal rates.
- The hair: once any line has a weekend of its own, every line's weekend rate is settled again, and many land slightly off (L33: 9.0630 against 9.0614 an hour).
- `timing/tests.rs` has the fault as expected today (about line 1032): giving one line a weekend clears its **weekday** wait and takes a weekday train away.

**Inferred, not shown: that this explains 54wwcscq's 418 bad passes.** They are L33 behind L63 and L64, and all three are skipped. Step 2 shows it.

## Rule
**A train's waits are worked out on the weekday timetables of both lines. What either line runs on weekends has no say.**

The four skips go. Nothing takes their place: the patterns handed to these functions are already the weekday ones (`weekday_lats`) [R].

Why not something else:
- **Calling nearly equal rates equal** needs a number, and none fits: on 54wwcscq lines with no weekend set are off by anything from under 0.001% to 6.9% (L79). It would also leave a pair skipped where one line really has a weekend, as the tests have it.
- **Turning a line's weekend trains to average waits when a partner differs** needs a new flag per line, spread over every line timed with it.

**What the skip was for.** Its comment: weekend trains "would meet trains the variants were not worked out against". That stays true in one case: a line that runs its weekday timetable on weekends, waiting for one that doesn't. Its weekend trains will wait as on a weekday, for expresses that come at other times. Today they stand the average wait, which isn't where the express is either. I expect no loss [E]; step 2 counts it.
A line with weekends of its own runs average waits on weekends, as now.

## Steps
1. **Count first, before any edit.** Build the tree's WASM and keep a copy. Copy `rest.mjs` and `count.mjs` to your own scratch folder and run both on the five saves ("Commands"), `count.mjs` a second time with `REF = 13`, a Saturday.
   - Korea's L8 and L55: if EXACT says L105 differs from them on a Sunday, the plan stands as written. If not, Korea isn't touched: take it out of the report's list. The rule is the same either way.
2. Delete the four skips and the comment over the first. Build, run the same again.
   - Lines in the table have timed trains on a Monday. One that has none: say why before going on.
   - 54wwcscq's bad passes: if L33's fall, the cause is shown. If they don't, stop and report: something else holds L33, and this lands only for the other lines.
   - 2zx44bbq and big: the same counts as in step 1, both days. Any difference means the deletion reaches further than read here: stop.
   - Saturday: if no save has more bad passes than in step 1, go on. If one has, stop and report the table: then weekend trains need the flag above.
3. Tests, docs, changelog.

## Readers
- `rest_on` keeps its other readers and its meaning: `service/lattice.rs`, `service/tripkey.rs`, `daily.rs`, `gap_pass.rs` (its key), `timing.rs` `cluster_key`. Owner: `Service::lattice`. It stays in `cluster_key`, since the key a line's timetables are kept under (`timing_key`) holds the whole pattern.
- `stations_of` is read by `passing_waits` and the search for waits at the ends (`count_end_wait_k`). So **a line timed for the first time can get a stored wait at the ends**, and a line with a headway a train more.
- `nudge.rs`: a weekend nudge moves all lines timed together. Keep that, so they stay apart by the same time. Its comment gives the skip as the reason: rewrite it.

## Deletes
The `rest_on` tests in `stations_of`, `lead_in`, `following`, `tail_follow`. In the docs' "The floor", "so does a pair of lines only one of which runs its own weekends". Nothing added.

## What the player will see
Setting one line's weekend trains no longer makes weekday trains run into each other at passing stations. Some slow lines get a longer stand at the ends. No string, no setting.

## Derived state
- Timed waits: worked out at every load, not saved.
- `line_end_k` (the wait at the ends): saved, and read back without a search [R]. So on an old save a newly timed line keeps its stored "none" until an edit touches it or a neighbor. **No new save level for this**: T-8704 raises it right after and searches lines set by number of trains once. Lines with a headway (L2, L63, L67) wait for an edit. Report how many timed trains come too late for their next departure, before and after (`count.mjs` prints it); if it goes up, I decide on a save level with that number.

## Edit time
More lines are timed on an edit near them, each as any waiting line is now. None on big. Count: `edit-work.mjs --saves typical`, then `--saves big`. Over 3% more on either: stop and report.

## Tests
No new one. In `timing/tests.rs`:
- `own_weekends_run_the_slot_timetable`, its second half (only the express has a weekend). **Changed, approved here:** weekday locals timed 0 -> more than 0; Saturday locals 0 -> more than 0. Add: no express runs through a local that weekday (`bad_passes`). First half unchanged.
- The test with the comment "Weekends (one line only -> clears wait; both lines -> restores wait)". **Changed, approved here:** after the edit on one line the stored wait is the one from before, not none; the line keeps its trains, not fewer; the reload agrees. The both-lines part stays.
- `a_nudge_moves_a_timed_pair_together` and `gap_pass_tests.rs` must pass as they are. If one doesn't, report it.
- Track rule rows: 0 added, 0 removed. Goals: none less true.

## Commands
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `agent_cargo.py test --full`.
- `node <scratch>/rest.mjs trainworld/app/src/wasm/track <saves>`; `count.mjs` the same. `count.mjs` imports `../t8651/lib.mjs`: keep your copy one folder deep in `scratch/`.
- Saves, under `artifacts/trainworld/`: `scratch/t7491/community/54wwcscq-r1.save` and `2zx44bbq-r1.save`, `perfbench/saves/player-typical.save` and `player-big.save`, `held-saves/saves/trainsworld-a-realistic-united-korea-gloomilktea-day-1737.save`.
- In `rest.mjs` trust the lines "by rates alone", WEEKENDS and EXACT, not the first line of each save.
- `node trainworld/checks/held-saves.mjs --landing`, master's result first.
- Both `edit-work.mjs` runs.

## Docs
- `track-and-service.md`: "The floor"; the weekend sentence under "The drawn timetable is worked out train by train" gains that waits come from weekday timetables whatever a line runs on weekends; the weekend nudge's "so a timed pair keeps one `rest_on`".
- `wiki/slower-trains.md`: its weekend sentence stays true.
- One changelog item.

## Production files
trainworld/sim/src/track/timing.rs#stations_of#lead_in#following#tail_follow
trainworld/sim/src/track/nudge.rs#nudge_op
trainworld/sim/src/track/timing/tests.rs
trainworld/docs/track-and-service.md
trainworld/changelog/next.json

## Estimate
60 to 90 minutes, most of it builds and counts [E]. About 15 lines out, few in. Gemini Neon can do it: the code is four deletions, and steps 1 and 2 show a wrong one.

VERDICT: simplest
