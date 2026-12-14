# T-6454 landing 3: the gap pass reads the player's spacing, so one round is enough

**Check folded in (notes/T-6454-L3-check.md, Neon, PASS WITH FIXES), build these too:**
1. `check_whole` compares `Service::spaced` only for clusters on shared stretches, the same `lines` filter `gap_moves` uses.
2. `spaced_pairs` keeps `timing_memo` entries for clusters it did not touch, so the `retime` after it does not rebuild them.
3. Step 0 also prints a hash of the timetables per round, hashes pairs and moves per cluster rather than for the whole
   world, and raises the round cap to 10 for the probe only, so a repeat and a slow settling can be told apart.
4. T-6088 (Anita's Tallinn line drawn with two trams) must not come back: run `t6088_her_day118_one_tram_drawn`
   (ignored test) beside the stop rules.

Read-only planner, 12-14, against master 28441c172 (timers and figures from tree t6454, landing 2). Nothing was built or
run. Claims from the code are marked **read**, from landing 2's run **measured**, the rest **inferred**. Paths are under
`trainworld/sim/src/track/` unless they say otherwise. No row of docs/track-rules.md is touched.

## Why the rounds repeat
`world/load.rs#gap_and_time` runs the 90 s gap pass (`gap_moves`), then `timing::retime`, and goes round again while
`gap_pairs_changed()`. The pass reads two things the timing after it writes, so each round changes its own input:

1. **Which trains it moves as one** (`gap_pass.rs#held_pairs`). **Read**: a pair counts only if the last timing marked it
   `alike` (the game moved both trains by the same seconds) and its timed train runs a timetable of its own
   (`runs_variant`). Both depend on where the last pass put the trains. A pair moved later as one can lose the stand its
   wait needs (`train_lost`, `floor`), so it is no longer timed, so the next pass moves the two apart or leaves them, so
   it is timed again. A third train coming between them does the same (notes/T-4791.md "Lies / left" names that one).
2. **Which departure each train takes next** (`room`, how far it may move). **Read**: since 5fed29fa7 (12-12, T-6088)
   `line_trips_plain` uses the timetables the last timing fitted, and `line_words` puts them in the pass's cache key
   (`pairing_words`). Before that it used the slot's timetable, which T-4554 had chosen to stop this same loop. So any
   changed timetable also makes the cache miss and the component is solved again.

**An edit always starts wrong. Read**: a rebuilt line has no timetables of its own (`service/build.rs#update_from`,
`build_line`), so the first round after an edit sees its pairs as gone; a line only recomputed (the own-end settle does
this too) keeps its pairs but is marked untimed, so its next departures are read differently. T-4820 added the loop for
"after a load"; an edit to a line with such pairs is the same case, so a second round is then certain.

**What is not known.** 12 rounds over 3 calls means each call ran all 4. The check was true after rounds 1-3 of each
call; after the 4th nobody looks. So the count alone does not tell going back and forth from settling slowly. Nothing in
the code makes a round end closer than the one before, so going back and forth is the likelier (inferred). Nothing that
always differs is compared: both lists are sorted by the same key and hold only train ids and a flag (read).

**The later rounds give the player nothing dependable.** Round 2 puts back the pairs the rebuild lost; after that trains
move again with no rule that the last round is better than the second. Step 0 counts them.

**Why `tm.end` costs about 50 ms a round. Read, share inferred**: it is not the redone clusters. For every pair just
timed it calls `Service::game_secs` twice, to set `alike`; each call (`place_key`) builds the line's pattern and lays out
three days of its departures to find one train. (Also: 19-21 clusters and 150 lines redone are totals over 12 rounds, so
under 2 clusters and about 12 lines a round.)

## Simplest model and invariant
**Invariant: what the gap pass reads never depends on what the gap pass moved.**
- The trains it moves as one are the pairs the timing makes **at the player's spacing** (the player's moves only, none of
  the game's). That is what `alike` was standing in for. Stored once per cluster with the key of what it was worked out
  from; `timing.rs` owns it.
- Each train's next departure comes from the slot's own timetable and the player's moves, as before 12-12. `room` next to
  it already uses the slot's timetable, and `floor` puts a moved train that runs short back on it.

Then pass, timing, done: no round can change the next one's input, so there is no loop, no cap, and no `alike`.

Why nothing simpler:
- **Time only clusters whose key moved** (landing 2's lead): `retime` already does that. The keys do move, every round.
- **Stop when a state comes back**: still 2-3 rounds a call, and which state wins depends on the edit before.
- **Drop the loop and nothing else**: trains move again at the next edit (the T-4820 bug).
- **Undo only the 12-12 read** (item 2): item 1 can still go round.

## Step 0: one short measurement (about 10 min, before any edit)
On the unchanged tree, temporary prints in `gap_and_time` (never landed), one run of `t6454_click_split_probe`. Per round:
a hash of the held pairs, a hash of the game's moves, pairs gained and lost, for each lost pair why (timed train back on
the slot's timetable / the two moved by different seconds / not timed), cache hits and misses; per click, how many trains
sit more than 15 s apart between the end of round 2 and the last round. Keep this run's step table: it is master's side
of the stop rule.
- **A hash comes back** (2 or 3 rounds earlier): going back and forth, as read. Build.
- **No hash comes back and the changes shrink**: settling slowly. Build the same cut; note it.
- **The pairs change while the moves and the timetables hash the same as a round before**: something else feeds them.
  Stop and report; this plan is wrong.

## Changes
1. `timing.rs`
   - `retime`: move the five fitting passes (`lead_in`, `passing_waits`, `floor`, `following`, `tail_follow`, with their
     `install`s) into one function, `fit`, which both callers use. Landing 2's timers move with it.
   - New `spaced_pairs(net, svc, lines)`: for each cluster with a line in `lines`, `cluster_key` with the player's moves
     in place of the running ones. Same key as stored: keep. Otherwise, on those clusters only: put the player's moves in,
     take the lines' timetables and pairs off (`take`, `clear`), `fit`, keep the pairs whose timed train runs a
     timetable of its own, sorted, then `clear` again and put moves, timetables and pairs back
     (`put_back` skips a line that still has timetables). It must not note any line as
     changed (the page would read them again) and must leave `timing_keys` alone. The profiles it builds stay in
     `timing_memo` for the timing that follows. Clusters that are gone are dropped. Returns at once while `timing_held`.
   - `cluster_key` takes the moves to read. The `alike` line in `retime` goes; `note_follow`, `note_waits` lose the flag.
2. `service.rs`: new field `spaced` (by a cluster's first line: key and pairs), emptied by `forget_timing`.
   `run_deps_with`: `plain` means the slot's timetable (variant 0) again, eras too. `game_secs` goes. The train-count cap
   that 5fed29fa7 added to the hand-over stays.
3. `gap_pass.rs`: `gap_moves` calls `spaced_pairs` once it knows the shared stretches and only if there is one, for the
   lines on them, before `components`. `held_pairs` returns the stored pairs. `line_words` drops `pairing_words`
   (`cap_words` stays). Under `CHECK` (on in tests) `check_whole` also works every cluster's pairs out from nothing and
   compares, so a missing input to the key fails there.
4. `world/load.rs#gap_and_time`: clamp, pass, timing, once. Own-end rounds in `retime` stay (at most 2).
5. `docs/track-and-service.md` "The 90 s gap": what moves as one and what the pass reads. `DECISIONS.md`: rewrite the
   T-4791 line, with the new lie below. `notes/T-6454.md`: step 0, both tables, the checks. One raw changelog item
   (edit speed on lines that share track).

**Lie to record**: two trains timed together at the player's spacing move as one even where the shift costs the second
its own timetable; it then runs the slot's, held behind the first on screen by the train guard.

**Left as it is**: `clamp_moves` still reads trains as they run, so only a train the *player* moved can have its room
depend on an earlier pass. Own ends are still sized on the final timing.

## Readers, from a search (master)
| What | file:line | Owner after |
|---|---|---|
| `Pair::alike` | moves.rs:62; timing.rs:350, :1357, :1374; gap_pass.rs:904 | deleted |
| `game_secs` | service.rs:804; timing.rs:350 | deleted |
| `held_pairs`, `sorted_held_pairs` | gap_pass.rs:436, :486, :638, :871, :902, :907 | `timing.rs#spaced_pairs` writes, `gap_pass.rs#held_pairs` reads |
| `components` (so `gap_clash` and auto-space's reason too) | gap_pass.rs:439, :597, :956, :966; gap_pass/auto.rs:376 | gap_pass.rs, signature unchanged |
| `gap_pairs_changed`, `GapCache.seen`, `GAP_ROUNDS` | gap_pass.rs:436, :485, :828; world/load.rs:457, :461; world/settle.rs:175; world.rs:41 | deleted |
| `line_trips_plain`, `run_deps_with` | gap_pass.rs:683; service.rs:900, :906, :911, :1112, :1140 | service.rs |
| `pairing_words` | gap_pass.rs:545 (goes); service/tripkey.rs:77, :113 (stays) | tripkey.rs |
| `cluster_key`, `forget_timing` | timing.rs:201, :293; timing/check.rs:62; timing/tests.rs:129, :278, :491, :497 | timing.rs, service.rs |
| `Service::pairs` (a player's step) | service.rs `partners`; move_train.rs:166; timing.rs:351, :531 | unchanged: pairs as the trains run now |

**T-6460**: no shared function. It edits `wasm/edits.rs`, `wasm/crossovers.rs`, `wasm/platforms.rs`, `wasm/service.rs`
and parts of `world/history.rs`; this edits `track/service.rs` (another file) and nothing in history.rs. Its follow-up
train work calls `retime`, so it gets faster too.

## Deletes
- `Pair::alike`, `Service::game_secs`, `GapCache::seen`, `gap_pairs_changed`, `sorted_held_pairs`, `GAP_ROUNDS`, the
  loop in `gap_and_time`, `pairing_words` in the gap pass's key.

## What the player will see
On saves where lines share track, adding or removing a stop (and any edit that retimes those lines) shows up faster.
Some trains on shared stretches leave at slightly different times than today, once, after the update; after that an edit
elsewhere no longer moves them. Saves where no two lines share a stretch, her NYC save among them, do not change at all.

## Not asked for
Nothing.

## What it should save (inferred from landing 2's table)
Passes go from 12 to 3 and full timings from 12 to 3, plus up to 3 timings at the player's spacing, with the two own-end
rounds still there (they may drop, since they are sized on timetables that now hold still).

| boblovespi, native | `retime` now | after | whole click now | saved |
|---|---|---|---|---|
| remove | 1,396 ms | about 250 | 1,774 ms | about 1,150 ms, 65% |
| add | 1,407 ms | about 250 | 1,626 ms | about 1,150 ms, 70% |

About half of that is the repeat rounds and half `game_secs`. In the browser the click's work is about 78% of the 1.4 s
wait, so roughly half the wait if the split is the same there (edit_bench decides).

**Figures**: NYC to the bit (no shared stretch, so no pass: notes/T-4820.md, and 1 round measured). The shape that shows
it worst: an express and a local timed together on a trunk that other lines share, more so with auto-space on.

## Edit time and derived state
- No whole-world scan added in a loop. One more timing of the clusters an edit touched, only with a shared stretch. A save
  that settles in one round today pays that (about 19 ms natively a round on boblovespi's clusters) and saves
  `game_secs` (about 50 ms there). A load does one timing at the player's spacing, one pass, one timing, against at least
  two of each now.
- Derived state: `Service::spaced`, written only by `spaced_pairs`, keyed on all it reads, never saved. It replaces a
  derived flag and a loop that repaired it.

## Tests
- `gap_pass_tests.rs#trains_timed_together_keep_moving_together_under_the_gap` (its `shinkansen` scene with the third
  line): the existing checks hold; added: rebuilding the local with its own data, then undoing it, leaves the same moves
  and pairs, and works the component out at most once a retime. Show first that the added part fails on master; if it
  passes there, say so and keep only the count.
- Same scene: the stored pairs are those of the same world with the gap off.
- The other gap and auto-space tests pass as they are. An expected value that has to change is a question, not an edit.
- `t6088_her_day118_one_tram_drawn` (ignored, her save in `artifacts/trainworld/scratch/t6088c/fetched/`) still gives one
  tram: it guards the part of 5fed29fa7 that stays.

## Stop rules (this tree before the first edit against after, same probe, back to back)
- `rt.gap_rounds` is not one per call, or `retime`'s median is not below the first run's: stop.
- `tm.end` per call did not drop: the reading of `game_secs` is wrong. Report what is left in it.
- More pairs left under 90 s (`gap_left` plus held pairs whose second train ends on the slot's timetable) than the first
  run's final state: stop and report both counts; the lie above is bigger than expected.
- NYC's rows show any move or pair: stop.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --lib t6454_click_split_probe --save artifacts/trainworld/scratch/t6238/fetched/trainsworld-new-york-boblovespi-day-511.save --ignored --nocapture`
  (step 0, and after)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, then the day-118 test with `--ignored`
- `node trainworld/checks/gates.mjs --change feature`
- For the orchestrator at landing: the NYC figure diff (expected: none), and a bench builder (Sonnet) on edit_bench
  `--only stop --steps --runs 3`, tree and master in one session. Worker's benchmark runs: 0.

## Production files
- `trainworld/sim/src/track/timing.rs#retime#fit#spaced_pairs#cluster_key#note_follow#note_waits`
- `trainworld/sim/src/track/service.rs#Service#forget_timing#game_secs#run_deps_with#line_trips_plain`
- `trainworld/sim/src/track/moves.rs#Pair`
- `trainworld/sim/src/track/gap_pass.rs#gap_moves#gap_pairs_changed#line_words#check_whole#GapCache#held_pairs#sorted_held_pairs`
- `trainworld/sim/src/track/world/load.rs#gap_and_time`
- `trainworld/sim/src/track/world/settle.rs#GAP_ROUNDS`, `trainworld/sim/src/track/world.rs` (its `use` line)
- `trainworld/sim/src/track/gap_pass_tests.rs#trains_timed_together_keep_moving_together_under_the_gap`
- `trainworld/docs/track-and-service.md`, `trainworld/DECISIONS.md`, `trainworld/notes/T-6454.md`

## Estimate
About 90 min, Gemini Neon: 10 for step 0, 45 for the code (about 80 lines in, 60 out), 25 for tests and the two probe
runs, 10 for docs. Landing 1, a test and a note, took about 35 min; this touches six production files.

VERDICT: simplest
