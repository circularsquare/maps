# T-6336 plan: on an old save, every line failing today's check goes through the mend

Written 12-12 against master 080d5530d, read only; nothing was run. Sim paths are under `trainworld/sim/src/track/`.
Evidence: notes/T-6337.md (cause A, cause D), notes/T-6330.md (the 25 real network `LinePath` lines),
`artifacts/trainworld/scratch/t6337/t6337_probe.rs` (`path_why`). Builds on T-6353 (plan notes/T-6353-plan.md) and
lands after it and after T-6323.

## Simplest model and invariant
- **Invariant:** when a load repairs (an old save's lenient window, `level <= OLD_CYCLES`, or T-6353's retry load,
  `TrackApi.load_older`), every rail line that fails today's strict check goes through the mend once. A line whose
  stored path, out or back, can't be run (`Network::path_runs` false, or a dropped old link, T-6111) may lay partway
  crossovers until a cycle closes (`MidRun::UntilClosed`); the rest keep `MidRun::Never` as today.
- **Why the set was wrong:** `mend_old_cycles` picks lines by `ran` ("not broken, or broken only for its return"),
  read under the lenient window. That window relaxes only the cycle checks, so a line whose stored path reverses
  partway onto the other track of the same piece with no crossover (0.4 allowed it) is already broken there and never
  picked. Neither 0.4 nor 0.5 stores whether a line ran, and every line of the held saves and of the 41 real packs ran
  in 0.4.7.2 (T-6337, T-6330), so "fails today" is the right set for a repairing load. One predicate replaces `ran`
  and T-6353's `NoWayBack | NoLapBack` filter. No new stored state and no second retry gate.
- **Why nothing simpler works:** store the 0.4 partway turn (as D6 stores end turns, `LLT1`) is more state and
  extends a rule players reason about. T-6337 keeps it as the next step for lines that still find no room, as an ack
  for Anita first. Re-routing in the every-load repairs (`reroute_against_ways`) can't lay crossovers. Widening only
  T-6353's retry misses 0.4 saves and real network starts, which never take the retry path.
- **Same fault, second place:** `runs_join` (wasm/turns.rs) says a line's runs "already join" without asking whether
  its stored path can be run. `write_cycle_runs` then skips writing a closed line (no legacy trials) whose bad path
  joins its runs. The mend sketches nothing and rolls back: fuk 6, 15 and 29 are closed. Fix: `runs_join` holds only
  when the stored paths also run: `net.path_runs(path)` and, where a return is stored, `net.path_runs(&back)`
  (net/validate.rs, the test `check_run` already uses; no second copy of the step loop). Checking run 0 alone would
  still let a bad step in `line_back` pass, so `write_cycle_runs` would skip the line and `try_turns` accept it.

## Rule rows enforced
R21 (one router, quickest round trip, stored once), R27 (turns only at a stop, a track end or past a switch), R73
(a wrong-way run past 450 m is slow), D1 (new crossovers only where no existing-track cycle closes), D6 (the load's
free repair; a newer update retries), E26/R76 unchanged (`one_way_old_rings` keeps its input as T-6353 leaves it).
Precedence 2 (existing routes stay put) is held by `keeps_mend`: a mend is kept only if the line passes and every
line on a piece it split passes as before.

## Step 1: diagnosis first (stop rule)
Run `path_why` (from the t6337 probe, in the worker's own scratch folder, never in checks/ or the tree at landing)
on the 25 lines. Real packs aren't loaded from a tree: copy the 11 packs with path failures (ber chg fuk hij hon lon
ngo nyc osa par tyo, from `data/packs/real/<id>.save`) into the worker's scratch folder and point `--save` at that
folder (agent_cargo accepts the scratch folder), with the probe looping over its files at the header level.
Record each line's first failing step in notes/T-6336.md.
- **Stop rule:** if fewer than half the 25 are a reversal onto the other track of the same piece (cause A) or a
  dropped-link step (cause D), stop and report the groups before coding.

## Places that change
- **wasm/mend.rs `mend_old_cycles`**: `ran` goes. The set is: `(lenient || retry(l)) && check_line(l).is_err()`, or
  `open_lap(l)`, or `link_broken`. `retry(l)` is T-6353's list membership, unchanged as a gate. A second list,
  `partway`, holds `link_broken` plus the set's lines whose stored path can't be run at selection:
  `!net.path_runs(net.line_path(l))`, or a stored `line_back` whose path fails `path_runs`. Not selected by the error
  kind: `check_route_with` reports any failing return run of a closed line as `NoLapBack`, not `LinePath`, so a ring
  reversing partway on lap 1 would otherwise get `MidRun::Never`. Passed to `mend_cycles` in place of `link_broken`. `stopped`, `stopped_links` and T-6353's retry-only exclusions read as they do after T-6353.
  Module doc: "each line that fails today's check" replaces "each line that ran by that rule".
- **wasm/mend.rs `mend_cycles`**: the parameter `link_broken` becomes `partway`; `mid` is `UntilClosed` for its lines.
  One list, one test.
- **wasm/saves.rs `load`**: T-6353's retry list drops its `NoWayBack | NoLapBack` filter: every rail line
  `line_broken` on a retry load. The call guard is unchanged.
- **wasm/turns.rs `runs_join`**: also requires `path_runs` on the stored path and on the stored return path (above).
  Doc: "close under I1 on paths a train can run".
- **docs/track-and-service.md** "Old saves and turnbacks": one sentence. On an older save, or the first load in a
  newer update, every line that doesn't run by today's rules gets this repair, a line that reversed partway onto the
  other track included; it may get a free crossover where it reverses.
- **docs/track-rules.md D6**: Code adds `wasm/mend.rs` `mend_old_cycles`; Check adds the new test. No wording change.
- **DECISIONS.md** (Track): an older save's mend takes every line that fails today's check, since no save records
  which lines ran; replaces "ran under the lenient window".

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| mend set (`ran`, `m`) | wasm/mend.rs:68-72; test call mend_tests.rs:379 | `mend_old_cycles` |
| `link_broken` / `partway` | wasm/saves.rs:180-200, :207-208; wasm/mend.rs:77, :85, :89, :137 | `TrackApi::load` builds, `mend_cycles` reads |
| retry list (`beta`, T-6353's `retry`) | wasm/saves.rs:202-208; wasm/mend.rs:64, :72, :89 | `TrackApi::load` |
| `mend.stopped` / `load_stopped` | wasm/mend.rs:86-91; wasm/saves.rs:279-280; app workers/clockMain.ts:795; bin/demand_mem.rs:371; mend_tests.rs:193, :212, :289; loop_way_tests.rs:47 | `mend_old_cycles` |
| `runs_join` | wasm/turns.rs:492 (`try_turns`), :397 (`write_cycle_runs`), :522 (def); wasm/mend.rs:71 (`open_lap`) | turns.rs |
| `path_runs` (reused, unchanged) | net/validate.rs:346 (def), :368 (`check_run`) | net/validate.rs |
| `write_cycle_runs(l, false, ..)` (sees the `runs_join` change) | wasm/mend.rs:184; wasm/saves.rs:224; wasm/crossovers.rs:2029 (Terminal scissors on); wasm/turns.rs:510 | turns.rs |
| `cycle_lenient` (unchanged, read for the set) | net/validate.rs:425; save/migrate_runs.rs:196; world/load.rs:319; world/history.rs:34; invariants_tests.rs:28, :67; wasm/saves.rs:162; wasm/mend.rs:66 | `TrackApi::load` |

- `open_lap` uses `!runs_join` with `no_return`. A ring whose return path can't be run is `NoLapBack` and now also
  fails `runs_join`, so `open_lap` takes it at levels 74..79. That is a failing line the invariant wants mended;
  below 74 the lenient set takes it anyway.
- The three other `write_cycle_runs(l, false)` callers now write a line whose stored path can't be run, instead of
  leaving it. Such a line is broken already, so the write can only make it run: saves.rs:224 is guarded by
  `undo_worse`; crossovers.rs:2029 is a Terminal purchase on a broken line through that station.

## Deletes
- The `ran` closure in `mend_old_cycles`.
- The `NoWayBack | NoLapBack` filter on T-6353's retry list in `load`.
- `mend_cycles`'s `link_broken` parameter (folded into `partway`).

## Tests (each shows one claim)
- **mend_tests.rs `t6336_old_line_reversing_onto_the_other_track_is_mended`.** Fixture on `old_save()`'s double
  track, copying day-212 line 28's shape (a reversal at a bare end of one two-track piece, two entries before the
  last stop): line 0's stored path arrives on one track and leaves on the other with no crossover, saved.
  - At `OLD_CYCLES`: `load_mended` holds 0, line 0 passes `check_line`, trains `[4, 2, 0]` kept, line 1's path, back
    and runs equal the saved ones, `load_stopped` empty.
  - At `LEVEL` with no older-update flag: line 0 stays `LinePath`, nothing mended (a current save is untouched).
  - At `LEVEL` with `set_load_older_update(true)`: mended as at `OLD_CYCLES` (T-6353's retry takes it).
- The existing mend, loop and T-6299/T-6353 tests pass unchanged.
- **Real saves, before and after in the same session** (`t6179_day324_loads_in_time` with `--save`): Asahikawa
  day-324, day-212, Korea day-1737; then the step 1 probe on the 11 copied packs.
  - **Stop rule:** a line running before and not after, or mended before and not after, on any of them stops the
    work and goes in the report.
  - Report the lines of cause A (day-324 0 1 23 33 92; day-212 0 1 23 33 28 29 31; Korea 87 141) and of the 25 that
    now run, and each save's load time against master's in the same run. Korea's goal is the one-time repair goal of
    about 5 minutes (290 s today); over it goes to the report as a load-time finding for T-6324, not a stop.

## What the player will see
Opening a 0.4 save or starting a real network, lines that reversed partway onto the other track with no crossover
now run. Each either turns on the track it arrives on, slow if it then runs against the track's way for more than
450 m, or gets a crossover laid free where it reverses. Lines that can't do either stay stopped as today. From 0.5.0.1
on, a 0.5 save of such a game gets the same repair on its first open in each new update. That retry also takes a line
the player broke in 0.5 by deleting track, which may get free crossovers on another route; accepted from her 12-12
words: "agree that future updates should retry things once on load. this is quite important. once per save if it is
on a new update." A `LinePath` line that still can't run stays stopped with no load alert, as today (`load_stopped`
lists only lines with no way back). The "mending old lines" load
step may take a few seconds longer on those saves, once.

## Edit time, load time, derived state
- **Edit time:** no new scan. `runs_join` adds a walk over one line's path where it is called (`try_turns`,
  `write_cycle_runs`), next to a cycle search that costs far more.
- **Load time:** only on repairing loads, one mend per newly taken line. About 0.2 s each, up to 1-2.5 s where the
  search runs out (T-6353's figures): 14 lines on the held saves and up to 25 over 11 real packs.
- **Derived state:** none new. `partway` is a list local to one load.

## Production files
- trainworld/sim/src/track/wasm/mend.rs#mend_old_cycles#mend_cycles
- trainworld/sim/src/track/wasm/saves.rs#load
- trainworld/sim/src/track/wasm/turns.rs#runs_join
- trainworld/sim/src/track/wasm/mend_tests.rs#t6336_old_line_reversing_onto_the_other_track_is_mended
- trainworld/docs/track-and-service.md, trainworld/docs/track-rules.md (D6), trainworld/DECISIONS.md

## Done command, budget, builder
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --save artifacts/trainworld/scratch/t6179/fetched/trainsworld-game-day-324.save t6179_day324_loads_in_time -- --ignored --nocapture`,
  the same for `trainsworld-game-day-212.save` and `artifacts/trainworld/scratch/t6243/fetched/trainsworld-a-realistic-united-korea-gloomilktea-day-1737.save`, before and after
- the step 1 probe on the copied packs, before and after
- `node trainworld/checks/gates.mjs --change fix`
- Budget: "Trip figures, sim" without `--full` (routes move only on repairing loads; the real-save runs are that
  evidence). No benchmarks, no NYC figure diff (NYC's save is current-level and untouched).
- Changelog: one raw item, area track, `--fix`: "Lines in older saves that turned partway onto the other track with
  no crossover run again." `--note "T-6336"`.
- **Overlap:** T-6323 (turns.rs, mend.rs, stub_walk) and T-6353 (mend.rs `mend_old_cycles`, saves.rs `load`, mend_tests.rs): launch after both land.
- **Estimate:** code about +35/-15 plus one test. Nearest: T-6332 (+50/-17, 20 + 9 min Astra), T-6335 (18 min),
  T-6337's diagnosis with the same probes (43 min). Real-save runs before and after take about 20 min (Korea 290 s
  twice). **About 70 min, Gemini Neon**: no split.
- Cause D (Korea 9) and cause C (Korea 23) are not this task's, unless step 1 shows link steps among the 25 (then
  `partway` already covers them).

VERDICT: simplest
