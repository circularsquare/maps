# T-8704 plan, with T-8652 and T-8699: a slow line runs as many trains as it can

Track lead. Third version, 2027-01-01 evening: the check (`T-8704-check.md`) is worked in, for master after T-8651 and with T-8665 (tree fastfirst). [M] = counted on built code, [R] = read in the code, [E] = estimate. Nothing was run for this version.
In a player's words: a slow line that lets expresses pass runs as many trains a day as it can, and nobody has to set anything.

**Anita's yes, 01-01:** "lets do the spare time change for line schedulling. generally want to maximize trips if ur just setting trian count". It also covers lines that share a junction, which on 12-19 was "a bit too complicated for now" (a-2026-12-19-68).
**Waits for T-8665 on master** (same file, `timing.rs`).

## What changed since the check
| The check said | Now |
|---|---|
| Up to 20 tries, no bound, no fallback | At most 7 tries a slot. "Edit time" has the bound, the early count and the fallback |
| The wait is cleared in the wrong place; nudges never settle | **Nothing is cleared.** The stored wait stays unless another runs 1% more trips, so most edits settle once, and nudges work as today |
| `floor` runs before the search (T-8665) | `floor` no longer puts runs of these lines back on average waits, so there is nothing to wipe (its rule for trains beside a moved one stays) |
| The slowest line is searched against old times | Accepted and counted; see "With T-8665" |
| Readers, two tests, `LEK1`, commands, wording | In their sections |

## Rule
**A line set by number of trains keeps its wait at the ends unless another runs at least 1% more trips a day. The choices are none, 0.5, 1, 2, 3.5 and 5% of its round trip, never under half a minute.**
- The best choice wins; on a tie the shortest. A trip counts as run if a train is there to take it: the timetable's departures minus those whose train comes too late.
- 5% is the cap Anita asked for: waits at the ends never make a timetable over a twentieth thinner.
- Stored per line, part of the day and end, in whole seconds, half at each end, or all at one end if only that end has late trains. It replaces whole gaps and T-8683's 1 in 10 on these lines.
- Lines that keep a headway stay as they are: whole gaps, and more trains for them, which she is fine with.
- **These lines always keep their trains' own waits** (`has_end_wait` is true for each slot the rule covers, also at no wait). Until now such a slot without a stored wait went through `floor`, which puts a whole run back on average waits when its trains are late.

Why one rule is enough: T-8652 makes the round trip honest, and master's surplus minute per wait, which late trains lived on, becomes this wait, sized per line. T-8652 alone loses trips; the wait alone leaves Korea's Line 9 with 196 minutes of waits it doesn't make.

**Why the stored wait is not cleared.** A search from nothing was asked for on 12-20, as a result that depends on edits could differ after a reload. Since Anita's answer that day (a-2026-12-20-43) the wait is part of the timetable: stored, and read back unchanged. So edit and reload agree. Two ways
of building the same network can end on different waits, each close to the best. Lines sharing a junction were left out for the same reason, so they can come in.

## Which lines
Every line set by number of trains, with 2 or more, that runs both ways, also where it shares a junction. Left out as now: loops, one-way lines, daily timetables, and lines whose parts of the day mix. Typical L10, L22 and L27 share a junction; without them the typical save gains nothing.

## What it gives [M]
Trips run on a weekday, all lines that wait at passing stations. The last column has the best of the six choices on 15 lines only, the worst losers, tried one at a time with the others held still (`scratch/t8651/plan_full.log`):

| Save | Master | T-8652 alone | With the wait on the lines tried |
|---|---|---|---|
| Typical | 793 | 792 | 805 |
| Korea | 4,562 | 4,641 | none tried |
| Big | 5,794 | 5,814 | 5,851 |
| 8ng66bk6 | 8,151 | 8,081 | 8,113 |
| 2zx44bbq | 5,151 | 5,076 | 5,087 |

- The 15 lines: master 1,783, T-8652 alone 1,675, with the wait 1,768. Twenty finer steps up to a tenth give 1,771, so the six are enough. Other sets of five gave 1,748 to 1,769: the small steps matter most.
- **Korea's Line 9: 92 to 128 trips** from T-8652 alone.
- **Not shown: 8ng66bk6 and 2zx44bbq as a whole**, still 38 and 64 under. Step 0 decides.
- These are from before T-8665. Step 0 counts master again with it.

### The two it doesn't help
- **Typical L17 (124 to 117): the game settles it at a rate its trains can't keep.** Five departures come round in 74.4 minutes and its round trip is 75.3, so each train just misses its turn: one departure in six has no train. That is 27 of 32 in the morning, as counted. "Never" in
  `T-8652.md` comes from the test, which scaled the rate from the old one. Cause [R]: where a wait and a rate chase each other, the settle stops a count line on the side where it is short of trains (`settle.rs` `Swing`, up to 3%), as the longer round trip held the waits its trains need.
  The wait at the ends does that now, so step 2 stops it on the side with trains to spare, as it does headway lines. I expect about 126 [E].
- **2zx44bbq L75 (419 to 378): open.** Its trains wait 1.1 minutes where they never waited. Either master's 60 s gap made letting an express by too long for a train every 4.5 minutes, and 419 was real; or its trains ran through an express that had left, and it wasn't. Step 0 tells which.

## Is landing 1 worth it?
**Yes, if step 0 passes.** It is a gain on three saves, Line 9 gets a third more trips, and the code ends up with fewer rules than now ("Deletes"). If step 0 fails, **the smaller version**: T-8652 and the search are dropped, whole gaps on these lines go with T-8683's cap (it has a cliff at 10 and 20 trains), and
landings 2 and 3 are built on master as it is. Then late trains keep today's rule (they leave right behind the express), Line 9 stays at 92 trips, and the round trips shown stay too long. Landing 2 would have to be counted again without T-8652.

## Steps
**Landing 1.** From master with T-8665. T-8652's part is what `fdc53a502` (branch `tw/keep-t8652`) has over T-8651: take it over by hand, as T-8665 rewrote the loop around `passing_waits`. T-8652 and T-8704 land together.
0. **Count first.** With T-8652 in and nothing else. Copy `tmp_room2.rs`, `tmp_plan.rs`, `tmp_count2.rs` and `cmp_trips.py` from `scratch/t8651/` to your own scratch folder; a temporary test goes in `timing/tests.rs` and out again after:
   `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test <its name> --nocapture --secs 900`.
   - Master with T-8665, then with T-8652: trips run, missed, and departures without a train, per line, on the five saves.
   - Every line the rule covers that misses a trip: the six choices, **with the rate at trains / (round trip + wait)**, not scaled from the old rate.
   - Each slot's rate times round trip against its trains, as settled: lists every line like L17.
   - L75 on master: each local that doesn't wait, is the express still to come or has it left?
   - T-8683's pairs, N and N + 1 trains.
   - **Go on if each save's total is at least master's**, leaving out trips that ran through an express and lines like L17 (step 2's). Else stop; I decide with the table between the smaller version and landing 2 in the same landing.
1. `Network::line_end_k` becomes an enum: `Gaps([k0, k1])` on a slot that keeps a headway, `Secs([s0, s1])` on a slot set by number of trains. A value of the other kind counts as none (`end_k_of` is the one place that checks), so switching a row never reads 90 seconds as 90 gaps.
   `gaps_s` gives seconds for both, `round_trip_at` adds them, `N / (N - k)` goes. `trip_parts` and `busy_trains` count whole trains for gaps only.
2. `settle.rs`: `side` is trains to spare for every line; `bounds` stays as it is. A line held has trains for its rate.
3. `has_end_wait` takes in each slot `count_own_end_slot` allows; the junction test there goes.
4. `count_end_wait_k` becomes the rule: the stored wait, then none and the five, each at rate `trains / (round trip without a wait + wait)`. Skip a choice whose whole timetable doesn't beat the best by 1%; stop when no train is late. The stations are set up once a run, as now; each try only times that line's own trains.
5. **Edit time, now**, before the save format and the tests: see below.
6. `LEK1` keeps its four numbers. Which kind they are follows from the row's own setting, so no tag. New level file, `END_GAPS_LEVEL` to it: a save below it drops the rows of lines set by number of trains and searches them once on load.
7. Docs "Round trips on the trains' own waits", "The floor", the settle's circling lines; wiki `slower-trains.md`; one changelog item. The temporary tests go.

**Landing 2: T-8699 part 1** (`T-8699-plan.md`): a slow train waits only for a wait at most 5 times what it saves. Lands if no save runs fewer trips than after landing 1.
**Landing 3: T-8699 part 2** (`T-8699-plan2.md`): the longest wait a player sets.

**After:** T-8692. T-8302 is done by landing 1: close it.
- **T-8748 is not part of this, and goes before step 0.** A weekend rate a hair off the weekday's makes `lattice` call it a weekend of its own, and `stations_of` then skips all the line's waits. Landing 1 settles weekends apart for more lines, so it would meet this more often. It is small and moves trip counts.
- **T-8750 is not part of this; it goes after landing 2, in one plan with T-8671.** Both are about a train's other waits on the same trip: T-8750 the later ones, T-8671 the earlier ones. Landing 2 takes many of those waits away, so count both again then.

## With T-8665
`fit` times each run after the faster ones it waits for, then searches.
- A middle line set by number of trains keeps its own waits without a stored one (step 3), so the slower line reads the trains that really run.
- If a middle line gets a new wait in the same edit, the slower one was searched against its departures from before. The second timing puts every train's waits at the passing stations right, so no express runs through a local. Only the length of the wait at the ends can be off, and the next edit there looks again.
- Lines that wait and are waited for are in 47 of 149 saves, 10 waiting runs of 81 on the big one wait for each other. **Count it at the end:** if the trips that really run are over 1% under what the search found on a save, the lines that wait for a changed one are searched once more in the second timing. Not built before that count asks for it.

## Edit time
**Bound from the code [R].** What is new on an edit:
- Tries: 7 at most for each slot of each line owed a search (the edited lines and those sharing a passing station or junction with them, as today). A try is `train_waits` on that line's own weekday departures both ways, which `passing_waits` already does once for the same line in the same edit, and builds no profile. So the
  search costs at most 7 times the part of `passing_waits` that isn't profiles. On the big save 41 such lines wait, and 40 have a late train, so nearly all of them will search when owed.
- The second settle: only when a wait changes, and over `sharing_closure` of the changed lines. Owed lines share track with an edited one, so this is never more lines than the edit's own settle went over, from rates that are nearly right. Today an edit that changes a gap costs the same. A nudge in the timetable settles nothing first; there this is the only settle, as today.
- Junction lines are searched for the first time. Previews, held drags and undo search nothing, as now.

**Count it at step 5:** `agent_cargo.py wasm`, then `node trainworld/checks/edit-work.mjs <tree> --saves big`, then typical. Beside it, from a temporary test on the big save, for the same kinds of edit: lines searched, tries, second settles (`rt.own_end_rounds`, and master's number).

**Over 3% more work on either save:**
1. If it is the tries: a line beside the edit tries only its stored wait and none; only the lines edited get all choices. Count again.
2. If it is the second settle: 1% becomes 2%. Count again.
3. Still over: stop, report the table. Then the smaller version, unless I find better.

## How it is judged
- Trips that really run on a weekday against master with T-8665, five saves. Never the share missed.
- Every save at or above master, Korea at least 4,600, Line 9 at least 120. No line over 2% and 2 trips under master, apart from ones named with a cause.

## What the player will see
Slow lines set by number of trains skip fewer trips. Many stand half a minute to a few minutes longer at the ends; the line's panel already has the row, "Waiting at the ends for faster trains". Old saves get it when they load. Seoul Line 9 and lines like it run far more often. Trains leave right behind the express (T-8652). No new control or string.
- **Adding a train can still lose a trip or two now and then**, as the trains then meet other expresses. So the task's "adding a train never lowers the trips" can't be promised. Its goal should read: "a line set by number of trains runs the most trips its waits at the ends allow". The drop at 10 and 20 trains is gone.
- Track rule rows: 0 added, 0 removed. Goals: none less true.
- Derived state: `line_end_k`, as now: searched on edits that touch the line or its neighbors, saved, put back by undo.

## Readers of the stored wait
`gaps_s`: `end_stand`, `trip_len_var` (service.rs), `whole_stand` (timing.rs), gap_pass.rs. `end_stand`: boarding/day.rs, spacing.rs. `trip_parts`: `busy_trains`, read by wasm/service.rs. **`LineSvc::end_waits`, read by wasm/schedule.rs for the panel's row: gives seconds as stored.** **`LineRates::end_k` (world.rs), undo and redo: takes the enum
whole.** `end_k_of` or `line_end_k`: net/service.rs, net/append.rs, net/edit.rs, net/store.rs, save/blocks/late.rs (`LEK1`), world/history.rs, world/load.rs (`retime_with` compares kind and value), timing.rs (`cluster_key`, `has_end_wait`, `floor`).

## Deletes
`TRAINS_PER_END_GAP`; the `N / (N - k)` round trip and `end_gap`'s count half; the junction test, and `Capacity::shares_merge` with what only it reads; `floor`'s run test for these lines; the settle's own side for count lines; what T-8652 deletes (`LATE_LEAD_S`, the late block in `passing_waits`, `Outcome::behind`).

## Tests
- `end_gaps_take_at_most_a_tenth_of_the_trains` becomes "a line never runs fewer trips than with no wait, and no stored wait is over a twentieth of its round trip", same pairs, every timing. 3/6, 9/6, 12/7 and 3/3 ran fewer trips with T-8652 than on master (47.5, 150.8, 196.0, 47.6); one still under comes back to me.
- **Changed expectations, approved here.** List each, old and new:
  - `t7192_count_pairs_wait_both_ways_at_every_phase`: no `[1, 1]` gaps, no "no local lost" on count pairs.
  - `t7192_end_k_survives_a_reload`, `t7200_line_rows_carry_each_ends_wait`: seconds.
  - `late_locals_at_a_merge_leave_right_behind`: "the local stores no end wait" and "0 missed" go; in their place at least as many trips run as on master. Its comment follows.
  - `a_moved_express_costs_its_local_no_trip`: "stores no end wait" and the `shares_merge` line go. "No more trips missed after the move than before" stays. Its last line ("went back to the average waits") tests `floor` for moved trains: if that can no longer happen here, say so and ask.
  - A test that wants a circling count line held short of trains: the other side now, with trains for its rate.
- "No express runs through a local" stays everywhere.
- New, inside one of those: a row switched between number of trains and headway reads no old wait. Undo and making the edit again give the same wait.
- L17's shape, if 2 tries make one: a circling line has trains for its rate.
- Commands: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`; `node trainworld/checks/held-saves.mjs --landing`; the two `edit-work.mjs` runs again if code changed since step 5; the five-save count; one game run on Korea at Line 9 at 08:00 (no train drawn over another).
- **`held-saves.mjs` passed on t8651's tree before its landing (12 saves, 0 failures); take master's result first.** It compares with the rates pinned for each save and refuses a line whose peak rate falls over 2%. Lines with a wait of 3.5 or 5% will be refused. Approve such a line with `--fewer-trains <save> <id> --why` only with its trips run a day beside it, at least master's. Any other: report.

## Production files
trainworld/sim/src/track/timing.rs#count_end_wait_k#search_end_k#has_end_wait#cluster_key#passing_waits#stations_of#floor#fit
trainworld/sim/src/track/overtake.rs#*
trainworld/sim/src/track/service.rs#gaps_s#trip_parts#end_gap#end_waits#busy_trains#round_trip_at#count_own_end_slot
trainworld/sim/src/track/capacity/limits.rs#shares_merge
trainworld/sim/src/track/world/settle.rs#Swing#hold_circles
trainworld/sim/src/track/world/load.rs#retime_with
trainworld/sim/src/track/world/history.rs
trainworld/sim/src/track/world.rs#LineRates
trainworld/sim/src/track/net.rs
trainworld/sim/src/track/net/service.rs
trainworld/sim/src/track/net/append.rs
trainworld/sim/src/track/net/edit.rs
trainworld/sim/src/track/net/store.rs
trainworld/sim/src/track/save.rs#END_GAPS_LEVEL
trainworld/sim/src/track/save/decode.rs
trainworld/sim/src/track/save/blocks/late.rs
trainworld/sim/save-levels/T-8704.level (new)
trainworld/sim/src/track/wasm/schedule.rs
trainworld/sim/src/track/timing/tests.rs
trainworld/sim/src/track/overtake/tests.rs
trainworld/sim/src/track/wasm/t1071_tests.rs
trainworld/sim/src/track/wasm/scope_tests.rs
trainworld/docs/track-and-service.md
trainworld/wiki/slower-trains.md
trainworld/changelog/next.json

## Estimate
Step 0 about an hour with T-8652 taken over onto T-8665. Landing 1 four to five hours more, an Opus builder, best t8651's own. Opus because a wrong wait is quiet. Landing 2 about 90 minutes, landing 3 about two hours.

VERDICT: simplest
