# T-8704 plan, with T-8652 and T-8699: a slow line runs as many trains as it can

Track lead, 2027-01-01. One plan for three tasks that all decide about late trains. [M] = counted on built code by t8651's builder, [R] = read in the code, [E] = estimate.
In a player's words: a slow line that lets expresses pass runs as many trains a day as it can, and nobody has to set anything.

**Second version, 01-01 afternoon:** Anita's words through the orchestrator are in (running much less often because of extra waits should be looked into and probably capped; a longest wait per line with a little padding is a yes; needing more
trains in the worst case is fine), T-8651 alone is counted (neutral, lands by itself), L17 is explained, and landing 3 has its plan.

**Anita said yes, 01-01 18:38:** "lets do the spare time change for line schedulling. generally want to maximize trips if ur just setting trian count". **Differs from her 12-19 answer** on lines that share a junction (a-2026-12-19-68, "this seems a bit too complicated for now"): they need it too, see "Which lines".

## Rule
**A line set by number of trains waits at its ends as long as makes it run the most trips a day. On a tie, the shortest wait. Never over a tenth of its round trip.**
- A trip counts as run if a train is there to take it. Waiting longer spaces the trains out, so fewer trips are planned but fewer are missed.
- The wait is stored per line, part of the day and end, as now, but in seconds. It replaces whole gaps between trains and T-8683's 1 in 10.
- **The tenth is the cap Anita asked about**: waits at the ends never make a line's timetable over a tenth thinner. It costs nothing on the 15 lines tried, where the longest useful wait is 6.4% of the round trip; a twentieth would cost 8 trips of 1,771.
- Aim for the most trips, not for a train at every departure: big L93 runs 90 half a minute in, and 78 by the time no departure is without a train.
- Lines that keep a headway stay as they are: whole gaps, and more trains for them, which she is fine with.
- Waits on the way, at passing stations, get no cap of their own: landing 2 makes them shorter and landing 3 lets the player cap them. By my script they are over a tenth of the round trip on 20 of 640 lines set by number of trains now, and on 11 after
  landing 2 (over a fifth: 3, then 2, both on the big save).

Why one rule is enough: T-8652 makes the round trip honest (the waits trains really have), and master's surplus minute per wait, which late trains lived on, becomes this wait, sized per line. T-8652 alone loses trips; the wait alone
leaves Korea's Line 9 with 196 minutes of waits it doesn't make. Nothing simpler works: a fixed surplus is what master has, and it is too much for Line 9 and too little for short lines.

## What it gives [M]
Trips run on a weekday, all lines that wait at passing stations. T-8652 as built:

| Save | Master | T-8652 alone | With the best wait on the lines tried |
|---|---|---|---|
| Typical | 793 | 792 | 805 |
| Korea | 4,562 | 4,641 | none tried |
| Big | 5,794 | 5,814 | 5,853 |
| 8ng66bk6 | 8,151 | 8,081 | 8,114 |
| 2zx44bbq | 5,151 | 5,076 | 5,087 |

The wait was tried on 15 lines, picked as the worst losers, one at a time with the others held still (`scratch/t8651/room_now.log`):

| Line (trains) | Master | T-8652 alone | Best, at how many minutes more a round trip |
|---|---|---|---|
| 8ng66bk6 L126 (3), L125 (3) | 59, 66 | 54, 63 | 64 at 5; 71 at 5.5 |
| 8ng66bk6 L96 (2), L99 (6) | 83, 71 | 75, 65 | 83 at 1.5; 72 at 2 |
| Big L59 (5), L93 (3) | 52, 85 | 47, 78 | 54 at 5.5; 90 at 0.5 |
| Big L121 (2), L111 (7) | 76, 129 | 72, 120 | 80 at 2.5; 132 at 5 |
| Typical L10 (11), L27 (7) | 200, 145 | 199, 145 | 207 at 0.5; 148 at 0.5 |
| Typical L22 (5) | 128 | 124 | 126 at 0.5 |
| 2zx44bbq L66 (3), L58 (2) | 119, 27 | 115, 23 | 122 at 2.5; 27 at 2.5 |
| **Typical L17 (5)** | 124 | 117 | **117 at 0** |
| **2zx44bbq L75 (7)** | 419 | 378 | **378 at 0** |
| All 15 | 1,783 | 1,675 | 1,771 |
| Without the last two | 1,240 | 1,180 | 1,276 |

- **On 13 of the 15 it works**: 3% more trips than master together, and only L22 stays under it (by 2).
- **Not shown yet: 8ng66bk6 and 2zx44bbq as a whole.** They are still 37 and 64 trips under master, with most of their lines not tried. Step 0 tries them all.
- The steps must be small. In steps of 1 minute a round trip the 15 run 1,760, in steps of 2 minutes 1,745, against 1,771 in half minutes. Only the short lines need them: the five over 100 minutes lose 1 trip between them at a minute.

### The two it doesn't help
- **L17: the game settles it at a rate its trains can't keep.** Explained [M for the numbers, R for the cause in `settle.rs`]:
  - Its round trip is 75.3 minutes, and five departures come round in 74.4 (4.033 an hour needs 5.06 trains, it has 5). So each train just misses its turn and waits for the one after: one departure in six has no train. That is 27 of 32 run,
    exactly the count for the morning. The evening has the same rate and should lose about as many; that count shows 26 of 26, so its timetable already leaves them out.
  - "Never, at any extra minutes" in `T-8652.md` comes from the test, not the line: it scales the rate by the old round trip, so the line needs 5.06 trains at every step.
  - Cause: where a wait and a rate chase each other, the settle stops a count line up to 3% short of trains (`Swing`), because the longer round trip held the waits its trains need. The wait at the ends does that now, so step 2 stops it with trains
    to spare, as it does lines on a headway. That drops an exception. At the rate that fits, 3.98 an hour, I expect about 126 trips (master 124) [E].
  - The other 14 lines fit their trains. No count has looked at the rest of the saves; step 0 does, as a line of 5 trains that is 1% short loses one trip in six.
- **L22** is the same way round: 70.1 minutes then, 69.3 now, with 127 departures in the timetable against 129. It misses 3, and half a minute wins back 2 of the 4 it lost.
- **L75's round trip did get longer**: 31.5 minutes in the 12-31 build, with no waits at all, and 32.6 now. By my script the new rule makes its trains wait 1.1 minutes, which is the whole difference. So a wait appeared; no wait
  got a longer gap. Two things could do that, and step 0 tells them apart:
  1. Its trains come every 4.5 minutes, so they may wait about 3.5 at most. With master's gap (60 s or more) letting an express by takes too long, so they never wait and the express follows. With a 1 s gap it fits. Then the express
     gains and the local loses, and 419 was real.
  2. On master its trains run through an express that left ahead of them, which T-8652 mends (`T-8652.md`, mend 3). Then 419 was never real.
  If it is the first, landing 2 is the likely cure (a wait only where it is worth it; my script has 1.1 down to 0.9, so not all of it), and L75 comes back to me with the express's gain beside its loss.

## Which lines
Every line set by number of trains that runs both ways, **also where it shares a junction with another line**. Left out as now: loops, one-way lines, daily timetables, and lines whose parts of the day mix.
- Typical L10, L22 and L27 share a junction [M, `T-8652.md`]. Without these lines the typical save gains nothing.
- They were left out because a search began from the wait stored before, so the same network could end in two ways. Step 3 clears it first.

## Steps
**Landing 1 (T-8652 and T-8704 together; neither lands alone).** Start from branch `tw/keep-t8652`, after T-8651 is on master.
0. **Count first, no new rule built.** Extend `scratch/t8651/tmp_room.rs` to every count line of the five saves that misses a trip or runs fewer than on master: the steps of step 4, **with the rate at trains / (round trip + wait)**, not scaled from the old rate. Print each slot's rate times round trip against
   its trains, as settled. Print each slot's round trip and wait on master, and with both (T-8651 alone moves no line of the 15). For L75, print
   on master each local that doesn't wait: is the express still to come (cause 1) or has it left (cause 2)? About 10 minutes of run [E]. **Go on if each save's total is at least master's, leaving out trips master only ran by running through
   an express, and L17's and L75's kinds are explained.** Else stop; I decide with the table.
1. The stored wait becomes gaps on a headway row or seconds on a count row (`line_end_k`, one enum). `gaps_s` gives seconds for both. `round_trip_at` adds the seconds; `N / (N - k)` goes. `trip_parts` and `busy_trains` count whole trains only
   for gaps.
2. `settle.rs`: a count line whose rate and round trip circle is settled with trains to spare, as headway lines are.
3. `owe_end_k` clears a count line's wait before the edit settles. Then the search starts from nothing every time.
4. `count_end_wait_k` becomes the rule: try 0, then half a minute more a round trip each time (a 200th of the round trip where that is longer), up to a tenth of it, half at each end, or all at one end if only that end has late trains. Keep the try with the most trips (planned less late, `missed_gaps`). Stop when no
   train is late, when the planned trips alone are no more than the best, or after 20 tries. `TRAINS_PER_END_GAP` and the merge test in `count_own_end_slot` go.
5. New level file, `END_GAPS_LEVEL` to it: a save below it searches every line once on load. Old gaps on count rows are dropped.
6. Docs "Round trips on the trains' own waits", "The floor", the settle's circling lines; wiki `slower-trains.md`; one changelog item.

**Landing 2: T-8699 part 1** (`T-8699-plan.md`): a slow train waits only for a wait at most 5 times what it saves. By my script it takes trains that come in late on count lines from 3,297 to 2,235 of 42,004, before any wait at the ends, and
their rate up 0.7%. It goes second so each change is judged alone. Land it if no save runs fewer trips than after landing 1.

**Landing 3: T-8699 part 2**, the longest wait a player sets, Anita's yes 01-01: `T-8699-plan2.md`. It only lowers a limit, and the wait at the ends follows by itself.

**After:** T-8692 (an express pays the average delay twice; its plan stands). T-8671 (waits added up over a trip) should be counted again then. T-8302 is done by landing 1: close it.

## How it is judged
- Trips that really run on a weekday against master, five saves, `tmp_count2.rs` and `cmp_trips.py`. Never the share missed.
- Landing 1: every save at or above master, Korea at least 4,600, Line 9 at least 120 (master 92). No line over 2% and 2 trips under master, apart from ones named with a cause.
- A search judges with the others held still, and then the lines settle again. If the trips that really run come out over 1% under what the search found on a save, stop and report.

## What the player will see
Slow lines set by number of trains skip fewer trips. Many stand some seconds to a few minutes longer at the ends. The line's panel already has the row for it, "Waiting at the ends for faster trains". Old saves get it when they load. Seoul Line 9 and lines
like it run far more often. Trains leave right behind the express (T-8652). No new control, no new string.

- **Adding a train** can still, now and then, not add a trip, as the trains then meet other expresses. The jump at 10 and 20 trains is gone.
- Track rule rows: 0 added, 0 removed. Goals: none less true.
- Derived state: the stored wait, as now: searched once per edit that touches the line or its neighbors, saved, put back by undo.
- **Edit time:** where no train is late, one try, as now. Else up to 20 tries over that line's own trains, no world scan and no profile built. A line with a wait also settles and is timed once more, as today. Previews and undo search
  nothing. `edit-work.mjs` on typical, then big, decides: over 3% more work on either comes back to me.

## Readers of the stored wait
`gaps_s`: `end_stand`, `trip_len_var` (service.rs), `whole_stand` (timing.rs), gap_pass.rs:553. `end_stand`: boarding/day.rs:469, spacing.rs:241. `trip_parts`: `busy_trains`, read by wasm/service.rs:511. `end_k_of` or `line_end_k`: net/service.rs, net/append.rs,
net/edit.rs:727, net/store.rs, save/blocks/late.rs:513-527, world/history.rs:1220 and 1242, world/load.rs:770, timing.rs (`cluster_key`, `has_end_wait`, `floor`). One owner: `Network::line_end_k`. A row switched between count and headway must drop the old one; check that the edit's own search does.

## Deletes
`TRAINS_PER_END_GAP`; the `N / (N - k)` round trip; the merge test in `count_own_end_slot`; the settle's own side for count lines; what T-8652 already deletes (`LATE_LEAD_S`, the late block in `passing_waits`, `Outcome::behind`).

## Tests
- `end_gaps_take_at_most_a_tenth_of_the_trains` becomes "a line never runs fewer trips than with no wait", same pairs, every timing. Step 0 also runs the pairs: 3/6, 9/6, 12/7 and 3/3 run fewer trips
  with T-8652 than on master (47.5, 150.8, 196.0, 47.6), and nobody has tried the wait on them. One still under master comes back to me.
- `late_locals_at_a_merge_leave_right_behind`: at least T-8652's 145 trips.
- New case inside one of those: a line whose rate and wait circle has the trains for its rate (L17's shape; if 2 tries don't make one, say what is needed).
- **Changed expectations, approved here:** `t7192_count_pairs_wait_both_ways_at_every_phase` drops its `[1, 1]` gaps and "no local lost" on count pairs; `t7192_end_k_survives_a_reload` and `t7200_line_rows_carry_each_ends_wait` expect seconds. List each,
  old and new. "No express runs through a local" stays everywhere.
- No stored wait is over a tenth of its line's round trip (one line in the first test).
- The same edit made twice, and undone and made again, gives the same wait.
- Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, `held-saves.mjs --landing`, `edit-work.mjs <tree> --saves typical` then `big`, the five-save count, and one game run on Korea at Line 9 at 08:00 (no train drawn over another).

## Production files
trainworld/sim/src/track/timing.rs#count_end_wait_k#search_end_k#has_end_wait#cluster_key#passing_waits#stations_of#floor
trainworld/sim/src/track/overtake.rs#*
trainworld/sim/src/track/service.rs#gaps_s#trip_parts#end_gap#busy_trains#round_trip_at#count_own_end_slot
trainworld/sim/src/track/world/settle.rs#Swing#hold_circles
trainworld/sim/src/track/world/load.rs#owe_end_k#retime_with
trainworld/sim/src/track/world/history.rs
trainworld/sim/src/track/net.rs
trainworld/sim/src/track/net/service.rs
trainworld/sim/src/track/net/append.rs
trainworld/sim/src/track/net/edit.rs
trainworld/sim/src/track/net/store.rs
trainworld/sim/src/track/save.rs#END_GAPS_LEVEL
trainworld/sim/src/track/save/decode.rs
trainworld/sim/src/track/save/blocks/late.rs
trainworld/sim/save-levels/T-8704.level (new)
trainworld/sim/src/track/timing/tests.rs
trainworld/sim/src/track/overtake/tests.rs
trainworld/sim/src/track/wasm/t1071_tests.rs
trainworld/sim/src/track/wasm/scope_tests.rs
trainworld/docs/track-and-service.md
trainworld/wiki/slower-trains.md
trainworld/changelog/next.json

## Estimate
Step 0 half an hour. Landing 1 four to five hours of an Opus builder, best t8651's own, who has the code and the counts; T-8652's part is built and reviewed. Opus because a wrong wait is quiet. Landing 2 about 90 minutes, landing 3 about two hours. All three are for the next update.

## For Anita
What changes from what she agreed: on 12-20 whole gaps between trains, on 12-19 not on lines that share a junction. Draft:

> Slow trains that let expresses pass sometimes come in too late for their next trip, and then that trip doesn't run. May every train of such a line wait a little longer at the ends, only where the line then runs more trips a day, and never more than a tenth of its round trip? It is for lines set by number of
> trains, also ones that share a junction. Example from a player's save: a line with 3 trains and a 95 minute round trip runs 59 trips a day in 0.6. With this and 5 minutes more it runs 64. On most lines it is half a minute to 5 minutes. You said yes to whole gaps
> between trains before, but on a line with 3 trains that parks one of them.

**Not asked for:** nothing else. Tell her with it: the cap is a tenth, and it costs none of the gain on the lines tried.

VERDICT: simplest
