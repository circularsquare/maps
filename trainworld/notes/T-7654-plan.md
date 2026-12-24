# T-7654 plan: a line set by number of trains runs its own headway at a junction too

Cause: notes/T-7654.md. Nothing was built for this plan. It was counted on a prototype in a tree of its own, on master 98fd4c9dc or later (T-7631 included). **It removes a rule Anita made (T-2973, 2026-11-10), and she agreed on 12-24: "yes fine to drop one headway".** Scripts and results: `artifacts/trainworld/scratch/t7654/`.

## Rule

**A line set by number of trains runs the headway that its trains and its round trip give, at a junction as anywhere else.**

Exceptions: none.

Today lines set by count that meet at a junction, and whose headways are within 3%, are all held to the longest one. That goes. Two lines still take even turns at a junction when the player gives both the same headway (T-2960, T-2972). That stays as it is.

## Why delete it, and not mend the 3% test

The task asked for a 3% test on headways without waits. I built that too, in three forms. It cures the flip, but none of the forms is worth keeping.

| what decides the pair | what they are held to | result |
|---|---|---|
| headways with waits (today) | the longest, 0.2% over it | works for about 1 pair in 80 that meet, and an unrelated line moves by minutes |
| headways without waits | the longest **with** waits | two lines alike without waits can differ a lot with them. A line loses up to 67% of its trains (Osaka), 57% (London). 44 and 45 trains an hour gone, summed over the periods |
| headways without waits | the longest without waits, 1 to 3% over it | nothing feeds back. But most lines at a busy junction wait longer than that, so they can't keep to it: with 2%, 126 of 201 on Osaka and 216 of 304 on London |
| none (this plan) | its own | the fewest moves after an edit, no trains lost, nothing to save |

(These forms were counted just before T-7631 landed. Everything below that compares today with this plan was counted after it.)

"In step" needs both lines able to run the same headway, and that depends on the waits. So a test without waits pairs lines that can't keep step, and a test with waits feeds back into itself.

**What it does today**, weekdays, all periods, on 11 networks with junctions like this:

| save | pairs set by count that meet at a junction | given one headway | really run it |
|---|---|---|---|
| Typical | 56 | 4 | 0 |
| Vienna | 115 | 2 | 2 |
| Amsterdam | 14 | 5 | 0 |
| Belgrade | 9 | 0 | 0 |
| 13 cities | 45 | 3 | 2 |
| North America (na383) | 90 | 3 | 3 |
| Asia, Xuzhou | 64 | 0 | 3 |
| Asia, day 633 | 54 | 1 | 1 |
| Arab Homeland | 555 | 14 | 10 |
| Osaka | 1,138 | 39 | 16 |
| London | 2,720 | 108 | 23 |
| **together** | **4,860** | **179** | **60 (1.2%)** |

("Really run it" counts equal rates where at least one of the two is held, so it can include a pair held by another line, as on Xuzhou.) Four more saves have none: two of New York, Sao Paulo and Hong Kong.

## The five questions

### 1. The count

Today's rule against this plan, each save opened and settled both ways.

| save (lines) | held now, and at that headway | pairs let go | lines whose round trip moves by 6 s, 1 min, 3 min | most | trains an hour at the peak | one line's trains |
|---|---|---|---|---|---|---|
| Typical (45) | 8, 2 | 4 | 0, 0, 0 | 0.0 min | 374, no change | 0 to +0.4% |
| Vienna (40) | 13, 11 | 9 | 17, 0, 0 | 0.6 | 308, +6.4 | -0.6 to +28.5% |
| Amsterdam (23) | 16, 0 | 8 | 0, 0, 0 | 0.0 | 116, no change | none |
| Belgrade (23) | 2, 0 | 0 | 0, 0, 0 | 0.0 | 58, no change | none |
| 13 cities (165) | 11, 9 | 5 | 5, 3, 0 | 1.6 | 1,525, +1.5 | -6.1 to +10.8% |
| North America (131) | 6, 6 | 3 | 0, 0, 0 | 0.0 | 864, +0.3 | 0 to +2.7% |
| Asia, Xuzhou (204) | 3, 3 | 0 | 3, 0, 0 | 0.5 | 1,806, +0.4 | -0.1 to +9.7% |
| Asia, day 633 (234) | 5, 5 | 1 | 0, 0, 0 | 0.0 | 2,120, no change | 0 to +0.8% |
| Arab Homeland (322) | 105, 90 | 69 | 40, 9, 3 | 40.5 | 1,849, +1.5 | -4.5 to +87% |
| Osaka (166) | 188, 95 | 190 | 46, 9, 3 | 6.5 | 1,151, +1.7 | -3.6 to +4.9% |
| London (167) | 329, 161 | 424 | 98, 12, 1 | 3.0 | 610, +2.5 | -1.7 to +8.6% |

"Held" counts a line once for each period of the day. "Pairs let go" are lines held to one headway, also where only a third line joins them. No pair comes in. No save loses trains in all: summed over the periods, London gains 6.6 trains an hour and loses 0.7. Arab Homeland's 40.5 minutes and +87% come from a stale headway in that save (T-7652), and part of its moves from the settle running where it didn't before.

Weekends: four saves have weekends of their own (Typical, Xuzhou, day 633, New York day 489). 8, 0, 4 and 0 periods of lines are held there. No weekend round trip moves by 6 seconds or more.

### 2. What "without waits" is

It is `Run::free` for both directions plus the two turnarounds (`round_trip_of`, `close_stands`): running time at the track's and the train's speeds, the scheduled stop at each station, and reversing on the way. It already exists. It equals the round trip minus its waits to within 0.1% on every line set by count in 13 saves. It differs only for some lines set by headway, by the time they stand waiting for their departure.

It leaves out:
- waits to be passed, and time lost behind a slower train
- waits at junctions, crossings, single track, platforms and the last station
- the whole headway some lines wait at an end (`line_end_k`)

None of these can feed back, because it reads only the line's own route, stops, trains and turnaround. Another line's trains don't come into it.

With this plan no 3% is left to give a meaning. What goes and what stays:
- **`PACE_HOLD` goes**, with `PACE_SHARE`, `PACE_SLACK` and the notes it needs (`pace_in`, `pace_in_rest`).
- **The repeat rounds go** (`PACE_ROUNDS`). One settle, not up to four.
- **The `settle_kept` answers stay.** They are for a line that circles between two train counts (T-4239), which has nothing to do with junctions.

### 3. Loading

There is nothing left to work out or save. **T-7652 closes unbuilt**: its stale headways (Arab Homeland, line 87, evening: 0.8 trains an hour where its trains make 1.5) come right on opening.

- **A save made by this version** opens as it was saved: no settle rounds and no line moved, on every save but day 633 and Xuzhou, which do the same on master.
- **London (T-3233, T-3388).** T-3233 saved the headways because working them out again took 42.8 s. With nothing to work out, a London saved by this version opens with 0 settle rounds. T-3388's hold was there to stop 130 lines at one junction from holding each other back and forth. With no holding there is no back and forth: an edit there takes about half as long (below).
- **A save made by an older version** settles once on opening, because its held lines get their trains back. My script, WASM only:

| save | today | first opening after this | lines moved by 1 min, 3 min |
|---|---|---|---|
| Typical | 0.4 s | 0.4 s | 0, 0 |
| North America | 0.8 s | 0.8 s | 0, 0 |
| 13 cities | 0.9 s | 0.8 s | 3, 0 |
| Osaka | 1.7 s | 3.5 s | 5, 0 |
| Arab Homeland | 2.1 s | 6.5 s | 9, 3 |
| London | 2.1 s | 5.6 s | 7, 1 |

It happens once, when an old save converts, which Performance 2 leaves out.

**One gap to close:** an old save's **weekend** rates don't come right by themselves. They are up to 1.6% low, close enough to pass `stale_weekend_lines`, so they stay until an edit (day 633, line 113: 1.935 trains an hour where 1.966 fits). See change 3.

### 4. Taking a train out again

One train added on a line, then taken out. "Off" is a line 1 minute or more from where it started. 40 edits each on the first five saves and 20 on the last three (Vienna and Amsterdam have 27 and 23 such lines).

| save | edits that move another line by 1 min | off after taking it out | most off | time an edit |
|---|---|---|---|---|
| Typical | 3 -> 3 | 3 -> 0 | 2.97 -> 0.15 min | 151 -> 157 ms |
| Vienna | 2 -> 2 | 0 -> 0 | 0.97 -> 0.03 | 396 -> 324 |
| Amsterdam | 7 -> 7 | 0 -> 0 | 0.03 -> 0.00 | 27 -> 28 |
| 13 cities | 2 -> 2 | 0 -> 0 | 0.07 -> 0.00 | 434 -> 438 |
| North America | 0 -> 0 | 0 -> 0 | 0.00 -> 0.00 | 358 -> 363 |
| Osaka | 4 -> 1 | 4 -> 0 | 5.30 -> 0.46 | 1,057 -> 315 |
| London | 7 -> 2 | 4 -> 1 | 2.02 -> 1.22 | 1,419 -> 747 |
| Arab Homeland (`player-big`) | 6 -> 2 | 6 -> 1 | 3.68 -> 1.39 | 2,768 -> 2,947 |

(The times come from one run each with another job beside it. Osaka's and London's are big enough to believe, the others are noise.)

So yes, but for the settle's own second answer. That is what is left on London and Arab Homeland, and it isn't part of this task.

**Typical's line 27 no longer flips on master.** Seven of 50 edits moved it by 3.4 minutes when I counted before T-7631 landed. With T-7631 none do. The fault itself is still there on Osaka, London and Arab Homeland.

### 5. Where the rule is written down

No row of docs/track-rules.md, no wiki page and no text in the game mentions it. It is in docs/track-and-service.md ("In step at a merge"), docs/architecture.md (`LPC1`) and DECISIONS.md line 275 (T-3388).

Old (track-and-service.md, first sentence and last): "lines set by count that meet at a merge (directly or through other merges) and whose headways (round trip over trains) are within 3% of the longest of them all run that longest one [...] So two branches of different lengths take even turns at the merge all day, for at most 3% fewer trains an hour on the faster."

New, for the whole paragraph: "**Lines set by count at a merge** (T-7654): each runs the headway its trains and round trip give, as anywhere else. Two branches with nearly the same headway drift in and out of even turns over the day. Give both the same headway to keep them even (6.3 'Departures')."

DECISIONS.md, new line: "T-7654: lines set by count are no longer held to one headway at a merge (T-2973, T-3388's hold). It held 60 of 4,860 pairs that meet, and moved other lines by minutes after an edit."

"At most 3% fewer trains" isn't true today either. On Vienna, saved and opened by this version, line 18 runs 11.8 trains an hour where its trains make 15.4: the wait that made its headway long went away once it was held.

## What a player sees

- **Two branches set by count with nearly the same headway drift** in and out of even turns, as every pair more than 3% apart does already. In the kept saves that is 60 pairs, mostly on Osaka, London and Arab Homeland. Examples: North America's Line 1 with Line 1b (every 9.1 min, own 9.1 and 9.0) and with Line 1c (every 11.3, own 11.3 and 11.0), and Arab Homeland's Line 2 with Line 4 (20.1, own 20.1 and 19.9). In T-2974's test junction the gap between trains went from 1.6 to 1 in the morning to 30 to 1 in the late afternoon.
- **The held lines run a few more trains.** Most on Vienna, 6 an hour in all at the peak.
- **An edit moves fewer other lines, and big networks answer sooner.**

For Anita, in one sentence: *two branches set by number of trains no longer hold to the same headway when they are within 3%; to keep them taking even turns you give both the same headway.*

If she says no, today's rule stays and T-7652 is built as planned. I don't recommend a half-way form: the table at the top is why.

## Changes

1. **The settle** (world/settle.rs). `pace_merges`, `pacing_done`, `PaceIn`, `NO_SET` and the four `PACE_` constants go. `settle_unpaced` stays as the settle's one pass, under a name without "unpaced"; `settle_train_counts` calls it once, and load.rs 649 calls it too. `rebuild_service` always goes through `settle_train_counts`: the branch for saved pacing goes. The loop goes from `settle_weekend_with` too. `note_weekend_pace` keeps only its other job, setting the weekend rates of daily timetables (`set_daily_weekend`, T-7462), under a name that says so.
2. **The fields** `line_pace`, `line_pace_rest`, `DayFleet::pace`, `pace_from_save`, `pace_in`, `pace_in_rest`, and the pace in the undo records (`LineRates`, `RunSnap`). `running_paced` loses its pace and folds into `running_place`. `spare_paced` folds into `spare_with`: a line set by count has no spare time to stand.
3. **Saves.** `LPC1` is no longer written. Its reader skips it. The third number of each `LWP1` entry and of the midday and afternoon block (early.rs, near 1179) is written as 0 and not read, so the format and the save level stay. For the gap in question 3: a line with a nonzero weekend pace in a save goes into a list on `Network` that the load takes once and adds to `stale` in `rebuild_service`, as `end_k_old` works now. A line not listed in `LWP1` has its weekday pace on weekends, so `read_lpc1` fills the list and `read_lwp1` corrects it.
4. **Docs and changelog**, below.

About 620 lines go, 180 of them tests (from line ranges, so to within a tenth or so). About 20 come in.

### Every reader

Searched `line_pace`, `pace_in`, `pace_merges`, `pace_from_save`, `PaceIn`, `PACE_`, `running_paced`, `LPC1` and `.pace` in sim, app, checks and tools. All are in the files below. Nothing in TypeScript reads any of it: the page gets rates and departures. `PACE_STEP_M` (bus.rs) and `paces` (load.rs 891-920) are something else and stay.

### Tests

- spacing.rs: `count_lines_at_a_merge_run_in_step` and `weekend_lines_at_a_merge_are_paced_from_their_weekend_headways` go. `trains_take_even_turns_at_a_merge` stays: it covers lines given one headway.
- wasm/scope_tests.rs: `t7462_weekend_pacing_holds_after_a_load` keeps the part about a daily timetable's weekend rate after a load and gets a name for it. `t7314b_weekend_elsewhere_stays` and `t7314_settle_leaves_other_lines_alone` lose their pace fields and the "in step" premises. They still compare rates, phases and trains to the bit.
- slot_tests.rs: the pace line goes.
- New, 1: a hand-written `LPC1` and `LWP1` read back into the list of change 3, and the load then settles that line's weekend rate to its trains over its round trip. Its comment cites "Lines set by count at a merge" in track-and-service.md.

## Edit time

Less work. An edit settles once, not up to four times, and no longer collects the lines at every junction it reaches. Times in question 4. Nothing is added per line, stop or preview.

## Derived state

Removes two tables worked out from other state (`line_pace`, `pace_in`), their weekend copies and one save block. Adds none: the list in change 3 is read once by the load that fills it.

## Goals

- T-7654 carries no goal. Performance 2 (opening within 20% of 0.4.7) gets nearer on big saves after the first opening, and isn't met by this alone.
- No goal gets further away. None names even turns at junctions. No refusal or rollback is added.

## Production files

trainworld/sim/src/track/world/settle.rs
trainworld/sim/src/track/world/load.rs
trainworld/sim/src/track/world/history.rs
trainworld/sim/src/track/world.rs
trainworld/sim/src/track/net.rs
trainworld/sim/src/track/net/service.rs
trainworld/sim/src/track/net/store.rs
trainworld/sim/src/track/service.rs
trainworld/sim/src/track/service/lattice.rs
trainworld/sim/src/track/move_train.rs
trainworld/sim/src/track/save.rs
trainworld/sim/src/track/save/blocks/early.rs
trainworld/sim/src/track/save/blocks/mid.rs
trainworld/sim/src/track/save/blocks/late.rs
trainworld/sim/src/track/spacing.rs
trainworld/sim/src/track/slot_tests.rs
trainworld/sim/src/track/wasm/scope_tests.rs
trainworld/docs/track-and-service.md
trainworld/docs/architecture.md
trainworld/DECISIONS.md

(service.rs: `count_own_end_slot` loses its pace condition. It changes nothing, since the next one already rules out every line that shares a junction. move_train.rs: one comment.)

Changelog, area `scheduling`, for Anita to reword: "Lines set by number of trains keep their own headway at a junction. Give two lines the same headway to keep them taking even turns."

## Budget

Row **Trip figures, sim**. In the tree: `agent_cargo.py test --full`, once at the end (it changes train counts and capacity). `held-saves.mjs` once, since the load path changes. No other game check and no benchmark. Since it makes edits quicker, `node trainworld/checks/edit-work.mjs <tree>` once, on the typical and the big save. The orchestrator's one figure diff at landing is on the typical save. It should show next to nothing: 2 of its lines are really held, off the peak, and get 0.4% more trains.

## Proof

Build the tree's WASM, then run the same script on master's app folder and on the tree's:

`node C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7654/prove.mjs <app folder> <edits> <saves>`

with 40 edits on `player-typical`, `ref-vienna-converted`, `ref-amsterdam-converted` and `ref-na383-converted`, and 20 on `player-big` and `t6398-osa` (all in `artifacts/trainworld/perfbench/saves/`) and on London (`trainworld/data/packs/real/lon.save`). It takes about 10 minutes a side on one core. `worker_allowlist.py` allows it with the full path.

Done when, against master in the same run:

1. Typical, Osaka: 0 edits are 1 minute or more off after taking the train out (master 3 and 4). London and the big save: fewer than master (4 and 6), and expected 1 each.
2. On every save, no more edits move another line by 1 minute than on master.
3. Opened, saved and opened again: longest move 0.00 s on all seven.
4. Trains an hour at the peak: none of the seven runs fewer than master, to within 0.01. Expected Vienna +6.3, Osaka +1.7, London +2.4, the big save +1.5.
5. `edit-work.mjs`: no edit does more work than on master, on the typical and the big save. (The script's own seconds are for reading, not a pass mark.)
6. `held-saves.mjs` passes as on master, and on day 633 line 113's weekend rate is its trains over its round trip after opening (a temporary print, taken out again).
7. `grep -rn "pace_merges\|line_pace\|pace_in\|PACE_HOLD" trainworld/sim/src` finds nothing.
8. The full Rust suite passes.

**Stop and report** if 1 or 3 fails: that would mean something else feeds back, and it shouldn't be patched here.

## What gets worse

- Even turns at the 60 pairs above, unless the player gives them one headway.
- An old save's first opening: 1.8 s more on Osaka, 3.5 to 4.5 s more on London and Arab Homeland, once. A few of their round trips move by 1 to 3 minutes then, so the first opening may calculate trips again.
- A save from this version opened in an older game works its headways out again. It opens.

## Not checked

- The game itself. Every figure is from the track model run in node, so no riders: whether uneven turns cost those 60 pairs riders isn't counted.
- The shipped London pack has no save level in its file and settles in full in my script on both sides (about 49 s). I didn't check how the page opens it.
- Pairs are counted where two lines meet at a junction themselves. Lines held together only through a third one are in the "held" counts of question 1, not in the pair table.
