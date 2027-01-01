# T-8684 plan: a well-timed change shortens the wait

Plan, 2027-01-01, revised after T-8684-check.md. [M] = counted today, [R] = read in the code, [E] = estimate, not measured. Builds after T-8680, same update as T-8695.
**Worth building, as this small first version.** Step 1 measures the cost before anything else is built.
## Rule
**When a player has set the times of both lines, a change between them at one platform or island counts its real average wait, if that is shorter than half the gap. Otherwise it counts half the gap, as today.**
New row M212 in `docs/demand-rules.md`, after M118.
## When it counts
- **Place**: rail and tram lines at one stop node, or at two edges of one island (`demand_islands`). Other platforms, street walks, buses, boats and cable cars stay as today.
- **Set** means the line is on Exact, or its row has an Offset in every weekday hour it runs in that demand period. Where the game times a fast line behind a slower one, the Offset is stored on the slower one only, so ask that one (`nudge.rs` `anchor`).
- **Both lines** [R]: the game never moves a set line, but places any other line again when the player edits that line (`spacing::place`), so a meeting with one would go at the next edit.
- **Wait**: every weekday arrival in the demand period, from the full timetable, to the first train leaving at least 30 s later, past the period's end or midnight if need be. Each wait counts at least 1 minute, so a 10 second meeting is never perfect. The mean is rounded to half a minute.
  Not `stop_pats`: it keeps one pattern from the middle of the period, which is wrong where the headway changes inside it. Demand's day is a weekday everywhere, so weekends don't count here either.
- It counts if it saves at least half a minute. **Just missed never costs more than half the gap**: on existing saves 17% (typical), 27% (big) and 29% (28 community saves) of changes wait 2+ minutes longer than half the gap by luck [M].
- The 2 minutes a change costs (0 on an island), waiting rooms, waits for a train with room, and the bars on riding back (M105 to M107, M114 to M116) still apply.
## Which headways can gain
Trains drift against each other by the step the two gaps share. Best case, waiting after the arrival (arithmetic):

| Arriving, leaving every | Shared step | Half the gap | Best wait | Saves |
|---|---|---|---|---|
| 20, 20 | 20 | 10 | 1 | 9 |
| 12, 12 | 12 | 6 | 1 | 5 |
| 8, 8 | 8 | 4 | 1 | 3 |
| 10, 20 | 10 | 10 | 6 | 4 |
| 12, 8 | 4 | 4 | 3 | 1 |
| 8, 12 | 4 | 6 | 5 | 1 |
| 12, 15 | 3 | 7.5 | 7 | 0.5 |

So 8 or 12 on both lines gains well, 8 with 12 hardly. Headways set by a train count (say 8:07) drift all day and gain nothing. The wiki says: give both lines the same headway.
## How
1. **One function** (`span/meets.rs`, new) works out the rows from the trains as they run now: for two lines at such a place with at least one set, the arriving stop, leaving stop, and per period the wait riders count and whether both are set.
   The schedule window asks it live for its station and period; `shared_meets` asks it for everything and sends demand the rows that count. Nothing is updated in place. Only the rows last sent are kept, as `Sent` in gaps.rs, to see whether trips must calculate again.
   **Not as `Sent::moved` does it**: that looks only at stretches already sent, so a meeting that starts to count would go unnoticed. Here the edited lines' rows now are compared with those sent, missing ones included, inside `dirty_demand_lines` and `gaps_moved`, so their callers don't change.
2. **Search** (`kernel/search.rs`): `offer_line` gets r at `d` (ride plus `rn_left`, the wait for a train with room). For each row into r from arriving stop a, unless a is settled or `self.bars(r, ban(a))` holds, it makes a change node that accepts only r, with a as its one feeder:
   cost `d + st_wait * wait + change_at(change_f)`, which is `one_cost` with the row's wait for half the gap, pushed at that minus `island_margin`. `settle_change` then adds only the platform walk and takes the island's 2 minutes off; it knows no bars and no waiting room.
   These nodes stay out of `cn_of`, or later lines would join them. Make one only where it beats a's cost so far. Within one search a rider's cost can only fall. Crowding from new riders can still slow others, as with any gain.
3. These nodes carry their own wait, as `Shares::wait` takes a lone departure for half its gap [R]. Trip panel and travel time map then agree.
4. Rows name route nodes (a line's stop in one direction) of the whole network; a cluster keeps those with both ends inside, and an Exact line packed as two one-way lines (`backRun`) has its way back's stops renumbered. Cache key, `viewDiff` (demandView.ts), same-period test, `SkimKey` and `mem.rs` carry them, as `gaps`.
## After a set timing: what breaks it, and does the player hear
| The player then | What happens [R] |
|---|---|
| Changes the headway of a line with an Offset | The Offset stays and the first train keeps its time, but later ones shift: the meeting holds only as far as the new gaps share a step |
| Edits the other line, set too | Its departures stay. New stops or faster track move its times at the meeting |
| Edits the other line, not set | It is placed again. Nothing is lost, as the meeting didn't count yet |
| Puts an Offset back to 0, or Exact back to Simple | That line is no longer set |
| Changes another line | A slower train's waits for faster ones can shift by seconds to minutes |

The figure falls back to half the gap, never worse. **No alert**, but the schedule window's row stays and shows the new wait, so 1 min reads 10 min at once. An alert is on the later list.
## What a player does
- **Exact on both lines** is the good way: each direction has its own trains, so both can meet. With T-8695 that is one move per direction. Without it, about 50 a direction at 20 minutes.
- **Offset on both lines** (Simple): Offset moves both directions, so usually one meets well. The line that should stay put needs one too, 15 s (Shift-click) is enough, since 0 gives the row back to the game. Lines timed with each other move together, so there Offset can't change their meeting (T-8676's case).
- Or one of each. A longer stop also works, but riders staying aboard pay it (T-8680).
## What a player sees
Under the station picker in the schedule window, after "Average wait with {lines}: {wait}", for the period the line is in now:
- `schedulePanel.waitChange`: "Average wait changing from {lines}: {wait}". Every line there when both are set, met or not.
- `schedulePanel.waitChangeDir`: "Average wait {direction} changing from {lines}: {wait}"
- `schedulePanel.waitChangeSet`: "Set times on {lines} too to cut the wait when changing from it to {wait}". Only this line is set, and it would count.
- `tripText.rideTipTimed`, Trip panel hover: as `rideTip`, with "(the trains are timed to meet)" for "(half the time between the useful trains)". `Leg` gets a flag for it, no line name.
Changelog: "Timing two lines to meet now shortens the wait for riders changing between them." Wiki, `waiting-and-changing.md`: "**Timed changes.**" with the rule, same headways, 30 seconds and 1 minute.
## Gain and limits
- T-8676's network, 20 minute gaps: counted wait 10.4 to 1.0, so the trip is 9.4 min shorter. Trips gained [E]: well below the +18,800 a day (on 63,250) that halving every gap gave.
- **Trip calculation** at most 5% longer, **memory** a few MB. Rows by luck saving 2+ minutes, if every line were set [M]: 1 to 2% of rail route nodes on the big save, 6 to 8% on the densest community saves. Each winning row also makes a change node, so the time is measured, not guessed.
- **Edits** [E]: 2 to 6 ms, as T-4514's scan, only with set lines.
## Shared with T-8695 (move all trains of one direction in Exact)
Its edit must list its line as changed, as `move_train` does, so the rows are compared and trips calculate, and both change `SchedulePanel.tsx`: the wait row should follow while trains are moved. Order: steps 1 and 2 here, T-8695, step 3.
## Tests
- `kernel/tests.rs`: a row lowers A to C by the saved wait; wait for room, a waiting room and the 2 minutes are added, the 2 minutes not on an island; the ride back stays barred; loads add up; brute force over all routes on a small network.
- `meets`: the table above, 29 s and 31 s, a headway change inside a period, past midnight, Offset on the slower line of a pair, one line set (row, not counted), none set (no rows), an Offset that starts a meeting makes trips calculate. One game run on T-8676's network, tests and `edit-work.mjs` as usual.
## Old saves and done when
No save change. Saves without two set lines keep their figures to the bit. Done when T-8676's case, both lines on Exact and trains moved to meet, counts 1.0 to 1.5 min and carries more trips, and window, Trip panel and search give the same wait.
## Steps (about 270 minutes)
1. Search with made-up rows, every line taken as set, rows from 0.5 min: search work on the big save and on community save 8ng66bk6. 110 minutes. **Over 5% on either:** count only from 2 minutes saved, in `meets.rs`, and measure again. Still over: stop and report.
2. `meets.rs`, plumbing, docs, wiki: 100 minutes. 3. Window rows and hover: 60 minutes.
**Later, not now:** other platforms and street walks; an alert when a set meeting breaks; a mark in the timetable chart; a button that sets the other line for you.

## Production files
trainworld/sim/src/track/span/meets.rs
trainworld/sim/src/track/span.rs
trainworld/sim/src/track/nudge.rs
trainworld/sim/src/track/wasm/demand.rs
trainworld/sim/src/track/wasm/service.rs
trainworld/sim/src/track/wasm/snapshot.rs
trainworld/sim/src/demand/api/service.rs
trainworld/sim/src/demand/api/pass.rs
trainworld/sim/src/demand/network.rs
trainworld/sim/src/demand/mem.rs
trainworld/sim/src/demand/trip.rs
trainworld/sim/src/demand/kernel/search.rs
trainworld/app/src/workers/clockDemand.ts
trainworld/app/src/workers/clockQueries.ts
trainworld/app/src/workers/protocolEdits.ts
trainworld/app/src/workers/demandPack.ts
trainworld/app/src/workers/demandProtocol.ts
trainworld/app/src/workers/demandClusters.ts
trainworld/app/src/workers/demandWorkerNet.ts
trainworld/app/src/workers/demandWorkerTools.ts
trainworld/app/src/workers/demandCache.ts
trainworld/app/src/workers/demandView.ts
trainworld/app/src/workers/demandClientCores.ts
trainworld/app/src/workers/protocolDemand.ts
trainworld/app/src/game/trip.ts
trainworld/app/src/game/tripText.ts
trainworld/app/src/ui/inspector/SchedulePanel.tsx
trainworld/app/src/i18n/context.json
trainworld/app/src/i18n/messages/en.json
trainworld/docs/demand-rules.md
trainworld/docs/demand-runtime.md
trainworld/wiki/waiting-and-changing.md
trainworld/changelog/next.json
