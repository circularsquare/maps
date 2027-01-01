# T-8684 plan: a well-timed change shortens the wait

Plan, 2027-01-01, against master 376676587. [M] = counted today, [R] = read in the code, [E] = estimate, not measured. Builds after T-8680 (same files).
**Worth building, in two landings.** It looks able to meet both limits; the builder measures that first (step 1) and stops if it doesn't.
## Rule
**A change between two rail or tram lines counts its real average wait when a player set the timing and that is shorter than half the gap; otherwise half the gap, as today.**
New row M212 in `docs/demand-rules.md`, after M118.
## When it counts
- Both lines stop at the same station. Changes over a street walk, buses, boats and cable cars stay as they are.
- At least one of the two has times a player set: on Exact, an Offset, or a moved train. The game places other lines again at edits, so their meetings would come and go by luck.
- Worked out per direction of each line and per demand period (6-10, 10-16, 16-20, 20-24, 0-6), over every weekday arrival in it, moved trains included.
- **Catching it**: the train must leave at least the walk between the platforms (M108) plus 30 s after the arrival. Missed by a second means the next train. The counted wait is at least 1 minute, so a 10 second meeting is never perfect.
- It counts only if it saves 2 minutes or more on average. No rule on shared steps is needed: 20 onto 20 minutes can save up to 9, 10 onto 20 up to about 4, 12 onto 15 drifts to half the gap and drops out by itself.
- **Just missed never costs more than half the gap.** Charging it would hit timing nobody set. Changes [M], stations in the same place, by direction and period, with 1 minute to change:

| | Changes | 2+ min better than half the gap | 2+ min worse | Lines with times set |
|---|---|---|---|---|
| Typical save | 696 | 71 (mean 10 min better) | 116 | 0 of 49 |
| Big save | 3,586 | 819 (mean 10 min better) | 968 | 0 of 326 |
| 28 community saves | 32,363 | 8,468 | 9,452 | 0 of 2,508 |

  Real waits both ways would make 17 to 29% of changes worse by luck. With this rule all these saves keep every figure. Exact isn't published yet, which explains part of the zeros;
  I couldn't confirm the script sees an Offset (my try at setting one was refused), so the builder checks that first.
- The 2 minutes a change costs, islands, the walk, waiting rooms and the bars on riding back (M105 to M108, M114 to M116) still apply.
## How: one more option in the search, never a changed cost
1. **Track side** (`span/meets.rs`, new, beside `gaps.rs`): for stations where a line with set times stops, compare the real arrivals of one line with the real departures of the other (`stop_pats` already lists moved ones).
   Send rows: arriving stop, leaving stop, wait per period. The normal stop is already in the ride, so the wait runs to the departure minus that.
2. **Search** (`kernel/search.rs`, one destination at a time, backwards): once the ride from leaving stop r is known, each row into r offers its arriving stop `ride + wait + change cost + walk`. If that beats what it has, it goes through a change node that accepts only r.
   Change nodes exist today, so loads, transfers and the walk order need nothing new. An offer always costs at least the ride it comes from, so the order stays right.
3. `Shares::wait` takes one departure as half its gap [R]: these nodes carry their own wait, for the Trip panel and the travel time map.
4. Rows name route nodes of the whole network; each cluster keeps those with both ends inside. Cache key, same-period test, `SkimKey` and `mem.rs` carry them, as `gaps`.
- **An added option can only lower a rider's cost.** So no rider is lost to a new line or a broken meeting beyond going back to today's figure. That avoids what sank T-7838's four versions (plan4): they shared people out by how rare trains are.
## Limits
- **Trip calculation** [E]: one comparison per row per destination. If every lucky meeting on the big save counted, that is about 165 rows a period beside 12,396 rail route nodes: 1 to 2% more, against a limit of 5%. With only set lines it is 0 there today.
  Dense networks have more: 6 to 8% of route nodes on the two densest community saves (8ng66bk6, 4fmscrmc), if every line were set. So keep at most 3% of route nodes as rows a period, the biggest savings first.
- **Memory** [E]: 28 bytes a row and about 16 per destination where a meeting wins, a few MB at most on the big save. **Edits** [E]: 2 to 6 ms, as T-4514's scan, only where a line has times set.
## Edits and waits that move
A slower train's wait for a faster one can shift a meeting by seconds. Waits are sent to the half minute, and trips are calculated again only when one moves by 30 s or more, or starts or stops counting (`gaps_moved`, which uses 5 s). To stop flicker at the 2 minute line, a counted one stays until it saves under 1.5.
A meeting near the 30 s limit can still be lost to one edit: the line then returns to half the gap. That is a real missed connection, and the schedule window says so.
## What riders gain
T-8676's network, 20 minute gaps, Local to Express: counted wait 10.4 to 1.0, so Av R to Hoyt Street takes 9.4 minutes less.
- Trips [E]: halving both gaps to 10 min (5 min less at each wait) took the day from 63,250 to 82,091. A meeting both ways saves changers about the same and nobody else, so well below +18,800; one way, perhaps a third to a half of that. Step 1 gives the real number.
- A long stop makes the meeting work both ways, but riders staying on the Express pay it: 10 minutes there can eat the whole gain. Moving times is better than stopping long.
## What a player does
- **Simple**: Offset on one line until it meets the other. It moves both directions by the same time, so usually one direction meets well and the other only by luck. Lines timed with it move too: where that is the other line (T-8676), Offset can't help.
- **Exact**: trains move one at a time; 20 minute service is about 100 moves. So most players will use Offset, or a longer stop. **Worth its own task:** "Move all trains" in Exact, one direction at a time. Without it this helps few.
## What a player sees
Strings, all new, after the existing "Average wait with {lines}: {wait}" under the station picker in the schedule window:
- `schedulePanel.waitChange`: "Average wait changing from {lines}: {wait}"
- `schedulePanel.waitChangeDir`: "Average wait {direction} changing from {lines}: {wait}"
- `tripText.rideTipTimed` (hover on a ride in the Trip panel): as `rideTip`, with "(timed with {line})" in place of "(half the time between the useful trains)"
The row appears only when the meeting counts, which is how a player knows it worked. No mark in the chart in the first version.
Changelog: "Timing two lines to meet now shortens the wait for riders changing between them." Wiki, `waiting-and-changing.md`, a paragraph "**Timed changes.**" with the rule, the 30 seconds and the 1 minute.
## What could go wrong
- **Free gains**: switching a line to Exact makes its lucky meetings count (about 1 in 5 changes on the big save). The wait is real, so I accept it.
- The lie: riders on a timed change don't spread over other lines there, first boardings keep half the gap, and platform crowding still assumes riders arrive evenly.
## Tests
- `kernel/tests.rs`: two lines meeting at B; a row lowers A to C by exactly the saved wait; a row worse than half the gap changes nothing to the bit; brute force over all routes on a small network with rows; M114's ride back stays barred; loads add up.
- `span/meets`: 20 onto 20, 10 onto 20, 12 onto 15 (no row), a departure 29 s and 31 s after the walk, one moved train, an Offset, no line set (no rows). App: a cluster holding one end of a row drops it.
- One game run on T-8676's network, `agent_cargo.py test --full`, `edit-work.mjs` typical then big. No changed expected result foreseen.
## Old saves and done when
No save change, no level. Saves with no times set keep their figures to the bit; in the others no wait gets longer.
In T-8676's network the 11:10 stop counts 1.0 to 1.5 min and the just missed one 10.4; a meeting made by moving trains carries more trips than the untouched lines. Typical and big are unchanged, and with every lucky meeting let in, search work is at most 5% up on the big save and on 8ng66bk6.
## Steps (about 300 minutes)
1. Search with made-up rows, and the work count with all 819 lucky meetings on the big save: 120 minutes. **Over 5%: stop.** The smaller version is then rows for changes across one island platform only.
2. Track side, plumbing, docs, wiki: 120 minutes. First landing with step 1.
3. Schedule window row and Trip panel hover: 60 minutes. Second landing, same update.

## Production files
trainworld/sim/src/track/span/meets.rs
trainworld/sim/src/track/span/gaps.rs
trainworld/sim/src/track/span.rs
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
