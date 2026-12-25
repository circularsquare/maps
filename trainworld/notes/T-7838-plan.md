# T-7838 plan: only people with a train soon enough can take it, and a first wait counts 30 minutes at most

**Parked, 12-25 16:00 (orchestrator).** Second check: notes/T-7838-check2.md, the model is the simplest, the plan still FAILS on gaps (everyday, between-cities and commute readers that would count removed riders twice).
Pick up after 0.5.2: the planner closes those gaps on paper, then step 1's count decides. Anita, 12-25: "if this turns out hard to do without sacrificing calculation time, we dont have to do it. it's mostly just a nice to have", and falloffs per type of trip "if that also is hard we dont have to do it". She said yes to lines that stop early losing late riders, and to people staying home on an island with a rare ferry. The trip panel row isn't asked yet.
**Hard rule before it goes anywhere (Anita, 12-25 ~16:00):** "opening a rare but faster train reducing riders is quite an important miss. people probably do that very often, actually. and would notice it."
So a new line never lowers a place's riders in a way a player could see. This plan's 89 to 74 beside a busy station fails that. A version that can't meet it without calculation time closes the task, and waits stay as they are.

Third version, 12-25, after the failed check (notes/T-7838-check.md). Written by reading master; no game, build or Rust test was run. Numbers come from small scripts in
`artifacts/trainworld/scratch/t7838/` (`after.py`, `under.py`, `late.py`, `lines.py`). Sim paths are under `trainworld/sim/src/demand/`, app paths under `trainworld/app/src/`.

**Anita, 12-25**: lines that stop during the evening lose riders: "yes". Ferries stop carrying everyone: "yes". "if this turns out hard to do without sacrificing calculation time, we dont have to do it. it's mostly just a nice to have."
**So calculation time decides.** Step 1 counts it. More demand work than master on either player save, and one simple fix doesn't bring it back: the task closes and nothing stays behind.

**The check was right**: in late periods nearly every station has a line that stops early, so the second version's slower road through the choice loop would have been the usual one. `edit-work.mjs` runs only the track side and would have shown nothing. This version leaves the choice loops alone.

**Goals**: none becomes less true; Performance 2 is what step 1 guards. **Track rules**: no rows added or removed.

## Simplest model and the invariant
1. The choice between train, car and the rest runs as today, on the best train, with a first wait of half the gap, 30 minutes at most.
2. **Then people are taken off, on the station-to-station table the choice fills**: of those who chose station A to station B, only the share with a train soon enough stays.
3. **Those left try once more**: the other lines at that station, then the best near station with more trains. If that trip costs twice as much, half of them take it, and so on in proportion.
4. Everyone else drives, walks, or stays home where there is no other way, as if there were no train.

**Invariant**: riders between two stations are never more than the people with a train soon enough there. Where every line runs at least every 30 minutes all period, figures equal today's to the bit.

**Why there**: the table is one per period (and one per type of everyday trip, `Columns::pack`), so taking people off is one multiply per station pair after the loops. The loops over places are untouched, and what isn't a rider is already a driver, a walker or at home.
**Why nothing simpler works**: without step 3, a new rare station lowered riders over 10% in 7% of random cases, once from 95 to 16 of 100.

## What it gives up
30,000 random places with two or three stations, against people drawn one by one: within 5 riders of 100 in 90% of them, within 10 in 97%.
| Riders per 100 | busy alone | both | people drawn |
|---|---|---|---|
| metro 65 min, plus a train every 4 h, 55 min | 73 | 75 | 77 |
| train every hour 70 min, plus every 4 h, 60 min | 63 | 69 | 70 |
| busy station 62 min, plus a train every 16 h, 46 min | 89 | 74 | 90 |
| worst too few: 78 min at 61%, 108 min at 100%, 47 min at 14%, car 163 | | 50 | 87 |
| worst too many: 122 min at 100%, 48 min at 14%, car 60 | 9 | 31 | 18 |

The bad cases are all a very rare train beside a much slower busy one. A new station lowered riders over 10% in 0.3% of cases. The script leaves out the walk between the stations.
**Other lies**: a place's own riders, walkers and drivers are scaled by its stations' averages, so one place's figure can be off while each station's and the total are right. Riders are split between lines at a station by real waits, as now.

## Shares
**One line** all period (`track/span.rs`, her 30 minutes to 6 hours): every 30 min 100%, every hour 92%, 2 h 74%, 4 h 52%, 8 h 28%.
**Several lines, all running**: pool their gaps, then read the share. Same track and stops: gap factor (`rn_gap`) / sum of (1 / gap). Not compared: gaps a <= b pool to a - a x a / (3b).
**Lines that stop**: each line has two numbers, how rare its trains are and the part of the period's people it still runs for. The period is taken in layers, from the line that runs longest: each layer pools only the lines still running in it.
| Lines | The old rule | Layers | People drawn |
|---|---|---|---|
| two every 10 min, both stop with 60% served | 73% (wrong) | 60% | 60% |
| every 10 min for 60%, every 15 min for 80% | 85% | 80% | 80% |
| every 10 min for 60%, every hour all period | 94% | 97% | 97% |

The layers assume lines stop at the end of a period. For one that starts late and one that stops early they give too few people, never too many.

**At one station** (40 min besides the wait, car 90, riders per 100, today -> new): every hour 67 -> 63, 2 h 40 -> 51, 4 h 14 -> 35. Two every 4 h: same minute 35, 2 h apart 51, not compared 44. Slower hourly local 53 -> 50, with an express every 4 h 57 -> about 60. Metro every 10 min 77 -> 77. Every 10 min for 60% of the period 85 -> 53. Island ferry with no road, every 4 h, 100 -> 52, the rest stay home.

## Changes, the way back, long trips
- **Changes** count their real wait in full. A line that has stopped takes off, at a change too, the people it doesn't run for. That keeps a change onto a line with almost no service from being nearly free.
- **The search keeps its minutes for a stopped line** only to avoid picking that way. They are taken off the trip's cost again and never counted.
- **Way back**: commutes use the trip out's share both ways, everyday trips each direction's own, as now.
- **Long trips between cities stay as they are**, so they need today's column beside the new one wherever a market is open.

## Falloffs per type of trip
Yes, cheaply. The two numbers above don't depend on patience, so the share is read per type when that type's table is thinned out. Commutes and each everyday type already have a table of their own. Work, school, errands and the rest each get a shortest and longest wait beside the school car weight in `purpose.rs`. All start at 30 minutes and 6 hours. None may start under 30 minutes, or trains every 20 minutes would lose people.
Riders turning up at stations through the day (`track/span.rs#Mask`) go on using the one range.

## Steps
**1. The count, go or no-go (about 2.5 hours, a throwaway tree, nothing lands).**
- No command counts demand work today. `agent_cargo.py figures --player typical|big --rounds 3` solves those saves but prints only milliseconds.
- So first a count: the real demand worker in Node, as `checks/t3925-restart-solve.mjs` starts it, with its WASM passed through `checks/lib/wasm-count.mjs` (it knows the vector instructions), solving the typical and the big save on master and on the tree. About 45 to 60 min.
- Then the search's extra sums and the thinning, for commutes and everyday trips, with no texts or panels.
- **Go** if the instructions are no more than master's on both saves. If not, one simple fix and one more count. Still more: close.

**2. The sim** (about 90 min): the same built properly, with trips between cities and tests. Moves trips.
**3. Trip panel, words, wiki, docs, changelog** (about 90 min).

About 5.5 hours in all, 2.5 of them before the answer; guesses. 2 and 3 land together with other changes that move trips: after 0.5.2 is out and T-7790's switch, before T-7581 landing 19. T-7789 works in the same `intercity/` files, so after it. Not behind T-7694's `next` switch, which would keep both rules.

## What changes
1. `kernel/search.rs#build_graph`: per route node, how rare its trains are and the part of the period it runs for.
2. `kernel/search.rs#run_by`, `#walk_column_in`: the new start cost for every station, listed or not; the search's minutes for stopped lines and the share left at changes, summed along the way. `Skims::walk` gets the 30 minute limit too, or short trips on rare lines are refused for being slower than walking.
3. `kernel/search.rs#Skims`: per station pair, rarity and running part, for the best train and for all together. Rows only for stations with a pair under 100%.
4. New `kernel/soon.rs#thin`: takes people off a station table and moves those left. At most the 8 nearest stations, and only those whose own share is clearly higher, so in late periods, when all stop alike, it looks at almost none.
5. Called from `api/pass.rs#pass` before the trips home are added, `everyday.rs#Columns::pack`, and `intercity/pass.rs` where a station's column is finished.
6. `kernel/fans.rs`: ferry fans board at the same start cost, keep the full wait after the ferry, and their table is thinned too.
7. `trip.rs`, `game/trip.ts`, the trip panel.

## Readers (grep; tests left out)
| Reader | After |
|---|---|
| `r`: `kernel/mode.rs:41,122`, `kernel/choice.rs:135`, `logsum.rs:268`, `trip.rs:115-818` | new cost, loops unchanged |
| `r` in `kernel/fans.rs:59,87,93,122,132` | 6 |
| `r` under `d.entry` (`logsum.rs:254`, `search.rs:1477`) | long trips read today's column |
| `ModeOut` zone sums (`rail_by_sub`, `walk_lost_*`, `unr_*`, `acc_*`, `len`, `sense`) | scaled in 4, by station averages |
| `everyday.rs` `probability`, read at 1045 and `everyday/selection.rs:162` | times the share when a panel reads it, not in the solve |
| `walk_lost`, `unr_lost`, `rail_d` in `everyday.rs`, `rail_d` in `intercity/pass.rs` | scaled by type total |
| `rn_span`: `search.rs`, `stalls.rs:144` | search only; joins `SkimKey` |
| `rn_span`: `trip.rs:495,509` | removed |

## Deletes
- `rn_span` from every counted cost of local trips and from the trip panel; the "logit's own form" text in `docs/demand-kernel.md` 192-216; `tripText.rideTipLate` in every language.

## What the player will see
Trains every 2 hours or less often gain riders, hourly ones lose a few, lines that stop early lose riders in that period, and rare ferries no longer carry everyone. Frequent all-day lines don't change. The trip panel's first wait never says more than 30 minutes. Station and line panels don't change.
- `tripText.rideTip`, when the limit applies: "(half the time between the useful trains)" -> "(half the time between the useful trains, 30 min at most)"
- Wiki, `waiting-and-changing.md`: "The wait for your first train never counts more than 30 minutes. A wait at a change counts in full." And: "**Few trains.** People differ in how long they'd wait, from 30 minutes to 6 hours. A train every hour suits 92% of people, every two hours 74%, every four hours 52%. Some of the rest take another line or a station near by. The others drive, walk, or stay home where there is no other way. When the last train has gone, it's the same."
- Changelog (demand): "Only people with a train soon enough take it, and the first wait never counts more than 30 minutes. Lines with trains hours apart get more riders. Lines that stop early in the evening get fewer."

## Not asked for
A trip panel row "People with a train soon enough" with "52%", shown under 100%. OK to add? Without it a lower train share has no reason on screen.

## Edit time and derived state
Outside the loops the added work is: two sums a node in a pass each destination already makes, one multiply per used station pair, and up to 8 lookups for pairs well under 100%. I expect a few percent at most; that is a guess, and step 1 is the answer. The rows in 3 take about 5 bytes a station pair, beside 6 for `r` and `walk`. All of it is built and dropped with the graph and skims. Nothing saved, no refresh point.

## Production files
- `trainworld/sim/src/demand/kernel/soon.rs#*` (new)
- `trainworld/sim/src/demand/kernel/search.rs#Graph#build_graph#Skims#skims_extend#run_by#walk_column_in#SkimKey`
- `trainworld/sim/src/demand/kernel/fans.rs#*`
- `trainworld/sim/src/demand/api/pass.rs#pass`
- `trainworld/sim/src/demand/everyday.rs#Columns#pass`
- `trainworld/sim/src/demand/everyday/selection.rs#*`
- `trainworld/sim/src/demand/intercity/pass.rs#*`
- `trainworld/sim/src/demand/intercity/logsum.rs#Columns`
- `trainworld/sim/src/demand/intercity/market_trip.rs#*`
- `trainworld/sim/src/demand/purpose.rs#*`
- `trainworld/sim/src/demand/mem.rs#*`
- `trainworld/sim/src/demand/trip.rs#*`
- `trainworld/app/src/game/trip.ts#TripLeg`
- `trainworld/app/src/game/tripText.ts#rideTip`
- `trainworld/app/src/ui/inspector/TripInspector.tsx#RouteLegs`

## Tests and done
Fixture `common_test_net` in `kernel/tests.rs`; comments cite `docs/demand-kernel.md` "The service span". They must show: frequent all-day lines equal to the bit; riders never above the people with a train; the shares and layers in the tables; a trip from a frequent station losing people at a change onto a stopped line; long trips equal to the bit; a short trip on a line every 2 hours not refused for walking; each station table's total equal to the zones' total.
Done command: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, the app typecheck, and step 1's count again on both saves.

## Timed transfers (Anita, 12-25; not part of this task)
- **Today there are none.** A change waits half the gap of the line you change to (pooled if several go your way), whatever train you came on. Nudging a line changes riders' waits only where lines share track and stops (`track/span/gaps.rs`). DECISIONS 2026-11-30 (T-4511) lists it as a known lie: "a train moved to time a connection shortens no rider's wait".
- **When one can exist**: when both gaps share a common step. Every 20 onto every 20: always the same wait. Every 20 onto every 10: the same. Every 10 onto every 20: the wait alternates, so timing can move the average only between 5 and 15. Every 12 onto every 15 drifts, and averages half the gap to within 1.5 minutes. In general timing moves the average by up to half the common step either way, so steps under 10 minutes aren't worth it.
- **Held-up trains**: trains never wait for each other live. Delays at busy track are worked out beforehand and built into the timetable, so a timed change doesn't break by chance. An edit that adds delay, or another period's timetable, can shift it.
- **Where it goes**: the search already knows which line people arrive on (change nodes, `settle_change`) and already adds a platform walk per arrival (`platform_adj`). The saving would be added there. Departure times per stop exist (`track/span/gaps.rs#stop_pats`); arrivals at the change, and a list of (arriving line, leaving line, minutes saved), would be new. Kept to pairs with a common step of 10 minutes or more, most metro changes never get a row. The lie: which line people pick at the change still goes by average waits.
- **Nudging**: a nudge that moves such a pair would have to calculate trips again, which today happens only when a shared stretch's wait moves.
- **Size, a guess**: 4 to 5 builder hours in three landings (the list from the timetables; the search and trip panel; the nudge and what the schedule window says).
- **Place left for it**: the trip panel gets each leg's counted wait from the sim, which a timed change can fill too. T-7838 limits only first waits and this changes only waits at changes.

VERDICT: simplest
