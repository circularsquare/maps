# T-7838 plan: only people with a train soon enough can take it, and a first wait counts 30 minutes at most

Rewritten 12-25 on Anita's word: "i want to investigate the possibility of litereally removing people". Written by reading master (aca299d5e). No game, build or Rust test was run.
Numbers come from small scripts in `artifacts/trainworld/scratch/t7838/` (`people.py`, `lines.py`, `both.py`). Sim paths are under `trainworld/sim/src/demand/`, app paths under `trainworld/app/src/`.

## Can people really be removed, cleanly? Yes
**Removing them is one multiply on the train's share.** The sim already starts from everyone's trips with no train (car, walk, or nobody travels) and takes the train's riders off each in proportion (`ModeOut::rail_walk`, `rail_unr`; `trip.rs:257-258`).
So with half the share, half the riders go, and the other half are already driving, walking or staying home.

**One addition is needed: people left with no train look once more.** Someone whose nearest station has a rare train goes to the farther busy one if that suits them. That is a second group of people in the choice, the shape the ferry fans already have (T-3892). Without it, opening a rare station can lose most of a place's riders.

**One thing stays as it is**: the search over lines keeps its minutes for a line that has stopped running, only to avoid picking that way. They are taken off the trip's cost again and never counted.

**Goals**: none becomes less true. Performance 2 (opening and calculating within 20% of 0.4.7) is at risk in late periods: see "Edit time". **Track rules**: no rows added or removed.

## Simplest model and the invariant
1. Which line people board doesn't change: whichever gets them there first, on real waits.
2. A trip's first wait counts half the gap, at most 30 minutes. No extra minutes are counted, first boarding or change.
3. People differ in how long they'd wait, 30 minutes to 6 hours (hers, unchanged). **Those with their best train soon enough** choose between it, the car and the rest as now.
4. **Those without it, who have some other train there or at another station soon enough**, choose the same way with that one.
5. **Everyone else doesn't have the train as a choice**: they drive, walk, or stay home where there is no other way.

**Invariant**: riders between two places are never more than the people with a train soon enough. Where every line comes at least every 30 minutes all period, figures equal today's to the bit.

**Why nothing simpler works** (riders per 100)
| A place with | Its people drawn one by one | One pick only | Pooled share, near station's cost | This plan |
|---|---|---|---|---|
| busy station, 62 min (89 alone), plus a train every 16 h, 46 min | 90 | **13** | 94 | 90 |
| metro, 65 min (73 alone), plus a train every 4 h, 55 min | 77 | 42 | 80 | 77 |
| train every hour, 70 min (63 alone), plus every 4 h, 60 min | 70 | 40 | 73 | 67 |

- **One pick** (each station pair weighed by its cost, mean share): a new station lowered riders over 10% in 7% of random cases, by 85% at worst.
- **Weighing each station pair by its own share and pooling the shares** needs no second look and never loses riders. But a busy station far away makes everyone ride at the near one's cost: at least 42% too many riders in one random case in twenty. That is why it isn't used.

## Shares
**One line** (`track/span.rs`, unchanged): every 30 min 100%, every hour 92%, 2 h 74%, 4 h 52%, 8 h 28%.
**All lines at a station together**: turn each share into the even gap that gives it, pool the gaps, turn that back into a share. It holds for people removed.
- Same track and stops: real gaps are known (`rn_gap`). Pooled gap = gap factor / sum of (1 / gap).
- Other stops, speeds or platforms, whose timetables aren't compared: gaps a <= b pool to a - a x a / (3b). Two every 4 h give 65%; people drawn one by one give 67%.
- A line at 100% makes it 100%. Another line never lowers the share.

**Worked examples**: 40 min besides the wait, car 90, riders per 100
| At one station | People with a train | Today -> new |
|---|---|---|
| every 30 min | 100% | 81 -> 81 |
| every hour | 92% | 67 -> 63 |
| every 2 h | 74% | 40 -> 51 |
| every 4 h | 52% | 14 -> 35 |
| two every 4 h, same track, same minute | 52% | 14 -> 35 |
| the same two, 2 h apart | 74% | about 38 -> 51 |
| two every 4 h, timetables not compared | 65% | 26 -> 44 |
| slower local every hour (15 min longer) | 92% | 53 -> 50 |
| that local plus an express every 4 h | 94% | 57 -> 60 |
| metro every 10 min (15 min longer), with or without that express | 100% | 77 -> 77 or 78 |
| ferry every 4 h to an island with no road | 52% | 100 -> 52, the other 48 stay home |
| the same ferry every 2 h, every hour | 74%, 92% | 100 -> 74, 92 |

**A new line, there or at another station**, lowered riders over 2% in 0.9% of 5,900 random places, over 10% in 0.2% (`both.py`): a very rare train a little quicker than several other rare ones. Left.

## Changes, the way back, long trips
- **Changes** count their real wait in full, no limit. All-day lines remove nobody at a change.
- **A line that has stopped for part of the period** removes, at a change too, the people it doesn't run for: its share over the share its gap alone would give. That is what stops a change onto a line with almost no service from being nearly free. No minutes are needed for it.
- **Way back**: commutes use the trip out's cost and share for both ways, everyday trips each direction's own, as now. The two aren't multiplied.
- **Long trips between cities** stay exactly as they are, with their own first wait and today's extra at a change onto a line that stops early. First waits get closer: every hour 30 local and 15 long, every 2 hours 30 and 25 (was 60 and 25).

## What changes
1. `kernel/search.rs#build_graph`: per route node, the gap its share stands for, and the part of the period it runs for.
2. `kernel/search.rs#walk_column_in`: this pass over each destination's finished search also sums, along the way, the share left after changes and the search's own minutes to take off.
3. `kernel/search.rs`, new `first_choice`, on stations in the existing `entry_st` list: the best train's cost and share, and all trains' cost and share. The best is the line cheapest on its own, or all together where that is no dearer.
4. `kernel/search.rs#Skims`: `r` holds the best train's cost; a new table holds the two shares and the second cost, rows only for listed stations. `walk` loses the minutes past 30, or "the train takes longer than walking" would refuse short trips on rare lines.
5. `kernel/mode.rs#mode_choice_with` (commutes) and `kernel/choice.rs#in_zone_choice` (everyday, trip panel): share x choice for the first group, plus the second group. The second group weighs a station pair by its cost and its share to the 32nd power, so nearly all go where most people have a train.
6. `intercity/pass.rs`, `logsum.rs`, `costs.rs#rail_share`: the same for commutes and outings between cities.
7. `trip.rs`, `game/trip.ts`, the trip panel: the counted first wait and the share.

**Lies**: riders are split between lines at a station by real waits as now, so an express gets fewer of them than "best train first" would give. A ferry fan's onward train after the ferry gets the 30 minute limit too.

## Readers (grep; tests left out)
| Reader | Owner after |
|---|---|
| `api/pass.rs:81`, `kernel/mode.rs:41,122` | 5, commutes |
| `everyday.rs:1374`, `kernel/choice.rs:135`, `trip.rs:115,132,237,818` | 5, everyday and trip panel |
| `intercity/pass.rs:555,558,613,616`, `logsum.rs:268`, `market_trip.rs:421,542` | 6 |
| `kernel/fans.rs:93,122,132` | cost from `r`; share of the station pair, in 5 |
| `walk`, `walk_max`: `mode.rs`, `choice.rs:166`, `everyday.rs:1313` | 4, no change there |
| `rn_span`: `search.rs:497-528,1872,2028-2092`, `stalls.rs:144` | search only |
| `rn_span`: `trip.rs:495,509` | removed |
| first wait of long trips: `game/trip.ts:534` | the sim sends it |

## Deletes
- `rn_span` from every counted cost of local trips and from the trip panel; the "logit's own form" text in `docs/demand-kernel.md` 192-216.
- `game/trip.ts#plannedFirstWait` and its constants, a copy of the sim's rule. `tripText.rideTipLate`, in every language.

## What the player will see
Trains every 2 hours or less often gain riders. Trains every hour lose a few. **A line that stops early loses riders in that period, frequent or not**: every 10 minutes but running for only 60% of the period's people, 85 -> 53 of 100. A rare ferry to an island no longer carries everyone. Frequent all-day lines don't change.
The trip panel's first wait never says more than 30 minutes. Station, line and departure panels show real gaps and don't change.

**Strings** (new unless marked; the row shows only under 100%)
- Trip panel row: "People with a train soon enough" with "52%". Tram, bus and boat forms as elsewhere.
- Its hover: "People differ in how long they'd wait, from 30 min to 6 hours"
- `tripText.rideTip`, only when the limit applies: "(half the time between the useful trains)" -> "(half the time between the useful trains, 30 min at most)"
- `tripText.rideTipLate`: deleted.

**Wiki**, `waiting-and-changing.md`: "The wait for your first train never counts more than 30 minutes. A wait at a change counts in full." And: "**Few trains.** With trains far apart, only some people have one soon enough. People differ in how long they'd wait, from 30 minutes to 6 hours. A train every hour suits 92% of people, every two hours 74%, every four hours 52%. The rest take another station's train if that suits them, or drive, or walk. Where there is no other way, they stay home. Lines going your way count together: two lines every four hours, evenly spaced, are as good as one every two hours. When the last train has gone, it's the same: people who wanted to leave later don't have one." `between-cities.md` gets a line on ferries.
**Changelog** (demand): "Only people with a train soon enough take it, and the first wait never counts more than 30 minutes. Lines with trains hours apart get more riders. Lines that stop early in the evening get fewer."

## Edit time
- **The search**: queue pops unchanged. `walk_column_in` keeps two more sums, only where some line stops during the period. `first_choice` runs on the list `entry_costs` already uses.
- **The inner loop**: an origin with no listed station near takes today's path, to the bit. One with a listed station reads four sums per lane in place of one and works out the train's share twice.
- **Where that bites**: late periods, when most lines end, and networks of mostly hourly lines. My guess is up to twice the choice loop's time there. I don't know that loop's part of an edit.
- **So landing 2 starts with that count**: `edit-work.mjs <tree> --saves typical`, then `--saves big`, with the shares switched on in the tree, against master in the same run. If the total rises, stop and report before the rest is built.
- **Memory**: about 6 bytes a station pair on listed rows, where `r` and `walk` take 6. At most about 5 MB on a 900 station network, none where trains run often all day.

## Derived state
The two numbers a route node and the new table are built with the graph and the skims and dropped with them. Nothing saved, no refresh point. `rn_span` joins `SkimKey`.

## Production files
- `trainworld/sim/src/demand/kernel/search.rs#Graph#build_graph#Skims#skims_extend#run_by#walk_column_in#SkimKey#first_choice` (new: first_choice)
- `trainworld/sim/src/demand/kernel/mode.rs#ExpRows#mode_choice_with#mode_choice_rows`
- `trainworld/sim/src/demand/kernel/choice.rs#ChoiceOut#in_zone_choice#rates#pair_share`
- `trainworld/sim/src/demand/kernel/fans.rs#*`
- `trainworld/sim/src/demand/api/pass.rs#pass`
- `trainworld/sim/src/demand/everyday.rs#pass`
- `trainworld/sim/src/demand/intercity/pass.rs#*`
- `trainworld/sim/src/demand/intercity/logsum.rs#*`
- `trainworld/sim/src/demand/intercity/costs.rs#rail_share`
- `trainworld/sim/src/demand/intercity/market_trip.rs#*`
- `trainworld/sim/src/demand/trip.rs#*`
- `trainworld/app/src/game/trip.ts#TripLeg#plannedFirstWait`
- `trainworld/app/src/game/tripText.ts#rideTip`
- `trainworld/app/src/ui/inspector/TripInspector.tsx#RouteLegs`
- `trainworld/app/src/ui/inspector/MarketTrip.tsx#MarketTrip`

## Landings and order (minutes are guesses; the ferry fans in the commute loop took 196)
1. The search gives costs and shares; nothing reads them, figures equal to the bit. 90.
2. Commutes, the count first; the table stays empty in the game. 90 to 150; the count is a landing of its own if it runs over.
3. Everyday trips, and commutes and outings between cities, same way. 90.
4. Switched on, with the trip panel's numbers and row. 75.
5. Words, wiki, docs (`demand-kernel.md` 192-216, `demand-worldwide.md` 1217-1227, `regional.md` 253-263, `ui-inspectors.md` 1306), changelog. 45.

**About 6.5 to 7.5 builder hours.** 1 to 3 move no trip and can land any time, after T-7789, which works in the same `intercity/` files. 4 and 5 move trips: once 0.5.2 is out, after T-7790's switch and refits, before T-7581 landing 19 (the 0.6 balance). Not behind T-7694's `next` switch, which would keep both rules.

## Tests and done
Fixture `common_test_net` in `kernel/tests.rs`; `pair_choice_reproduces_mode_choice` goes on holding the two choices together. They must show:
- lines every 30 minutes or more often: costs, riders and walkers equal to the bit;
- riders never above the people with a train; a removed person walks, drives or stays home as with no train;
- the shares and the three station cases in the tables; a change's wait unchanged; a line that stops early removing people at a change; long trips equal to the bit;
- a short trip on a line every 2 hours not refused for walking.

Done command: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, the app typecheck, the two `edit-work.mjs` counts. The landing's figure diff on the two player saves should show gains on lines every 2 hours or less often, small losses on hourly ones, and losses on frequent lines only in periods they stop in. Not counted here: how many lines on those saves run that rarely.

## Not asked for
The trip panel's new row is the one new thing on screen; the task asked what the player sees. Nothing else.

## Timed transfers (Anita, 12-25; not part of this task)
- **Today there are none.** A change waits half the gap of the line you change to (pooled if several go your way), whatever train you came on. Nudging a line changes riders' waits only where lines share track and stops (`track/span/gaps.rs`). DECISIONS 2026-11-30 (T-4511) lists it as a known lie: "a train moved to time a connection shortens no rider's wait".
- **When one can exist**: when both gaps share a common step. Every 20 onto every 20: always the same wait. Every 20 onto every 10: the same. Every 10 onto every 20: the wait alternates, so timing can move the average only between 5 and 15. Every 12 onto every 15 drifts, and averages half the gap to within 1.5 minutes. In general timing moves the average by up to half the common step either way, so steps under 10 minutes aren't worth it.
- **Held-up trains**: trains never wait for each other live. Delays at busy track are worked out beforehand and built into the timetable, so a timed change doesn't break by chance. An edit that adds delay, or another period's timetable, can shift it.
- **Where it goes**: the search already knows which line people arrive on (change nodes, `settle_change`) and already adds a platform walk per arrival (`platform_adj`). The saving would be added there. Departure times per stop exist (`track/span/gaps.rs#stop_pats`); arrivals at the change, and a list of (arriving line, leaving line, minutes saved), would be new. Kept to pairs with a common step of 10 minutes or more, most metro changes never get a row. The lie: which line people pick at the change still goes by average waits.
- **Nudging**: a nudge that moves such a pair would have to calculate trips again, which today happens only when a shared stretch's wait moves.
- **Size, a guess**: 4 to 5 builder hours in three landings (the list from the timetables; the search and trip panel; the nudge and what the schedule window says).
- **Place left for it**: the trip panel gets each leg's counted wait from the sim, which a timed change can fill too. T-7838 limits only first waits and this changes only waits at changes.

VERDICT: simplest
