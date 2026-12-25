# T-7838 plan: the first wait counts 30 minutes at most, and few trains cost riders

Written 12-25 by reading master (aca299d5e). No game, build or Rust test was run. Numbers come from small one-trip scripts in
`artifacts/trainworld/scratch/t7838/` (`final.py`, `minutes.py`, `single.py`). Sim paths are under `trainworld/sim/src/demand/`, app paths under `trainworld/app/src/`.

**Where this differs from what she asked.** The 30 minute limit is exact. "Only a fraction of people would take the trip" is done as extra minutes sized to lose about that fraction,
not by taking people off. It is close where train and car are comparable. It keeps too many riders on a rare train far cheaper than driving, and a ferry with no road beside it still carries everyone, as today. The exact way is under "The exact version".

**Goals**: none becomes less true. Performance 2 (opening and calculating within 20% of 0.4.7) is guarded in "Edit time". **Track rules**: no rows added or removed.

## Simplest model and the invariant
1. **Which line people take doesn't change**: whichever gets them there first, on real waits. The search over lines stays as it is.
2. **At a trip's first boarding, the wait counts half the gap, at most 30 minutes**, plus 45 minutes x -ln(share), where the share is the people with a train soon enough (her 30 minutes to 6 hours).
3. **All lines going their way count together for the share, and a station never costs more than its best line would alone.**

**Invariant**: at every station, the start cost is the least of (all its lines together) and (each line alone), each as ride + min(wait, 30) + 45 x -ln(share).

**Why nothing simpler works**: with the limit and today's extra minutes (10 x -ln(share)), a train every 4 hours keeps 64 riders of 100 where only 52 have a train (`minutes.py`, car 90, train 68).
Today's comment calls those 10 minutes "the logit's own form", but train against car has been a ratio curve since T-918, so they take away far too few.

**Where 45 comes from**: it isn't fitted to real ridership. It is the size at which the minutes lose what the share would, on our own curve, when train and car cost about the same. Riders per 100, people taken off | 45 minutes:

| Car, train with its 30 min wait | every hour | every 2 h | every 4 h |
|---|---|---|---|
| 60, 60 | 46 / 46 | 37 / 35 | 26 / 23 |
| 90, 68 | 65 / 67 | 52 / 58 | 36 / 44 |
| 90, 90 | 46 / 47 | 37 / 40 | 26 / 30 |
| 90, 45 (train half the car) | 82 / 86 | 66 / 79 | 46 / 63 |

## Several lines
**Share for one line** (`track/span.rs`, unchanged): every 30 min 100%, every hour 92%, 2 h 74%, 3 h 61%, 4 h 52%. **Together**: turn each line's share into the even gap that would give it, pool the gaps, turn the result back into a share.
- **Same track and stops**: the real gaps are known (`rn_gap`). Pooled gap = gap factor / sum of (1 / gap).
- **Anything else** (other stops, speeds or platforms, whose timetables aren't compared): turn-up times are independent, so with gaps a <= b the pooled gap is a - a x a / (3b), folded in from the shortest.
- **A line whose share is 100% makes it 100%.** Adding a line never lowers the share.

| At one station | share | riders per 100, today -> new |
|---|---|---|
| one line every 4 h | 52% | 14 -> 42 |
| two every 4 h, same track, leaving at the same minute | 52% | as one line |
| the same two, 2 h apart | 74% | about 38 -> 56 (now as good as one line every 2 h) |
| the same two, 1 h and 3 h apart | about 67% | between |
| two every 4 h, timetables not compared | 65% | 26 -> 51 |
| slower local every hour (15 min longer) | 92% | 53 -> 51 |
| that local plus an express every 4 h | 94% | 57 -> 56; the express carries 17% of them |
| metro every 10 min (15 min longer) | 100% | 77 -> 77 |
| that metro plus an express every 4 h | 100% | 77 -> 78; the express carries 7% |

Example trip: 40 min besides the wait, car 90. The "timetables not compared" row's true share is 67%; multiplying the chances of missing each line would give 77%, more than evenly spaced trains, so it isn't used.
**Adding a line** lowered riders over 2% in 0.9% of 18,000 random stations (over 10% in 0.1%), against 8.5% without "or any line alone". Rare fast lines beside very slow ones; left.
**Two stations**: the minutes sit in each station pair's cost, so people weigh a near rare station against a farther frequent one as they do now. A new station never costs riders.

## Changes, both ends rare, the way back
- **A change is untouched**: real half gap, no limit, and today's 10 minute extra where trains stop early. Without it, a change onto a line with almost no service would be nearly free.
- **Both lines rare**: only the first has the limit. Two lines every 2 hours cost 30 + 13 at the start and 60 at the change. Shares aren't multiplied. Timed transfers (below) are the real answer there.
- **Way back**: as today. Commutes use the trip out's cost for both ways; everyday trips price each direction.

## Long trips between cities
Keep their own first wait (half the gap, 5 min + a sixth of it, or 30, whichever is least; no share). Side by side they get closer: every hour 30 local and 15 long, every 2 hours 30 and 25 (was 60 and 25), from 2.5 hours both 30. Long trips' figures must not move.

## What changes
1. `kernel/search.rs#build_graph`: each route node's "as frequent as" gap from its share, beside `rn_span`.
2. `kernel/search.rs#Search`: a new step after each destination's search, on stations in the existing `entry_st` list, giving two numbers a station: the new start cost, and the real minutes over the limit. `offer[r] - rn_span[r]` is each line's cost from boarding (`entry_costs` reads it so).
3. `kernel/search.rs#run_by`: the start column takes the new cost. `entry` is still compared with the plain cost, so long trips stay as they are.
4. `kernel/search.rs#skims_extend`: the real minutes (`Skims::walk`) lose the same minutes over the limit. Otherwise "the train takes longer than walking" refuses any trip under about 8 km on a line every 2 hours, and the limit does nothing there.
5. `trip.rs#walk`, `#explain`: the first leg says its counted wait, its extra minutes and its share, by the local or the long rule (`intercity/market_trip.rs` asks for the long one).
6. `game/trip.ts`, `game/tripText.ts`, `MarketTrip.tsx`, `TripInspector.tsx`: read those three.

## Readers (grep of `sk.r`, `rn_span`, `planned_board_cost`; tests left out)
| Reader | After |
|---|---|
| `api/pass.rs:81` through `kernel/mode.rs:41,122`; `everyday.rs:1374` through `kernel/choice.rs:135` | new cost, no code change |
| `intercity/pass.rs:555,558,613,616`, `logsum.rs:268` (commutes and outings between cities) | new cost, no code change |
| `intercity/market_trip.rs:421,542`; `trip.rs:115,132,237,818` | new cost; 5 above for the legs |
| `kernel/fans.rs:93,122,132` (ferry then onward) | the onward part gets the 30 minute limit though it is a change: a lie on ferry fans' onward waits over 30 min |
| `kernel/mode.rs` and `choice.rs:166` reading `walk`, `walk_max` | 4 above |
| `rn_span`: `search.rs:497,518,526-528,1872,2028-2048,2092`, `kernel/stalls.rs:144` | stay: changes and the search |
| `rn_span`: `trip.rs:495,509` | first leg from 5, later legs as now |
| `PLANNED_*` in `game/trip.ts:534` | deleted; `kernel/search.rs` is the one owner |

## Deletes
- `game/trip.ts#plannedFirstWait` and its two constants (a copy of the sim's rule).
- At first boardings, the 10 minute extra and the wait past 30 minutes. No old rule is kept beside the new one.
- `docs/demand-kernel.md` 192-216: the "logit's own form" reasoning.

## What the player will see
Trains every 2 hours, or less often, carry clearly more riders. Trains every hour lose a little (67 -> 65 in the example). Up to every 30 minutes, all day, nothing changes.
**In a period where a line stops part way, riders fall**, on frequent lines too: with a train every 10 min but only 60% of that period's people having one, 85 -> 70 of 100 (people taken off would give 53). So late evening and night riders drop on lines that end early, and running later pays more.
The trip panel's first wait never says more than 30 minutes, and its hover says how many people have a train soon enough. Station, line and departure panels show real gaps and don't change.

**Strings** (`i18n/messages/en.json`; vehicle forms as now, "train" shown)
- `tripText.rideTip`: "Wait {wait} (half the time between the useful trains)..." -> the same, with "(half the time between the useful trains, 30 min at most)" only when the limit applies.
- `tripText.rideTipLate`: ". Some trips start when no train is due for hours, so the wait counts as {min} more" -> ". {share} of people have a train soon enough, so the trip counts {min} more".

**Wiki**, `waiting-and-changing.md` (figures as code references)
- Waiting, added: "The wait for your first train never counts more than 30 minutes. A wait at a change counts in full."
- "No train for hours" becomes: "**Few trains.** With trains far apart, only some people have one soon enough, and most of the rest go another way. People differ in how long they'd wait, from 30 minutes to 6 hours. A train every hour suits 92% of people, every two hours 74%, every four hours 52%. Lines going your way count together: two lines every four hours, evenly spaced, are as good as one every two hours. The game counts this as extra minutes on the trip: 4 at 92%, 13 at 74%, 30 at 52%. At the end of the day, when the last train has gone, it works the same way."
- The long trips paragraph keeps its rule and loses "it has no extra for long gaps" only if it reads wrong beside this.

**Changelog** (demand): "Waiting for your first train never counts more than 30 minutes. Lines with trains hours apart get more riders, and lines that stop early in the evening get fewer."

## Not asked for
Nothing extra is in the build.

## Edit time
- No new work in the search or the mode choice loops: queue pops stay equal, and no loop over zones or station pairs gains a term.
- The new step runs once per searched destination and listed station, over that station's lines, with no sorting and no pooling. `entry_costs` already does more on the same list whenever a market is open, which bounds it. A station whose lines all come at least every 30 minutes with a full share is skipped.
- Proof: `edit-work.mjs <tree> --saves typical`, then `--saves big`, against master in the same run. If instructions rise, stop and report which step. The search's `pops` equal master's in a Rust test.

## Derived state
One number a route node (the "as frequent as" gap), built in `build_graph` from the share with `rn_span`, so it is remade whenever that is. Nothing saved, no refresh point. `SkimKey` already compares `rn_left`, which holds `rn_span`; the builder confirms that also covers a changed share.

## Production files
- `trainworld/sim/src/demand/kernel/search.rs#Graph#build_graph#Search#skims_extend#run_by#first_costs` (new: first_costs)
- `trainworld/sim/src/demand/trip.rs#Leg#routes#walk#explain`
- `trainworld/sim/src/demand/intercity/market_trip.rs#*`
- `trainworld/sim/src/demand/kernel/tests.rs#*`
- `trainworld/app/src/game/trip.ts#TripLeg#plannedFirstWait`
- `trainworld/app/src/game/tripText.ts#rideTip`
- `trainworld/app/src/ui/inspector/MarketTrip.tsx#MarketTrip`
- `trainworld/app/src/ui/inspector/TripInspector.tsx#RouteLegs`

Text: `i18n/messages/*.json`, `i18n/context.json`, the wiki page, `docs/demand-kernel.md` 192-216, `docs/demand-worldwide.md` 1217-1227 and 1336-1345, `docs/regional.md` 253-263, `docs/ui-inspectors.md` 1306.

## Landings and order
- **1, sim and legs, about 90 min** (a guess; the commute ferry fans, a harder change in the same area, took 196). The panel's sums stay right with the old words.
- **2, words, wiki, docs, changelog, about 45 min.** Right after 1.
- Both move trips, so they wait until 0.5.2 is out. **After T-7790's switch and its refits**, so each is measured alone, and **before T-7581 landing 19** (the 0.6 balance), which weighs quiet lines. They need nothing from T-7789 or T-7797; T-7789 may touch `intercity/` files, and here only `market_trip.rs` is shared, so land after it.
- Not behind T-7694's `next` switch: that would keep both rules.

## Tests and done
Fixture: `common_test_net` in `kernel/tests.rs`, extending `an_inter_city_start_waits_the_planned_wait` (its first expected cost changes: hourly, half share, 45 in place of 10). They must show:
- lines up to every 30 min with a full share: costs equal to the bit;
- the one-line and several-line shares in the table above, and a third line never raising a two-line station's share-pooled gap;
- a start never dearer than its best line alone; a change's cost unchanged; long trips' costs unchanged;
- a short trip on a line every 2 hours not refused for walking.

Done command: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, the app typecheck, then the two `edit-work.mjs` counts. The landing's figure diff on the two player saves should show gains on lines every 2 hours or less often, small losses on hourly ones, losses only in part-served periods on frequent ones, and long trips unmoved. **Not counted here**: how many lines on those saves run hourly or less often.

## The exact version, if she wants it
Take the people off directly, in the commute, everyday, between-cities and trip panel code. It also needs a second pick of station, or a rare station nearby pulls riders off a frequent one (falls up to 85% in `single.py`). About 5 to 6 builder hours in four landings, with extra work in the inner loop at stations with rare trains. It fixes the last table row under "Simplest model" and ferries with no road beside them.

## Timed transfers (Anita, 12-25; not part of this task)
- **Today there are none.** A change waits half the gap of the line you change to (pooled if several go your way), whatever train you came on. Nudging a line changes riders' waits only where lines share track and stops (`track/span/gaps.rs`). DECISIONS 2026-11-30 (T-4511) lists it as a known lie: "a train moved to time a connection shortens no rider's wait".
- **When one can exist**: when both gaps share a common step. Every 20 onto every 20: always the same wait. Every 20 onto every 10: the same. Every 10 onto every 20: the wait alternates, so timing can move the average only between 5 and 15. Every 12 onto every 15 drifts, and averages half the gap to within 1.5 minutes. In general timing moves the average by up to half the common step either way, so steps under 10 minutes aren't worth it.
- **Held-up trains**: trains never wait for each other live. Delays at busy track are worked out beforehand and built into the timetable, so a timed change doesn't break by chance. An edit that adds delay, or another period's timetable, can shift it.
- **Where it goes**: the search already knows which line people arrive on (change nodes, `settle_change`) and already adds a platform walk per arrival (`platform_adj`). The saving would be added there. Departure times per stop exist (`gaps.rs#stop_pats`); arrivals at the change, and a list of (arriving line, leaving line, minutes saved), would be new. Kept to pairs with a common step of 10 minutes or more, most metro changes never get a row. The lie: which line people pick at the change still goes by average waits.
- **Nudging**: a nudge that moves such a pair would have to calculate trips again, which today happens only when a shared stretch's wait moves.
- **Size, a guess**: 4 to 5 builder hours in three landings (the list from the timetables; the search and trip panel; the nudge and what the schedule window says).
- **Place left for it**: the trip panel's leg gets its counted wait from the sim (step 5), which a timed change can fill too. Nothing else is needed; T-7838 touches only first boardings, this only changes.

VERDICT: simplest
