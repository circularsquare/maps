# T-5909: Figures that must agree are checked on real saves

Read from the code on master and, where named, tree t7590. Nothing was built or run.

**Short answer.** Most of the pairs in the task are already one figure, worked out once and added up. They need no check. One pair is
truly two counts: the riders in a line's panel (the clock's count) and the riders demand put on the line. That one gets a comparison at the
end of a nightly check that already has a player's save open, about 20 seconds more. No new game, no new schedule, no weekly task.

**The pair as the task words it would have missed T-5901.** "Panel riders against demand plus own turned away" held while the panel
showed 628k: the bug was in the turned away figure itself. Demand sent the clock its free-flow count as the riders who came, so
"turned away" (came minus boarded) was at least 390k and the sum still fitted (read from the old code, not rerun). What was wrong is that a line with room turned anyone away.

## Which figures must agree, and where each is worked out
| Pair | Worked out | Verdict |
|---|---|---|
| Line's riders in demand, its stops' boardings, station boardings | all added from one `board` array (`dayViewsOf`, demandSums.ts) | one figure |
| Station riders today, line riders today | `stationsToday` adds up the lines' stops (today.ts:308) | one figure |
| Cash, day and hour ledgers, regions, a line's days | `settle` (clockMoney.ts:293) works each line's fare out once an hour and adds that number to each | one figure |
| Fares paid, line panel's past 24 hours of fares | both from `cs.lineIncome` through `fareHour`; `pastFare` (:451) reads it again for the window | one source |
| City trips, all trips | `figures` (demandWorkerTools.ts) adds the cities' and the market's summaries into the total | one figure |
| Riders who came, riders boarded, in demand | since T-5901 came = boarded + the hold's cut, a plain sum | one figure |
| Room of a line's vehicles: the hold, the wait for full ones, the fullest % | since T-5901 all read `Network::line_tph` | one figure |
| Riders by purpose, a line's riders | two sums over the same populations | shown only as shares (T-293); no check |
| Boardings, alightings | two arrays from one assignment | no bug on record; no check |
| Boardings minus transfers, transit trips | counted apart in the solve | no bug on record (T-5911 was a false alarm); no check |
| Fares riders chose by, fares charged | `solvedFares` holds what demand was solved with (T-2266) | T-6581's subject, needs a long run |
| **Panel riders (clock), demand's riders** | boarding.rs `past_day`; `ridersPerDay` | **two counts: the check** |
| Any figure while trips are being calculated | the holds of T-2773, T-2793, T-4615 | t2793 and t3303 check it nightly |

**Could the last pair be one figure?** Showing demand's figure in the panel would do it, and `pendingRiders` does that while trips
are pending. But Anita chose counts of today's riders for the panels (T-293), and the difference is real: riders miss full trains, and weekends
differ. So two counts stay, and storing one can't replace the other.

**Is a check worth it?** Only just. T-5901's two faults can't come back the same way: each now has one owner, and the Rust test
`a_frequent_bus_is_held_to_its_own_room` covers the bus one. The clock's count is tested against its input
(`past_day_holds_a_whole_day_at_any_hour`, within 2%). What no test covers is the path between the two on a real network: kinds of day,
periods, shared tracks, loops, lines drawn on several tracks (T-3335 was one). A wrong number there looks normal, and T-5901 went unseen.
The comparison is about 40 lines in a run that happens anyway, so it pays. A run of its own wouldn't.

## The check
**Invariant: on a settled network, a line with room carries the riders demand gave it, and turns nobody away.**

At the end of `checks/t2793-figure-dips.mjs`, after its last edit has settled:
1. Pause. Set the clock to noon of the first of the next 8 days whose past 24 hours are one kind of day for every line (`kinds` in
   `ridersVsDemand`). Wait for `today` to answer for that time.
2. Read `STATE.ridersVsDemand` (checks/lib/reads.mjs:551). It exists for T-5901 and T-5910 and nothing calls it. Add to each line: `fullest`
   (`fullestPct`), and `turnedBusy`, those turned away in the busy periods only, since `fullestPct` covers only those. The periods come in as an
   argument.
3. For each running line with 200 riders a day or more:
   - **Turned away with room**: `turnedBusy` over 50 and over 3% of demand's riders, while `fullest` is under 80%.
   - **Counts differ**: `fullest` under 80% and the panel's riders off demand's by more than 5% and 50 riders, either way.
4. It fails if under 80% of those lines could be compared, so it can't pass on nothing.

The message names the pair, the line and the gap, and where to look:
`FAIL riders: Bus 7 panel 628,000, demand 238,000 (+164%), fullest 25%, turned away 390,000. Turned away with room: demandWorkerTools.ts figures.
Counts differ: boarding.rs past_day`. (Example: the 25% is worked out from 15 of 60 buses an hour, not measured.)

Why after the edits: a drift is likelier there than on a fresh load, and moving the clock can't disturb the dip samples.

**The 3%, 5% and 80% are guesses.** T-5901's notes give the only real reading: 249 of Belgrade's 254 lines at most 3% over, with lines that turn
riders away at 86-99% full. That run compared with the wrong kind of day (T-5910), which was fixed but never run again. The
builder prints every line's gap first. If more than 2 lines need a tolerance over 10%, stop and report: that's a finding, not a tolerance.

## What it runs on, how long, when
- **Save**: the typical player's save (50 lines). t7590 switches the nightly `SAVE` to it, so this needs nothing. Not New York's real
  network (Anita, 12-23), so not in smoke, which still opens that one. The big save takes up to 80 minutes to calculate; too long for a night.
- **Time**: about 20 s on top of the 14-15 minutes t2793 took on New York on 12-22 and 12-23.
- **When**: nightly, through `checks/standing.mjs`, which already lists it. That beats weekly: a failure points at one day's landings.
  So `tools/recurring.py` gets no task.
- **At a publish**: no extra step, and publish.md doesn't change. A release is cut from master, which the nightly run has covered.
  t2793 reads the source files through Vite, so it can't open a release build. T-6581's run covers release prep (below).

## T-6581, the 50 day fare run
It can share the comparison, not the run. T-6581 asks whether fares drift over 50 days with a reload, takes about an hour and runs once a
release. This asks whether two counts agree now, and is useful nightly. So: two landings, and T-6581 calls the same function three times (day
1, after the reload, day 50) on the big or typical save. That puts it in every release prep at no extra game. For that the comparison is a
function in `checks/lib/riders-agree.mjs`, and t2793 only calls it.
Fares belong wholly to T-6581: charged fares against `solvedFares`, and the ledger's fares over days.

## Proof that it works
Before it lands, put T-5901's two faults back in the builder's tree (the hold reading `rn_tph`, which needs a WASM build, and
`arrive` from the free-flow count; both in commit 5398ea51e) and run it on the typical save. It must fail and name a line. Then take
them out. **If it passes with the faults in, the typical save can't show them.** Then try one player's save with frequent buses
(perfbench/saves/sao-paulo-buses-day207.save). If only that one fails, report it and ask the orchestrator which save the night uses. If neither
fails, land nothing: the check hasn't earned its place, and T-5909 closes on the table above.

## What the player will see
Nothing. No changelog item.

## Leaves out
Any check for the "one figure" and "no bug on record" rows: add one when such a bug happens. A comparison while trips are being calculated.
Ferries and trams by name (they are lines like any other here). Belgrade and Delhi reruns.

## Order
After t7590 (it changes the nightly save). checks/INDEX.md is made from each check's first line, which stays, but the new lib file may add
a row: regenerate it after t7590. No open tree changes t2793 or reads.mjs. T-6581 after this. For TASKS.md: T-5909's Goal should
read "A line with room whose panel riders differ from demand's, or that turns riders away, fails the nightly check, with the line and the gap
named", and T-6581 gets "calls checks/lib/riders-agree.mjs at day 1, after the reload and at day 50".

## Production files
- trainworld/checks/lib/riders-agree.mjs (new)
- trainworld/checks/lib/reads.mjs#ridersVsDemand
- trainworld/checks/t2793-figure-dips.mjs

**Estimate:** 75-90 minutes for one agent, one landing, about 60 changed lines; most of it is three or four runs of t2793 with one edit
(`headwayFast`) and the WASM build for the proof. Builder: Sonnet; the rule and the stop points are set.

VERDICT: simplest
