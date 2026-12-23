# T-7518: what still speeds up a normal load and a normal recalculation

**Corrected after the check (orchestrator, 12-22):** idea 1 is dead: the corridor table already ships with the game (T-4199), and copying it takes about 0.02 s. What is left: idea 2 (about 4% of a New York load), idea 3 (5-10% of a New York edit with 3 workers), idea 4 (needs changed figures, so her yes). Next is T-7519: time what a middle save really waits for, then decide.

**Short answer:** there are a few leads, all small.
- **Proven:** nothing is worth more than about 10% on ordinary saves.
- **Worth a count:** on a New York load, the three trip workers use only about 55-75% of the time they have. Two fixes there look like about 5% each.
- **Middle save:** it already loads in roughly 8-16 s, and about a third to a half of that is over before trips start calculating.

I only read code and records and ran nothing. "Est." marks my own reasoning.

## 1. Where the time goes now

### Opening a save (seconds from opening the file, 4 cores)

| Save | Build | Map shows | Trips final | Map's share |
|---|---|--:|--:|--:|
| New York, 109 lines | master 6c55003f2 | 16-20 | 99-101 | 16-20% |
| New York, laptop | v0.5.0.5 | 22 | 120-126 (one slow run 187) | 18% |
| Tokyo stand-in, 165 lines | v0.5.0.5 | 19-22 | 137-199 | about 13% |
| Tokyo stand-in | after T-7305 | not noted | 114 | |
| Vienna, 43 lines, 759 stations | older (t5270) | 5.6 | 16.3 | 34% |
| Amsterdam, 46 lines, 175 stations | 0.5.0.6 candidate (t7415) | 3.8 | 7.9 | 48% |
| Montana, 4 lines | older (t5270) | 4.5 | 6.3 | 72% |

**The middle save.** Of the 97 public saves sampled for T-7491, 24 have under 20 lines, 51 have 20-100 and 22 have over 100. So the middle one is in the 20-100 group. Amsterdam and Vienna are in that group too, but they are stand-ins: nobody has timed the actual middle save.

**New York's load, largest step first (est. shares of the whole wait):**
1. **Calculating trips: about 80%.** Run natively, that part splits into:
   - choosing how people travel: 50%
   - searching routes: 42%
   - putting riders on trains: 7%
   - Free flow (the first pass, with no crowding) is 5 of the 17 passes. The crowding rounds are the other 12.
2. **Track and map: 16-20%.** The city data is open at about 10 s, then waits about 10 s for the network.

Tokyo leans more on searching (about 72% of its calculation).

### After an edit

| Save | Build | Trips final |
|---|---|--:|
| New York, this PC | v0.5.0.4 | 48-49 |
| New York, laptop | v0.5.0.5 | 70-71 (one slow run 136) |
| Amsterdam | 0.5.0.6 candidate | 3.7 |

- Nearly all of it is calculating. The edit itself shows in 1-2 s.
- New York's three busiest threads use 41, 31 and 26 s, so the wait is set by the busiest one.

### Not known
- A Tokyo edit on a current build. The last figure is from 11-09, on another save.
- Real download time. The bench reads from a local server, and New York downloads about 64 MB in all. At 50 Mbit/s that is about 10 s, which could matter more to a middle save than anything below.

### Where the sources disagree
- `docs/demand-kernel.md` says rounds stop under 1%. The code says 3% (`kernel/stalls.rs:152`), which is Anita's later call.
- `notes/T-7259.md` calls the New York edit a whole re-solve. The code treats it as a city edit and leaves the market (trips between cities) alone.
- The `periodMs` record can't measure idle time by itself. When workers share a period it keeps the longest part, not the sum (`demandSums.ts:387`).

## 2. Ideas not yet tried

### a. A few crowded buses on a quiet network
- **Cause:** one crowded stretch in a city's reach turns on a full round for that city and period (`api/solve.rs:132-173`). It is already limited by city and period.
- **Limiting by station, exact: saves about nothing.** T-7355 counted the destinations whose search meets no changed line: 0% on quiet Berlin, 3% on New York, 5-12% on Belgrade. Nearly every search reaches the whole connected network.
- **Skipping the round when few riders are affected: approximate.**
  - Saves up to 32% of the calculation on quiet Berlin (43.7 of 135.7 s), so est. 25-30% of that save's wait.
  - Saves about 0% on New York, real Berlin and Belgrade, which are crowded anyway.
  - The lie: people turned away from a full bus don't try another route. Those bus lines would move by well over 1%.
- How many player saves are quiet in this way is not known.

### b. Work repeated after an edit
- **Already kept:** other city groups, periods whose trains didn't change, and the market in a city edit.
- **Keeping searches that never meet the edited line: est. 0-5% of searches.** If any station is served only by that line, every destination's search passes through it.
- **Upper limit:** only free flow is untouched by the edit's crowding. Keeping all of it would save 29% of the calculation, and its searches alone about 13%. Neither is reachable, for the reason above.
- **Repairing only the changed pairs:** est. 15-20% in theory. It needs about 240 MB more on New York, and it repairs stored results after each edit. Memory comes first here, so I'd leave it.

### c. Workers waiting during a load (new)
- **Size of the gap:** on master the calculation took about 80-85 s on three workers, so 240-255 s were available. They used about 145 s of CPU, and that includes opening the save. The laptop used 220 of about 300 s.
- **What fills it:** some is four cores being shared with the map and page, which no scheduling fixes. The rest is waiting.
- **Cause 1, the meeting point:** on a load, every worker waits after each round until all have finished it (`demandWorkerSolve.ts:807`). Edits have no such wait. Counting passes, removing it saves est. 5% of the calculation at best. A perfectly even split would save 17%.
- **Cause 2, the corridor table:** each worker that solves a market period builds the same table of city pairs before sending its first result (`demandWorkerMarket.ts:38-77`). T-4057 measured 4.7-6.2 s on an older build.
  - It depends on neither the network nor the period, only on which city data is open.
  - So it could be built in the 10 s when the workers wait for the network.

### d. The busiest worker after an edit (new)
- In a New York city edit the three workers get about 7, 6 and 4 passes. Moving whole periods around can't beat 7.
- Giving the lightest worker the everyday trips of the two heavy periods brings it to about 6. That is 14% before the searches it would repeat, so est. 5-10%.

## 3. Turned down before

| Idea | Why | Still holds? |
|---|---|---|
| Start from the last loads | 38% off a New York load, but 15 of 92 big lines move over 5%, and undo doesn't restore figures | Yes. A true first load has no last loads either |
| Two rounds, not three | 18-23% fewer searches, but NJT's Northeast Corridor moves 19% | Yes. Anita's final no (T-4093) |
| Threads with shared memory | 6-10 landings, special site headers, a Safari fallback | Yes, see below |
| Skip dead-end stations | Exact, 7-8% of New York's calculation at best, 150+ lines of code | Yes, but it is as big as what is left |

**Threads on a player's usual 2-3 workers:** they add no cores, so they only fill the waiting.
- Three workers: est. up to 17-20% of an edit. On a load, 17% of the calculation, about 14% of the wait.
- Two workers: est. about 5%, since the periods already split 9 and 8.
- They pay off properly only above three cores.

## 4. Ranking

Minutes are est. for one agent. Finished runs have a median of 15 for app work and 28 for trip figures.

| # | Idea | Wait | Off the whole wait | Figures unchanged? | Cost | Risk |
|--:|---|---|---|---|---|---|
| 1 | Build the corridor table while waiting for the network | Load | About 5% on New York (4-6 of 100 s); little on a middle save, where that gap is about 0.5 s | Yes | 1 landing, 20-30 min | Competes with the map for cores. T-6260 started trips early and lines came 4-6 s later |
| 2 | Drop the wait between rounds on a load | Load | About 4% on New York; more only with a more even split | Yes | 1-2 landings, 45-60 min | Early estimates and clicks during a load rely on finished rounds. Workers sharing a period must still meet |
| 3 | Move everyday trips off the busiest worker | Edit | 5-10% on New York with 3 workers, about 0 with 2 | Yes, if sums stay exact | 1 landing, 45-60 min | Repeated searches may eat the gain. On the edge |
| 4 | Skip a round for a few crowded buses | Both | 25-30% on quiet networks, 0% on New York | No | 1 landing, 30-45 min | Visible change on those bus lines |

Only four are real. Idea 4 has the biggest number but needs two things first: a count of how many of the 97 sampled saves are quiet in this way, and Anita's yes on the changed figures.

**The count that proves or kills idea 1, and sizes idea 2:** one New York load on master, logging for each worker:
- when its city data is open and when the network arrives
- how long `table_summary` takes
- how long it waits at line 807 in each round

- **Kill idea 1** if the table takes under 3 s, or the gap before the network is shorter than the table.
- **Kill idea 2** if the waits on the worker that finishes last add up to under 5 s.

This is one bench run, about 5 minutes, plus about 10 to add the logging.

**Recommendation:** make that count the next task. If both ideas die, stop looking for speed in New York's calculation. Then time a real middle save with a realistic download, since that is closer to what most players wait for.

Nothing here is proven to be worth more than about 10% on ordinary saves.

VERDICT: PASS - one cheap count is worth doing (workers waiting during a load, about 5% each for two fixes); nothing is proven above about 10%
