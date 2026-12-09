I couldn't save the plan file because Write is disabled in this session, so the full plan is below. I also ran nothing; it comes from reading the code and the two Belgrade tables.

# T-5910 plan: loop lines count riders staying aboard as boarding again

Written against master ace019054, treating T-5901's tree (.tw-trees/t5901, not landed) as landed. Paths are under `trainworld/` unless they start with `artifacts/`.

## The cause T-5910 names is not in the code
- **The line panel never counts a loop's through riders twice.**
  - Riders who stay aboard at a loop's last stop go to `carry_out` (sim/src/track/boarding.rs:1945-1947).
  - They come back only through the first stop's local `Cum` (:1882-1883). From then on they exist only in that stop's queue, the loads and `gone`.
  - They are never added to `RunAccount::arrivals`. That is built from demand's `board`/`arrive` alone (:1816-1827) and stored at :1984.
  - The panel's riders are `day::Stop::boarded` (boarding/day.rs:54-56). It is summed at :206-208, sent as out[2] at :235, and read as `riders: d[i + 2]` at app/src/game/today.ts:310.
  - It telescopes `ra.arrivals[k].cum` minus the queue (day.rs:325-337). The carried riders therefore cancel out at the first stop, and each rider counts once, at the stop where they first boarded.
- **Only one total books them twice: `RunAccount::boarded`** (boarding.rs:1967).
  - Only tests read it. tests.rs:305-308 asserts the 2x on purpose.
  - The doc sentence "In the books they leave and board again there" (docs/track-and-service.md:2793) describes that total. That sentence is what led T-5901's worker to the wrong cause.
- **The data points to the day being compared, not the loop.**
  - The check compared the panel's past 24 hours with demand's shown day.
  - The shown day is the **average** day by default (ui.ts:208 and :676-680; `demandView` at game/demand.ts:308; AVERAGE_DAY = 6 at days.ts:28).
  - The panel counts whatever kind of day the clock was on.
  - The same lines flip between the two Belgrade runs. Demand is the same in both, so only the day differs.

| line | demand (average day) | before (1 clock day) | after (2 clock days) |
|---|---:|---:|---:|
| 7L tram | 83,445 | 87,963 (+5%) | 78,589 (-6%) |
| 9A loop bus | 35,758 | 37,474 (+5%) | 34,170 (-4%) |
| 15 loop bus | 29,855 | 31,867 (+7%) | 26,918 (-10%) |
| 7A loop bus | 22,069 | 23,214 (+5%) | 21,093 (-4%) |
| Zemun - Nis | 8,622 | 7,635 (-11%) | 10,487 (+22%) |
| Beograd - Subotica | 10,560 | 9,849 (-7%) | 13,013 (+23%) |
| Zemun - Vrsac | 5,645 | 5,560 (-2%) | 6,141 (+9%) |
| all 254 lines | 2,384,5xx | 2,518,377 (+5.6%) | 2,222,465 (-6.8%) |

- "Before" reads like a weekday: commuter lines and loops are over the average day, intercity trains under.
- "After" reads like a weekend: commuter lines and loops are under, intercity trains over.
- 2A runs to Beograd na vodi, a shopping and leisure district, so a weekend lifts it too.
- The four trains in T-5911 are very likely the same mismatch.
- Sources: artifacts/trainworld/scratch/t5901-base/belgrade-before.md and artifacts/trainworld/scratch/t5901/belgrade-after.md.

## 1. Simplest model and invariant
- **Invariant:** a rider counts once, at the stop where they come to the platform. A line's panel riders are demand's arrivals for the kind of day being counted, minus those still waiting and those who went another way. Riders a loop carries through its first stop are never arrivals.
- **The model already stores this once.** Carried riders live only in the queue and the loads. Nothing derived needs repairing, and the sim needs no change.
- **What's wrong is the check.** It compares one kind of day's count with another day's demand. The fix is to compare like with like, in the one read that makes this comparison.
- **Nothing simpler works.**
  - A note alone would leave `ridersVsDemand` making the same mistake at the next check (T-5911 already rests on it).
  - Changing the sim would "fix" a double count that doesn't exist.

## 2. Steps
1. **checks/lib/reads.mjs, `STATE.ridersVsDemand`** (T-5901's version, t5901 tree :523-540)
   - Take each line's demand from `window.twDemand.days()[kind].view` instead of `twDemand.view()`.
   - Work out `kind` the way `dayNote` does (app/src/game/today.ts:211-212):
     - `kindIn` (holidays.ts:49) of `lineCountry(l.stops)` (:52),
     - for the local day `Math.floor(lineSeconds(w.lineStats[l.id]) / 86400)` (clock.ts:27).
   - The past 24 hours cover two local days, so work out the kind for both (day - 1 and day) and return them per line as `kinds: [yesterday, today]`.
   - If the two kinds differ, or that day has no view, return `demand: null` and `turned: null`. Never blend two days.
   - `turned` reads the same day's `board` and `arrive`.
   - Loop over `w.save.lines`, not `v.lines`.
2. **sim/src/track/boarding/tests.rs, `a_circle_carries_its_riders_round_through_the_first_stop`** (:271-309)
   - Add `b.past_day(&w.svc, 2.0 * DAY + 12.0 * 3600.0)` and assert `(v[3] - day).abs() < 0.02 * day`. That checks the panel counts the day's riders once, next to the existing `ra.boarded` ≈ 2x day assertion.
   - Copy the pattern of `past_day_holds_a_whole_day_at_any_hour` (:362-374).
   - Rewrite the doc comment (:271-272) to say the account's own total books them twice and the past 24 hours count them once.
3. **docs/track-and-service.md, section 6.6 "Each train" bullet** (:2790-2793)
   - Replace "In the books they leave and board again there." with "They are not arrivals there, so the line's riders count each of them once, where they first boarded."
4. **notes/T-5910.md** (new): the finding, the table above, and the re-run's result.
   - In notes/T-5901.md, once T-5901 has landed, change the bullet "The other 5 have turned away 0..." (:61-63 in its tree) to point to T-5910 instead of naming the loop as the cause.
5. **Re-run** (section 9). If it passes, report T-5910 done and name T-5911 as done by the same work.

## 3. Readers (each with one owner)
- **Carried riders.** Owner: `simulate_with` / `simulate_carry` (boarding.rs:1764-1782, :1795). They enter at :1882-1883 and leave at :1945-1947. They are not in `arrivals` (:1816-1827, :1984).
- **`RunAccount::arrivals`.** Owner: `simulate_carry`. None of its readers sees carried riders:
  - boarding.rs:1051, :1411, :1440, :1494-1495, :1522
  - day.rs:325 (`Stop::read`, the panel count) and :381 (`Run::advance`)
  - hour.rs:190
  - tests.rs:985, :1243
- **`RunAccount::boarded`** (the only double booking).
  - Written at boarding.rs:1967.
  - Read only in tests.rs: :305, :308, :320-321, :557, :565, :593, :631.
  - Nothing in the app or the WASM interface reads it.
- **Panel riders.** Owner: day.rs `DayKept::block` (:195-249). Path: wasm/boarding.rs:66 `today`, then today.ts:310 `riders`.
- **The demand figure the check used.**
  - `demandView = demandByDay[shownDay]` (demand.ts:308), exposed as `twDemand.view` and `twDemand.days` (workers/demandClient.ts:769).
  - The default day is set at ui.ts:208. The index is the kind of day 0-5, with 6 the average (days.ts:18-28).
  - Checks that already read `days()[k]`: t2088-ridership.mjs:179, t3303-local-fares.mjs:43 and :62.
- **A line's kind of day.** Owner: `kindIn` (holidays.ts:49), reused unchanged. The same pattern is at bridge.ts:295, today.ts:211-212, LinesTab.tsx:186, CrowdingPanel.tsx:268 and schedule.tsx:647.
- **`STATE.ridersVsDemand`.** Owner: checks/lib/reads.mjs. No code reads it; it is mentioned only in the text of notes/T-5901-plan.md:62 and :146.
- **The doc sentence.** track-and-service.md:2793 is the only copy.

## 4. Deletes
```
## Deletes
- docs/track-and-service.md:2793 "In the books they leave and board again there." (replaced by the counted-once sentence)
- checks/lib/reads.mjs ridersVsDemand: its read of twDemand.view() (the shown day) for demand and turned
- sim/src/track/boarding/tests.rs:271-272 the comment's "they count as boarding there again" as a claim about the panel
```

## 5. What the player will see
Nothing changes in the game. A loop line's panel already counts each rider once. Its riders differ from demand's trips only because the panel counts the kind of day the clock is on (a Saturday, say). The trips figure shows the day picked in the top bar, which is the average day unless the player changed it. The profit hover already says when a line's day is a weekend (`dayNote`). There is no new player text and no changelog item.

## 6. Edit time
Ok.
- No app or sim production code changes, and nothing is added that scans per stop, pair or line in the game.
- The read runs once per check call, with one pair of `kindIn` calls per line.

## 7. Derived state
None. The read works out each line's kind of day when it is called. Nothing is stored or kept in sync.

## 8. Production files
- checks/lib/reads.mjs
- sim/src/track/boarding/tests.rs
- docs/track-and-service.md
- notes/T-5910.md (new) and notes/T-5901.md
- Read only: boarding.rs, boarding/day.rs, app/src/game/{today,holidays,clock,demand,ui,days}.ts
- `ridersVsDemand` exists only in the t5901 tree, so this launches after T-5901.
- **Simpler still: fold steps 1-4 into T-5901 before it lands**, by resuming its worker. That worker owns the read and already has Belgrade loaded, so its own done check would then cover T-5910 and T-5911.

## 9. Done command, tests and fixtures
1. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test a_circle_carries_its_riders_round_through_the_first_stop`, then `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`.
2. `node trainworld/checks/gates.mjs --change tooling`.
3. One game run with `node trainworld/checks/play.mjs` on artifacts/trainworld/perfbench/saves/belgrade-df9whrkk-r1.save:
   - Use 4 cores; Belgrade's trips take about 17 min to finish calculating.
   - Build `agent_cargo.py wasm` only if the tree has no WASM build. Nothing in sim/ changes.
   - Wait for `wait.final()`, then run the clock until the read gives the same kind for yesterday and today. From a weekend that is at most 2 game days.
   - **Passes when** 2A and the four trains (Subotica, Nis, Vrsac, Zrenjanin) are at most that day's demand + turned away + 3% (and 50 riders), and no more than the earlier 5 of 254 lines fail.
   - **Stop rule if 2A still fails:** compare its `today.stops[k]` with that day's `boardings[k]`.
     - If the excess is at the first stop only, it is the loop path: carried riders reaching the count through the first stop's queue at the edges of the window, or through `gone`. Stop and report the numbers.
     - If the excess is spread over its stops, it is something else; report that.
     - Either way, no sim fix goes in this landing.
- **Fixtures:**
  - The ring: `crate::track::tests::ring_fixture`, as the circle test already uses (tests.rs:275).
  - Reading `past_day`: `past_day_holds_a_whole_day_at_any_hour` (tests.rs:362-374).
- **Budget:** the "App logic" row, 1 game run. No benchmarks and no NYC figure diff, since no figure moves.

## 10. Estimate and builder
- About 25 lines of edits. Most of the time is the one Belgrade run.
- Similar finished work: T-5423 (a check read trimmed, 29 min, Sonnet) and T-4232 (app logic plus one game run, 54 min, Sonnet).
- **About 45-60 min with Claude Opus**, because the stop rule may need a judgement about figures where a plausible wrong cause can survive, as one just did. Neon would also be fine.
- About 30 min if folded into T-5901's resumed worker.

## Seen on the way (not this task)
- **On a full loop, riders who stay aboard can be turned away at the first stop.**
  - The platform limit's `over` comes out of `a`, which includes the carried riders (boarding.rs:1925). So they are put off a vehicle they never left, and `gone` takes them off the first stop's count.
  - It needs a queue of more than about 4 vehicle-loads at the first stop. It only ever lowers a count, so it is not T-5910's goal. File it only if you want it tracked.
- **The panel shows riders for the clock's day next to trips for the day picked in the top bar.** A player comparing the two on a weekend would see the same "riders above trips". That's a display question, not a counting fault.

VERDICT: simplest
edit time ok
derived state: none
visible: nothing; the panel already counts loop riders once
gaps: T-5910's stated cause is not in the code. The five lines are very likely a check comparing one kind of day's count with the average day's demand, and T-5911 is likely the same. The same-kind re-run settles both, and the stop rule covers the case where it doesn't.
