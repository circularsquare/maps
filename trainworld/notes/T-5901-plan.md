# T-5901 plan: line riders count only what demand put on the line

I couldn't save the plan file because file writing is turned off in this session, so the whole plan is in this message. It was read against master 34383ae06 and nothing was run. It touches no row of docs/track-rules.md (demand and the boarding account only).

## What the code shows (this corrects notes/T-5899.md)

The panel's extra riders have two causes. The investigation found the second and missed the first, and the first is the bigger one on Bus 7.

1. **Demand holds a frequent bus to the room of one bus every 4 minutes.**
   - T-4224's bus wait floor is built into the graph's frequency: a bus's `headway(l)` is at least 4 minutes (sim/src/demand/kernel/search.rs:362-365), and `rn_tph = 60 / headway` (:464-467).
   - The capacity hold and the left-behind wait both read that floored number as the line's real vehicles an hour: `g.rn_tph[run].max()` in `capacity_fit` (kernel/stalls.rs:222) and in `left_behind` (:61).
   - So Bus 7, at 110 buses an hour, is held as if it ran 15, with 1/7 of its real room.
   - The spec says room should not change: docs/demand-kernel.md:216 "its real minutes and room are unchanged", and notes/T-4224.md:191 "Capacity and the track side keep the real headway". Her approved trade-off (T-4224.md:56-57) was "adding buses still adds room but no more riders".
   - The other four room readers already use the real headway: assign.rs:551, api/solve.rs:352, everyday.rs:2651, intercity/selection.rs:1547.
2. **`arrive` switches to the uncrowded first pass at any stop where the hold cut even 0.1%.**
   - `arriveOf` (app/src/workers/demandProtocol.ts:146-149) is `board < 0.999 x rounds ? max(free, board) : board`.
   - The uncrowded count includes riders the crowding rounds moved to other routes. Demand already counts them there, so the clock boards them a second time on any line with room.
   - The note's mechanism is wrong. The hold does not remove a cut trip from every line on its route. `cap_loads` (stalls.rs:313-321) cuts each stop's boardings only by that line's own queue. The pair cuts (everyday.rs:2538-2575) scale trip shares, not stop loads. So Bus 7's board being below rounds means Bus 7's own queue cut it, which is cause 1.
3. **Fares and profit were never inflated.** Income comes from demand's riders (clockWorked.ts:225-264 `pay`, from game/moneyRules.ts:88 `incomeFor`). The clock's account only times the payments within the hour (clockMoney.ts:650-653). What's inflated is what the clock counts: riders, average load, "leaving full", and riders turned away.

## 1. Simplest model and invariant

**Invariant:** at every stop, `arrive - board` equals the riders demand's hold turned away there because this line's own vehicles were full, counting the vehicles its timetable actually runs.

- **(a) One owner for a line's vehicles an hour: `Network::line_tph(l, period)` = 60 / `line_headway_min[l][period]`.** Every room and crowding figure reads it. The bus 4-minute floor stays in `rn_tph`, which only the wait and a stop's split between lines read (that is T-4224's design).
- **(b) `arrive` = the boardings before the hold.** The worker already keeps that number once per population, in `boardsOf(a).rounds`. `figures()` works it out as `board + max(0, rounds - board)`, taken before the `extra` and `delta` loads are added. It is a plain sum, so parts add up linearly. The fallback to the uncrowded pass, the 0.999 threshold, and the page's separate re-working of `arrive` all go.

**Why nothing simpler works:**
- Setting `arrive = board` (dropping arrivals) would also meet the invariant. It removes her T-1255 platform crowds: a full line would stop showing the riders its trains turn away.
- Fixing (b) alone leaves Bus 7 inflated, because the hold still cuts its real riders against room that doesn't exist, and `rounds` puts them back.
- Fixing (a) alone leaves the 0.999 jump for any line cut a little at its peak.

**Rejected: storing the cut in Rust next to `rn_board` in `cap_loads`.** It is the same number as `rounds - board`. It would need a WASM export, a snapshot field and a stand-in reader, and `rounds` would still be kept for the hold's input. That makes two copies that could disagree.

**On the edge, her rule, not this task:** the hold's own queue still takes `max(free, rounds)` riders, "everyone who would ride if the trains had room" (docs/demand-worldwide.md:836-839, T-1255). A feeder next to a full line can still be cut by riders the final rounds sent elsewhere. The invariant still holds, because that cut is this line's own queue. Changing it changes her rule.

## 2. Steps (one landing)

1. **sim/src/demand/network.rs:** add `pub fn line_tph(&self, l, period) -> f32` next to `rated` (:131-134). Its doc says it is the timetable's vehicles an hour, and that a bus's wait floor never sets room.
2. **kernel/stalls.rs:** in `left_behind` (:60-64) and `capacity_fit` (:222-226), use `let tph = net.line_tph(l, p.period) as f64;` and skip the line unless `tph > 0.0 && tph.is_finite()`. Delete the T-842 comment about taking the max over the run (:60). It no longer applies.
3. **Point the four existing copies at the helper:** assign.rs:551 (`crowd_factors`), and `load_of_crush` in api/solve.rs:352, everyday.rs:2651 and intercity/selection.rs:1547. The arithmetic is the same, so no figure moves there.
4. **kernel/tests.rs:** new test `a_frequent_bus_is_held_to_its_own_room`.
   - Fixture: `common_test_net(&[&[0, 1, 2]], &[60.0], &[2.0])` (:15), made a bus by its crush, as at :245.
   - Set the boardings so the busiest hour is about 3 times what 15 buses carry and under 0.8 times what 60 carry.
   - Assert `!capacity_fit(...).any` and `left_behind(...).1.left == 0`.
   - The test must fail on master.
5. **app/src/workers/demandWorkerTools.ts, `figures()` (:232-239):**
   - Right after `board` is summed (:232), and before `extra` (:233) and `delta` (:235) change it, sum `rounds` with a new helper `beforeHold(ctx, cs, q, pick)`. `comeRaw` (:173-175) uses the same helper for its second half.
   - `turned = max(0, rounds - board)`, then `arrive = board + turned`, as f32, and as f64 in `exact.arrive` (:286-290).
   - Remove `free` and the `come` tuple from this function (:237, :288, :293-295).
6. **demandProtocol.ts:**
   - Delete `arriveOf`.
   - `ExactParts.come` (:201) becomes `arrive: Float64Array`.
   - Delete the result field `come?` (:604-606).
   - Rewrite the doc comment on `arrive` (:553-556) to state the invariant.
   - `comeMax` stays; the hold's input still uses it.
7. **demandSums.ts:** `arrive = sum((r) => r.arrive, (e) => e.arrive)` (:382-383). Drop `come: _c` (:380) and the `arriveOf, comeMax` import (:14).
8. **sim/src/track/boarding.rs, comments only:** at :236-238 and :649-652, say the extra arrivals are "riders demand's hold turned away there". The code already reads `max(board, come)` (:1820).
9. **Docs:**
   - docs/track-and-service.md, "Arrivals" (:2772-2776) and "Riders go another way" (:2804-2806).
   - docs/demand-kernel.md step 7 (:499-508): one sentence that the hold and left-behind use the timetable's vehicles an hour without the bus floor, and that the account's arrivals are the boardings before the hold.
10. **checks/lib/reads.mjs:** new read `ridersVsDemand`. For each line by name: the panel's riders (game/today.ts:293 `today`), demand's `ridersPerDay` (as `trips` reads it at :512-521), and the weekday's total of `arrive - board` (game/demand.ts:38).
11. **Changelog:** one `--fix` item, with the note `fixes T-5901`.

## 3. Readers, from a search, with owners

**A line's vehicles an hour.** Owner: `Network::line_tph`.
- Switched to it: stalls.rs:61, :222; assign.rs:551; api/solve.rs:352; everyday.rs:2651; intercity/selection.rs:1547.
- Stay on `rn_tph`, by design (the wait and a stop's split between lines): search.rs:362-365, :464-467, :2579, :2653, :3558-3559; assign.rs:441; fans.rs:54.

**`arrive`.** Owner: `figures()`, demandWorkerTools.ts:236-239.
- Made or sent: demandWorkerTools.ts:293, :296; demandWorkerSolve.ts:754-755; demandSums.ts:383.
- Carried along unchanged (linear): demandSums.ts:584, :673, :711, :736, :832, :866, :906; demandSteps.ts:57-73; game/demand.ts:38.
- Read: game/boarding.ts:47-55, :82, :137; clock.worker.ts:998; protocolEdits.ts:499; sim/src/track/boarding.rs:653-671, :1820.

**`boardsOf(a).rounds`.** Owner: whichever code calls `cap_with_external`, which sets it right before.
- Set: demandWorkerSolve.ts:176; demandWorkerTools.ts:512, :520, :534.
- Cleared: demandWorkerSolve.ts:163, :210, :258; demandWorkerTools.ts:392.
- Snapshots: demandWorkerAside.ts:54-56, :85-86; demandShown.ts:47-49.
- Read: demandWorkerTools.ts:174, and now `figures`.

**Unchanged, the hold's input under her T-1255 rule:** demandWorkerSolve.ts:178-188, :310-312; demandWorkerTools.ts:173-180, :536-544.

## 4. Deletes

```
app/src/workers/demandProtocol.ts      arriveOf (:143-149); result come? (:604-606); ExactParts.come (:201, becomes arrive)
app/src/workers/demandWorkerTools.ts   arriveOf import (:12); free and the come tuple in figures (:237, :239, :288, :293-295)
app/src/workers/demandSums.ts          arriveOf/comeMax import (:14); come: _c (:380); the non-linear arrive branch (:382-383)
sim/src/demand/kernel/stalls.rs        max of g.rn_tph over the run and its T-842 comment (:60-61, :222)
assign.rs:551, api/solve.rs:352, everyday.rs:2651, intercity/selection.rs:1547
                                       the four inline 60 / line_headway_min copies, replaced by line_tph
```

## 5. What the player will see

- **Line panels:** on lines that feed a crowded line, and on buses running more often than every 4 minutes, Riders, average load, "leaving full" and riders left at the stop come down to the trips the game calculated.
- **Demand's own figure for those buses goes up:** they get their real room and shorter left-behind waits. On her Delhi save, Bus 7's panel drops from 628k and demand's Bus 7 rises from 238k, so they meet in between. They won't meet at the "about 240k" she was told.
- **Fares and profit for those buses rise too,** because they always followed demand's riders.
- **Full radial lines** like Line 6 show fewer riders turned away at the platform.
- **Unchanged:** rail, trams, ferries, and buses every 4 minutes or less often keep the same trip figures.
- No new player text.

## 6. Edit time

Fine:
- `line_tph` is one lookup, replacing a max over the run.
- `figures()` gains one pass over the stops and sends two fewer arrays per shared period.
- No whole-world scan inside a loop over stops, pairs or lines, no skipped cache, and no whole-save work per edit or preview.

## 7. Derived state

Nothing new. `arrive` is worked out on read from `rounds`, which is already stored.

Unchanged and harmless: the places that forget a period (demandWorkerSolve.ts:29, :231; demandWorkerTools.ts:334) leave `rounds` behind. Every reader picks only the populations solving that period (`solvesQ`), so the stale value is never read.

The market window (`delta`) and a shared period's market (`extra`) still carry loads only, so their own cuts are not in `arrive`. That is the same as today.

## 8. Production files

- sim/src/demand/network.rs
- sim/src/demand/kernel/stalls.rs
- sim/src/demand/kernel/assign.rs
- sim/src/demand/api/solve.rs
- sim/src/demand/everyday.rs
- sim/src/demand/intercity/selection.rs
- sim/src/track/boarding.rs (comments only)
- app/src/workers/demandWorkerTools.ts
- app/src/workers/demandProtocol.ts
- app/src/workers/demandSums.ts
- checks/lib/reads.mjs
- docs/track-and-service.md
- docs/demand-kernel.md
- Test: sim/src/demand/kernel/tests.rs

**Overlap with open trees:**
- t5900 has committed edits to everyday.rs (:629-657), demandProtocol.ts (:173-178, :405, :539-548) and track-and-service.md (:2506). These are different hunks from this plan's.
- t5677 has an uncommitted edit to track-and-service.md at :1564, also a different section.
- No conflict, so this can launch now.

## 9. Done command and tests

**Commands:**
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (full suite, because the change moves room)
- `npm run check --prefix trainworld/app`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then one `node trainworld/checks/play.mjs` run on artifacts/trainworld/scratch/bus-ridership/fetched/delhi-day244.save: demand final, a full clock day, then the `ridersVsDemand` read
- `node trainworld/checks/gates.mjs --change fix`

**Done when:**
- The new Rust test passes, and fails on master.
- On the Delhi save, every line with at least 10k demand riders a day has panel riders no more than demand riders + its day's `arrive - board` + 3%.
- Bus 7's `arrive - board` is under 5% of its demand riders.
- The report gives Bus 7 and Line 6 before and after: demand riders, panel riders, and `arrive - board`.

**Stop rule:** if Bus 7 still misses after both fixes, report free, rounds and board per period at its interchange stops.

**Fixtures:** kernel/tests.rs:15 and :245. For a whole-population test, the template is `riders_are_held_to_the_trains_room` (api/tests.rs:473).

**Budget rows:** "Trip figures, sim" (`--full`) plus "App logic" (one game run). No benchmarks. The orchestrator runs the NYC figure diff at landing, and should also pull Delhi's Bus 7 and Line 6 figures for her.

## 10. Estimate and builder

- Similar fixes: T-5827 (+55/-44) took 61 minutes and T-5127 (+133/-108) took 79 (launches.jsonl:501, :506, and landings.jsonl).
- This one is about +80/-45 plus a WASM build, the full Rust suite and one big-save run: **75-90 minutes**.
- **Builder: Claude Opus, not Neon.** This is demand-model work, not track; docs/orchestrator.md:14 makes Opus the default here. Neon does the adversarial review once the code is written (:16).

## For Anita (to relay)

The "about 240k" in her T-5899 ask was wrong. Demand had been holding Bus 7 as if a bus came every 4 minutes, which goes against her own T-4224 call that adding buses still adds room. After the fix, demand's Bus 7 goes up and the panel comes down to meet it. Her "leave the rules alone" was given on the old number, so when this lands she should see the new Bus 7 and Line 6 figures. Possible follow-up task for her: whether the hold's own queue should stop counting riders from the uncrowded first pass (her T-1255 rule).

Plan check: PASS (two causes found in the code, each fixed by one owner; no new stored state)
VERDICT: simplest
