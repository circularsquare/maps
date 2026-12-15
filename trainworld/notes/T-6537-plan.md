# T-6537 plan: trains stand a turnaround only where they turn

**Build landing 1 with the fixes in the "gaps" list of notes/T-6537-check.md (Neon, PASS WITH FIXES, 12-14); where they differ from this plan, the check wins.**
**Settled 12-14 (orchestrator 12):** the numbers per line in `lines_info` get one named constant in Rust that the binaries and tests read, in place of the hard-coded 22s. Landing 2 (the router pricing a carry-on end) is not built: Anita settled on 12-02 (T-5233) that trains turn back where they can. Riders stay on through an end where the train carries on (Anita 12-14: "yep they should definitely be able to stay on past the station"): the boarding code and the trip search both read `carries_on`. The builder first finds where each decides this (the plan did not check the trip search); if it adds over about 40 minutes, stop and report so it becomes its own landing. Starts after T-6462 and T-6201 land.
**Settled 12-15 (orchestrator 8):** the builder found riders staying on is 60-90 min (demandPack.ts splits asymmetric runs and clears both wrap connections; kernel/search.rs and boarding.rs each decide it; findings in notes/T-6537.md), so it is its own task, T-6632 {after:T-6537}. Landing 1 builds without it: riders still disembark at an end where the train carries on, as today. Everything else in Landing 1 is unchanged.
**Settled 12-15 mid-build (orchestrator 8):** (1) Dwell at stops comes from Rust's `line_dwell_split` through the packed snapshot (`LineSvc::dwell_stops`, a 25th `lines_info` column `stopDwellS`, `LINE_INFO_STRIDE` 25), read by the line and bus inspectors (`RoundTrip`, `BusInspector.tsx`), in place of a TS stop count that missed return-only stops: one place decides dwell. (2) t5695 cases 2-3 expect one dwell plus one turn at the end that reverses (+120 s when the turnaround rises): follows from the goal. (3) Helsinki: Lines 15, 47, 47a, 61 change too, each checked to carry on without reversing at that end; running-time drifts under 0.01 s accepted. (4) The new page-error check fails only on errors master doesn't have.

Against master 575a7abd6 (12-14). Read only: nothing was built or run, and figures marked "worked out" are arithmetic on line62-diag.md's numbers.
Sim paths are under `trainworld/sim/src/track/`, app paths under `trainworld/app/src/`.

**Two landings.** Landing 1 (this task, about 85 min) does everything she reported: the wait, the badge, length, speed and running cost, at every end of every line. No route changes.
Landing 2 (its own id) makes the router price the same wait. It can change which way normal lines go, so it waits for her answer (last section).

## Model and invariant
**Each end of a built line has one stored fact: do trains carry on there, or is the turnaround used? Every reader of the end's wait asks it. Every reader of the line's length adds up the runs trains really make.**

- `LineSvc` gets `carries_on: [bool; 2]` (end of run 0, end of run 1), written once in `build_line`, beside `Run::turn` and `Run::ends`, which hold the same kind of fact for turns partway.
- True where the last entry of one run goes forward into the first entry of the next **and** no turn near that end uses its turnaround. Always true on a circle, never on a balloon.
- The second half matters. `TurnState` (net/validate.rs) already lets a train stand its turnaround at the platform and reverse further on for nothing: a tail track, a crossover past the platform, or a
  turn lent by a station that can't turn trains. Those ends go forward too, and they do turn. So `RUNS_ON` in `line_run_rows` ("goes forward here") is not the test, and using it would take the wait off every tail track.
- `LineSvc::lap_m` is the length of the runs that carry trains, added up.

**The general rule is sound for the wait, the badge and the money.** The concrete reason for a narrower step is only in the router (see Landing 2).

### The three models
1. **Store it as a loop at the edit: loses.**
   - The player would see: the ends go, so the line can't be extended from them; the first stop is listed twice; the Loop rows and the One way / Both ways switch appear; stops are renumbered on an exact line; a station
     served both out and back becomes two rows. "Round trip" becomes "Lap".
   - A later edit that reverses again has to open it, and choose which stop is the end. The line would flip between the two forms as stops are clicked. Line 36 is a loop she opened on purpose; this would close it again.
   - It covers only lines with no reversal at all (8 of her 55). The 5 that carry on at one end keep the wrong wait.
2. **Store it with the line in the save: loses.** The path already says it, so this is a second copy that every re-route, track edit, undo and old-save load has to keep right.
3. **A helper asked in each place: loses narrowly.** The answer needs the turn walk over both runs, and `close_stand` is asked per trip and per timing pass.

**Chosen: 2's one fact, kept where 3 would work it out.** The service is rebuilt from the path whenever the path changes, so the fact can't go stale and no save changes.

## What the player will see
- **Line 62:** no turning badge, trains wait 30 s at Vana-Lõuna and Tatari. Round trip 572 s to 272 s, distance 0.14 km to 1.5 km, average speed 5 to about 20 km/h (worked out).
- **Its running cost goes up a lot.** It was charged for 276 m of a 1,503 m lap, so each lap costs 5.4 times as much. With 2 trains it also runs about twice as many laps, so a day costs about 11 times as much
  (worked out). A line set by headway pays 5.4 times as much, with fewer trains needed.
- **Her 8 loops (7, 9, 35, 36, 37, 53, 54, 62)** lose 300 s a round trip at the default times. The 5 one-ended ones (6, 17, 25, 39, 41) lose 150 s. Lines set by train count run more often, so riders, crowding and waits on shared track move.
- **Ordinary there-and-back lines, Terminals, tail tracks, lent turns and balloon loops keep their turnarounds, round trips and turning capacity to the bit**, except where they share track with one of the 13.
- **Their length and cost can move a little.** Both runs are now counted. Same track both ways gives the same figure; a line that runs past its end to turn now pays for that stretch, and one that goes out by a longer way than
  it comes back pays for what it runs. Length shown is half the round trip, or the whole lap where trains never turn at an end.
- A line set by headway still waits out what its timetable leaves over at its ends, as now. That is a timetable wait, with no badge.
- The line panel's "Turning at the ends" counts only the ends that turn and is hidden at none; the normal stop time there goes into "Dwell at stops".
- One more wrong figure goes with this: the profit estimate charged a one-way loop for two laps.
- **No new text.** Changelog: one `--fix` item on loops without a turn, one on running cost. File an `ack:` for her, since cost and capacity rules change.

## Old saves
Routes are not re-chosen: nothing in Landing 1 is read by the router. Timings, capacity, length and cost are worked out again by the service as the save loads. Owned trains stay.
**To prove in the test, not assumed:** lines set by train count keep the save's trains per hour (`rates_from_save`, world/load.rs `resettle`), which were settled on the old round trip. Read the rate after loading her save. If it is
still the old one, settle the lines whose rate no longer fits their count on load, as `stale_weekend_lines` does for weekends. If that takes more than one function, stop and report.

## Changes, sim
1. **service.rs**
   - `LineSvc`: `carries_on`; `runs_on(net, r)`, the forward test alone; `after(r)`, the run that follows run `r` (itself on a loop, else the other); `lap_m`.
   - `close_stand` takes the run: the dwell where it carries on, else the turnaround. No test of the loop kind. `round_trip_at` / `round_trip_of` take both stands.
   - `end_places`: 1 where it carries on.
2. **service/build.rs**: `build_run` also hands back whether the run used the turnaround of the end it left from (an end turn that isn't a lent one). `build_line` sets `carries_on` from that, `runs_on` and the final `lent`, read before a loop
   resets it. `build_bus` and `build_ferry` set it true on a closed route. `same_build` and `same_ends` compare it.
3. **capacity.rs `build_nodes`**: the circle's branch becomes the carry-on branch, with `after(r)`'s first entry as the way out: it holds the platform as a stopping train and makes its junction move. `turn_at` is left for ends that turn.
   `build_sections`: an entry at a run's start comes from the run before it where that one carries on (today circles only). The joining of sections across the end stays for circles: an open line's two runs are different users.
4. **Each `close_stand` reader** passes its run (table below). Two need care: boarding/hour.rs reads the stand before run `r`'s first stop, so the end of the run before it; boarding.rs's account key takes both stands in place of the turnaround.
5. **wasm/runrows.rs `line_run_rows`, wasm/crossovers.rs `terminal_alt_ends`**: their two copies of the forward test become `runs_on`. Same flags as now: drawing doesn't change.
6. **Money and length.** wasm/money.rs `running_cost_with` and wasm/kept.rs `line_money` use `lap_m`. wasm.rs `line_dwell_split` counts each end by `carries_on`.
   wasm/snapshot.rs `lines_info` gets two numbers at the end of each row: `lapM`, and `turnEnds` (ends that turn per round trip: 0, 1 or 2). The old length stays run 0's, since the map's train table indexes by it.

## Changes, app
7. **workers/infoRows.ts, stateRowsParts.ts, protocolState.ts, clockSnapshot.ts `statsOf`, game/types.ts**: carry the two numbers as `lapKm` and `turnEnds`. `km` becomes the length shown: a loop's own lap; an open line's whole lap where
   `turnEnds` is 0; else half of it. Worked out in `statsOf` only.
8. **Cost**: `(oneWay ? 1 : 2) * km` and `2 * km` become `lapKm` in pointsRules, profitEstimate, today, stretchMoney (both places) and clockMoney `regionLines`. stretchMoney spreads a line's cost over both runs' stretches together by
   length, in place of half each: on Line 62 one run is ten times the other.
9. **Speed and times**: schedule.tsx `AverageSpeed` is `lapKm` over the round trip minus `turnEnds` turnarounds, one formula for every line. LineInspector.tsx `RoundTrip` takes its turning row from `turnEnds`.
   clockState.ts `runTail` and the `moneyLag` line in clockMain.ts `stateSteps` subtract `turnEnds` turnarounds in place of two.

## Deletes
- The loop-kind tests in `close_stand`, `end_places`, `build_nodes` and `line_dwell_split`.
- The two copies of the forward test (runrows.rs, crossovers.rs).
- The loop cases in `AverageSpeed` and in `RoundTrip`'s turning row; the half-and-half cost split in stretchMoney.ts; six copies of "times two unless one way".

## Readers, from a search (tests left out)
```
close_stand    service.rs:451 (owner) 409 442 961   service/build.rs:839 961   boarding/hour.rs:98 216   gap_pass.rs:554 689
               move_train.rs:107   spacing.rs:340   timing.rs:226 538 545 583 612 717
end_places     service.rs:459 (owner) 877 1140   service/tripkey.rs:103
round_trip_at  service.rs:446 (owner)   service/build.rs:842 971   timing.rs:586
line_turn      capacity.rs:704   boarding.rs:704   gap_pass.rs:554   timing.rs:102 226   service/build.rs:263 637   wasm.rs:731
               wasm/snapshot.rs:271 277   net/cycle.rs:310 (Landing 2)   net/edit.rs:417   net/store.rs:614   save/decode.rs:662
               (timing.rs:102 and build.rs:263, 637 are turns partway: unchanged)
forward test   wasm/runrows.rs line_run_rows   wasm/crossovers.rs:1781 terminal_alt_ends   (read by wasm/platpic.rs:538, wasm/polylines.rs:608)
runs[0].len    wasm/money.rs:316   wasm/kept.rs:276   wasm/snapshot.rs:267
LINE_COL.length / lengthM   workers/clockMoney.ts:169   stateRowsParts.ts:296   clockSnapshot.ts:529   clockMain.ts:646 654 (stay run 0) 871
LINE_COL.turn  workers/clockState.ts:141   clockDemand.ts:601 (the setting, stays)   stateRowsParts.ts:296
st.km, cost    game/pointsRules.ts:186   profitEstimate.ts:59   stretchMoney.ts:138 155   today.ts:240
st.km, shown   game/achievements.ts:253 625   bridge.ts:492   ui/inspector/LineInspector.tsx:925   SchedulePanel.tsx:462   schedule.tsx:630 631
2 turnarounds  ui/inspector/schedule.tsx:629   LineInspector.tsx:228   workers/clockState.ts:141   clockMain.ts:871
row of 22      wasm/snapshot.rs:9   workers/infoRows.ts   tools/convert_legacy_saves.mjs:27   checks/: diagram-saves:58
               incremental-state-rows:147 215   t1168-layout:31   t1791-layout:27   t4153-net:142
```
The diagnosis missed: `end_places`, boarding/hour.rs, the account key, kept.rs, clockMoney `regionLines` (her cash by region), clockState `runTail`, `moneyLag`, the panel's `RoundTrip`, achievements and bridge.ts.

## Rules page (docs/track-rules.md; take the next free numbers)
- **R28**, new wording: "Each turn back costs the line's turnaround time, and a late train still stands at least 60 s; an end where trains never reverse is no turn back." Code adds `LineSvc::carries_on`.
- **New row:** "At a line's end where trains carry on without reversing, they wait only the normal stop time, and the platform counts them as stopping there."
- **New row:** "A line's length, average speed and running cost count everything its trains run, out and back."
- **New exception to R21** (until Landing 2): "Choosing a route prices every end of an open line as a turn back, even where trains carry on." The price list's "Changing ends costs one price" gets the same note.
- Also: docs/track-and-service.md (turning at a station, the round trip, running cost), docs/ui-inspectors.md (Average speed, The round trip), wiki line-capacity "Turning" and stop-times "Turning at the ends" and "Average speed", one DECISIONS.md line.

## Edit time and derived state
- **Edit time:** ok. One comparison per line built, from a walk `build_run` already does. No scan, no skipped cache, no new work per preview. `lines_info` grows by two numbers a line.
- **Derived state:** `carries_on`, written only in `build_line`, gone and rebuilt with the service. Not saved.

## Tests, in wasm/balloon_tests.rs unless named
1. **Her shape.** A long piece with two stations partway along it, the rest of the oval closing it with a third station on it, an exact open line out to the second and back by the third. Shows: both ends carry on; round trip is running plus three
   dwells; no Turning resource, and a platform hold at both ends; `lap_m` is the oval; the cost is the same line's closed as a one-way loop, per train-km and per trip. The wait and cost must fail before the change.
2. **One end only.** `teardrop_tail` or the T-5233 ring with automatic crossovers off, so the line goes round the loop at one end. One turnaround, one dwell.
3. **Back to turning.** Test 1's line edited to turn again: both turnarounds return; undo takes them away.
4. **Unchanged.** A plain line on `double_line()`, its Terminal ends, `end_line` in runs_tests.rs (turns past the platform) and balloon_tests' lent, tail and balloon cases: turnarounds as now. Those existing tests pass unedited.
5. **App:** one case each in the existing tests of stretchMoney and profitEstimate if they have one; no new test file.
- **Stop rule:** `--full` may fail only where a test asserts a turnaround at an end that carries on. Anything else: stop and report the rule it states.
- **Her save, both builds in one run:** `artifacts/trainworld/scratch/line62/survey.mjs`, copied to the builder's folder and pointed at master's WASM and the tree's, on `artifacts/trainworld/scratch/line62/fetched/trainsworld-helsinki-day-121 (1).save`.
  Print per line: stands at both ends, running time without waits, length, trains an hour. **Stop** if any line outside the 13 changes its stands or its running time without waits.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, then `agent_cargo.py wasm`, then `npm run check --prefix trainworld/app`
- One game run through `checks/play.mjs` on that save: add Vana-Veerenni to Line 62 with 2 trains. No turning badge, 1.5 km, about 20 km/h. One screenshot of the panel.
- `node trainworld/checks/gates.mjs --change fix`
- At landing the orchestrator runs the NYC figure diff. Expect little: no line of this kind was found in boblovespi's New York; T-007 was not surveyed.

## Production files, Landing 1
One comma-separated string per line, for `--files`.
```
trainworld/sim/src/track/service.rs#LineSvc#close_stand#end_places#trip_len#trip_len_var#round_trip_at#round_trip_of#run_deps_with,trainworld/sim/src/track/service/build.rs#build_run#build_line#build_bus#build_ferry#same_build#update_mirrored#probe_trips,trainworld/sim/src/track/net/validate.rs#end_turns_on,trainworld/sim/src/track/capacity.rs#build_nodes#build_sections,trainworld/sim/src/track/timing.rs#slot_stand#loss_slack#own_ends#end_waits#floor,trainworld/sim/src/track/boarding.rs#key,trainworld/sim/src/track/boarding/hour.rs#*,trainworld/sim/src/track/gap_pass.rs#*,trainworld/sim/src/track/move_train.rs#*,trainworld/sim/src/track/spacing.rs#*,trainworld/sim/src/track/world/load.rs#resettle,trainworld/sim/src/track/wasm.rs#line_dwell_split
trainworld/sim/src/track/wasm/money.rs#running_cost_with,trainworld/sim/src/track/wasm/kept.rs#line_money,trainworld/sim/src/track/wasm/snapshot.rs#lines_info#LINE_INFO_STRIDE,trainworld/sim/src/track/wasm/runrows.rs#line_run_rows,trainworld/sim/src/track/wasm/crossovers.rs#terminal_alt_ends,trainworld/sim/src/track/wasm/balloon_tests.rs#*
trainworld/app/src/workers/infoRows.ts#LINE_INFO_STRIDE#LINE_COL,trainworld/app/src/workers/stateRowsParts.ts#*,trainworld/app/src/workers/protocolState.ts#*,trainworld/app/src/workers/clockSnapshot.ts#statsOf,trainworld/app/src/workers/clockMain.ts#stateSteps,trainworld/app/src/workers/clockMoney.ts#regionLines,trainworld/app/src/workers/clockState.ts#runTail,trainworld/app/src/game/types.ts#LineStats,trainworld/app/src/game/pointsRules.ts#coverLine,trainworld/app/src/game/profitEstimate.ts#lineRunningADay,trainworld/app/src/game/today.ts#runningToday,trainworld/app/src/game/stretchMoney.ts#*,trainworld/app/src/ui/inspector/schedule.tsx#AverageSpeed,trainworld/app/src/ui/inspector/LineInspector.tsx#RoundTrip
```
Plus the docs and wiki pages above, the five checks and tools/convert_legacy_saves.mjs (22 to 24), changelog/next.json.

## Work in flight
| Task | Meets this in | Order |
|---|---|---|
| T-6462 | runrows.rs (same function), clockMain.ts | **must land first** |
| T-6201 | clockMain.ts (other functions), docs/track-rules.md | **land first**, or rebase one line |
| T-6515 | LineInspector.tsx (other function) | either order |
| T-6501 | docs/track-rules.md and track-and-service.md, other rows. No shared code: it edits spread, this reads runs | either order |
| T-6536 | repeatTrack.ts only | either order; together they clear everything she reported on Line 62 |

## Estimate and builder
**About 85 min, Gemini Neon:** sim 45, app 15, tests, full suite and her save 25. Near tasks: T-6027 (+66/-50, the turnaround in router and sim) 21 min; T-6348 (718 lines, router and walk) 45 over two runs. This one is shallower but touches about 30 files.
If it runs long, stop after the sim part is green and hand the app part (7 to 9) to Astra in the same tree. The two must land together: the row of 22 changes on both sides.

## Landing 2, to file: the router prices a carried-on end at the normal stop time (Neon, about 70 min, {after:T-6537}, waits for her answer)
- **Why it isn't in Landing 1.** Today the router charges the turnaround at every end, so carrying on never looks cheaper. Priced truly it saves 150 s, about 6 km of running at 160 km/h. On normal lines trains would then go round far
  loops again, which she reported as a bug and settled on 12-02 (T-5233: "prefers turnback crossovers over far end loops"). On that task's own test ring the loop is 6.3 km extra, about 142 s flat out (worked out), so it would be about even with turning.
- **Model.** One number per search, `end_s`: what an end stands before any turn. The dwell on an open line, the turnaround on a balloon (so balloons keep their price, and a balloon search doesn't start finding circles, which are thrown away).
  Any turn that uses the end's turnaround adds the rest, where today it is free.
- **Places:** net/cycle.rs `TurnCosts::of`, `Pass::new` (the bound `aim`), `search` (the end's stand and the close), `cycle_cost`; net/propose.rs `into_cands`; net/validate.rs `TurnState::close`; wasm/order_table.rs `HopTable::turn`, `search`, `Solve::step`.
  `real_cost_s` and `lap_price` stay.
- **Edit time is the risk.** The search's lower bound loses up to 300 s on every open line, so it looks at more track on each click and hover. Compare settled states with master in the same run through `belgrade_stop_probe` and `edit_scans_real_nyc`
  (`take_search_counts`); report both, and one `edit_bench` on NYC before landing.
- **Old saves:** stored routes stay as saved, but for lines the load already re-routes (broken, off their track, or re-split by `resplit_routed`). Others may change way at their next edit.
- Deletes Landing 1's exception to R21.

## Not asked for
1. **Landing 2's question:** "Should trains on a normal line go round a loop at the end whenever that's quicker than turning back, up to about 6 km further? Today they turn back if they can, as you asked on 12-02." My pick: yes for short
   turning loops, which players build to be used, but not for far ones, so a limit on the extra distance may be wanted. Keep today's way until she answers.
2. **Riders on a line like Line 62.** "Should riders stay on through the end of a line that just loops?" In the boarding code only loop lines carry riders on past the last stop (`simulate_with`); I didn't check what the trip search does.
   A separate task if she wants it.

## Least sure of
- The save's trains per hour on load (see Old saves).
- `build_sections` at a carried-on end: a line with both runs on one single track there is still counted as two users. Same as today.

VERDICT: simplest
edit time ok
derived state: `LineSvc::carries_on`, one writer
visible: no turning badge or 3 minute wait where trains don't turn; true length, speed and running cost, so those lines cost more
