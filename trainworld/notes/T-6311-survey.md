# T-6311 survey: where a stop edit's wait goes (2026-12-12, read only: ledgers, notes, code; nothing run)
## 1. Stop-edit waits now against 0.4.7 (NYC, ms, edit_bench rows in notes/edit-ledger.jsonl)
0.4.7 = runs 65f0134b, 67426dfa (11-25, 3-5 h after v0.4.7's commit 8d70fe09b), 3 samples, first in brackets. Now = t6273b
(T-6273's tree) / t6275 (4dbe9aec + T-6275, no T-6273), lone samples; no master run holds both.

| row | 0.4.7 | now | verdict |
|---|---|---|---|
| stop click removed: line path | 616-644 (608-633) | 464 / 567 | within 20% |
| stop click added: line path | 641-685 (651-756) | 628 / 734 | within 20% |
| stop click: panel rows | 101-146 (97-152) | 209-275 | 1.6-2.2x (marker itself changes at the click) |
| stops: order changed, network | 185-330 (204-446) | 518 / 878 | 2-3x |
| group panel: drop an end stop | 184-276 (276-336) | 1443 / 594 | 2-5x |
| group panel: drop a middle stop | 135-138 (125-135) | 599 / 608 | 4.4x |
| group panel: end line here | 237-342 (204-342) | 878 / 772 | 2.5-3x |
| stop reorder (setStops swap) | 92-124 | 1023 / 1238 | other edit since T-5684 kept hand order (T-6273 diagnosis); judge it on orderStops |

- "shows" was 6-48 ms on every row in 0.4.7 (a guessed path drawn ahead); T-6075 (12-10) turned that off on purpose
  (`LINE_PATH_AHEAD`), so only the network column can meet the goal. How sure: 0.4.7 good; now lone first-of-game samples
  (1.5-3x later ones, T-4293; end drop 1443 vs 594). 12-10's ribbonSlots/corridors added about 450 to every line-moving
  network (T-6273 diagnosis); plan 3, T-6273 and T-6275 took back about half.
- Asia 0.4.7-era: rm 965, add 968, order 550, end drop 470, mid drop 595, end line 638; none since 12-09. Tokyo, Belgrade:
  no stop-edit run on any build; perf_bench's edit (a station removal) read 0.4 / 0.7 / 1.9 s on v0.4.7, 1.5 / 1.8 / 3.4 s
  on the 12-12 beta (NYC / Tokyo / Belgrade, before plan 3, T-6273, T-6275).
- Complaints (feedback-sort-2026-12-12.md:77): 1796822222 (1,777 stations, 154 routes: 10-20 s per stop, 5-10 s more for
  the path, quick clicks hang), 1796881829 ("saving stops" minutes per stop); the other three there are not stop edits.
  Build unknown (12-09/12-10; beta reports were labelled v0.4.7.2). 15-30x any bench row: clicks queued behind work
  the bench never times (2.7).
## 2. Where the wait goes (stop click added about 630-730; panel stop edits 520-880)
1. Page after the worker (clockClient.ts#takeStateNow, renderer.ts#setNetwork, draw): 200-250, measured on a station
   removal (T-6261: shows minus worker total); never split.
2. Sim apply: an added stop prices every slot (T-6123, native: click 0.20 s, hover 0.16, Sort stops 2.99) in
   wasm/lines.rs#toggle_stop -> platforms.rs#choose_runs_in; every stop op also runs crossovers.rs#run_line_turnbacks_core
   (two sketches, lay_line, #with_detour_offer). Guessed 100-200 added, 50-100 removed (added-removed gap 160-170).
3. Network lines (clockMain.ts#stateSteps `buffers`): ribbonSlots.ts#ribbonSlots 70-170 after T-6273 (measured);
   corridors.ts 107, steadyBeside 84 of it, and network.ts#networkSteps' rest about 130 (T-6275, station removal: guessed here).
4. Rows state, clockMain.ts#sendRows -> #buildState(true): guessed 50-100. 5. clockDemand.ts#editSteps boarding: 13-135 (T-6261).
6. Panel stop ops (dropStop, endLineAt, orderStops) get no rows first (clock.worker.ts#handleEdit, `msg.rows` only), so
   their panel waits for 3-5; then world.ts#edit:244 sends finalizeLineCrossovers.
7. Not benched: with the clock running, demand's snapshot 500 ms after an edit (clockDemand.ts#scheduleSnapshot), its trips
   and boarding, and the hover's `clickPath` (every slot priced) sit between clicks. Guessed to be the players' 10-20 s.
## 3. Candidate fixes, biggest first
- A. Panel stop edits go rows first, as a stop click does: panel at about 250 instead of 520-1440 (50-80% of that wait;
  line path 0%). Keep the finalize (world.ts:201 skips it on `early === "rows"`). 45-60 min Opus. T-4451 is the same
  idea for other ops. Figures: no.
- B. Page's 200-250: split it (`--steps` takeMs, setNetMs, long tasks); if whole uploads, patching might save 100-125,
  15-20% of a stop click. Guessed; no task until measured. Figures: no.
- C. Sim apply of panel ops: drop a middle stop went 135 to 295-537 before 12-10's network rise, so 150-400 of apply or
  rows grew since 0.4.7 (turnbacks, T-5674, T-5684). 10-30%, guessed; measure (`work`) before a fix. Figures: maybe.
- D. Bound the stop click's slot search on existing track (T-6123's option 2): an added stop's apply 100-200 to perhaps
  30-60, 10-20% (about 0.55 s after); hovers and Sort stops gain most. 30-45 min. Overlaps T-6282 (same cycle router,
  fail fast) and T-6283 (Sort stops). Moves the chosen slot rarely (a new crossover the bound ruled out): her call.
- E. Hold demand's snapshot while Edit stops is open, sent when editing ends or after about 3 s idle: 0% on the bench,
  possibly most of the players' 10-20 s on bursts (unmeasured). Trips update later, figures the same; visible, her call.
## 4. Tasks I'd file (and, 10 min, the orchestrator retargets the reorder row on orderStops: T-6273 diagnosis fix 1)
1. Time stop edits on NYC, Tokyo and Belgrade against 0.4.7: edit_bench `--save` perfbench/saves/t3939-standin-13zones.save
   and belgrade-df9whrkk-r1.save, master and dist v0472 (`--url`), `--steps --runs 3` (Belgrade's final 10-14 min a
   game). Joins T-6311 as step 1; checks T-6275's goal too.
2. Panel stop edits send their rows before the network (A). Follows task 1; T-4451's pattern.
3. Stop click prices slots with a bound on existing track (D). Follows T-6282; her OK first.
4. Edit bench times quick stop clicks with the clock running (then E if it shows). Follows T-5873's tooling freeze.
