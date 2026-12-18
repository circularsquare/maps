# T-6924 plan: a bubble's destinations from the last finished figures during a trip calculation

**Call made mid-build, 12-17 21:01 (orchestrator, to t6924):** Neon code review: VERDICT PASS (trainworld/notes/T-6924-review.md; fix any non-blocking findings in it that are real, after checking each against the code). Now run what your report left: the module tests and the full Rust suite (agent_cargo.py test --full, since this moves demand state), agent_cargo.py wasm, the TypeScript typecheck, the Berlin click check and the Asia click check on artifacts/trainworld/perfbench/saves/asianita-day633.save (a bubble's destinations during a trip calculation: seconds before and after). A failing test: fix your code and keep going; ask before changing any test's expected result, loosening a check or changing a rule. Report with Fate: done, and ask for the perf_bench memory run on asianita in your report (the orchestrator runs it).

**Call made mid-build, 12-17 21:03 (orchestrator, answering t6924's question 1):** Yes: count a population's own held commute and everyday signatures as live for flowRail, purposes and flows only, on a non-split final, with stale set as for those three. It is the plan's invariant read per population instead of per cluster, with no new state. Every other query kind stays as now. Add it to the test that shows answers surviving a new network (an untouched city answering during a local edit), and name it in your report. Question: "T-6924 review confirmed an untouched city in runEditLocal still holds the requested final but isHeld checks the whole cluster. May I count its own held commute and everyday signatures as live for the three local selection queries only on a non-split final, including flows and stale handling? I recommend yes to cover this wait without extra state. Alternative is leave this documented as the approved plan did."

**Call made mid-build, 12-17 21:29 (orchestrator, to t6924):** Heads-up: your tree had copied the main tree's uncommitted registry.json (Toronto first, no nyc), which makes her saves refuse to load and play.mjs time out with no reason. I reset it to your tree's HEAD. If your game is already running, restart your Vite before the Asia click check.

**Call made mid-build, 12-17 21:38 (orchestrator, answering t6924's question 2):** Yes. The plan assumed split solves were opt-in; since they are the default, keeping them out would miss her ask. Remove !split from localFinal for flowRail, purposes and flows (own held included), with splitRoute and popsOf using shown_mask and the existing coverage checks: a reply must only count as answered when the kept finals cover every population the question needs; partial coverage stays stale, as now. No new state. Show it on the Berlin default (split) and the Asia click check, and name this change in your report as a correction to the plan's premise. Question: "T-6924 Berlin default failed because exactSum.ts SPLIT defaults to plan even for one worker, contrary to the plan treating split=1 as opt-in. During the edit flowRail and purposes returned mask 0 stale false until final. May I remove !split from localFinal for the same three queries, including own held, letting splitRoute and popsOf use shown_mask and existing coverage checks? I recommend yes since the default and Asia need this and there is no extra state. Keeping split excluded would miss the player goal."

**Call made mid-build, 12-17 21:44 (orchestrator, answering t6924's question 3):** Yes: for flowRail, purposes and flows, a coverage failure counts as stale so the existing re-ask picks it up, with the three-kind predicate shared between worker and client from one place (no second copy). Other query kinds unchanged. Question: "Default split now passes Berlin. In demandQueries.ask, covered rejects missing or overlapping periods but late.n only counts replies explicitly marked stale. For the three selection queries when every worker has a nonzero mask yet coverage fails, may I count that existing rejection as stale too, sharing the three-kind predicate with the worker? I recommend yes for your partial coverage stays stale requirement. Alternative: leave the client unchanged, only marking empty worker replies stale."

**Call made mid-build, 12-17 22:14 (orchestrator, answering t6924's question 4):** Yes: click while the calculation is busy at any stage, local stage 0 included, keep every click assertion, and allow the same wait as loading. Time: finish the measurement if it fits; if the run's time runs out, report what you have (Fate: left: the Asia click timing) and I'll resume you. Question: "Asia opened and the Tokyo pre-edit click matched a live final, but the probe timed out before the second press: after 90 s the new calculation was busy at stage 0 (curQ always -1 there). I will keep all click assertions, trigger the click on a busy calculation stage including local stage 0 as the plan specifies demandUpdating, and allow the same wait as for loading. OK? I recommend yes, as requiring stage 1 was my extra instrumentation only. About 47 minutes left; allow more time if needed for the second Asia load and calculation?"

Written 12-17 against master 5cfe45175 by a read-only planner. Nothing here was run. Paths are under `trainworld/`.
Goals: no goal is made less true. This serves Performance 3 ("The city you're looking at loads without waiting for
the rest of the save"). Memory is no goal, but the plan raises a whole recalculation's peak (below); that figure goes to her.

## Why the earlier fixes didn't reach this case (from the code)
- **The path.** A click asks `DemandQueries.flows` -> `viaRound` -> `flowsAt`: `flowRail` and `purposes` of every
  solving worker, then `flows` of worker 0, about `target()`'s version. After an edit `demandView` keeps the old final
  (T-232), so it asks the old version with `wait: false`. The worker takes it up at its next `yieldNow()`, after each
  population pass (about 1 s; about 9 s for a market pass on Asia, T-4220), not "only between rounds".
- **The wait.** `setUpPops` has already run `held.delete(p)` and `set_network` dropped the periods, so in `query()`
  `live`, `kept` and `sameNet` are false. `flowRail` answers mask 0, `flows` null, the reply is `stale`. T-5698
  re-asks it at `staleDone()`, once every solving worker is `done` (demandClientSolve.ts): the far end comes after the
  whole solve, and nothing answers it sooner.
- **T-4265** kept per-subzone bubble sums on the page (`keepShownSums`, aux `cellModes` with `layoutSpan`). A
  selection reads per-pair state (`flow_rail_day` reads each period's `SubOut`: station OD, access entries), which it
  left in the workers by design; its notes list "a bubble selection's far end" as still waiting.
- **T-4501, T-4625**: the bare copy answers `bareFlows` only for a zone open bare (`isBare`); a zone the shown solve
  covers never is. **T-4614, T-4640**: a newly reached city's own first figures. **T-4263**: the load-time pool cut.
  **T-2762**: made `icSel`'s sum fast, not the wait before it. **T-5698**: turned "never answered" into "answered at
  the solve's end", which is the minute she sees.
- **T-5698's unfiled edge case is a different fault.** `behind` parks `wait: true` questions about a *newer* version
  (a load, estimates shown) while any job sits in `state.pending`. This task's questions are `wait: false` about an
  *older* version and never reach `behind`. Its fix is a one-line test that the pending job is of the version asked:
  file it on its own (P3).

## Simplest model and invariant
- **Invariant: a population keeps the per-pair figures of the last final it reached until it reaches a newer final;
  a question about that final reads them, whatever the solve in hand is doing.**
- **Store once.** The kept copy *shares* the final's stores (`Arc`): no copy. The new solve writes fresh stores beside
  them (round 0 replaces a `Period`, `set_network` rebuilds the layout); the old ones are freed at the population's
  next final instead of at set-up. Its label is the cluster sig `held` already uses, kept in Rust beside the copy.
- **Why nothing simpler works.** Asking sooner can't help: no worker holds the old state after set-up. A page-side
  copy (T-4265's way): per-subzone sums can't give a far end, and per-pair state at every final is tens to hundreds of
  MB to send. Answering from the running solve shows a network the map doesn't, against her words. Twin populations
  or whole kept `Period`s double graphs, loads and network copies too (Tokyo: 118 MB of period state, about 50 of it
  view state, T-3160). One pass on the shown loads (T-4220's ShownStore) is not the final's average, takes seconds a
  zone, priced 12-18 h there. Cloning at keep time copies tens of MB per edit on Tokyo; sharing costs nothing.

## Two landings (each one worker run)
- **T-6924 (this plan), the far end:** commutes (`DemandApi`) and everyday layers (`EverydayApi`), so `flowRail`,
  `purposes` and `flows` answer from the kept final. The everyday half must come too: without it the far end would show
  commutes alone and jump at the final. About 90 min, Astra.
- **New task "A bubble's trips to other cities from the last finished figures" {after:T-6924}:** the same for the
  market parts (`IntercityApi`, what `selection_rail_day` reads), so `icSel` answers too; until then the longer trips
  wait as now. About 50 min.

## Changes (T-6924)
- **sim/src/demand/api.rs:** `Period.sub` becomes `Arc<SubOut>` (`Arc::make_mut` in `crowd_in` and `cap_in`, wrapped
  in `pass` and `estimate`). `DemandApi` gains `shown: Option<Shown>`: sig, solved mask, each period's `Arc<SubOut>`,
  and an optional own layout (`sz`, `od_st`, `od_at`, station count; none means the live one). `mem_into` adds a line
  "kept final's views".
- **api/setup.rs:** `keep_shown(sig)` (replaces any older copy: `Arc` clones of every solved period's `sub`, clones of
  `od_st`/`od_at`, a few KB), `drop_shown()`, `shown_sig()` (empty when none), `shown_mask()`. `set_network`, before
  its layout rebuild, and `warm_up` (solve.rs) move the live `sz`/`od_st`/`od_at`/station count into a copy that has no
  own layout (a move, nothing copied).
- **api/flows.rs, api/views.rs, api/readers.rs, api/pass.rs:** one private accessor gives subzones, `od_st`/`od_at`,
  station count and each period's `SubOut`, live or kept. `flow_rail_day`, `flows_day`, `purpose_timing_in` and
  `cell_modes` read through it, one body each, and so do the helpers they call that read `self.sz`, `od_st` or `od_at`:
  `selection` and `sub_od` (from `flow_rail_day`), `far_reach` (from `flows_day`), `modes_cells` (from `cell_modes`).
  Each takes the accessor's layout instead of reading the live one, so `shown_*` holds after a layout change.
  `with_weights` (readers.rs) builds its `DemandApi` with `shown: None`. New exports `shown_flow_rail_day`, `shown_flows_day`,
  `shown_purpose_timing_day` call those bodies on the kept source; the live exports keep their signatures.
- **sim/src/demand/everyday.rs:** `Period.probability` becomes `Arc<Vec<[f32;2]>>` (`make_mut` in
  `crowd_with_external` and at both writes in `cap_with_external`; built in `solve`, `estimate`); `edge_pair` becomes `Arc<Vec<u32>>` (`index_edges` writes
  through `make_mut`; `set_network` swaps in a fresh one instead of clearing). The same `shown` slot (sig, mask, each
  period's `probability`, `edge_pair`) with the same four methods; `selection_parts` reads through a source; new export
  `shown_selection_sparse_day`; `mem_into` line.
- **app/src/workers/demandWorkerState.ts:** `holdFinal(p, sig)`, the one way to set `held`, also calls `drop_shown()`
  on a `DemandApi` or `EverydayApi`. The four `held.set` sites use it (`solved`, `runEditLocal`, `runEarly`,
  `planJob`'s noise keep).
- **demandWorkerTools.ts `setUpPops`:** first per population, where `held.delete(p)` runs: a `DemandApi` or
  `EverydayApi` holding a final calls `keep_shown(held.get(p))`. The aux never holds one.
- **demandWorkerQuery.ts `query`:** `shown` = not the aux, not `live`, the round asked is `at.rounds`, and the zone's
  commute's `shown_sig()` equals `cl.sig`, and its everyday layer's too if it has one (never a partial answer).
  `flowRail`, `purposes`, `flows` read the `shown_*` exports then, mask `shown_mask()`. `stale` (set in `sendMessage`
  for every kind) counts `shown` as holding the version for those three kinds only: an `icSel`, station or trip reply
  about the old version stays `stale`, so T-5698's `staleDone` re-ask still reaches it. Split solves (`?split=1`) stay as now. The comment above `query` says what it does: taken up
  at each pass's yield.
- **docs/demand-runtime.md**, paragraph "Stations, selections, transfers...": a selection's far end about the final on
  screen is answered from each population's kept copy of it until its next final (T-6924).

## Readers, from a search (owner in bold)
- **`Period.sub` (DemandApi):** api/flows.rs:60; api/readers.rs:109, :127; api/solve.rs:98, :159 (w), :168, :200 (w),
  :255, :257; api/views.rs:42-48, :70, :71, :106, :110, :246; api.rs:308; trip/tests.rs:216, :496; built at
  api/pass.rs:121.
- **`DemandApi.sz`/`od_st`/`od_at`:** written at api/setup.rs:255-258, :274 and api/solve.rs:34-37 (`warm_up`); about 90
  reads (api/*, everyday.rs 16, kernel/mode.rs 13, trip.rs 5, t720.rs 3, tests) read the live layout, unchanged,
  except those on the far-end path, which take the accessor: api/flows.rs:31 (`selection`), :52, :61, :96-98
  (`flow_rail_day`), :143 (`flows_day`), :373 (`far_reach`, called at :268); api/pass.rs:144-145 (`sub_od`);
  api/views.rs:39, :65 (`purpose_timing_in`), :181 (`modes_cells`, called at :130, :168). Not on it: pass.rs:75,
  :137-138 (the pass itself), views.rs:235, :247, readers.rs:105, :126, :316. Struct built at api/readers.rs:247
  (`with_weights`).
- **`everyday Period.probability` (EverydayApi):** everyday.rs:1049, :1678, :2263, :2324 (w), :2335, :2389 (w,
  `cap_with_external`), :2416, :2419 (w, `cap_with_external`), :2426, :2565, :2590, :2795, :2925; everyday/tests.rs:172, :551.
- **`EverydayApi.edge_pair`:** everyday.rs:1042, :1043, :1154-1157 (w), :1669, :1972, :2088 (w), :2777, :2916;
  everyday/tests.rs:544.
- **`held` (demandWorkerState.ts):** set at demandWorkerSolve.ts:81, :536, :571, demandWorkerPlan.ts:373; deleted at
  demandWorkerTools.ts:71 (the keep point), demandWorkerPlan.ts:49, demandWorkerPacks.ts:249, demandWorkerSolve.ts:498,
  demandWorkerAside.ts:278; read via `isHeld` at demandWorkerQuery.ts:166, :498 and in demandWorkerPlan.ts:248-501.
- **Live exports getting a `shown_` twin:** demandWorkerQuery.ts:253, :257, :260, :265, :369; sim/src/bin/
  start_difficulty.rs:70; api/readers.rs:342; api/views.rs:16, :22; api/islands_tests.rs:125, :271, :284;
  everyday/tests.rs:517. **New `shown_*`:** read only in demandWorkerQuery.ts `query`.

## Deletes
- None. T-5698's stale re-ask (`staleDone`, `retryStale`) stays: the longer trips and other panels use it, and so does
  a far end with no kept copy (a split solve, or more than `KEEP_VERSIONS` newer versions).

## What the player will see
Click a bubble while trips are being calculated, and its destinations (the far end on the map and the trip purposes)
show at once, within the worker's current pass: about a second, up to about 9 s during a market pass on her Asia save.
They are the numbers the click gave before the edit. When the calculation ends they change to the new figures, as the
bubbles do now. Trips to other cities from that bubble still wait for the end, until the follow-up task. A
recalculation uses more memory while it runs (below).

## Not asked for
- Should a station's riders panel also show the last finished figures during a recalculation? It reads the same kept
  commute figures (`station_riders_day`): about 20 more minutes. Her answer (12-17, a-2026-12-17-75): "i dont care that
  much about the riders of a station ... if we can do it with no meaningful increase in memory usage sure, but if it
  costs anythingn no". So: build it only if it reads the kept final as it is, with no store, copy or kept field of its
  own; if it needs any memory of its own, leave it out and say so in the report.

## Edit time and memory
- **Edit time.** Per population set up, `keep_shown` is five `Arc` clones and two small vectors; the layout handover is
  a move. A copy-on-write needs a period kept across a set-up (T-124) to be crowded again while shared; kept periods are
  not re-solved, so none is expected. No whole-world scan, no cache skipped, nothing per preview.
- **Memory.** The brief's 36 MB is T-4265's per-subzone bubble sums on the page, not per-pair data; unchanged. This
  plan keeps per-pair view state in the solving workers (commutes' station OD and subzone figures, everyday pair rail
  shares, the old subzones when the edit changed them) from a population's set-up to its next final. Nothing is copied,
  but it is no longer freed at set-up, so a whole recalculation's peak rises by it, and WASM memory never shrinks.
  Tokyo alone is about 50 MB (T-3160: station OD 20 MB at 16 bits, everyday pair shares 29). Her Asia save: measured
  below. If too much, the fallback keeps copies only for the zones whose bubbles are drawn when the solve starts.

## Derived state
None. The copy and its label live together in the population (Rust); `held` keeps one owner, written only through
`holdFinal`.

## Production files
- sim/src/demand/api.rs#Period#DemandApi#mem_into
- sim/src/demand/api/setup.rs#set_network#keep_shown#drop_shown#shown_sig#shown_mask
- sim/src/demand/api/solve.rs#warm_up#estimate#crowd_in#cap_in
- sim/src/demand/api/pass.rs#pass#sub_od
- sim/src/demand/api/flows.rs#selection#flow_rail_day#flows_day#far_reach#shown_flow_rail_day#shown_flows_day
- sim/src/demand/api/views.rs#purpose_timing_in#cell_modes#modes_cells#shown_purpose_timing_day
- sim/src/demand/api/readers.rs#period#with_weights
- sim/src/demand/api/tests.rs#shown_answers_survive_a_new_network
- sim/src/demand/everyday.rs#Period#index_edges#set_network#solve#estimate#crowd_with_external#cap_with_external#selection_parts#shown_selection_sparse_day#keep_shown#drop_shown#shown_sig#shown_mask#mem_into
- sim/src/demand/everyday/tests.rs#shown_selection_survives_a_new_network
- app/src/workers/demandWorkerState.ts#holdFinal
- app/src/workers/demandWorkerTools.ts#setUpPops
- app/src/workers/demandWorkerSolve.ts#solved#runEditLocal#runEarly
- app/src/workers/demandWorkerPlan.ts#planJob
- app/src/workers/demandWorkerQuery.ts#query
- docs/demand-runtime.md

## Done command, tests, measurement
- **Tests.** `shown_answers_survive_a_new_network`: on the small network `layout_kept_through_renumbered_complexes`
  builds, solve, keep, set a network with one station added and solve a round: the three `shown_*` answers equal the
  live answers taken before the change, bit for bit; again with only run times changed (layout kept); empty after
  `drop_shown`. `shown_selection_survives_a_new_network`: the same for `shown_selection_sparse_day` on a small fixture
  already in everyday/tests.rs.
- **Commands:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand`; `agent_cargo.py wasm`;
  `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change fix`.
- **Game run** (fresh Berlin game, own Vite, `play.mjs --cores 2`; reuse artifacts/trainworld/scratch/bubble-click/
  click2.js): lay a line, `wait.final()`, Homes on, click a bubble and note the far end; change the transfer fare
  (`world.setFareTransfer`) and click the same bubble while `demandUpdating`. Stop rule: the far end comes before the
  final (`commuterStats.flowsAt`) with the same totals and far cells as before the edit, and a new far end is drawn
  after the final with no second click.
- **Measurement** on artifacts/trainworld/perfbench/saves/asianita-day633.save (`--cores 2`: one solving worker and the
  aux, as her Auto): the same probe after the load's final. Report click to far end against click to final in the
  same run (click to final is master's wait: master answers only after it), and the totals before and during.
- **Benchmark** (the orchestrator's builder, under bench_hold): `perf_bench.mjs compare <master dist> <tree dist>
  --saves asianita-day633 --edit-trips --runs 1`, for the memory cost (worker MB, master against tree in one run) and
  the edit time. The memory figure goes to her. Budget: "App logic" plus "Loading, memory" (the Asia save, NYC offline).
- **Landing:** new WASM exports, so land with the shipped WASM rebuilt (`npm run wasm`), as T-4265 did.

## Estimate
Similar: T-4265 54.6 min (Opus, Rust and worker, one Asia run); Astra's T-6705 107 min (+135 lines), T-6762 43 min
(+123). T-6924: about 140 Rust and 40 TS lines plus the Asia probe (load final about 6.5 min, solve about 6):
**about 90 min**; past 90, the Rust tests passing is the safe point to stop. The market follow-up: about 50 min.

VERDICT: simplest
