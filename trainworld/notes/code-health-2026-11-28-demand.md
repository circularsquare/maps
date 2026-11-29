# Code health review: demand, 2026-11-28

Area: `sim/src/demand` (24 top-level files, 15,129 lines, plus 28,740 in its submodules) and the app code that runs it for
figures (`app/src/workers/demand*.ts` and `clockDemand.ts`, 14,831 lines). Read-only review, no runs. Track rework's
files skipped.

**Overall state.** The Rust model is in decent shape for its size. It is split into sections (T-2381), its rules are
tested at the right layer (285 tests, 30 of them ignored probes or reports, with bit-equality tests that tie mirrored code together), and its hot loops are
documented. Its cost is a few very long functions and the three populations (commutes, everyday, market) each
repeating the same input and bookkeeping surface. The app side is where change is slow. `demandClient.ts` is one
6,273-line class with 318 methods. It is the hottest file in the area: 163 commits since 10-28, 58 of them to it or the
worker in the last week, 34 about the loading bar, card or time left, and 11 titled as a review's findings fixed. Of
the 7 T-4220 agents that worked there, 6 compacted past 500k tokens. `demand.worker.ts`'s `run()` is one 1,061-line
function. Adding one network field touches about 12 files on both sides. Old A/B switches (36 `perfOff` names, a
paused `?split=1`) keep second paths alive through all of this. Comments lean on task ids (833 `T-####` in
demandClient.ts, 381 in the worker). That mostly works as "why" pointers, but sits uneasily with CLAUDE.md's
"comments never history". It is noted here, not filed.

Sizes are in agent minutes, from similar finished agents (`tools/agent_tokens.py stats`: Trip figures, sim median 35;
App logic 18; T-3874's perfOff sweep 52 on Sonnet; the T-4220 stages 28-61 each).

---

## 1. DemandClient is one 6,273-line class, and the area's hot spot

- **What**: `app/src/workers/demandClient.ts` (7,393 lines) is mostly `class DemandClient` (lines 1038-7311): 318
  methods and about 200 fields, covering pack loading, LOD, the cache, memory and cores, the focus pool, side jobs
  (aside), about 20 panel queries, publishing, and the loading card's progress. Its `receive` is 260 lines, `jobProgress`
  214.
- **Cost**: 163 commits since 10-28. 34 of them are about the loading bar, card or time left, and 11 are "review's
  findings fixed" follow-ups (T-4241, T-4260, T-4266, T-4277, T-4307 and others), which points to rules that interact
  in ways nobody can hold in one read. Every T-4220 stage agent but one compacted. The class is also reachable only
  through a browser: the checks that test its rules (t4055-stale-final, t4220-aside-equal, t2704-worker-retry) all
  drive a game. The parts already pulled out as plain modules (demandPlan.ts, demandSums.ts, demandClusters.ts) have
  Node checks.
- **Boundary leak**: it imports about 60 names from `game/loading` and `game/loadBar` and drives the loading card's
  progress itself (`progress`, `zoneProgress`, `jobProgress`, 2786-3139). That loading side is the workers or loading
  area's to own; it is named here only as where the split's second cut goes.
- **Where it splits** (each block's count of `this.` fields it uses that are defined outside it, a rough measure of how
  hard it is to move):
  | Block | Lines | Outside fields | Notes |
  |---|---|---|---|
  | LOD (`lod*`, `levelFor`, `heldZones`, 1692-1903) | 211 | 10 | cheapest; demandLod.ts already holds its pure half |
  | Progress / load bar (2786-3139) | 353 | 19 | becomes a reader of pool state, writes loading signals |
  | Cache (3139-3454) | 315 | 39 | |
  | Memory and cores (4359-4681) | 322 | 35 | |
  | Aside (3776-4359) + focus (4729-5132) | 986 | 29 + 26 | one module: they share `asideJob`, `fpool`, `fshown` |
  | Queries (`cellModes` .. `intercityStationAt`, 5826-6842) | 1,016 | 38 | narrow interface: `ask`, `viaRound`, `still`, the sums worker |
  | Publish (6842-7300) | 458 | 27 | |
- **Fix**: moves only, figures identical, typecheck plus one game run per stage. Order: LOD, progress, queries,
  aside+focus. Each block becomes a module that takes a small interface to the pool instead of `this`. Where a block's
  decision is a pure function of state (`covers`, `firm`, `quickHold`, `asideDecide`), pull it out the way demandPlan.ts
  was, so a Node check can test it. The file takes about 8 commits a day, so a move conflicts with every open tree
  that touches it: the orchestrator picks a quiet window and lands each stage at once.
- **Size**: 4 stages of 40-60 min (App logic). **P2.**

## 2. One network field goes through about 12 files

- **What**: a per-station, per-line or per-stop input passes through: the `Service` type and its conversion
  (demandClient.ts ~849-930), `DemandNetwork` (demandProtocol.ts), the cluster views (demandClusters.ts), the cache key's
  hand-listed `canonical()` and its own `Svc` type (demandCache.ts 107-154), the worker's `setUpPops` (11 setters in an
  order with "before set_network" rules, demand.worker.ts 2321-2380), a setter on each of `DemandApi` (api.rs
  1507-1600), `EverydayApi` (everyday.rs 2146-2300) and `IntercityApi` (intercity/exports.rs 23-60) that each store their
  own `*_in` copy, then `NetInputs`, `SvcInputs` and the `Service` build (api.rs 414-545).
- **Cost**: T-4543 (gaps) touched 18 files and T-4048 (separated pairs) 22. Fields have been missed before: trams for
  everyday trips (T-3909) and for the market (T-3919), view fields (T-2926, T-3888, then the t3903 check), and the cache
  key missing four service fields (T-3926). Today the typecheck catches a missing setter and t3903 catches a view.
  Nothing catches a field missing from `canonical()`, which would give a stale cached result.
- **Fix**: one `set_inputs` per population taking one packed inputs object (Rust side, one `NetIn` struct that
  `NetInputs` and `SvcInputs` both read, held once per population). The worker then sets it in one call. Extend t3903 to
  check that every `DemandNetwork` field reaches `canonical()` (or derive `Svc` from `DemandNetwork`).
- **Size**: 90-120 min (Trip figures, sim; figures identical to the bit). **P2.**

## 3. demand.worker.ts `run()` is one 1,061-line function

- **What**: `run()` (demand.worker.ts 2753-3814) in a 3,814-line file with 139 top-level bindings (55 `let`, 38 Maps and
  Sets). One loop holds about nine reuse or shortcut paths: rough solve (T-1533), side job (T-4220), split (T-3373),
  market sharing (T-1607), noise keep (T-1862), local solve (T-1609), split periods kept apart (T-1733), idle refresh
  (T-2188), and keep-by-share (T-3512). Each adds flags read further down (`sharing`, `apartKept`, `localOf`, `editOf`,
  `dirty`, `sideOf`).
- **Cost**: the 94 commits to this file since 10-28 mostly add a case to this loop. A change to one path has to be
  checked against the other eight by reading. `jobTools` (T-4220 stage 4, 358 lines) shows the extraction works.
- **Fix**: split it into a planner (job plus worker state in, a `JobPlan` out: clusters, which are dirty, kept, local,
  shared, in what order), which is pure and can get a Node check, and the stages that run the plan (set-up, local
  solve, rounds, results). Do this after finding 4's sweep, which removes some paths.
- **Size**: 2 stages of about 60 min (Trip figures, sim; figures identical). **P2.**

## 4. 36 perfOff switches keep old paths alive; about 25 are named by no check

- **What**: demand code reads 36 `perfOff` names. 11 of them appear as `?perfOff=` in some check or tool (noise, fans,
  chunks, keepSlack, split, reach, focus, estimate, cacheAhead, close, cap). Of the other 25, 15 are older than two
  weeks: clusters, periods (10-15); restart (10-26); rough (10-27); share (10-28); alone, firm, selected (11-04);
  cacheCard, viewRound, lengths0, focusEnd, focusAux, focusAhead (11-05); farChunks (11-06). About 12 reach the worker as
  fields of the `solve` message (`whole`, `oneMarket`, `wide`, `exactMarket`, `nearChunks`, `fresh`, `exact0`, `exactKeep`,
  `oneSend`, `roundFirst`, `noPreview`, `localShare`), which has 27 optional fields.
- **Cost**: each switch is a second path through demandClient and `run()` that every change must keep working, with
  no check running it. T-3874 removed 11 on 11-20 in 52 min.
- **Fix**: a second sweep. The orchestrator keeps the few that are real measuring baselines (chunks and periods are
  likely ones) and removes the rest with their branches and solve-message fields. "Named by no check" is from a grep
  of `perfOff=` in checks/ and tools/; a check that builds the string in code would be missed, so grep again by name
  before removing.
- **Size**: about 50 min (Tooling or App logic; figures identical). **P2** (it shrinks findings 1 and 3).

## 5. Docs name six switches that no longer exist; one orphaned doc comment

- **What**: docs/demand-runtime.md names `?perfOff=allSums` (line 238), `localSkip` and `localKeep` (429), `heldLocal` (507),
  `cacheFocus` (657) and `refineAside` (673). All six were removed by T-3874 (eb67b4ffa, 11-20), and an unknown name does
  nothing except miss the cache. In api.rs 449-450, a doc comment for a moved function ("one flag per item ... from
  `set_stairs`' input") sits stacked on `SvcInputs`' own doc.
- **Cost**: an agent following the doc runs an A/B that compares nothing.
- **Fix**: rewrite those sentences to the current rule with no switch, and delete the stray comment. Have a doc lint (or
  the next perfOff sweep's checklist) grep docs for `?perfOff=<name>` against the `perfOff` union in perfFlags.ts.
- **Size**: 10-15 min. **P3.**

## 6. Very long Rust functions and files in the kernel

- **What**: `mode_choice_with` (kernel/mode.rs 327-1423) is one 1,097-line function: about 260 lines setting up some 60
  scratch buffers and the destination tables, then an 810-line loop over origins. kernel/search.rs is 3,767 lines, with
  a 1,418-line `impl Search` (`Search::new` 208) and `build_graph` at 235. everyday.rs (3,066) has `pass` at 401 lines and
  `beside_with` at 306. api.rs `flows_day` is 159.
- **Cost**: these are the commute and everyday hot loops. Their setup and loop body can't be read apart, and every
  walking-rule or fans change (T-1059, T-2324, T-3888, T-3892) goes into the middle of them.
- **Fix**: search.rs moves only, by its own sections, as T-2381 did for kernel.rs: graph and fares, the strategy columns
  (`trip_km`, `board_extra`, ...), the search, the pool cost, the skim cache. For mode.rs, move the destination
  tables (449-589) into a `DestTable` with a builder and the scratch into a `PairScratch` struct. The origin loop stays one
  function. It is the hot loop, so this needs the perf_bench run.
- **Size**: search.rs split about 40 min (moves only, tests as before). mode.rs about 90 min plus 1 perf_bench (Trip
  figures, sim). **P3.**

## 7. The three populations repeat their per-period bookkeeping

- **What**: `DemandApi`, `EverydayApi` and `IntercityApi` each have `crowd_with_external`, `cap_with_external`, `summary`,
  `seg`, `board`, `alight`, `fare_extra`, `base_extra`, `transfers_in`, `transfers_day`, `load_of_crush`, `solved_mask` and
  `forget_period`. Each folds the totals (`svc.fold.in_total`) and averages `Loads` field by field by hand: api.rs
  1948-1958 and everyday.rs 2449-2457 each list `msa` per field. On the TS side the worker treats them as one
  `Population` union, but Rust has no shared trait.
- **Cost**: a new `Loads` field (`rn_fare_x` T-1801, `rn_base_x` T-3578) needs a line in each averaging site, and
  forgetting one is silent. Rules added to one population reached the others later: T-3892 gave commutes the ferry
  fans everyday trips already had.
- **Fix**: `Loads::msa(&mut self, new, round)`, a shared fold-and-round helper, and a `Population` trait the three
  implement (the wasm-bindgen methods forward to it), so a missing method fails the Rust build as it does the TS one.
- **Size**: about 45 min (Trip figures, sim; figures identical). **P3.**

## 8. Hand-kept mirrors between Rust and TS, and within Rust

- **What**: the trip explorer's answer layouts are copied by hand: trip.rs `HEAD`/`PAIR_LEN`/`LEG_LEN` (48/20/16) and
  market_trip.rs `MT_HEAD`/`MT_PAIR_LEN` (25/7; `MT_PAIR_LEN` is `#[allow(dead_code)]`, only there as a record) appear as
  demandProtocol.ts `TRIP_LAYOUT` and `MARKET_TRIP_LAYOUT`, and game/trip.ts reads head slots by number (`v[13]`, `v[14]`).
  Nothing ties them together. Within Rust, `trip::pair_choice` and `everyday_choice` replay mode choice and the everyday
  pass "with the same expressions in the same order". Those two are guarded by `pair_choice_reproduces_mode_choice` and
  `everyday_choice_reproduces_the_pass`.
- **Cost**: the layouts drift silently (a slot added in Rust shifts every later read). The guarded mirror only costs time
  per change: T-3888 changed trip.rs by 114 lines beside mode.rs.
- **Fix**: export the layouts and named slot indices from WASM (as `demand_periods()` is) or add a Node check comparing
  them. Leave the mode-choice mirror until finding 6's mode.rs work. Then see whether one pair evaluation can serve
  both without slowing the loop.
- **Size**: about 30 min (App logic). **P3.**

## 9. Paused `?split=1` paths live in the hot files

- **What**: T-3373 stage B's split (`?split=1`, exactSum.ts `SPLIT`, `SUM_FLAGS`) has branches in demandClient.ts (41 lines
  mention `holding`/`SPLIT`: `solvingHolders`, `dealPeriods`, `splitPlan`), the worker (38: `sp`, `mineSp`, `othersOf`,
  `partners`, `zonesIn`) and the protocol. Stage 6 has been paused since 11-22 in tree split6, not landed. Since then, 58
  commits have gone into the two hot files.
- **Cost**: every change to dispatch or the solve loop has to keep a path correct that no routine check runs, and
  split6 drifts further from master each day. This is in-flight work (TASKS.md T-3373), not dead code. Likewise the
  T-4543 gap switch (off until T-4559).
- **Fix**: a call for the orchestrator, and Anita if it changes the plan: resume T-3373 B soon, or take the split
  paths off master into split6 until it resumes. Either is cheaper than carrying both for weeks.
- **Size**: decision only. Pulling it out is about 45 min. **P3.**

## 10. Ignored probe tests and test files named by task

- **What**: 30 `#[ignore]` tests in demand. About 18 are A/B probes of finished tasks that need captured networks
  through env vars: T-761, T-1204, T-1222, T-1545, T-2216 (5), T-2365, T-2641, T-2652 (2), T-2653, T-2878, T-2880. The
  rest are real-pack reports (nyc_day, transfers_real_network, ...). Ignored tests still compile, so every signature
  change edits them. Test files named by task (intercity/t2216.rs, t2652.rs, t4199.rs, t4632.rs, t720.rs) are hard to
  find by subject. `ST_BY_ZONE_OFF` (intercity/pass.rs 4) is a process-wide `AtomicBool`. The non-ignored
  `a_streamed_pass_is_the_pass_to_the_bit` sets it while other tests run on parallel threads. It is harmless today, since
  both ways give the same bits, but the other test switches here (`ISLANDS_OFF`, `CHECK_LANES`) are `thread_local`.
- **Cost**: maintenance on every API change; a probe that no longer means anything still looks like coverage.
- **Fix**: delete the probes of closed tasks, as the 11-05 sweep did for 15. Rename the task-named test files by subject
  (`islands_tests.rs`, `leaf_search_tests.rs`, `corridor_file_tests.rs`, `border_tests.rs`). Make `ST_BY_ZONE_OFF` thread-local.
- **Size**: about 40 min (Trip figures, sim; tests only). **P3.**

---

## Next time

- A ready size-and-churn table per area (lines per file, the longest functions by brace matching, commits in the last
  4 weeks, and how many were titled as fixes or review follow-ups). It took about a third of this run to build, and a
  marker-to-marker outline overstates lengths (fixed here with a brace counter).
- The area's file list should name `clockDemand.ts`, `exactSum.ts`, `cityReach.ts`, `game/demand.ts` and `perfFlags.ts`
  up front: the demand path runs through them.
- A list of in-flight flags and paused stages (`?split=1`, T-4543's switch), so a review doesn't have to sort dead flags
  from in-flight ones by reading TASKS.md.
- Allow `cargo test -- --list` and a test-time report (or keep last run's per-test times somewhere), so "slow tests"
  can be judged; this run couldn't.
- The perfOff-used-by-checks grep misses switches set through `window.twPerfOff` or built strings; a small script
  that lists each switch's uses in checks/ and tools/ would make the sweep candidates exact.
- Pair this area with the workers area's file, since findings 1 and 2 cross into the loading and clock side.
