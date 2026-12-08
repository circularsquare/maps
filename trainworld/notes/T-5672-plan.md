# T-5672 plan: one rule for where an Auto stop may stand (read-only, 2026-12-08)

Master bcd1678e1 (T-5669 landed). Stage 84-1 of artifacts/trainworld/review/track-split-plan-2026-12-07.md, which is C1 steps 1-3
of notes/T-5484.md (read at e5ed9ba57, before T-5472; every line below is re-grepped on master). Nothing built or run. Lines are
master's, paths under sim/src/track/. Advisor not called.

## 1. The rule after this landing, and the simplest model
**One test, one list.** Where a train may stand for a stop is decided by one function, `runs::stand_at(net, stop, nodes, entry)`,
over one list, `runs::stand_nodes(net, runs, r, i)`. The router's stop test (`Pass::stops`), the settle step (`settle_auto`), the
router's stop set (`Pass::stop_nodes`) and the two cost functions that price a reversal at a mid stop (`cycle_cost`, `lap_price`)
all read them. Today the test is written twice (net/cycle.rs:704-734 and runs.rs:517-544) and the list three times ({node, serves}
at cycle.rs:451-456, :493, and runs.rs:520/:525), and the cost functions use a third list (the bare node, cycle.rs:1076, :1108).
- `stand_nodes`: a Pinned stop: its node. An Auto stop: its node and its station (`serves`), plus, where it is a mid stop (not a
  run's first or last stop, so never a lap close) and its station serves one way only (`way_limited(serves)`), `auto_alts(serves)`:
  the other stations of its complex (`complex_of`, filtered as `way_group`'s member test with legs on, no 300 m walk), minus every
  station either run names (node or serves). Lines loaded with a 300 m stand-in keep it: the stored node is always in the list
  (her 12-05 call, notes/T-5484.md).
- `stand_at`: arrival node in the list; a platform on the arrival track and side (`stop_point`); a Pinned stop with a side keeps
  side and place (today's rule); **an arrival at an alternate counts only for a way the stop's own station does not serve**
  (`!serves_heading(serves, th)`, th worked out as `way_runs` does, perdir.rs:612). Returns (node, side, place).
**Why the heading condition (a narrowing of T-5484 step 2):** the search stops at the first acceptable arrival: when `stops()` is
Some, every next step moves to the next layer (cycle.rs:772-776, :809). So a tie cost only orders different paths; a sibling the
path passes before its own platform would take the stop whatever the tie. The condition makes "the line's own platform wins" a rule,
not a cost. The tie order stays for the cases left: own station `unaimed`; stored stand-in matching the preference `0.01 + unaimed`;
any other alternate `AUTO_MOVE_TIE_S + unaimed(alt)`, never 0 (T-5484 step 2); today's values for the old cases unchanged (:729-733).
**Search estimate stays an underestimate (R21):** per stop layer, `reach_m` = the farthest member of its list from its node. `rest()`
(:533-536) uses `(passage_m(here, node) - reach_m).max(0)`; `aim` (:468-477) drops the stop-to-stop term where this layer or the next
has more than one member (today it drops it only where this layer has a stand-in, so a stand-in on the next layer already overstates).
**What is derived, and why not stored:** the list depends on track (one-way settings, platforms, complexes), so a stored copy would
need repair after every track edit; it is worked out per routing call, like `way_runs` today. Nothing new is saved.
**I2 stays strict and separate** (invariants.rs:209-247, node or serves, no alternates): it is the check on the writers, so it does
not share the code it checks. After `settle_auto` the stored node is the arrival node, so I2 holds for every settled line and still
catches a writer that skips settling.
**Invariant:** for every routed line, each Auto stop's stored (node, side, place) after `apply_runs` is `stand_at`'s answer at the
entry where the router stopped, and `cycle_cost(c, cycle.runs) == cycle.cost_s` with alternates in play.
**Rows** (docs/track-rules.md, checked): R23 reworded: "An Auto stop may stand at another station of its complex that serves the way
the train arrives where its own station does not." Code `runs.rs` `stand_nodes`, `stand_at`; `net/cycle.rs` `Pass::stops`; drop
`(target: T-5484)`. Check adds `net/cycle_tests.rs` (new test). R24 code column: `net/paths.rs` `find_hop_strict` -> `runs.rs`
`stand_at` (the old router keeps its own test until T-5537's 37-4; R29 likewise). R21 relied on (admissible estimate). No new row.
Precedence: rule 3 (cheapest automatic choice) under rule 1 (Pinned stops get no alternates).

## 2. Prerequisites
On master: `RunStop` with `pin`/`serves` (runs.rs:23-39), the router's stand-in layer (cycle.rs:325-335, :451-456), `settle_auto`
(runs.rs:493), I2 (invariants.rs:209), `way_group`/`way_limited`/`serves_heading` (perdir.rs:126, :64, :150), `complex_of`
(complexes.rs:177), T-5669 (bcd1678e1: `back_run`/`back_path` read the store).
From open tasks (TASKS.md:640-645), not landed:
- **T-5670** (tree t5670): waypoint edits, the Via offer, broken lines and the passing pass go through the cycle router and the writer
  (`apply_runs` -> `settle_auto`). Relied on: after it, every path `settle_auto` settles at edit time was made by the router with
  the same test. Before it, a stop-to-stop path (passing.rs:467, impact.rs `fallback_route`) is stored with no settle, so no wrong
  write, only no alternates there.
- **T-5671**: the worked-out return goes (`worked_back`/`back_run_with`, perdir.rs:847, :1146-1181), so the run-1 path handed to
  `settle_auto` at impact.rs:288-290, passing.rs:450, platgoal.rs:567, onetrack.rs:262 is the router's stored run 1 or nothing.
  Before it, a filled stop-to-stop return could pass a sibling first and `settle_auto` would name it though no router chose it.
  If T-5671 slips, T-5672 can still land: the exposure is lines saved with no return whose partner lookup fails.
No switched-off test needs anything here (section 5).

## 3. Census by search (production; git grep -n -w on bcd1678e1)
| file:line | what it does | after |
|---|---|---|
| net/cycle.rs:445-457 `Pass::new` layers | serves/pinned/pref per stop (hard: Auto with side and place as Pinned, :452) | also `stands[k]` = `stand_nodes` of the layer's stop (a held stop is a Pinned copy, so node only); `Layer` stays `Copy` |
| cycle.rs:461 | last layer closes on first by node or serves | unchanged (ends get no alternates) |
| cycle.rs:468-477 `aim` | stop-to-stop bound, dropped where serves != node | dropped where this or the next layer has more than one member |
| cycle.rs:493 `stop_nodes` (read :780, :842) | {node, serves} of every stop | union of `stands` |
| cycle.rs:533-536 `rest` | straight line to the layer's node | minus `reach_m[k]`, floored at 0 |
| cycle.rs:704-734 `stops` | the router's acceptance test and tie | `stand_at` then the tie (section 1); takes the layer index |
| cycle.rs:1076 `cycle_cost` is_mid_stop; :1093, :1108 `lap_price` mid | bare node list | node in the mid stop's `stand_nodes` (from `c.exact`; empty exact: node only) |
| runs.rs:493-560 `settle_auto` | second copy of the test (:517-544), writes node/side/place | first acceptable entry from `pi` by `stand_at` over `stand_nodes`; first stop (:503-512) unchanged; signature unchanged |
| perdir.rs:126-141 `way_group` (:134 member test) | complex then 300 m walk | member test becomes a fn shared with new `auto_alts(s)` (complex only) |
| perdir.rs:150 `serves_heading` | private | pub(crate), read by `stand_at` |
| invariants.rs:209-247 `stop_gap` (I2), :155 `stops_off_path`, :161 `runs_off_path` | node or serves | unchanged |
Callers of `settle_auto`, unchanged (signature kept): cycle.rs:166 (`apply_runs`), passing.rs:450, platgoal.rs:567,
wasm/lines.rs:138, wasm/onetrack.rs:262, world/impact.rs:290; test wasm/balloon_tests.rs:364. Callers of `cycle_cost`, unchanged:
world/impact.rs:308 (R30's old cost), tests cycle_tests.rs:262, :381, balloon_tests.rs:238, :262, :286, :335, save/tests.rs:2139.
Writers of a stand-in (`serves != node`), unchanged here (84-2a/84-2b): perdir.rs:580-639 `way_runs`, `smart_picks`,
runs.rs:280-460 `autofill_with_path` (`serves_of` :426), wasm/stopchip.rs `set_stop_pick` (Pinned, side EXACT_ONLY).
Old router, own test, unchanged: net/paths.rs:673 `find_hop_strict` (stop clicks and markers until T-5537).
**One owner after:** `runs::stand_nodes` + `runs::stand_at` (with `Network::auto_alts` in perdir.rs); I2 the independent check.

## 4. Still guessed or patched after this landing
- Which run lists a station is still today's writers (`way_runs`, `smart_picks`, `split_stale`): 84-2a/84-2b (T-5673, T-5674). So
  alternates change little on today's lines; they are the router contract 84-2b's `autofill` relies on.
- `settle_auto` still works out where the router stood (first acceptable arrival after the previous stop) instead of the router
  handing it over. Same answer except (a) a held search (cycle.rs:897, :985, Auto stops with side and place kept as Pinned) whose path
  passes another member of the list before the held platform, and (b) a waypoint between two stops whose path passes the stop before
  the waypoint. Both exist today with {node, serves}; (a) widens with the list. Storing where the router stood (a per-stop entry index
  on `Cycle`) removes both but threads through `route_cycle_in`, `route_lap`, `search_one` and every `apply_runs` caller: over this
  landing's budget, a candidate for its own task after 84-3b.
- Stop markers and clicks keep the old router's test (`find_hop_strict`): a marker can disagree with the cycle router at a complex
  alternate until 37-3a.
- The stored copies (`picks`, `plats`, `ones`) are still filled by `sync_views`: 84-5b.
One landing: no intermediate state.

## 5. Files, minutes, routes, money, tests
- Production files (from trainworld/): sim/src/track/runs.rs, sim/src/track/perdir.rs, sim/src/track/net/cycle.rs, docs/track-rules.md, docs/track-and-service.md
- Test file: sim/src/track/net/cycle_tests.rs (new test).
- Docs: R23 and R24 as section 1. docs/track-and-service.md:1545-1559 ("Per-direction stops"): add that the router may stand a mid
  stop at another station of its complex serving the way its own does not, and the settle step then names it; qualify "a station
  built beside later changes nothing until the stop is clicked again" (still true for which run lists the stop; a run already
  standing at a stand-in may now stand at a station built later on its way before the stand-in).
- Minutes: about 80, one landing (split plan 75; `agent_tokens.py stats`: "Trip figures, sim" median 45 over 134 runs; T-5682,
  the nearest planned router stage, about 70). Parts: list and test 25, router (layers, stops, stop set, estimate) 20, the two cost
  functions 10, settle 10, test 15. Under 90: no split (section 7 names the fallback cut).
- Routes move, a little: a line whose run lists a mid stop at a one-way-served station with a complex sibling serving the other way,
  and which today detours or reverses to stand at its own platform, can now stand at the sibling (cheaper). Express and local
  platforms at NYC complexes must not swap: they serve both ways (not `way_limited`), so they get no alternates. Ties between equal
  cycles may resolve differently where the estimate tightens. F at landing (handoff rule: no line over 20%, average under 3%; one
  route-moving stage at a time, so not beside T-5670's diff).
- Money: no pricing code touched. Where a moved route charges: a line edit lays and pays the proposer's crossovers and Terminal
  scissors through `run_line_turnbacks_kind` (wasm/crossovers.rs:1872) -> `apply_paid` (world/history.rs:57); a stop standing at a
  sibling can need fewer. Train purchases: `trains_to_buy` (wasm/money.rs:645) buys for the settled round trip, which can shorten.
  `cycle_cost` prices seconds for R30, not money. No new charge anywhere.
- Tests: no switched-off test turns on (the 49 `#[ignore]`s on master name T-5685, T-5543, T-5599, a call waiting on Anita, or real
  saves; none T-5672, T-5484 or 84-1). Must pass unchanged: perdir_tests.rs (t3348 pair :190 and split legs, t4715), stand_in_tests.rs,
  oneleg_tests.rs, stop_edit_tests.rs (R23's check), exact_tests.rs, runs_tests.rs (settle_auto properties), cycle_tests.rs (cost
  identity :262, :381), balloon_tests.rs (:238-:364), tracksel_tests.rs, invariants_tests.rs, scene_tests.
  New, end of net/cycle_tests.rs, `an_auto_stop_stands_at_the_complex_station_serving_its_way`, on `double_line()`
  (docs/test-scenes.md), varied by player edits only: with the station tool's one-track template (as perdir_tests.rs:195-202,
  `set_station_one`) station E on the south track near x 900 and W on the north track near x 1050. **Premise first:**
  `way_limited(E)`, `complex_of(E)` is exactly {E, W} (no Mid, no West), and for the westbound way E does not serve it and W does
  (`serves_heading`, both running hands). Then route a hand-built cycle (as `teardrop_cycle` does) West, E, East / East, E, West, all
  `RunStop::auto`. Claims: `route_cycle` on existing track is Some; run 1 arrives at W on a serving track; `cycle_cost` equals
  `cost_s`; `stop_gaps` reports run 1 before settling (I2 strict) and nothing after `settle_auto`, which writes run 1's stop as node
  W, serves E. Same cycle with run 1's E `RunStop::pinned(E, EXACT_ONLY, None)`: never stands at W.
- Proof: G (`agent_cargo.py test`, `gates.mjs --change feature`) + S (realsave on NYC and Tallinn: no newly broken line; list lines
  whose runs changed); at landing F (NYC figure diff) and one NYC `edit_bench` (`complex_of` scans every station, once per
  way-limited mid stop per search, 1-4 searches per route).

## 6. Overlap with open trees
- t5670 (T-5670): shares no code file. docs/track-and-service.md: t5670 edits other sections (part-built and load-fill text); a
  textual rebase. `settle_auto`'s signature is kept, so passing.rs:450 and impact.rs:290 compile either way. Route-moving too: land
  after it (it is the prerequisite anyway).
- t5665 (T-5665): shares runs.rs: t5665 adds `asymmetric` after `split_stale` (:596) and edits :699; T-5672 edits `settle_auto`
  (:491-560) and puts `stand_nodes`/`stand_at` directly above it. Different hunks. It changes platgoal.rs (a `settle_auto` caller),
  untouched here.
- t5682 (T-5682): shares docs/track-rules.md (it edits R36's row, T-5672 R23 and R24): a textual rebase. Its turn offers call
  `cycle_cost`; the mid-stop rule differs only at stops with alternates, which its teardrop test has none of.
- T-5671 (no tree yet): perdir.rs at :847, :1106-1181; T-5672 at :126-150. Different hunks.

## 7. Split
About 80 minutes: one landing. If the worker passes about 60 minutes before the alternates work, the cut is: land `stand_at` and
`stand_nodes` with today's list ({node, serves}; no `auto_alts`, no estimate change, no row change), which moves no route and stands
alone, and file the widening (alternates, estimate, cost functions, R23, the new test) as the rest of T-5672.

## Questions for the orchestrator (not Anita's)
- The heading condition (alternates only for a way the stop's own station does not serve) narrows T-5484 step 2's tie-only design.
  My pick: keep it, since the search stops at the first acceptable arrival and a tie cannot protect the own platform.
- Visible call: a run already standing at a stand-in may stand at a station built later on its way before the stand-in (R23 allows
  it: a track change). Decide, and tell her after.

## Brief decisions
1. One test and one list: `runs::stand_at` and `runs::stand_nodes` (with `Network::auto_alts` beside `way_group`), read by
   `Pass::stops`, `Pass::stop_nodes`, `settle_auto`, `cycle_cost` and `lap_price`. No other copy; I2 (invariants.rs) is not touched.
2. Alternates only for Auto mid stops (`is_pinned()`, never `Layer.pinned`), only where `way_limited(serves)`, minus every station
   either run names, and only for an arrival way the own station does not serve. A held (hard) layer is a Pinned copy: node only.
3. Keep `Layer` Copy: alternates and `reach_m` live in per-layer vectors on `Pass`. Estimate: subtract `reach_m` in `rest`, drop
   the stop-to-stop term in `aim` where this or the next layer has more than one member. Keep `settle_auto`'s signature.
4. Edit only runs.rs, perdir.rs, net/cycle.rs, net/cycle_tests.rs and the two docs; not passing.rs, world/impact.rs, platgoal.rs
   (t5670, t5665) or wasm/route_search.rs, wasm/lines.rs, wasm/platforms.rs (t5682).
5. Existing tests are the spec: don't edit their setup or assertions. If one fails after one rerun, stop and report the test, the
   assert line and both values. The new test builds `double_line()` with the player's tools, asserts its premise first, and stops
   and reports if the premise fails (no reshaping, no raw `Op` edits).
6. Report the lines whose runs changed on NYC and Tallinn (realsave) and ask the orchestrator for F and one NYC edit_bench.
