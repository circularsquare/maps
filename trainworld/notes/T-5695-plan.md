# T-5695 plan: a run end's turn counted once (read-only, 2026-12-08)

Master 6e6dfaf5f; nothing built or run; old tree `balloon-kind` not read. Its audit's findings 1, 2, 4
(artifacts/trainworld/gemini/t-5695-balloon-kind-verdict.md) are answered below. Advisor not called.

## 1. The rule after this landing
**Done already.** T-5729 stored the kind (`LineData::balloon`; `lap_kind` only labels new loops, fills old saves): the
task's "loop_kind reads the lap by L2" is gone. T-5660 stored the return, so a two-way balloon's lap 1 is read from the
store. Since T-5729 `CycleInput::runs()` routes a stored balloon in balloon mode (cycle.rs:112), so live writers can store
a lap turning behind its first stop: the double count below is reachable on master, and on open lines since T-5426 B, C.
**Rule.** One function, `Network::end_turns(stops, path, came_in, kind)` beside `by_first_stop` (net/validate.rs), says
which reversals of a run are its run end's change of ends, as the router prices them; all others are partway. Per run
end one: the turn at its platform (`came_in` into `path[0]` turns back) first; else the first reversal after leaving it
with no stop between, at a track end or platform (T-5426 B); else, if the stop is `turnless`, one turn point on a stretch
touching it (C). A circle has no run end; a balloon lap one (its first stop, both stretches); an open run its first stop,
plus a lent turn at its last. Every reader of a turn reads it; the run end's turnaround is stood once (`close_stand`).
`run_ins` gives a balloon lap its own last entry, so its first stop stores where trains stand.
**Store or derive.** Derived from the stored path, never repaired after an edit. A stored index would be a second field
every path writer (stop to stop, splices, part slices, load mends) must keep in step. The search keeps its incremental
copy (FRESH and lent bits, cycle.rs:285-789); `cycle_cost` calls the function; `t5424_cost_identity` pins the two.

## 2. Census (rg loop_kind|LoopKind|balloon|run_ins|settle_auto|start_stand|path_reversals|turn_count|ends|Terminus)
| file:line | decides today | change |
|---|---|---|
| net/validate.rs:636 `turn_count` | all reversals + 1 if balloon: a tail turn counts 2 | partway + 1 per balloon; callers are tests (tests.rs:1742, :2379) |
| net/cycle.rs:1032-1067 `lap_price` | own fresh/used/lends (finding 5: two absorbed) | reads `end_turns`; prices unchanged |
| net/cycle.rs:999-1023 `cycle_cost` open | any track-end reversal free (F8) | own 0, mid stop dwell + 60, else 60; read only by world/impact.rs:283 |
| service/build.rs:134-136, :171-175 | every reversal off a stop is a `run.ends` entry | entry flags `own`; service.rs:74 `Run::ends` gains it |
| service/build.rs:278 `with_ends` | stands `turn` at every end: 2 turnarounds with `close_stand` (finding 1) | 0 at an own end |
| service/build.rs:61-76, :350-353 | run 1's path resolved inside `build_run` | both runs resolved first; `came_in` = own last on a loop, else the other run's |
| capacity.rs:744-757 | a Terminus at every partway reversal (finding 1) | none at an own end; the run end's stays at the stop (:797-801) |
| wasm.rs:687 `line_dwell_split` | every end a turnaround | own ends left out |
| runs.rs:445-447 `run_ins` | None on every lap | balloon lap: own last; circle None; takes `balloon` |
| runs.rs:451 `settle_auto`; callers cycle.rs:119, :124, passing.rs:449, platgoal.rs:567, world/impact.rs:278, wasm/lines.rs:181, :1297, wasm/onetrack.rs:261, invariants.rs:161 (I2) | first stop's side via `run_ins` | pass `d.balloon` or `line_balloon(l)` |
| wasm/polylines.rs:340-341 `stop_stands_in` | finds came_in in run `1 - r` (finding 2) | the run whose last it is |
No change: capacity.rs:277 `turn_limits`, wasm/service.rs:621 (only Termini reach them); service.rs:323-340, timing.rs,
gap_pass.rs:683, move_train.rs:107, spacing.rs (stand from the stored kind); circle wrap readers boarding.rs:1767,
demand/network.rs:583, capacity.rs:475, :562, :650, :784, gap_pass.rs:542, :727, move_train.rs:90, wasm/demand.rs:174,
platpic.rs:561, paths.rs:291, perdir.rs:1054, validate.rs:437, :481, crossovers.rs:2061, lines.rs:852; T-5729's kind
writers (cycle.rs:55, edit.rs:310-436, lines.rs:32, :869, route_search.rs:244-776); lines.rs:943, :996 (icon where
trains reverse); perdir.rs:278 `match_lent`.
## 3. Still guessed or patched afterwards
- Raw reversal counts: wasm/platforms.rs:434 `mid_run_reversals` (finding 4's `rposition` guess) to T-5667, whose L5
  needs the partway count (T-5661 rewrites around it first); route_search.rs:264-273, :359 to T-5682; vias.rs:258, :310,
  :389 to T-5670; perdir.rs:428-1070 and paths.rs:493 go with T-5669 and T-5671.
- L3 is one-sided: a turn on the arriving stretch (passes First, turns behind, stops coming back) stays partway (router
  +60 s, service a second turnaround). The search takes the leaving-side turn for 60 s less, so only old or hand-made laps
  have it. Both sides is a router change (an approach bit like FRESH_USED0): file if wanted.
- A partway track-end reversal: router 60 s, service a turnaround (T-797 B3), all lines, as now. Hand copies of
  `run_ins`' rule (open lines): platgoal.rs:391-492, perdir.rs:1118, :1182, migrate_runs.rs:156-158 (code health fold).
- The end state in one go is much bigger: the rest sits in files T-5661, T-5772, T-5670, T-5671 rewrite, or the router.
## 4. Two stages, each lands alone
**A. Run end counted once, about 70 min (likely one fix run).** net/validate.rs, net/cycle.rs, service/build.rs,
service.rs, capacity.rs, wasm.rs; tests in net/cycle_tests.rs, wasm/balloon_tests.rs, capacity/tests.rs.
- Figures move, routes do not. Open lines with a T-5426 B tail turn or C lent turn (Tallinn [P, Pu]) and balloons routed
  in balloon mode since T-5729 lose a turnaround a round trip and a second terminus. NYC figure diff at landing (land if
  no line moves over 20% and the average under 3%); list Tallinn's lines that move.
- Money: running cost is per km (money.rs:350-369), unchanged. Trains needed fall where a round trip shortens
  (`cars_needed` money.rs:613-621, `trains_to_buy` :645 via `apply_paid` at an edit). No track or crossover charge.
- Tests: (1) `teardrop_tail` one-way balloon, lap with the tail turn stored by the test: one own end standing 0, one
  turnaround a lap, one Terminus (First), `turn_count` 1, no turn limit; (2) open line First-Mid whose run starts with
  that tail turn: one turnaround at First, `end_back` still dwells; (3) finding 4: an open run reversing at a track end
  and coming back through its first stop is not own; (4) `cycle_cost` equals the search on (1) and (2). Changelog: one fix.
**B. Balloon first stop where trains stand, plus test g, about 45 min.** runs.rs, invariants.rs, net/cycle.rs,
wasm/polylines.rs, the 7 `settle_auto` callers; tests in invariants_tests.rs, polylines_tests.rs, net/cycle_tests.rs,
wasm/tests/scenes.rs (+ docs/test-scenes.md). No figures expected (the service reads the path); saved balloons' Auto
first stops settle on load (world/load.rs:63) to the platform trains arrive at; scan NYC and Tallinn for a balloon whose
Pinned First now breaks I2. Tests: I2 holds with First Pinned on the arrival side; the stand point is on the lap's last
entry. Test g: `teardrop_tail` gains a stem length (default as now), about 12 km; stops First, Mid, First; a crossover
on Mid's arrival side drawn as `t5666_teardrop_balloon_turns_by_a_stub_turn` draws First's; the free balloon search
turns at Mid, `no_partway` goes around. T-5666 missed it twice: one try, then report.
## 5. Overlaps
- T-5772 (landing now): only its test-module line in wasm.rs (ours :687). T-5661: A none (no cycle.rs or service); B shares wasm/lines.rs (ours :181, :1297; its
  :45-152, :1080-1106): rebase. T-5664 (running): A shares net/validate.rs (its :315-400, ours :614-640): rebase; B
  edits wasm/onetrack.rs:261 beside its :257 and world/impact.rs: land B after T-5664. T-5667 waits for A and B.
## Unsettled
- Capacity holds the run end at the stop (as `close_stand` and E7's stub rule), not where the train changes ends.
- Open lines are fixed too (design: "reported, not patched for loops alone"); their shift shows in A's figure diff.
