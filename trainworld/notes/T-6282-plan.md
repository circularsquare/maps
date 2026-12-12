# T-6282 plan: the load's return fill asks only for a return to the saved route

Written 12-12 against master 6b5affd51, read only; nothing here was run. Paths are under `trainworld/sim/src/track/`
unless they start with `trainworld/`. Per-line figures: `artifacts/trainworld/scratch/t6210/tree-test.log`.

## What the fill does, and why most of it is thrown away
- `TrackWorld::reload_with` (world/load.rs) searches each two-way rail line that holds no passing return and whose run 0
  passes on its own: `CycleInput::on_track` routes the quickest whole cycle, and the result is kept only if
  `d.path == saved_path`, `d.stops == saved_stops` and the strict check passes.
- So the fill only ever keeps a cycle whose run 0 **is the saved path**. On day-324 all 101 searched lines held no
  return (`stored=None` in every row). 36 found no cycle (2.9 s), 53 found one whose run 0 moved (1.8 s), 12 were kept
  (0.15 s).
- T-6274 showed the cost per state can't be cut further, so the saving has to come from searching fewer states.

## Simplest model and invariant
- **Store once?** No. A first load of an old save has nothing stored to read; that is the case the goal names. A save
  that loaded once and was saved again already stores the returns the mend wrote.
- **Can a search that can't succeed be known before it runs?** Yes, for the fill. A cycle the fill keeps has run 0
  equal to the saved path. So if no cycle with that run 0 exists on the track, the full search's answer is thrown
  away whatever it is, and it need not run.
- **The pinned search** asks that question directly: the same `Pass::search`, with every run-0 step held to the saved
  path. Its states are the full search's states with run 0 on the pin, and their costs are the same. Run 0 shrinks to
  a chain, and there is one start (the pin's first entry), not every track leaving stop 0. Only run 1, the way back
  from the saved run's end, is searched freely.
- **Invariant: the fill keeps exactly the lines, routes and returns master keeps. It runs the full search only for
  lines where a cycle with the saved run 0 exists, or where the pinned search hit its cap.**
- **Why the invariant holds.** If master's search returns a cycle with run 0 == pin, that cycle's states all lie in the
  pinned search's graph at the same costs. An uncapped pinned search then finds some cycle, so its None proves master
  keeps nothing. A pinned search that caps counts as "may exist", so the full search runs as on master. Where the full
  search runs, it is master's call unchanged: no bound, no new tie. So a kept line keeps master's exact cycle.
- **Not chosen:**
  - *Accept the pinned cycle itself.* Its return can be dearer than the quickest cycle (R21), and the 53 lines whose
    run 0 moved would now be filled instead of mended. Routes and mended lines would change.
  - *Bound the full search by the pinned cost.* A* already pops nothing above the winner's cost, so this saves little.
    It would also change what a capped search returns.
  - *Drop the fill.* T-6210's plan: the merge's and passing's `ran` sets, and the mend, would change.

## Changes
- **net/cycle.rs**
  - New `Pin { run0: &[PathEntry], capped: bool }`, one owner of the question and its answer.
  - `State` gains the pin index: the run-0 entry the state stands on, a constant past run 0, and 0 when unpinned.
    `State`'s size stays 24 bytes; `start` may narrow to u32 if needed.
  - `Pass` gains `pin: Option<&[PathEntry]>`, set by `search_one`, so `Pass::new` and the `Pass::search` signature are
    unchanged (cycle_tests.rs and propose.rs untouched).
  - `Pass::search` with a pin:
    - the starts are filtered to the pin's first entry (None if it isn't a start);
    - a step from a run-0 state (k ≤ k0) is allowed only if the entries it adds to the path equal the pin's next
      entries;
    - a step that leaves run 0 (k2 > k0, the close of a loop lap included) is allowed only from the pin's last entry.
    - "The entries a step adds" means one entry, or a shunt's legs as reconstruction lays them out. That becomes one
      helper, used by both the reconstruction loop and this check: one copy of the shunt layout.
    - On return it ORs its `capped` into the `Pin`.
  - `search_one` and `route_lap` take the pin. `route_cycle_in` becomes a wrapper passing None to a new
    `route_cycle_pinned_in`, which pins only lap 0 or the open line's search (never lap 1, never with candidates), so
    propose.rs:264 and the tests keep calling `route_cycle_in`.
  - New `CycleInput::on_track_from(net, l, d, run0) -> bool`: `on_track`, kept only if `d.path == run0`. First it runs
    the pinned search with `no_partway` off (a superset of both of `route_with`'s tries), and returns false at once on an
    uncapped None. Loops with `loop_kind == None` skip the pinned check, because `apply_runs` may swap their path
    for `branch_end`'s.
- **world/load.rs `reload_with`**: the fill calls `on_track_from(.., &saved_path)` in place of `on_track` and its own
  `d.path == saved_path` test. The stops, strict check and `set_line` conditions stay as they are.

## Readers, from a search (file:line on master)
| Thing | Readers | Owner |
|---|---|---|
| `State` | cycle.rs:398 (def), :707, :844, :859, :862 | net/cycle.rs |
| `Pass` / `Pass::new` | cycle.rs:469, :510, :1072; cycle_tests.rs:202, :231 | net/cycle.rs |
| `Pass::search` | cycle.rs:1076; propose.rs:224 (`with_cands`); cycle_tests.rs:204, :211, :214, :233, :237 | net/cycle.rs |
| `search_one` | cycle.rs:987, :1047, :1052 | net/cycle.rs |
| `route_lap` | cycle.rs:991, :1001 | net/cycle.rs |
| `route_cycle_in` | cycle.rs:912, :920; propose.rs:264; cycle_tests.rs:206, :208, :240 | net/cycle.rs |
| `on_track` (unchanged; fill moves off it) | world/load.rs:69 (fill), :278, :310, :791; passing.rs:405; wasm/crossovers.rs:1751; wasm/mend.rs:195; wasm/saves.rs:71; tests | net/cycle.rs |
| `reload_with` | world/load.rs:18, :24; wasm/saves.rs:173 | world/load.rs |

Only the fill keeps a cycle on path equality. Every other `on_track` caller accepts any cycle, so the pin has no
cousin to fix.

## Deletes
- The fill's inline `d.path == saved_path` test (it moves into `on_track_from`).
- A temporary fill timer and per-line row in `reload_with` (pinned outcome found / none / capped, pinned ms, full ms),
  used for the report and gone before it.

## What the player will see
An old save (from before stored returns) opening for the first time spends less time on "deriving the network". On
day-324 that step is 5.8 of 48 s, so halving the fill saves about 2.5 s, about 5% of the load. Routes, returns, and
which lines are mended or broken stay exactly as they are. Reloads after bulk builds skip the same doomed searches.
No new player text. No changelog item: 5% of one old save's first load is too small to notice.

## Edit time
- No whole-world scan inside a loop, no cache skipped, no work added per edit or preview.
- The pinned search runs only in the fill (`reload_with`, on load and full reload).
- Every search hashes a State 2 bytes wider, inside the padding it has today. If perf_bench shows it, the builder
  narrows `start`.

## Derived state
None. The pin lives for one call.

## Production files
- trainworld/sim/src/track/net/cycle.rs#Pin#State#Pass#Pass::search#search_one#route_lap#route_cycle_in#route_cycle_pinned_in#CycleInput::on_track_from
- trainworld/sim/src/track/world/load.rs#reload_with
- trainworld/sim/src/track/net/cycle_tests.rs#t6282_pinned_run0
- trainworld/notes/T-6282.md

`--files "trainworld/sim/src/track/net/cycle.rs#Pin#State#Pass#Pass::search#search_one#route_lap#route_cycle_in#route_cycle_pinned_in#CycleInput::on_track_from,trainworld/sim/src/track/world/load.rs#reload_with,trainworld/sim/src/track/net/cycle_tests.rs#t6282_pinned_run0,trainworld/notes/T-6282.md"`

Read only: net/propose.rs, world/impact.rs, wasm/load_timing_tests.rs. No docs change: docs/track-and-service.md:388-391
("else the cycle router, so loading moves no route") stays true.

## Tests (what each must show)
- `t6282_pinned_run0`: fixture from `t6253_one_pass_all_starts` (cycle_tests.rs:219: double track, Tail stations,
  E's platform pinned on the second track). It must show:
  - (a) with the pin set to `route_cycle`'s run 0, the pinned search finds a cycle of the same cost, uncapped;
  - (b) a run 0 that can't close finds None, uncapped, and settles fewer states than the full search, with
    `on_track` giving a different run 0 or none. Example: one along the first track with E Auto, or (a)'s run 0 cut
    short of E;
  - (c) a pin whose first entry isn't a start gives None.
  - If (b)'s shape doesn't come out in 2 tries, keep (a) and (c) and say which shape is needed.
- Day-324 is the real proof: digests, mended and broken lists equal to master's.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (allowed)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6282 -- --nocapture` (allowed)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6179_day324_loads_in_time -- --ignored --nocapture`
  (allowed, default 600 s; once on the tree with the temporary timer, for the digests)
- `node trainworld/checks/gates.mjs --change fix` (allowed)
- **Orchestrator's builder, under the hold, master then tree in one session** (the hold form is refused for workers),
  as in `artifacts/trainworld/scratch/t6210/runs.ps1`:
  `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Run "venv\Scripts\python.exe trainworld/tools/agent_cargo.py [--tree t6282] test t6179_day324_loads_in_time -- --ignored --nocapture"`
- Budget row "Loading, memory": the full suite, the day-324 pair, and 1 perf_bench NYC (the orchestrator's call; NYC
  stores its returns, so it is expected flat).

## Stop rules (all against master's run in the same session)
- (a) Any `digest` line, the mended list or the broken list differs from master's: stop and report the lines. Don't
  land: the invariant broke.
- (b) The tree's "deriving the network" step isn't faster than master's: report the per-line table. Don't land.
- (c) Goal met: the tree's step is at most 54% of master's. That is 100% minus half the fill's share: the fill was
  4.90 of the 5.28 s step (93%) in T-6210's timed run. The temporary fill timer gives the tree's own fill seconds as a
  cross-check.
- (d) Faster but above 54%: land (same results, a gain), finish `--left`, and report the per-class table (pinned none /
  found / capped; ms). The rest goes after the class that still costs, most likely run-1 floods on the 36. Whether that
  is worth doing is judged at landing (her 11-30).
- (e) A new test fails unexpectedly: stop and ask, with expected and got.

## Interactions
- **T-6253** (notes/T-6253-plan.md):
  - Landing 1 is on master: one queue for all starts, a budget per pass, ties by (cost, lays, start). The pinned search
    is that same pass with one start, so the queue, budget and tie order are untouched.
  - Landing 2 (hop floors) was never built and T-6253 is closed. If floors come later they tighten `rest`, and the
    pinned search gains from them unchanged. The pin restricts steps and doesn't depend on the bound.
  - The cap stays the same per pass. A capped pinned search defers to master's full search, so no line's fate depends on
    the new search's cap.
- **T-6276** (nine Korea lines' crossovers, being diagnosed):
  - That work is in the mend's candidate passes and the room checks in `lay_candidate`. Here the pin is never set with
    candidates, and the mend is untouched.
  - Every fill outcome stays the same, so Korea's broken and mended lists, T-6276's baseline, don't move. Korea's first
    derive step (1.0-1.6 s) may get a little quicker.
  - Only file overlap: net/cycle.rs, if T-6276's fix changes `search_one` or `route_cycle_in`. Whichever lands second
    rebases. `route_cycle_in` keeps its signature, so propose.rs stays clear.

## Estimate and builder
- Similar landed search changes, launch to landing:
  - t6252: 74 min, +61/-18 lines
  - t6252b: 55 min, +65/-31
  - t6209: 52 min, +59/-20
  - t6253p: 40 min, +43/-51
- Astra's own minutes in agent-tokens.jsonl are per resume (1-24 min) and undercount.
- This change is about +90/-10 lines, plus two day-324 runs of about 1 min each: **about 60 min**.
- **Builder: Astra** (track work). The orchestrator's builder runs the held master/tree pair.

VERDICT: simplest
edit time ok
derived state: none
visible: an old save's first "deriving the network" step shorter (day-324: about 2.5 of 48 s if the goal is met); routes, mended and broken lines unchanged
gaps: how much the pinned search saves on the 36 lines with no cycle depends on where in run 1 they fail (not measured: T-6210 logged ms, not states or layers). Stop rule (d) covers a partial gain.
