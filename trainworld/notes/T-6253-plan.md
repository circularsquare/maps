# T-6253 plan: the batch carries lines it should, the cycle search finds long cycles, no pass starves another

Written against master 2b8c90042, for after T-6243 lands (its `t6243_korea_loads_in_time` and `load_waited` are reused)
and after the v0.5 beta. Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/`. Structural
track work: each landing runs alone in sim/src/track/ and holds the files in "Production files". Reviews folded in:
Neon's check (notes/T-6253-check.md) and Fable's design review (artifacts/trainworld/claude-reviews/t6253-plan-fable.md).

## The orchestrator's read, tested against the code
- **Right: the budget is shared.** `Pass::settled` counts for a whole `search_one` call: every start of the
  existing-track pass, then every candidate pass (`with_cands` per start, its reuse passes, both `without` passes per
  collision in `propose_on`). Past `CYCLE_SETTLE_MAX` every later `search` stops at its first pop, and `best?`
  (net/cycle.rs `search_one`) returns None, dropping `capped`. A start that cannot close (a terminus with no crossover
  at stop 0) can eat the budget before a start that closes is tried. T-5420 (4aa011bad) made the cap per call with no
  reason recorded.
- **Wrong in letter: there is a lower bound.** `Pass::rest` is the straight line at `v_top` to the next stop and
  between later stops, plus the turnarounds still to stand. Never built: T-5415's per-hop cap. And no lower bound ends
  a search that cannot close: with no upper bound nothing is pruned.
- **Why the bound is weak.** `v_top` is 320 km/h wherever one high-speed piece exists, so on a 2-3 hour cycle `rest`
  falls about 2 hours short; every state within that slack is settled in every layer, about 100 layers on a 50-stop
  line. A station with passing tracks has a through track with no platform, and only a step that stops leaves its
  layer, so with 559 of them each layer can run on along the whole line.
- **Not shown yet: why the batch needs a fresh search at all.** A search that finds nothing writes no op
  (world/impact.rs `rederive_ops`), so a line is broken only when the edit itself made its stored path invalid and
  nothing repaired it. In T-6243's probe (`.tw-trees/t6243/trainworld/sim/target/agent-test.log`, 12-11 23:05) the
  430-station edit, with every station of a broken line left out, broke 6 of the same lines (31, 34, 35, 64, 65, 156)
  with no batch station stopping on them; one station at a time never does. So the first fault may be the carry: the
  batch invalidates paths it should carry. Then the search's cap stops the repair. T-6179's "most likely the cap" for
  day-324's lines 2, 11, 26 is also unchecked. Step 1's probe answers both before any change.

## Simplest model and invariant
**Invariant: an edit that leaves a line's track in place carries its path, whatever else the same edit does; and
`route_cycle` / `propose_cycle` return the quickest cycle (R21, D1) whenever one exists, within one budget per pass,
with master's tie order.** No stored state: everything lives in one call.

- **Landing 0 (only if the probe finds a carry fault): fix the carry.** If the probe shows broken lines whose path
  turned invalid at an entry a batch station's ops touched, though one station at a time carries it, that fault is
  fixed first, as its own landing with its own short plan from the probe's lines. It shifts no routes and may be all
  T-6253's goal needs. Not planned here: its place is unknown until the probe names it.
- **Landing 1 (T-6253): one pass, all starts; a budget per pass; `propose_cycle` runs only candidate passes.**
  - `Pass::search` takes the starts as a list; `State` gains its start's index; the close compares with that start's
    entry. The first cycle closed bounds every start, so a start that cannot close is searched only up to the best
    cost, never to the cap. Deletes `search_one`'s per-start loop, the plain-cost start order and `with_cands`' loop.
  - **Master's ties kept.** The pass stops at a popped bound above the best (not equal to it), and an equal-cost close
    replaces the best only if it lays no candidate where the best lays one (existing track wins a tie: D1 and the
    precedence rule), then if its start comes earlier in `cycle_starts` order (master's strict `<` across starts). So
    the NYC figure diff should be exactly zero; any change is a finding.
  - `Pass::settled` restarts at each `search` call; `capped` stays set for the call. A call settles at most the cap
    times its passes.
  - With candidates, the existing-track pass goes: the candidate pass includes every existing-track move at no extra
    price, and the tie rule above keeps master's answer. Its other jobs (bound, start order) went with the first item.
  - Probably not enough on Korea by itself (one start may already pass the cap there): the probe says.
- **Landing 2 (T-6253 left part), only if the probe shows a single start passing the cap: hop floors.**
  - Each hop's floor is its quickest run in a running-time-only relaxation: every derived part both ways at its own
    running time, reversals free, no candidates needed (a crossover only joins tracks of one piece), waypoints
    ignored, a hop ending at the stop's station node or its stand-in (`serves`). Cheaper than any real step, so the
    bound stays admissible however the real prices change later; no second copy of the step rules. This also settles
    Neon's three gaps (stops reached by `into_cands`, `stub_shunt_out` after a shunt, stand-in and wrong-way arrivals):
    the relaxation has no arrival rule to miss.
  - Computed once per `route_cycle_in` call, for each distinct stop sequence (an open line's cycle; a loop's laps),
    without `mirror` (still a lower bound). `aim`'s rest becomes the later hops' floors plus the turnarounds; the
    straight line stays for the hop in progress. A hop with no relaxed route ends the call with None.
  - A standing `debug_assert` at each stop arrival: the hop's real cost is at least its floor. The bound may drop by a
    whole floor at a stop, so a state can be settled twice; `search` already re-pushes a cheaper label.
- **Which answers change, and why they are right.** (1) A search that hits the cap today with no cycle returns the
  quickest cycle: a line an edit touched is routed, not broken (R33), and the mend's proposal gets its crossovers
  (D1). (2) One that hit the cap with a cycle found returns the quickest (R21). Uncapped searches are already the
  quickest and keep master's ties. A line whose only cycle is a long detour runs it instead of showing broken: that
  question goes to Anita before the build (below).

## Ask Anita before the build
Ask Anita: An old line whose end has no crossover to turn on can sometimes still run by going far out of its way to
turn around: day-324's lines 2, 11 and 26 would take 3.5, 4.3 and 2.1 hour round trips (they stop today, decided
12-11). Once the search can find such long routes, should these lines run them, or show broken with "no way back"?
My pick: show broken past a generous limit chosen from the probe so no line that runs on live today breaks; it is
also the one thing that makes a search with no cycle end fast. If she picks the limit, it is a new rule row and its
own landing; if she picks "run them", landing 2 goes ahead as planned.

## Steps
1. **Probe on master** (temporary, gone before the report). (a) A thread-local tally in net/cycle.rs#search_one,
   switched on by the timing tests, tagged with the current progress step: per pass that hits the cap, the line,
   layers, starts, states per start, whether any start had closed; per step: calls, passes, capped, found, ms. (b) In
   world/reroute.rs after the batch's edit, for each line of `ran` that fails `check_line`: its first entry that fails
   (`path_runs` / `steps_on_at`), the piece and which batch station's ops touched that piece, and whether its fresh
   search was capped. (c) Per rail line, a digest of path, return and runs at the end of the load
   (wasm/load_timing_tests.rs#load_timed). Run `t6243_korea_loads_in_time` and `t6179_day324_loads_in_time`.
   Write to notes/T-6253.md: baseline seconds per step; lines broken, mended, stopped; of Korea's 79 broken, how many
   had a starved candidate pass; the carry faults; the digests' file. Then stop and report: the orchestrator decides
   landing 0, and T-6252's fate, from these numbers.
2. **Landing 1** in net/cycle.rs and net/propose.rs; `t5415_settle_cap_per_call` becomes per pass.
3. **Landing 2** only under its condition above.
4. Each landing: module comment in net/cycle.rs (its "existing track only first" lines) and `CYCLE_SETTLE_MAX`'s
   comment rewritten. No track-rules rows change. Changelog per landing, `--fix`, area track: "Long lines on big maps
   no longer break after an edit when the track still lets them run."

## Readers, from a search (production code; tests by grep)
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `Pass::search` | net/cycle.rs:1038 (`search_one`); net/propose.rs:216 (`with_cands`); net/cycle_tests.rs:206 | net/cycle.rs |
| `Pass::new`, `aim`, `rest` | net/cycle.rs:1031; :584 (`rest`), :674, :803; net/cycle_tests.rs:204 | net/cycle.rs |
| `settled`, `cap`, `capped` | net/cycle.rs:684-686, 1053; net/cycle_tests.rs:209 | net/cycle.rs |
| `Cycle::capped` | net/cycle.rs:965; wasm/vias.rs:274 (`via_slot`); net/cycle_tests.rs:65, 210, 211 | net/cycle.rs |
| `cycle_starts` | net/cycle.rs:1037; net/cycle_tests.rs:205 | net/cycle.rs |
| `search_one` | net/cycle.rs:946 (open line), 1006, 1011 (`route_lap`) | net/cycle.rs |
| `route_cycle_in` | net/cycle.rs:871, 879; net/propose.rs:257; net/cycle_tests.rs:209, 211 | net/cycle.rs |
| `with_cands`, `propose_on` | net/propose.rs:230, 243; net/cycle.rs:1046 | net/propose.rs |
| `route_cycle` | net/cycle.rs:226, 232 (`CycleInput::route`), 907 (`plain_cycle`), 931; wasm/detour.rs:95, 111; wasm/turns.rs:303, 411, 458; wasm/vias.rs:206; world/impact.rs:53 (`Frozen::capture`), 279 (`rederive_ops`) | net/cycle.rs |
| `route_cycle_under` | wasm/vias.rs:208, 211 (`route_via_cand`) | net/cycle.rs |
| `propose_cycle` | net/cycle.rs:907; wasm/detour.rs:96; wasm/platforms.rs:639, 660; wasm/turns.rs:312; wasm/vias.rs:354 | net/propose.rs |
| `plain_cycle` | runs.rs:504; wasm/lines.rs:1444; bench.rs:199; sim/src/bin/lanes_parity.rs:229 | net/cycle.rs |
| `CycleInput::route` | wasm/crossovers.rs:2163, 2232; wasm/lines.rs:31, 40; wasm/platforms.rs:525; sim/src/bin/lanes_parity.rs:215 | net/cycle.rs |
| `CycleInput::on_track` | passing.rs:405; wasm/crossovers.rs:1751; wasm/mend.rs:183; wasm/saves.rs:71; wasm/turns.rs:370; world/load.rs:74, 268, 300, 781 | net/cycle.rs |
| a failed route in an edit | world/impact.rs:316-327 (`rederive_ops`: no op written, the stored path stays) | world/impact.rs |
- Public signatures stay; only `Pass::search`, `search_one` and `with_cands` change inside net/. `scan_tests.rs`
  counts `route_cycle_in` calls, unchanged. The test-only `Bound` switch (`via_slot`) is unchanged.

## Deletes
- Landing 1: `search_one`'s per-start loop, the `plain` cost list and its sort, the existing-track pass when the call
  has candidates, `with_cands`' loop over starts.
- Landing 2: the straight-line sum of later hops in `Pass::new`'s `aim`.
- The probe.

## What the player will see
Big older saves lay their passing tracks in one edit with no line broken (T-6243's halving stops splitting). Lines
on big maps that showed broken after an edit, though their track still lets them run, run again. Old lines the load
could not convert get their crossovers more often, so fewer stop after loading (Korea: fewer than master's 79). Line
edits, platform clicks and hovers on big saves are quicker. Routes elsewhere stay exactly as before: the NYC figure
diff should show no change. Whether far-detour lines run or show broken is her answer above.

## Edit time
- Quicker: `propose_cycle` (one pass fewer; platform clicks run it per slot, wasm/platforms.rs:639, 660); a search
  whose first start can't close; with landing 2, any search on a long line on a big save.
- Dearer, named: after landing 1, a line with no cycle even with crossovers floods one candidate pass, which costs
  more per state than the plain pass it replaces. With landing 2, a hop no relaxed route reaches floods the relaxed
  network once (one whole-network pass, cheaper per step than a layered state), and a hop whose only route is a long
  detour floods a large part of it, once per such hop.
- Stop rule: landing 2 lands only if no NYC edit kind in edit_bench is slower than master's.
- Nothing per preview; no cache skipped; no stored state.

## Production files
- trainworld/sim/src/track/net/cycle.rs#State#Pass::new#Pass::search#Pass::rest#Pass::floors#search_one#route_cycle_in
- trainworld/sim/src/track/net/propose.rs#with_cands#propose_on
- trainworld/sim/src/track/params.rs#CYCLE_SETTLE_MAX (comment only)
- trainworld/sim/src/track/net/cycle_tests.rs#t5415_settle_cap_per_call#t6253_one_pass_all_starts#t6253_unreachable_hop
- trainworld/sim/src/track/wasm/load_timing_tests.rs#load_timed#t6243_korea_loads_in_time (mended and stopped counts, digests)
- trainworld/sim/src/track/world/reroute.rs (probe only, gone before the report)
- trainworld/notes/T-6253.md
- Read only: world/impact.rs, wasm/turns.rs, wasm/mend.rs, passing.rs, world/load.rs.

## Done command, tests, stop rule
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`.
- `T6179_SECS=3600 ... test t6243_korea_loads_in_time -- --ignored --nocapture`; `T6179_SECS=600 ... test
  t6179_day324_loads_in_time -- --ignored --nocapture`; `... test t5531_real_saves_hold_invariants -- --ignored
  --nocapture` (NYC, Tallinn). Each at step 1 and after each landing, with per-line digests compared.
- Tests: `t6253_one_pass_all_starts`: a terminus with no crossover at stop 0; the cap is the count the all-starts
  pass settles (measured as `t5415_settle_cap_per_call` does); master's start-by-start search returns no cycle under
  it, the new pass the same cycle as uncapped. `t6253_unreachable_hop` (landing 2): a line whose middle hop's track is
  deleted gets None, settling fewer states than master. Fixtures from net/cycle_tests.rs `fixture`.
- `node trainworld/checks/gates.mjs --change fix`.
- Stop rules: (a) the probe shows the batch's broken lines were not capped: report the lines and the carry faults,
  stop. (b) Any per-line digest differs from step 1's on a line master kept running and the change was not a capped
  search found: stop and report it. (c) A rail line master keeps running is broken after: stop and report. (d) Any
  NYC edit kind slower in edit_bench: landing 2 does not land. (e) The `debug_assert` fails: a test failing
  unexpectedly, stop and ask.
- Budget: "Trip figures, sim" and "Edit speed" rows; the worker asks for 1 edit_bench NYC run per landing.

## Estimate and builder
Similar: T-6179 132 min, T-6252's plan 120 min, "Trip figures, sim" median 45, "Edit speed" 41. Step 1, the probe
with two baseline runs: **about 40 min**. Landing 1: **about 60 min**. Landing 2: **about 75 min**. Landing 0: its own
plan. **Builder: Astra** (`codex_agent.py`), resumed for each landing.

## T-6252
Stays open until the probe shows how many of Korea's 79 broken lines had a starved candidate pass (decided). If most
were starved, landing 1 does its work and T-6252 closes; if few, its fix 1 (no second reload) still pays.

## What simpler exists (not chosen)
- Raise `CYCLE_SETTLE_MAX`: finds the long cycles, but every failing search then floods the whole network.
- T-5415's per-hop cap: not exact; an arrival that dead-ends (a terminus with no crossover) needs a dearer one it would
  cut. Only a rule ends every failing search early: the limit in the ask above.

VERDICT: simplest, staged: probe first; a carry fault there is fixed before any search change; landing 1 only deletes
and keeps master's ties; landing 2's floors are the one new piece, built only if the probe shows a single start
passing the cap.
edit time ok (quicker for proposals and long lines; landing 2 blocked by any slower NYC edit kind)
derived state: none
visible: big old saves lay passing tracks in one edit; lines with track left keep running after edits; fewer stopped old lines
gaps: the cause of the batch's invalid paths is unknown until the probe; the far-detour question is hers
