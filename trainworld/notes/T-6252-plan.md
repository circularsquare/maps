# T-6252 plan: the old-line mend searches each network once, and no full reload follows it

Written against master 341c7bcf9, for after T-6243 lands (its test `t6243_korea_loads_in_time` and helper
`load_waited` are reused) and after the v0.5 beta. Paths are under `trainworld/sim/src/track/` unless they start with
`trainworld/`. Cause: notes/T-6252-diagnosis.md (fixes 1 and 2). Fix 3, a bound on failing searches, is T-6253's.

## Simplest model and invariant
- **Invariant: the same line results as master.** Every rail line's path, return and runs, the crossovers laid and the
  lines left broken are what master gives, on her Korea save and in every test. What changes is how often the same
  answer is worked out: within one `lay_line` an existing-track cycle search runs once per network state, and a load
  does its strict line repairs once, not again after the mend when they change nothing.
- **Fix 2 model: one answer per network state.** `lay_line` keeps the last existing-track answer with `out.mark()` at the
  time it was found. Any step that would search the same line on existing track (`terminal_scissors`, each `lay_input`
  round, `write_cycle_runs`) takes that answer while the mark is unchanged, else searches and replaces it. When the
  answer is "no cycle" for an open line, `propose_cycle` skips its own existing-track pass and starts its candidate
  passes with the states that pass would have settled. A round's mark only grows (a lay) or shrinks (an unlay) and every
  round with a moved mark searches again, so an equal mark means the network searched, as long as unsketching restores
  the network exactly (checked, below).
- **Why not the diagnosis's direction (the Proposal carries its pass's result, `lay_input` drops `route_cycle`).** Not
  the same answer: `propose_cycle`'s existing-track pass runs with Auto stops' platform leaning off (`Pass::new`'s
  `prefs`), so its cost differs from `route_cycle`'s by the tie-breaks in `Pass::stops` (0.05 s, 1.5 s unaimed), and
  `lay_input`'s `best_closed` would pick a different round to keep, which changes crossovers laid. And under
  `MidRun::UntilClosed` (every line edit, crossovers.rs:1798) the turnbacks-only filter must be known before the
  proposal, which a result coming out of the proposal is too late for. A "no cycle" answer is the one case where the two
  passes agree (the lean changes costs, not which states are reachable), and it is the expensive case.
- **Why charge the settled states.** `Pass::settled` is shared by the whole `search_one` call, so on master a line whose
  existing-track pass reaches `CYCLE_SETTLE_MAX` leaves its candidate passes no budget: `propose_cycle` returns None and
  the line gets no crossovers (likely part of why about half the mend fails; the probe counts it). Not charging would
  change which lines are mended and add up to 200,000 states per failing round. T-6253 can now change that budget in
  one place.
- **Loop lines** keep master's two searches: lap 1's search depends on lap 0's proposal, so the plain pass of a loop is
  not the same search. Only an open line's single search is shared.
- **Fix 1 model: the strict repairs run once.** After the mend, `reload_as_saved` derives once and reservices; it skips
  `migrate_runs`, `keep_backs` and the return fill, which on master re-try every broken line (about 37 of the 39 s). This
  is exact only if those steps change no line after the mend. They can in principle: a line the mend failed may close
  on a crossover laid for a later line, and a line broken before the load's passing tracks may find a return on the
  final network. So fix 1 is gated: the baseline probe records what they change on Korea and day-324. If they change any
  line, fix 1 is not landed (stop rule); the 39 s then waits for T-6253's bound, which makes those searches cheap
  without a rule change.

## Changes
1. **Probe first, on master's code** (temporary; gone before the report). In net/cycle.rs#route_cycle_in a thread-local
   tally per call: ms, states settled, capped or not, found or not, with or without candidates. mend.rs#mend_cycles
   prints per mend line its searches by kind and their ms, and a summary: searches (capped / exhausted with no cycle /
   found) count and ms, how many `propose_cycle` calls were starved by a capped first pass, and the mend's ms not in
   searches (sketches). In world/load.rs#reload_with, when called from the mend's reload, print the ms of
   `migrate_runs`, `keep_backs` and the fill loop, and every line each changed (fill: `set_line` ok; keep_backs: the
   lines whose return it set or cleared), marked mended, stopped or other. wasm/load_timing_tests.rs#load_timed prints
   one digest per rail line (path, return path, runs) and a combined one. Run `t6243_korea_loads_in_time` and
   `t6179_day324_loads_in_time` on master: the baseline figures, digests, broken lines and fix 1's gate.
2. **net/cycle.rs**: a small answer type for one existing-track search: the cycle, or no cycle with the states its
   search settled (given only for an open line's single search; none for a loop). `route_cycle_in` returns it on
   failure; `search_one` gains "skip the existing-track pass, it found nothing after settling n states": starts then go
   in `cycle_starts` order (master's stable sort of all-infinite costs), the bound is `ub`, and `Pass::settled` starts at
   n (capped where n is past the cap). `route_cycle` and `route_cycle_under` read the cycle out of it as now. A pub
   `Network::cycle_answer(&CycleRuns)` gives the answer. `CycleInput::route` / `on_track` take an optional known answer
   for the first search (the `no_partway` fallback still searches).
3. **net/propose.rs**: `propose_cycle` stays; a sibling takes a known answer and hands its settled count to
   `search_one` when it is "no cycle". `propose_cycle` calls it with none.
4. **wasm/turns.rs**: the known answer with its mark is one `&mut Option<..>` slot owned by `lay_line`.
   `terminal_scissors` searches through `cycle_answer` (or reuses) and leaves it in the slot; `lay_input` takes the slot,
   per round reuses or searches, keeps `best_closed` and `turns_only` exactly as now from the answer, and calls the
   propose sibling with it; `write_cycle_runs` takes the slot (callers with `out` None pass none). `lay_input`'s other
   callers pass an empty slot, except `check_detour_offer` (wasm/detour.rs), which puts its `now` in it (same input, same
   network).
5. **world/load.rs#reload_with** splits into three with one copy each: `derive_all` (the owed/service reset, the
   "deriving the network" step, `touch_all` and derive), the line repairs (faces, home, bundles, loaded crossovers,
   `migrate_runs`, `keep_backs`, the fill and its derive, merge, old loops and passing), and `reservice` (from "settling
   lines" to `retime`). `reload_with` calls all three; **wasm/mend.rs#reload_as_saved** calls `derive_all` and
   `reservice`. Only if the gate passes.
6. **Check mode** (temporary): a switch under which every reuse also runs the search it skips and asserts the same
   answer (cycle equal; for a skipped plain pass, no cycle and the same settled count). On for one full suite run and
   the after-run of day-324; off for Korea's timed run (its digests are the end-to-end check). A mismatch is a test
   failing unexpectedly: stop and ask with what it expected and got.
7. **notes/T-6252.md**: probe summary before and after, both timings, the gate's result. No rule doc changes.
8. **Changelog**: one raw item, `--fix`, area loading, `--note "fixes unreleased mend"`: "Older saves load faster
   when their lines are converted."

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `route_cycle` (same signature) | net/cycle.rs:226, 232 (`CycleInput::route`), 907, 931; wasm/detour.rs:95, 111; wasm/turns.rs:303, 411, 458; wasm/vias.rs:206; world/impact.rs:53, 279; save/tests.rs:2175, 2187 | net/cycle.rs |
| `route_cycle_in` | net/cycle.rs:871, 879; net/propose.rs:257; net/cycle_tests.rs:209, 211 (`t5415_settle_cap_per_call`, unchanged meaning) | net/cycle.rs |
| `search_one` | net/cycle.rs:946 (open line, gains the skip), 1006, 1011 (laps, pass none) | net/cycle.rs |
| `Pass::settled`, `capped` | net/cycle.rs:684-686 (`search`), 1053; net/cycle_tests.rs:209 | net/cycle.rs |
| `propose_cycle` (same signature) | net/cycle.rs:907; wasm/turns.rs:312 (moves to the sibling); wasm/detour.rs:96; wasm/platforms.rs:639, 660; wasm/vias.rs:354; tests stubturn_tests.rs:55, 353, turns_tests.rs:130, wrongway_tests.rs:80 | net/propose.rs |
| `lay_input` | wasm/turns.rs:428; wasm/crossovers.rs:2267 (`plan_crossovers_for_edit_inner`); wasm/detour.rs:104 | wasm/turns.rs |
| `terminal_scissors` | wasm/turns.rs:424, 432 | wasm/turns.rs |
| `write_cycle_runs` | wasm/turns.rs:429, 434; wasm/crossovers.rs:2037 (`plan_terminal_scissors_ops`); wasm/saves.rs:216 (`load`) | wasm/turns.rs |
| `CycleInput::on_track` / `route` | 52 call sites (grep `on_track(`), signatures kept; only `write_cycle_runs` passes an answer | net/cycle.rs |
| `reload_with` | world/load.rs:18 (`loaded`), 24 (`reload`); wasm/saves.rs:173 | world/load.rs |
| `reload_as_saved` | wasm/mend.rs:77 (`mend_old_cycles`) | wasm/mend.rs |
| `keep_backs` | world/load.rs:52; runs_tests.rs:492; wasm/oneleg_tests.rs:1021 (unchanged; no longer run after the mend) | perdir.rs |
| `Scan::RouteCycle` count | wasm/scan_tests.rs:128 (hover, `> 12`; hover uses `propose_cycle`, unchanged); budgets there are upper bounds | track/mod.rs |
- Track rules touched, no row changes (behaviour is the same): R21 (one router, `route_cycle`), D1 (`propose_cycle`,
  `lay_input`), D2 (`ensure_terminal_scissors` via `terminal_scissors`), R63 (`lay_input`). Their Code links still resolve.

## Deletes
- `lay_input`'s unconditional `route_cycle` per round, and `terminal_scissors`' answer thrown away.
- `propose_cycle`'s existing-track pass where the caller already found no cycle.
- In `reload_as_saved`: the call of the whole `reload` (only if the gate passes).
- The probe and the check mode.

## What the player will see
Her Korea save, and any old save whose lines need converting, loads faster: the mend's share drops (how much depends on
the probe's split between searches and sketches; if searches are most of it, from about 180 s to roughly 60-90 s) and,
if the gate passes, the 39 s reload after it drops to about 2 s. The same lines run, with the same crossovers, and the
same lines are left broken. Line edits on big saves are a little quicker; nothing about them changes.

## Edit time
- Fix 2 removes work per edit and adds none: a reuse is one compare of an 8-length mark. No whole-world scan inside a
  loop, no cache skipped, nothing per preview.
- Expected: a line edit that closes on existing track runs 3 cycle searches instead of 4-5 (`line_cycle_closes`, the
  terminal check, the proposal's own pass; round 1 and `write_cycle_runs` reuse), so its search time drops by about a
  quarter to a third; an edit needing crossovers drops from 2 to 1 failing search per round, about half. On NYC the
  whole edit gains less (derive and service are most of it): the edit_bench run says how much.
- Fix 1 is load only.

## Derived state
None stored. The known answer lives inside one `lay_line` (or detour check) call, valid while `out.mark()` is
unchanged. It relies on unsketching restoring the network exactly; the check mode and Korea's per-line digests test it.

## Production files
- trainworld/sim/src/track/net/cycle.rs#route_cycle#route_cycle_in#search_one#CycleInput::route#CycleInput::on_track
- trainworld/sim/src/track/net/propose.rs#propose_cycle
- trainworld/sim/src/track/wasm/turns.rs#lay_input#terminal_scissors#lay_line#write_cycle_runs
- trainworld/sim/src/track/wasm/crossovers.rs#plan_crossovers_for_edit_inner#plan_terminal_scissors_ops
- trainworld/sim/src/track/wasm/saves.rs#load
- trainworld/sim/src/track/wasm/detour.rs#check_detour_offer
- trainworld/sim/src/track/world/load.rs#reload_with
- trainworld/sim/src/track/wasm/mend.rs#reload_as_saved#mend_cycles
- trainworld/sim/src/track/wasm/load_timing_tests.rs#load_timed
- trainworld/notes/T-6252.md
- Read only: wasm/crossovers.rs#run_line_turnbacks_core, perdir.rs#keep_backs, net/propose.rs#propose_on#with_cands.

## Done command, tests, stop rule
- Baseline (step 1): `T6179_SECS=3600 venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6243_korea_loads_in_time -- --ignored --nocapture`, then `T6179_SECS=600 ... t6179_day324_loads_in_time ...`, on master's code with the probe.
- After: `agent_cargo.py test --full` with check mode on; day-324 with check mode on (loads, no I1/I2/I5 break,
  digests equal to its baseline); Korea with check mode off: whole seconds, the mend step and the reload step beside
  the baseline's as shares.
- `node trainworld/checks/gates.mjs --change fix`.
- Stop rule: (a) any per-line digest or broken line differs from the baseline on either save: stop and report the line;
  (b) the gate: if the baseline probe shows `migrate_runs`, `keep_backs` or the fill changing a line after the mend on
  either save, land fix 2 only and report the lines (task left: the reload, behind T-6253); (c) if the mend step is not
  clearly below the baseline's, report the probe's split.
- Fixture: her saves through `load_real` (wasm/mend_tests.rs); no new unit test (the suite with check mode covers the
  reuse on every line edit in the tests; a standing check would break scan_tests.rs's budgets).
- Budget: "Trip figures, sim" plus "Edit speed": the worker asks the orchestrator for 1 edit_bench NYC run (new build).
  No game run, no WASM build: nothing in app/ changes. The NYC figure diff at landing must show no change at all:
  loading NYC runs no `lay_line` and no mend, so any change there means the reuse leaked; routes on old saves after
  the mend are checked by the Korea and day-324 digests instead.

## Estimate and builder
- Similar: T-6179's final run 132 min (with a real-save harness and game run), T-6243's plan about 70 min for one
  function plus two real-save runs; "Trip figures, sim" median 45 min, "Edit speed" 41. This is four Rust files of
  moderate edits, two baseline runs (Korea about 10-15 min after T-6243, day-324 about 2), the full suite, two
  after-runs. **About 120 min**, over the 90 min mark. If it must split: first landing the probe and fix 2 (about 90
  min; the probe also records fix 1's gate), then fix 1 as T-6252's left part (about 30 min, only if the gate passed).
- **Builder: Gemini Neon** (track work).

## T-6253
Easier, not harder: the existing-track answer and the candidate budget become one explicit value, so a bound in
`Pass::search` runs once per round instead of twice, and whether the candidate passes keep their own budget is one
choice in `search_one`. The probe's starved-proposal count tells T-6253 how many lines its bound would newly mend
(a result change it must state). If T-6253 lands first, fix 1's 39 s shrinks on its own.

VERDICT: simplest for fix 2 (one answer per network state, reused by the steps that already repeat it; the diagnosis's
version is not exact). Fix 1 is the simplest only if the gate shows the repairs change nothing; a simpler way to the
same seconds, with no gate, is T-6253's bound on failing searches.
edit time ok (fewer searches per line edit)
derived state: none stored; one answer kept within a call, keyed by the sketch mark
visible: old saves convert faster; same lines, crossovers and broken lines
gaps: the "no cycle" reuse assumes the leaning and non-leaning passes settle the same states (true unless a state is
settled twice or a waypoint hop prunes by path); check mode tests it on the suite and day-324
