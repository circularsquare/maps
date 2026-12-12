# T-6252 plan: a line's existing-track search runs once per network state while its crossovers are laid

Written 12-12 against master 66e236817 (T-6253's landings in), read only. Replaces the 12-11 plan: landing 1 already
removed `propose_cycle`'s own existing-track pass (that plan's fix 2b), and its fix 1 (no fill after the mend) changes
results (line 117, notes/T-6252-diagnosis.md "The reload"). Paths are under `trainworld/sim/src/track/`. Cause and
figures: notes/T-6252-diagnosis.md. Test save: her Korea save at
`C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t6243/fetched/trainsworld-a-realistic-united-korea-gloomilktea-day-1737.save`.

## Simplest model and invariant
- **Invariant: inside one `lay_line`, line `l`'s existing-track search (`route_cycle` on `CycleInput::line(l)`) runs at
  most once per network state; every place that needs it again on that state takes the stored answer.** Results are
  master's exactly: the same crossovers, runs and broken lines.
- **Store once.** The answer is kept with its input and the sketch mark (`Laid::mark`) of the state it was found on, in one slot owned
  by the `lay_line` call. A mark identifies the state: inside `lay_line` the sketches form a stack, every unlay goes
  back to a mark taken earlier in the same call, each `lay_input` round lays at most one candidate, and every round
  starts by refreshing the slot. So an equal mark means nothing was laid since, or what was laid was unlaid.
- **Why nothing simpler.** Taking the answer out of `propose_cycle` (the 12-11 diagnosis's idea) is not the same
  answer: its passes run with Auto platform leaning off (`Pass::new` `prefs`), so costs differ by the tie-breaks in
  `Pass::stops`, `best_closed` would keep a different round, and `MidRun::UntilClosed` needs `turns_only` before the
  proposal. A memo in `Network` keyed on an edit counter misses every repeat, since an unsketch moves the counter.
- **What it does not do.** One futile search per line stays, as do the candidate passes and the reload's 30 s (those
  searches are on a different network and can change results). The diagnosis estimates this landing at 30-50% of the
  mend. The small share the goal asks for needs a cheaper settled state (diagnosis, fix 2), which this landing's probe
  sizes: it is the left part (see the end).

## Changes
1. **Probe first, on the tree's code before any change** (temporary; gone before the report). Thread-local tallies,
   printed at the end of the load:
   - per search site (`terminal`, `round`, `write`, `propose`, the reload's `fill` in world/load.rs and `settle` in
     `settle_lines`): calls, states settled, capped, found, ms. `round` and `write` split into "same state as this
     line's last existing-track search" (the slot rule computed, not used) and "new";
   - in net/cycle.rs `Pass::search`: ns in `next()` (its `cands`/`into_cands`, its shunts, the rest), in `stops()` (its
     `aimed_platform` apart), in `push`; settled states and pushes;
   - wasm/mend.rs `mend_cycles`: per line, rounds and ms;
   - wasm/load_timing_tests.rs `load_timed`: one digest per rail line (path, return path, runs), and the broken and
     mended lists.
   Run the Korea load once (command below). Write the figures to notes/T-6252.md.
2. **wasm/turns.rs**
   - `Known` (new, private): `Option<([usize; 8], CycleInput, Option<Cycle>)>`, the answer with the mark and the input
     it was found with, and one helper on `TrackApi` that returns the slot's answer when `out.mark()` and the input both
     equal the slot's, and otherwise searches `route_cycle` on the given input and stores all three. Same state and
     same input is the one reuse rule for every site (Neon's check, finding 2). Under `cfg(test)` a reuse also searches
     and asserts the same answer, unless a thread-local switch (as `with_bound` in net/cycle.rs, on by default) is off
     (finding 1). This is the invariant's check, and it guards the unsketch-restores-the-network assumption T-6253's
     port bug broke once; kept.
   - `lay_line` owns the slot and passes it to `terminal_scissors`, `lay_input` and `write_cycle_runs`.
   - `terminal_scissors` gets its `existing` through the helper.
   - `lay_input` takes the slot; each round's `route_cycle` goes through the helper with `inp` (master's input for
     every round, as now). `best_closed`, `mark_closed`, `turns_only` and every unlay stay as they are.
   - `write_cycle_runs` takes the slot (or none), builds its input as `on_track` does, and asks the helper with it; the
     answer goes to `CycleInput::on_track_with`.
3. **net/cycle.rs**: `CycleInput` derives `PartialEq` (its fields' types all have it). `CycleInput::route_with(net, l,
   d, first: Option<Option<Cycle>>)` and `on_track_with(.., first)`: as `route`/`on_track`, where `Some(None)` is a
   known futile search and `None` means not known (finding 3); the `no_partway` fallback still searches. `route` and
   `on_track` call them with `None` (one body each, signatures kept for their other callers).
4a. **wasm/load_timing_tests.rs `t6179_day324_loads_in_time`**: turns the `cfg(test)` check off inside its spawned
   load thread (thread-local), so the timed run measures the reuse.
4. **Callers with their own input pass an empty slot**: wasm/crossovers.rs `plan_crossovers_for_edit_inner`
   (`lay_input` on a pending edit's input), `plan_terminal_scissors_ops` (`write_cycle_runs`); wasm/saves.rs `load`
   passes none. wasm/detour.rs `check_detour_offer` seeds the slot with its `now` (same input, same network) before
   `lay_input`.
5. **notes/T-6252.md**: the probe before and after, both Korea timings, the left part's sizing.
6. **Changelog**: one raw item, `--fix`, area loading, `--note "fixes unreleased T-6253 mend"`: "Older saves load
   faster when their lines are converted."

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `route_cycle` (unchanged) | wasm/turns.rs:303, :411 (now through the helper), :458; wasm/detour.rs:95, :111; net/cycle.rs:226, :232, :912, :936; wasm/vias.rs:206; world/impact.rs:53, :279; tests | net/cycle.rs |
| `lay_input` | wasm/turns.rs:428 (`lay_line`); wasm/crossovers.rs:2267; wasm/detour.rs:104 | wasm/turns.rs |
| `terminal_scissors` | wasm/turns.rs:424, :432 | wasm/turns.rs |
| `write_cycle_runs` | wasm/turns.rs:429, :434; wasm/crossovers.rs:2037; wasm/saves.rs:216 | wasm/turns.rs |
| `unlay_to` (the stack rule relies on it) | wasm/turns.rs:314, :320, :337, :347, :349, :357, :505 | wasm/turns.rs |
| `CycleInput::on_track` / `route` (signatures kept) | passing.rs:405; wasm/crossovers.rs:1751, :2163, :2232; wasm/lines.rs:31, :40; wasm/mend.rs:183; wasm/platforms.rs:525; wasm/saves.rs:71; wasm/turns.rs:370; world/load.rs:74, :268, :300, :781; bin/lanes_parity.rs:215 | net/cycle.rs |
| `lay_line` (gains nothing in its signature) | wasm/crossovers.rs:1798, :2347; wasm/mend.rs:119, :190 | wasm/turns.rs |
| `Scan::RouteCycle` counts | wasm/scan_tests.rs budgets: upper bounds, a drop needs no change | track/mod.rs |
- Track rules: R21, D1, D2, R63 (no row text changes; behaviour is the same).

## Deletes
- `terminal_scissors`' answer thrown away; `lay_input`'s search each round on an unchanged network; `write_cycle_runs`'
  search of the network `lay_input` already searched; `check_detour_offer`'s round-1 copy of `now`.
- The probe.

## What the player will see
Her Korea save loads faster while its old lines are converted; how much is the probe's "same state" share of the mend
(estimated 30-50% of it, roughly 1.5-2.5 of the 7-8 minutes). The same lines run, with the same crossovers, and the
same lines are left broken. Adding or editing a line on a big save runs one or two fewer cycle searches; nothing about
the result changes.

## Edit time
Removes a search per round on refusals and one or two per line edit; adds an 8-number compare. No whole-world scan in a
loop, no cache skipped, nothing per preview. Load only otherwise.

## Derived state
None stored on the network. One answer lives inside one `lay_line` (or detour check) call, valid while the sketch mark
and the input are unchanged; the `cfg(test)` check holds it to a fresh search on every reuse in the suite.

## Production files
- trainworld/sim/src/track/wasm/turns.rs#Known#lay_line#terminal_scissors#lay_input#write_cycle_runs
- trainworld/sim/src/track/net/cycle.rs#CycleInput#route#on_track#route_with#on_track_with
- trainworld/sim/src/track/wasm/load_timing_tests.rs#t6179_day324_loads_in_time
- trainworld/sim/src/track/wasm/crossovers.rs#plan_crossovers_for_edit_inner#plan_terminal_scissors_ops
- trainworld/sim/src/track/wasm/detour.rs#check_detour_offer
- trainworld/sim/src/track/wasm/saves.rs#load
- trainworld/notes/T-6252.md
- Probe only (restored before the report): net/cycle.rs#search, wasm/mend.rs#mend_cycles, world/load.rs#reload_with#settle_lines, wasm/load_timing_tests.rs#load_timed.

--files "trainworld/sim/src/track/wasm/turns.rs#Known#lay_line#terminal_scissors#lay_input#write_cycle_runs,trainworld/sim/src/track/net/cycle.rs#CycleInput#route#on_track#route_with#on_track_with,trainworld/sim/src/track/wasm/load_timing_tests.rs#t6179_day324_loads_in_time,trainworld/sim/src/track/wasm/crossovers.rs#plan_crossovers_for_edit_inner#plan_terminal_scissors_ops,trainworld/sim/src/track/wasm/detour.rs#check_detour_offer,trainworld/sim/src/track/wasm/saves.rs#load,trainworld/notes/T-6252.md"

## Done command, tests, stop rule
- Baseline and after-run (probe in both): `T6179_SECS=1800 venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --save
  C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t6243/fetched/trainsworld-a-realistic-united-korea-gloomilktea-day-1737.save
  t6179_day324_loads_in_time -- --ignored --nocapture` (about 8 min each; output in `trainworld/sim/target/agent-test.log`).
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (the `cfg(test)` check runs on every line edit
  in the suite), then `node trainworld/checks/gates.mjs --change fix`.
- No new unit test: the check inside the helper is the test, on every `lay_line` the suite already drives. Fixture for
  the save: `load_real` (wasm/mend_tests.rs) through the existing timing test.
- Stop rules:
  - (a) any rail line's digest, or the broken or mended list, differs between the baseline and after-run: stop and
    report the line.
  - (b) the `cfg(test)` check fails: a test failing unexpectedly; stop and ask with the test, the two answers and your
    read.
  - (c) the after-run's "mending old lines" step is not below the baseline's: stop and report the probe's split.
- Report the mend and the reload as shares of the baseline's (seconds after), the whole load likewise, and the
  probe's split of a settled state (next, its parts, stops, aimed_platform, push) for the left part.
- Budget: "Trip figures, sim". The orchestrator's NYC figure diff at landing must show no change (exact change). Ask
  for 1 `edit_bench` NYC run (line edits run fewer searches).

## With T-6270 (in build, tree t6270)
No shared function: T-6270 edits mend.rs `mend_old_cycles` and `mend_one`, and turns.rs `runs_join`, which
`write_cycle_runs` only calls. Whichever lands second rebases; the baseline run is taken on this tree's base after
that rebase, so line 93's change (if T-6270 is in) sits in both runs and stop rule (a) still compares like with like.

## Neon's check (notes/T-6252-check.md, PASS WITH FIXES), finding by finding
1. **The `cfg(test)` check would make the timed Korea run search everything twice** (the timing test is a `cfg(test)`
   build): right. Folded: a thread-local switch, on by default, off inside `t6179_day324_loads_in_time`'s load thread
   (change 4a), so the suite checks every reuse and the timed run measures it.
2. **`CycleInput` can differ between `lay_input` and `write_cycle_runs`**: right, checked in the code.
   `lay_input` searches every round with the `inp` built before it, while `write_cycle_runs` builds a fresh one from
   `line_data(l)`. After a kept crossover splits a piece, `CycleInput::of` reads the new network: `hop_vias` drops a
   via whose piece is no longer live (`via_live`) and `no_partway` reads `edge_ok` over `d.path`, so the fresh input
   can differ and a mark-only reuse could give `write_cycle_runs` an answer master never computes. Folded as Neon
   proposed: the slot also holds the input, and a reuse needs the same input as well as the same mark (`CycleInput`
   derives `PartialEq`). That is one rule for all sites, so no site-specific exception. It costs nothing where the
   saving is (an unmended line unlays everything, so the input is unchanged) and on a mended line `write_cycle_runs`
   searches whenever its input moved, as master does.
3. **`first` must tell "known: no cycle" from "not known"**: right; `Option<Option<Cycle>>` (change 3). Without it the
   futile search an unmended line most needs to skip would run again.
- Also from the check: `T6179_SECS` defaults to 600 s, tight for a 457 s load plus the probe; the runs set 1800.
- No disagreements.

## Estimate and builder
- Similar Astra track runs: T-6270 12.3 min, T-6253p 19.0 min, T-6197 27.4 min (notes/agent-tokens.jsonl); plus two
  Korea loads (about 8 min each) and the full suite (about 3-4 min with the check). About 50 lines changed and about 40
  of temporary probe. **About 60 min.**
- **Builder: Astra (gpt-6.3-astra).**

## Left part (filed at landing, sized by the probe)
- Title: "A cycle search's settled state is worked out once per entry". Context: after T-6252 the mend keeps one
  futile 200,000-state search per line and the reload about 64 (30 s); each state recomputes its entry's successors,
  candidate geometry and stop match, and `aimed_platform` scans every line per stop arrival (the probe's split).
  Goal: her Korea save's mend and reload take a small share of the 12-12 time, with the same lines mended.

VERDICT: simplest for this landing (one answer per network state, reused where the code already repeats it); not
enough for the goal alone: the per-state cost is the left part, and nothing simpler reaches it without changing which
lines are mended.
edit time ok (fewer searches per line edit)
derived state: none stored; one answer per lay_line call, keyed by the sketch mark and input, checked in tests
visible: old saves convert faster; same lines, crossovers and broken lines
gaps: today's mend seconds under landing 1 are inferred (about 300 s), not measured; the probe's baseline gives them
