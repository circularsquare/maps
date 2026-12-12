# T-6332 diagnosis: `t6332_old_line_without_return_is_mended` gets `[]` (12-12, read only, test not run)

**Premise the failed run assumed:** a line whose stored return passes `check_route_with` in the load's fill loop is a
running line, so `if kept { continue; }` only skips lines the mend never needs.

**Observation (tree t6332):**
- An `OLD_CYCLES` load runs `reload_with` with `cycle_lenient` on (wasm/saves.rs:162). In that window
  `check_route_with` skips the cycle-gap check (net/validate.rs:425, `if !self.cycle_lenient && ...line_gap`).
- `keep_backs` (perdir.rs:713) runs before the fill loop and stores a partner return for any two-way line with no
  `line_back`, if it passes that same lenient check (perdir.rs:698). The test clears `line_back[0]` and run 1, so
  line 0 (no crossover, cannot turn) gets a partner return that passes only because the gap is not checked.
- world/load.rs:55-57: `kept` is true for line 0, so the loop `continue`s and run 1 stays empty.
- `mend_old_cycles` then turns leniency off; `check_line(0)` fails strictly (`line_gap` finds the turn), so line 0 is
  in `m`. But `CycleInput::of` returns None for an open line with fewer than 2 run-1 stops (net/cycle.rs:117-118),
  so `lay_line` lays nothing, `keeps_mend` is false, and `mended` is `[]` (line 0 lands in `load_stopped`).
- `t5414_old_save_mends_failing_only`, same fixture with run 1 kept, still passes after the rebase. So the only
  difference is the empty run 1 behind a lenient `kept`. The worker's guess is right.

**Which is right:** the test's expectation (`[0]`, mended with built crossovers) and the plan's goal. The code's
`kept` is wrong on old saves: it judges "keeps a passing return" by the lenient check, which these lines fail as soon as
the mend closes the window. The review's finding 1 still holds for lines that pass the strict check (those must not
be refilled).

**What the worker changes next (not a retry):**
- PLAN CHANGE: in world/load.rs, `kept` means the stored return passes the **strict** check, whatever
  `cycle_lenient` says: add `&& self.net.line_gap(runs, path, &back.path, self.net.line_legacy_ends(l)).is_none()`
  to the `kept` test (back = `line_back[l]`). Invariant A becomes: after `reload_with`, every two-way open rail line
  that fails today's strict check has a non-empty run 1 (lines passing it keep their runs as saved, per the review).
- Nothing else moves. On saves newer than `OLD_CYCLES` the added term repeats what the check already does, so no
  running line changes there. On old saves it only reaches lines the mend takes anyway (`lenient && ran && check_line
  err`), which stop if not mended.
- Re-run the named test, then `agent_cargo.py test --full`; note the plan change in notes/T-6332.md, then Korea.

**T-6299's stored legacy turnback:** no change to the expectation. `old_save()`'s line 0 never had legacy ends, so its
loaded `legacy_ends` are empty and `line_gap` does not excuse its turns. The mend's real search lays crossovers first,
as t5414 still shows on this fixture. Passing `line_legacy_ends(l)` to `line_gap` above keeps a line that T-6299 already
turned back on a stored legacy end counted as kept, so it is not refilled.
