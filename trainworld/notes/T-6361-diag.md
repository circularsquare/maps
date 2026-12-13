# T-6361 diagnosis: why the fast test gets stop 4 back in run 0

Read-only, nothing run. Tree `.tw-trees/t6361`; paths under `trainworld/sim/src/track/`.

**Premise the run assumed:** once the load fill stops rewriting a passing stored run 0, nothing else on the load path
changes run 0's stop list, so a three-station line saved with its middle stop left out of run 0 comes back that way.

**The change works; a later writer undoes it.** In `reload_with` the edited branch (world/load.rs:68-75) keeps run 0
and takes only run 1 (run 1 = [E, M, W]). Then `resettle` (load.rs:108) calls `settle_lines` (load.rs:127), whose first
step re-splits every open simple line: `open` is true now that run 1 is filled (load.rs:293-296), and
`resplit_routed` (load.rs:300, runs.rs:915) asks `resplit` (runs.rs:887) for `autofill_in` of the stored runs.
`autofill_in`'s rule is that a station stays out of a run only if the player marked it a one-way stop (`one`) or its
track forces it (runs.rs:481-482). The fixture's middle station sits on both tracks of the double (not `way_limited`,
no stand-ins), so `needs_split` is false and the plain branch (runs.rs:631-638, `keep_split` needs `way_limited`)
puts M in both runs. The candidate routes on the same path; `cycle_cost` leaves out mid-stop dwells (cycle.rs:368-370),
so its cost ties the stored one and the `>` test at runs.rs:941 lets it through; `set_line` at load.rs:310 writes
run 0 = [W, M, E]. Not migrate_runs (level 73 has `LRS1`), not seed_empty_lap1 (simple line takes the autofill branch),
not the mend (its only autofill, mend.rs:247, is the test-only `cycle_line`).

**Which is wrong: the fixture.** Dropping a two-way-served station from run 0 with no `one` flag and no track reason is
not a state simple mode holds: `settle_lines` restores it on every load, old save or new, and it would on master too.
So this test can't tell master from the fix (its own premise check at mend_tests.rs:208-209 shows only the fill
rewrites, not that the end state differs). Korea 23 is a different shape: its two extra stops were off the saved path
(`StopsOffPath`), i.e. stations the outward track can't stop at. The change matches the plan's invariant ("the load
fill never rewrites a stored run 0 that passes its own check"); the test asserts an end-of-load state the plan
didn't account for `settle_lines` touching.

**What changes next (not a retry):**
- Rebuild the fixture's middle station as one the outward run can't serve: a one-track station (platform on the
  return track only, `way_limited`), as Korea 23's off-path stops. On master the fill puts it in both runs (runs.rs:613
  needs `routed_r1`, which is empty with a `Run0` hint) and run 0 goes off its path; with the fix run 0 stays, and
  `settle_lines`' candidate has to route run 0 to the far platform (no crossovers laid), so it fails or costs more and
  is refused. Assert run 0 kept, M in run 1, line runs. If master does not stop the line on that shape in 2 tries,
  drop the fast test per the plan and keep only the Korea one.
- Do not touch `settle_lines`/`resplit_routed`: re-splitting simple lines to the autofill rule is intended, and
  impact.rs uses the same accept rule at edit time.
- Watch on the Korea run: `settle_lines` gets the same chance at line 23. If 23's kept run 0 is re-split there, that
  is a finding for the orchestrator (the plan's invariant would need to cover `settle_lines` too), not a fix to chase.
