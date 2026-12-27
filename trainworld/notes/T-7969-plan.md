# T-7969: a stop click's first crossover laying isn't searched twice

Call made mid-build, 2026-12-26 (orchestrator): the ids of the first laying are not held; `unsketch` frees them and the put-back ops claim them again, which is simpler. No drawn scene: the second try that loses is shown in the existing reach test. `lay_used` may be visible across `wasm/` for that test.

This is landing 2 of notes/T-7935-plan.md: read that plan first, its "Landing 2" section is what to build, steps and test as written there.
Landing 1 (one walk for the stub turns near an edit) is T-7935 and must be on master before this starts. T-7750 is on master.

One landing, Claude Sonnet, about 45 min. Line numbers in the old plan have moved: find `lay_used`'s callers by name.
Done when: on Connor's Boston, line 50 at station 4991, the click gives the same stops, route and plan as master and does about 40 G less work than
the 139 G after landing 1; the search isn't asked again after the second try; the new scene in the reach test shows the second try losing.
The answer may not change. Node and piece ids may differ from master's only where the second try wins.

**Fixes from the check (notes/T-7969-check.md; they win over the old text):**
1. Keep and put back all of `Laid`'s lists that `Laid::mark()` counts, `placed` too, all but `sketched`; without `placed` the crossovers put back are unknown to the clean-up.
2. `sketch_pending` sketches the line's own `Op::Line` without putting it in `laid.ops`, and `check_detour_offer` (detour.rs) reads the line's data after `lay_used` returns. So when the first laying is put back, sketch the first's line data again as well (into `laid.sketched` only) if its ops don't hold an `Op::Line` for that line. Then crossovers.rs and detour.rs should need no edits; say so in the report if they do.
3. The changelog item exists already (c010, one for all three landings): add none.
4. If the scene where the second try loses doesn't come out in 2 runs, stop and report the shape of track you need.
Repeat the click with `node artifacts/trainworld/scratch/t7912lead/lay3.mjs` (its path to the WASM is relative to your tree).

Proof: the scene, the filtered track suite, `edit-work.mjs` on both saves, the full Rust tests before the report. No strings, no track rule changes.
What follows (the search is offered fewer turns) is T-7970.

## Production files

- trainworld/sim/src/track/wasm/turns.rs#lay_used#lay_edit#unlay_to
- trainworld/sim/src/track/wasm/tests/reach_tests.rs
