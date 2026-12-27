# T-7969: a stop click's first crossover laying isn't searched twice

This is landing 2 of notes/T-7935-plan.md: read that plan first, its "Landing 2" section is what to build, steps and test as written there.
Landing 1 (one walk for the stub turns near an edit) is T-7935 and must be on master before this starts. T-7750 is on master.

One landing, Claude Sonnet, about 45 min. Line numbers in the old plan have moved: find `lay_used`'s callers by name.
Done when: on Connor's Boston, line 50 at station 4991, the click gives the same stops, route and plan as master and does about 40 G less work than
the 139 G after landing 1; the search isn't asked again after the second try; the new scene in the reach test shows the second try losing.
The answer may not change. Node and piece ids may differ from master's only where the second try wins.
Proof: the scene, the filtered track suite, `edit-work.mjs` on both saves, the full Rust tests before the report. No strings, no track rule changes.
What follows (the search is offered fewer turns) is T-7970.

## Production files

- trainworld/sim/src/track/wasm/turns.rs#lay_used#lay_edit#unlay_to
- trainworld/sim/src/track/wasm/crossovers.rs
- trainworld/sim/src/track/wasm/detour.rs
- trainworld/sim/src/track/wasm/tests/reach_tests.rs
- trainworld/changelog/next.json
