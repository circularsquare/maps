VERDICT: simplest
Keeping `stub_track` so two-way singles end W rather than joining it avoids O(line length) walks and the extra `stubs_use_single` branches from round 1 ([stubturn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/stubturn.rs#L193-L195)), while `crossover_across`/`crossover_through`/`past_crossover` plus one 1-hop seed pass in `derive_ways_ignoring` is the smallest model without storing a crossover mark that player-drawn crossovers lack ([ways.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7112/trainworld/sim/src/track/ways.rs#L353-L454)).

2. edit time ok
`crossover_across` walks one single to the next non-2-end node only at 3-end nodes reached by `run_through`/`single_junction`/`flip_reversals`, and the extra seed pass in `derive_ways_ignoring` expands one hop from touched runs' 3-end nodes ([ways.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7112/trainworld/sim/src/track/ways.rs#L353-L528)). Keeping `stub_track` bounds `stub_walk` to one-way tracks and 2+ tracks, and boundary seeds run only for touched two-way singles in `update_stub_turns` ([net/derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L240-L241)).

3. derived state: none
`edge_infer` and `StubTurns` (`stub_parts`/`stubs`) are already derived by `derive_ways` and `update_stub_turns` ([net/derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L190-L242)); no new derived state is added.

4. visible: on day-55 (and anywhere a two-way single feeds a one-way double terminus), trains now turn back onto the two-way single without using or laying a crossover, differing from the task's Goal ("turns back on her crossover, and lays one itself when it's deleted"); old saves where a crossover flipped automatic singles two-way also re-derive one-way on load.
The plan flags this at the top with an `Ask Anita:` / ack ([T-7112-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7112-plan.md#L7-L15), [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L941-L943)).

4b. limits: ok
No fixed speed or memory stop rules; no penalty, rule, or test limit removed (`stub_track` stays); 0 track rule rows added, removed, or reworded (only Code/Check columns on R12, R55, R73, R80, D1 in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L69-L142)).

5. gaps: one logic fix needed in `stubs_use_single` before build
- **Readers, fixtures, done command verified:** `git grep` matches the plan's readers table for `stub_w`, `stub_steps`, `wrong_cost`, `stubs_use_single`, `stub_at`, `stub_links`, `stub_track`, `stub_part`, and `derive_ways` ([T-7112-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7112-plan.md#L117-L129)); both Berlin saves exist in `.tw-trees/t7112/trainworld/checks/fixtures/`; no new off-by-default mode or post-edit charge is added; done command covers `--full`, `t7112`, `wasm` + `held-saves.mjs`, and `gates.mjs --change fix`.
- **Fix — `stubs_use_single` cannot stay as on master once `stub_for_walk` trims leading two-way 2+ track pieces ([stubturn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/stubturn.rs#L398-L412)):** When a walk starts with a two-way 2+ track piece `D2` before wrong-way leg `D1`, trimming moves the `stub_w` key from `(s, D2)` / `(flip(D2), s)` to `(D2, D1)` / `(flip(D1), flip(D2))`. Master's `stubs_use_single` only calls `self.stub_w(p, q)` inside `if single` (`:399-400`) and `else if next_single` (`:404-405`). Because neither `D2` nor `D1` is a single, `stubs_use_single` skips `stub_w` at the moved key and then rejects the path—returning `false` at `(s, D2)` on far flavour (`NeedsSingle` with `stub_w(s, D2) == None`) and at `turns_back` on arrival flavour (`HasSingle` never set at `(flip(D2), s)`). Fix: check `self.stub_w(p, q)` in `stubs_use_single` regardless of `single`/`next_single` (setting `HasSingle` when `!runs` and clearing `NeedsSingle` when `runs`, as [t7112-code.md](file:///C:/Users/anita/projects/maps/artifacts/trainworld/claude-reviews/t7112-code.md#L18) noted).

6. goals: none further away
`T-7112` has no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L941). For the goals the plan cites:
- goal T2 still untrue: non-crossover branches/sidings/junctions on a single still affect automatic ways; held by T-7128 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L959-L961)).
- goal T3 still untrue: other turnback cases remain open (e.g. T-6977, T-7125, T-7132 in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L935-L963)).
- goal T8 still untrue: 0 rules removed here; held by nobody in this task.
No goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L44) is made less true (no new refusal, rollback, or rule row).

CHECK: PASS WITH FIXES
