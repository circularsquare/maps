VERDICT: simplest

1. **Simplicity & rule**
   - No simpler model exists: adding a search state costs ~1.5% more labels on lines away from dead ends ([T-7447-plan-2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7447-plan-2.md#L44-L47)), and letting shunts run to the end breaks every reader of `reversal` and Auto-build off. No old system is kept beside a new one.
   - rule: a waypoint near a bare track end is taken, laying a crossover at that end when needed (or asking for one with Auto-build off); exceptions: a waypoint within 10 cm of where a shunt turns can still get an unnecessary crossover (keep — clicks don't snap there, [T-7447-plan-2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7447-plan-2.md#L68)).

2. **Edit time**
   - edit time ok
   - The skip in [cycle.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7447/trainworld/sim/src/track/net/cycle.rs#L1336) is gated on `hop0 < ku` (never runs on edits without waypoints, [cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L755)) and `lay_turn` does *less* work at bare ends. No whole-world scan or cache bypass; `edit-work.mjs` checks against master.

3. **Derived state**
   - derived state: none

4. **Unasked visible extras**
   - visible: as asked

5. **Limits & track rule rows**
   - limits: ok
   - No fixed speed/memory stop rule (`edit-work.mjs` compares with master). 0 track rule rows added, reworded, or removed; checked D1 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L144)), R25 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L112)), R53 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L114)), R80 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L139)), D2 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L147)), and R111 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L145)): none becomes untrue (R80 says "within 450 m of its platform" and D2 is Terminal stations only).

6. **Gaps**
   - gaps: three fixes needed in the plan/implementation:
     1. **Fault 1 skip can drop a valid/cheaper trip and misses 2-piece shunts:** `shunt_span` ([shunt.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/shunt.rs#L394-L416)) inspects entries *after* `k` (`k + d + 1 < path.len()`) to detect retracing. Evaluating `path` ending at `q` ([cycle.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7447/trainworld/sim/src/track/net/cycle.rs#L1336-L1344)) always sees `retraced == false`:
        - *Drops a valid trip:* on `Switch 1 -> Piece A (> shunt_m) -> Switch 2 -> Piece B -> bare end` with a waypoint on Piece B > `shunt_m` past Switch 2, a trip retracing Piece A has `shunt_span == Some(2)`, `rem <= 0`, and `reversal == Reversal::Other` ([shunt.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/shunt.rs#L426-L430)) on the full path (it reaches the bare end without a new crossover), but at `q` `shunt_span` returns `Some(1)` (`Reversal::Shunt`), so the skip drops it.
        - *Misses a 2-piece shunt:* if a plain joint sits < `shunt_m` past the crossover (like `joint = Some(2270.0)` in [turns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns_tests.rs#L1660)), `shunt_span` at `q` returns `None`, so the skip does not fire and Fault 1 still drops the good trip.
        - *Run-filter / `head` index bug in the trial:* [cycle.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7447/trainworld/sim/src/track/net/cycle.rs#L1338-L1341) builds `path` over both runs instead of filtering to `self.run(s.k as usize) == run` as `passes_vias` ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L916)) does, and `head = net.turns_cut(&path[..from]).len()` can misalign if `turns_cut` splits at `path[from - 1] -> path[from]`. Fix the run filter/`head` calculation and explicitly address (or guard/document) the retracing and 2-piece-shunt cases.
     2. **Untrue claim about Fault 2 and non-waypoint lines / old saves:** Section 5 ([T-7447-plan-2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7447-plan-2.md#L53)) claims "Without a waypoint a trip has no reason to run there." That is false: `t7460_a_bare_track_end_partway_gets_its_crossover` ([turns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns_tests.rs#L518-L560)) and `not_partway = out.load_repair && mid != MidRun::LastTry` ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L686-L688)) lay crossovers at bare ends partway for lines without waypoints (e.g. Y-stubs, old-save last-try repairs). Skipping `crossover_on_side_info` at bare ends ([turns.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7447/trainworld/sim/src/track/wasm/turns.rs#L603-L606)) means any such line with an existing opposing crossover within 450 m (or a second line turning the other way at the same bare end) will lay a separate crossover at the bare end instead of making an X (or fail if the bare end has no room while the existing crossover could take an X). Correct Section 5 and add a bare-end X / `t7460` check when running `--full` (note: `turn_room` in [xo_room.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/xo_room.rs#L629) stays a valid upper bound, just looser at bare ends).
     3. **Done command spelling:** [T-7447-plan-2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7447-plan-2.md#L69) writes `agent_cargo.py wasm` without `venv/Scripts/python.exe trainworld/tools/`; write the full command. All four Done commands are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L280-L306) and fit the `Trip figures, sim` budget ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L117)).
   - Readers match master (`passes_vias` [cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L1354), `turns_cut` [cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L917), `past_vias` [cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L1189), `lay_turn` [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L436) and [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L1116)). Extending existing helper `t7447_a_waypoint_near_a_dead_end_asks_for_a_crossover` ([turns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns_tests.rs#L1622)) needs no rule row.

## Goals
- Head tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L727) has no `{goal:...}` tag.
- goals: none further away

CHECK: PASS WITH FIXES
