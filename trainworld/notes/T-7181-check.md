VERDICT: simplest
Reproducing on weik's save first ([T-7181-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7181-plan.md#L38-L67)) and keeping `RunStop::one` as the single owner of player one-way marks ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L146)) avoids guessing a repair before the dropping event is known.

2. edit time ok
`ones_of` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L918-L929)) remains a single linear pass over one line's stops inside `write_line_views` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1356-L1360)); no whole-world scan, cache skip, or per-preview work is added, and the real-save test is `#[ignore]`.

3. derived state: none
`line_ones` already exists ([net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L1233)) and is rewritten on every line write and debug-checked against `ones_of` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1350-L1358)).

4. visible: Outcome B exposes closed-loop marks to `stopMarkers.ts:1189` so hover offers "shift: both ways" on stops where shift-click is a silent no-op ([wasm/lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L1104)), and today those stops show no shift hint rather than "one way" ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L1187-L1189)).

4b. limits: ok
No fixed speed/memory numbers, no penalty/rule/test limit removed, and 0 track rule rows added or rewritten (R49 in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L104) is 15 words and only gains a test name).

5. gaps:
- **Outcome B internal contradiction (`ones_of`):** [T-7181-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7181-plan.md#L71) restricts closed-loop `ones_of` to `runs[0]`, while [T-7181-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7181-plan.md#L74) asserts `t6419` returns both B and C. In `t6419` ([runs_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs_tests.rs#L228-L231)), C is in `runs[1]`. Fix: scan both `runs[0]` and `runs[1]` (deduped by station) when `exact_closed(&runs[0])`.
- **Outcome B effect on closed-loop routing/UI:** On closed loops (`stops[0] == stops[n - 1]`), both `legs` ([perdir.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/perdir.rs#L242)) and `end_once` (called by `service/build.rs:123`, [perdir.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/perdir.rs#L302)) return `false` before reading `ones`, so changing `ones_of` alone will not change `service/build.rs` or `match_run` on loops—it mainly feeds `legacy::line_pins` ([legacy.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/legacy.rs#L289)) and `line_one_stops` ([wasm/lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L412)). If Outcome B is taken, either keep `line_one_stops` aligned with what `one_way_stop_in` actually allows or fix [wasm/lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L1104) so "shift: both ways" is not a dead hint on closed loops.
- **Missing readers & test details:** The readers table omits `wasm/touched.rs:114` (`self.line_one_stops(l)` in [touched.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/touched.rs#L114)) and `net/edit.rs:544, :581` (clears `line_ones`). Also note the dual worktree/master path fallback for `T7181_SAVE` (as in [mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L786-L793)), and run `agent_cargo.py test --full` if Outcome A or B changes routing.

6. goal T6 still untrue: [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L900-L902) carries no head `{goal:...}` tag (Context cites Track 6); T-7181 only covers one-way stop marks surviving play/reloads, while other Track 6 items (such as single-track ways) remain held by T-7219 and other `track-rework` tasks.
goals: none further away

CHECK: PASS WITH FIXES
