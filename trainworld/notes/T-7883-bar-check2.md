VERDICT: simplest

1. **Simpler model?** Unchanged from the first check: reusing the track tool, removing `water_span_m`, and replacing `station_flat` with a 4-case enum stays simplest.
   - rule: Click to lay cable track at +1 or higher (starting at +3) with a tower at each click and every 300 m in between, place 20 m cable stations for $10M at any level, and run one cabin line per cable; exceptions: none.

2. **Edit time:** edit time ok
   - Merging consecutive corners `< 40 m` apart in [snapshot.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7883/trainworld/sim/src/track/wasm/snapshot.rs#L284-L320) is a single linear pass over each cable edge's own `fit.vert_s`; adding `cable: bool` to `Issue::FlatCrossing` checks 2 edges (`edge_kind`) at creation time.

3. **Derived state:** derived state: none
   - `cable: bool` on `Issue::FlatCrossing` is carried on the transient issue value (like `AddTrack::why`) so `issue_kind` never reads rolled-back edges; nothing is cached or kept in sync.

4. **Visible extras:** visible: as asked
   - Unchanged; track price stays at 7.0/km until Anita answers.

5. **Limits:** limits: ok
   - Unchanged; no fixed speed/memory stops, no new track-rule rows.

6. **Gaps:** gaps: two small fixes needed in the new sections (all five items from [T-7883-bar-check.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7883-bar-check.md) were addressed; items 2, 4, and 5 are closed cleanly):
   - **Item 1 (corners < 40 m apart -> one bend, one tower):**
     - *Three corners in a row:* [stroke.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stroke.rs#L736-L791) (`TANGENT_MAX_OFF = 175°`) can emit `n = 3` corners ~38.4 m apart on a >180° hairpin; grouping consecutive corners `< 40 m` apart into one run and placing the tower at the run's midpoint handles this (state "consecutive corners" so the worker groups a run, not pairs).
     - *Two real bends 35 m apart:* normal tangent clicking makes a new piece per click (so two clicks 35 m apart are two pieces, not two corners of one piece); on a single multi-corner piece at `rc = 33 m`, two corners 35 m apart already have touching arcs, so one midpoint tower is fine.
     - *A piece shorter than 40 m (new edge case):* Under bullet 3 ([T-7883-bar-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7883-bar-plan.md#L21)), if a player clicks 30–35 m away at a 15°–30° angle, the single corner is `< 40 m` from **both** ends of the piece (`edge_a` and `edge_b`), so **both** nodes give up their towers — leaving a degree-1 tip with no tower at all. Fix: a node only gives up its tower when it is an interior node (`port_count == 2`, never a free end) and the corner is closer to that end than to the piece's other end.
   - **Item 2 (`FlatCrossing` with `cable: bool`):** Closed. Both constructors ([validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L138), [rebuild.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/rebuild.rs#L833) — which runs inside `trial_check` before rollback), all 6 matchers ([move_plan.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/move_plan.rs#L391), [copy.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/copy.rs#L87), [rebuild.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/rebuild.rs#L622), [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L528), [reroute.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L761), [edit_table_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edit_table_tests.rs#L627)), `issue_kind` ([wasm.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm.rs#L614-L642)), and [issues.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/issues.ts#L51) are covered and listed in Production files.
   - **Item 3 (towers hidden with their mode):** Doing this in [gradeMarks.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t7883/trainworld/app/src/map/gradeMarks.ts#L91-L104) is better than relying on `hideMarks` ([rendererHidden.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererHidden.ts#L117-L147)), which would leave a tower visible if it sits over visible ground-level rail. However, [gradeMarks.test.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t7883/trainworld/app/src/map/gradeMarks.test.ts#L75-L86) compiles `MARK_RADIUS_GLSL` in JS with a fixed list of uniform names (and is not in Production files). Fix: in `GradeMarks.draw` ([gradeMarks.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t7883/trainworld/app/src/map/gradeMarks.ts#L393)), pass `[0, 0, 0, 0]` for `u_tower` when `(hidden.modes & MODE_BIT.cable) !== 0` — `markRadius` already yields `0.0` for `M_TOWER` with zero `u_tower`, needing no new uniform and no change to `gradeMarks.test.ts`.
   - **Item 4 (`KeepsKind:Cable`):** Closed. [T-7883-bar-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7883-bar-plan.md#L74) maps both `JoinsOwnOnly:Cable` and `KeepsKind:Cable` to `issues.cableJoin` in [issues.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/issues.ts#L122-L125), matching [wasm.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm.rs#L629-L630).
   - **Item 5 (the words, Production files, screenshot path):** Closed. `issues.cableCrossing` dropped the second sentence ([text-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/text-style.md#L126) #28), `lineInspector.sub` / `brokenSub` now use `cabin {cable car}` ([en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L1491-L1492)), `LineInspector.tsx` and `gradeMarks.ts` are in Production files, and screenshots point to `artifacts/trainworld/scratch/<tree>`.

## Goals

- Task T-7883 has no `GOALS.md` head tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L249-L252).
- **goal Track 4 further away:** unchanged from the first check (two new drawn-track refusals: `FlatCrossing:Cable` and `Cable:Branch`/`Cable:Shared`); already noted in the plan as waiting for Anita's wording before launch.

CHECK: PASS WITH FIXES
