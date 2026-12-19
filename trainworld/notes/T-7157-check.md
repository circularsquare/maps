VERDICT: simplest
Reusing `TrackApi::add_track` / `preview_add_track` (`add_track_plan`), `useAddTrack`, and `addTrackPicked` (all already multi-piece) and deriving stretch-ness in `pickStretch` from the picked pieces' endpoints avoids storing trace state or duplicating edit logic.

2. edit time ok
`pickStretch` is O(|pick|) via `edgeOf` and a node-count map; the side walk in `add_track_plan` is O(|segs|) via an end-node map; `roomier_left`'s whole-world scan (`crossings.rs:327-350`) runs only for `side == 0`, which `+` never sends. Preview work is the same batch `preview_add_track` dry run per `+` button, gated by `useLatestAnswer` (`TrackPicture.tsx:31-37`).

3. derived state: none
Stretch detection (`pickStretch`) and per-segment sides (`lfts`) are computed per render / per call; nothing is added to `BpPicked`, `TrackApi`, or `Network`.

4. visible: as asked, except a second-click pick narrowed to one track of a double also shows the `+` (indistinguishable from a one-piece double-click without derived state; plan:107-108).

4b. limits: ok
Stop rule (`T-7157-plan.md:150-151`) uses no fixed speed or memory number; no penalty, rule, or test limit is removed; 0 track-rule rows added or rewritten.

5. gaps:
- **Side-walk sign bug (`T-7157-plan.md:53-54`):** The plan says a segment reached through a shared node gets "the same side if the walk enters it at its `nodes[0]`, the other side if it enters at `nodes.last()`." That only holds when leaving the current segment at `nodes.last()`. When walking backward out of `nodes[0]` (e.g. double-clicking the middle of a multi-segment stretch, or existing [addtrack_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/addtrack_tests.rs#L93) `a.add_track(&[ye, xm], -1)` where `ye.nodes[0] == xm.nodes.last()`), it flips the side wrongly. Fix the rule to: keep `lfts[i]` when the shared node is opposite ends of the two segments (`end_i != end_j`), flip when it is the same end (`end_i == end_j`).
- **Legacy 2-piece bundle in `pickStretch` (`T-7157-plan.md:60-69`):** Two bundled pieces at one place (`onePlace(p) !== null`) share both `a` and `b` (connected, degree 2 at both nodes), so `pickStretch` will match them unless it explicitly excludes `onePlace` bundles (or `TrackPicture` checks `place.length === 1` before sending `stretch`). State this explicitly so legacy bundles still send `[top]` / `[bottom]`.
- **Minor readers/line drift:** `clockEdits.ts` callers are at [clockEdits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockEdits.ts#L259) and [clockEdits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockEdits.ts#L788) (plan says `:254`, `:784`). Multi-piece Rust callers also include [addtrack_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/addtrack_tests.rs#L93), [addtrack_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/addtrack_tests.rs#L207), [offset_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/offset_tests.rs#L792), and [blueprint_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/blueprint_tests.rs#L545) (plan:90 says only `t3166` sends multiple pieces); all are straight corridors and stay green once the walk sign bug is fixed.
- All other readers (`pickPlace`, `onePlace`, `useAddTrack`, `addTrackPicked`, `add_track_plan`, `same_way`), pricing/charging (`add_track` and `preview_add_track` both call `add_track_plan` at [crossings.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossings.rs#L54-L66)), done command, and fixtures ([scenes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/scenes.rs#L343), [addtrack_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/addtrack_tests.rs#L135), [addtrack_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/addtrack_tests.rs#L221)) check out; no off-by-default setting is added.

6. goals: none further away
[TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L981) carries no goal tag for `T-7157`. No new refusal, rollback, or undo is added (Track 4/9 unchanged), 0 track rules added (Track 8 unchanged), and no whole-world scan is added (Performance 1-3 unchanged).

CHECK: PASS WITH FIXES
