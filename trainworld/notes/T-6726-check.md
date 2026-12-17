VERDICT: simplest
`Network::set_conns` ([net/conns.rs:180](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L180)) is already the single writer of stored pairs and `TrackWorld::end_ops` -> `Network::end_eases` ([world/reroute.rs:406](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L406), [ends.rs:302](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L302)) is already the single maker of ramps; `lay_joins` folds the four copied join/ramp sequences ([world/reroute.rs:102-127](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L102-L127), [wasm/mend.rs:245-256](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L245-L256), [world/ops.rs:396-403](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L396-L403), [world/history.rs:468-473](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L468-L473)) into one step and checks only the pairs this edit stored (`Touch.joined`) instead of scanning after edits or mending on load.

2. edit time ok
`set_conns` ([net/conns.rs:180-206](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L180-L206)) already diffs sorted `old` and new pairs on the touched node; `apart_join` checks only `t.joined` via `rail_gap_at_join` ([ends.rs:108-114](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L108-L114), valid for all 4 port orientations). No whole-world scan, no cache skipped, and `settle_old_joins` step 3 ([net/conns.rs:870-875](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L870-L875)) adds only an `old_set.contains` check.

3. derived state: none
`Touch.joined` ([net.rs:1053](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L1053)) is per-edit transient touch state cleared by `take_touch` ([net/derive.rs:43-50](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L43-L50)) and merged across sub-batches in `merge_derived` ([world/reroute.rs:739-766](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L739-L766)); ramps remain stored `TrackEase` records.

4. visible: as asked
Normal play is unchanged; an edit that would store a non-meeting multi-track join is refused with `JoinApart` (approved by her 12-16 "ok cool!" to [track-review-2026-12-16.md](file:///C:/Users/anita/projects/maps/trainworld/notes/track-review-2026-12-16.md#L41-L43), string drafted in `a-2026-12-16-26`), and old saves stay as saved (her 12-16 T-6618 call).

4b. limits: ok
Stop rules ([T-6726-plan.md:149-154](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6726-plan.md#L149-L154)) compare pass count against master in the same run and refuse re-pinning `held-saves.mjs`; no fixed speed/memory threshold, and no penalty, rule, or test limit is removed (106 rule rows before and after).

5. gaps: two small fixes needed
- **Missed `Touch` reader & production file:** `Touch::is_empty` ([net/derive.rs:10-20](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L10-L20)) exhaustively destructures `Touch` without `..`. Add `net/derive.rs:10` to the Readers table and `trainworld/sim/src/track/net/derive.rs#Touch::is_empty` to Production files (and include `joined.is_empty()` there).
- **`mend_one` rollback order:** in [wasm/mend.rs:241-263](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L241-L263), `laid.sketched.clear()` currently runs at line 243 *before* `store_joins_ops`/`end_ops`. Note explicitly that `lay_joins` must run *before* `laid.sketched.clear()` (and unsketch its own `inv` before `self.unlay_to(&mut laid, mark)` on `Err`), otherwise the not-kept path leaks the sketched track.
- Everything else verified: all other readers match master (`set_conns` call is at [world/ops.rs:661](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L661) inside the `:657` arm; [world/history.rs:1222](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1222) ignores the 4th tuple field only after `issues` is confirmed empty; [world/history.rs:483](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L483) `sketch_spread` propagates `spread_issues` properly), fixture [wasm/conns_tests.rs:1211-1230](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/conns_tests.rs#L1211-L1230) is game-laid, done command is complete, no off-by-default mode added, and no step added after pricing.

6. Goals
T-6726 has no `{goal:...}` tag in [TASKS.md:747](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L747) (note: closing T-6618 afterward leaves `{goal:T3}` with no open holder, as the plan already flags for the orchestrator).
goals: none further away
T3/L2 improve on new edits; T4/T9 are not further away because `JoinApart` is an invariant refusal expected never to fire in normal drawing/station placement and explicitly approved on 12-16; T8 stays at 106 rows; P1–P3 are unaffected.

CHECK: PASS WITH FIXES
