VERDICT: simplest

### 1. Simplest model & player rule
- **T-8161:** Simplest. No old model or save-fallback kept; refusals carry `what` at the cut site and the app only words them.
  - rule: Every refused track or station edit says what is in the way in one short sentence, and a refused cut names what was being placed and whether it was too close to an end or on a ramp; exceptions: none (already noted for Anita: `splitPoint` also covers <5 m from a junction, and `platformNotLevel` stays for track edits under a standing station).
- **T-8166:** Simplest. Deletes `new_flats` / `keep_trial`'s extra check so level/type changes use the same validation as drawing, and adds one flat-crossing term to `full_price`.
  - rule: Changing a track's level or type follows the same crossing rules as drawing track, and rebuilding built track pays the full new price for any new or changed flat crossing; exceptions: none.

### 2. Edit time
- **T-8161:** edit time ok (only tags an `Issue` on refusal).
- **T-8166:** edit time ok (removes `flat(&tw.net)` from every `keep_trial` in [rebuild.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/rebuild.rs#L825-L915) and replaces it with two `flat_crossings_built` scans only on built `rebuild_quote` / `rebuild_pieces`).

### 3. Derived state
- **T-8161 & T-8166:** derived state: none.
  - **Pricing check (T-8166):** Verified quote and charge match and nothing is charged twice. Neither `built_edge_cost` ([compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L587-L589)) nor `stretch_price` ([rebuild.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/rebuild.rs#L1052-L1069)) includes flat crossings. `commit_edit` overwrites `r.charge` with the `price` callback ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L174-L175)). Reading `flat_crossings_built(&self.w.net, &[], &[])` before `trial_check` in `rebuild_quote` ([rebuild.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/rebuild.rs#L1081-L1089)) and before `commit_edit` in `rebuild_pieces` ([rebuild.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/rebuild.rs#L1122-L1137)) runs the same `full_price` over the same `Op::Batch(plan.take)`. Crossings with blueprint track are skipped by `flat_crossings_built` ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1938)) and paid on Construct instead.

### 4. Visible extras
- **T-8161:** visible: as asked (orchestrator's 12-28 header settled `point` and station-on-ramp; `pointOnCrossover`'s updated sentence is proposed and listed for her review per `CLAUDE.md`).
- **T-8166:** visible: as asked (unasked Rebuild dialog warning about new crossings is left out).

### 5. Limits, stop rules & track rule rows
- **T-8161 & T-8166:** limits: ok. Both stop rules compare against master in the same run; 0 track rule rows added/removed/reworded (R10, R11, R42, R116 in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L71-L91) already cover all of it); T-8166 names the loosened test (`one_refused_piece_does_not_leave_the_rest_ramping_at_every_node`) and adds the table row in [edit_table_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edit_table_tests.rs#L371).

### 6. Gaps
- **Verified OK (both plans):**
  - Every `SplitPoint` (15 sites) and `SplitRamp` (2 sites: [draw.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs#L1670), [route.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L713)) constructor in `sim/` is in [T-8161-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8161-plan.md#L34-L54); none is missing. Every `Crossing.ramp` setter/reader matches.
  - **Cables & platforms after `new_flats` goes (T-8166):** Cables are classified `CrossKind::Bad` (not `Flat`) by `!ring` in [derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L648-L652), so `validate` calls `crossing_issue` ([validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L137-L138), [validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L172-L173)) and returns `Issue::FlatCrossing`. Platforms are blocked by `flat_other` + `stations::crossing_hits_span` -> `Issue::TrackPlatformBlock` ([validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L174-L214)), or `check_node_with`/`check_anchor` when both pieces are edited.
  - No new `#[test]` functions (both extend existing tests); all commands (`agent_cargo.py`, `tsc`, `l10n.mjs batch --out <scratch>/*.json` / `merge`, `i18n.mjs --no-scan`, `gates.mjs --change fix`, `play.mjs`, `changelog.py add`) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L298-L308) and fit the App logic + Rust tests budget.
- **T-8161 gaps (fix before launch):**
  1. **Body contradicts the 12-28 header on `Point`:** The header ([T-8161-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8161-plan.md#L5-L6)) gives `what` five values (`station, junction, branch, crossover, point`) so Add point says `"A point needs..."` / `"Can't place a point on a ramp."`, but the body still leaves Add point as `Junction`:
     - [edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L481) and [edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L487) (`add_point`'s `split_joint` call) must name `Point` (step 4 omits `add_point`).
     - [move_plan.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/move_plan.rs#L377) (`add_point_move_plan`) must name `Point` (table line 50 says `junction`).
     - Strings ([T-8161-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8161-plan.md#L76-L77)) must list all five variants including `point`; test row ([T-8161-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8161-plan.md#L133)) must expect `SplitPoint:Point` instead of `SplitPoint:Junction`.
  2. **Station-on-ramp hook location:** Instead of a special case in `map/stationTool.ts` ([T-8161-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8161-plan.md#L7)), map `PlatformNotLevel` -> `SplitRamp:Station` in `describeIssues` when `station === true` ([issues.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/issues.ts#L229-L230), right beside `Geom:RadiusTooSmall -> StationCurveTight`). Every station-placement caller (`stationTool.ts`, `stationFree.ts`, `stationPort.ts`, `ferryDraw.ts`, including instant `stationSnap.ts:154`) passes `station = true`, while track edits pass `false`.
  3. Minor readers-table omission: `FlatCrossing` is also matched in [reroute.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L761) (no code impact).
- **T-8166 gaps (fix before launch):**
  1. **`wet_run` ramp placement:** In [rebuild_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/rebuild_tests.rs#L872), the crossing tunnel is 3000 m long (`by - 1500` to `by + 1500`). Setting its ends to `-1` and `-2` may place the ~120 m ramp away from `by` so the run at `-1` misses it; shorten the tunnel (or position its ramp across `by`) so `one_refused_piece_does_not_leave_the_rest_ramping_at_every_node` actually hits `Crossing` there.
  2. Carry the 2-run stop instruction onto T-8166's new `near_a_junction` table row ([T-8166-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8166-plan.md#L32)).

### Goals
- Neither T-8161 nor T-8166 carries a `{goal:...}` head tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L136) / [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L475).
- **T-8161 & T-8166:** goals: none further away (checked all goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L58); T-8161 adds no refusal, T-8166 removes one).

CHECK (T-8161): PASS WITH FIXES
CHECK (T-8166): PASS WITH FIXES
