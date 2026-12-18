VERDICT: simplest
- Keeping accepted ops applied via `dry_apply` on a shared rollback stack in [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L361) (replacing `plan_edges`'s `try_keep` closure at [rebuild.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/rebuild.rs#L1201-L1212)) tries each remaining segment on top of what will actually be built with it, instead of trying on the untouched world and repairing after the final `trial` refuses.
- Folding `plan_edges`'s stack into the same helper avoids a third copy of the pattern (`edits.rs` `dry` at [edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L1245-L1258) stays separate because it also restores `TrackApi` fields).

2. edit time ok
- Common case (first whole-pick `trial` accepted at [crossings.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossings.rs#L126)) is unchanged: 1 `trial`.
- Alone step drops priced `self.w.trial` per try ([crossings.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossings.rs#L211)) for unpriced `dry_apply`, plus at most one `dry_apply` of the accepted batch and one `roll_back` per kept item. No whole-world scan in a loop, no cache skipped, no whole-save work.
- Minor note: skip keeping the accepted batch in step 2 when no alone segment produced an `Ok(ops)` try (avoids an unnecessary `dry_apply` + `roll_back` when the only remaining segments failed `segment_ops`, as in [addtrack_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/addtrack_tests.rs#L207-L211)).

3. derived state: none
- The kept stack lives only inside one `add_track_plan` or `plan_edges` call and is rolled back in reverse with `line_broken` restored ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L535-L551)) before the final `trial` or any network read.

4. visible: as asked
- On a multi-segment Add a track where one segment fits alone but clashes with the rest (or two alone segments clash), preview and click now add the track on the segments that fit and skip the clashing one with the existing `"Added a track on {done} of {total} segments."` and reason instead of refusing the whole Add. No new player text or controls.

4b. limits: ok
- No fixed speed or memory stop rule (test stop rule is 2 fixture tries to reproduce master's `[-1, 0, n]` before recording the shape in `notes/T-6962.md`). No penalty, rule, or test limit is removed.

5. gaps: none
- Verified by `git grep`: every reader of `add_track_plan`, `add_track`, `preview_add_track`, `try_segment_alone`, `AddPlan`, `blamed_pieces`, `dry_apply`, `roll_back`, `try_keep`, `tw.trial`, and `tw.dry` matches the plan's readers table.
- Pricing and charging both read `add_track_plan` ([crossings.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossings.rs#L32-L70)), so preview price and click ops agree (including in step 4's fallback). Done command matches [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L185)'s default sim budget; no off-by-default setting is added.
- Implementation note: store each alone segment's prebuilt tries as `Result<Vec<Op>, Issue>` in side/connect order so `seg_err.get_or_insert` keeps master's error precedence ([crossings.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossings.rs#L200-L225)).

6. goals: none further away
- [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L966-L969) carries no goal tag on `T-6962`.
- Removes a whole-Add refusal (matching [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L555)) and adds no new refusal or rollback; Track 4 and Track 9 are unaffected and Performance 1 improves slightly.

CHECK: PASS
