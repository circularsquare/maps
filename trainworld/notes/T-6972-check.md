VERDICT: simplest
Seeding `lay_line` and `plan_crossovers_for_edit_inner` from `commit_order`'s `route_on_track` search reuses the existing `Known` slot and `CHECK_REUSE` assert ([turns.rs:94-175](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L94-L175)); storing refused `commit_order` answers beside `stop_pick` in one `StopMemo` on `TrackWorld` ([world.rs:397](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world.rs#L397)) implements R36 without a second router, a lower settle cap, or skipping `quickest_runs`.

2. edit time ok
Strictly removes redundant 200,000-state searches within an edit and on click-after-hover refusals; adds only a single `LineData` compare and one clone when storing a refusal ([platforms.rs:1012-1108](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1012-L1108)). `aimed_platform` skips the edited line itself ([platgoal.rs:128](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/platgoal.rs#L128)), so the seeded `Known` hits on the sketched world without extra scans.

3. derived state: `StopMemo.refused` on `TrackWorld` ([world.rs:397](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world.rs#L397)), cleared by the existing `note_model_change` ([kept.rs:497-498](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L497-L498)) and `reload_with` ([load.rs:42](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L42)) alongside `stop_pick`, checked in tests under `Bound::Check`.

4. visible: as asked
Refused stop clicks after hover answer immediately and stop edits/hovers run fewer existing-track searches; no answer changes and no new player text.

4b. limits: ok
Stop rules compare tree vs master in the same run ([T-6972-plan.md:122-129](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6972-plan.md#L122-L129)), with no fixed speed or memory numbers and no penalty, rule, or test limit removed.

5. gaps: `StopMemo.refused` must not store money refusals (`self.money_short.is_some()`), and a memo hit must clear `self.money_short`, `self.impact`, and `self.crossover_offer`.
- `commit_order` can return `Ok(1)` with `self.crossover_offer == None`, `self.issues` empty, and `self.money_short == Some((need, have))` when `EditMode::free(false)` buys trains and fails `ChargeError::Money` ([edits.rs:115, 382-388](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L382-L388)) via `run_line_turnbacks_core` (`EditKind::Priced` at [crossovers.rs:1353](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1353) or `!self.answer_first` at [edits.rs:160](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L160)) or `apply_offer_inner` ([crossovers.rs:1953-1957](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1953-L1957)). Cash changes do not call `note_model_change`, so caching a money refusal would drop `money_short`, keep refusing after cash rises, and trip `Bound::Check` on a `dry` hover (`dry_commit` at [edits.rs:1268](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L1268) skips money checks). Guard storage with `self.money_short.is_none()`, and on a hit clear `self.money_short = None`, `self.impact.clear()`, and `self.crossover_offer = None` (matching `refuse()` at [edits.rs:392-396](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L392-L396)).
- All readers in the plan's table (`stop_pick`, `commit_order`, `route_on_track`, `route_under`, `run_line_turnbacks_kind`, `plan_crossovers_for_edit_inner`, `lay_line`, `lay_input`), the done command, and the fixtures match master. (Minor non-bug note: if `quickest_runs` in `commit_line_in` at [platforms.rs:997-1008](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L997-L1008) tries a failing `candidate`, its refusal will overwrite `StopMemo.refused` before `d` is checked, causing a harmless miss on `d`.)

6. goal P1 still untrue: accepted stop clicks (e.g. Seoul L14 Daebang, ~4.5 s native) still redo their hover's crossover lay, and other edit-speed work remains; held by T-6973 / T-6976 (and nobody yet for accepted-click replay, to be filed if Daebang's figure still matters).
goals: none further away
Adds no refusal, rollback, or undone edit, and changes no routes or track rules.

CHECK: PASS WITH FIXES
