VERDICT: simplest
- Verified against [crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1107-L1114) and [detour.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/detour.rs#L85-L123): `with_detour_offer` only runs `check_detour_offer` when `self.dry.is_none()`, and `propose_cycle` with `Candidates::default()` is not asked anywhere else on an accepted click. Deferring the detour question inside the existing single offer slot until first read (right after `applied` in [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L765)) is the simplest model that keeps identical offers without slowing hovers.

2. edit time ok
- No new search or whole-save scan is added; detour checks cleared unread (e.g. multi-line edits or sequential edits before reading the offer) are skipped.

3. derived state: deferred detour question (`id`, `before_hops`) in `TrackApi`'s offer slot ([wasm.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm.rs#L101), [crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1107-L1114))
- Lives in the same slot as `CrossoverOffer`, so every existing clear/take/restore site clears it automatically; `commit` with `clear_offer == false` ([edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L96-L98)) resolves it before applying, and `note_model_change` ([kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L485-L497)) drops any leftover question on `Edit`/`Extras`.

4. visible: as asked
- No UI, text, rule, or offer changes; only the edited line shows up (`applied`) before the detour check runs, while any offer still arrives with `edited`.

4b. limits: ok
- Stop rules compare against same-session master answers/offers and deterministic capped-search counts (no fixed speed or memory numbers); removes no penalty, rule, or test limit; adds/rewrites 0 track rule rows.

5. gaps: none
- Verified every `crossover_offer`, `with_detour_offer`, and `check_detour_offer` reader across `sim/` and `app/` matches the plan's table (minor note: [runs_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs_tests.rs#L16-L18) `has_offer` takes `&TrackApi` and has 7 call sites at lines 72, 75, 83, 88, 127, 596, 613 that will need `&mut` when `crossover_offer_info` becomes `&mut self`; all other test callers already have `mut` bindings because they call `accept_crossover_offer`).
- In [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L740-L785), no path between `apply(msg.op)` and `send({ kind: "applied" })` reads or clears `crossover_offer` (`settleOwedNow` -> `settle_owed` at [edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L247-L257) does not call `note_model_change` or clear the offer), and the helper covers both the early `r !== 0 && !dirty` return (:749) and the post-`applied` path (:765) before every `answer()` call.
- Done command, fixture (`trunk_with_detour_loop` in [detour_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/detour_tests.rs#L145-L184)), and edit-speed budget row are complete; no new off-by-default setting and no edit pricing/charging change.

6. goal P1 still untrue: first-click stop-order checks, rival end-slot pricing on no-hover clicks, and the detour search itself (before `edited`) still grow on big saves; held by T-7101, T-7103 (and other `{goal:P1}` tasks).
goals: none further away
- Adds no refusal, rollback, or undone edit (T4, T9 untouched) and moves P1 closer by letting the map show the edit before the detour check runs.

CHECK: PASS
