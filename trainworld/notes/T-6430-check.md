VERDICT: simplest
The plan keeps one cap owner ([settle.rs:573-611](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L573-L611)) and reuses `apply_priced`'s existing `restore(inv)` + `set_phases(phases)` rollback ([history.rs:80-85](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L80-L85)) rather than adding a trial-settle clamp loop or a second TS cap rule.

2. edit time ok
Per schedule edit this only clears/reads a small `Vec`; rollback and `line_limits` lookup run only on refusal, and non-schedule edits skip the check ([history.rs:74-93](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L74-L93)).

3. derived state: none
`TrackWorld::lowered` replaces `counts_lowered: bool` ([world.rs:381](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world.rs#L381)) as a transient, unsaved per-settle/load record; `refusedRaise` replaces `refusedForCash` ([world.ts:317](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/world.ts#L317)) as an ephemeral UI signal gated on `world.value?.version`.

4. visible: as asked
On full shared track, raising one line's count or shortening its headway stops with a red shaking count, notice, and hover instead of lowering another line; own-limit behavior and track-edit lowering are unchanged, with no new strings.

4b. limits: ok
No fixed speed/memory numbers in stop rules; no penalty, rule, or test limit is removed.

5. gaps:
- **`lowered: Vec<u32>` cannot identify the lost row or pre-lowering bottleneck** ([settle.rs:582-611](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L582-L611), [history.rs:74-85](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L74-L85)): `Vec<u32>` stores only line ids, not which row B lost; also `settle_unpaced` re-runs `settle_counts(full)` after `cap_counts` ([settle.rs:557-558](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L557-L558)), so `svc.cap.line_limits` at the end of `commit_priced` is post-lowering. Capture `(line, res)` directly in `over_cap_counts`/`cap_counts` (which already holds `limits`/`paired` at `:590-593`), and clear `self.lowered` on rollback in `apply_priced` so a refused edit cannot leave `take_counts_lowered()` true.
- **Joined schedule edits exist** ([clockEdits.ts:171](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockEdits.ts#L171), [clockEdits.ts:361-374](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockEdits.ts#L361-L374), [clockEdits.ts:414-425](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockEdits.ts#L414-L425)): `addLine` and `copyLine` send `set_line_row_headways` while `join_edit(true)` is active (routing through [edits.rs:62](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L62) -> `apply_off_history_priced(..., with_edit=true)`), as does `set_line_row_headways_with_edit` ([schedule.rs:353-375](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/schedule.rs#L353-L375)). Put the same check under `with_edit` in `apply_off_history_priced`.
- **Test 1 asserts the wrong method** ([wasm.rs:592-623](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm.rs#L592-L623), [wasm.rs:736-738](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm.rs#L736-L738)): `a.issues()` formats `Debug` (`TrackFull { ... }`); `a.issue_kinds()` formats `TrackFull:{kind}:{node}:{x}:{y}`. Test 1 should assert `TrackFull:` in `a.issue_kinds()`.
- **UI wiring details**:
  - `limitWhat`: [LineInspector.tsx:165](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L165) uses `fullParts(kind, name, vehicle).head + name` (plan omits `+ name`); put `limitWhat` in [places.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/places.ts#L1-L22) (which already imports `world.ts` and `nearestStation`) rather than [capacityKinds.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/capacityKinds.ts#L1-L6) to avoid pulling `world.ts` into `capacityKinds.ts`.
  - `tipUp` on a shared-track refusal ([schedule.tsx:181](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/schedule.tsx#L181)): reading A's own `limit` from `limitsFrom` can be `null` or have finite `limit.s` ("takes one train every Xm at most") rather than B's full resource; storing the refusal's place/text on `refusedRaise` keeps the "+" hover consistent with the notice ("<what> is full").
  - `broke` check ([schedule.tsx:153](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/schedule.tsx#L153)): guard `refused.need !== null` so JS doesn't coerce `cash < null` to `cash < 0`.
- **Readers/docs omissions**: [tests.rs:1683](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/tests.rs#L1683) calls `apply_paid(Op::TrainCounts { ... })`; [docs/ui-inspectors.md:385](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-inspectors.md#L385) names `refusedForCash` and should be updated alongside `:363`. Pricing/charging and done commands are otherwise sound.

CHECK: PASS WITH FIXES
