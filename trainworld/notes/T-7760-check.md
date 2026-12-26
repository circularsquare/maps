VERDICT: simplest

1. Single stored mark (`Tracks::is_crossover`, excluding tail merges via `merges_tail`) replaces `laid_crossover`, `path_crossover`, and the geometry walk in `is_crossover_single`; old saves and old clips convert once on load/paste (`mark_laid_crossovers`) with no second model kept beside it.
   rule: Every crossover acts as a crossover (not a junction or plain track) for track direction, double-clicking, and editing; exceptions: hand-drawn links between separate tracks still allow trains to turn back over them (keep: without it players lose turnbacks over drawn connecting tracks, e.g. `t6822_split_singles_turn_at_a_drawn_crossover`).

2. edit time ok
   Replacing `crossover(e).is_some()` (`host_run` geometry walk in [compile.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7892/trainworld/sim/src/track/compile.rs#L940-L1123)) with `edge_ok(e) && edge_recs[e].is_crossover() && merges_tail(e) != Some(true)` and short-circuiting `crossover_across` ([ways.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7892/trainworld/sim/src/track/ways.rs#L571-L652)) strictly reduces work per call; no whole-world scan or loop is added.

3. derived state: none
   Reads the already-stored `Tracks::is_crossover` bit ([tracks.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7892/trainworld/sim/src/track/tracks.rs#L343-L349)) and existing `merges_tail` ([compile.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7892/trainworld/sim/src/track/compile.rs#L921-L937)); removes derived-geometry checks rather than adding cached or synced state.

4. visible: as asked
   Fixes One way stopping at scissors, makes double-click pass crossovers (T-7388, her 12-21 yes), and aligns the 4 across-singles / 1 cut-end crossovers with other crossovers for `add_point` and turnback search.

5. limits: ok
   No fixed speed or memory stop rules; no penalty, rule, or refusal removed or loosened; no track-rules rows added or rewritten (R55 names `crossover_across`, which stays).

6. gaps:
   - **Missed failing test (`mend_tests.rs:99, 130`)**: Plan Section 10 item 5 says `t7112_*` "Must pass untouched", but `t7112_her_day56_gets_an_auto_crossover` ([mend_tests.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7892/trainworld/sim/src/track/wasm/mend_tests.rs#L129-L132)) filters the new across-singles auto crossover with `&& !net.is_crossover_single(e)` and asserts `new_xo.len() == 1`. Because that crossover carries the mark, `is_crossover_single` will now return `true` and **fail this test**; `t7112_her_day55_turns_without_her_crossover` ([mend_tests.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7892/trainworld/sim/src/track/wasm/mend_tests.rs#L98-L101)) has the same filter (making its check vacuous). Update both filters to `net.crossover(e).is_none()` (or `net.is_crossover_single(e) && net.crossover(e).is_none()`) and add `mend_tests.rs` to Section 9.
   - **`edge_ok` guard in `is_crossover_single`**: Callers such as [mend_tests.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7892/trainworld/sim/src/track/wasm/mend_tests.rs#L386) and `edge_crossover` ([oneway.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7892/trainworld/sim/src/track/wasm/oneway.rs#L36-L39)) call `is_crossover_single(e)` without pre-checking `edge_ok(e)`, and `merges_tail` indexes `edge_recs[e].recs()[0]` ([compile.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7892/trainworld/sim/src/track/compile.rs#L923)). State explicitly that `is_crossover_single` checks `self.edge_ok(e)` first.
   - **Track-rules gate for new tests (`checks/track-rules.mjs`)**:
     - Landing 1 item 3 ("Beside `t7381_...`"): `t7381_paste_beta_split_clip_keeps_directions` ([conns_tests.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7892/trainworld/sim/src/track/wasm/conns_tests.rs#L1998)) is a helper called from the existing R68 `#[test]` at [conns_tests.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7892/trainworld/sim/src/track/wasm/conns_tests.rs#L1683). Specify calling the new paste check from that same `#[test]` (no new `#[test]` attribute), or `unnamedTrackTests` ([track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L156-L166)) will fail.
     - Landing 2 (`blueprintPick.test.ts`): `unpointedNewTests` ([track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L172-L205)) requires a top comment citing an actual `#` heading (`docs/<file>.md "<Heading>"`). In [ui-building.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-building.md#L1034), `"Runs"` is a bullet, not a heading; name `docs/ui-building.md "The Select tool"` ([ui-building.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-building.md#L947)) for `blueprintPick.test.ts`'s top comment.
   - **Master result for `held-saves.mjs`**: Section 10 runs `node trainworld/checks/held-saves.mjs` (allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L294-L306)), but the plan does not record master's result for it.
   - **Budget & done commands**: Section 6 ("Compare one edit on `player-big` before and after") is not in Section 10 and is ambiguous against `CLAUDE.md`'s budget table (no timed runs; use `edit-work.mjs` or drop it, since every replaced call is strictly cheaper). Add `npm run test:ts --prefix trainworld/app src/game/blueprintPick.test.ts` (allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L208-L211)) to Section 10 for Landing 2. (The 5 existing commands in Section 10 are all allowlisted.)
   - **Landing 2 game run**: Section 10 ("one double click in the game on a double with a scissors, with a screenshot") omits both a `docs/test-scenes.md` fixture to copy and the fallback instruction `"if it doesn't reproduce in 2 runs, stop and report the shape you need"`.

## Goals

T-7760 has no `{goal:...}` tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L558).
goals: none further away

CHECK: PASS WITH FIXES
