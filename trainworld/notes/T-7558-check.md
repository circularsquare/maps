VERDICT: simplest

1. Landing 1 changes one comparison in [`LineNote::longer`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L37-L39) so a v0.4 line saved with no return compares its new return against its saved outward length (`self.len[1].or(self.len[0])`), adding no routing rule, old-model fallback, or repair stage; any routing fix waits on traces.
rule: On a v0.4 save's update card, a line is listed as taking a longer route when either direction is over 5% longer than in v0.4 (using the saved outward length when v0.4 stored no return); exceptions: buses and ferries are not listed (keep — they don't go through rail track conversion), a line with no return now is not compared on its return (keep — one-way lines and loops set One way have no return to compare).

2. edit time ok
`LineNote::longer` is only called inside [`TrackApi::load_changes`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L442-L458) once when opening a v0.4 save for the update card, never during edits, trials, or previews.

3. derived state: none
[`LineNote`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world.rs#L459) already exists, is captured once on load ([`world/load.rs`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L112)), moved to `self.mend.was` ([`wasm/saves.rs`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L432)), and read once by `load_changes`. No new fields, caches, or sync points are added.

4. visible: as asked
Reuses the existing `"# lines take a longer route"` group on the save update card (settled by Anita 12-22 in [`T-7493.md`](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7493.md#L8)) with no new strings, panels, or controls; the follow-up question on fixing routes vs. card-only is posed as `Ask Anita:` ([`T-7558-plan.md`](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7558-plan.md#L135)).

5. limits: ok
No fixed speed or memory stop rules; no refusals loosened; no `docs/track-rules.md` rows added or changed. One existing unit test assertion in [`t7493_a_load_reports_longer_routes_and_big_train_losses`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world_tests.rs#L11) is flipped with explicit plan approval and states what it was holding up (missing returns were left uncompared in T-7493 in case 0.4 used other streets, checked by step 1's false-positive count).

6. gaps: three small verification/allowlist fixes needed in [`T-7558-plan.md`](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7558-plan.md):
   - **Master result missing for `held-saves.mjs --landing`:** Verification ([`T-7558-plan.md`](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7558-plan.md#L123)) runs `node trainworld/checks/held-saves.mjs --landing`, but the plan does not record master's result for it ("Nothing was run for this plan", [line 5](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7558-plan.md#L5)).
   - **Unspecified command / budget row for opening C19 and S29:** Verification ([`T-7558-plan.md`](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7558-plan.md#L122)) says "open C19 and S29 once each" without naming the allowlisted command or save paths; specify a single Node WASM script in the worker's own scratch folder calling `load_changes` (or confirm the budget row — two browser runs would exceed the 1-game-run budget in [`CLAUDE.md`](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L183-L189)).
   - **Traces scratch-script allowlist:** In the later Traces section ([`T-7558-plan.md`](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7558-plan.md#L83)), `t7494/trace.mjs` and `t7503/passes.mjs` exist, but [`worker_allowlist.py`](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L333-L334) ([also L693-L694](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L693-L694)) only lets `node` run scripts inside the worker's *own* scratch folder (`artifacts/trainworld/scratch/<tree>/`); note that the worker must copy them there before running.
   - Verified ok: only readers of `LineNote::longer` are [`wasm/saves.rs`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L455) and [`world_tests.rs`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world_tests.rs#L7); all master code/doc line refs (`propose.rs:172`, `cycle.rs:1274`, `migrate_runs.rs:193`, `validate.rs:933`, `track-rules.md` R80, `world/load.rs:37`, `world_tests.rs:11`, `ui-panels.md:412`, `old-saves-0.5.md`, `artifacts/trainworld/scratch/t7526/`) and changelog area `track --fix` ([`changelog.py`](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L15)) match; `world_tests.rs` is in `UNKEYED` ([`track-rules.mjs`](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L154)) and cites `docs/ui-panels.md "Save update card"`; 2-run stop rule is present ([`T-7558-plan.md`](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7558-plan.md#L125)); all Landing 1 commands (`agent_cargo.py test|wasm`, `held-saves.mjs --landing`, `gates.mjs --change fix`, `changelog.py add`) are allowlisted.

## Goals

- goal S1 still untrue: Landing 1 only adds missing-return detours to the save update card; other 0.4 conversion losses and stopped/unnamed lines remain ([`old-saves-0.5.md`](file:///C:/Users/anita/projects/maps/trainworld/notes/old-saves-0.5.md#L26-L58)); held by T-7506, T-7554, T-7497, T-7557, T-7558.
- goals: none further away

CHECK: PASS WITH FIXES
