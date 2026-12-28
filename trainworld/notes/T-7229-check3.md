VERDICT: simplest

1. **Simpler model (Landing 1 + design comparison):** Landing 1 adds only two measurement steps (`busy-crossover`, `busy-turnback`) to [edit-steps.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/edit-steps.mjs) and runs two throwaway switches to price D against master; no simpler way exists to get that count. No design simpler than D was missed for one kind of junction: leaving master alone is already named as the alternative if D's count is rejected, and cutting without recomputing trains requires remapping every train/capacity store (which is A).
   - **Fact checks:**
     - Station cut -> `built_moved`: confirmed at [derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L162) (`let recut = self.recut(&t.stations)`) and [derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L262) (`d.built_moved.extend(...chain(&recut)...filter(|&e| self.edge_built[e as usize]))`), read by `trains_read` at [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1156).
     - `cut_at` falls back to `split_at`: confirmed at [draw.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs#L98-L136) (line 135).
     - Automatic turnbacks cut at the click: confirmed at [crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L139) and [crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L192) (`XoCut::Real`, called from [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L587), [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L742), [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L756)); `lay_join` lays planned then calls `split_planned` in the same click at [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L609-L628).
     - Passing loops cannot use a planned junction: confirmed at [loops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/loops.rs#L608-L642) (`loop_splits` emits `Op::Split` so `loop_edges` can replace `EdgeData.tracks` with 2 tracks on the middle piece while outer pieces stay 1 track).
   - rule: none (Landing 1 changes no game rule); exceptions: none.

2. **Edit time:** edit time ok. Landing 1 lands only in [edit-steps.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/edit-steps.mjs); the two switches are throwaway measurements specifically to price D's edit-time risk before anything is built.

3. **Derived state:** derived state: none. Landing 1 adds no game state, cache or copy.

4. **Visible changes:** visible: as asked. Nothing in the game changes in Landing 1; D's slower click waits for Anita's yes with Landing 1's numbers.

5. **Limits:** limits: ok. All decision rules compare against master's figures in the same run (`busy-crossover` vs master's `busy-turnback`; Switch 2's `busy-turnback` vs master's). No penalty, rule, refusal or test limit is removed, and no track rule row is added or reworded.

6. **Gaps:** gaps: none (two minor implementation notes for the worker below).
   - **Readers:** `runCity` in [edit-steps.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/edit-steps.mjs#L69) is called only at [edit-work.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/edit-work.mjs#L118).
   - **Switches:**
     - Switch 1 (`cut_at` always takes `split_at`) measures `branch` ([draw.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs#L202)) and `busy-crossover` ([manual_crossover.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/manual_crossover.rs#L481)), both of which already handle `Cut::Split`.
     - Switch 2 (`plan_crossover` / `plan_crossover_across` -> `XoCut::Planned`, `lay_join` skips `split_planned`) measures `busy-turnback`. Minor note: `lay_plan` ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L479-L491)) does not push `TrackRemap::Plan` into `out.cuts` (unlike `lay_join` at [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L626)); harmless for a 1-turnback click (`lay_input` retries if `lay_rest` returns false), and easy to copy if needed.
   - **`edit-work.mjs` steps & cache:** Confirmed. [edit-work.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/edit-work.mjs#L16) imports `./lib/edit-steps.mjs`, spawns both `--master-child` and `--child` with `selfFile` ([edit-work.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/edit-work.mjs#L376-L377)), and hashes `lib/edit-steps.mjs` in `baselineKey` ([edit-work.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/edit-work.mjs#L76)), so both master and the tree run with the tree's new steps without stale cache reuse.
   - **Master claims, commands & budget:** `0001-agent-tree-work-in-progress.patch` exists in `artifacts/trainworld/scratch/treesweep-2026-12-23/t7229/commits/`. Both done commands (`venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` and `node trainworld/checks/edit-work.mjs <tree> --saves typical|big`) are permitted by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L279-L305). Runs match the "Edit speed" budget row in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L119) (once per switch, no timed bench), and the plan asks to report the added seconds of the 7 new counted steps (`4` for `busy-crossover` trial + `3` for `busy-turnback` trial).
   - **Minor note on `busy-crossover`:** [edit-steps.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/edit-steps.mjs#L242-L249) picks `busy` without checking `tracks >= 2` or crossover room; if `busy` doesn't fit a crossover on a save, pick the busiest built regular `>= 2`-track piece where one fits (and stop/report after 2 runs if none, same as `busy-turnback`).

## Goals
- T-7229 has no goal id in its head tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L79).
- goals: none further away.

CHECK: PASS
