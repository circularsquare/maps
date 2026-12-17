VERDICT: simplest
`lay_old_passing` ([passing.rs:235-298](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L235-L298)) already knows every station with the `PASSING` bit and which ones were laid; returning the refused `Vec<u32>` through the existing `TrackWorld` -> `MendOut` -> `TrackApi::load_changes` channel ([saves.rs:304-316](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L304-L316)) to the existing save update card ([ToolNotes.tsx:241-280](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ToolNotes.tsx#L241-L280)) avoids any new message, card, or app-side re-derivation.

2. edit time ok
Runs only once during save load in `reload_with(..., true)` ([load.rs:128-136](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L128-L136)) and `TrackApi::load` / `load_changes` ([saves.rs:241, :304](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L241)), linear in stations carrying the old `PASSING` bit; no per-edit, trial, or preview work.

3. derived state: none
`TrackWorld.load_no_passing` mirrors `load_routed` ([world.rs:390](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world.rs#L390), [saves.rs:241](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L241)) as a take-once load handoff into `MendOut` (reset every load at [saves.rs:177](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L177)), consumed once by `clockMain.ts:821` and cleared on card open ([ToolNotes.tsx:269](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ToolNotes.tsx#L269)).

4. visible: as asked
Matches [TASKS.md:898-900](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L898-L900): adds one station-list group ("# station(s) lost its/their passing tracks") to the post-load save update card; the plan already flags the unchanged `toolNotes.changesLead` wording when only stations changed under "Not asked for".

4b. limits: ok
No fixed speed or memory stop rules, and no penalty, rule, or test limit is removed.

5. gaps: three small fixes needed before launch
- **Done command missing WASM build:** the plan edits Rust `sim/` (`load_changes` kind 5) and runs `node trainworld/checks/held-saves.mjs` plus a Vite game run, but omits `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` beforehand; without it, both `held-saves.mjs` and Vite run the stale WASM.
- **`lay_old_passing` "not listed" filter & dedup:** alongside single-track, `loops::on_loop`, and `station_passing_state > 0`, exclude the other non-passing cases `passing_allowed` rejects ([passing.rs:37-40](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L37-L40): `d.one != 0`, `d.berth.is_some()`, `d.road.is_some()`, `platform_len == 0`), and sort/dedup `self.mend.no_passing` in `TrackApi::load` in case `bits_off` fails and the second `reload_with` ([saves.rs:192](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L192)) runs.
- **Unnamed stations in `ToolNotes.tsx`:** use `stopLabel(w, s.id)` ([stops.ts:149](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/stops.ts#L149)) instead of raw `stationNames(w).get(s.id)` so an unnamed station shows `"Station"` rather than a blank row.
- Readers check: all readers of `lay_old_passing`, `load_routed`, `MendOut`, `load_changes`, `loadChanges`, and `AskRow` are accounted for (minor line-number drift in `mend_tests.rs`: `load_changes` is at `:140, :252, :316`, `load_routed` at `:299`, and `t6400_load_routed_line_gets_the_edit_crossovers` at `:270`; `mend_tests.rs:140` filters for `row == [2, line, 0]` so kind 5 does not break it). No new mode/setting starting off; no edit pricing touched.

6. goals: none further away
[TASKS.md:898](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L898) carries no goal tag. No goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is made less true: no track laying, refusal, rollback, rendering, performance, or demand behaviour changes—only reporting what `lay_old_passing` already refuses.

CHECK: PASS WITH FIXES
