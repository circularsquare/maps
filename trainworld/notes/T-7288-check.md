VERDICT: simplest
Pure deletion of the obsolete T-079 through-point model (`EdgeData::thru`, `Network::edge_thru`, `editable_edge`, `TrackApi::editable`, `Unmerged::Drawn`, and the leading legacy flag of `edge_pis`), leaving only the byte-skip in [decode.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/decode.rs#L213-L234) so old saves stay aligned. Because geometry already reads only `pis` ([net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L161-L166)), dropping `thru` on load keeps every edge bit-identical without a new save level.

2. edit time ok
Removes a `Vec<Pi>` clone on every `edge_data` call ([store.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/store.rs#L581)), the `editable_edge` detour ([store.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/store.rs#L588-L594)), and the `project` loop in `split_plan_in` ([paths.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L717-L724)). No new scans, caches, or per-edit work.

3. derived state: none
Deletes `Network::edge_thru` ([net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L1170)) and adds no stored or derived state.

4. visible: as asked
No change on any save made after 10-09 (T-092). On an older save with an unreshaped T-079 stretch, track geometry stays bit-identical; selecting it shows its actual PI corners and speed labels ([edgeEdit.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/edgeEdit.ts#L224-L238)) instead of its drawn-through clicks, and edits no longer skip it. No new UI, text, or changelog item.

4b. limits: ok
No fixed speed or memory numbers in stop rules; no penalties, rules, or test limits removed; 0 track rule rows added or rewritten.

5. gaps: none
Independent `git grep` for `thru`, `edge_thru`, `editable`, `edge_pis`, `edgePis`, `parseEdgePis`, `EDGE_PI_N`, `Unmerged`, and `T-079` matches every production file, test literal, doc, and array-index reader in the plan (`edgeEdit.ts`, `lane_preview_tests.rs`, `move_plan_tests.rs`, `ramp_speed_tests.rs`, `t1898-select.mjs`, `bin/edit_fuzz.rs`, `docs/track-and-service.md:32-34`). The done command covers Rust tests, app typecheck, WASM build, `held-saves.mjs` (load path), `t1898-select.mjs` (shifted index), and `gates.mjs --change delete`; no new mode/setting or post-edit pricing step is added.

6. goals: none further away
T-7288 carries no `{goal:...}` tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L869-L872). Shape is bit-identical on load, no new refusals are introduced (T-079 skip guards are removed), and performance improves slightly, so no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L45) moves further away.

CHECK: PASS
