# T-8394: unused methods go

**Call made mid-build, 12-29 22:56 (orchestrator, to t8394):** Good that you grepped first. The rule: nothing in the game calls these, so a check or the fuzzer that does moves to the method the game uses, when that is a change of a line or two with the same meaning: set_edge_oneway to set_edges_oneway (incremental-state-rows.mjs:270, t4153-net.mjs:541, 547), delete_tracks in edit_fuzz.rs:355 to the call the app makes, station_track_removal_lines in links.rs:765 inlined or gone with its caller if that one is dead too. append_water (incremental-state-rows.mjs:210): to add_pack_water if the check can feed it the same water simply. If not, append_water stays with both structs, and only set_water goes; say so in the report. Everything else as planned. Run incremental-state-rows.mjs once if cores come within ten minutes, t4153-net.mjs isn't needed beyond its syntax. Else Code written, with the commands under Left.

Evidence: `notes/cleanup-scan-2026-12-29.md`, rows 2 to 12. Row 1 (`video-record.mjs`) stays: it is for Anita's launch video.

## Steps
1. For each method in rows 2 to 5 and 8 to 12, grep `app/src`, `checks`, `tools`, `sim/src/bin` again right before deleting: other work moves these files. One with a caller stays; name it in the report.
2. Delete the method, and what only it used (`TransformedMask`, `UnionMask`, the import in `wasm.rs`). `skeleton_wasm` loses only its export.
3. Tests that called a deleted method call the one the app calls. Where no such method exists and the test checks a real rule, the method moves behind `#[cfg(test)]` in the test file. No test and no expectation goes unless it tested only the deleted method; list those.
4. Delete `waitany.ps1` and `nation-people.mjs` (rows 6, 7) with their mentions; `checks/INDEX.md` through its own script.

Not in it: methods that only look alike, any change of behavior, `LINE_PATH_AHEAD`.

## Done
`agent_cargo.py check`, the changed test files, `npm run check` with the tree's WASM, gates. The report gives lines removed and added.

## Production files

- `trainworld/sim/src/demand/api/flows.rs`
- `trainworld/sim/src/demand/api/readers.rs`
- `trainworld/sim/src/demand/api/views.rs`
- `trainworld/sim/src/diagram.rs`
- `trainworld/sim/src/track/cost.rs`
- `trainworld/sim/src/track/net/keeps.rs`
- `trainworld/sim/src/track/wasm.rs`
- `trainworld/sim/src/track/wasm/boarding.rs`
- `trainworld/sim/src/track/wasm/groups.rs`
- `trainworld/sim/src/track/wasm/keeps.rs`
- `trainworld/sim/src/track/wasm/oneway.rs`
- `trainworld/sim/src/track/wasm/schedule.rs`
- `trainworld/sim/src/track/wasm/wedge.rs`
- `trainworld/sim/src/track/wasm/world_data.rs`
