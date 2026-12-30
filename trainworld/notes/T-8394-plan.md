# T-8394: unused methods go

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
