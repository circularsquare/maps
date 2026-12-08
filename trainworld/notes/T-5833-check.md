VERDICT: simplest
edit time ok
derived state: none
visible: as asked
gaps: none

Earlier findings in [T-5833-check.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5833-check.md) confirmed fixed or rightly rejected in [t5833-design-2026-12-08.md](file:///C:/Users/anita/projects/maps/artifacts/trainworld/review/t5833-design-2026-12-08.md):
- **Worker allowlist:** Fixed — pinned to Neon; `agent_cargo.py test`/`wasm`, `npm run check`, `boot-smoke.mjs`, and `gates.mjs --change refactor` are all allowed for Gemini workers in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L146-L165).
- **`STAND_STRIDE` 16 -> 14 callers:** Fixed — via columns stay at stride 16 and map to `run_range` start + `k` (verified exact against [build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L68-L83), which never appends extra entries to `run.segs`), with docs at [polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L506-L508) and [T-5473-s5a.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5473-s5a.md#L37-L44) updated.
- **`mend_tests.rs` callers:** Fixed — [mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L63-L71) and [mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L344) (`t5531_real_saves_hold_invariants -- --ignored`) are in the done command.
- **Safe `svc.lines` lookup:** Fixed — `api.w.svc.lines.get(l as usize)` filtered on `ok` avoids panics and I0 reads while `owes()` is true ([invariants_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/invariants_tests.rs#L450-L460)).
- **`pub(crate)` visibility:** Fixed — replaced `stored_run` with `pub(crate) fn stop_places` in [paths.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L392-L448); `StoredBack` stays private.
- **`line_windows` return stops:** Fixed — [shunt.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/shunt.rs#L83-L95) takes `stops` and all three callers ([lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L726), [runrows.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/runrows.rs#L99), [snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L359)) are accounted for; note to keep `self.shunt_m(self.line_stops(l))` inside `line_windows` to match [build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L85-L86).
- **Unreadable worktree diff:** Rightly rejected as not a design gap; the patch at [diff-t5833-20261208-180232.patch](file:///C:/Users/anita/projects/maps/artifacts/trainworld/claude-reviews/diff-t5833-20261208-180232.patch) was checked and matches the design's kept hunks.
- **No new gaps:** `Stretch` is constructed only at [paths.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L383) and [paths.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L432), and `d_track(d_entry(p)?.edge())` matches [derived.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/derived.rs#L343-L352).

PASS
