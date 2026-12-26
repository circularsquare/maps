VERDICT: simplest

1. Refusing the piece in `plan_edges`'s first `cand.retain` ([rebuild.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/rebuild.rs#L845-L849)) when `built_ok` is false and a level is requested is the simplest model: one guard, no second path, no repair step, and no splitting a piece into three for two ramps.
rule: Changing the level of blueprint track never moves a constructed station, so a piece carrying one along it keeps its level and tells you to construct the track first; exceptions: a built station at a piece's end keeps ramping beside it (keep — preserves existing end-station ramps), and setting a piece to the level its built station already has is allowed (keep — station does not move).

2. edit time risk: Plan line 21 calls `anchors_by_record(e)` inside `cand.retain` in `plan_edges` ([rebuild.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/rebuild.rs#L845)). `Network::anchors_by_record` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L626-L641)) scans all of `self.platforms` on every call — a whole-world scan inside a loop over every picked blueprint piece (`O(|cand| * |platforms|)`). Fix: use `net.stops_cut_on(e)` ([derived.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/derived.rs#L366-L368)), which is an `O(1)` slice lookup of the piece's derived anchor cuts (already settled before `plan_edges` runs).

3. derived state: none
Only a read-only check in `plan_edges`, a new `Issue::BuiltStationLevel { edge }` variant, its i18n text, and tests.

4. visible: as asked
The refusal and its notice ("A built station here would change level. Construct the track first.") directly match T-7885's goal ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L719-L722)).

5. limits: R78's Check cell in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L88) already names 5 tests (`MAX_TESTS = 5` in [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L11), enforced at [L106](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L106)). Adding `ramps_beyond_a_rebuilt_piece` to R78's Check cell (plan line 53) will fail `checks/track-rules.mjs`. Because the plan extends an existing test rather than adding a new unnamed test, leave R78's Check cell at its current 5 tests (or merge/delete one of the 5). No fixed speed/memory stop rule, no removed penalty/limit, and no new or rewritten rule row wording.

6. gaps:
- `anchors_at_end` (plan lines 11, 21) does not exist on master yet; it comes from T-7806 landing 3 (`{after:T-7806}` in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L719), confirmed in [t7806 review](file:///C:/Users/anita/projects/maps/artifacts/trainworld/review/t7806-T-7806-code-written-20261226003520339642-neon.md#L3)).
- The game run (plan line 52) names no scene library fixture from `docs/test-scenes.md` and omits the instruction `"if it doesn't reproduce in 2 runs, stop and report the shape you need"`.
- Minor: `issue_kind` in [wasm.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm.rs#L627-L630) already formats `Issue::BuiltStationLevel { edge }` as `"BuiltStationLevel"` via its `other =>` fallback, so no explicit arm is needed in `wasm.rs`; and plan line 52 omits the changelog flags (`--area track --fix`).
- Verified OK: all 9 production files exist; `Issue` piece-naming lists match `KeepsKind` / `SplitRamp` ([net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L982), [rebuild.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/rebuild.rs#L666), [copy.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/copy.rs#L85)); `blueprintPick.setSome` matches [en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L298) and [blueprintPick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/blueprintPick.ts#L552); `ramps_beyond_a_rebuilt_piece` exists at [rebuild_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/rebuild_tests.rs#L251); all worker commands (`agent_cargo.py test/wasm`, `npm run check`, `changelog.py add`) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L41-L92) and fit the App logic budget; blueprint edits are free and constructed rebuild pricing is untouched.

## Goals

No goal id in T-7885's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L719)).

goals: none further away
The new refusal is on changing blueprint track's level, not drawing track (Track 4) or placing a station (Track 9); Track 1 is better upheld (a built station is no longer moved by a blueprint edit).

CHECK: PASS WITH FIXES
