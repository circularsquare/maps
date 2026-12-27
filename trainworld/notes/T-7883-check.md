VERDICT: simplest

1. **Simplest model & rule:** Cable as a `TrackKind` (kind 6, reusing the existing 3 save bits) + cabin as a `TrainType` + one `TrackSpec::ring` flag + `LineSvc::holds_track()` replacing 19 `!is_bus()` checks ([T-7883-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7883-plan.md#L44-L62)). No parallel system or old-save fallback.
   rule: A cable is two tracks, one each way, where cabins go round onto the other track at each end station and wait for nothing, with everything else as on train track; exceptions: +1 level and up (keep: aerial cableway, Anita 12-26), no flat crossing on its level (keep: Anita 12-26), 1 km water span instead of 30 km (keep: tower span limit), one line per cable (keep: single rope), no branches until optional stage 7 (keep: ring topology, Anita 12-26), no Terminal upgrade (keep: no scissors on a ring).

2. edit time ok
   - No new pass or whole-world scan; `check_edge` and `check_node_with` do O(1) work per touched piece/node, `build_cands` ([propose.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/propose.rs#L225-L231)) and `turn_need` ([turn_end.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/turn_end.rs#L168-L173)) return early on `ring`, and 7,200 departures/day is bounded by the 12 s `min_gap_s` floor and skips train-by-train capacity/spacing passes via `holds_track()`.

3. derived state: none
   - Cable turns live in the existing compiled node table ([compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L827)) and `cut_from`/`turns_into` ([compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L1461-L1490)); no new cache or table to sync after edits.

4. visible: as asked
   - No UI button draws kind 6, `set_route_kind` is not called with 6 from the app, no strings, no changelog.

5. limits: ok
   - No fixed speed or memory pass mark (the 7,200-departure check compares against a 12 s bus line in the same run, reported only). No rule, penalty, or test limit removed or loosened.
   - New track rule rows: 24 words and 15 words (both ≤ 30, one sentence, zero conditions, matching [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L10-L110)).

6. gaps:
   - **Broken test omitted:** Growing `FLEET_ROWS` from 9 to 10 ([money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L553-L565)) breaks `t7299_owned_fleets_replace_all_counts` ([fleet_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/fleet_tests.rs#L4-L14)), which asserts hardcoded 9-element slices on lines 7, 9, and 11 (passing 10 items expecting the 10th to be dropped).
   - **Missed `WATER_SPAN_MAX` reader:** Step 10 ([T-7883-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7883-plan.md#L61)) claims only `validate.rs` reads `WATER_SPAN_MAX`, but [water.md](file:///C:/Users/anita/projects/maps/trainworld/wiki/water.md#L11) interpolates `{{sim/src/track/params.rs:WATER_SPAN_MAX/1000|0}}`. Keep `pub const WATER_SPAN_MAX: f64 = 30_000.0;` in [params.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L214) and use it for `REGULAR.water_span_m`.
   - **Missing master result:** [T-7883-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7883-plan.md#L97) leaves `held-saves.mjs` master result as a placeholder (`put master's result here at launch`).
   - **Minor:** `FLEET_ROWS` row 9 should name `vehicle: 1` (so `blueprint_cost_items` at [money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L449-L461) counts cabins in row 5, as for monorail); extend `t7691_a_lines_type_follows_its_stops_and_fast` ([fleet_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/fleet_tests.rs#L441-L445)) for family 4 alongside line 421.
   - **Verified ok:** All 19 `is_bus()` sites match master line-for-line; `fleet_for` callers match; all listed commands (`agent_cargo.py test write_track_specs --ignored`, `agent_cargo.py test --full` plain and `--next`, `held-saves.mjs`, `edit-work.mjs --saves typical`, typecheck) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L281-L307) and fit the sim budget row; both new track tests are named by the two new rows (unnamed count does not rise).

## Main questions

- **Step 1 trial & stop rule:** Yes — a real minimal trial copying `t4485_monorail_cars_are_a_fleet_of_their_own` ([fleet_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/fleet_tests.rs#L356-L367)) with `set_route_kind(6)`, 20 m stations, and level +1, with a clear 2-run hard stop and diagnostic dump if any issue, crossover, missing track swap, or wrong headway occurs ([T-7883-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7883-plan.md#L42-L43)).
- **Kind 6 in saves & older builds:** Yes. `encode.rs:306` ([encode.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/encode.rs#L306)), `decode.rs:461` ([decode.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/decode.rs#L461)), `blocks/mid.rs:741` ([mid.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/blocks/mid.rs#L741)), and [readsave.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/readsave.py#L152) all use the existing 3 bits (`0..=7`). Adding `sim/save-levels/T-7883.level` bumps `SAVE_LEVEL` ([build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/build.rs#L21-L25), [vite.config.ts](file:///C:/Users/anita/projects/maps/trainworld/app/vite.config.ts#L233-L236)) so older builds refuse saves cleanly, just like [T-4483.level](file:///C:/Users/anita/projects/maps/trainworld/sim/save-levels/T-4483.level).
- **Non-cable networks unchanged:** Yes. `ring` is `false` and `min_gap_s` is `0` for all existing kinds/types, `water_span_m` stays 30,000 m, `holds_track()` matches `!is_bus() && !ferry`, and [clockSaveOpen.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L39) omits zero-count `fleetCable` from saved headers (only `SAVE_LEVEL` increments by 1).
- **Two new track rule rows vs Anita's words:** Both follow from her 12-26 quotes in [T-7883-track-design.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7883-track-design.md#L15-L25) (two parallel cables with cabins going round at end stations; real grades with no flat crossings; no branching except optionally at stations later).
- **TASKS.md vs plan ("ends need not be stations"):** The plan has it right and clearer ([T-7883-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7883-plan.md#L15), [line 38](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7883-plan.md#L38)): a cable **line** always ends at stations, while the **cable track** itself may run on bare past the last station (with no cable turn at a bare end). [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L399) ("Its ends need not be stations") is ambiguous on "Its".

## Goals

- Task head tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L398) names no goal id.
- goal Track 8 further away: Adding two new rows to [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md) in this landing increases the rule count by 2 right now (not only at stage 4), whereas Track 8 ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L23)) wants 30% fewer rules. Anita must be asked at planning for the two new rows / Track 8 (and Track 4 + Track 9 will also need her wording before stage 4 exposes cables to players).

First check's result: fail, because Anita had not been asked about the two new track rules.

## Since then (added 12-27)

Anita said yes to both rules on 12-27 ("cable cars: ok", a-2026-12-27-13). The second check passed (notes/T-7883-check2.md). The third, of the section "Read again, 12-27", passed with two fixes (notes/T-7883-check3.md), and both are in the plan (8555f38b2). The line below is the third check's.

CHECK: PASS WITH FIXES
