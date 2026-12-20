1.
VERDICT: simplest
Extracting `TrackWorld::move_room` in [move_train.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L254-L264) puts the tightest-of-group loop in one place for both `move_op` and `train_room`, replacing `partner_lines` ([move_train.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L201-L206)) and `train_partners` ([schedule.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/schedule.rs#L176-L185)) with a single query. Sending `lo`/`hi` relative to `now` avoids mismatching `line_trips`'s `moved` (which includes gap/auto-space moves) against `Range::now` (player moves only, [move_train.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L102-L110)).

2. edit time ok
No whole-world scan, cache skip, or per-edit work is added: `move_op` runs the same `move_range` + `group` + loop as today ([move_train.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L250-L264)), and `train_room` runs only on inspector query while a train is picked ([TrainMove.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainMove.tsx#L136)), replacing `train_partners` which already called `move_range` and `group`.

3. derived state: none
`Room` is computed on demand from stored moves and ranges in `move_room` and returned directly by `train_room`; nothing new is stored or kept in sync.

4. visible: as asked
Only the move arrows' hover changes on normal rail/tram lines (`"Up to {by} later"` / `"Up to {by} earlier"`), matching [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L996-L998) (a-2026-12-19-49 a). Exact lines and directions with < 0.5 s room keep `"1 min later"` / `"1 min earlier"`, and the knock and limit reason stay unchanged.

4b. limits: ok
No fixed speed or memory number; the stop rule is bit-identical `move_op` and unchanged existing tests ([T-7211-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7211-plan.md#L60-L61)). No penalty, rule, or test limit is removed, and 0 track rule rows are added or rewritten.

5. gaps: none
- Readers verified by `git grep`: `partner_lines` ([move_train.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L201), [schedule.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/schedule.rs#L178), [move_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/move_tests.rs#L247)) and `train_partners`/`trainPartners` ([schedule.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/schedule.rs#L176), [clockQueries.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockQueries.ts#L75), [protocolEdits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/protocolEdits.ts#L598), [TrainMove.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainMove.tsx#L136)) match the plan's table completely.
- Done commands, fixtures ([move_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/move_tests.rs#L43-L81), [move_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/move_tests.rs#L220-L264)), and callers are all accounted for; no new setting/mode starting off and no edit pricing change. (Minor implementation note: in `move_op`, call `move_room` before `by.abs() < MIN_STEP_S` as [move_train.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L250-L253) does today so invalid targets still return `Err` on a 0 s step.)

6. goals: none further away
No goal id is tagged on [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L996). This is a read-only hover addition with no new refusal, rollback, or edit-time cost, so no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is made less true.

Brief checks:
- **T-7213 overlap**: Verified true — shares files with [T-7213-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7213-plan.md) (`move_train.rs`, `wasm/schedule.rs`, `TrainMove.tsx`, `en.json`, `context.json`, `docs/ui-panels.md`, `docs/track-and-service.md`) but **no functions** (`move_range`/`Why` vs `Room`/`move_room`/`move_op`/`partner_lines`; `move_refusal` vs `train_room`; `limitText` vs `TrainMove`). Both touch [ui-panels.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-panels.md#L1650), which landing T-7213 first handles cleanly.
- **Text style** ([text-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/text-style.md)): `"Up to {by} later"` / `"Up to {by} earlier"` fit: plain words matching Anita's phrasing, sentence-cased fragment without a trailing period (matching `trainMove.movedLater` / `trainMove.far` in [en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L2911-L2914)), no dashes or LLM-isms, and `{by}` is formatted in code via `offsetSize` ([schedule.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/schedule.tsx#L508-L511), matching [TrainMove.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainMove.tsx#L45)).

CHECK: PASS
