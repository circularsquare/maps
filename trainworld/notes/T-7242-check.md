VERDICT: simplest

1. `move_room` in [move_train.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L232-L246) already computes `lo_why` and `hi_why` for both the click (`move_op`, [move_train.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L290)) and the hover query (`train_room`, [schedule.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/schedule.rs#L185-L190)); forwarding those two reasons through the existing `Float64Array` query and sharing `why_parts` with `move_refusal` ([schedule.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/schedule.rs#L198-L215)) and `limitText` ([TrainMove.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainMove.tsx#L21-L36)) leaves one copy of the rule and matches `MIN_MOVE_S = 0.5` ([moves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/moves.rs#L82), [TrainMove.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainMove.tsx#L144)).
rule: hovering a picked train's move arrow shows how far it can still move that way, or what stops it once no room is left; exceptions: `Why::Gap` from another line's train that can't move aside still appears only after a click (keep — checking it requires running the gap pass per step, which would slow hovering/selection); exact daily lines have no range and keep the plain hover (keep — exact trains move freely across 24 h); circle lines also return empty from `train_room` and show `trainMove.circle` only after a click (keep — unchanged from today, though unlisted in the plan).

2. edit time ok
`train_room` is already called once per picked train or world version via `useClockQuery` ([TrainMove.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainMove.tsx#L136)) and already runs `move_room` (which computes `lo_why`/`hi_why`). Returning 6 more `f64`s adds no extra sim work, no per-edit work, and zero WASM calls when hovering on a big save (hovering only reads `data-tip`).

3. derived state: none
`loWhy` and `hiWhy` are parsed on read from the existing `useClockQuery` answer with no new cache or synced state.

4. visible: as asked
Matches Anita's 12-20 yes (a-2026-12-20-5, idea 1). All 6 reused strings ([en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L2959-L2972)) already render in the same `Stepper` `tipDown`/`tipUp` slot ([widgets.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/widgets.tsx#L140-L148)) and read cleanly before a click. Touch gets the pre-click reason via long-press (`HOLD_MS = 500`, [tip.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/tip.ts#L317-L340)); keyboard focus does not open `data-tip` anywhere in `tip.ts` (existing app-wide behavior, unchanged).

5. limits: ok
No fixed speed/memory numbers, no removed penalties or loosened refusals, no track rule rows changed. The two `move_tests.rs` expected-result updates only reflect the wider `train_room` array (`len == 2` -> `8`, `room[2..]` -> `room[8..]`), with no limit moving.

6. gaps:
- **Missing visibility change & file**: `Room::lo_why` and `Room::hi_why` in [move_train.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L76-L78) are private, so `schedule.rs` (sibling module `track::wasm::schedule`) cannot read them without making them `pub` in `sim/src/track/move_train.rs` (missing from the plan's Production files).
- **Docs update missing**: [ui-panels.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-panels.md#L1708-L1716) currently says the reason appears at a limit after a knock; update those lines so the spec matches current behavior.
- **Minor**: (a) Use `f64::NAN` instead of `-1` for absent `node`/`at` (matching `line_trips` in [move_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/move_tests.rs#L16)) so `at` cannot collide with `-1.0` near day-0 midnight; (b) note circle lines (`LoopKind::Circle`, [TrainTable.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainTable.tsx#L562), [move_train.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L114-L118)) alongside exact lines as returning empty from `train_room`; (c) [changelog-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/changelog-style.md#L11) omits tooltip-only changes, so the `scheduling` changelog item can be dropped.
- Verified: `train_room` has one app reader ([clockQueries.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockQueries.ts#L79) -> [TrainMove.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainMove.tsx#L136)) and 4 asserts in [move_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/move_tests.rs#L50-L54) and [move_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/move_tests.rs#L256-L264); `agent_cargo.py test move`, typecheck, and 1 game run on `player-typical` ([player-saves.json](file:///C:/Users/anita/projects/maps/trainworld/checks/player-saves.json#L2-L7)) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L590) and within the app-logic/UI budget; no new tests are added (two existing tests in `move_tests.rs` are extended).

## Goals
No goal id in the T-7242 head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L704)).
goals: none further away

CHECK: PASS WITH FIXES
