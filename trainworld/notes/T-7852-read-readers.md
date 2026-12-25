No unmentioned readers found. Every reader, writer, UI cell, stamp, save hook, doc, wiki page, and changelog entry that touches `line_set`/`AskRows`/`LineAsk.set`, `line_row_set`/`rows.set`, `schedule.goesBack`, `raise_waiting`/`room_grew`/`waiting_limits`/`Begun::waiting`, `asked_rows`/`forget_set`, `came_back`/`without_returns`/`cars_asked`, `limit_day`/`limit_service`, or `LWT1` is covered by [T-7852-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7852-plan.md).

Checked outside the plan's file list:
- [ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L154-L166): `collect_set_rates` only forwards `LineAsk` via `ask_of` and never reads `set` or `line_set`.
- [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L531-L558): `line_row_limits_rest` / `row_limits` use `count_caps` and `shown_headway` directly without reading `line_set` or `limit_day`.
- [decode.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/decode.rs#L174-L181) and [encode.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/encode.rs#L138-L144): iterate `BLOCKS`, and [tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/tests.rs#L53-L66) stays consistent with keeping `T-7739.level` and `LWT1` as `ro(...)`.
- `trainworld/app/src/i18n/sources/*.json` and `trainworld/checks/`: no references to `schedule.goesBack`, `line_row_set`, `LWT1`, or `T-7739`.
- `trainworld/tools/` and `trainworld/pipeline/`: no references to `LWT1`, `line_row_set`, or `T-7739` (`readsave.py` checks `BODY_LEVEL` only, not `BLOCKS`).

MISSED: none
