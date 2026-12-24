1.
VERDICT: simplest
The plan deletes the old even-spacing overwrite in [schedule.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/schedule.rs#L577-L609), replaces per-edit zoom refitting in [TrainTable.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainTable.tsx#L512-L522) with one stored opening zoom in `chosen`, and unifies both panels' count formatting behind `dailyCount`. Storing a short per-day/per-way `added` stack on `DailySchedule` is necessary so `+` then `-` takes back what `+` added instead of deleting a player-placed train.

rule: On an Exact timetable, `+` adds one train each way in the widest gap of the day without moving existing trains, and `-` removes the last train `+` added (or the train closest to its neighbours); exceptions:
- Evenly spaced days stay evenly spaced (re-spaced on `+`/`-`, empty day included): **keep** — without it, stepping an evenly spaced line (e.g. 8 → 10 → 12) produces uneven half-gaps instead of even spacing.
- Night gap used only with 1 train (or when no interior gap has a free 15 s slot), and an empty way gets 8:00: **keep** — without it, `+` on a daytime schedule drops trains at 02:00, and 0–1 trains have no daytime gap.
- `-` never removes the first or last train while others remain (under the neighbours fallback): **keep** — without it, `-` shrinks the service day's span instead of thinning the middle.
- Typing a number sets both ways to that count (and `0` then a number resets to evenly spaced): **keep** — without it, there is no way to equalize mismatched directions or return to even spacing.
- `added` is not saved across reloads (after reload, `-` falls back to the neighbours rule): **keep** — avoids save-format bloat for transient stepping history.

2. edit time ok
`DailySchedule::set_counts` touches only one line's own lists (at most `MAX_DAILY_DEPS = 1440` in [daily.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/daily.rs#L13)); `periodsOf` ([stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L242)) already calls `line_daily_deps` for weekdays and weekends and can read `d[4 + d[3]]` from the same array; `TrainTable` does less work per edit by not refitting zoom.

3. derived state: none
`is_even` is computed on demand in `set_counts`, not stored; `added` is primary history (stale entries whose train moved or was removed are skipped lazily, and `set_counts` clears `added` on re-space/empty); `chosen` in [TrainTable.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainTable.tsx#L518) is already the single owner of zoom per `lineKey`.

4. visible: as asked
Matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L754-L756); unasked extras ("Space evenly" button, direction hover on "11 and 10", "Same as weekdays" confirm) are explicitly deferred in [T-7587-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7587-plan.md#L125-L130). The tooltip change in [en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L2133) removes the now-false "spaced evenly" claim, and the rule change is already flagged as an ack for Anita at landing.

5. limits: ok
No fixed speed or memory stop rules, no removed penalties or loosened refusals, and no track rule rows added or rewritten.

6. gaps: five fixes needed in the plan before launch (three in the `+`/`-` and `is_even` rules, two small wiring gaps):
- **`is_even` breaks on midnight wrap-around (breaks "evenly spaced stays evenly spaced"):** In [daily.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/daily.rs#L237-L240), `DailySchedule::spaced` shifts `run0` by `off` mod 86400 and then `normalize` sorts `run1`. Whenever `run0.last() + off >= 86400` — which happens for *every* evenly spaced day with `n >= 37` (24 h spacing, `off >= 600` s), and for `n >= 17` with trip > 1 h or `n >= 3` with trip > 2 h — `run1` wraps past midnight and is a **cyclic rotation** of `(run0 + off) % 86400`. `is_even` must check `run1` as a cyclic shift of `run0` mod 86400 (and the Rust tests should cover a wrapping case such as `n = 40`).
- **Pressing `+` from a custom day can accidentally match `is_even` (breaks "`+` five times then `-` five times returns what they had"):** Example: a player removes `14:00` (both ways) from `spaced(3)` leaving `[06:00, 22:00]`, or has `[06:00, 10:00, 14:00, 22:00]`. Pressing `+` once adds `14:00` (or `18:00`), landing on `spaced(3)` (or `spaced(5)`). If `is_even` only reads the lists, the next `-` (or `+`) sees `is_even == true` and overwrites the day with `spaced(2)` (`[08:00, 17:00]`) or `spaced(4)`, destroying their custom times. Fix: `is_even` for a kind of day must also require `added` for that kind of day to have no entries still in the lists, and setting count to `0` or re-spacing must clear `added` for that kind of day.
- **`add_one` stalls when all interior gaps are `< 30 s`:** The plan restricts the night gap to `len == 1`. If a way has e.g. two trains at `08:00:00` and `08:00:15` (valid on the 15 s grid), the only interior gap is 15 s and its 15 s-grid midpoint is already occupied, so `add_one` cannot add a train. Fix: fall back to the night gap whenever no gap between first and last has a free 15 s slot (and to any free 15 s / 1 s slot if even the night gap is full).
- **`ExactControls` needs `st.oneWay`:** [SchedulePanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/SchedulePanel.tsx#L269-L298) (`ExactControls`, called at line 326) does not currently receive `st` or `oneWay`. Pass `oneWay={st.oneWay}` from `LineBody` so a one-way loop (`run1.length === 0`) formats as one number via `dailyCount`, opens the typed box with that number instead of empty, and checks "nothing changed" on run 0 alone.
- **`set_daily_weekend_same` (`added` cleanup):** [wasm/schedule.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/schedule.rs#L702-L713) is not listed in Changes/Production files; when `same = true` drops `weekend`, it should also clear `added[WEEKEND]` (and when `same = false` copies `deps` to `weekend`, copy `added[WEEKDAYS]` to `added[WEEKEND]` or clear it).
- All other readers/callers (`set_line_daily_count`, `setDailyCount`, `DailySchedule` literals, `ClockLine.daily`), existing files (`artifacts/trainworld/scratch/exactmode/{exact.save,lib.js,s3.js,s5.js,07_dragged.png}`), changelog area `scheduling` ([changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L58)), worker allowlist rules ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L280-L306)), and testing budget match master.

## Goals

T-7587 has no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L754).
goals: none further away

CHECK: PASS WITH FIXES
