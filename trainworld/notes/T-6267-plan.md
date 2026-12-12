# T-6267 plan: STOP. Service edits use the row functions only

Written against master 3fab14956 from the Fable survey (artifacts/trainworld/claude-reviews/refactor-survey-2026-12-12.md #4). Paths are under `trainworld/`. Nothing here was run. **Not ready to build:** the survey's first open point fails. What blocks it, and the split that would unblock it, follow.

## The survey's claims, checked
- app/src/game/world.ts:266-733 holds the three-level set (`trainsShown` :269 to `headwayOfTrains` :719) and :745-976 the row versions: right.
- The fallbacks: 13 `if (!...rows) return <three-level>` at :747, :755, :802, :807, :840, :849, :860, :866, :873, :884, :905, :916, :964, plus `restRowTphShown` :937 and a ternary at :976 (`typeRowWeekendHeadway`, missed): 15 sites.
- "Nothing outside world.ts calls the three-level set": **wrong.** game/guide.ts:14, :143 takes `trainsShown` as a default argument; game/lineRunning.ts:11, :22 reads `restShown`. (schedule.tsx's `restHeadwayStep`, `setWeekendShareAll`, `nextHeadway`, `autoTrainsFor` and LineInspector's `stepLineCars`, `noteHeadwayLimits` are shared helpers that stay.)
- workers/clockQueries.ts:53 and game/bridge.ts:326 branch on `periods > 3`: right.
- sim/src/track/wasm/schedule.rs:320-359 index rows by `ROW_PLACES[net.rows(l) - ROWS_MIN]`: right; on three rows that is `[0, 1, 2]` (track/params.rs:691), the same three `unplace` keeps (:776-778).

## Open point 1: where `LineStats.rows` is unset on a 3-row line. FAILS
- It is unset on **every** 3-row line, by design: `periodsOf` returns `rows: undefined` for `periods <= 3` (workers/stateRowsParts.ts:240); game/types.ts:381 documents `rows` as "a line of four or five rows"; workers/clockSnapshot.ts:572 copies it only when present.
- Games start at 3 rows (`rows_default: ROWS_MIN`, sim/src/track/net/store.rs:169). So the three-level set is the live path for nearly every line, not a redundant one. The row functions have never run on a 3-row line.

## Open point 2: `rowWeekend` against `weekendShare`/`weekendCounts` on 3 rows. HOLDS
- `line_row_weekend_in` (schedule.rs:21-32) on three rows returns the same 8 numbers as `line_weekend_in` (:12-19): share, set-by-hand, three counts, three headways (`places` keeps the first three, params.rs:772).
- The TS readers agree: `weekendShown` (world.ts:319-322) and `rowWeekendShown` (:887-889) slice the same positions.

## What blocks it
Routing 3-row lines through the row functions first needs `rows` on every line (drop the early return at stateRowsParts.ts:240). That is not a pure refactor:
- **Panel figures can change.** `line_rows` (schedule.rs:443-470) gives each row the longest round trip, most trains and delay, and fewest trains an hour over every slot the row covers (`row_slots`, sim/src/track/net/service.rs:146-156). `lines_info` reads one slot per row (`ROW_SLOT`, params.rs:652; `line_trains_now`, snapshot.rs:524-536). In a game where any line has 4 or 5 rows, `period_slot` splits high into slots 0-2, so a 3-row line's high row would show the worst of three slots instead of the morning's. In a 3-row-only game they agree.
- **Undo history:** `set_line_row_trains` always sends `Op::Batch([main, Op::Extra])` (schedule.rs:343), where `set_train_counts` on three rows sends the main op alone (`high_rows` returns it unchanged, :66). Each count edit would carry an extra no-op `Extra`.
- **Edit time:** `line_rows`, `line_row_trains` and `line_row_headways` would run for every line on each lines read, where today they run for 4- and 5-row lines only (weekends are already batched, workers/clockPost.ts:424).

## The decision it needs
Whether a 3-row line's panel may show the row's worst slot, as 4- and 5-row lines already do (one readout rule for all lines), in games that mix row counts. It is a capacity readout a player reasons about, so it goes to her as an ack, or the orchestrator files it under "Decided, then acknowledged".

## If she says yes: two landings
1. **T-6267a "Every line sends its rows"** (about 60 min, App logic plus one boot-smoke): `periodsOf` returns rows for every line; `LineStats.rows` becomes required; `bridge.ts:326`, `clockQueries.ts:53`, `fleetOf` (world.ts:735) and lineRunning.ts:21 lose their 4-5 test. Check on her real NYC save that every panel figure matches master (3 rows only), then one mixed game showing the change.
2. **T-6267b "Service edits use the row functions only"** (75-90 min, {after:T-6267a}): delete world.ts:266-733 but the shared helpers (`weekendCount`, `weekendHeadwayAt`, `restHeadwayStep`, `nextHeadway`, `headwayFloor`, `autoTrainsFor`, `headwayFromMinutes`, `setWeekendShareAll`, `trainStep`, `refusedForCash`, `noteAnswer`, `folded`, the cash checks, `stepLineCars`, `noteHeadwayLimits`), the 15 fallbacks, guide.ts and lineRunning.ts moved to `rowTrainsShown`/`rowWeekendShown`. Its done test: one game run on a 3-row line stepping trains, headway and weekend count, each landing in the save.

## What the player will see (if built as split)
1: on a 3-row line in a game that mixes row counts, the row figures show the row's worst slot. 2: nothing.

## Production files (if unblocked)
- 1: app/src/workers/stateRowsParts.ts#periodsOf; app/src/game/types.ts#LineStats; app/src/workers/clockSnapshot.ts (the rows copy at :572); app/src/game/bridge.ts#buildScheduleRows; app/src/workers/clockQueries.ts#lineHeld; app/src/game/world.ts#fleetOf; app/src/game/lineRunning.ts#trainsNowAt
- 2: app/src/game/world.ts#* ; app/src/game/guide.ts#guideSteps; app/src/game/lineRunning.ts#trainsNowAt

## Estimate and builder
- As filed: about 15 min to stop (this file). Split: 60 + 75-90 min.
- Builder (when unblocked): Neon (gemini-4-neon-medium) until 04:02, Astra after; the orchestrator picks.

VERDICT: stop
edit time: would add three WASM reads per 3-row line per lines read
derived state: none today; split 1 removes the 3-versus-rows fork
visible: as filed, nothing; split 1 changes 3-row panels in mixed-row games
gaps: open point 1 fails; guide.ts and lineRunning.ts are callers the survey missed; needs the readout decision before any landing
