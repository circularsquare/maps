I couldn't save the plan file because Write is turned off in this session, so the plan is below. Nothing was run; everything comes from reading the code.

# T-5832 plan: one clear reason a busy terminal is near full, and the wait it adds (option A, no new limits)

## Simplest model
- **The sim already knows each line's single tightest spot.** `Capacity::line_limits` picks it for every row (`row_limits`, `sim/src/track/wasm/service.rs:591-604`). Its wait per train is already stored as `cap.delay[r][slot]`. The map dot's hover shows that same figure (`marker_rows`, `service.rs:819-827`).
- **The panel hides it until the line is over 100%.** Before that there is no red headway (`schedule.tsx:165`, `:186`) and no stepper hover (`:184`), and the panel never shows the spot's wait. The fix is to show what is already stored. Nothing new is summed, grouped, or matched by place.
- **The track's speed is lost today.** It gets folded into the occupancy (`capacity.rs:649`: `section_s + v_max/0.6`). The plan stores it once, where it is worked out: `Tag::Section { first, count, top_v }`. The alternative, working it back out of `occ` later, would be a second copy of the formula.
- **Invariant:** the line panel's tightest spot is the resource `line_limits` names for the current row, and its figures are that resource's map-dot row from `marker_rows`. So the panel and the dot can't disagree.

## What the player will see
Under the schedule table, every rail or tram line's panel always has two rows. "Tightest spot" names the place, for example "Merge near Fulton St". "Wait per train there" gives the wait, for example "1m37s". Hovering the place shows the dot's figures: "Merge at 88% of capacity" and "24/28 trains per hour". Capacity dots on double track (merge, shared and plain track) get one more hover line: "Up to 120 km/h on the track from here", or "on this track". The three dots at a busy terminal stay, because each one is a real limit. The panel is where the one reason shows.

## Changes
- **`capacity.rs` section builder (`:620-675`)**
  - Keep `v = profile::v_max(..)` as a local variable at `:649`.
  - Store the highest `v` among the section's owners in `Tag::Section`. Single track gets 0, since its occupancy is a time, not a speed.
  - Add `Capacity::top_speed(r)` (m/s, 0 for anything else).
  - Patterns that bind `{ first, count }` (`:144`) gain `..`.
- **`service.rs`**
  - `marker_rows` (`:819`) gets an 8th number per row: top speed in km/h.
  - `row_limits` (`:591`) also returns each row's chosen slot and resource.
  - `line_row_held` adds a tail: that resource's `marker_rows` row after the existing 14 numbers, so 22 numbers per row. `line_row_limits_rest` stays at 22 per row with a zero tail.
  - `line_held` (`:501`) calls `row_limits` with one slot per row. Its inline copy of that logic is deleted.
- **`app/src/workers/infoRows.ts`:** add `MARKER_STRIDE = 8`, `HELD_STRIDE = 22`, and `markerFields(m, k)` (rho, delayS, kind, tph, held, topKmh). This becomes the only parser of a marker row.
- **Worker plumbing:**
  - `clockMain.ts` `markerRows` (`:328`) uses `markerFields` and adds x and y.
  - `CapacityMarker` (`protocolState.ts:516`) and `WorldView.capacity` (`types.ts:510`) gain `topKmh`.
- **`capacityMarkers.ts`**
  - `capacityTip` adds the speed line for kinds 0, 7 and 12 when `topKmh > 0`.
  - `set()`'s change key (`:153`) includes `topKmh`.
- **`LineInspector.tsx`**
  - `rowsIn` uses `HELD_STRIDE`.
  - `limitsFrom` reads the tail into a new optional `Limit.spot` (`schedule.tsx:103`).
  - After `<Schedule>` (`:1052`), a new `<TightestSpot>` shows the two rows. It shows nothing when there is no limit.
  - Its hover is `capacityTip({...spot, delayS: 0})`; the wait already has its own row.
- **Docs:** `docs/ui-inspectors.md` (line panel rows), `docs/track-and-service.md` 6.2 (the speed line), and a merge paragraph on the wiki's line-capacity page (the 12-08 review found it skips merges).

## Deleted
- `line_held`'s inline copy of the limit numbers (`service.rs:514-527`).
- Hard-coded strides of 7 and 14, replaced by the named constants: `clockMain.ts:330`, `LineInspector.tsx:127`, `diamond_tests.rs:192`, `fleet_tests.rs:124`, `tram_tests.rs:356`, `checks/incremental-state-rows.mjs:164`.

## Readers (found by search) and owners
- **Section top speed.** Owner: `Tag::Section`. Readers: `top_speed`, then `marker_rows`.
- **Marker row, 7 numbers becoming 8.** Owner: `marker_rows`, plus `markerFields` in the app.
  - `clockMain.ts:328`, then `w.capacity` and `w.flatLoads`.
  - `capacityMarkers.ts:100`, `:150`, `:165`.
  - `TroubleList.tsx:113` and `trackHover.ts:113` (field reads only, unchanged).
  - `diamond_tests.rs:192`, `fleet_tests.rs:124`, `incremental-state-rows.mjs:164`.
  - `edit_bench.rs:34` prints it. If it compares against a stored text baseline, that baseline needs refreshing (a guess).
  - `stroke_tests.rs:79` compares lengths between its own runs, and `edit_fuzz.rs:498` ignores the output. Both are fine.
- **`line_held` layout, 14 numbers per row becoming 22 (the first 14 don't move).** Owner: `row_limits`.
  - `LineInspector.tsx:127-151`, then `SchedulePanel.tsx:317` and `:320`.
  - `capLoad.ts:19` uses fixed offsets 24+5·lev and 39+lev, which don't move. `capLoad.test.ts` builds its own answers.
  - `t2935-held-count.mjs:33` and `fleet_tests.rs:89-129` use offsets that don't move.
  - `tram_tests.rs:356` needs the new stride.
  - `bus_tests.rs:966` expects all zeros. Bus lines have no limit, so their tail stays zero.
- **Possible disagreement, to check but not fix here.** The "X is full" alert uses `bottlenecks`, the fullest spot (`service.rs:558`). The tightest-spot row uses `line_limits`, the fewest trains per hour. With mixed lines these could name different places. The unit test asserts they match once the line is held; if they don't, report it and file a task.

## Edit time and derived state
- **Edit time ok.** Nothing new runs per edit, per stop or per pointer move.
  - The section builder keeps a maximum of a value it already computes.
  - `marker_rows` reads a stored field.
  - The tail is one extra row per schedule row, and only while a line panel is open.
- **Derived state: none.** `top_v` is built and rebuilt together with its section, exactly as `occ` is.

## Done command and fixture
- **Commands:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (standard suite; no rates, routes or capacity move), then `agent_cargo.py wasm`.
  - `npm run check --prefix app`.
  - `node trainworld/checks/gates.mjs --change feature`.
- **One unit test on the `y_junction()` scene** (lines M and B both end at Trunk and merge at the junction). Raise both lines' trains until the merge limits them, then assert:
  - the `line_row_held` tail equals that resource's `markers_in` row;
  - the speed matches the top speed there, within 1 km/h;
  - the "full" alert and the tightest spot name the same place once the line is held.
- **One game run** (`play.mjs`) on `T-007-real-nyc.save` at rush. Open the 6's panel and read both new rows, hover its merge dot and read the speed line, and save one screenshot to `artifacts/trainworld/`. If it doesn't reproduce in 2 runs, stop and report the shape you need.
- Orchestrator: confirm play.mjs, agent_cargo and the typecheck with `tools/worker_allowlist.py`.

## Files, budget, size
- **Production files:**
  - Sim: `sim/src/track/capacity.rs`, `sim/src/track/wasm/service.rs`.
  - App: `app/src/workers/{infoRows,clockMain,protocolState}.ts`, `app/src/game/types.ts`, `app/src/map/capacityMarkers.ts`, `app/src/ui/inspector/{LineInspector,schedule}.tsx`, `app/src/i18n/messages/en.json`.
  - Tests: `diamond_tests.rs`, `tests/fleet_tests.rs`, `tram_tests.rs`, `checks/incremental-state-rows.mjs`.
  - Docs: `docs/ui-inspectors.md`, `docs/track-and-service.md`, the wiki line-capacity page.
- **Budget row:** App logic (typecheck and 1 game run), plus the Rust suite that every sim/ change runs. No benchmarks. No NYC figure diff, since no trip figures move.
- **Estimate:** one Opus worker, about 70 minutes. The nearest finished task, T-5823 (+139/-69 lines), took about 33 minutes. Finished Opus timetables workers ran 40-120 minutes. That is under 150, so no split. I didn't run `agent_tokens.py stats` (read-only session), so please confirm the estimate with it.
- **Changelog:** one item, area timetables: "The line panel names the line's tightest spot and the wait per train there."

## Player text (new, for the Neon pass)
- `lineInspector.tightest`: "Tightest spot". Its value reuses the existing place wording: "Merge near Fulton St", "Turning at Bowling Green".
- `lineInspector.tightestWait`: "Wait per train there". Its value is a duration, such as "1m37s".
- `capacityMarkers.topSpeed`: `{merge, select, true {Up to {speed} on the track from here} other {Up to {speed} on this track}}`, for example "Up to 120 km/h on the track from here".
- Reused unchanged in the new hover: "Merge at 88% of capacity", "24/28 trains per hour".

Not in this plan: folding a terminal's three dots into one. Each dot is a real limit of its own, and her pick (option A) was to explain them better. The panel's single named spot gives her "one clear reason". If the dots still feel like three warnings once she plays it, that becomes a follow-up. I took that default rather than asking her.

Plan: PASS
VERDICT: simplest (stores the speed once and shows the limit the sim already picks; on the edge: the "full" alert and the tightest spot use two different pickers, checked in the test, not merged here)
edit time ok
derived state: none
visible: the speed line also shows on plain and shared double-track dots, not only on merges (one rule for every double-track section)
gaps: whether `bottlenecks` and `line_limits` can name different spots; edit_bench's text baseline may need refreshing; worker_allowlist confirmation
