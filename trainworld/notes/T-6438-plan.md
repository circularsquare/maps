# T-6438 plan: moving an exact stop across a big station waits behind a whole station of dry clicks

Read-only planner, 12-13, against master 768f90983. Nothing was run. Paths are under `trainworld/` unless they say
otherwise. Her words: artifacts/trainworld/scratch/orchestrator/her-words-orch15.md items 9 and 10. Save:
artifacts/trainworld/scratch/orchestrator/fetched/niigata-day-26.save (39 KB, loads in seconds).

## Cause, from code (to be confirmed by step 1)
- Hovering a platform circle on an exact line asks `platformReach` for the whole station
  (app/src/map/stopMarkers.ts#askPlatReach). The worker's `platforms.rs#platform_reach` then runs
  `can_platform_stop`, a full dry `platform_stop`, for **every unlit button** of the station: `plan_click`, then
  `commit_order` (a whole-line route, `run_line_turnbacks_kind` laying automatic crossovers, and for a button the line
  can't reach, `plan_crossovers_for_edit_inner`, the crossover planner). Exact through stations on a bundle show both
  sides (`platform_sides_for`), so a 14-track station is 28 buttons, about 27 dry clicks. A 2-track station is 3.
- It runs on the worker's one queue (clock.worker.ts#enqueue). The stamp includes the edit count
  (`syncPlatReach`), so it is asked again on the first pointer move after every edit. So:
  - a click made while the hover's read runs waits for all of it (the edit's `behind: question platformReach` lap);
  - after a click, the re-ask is posted during the apply and runs before the click's rows task (`rowsSoon` goes a
    task later), so the moved stop shows up only after the whole station has been dry-clicked again.
  `platformReach` is in `STOP_READS` (clockClient.ts), so it is not held while a stop edit is out.
- This breaks the rule docs/architecture.md already states for pointer reads ("an edit waits behind at most one of
  them"; anything answered again and again stays small "or split so edits can come between its parts"): one read here
  is 2n dry edits.
- Her guess (bundles, automatic crossovers) is the second factor: each dry click to a far platform may lay crossovers
  across the bundle, so one dry click grows too. Step 1 tells the two apart.
- T-6320's and T-6399's leads don't apply: an exact line skips `order_table.rs#quickest_runs` (returns None for
  `d.exact`), so there is no hop table and no re-order on this path.

## Simplest model and invariant
**Invariant: one worker message from a pointer read costs at most one dry stop click, whatever the station's size.
`platformReach` answers one platform button; the page asks the hovered button first, then the station's other
buttons one read at a time.**
- A click or a rows task then waits behind at most one dry click, as at a 2-platform station.
- Why nothing simpler:
  - Caching reach longer: any edit can change any button's answer (routes, crossovers); the edit stamp is already the
    right key.
  - Taking `platformReach` out of `STOP_READS`: fixes only the rows waiting after a click, not a click made while a
    hover's read runs, nor the next click.
  - A cheaper dry click: still times 2n. If step 1 shows one dry click is itself the wait, that is its own task.
  - Only the hovered button, no walk over the others: simpler and less work, but other circles stop greying on hover.
    That is visible, so it is a question ("Not asked for").
- Nothing is stored and repaired: reach stays derived per button, keyed by the same stamp.

## One landing (about 60 min, Astra)
1. **Measure first, on the unedited tree (= master), about 10-15 min.** Scratch probe under
   artifacts/trainworld/scratch/<tree>/, `play.mjs start` the Niigata save on the tree's Vite. Find the exact line
   through the 14-platform station and the line at the 2-platform station. Three times each, both stations:
   (a) the time of one `platformReach` read for the station, asked as stopMarkers asks it;
   (b) a `platformStop` edit sent with no read before it (northernmost to southernmost platform, and back), reading
   the answer's `ms.apply`, `ms.queued` and `behind:` laps as edit_bench.mjs `splitOf` does, and the time to the
   line's path frame;
   (c) the player's path: `act.hover` the target circle, then `act.press` it at once; the same answer fields and frame.
   Write the table to notes/T-6438.md.
   **Stop rule:** if (b)'s apply at the big station is more than half of (c)'s wait there, stop and report the table:
   the click itself is the cost (crossovers across the bundle), and this fix won't reach the goal. File it as a
   separate task with a native split of `commit_order` on this save.
2. **sim/src/track/wasm/platforms.rs**
   - New `reach_row` (private, `impl TrackApi`): one button's `[side, place, why, from, to, moves]`, the body of
     today's loop in `platform_reach` (`can_platform_stop` when unlit, `move_target`).
   - New WASM export `platform_reach_at(line, station, side, place)`: finds that button among
     `station_platforms`' rows for the station (its `on`), returns its `reach_row`, or nothing if the station has no
     such button. A lit button answers Ok with no dry click, as today.
   - `platform_reach(line, station)` leaves the `#[wasm_bindgen]` block and becomes `#[cfg(test)] pub(crate)`: the
     same rows from `reach_row`. The tests that read it are unchanged.
   - Doc comment on `REACH_STRIDE`/`PlatReach` names `platform_reach_at`.
3. **app/src/workers/protocolEdits.ts#ToClock:** the `platformReach` query gains `side` and `place`.
   **app/src/workers/clockQueries.ts#QUERY_HANDLERS:** `platformReach` calls `platform_reach_at`.
4. **app/src/map/stopMarkers.ts**
   - `platReachAsked` is keyed by button (`id/side/place`), not by station.
   - `askPlatReach(id)` asks, through `pointerRead`, the hovered button if not yet asked, else the next un-asked
     button of `this.plats.get(id)` in list order. Its answer handler, when the stamp and line are unchanged and the
     pointer is still on that station (`hoverPlat.id`), calls `askPlatReach(id)` again. So the walk stops on leaving
     the station and starts over (hovered button first) after an edit.
   - `hover` and `clearPlats` keep `pointerRead.drop("map")`; the walk resumes from the in-flight answer.
5. **Docs:** docs/architecture.md, the pointer-reads paragraph: `platformReach` answers one platform button, the
   station's others asked one per read. docs/ui-building.md, the platform-button tag paragraph: `platform_reach_at`.
6. **Check after the change:** the same probe on the tree (`agent_cargo.py wasm` first), the same table beside step 1's.
   **Stop rule:** (c) at the big station not below step 1's figure: stop and report each read's ms and the
   `behind:` laps. Goal: (c) at the big station within about the small station's (c), same run. Report both.
7. Raw changelog item, the orchestrator's call: "Moving a stop between platforms at a big station shows up faster".

## Readers, from a search (one owner each)
| What | file:line | Owner |
|---|---|---|
| `platform_reach` (WASM today) | app clockQueries.ts:26; tests her_cases_tests.rs:32; runs_tests.rs:204, :640; cycle_price_tests.rs:146; exact_tests.rs:1989, :2003, :2203, :2616; plats_tests.rs:329, :387, :707 | platforms.rs `reach_row` |
| `REACH_STRIDE` | platforms.rs:14, :284; wasm.rs:536; her_cases_tests.rs:23, :32; runs_tests.rs:8, :205, :640; exact_tests.rs:1990, :2005, :2204, :2616; plats_tests.rs:329, :387, :708; stopMarkers.ts:536 (literal 6) | platforms.rs |
| `can_platform_stop` | platforms.rs:287 (into `reach_row`), :977; runs_tests.rs:143 | platforms.rs |
| `move_target` | platforms.rs:288 (into `reach_row`), :1052 `plan_click` | platforms.rs |
| `platformReach` query | protocolEdits.ts:584; clockQueries.ts:26; clockClient.ts:90 `STOP_READS`; stopMarkers.ts:534 | protocolEdits.ts |
| `platReach` / `platReachAsked` / stamp | stopMarkers.ts:240-242, :487-489, :495-500 `syncPlatReach`, :505-513 `platReachOf`/`platMoves`, :517-519 `platWhy`, :524-547 `askPlatReach`, :854, :1103, :1112, :1232, :1269 | stopMarkers.ts |
| `pointerRead` | oneRead.ts:62; stopMarkers.ts:490, :528, :1169; lineToolAhead.ts:25 | oneRead.ts (unchanged) |
| docs naming it | architecture.md:495-496; ui-building.md:1326-1327 | the docs |
No check or tool reads `platformReach` (grep of checks/ and tools/).

## Deletes
- `platform_reach(line, station)` leaves the WASM interface (test-only from then on).
- stopMarkers.ts: the per-station `platReachAsked` mark and the whole-station answer loop in `askPlatReach`.

## What the player will see
At a station with many platforms, a click on a platform circle right after hovering it moves the stop about as fast
as at a two-platform station, and the moved stop shows up without waiting for the station's other platforms to be
checked. The hovered circle's tag ("Move the stop to this platform", or why it can't) comes after that one platform's
check. The station's other unreachable circles still grey out, one after another as each is checked, where today
they all grey at once after the whole station. Small stations: no difference you'd notice.

## Not asked for
- Should a platform circle at a big station grey out only when you hover that circle, with the others greying as
  you reach them? The game would check one platform per hover in place of the whole station.
- Idea: show "checking" on circles not yet checked, so a circle that will grey isn't briefly clickable-looking.
  Today an unchecked circle already looks clickable until its answer comes. Worth it?

## Edit time
- Removes the 2n dry clicks from one worker message; per station and edit the total is still at most 2n, each its own
  task, and only while the pointer stays on that station (today: all 2n on the first hover).
- No whole-world scan added inside a loop over stops, pairs or lines: each read is one dry click plus
  `station_platforms` for one station. No cache skipped; no whole-save work per edit or preview added.
- `line_platforms` (all nodes, once per edit) is unchanged.

## Derived state
None new in the sim. The page's existing `platReach` map stays, under the same stamp (game, edit count, line);
only its "asked" mark moves from per station to per button, cleared with it in `syncPlatReach` and `clearPlats`.

## Trip figures
No change. Reach is a read; `platform_stop`, routing and the commit are untouched, so no route a line takes moves.

## Production files
- `trainworld/sim/src/track/wasm/platforms.rs#reach_row#platform_reach_at#platform_reach`
- `trainworld/app/src/workers/protocolEdits.ts#ToClock`
- `trainworld/app/src/workers/clockQueries.ts#QUERY_HANDLERS`
- `trainworld/app/src/map/stopMarkers.ts#askPlatReach#syncPlatReach#clearPlats`
- `trainworld/docs/architecture.md`, `trainworld/docs/ui-building.md`, `trainworld/notes/T-6438.md`
- Read only: wasm/crossovers.rs, wasm/turns.rs, app/src/workers/clock.worker.ts, clockClient.ts, oneRead.ts.

## Done command and tests
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`. No new Rust test: the existing reach tests
  (exact_tests.rs reach against click on every unlit platform; plats_tests.rs `t5195_...`, `t5237`, `t5280_...`;
  runs_tests.rs; her_cases_tests.rs) read `platform_reach`, now built on `reach_row`, so they cover the shared row.
  Stop rule: any of them changes its result: stop and ask.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`; `npm run check --prefix trainworld/app`.
- The step 1 / step 6 probe on the Niigata save: the game run, and how the speed is shown (master = step 1 on the
  unedited tree, same session).
- `node trainworld/checks/gates.mjs --change fix`.
- Budget row "Edit speed": the above plus 1 `edit_bench` NYC run on the new build, asked of the orchestrator (a
  Sonnet bench builder with `bench_hold.ps1`). Stop rule there: NYC stop rows above master's in that run.

## Estimate
From agent-tokens.jsonl and landings.jsonl: T-6417 (Astra, app logic, +36/-8, one game run) 30 min; T-6320 L1
(Astra, sim, +83/-14) 15 min; T-6426 (Astra, app, +82/-20) 6 min. This is about 30 lines of sim, 35 of app, plus two
probe runs on a small save and one WASM build: **about 60 min** (15 measuring, 20 code, 15 build and tests, 10 final
probe). Builder: Astra (codex_agent.py). If step 1's stop rule fires: about 20 min, and the rest is a new task.

VERDICT: simplest
