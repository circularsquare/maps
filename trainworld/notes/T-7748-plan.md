# T-7748 plan

**Call made mid-build, 12-28 19:04 (orchestrator, to t7748):** Opus reviewed the diff: VERDICT FIX 1 to 5, C:\Users\anita\projects\maps\artifacts\trainworld\review\t7748-T-7748-code-written-20261228190112160549-opus.md. All five are right, take them. The plan change in 2 is approved: once a click is made it is sent. After the wait only gameStamp() decides whether the edit goes, with the line captured at the click; this.line and hoverSeq only decide whether the marker and tag may be touched. That and 1 are the same rule train stop clicks follow: pass the line click's promise to carrying, so later clicks and undo wait behind it. Look whether the other branches of clickNow drop a promise the same way, and name any in the report. For 4 use the planner's own condition in one shared place, and add the loop case to the Rust test you extended. Then everything left: that test and check, test --full once, WASM, typecheck, the app tests, one game run (hover and click agree across a wide road; click, then Ctrl+Z at once takes back that click; one picture in artifacts/trainworld/scratch/t7748/), gates. A world run holds 5 cores, so builds queue. If you disagree with a finding, say why with the code. Report with Fate: done.

**Call made mid-build, 12-28 19:12 (orchestrator, answering t7748's question 1):** Neither: (C), and the T-7544 test stays exactly as it is. The half-way stop is the game's, not the player's, and the player's act comes first. The rule: a stop the player placed never goes away by adding another. The automatic half-way stop is kept (made a placed one where plan_by drew it, HandAt::Exact) when the new stop is farther than HAND_GAP_M from it along the road; when the new stop is within that gap, the new stop takes its place: don't push the half-way stop then, and leave it out of 'before'. So finding 4's case (a stop added anywhere else makes it vanish) is fixed, and clicking a station 40 m from it isn't refused. One condition in try_put_bus_stop, so hover and click agree by themselves. Put both cases in the Rust test you extended, and say it in the docs sentence: adding a stop never removes one you placed; the automatic half-way stop gives way to a stop placed within 50 m of it. Then go on. Question: "Existing test bus_tests::a_manual_loop_passing_its_closing_station_again_keeps_the_stop_there (T-7544, bus_tests.rs:2368) fails in test --full. Its loop [4000,80 -> 5500,80 -> 5500,-100 -> 2500,-100 -> 2500,80 -> 4000,80] has its automatic half-way stop at (4000,-100), only 40 m from station near at (4040,-100). After set_bus_hand, the test immediately calls set_bus_stop(4040,-100,true) and asserts on_far_pass == [near]. On master, pushing half-way with HandAt::Near snapped it to near (replacing the unplaced plain half-way stop with near). Under our new rule (every existing stop stays, includi"

**Call made mid-build, 12-28 20:14 (orchestrator, answering t7748's question 2):** (A). My 'Exact' was too broad: Exact means the player's Ctrl+click, never a station's, and nobody clicked this stop. So the promoted half-way stop is stored as Near, like any stop on the street, and a station built beside it later can take it; only where a station is already in reach, and Near would pull the stop away from where it was drawn, store Exact so it doesn't jump. Say that in one comment line where it is decided. bus_tests.rs:2149 stays as it is. Then finish: full checks, the picture, Fate: done. Question: "Close check flagged storing HandAt::Near instead of HandAt::Exact for a promoted loop half-way stop when no station is nearby. When I stored HandAt::Exact unconditionally, existing test bus_tests::an_older_saves_bus_stops_are_stored_at_the_stations_they_are_at (bus_tests.rs:2149) failed: it places one stop at (800,0) on a loop (promoting the half-way stop at (1000,20)), saves/reloads at HAND_STATIONS_LEVEL-1, and asserts hand.iter().all(|h| h.at == HandAt::Near). Options: (A) Keep HandAt::Near when no station is in reach (matching master so a later station can join it, and leaving bus_tests.rs"

**Read notes/T-7748-check2.md with this plan (12-28).** Its corrections win over the text below: `askSim.ts` comes from T-7763 and is only imported, it has no `clear()`, and `busStops.ts` guards its answers with `gameStamp()` and the line. Start after T-7763 and T-8002 are on master.

**From the check (12-28, notes/T-7748-check.md, PASS WITH FIXES). These count over the text below:**
- The page also asks in two more places: while the route's first stop is taken out, within STATION_REACH_M + HAND_GAP_M (250 m) of the route's start; and for a click that isn't exact, near any station within HAND_STATION_REACH_M + NEAR_PASS_M (145 m). The sim exports these sums; the page holds no metres of its own.
- `checks/t5495-clock-msg-table.mjs` names the "preview" questions and needs `busStopTry` too.
- The typecheck is `npx --prefix trainworld/app tsc --noEmit`; the orchestrator runs it for a Gemini builder.
- The game run uses a scene of docs/test-scenes.md with a divided road. If the case doesn't show in two runs, stop and report the shape you need.
- Starts after T-7763 is on master (it makes askSim.ts).

**Little is left, but a player can still meet it. Keep it at P3, after T-7763, in the small form below.** If places are short, closing it costs players little: "Too close to another stop" shows up in a few spots where the click would work.

- **T-7866 changed nothing here.** It is about routing cost and local streets (ARCHIVE.md:264, notes/T-7866.md).
- **T-8112 matters more** (fd2108f37, landed today). One click now makes a stop on every pass of the route within 25 m (`NEAR_PASS_M`). Wider road pairs are what's left.
- **T-7763 isn't being built yet, as far as git shows.** There is no `tw/t7763` branch and no such tree, and notes/handoff.md:21 has it waiting for maglev. So the helper doesn't exist yet, and section 2 says which file it should be.
- **Differs from the task text:** the hover asks only near another stop or at a station. Elsewhere the page already knows the answer.

All of this is from reading master at ca574ed2d. I ran no game, build or test.

## 1. What a player can still see

| # | Where | Hover | Click in the sim |
|---|---|---|---|
| 1 | The route goes out on one road and back on another 25 to 50 m away | "Too close to another stop" across from a stop (30 m apart: 40 m each way) | Would take it: far apart along the road |
| 2 | Around a street corner, e.g. 25 m before it and 25 to 35 m after | Same | Would take it |
| 3 | Route stretches not on roads, 42 to 50 m from a stop | Same | Would take it (road metres count 1.2 there) |
| 4 | The route's start, after its stop was taken out | Marker at the pointer, up to 50 m off | The stop goes back to the start itself |
| 5 | Two passes under 25 m apart on a curve, with a stop just ahead on the other pass | "Click to add a stop" | Can drop that other stop without saying so |

- Case 1 is the one that matters: it is T-8112's complaint, on wider roads.
- Case 5 is rare. `hand_stops` walks in road order and keeps the earlier of two stops under 50 m apart, so a new stop just before an old one replaces it.
- **So don't just switch the page to road metres.** Today's straight-line test is stricter than the sim's, which mostly hides case 5. Loosening it on the page alone would let clicks remove stops.

## 2. Model
**Invariant: one function in the sim says whether a stop can go here and where it lands. The hover asks it, and the click runs it.**

- **Rule in that function:** afterwards the stop is at the clicked place, and every stop that was there still is. Otherwise nothing changes.
- **Sim:** split `bus_stop_edit`. Its "put on" half becomes a read-only function giving the new line data, a verdict and the landing point. The edit runs that data; the new read `TrackApi::bus_stop_try` returns `[verdict, x, y]`. Verdicts: goes, already this station's stop, too close.
- **"Before" for a loop with no placed stops** counts its half-way stop as placed, as the edit does now (T-3123).
- **Page:** `pickOnRoute` keeps what only the page knows: the pointer's place on the route, the snap to a station or another line's stop, and the names. Its two refusals go.
- **When it asks:** the pick is a station's, or a stop (or the removed start) is within 75 m in a straight line. 75 is `HAND_GAP_M` + `NEAR_PASS_M`, exported from the sim. Road distance is never shorter than straight distance, so a plain pick further out can't be refused for the gap.
- **While it waits:** the marker and tag stay as they were. A click waits for its answer. An empty answer does nothing.
- **When refused:** the same tags as today, on hover, click and tap.

**The helper: `app/src/map/askSim.ts` (new, made by T-7763).**
- T-7763's plan puts its "small store of lists" inside `toolDelete.ts` (its section 6, step 4). **Please ask its builder to put the store in this file, with the question passed in.** It then does: ask once per key and `clickWorld().version`, one question in flight with the newest next, keep an answer only if the version is unchanged, let a click wait, drop everything with the tool.
- T-7748 imports it, with line, point and kind of stop as the key.
- If T-7763 lands with the store still in `toolDelete.ts`, step 1 here moves it out. No second store either way.

**Why nothing simpler works**
- Page measures along the road: opens case 5, unless `near_passes` is copied to the page too.
- A list per line, as T-7763 has per piece: a click can make several stops, so the free stretches would need a second version of `hand_stops`.
- Asking at every point: no 75 m limit needed, but the marker would lag along the whole route while the sim is busy.

**Track rules:** 0 rows added, 0 removed. R36 (a preview is a dry run of the real edit) already says this.

## 3. Readers and owners

| Thing | Readers on master | Owner after |
|---|---|---|
| 50 m gap | sim `bus.rs:113, 998`, `wasm/bus.rs:231`; page `busStopPick.ts:11, 86` | sim only |
| `pickOnRoute` | `busStops.ts:255`, `busStops.test.ts` | page, snap and names only |
| `BlockedHit` | `busStops.ts` `pick`, `hover`, `click` | made from the sim's verdict |
| `bus_stop_edit` | `set_bus_stop`, `set_bus_stop_exact`, `set_bus_stop_at` | itself, through the shared function |
| `busHandStop` edit | `clockEdits.ts:390`, `editTraits.ts:111`, `world.ts:56`, `buildSound.ts:33`, `BusInspector.tsx:593` (takes a stop out) | unchanged |
| `HAND_STATION_REACH_M` (120 m) | `busStopPick.ts:56, 57, 79`; `bus.rs:915` | sim, already exported |

The 120 m is also straight on the page and along the road in the sim. That does no harm: the page sends the station and its point on the route, so the sim doesn't choose again.

## Deletes
- `HAND_GAP_M` and both refusals in `busStopPick.ts`.
- The "put on" half inside `bus_stop_edit`, moved into the shared function.
- The refusal cases in `busStops.test.ts` that the sim's test now holds.
- No save change, so nothing to convert.

## 4. What the player will see
On a Manual bus line whose two directions run on roads 25 to 50 m apart, you can put a stop right across from another. The same goes for just around a corner. After taking out the first stop, the marker near the start sits at the start, where the stop will go. Adding a stop never removes another. While the game is busy, the marker can take a moment to update close to other stops. No new strings.

## 5. Not asked for
Nothing.

## 6. Stops and waypoints
- **Train stops need nothing:** their hover already comes from the click's dry run (T-6966, `wasm/click_path.rs`, R36).
- **Waypoints need nothing:** they are on train lines and use the same dry run. A Manual bus line has only placed stops.
- **They stay different because** a train stop is a station, while a bus stop can be anywhere on the route. So only the bus needs the 75 m limit.

## 7. Edit time and derived state
- **Edits:** no new work per edit, and nothing added to the state sent to the page.
- **Per question:** one line's route. `passes` loops over all stations with a quick box test, so build `served_stations` and `HandRoute` once and run `hand_stops` on it twice (before and after), not `plan_route` twice.
- **Worker order:** the question joins the "preview" class in `clockFollowUpOrder.ts`, so it goes ahead of an edit's follow-up.
- **Derived state:** only the helper's answers, dropped when the version changes.

## 8. Steps
1. Check where T-7763 left the store. Move it to `askSim.ts` only if needed.
2. Sim: shared function, `bus_stop_try`, export of the 75 m. Bus tests pass before going on.
3. Worker: one question, `busStopTry`.
4. Page: remove the refusals; `hover` and `click` use the helper.
5. Docs: in both files the 50 m is along the road, and adding a stop never removes one.
6. One changelog item: stops across from each other on wide roads.

**Overlaps:** tw/t7999 changes `app_tables.rs`, `trackSpecs.ts` and `protocolEdits.ts`; tw/stack19 changes `clockQueries.ts` and `protocolEdits.ts`. T-7763 already waits for T-7999, so this does too.

## Production files
- `trainworld/sim/src/track/wasm/bus.rs#bus_stop_edit#bus_stop_try` (second new)
- `trainworld/sim/src/track/bus.rs#hand_stops#HandRoute` (visibility, and the 75 m constant, new)
- `trainworld/sim/src/app_tables.rs#render_ts`, and `trainworld/app/src/game/trackSpecs.ts`, which it writes
- `trainworld/sim/src/track/wasm/loop_tests.rs#stops_by_hand_on_a_route_that_loops_back_serve_the_way_out_both_ways`
- `trainworld/app/src/workers/protocolEdits.ts`, `trainworld/app/src/workers/clockQueries.ts`, `trainworld/app/src/workers/clockFollowUpOrder.ts` (one entry each)
- `trainworld/app/src/map/busStopPick.ts#pickOnRoute`
- `trainworld/app/src/map/busStops.ts#pick#hover#click`
- `trainworld/app/src/map/busStops.test.ts`
- `trainworld/app/src/map/askSim.ts` (from T-7763)
- `trainworld/checks/t5495-clock-msg-table.mjs`
- `trainworld/docs/ui-building.md`, `trainworld/docs/track-and-service.md` ("Stops by hand")


## 10. Tests and done
- **Rust, extending the loop test above (no new test):** a route out and back on roads 40 m apart.
  - A stop across from another: the read says it goes, and the edit adds exactly one. Master's edit should add it too.
  - A new stop 30 m before an old one: refused, and the stops stay as they were. By reading, master replaces the old one.
  - After the first stop is taken out: the read's landing point is the start, and the edit puts the stop there.
  - In every case the read and the edit agree.
- **App (`busStops.test.ts`):** a pick 40 m from a stop is no longer refused by the page. The snap and name cases stay.
- If an existing test expects a new stop to replace an old one, stop and ask.
- **Commands:** `agent_cargo.py test`, `agent_cargo.py wasm`, `checks/ts-test.mjs`, `checks/t5495-clock-msg-table.mjs`, `checks/typecheck.mjs`. The allowlist refuses the typecheck for Gemini, so the orchestrator runs it.
- **One game run** (`play.mjs`): a Manual line on a divided road, hover and click across from a stop, one screenshot.
- **Goals:** none less true. Track 4 and 9 list refusals for track and stations, not bus stops, and the wording is today's.

**Estimate:** about 90 minutes, one landing. T-7762, the closest in shape (sim read, worker question, page), took 123 with a context reset; here the helper already exists. If it runs over, land steps 2 and 3 first. **Builder:** Gemini Neon.

VERDICT: simplest that fixes it. Simpler still is closing the task and leaving cases 1 to 5.

### Critical Files for Implementation
- C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/bus.rs
- C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs
- C:/Users/anita/projects/maps/trainworld/app/src/map/busStopPick.ts
- C:/Users/anita/projects/maps/trainworld/app/src/map/busStops.ts
- C:/Users/anita/projects/maps/trainworld/app/src/map/toolDelete.ts (where T-7763's store would be if it isn't in `askSim.ts`)
