Write is turned off in this session, so I couldn't save the plan to the plan file or to `notes/T-5875-plan.md`. The full plan is below for the orchestrator to save as `trainworld/notes/T-5875-plan.md`. Nothing was run or edited.

---

# T-5875 plan: hover marker and stand-in swap from the click's dry run

Read-only round (Opus, 2026-12-09), written against master cf64e4926.

**T-5685 has not landed.** Master has no `price_runs` or `best_runs`. Its plan is notes/T-5685-plan.md rev 2, waiting on her ask a-2026-12-09-5. This plan assumes T-5685 lands as planned and names each place it changes. The worker re-greps every line number once T-5685 is in.

Paths are under `trainworld/sim/src/track/` unless they start with `app/` or `docs/`.

## Context

- **Task:** stage 2 of T-5681's design (artifacts/trainworld/review/t5681-design-2026-12-08.md). Goal: the marker under the pointer and the stand-in swap preview show exactly what the click does.
- **Today the hover copies three clicks by hand:**
  - `insert_path` (wasm/lines.rs:390-394) is `best_insert` plus `drawn_edges_memo`. T-5685 makes it the `best_runs` winner, pass 1 only.
  - `take_path` (:416-435) is `plan_removal_ops` plus `drawn_edges_memo`. That routes the return again with the old hop search (`back_run_memo`, route_search.rs:170).
  - `stand_in_path` (wasm/standin.rs:39-53) routes a swap with `edited_stops_memo` (the old router). `swap_stop` commits through `commit_line` and `route_existing`.
- **The copies drift** as soon as the commit does more than route:
  - turnback crossovers laid at a new end;
  - the crossover planner after OneTrackStop or NoWayBack (T-5685's plan, finding 6, hands both cases to this task);
  - non-default settings: auto crossovers off, turnbacks off.
- **The hover words come from the bulk scan.** "Change the route" and "Trains reverse at X" come from the old `best_insert` search in `tiers_in` (lines.rs:867-875). After T-5685, clicks use the one router while the hover text still uses the old search.
- **New since the design.** T-5475 landed `TrackApi::dry` (wasm/edits.rs:1179-1198) on 12-09, the day after the design. A preview can now run the edit's own function; only the commit points know it is a preview. `can_platform_stop` already does this for platform buttons (platforms.rs:619-627).

## 1. Simplest model and invariant

- **Model: the hover runs the click.**
  - `click_path(line, station)` is `self.dry(false, |a| a.toggle_stop(line, station))`.
  - Inside the dry run it reads the line as the click left it: path, return, hovered tier.
  - Nothing is stored, and nothing mirrors an edit.
- **When a tier is sent:** only when the dry click put `station` into the line's stops and it wasn't one before. That is an insert or a stand-in swap.
  - The tier and reversal station then come from `insert_tier`. This is the bulk's own rule (lines.rs:871-875), moved into one helper that both use.
  - Otherwise the tier is -1 and the bulk tier stands. That covers taking a stop out, a stand-in Out or Pick, and a refused click (including auto crossovers off: `NeedCrossovers`).
  - *Plan amendment (2026-12-09, `t5875-crossover-guard-design-2026-12-09.md`):* the guard is `r == 0` only. A click that lays crossovers (auto crossovers on) adds its stop, so the hover sends its tier and draws the existing track of its path, as for turnback crossovers. Only a refused click (auto crossovers off: NeedCrossovers) keeps the bulk tier.
- **Invariant:** the path, tier and reversal station shown for the station under the pointer are read from the click's own edit, run in dry mode. Afterwards the game is exactly as it was (R36, I4).
- **Why nothing simpler works:**
  - The design's stage text keeps three hand-built previews: `insert_path` from the `best_runs` winner, `take_path` from `plan_removal_ops`, `stand_in_path` pricing a swap as one candidate.
    - They need extra steps for turnbacks and the planner, and drift again the next time the commit changes.
    - The design was written before `dry` existed. Running the click is now less code, and all three previews go.
  - There is nothing to store. The page already keeps one read per station and per count of edits sent (`readFor`, lineToolAhead.ts:17).
- **The overlay changes the hover tag's words only.** The marker's look, size, hit rank and click gates stay on the bulk tier.
  - `hit()` ranks markers by tier (stopMarkers.ts:1074, :1082), and size sets the hit radius (:848).
  - Changing either under the pointer can make the hover flip back and forth between two overlapping markers.
  - The look follows in T-5683, when the bulk reads the stored cycle.
- **On the edge:**
  1. **A hover now costs as much as a click:** `best_runs`, the commit's route, turnbacks and one checked trial. Where only new crossovers reach the station, the crossover planner runs too.
     - Platform buttons already pay this per row (`platform_reach` → `can_platform_stop`, platforms.rs:177-196).
     - It is still one read per station per edit. A stop rule (section 9) guards it.
  2. **Edges the dry click lays are dropped after rollback.** These are new turnback crossovers and any piece they split.
     - The draw-ahead shows existing track only, which route_tests.rs:139-140 already expects.
     - The worker's answer fills in the rest a moment later.
  3. **A rare wrong word.** If the new partway reversal is at a node the dry click created (a new crossover node, auto crossovers on), the tag says "at the end of the track".
  4. **T-5915 overlap.** If T-5915 measures the toggleStop answer within two frames, the edges half of `click_path` goes there. The tier half stays.

## 2. Steps (one landing)

1. **wasm/lines.rs: new `pub fn toggle_stop(&mut self, id, station) -> u32`.**
   - It calls `take_stop` when `self.line_stops(id).contains(&station)`, else `add_stop`.
   - This is the line tool's plain click, now in one place.
2. **app/src/workers/clockEdits.ts:447-457, `toggleStop`:** call `a.toggle_stop(op.line, op.station)`.
   - Keep `withAutoFast` and the `2 → INSERT_REFUSED` mapping. `take_stop` never returns 2: `refuse` returns 1 (edits.rs:370-375), and the removal commit is `Ok(0)` (platforms.rs:529-557).
   - Fix the :454 comment, which names `take_path`.
3. **wasm/lines.rs: new `fn insert_tier(net, prev_app, prev_turns, new_stops, new_path) -> (f64, f64)`**, with the body of :871-875 amended to compare `net::app_path`s (matching `route_tests.rs:144` so re-laid track keys/parts on a former terminus don't flip tier 1 to 2):
   - tier 4 with the first new turn node;
   - else tier 1 if `app_path(new_path)` contains `prev_app` (or `prev_app` is empty);
   - else tier 2.
   - It reads `net` only for the new path. `tiers_in` (:839) calls it, computing `old_app` and `old_turns` once per refresh.
4. **wasm/lines.rs `click_path` (:398) becomes `&mut self`.**
   - Return `vec![]` when the line isn't ok, or is a bus or ferry line (as `take_path`, :419).
   - Before the dry run: `old_stops`, `old_path`, and `old_turns = turn_nodes(net, &old_stops, &old_path)`.
   - Inside `self.dry(false, |a| …)`, on the dry world:
     - `r = a.toggle_stop(line, station)`
     - `offer = a.crossover_offer.is_some()`
     - `ld = a.w.net.line_data(line)`
     - `adds = !old_stops.contains(&station) && ld.stops.contains(&station)`
     - the tier is `insert_tier(&a.w.net, …)` when `r == 0 && !offer && adds`, else `(-1, -1)`
     - the edges are `drawn_edges(&a.w.net, line, &ld)` when `r == 0 && !offer`, else empty
   - All of these are read inside the closure, because `ld.path` can name pieces that exist only in the dry world.
   - After the dry run, keep only edges where `self.w.net.edge_ok(e)`. Return `[tier, at, edges...]`.
   - `drawn_edges` is T-5685's helper. If it isn't there in that shape, add it here as the one owner:
     - `app_path(ld.path)`, then `app_path(net.return_path(...))` (net/paths.rs:567);
     - no return when `net.line_runs_once(line)`, as in drawn_edges_memo :1367.
5. **Delete** `insert_path` (lines.rs:387-394), `take_path` (:413-435), `stand_in_path` (standin.rs:37-53) and `drawn_edges_memo` (lines.rs:1363-1369).
   - The import at standin.rs:5 keeps only `edited_stops_memo`, which `stand_in_tier_with` still uses until T-5683.
   - Fix the doc comments on `click_path` and `stand_in_tier`.
6. **T-5685's `best_runs(.., clicks)`:** if `insert_path` was its only `clicks = false` caller, drop the parameter.
7. **app/src/map/lineToolAhead.ts**
   - `read` (:16) gains `tier: -1, at: -1`. The answer is `[tier, at, ...edges]`, and the edges are `d.subarray(2)`.
   - `hoverStop(line, station, landed?)` calls `landed` after storing a read that still matches.
   - New export `hoverTier(line, station): [number, number] | null`, which answers while `readFor` holds and the tier is 0 or more.
8. **app/src/map/stopMarkers.ts**
   - The tier numbering moves out of `tiersFrom` (:115) into a module constant `TIER_NAMES`, the one copy of the worker's numbering.
   - In `words()`, the station branch (:1137-1158) uses `hoverTier` when it answers. The reversal node maps to a station id as `tiersFrom` does (:116, :124), and to "" for a node that is no station.
   - `hover()` (:1238) passes `landed`. If the pointer is still on that marker, on the station and not a platform circle, with no refusal reason up, it re-shows the tag.
   - `tierOf`, `hit`, `place`, `buttonsFor` and the click gates don't change.
9. **app/src/workers/protocolEdits.ts:573:** a comment giving the answer layout. clockQueries.ts:20 doesn't change; a `&mut self` method is fine there, as `platformReach` already is.

## 3. Readers, found by search (owner first)

| Thing | Owner | Readers |
|---|---|---|
| `click_path` | wasm/lines.rs:398 | clockQueries.ts:20, called by lineToolAhead.ts:24 `hoverStop`, called by stopMarkers.ts:1238 and :1289. Tests: tests/route_tests.rs:135, :151; stand_in_tests.rs:148, :181. After T-5685: its parity test and the scan_tests.rs "stop hover" phase |
| take-or-add choice | new `toggle_stop` | today in two places: clockEdits.ts:449 and lines.rs:402 |
| `insert_path` (goes) | lines.rs:390 | lines.rs:402, plus T-5685's scan phase and parity test (both move to `click_path`) |
| `take_path` (goes) | lines.rs:416 | lines.rs:402; standin.rs:42; route_tests.rs:157; comment at clockEdits.ts:454 |
| `stand_in_path` (goes) | standin.rs:39 | lines.rs:399 |
| `drawn_edges_memo` (goes) | lines.rs:1366 | lines.rs:393, :434; standin.rs:5, :50 |
| tier rule 1/2/4 | new `insert_tier` | lines.rs:871-875 (`tiers_in`); `click_path` |
| tier numbering | lines.rs:749-761, `tiers_in` | stopMarkers.ts:115 (becomes `TIER_NAMES`); route_tests.rs:116-126 |
| `turn_nodes` | route_search.rs:844 | lines.rs:848, :871 |
| `hoverStop`, `read` | lineToolAhead.ts:16-27 | stopMarkers.ts:1238, :1289; `stopPath` :33 |
| `TrackApi::dry` | edits.rs:1179 | platforms.rs:621, links.rs:639, oneway.rs:82, :275, and the new `click_path`. None of its callers runs inside a dry run (the assert at :1180) |

## Deletes

symbols: insert_path, take_path, stand_in_path, drawn_edges_memo, insert_stop

## 5. What the player will see

While a line's stops are being edited, the hover tag over a station says what the click will do. "Click to add a stop and change the route" and "Trains reverse at X" now come from running that click, so they match where the stop really goes after T-5685 moved clicks to the one router. The path drawn the instant you click is the same click's path and return. That now also holds for a stop moved to another platform of its station, and for a platform pick on one run, which drew nothing ahead before. Where the click lays new turnback crossovers, only existing track is drawn ahead, and the rest shows up a moment later. Where the click lays new crossovers, the tag says what the click does and only existing track is drawn ahead; with auto crossovers off, the station keeps today's words and its click offers the crossovers. Because `insert_tier` now compares drawn app paths (`net::app_path`) for both the bulk scan and the dry hover, stations past a former terminus whose track slot changes now draw as on-route (tier 1) instead of reroute (tier 2); the rest of marker look and size wait for T-5683. There is no new player text, and no changelog item, because this fixes a mismatch that the unreleased T-5685 opens. If an item is filed anyway, it gets `--note fixes unreleased T-5685`.

## 6. Edit time

- **Per hovered station, one dry click.** Today it is one old-router search, and after T-5685 up to 4 routes.
  - It is still one read per station per edit (`readFor`), never in a loop over stops, pairs or lines.
  - There is no whole-world scan and no whole-save work. `dry_apply` checks only the one line op, with mend off.
  - No cache is skipped, and the bulk `marker_tiers` is untouched.
- **Cost:** about T-5685's "stop click" scan figure instead of its "stop hover" figure. Where only crossovers reach the station, the planner is added.
- **Risk:** stop reads go to the worker at once (clockClient.ts:1384). A pointer sweeping over N stations queues N dry clicks ahead of the next click. This happens today too; each one is now heavier.
- **Guard:** the "stop hover" scan phase (`edit_scans_real_nyc`) calls `click_path`, and its count budget becomes the "stop click" budget, since it is now the same work by design.

## 7. Derived state

None. Every value is read from the dry-run world inside the closure and then discarded.

## 8. Production files

- **Code:** wasm/lines.rs, wasm/standin.rs, app/src/workers/clockEdits.ts, app/src/map/lineToolAhead.ts, app/src/map/stopMarkers.ts, app/src/workers/protocolEdits.ts (comment only).
- **Tests:**
  - tests/route_tests.rs:129-157: read the edges from index 2. Assert the tier equals `t`, and that the reversal station is `last` for `facing_back`. Line 157 becomes "an insert now".
  - stand_in_tests.rs:148: the answer is longer than 2.
  - stand_in_tests.rs:181 (Pick): restated as tier -1, with edges equal to the line's live path and return after the tap.
  - runs_tests.rs, `t5475_previews_leave_the_game_as_it_was`: add `click_path` for each station, then `check`.
  - stop_edit_tests.rs: T-5685's parity test restated as `click_path` against `toggle_stop`, plus the stand-in `rig()` (swap, pick, out). No second parity test.
  - scan_tests.rs: the "stop hover" phase.
- **Docs:**
  - docs/track-rules.md R36: add `click_path` to the Code column and the parity test to the Check column.
  - docs/ui-building.md:1339-1341: the hovered station's words come from its click's dry run.
  - docs/architecture.md:274-276: `clickPath` description.

## 9. Done command, tests, fixtures, budget

- **Commands** (all allowed for Gemini):
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test edit_scans_real_nyc -- --nocapture`, quoting the "stop hover" and "stop click" times for NYC line 1
  - `npm run check --prefix trainworld/app`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/boot-smoke.mjs --city nyc`
  - one `node trainworld/checks/play.mjs` run in a new one-city game: hover a station whose click makes trains reverse, and screenshot the tag
  - `node trainworld/checks/gates.mjs --change fix --deletes trainworld/notes/T-5875-plan.md`
- **Fixtures to copy:**
  - tests/route_tests.rs:64 `stop_tiers_follow_the_line_tool`
  - stand_in_tests.rs:41 `rig()` and :10 `quad()`
  - tests/scenes.rs:142 `single_loop` and :234 `four_track`
  - runs_tests.rs:145 `corridor`
  - stop_edit_tests.rs:25 `y_fixture` and :90 `detour_fixture`
  - turn_tests.rs:33 `teardrop`
- **Stop rules:**
  - Stop rule (amended 2026-12-09 per `artifacts/trainworld/review/t5875-stop-rules-diagnosis-2026-12-09.md`): "stop hover" on NYC line 1 no slower than master's figure in the same test (`0.16 s`, `notes/T-5685.md:92`), within the scan budgets.
  - If state leaks out of `click_path`, a field is missing from `dry`. Report it rather than patching around it.
  - If a tier assert disagrees with the bulk, report the station and don't relax the assert.
- **Budget row:** App logic, plus the Rust suite without `--full`.

## 10. Estimate and builder

- **Similar landings, launch to landing:** T-5866 75 min, T-5794 77, T-5475 63, T-5682 111.
- **This task:** about +170/-110 lines, **about 80 minutes**, one run.
- **Builder:** Gemini Neon.
- **Launch order:**
  - after T-5685 lands;
  - not alongside T-5915 (lineToolAhead.ts) or T-5683, T-5684 and T-5686 (lines.rs, stopMarkers.ts);
  - t5917 is a rebase risk only.

## For the orchestrator

- **Not what the design wrote.** The plan runs the click in dry mode instead of writing three previews. That is an internal design call, not one for Anita.
- **Tell Anita after landing:** the hover tag now says what the click does, and the marker look waits for T-5683.
- **Note for T-5683:** refused and crossover-only hovers keep the bulk tier here. T-5683 must keep a reach gate in front of `click_path`.

VERDICT: simplest
edit time ok (one dry click per hovered station; on the edge for pointer sweeps on NYC, stop rule at 100 ms)
derived state: none
visible: hover words and the path drawn at the click come from the click itself; marker look unchanged until T-5683
gaps: refused and crossover-only hovers keep the bulk tier (T-5683, T-5686); draw-ahead leaves out pieces the click lays; T-5915 may later drop the edges half
