# T-5685 plan: stop clicks priced by the one router

There was no file-writing tool in this session, so I couldn't save this to `notes/T-5685-plan.md`. The full plan is below. The orchestrator should save it there before the Neon check.

Planned against master 012876bbc. T-5866 (tree t5866) is still in flight and lands first. Where its `PathHint` change matters, the plan says so. Paths are under `trainworld/sim/src/track/` unless they start with `app/` or `docs/`. Nothing was run.

## Simplest model and invariant

- **Today two searches decide where a clicked station goes.**
  - `best_insert` (route_search.rs:459) picks the slot in metres, one hop at a time.
  - Trains then run the one router's cycle in seconds (cycle.rs:177 `CycleInput::route`).
  - `insert_path` (lines.rs:389) draws the first search's path, plus a return from the old router (`drawn_edges_memo`, :1362).
- **Model:** a click builds one candidate run list per slot and prices each with the one router. It writes the cheapest. The hover draws that same winner through the commit's own routing (`route_existing`, platforms.rs:457).
- **Invariant:** every stop order a stop click writes is the cheapest of its slot candidates by the one router, and the path shown under the pointer is that commit's own routing of the winner.
  - Cheapest means cycle seconds, plus T-1899's charge for each new partway reversal: at least 300 s, or twice the cycle.
  - A stop click is a map click, a platform click, or a shift-click's keep_in.
- **Why nothing simpler works:**
  - Keeping the metres search keeps two answers, which is the bug.
  - The router can't place a stop itself. `route_cycle` takes the stops in a fixed order, so a stop at a free position would need a new kind of search.
  - Dropping T-1899's charge fails `stops_along_a_way_round_run_straight` (stop_edit_tests.rs:120). A shorter order that reverses would win, and clicks would build back-and-forth lines again.
- **Exact shortcut:** if the stored cycle already passes the station (`stopped_at`, lines.rs:1399), that order is the only candidate. Adding a stop can't make a cycle cheaper, so the pass is optimal. It costs one route, and it is the same rule `stop_passed` (:279) uses.
- **On the edge, two points:**
  1. **How many candidates get priced.**
     - A station off the route costs one whole-cycle route per slot.
     - The design's straight-line cut-off doesn't bound this. On branch clicks, T-1899's charge raises the best rank above every slot's lower bound (dwell-free, at top speed), so every slot gets priced anyway.
     - So the probe decides. If pricing every slot is fast enough, keep it: exact, no extra code. If not, price the 4 slots with the smallest straight-line detour from the stored stop order, plus the pass. That is bounded, but it can miss the best slot.
  2. **Candidates are still filled through the old router's `edited_stops`.**
     - It can straighten, or reorder one-way stations, before pricing (until T-5684).
     - It is kept because the commit's `simple_split` (platforms.rs:424, :444) does the same. Pricing what the commit will write is the honest choice.
     - Hover and click agree either way.

## Changes from the design (for the Neon check)

1. **One chooser, `choose_runs`, for map clicks, platform clicks (`plan_click`) and `one_way_stop`'s keep_in (lines.rs:522).**
   - The design kept platform clicks on cost alone. That would leave a second ranking for the same question, so the same station could land in a different slot from its platform than from its marker.
   - Visible: tell her after.
2. **Only the clicked station is tried, with no `way_others` (route_search.rs:493).**
   - autofill is the only writer of stand-ins (T-5674, R44).
   - Trying other stations of the group in the click would be a second stand-in writer.
3. **The crossover pass is included (`pick_best_runs`' third pass, :1000-1012).**
   - Without it, every click that needs new crossovers would quietly switch to `relaxed_insert_stops`' old order (crossovers.rs:2288).
   - `relaxed_insert_stops` stays only as the last fallback, and goes in T-5686.
4. **T-4715's refusal is kept as a filter.**
   - The rule: a one-track station on double track may not add a partway reversal to a line that has none (route_search.rs:660-665).
   - Keeping it means what players can build doesn't change without her word. `perdir_tests.rs:324-328` stays as it is.
5. **`insert_path` draws the routed return (`ld.back`), not the old router's `back_run_memo`.**
   - This also fixes the stand-in hover gap T-5866 hands on.
6. **Rule R24's code cell is wrong.** It says `find_hop_strict (until T-5685)`, but `find_hop_strict` is reached through `route_exact_hops` from `route_runs` (platforms.rs:396). It becomes "(until T-5486)".
7. **T-5498's branch-stop test is split off as its own landing** (see Landings).

## Landings

- **Probe** (about 15 minutes, a board worker, nothing lands). Runs before L1.
  - On NYC line 2, time: one `CycleInput::route`; one `route_cycle` with crossover candidates; and today's `add_stop` on one station off the route and one on the route.
  - Pricing every slot ≈ (stops + 1) × one route.
  - Rule: if that is ≤ 100 ms, L1 prices every slot. Otherwise L1 prices the 4 smallest-detour slots, where detour = `passage_m(a,s) + passage_m(s,b) − passage_m(a,b)` (ends use `passage_m(end, s)`).
- **L1 = T-5685, "Stop clicks priced by the one router"**: about 95 minutes, Gemini Neon. It stops at Code written, for an Opus review.
- **L2 = new id, "A branch stop on a turned exact line goes in on the way out"** {after:T-5685}: about 40 minutes, Neon. It covers T-5498 P5.
  - Test shape:
    - Take `turn_tests::teardrop()` (turn_tests.rs:33) and add a double branch off the stem, as `y_junction` adds one (scenes.rs:208), with a station on it.
    - Turn the line (`turn_end`), set it exact, and click the branch station.
  - First confirm that master puts the stop in the way-back half.
  - If L1's two candidates tie in seconds, flip the tie order to the earlier slot in run 0. Today the end slot is tried first and wins ties (route_search.rs:759 `.rev()`; ui-building.md:1216 "a full tie goes to the later position").
  - If the shape doesn't reproduce in 2 runs: stop and report the shape needed.

## Steps (L1)

1. **net/cycle.rs, `CycleInput::route` (:177).**
   - New `route_with(net, l, d, cands: Option<&mut Candidates>) -> Option<Cycle>`: the same body, keeping the L5 no-partway fallback, but returning the whole `Cycle`.
   - `route` becomes `route_with(.., None).map(|c| c.runs)`.
2. **params.rs:** add `REVERSAL_INSERT_S: f64 = 300.0` beside `REVERSAL_INSERT_M` (:592). The old constant stays for `order_cost` until T-5683.
3. **wasm/route_search.rs.**
   - New `slot_orders(net, line, old, station) -> Vec<Vec<u32>>`, moved out of `best_slot_among` (:753-779).
     - Covers open slots, loop slots, the balloon stem end and the circle reversed, tried in today's order.
     - `best_slot_among` builds its tries from it.
   - `stop_spread` (:826) becomes `pub(super)`.
4. **wasm/platforms.rs.**
   - New `choose_runs(net, id, d0, cands: &[Runs], turnbacks: bool, one_track: bool) -> Option<usize>`:
     - Pass 1 is `route_with(None)`. Pass 2 is today's `route_runs` entry count, used when turnbacks are off. Pass 3 is `route_with(Some(Candidates::default()))`.
     - Score: `cy.cost_s + new × REVERSAL_INSERT_S.max(2 × cy.cost_s)`. `new` = `net.runs_partway_reversals(cand, cy.runs, d0.balloon())` minus the line's stored count (worked out once from `line_path` and `back_path`).
     - With `one_track` set and a stored count of 0, a candidate with `new > 0` is dropped (T-4715, all three passes).
     - Ties within 0.001: smaller `stop_spread` (T-1674), then the candidate tried first.
   - `pick_best_runs` (:968) becomes: sketch the pre-ops, call `choose_runs(.., self.turnbacks_enabled(), false)`, unsketch.
   - `plan_click` step 3's bases (:793-800) read `slot_orders`.
   - Move `commit_line_in`'s reset of a loop's kind when its first stop moves (:531-534) into `unset_moved_kind(net, id, &mut d)`. `commit_line_in` and `insert_path` both call it.
5. **wasm/lines.rs.**
   - New `best_runs(net, id, d, station, turnbacks) -> Option<(Vec<u32>, Runs)>`:
     - None for bus and ferry lines, or when the station is already a stop.
     - Orders: `stopped_at` alone, else `slot_orders`.
     - Each order is filled the way `add_stop_with` fills today, with one shared `HopMemo::of(net.line_tram(id))`: `edited_stops_memo(order, d.keeps_order(), rules)`, then `autofill(d.runs, s, d.one_way, Stops(p))`. On exact lines, the T-5122 filter follows (now :1090-1095).
     - Lines with player one-way stops also get a turned twin of each order. Its base is the body of `turned_ones_insert` (:1302-1315) moved into `turned_ones(d, id)`, with `rules.with_ones(turned)`.
     - Identical candidates are dropped, then `choose_runs` picks, with `one_track = way_limited(station) && !leg_stop(station)`.
   - `add_stop` (:438): refuse bus and ferry lines first, as `take_stop` does (:406).
   - `add_stop_with` (:1052): drop the unused `_force` parameter.
     - `best_runs`, then `commit_runs`. An `Err` goes through `refuse_reach`, so a no-room click says "no room for crossovers".
     - When `best_runs` is None, today's fallback chain stays: tram track, then `relaxed_insert_stops`, then one-way reach, then 2.
   - `insert_stop` (:383): returns the winner's order.
   - `insert_path` (:389):
     - Put the winner's runs on the line data, call `unset_moved_kind`, then `route_existing`.
     - Return `drawn_edges(&ld)`, a new helper: `app_path(ld.path)` followed by `app_path(ld.back.path)`.
     - Empty where there's no winner, or the winner needs new crossovers.
   - `click_path` (:397) is unchanged.
   - `turned_ones_insert` (:1300) is deleted.
6. **Tests.**
   - New `t5685_click_path_is_the_commit` in wasm/stop_edit_tests.rs:
     - Fixtures: `y_fixture` (:25, simple and exact), `detour_fixture` (:90), `turn_tests::teardrop` (:33), `scenes::four_track` (scenes.rs:234, line Local).
     - For each station not on the line:
       - `click_path` must equal the committed path plus return, as sets, leaving out pieces the edit lays.
       - `insert_stop` must equal `line_stops` after the commit.
       - Then undo.
     - Pattern: route_tests.rs:128-147 and derived_route_tests.rs:143-146.
   - The `click()` helper (stop_edit_tests.rs:111) calls `add_stop`, which is what the line tool sends.
   - The tests for T-1674 (:60), T-1899 (:120) and T-4715 (perdir_tests.rs:324) should hold. Restate only under the new rule.
7. **Docs.**
   - docs/track-rules.md:
     - New R46 (R45 is taken by T-5866). Wording: "A stop click puts a new station where the one router's cycle is cheapest, each new partway reversal counting at least 300 s or twice the cycle."
       - Code: `wasm/lines.rs` `best_runs`, `wasm/platforms.rs` `choose_runs`. Check: `t5685_click_path_is_the_commit`.
     - New E row for T-4715's refusal.
     - R36's code cell gains `insert_path`. R24's note becomes "(until T-5486)".
   - docs/ui-building.md :1206-1216, :1284-1286 and :1364-1365.
   - docs/track-and-service.md :1741-1743 and :1777-1780.
   - notes/T-5685.md gets the probe's numbers and the Deletes block.

## Readers, from a search, and their one owner

- **`best_insert` / `best_insert_with`** (owner: route_search.rs).
  - Leave the click: lines.rs:384, :392, :1059, :1317.
  - Stay: lines.rs:864 `tiers_in` (until T-5683), :1334 `one_way_insert` (until T-5686).
- **`pick_best_runs`** (owner: `choose_runs`): platforms.rs:816, :817, :820, :834, :934; lines.rs:522 (stays), :1087 (goes).
- **`edited_stops_memo`** (owner: lines.rs):
  - lines.rs:1078 moves into `best_runs`; :1318 goes.
  - :1270 and standin.rs:48, :70 stay.
- **`drawn_edges_memo`**: lines.rs:392 goes. lines.rs:432 (`take_path`) and standin.rs:49 stay until T-5875.
- **`stopped_at`**: lines.rs:279 `stop_passed`, plus the new caller `best_runs`.
- **`relaxed_insert_stops`**: lines.rs:1063 only.
- **`CycleInput::route`**: platforms.rs:448, crossovers.rs:2326, :2395, stop_edit_tests.rs:200. All are unchanged through the wrapper.
- **Slot lists** (owner: `slot_orders`): `best_slot_among` :755-779, `plan_click` :793-800. Copy left: crossovers.rs:2292, which goes in T-5686.
- **`insert_path`**: lines.rs:401 only.
- **`click_path`**:
  - app/src/workers/clockQueries.ts:20, read from app/src/map/lineToolAhead.ts:24.
  - Tests: stand_in_tests.rs:122, :155; route_tests.rs:135, :151.
- **`add_stop`**:
  - app/src/workers/clockEdits.ts:443, :450; lines.rs:467; bin/lanes_parity.rs:399; bin/edit_fuzz.rs:362.
  - About 70 test calls.
- **`insert_stop`**:
  - Its read query has no sender in the app: clockQueries.ts:19, protocolEdits.ts:572 and clockClient.ts:90 are dead. That's a note for T-5687's deletes.
  - Still used by edit_fuzz.rs:374 and tests: stop_edit_tests.rs:68, :79, :113; stop_order_tests.rs:36; route_tests.rs:130, :180, :268; turn_tests.rs:117, :120, :125; tests/line_tests.rs:109-114, :134; derived_route_tests.rs:143; perdir_tests.rs:326.

## Deletes

symbols: turned_ones_insert

## What the player will see

- **Where a clicked station goes.** It goes where the round trip is quickest in time as trains run it (turnarounds and reversals counted), not where the track is shortest. Most clicks land as before. Differences show where a shorter way is slower.
- **The hover path is the click's path.**
  - It includes the way back as trains run it, also on lines with stand-ins.
  - Hovering a station whose click needs new crossovers now draws nothing. The click still offers the crossovers.
- **Platform clicks agree with marker clicks.** Clicking a station by its platform puts it in the same slot as clicking its marker.
- **Markers away from the pointer still come from the old search** until T-5875 and T-5683. A marker's "trains would reverse at X" can disagree with where the click puts the stop.
- **Saved lines don't move.**
- **Possibly slower clicks.** Clicks on stations off a long line's route may take longer: the probe's number.
- No new player text. One changelog item: "A clicked station now goes where the round trip is quickest in time."

## Edit time

- **On the route:** one route per click and per hover.
- **Off the route:** one whole-cycle route per slot (twice that on lines with player one-way stops), plus the crossover pass when nothing routes on existing track.
  - That is a loop over a line's stops doing whole-line work. It is the edit-time risk, and the probe gates it.
- Candidates share one `HopMemo`, so today's cache stays. There is no fresh old-router route per slot.
- No whole-world scan, no work across the whole save, and the markers are unchanged.

## Derived state

None. The hover is worked out when it's read and is never stored.

## Production files

- **Code:** net/cycle.rs, params.rs, wasm/route_search.rs, wasm/platforms.rs, wasm/lines.rs.
- **Tests:** wasm/stop_edit_tests.rs, plus any test restated after the first run (route_tests.rs `stop_tiers_follow_the_line_tool` at :64 is the likeliest).
- **Docs:** docs/track-rules.md, docs/ui-building.md, docs/track-and-service.md, notes/T-5685.md.
- **Read only:** runs.rs, wasm/standin.rs, wasm/crossovers.rs.
- **Overlap:**
  - t5866 touches lines.rs, platforms.rs and route_search.rs, and lands first.
  - t5348 changes net/cycle.rs (58 lines): risk of a merge conflict when rebasing.

## Done command, fixtures, budget

- **Commands (all runnable by Neon):**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`
  - `node trainworld/checks/deletes.mjs trainworld/notes/T-5685.md`
  - `node trainworld/checks/line-limit.mjs`
  - `node trainworld/checks/gates.mjs --change feature`
- **Fixtures:** the four named in step 6.
- **Stop rules:**
  - More than 10 failures on the first run: write the cause table and hand back.
  - A marker-against-click assert in `stop_tiers_follow_the_line_tool` that fails: keep the click half and note T-5683.
- **Budget row:** "Trip figures, sim" with `--full`. No NYC figure diff, since saved lines don't move. One NYC `edit_bench`, which the orchestrator asks for.

## Estimate

- **Similar finished tasks** (launch to landing):
  - T-5682: 111 min (+171/−180), the closest match: clicks moved onto `route_existing`, plus a parity test.
  - T-5794: 77 min.
  - T-5677: 77 min.
  - T-5661: 63 min.
  - T-5675: 136 min.
- **This task:** probe about 15 min, L1 about 95 min (Neon), L2 about 40 min.

VERDICT: simplest
edit time: one route per click on a station the line passes; up to one route per slot off the route, gated by the probe
derived state: none
visible: clicks go where the round trip is quickest in time; the hover draws the click's own path and return; platform and marker clicks agree; markers away from the pointer lag until T-5683; the hover is empty where a click needs new crossovers
gaps: the estimate (probe decides: every slot, or the 4 nearest by detour); `edited_stops` still shapes simple-line candidates until T-5684; the dead `insertStop` read goes to T-5687; T-5498 is its own landing (L2)

For Anita, via the orchestrator (tell-after, nothing to decide): platform clicks now use the same ranking as marker clicks, and the hover draws nothing on clicks that need new crossovers.
