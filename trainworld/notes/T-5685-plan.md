Write is disabled in this session, so I couldn't save the plan to `notes/T-5685-plan.md` or to the plan file. The full revised plan is below for the orchestrator to save over `trainworld/notes/T-5685-plan.md`. Nothing was run or edited.

---

# T-5685 plan, revision 2: stop clicks priced by the one router

Planned against master ace019054. This revises the first plan after its Neon check (notes/T-5685-check.md, PASS WITH FIXES). Sections the check didn't touch are kept and marked "(kept)". T-5866 still lands first; it isn't in landings.jsonl yet. Paths are under `trainworld/sim/src/track/` unless they start with `app/` or `docs/`.

## Simplest model and invariant (revised)

- **Model:** a stop click builds a few candidate stop orders and prices each one with the routing the commit itself uses.
  - Each candidate goes through `route_existing` (platforms.rs:457), then `line_cycle_cost` (route_search.rs:238). Turn offers already price this way (route_search.rs:324-328).
  - The cheapest candidate wins.
  - The hover draws the winner's routed line data as it is.
  - The click commits the same runs, and the commit routes them with the same function.
- **Candidates:**
  - **Pass:** if the stored cycle already passes the station (`stopped_at`, lines.rs:1399), that one order is the only candidate. (kept)
  - **Otherwise a shortlist.** Take today's slot list (`slot_orders`, moved out of `best_slot_among`, route_search.rs:753-779).
    - Rank the orders by straight-line length: the sum of `passage_m` (net/costs.rs:420) over consecutive stops. Ties go in today's try order.
    - Price the first **K = 4**.
    - End slots, the balloon stem end and a reversed circle all come out of the same sum, so they need no special cases. A circle's two directions tie, so the 4 are the 2 nearest slots, each way round.
- **Rank:** routed cycle cost in effective seconds only (no extra reversal charge; Anita 2026-12-09: real reversal time is already in the cycle cost). Ties: keeping the player's click order wins first (a stop clicked after the last stop goes after it), then `stop_spread` (orchestrator's call 12-09, after the ring tie), then the one tried first.
  - T-4715's refusal stays as a filter.
- **Invariant:** every stop order a stop click writes is the one router's cheapest among its candidates (the pass, or the 4 straight-line-nearest slots). The path under the pointer is that winner as `route_existing` routes it, which is the function the commit uses.
- **Why nothing simpler works:** (kept)
  - Keeping the metres search keeps two answers.
  - The router can't place a stop by itself.
  - Dropping T-1899's charge fails `stops_along_a_way_round_run_straight`.
- **Why a fixed shortlist, not "every slot if the probe allows":**
  - Every slot means one whole-line route per slot: about 50 per hover on NYC line 1. That is the pattern her 12-08 rule bans.
  - A lower-bound cut-off doesn't help. On branch or off-corridor clicks, the detour plus real reversal dwell/turnaround lifts the best cycle cost above many slots' straight-line bounds, so most slots still get priced.
  - The design already accepted a straight-line estimate that can miss the best slot (t5681-design:26).
- **On the edge: K = 4 can miss the best slot** where the track runs far from the straight line. Hover and click still agree; the stop just lands in a slower slot.

## Findings and fixes

1. **"`best_runs` runs on hover ... with no reachability gate and still runs pass 3 ... across every slot (×2 on lines with player one-way stops)"**
   - `insert_path` runs pass 1 only, with no crossover pass on hover.
   - At most 4 orders are priced, or 1 when the cycle already passes the station.
   - The one-way twin is built for the winner only: one extra route, not double.
   - **Reach:** the app already keeps unreachable stations away from both hover and click.
     - Hover is gated at stopMarkers.ts:1238, click at :1265 and platform buttons at :488. All three check `NO_CLICK_TIERS` (:93: cut, tram, port, oneWay).
     - The "cut" tier comes from `tiers_in` (lines.rs:860-867), which does one reach walk per refresh (:846).
     - Other callers (edit_fuzz, tests) pay at most 4 failed `route_existing` calls. No new whole-network walk is added.
     - Note for T-5683, which moves "no route" to hover only: it must keep a reach gate in front of `click_path`.
2. **"The probe's rule omits the 2× one-way-stop factor, pass-3 hover cost, and `plan_click`'s 2× circle-loop slots"**
   - The probe is dropped, since nothing waits on its number any more.
   - All three costs are now bounded: the twin is +1, the hover has no pass 3, and `plan_click` uses the same shortlist.
   - **Standing guard:** T-5813's scan test (wasm/scan_tests.rs) gets "stop hover" and "stop click" phases on NYC line 1 (49 stops). Pricing every slot would show about 50 cycle routes and fail; K = 4 shows about 4-6. The test prints wall times, and the report quotes them.
3. **"0-stop lines break: `CycleInput::of` returns None when `d.runs[0].len() < 2`"**
   - On a line with no stops, `best_runs` returns `[station]` unpriced, but only when `net.is_station(station)`.
   - The commit already takes a one-station line without routing (platforms.rs:571-585).
   - So line_tests.rs:134 (`[left]`), line_tests.rs:114 (`u32::MAX` stays empty) and stop_edit_tests.rs:128-129 still hold.
   - On a one-stop line, `[s, a]` and `[a, s]` are both 2-stop cycles and price normally.
4. **"`choose_runs` does not call `unset_moved_kind`"**
   - Every candidate goes through `unset_moved_kind` before pricing. Its only other caller is `commit_line_in`, from which it moves (:531-534).
   - Pricing now calls `route_existing` on the same data the commit routes, so the two can't disagree on loop kind.
5. **"Fixture/test mismatches"**
   - `four_track` is at wasm/tests/scenes.rs:234-245. Its Local line already stops at all three stations, so the test uses line Express and clicks B.
   - `click()` (stop_edit_tests.rs:111-116) stays as it is, calling `insert_stop` and then `set_stops`. The new test calls `add_stop` directly.
6. **"`insert_path` is empty only when `route_existing` returns None, not on terminus extensions whose crossovers `run_line_turnbacks_kind` lays"**
   - The visible-change text below now says this exactly.
   - In two cases the hover draws the existing-track path while the click does more:
     - a new end where the commit lays turnback crossovers;
     - a one-track-stop or no-way-back refusal that hands over to the crossover planner (platforms.rs:595-621). This case is the same as today.
   - Making the hover show those belongs to T-5875.
7. **Readers and Neon done commands confirmed:** nothing to fix. New readers are listed below.

## Changes from the design (kept, with two edits)

- **Change 1 now covers `plan_click` too.** Step 3's bases (platforms.rs:793-800) become the same shortlist.
  - Today `plan_click` prices every open slot, plus up to 2× that in pinned candidates, for each row of `platform_reach` (:197). After the change, at most 12.
  - Pass 1 for platform clicks moves from raw `route_cycle` to `route_existing`, which is what their commit routes with anyway.
- **Change 3 (the crossover pass)** stays for clicks only, over the same 4.

## Landings (revised)

- **Probe:** dropped. T-5686 reads its drag-hint figure from the new scan phases.
- **L1 = T-5685:** about 100 minutes, Gemini Neon. It stops at Code written, for an Opus review.
  - If it has to split: L1a is `best_runs`, the hover and the scan phases; L1b is `plan_click` and `pick_best_runs` onto `choose_runs`.
  - Between L1a and L1b, platform clicks still price every slot.
- **L2 (T-5498's branch stop):** about 40 minutes, Neon. (kept)

## Steps (L1)

1. **params.rs:** (dropped per Anita 2026-12-09: no `REVERSAL_INSERT_S` charge).
2. **route_search.rs:**
   - Move `slot_orders` out of `best_slot_among` (:753-779).
   - New `shortlist(net, orders, k)`: a stable sort by straight-line sum, then the first k.
   - `line_cycle_cost` and `stop_spread` become `pub(super)`.
   - The first plan's net/cycle.rs step is dropped.
3. **platforms.rs:**
   - `simple_split` takes a memo and uses `edited_stops_memo`. Its callers are :444 and crossovers.rs:2321, which passes `HopMemo::new()`.
   - New `route_on_track_in` and `route_existing_in` take the memo. The old names stay as wrappers.
     - The shared memo is `HopMemo::new()`, the same as the commit's, never `of(tram)`, so pricing and commit route alike.
   - `unset_moved_kind` moves out of `commit_line_in`.
   - New `choose_runs(id, d0, cands, one_track, clicks, memo) -> Option<(usize, Option<LineData>)>`:
     - **Pass 1:** `unset_moved_kind`, then `route_existing_in`, then rank. The stored reversal count is worked out once, as at :440-443. Keep the routed `ld` for the hover.
     - **Pass 2:** only for clicks with turnbacks off. Today's `route_runs` count (:989-999).
     - **Pass 3:** only for clicks. `route_cycle` with candidates (:1000-1012).
     - Pre-ops are sketched around all three passes.
   - `pick_best_runs` becomes `choose_runs(.., false, true, ..)`.
   - `plan_click`'s bases become `shortlist(slot_orders, 4)`.
4. **lines.rs:**
   - New `best_runs(id, station, clicks) -> Option<(Runs, Option<LineData>)>`:
     - Returns None for bus or ferry lines, a station that is already a stop, or a node that isn't a station.
     - No stops: the order `[station]`, unpriced.
     - Orders: `stopped_at`, else `shortlist(slot_orders, 4)`.
     - Fill: `autofill(.., None)`, then the T-5122 filter on exact lines.
     - Rank with `choose_runs` and `one_track = way_limited && !leg_stop`.
     - Lines with player one-way stops: the winner is also tried on the turned base (`turned_ones(d, id)`, from :1302-1315).
   - `add_stop`: refuse bus and ferry lines.
   - `add_stop_with`: drop `_force`; call `best_runs(.., true)`, then `commit_runs`, with `refuse_reach` on error. The fallback chain (:1060-1076) stays.
   - `insert_stop`: the routed `ld.stops`.
   - `insert_path`: `drawn_edges(&ld)`, which is the path followed by the return.
   - Delete `turned_ones_insert`.
5. **scan_tests.rs:** two phases after "drop end stop".
   - "stop hover" calls `insert_path(1, s)`; "stop click" calls `add_stop(1, s)` and then undoes it.
   - `s` is the lowest-id station within 2 km straight-line of line 1's middle stop that is no stop of the line and has a non-empty `insert_path`. Assert its id, as :44 does.
   - Budgets follow the file's rule (:9-12).
6. **Tests:** `t5685_click_path_is_the_commit` on `y_fixture` (simple and exact), `detour_fixture`, `turn_tests::teardrop`, and `tests::scenes::four_track` (Express clicking B). Add a balloon stem-growth click for finding 4.
7. **Docs:** as in the first plan, with two edits:
   - R46 becomes: "A stop click places a station where the router's cycle costs least, breaking ties by click order (after the last stop), then stop spread."
   - Add an E row for K = 4.

## Readers (additions to the first plan's list, which the check confirmed)

| Thing | Owner | Readers |
|---|---|---|
| `route_existing` | platforms.rs | platforms.rs:591; route_search.rs:265, :324. Unchanged through the wrapper |
| `route_on_track` | platforms.rs | :495, :954, :959. Unchanged |
| `simple_split` | platforms.rs | platforms.rs:444; crossovers.rs:2321. Both gain the memo |
| `line_cycle_cost` | route_search.rs | route_search.rs:314, :328; `choose_runs` |
| `unset_moved_kind` | platforms.rs | `commit_line_in`; `choose_runs` |
| Slot lists | `slot_orders` + `shortlist` | `best_slot_among`, `plan_click`, `best_runs`. Copy left at crossovers.rs:2292 (goes in T-5686) |
| App gate | (read only) | stopMarkers.ts:93, :488, :1238, :1265 |

## Deletes

symbols: turned_ones_insert

## What the player will see

- **Where a clicked station goes:** where the round trip is quickest in time as trains run it. Turnarounds and real reversal times count (no extra reversal charge; ties break by click order after the last stop, then stop spread).
  - Only the four slots nearest in a straight line are compared, or the one place the line already passes.
  - Most clicks land as before.
  - Rarely, where the track runs far from the straight line, a station lands in a slower slot.
- **The hover path is the click's path,** including the way back, also on lines with stand-ins.
  - It draws nothing where only new crossovers reach the station; the click still offers them.
  - Where the click lays turnback crossovers at a new end, the hover draws the path without them.
  - After a one-track-stop or no-way-back refusal, the hover still shows the existing-track path, as today.
- **Platform clicks:** simple-line platform clicks now compare the same four straight-line-nearest slots (`shortlist`); moving `pick_best_runs` onto `choose_runs` (sharing the tie-break) is deferred to L1b (T-5971).
- **One-way station pairs:** clicking one side adds that side. Its partner on the other track is no longer swapped in when it runs better. The return run still picks the partner up where it serves the other way.
- **Lines with one-way stops the player set:** serving them from the other run is now tried for the chosen slot only. Before, that could pick a different slot.
- **Markers away from the pointer still come from the old search** until T-5875 and T-5683. (kept)
- **Saved lines don't move.** (kept)
- **Speed:**
  - Platform-button hovers on long lines get faster: 4 slots per platform instead of every slot.
  - A plain hover or click prices up to 4 round trips (5 with player one-way stops). The landing gives the NYC line 1 times.
- No new player text. Changelog: "A clicked station now goes where the round trip is quickest in time."

## Edit time

- **On the route:** one `route_existing` per hover, plus the commit's route on a click.
- **Off the route:** at most 4 (5 with player one-way stops), whatever the line's length.
- **Crossover pass:** clicks only, only when nothing routes, over the same 4.
- **Platform reach:** from up to 3 × (stops + 1) routes per row down to at most 12.
- **Caches and gates:** one shared `HopMemo` across candidates. The app's tier gate and the `stopped_at` shortcut stay.
- No whole-world scan, no whole-save work, nothing in a loop over stops, pairs or lines. The two new scan phases fail if per-slot pricing comes back.
- edit time ok

## Derived state

None. (kept)

## Production files

- **Code:** params.rs, wasm/route_search.rs, wasm/platforms.rs, wasm/lines.rs, wasm/crossovers.rs (one call). net/cycle.rs is no longer touched, so the t5348 overlap goes away.
- **Tests:** wasm/stop_edit_tests.rs, wasm/scan_tests.rs, plus any test restated after the first run (likeliest: route_tests.rs:64).
- **Docs:** docs/track-rules.md, docs/ui-building.md, docs/track-and-service.md, notes/T-5685.md.

## Done command, fixtures, budget

- **Commands:** as in the first plan. `--full` includes `edit_scans_real_nyc`, which is not ignored.
- **Stop rules:** kept, plus one: a scan phase over budget by count means a per-slot loop crept back. Find it rather than raise the budget.
- **Budget row:** "Trip figures, sim", plus one NYC `edit_bench` that the orchestrator asks for.

## Estimate

- Similar finished tasks: T-5682 111 min, T-5794 77, T-5677 77, T-5661 63, T-5675 136.
- This task: L1 about 100 min (Neon), L2 about 40. No probe.

VERDICT: simplest
edit time: at most 4 commit routings per stop hover or click (5 with player one-way stops), none in a loop over stops; crossover pass on clicks only; platform reach drops from every slot to 4; guarded by two new T-5813 scan phases
derived state: none
visible: clicks go to the quickest of the 4 straight-line-nearest slots; hover draws the click's own path and return; platform and marker clicks agree; one-way partners no longer swapped in; one-way twin tried for the chosen slot only; hover empty where only new crossovers reach; markers away from the pointer lag until T-5683
gaps: K = 4 can miss the best slot (on the edge); `edited_stops` still shapes simple-line candidates until T-5684; hover doesn't show turnback crossovers or the planner's route after a one-track or no-way-back refusal (T-5875); T-5683 must keep a reach gate in front of `click_path`; dead `insertStop` read goes to T-5687

For Anita, via the orchestrator (nothing to decide, tell her after landing): platform clicks now compare the same four slots as marker clicks; clicking one side of a one-way station pair adds that side; the hover draws nothing where only new crossovers reach.
