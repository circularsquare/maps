# T-7139 plan: line-end gaps get the floor check every other gap has (one landing)

**Call made mid-build, 12-19 12:01 (orchestrator, answering t7139's question 1):** Option 1: drop t7139_seoul_click_states now that its before/after numbers are in notes/T-7139.md (a task's one-off probes go before landing). Keep the check-mode exactness tests. Then run the gates and report. Question: "gates.mjs --change refactor refuses new ignored test t7139_seoul_click_states in wasm/load_timing_tests.rs because no row in docs/track-rules.md names it, and t7112 is editing docs/track-rules.md. Options: (1) drop t7139_seoul_click_states from load_timing_tests.rs now that before/after results are recorded in notes/T-7139.md so gates.mjs passes green, (2) keep t7139_seoul_click_states and leave docs/track-rules.md for landing to add to E34 or override, or (3) add it to E34 in docs/track-rules.md now despite t7112. I would pick (1) or (2); which do you want?"

**Call made mid-build, 12-19 12:18 (orchestrator, to t7139):** Opus review PASS: artifacts/trainworld/claude-reviews/t7139-code.md. Before landing, two items: (1) fix between to one direction, as the review says; (2) your notes still mention the Seoul test t7139_seoul_click_states, which was dropped on purpose: correct the notes so they don't name it. Then run your full tests (agent_cargo.py test) and gates.mjs, and report. No benchmark from you: the orchestrator runs the edit_bench afterwards.

d7139b, 12-19, against master 034b0ae41. Design and measurements: notes/T-7139-shortcuts.md. Paths are under
`trainworld/sim/src/track/` unless they say otherwise. Nothing here was run.

**This differs from the task as filed.** The task asked for a click that searches only near the new stop. The design
rounds (notes/T-7139-design.md, T-7139-shortcuts.md) found that can't keep today's picks. This plan keeps every pick and
route and removes the work that can't change them, most of it on ordinary adds. The four slow Seoul clicks (Yongsan twice,
Geumjeong, Daebang) stay about as slow. Their answers depend on the 200,000-state search budget, and that question is with her.

## Simplest model and invariant
- **Invariant: a stop click picks master's gap and master's route.** That includes master's cap outcomes and its tie rules
  (`beats_choice`: within 0.001 s, appended first, then stop spread, then the earlier candidate).
- **S1, the floor check.** `price_slots` tries gaps in order of added straight-line length. Every interior gap after the first
  is searched under the best so far, and the search drops it on its first step when its floor is above that bound. The floor is
  `Pass::rest` at the start: the fastest per-hop times over pieces (`HopBounds`) plus the terminus stands. End-moving gaps
  (with auto crossovers on) are exempt: they always run an unbounded search plus a turnback proposal. S1 gives them the same
  floor test before they start. Skip an end-moving candidate when its floor > min(best bound, `initial`) + 0.001.
- **Why S1 is exact:**
  - The floor is admissible for every price the candidate could get. That covers the existing-track `line_cycle_cost`,
    the end-slot turnback proposal and the fallback proposal: the floor ignores tracks, turns and ties, a crossover only adds
    its 20 s, and `recount` still charges every laid crossover once.
  - A skipped candidate could only have come out above best + 0.001, cut, or capped with nothing. Each of those loses and
    leaves `best` and its bound alone.
  - So no later search gets a different bound, no cap outcome moves, and the try order stays as it is.
- **S2, one `HopBounds` for a whole `price_slots` call.** Today every candidate's search builds a new one and repeats the
  per-hop fastest-time searches. Their values depend only on the network, which `price_slots` holds read-only, so sharing
  them is a pure memo. S1's floors then cost almost nothing.
- **Why nothing simpler works:** the choices are a neighbour-only search, a stored route kept outside the stretch,
  track-aware per-hop floors, or reordering so an end gap prices first. Each changes picks (notes/T-7139-shortcuts.md
  sections 2 and 3).
- **Measured** (Node, her Seoul day 113 save, 15 clean adds): with auto crossovers on, the end gaps' unbounded search plus
  turnback proposal is 76-85% of an easy click. S1 removes the far end always, and the near end when the stop isn't close to
  it. My guess is 40-80% off an ordinary add and 1-8% off the Seoul four.
- **Track rules:** adds 0 rows and removes 0. D4 ("a free click picks the quickest slot") and E34 (cut slots skip new
  crossovers, except end moves) are enforced unchanged. A skipped end gap could not have won, so E34's exception still holds.
  Goals: nothing becomes less true (no new refusal or rollback). The plan serves Performance 1.

## Changes
- **net/cycle.rs**
  - `Pass::new`: move its backward aim loop (layers to `(StopNodes, rest)`) into one helper, used by `Pass::new` and by the
    new `Network::cycle_floor`, so there is one copy of the floor.
  - New `Network::cycle_floor(c: &CycleRuns) -> Option<f64>`, for open lines only (not `c.one_way`, not
    `stops_closed(c.runs[0])`): it builds the layers as `Pass::new` does and returns the rest at the first stop layer (the
    sum of hop floors plus the two terminus stands). None for loops, so they are never skipped.
  - `HopBounds`: add a scoped share. `HopBounds::scoped(net, f)` keeps one for the length of `f`, tagged with the
    network's address. `route_cycle_search` and `cycle_floor` take that one when the address matches, otherwise a fresh one.
    The pattern is `with_bound`'s.
- **wasm/platforms.rs**
  - `route_on_track_fresh`: move its "split simple one-way stops" choice into one helper, `routing_base(net, id, d)`, so the
    floor and the route see the same stops.
  - `price_slots`:
    - Run the loop inside `HopBounds::scoped`.
    - For an end-moving candidate on the bounded path (`bounded && auto_xo && run_ends(cand) != d0_ends`) with a bound
      (`best` or `initial`), take the floor of `routing_base`'s line. Also take the floor of the pre-split `ld` when it differs,
      since the fallback proposes on `ld`. Skip only when both floors > min(`b.1`, `initial`) + 0.001.
    - A test-only counter (beside `SLOT_CUTS`) counts the skips. `skipped(i)` is not called: these are not cuts.
  - In `Bound::Off`, `bounded` is false, so S1 never runs there. That is what makes the existing Check mode its proof.
- **wasm/stop_edit_tests.rs**
  - `t6342_bounded_pick_matches`: also assert that the On click skips at least one end gap and that Off skips none, while the
    picks still match.
  - If `y_line()`'s far end is too near for a skip, add one test on `double_line()` (wasm/tests/scenes.rs): a mid-line station
    with auto crossovers on. On and Off picks must be equal, with skips > 0 On and fewer settled states (`take_search_counts`)
    than Off.
- **wasm/load_timing_tests.rs**
  - New ignored test `t7139_seoul_click_states`, on her save
    (`artifacts/trainworld/scratch/discord-seoul/fetched/trainsworld-seoul-day-113.save`, loaded by
    `mend::mend_tests::load_real` as `load_timed` does), under `with_bound(Bound::On, ..)`.
  - Clicks: the four targets (line 14 node 91, 14/715, 15/91, 14/184). Then, per rail line, the first and middle station its
    path passes at tier 1, as `artifacts/trainworld/scratch/d7139b/endslots.mjs` picks them.
  - Each click is undone after. Print per click: result code, states settled, end gaps skipped, and a digest of the line's
    `(path, back, runs)`.
  - Run it on the untouched tree first and save the output, then again after the edit. **Stop rule:** any digest or result
    differs from the first run. Report that, don't tune.

## Readers, from a search
- **`HopBounds`** (owner net/cycle.rs): cycle.rs:524 struct, :529 impl, :537 `between` cache, :659 `v_top` in `Pass::new`,
  :667 `bounds.between`, :1133 `HopBounds::new` in `route_cycle_search` (the only construction), :1216 `route_lap`, :1241
  `search_one`.
- **The aim loop / `Pass::rest`** (owner `Pass`): cycle.rs:617 field, :661-673 built, :705 stored, :730-732 `rest`, :842 and
  :965 pushes in `search`.
- **`price_slots`** (owner wasm/platforms.rs, the only slot pricer): platforms.rs:845, :846 (Check mode On and Off), :861,
  :910 `route_on_track` inside it.
- **`choose_runs_in` callers** (all go through `price_slots`): lines.rs:534-535 (`choose_runs_cost`), :1167 `best_runs`;
  order_table.rs:469, :477 (`quickest_runs`, with `initial`); platforms.rs:986, :997, :1453, :1563, :1576.
- **`route_on_track` callers** (the split helper's readers): platforms.rs:752 `route_existing`, :910, :1048
  `plan_removal_ops`, :1267 `commit_order_body`.
- **Search counts:** cycle.rs:1050 `take_search_counts`, read in stop_edit_tests.rs:160-262 and detour_tests.rs:151-196.

## Deletes
- Nothing goes. The repeated `HopBounds::new` per candidate becomes the scoped share inside `price_slots` (still new
  elsewhere).

## What the player will see
Adding a stop to a line that already runs through the station is faster: on her Seoul save, about 0.5-2.5 s now, with most of
that expected to go. Every stop lands where it does today, on the same route. The slow Seoul clicks (Yongsan, Geumjeong,
Daebang, stations beside a line on other tracks) stay about as slow. One changelog item: "Adding a stop to a long line is
faster" (area: the closest edit-speed one; `tools/changelog.py add`).

## Not asked for
- None in the build. Two questions are already with her through the orchestrator: the one-direction "stays on route" marker,
  and Dangjeong placed as a new end after Seoul.

## Edit time and derived state
- **Edit time ok.** S1 adds at most two floors per end-moving candidate (two per click, four with a split). Each is a sum of
  cached hop floors. There is no whole-world scan and no cache is skipped. S2 removes repeated hop searches.
- **Derived state: none stored.** The shared `HopBounds` lives for one `price_slots` call on an unchanging `&Network`, is
  matched by address, and is dropped at the end of the call.

## Production files
- `trainworld/sim/src/track/net/cycle.rs#Pass::new#HopBounds#route_cycle_search#cycle_floor`
- `trainworld/sim/src/track/wasm/platforms.rs#price_slots#route_on_track_fresh#routing_base`
- `trainworld/sim/src/track/wasm/stop_edit_tests.rs#t6342_bounded_pick_matches`
- `trainworld/sim/src/track/wasm/load_timing_tests.rs#t7139_seoul_click_states`
- Read only: wasm/order_table.rs, wasm/lines.rs, net/propose.rs.

## Done command and tests
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`. The default `Bound::Check` prices every slot
  bounded and unbounded and asserts the same pick (platforms.rs `choose_runs_in`), so every stop-add test checks S1.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7139_seoul_click_states -- --ignored --nocapture`, before
  and after the edit. Digests are identical, and settled states for each click are reported as a percent of master's.
- `node trainworld/checks/gates.mjs --change refactor`
- Fixtures: `y_line()` (stop_edit_tests.rs) and `double_line()` (wasm/tests/scenes.rs, reached as `test_util::scenes`).
- Budget: "Edit speed" row with the Rust suite. Ask the orchestrator for 1 `edit_bench` NYC run; the NYC figure diff
  should show no change.

## Estimate
- Similar work: T-7101 (search work cut in the order table, +26/-17 lines) took 43 min from launch to landing
  (launches.jsonl:1701, landings.jsonl:1209). T-7103's Seoul probe run took 38 min.
- This one is about +70 lines plus two tests and the before-and-after Seoul run: **60-75 min, Gemini Neon** (track work).

VERDICT: simplest
edit time ok
derived state: none
visible: easy stop adds faster, every placement and route unchanged; the Seoul four unchanged
gaps: the Seoul four (cap-decided, her question); the marker and Dangjeong asks (hers, filed by the orchestrator)
