# T-5682 design: the stop-marker refresh back to master speed (read-only, 2026-12-08)

Design round for the built, uncommitted tree t5682 (`git -C .tw-trees/t5682 diff`). Nothing built or run; counts read
from the code (master bcd1678e1 plus the tree's diff). Timing it answers: artifacts/trainworld/review/t5682-stoptiers-2026-12-08.md
(NYC line "2", 49 stops: stopTiers 14.7 ms against master 4.4 ms, bar 1.10x). Advisor not called.

## 1. Where the 10 ms goes

Per `stop_tiers` call on an open line (lines.rs `stop_tiers_with`), the tree computes the three loop offers once before the
node loop. Their cost on a long open line:

| tier | function (route_search.rs in the tree) | per refresh |
|---|---|---|
| 5 close | `close_offer` | **always** 1 `route_existing` = 1 `route_on_track`, ungated |
| 7 turn | `turn_offers` | 1 `line_cycle_cost`, 2 `loop_back` (one per end, as master), then 1 `route_existing` per end **only where loop_back finds a round** (0-2) |
| 8 unturn | `unturn_at` | no routing |

Inside the one close dry run, on the 50 stops `stops + [stops[0]]`:
- `set_stops_data` -> `edited_stops` with a fresh `HopMemo::new()`: about 50 stop-to-stop hop searches (`find_hop`), none shared.
- `route_on_track`: `moved` and `same_r0` are false (a stop was added), so `simple_split` -> `edited_stops` again: about 50 more.
- `CycleInput::route` -> `route_cycle` on a closed two-way line: lap 0 searched in circle and balloon mode, each with the
  held-then-free tries (`route_one`) from every start entry (`search_one`), and lap 1 when lap 0 closes. On a line whose ends
  are stubs no circle closes, so these searches run until they give up: the costliest case.
- When `route_cycle` gives None: `route_runs(false)`, then `(true)` if needed, each routing run 0 and run 1 stop to stop
  (`route_hops_t`, about 100 hops, no memo). `fits` is always true here (`moved` false), so the first succeeds; then
  `close_offer` refuses on `loop_kind != Circle`.

Master's tier 5 (`close_path`) was `route_memo` on the scan's own `HopMemo::for_stop_scan`, whose per-stop path trees tiers
1-4 build anyway: only the closing hop was new. So the extra ~10 ms is tier 5's full writer route, run on every refresh of
every open line: about 100-200 uncached hop searches plus a failing `route_cycle`. Tier 7 adds the same only on lines with a
loop of track at an end (not likely on "2", whose ends are stubs; if the timing below still misses, that is where the rest is).

## 2. Why the two suggested shapes don't work here

- **Once per line per network edit.** The app already asks once per world state per line (app/src/map/stopMarkers.ts:368, the
  `seenWorld` check), and the world is replaced on every worker state (workers/clockClient.ts:991), which follows every edit.
  In stop editing every click changes the line itself. A cache would only hit the review's probe (12 calls on one world)
  and leave every refresh a player sees at 14.7 ms. Not worth building.
- **An exact cheap filter before the dry run.** close_offer refuses on `back_over` (counts by edge id), `loop_kind` (of the
  routed lap) and partway reversals (of the routed lap). On double track, run 0 uses one track and the other is free of its
  edges everywhere, so no edge-based pre-check can refuse anything on NYC; the refusals come from the lap kind and reversal
  count, which only the router knows. The worker's `loop_back` gate failed the ring tests for the same reason (an open line
  on a double-track ring ends on its turnback track). Any filter strong enough to help is a second search kept in step with
  the router.

## 3. The change: the loop tiers are their own read, asked right after the marker tiers

Simplest model: the marker refresh does no loop routing at all; the loop offers (the same dry runs, unchanged) are a second
read the app makes as soon as the first answers. The marker colours come back at master speed or better; the loop hints
(hover words, right click) are in about 10 ms later, and the right click already waits for fresh tiers (`loopAt` /
`tiersFresh`, stopMarkers.ts:1278-1305).

**Invariants (state them in the code doc comments and the test):**
1. Parity, unchanged: tiers 5, 7, 8 are each the dry run of their click (`close_offer` via `set_stops_data`, `turn_offers` via
   `turn_data`, both through `route_existing`; `unturn_at` from stored lap 0).
2. One chain: for every station n, `stop_tiers(n)` == `loop_tiers(n)` where that lists n, else `marker_tiers(n)`. All three go
   through the one precedence chain of `stop_tiers_with` (10, 7 mid, 6, 5, 7 end, 8, 0, ...), never a copy of it.

**Rust, sim/src/track/wasm/lines.rs** (route_search.rs unchanged from the tree):
- Move the three offers into a small struct `LoopOffers { turn_at, unturn_at, can_close }` built by one function
  `loop_offers(net, line)` (the tree's three calls, plus the `memo.tram |= line_tram` line stays at the top of the chain).
- `tiers_in(&self, line, memo, loops: Option<&LoopOffers>)` is today's `stop_tiers_with` body; with None, turn_at is empty,
  unturn_at None, can_close false. Factor the head of the chain (port clash through `unturn_at`) into one fn so
  `loop_tiers` can ask it for the line's stops only.
- `stop_tiers` / `stop_tiers_with`: unchanged signature and answer (= `tiers_in(.., Some(&loop_offers))`). Every existing
  test, `turn_end`, and checks/t3021-loopback.mjs keep reading it.
- New `#[wasm_bindgen] marker_tiers(line)` = `tiers_in(.., None)` with the scan memo; new `loop_tiers(line)` = for each distinct
  line stop, the head of the chain with the offers, keeping triples whose tier is 5, 7 or 8 (`[n, tier, -1]`).

**App:** workers/clockQueries.ts (two entries), workers/protocolEdits.ts:571 (two query kinds), workers/clockClient.ts:90
(`STOP_READS`), map/stopMarkers.ts:431: ask `markerTiers` where it asks `stopTiers` now; in its `.then`, apply them, then ask
`loopTiers` under the same `asked` guard and lay its 5/7/8 over the worker tiers. `tiersFresh()` is true only once
`loopTiers` for the same stops is in, so `loopAt` keeps waiting as it does today. The estimate never offers a loop (T-4223), so
nothing flickers.

**Tests:** none changed. One new in turn_tests.rs, beside the plan's parity test on `teardrop_tail`: for the line there and for
the ring of route_tests (`ring_fixture`), `stop_tiers` equals `marker_tiers` overlaid with `loop_tiers` (invariant 2). The two
ring tests (`the_first_stop_closes_and_opens_a_loop`, `a_long_stretch_without_stops_still_closes`) read `stop_tiers` and stay
green unchanged; no `loop_back` gate is added.

**Docs:** R36's code column gains `wasm/lines.rs` `loop_tiers`; its check column the new test. stopMarkers.ts's top comment
names the two reads.

## 4. What it should measure, and what it does not fix

- `markerTiers` does a strict subset of master's `stopTiers` work (master also ran `turns` with its two `loop_back`s and
  `close_path`), so it should come in at or under master's 4.4 ms. The orchestrator's probe (review scratch probe.mjs)
  times `markerTiers` against master's `stopTiers` for the 1.10x bar, and reports `loopTiers` beside it (expect about 10-12 ms
  on "2").
- Worker time per edit is about the tree's (the dry runs still run once per world state). The gain is that the markers no
  longer wait for them. If worker time per edit later matters, ask `loopTiers` only when the pointer first rests on, or right
  clicks, a stop of the line (the offers sit only on line stops); and pass the scan memo through `set_stops_data` /
  `simple_split` (same answers by the memo's contract, route_tests:389-435) to drop the ~100 uncached hops. Neither is needed
  for the bar.
- If the probe still misses after this, the remainder is in `marker_tiers` itself, not in the loop work: compare it with
  master's chain minus `turns`/`close_path` before changing anything else.

## 5. Cost

- Files: sim/src/track/wasm/lines.rs; app/src/workers/clockQueries.ts, protocolEdits.ts, clockClient.ts; app/src/map/stopMarkers.ts;
  sim/src/track/wasm/turn_tests.rs (one test); docs/track-rules.md (R36 columns).
- About 45-60 min for a Neon builder on top of the tree (Rust ~40 lines, app ~25, one test), plus one `agent_cargo.py wasm`
  for the typecheck and one run of checks/t3021-loopback.mjs. No route or figure moves; no money code.
- Budget row: App logic (typecheck + 1 game run). The timing is the orchestrator's probe.

## Brief for the build worker (on top of the t5682 tree)

1. Invariant: every loop tier is the dry run of its click (unchanged), and `stop_tiers` == `marker_tiers` overlaid with
   `loop_tiers`, all through the one precedence chain of `stop_tiers_with` (factor its head; never copy it).
2. In wasm/lines.rs: `loop_offers` -> `LoopOffers`; `tiers_in(line, memo, Option<&LoopOffers>)`; `stop_tiers`/`stop_tiers_with`
   keep their signature and full answer; add wasm `marker_tiers` (no offers) and `loop_tiers` (stops whose tier is 5/7/8).
3. App: stopMarkers asks `markerTiers`, then `loopTiers` under the same `asked` guard and lays it over; `tiersFresh` waits for both.
4. Change no existing test; add the overlay test in turn_tests.rs on `teardrop_tail` and the ring fixture. No `loop_back` gate,
   no cache, no new filter in close_offer or turn_offers.
5. Report: ask the orchestrator to time `markerTiers` (bar 1.10x of master `stopTiers`) and `loopTiers` on NYC "2".
