# T-6123 plan: a stop click prices every slot (and every platform, as it already does)

**Second plan check's fixes, folded before launch (orchestrator 11, 12-11; notes/T-6123-check2.md, PASS WITH FIXES):**
(1) `cycle_tests.rs` `t5415_settle_cap_per_call` calls `route_cycle_in` twice: pass `f64::INFINITY`. (2)
`wasm/crossovers.rs` `PendingLineEdit::Via` (about :2196) calls `route_via_cand`: pass `f64::INFINITY`; it is a
production file of this landing. (3) `route_cycle_under` filters `.filter(|cy| cy.cost_s < ub)`, and `route_lap` adds
`dwell_s` to the balloon's bound only for `LapMode::Either`, so nothing at or over `ub` is ever returned. (4) The
`passed_slots` doc in lines.rs drops its "E22 pass-through" mention.

**Call before build (12-11, orchestrator 6, her answer to a-2026-12-11-4: "yeah this is fine, build with speedup"):**
option (b): the bounded search is part of this landing, not a follow-up. Each search takes the best round trip found so
far as its upper bound (`search` already takes `ub`) and stops once it can't beat it; the answer is unchanged. A test
shows the bounded and unbounded searches pick the same slot on the plan's fixtures.

**Orchestrator 6's call on the open point (12-11, decided, told to her):** option (1): build as this plan says (exact
everywhere, the bound on waypoint passes only), and the worker reports NYC line 1's click and Sort stops times from the
same run against master. If clicks are slow enough to feel (over about 0.3 s), option (2) follows as its own task with
its lie written in DECISIONS. The plan's `Ask Anita:` line is settled by this call.

**What the call gets (re-planned 12-11 on master eaf3b1200, after the Neon check T-6123-check.md):** the bound is
exact and simple where a search has no fallback: a waypoint's pass on existing track. For stop clicks and Sort stops it
is not. A slot the bound cuts on existing track may have no existing-track cycle at all, and today's pricing then tries
it with a newly laid crossover (`choose_runs_in`'s `res =>` arm), which can win. Proving it can't needs a floor under
the crossover planner, and the planner's own search gives none: it charges a crossover each time a cycle crosses it but
prices it once (`propose::recount`), so a bounded planner can cut a cycle the unbounded one returns. So this landing
builds the deletion and the bound in the router, and uses it for waypoints; stop clicks and Sort stops stay unbounded
(exact, about 10x today's searches on line 1) until she picks below.

Ask Anita: a stop click or hover on her NYC line 1 will take about 0.4-0.8 s natively after this landing (about 10x
today), Sort stops several seconds. Speed it up how? (1) leave it exact and measure first (my pick); (2) bound it on
existing track: same answer except where the quickest place for the stop needs a new crossover and the bound already
ruled that place out on existing track, +30-45 min; (3) an exact bound: a new router mode pricing every possible
crossover free as a floor, +80-100 min, saving unmeasured and maybe none (see "Edit time").

Read-only: nothing here was run. Paths are under `trainworld/sim/src/track/` unless they start with `docs/` or
`trainworld/`. Rows enforced: D4 (quickest slot and platform, every one priced), R53 (waypoint in the quickest hop);
E22 and E24 go. Her words (12-11): "so i think we can just check all of them ... it's linear in cost right?"

## Simplest model and invariant
- **Invariant:** a stop click, a platform click, a shift-click, Sort stops' replayed clicks and an unpinned waypoint
  each price every candidate place (every slot of the stop order from `slot_orders`, every insert position of the one
  run in step 4, every hop for a waypoint) on the one router, and take the quickest. Nothing is cut by straight-line
  distance.
- **Bound invariant:** `route_cycle_under(c, ub)` returns exactly what `route_cycle(c)` returns when that cycle's
  `cost_s` is under `ub`, and nothing otherwise (except where the unbounded search hits `CYCLE_SETTLE_MAX`: the bounded
  one settles fewer states, so it may find the true cheapest).
- **Platforms are already all priced.** Each route search lets an Auto stop stand at any platform of the station that
  serves its direction (`Pass::stops`, net/cycle.rs). A clicked platform is the player's pick, priced once per slot.
- **Why nothing simpler:** this is the deletion of the shortcut; the pass-through slot (`stopped_at`, `passed_slots`,
  `passed_hops`) is already one of the slots, so its special inclusion goes too. The bound reuses `Pass::search`'s `ub`.

## Is the cost linear? (the edit-time question)
- **Yes, in the number of slots, not platforms.** Each slot is one whole-line route search in `choose_runs_in`, plus
  `autofill_in`'s `plain_cycle` where the station is on one-way track (E23, 2 more per slot). A station's platform
  count doesn't enter. An open line of n stops has n+1 slots, a circle 2(n-1), an exact line's one-run insert up to
  n+1 per run, a waypoint n-1 hops per run.
- **Her NYC line 1 (49 stops):** 50 slots against 5, about 10x. Today (notes/T-5686.md, T-5687.md, native): hover
  0.04-0.07 s (9-10 searches), click 0.10-0.15 s (11-12), waypoint 0.06-0.08 s (8), Sort stops 0.39-1.47 s (190-287).
  After: hover and click about 90-110 searches, 0.4-0.8 s; waypoint 50-100, 0.1-0.2 s before the bound; Sort stops
  about (2n+1)/15 = 6-7x, several seconds, up to about 9 s. Slower in the browser.

## Places that change
- **wasm/route_search.rs:** `shortlist` and `SHORTLIST_K` go. `slot_orders` stays as the whole candidate list.
- **wasm/lines.rs `slot_cands`:** candidates are `slot_orders` as they are; the `stopped_at` push goes. Doc comment
  drops "four straight-line-nearest". Readers `sort_stops`, `one_way_stop`, `best_runs` unchanged.
- **wasm/platforms.rs `plan_click`:** step 3's bases are every `slot_orders` order (the pass-through-first list, its
  comment and the literal 4 go); step 4's `shortlist_run` keeps every position that passes `no_adj` (the pass/rest
  split, the `passed_slots` call and the literal 4 go; rename it `run_inserts`); comments at :974-975 and :1023 lose
  "shortlist". `choose_runs_in` unchanged (unbounded, see the call).
- **wasm/vias.rs:** `run_hop_cands` returns every hop, `prefer` first (the sort, the truncate, `passed` and `via_xy`
  go); `via_slot` loses `passed_hops`, `fwd_passed`, `ret_passed` and `via_xy`; doc comments on both (and :244, :246)
  say "every hop". `route_via_cand` takes `ub` and passes it on only when `cr.no_partway` is false: its retry without
  `no_partway` must follow a real "no cycle", not a cut. `via_slot` Pass 1 bounds each `route_via_cand` by the best's
  `cost_s - 0.001` when the best keeps its return (`keeps_back`), else infinity: a candidate wins only below that
  (`c < b.1 - 0.001`), and a `keeps_back` one beats a best without it at any cost. Pass 3 (`propose_cycle`) stays
  unbounded (the `recount` reason above). Hop order unchanged: reordering would change which of two hops within
  0.001 s wins, since that window isn't transitive.
- **net/cycle.rs:** `route_cycle_in`, `route_lap`, `search_one` take `ub` in the router's own seconds (what
  `Cycle::cost_s` counts, tie-breaks included). `search_one` passes min(best so far, ub) to each start's
  `Pass::search` and to `propose_on`. A loop's lap 0: the circle search gets `ub`, the balloon search `ub + dwell_s`
  (`route_lap` compares kinds on `real_cost_s`, one dwell more for a circle, so a cut on either side keeps the pick);
  lap 1 gets `ub` minus lap 0's `cost_s`. New `route_cycle_under(c, ub)`; `route_cycle` and `propose_cycle` call in
  with infinity. Test-only `#[cfg(test)]` thread-local `Bound` (On, Off, Check; default Check), read by
  `route_cycle_under` (Off gives infinity) and by `via_slot`, which in Check prices unbounded and bounded and asserts
  the same pick (skipped when either reports `capped`). It stays as the bound's standing check; name it in the report.
- **wasm/scan_tests.rs `edit_scans_real_nyc`:** runs with `Bound::On`; the stop hover, stop click, waypoint and sort
  rows reset by the file's own rule (max(2n, n + 10) of the passing run) with dated counts; the head comment says these
  four phases scale with the line's stops by her 12-11 answer. The hover assert becomes: more than 12 route searches.
  After the budgeted phases it repeats the waypoint phase with `Bound::Off` and prints its seconds beside the bounded
  ones (`T6123 waypoint unbounded`), no budget: the same-run comparison.
- **Docs:** track-rules.md: E22 and E24 rows go, D4's row loses its target mark (Part A at :37 has none);
  track-and-service.md :1615, :1666, :1756 ("straight-line nearest up to four", "four hops nearest", "four
  straight-line-nearest slots"); ui-building.md :1216 ("four straight-line-nearest insertion slots").

## Readers (grep on master eaf3b1200)
| Thing | Owner | Readers |
|---|---|---|
| `shortlist` | wasm/route_search.rs:301 | lines.rs:1469; platforms.rs:919, :996 (all go) |
| `SHORTLIST_K` | wasm/route_search.rs:297 | vias.rs:154 (doc), :193, :195, :267, :279 (all go); track-rules.md |
| `slot_orders` | wasm/route_search.rs:280 | lines.rs:1469, platforms.rs:915 (stay, now whole) |
| `slot_cands` | wasm/lines.rs:1460 | lines.rs:158 (`sort_stops`), :605 (`one_way_stop`), :1176 (`best_runs`) |
| `stopped_at` | wasm/lines.rs:1615 | lines.rs:361, :941 stay; :1470, platforms.rs:914 go |
| `passed_slots` | wasm/lines.rs:1584 | lines.rs:1620 (`stopped_at`) stays; platforms.rs:981 goes |
| `run_hop_cands` | wasm/vias.rs:160 | vias.rs:285, :289 |
| `route_via_cand` | wasm/vias.rs:225 | vias.rs:113 (unbounded), :314 (Pass 1, bounded) |
| `route_cycle_in` | net/cycle.rs:907 | cycle.rs:847 (`route_cycle`); propose.rs:248 (`propose_cycle`, infinity) |
| `route_lap` / `search_one` | net/cycle.rs:969 / :991 | :918, :924 / :914, :970, :972 |
| `route_cycle` | net/cycle.rs:846 | cycle.rs:221, :227, :875, :899; vias.rs:229, :234 (now `route_cycle_under`) |
| `choose_runs_in` | wasm/platforms.rs:502 | :579, :590; lines.rs:159, :623, :624, :1177; platforms.rs:946, :1079, :1108 |
| Scan budgets | wasm/scan_tests.rs:15-26 | :128 hover assert; :29 `MOST_SECS` |
| Rule text | docs/track-rules.md:117, :120, :127 | track-and-service.md:1615, :1666, :1756; ui-building.md:1216 |

Deletes, besides those: the three literal `4`s that copied `SHORTLIST_K` (lines.rs:1469, platforms.rs:919, :999).

## The Neon check's fixes, point by point
- **ub callers and files:** folded (net/cycle.rs above). net/propose.rs doesn't change: `propose_cycle` passes infinity.
- **Tie-break slack and the 0.001 s window:** holds, for stop clicks only. They rank on `line_cycle_cost`, which drops
  `Pass::stops`' tie-breaks (up to 1.51 s per unpinned stop), so their bound would be best + 0.002 + that room. Needed
  in (2) or (3) only. Waypoints rank on `cost_s` itself, tie-breaks in, so best - 0.001 is exact. Dwell: folded.
- **Proposer fallback on cut slots:** holds and goes further. Telling "cut" from "no cycle" in `route_on_track` isn't
  enough: a cut slot may still have no existing-track cycle, and a bounded `propose_cycle` can miss a cycle the
  unbounded one returns (`recount`). That is why stop clicks stay unbounded here.
- **`keeps_back` guard:** folded.
- **Line numbers, vias.rs:244/246 comments, Part A mark, named equivalence test:** folded; the test is the Check mode.
- **Ordering (trap 2):** for waypoints it holds in part: hops before the best are each a new best and save nothing.
  Not fixed: the phase is about 0.1-0.2 s. For (2): price the straight-line-nearest slot first, then bound each other
  slot by min(best + 0.002, that seed's cost + 0.001 x (slots + 2)): the margin leaves a gap over 0.001 s between the
  seed and every cut slot, so cutting can't change which of two near-tied slots wins (`beats_choice`'s 0.001 s window
  isn't transitive).
- **autofill_in per slot (trap 3):** holds; not bounded. It builds candidates (which leg a one-way station is served
  on), and bounding its `plain_cycle` would change that pick. Costs 2 searches per slot for a station on one-way
  track; not in the scan fixture.
- **Same-run timing (4b):** folded: the scan test's unbounded waypoint repeat.

## What the player will see
A stop, platform or waypoint clicked onto a long or winding line goes where the round trip is quickest, even when that
place is far down the stop list; before, only the four places nearest in a straight line were tried, so it could land
in a slower one. Sort stops can find a quicker order. Hovering and clicking stations on long lines takes longer: about
ten times today's work on a 49-stop line, Sort stops several seconds. No new player text. One changelog item (area:
lines, `--fix`).

## Edit time
Slower, by her choice: linear in the line's stops, quadratic-ish for Sort stops. No whole-world scan is added. The
bound's saving is unmeasured: the router's floor (straight line at the fastest speed, `Pass::rest`) is loose on a
long line, so a cut search still runs most of the line before its floor reaches the best, and only a far slot stops
early. The waypoint repeat gives the first number.

## Derived state
None. Candidates and bounds live for one call; nothing is stored.

## Odd old number (for the orchestrator)
`choose_runs_in` ranks existing-track slots on `line_cycle_cost` (no tie-breaks) but crossover slots on
`Cycle::cost_s`, which keeps up to 1.5 s per stop of tie-breaks (`unaimed`): on line 1 a crossover slot can look over
a minute dearer than the same cycle priced the other way. Not changed here.

## Production files
- `trainworld/sim/src/track/wasm/route_search.rs#shortlist` (deleted, with `SHORTLIST_K`)
- `trainworld/sim/src/track/wasm/lines.rs#slot_cands`
- `trainworld/sim/src/track/wasm/platforms.rs#plan_click`
- `trainworld/sim/src/track/wasm/vias.rs#run_hop_cands#via_slot#route_via_cand`
- `trainworld/sim/src/track/net/cycle.rs#route_cycle_in#route_lap#search_one#route_cycle_under`
- Tests: `trainworld/sim/src/track/wasm/scan_tests.rs#edit_scans_real_nyc`; the Check mode in net/cycle.rs and vias.rs
- Docs: docs/track-rules.md, docs/track-and-service.md, docs/ui-building.md.
- Overlap: route_search.rs and platforms.rs call `return_path`/`back_path` in net/paths.rs, which t6107 changes
  (compile risk only). route_search.rs is also in T-6120 (different function). net/cycle.rs: check launches for a
  router task in flight before starting.

## Done command and tests
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (clicks land differently: her 12-08 rule; the
  Check mode compares bounded and unbounded on every waypoint fixture, loops included)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test edit_scans_real_nyc -- --nocapture`: report the
  four phases' seconds and route-search counts, old and new, and the waypoint's bounded and unbounded seconds.
- `node trainworld/checks/gates.mjs --change fix`
- Fixture: the real NYC save in edit_scans_real_nyc (line 1, station 38), already in the test. No new scene.
- **Stop rules:** a phase past the 10 s backstop: stop and report the times (don't raise it). A Check-mode assert
  fails, or a test that pinned a slot choice fails: stop and report (test, expected, got, which is right).
- Budget rows: "Trip figures, sim" plus "Edit speed": ask the orchestrator for one `edit_bench` NYC run on the tree.

## Estimate
About 90-120 min, Gemini Neon. Similar: T-5877 (waypoint shortlist onto the router, +167/-180, 93 min launch to
landing); T-5686 (a deletion, +171/-272). This is about +90/-110 lines plus the budget reset and four doc passages.
Her (2) adds 30-45 min; (3) 80-100 min.

Shared owner with T-6120? No (see T-6120-plan.md); two landings, either order.

VERDICT: simplest
edit time: slower by her choice, about 10x route searches per click or hover on NYC line 1, Sort stops about 6-7x
derived state: none
visible: clicks and waypoints land in the quickest place on long lines; longer waits on long lines
gaps: an exact bound for stop clicks needs a crossover-planner floor the router lacks; her pick of (1)-(3) is open
