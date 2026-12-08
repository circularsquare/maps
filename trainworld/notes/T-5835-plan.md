# T-5835 plan: flyovers at 5% ramps, cheap checks at each spot, one full check per chosen flyover

**Her calls, kept:** the flyover starts at the click, it takes the fastest shape that fits and goes slower only when the faster one doesn't fit, ramps may be 5% through the one grade rule, and the 8-try cap stays. Her 12-08 rule: no plan is approved that brings edit time back.

## Simplest model and invariant
- **Model:** the search filters spots and shapes with cheap tests that depend only on the spot or the shape. The full checked sketch runs only on the candidate the search picks. If that candidate fails, the search moves on to the next one. It stops at 8 tries in all across every speed, and stops at once when the failure is one no other candidate can avoid.
- **Invariant:** the flyover the search returns is exactly what gets laid. Nothing after the search can refuse it. The leg's ramp length is stored once, on the leg (`EdgeData::ramp`), and the search, the saved leg, the check and the preview all read that one value.
- **Edit-time invariant:** each junction runs at most 8 checked sketches and at most 8 ramp checks, whatever the speed. The usual case is 1 checked sketch, the same as today.

## The late refusals and where each goes (flyover.rs)
1. **The split at J3 fails** (:631, `split_plan`, net/paths.rs:1418-1431): J3 is on one of the branch's own ramps (:1429) or within 5 m of a piece end (:1418). It depends on the spot only, so it moves into the spot filter.
2. **J3 lands at another level** (:632-634): the branch is on a viaduct or in a tunnel there. It comes from the same `split_plan` call, so it moves into the spot filter too.
3. **The J3 snap** (paths.rs:1421-1428, :1476-1478): `split_plan` moves J3 by up to 2 m to a piece boundary, or to the end of an arc. The leg is drawn to the point before the move (:503), so the heading at J3 is off and the edit fails its check. This depends on the spot only and goes into the spot filter: a spot whose split node is more than 1 cm from the point asked for is skipped.
   - I chose skipping over taking the node's position. An arc-end move can shift J3 by many metres and change its heading, and the leg's near side (:563-564, :599) was built for the old tangent.
4. **Water under a leg that `ramp_levels` laid**: today only `ramp_leg` tests water (:146-149). It depends on the shape only, so it moves into `ramp_levels` through the same `bridge::water` helper. The `spans` closure (:143-151) becomes one function that both call.
5. **The whole edit fails its checks, or moves cross at J or J3** (:312-320; :268-276 for the flying split): this is the full checked sketch. It is the only expensive check and runs only on the chosen candidate (see "The full check" below).
6. **`edge_data(e)?` (:661) and `keep_one(..)?` (:668)**: guess, neither can fail on a fresh route. They are part of building the candidate; if one fails, the candidate fails like a refused check.

## What the player will see
- With ramps on, an automatic flyover's ramps are 160 m per level (5%) at the default 80 km/h flyover target, down from 200 m.
- The crossing leg needs about 40 m less room on each side of the crossing, so more shallow or crowded branches get a flyover.
- When the first spot can't be built (J3 on the branch's own ramp or viaduct, a leg over water), the game tries the next spot or a slower speed instead of going flat.
- A junction that still goes flat shows "No room for a flyover here", as now.
- Above a 128 km/h flyover target, ramps follow the track tool's rule: 200 m at 160 km/h, 250 m at 200 km/h.
  - Above 160 km/h that is longer than today, so very fast targets may drop 20 km/h sooner.
- New: a junction gets 8 ramp tries in all across speeds. Today it gets 8 at each speed. Where the first 8 shapes that fit can't ramp at all (crowded crossings at both levels), the junction now goes flat where today it might find a slower flyover. With 5% ramps and the water and J3 tests now done earlier, fewer tries fail, so I expect this to be rare (guess).

## Changes (sim/src/track/wasm/flyover.rs unless named)
- **Ramp rule, one copy:** each aimed speed gets `m = ramp_for(aim_kmh, kind.ramp_floor())` (params.rs:129), the track tool's own rule.
  - The shape fitting (`leg`, `ramp_levels`, `ramp_leg`) runs inside `geom::with_ramps(Ramps::of(stored_ramp(m, kind), kind))`, set once per speed in the loop over speeds. That is exactly what `edge_ramps` gives the laid leg (net/store.rs:12, validate.rs:92).
  - The two scopes at :355 and :381 go.
  - `RAMP_ROOM` becomes `ramp_room(m) = m + WATER_STEP + 22`, read at :516, :519 and :591.
  - The leg's `ramp:` at :687 stores `stored_ramp(m, kind)`.
- **Spot filter:** `split_plan(e, t)` runs once per spot, at the spot's first shape that fits (the first `found` at :616), before a try is counted or a ramp is checked.
  - Doing it at that point, and not at every spot that passes the angle test, keeps the cost negligible. It runs only on spots that would go on to a ramp check, and a ramp check costs far more than this one fit of one branch piece.
  - Err, another level, or a node moved more than 1 cm: the search skips the rest of that spot's shapes (`continue 'search`), with no try counted.
  - On a pass, the candidate keeps `(nd3, first3, second3, fwd3)`, so the build doesn't call `split_plan` again.
- **One try counter per junction:** `tries` moves out of the speed loop (:534 goes above :472). A try is a shape that reaches the ramp check, as today. A try whose ramp passes goes on to the full check without being counted twice. At `tries == RAMP_TRIES` the junction stops.
- **J-side refusals:** the ones known before the loop return before it, as today: no 3-way node, a platform, already flying, not double rail (:366-377), no pairing at J (`joined`, :450), no probe (:405). The search's cheap stages don't run for them.
- **The full check:** the build (:635-707) moves into `build_flyover(cand)`. When a shape passes `ramp_levels` or `ramp_leg` (:618), the search leaves the per-speed ramp scope, builds the candidate, and sketches its ops with checks on top of the route already sketched (:256 and :299; turns.rs:71 nests sketches the same way). Then it checks `junction_crosses` at J and J3, and unsketches.
  - **Passes:** the search returns the built plan.
  - **Crossing at J or J3:** the search ends and the junction goes flat. Every candidate lays the same J side: the same pieces and ids, the same `Conns` from `joined`, and a leg that always leaves J along the main toward the far side (:491, :495). J3's pairing comes from `plain_out` and the route's own ways (:694-702), not from the spot. Guess, from reading. If the worker finds the move places at J depend on the leg's shape, it stops and reports before landing.
  - **Any other failure:** `*ids` goes back to its value before the build, and the search goes on to the next shape or spot, then the next speed.
  - **Ids:** `j3`, `e3b` and `leg` are allocated once per junction, at the first build, and reused by every candidate. They are released only when the junction goes flat. That way nothing is allocated or released while a sketch is applied.
  - **Ramp scope:** the build and the check run outside the per-speed scope, as today's check does, so the check reads every edge's stored ramp and nothing from the search.
- **Borrows:** the `leg` closure (:500) takes `net` as an argument instead of capturing it. The read of the network is scoped to one spot and its shapes, and dropped before the check, which writes to the world.
- **with_flyovers:** its two blocks (:264-288, :310-331) lose their sketch and crossing checks and just add the returned plan. `flyover_fell_back` still counts each flat junction.
- **draw.rs:399** (the preview's curve label on the leg) fits each leg with that leg's own ramps. `route_legs` becomes `Vec<(Vec<Pi>, Ramps)>` (wasm.rs:100).

## Deleted
- The `RAMP_ROOM` constant.
- `Ramps::exact(RAMP_PER_LEVEL)` at flyover.rs:355, :381 and draw.rs:399.
- The refusals at flyover.rs:630-634, and the second `split_plan` call at :631.
- The sketch-and-cross blocks at flyover.rs:268-276 and :312-320.
- The `tries` reset per speed at :534.

## Readers (found by search) and owners
- **`RAMP_PER_LEVEL` for flyovers:** owned by `ramp_for` plus the leg's stored `ramp`. Readers:
  - flyover.rs:22, :355, :381, :687;
  - draw.rs:399;
  - params.rs:115-116 (a comment that says flyovers use it: fix it);
  - docs/track-and-service.md:243 and :617-619.
- **`RAMP_TRIES`:** flyover.rs:41 (its doc comment becomes "across every speed"), :539, :621.
- **`route_legs`:** owned by `with_flyovers`. Readers: wasm.rs:100 and :391, route.rs:111, flyover.rs:282 and :326, draw.rs:398.
- **Flat-junction count:** `flyover_fell_back` (:290, :305, :330), read by `route_flyovers_flat` and clock.worker.ts:831. Unchanged.
- **Docs:**
  - track-and-service.md:617-619 gives 234.5 m; at 5% it is 194.5 m.
  - :641-646 (the "no room" list) is now judged per candidate, with 8 tries in all.
  - The measured lengths at :633-635 go stale: re-measure from the t3169 and t3188 printouts.
- **Wiki:** no page states the flyover ramp length (searched).
- **Pricing:** the rule is unchanged, and `trial_light(op)` (draw.rs:328) prices the same ops.
- **Saves:** legs already laid keep their stored ramp (0, meaning 200 m). Nothing is re-derived on load.
- **Other settings:** left-hand running goes through `net.right_hand` (:422, :666, :694), and the one-way legs are built as before. Flyovers stay rail and HSR double track only (:237).

## Edit time
A checked sketch costs about 10-16 ms on NYC (guess, from T-4136: 1,209 ms over 77 previews). Speeds tried per junction: up to 4 at 80 km/h, 8 at 160, 16 at 320 (:469-470).

**Checked sketches per junction:**

| Case | Today | First plan | This plan |
|---|---|---|---|
| Refused before the loop (J side) | 0 | 0 | 0 |
| First chosen candidate passes | 1 | 1 | 1 |
| Chosen candidate crosses at J or J3 | 1, then flat | up to 32 / 64 / 128 | 1, then flat |
| Chosen candidates keep failing other checks | 1, then flat | up to 32 / 64 / 128 | at most 8 |

The first plan's figures are 8 tries times the speeds (4, 8 or 16), at 80, 160 and 320 km/h.

**Ramp checks per junction:** today up to 8 at each speed, so 32 / 64 / 128. This plan: at most 8. This saves time today's code spends.

**Per drag preview** (one `route_op_placed` call, J = new double-track junctions on the route):
- Route checks, unchanged: 1 at :248, plus 1 at route.rs:92 when the route has levels and this is not its last ramp length.
- Flyovers: today J; first plan up to 32J / 64J / 128J; this plan J usually and 8J at most.
- route.rs:84's loop over ramp lengths doesn't multiply this in practice. It tries another length only when route.rs:92 fails. The flyover search runs only after the route alone passed (:248), and each laid flyover passed the same check. The one way :92 can still fail after a search is a flat parting laid by `part_route` (:291), which nothing checks.
  - On that path the bound is 3 × 8J above 160 km/h (`ramp_tries` gives 3 lengths there, 2 at 160, 1 at 128 or less).
  - The first plan's bound on that path was 3 × 128J on HSR.

**In seconds:** in the worst case this plan adds 7 checked sketches per junction, about 0.1 s, about 5% of her 2.1 s edit. That happens only when every chosen candidate fails for a reason other than a crossing, which the cheap filters are there to prevent. At 160 km/h the first plan's worst case was about 0.8 s per junction, about 40%. In the usual case the cost is the same as today or less: one checked sketch, at most one `split_plan` per spot that reaches a ramp check, fewer ramp checks, and spots that fit about 40 m sooner.

## Tests and done command
Tests go in flyover_tests.rs, built from `flyover_y` (:102) and `footprint_at` (:185).
- **5% ramps:** t3188 at 5 degrees and 80 km/h.
  - The leg's stored ramp is 160, and the flyover takes less main ahead than today.
  - At a 160 km/h target the stored ramp is 0 (meaning 200 m).
  - t3169 and t3188 keep their asserts. If one now goes flat because of the across-speed cap, the worker reports it and does not loosen the test.
- **Spot filter:** `flyover_y` with a branch that goes up a level about 300-500 m out, so the first J3 that fits lands on its ramp.
  - Today: flat. After: a flyover, `route_flyovers_flat() == 0`, no moves crossing, J3 off the ramp.
  - If it doesn't reproduce in 2 runs, stop and report the shape needed.
- **One claim check:** on t3188, the nested checked sketch (route unchecked, flyover checked) and `sketch(all, true)` on the plain world both pass. This confirms the nested check refuses what today's check refuses.
- **Done command:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, then `node trainworld/checks/gates.mjs --change feature`.
  - Both are on the worker allowlist. worker_allowlist.py:267 lists `agent_cargo.py test`, and :12 and :57 let a worker run checks/ scripts by relative path.
- **Benchmark:** the worker asks for one `edit_bench` NYC run for the usual case, run by a board worker under `bench_hold.ps1`. The worst case isn't measured; its bound comes from the counts above.

## Size, files, text
- **Production files:**
  - sim/src/track/wasm/flyover.rs
  - sim/src/track/wasm/draw.rs
  - sim/src/track/wasm.rs
  - sim/src/track/params.rs (comment only)
  - sim/src/track/wasm/flyover_tests.rs
  - docs/track-and-service.md
- **Budget row:** "Trip figures, sim" (Rust tests), plus 1 `edit_bench` NYC run.
- **Estimate:** Opus, one agent, about 100 minutes.
  - Similar sim track tasks: T-4879 44 min, T-3974 77, T-4754 80, T-4727 99 (from notes/agent-tokens.jsonl; I didn't run `agent_tokens.py stats`).
  - The extra 10 minutes over the first plan are for the counter move, the id reuse and the water helper.
- **Player text:** no in-game strings change. Raw changelog items:
  - "Automatic flyovers use ramps up to 5% steep, so they fit in less room."
  - "An automatic flyover tries the next spot when its first one can't be built, instead of going flat." (`--fix`)

Default I picked, not hers to decide: above 128 km/h, flyover ramps follow the track tool's rule (longer ramps, and the speed drops when they don't fit) instead of always 5%.

## Gaps in the check, and how each is closed
1. **The full sketch ran up to 8 × speeds per junction:** it now runs only on chosen candidates, at most 8 per junction, usually 1.
2. **`tries` reset per speed (:534):** the counter moves above the speed loop.
3. **route.rs:84's loop multiplying the search:** it repeats the search only after a `part_route` flat parting. Bound ×3, shown above.
4. **A crossing at J retried every spot and speed:** a crossing at J or J3 now ends the search after one checked sketch. The J-side refusals known before the loop return before it, as today.
   - A true zero-sketch test for a crossing at J would need a second copy of how a node orders its track ends, which the one-copy rule rules out. One sketch, the same as today, is the price.
5. **Speeds undercounted:** counted per target above (4, 8, 16).
6. **Done command not confirmed on the allowlist:** confirmed (worker_allowlist.py:267, :12, :57).

Also found while revising:

7. The first plan ran the check inside the per-speed ramp scope. It now runs outside it, as today.
8. The first plan allocated and released ids inside an applied sketch. Ids are now allocated once per junction.
9. Taking J3 from the split node misses arc-end moves, which change the heading. Moved spots are now skipped.
10. `split_plan` at every spot would cost a fit of the branch piece for spots that never fit a shape. It now runs at a spot's first fitting shape only.
11. Water under `ramp_levels` legs was a gap only the full check caught. It is now tested in `ramp_levels`.

VERDICT: PASS (simplest, on the edge: the retry after a failed full check exists only as a backstop for causes the cheap filters don't foresee. Dropping it, so one full check per junction goes flat on failure as today, would be simpler still and keep today's worst case exactly. I kept it as asked, bounded at 8.)
edit time risk: usually 1 checked sketch per junction (as today) and at most 8 ramp checks (today up to 32/64/128); worst case 8 checked sketches per junction (about 0.1 s, about 5% of her 2.1 s edit), only when chosen candidates keep failing a check other than a crossing
derived state: none
visible: 5% ramps at targets of 128 km/h and below; longer ramps above 160 km/h; 8 ramp tries in all instead of 8 at each speed, so a few crowded junctions may go flat where today they found a slower flyover
gaps: whether the move places at J and J3 are really the same for every candidate (guess; the worker confirms before landing); whether the across-speed cap turns any t3169 or t3188 junction flat
