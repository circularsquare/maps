# T-5835 plan: 5% flyover ramps, the crossing kept past the junction's rank sample, and any late refusal tries the next candidate

**Her calls, kept:** the flyover starts at the click. It takes the fastest shape that fits and goes slower only when that one doesn't fit. Ramps may be 5% through the track tool's rule. A junction gets 8 ramp tries in all across speeds (DECISIONS 12-08). No plan may bring edit time back.

## What this round checked (the builder's stop, r-f8cf9e6d)
- **The move places at J depend on the leg's shape: confirmed.** `derive_node` ranks each side's ends by how far left each lies `len.min(200.0)` out (net/derive.rs:345-353). `compile_node` places the ends in that order (compile.rs:566-599), and `junction_crosses` compares the places (capacity.rs:426-433). The leg must rank on the main's far side: leg, main, plain. Today that always holds only because `RAMP_ROOM` (234.5 m, flyover.rs:22) keeps the crossing past 200 m. At 5% the room is 194.5 m. The search pulls a tight crossing to just past the least room (`c += more + more.signum()` at :583, and :610). So most tight 5% candidates would cross at about 195 m, get sampled past the main, and show a crossing at J.
- **J3 with a joint between J and J3: confirmed.** The tie group that orders the two singles by the track each links to (compile.rs:571-591) needs both to end at the same far node. With a joint in between, the plain piece ends at that joint, and the order falls back to the 200 m sample.
- **Water: confirmed.** `bridge::water` (bridge.rs:104-113) returns all water under an alignment, whatever the alignment's height. That is right for `ramp_leg`, which hands those stretches to the bridge builder to lift over (flyover.rs:143-152). It is wrong for `ramp_levels`, which has to ask whether any stretch is still low over water. The check's rule is validate.rs:99-109 (`geom::low_over_water`, geom.rs:748), and world/ops.rs:1035-1044 has a copy of it.
- The first plan claimed that every candidate lays the same J side, so a crossing could end the search. That claim was wrong, and the rule built on it is dropped.

## Simplest model
- **Is the fixed sample the fault?** At J, yes. The rank reads where an end is 200 m out, not which way it leaves, so any end that crosses a neighbour within 200 m gets the wrong place. At J3, no: there the cause is the tie group needing a shared far node.
- **Why not rank where the leg leaves, in derive_node?** It is not simpler:
  - derive_node runs on every node at every edit and load.
  - Ends at a junction leave on one tangent, so a short sample gives ties. That is why it samples 200 m out.
  - Sampling "before the first crossing or level change" would need crossing or height reads in every derive.
  - It re-ranks nodes in existing saves (move places, capacity, flat badges), which needs a figure diff and a decision of its own.
  - It doesn't fix J3.
- **Why not only retry, as the builder proposed?** Without a floor, the tight 5% candidates fail the J check nearly every time. The usual tight junction would then run up to 8 full checks and still go flat, which makes the slow path common.
- **Model:** the search keeps the leg on the main's far side at the rank sample.
  - The crossing lies at least `RANK_D + shore` along the leg from J (214.5 m), and at least `ramp_room(m)` from J3 (194.5 m at 5%).
  - `RANK_D` is derive_node's 200 m, made one named constant.
  - Every other late refusal takes one failure path: the next candidate, inside the same 8 tries. That covers the edit's checks and crossings at J or J3 from a curving main or a jointed route.
- **Invariants:**
  - The flyover the search returns is what gets laid, and nothing after the search refuses it.
  - The leg's ramp is stored once (`EdgeData::ramp`). The search, the saved leg, the check and the preview all read that one value.
  - Per junction: at most 8 ramp checks and 8 checked sketches. Usually 1 checked sketch, as today.

## Late refusals and where each goes (flyover.rs)
1. The J3 split fails (:631; paths.rs:1435, :1446): moves into the spot filter.
2. J3 is at another level (:632-634): spot filter.
3. J3 is snapped away from the point asked for (paths.rs:1438-1445, :1493-1495): the spot filter skips a spot whose split node is more than 1 cm off. An arc-end move also changes J3's heading.
4. A leg from `ramp_levels` runs low over water: tested inside `ramp_levels` with the check's own rule.
5. A crossing at J caused by the 200 m sample: the J-end floor, a shape test inside `leg`.
6. The edit fails its checks, or moves cross at J or J3 for any other reason (:268-276, :312-320): the full check on the chosen candidate; if it fails, the next candidate.
7. `edge_data(e)?` (:661) and `keep_one(..)?` (:668): part of building a candidate; a failure counts as a failed candidate. Guess: neither can fail on a fresh route.

## Changes (sim/src/track/wasm/flyover.rs unless named)
- **Ramp rule, one copy:**
  - Each aimed speed gets `m = ramp_for(aim_kmh, kind.ramp_floor())` (params.rs:129).
  - Fits run inside `geom::with_ramps(Ramps::of(stored_ramp(m, kind), kind))`, set once per speed. That is exactly what `edge_ramps` gives the laid leg (validate.rs:92).
  - The scopes at :355 and :381 go.
  - The leg stores `stored_ramp(m, kind)` at :687.
- **Room:** `RAMP_ROOM` becomes `ramp_room(m) = m + WATER_STEP + 22`.
  - The J3 end (:516) reads `ramp_room(m)`.
  - The J end (:519) and case B's start (:591) read `ramp_room(m).max(RANK_D + shore)`, with `shore` from :416.
  - From m = 180 up (targets over 144 km/h) the floor changes nothing.
- **RANK_D:** `pub(crate) const RANK_D: f64 = 200.0` in net/derive.rs, read at derive.rs:345.
  - route.rs:1670 and draw.rs:1014 are copies of the same sample, used to predict a new route's place; they read the constant too.
  - The value is unchanged, so no save or figure moves.
- **Water:** new `geom::low_wet(vert, wet) -> Option<f64>`: the first chainage that is low over water, in steps of WATER_STEP/2.
  - Called by validate.rs:99-109, world/ops.rs:1035-1044 and `ramp_levels`. In `ramp_levels` the water spans come from `cost::water_spans`, as derive.rs:11 stores them.
  - `ramp_leg` is unchanged.
  - bridge.rs:437-446 keeps its finer quarter step for the bridge builder (named here, not folded).
- **Spot filter:** `split_plan(e, t)` runs once per spot, at the spot's first shape that fits (the first `found`, :616), before a try is counted. It sets its own ramp scope (paths.rs:1428).
  - An Err, another level or a moved node: `continue 'search`, with no try counted.
  - On a pass, the candidate keeps `(nd3, first3, second3, fwd3)`.
- **One try counter:** `tries` moves above the speed loop (:534 goes above :472). A try is a shape that reaches the ramp check. At `RAMP_TRIES` the junction stops.
- **Full check inside the search:** the build (:635-707) becomes `build_flyover(cand)`.
  - A shape that passes a ramp check leaves the per-speed scope and is built.
  - It is sketched with checks on top of the route already sketched (:256, :299; turns.rs:71 nests sketches the same way), then `junction_crosses` runs at J and J3, then it is unsketched.
  - Passes: the search returns the plan. Any failure: `*ids` goes back, and the search moves to the next shape, then spot, then speed.
- **Ids:** `j3`, `e3b` and `leg` are allocated once per junction at the first build and reused. They are released only if the junction goes flat.
- **Borrows:** `leg` takes `net` as an argument. The network read is scoped to one spot and dropped before the check.
- **with_flyovers:** both blocks (:264-288, :310-331) lose their sketch and crossing checks and just add the returned plan. `flyover_fell_back` counts flat junctions as now.
- **Preview:** draw.rs:399 fits each leg with its own ramps, so `route_legs` becomes `Vec<(Vec<Pi>, Ramps)>` (wasm.rs:103).

**Deleted:**
- `RAMP_ROOM`.
- `Ramps::exact(RAMP_PER_LEVEL)` at flyover.rs:355, :381 and draw.rs:399.
- The refusals at :630-634 and the second `split_plan` call.
- The sketch-and-cross blocks at :268-276 and :312-320.
- The per-speed `tries` reset at :534.
- The literal 200.0 at derive.rs:345, route.rs:1670 and draw.rs:1014.

## Readers (found by search) and owners
- **Flyover ramp length:** owned by `ramp_for` plus the leg's stored `ramp`. Readers:
  - flyover.rs:22, :355, :381, :516, :519, :591, :687;
  - draw.rs:399;
  - params.rs:115-116 (a comment saying flyovers use 200 m: fix it);
  - docs/track-and-service.md:617-619.
- **RANK_D:** owned by derive.rs. Readers: derive.rs:345, route.rs:1670, draw.rs:1014 and the flyover's J floor. docs:1147 names no distance and stays as it is.
- **Water rule:** owned by `geom::low_wet`. Readers: validate.rs:99-109, world/ops.rs:1035-1044, `ramp_levels`.
- **`RAMP_TRIES`:** flyover.rs:41 (its doc comment becomes "across every speed"), :539, :621.
- **`route_legs`:** wasm.rs:103 and :395; route.rs:111; flyover.rs:282 and :326; draw.rs:398.
- **Flat count, unchanged:** `flyover_fell_back` at wasm.rs:115 and :401, route.rs:113, flyover.rs:290, :305 and :330. Read through `route_flyovers_flat` (draw.rs:425) by clock.worker.ts:831 and edit_fuzz.rs:293.
- **`junction_crosses` (capacity.rs:426), unchanged:** its two flyover calls move into the search. The badges at draw.rs:329, flip.rs and the tests read it as before.
- **Pricing:** `trial_light` prices the same ops (draw.rs:328). Shorter ramps make a leg slightly cheaper by the same rule.
- **Saves:** legs already laid keep their stored 0 (meaning 200 m), and nothing is re-derived on load.
- **Other settings:** left-hand running goes through `net.right_hand` (:422, :666, :694). Flyovers stay rail and high-speed double track only (:237). The flying split (`plan_flying_split`) uses the same search.

## What the player will see
With ramps on, automatic flyovers aimed at 128 km/h or less use 160 m ramps (5%) instead of 200 m. The crossing leg needs about 20 m less main between the click and the crossing, and about 40 m less branch between the crossing and where it rejoins the branch. More short or crowded branches get a flyover, and each one costs a little less. When the first spot or shape can't be built, the game tries the next one, up to 8 per junction across all speeds. The causes are: the rejoin point lands on the branch's own ramp or viaduct, the leg runs over water, moves would cross at a junction, or the edit fails its checks. A junction that still has no flyover goes flat and shows "No room for a flyover here", as now. Above 160 km/h, ramps follow the track tool's rule and get longer than today (250 m at 200 km/h), so very fast targets may drop 20 km/h sooner.

## Edit time
A checked sketch costs about 10-16 ms on NYC (guess, from T-4136: 1,209 ms over 77 previews). Speeds tried per junction: up to 4 at 80 km/h, 8 at 160, 16 at 320 (:469-470).

| Per junction | Today | This plan |
|---|---|---|
| Refused before the search | 0 | 0 |
| First chosen candidate passes | 1 checked sketch | 1 checked sketch |
| Chosen candidates keep failing (crossings included) | 1, then flat | at most 8, then flat |
| Ramp checks | up to 32 / 64 / 128 | at most 8 |

- Extra sketches happen only at junctions that go flat today. The floor keeps the tight 5% case at 1.
- Per preview: J flyover searches usually cost J checked sketches, 8J at most (J = new double-track junctions on the route).
- route.rs:84's loop over ramp lengths repeats the search only after a `part_route` flat parting (:291) fails route.rs:92. The bound there is 3 × 8J above 160 km/h.
- Worst case: about 0.1 s per junction, about 5% of her 2.1 s edit.

## Tests, fixture, done command
Tests go in flyover_tests.rs, built from `flyover_y` (:102) and `footprint_at` (:185).
- **J floor:** the existing steep cases are the fixture. t3120_flyover_is_tight (30 and 60 degrees) and t3169_flyover_target_sets_its_curves (targets up to 120 km/h) use 160 m ramps and pull the crossing to the least room.
  - They keep asserting a flyover (2 junctions) and no crossing move.
  - One-off in the builder's scratch, not landed: print each crossing's distance from J and the checked sketches per junction. Expected: 214.5 m or more, and 1.
- **5% ramps:** t3188 at 5 degrees and 80 km/h. The leg's stored ramp is 160 and the flyover takes less main ahead than today. At a 160 km/h target the stored ramp is 0.
  - t3120, t3169 and t3188 keep their asserts. If the 8-try cap turns one of them flat, report it; don't loosen the test.
- **Spot filter:** `flyover_y` with a branch that goes up a level about 300-500 m out, so the first J3 that fits lands on its ramp.
  - Today: flat. After: a flyover, `route_flyovers_flat() == 0`, no crossing move, J3 off the ramp.
  - If it doesn't reproduce in 2 runs, stop and report the shape needed.
- **Nested check:** on t3188, the nested checked sketch and `sketch(all, true)` on the plain world both pass.
- **Water:** no new test. `ramp_levels` calls validate's own rule through `low_wet`, which validate's tests already cover.
- **Done command:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, then `node trainworld/checks/gates.mjs --change feature`.
  - worker_allowlist.py:267 lists the `test` form, and :57 lets a worker run checks/ scripts.
  - The plain suite is enough, not `--full`: no existing piece, rank or route moves, since RANK_D keeps 200.
- **Benchmark:** the builder asks for one `edit_bench` NYC run, run by a board worker under `bench_hold.ps1`. The worst case is bounded by the counts above, not measured.

## Size, files, text
- **Production files:**
  - wasm/flyover.rs and wasm/flyover_tests.rs;
  - wasm/draw.rs and wasm.rs;
  - wasm/route.rs (one line);
  - net/derive.rs (the constant);
  - net/validate.rs and world/ops.rs (they call `low_wet`);
  - geom.rs (`low_wet`);
  - params.rs (comment only);
  - docs/track-and-service.md: :617-619 gets the two rooms; :633-635 is re-measured from the t3120, t3169 and t3188 printouts; :641-646 becomes "judged per candidate, 8 tries in all".
  - Launch with `--files` naming these. If another tree holds route.rs or ops.rs, leave that one-line fold out and name it in the report.
- **Builder:** Gemini Neon, stopping at "Code written" for an Opus review.
- **Estimate:** about 100 minutes (guess). Similar sim track tasks: T-4879 44, T-3974 77, T-4754 80, T-4727 99 minutes. I didn't run `agent_tokens.py stats`.
- **Budget row:** "Trip figures, sim", plus 1 `edit_bench` NYC run.
- **Player text:** no in-game strings change. Raw changelog items:
  - "Automatic flyovers use ramps up to 5% steep, so they fit in less room."
  - "An automatic flyover tries the next spot when its first one can't be built, instead of going flat." (`--fix`)
- **Default I picked:** above 128 km/h, flyover ramps follow the track tool's rule instead of staying at 5%.
- **New task to file (not this one):** track a player draws that crosses a neighbour within 200 m of its junction likely gets the wrong rank the same way (derive.rs:345; a guess from reading, not reproduced). Fixing it in derive_node re-ranks saved nodes and needs its own figure diff.

Overall: PASS
VERDICT: simplest
edit time ok: usually 1 checked sketch per junction, as today; at most 8 (about 0.1 s), only where today goes flat; ramp checks drop from up to 32/64/128 to 8
derived state: none
visible: above 160 km/h, automatic flyover ramps get longer than today (250 m at 200 km/h), so very fast targets may drop 20 km/h sooner, and flyovers cost a little less with shorter ramps
gaps: a curving main or a joint between J and J3 can still make moves cross after the floor, which the full check catches and the next candidate retries (rare, guess); whether the 8-try cap turns any t3120, t3169 or t3188 case flat; the same rank fault for player-drawn legs (new task above)
