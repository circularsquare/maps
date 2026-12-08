I couldn't save the plan file because Write is turned off in this session, so the full plan is below, ready to go into `trainworld/notes/T-5835-plan.md`. It replaces the rejected rise-behind draft. I didn't run anything. Everything comes from reading flyover.rs, `split_plan`, `sketch`, route.rs, draw.rs, the tests and the Flyovers section of docs/track-and-service.md.

# T-5835 plan: flyovers at 5% ramps, checked inside the search

**Her calls, kept:** the flyover starts at the click, it takes the fastest shape that fits, ramps may be 5%, and the 8-try cap stays.

## Simplest model and invariant
- **Model:** the search judges each candidate (speed, J3 spot, shape) by building the edit it would lay and running the same checks that edit faces later.
  - The search returns that built, checked edit, and `with_flyovers` only adds it to the route.
  - That leaves one check, inside the search, and nothing after it that can refuse.
- **Invariant:** the flyover the search accepts is exactly what gets laid.
  - Nothing after the search can refuse it.
  - The leg's ramp length is stored once, on the leg (`EdgeData::ramp`). The search, the saved leg and the preview all read that one value.

## The three late refusals (confirmed in flyover.rs)
1. **The split at J3 fails** (:631, `split_plan`, net/paths.rs:1418-1431).
   - What it means: the chosen J3 spot is on one of the new branch's own ramps (:1429), or within 5 m of a piece end.
   - When a player hits it: the branch they drew climbs or dips (over a road, a river or other track) near where the flyover would come down.
   - Inside the search: yes, and cheaply. It depends on the spot only, and checking it costs one fit of one branch piece, small next to the 7 shapes the spot already tries.
2. **J3 lands at another level** (:632-634).
   - What it means: at that spot the branch is on a viaduct or in a tunnel while J is at ground. The leg is planned at J's level from end to end (:419), so it would arrive at the wrong height.
   - Inside the search: yes. It comes from the same `split_plan` call and depends on the spot only.
   - Guess: this split also quietly causes some of refusal 3. `split_plan` can move J3 up to 2 m (or to the end of a curve, :1422-1428, :1476-1478), but the leg is drawn to the unmoved point (:503). Taking J3's position from the split fixes that.
3. **The whole edit fails its checks, or moves cross at J or J3** (:312-320; :268-276 for the four-track flying split).
   - What it means: the finished edit is applied and every check runs on it (world/history.rs:429).
   - Gaps the search doesn't test today:
     - water under a leg that `ramp_levels` laid (only `ramp_leg` checks water, :146-149);
     - the J3 shift above.
   - `junction_crosses` depends on how the legs pair up at J and J3, not on the spot. Guess: when it fails, it fails the same way for every candidate.
   - Inside the search: yes, but it is not cheap. One check costs about 10-16 ms on NYC (guess from T-4136: 1,209 ms over 77 previews in the route's sketch and unsketch).
- **Two more refusals after the search,** found while reading: `edge_data(e)?` (:661) and `keep_one(..)?` (:668). Guess: neither can fail on a fresh route. They move into the check with the rest of the build.

## What the player will see
- With ramps on, an automatic flyover's ramps are 160 m per level (5%) at the default 80 km/h flyover target, down from 200 m.
- The crossing leg needs about 40 m less room on each side of the crossing, so more shallow or crowded branches get a flyover.
- When the first spot can't be built (J3 on the branch's own ramp or viaduct, a leg over water), the game tries the next spot or a slower speed instead of going flat.
- A junction that still goes flat shows "No room for a flyover here", as now.
- Above a 128 km/h flyover target, ramps follow the track tool's rule: 200 m at 160 km/h, 250 m at 200 km/h.
  - Above 160 km/h that is longer than today, so very fast targets may drop 20 km/h sooner.

## Changes (sim/src/track/wasm/flyover.rs unless named)
- **Ramp rule, one copy:** each aimed speed gets `ramp_for(aim_kmh, kind.ramp_floor())` (params.rs:129), the track tool's own rule.
  - The search fits with `Ramps::of(stored_ramp(m, kind), kind)`. That is exactly what the laid leg gets (bridges.rs:303, net/store.rs:13), so `with_ramps` moves from :355 and :381 into the loop over speeds.
  - `RAMP_ROOM` becomes `ramp_room(m) = m + WATER_STEP + 22`, read at :516, :519 and :591.
  - The leg's `ramp:` field at :687 stores `stored_ramp(m, kind)`.
- **Spot check:** at each spot that passes the angle test (:551), call `split_plan` once.
  - On Err or another level, skip the spot like the 10 m piece-end skip (:543). No try is counted, since no shape was built.
  - Use the split node's x, y as J3.
- **The check:** the build (:635-707) moves into `build_flyover(cand)`. Once a shape passes `ramp_levels` or `ramp_leg` (:618):
  - build it and sketch it with checks on top of the route already sketched (:256 and :299; turns.rs:71 nests sketches the same way);
  - check `junction_crosses` at J and J3, then unsketch;
  - on failure, release J3, e3b and the leg, put `*ids` back and go to the next shape. The try was already counted at :617.
- **Borrows:** the `leg` closure (:500) takes `net` as an argument instead of capturing it.
  - Then the read of the network can be scoped to one spot and dropped before the check, which needs to write to the world.
- **with_flyovers:** its two blocks (:264-288, :310-331) lose their sketch and crossing checks and just add the returned plan.
  - `flyover_fell_back` still counts each flat junction.
- **draw.rs:399** (the preview's curve label on the leg) fits each leg with that leg's own ramps.
  - `route_legs` becomes `Vec<(Vec<Pi>, Ramps)>` (wasm.rs:100).

## Deleted
- The `RAMP_ROOM` constant.
- `Ramps::exact(RAMP_PER_LEVEL)` at flyover.rs:355, flyover.rs:381 and draw.rs:399.
- The refusals at flyover.rs:630-634.
- The sketch-and-cross blocks at flyover.rs:268-276 and :312-320.

## Readers (found by search) and owners
- **`RAMP_PER_LEVEL` for flyovers:** owned by `ramp_for` plus the leg's stored `ramp`. Readers:
  - flyover.rs:22, :355, :381, :687;
  - draw.rs:399;
  - params.rs:115-116 (a comment that says flyovers use it: fix it);
  - docs/track-and-service.md:243 and :617-619.
- **`route_legs`:** owned by `with_flyovers`. Readers: wasm.rs:100 and :391; route.rs:111; flyover.rs:282 and :326; draw.rs:398.
- **Flat-junction count:** `flyover_fell_back` (:290, :305, :330), read by `route_flyovers_flat` and clock.worker.ts:831. Unchanged.
- **Docs:**
  - track-and-service.md:617-619 gives 234.5 m; at 5% it is 194.5 m.
  - :641-646 (the "no room" list) is now judged per candidate.
  - The measured lengths at :633-635 go stale: re-measure from the t3169 and t3188 printouts.
- **Wiki:** no page states the flyover ramp length (searched).
- **Pricing:** unchanged. `trial_light(op)` (draw.rs:328) prices the same ops.

## Edit time and derived state
- **When the first candidate passes:** one checked sketch, the same as today, only moved.
  - Shorter ramps let spots fit about 40 m sooner, so the search takes fewer steps.
  - The spot check adds one piece fit per spot and saves the 7 shapes on a bad spot.
- **When candidates keep failing the check:**
  - Today the edit stops after one failed check and goes flat.
  - Now it can go on: 8 tries per speed (the counter restarts for each speed, :534) times up to 4 speeds. That is up to 31 more checked sketches, about 0.5 s on NYC (guess). On her 2.1 s edit that would be about 25% longer, and only when every candidate fails.
  - The search also runs on every preview while drawing (route.rs:146, called from draw.rs:310), so the worst case shows there too.
  - On the edge: if `junction_crosses` really is the same for every spot, that worst case happens whenever it fires.
- **Derived state:** none. The ramp is stored on the leg, and nothing is re-derived after edits.

## Tests and done command
Tests go in flyover_tests.rs, built from `flyover_y` (:102) and `footprint_at` (:185).
- **5% ramps:** t3188 at 5 degrees and 80 km/h.
  - The leg's stored ramp is 160, and it takes less main ahead than today.
  - At a 160 km/h target the stored ramp is 0 (meaning 200 m).
  - t3169 and t3188 keep their asserts.
- **Retry:** `flyover_y` with a branch that goes up a level about 300-500 m out, so the first J3 that fits lands on its ramp.
  - Today: flat. After: 2 junctions, `route_flyovers_flat() == 0`, no moves crossing, J3 off the ramp.
  - If it doesn't reproduce in 2 runs, stop and report the shape you need.
- **Done command:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, then `node trainworld/checks/gates.mjs --change feature`.
  - The orchestrator confirms both with `tools/worker_allowlist.py`.
  - The worker asks for one `edit_bench` NYC run, for the cost when candidates keep failing.

## Size, files, text
- **Production files:**
  - sim/src/track/wasm/flyover.rs
  - sim/src/track/wasm/draw.rs
  - sim/src/track/wasm.rs
  - sim/src/track/params.rs (comment only)
  - sim/src/track/wasm/flyover_tests.rs
  - docs/track-and-service.md
- **Budget row:** "Trip figures, sim" (Rust tests), plus 1 `edit_bench` NYC run.
- **Estimate:** Opus, one agent, about 90 minutes.
  - Similar sim track tasks: T-4879 44 min, T-3974 77, T-4754 80, T-4727 99. Those are the rejected plan's reading of notes/agent-tokens.jsonl; I didn't run `agent_tokens.py stats`.
  - The task line's 20-30 minutes covered the ramps alone.
- **Player text:** no in-game strings change. Raw changelog items:
  - "Automatic flyovers use ramps up to 5% steep, so they fit in less room."
  - "An automatic flyover tries the next spot when its first one can't be built, instead of going flat." (`--fix`)

Default I picked, not hers to decide: above 128 km/h, flyover ramps follow the track tool's rule (longer ramps, and the speed drops when they don't fit) instead of always 5%.

VERDICT: simplest (on the edge: the search runs a full checked edit for each candidate; folding only the known gaps into cheap tests would be faster, but leaves a backstop after the search)
edit time risk: when candidates keep failing the check, up to 31 more checked sketches (about 0.5 s on NYC, guess); when the first one passes, unchanged or faster
derived state: none
visible: at flyover targets above 160 km/h, ramps are longer than today, as the track tool's are
gaps: whether `junction_crosses` fails the same way for every spot (guess); the done command needs the allowlist check
