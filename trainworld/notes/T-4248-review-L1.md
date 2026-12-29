# T-4248 landing 1: the two reviews (12-29)

## What to do (orchestrator)

Now, on claude/t-4248, before landing 2 goes on:
- Opus 1: no copy of the step in undo and redo while the seam is shut.
- Opus 2: merge origin/master (T-7992: the two times are gone); after T-8179, grep for `canon_x`.
- Neon 1: `opened` moves the seam only when the picked one differs.
- Neon 2: `berth_ok` and `ferry::check` refuse with the seam shut exactly what master refuses, a non-finite y included.
- Neon 3, Opus 4: `set_station_one` homes its x in the setter.
- Neon 4: `move_seam` clears the crossover offer; look at `gap_cache` and the trip memo too (Opus 6) and say why each is safe or cleared.
Into the plan for landing 6, not now: Opus 5 with the named gap (make room in the shared trial path, not in each tool) and Neon 5 (`move_nodes` within 6 km of the seam).
Room for undo stays in this landing: it is built and proved, and point 1 makes it cost nothing while asleep. Opus 3: your call, say which.

## Opus

I read the whole sim diff against master and ran nothing. The builder's "1434 pass with the constant off" is their claim, not something I checked.

**With the constant off, I found no change a player would see, only the small wasted work in point 1.**
- **Saves:** in-range x keeps its exact bits through `home` and `fold`. There is no new save level or format, so saves should be byte for byte the same and old saves load as before.
- **Refusals and prices:** edits at 180 are still refused. Prices and lengths use the same arithmetic.
- **Hover:** it only builds a few short lists of x before `entered` returns.

**Points**

1. **Fix now, live in the game.** `wasm/edits.rs`, `TrackApi::step` (sim.diff:5223), and `world/history.rs`, `step_ops` (sim.diff:5990).
   - Every undo and redo copies the whole step before `make_room_for_op` finds that the seam is shut. After a big paste or Construct all, that copy is large and thrown away.
   - The player sees nothing wrong, only a little wasted time and memory. I didn't measure it.
   - Fix: put the loop behind `if SEAM_OPEN`.

2. **Fix before landing: the branch is based on an older master.**
   - Its `set_bus_line` still takes `dwell_s, turnaround_s` and calls `keep_odd_stands` (sim.diff:4567, 4583). Master has dropped both (`wasm/bus.rs:43`, `wasm/ferry.rs:56`, `wasm/lines.rs:92`).
   - The rebase will conflict there. The new tests that pass stand times won't compile (sim.diff:761, 808, 835, 879, 967).
   - Use master's signature in the `entered` wrapper and drop the times from the tests. If a test needs them, use `set_odd_stands` (`net/edit.rs:216`). Then run the suite again with the constant both on and off.

3. **Asleep, fix by landing 6.** `step_ops` (sim.diff:5990) picks the top undo step before `drop_done_steps` (`world/history.rs:304`) removes steps that are already done.
   - Room is then made for the wrong step, and undo near the seam can be refused.
   - Fix: drop those steps first. This is the same few lines as point 1.

4. **Asleep, fix by landing 8.** `set_station_one` (`wasm/stations.rs:1047`) stores the page's x without homing it. Only a later `move_seam` homes it (sim.diff:5674).
   - `wedge.rs:505` is safe only because it still uses `wrap_dx`. Once landing 8 removes the wrapping, a one-track station could pick the wrong track or side when the seam isn't at 180.
   - Fix: home it in the setter.

5. **The named gap, asleep until landing 6.** `make_room_for_op` runs for the edit, but not for trials (`attempt`, `preview_*`, the crossover's quote).
   - Within metres of the seam, the hover can show a refusal or another price than the click gives.
   - It is fine to land now. In landing 6, make room in the shared trial path, not in each tool.

6. **What isn't moved with the seam.**
   - Running trains' old patterns (`service/eras.rs:127`) hold times and ids, not positions, so carrying them over in `reload_running` (sim.diff:6077) is safe.
   - Undo steps keep old x and depend on being homed when applied.
   - I did not trace `crossover_offer`, `gap_cache` or the trip memo. `move_seam` (sim.diff:5667) clears none of them by name. Check these before landing 6.

7. **Overlap with T-8179: textual, no clash in meaning found.**
   - Its held pushes store ids and distances along track (`net/spread/held.rs:36-90`, `push.rs:8`), so a seam move leaves them right. Its layouts are rebuilt when today's index changes (`held.rs:161`).
   - Expect conflicts in `net.rs`, `net/store.rs`, `net/service.rs` and `wasm/edits.rs`.
   - That tree's `canon_x` calls are in `capacity.rs:716`, `inactive.rs:6,50`, `net/derive.rs:605,648` and `net/edit.rs:342`. This landing already replaces those lines, so grep for `canon_x` after the rebase.

8. **Size: on the edge.**
   - It adds two files (447 lines), about 410 lines of tests, and `entered` in about 25 calls, nearly all asleep until landing 6.
   - One stored seam is simpler than wrapping in every reader, so I would keep the model.
   - The part that could wait is room for undo (`step_ops`, `op_spans`). Moving it to landing 6 would also remove points 1 and 3 from this landing.

VERDICT: FIX 1, 2

## Neon

**Simplicity first:** Moving one `Network::seam` and folding at the world/save border is the simplest model that works (far simpler than wrapping `dx` across ~50 sim files). Actual new logic is compact (~450 lines in `net/seam.rs` + `wasm/seam.rs` plus ~410 lines of tests in `merc_tests.rs`; the 6,663-line diff is `-W` function context).

1. **Game unchanged with `SEAM_OPEN` off — mostly yes, with two small leaks.** Saves are byte-for-byte identical (`W::step` in [save.rs] folds, which is bit-identical on `[-WORLD_W/2, WORLD_W/2)`), hover/edit speed is unchanged (`entered` and `make_room_for_op` return immediately; `folded_line` short-circuits on `by == 0.0`), and old saves load unchanged. Two things still run with `SEAM_OPEN` off:
   - [world/load.rs] (`TrackWorld::opened`, diff [t4248-sim.diff]) calls `net.set_seam(net.pick_seam())` unconditionally on every load even when `pick_seam() == net.seam`, walking every stored point in `each_xy` and every ferry route in `run_on`. Guard with `if seam != net.seam` so normal loads do zero extra work and don't touch coordinates. *Player:* tiny unnecessary load work on every save.
2. **Ferry/berth bounds check weakened with `SEAM_OPEN` off.** [ferry.rs] (`berth_ok` and `check`, diff [t4248-sim.diff]) now call `net.inside_world(net.home(x), y)` instead of `net.inside_world(x, y)`, and `ferry::check` dropped `p[1].is_finite()` (in an unscaled frame `inside_world` returns `true` for non-finite `y`). With `SEAM_OPEN` off, an out-of-range `x` wraps into bounds instead of being refused. *Player:* none in normal play (page sends folded `x`), but violates "same refusal with `SEAM_OPEN` off" and drops the `y.is_finite()` guard.
3. **`set_station_one` does not home `p[0]`.** [wasm/stations.rs] stores `[p[0], p[1]]` raw. If the seam has already moved away from 180 and the page passes folded `x` (border rule C1/C6), `station_one` stays a world off whenever the subsequent `add_station` does not trigger a `move_seam`. Currently masked by `wrap_dx` in `pointer_slot`, but breaks when landing 8 deletes `wrap_dx`. *Player:* wrong track picked for a one-track station after landing 8.
4. **`crossover_offer` holds stale world `x` across `move_seam`.** `OfferState::Ready` ([wasm/crossovers.rs]) stores S-curve preview vertices (`previews: Vec<Vec<Pi>>`), and `TrackApi::move_seam` (`wasm/seam.rs:141`, diff [t4248-sim.diff]) does not clear `self.crossover_offer`. If a preview/quote moves the seam while an offer is pending, `crossover_offer_verts()` returns vertices a world away. *Player:* (after landing 6) crossover preview ghost drawn a world away or missing.
5. **`move_nodes` / `preview_move_nodes` skips the `SEAM_REACH` (6 km) check.** [wasm/edits.rs] (diff [t4248-sim.diff]) passes `&[]` to `entered`, and `make_room_for_op` (`wasm/seam.rs:133`, diff [t4248-sim.diff]) is skipped while `self.entering` is true. Dragging a multi-node selection to within <6 km of track on the other side of the seam (without crossing it) leaves the seam between them. *Player:* (after landing 6) a passage or flyover between the dragged track and nearby track across the seam won't see across until another edit moves the seam.
6. **Other caches, grids, masks, undo, and paste checked — OK.** `grid` (updated via old `edge_pieces` in `derive_with`), `node_wet` (keyed by `(x, y)`), `busways` / `brt_lanes` (hashed by `x.to_bits()`), `hover` / `order_table` / `stop_memo` (cleared in `reload_with`), `MaskSet` / `WorldWater` / `Terrain` / `Roads` / `Streets` / `TimeZones` (seam-independent via `near_x` / `to_lonlat`), `Service::eras` (no `x`), `undo`/`redo` (homed in writers, room made in `step` via `step_ops`), and `paste` (`copy.rs` goes through `commit` -> `make_room_for_op`) all stay consistent.
7. **The named gap (`T-4248.md`).** `preview_add_track` / `preview_add_platform_track` ([wasm/crossings.rs]) and crossover offers do not go through `entered`, so a crossover or track added within a few metres of the seam can be refused in the price preview while the edit moves the seam via `make_room_for_op` and succeeds. Note this applies to *any* lone track within a few metres of 180 (not just "along 180 exactly"), since one object near 180 doesn't move the seam. Acceptable for landing 1 while `SEAM_OPEN` is off, but should be closed before landing 6. *Player:* (after landing 6) price preview refuses an edit that clicking accepts.
8. **Overlap with T-8179 (`.tw-trees/t8179b`, lands first).** No semantic conflict: `net/spread` is untouched by T-4248, and T-8179's `HeldSpreads` ([held.rs]) stores only piece/station ids and chainages (no world `x`). Only trivial, non-overlapping rebase points in [net.rs], `net/store.rs`, [net/service.rs], [net/stations.rs], and [save.rs].

VERDICT: FIX 1, 2, 3, 4, 5
