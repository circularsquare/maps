I couldn't save the plan file: the Write tool is disabled in this session. The whole plan is below.

# T-5956 plan: ring lines settle when their first lap fails to route

Written 12-09 against master e0aecc83c. Paths are under `trainworld/sim/src/track/` unless they start with `docs/` or `notes/`. Nothing here was run.

## Context
- **Source:** T-5871's Opus review, finding 2 (`artifacts/trainworld/claude-reviews/t5871-review-2026-12-09.md:19-23`). A both-ways ring with no stored lap 1 is never settled when its lap-1 route fails in an edit. Only `Bridged` lines fall back to `settle_auto` on a failed route (world/impact.rs:334-345).
- **How a ring gets there:**
  - `affected_lines` gives each line one reason (`Why`).
  - A ring that needs lap 1 is tagged `RingLap1` at impact.rs:237-238. That check comes before the touched-stop check at :239-240.
  - So a ring with a stop at a station the edit touched never becomes `Settle`.
- **What `rederive_ops` then does with it (impact.rs:289-361):**
  - `RingLap1` is not in the settle-first branch at :317 (`Edited | Kept | Settle`). It goes straight to `route_once(&d, true)` at :334.
  - If lap 1 can't route, it hits `continue` at :345 with nothing written.
  - If a lap-1 route is found but `apply_runs` stores no return (`runs_gap`, or the ring turned balloon; net/cycle.rs:171), it also hits `continue` at :358 with nothing written.
- **Which stale stops survive:** a stop already off its path makes the ring `Kept` (:235), and Kept lines are settled. So the stale stops that survive are the ones I2 accepts (invariants.rs:231-236): side `EXACT_ONLY`, or `place: None` at a station that has become by-track.
  - The usual case: passing tracks laid at the ring's station. Its `place` stays None, and `outer_plat_ops` (passing.rs:407) skips the ring as a stopping line.
- **When it gets fixed today:** only on reload. world/load.rs:162-176 settles every running line. So the platform pick after a reload differs from the one right after the edit.

## 1. Simplest model and invariant
- **Invariant:** before the edit pass routes a line again, it settles that line's Auto stops on the path the line keeps. This holds for every line the pass takes up except a Broken or Bridged one. A route that succeeds writes over the settle later in the same batch (R23; E13 unchanged).
- **Model:**
  - The stored runs (`LineData.runs`) stay the one copy (R18, R20), and the edit pass stays their one writer.
  - The pass already settles Edited, Kept and Settle lines first (:317-333). `RingLap1` is the only remaining reason that can leave the pass with nothing written.
  - So the settle-first condition becomes the rule `!matches!(why, Why::Broken | Why::Bridged)` instead of a list of reasons.
  - **Broken** is left out because it has no runnable path to settle on.
  - **Bridged** is left out because it routes against its old cycle cost first and keeps its own settle if that fails (:335-344).
  - **RingLap1** goes through the settle-first branch. There `ring_lap1` (:325) is true, so it still goes on to try lap 1 (:332), exactly as a Settle ring does today.
- **Why nothing simpler works:**
  - **The review's patch** (`matches!(why, Bridged | RingLap1)` at :335) adds one more reason to the list and misses the exit at :358: lap 1 found, no return stored, nothing written. Settling first covers every exit, because the settle op is pushed before any of them.
  - **Reordering `affected_lines`** so a touched stop wins over RingLap1 (Settle already tries lap 1 at :325-326) breaks E13:
    - `settle_cands` are added after the Bridged scan (:254-269).
    - So a ring whose piece the edit lays again would turn Bridged. Doubling track at its station is the usual way to give it lap 1 back.
    - Bridged only moves a line onto a cycle at least 1 s faster (:295), so the ring would lose its E13 lap-1 try in that edit.
  - **Merging RingLap1 into Settle** has the same ordering problem. Settle also skips the pre-route `resplit_routed` (:300-316), which T-5671 needed for a ring with a stale run 1 (notes/T-5671.md:49-50).
  - **Settling Bridged first too**, to get a single settle site, changes crossover routing:
    - Bridged prices its old cycle from the runs it routes (`old_s`, :294).
    - Settling those runs first can flip whether a drawn crossover moves a line.
    - That is a routing change, out of scope.
  - **Not storing Auto stops' platforms at all** (working them out from the path when read) is far bigger. R18 stores track and side per stop, and T-5871 just made every reader read the stored runs.
- **Not a repair of something derived.** Settling is the R23 rule itself (Auto stops follow track changes). The change moves no state and stores nothing new.

## 2. Steps
1. **world/impact.rs: new module function `settle_kept(net: &Network, d: &mut LineData, back: &[PathEntry]) -> bool`**, beside `reroutes_off_path`.
   - It runs `settle_auto(net, &mut d.runs, &[d.path.clone(), back.to_vec()], d.balloon())`.
   - If the runs changed, it calls `d.sync_stops(net)`. It returns whether anything changed.
   - Doc: "R23: `d`'s Auto stops stand where the path it keeps stops; whether any moved."
2. **world/impact.rs `rederive_ops`, lines 317-333:**
   - The condition becomes `!matches!(why, Why::Broken | Why::Bridged)`.
   - The body keeps `bp`, then `if settle_kept(net, &mut d, &bp) { ops.push(Op::Line { id: l, data: Some(d.clone()) }); }`. This replaces :318, :320-321 and :327-330.
   - `off`, `ring_lap1`, the Rerouted row and the `continue` (:324-332) are unchanged. `off` still reads the settled `d.runs`.
3. **world/impact.rs `rederive_ops`, lines 334-345:** the fallback becomes `if why == Why::Bridged && settle_kept(net, &mut d, &net.back_path(l).unwrap_or_default()) { ops.push(Op::Line { id: l, data: Some(d) }); }`. The settle now exists once instead of twice.
4. **world/impact.rs:18-19, the `Why` doc:** RingLap1 reads "…routed by the writer to regain lap 1 when track allows (E13), its stops settled first as any line's but a Broken or Bridged one".
5. **tests.rs:** move `assert_settled` here from overtake/tests.rs:448-452 as `pub fn assert_settled(w: &TrackWorld, l: u32)`. overtake/tests.rs imports it with the other helpers (:7). One copy.
6. **wasm/loop_way_tests.rs:** new test `t5956_ring_without_lap1_settles_when_lap1_cannot_route`, beside t5668 (:226). The fixture is in section 9.
7. **notes/T-5956.md:** the Deletes block, plus two lines on why it settles first (the :358 exit, and the Bridged ordering).

## 3. Readers, from a search (owner first)
- **A line's stored runs (`line_runs`, `line_plats`, `line_stops`):**
  - **Owner:**
    - the edit pass: `rederive_ops` emits `Op::Line`, applied at world/reroute.rs:158-164;
    - routed runs are written by `CycleInput::apply_runs` (net/cycle.rs:138, R20);
    - the settle rule is `settle_auto` (runs.rs:552);
    - `set_line` rebuilds `line_plats` (runs.rs:870).
  - **Readers that now see the ring settled right after the edit:**
    - passing.rs:407 `outer_plat_ops` (via `runs_places`), which runs after the pass (reroute.rs:166-175);
    - wasm/platforms.rs:167 and :185 (`line_plats`), and :222 (`runs_places` of other lines);
    - platgoal.rs:264 and :286 (how many lines use each platform);
    - net/store.rs:975 (`StopRules.plats`, the router's input on later edits);
    - service/build.rs:351, :362 and :367;
    - world/impact.rs:385-398 `diff_impact` (`line_plats_snap`, `picks_of`), which makes the StopMoved rows;
    - invariants.rs:155-163 (I2);
    - world/load.rs:162-176, the settle on reload, which now finds nothing left to change.
- **`Why::RingLap1`:** impact.rs:18 (doc), :21 (enum), :238 (set), :289 and :300 (read), and :317 (now covered by the rule). Nothing outside impact.rs.
- **`settle_auto` callers:**
  - impact.rs:321 and :339 both go into `settle_kept`.
  - Unchanged: net/cycle.rs:167, runs.rs:726, world/load.rs:167, wasm/lines.rs:160, wasm/onetrack.rs:264.
  - Tests: net/cycle_tests.rs:431 and :491, wasm/balloon_tests.rs:364, overtake/tests.rs:450 (moves to tests.rs).
- **`affected_lines` / `rederive_ops`:** one caller, reroute.rs:157-158 (`apply_rerouted_inner`). Real edits, trials, quotes and dry previews all go through it, so previews keep matching (R36).
- **`assert_settled`:** overtake/tests.rs:464-471, :491-492, :503 and :692-693, plus the new test.

## 4. Deletes
```
## Deletes
symbols: (none: Why::RingLap1 stays for rings no stop of which the edit touched; settle_auto stays)
net lines: <= 0
```
What goes:
- the second copy of the settle-in-place (impact.rs:336-343), folded into `settle_kept`;
- the list of reasons at :317, replaced by the rule;
- the private `assert_settled` in overtake/tests.rs (moved, not copied).

## 5. What the player will see
Take a two-way ring line whose track only lets it run one way round. It now picks its platforms as soon as you edit a station it stops at, such as by laying passing tracks there. Before, it kept its old pick until the game was reloaded. Until then the platform panel showed the old pick, and laying passing tracks could leave the ring out when choosing which line moves to the outer platform. The next load could then quietly move it to another platform. Now the edit and a reload agree. The edit's list of affected lines may show "stop moved" for such a ring where it showed nothing before. There is no new player text, and no changelog item (too rare and fiddly to describe).

## 6. Edit time
- **No new scan.** Nothing scans the whole world inside a loop over stops, pairs or lines.
- **Added work per edit:** one `settle_auto` per `RingLap1` line, linear in the ring's stops and path.
  - Every track edit already routes each such ring once (impact.rs:206-210, :334, E13), and that costs far more.
  - For a ring whose stops the edit didn't touch, the settle changes nothing, since the ring was settled at load or at its last edit. So it adds no op.
- **No cache skipped, and no whole-save work per edit or preview.** Previews run the same pass, at the same small extra cost.

## 7. Derived state
None new.
- The stored runs stay the one copy.
- `line_plats` and `line_stops` are rebuilt by `set_line` when the `Op::Line` applies, as for every settled line today.
- Undo replays the inverse of the same `Op::Line`.

## 8. Production files
- **Code:** world/impact.rs.
- **Tests:** wasm/loop_way_tests.rs, tests.rs, overtake/tests.rs.
- **Notes:** notes/T-5956.md.
- **Docs: none.**
  - A bug fix makes the code match existing rows (track-rules.md Part C).
  - E13's Code column already names `affected_lines` and `rederive_ops`, and its Check column already names `wasm/loop_way_tests.rs`.
  - R23 already names `rederive_ops`, and docs/track-and-service.md:1812-1814 stays true.
- **Overlap with open trees: none.** `git status` in t5685, t5815, t5878 and t5952 shows no changes under world/, overtake/, tests.rs or loop_way_tests.rs.

## 9. Done command, fixture, budget
- **Fixture:** copy t5668's setup (wasm/loop_way_tests.rs:226-237).
  1. Build the ring:
     - `triangle()` (:11, wrapping `single_triangle`, tests.rs:2310);
     - `line(&mut a.w, &[n[0], n[1], n[2], n[0]], ..)`;
     - `a.set_edge_oneway(e[0], 1)`.
     - Assert that `line_back` is None and that `a.w.net.ring_needs_lap1(l)` holds.
  2. Make stop B stale in a way I2 accepts:
     - `a.w.net.line_runs[l as usize][0][1]` gets `side = EXACT_ONLY, place = None`.
     - If run 1 isn't empty, clear it (as impact_tests.rs:949 does). Otherwise `resplit` makes the line Kept, and the test passes on master.
     - Assert as a precondition that `settle_auto` on a clone changes the runs.
  3. The edit: `a.run(Op::Station { node: n[1], data: a.w.net.station_data(n[1]) })` returns 0. This is the edit that changes nothing at a station, as in impact_tests.rs `touch` (:741-744).
  4. Assert:
     - the line is not broken;
     - `line_back` is still None (lap 1 still can't route);
     - `crate::track::tests::assert_settled(&a.w, l)` passes;
     - `line_breaks(l)` is empty.
  5. **Run the test before steps 1-3 and see it fail.** If it passes on master, the setup reached Kept or Settle instead of RingLap1: stop and report the shape.
- **Commands:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5956` (before and after the fix)
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (the changed modules; the landing runs `--full` on the rebased tree)
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`
  - `node trainworld/checks/deletes.mjs trainworld/notes/T-5956.md`
  - `node trainworld/checks/line-limit.mjs`
  - `node trainworld/checks/gates.mjs --change fix`
- **Stop rule:** if a t5668, t5671 or T-5583 test fails, write which exit it took and hand back. Don't change the order of checks in `affected_lines`.
- **Budget:** the "Trip figures, sim" row.
  - No WASM build and no boot-smoke.
  - The NYC figure diff can be skipped: a loaded save is already settled (load.rs:162-176), so no figure on a real save moves.

## 10. Estimate and builder
- **Similar finished tasks:**

  | Task | Minutes, launch to landing | Lines |
  |---|---|---|
  | T-5871 | 41 (launched 14:05:45, landed 14:47:04, landings.jsonl:368) | about +40/-45 planned |
  | T-5672 | 32 | +77/-60 |
  | T-5866 | 75 | +112/-98 |

- **This one:** about +15/-20 production lines and about 30 test lines. **About 30-35 minutes, Gemini Neon** (track work), one landing, no split.

VERDICT: simplest
edit time ok (one settle_auto per lap-1-less ring per track edit, beside the route each already gets)
derived state: none new
visible: a ring with no lap 1 now settles its platform picks in the edit, not at the next reload
gaps: two, neither in this task.
- The review's other half stays open: lines already broken when an old save's passing tracks are laid on load (`allow_mend=false`) are not settled. A broken line has no runnable path to settle on, so this remains T-5871's "on the edge" item.
- Settling Bridged lines first would give one settle site, but it changes crossover routing.
