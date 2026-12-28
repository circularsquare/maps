VERDICT: simplest

1. **Simpler model:** Landing 1 removes ~60 lines of leftover open-line twin/second-copy code for ~28 in (net ~32 lines shorter), routing every open-line stop move through the existing `Circuit::change_stop` (`19f6a5a70:trainworld/sim/src/track/circuit.rs:260-271`) and leaving `end_twin` strictly loop-only (loop-only cleanup stays for T-8055; no second model or old-save fallback is kept).
   - rule: Clicking another platform of a station moves an unpinned stop there (or opens/closes an end via A), updating that stop once for both runs; exceptions: none.
2. **Edit time:** edit time ok
   - Replaces `Ring::with` + `recut` + `cut` on exact-line moves with O(lap) `Circuit::change_stop`, drops `end_twin` lookups on open lines, and removes redundant checks in `click_visit` and `exact_stops_has_new_dup`. No whole-world scan, skipped cache, or whole-save work on edits; step 1 is a temporary decoded-only probe before editing.
3. **Derived state:** derived state: none
   - Deletes `OpenEnd.twins` (`19f6a5a70:trainworld/sim/src/track/wasm/platforms.rs:111`); `OpenEnd::copies` computes the leaving copy on demand from `Circuit::arrival` (open lines) or index 0 (balloons).
4. **Visible extras:** visible: as asked
   - No player-visible changes, no new or changed strings, no changelog item.
5. **Limits:** limits: ok
   - No fixed speed or memory number in any stop rule; no penalty, rule, refusal, or test limit removed or loosened; 0 track-rule rows added or rewritten in Landing 1 (verified [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L107-L131)).
6. **Gaps:** gaps: two small Landing 1 fixes (and minor line-number drift in Section 7: +3 lines in `platforms.rs`)
   - **`promoted_stand_in` (`19f6a5a70:trainworld/sim/src/track/wasm/platforms.rs:1351-1358`):** Section 7 lists `1351` as a `pin_with_twin` caller, but Section 3 omits it. It still runs `pin_with_twin` + `with_runs` on open normal lines. Usually safe because `for r in 0..2` pins both runs, unless `station` also appears earlier in the arriving run while being the leaving copy at index 0 of the other run (if the arriving copy was already pinned, `join`'s `prefer_pinned` would drop the leaving copy's pin). Section 3 should either switch it to `each_stop` + `move_visit`/`change_stop` or explicitly note why it stays.
   - **`OpenEnd::open` and `copies` (`19f6a5a70:trainworld/sim/src/track/wasm/platforms.rs:120-132`):** When `OpenEnd.twins` goes, `OpenEnd::open` must still clear `(r, 0).pin = Pin::Auto` on a balloon (today lines 128–130 do this via `self.twins[r]`), and `copies` must guard `arrival(1 - r, 0)` with `!runs[1 - r].is_empty()` so lines with no way back don't look at empty run 1.
   - **Commands, tests & budget:** `trainworld/checks/edit-work.mjs` and `held-saves.mjs` exist; every Landing 1 command (`agent_cargo.py test --full`, `edit-work.mjs`, gates, typecheck) is allowed in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L61-L90) (`edit-work.mjs` compares against master, so T-8054 launches after `tw/t8050` lands on master per `{waits:T-8050}` in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L386)). Note that `t6205_real_saves_invariant_every_lit_platform_has_visit` (`plats_tests.rs:917`) is `#[ignore]` so `--full` skips it (`t7864_a_click_changes_one_stop` in the same R71 row does run). Game run budget and 2-run stop instruction are present.

## Specific checks requested

1. **Every "never reached" / "only loops" / "always yes" claim:**
   - **One-stop pair (`platforms.rs:1497-1504`):** Confirmed unreachable. Exact 1-stop lines have `ring.is_some()` (`ring.rs:36`) and return at `1427`; normal `!on_line` returns at `1493`; normal `on_line` with `A.node == station` fails `!conflicts_with(&new_stop, false)` (`runs.rs:217`); normal `on_line` stand-in (`A.serves == station, A.node != station`) is found by `click_visit` (`platforms.rs:247-276`, `movable` is always true when `!d.exact`) and returns at `1405`.
   - **`remove_at` twin branch (`runs.rs:534, 544-546`):** Confirmed dead in production. Sole non-test caller `drop_visits` (`ring.rs:289`) only runs when `ring(&self.circuit)` is `None` (`n0 == 0`, `exact_closed(&runs[0])`, or `n1 == 0`), where `end_twin` always returns `None` (`runs.rs:519`). Only `t7155_turn_stop_removal_keeps_runs_joined` (`runs_tests.rs:1335-1366`) exercises the open half.
   - **`beside` (`platforms.rs:1506`):** Confirmed loops-only. Exact open lines with a way back leave at `1427`; normal lines with `visit.is_some()` always have `movable == true` and leave at `1405`, so `!d.exact` reaches `1506` only with `visit == None`.
   - **`click_visit` shared-end check (`platforms.rs:287-296`):** Confirmed always true on running (`!d.path.is_empty()`) open lines: either `runs[1].is_empty()` or `joined == true` (1-stop two-side lines have empty `d.path`), and `runs_of` (`circuit.rs:120-125`) guarantees `same_plat`.
   - **`exact_stops_has_new_dup` (`runs.rs:449`):** Confirmed redundant on joined open lines (`arrival(0, 0) != (0, 0)` and `arrival(1, 0) != (1, 0)` already skip both).
   - **`pin_with_twin` in `plan_click`'s `pinned` (`platforms.rs:1442-1449`):** Confirmed safe (`!on_line` means both copies are `Pin::Auto`, so `join`'s `prefer_pinned` keeps the newly pinned copy; "between the ends" by index `idx > 0 && idx + 1 < c[r].len()` matches `end_twin(...).is_none()`). Only `promoted_stand_in` (`1351-1358`) was missed (see gap above).
2. **Step 2's leaving-copy trap & `update_runs` paths:**
   - Verified: `click_visit` (`platforms.rs:237-243, 289`) can return `(0, 0)` on both normal and exact open lines. Routing `move_visit` through `Circuit::change_stop` (`circuit.rs:260-271`) resolves `(0, 0)` via `self.arrival(0, 0)` to the arriving copy in `laps[1]` and rebuilds `runs` via `stood()`, avoiding `update_runs` + `join`'s `prefer_pinned` trap. `add_stop_in` (`lines.rs:1039-1045`) also switches off `update_runs` onto `move_visit`. The only remaining `pin_with_twin` + `with_runs` open-line paths are `pinned` (`1442`, safe because `!on_line`) and `promoted_stand_in` (`1354`, flagged above).
3. **Loops, balloons, and lines with no way back:**
   - **Loops & balloons:** `move_visit` keeps `update_runs` + `pin_with_twin` when `exact_closed(&runs[0])`; `end_twin` keeps its `exact_closed` branch (`runs.rs:507-517`); `click_visit` keeps its balloon branch (`platforms.rs:282-285`); `OpenEnd::open` keeps balloon `(r, 0)` clearing once fixed per gap 2 above.
   - **Lines with no way back (`runs[1].is_empty()`):** `joined == false`, so `arrival(r, i) == (r, i)`; `change_stop` mutates `laps[0][i]` directly (identical to `pin_with_twin`); `end_twin` already returned `None`; `click_visit` already treated `runs[1].is_empty()` as `true`; `OpenEnd::copies` stays `None` once guarded with `!runs[1 - r].is_empty()`.
4. **Landing 1 alone:** Leaves the code strictly simpler (~32 lines shorter, one door `Circuit::change_stop` for all open-line moves, `end_twin` loop-only). Nothing simpler reaches the same since `Circuit::change_stop` and `Circuit::arrival` already exist in `19f6a5a70`.
5. **Landings 2 and 3 vs T-8106 and T-7783:** Both **T-8106** and **T-7783** can do without Landings 2 and 3.
   - **T-8106** ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L395-L397)) simplifies `place()` in `circuit.rs` (called by `set_runs`/`vias_along` when a whole new stop list arrives) and lifts the 4-waypoint / one-way-loop turnaround limits; `Ring`/`recut` already bypasses `place()`.
   - **T-7783** ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L428-L431)) unifies the app↔sim stop/waypoint messages and removal guard; `Circuit::insert_via`, `insert_stop`, and `remove_via` (`circuit.rs:287-307`) already exist.
   - Spending ~145 min of Opus + a dual-`ring.rs` probe for ~50 net lines with 4 waypoint traps and no bug fixed is not worth doing before T-8106 and T-7783; closing after Landing 1 (as Section "Said first" notes) is the right call.

## Goals

- T-8054 carries no `{goal:...}` tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L386).
- goals: none further away (checked all goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L55); no new refusal, rollback, or behaviour change).

CHECK: PASS WITH FIXES
