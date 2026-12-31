VERDICT: simplest

1. **Simplicity & rule.** The core model — clearing `lit` and turning a `faced_on` end round in [`passed_end.rs`](file:///C:/Users/anita/projects/maps/.tw-trees/t8371b/trainworld/sim/src/track/wasm/passed_end.rs) while keeping [`RunStop::turns_here`](file:///C:/Users/anita/projects/maps/.tw-trees/t8371b/trainworld/sim/src/track/runs.rs#L312) as the sole reader — is the simplest model (no second model or old-save fallback). However, Step 1's second walk (`least_hop_m` to "the line's nearest other stop") is unnecessary when the end already stores `s.side < 2`: comparing the waypoint's leaving side against `s.side` (falling back to the adjacent run stop only when `s.side >= 2`) is simpler and avoids the ring/U-shape bugs below.
   - rule: A stop or waypoint placed past a line's end turns that end into an ordinary stop (one platform, no turn-back signs); exceptions:
     - On an end loop, a `faced_on` stem end stays as it is (Step 2) — **drop** (leaves the stem end broken when its only lit sign was on the against-track).
     - With a waypoint in the hop *before* the end, a `faced_on` end is not turned round (Step 2) — **drop** (breaks "Add a waypoint before East" on the against-track).
     - Waypoint unreachable within `2 * straight + HOP_EXTRA_M` keeps the signs (Step 1) — **keep** only if bounded by `s.side` / route, or note as a limit.

2. **Edit time:** edit time ok. `turn_at_waypoints` only walks when an end's adjacent hop has a waypoint, bounded by `2 * straight + HOP_EXTRA_M` (`net/aims.rs:353-394`, `wasm/stop_places.rs:553`), and `with_via` is followed by full cycle routing anyway. No world scan, no cache, no work on other lines.

3. **Derived state:** derived state: none. `lit` is cleared on the candidate `LineData` itself; `RunStop::turns_here` remains the single reader (`net/cycle.rs:493`, `runs.rs:1141`, `save/migrate_runs.rs:84-87`).

4. **Visible & controls:** visible: as asked (pending Anita's yes on Track 6 ask `a-2026-12-31-37`). controls: none new.

5. **Limits:** limits: ok. No fixed speed/memory stop rule, no track rule row added/reworded (`docs/track-rules.md` unchanged), no refusal loosened (except removing the accidental `WrongWay` refusal caused by a sign holding trains).

6. **Gaps:** gaps:

   - **Focus 1 — Step 1 ("past or not") answers wrong on real layouts:**
     - **Open line on a ring of track:** Open line `West (12 o'clock) -> Mid (1 o'clock) -> East (8 o'clock)` clockwise on a 6 km double-track ring. `least_hop_m(East, Mid)` (`net/aims.rs:353-394`, undirected) picks the 2.5 km clockwise arc leaving East on its *past* side rather than the 3.5 km CCW arc. Result: a waypoint **between Mid and East** (6 o'clock) is judged "past East" and **wrongly strips East's Terminal signs**; a waypoint **past East** (9 o'clock) is judged "not past" and **keeps East's signs, blocking the waypoint**.
     - **Ambiguous "nearest other stop" (double track with Mid close by / U-shape):** On `A (-1000) -> B (5000) -> C (0)` (passing C on the way to B), A is geographically nearest to C (west) while the hop neighbour B is east — inverted answer if "nearest" means distance rather than hop neighbour.
     - **Waypoint on the station's own piece:** In [`scenes::double_line()`](file:///C:/Users/anita/projects/maps/.tw-trees/t8371b/trainworld/sim/src/track/wasm/tests/scenes.rs#L133-L145), West/Mid/East are cuts on one piece `main`. [`undirected_steps`](file:///C:/Users/anita/projects/maps/.tw-trees/t8371b/trainworld/sim/src/track/net/aims.rs#L420-L428) splits at East's centre (`2700 m`), so a waypoint placed *inside East's 120 m platform* (`2710 m`, still on the platform `2640..2760`) leaves by the east side and wrongly strips East's signs. Also, [`least_hop_m`](file:///C:/Users/anita/projects/maps/.tw-trees/t8371b/trainworld/sim/src/track/net/aims.rs#L356-L375) checks `from == to` and only checks the goal on popped nodes; catching a spot on the first step requires checking each expanded step `p` without short-circuiting `from == to`.
     - **First station & complex stand-ins:** [`end_stations`](file:///C:/Users/anita/projects/maps/.tw-trees/t8371b/trainworld/sim/src/track/wasm/passed_end.rs#L10-L14) returns `s.serves`, not `s.node`, so walking from `end_stations` walks from the wrong station if the end is a complex stand-in.
     - **Curved tail past `2 * straight + HOP_EXTRA_M`:** `least_hop_m` returns `None` -> signs stay -> waypoint blocked.

   - **Focus 2 — Step 2 & downstream `ViaPlace` uses in [`wasm/vias.rs`](file:///C:/Users/anita/projects/maps/.tw-trees/t8371b/trainworld/sim/src/track/wasm/vias.rs):**
     - **Real bug in [`via_slot`](file:///C:/Users/anita/projects/maps/.tw-trees/t8371b/trainworld/sim/src/track/wasm/vias.rs#L281-L288):** Step 2 says "With the waypoint in the hop before it, the list goes and nothing else changes." When East's only lit sign is on the against-track and the player clicks **"Add a waypoint before East"** (`gap = (0, 1)`) on the eastbound track past East, `with_via(d, (0, 1))` strips `lit` without flipping East, so `price(&places)` fails; then `other_run(0)` tries `(1, 0)`, which *does* flip East and succeeds -> `via_slot` wrongly returns `ViaSlot::WrongWay` ("One-way track runs the wrong way between these stations.").
     - `via_trip_ok` / `via_runs_ok` (`wasm/vias.rs:361-371`) are unaffected on open lines (`!runs[1].is_empty()` already holds regardless of `place.run`).
     - `stop_memo.via` (`wasm/vias.rs:60-71`) caches the *unmoved* `ViaPick.place` alongside the *moved* `runs`; re-running `with_via(&d, pick.place)` reproduces the moved line, though `pick.place` no longer matches the committed `(run, hop)`. `try_places`/`left_out` (`wasm/vias.rs:83-89`) and `prefer` on drag (`wasm/vias.rs:48-53`) similarly key on the requested `(run, hop)`.

   - **Focus 3 — `settle_edit` callers vs clicking a sign:**
     - **Yes, real bug on running normal lines at a Terminal.** [`platform_stop_in`](file:///C:/Users/anita/projects/maps/.tw-trees/t8371b/trainworld/sim/src/track/wasm/platforms.rs#L618-L623) commits `EditKind::Light` from [`TurnEnd::clicked`](file:///C:/Users/anita/projects/maps/.tw-trees/t8371b/trainworld/sim/src/track/wasm/platforms.rs#L210-L228) via `commit_line` -> `commit_line_in` (`wasm/platforms.rs:1378`) and `commit_order_with` (`wasm/platforms.rs:1406`), both of which call `settle_edit`.
     - In [`TurnEnd::at`](file:///C:/Users/anita/projects/maps/.tw-trees/t8371b/trainworld/sim/src/track/wasm/platforms.rs#L165-L168): `if x.side == side { turned } else { terminal && !d.exact && !turned && passed(r) }`. On a **running normal line** (`!d.exact`) at a Terminal where trains go past East to a waypoint and stop on the way back (`x.side != side`, `!turned`, `passed(r) == true`), `TurnEnd::at` returns `Some(TurnEnd { past: true, click: EndClick::Adds, ... })`! So signs **still show** (contradicting Section 1), and clicking one lights `s.light(own)` only for `settle_edit` -> `turn_at_waypoints` to strip `lit` right back off, making the click do nothing. Step 5 only handles stopped lines in `TurnEnd::at` and misses this running-line branch (and any Step 1 false positive where `turns(r)` is true).

   - **Focus 4 — Claim that no case is left where a waypoint is held up by a sign:**
     - False. Three cases remain: (1) "Add a waypoint before East" when East's only lit sign is on the against-track (`via_slot` returns `WrongWay`), (2) an end loop (balloon) whose stem end had only the against-track sign lit (Step 2 leaves it unchanged), and (3) a curved tail exceeding `2 * straight + HOP_EXTRA_M` or ring layout where Step 1 keeps the signs.

   - **Focus 5 — Section 7 steps a landing can't do as written:**
     - [`lay_tail_crossover`](file:///C:/Users/anita/projects/maps/.tw-trees/t8371b/trainworld/sim/src/track/wasm/plats_tests.rs#L1001-L1012) is a private `fn` in `wasm/plats_tests.rs`, not in `scenes` or `test_util`, so `exact_tests.rs` and `vias_tests.rs` cannot call it without moving/exporting it (`test_util` is not in Production files).
     - [`scenes::double_line()`](file:///C:/Users/anita/projects/maps/.tw-trees/t8371b/trainworld/sim/src/track/wasm/tests/scenes.rs#L133-L145) is a single piece `0..3000` and `lay_tail_crossover` only lays a crossover past East (`2790..2890`), so testing "another piece than the station's" requires extending track past `east_end`, and testing "the first station of the line" requires a crossover west of West.
     - Test count is OK: extending `a_stop_past_the_end_takes_its_sign_off` (in `t7864_a_click_changes_one_stop`, R48), `the_last_sign_holds_trains` (in `t6543_exact_end_uses_all_turning_room`, R93), and `a_waypoint_on_double_track_stores_a_joined_return` (R53) adds 0 new `#[test]` functions.
     - Done commands (`agent_cargo.py test --full`, `edit-work.mjs`) are allowed by [`tools/worker_allowlist.py`](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L61-L90), and readers in Section 5 match master (`wasm/tests/reach_tests.rs:717,800` also call `settle_edit`).
     - The game run in Section 7 ("her case at a Terminal") does not name a `docs/test-scenes.md` fixture or include the fallback instruction ("if it doesn't reproduce in 2 runs, stop and report the shape you need").

## Goals

- No goal tag on `T-8580` in [`TASKS.md`](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L362-L364).
- goal Track 6 further away: placing a waypoint past an end drops the player's picked turn-back sign(s), keeps only one platform where two signs were lit, and flips the arrival side when the only lit sign was on the against-track ([`GOALS.md`](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L23)). Ask `a-2026-12-31-37` is still unanswered; launch waits for Anita's explicit yes.

CHECK: FAIL
