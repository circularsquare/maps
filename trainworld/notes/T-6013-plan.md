# T-6013 plan: platform circles on loop lines add their stop

**Orchestrator, 12-10 (part of the plan):** normal loops are included (same guards; her 12-09 "treat these as exact"
covers a platform circle on a normal line too); step 4 following `slot_indices` on open lines is accepted (a tie may land
in another slot); not a big design, no ack, one changelog item. Whichever of T-6013 and T-6030 lands second folds
`leave_copy` and `departing` into one helper.

**Calls made mid-build, 12-10 (orchestrator 10), from the builder's failing tests after the Opus review:**
- `net/cycle.rs` `apply_runs` refreshes a ring lap's derived first copy after a flex flip (it went stale: I2 on run 1
  stop 0).
- `net/cycle.rs` `route_cycle_in` no longer drops a Pinned lap 1 that fails to route and counts the cycle at half cost;
  the cycle fails instead (a ring's second lap was silently discarded).
- `runs.rs` `sync_stops` merges closed rings too (it skipped them).
These are the faults the plan said removing the guards would uncover, fixed where they live. Test A's Tail and Branch
clicks use the side a train arrives from (setup only).

Read-only round (Opus, 2026-12-10), written against master 88699f952 (T-5861 landed). Source: notes/T-5970-design.md
section 2 and its "New task" text. Paths are under `trainworld/sim/src/track/` unless they start with `app/`. Nothing
here was run. Rules enforced: R24 (a train stops only at a platform serving the way it arrives), R36 (the hover is a dry
run of the click), D4 + E22 (the clicked stop goes in the quickest of the shortlisted slots), and the 12-09 principle at
the top of track-rules.md (on an exact line a click changes only the stop it names).

## Simplest model and invariant
- **Invariant:** on every rail line, open or closed, each platform the line could stop at has a circle, and a click on
  it does what its hover says (R36): takes that stop off, moves it to that platform, or adds it on that platform in the
  quickest shortlisted slot of the lap that arrives that way. A click never opens or closes a loop.
- **What is wrong today is bigger than the design note says.** A loop has no circles at all: `line_platforms`,
  `platform_reach` and `line_platform_users` return nothing for a closed line (wasm/platforms.rs:164, :181, :203), the
  app hides them too (`buttonsFor`, app/src/map/stopMarkers.ts:491, `closedLine()`), and `plan_click` refuses
  (:746). So on a balloon or ring, exact or not, no circle shows and Add a stop after is the only way to name a platform.
- **The model:** a loop is an ordinary line to a platform click. The five guards go. Where a slot may go in a lap
  already has one owner, `slot_indices` (wasm/route_search.rs:799; inside the lap on a loop), which T-5970 made the
  shared try order; `plan_click` step 4 takes its positions from it instead of its own `0..=len`. Nothing new is stored.
- **Why nothing simpler:** deleting the guards alone wakes four faults they hid. Each is fixed at its owner, not by a
  loop branch in `plan_click`:
  1. step 4 inserts before a lap's first stop or after its closing one, and on a balloon prices a run 1 the router
     ignores (`!d.one_way` is the wrong test: a balloon need not be one-way, and an open line keeps a stale `one_way`);
  2. the closure filter `not_closed` (:1029) drops every candidate of a two-way ring, whose run 0 is closed;
  3. a ring lap's first copy stores the side its trains **leave** by (runs.rs:602-610 `came_in`; exact_tests.rs:1918
     asserts it differs from the closing copy), so read as a platform it lights the circle of the other direction,
     and a move that pins only the closing copy leaves it stale;
  4. `remove_at` re-closes only run 0 (runs.rs:269), so taking the start station off a two-way ring's run 1 (by a
     circle, or today by the panel's Remove, platforms.rs:288) leaves run 1 open.
- **Simple loops are in.** The same guards hide circles on normal loops with Pick platforms on; step 3 already prices
  closed orders through `slot_orders` (balloon stem growth, reversed circle lap). Keeping them out would need a
  `d.exact` test in five places.

## Changes
- **wasm/platforms.rs**
  - `line_platforms`, `platform_reach`, `line_platform_users`: drop `closed(&d.stops)` from the refusal, and the doc's
    "Empty for a loop" clause.
  - `plan_click`: drop `exact_closed(&d.runs[0])` from the first refusal.
  - New `leave_copy(runs, r, i, balloon) -> bool`: `i == 0` on a closed lap that is not a balloon. One owner for "this
    copy is not a platform the player set".
  - `station_platforms` and `platform_on` read the runs with leave copies left out (built once per call, not per node
    or row). `plan_click` steps 1 (Off) and 2(a) (Move) instead skip a stop where `leave_copy` holds on its real index
    (check fix 2): `remove_at` and `pin_with_twin` take indices into the stored runs, so they never index a stripped
    copy. Removing the closing copy already removes and re-closes through `remove_at`.
  - `end_twin`: on a ring lap (closed, not a balloon) the closing copy's twin is the first copy. `pin_with_twin` pins
    the closing copy and, for a leave-copy twin, blanks its side and platform and keeps its pin, so
    `fill_first_exact_stop` (net/paths.rs:1259) and `settle_auto` refill it from where trains stand, as after
    `reclose_exact_loop`. Balloon and open-line twins unchanged.
  - `plan_click` step 2(b): its `else` arm (shared ends by run 1) is the open-line arm; a ring lap has no shared end
    and skips 2(b). The balloon arm is unchanged.
  - `plan_click` step 4, `shortlist_run`: positions come from `slot_indices` over the run's nodes (open: append,
    interior ascending, prepend; closed: interior only), kept through `no_adj`, `passed_slots` and `shortlist` as now.
    Run 1 is priced when it has stops (`!d.runs[1].is_empty()`), replacing `!d.one_way`.
  - `plan_click` step 4, ends: on a balloon whose station is not on the line, one stem-growth candidate (the clicked
    stop pinned as both first and closing copy), the balloon's match for an open line's keep-both `end_exts` and for
    `slot_orders`' growth order (route_search.rs:815-816). `end_exts` stays open-line only. The old end's first copy
    (now index 1, the way out) is made Auto with no side or platform; its closing copy keeps its pin (check fix 1). A
    balloon's two end copies both hold the platform trains arrive at on the way back (`came_in`, runs.rs:608), so left
    as is the way-out copy would hold the return platform: `exact_platform_counts` (runs.rs:132) would count it twice
    and `new_dup_refused` refuse the candidate, and `free_passed_ends` returns early on closed runs. This is E21 (the
    departing copy of an end that becomes a through stop goes Auto, the router settles it, `settle_auto` pins it on an
    exact line) for a balloon, and matches T-6030's "a departing copy holds no pin".
  - `not_closed` becomes "the candidate's run 0 is closed exactly when the line's is" (a click never opens or closes
    a loop), applied to `end_exts`, stem growth and `cands` alike.
  - `plan_click` step 1 (Off, the `one_way_left` block) and step 3 (`pinned`): drop `!exact_closed(..[0])` from the
    tests that set `one` (check fix 3). On a normal two-way ring a one-side platform click takes the station out of
    the other lap, and without `one` the next edit puts it back in both (R49). Both guards were unreachable until now.
- **runs.rs**
  - `remove_at`: the closing-twin branch applies to whichever run `r` is closed (as `drop_station` already does per
    run, :298), not run 0 only. The open-line shared-end branches are unchanged.
  - `autofill_in`, `player_one`: drop `!old_closed` (check fix 3), so a ring keeps a player's one-way stop. No stored
    loop has `one` set today (both setters skipped loops), so existing loops route as before.
- **app/src/map/stopMarkers.ts**
  - `buttonsFor`: drop `this.closedLine()`. `closedLine`'s other readers stay (:1144, :1147, :1319, :1328: loop tags
    and the right click).
  - The platform circle's hover tag (the `loop` row, :1121) and the marker's tag (:1147) get their right-click row
    from one helper, so a lit circle on a loop says "Right click to open" (`stopMarkers.rightOpen`, an existing
    string) as the marker does (check, minor).
- **Docs:** docs/ui-building.md: the exact-stops circles paragraph (:1245), circles show on loops too and a click adds
  the stop inside the lap; the Pick platforms paragraph (:1313-1314 "on an open line" and :1329 "A loop, ... keep the
  plain marker"), loops get buttons too (check fix 4). docs/track-rules.md R24's Check column adds the new ring test. No new row: R24, D4 and E22
  already say what a loop click does. Changelog: one raw item (area lines): platform circles now show on loop lines,
  and a click adds, moves or removes that stop.

## Readers, from a search
| Thing | Owner | Readers |
|---|---|---|
| `plan_click` refusal (goes) | wasm/platforms.rs:746 | `platform_stop` :272 <- app/src/workers/clockEdits.ts:458; `can_platform_stop` :735 <- `platform_reach` :191; runs_tests.rs:117 |
| `line_platforms` / `platform_reach` / `line_platform_users` loop refusals (go) | platforms.rs:164, :181, :203 | app/src/workers/clockQueries.ts:23-25 <- app/src/map/stopMarkers.ts:477-478, :560; her_cases_tests.rs:29-46; runs_tests.rs:112, :178, :482, :526; exact_tests.rs:291, :379-385, :440, :1675, :1704, :1991-2005, :2189-2192, :2337, :2400; oneleg_tests.rs:951, :983; plats_tests.rs:285, :356, :367, :441, :599; checks/t5419-tallinn-invariants.mjs:89 |
| `closedLine()` in `buttonsFor` (goes) | app/src/map/stopMarkers.ts:1350 | :491 goes; :1144, :1147, :1319, :1328 stay |
| `slot_indices` (new reader) | wasm/route_search.rs:799 | route_search.rs:678 (`best_slot_among`), :814 (`slot_orders`); new: platforms.rs step 4 |
| `shortlist` | route_search.rs:829 | platforms.rs:881, :957; lines.rs:1359 |
| `passed_slots` | wasm/lines.rs:1444 | lines.rs:1480 (`stopped_at`); platforms.rs:942 |
| `end_twin` / `pin_with_twin` | platforms.rs:329, :348 | :349, :892; :828, :843, :849, :891; balloon_tests.rs:450; tests.rs:333, :338 |
| `has_plat` / `matches_plat` | runs.rs:258, :243 | platforms.rs:1139, :1144 (`station_platforms`); :772 (step 1); runs.rs:259 |
| `platform_on` (wasm) | platforms.rs:150 | :1146 |
| `one` on a loop (setters at platforms.rs:788, :895; reader `player_one`) | runs.rs:424 `autofill_in` | every `autofill`/`autofill_in` caller, about 25 (net/cycle.rs:134, net/edit.rs:364-368, runs.rs:358-365 and :839, wasm/lines.rs (11), platforms.rs:389, :884, :908, crossovers.rs:1851, route_search.rs:306, standin.rs:81, mend.rs:154, onetrack.rs:258, world/impact.rs:340, world/load.rs:66); only a loop with a stored `one` changes, and none exists before this landing |
| Right-click row of a stop tag | app/src/map/stopMarkers.ts:1147 (marker) | :1121 (platform circle), new reader of the shared helper |
| `remove_at` | runs.rs:264 | platforms.rs:288 (`remove_exact_stop`, the panel's Remove), :777 (step 1); lines.rs:331 (run 0); runs_tests.rs:405 |
| A ring's first copy (written) | net/paths.rs:1259 `fill_first_exact_stop`, runs.rs:632 `settle_auto` | read as a platform only through the rows and steps above |

## Deletes
- wasm/platforms.rs: `exact_closed(&d.runs[0])` in `plan_click`'s first refusal; `closed(&d.stops)` in
  `line_platforms`, `platform_reach`, `line_platform_users` and the "Empty for a loop" doc clause; step 4's
  `0..=d.runs[r].len()` loop bound and `!d.one_way` run-1 test; `not_closed`'s `had_r1` form; the two
  `!exact_closed` tests before `one = true` (steps 1 and 3).
- runs.rs `remove_at`: the `r == 0 &&` in `was_closed`; `autofill_in`'s `!old_closed` in `player_one`.
- app/src/map/stopMarkers.ts `buttonsFor`: `|| this.closedLine()`.

## What the player will see
On a loop line, balloon or ring, the line tool now shows platform circles at stations, as on open lines (for a normal
line, with Pick platforms on). Clicking one adds the stop on that platform, in the quickest place on the part of the loop
whose trains arrive that way; on a line that turns back round a loop, the circle for each direction at a station on the
stem puts the stop on that leg. A lit circle takes the stop off, and another platform's circle moves it there. A circle
at a station past a balloon's end makes it the new end. The hover says the same as the click, and a click the track
can't honour offers crossovers or is refused, as on open lines. The loop's start station lights one circle per lap.
No new player text. Not a big design: no new kind of control and no rule a player reasons about changes; tell her
after landing.

## Edit time and derived state
- **Edit time ok.** No whole-world scan inside a loop over stops, pairs or lines. A loop's hover now prices what an open
  line's does: per row, one dry `platform_stop`, which prices at most 4 shortlisted slots per lap plus pass slots plus
  one stem growth (E22). `line_platforms` on a loop is the same per-node walk as on an open line, plus one copy of the
  runs per call. No cache skipped, no whole-save work.
- **Derived state: none new.** A ring's first copy is already routing's (start_stand); this plan stops reading it as a
  player's platform and blanks it on a move so routing writes it again.

## Production files
- `trainworld/sim/src/track/wasm/platforms.rs#plan_click#line_platforms#platform_reach#line_platform_users#station_platforms#platform_on#end_twin#pin_with_twin#leave_copy`
- `trainworld/sim/src/track/runs.rs#remove_at#autofill_in`
- `trainworld/app/src/map/stopMarkers.ts#buttonsFor` plus the platform-circle hover tag's method (:1121) and the marker
  tag's (:1147), and the new shared right-click-row helper
- `trainworld/sim/src/track/wasm/exact_tests.rs#t6013_circle_on_turned_exact_line_picks_its_leg#t6013_circle_on_ring#rows_match_clicks`

## Done command, tests, stop rules
- **Premises first, on unchanged code:** test A's setup shows no row at Branch in `line_platforms` and `platform_stop`
  refuses. After the guards go (before the other changes), test B's ring lights two circles at its start station
  per lap; if it lights one, `leave_copy` and the `end_twin` ring arm are not needed: skip them and report.
- **Test A** (exact_tests.rs; setup copied from stop_edit_tests.rs:495-521: `turn_tests::teardrop()`, Branch, line B,
  `turn_end` at Mid, exact), plus a station Tail on the single-track tail (`scenes::teardrop`, 0..400 m):
  - `rows_match_clicks`: for every row of `line_platforms`, `platform_reach` says Ok exactly when a click on a loaded
    copy returns 0 or leaves an offer (copied from runs_tests.rs:112-134).
  - Each of Branch's two heading circles, from the same start (undo between): returns 0, lays no edge, Branch lands in
    the half of run 0 whose train arrives with that heading, Pinned at the clicked platform; run 1 stays empty; the
    line stays closed; `others_kept` (exact_tests.rs:2476) holds.
  - Tail: if its click is taken, Tail is run 0's first and closing stop, First's way-back visit keeps its pin and
    platform, and First's way-out visit is Pinned (settled by routing) at a platform serving the way out.
- **Test B** (exact_tests.rs; the four-corner double ring of exact_tests.rs:1617-1634, run both ways, with one more
  station on a straight side left off the line), for exact and for a normal line with platform buttons:
  - the start station lights one circle per lap;
  - the new station's circle for each heading adds it inside the lap of that heading, the lap stays closed, and on
    the exact line `others_kept` holds;
  - the lit run-1 circle at the start station takes it off run 1 only, and run 1 stays closed;
  - normal line only: after a one-side circle click puts the new station in one lap, one more station click elsewhere
    leaves it in that lap only (`one` kept);
  - `rows_match_clicks` holds.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test exact_tests` while working, then
  `agent_cargo.py test --full` once (step 4's try order now follows `slot_indices` on open lines too, so platform-click
  ties there change). A failing test that pins an open exact line's platform click to a tied slot: stop and report its
  first failing assert with both slots' cycle costs. Any other failure: stop and report.
- `npm run check --prefix trainworld/app`; `agent_cargo.py wasm`; one game run with `node trainworld/checks/play.mjs`
  on a new game: a turned exact line, hover then click a stem station's circle, one screenshot.
- `node trainworld/checks/track-rules.mjs --enforce`; `node trainworld/checks/gates.mjs --change fix`.
- **Budget:** "App logic" plus "Trip figures, sim" with `--full`. Load and track-edit rerouting don't call
  `plan_click`, so the NYC figure diff at landing can be skipped.

## Overlap with master today
- **T-5861** landed (88699f952); this plan is read against it.
- **T-6024** (tree t6024: wasm/lines.rs, LineInspector.tsx, clock*.ts, docs/ui-building.md :1219-1228): no shared code
  part; the ui-building edits are different paragraphs.
- **T-5877** (tree t5877: vias, crossovers.rs, route_search.rs, runs.rs `run_nodes_opt_of`, paths.rs): it adds
  `SHORTLIST_K` beside `shortlist`. T-6013 edits neither file's parts (it reads `slot_indices` and `shortlist`). If
  T-5877 lands first, step 4's literal 4 reads `SHORTLIST_K`; if second, T-5877 changes it.
- **T-6030** (next, notes/T-6030-plan.md): runs.rs (`share_ends`, new `departing`, `drop_station`, `free_passed_ends`;
  not `remove_at` or `autofill_in`'s body) and platforms.rs
  `settle_edit` plus the end-extension comment inside `plan_click`: whichever lands second re-greps `plan_click`. Its
  `departing` (an open line's mirrored first copy) and this plan's `leave_copy` (a ring's) are one idea: the second
  to land folds them into one helper.

## Estimate and builder
- Similar landings, launch to landing: t6019 48 min (platforms.rs, +7/-67); t6017 70 min (+93/-91); t5971b 106 min
  over two runs (+164/-125, the same `plan_click` step 4).
- This task: about +85/-25 production lines in two Rust files and a few app lines, two tests of about 170 lines, a
  WASM build and one game run: **about 95 min** (Neon's check fixes add about 5), one landing. If it runs long, the safe boundary is after test A passes with
  the guards, step 4 and `remove_at` done; the ring leave copy then becomes its own task (rings would light a second
  circle at the start station until it lands).
- Builder: Gemini Neon, Opus code-written review before landing.
- Neon's check (notes/T-6013-check.md, PASS WITH FIXES): all four fixes and the minor hover-tag note are folded in
  above (stem growth frees the old end's way-out copy; steps 1 and 2(a) skip leave copies by real index; `one` kept on
  rings; the two Pick platforms doc lines; one right-click row helper for circle and marker tags).

VERDICT: simplest
