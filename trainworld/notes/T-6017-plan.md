# T-6017 plan: exact stops stay fixed; other stops follow the cheapest route

Written 12-09 against master a66f7b7f5 (T-5978 landed at 08fdc69d1). Design, approved by her: notes/T-5978-design.md
section 3 and the hold task in section 5. Her words: "in exact mode always stay fixed", "in nonexact mode whatever",
other lines after someone else's edit "can switch". Paths are under `trainworld/sim/src/track/`. Nothing here was run.

**Amended during the build (orchestrator's answers to the worker's mid-run questions, 12-09 21:00-21:25; part of this
plan):** `autofill_in` takes the line's `exact` flag so `player_one` runs on normal lines only, the assumption this
plan already made under its readers (exact stops are all Pinned, so a Pinned stop in run 1 is no one-way stop there);
`sync_stops`' one-side test also requires `net.by_track(s.node)`; t5009 section 1 turns auto crossovers off in its
setup (the line's new crossovers are correct, the fixture didn't expect them); runs_tests and impact_tests compare like
with like (`without_plats`; path, back and node/side/place). Both one-way guesses go with T-6029 (the one-way act
stored on the stop).

## Simplest model and invariant
- **Invariant:** once a line has run, every stop of an exact line is Pinned, at the station, side and platform the
  player clicked or that it first ran at; an Auto stop goes where its line's cheapest cycle stops, leaning 0.05 s
  (`AUTO_MOVE_TIE_S`) to the platform it has. No third kind: B5's hold (an Auto stop held as if Pinned) goes.
- **One owner for an exact line's pins: `settle_auto`.** On an exact line it pins each stop the route stops at, filling
  only blank fields (no side, or no platform at a by-track station) and never rewriting a Pinned stop's set ones.
- **Why wider than the design's Gap 1.** The design counted blank Pinned stops from `stop_passed` and `served_both_ways`.
  Master puts Auto stops on exact lines in four more places, all held today by B5 alone and free once it goes:
  - a plain station click: `add_stop` -> `best_runs` -> `autofill_in`, whose fresh stop is Auto (runs.rs:395);
  - `seed_empty_lap1`'s exact branch (runs.rs:357);
  - E21's departing copy (`free_passed_ends`, runs.rs:233);
  - stations a loop turn passes (`turn_data` -> `autofill`, route_search.rs:298).

  Pinning in each would be five writers. One rule in `settle_auto` covers all of them, and set_stops' after-commit pin
  loop (lines.rs:70-79) becomes a copy and goes.
- **The loop turn (design Gap 2)** still needs `autofill_in`'s loop branch to keep run 1's stops. Without that, a
  return visit gets a fresh stop and is pinned where the turned route first runs, so the player's return platform is lost.
- **Nothing simpler:** run 1 deleted B5 alone and broke t5009 by clearing places (losing the lean too), not by dropping
  the hold (design section 3). Keeping B5 for exact lines only is the hold again, with a free fallback that her "the line
  just breaks" rules out.

## Order (prerequisites)
- **After T-6018.** `pinned_open` (net/validate.rs:330-342) checks every Pinned stop's platform with
  `exact_plat_exists`, which rejects stub-turn arrival platforms (T-6018's fault). An exact line whose Auto stop settled
  on such a platform runs today, because the check skips Auto. Once T-6017 pins it there, the line shows broken, at the
  next route or at load (load.rs:168).
- **After t5684 lands.** Its tree edits cycle.rs (adds `on_track_resplit`, no hold code), lines.rs, platforms.rs,
  stop_edit_tests.rs, exact_tests.rs, oneway_tests.rs, track-rules.md and track-and-service.md. Whichever lands second
  reruns the full suite.

## Changes
- **net/cycle.rs**
  - `route_cycle`: the `held` scan goes; it calls `route_cycle_in` without it. Its doc's T-5416 sentence becomes the
    lean only.
  - `route_cycle_in`, `route_lap`: the `held` parameter goes.
  - `route_one`: goes. Its two callers in `route_lap` and the one in `route_cycle_in` call `search_one` directly.
  - `search_one`: the `hard` parameter goes.
  - `Pass::new`: the `hard` parameter and its arm go (the `hard && !rs.is_pinned() ...` branch), and so does its doc's
    `hard` sentence. `prefs` stays.
- **net/cycle_tests.rs:** `Pass::new` (:204) and `route_cycle_in` (:209, :211) lose the argument.
- **runs.rs**
  - `settle_auto` gains `exact: bool`. On an exact line, both its run-0 start stop branch and its later-stop loop
    write a stop where it is Auto, or Pinned with side `EXACT_ONLY` (side and platform), or Pinned with no platform at
    a by-track station (platform only). Each stop it writes on an exact line leaves it Pinned. On other lines it
    behaves as now. Doc rewritten to say this.
  - `autofill_in`'s loop branch (`(one_way && new_closed) || order.len() < 2`): a visit with no unused matching run-0
    stop takes the first unused run-1 stop at that station (`pick_from` over `old1` and `used1`, its node from `old1`'s
    pinned stand-in as for run 0), else a fresh Auto stop.
  - `Stand` doc: "when pinned or held" becomes "when pinned".
- **settle_auto's callers** pass the line's flag: net/cycle.rs `apply_runs` (`d.exact`), runs.rs `resplit_routed`
  (`d.exact`), wasm/lines.rs `set_line_exact` (`on`), wasm/onetrack.rs (`d.exact`), world/impact.rs twice (`d.exact`),
  world/load.rs (`self.net.line_exact[i]`), overtake/tests.rs (`w.net.line_exact[l]`).
- **wasm/lines.rs `set_stops`:** the after-commit pin loop goes; it returns `commit_stop_edit`'s code.
- **wasm/platforms.rs `route_on_track_in`:** the comment "Auto stops held where they are first, then free (B5)" goes.
  The `fits` bound stays (audit row 4, out of scope).
- **Tests**
  - **Proof:** the five non-exact routing tests from notes/T-5978.md run their body unhomed and then homed
    (`tests::home_stations` on `a.w` after the stations are placed). The five are `both_ends_turn`,
    `a_click_never_turns_a_line_round_a_loop`, `one_way_passaround_via_...`, `branch_stops_go_in_route_order` and
    `t5356_relaxing_...`.
    - `t5356_...` first asserts its premise: l's return runs on `ba_slot`.
    - `both_ends_turn`'s `(7, 7)` tier assert is rewritten only if the tier number alone moves.
    - t4860 stays with T-6018.
  - **Guard 1** (exact_tests.rs; fixture: runs_tests.rs `corridor(4, ...)`, as `t5416_auto_not_wiped_and_pinned_stays`):
    - An exact line A-C gets B by `add_stop` (a station click). After the commit, B's stops are Pinned with side and
      platform set.
    - An edit then makes another B platform cheaper: a platform click elsewhere on the line, or a track edit. The test
      first asserts that a non-exact copy of the line moves B. The exact line keeps B's side and platform.
    - A further edit removes the way into that platform, and the exact line shows broken (`line_broken`, `check_line`
      errs).
  - **Guard 2** (turn_tests.rs; fixture: `a_loop_at_the_end_turns_the_line_one_way_round_it`'s teardrop):
    - The line is set exact, and run 1's (side, platform) at B and M are recorded.
    - After `turn_end(id, m)`, the lap's second visits at M and B carry those values and every stop is Pinned.
    - If `turn_end` refuses on the exact line instead, the test asserts the refusal and unchanged runs.
- **Docs**
  - docs/track-rules.md: Part A "Line and stop list" sentence; R22 and R23 as drafted in the design; new row R48 "On an
    exact line every stop is pinned; one no click placed keeps the platform and side it first ran at." (code:
    `runs.rs` `settle_auto`; check: guards 1 and 2). R48 is this plan's addition to the design drafts: R22 speaks of a
    pinned stop, not of every exact stop.
  - docs/track-and-service.md "Exact stops": E21's sentence adds that on an exact line the copy is then pinned where it
    first runs.
  - DECISIONS.md: the Track entry drafted in the design (top of Track), and the B5 clause of the 12-03 T-5416 entry
    (:71) removed in place.
  - notes/T-5416.md section 1.5: the B5 bullet rewritten.
  - notes/T-6017.md: results.

## Readers, from a search
| Thing | Owner | Readers |
|---|---|---|
| `route_cycle` (result changes) | net/cycle.rs | net/cycle.rs:184, :190; wasm/turns.rs:230, :332, :361; wasm/vias.rs:249, :254; wasm/detour.rs:95, :111; world/impact.rs:54, :293; save/tests.rs:2112, :2124 |
| `held` / `hard` | net/cycle.rs | cycle.rs:757-758, :773, :777, :780, :829, :831, :852-853, :859, :439; propose.rs:250 (passes false); cycle_tests.rs:204, :209, :211 |
| `settle_auto` | runs.rs:592 | net/cycle.rs:171; runs.rs:766; wasm/lines.rs:160; wasm/onetrack.rs:264; world/impact.rs:322, :340; world/load.rs:168; overtake/tests.rs:450 |
| Auto stops put on exact lines | runs.rs `autofill_in` | runs.rs:357 (`seed_empty_lap1`, from impact.rs:306, :356, load.rs:69), runs.rs:233 (`free_passed_ends`, from platforms.rs:494), wasm/lines.rs:1070 (`best_runs`), route_search.rs:298 (`turn_data`) |
| Blank Pinned stops | as written | wasm/lines.rs:284 (`stop_passed`), :1374 (`served_both_ways`), platforms.rs:914, :919 (side may be 2), runs.rs:99 (`reclose_exact_loop`) |
| Loop branch of `autofill_in` | runs.rs:399-406 | any `autofill` on a one-way loop. It changes output only where old run 1 is non-empty: route_search.rs:298 (`turn_data`), lines.rs:1061 (`&[station]`) |
| Pinned-stop checks | net/validate.rs | validate.rs:330-342 `pinned_open` -> platgoal.rs:397 `exact_plat_exists` |
| Pin read as "player one-way" (place None) | wasm/lines.rs, platforms.rs | lines.rs:1325 `turned_ones`, platforms.rs:411 `routes_simply`, runs.rs:412 `player_one`. These are non-exact only, so `exact` keeps place-filling off them |
| Pin shown | app | app/src/game/exactRows.ts (dashed "chosen automatically" cue), stateRowsParts.ts:639 |

`fill_first_exact_stop` (net/paths.rs:1277, from cycle.rs:166, :168) is a second writer of a blank loop-start stop. On
exact lines `settle_auto` now covers it; it stays for non-exact loops (`reclose_exact_loop`). Named for the code health
fold, not changed here.

## Deletes
- net/cycle.rs: `held` in `route_cycle`; `held` in `route_cycle_in`/`route_lap`; `route_one`; `hard` in `search_one`
  and `Pass::new` and its arm; the B5 doc sentences (:426-427, :754-755, :761-762, :847-848).
- wasm/lines.rs: `set_stops`' after-commit pin loop (:70-79).
- wasm/platforms.rs: the B5 comment (:455).
- DECISIONS.md:71: the "existing Auto platform picks route hard-first ... (B5)" clause.

## What the player will see
On an ordinary line, when the line is routed again after an edit (its own, or a track edit that touches it), a stop can
now move to another platform of its station when that makes the round trip more than 0.05 s quicker. Before, it stayed
on its platform whenever the line could still run that way. Lines an edit doesn't touch keep their route. On an exact
line, a stop you added by clicking the station, not a platform circle, takes the platform and direction of its first
run and keeps them. So does the return stop left at an old end when the line is extended. A later track edit never moves
them, and an edit that takes away the way into that platform shows the line as broken. In the exact stops list those
rows lose the dashed "chosen automatically" cue once the line runs. An exact line turned into a loop keeps the platforms
its return trains used, or the turn isn't offered. No new player text. One changelog item (routing rule). Ack: this
changes how lines route, so the orchestrator files one; her answers already cover it.

## Edit time
No new scan. Routing loses work: a line with a platform on an Auto stop searched twice where the held search failed, and
now searches once, with the same settle cap (`CYCLE_SETTLE_MAX`). `settle_auto` stays one pass per line. The loop
branch's fallback is a linear scan of run 1 per stop, as for run 0. No whole-save work per edit or preview.

## Derived state
None. The pins are stored on `RunStop` and written once by `settle_auto`.

## Production files
net/cycle.rs, net/cycle_tests.rs, runs.rs, wasm/lines.rs, wasm/onetrack.rs, wasm/platforms.rs (comment), world/impact.rs,
world/load.rs, overtake/tests.rs, wasm/exact_tests.rs, wasm/turn_tests.rs, wasm/stop_pass_tests.rs, wasm/vias_tests.rs,
wasm/stop_edit_tests.rs, wasm/oneway_tests.rs, docs/track-rules.md, docs/track-and-service.md, DECISIONS.md,
notes/T-5416.md, notes/T-6017.md.

## Done command, stop rules, fixtures
- **Before any edit**, run `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`
  and record its NYC and Tallinn lines ("N running, mended, stopped").
- **First check, after the cycle.rs deletes:** `agent_cargo.py test t5009_wider_track_to_double_and_single`.
  - If it fails, stop and report its first failing assert. The design says it breaks only if the lean is lost.
- `agent_cargo.py test --full`.
  - A failing test that asserts an Auto stop on a non-exact line keeps a platform another is over 0.05 s quicker than
    encodes B5. It is rewritten to R23 with the reason in notes/T-6017.md.
  - Any other failure: stop and report.
- **The proof:** if a homed variant of the five fails, record its first failing assert in notes/T-6017.md beside
  T-5978's table and leave that test unhomed. Don't change routing past this plan; it goes to T-5861's design.
- **Guards:** if a shape doesn't reproduce in 2 runs, stop and report the shape needed.
- **End:** `t5531_...` again. The running and stopped counts must equal the first run's.
- `node trainworld/checks/gates.mjs --change fix`.
- **Budget:** "Trip figures, sim" with `--full` (routes move). No wasm build or app typecheck (no app change). The
  orchestrator's NYC figure diff at landing: total rail trips, the lines that move most, and any line that stops running.

## Track consistency audit rows (artifacts/trainworld/review/track-consistency-audit-2026-12-09.md)
- **In scope:**
  - Row 5 (B5): deleted.
  - Row 6 (draft E24): not added.
  - Row 2 (E21 leaves an Auto stop on an exact line): its "router may move it" part goes, because the copy is pinned
    at its first run. Storing the end once and deleting E21 stays out.
  - Question 4.3: T-6017 makes reading A ("fill in once, then fixed") the rule for every unclicked exact stop. Her
    approved design chose A for station clicks; the orchestrator tells her it covers the extended end and the loop turn
    too.
- **Out of scope (new tasks):**
  - Row 1: `other_end_follows` (wasm/platforms.rs:1119) un-pins the far end of an exact line on a click. Delete it, and
    refuse or offer crossovers instead.
  - Row 3: T-5971's "keep the old end both ways unless that can't run".
  - Row 4: the platform-only reversal bound (`fits`, platforms.rs:454) on exact lines.
  - Rows 10 and 12 are not exact-line rows.

## Estimate
- **Similar finished runs:**
  - t5978c: launched 23:32, landed 00:12 (40 min, +114/-52).
  - t5971b: relaunched 22:50, landed 23:28 (38 min, +164/-125; launches.jsonl:601, landings.jsonl:414-415).
- **T-6017:** about -60 lines in cycle.rs and lines.rs, about +30 in runs.rs, 8 call sites, 2 guard tests, 5 homed
  variants and docs, with 2-3 full-suite runs: **about 75 min**, Gemini Neon, Opus review.

VERDICT: simplest
edit time ok
derived state: none
visible: ordinary lines may move to a quicker platform after a reroute; exact lines' clicked-station stops stay where they first ran or the line breaks
gaps: T-6018 must land first (pinned_open would break exact lines pinned at stub-turn platforms); audit rows 1, 3, 4 need their own tasks
