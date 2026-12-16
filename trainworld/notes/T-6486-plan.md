# T-6486 plan: picked platforms survive closing or opening a loop

**Call made mid-build, 12-16 10:10 (orchestrator, to t6486):** Your test's setup is yours to fix (a setup change, not an expectation): the double_ring line doesn't pass B between A and C, so the 'add passed stops' step has nothing to add. Lay the line so it really runs through B without stopping (route it through B's platform track, the way a player draws past a station), assert as setup that B is reported passed, then run the three edits. If it still doesn't reproduce on master in 2 tries, stop and report the shape you need. Once it fails on master at the platform-loss assertion, apply the planned fix, then the full Rust suite and check, and report.

**Call made mid-build, 12-16 10:31 (orchestrator, to t6486):** Orchestrator call on your stop: keep the test's expected result (A pinned side 0). By R22 the arriving run holds the player's pick and the leaving run copies it; that holds for A when a loop opens too. So opening the loop takes A's end pick from the stored pick on the arriving copy, never from the circle's departing copy's side. Fix the code so both copies agree with the stored pick (the leaving copy copies it), then run the regression and the full Rust suite (agent_cargo.py test --full). General rule for the full run: fix your own code and carry on; stop and ask only before you change a test's expected result, loosen or skip a check, or change a rule. If the stored pick itself is on the departing copy in this fixture, stop and report that shape instead of guessing.

**Call made mid-build, 12-16 10:35 (orchestrator, answering t6486's question 1):** Yes, approved. On a closed lap the departing copy of A is not a pick of its own: by R22 the arriving copy holds the pick and the leaving copy copies it. So check the old circle's arrivals only (leave out the first departure via leave_copy), require side 0 and its shared departing twin after reopening, and have autofill_in match arrivals with each closed lap's departure left out when opening. Then the regression and the full Rust suite; any other expected result, loosened check or rule change: stop and ask. Question: "Confirmed run 0 of the circle stores A departing side 1 and arriving side 0, both Pinned place 1. Reopening must take arriving side 0 as directed. My test currently demands BOTH old sides at the single new arrival, impossible. May I check the old circle arrivals only (exclude the first departure via leave_copy), explicitly require side 0 and its shared departing twin on reopening, and make autofill_in match arrivals by excluding each closed lap departure when opening? This keeps R22 and checks all real picks. Alternative is stopping with the conflicting test."

**Call made mid-build, 12-16 10:50 (orchestrator, to t6486):** Review findings: artifacts/trainworld/gemini/t6486-review.md (Neon). Check each against the code first, then fix them: (1) closing an open line lets the circle's departure copy r1[0] take A's pinned pick from old[1].last(), so the closing arrival r1[last] goes Auto and A's pick is lost on the next reopen; by R22 the departure copy stays Auto for settle_auto to fill and the closing arrival matches the old arrival pick. (2) the regression's run.contains(s) also matches leave_copy stops, and it never picks a non-cheapest platform at A or on run 1: pick one at A, check only arrival stops, and cover close then reopen on both runs. Then the full Rust suite. General rule: fix your own code and carry on; stop and ask only before you change a test's expected result, loosen or skip a check, or change a rule.

Written 12-16 against master f347bc603. Paths are under `trainworld/sim/src/track/` unless they start with `app/` or
`docs/`. Read from code; nothing here was run. Survey row 2 of notes/picks-as-hints-2026-12-14.md.

## Simplest model and invariant
- **The line's stored runs are the only record of its stops.** Every stop edit builds the new runs from them; nothing
  starts the runs again from the stop list.
- **Invariant (I-kept):** after any stop-list edit, every stop of a station the edit keeps has the same
  `(node, side, place, pin, one)` in the run that travels the same way as before. The only exceptions are the
  copies R22 already rules: the departing copy of an end follows its arriving copy, and a stop whose end role changed is
  set again only where it was Auto. New stops are filled by the quickest round trip and then pinned (R48).
- **The fault is one branch.** `wasm/lines.rs` `set_stops_data` hands `autofill` empty old runs when `d.exact`, so
  every pick on an exact line is dropped and chosen again by cost. Simple lines already pass their runs, and
  `autofill_in` already keeps pinned and one-way stops (`pinned_in`, `try_pick`, `player_one` in runs.rs). Every
  other edit already keeps them on exact lines too: `open_loop` (via `runs::opened`), `one_way_stop`'s `keep_in`,
  `stop_passed`, and stops-only `Op::Line` in `net/edit.rs` `set_line_with_service`.
- **The fix is deleting that branch.** That is the whole model change. The blank came in with T-5416 stage 1. Back
  then exact `set_stops` re-pinned everything after the commit; that re-pin is gone, and the blank stayed.
- **Why nothing simpler works:** this is already a deletion. A per-caller repair (re-applying old picks after the
  commit, or a separate `open_loop_at`) would be a second copy of what `autofill_in` does.
- **Why the survey's `open_loop_at` is not needed.** Opening a ring at a stop (`app/src/map/lineTool.ts` `toggle`, the
  "open" tier) sends `setStops` with the ring rotated. `autofill_in` matches old stops by station and node, so
  the order does not matter. The ring's first stop has two copies. The first copy holds the same stand as the closing
  copy: `settle_auto` fills it from the arriving hop (`net/paths.rs` `start_stand` → `arrive_stand`), and a platform
  click writes both through `wasm/platforms.rs` `end_twin`. So whichever copy matches, the pick is kept. No app change.
- **What a set pick can now cause:** a close, open or added stop that can't route with the kept picks is refused by
  the normal commit (`commit_stop_edit` → `no_route`). The close marker agrees, because `route_search.rs`
  `close_offer` dry-runs the same `set_stops_data` (R36). This is the preamble's rule: "A click that can't be honoured
  is refused with its reason."

## Track rules (docs/track-rules.md)
Rows added 0, removed 0, changed 1. R48 now says the general rule, so the special case for opening and turning folds into it:
- **R48, new wording:** "Running an exact line pins all stops except ends open to any platform, and every stop edit
  keeps the pick of each stop it keeps."
  - Code column adds `wasm/lines.rs` `set_stops_data`.
  - Check column adds `wasm/exact_tests.rs` `t6486_exact_picks_survive_stop_list_edits`.
- No row can be dropped. The preamble ("Nothing the game does moves, drops or adds a set stop") is the principle; R48 is
  where its exact-line code and checks are listed.

## Changes
- **wasm/lines.rs `set_stops_data`:** `autofill` always gets `d.runs`. Nothing else in the function changes: `close_way`
  and the `LoopKind::Circle` set on closing (R62) stay as they are.
- **wasm/exact_tests.rs, new test `t6486_exact_picks_survive_stop_list_edits`:** see "Tests". It goes in first and must fail on master.
- **docs/track-rules.md:** R48 as above.
- **Changelog:** one raw item, area lines, `--fix`: "On a line with exact stops, closing or opening a loop or
  adding passed stops keeps the platforms and one-way stops you picked." No new or changed in-game strings.

## Deletes
- `wasm/lines.rs` `set_stops_data`: the `if d.exact { [vec![], vec![]] } else { ... }` choice of old runs, and the
  `old_runs` local it fills. `d.runs` goes to `autofill` directly.

## Readers, from a search (owner: `wasm/lines.rs` `set_stops_data`)
- **`set_stops_data`:** wasm/lines.rs:117 (`set_stops`); wasm/route_search.rs:67 (`close_offer`, through `loop_offers`
  at wasm/lines.rs:87; timed at scan_tests.rs:39); wasm/stand_in_tests.rs:118 (same stops give the same runs: holds
  unchanged).
- **`set_stops` (WASM `set_stops`, app op `setStops`), all through clockEdits.ts:441:**
  - app/src/map/lineTool.ts:341 opens a ring at a stop; :348 closes a loop.
  - app/src/game/lineActions.ts:205: the G key adds passed stops. It doesn't check for exact lines, so this is the one
    exact-line path in the panel.
  - app/src/ui/inspector/LineInspector.tsx:635 (`setStops`, used by `addGaps` :649, `removeStop` :661, `takeOut` :698).
    It is unreachable on exact lines: their panel is `ExactStops` (:893-896), whose removal is `dropExactStop`.
  - Checks and tools: checks/incremental-state-rows.mjs:236; checks/t4153-net.mjs:171, :172, :416;
    sim/src/bin/edit_bench.rs:209, :219, :227; sim/src/bin/edit_fuzz.rs:393. The API is unchanged.
- **Existing tests that call `set_stops` on an exact line:** exact_tests.rs:162, :170, :204; vias_tests.rs:510, :516,
  :537 (exact from :511), :779 (:778), :981 (:980); conns_tests.rs:955 (:954). They must pass unchanged (stop rule
  below).

## What the player will see
On a line with exact stops, closing a loop from the map, opening a ring at one of its stops, or adding the stations a
line passes (the G key) keeps every platform and one-way stop the player picked. Stops the edit adds get the quickest
platform and are then pinned, as a clicked stop is. Where the kept picks leave no route for the new stop list, the
loop marker isn't offered and the click is refused, as for any other stop the player has set. On master these edits
silently picked every platform again by cost. Normal lines are unchanged.

## Not asked for
- When a close or an added stop is refused because a kept pick blocks it, the refusal is the general "no route" one. Should
  it name the station whose picked platform is in the way? That would be a new refusal kind and text, so it is out of
  this build.

## Edit time
- No whole-world scan, no skipped cache, no per-edit whole-save work.
- On an exact line, `set_stops` now does the same work as on a simple line. Where the stored runs hold stand-ins,
  `autofill_in` takes its `needs_split` path: one `plain_cycle` per inner stop and run, which already runs for
  simple lines.
- `close_offer` runs per line when the loop markers are built, exactly as for simple lines.

## Derived state
None. The stored runs stay the one record; nothing new is kept in sync.

## Production files
- `trainworld/sim/src/track/wasm/lines.rs#set_stops_data`
- `trainworld/sim/src/track/wasm/exact_tests.rs#t6486_exact_picks_survive_stop_list_edits`
- `trainworld/docs/track-rules.md` (row R48)
- Read only: runs.rs (`autofill_in`, `opened`, `share_ends`, `settle_auto`), wasm/route_search.rs, wasm/platforms.rs,
  app/src/map/lineTool.ts, app/src/game/lineActions.ts.
- **Overlap with running work:** none. This plan touches none of the files T-6570, T-6564 or T-6603 hold. wasm/lines.rs
  is not on their lists.

## Tests
- **Fixture:** `scenes::double_ring()` (wasm/tests/scenes.rs, reached as `crate::track::wasm::test_util::scenes`). It is
  laid the game's way and has stations A, B, C, D clockwise. Copy the line set-up of `plats_tests.rs`
  `t6543_only_turning_ends_with_extra_room` (`line`, then `set_stops` closing the ring) and the exact switch and run
  reads of `turn_tests.rs` `t6030_open_loop_keeps_return_pins`.
- **`t6486_exact_picks_survive_stop_list_edits`, one scene, three edits, each the stop list the app sends:**
  1. **Set-up:** an exact open line A, C, D. Premise: its path passes B. Make C a one-way stop (`one_way_stop`, the
     shift-click). Then pick a platform at C or D where `side_places` offers a second place, with `platform_stop` as
     t6030 does. Record the runs.
  2. **Add passed (G key):** `set_stops` A, B, C, D.
  3. **Close (lineTool close tier):** stops plus A.
  4. **Open at A (lineTool open tier):** the ring rotated to B, C, D, A.
  - After each edit, the test must show:
    - the line is running, with the stops given;
    - I-kept holds against the runs before that edit. C stays in one run only, R49. The picked platform is unchanged.
    - every added stop is `Pinned` (R48).
  - On master, edit 2 already fails: C is in both runs, and every pin was chosen again.
- **Stop rules:**
  - If the new test passes on master, stop and report: the set-up made no pick that master loses.
  - If any existing test's expected result changes, stop and ask before editing it (trainworld/CLAUDE.md "A failing
    test"). Say which test, what it expected and got, and whether the old result relied on the blank. The likely ones
    are the exact-line callers listed under Readers.
  - If C can't be made one-way on double_ring in 2 tries, stop and report the shape needed.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6486` first on master's code (it must fail), then
  after the fix.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`: the default suite. No `--full`, because no saved
  route moves; only the result of a future edit on an exact line changes.
- `node trainworld/checks/gates.mjs --change fix`
- Budget row: "Trip figures, sim". No WASM build, no app typecheck (no app change), no benchmarks, no held-saves (load
  path untouched).

## Estimate and builder
- **Similar work** (launches.jsonl to landings.jsonl):
  - T-6019 (exact-line fix, +7/-67): 47 min.
  - T-6029 (one-way pick kept, +126/-109): 59 min.
  - T-6017 (exact loop turn keeps return pins, +93/-91): 70 min.
- **This one:** a one-line delete, a test of about 70 lines, and one doc row. **About 45-55 min**, one landing.
- **Builder:** Astra (gpt-6.3-astra), since this is service and stop work on track-rework.

VERDICT: simplest
