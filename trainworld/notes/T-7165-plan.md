# T-7165 plan: a platform you chose for an exact stop never moves

**Call made mid-build, 12-19 22:07 (orchestrator, to t7165):** The I5 drawn-gap banner in your game check is a drawing fault, not yours: T-7188 (landing soon) and T-7189 cover drawn gaps. Rerun the game check with play.mjs --banner-task T-7189 so it doesn't stop on that banner, show the fix (a chosen exact platform stays put after the edit that used to move it), take one screenshot to artifacts/trainworld/review/t7165-*.png, and report Fate: done if it passes.

**Call made mid-build, 12-19 22:12 (orchestrator, answering t7165's question 1):** Merge in favour of the pinned stop, as you propose: when an Any or Auto end meets a chosen stop on the same platform (or blank), keep the chosen one with its shared arrival, comparing a ring departure against its closing arrival as slot_fits does. That matches the task's rule (a platform the player chose never moves; player act wins over automatic choices). Note it as a mid-build call in your report. Question: "T-7165 close check: plan says merge on one_platform_with but leaves survivor of Any plus pinned ambiguous. I would compare a ring departure against its closing arrival as slot_fits does, and when an Any or Auto end abuts a chosen stop matching the same platform or blank, merge in favor of the pinned stop including its shared arrival. Alternative is to keep both automatic and chosen visits even when matching. Which should apply?"

**Call made mid-build, 12-19 22:29 (orchestrator, to t7165):** review findings: artifacts/trainworld/review/t7165-review.md (Neon code review: FIX drop_stops_where's 2-station ring collapse with a different leave side; click_visit's per-run Auto-behind-Pinned scan). Visual review passed (artifacts/trainworld/review/t7165-visual.md). Check each finding against the code first; fix the real ones, run your Rust tests and typecheck again, and report. A failing test: fix your code; ask before changing an expected result, loosening a check or changing a rule.

**Call made mid-build, 12-19 22:33 (orchestrator, answering t7165's question 1):** Yes. That fixture is your own task's test, and the ring rule stays as it is: change it to [A, B, A-other, C] so both real A visits survive on an open run, and add the assert that [A-leave, B, A-arrive] collapses to [A-arrive] for different sides and different places. Note it as a mid-build call in your report. Question: "T-7165 Neon ring fix is real. The removal test currently treats [A, B, A-other] as two real A visits, but exact_closed identifies that shape as a ring so it must collapse to the closing arrival alone. May I change that fixture to [A, B, A-other, C] to check both real A visits survive on an open run, and assert [A-leave, B, A-arrive] collapses to [A-arrive] for different sides and different places? I recommend this to preserve both claims without changing the ring rule."

**Call made mid-build, 12-19 23:20 (orchestrator, to t7165):** Landing's full Rust suite failed 3 tests; diagnosis r-9b2c67d6 (reports.py can't be read by you, so in short): t6542_terminal_platforms_turn_separately, t7000_quad_end_counts_its_own_platforms (capacity/tests.rs) and t5166_demand_islands_union_find (wasm/demand.rs, parts 1 and 2) move a pinned exact stop with one click on another platform, which under T-7165's rule now adds a second stop. Change those setups to the player's path under the new rule (click the new platform, then click the old pinned one off; or pick the platform before set_line_exact), keeping every assert; also check t6542_update_scissors_diamond_run1_parity (capacity/tests.rs ~1349). Your tree is already rebased onto master. Then run the FULL suite (agent_cargo.py test --full), not a module list, and report. Ask before changing any expected result.

Planner, 12-19, plan 3, read-only against master 44ce0832b (T-7152 and T-7155 landed; T-7162 building in tree t7162).
Folds in notes/T-7165-check.md, both rounds (the second's four fixes: pair candidates, ring leave copy, `end_pin`
tie-break, tests per row). Her words: "i dont want it to move the stop you already clicked when you click another
platform at the same station ... only automatic stops can be moved ... why can't we have a line stop at the same station
twice in a row? i think we should allow that ... dont need to add dragging a stops number." R67's wording: her "r67:
yes" (a-2026-12-19-42). Paths are under `trainworld/sim/src/track/` unless they start with `app/`. Nothing was run.

**Differs from her words (9c), small:** two stops in a row on the *same* platform stay refused (her 12-02 rule in
DECISIONS), and so does a station click with no platform named next to that station (its platform could come out the
same). The added stop goes next to the chosen one, before or after, whichever round trip is quicker.

Order: after T-7162 (a stop click with no route commits, line shown broken), before T-7163. Landed before T-7162, a
second platform with no track between the two would be refused for no route.

## Simplest model and invariants
- **Invariant 1:** *on an exact line, only the player's act on a stop changes a Pinned stop's node, side or place*
  (taking it out, A, a one-way shift-click, exact stops off, removing its platform or station). Pinned is the stored
  flag (`RunStop::pin`, read through `end_pin` for a shared end's departing copy); R48 is unchanged.
- **Invariant 2:** *on an exact line, two stops in a row are refused only when they could be one platform*: one test,
  `RunStop::one_platform_with` (same node, and side and place equal or blank on either). Every exact-line adjacency
  check uses it; normal lines keep the node test (one stop per station).
- A click on another platform of a Pinned visit goes into the add search that exists today (step 4 of `plan_click`),
  held to the slots next to that visit and its shared-end twin. Its own slot list (`slot_indices`), the closed-loop
  filter and T-7162's nearest fallback then cover rings, balloons and ends with no special cases (the check's two
  position fixes come out of this). One slot rule is added: never in front of a departing copy of the same station,
  since `share_ends` reads two stops of one station there as one end and keeps the old one.
- **Why nothing simpler:** dropping only the move lets the click into the add search, whose node test keeps it away from
  its own station: the stop lands far off or is refused. The removal merge (`drop_stops_where`, by node) would also
  still delete a chosen stop when the stop between two visits of one station is taken out.
- **Track rules:** rows added 0, removed 0, one rewritten (R67, her wording). R67's Code column gains `click_visit`; R67's
  and R48's Check columns gain the new tests, within `MAX_TESTS = 5` (checks/track-rules.mjs): R67 has 2, so it takes
  at most 3 (this plan adds 2: `t7165_chosen_exact_stop_stays_and_click_adds_beside`, `t7165_opposite_side_of_chosen_end_adds`);
  R48 has 4, so it takes 1 (`t7165_removal_keeps_two_platforms_of_one_station`). No row says "twice in a row". Track 8
  unchanged.

| Row | New wording | Words |
|---|---|---|
| R67 | Clicking another platform of the station or its R44 partner moves that run's stop there, or adds one on another unstopped pass; exact lines move only automatic stops, else add. | 30 (approved) |
| DECISIONS, new line | 2026-12-19 (Anita, T-7165): On an exact line a chosen platform never moves; a click on another platform of its station adds a stop beside it. Two stops in a row at one station are fine on different platforms. | not a row |

## Goals
No refusal, rollback or "edit undone" is added; one refusal goes (`StopTwice` for two platforms on exact lines). Track 6
("Anything you pick (a platform ...) stays as you picked it through later edits") gets truer. No goal gets less true.

## Changes
- **runs.rs**
  - `RunStop::one_platform_with` beside `same_plat` (invariant 2's test).
  - `drop_stops_where` and `drop_station` take the line's exact flag: exact lines merge two stops left in a row only
    when `one_platform_with` holds, normal lines by node as today. Callers pass `d.exact`; runs_tests.rs passes false.
- **wasm/platforms.rs**
  - `move_target` splits: `click_visit` is today's body (the visit a click on that platform meets, after the
    `passes_unstopped` test); `move_target` returns it only when `!d.exact` or its `end_pin` is not Pinned. `reach_row`'s
    Move bit and lines.rs `add_stop` keep calling `move_target`, so the hover says the click adds.
  - `click_visit`'s (a) tie-break between run 0's and run 1's visit reads `end_pin`, not `is_pinned`: a shared end's
    departing copy stores `Pin::Auto` (`share_ends`, runs.rs:1164) even when its end is Pinned, and must not win over a
    stop that really is Auto in the other run.
  - `plan_click`: one `click_visit` call. Movable: move as today. Pinned on an exact line: the visit and its `end_twin`
    become the "beside" set, and the click carries on into the add code. Step 4's `no_adj` becomes one slot test: on
    exact lines `one_platform_with` against both neighbours, plus the departing-copy rule; on normal lines the node test,
    unchanged (the check: step 4 also runs for normal lines' one-way stops). On a ring, slot 1's left neighbour is the
    leave copy (`leave_copy`, often blank after `reclose_exact_loop`), which would read as any platform: there the test
    compares against the closing copy (the run's last stop), where trains really stand. With a beside set, only slots
    `i` and `i + 1` of each visit in its run are kept, and the broken-line shared-end pair candidates (the
    `d.path.is_empty() && !was_closed` block after `run_inserts`) are skipped, as `end_exts` already are (`!on_line`), so
    the new stop can't land at the line's ends. The one-stop pairing (`[A, B]`, `[B, A]`) tests `one_platform_with` in place of
    `node != station`, so a one-stop line gets both runs like any second stop.
  - `add_exact_stop_after`: its exact `StopTwice` test uses `one_platform_with` against both neighbours. A station
    click (no side) next to the same station stays refused, as `one_platform_with` reads a blank as any platform.
- **app/src/map/stopMarkers.ts `guessPlat`:** today it turns the side's lit platform off at once (it assumes a move).
  It does so only where the clicked platform's reach row has the Move bit, read through the existing `platMoves`
  (stopMarkers.ts:523), so a click beside a chosen stop doesn't flash it off before the answer comes.
- **Shared with notes/T-7152-plan.md landing B (T-7162):** `plan_click` (its step 4 tail is T-7162's `nearest_runs`),
  `add_exact_stop_after` and `platform_stop` (both end in T-7162's `finish_stop_click`, which still refuses `StopTwice`;
  this plan only stops raising it for two platforms), `wrong_way`, and stopMarkers.ts (T-7162 edits `platReachOf`,
  `place`, `activate`; not `guessPlat`). **Landing C (T-7163):** `platform_stop`'s answer; this plan doesn't edit it.
- **Docs:** track-rules.md R67 (row, Code, Check) and R48 (Check). DECISIONS.md line above. track-and-service.md, line
  stops paragraph: "... never twice in a row, except an exact line's stops on two different platforms". ui-building.md
  "Platform stops" paragraph ("Clicking another platform ... (R67)"): "With Exact stops it moves only an automatic
  (dashed) stop; next to a stop you chose it adds a stop, and you click the old one to take it out."

## Readers, from a search (master 44ce0832b)
| Thing | Owner | Readers |
|---|---|---|
| `move_target` | wasm/platforms.rs:207 | lines.rs:408 (`add_stop`, normal lines only, `!d.exact`); platforms.rs:1025 (`reach_row` Move bit, read by stopMarkers.ts `platReach`); platforms.rs:1405 (`plan_click`) |
| `no_adj` | platforms.rs:1486 | platforms.rs:1493, :1511, :1518, :1541, :1550 |
| `StopTwice` | net.rs:945 | platforms.rs:472 (exact, changes), :488 (normal, stays); net/validate.rs:546 (deduped `stops`); ferry.rs:205; copy.rs:96; world/history.rs:502; app game/issues.ts:52; t7162 `finish_stop_click` |
| `drop_stops_where` / `drop_station` | runs.rs:479 / :474 | lines.rs:216 (`end_line_at`), lines.rs:1621 (`removal_runs_in`), onetrack.rs:250, :288, runs_tests.rs:194 (wasm/copy.rs:67 is its own `drop_station`) |
| shared end by node | runs.rs:1113 `share_ends` | the departing-copy slot rule; `departing` runs.rs:268, `end_twin` :419, `end_pin` :278 read only |
| `slot_indices` | wasm/route_search.rs:277 | platforms.rs:1491 (read only) |
| `guessPlat` | app/src/map/stopMarkers.ts:651 | stopMarkers.ts:1360 (`activate`); reads `platMoves` :523 |
| broken-line pair candidates | platforms.rs:1510-1525 (`plan_click`) | skipped with a beside set |
| `leave_copy` | runs.rs:17 | platforms.rs:151, :217, :257 and the ring case of step 4's slot test |

## Checked and found safe (no change)
- `settle_auto` (runs.rs:816) fills only blank fields of a Pinned stop. Reorders skip exact lines (`quickest_runs`,
  `resplit`). Track edits break the line rather than move a pin (R33, t6017's last part). `TrackRemap::platform` keeps a
  platform (R99). Load keeps pins. T-7152's blank fill (`fill_exact_blanks`) touches side-blank stops only.
- Off (`lights`): after T-7152 an exact stop always has a platform, so a click on another platform lights nothing off.
- Two stops of one station in a row: `sync_stops` dedups the station list, `own_rows` groups the visits for service and
  demand, `serve_walk` needs a later path entry for the second (`from = i + 1`). `line_plats` keeps the first platform
  per side, as for non-adjacent visits today. `exactRows` numbers each; its fold joins only a loop's ends.
- `new_dup_refused` (same platform twice anywhere) keeps her 12-02 rule. Platform or station removal dropping stops is
  the player's act (R35, R88).

## Deletes
`no_adj`'s node test on exact lines and `add_exact_stop_after`'s node test (one platform test instead); `guessPlat`'s
blanket "the other goes off".

## What the player will see
On an exact line, a platform you clicked, or one the line's first route fixed, never moves. Clicking another platform
at that station adds a new numbered stop next to it; click the old one to take it out. A line can stop at one station
twice in a row on two platforms; where the track gives trains no way between them, the line shows broken until it
does. A dashed (automatic) stop, A included, still moves to the platform you click. Taking out a stop that sat between
two platforms of one station no longer drops one of them. Normal lines don't change.

## Not asked for
- Normal lines: a platform you clicked on a normal line still moves when you click another platform of its station
  (the top rule calls it "set" there too). Same never-move rule for normal lines?
- Idea: where two stops in a row at one station have no way between them, the broken line's reason could name it
  ("No way from platform 1 to platform 3 at Chorsu"), with T-7153's panel.

## Edit time and derived state
- Edit time ok: a pin read per `click_visit`, at most four candidates on the beside path (fewer routes than today's full
  slot search), a three-field compare in place of a node compare. No scans, no cache skipped, no whole-save work.
- Derived state: none new. The pin is stored once; `line_plats` stays derived as today.

## Production files
- `sim/src/track/runs.rs#RunStop#drop_stops_where#drop_station`
- `sim/src/track/wasm/platforms.rs#click_visit#move_target#plan_click#add_exact_stop_after`
- `sim/src/track/wasm/lines.rs#end_line_at#removal_runs_in`, `sim/src/track/wasm/onetrack.rs#adjust_lines_for_platform_change`
- `app/src/map/stopMarkers.ts#guessPlat`
- tests: `sim/src/track/wasm/plats_tests.rs#*`, `sim/src/track/wasm/stop_edit_tests.rs#*`,
  `sim/src/track/wasm/exact_tests.rs#t6017_exact_station_click_pins_and_breaks`, `sim/src/track/runs_tests.rs#t5416_autofill_promotes_end_and_drop_station_dedups`
- `docs/track-rules.md`, `DECISIONS.md`, `docs/track-and-service.md`, `docs/ui-building.md`

## Done command, tests, fixture
- **First, the one risk:** an exact line with two stops in a row on two platforms of one station must commit (routed
  where the track allows, else unrouted via T-7162) with no panic in `serve_walk`, `stand_at` or `settle_auto`.
  Fixture: `quad_stations` (plats_tests.rs), made exact with `set_line_exact`. A panic: stop and report the shape.
  No route where a reversal exists: report it as a follow-up, don't fix it here.
- Tests (each shows):
  - plats_tests.rs `t7165_chosen_exact_stop_stays_and_click_adds_beside`: a Pinned end at the quad station; a click on
    another platform of its side keeps it as it was and adds the clicked platform next to it in that run; its reach
    row's Move bit was 0. The same click on an Auto stop moves it and pins it.
  - plats_tests.rs `t7165_opposite_side_of_chosen_end_adds`: on a running exact line, the opposite side of a Pinned
    shared end keeps the end and adds the stop next to it or its departing copy, never in front of the departing copy.
  - plats_tests.rs: a ring's closing stop clicked on another platform stays; the ring stays closed, and the slot after
    the leave copy is offered (it isn't blocked by the blank leave copy).
  - plats_tests.rs: on a broken (unrouted) exact line, a click beside an interior Pinned stop puts the new stop next to
    it, never at an end.
  - plats_tests.rs: run 0 holds a shared end's departing copy (Pinned end) and run 1 an Auto visit on the clicked side:
    the Auto one moves, the end stays.
  - stop_edit_tests.rs `t7165_removal_keeps_two_platforms_of_one_station`: taking out the stop between two stops of one
    station on two platforms keeps both; on one platform they merge.
  - `add_exact_stop_after` next to the same station on another platform commits; same platform, or no side, is
    refused `StopTwice`.
  - `t6017_exact_station_click_pins_and_breaks` moves the exact line's A and C with `pick_alt`. On the exact line,
    `pick_alt` becomes two clicks (add `alt`, then click `cur` off), keeping B's premise. Other tests that move a Pinned
    exact stop by a click, or expect `StopTwice` for two platforms, the worker greps (`platform_stop`, `StopTwice` in
    exact_tests, plats_tests, stand_in_tests, turn_tests, stop_edit_tests) and lists old -> new; a change that follows
    R67's approved wording needs no new ask, anything else stops and reports.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, `agent_cargo.py wasm`, `npm run check --prefix
  trainworld/app`, `node trainworld/checks/gates.mjs --change fix`.
- Budget: App logic row, 1 game run on her 11:26 Tashkent save (artifacts/trainworld/scratch/d-stops/tashkent-1126.save):
  click another platform of a solid Line 2 stop; the old stop stays lit and a new numbered stop appears next to it.

## Estimate and builder
About 70-90 min, Gemini Neon. Similar: T-7155 (+90/-70, runs.rs and platforms.rs) and T-7152 (+137/-12) each took about
130 min launch to landing, landing included. One landing, under the cap; its first step can stop it early.

VERDICT: simplest
