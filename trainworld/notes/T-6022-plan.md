**Amended at landing (orchestrator 12-10 ~02:00, after the close check and the Opus review's fix 1):** on a line that
runs once (one-way loop or balloon), a live waypoint stored on the return run moves to run 0 when an edit settles
(`Network::settle_runs_once_vias`); it is never kept where nothing routes it. Likewise a loop whose return lap can't be routed through its return-run
waypoints shows broken instead of falling back to one-way-by-track (which drops them): her 12-09 rule, a waypoint she
set stays or the line breaks (orchestrator's call at landing). Only this plan's waypoint split is built
here; its one-way-stop split is T-6029 and T-6025's part is T-6040.

# T-6022 plan: what the player sets on a normal line stays fixed

Written 12-09 against master c28f115ad (T-5684 landed), on top of T-6017's end state as notes/T-6017-plan.md describes
it. Her words (12-09): "for simplicity we can just treat these as exact"; "in exact mode always stay fixed", "the line
just breaks". Audit rows 10 and 11 (artifacts/trainworld/review/track-consistency-audit-2026-12-09.md, question 4.2,
reading A). Paths are under `trainworld/sim/src/track/`. Nothing here was run.

## Simplest model and invariant
- **Invariant:** on any line, a Pinned stop's run, side and platform and a waypoint whose track is there change only
  by a click on that stop or waypoint, or by deleting what it stands on. Where no route honours them, a click
  elsewhere is refused and a track edit leaves the line broken.
- **Store once, no repair.** The three acts are already stored once (a shift-click one-way stop is Pinned with no
  place, a circle pick Pinned with its place, a waypoint a `Via` in `LineData::vias`). The faults are places that
  rewrite them after the fact, and a check that repairs a rewrite:
  - `turned_ones` (wasm/lines.rs) offers every player one-way stop moved to the other run, and `best_runs` takes it
    when cheaper (row 10).
  - Five writers clear a stop's place when they make it one-way, or un-pin it when they make it two-way, picked platform
    or not. One of them is a click on another platform: `plan_click`'s Off branch clears a circle pick on the other
    run's copy of that station.
  - `find_hop_in` (net/paths.rs) passes over a waypoint no route reaches (E5), and `vias_now` (vias.rs) then deletes it.
  - `verify_via_placed` and crossovers.rs's T-5203 block exist only to catch that deletion.
- **Nothing simpler:** each fault is a fallback or a rewrite that happens after the fact. Deleting it is the fix. The
  only new code is one helper, so the five one-way writers share one rule. A Pinned-only filter on candidates would be a
  second copy of R22.
- **Same rule as T-6019.** T-6019 deletes the exact-line fallbacks (`other_end_follows`, T-5971's drop of one
  direction, and the `fits` bound, which it deletes whole, normal lines included). This plan deletes the normal-line
  ones. The rule is R22 plus waypoints, and both plans refuse a click that can't be honoured. No code is shared:
  T-6019's `others_kept` helper stays local to exact_tests.rs, and guards B and C check one stop or waypoint directly.
  Moving `others_kept` into wasm/tests/util.rs is left to the code health fold.

## Depends on T-6017
- T-6017 deletes B5's hold, so after it a normal line's Auto stops move freely and only Pinned stops hold. Guard B's
  "the pick stays" means Pinned, not held.
- T-6017's `settle_auto(.., exact)` fills blank places only on exact lines. If it filled them on normal lines too, every
  shift-click stop would gain a place and `mark_one_way`'s two kinds (marker and pick) would merge.
- File overlap: T-6017 edits wasm/lines.rs (`set_stops`), wasm/platforms.rs (a comment), wasm/vias_tests.rs, runs.rs
  and docs/track-rules.md (R22, R23, new R48); T-6022 touches other functions and rows there, so it rebases after it.
  Neither guard depends on the `fits` bound, which T-6019 deletes. T-6019 also edits `plan_click` (other branches) and
  crossovers.rs is untouched by it; whichever lands second re-greps.

## Changes
- **wasm/lines.rs**
  - `best_runs`: the "also try serving those stops from the other run" block goes, and `turned_ones` with it.
  - `one_way_stop`: its four pin writes (the stand-in made its own stop, the stand-in dropped, `keep_in`'s kept copy,
    and the `(Some, None)` branch made two-way again) call `runs::mark_one_way`.
- **runs.rs:** new `mark_one_way(s, on)`. With `on`, the stop becomes Pinned, and its place clears only if it was Auto.
  With `!on`, it turns Auto only where its place is None, because then its pin only marked it one-way. The doc names
  the two kinds of Pinned stop.
- **wasm/platforms.rs `plan_click`**: the Off branch's leftover one-way stop calls `mark_one_way(.., true)`. A circle
  pick on the copy that is left keeps its platform.
- **net/paths.rs `find_hop_in`:** the pass-over goes: the `live.len() > 1` loop that drops one waypoint at a time, and
  the final search without waypoints. With live waypoints, every mode returns what `find_hop_vias` returns, as relaxed
  mode does now. `find_hop`'s doc: a waypoint whose track is gone is passed over; one no train reaches leaves the hop
  with no route.
- **vias.rs `vias_now`:** a live waypoint its run's path doesn't pass is kept as it is (`resolve`'s None no longer
  drops it); only `via_live` takes one out. Its doc and the module doc say so.
- **wasm/vias.rs:** `count_matching_vias`, `verify_via_placed` and their five call uses in `put_line_via` go. Each
  success returns 0, and each crossover outcome returns its code. `drop_line_via` commits as a removal
  (`run_line_turnbacks_kind` with `EditKind::Removal`, inside `with_detour_offer` as now), so taking out one of two
  unreachable waypoints on a broken line is never refused (R35).
- **wasm/crossovers.rs**
  - The T-5203 `survived` block after `run_free` goes. `PendingLineEdit::Via`'s `via` and `xy` stay: the relocation
    reads them.
  - **The refusal takes over from the strip checks.** The `broken` closures in `run_line_turnbacks_core` and
    `apply_offer_inner` roll back and refuse a non-removal edit that leaves the line broken, but only on exact lines
    (`line_exact`). The `line_exact` term goes from both, so on any line a click whose result can't run is refused,
    not committed broken. Without this, a waypoint add, move or stop click on a normal line that no route honours
    would commit a broken line and return 0. Track edits don't pass through here; they still leave the line broken (R33).
- **Tests**
  - **Guard B** (runs_tests.rs; fixture `corridor(4, A, B, C)` as `t5416_auto_not_wiped_and_pinned_stays`): on a
    normal line A-B-C, a circle pick pins run 0's B to its side-0 alternative platform. A click on run 1's B platform
    takes that stop off, and run 0's B keeps side 0 and the place. A shift-click on B (both ways again) leaves it Pinned
    with the place. On unfixed code it must fail at the place check; if not, stop and report.
  - **Guard C** (vias_tests.rs; fixture `single_bypass_line`): the bypass set one-way east, `add_line_via` binds a run-0
    waypoint on `far`. Setting the bypass one-way west leaves the waypoint in `line_vias` and the line broken
    (`line_broken`); `drop_line_via(l, 0)` makes it run again, direct. **Premise:** unfixed code shows E5 (waypoint
    gone, line running). If unfixed code already breaks the line there, use a stop click instead (`add_stop` of a
    station on the direct way after the bypass goes one-way west): unfixed code drops the waypoint, fixed code refuses.
    Either way it ends with: `add_line_via` of a second waypoint on the bypass is refused (code nonzero, `line_vias`
    and runs unchanged), and on the broken line `drop_line_via` of one of two unreachable waypoints returns 0.
  - **Rewritten:** `find_hop_repeat_segment_guard_blocks_giant_loop`'s `find_hop` half asserts None, as its
    `find_hop_relaxed` half does.
  - **No test for the one-way flip.** The deletion leaves no code that moves a Pinned stop to the other run, and a shape
    where the flip wins costs more to find than it guards.
- **Docs**
  - docs/track-rules.md: E5 becomes "Deleting a waypoint's track takes the waypoint out." (exception to R25; code
    `vias.rs` `vias_now`; check `wasm/vias_tests.rs` `a_waypoint_moves_the_route_and_the_save_keeps_it`). R25's check
    adds Guard C. R22 is unchanged: this is a bug fix to it (Part C).
  - docs/track-and-service.md "Waypoints": the "passed over" clause and "one its run's path no longer passes goes" say
    the new rule.
  - DECISIONS.md, Track: one line recording her 12-09 answer (4.2, reading A).
  - notes/T-6022.md: results and premises.

## Readers, from a search
| Thing | Owner | Readers |
|---|---|---|
| `turned_ones` | wasm/lines.rs:1313 | wasm/lines.rs:1084 (`best_runs`) |
| One-way pin writes | runs.rs `mark_one_way` (new) | wasm/platforms.rs:848; wasm/lines.rs:476, :492, :509, :532 |
| "Player one-way" read as Pinned + place None | runs.rs | wasm/lines.rs:1316 (goes); wasm/platforms.rs:411 `routes_simply`; runs.rs:411-412 `autofill_in`, :813 `simple_asymmetric`; runs.rs:643 `ones_of` (no pin test) -> net/store.rs:966 `line_ones` |
| `find_hop_in` pass-over (:717-728) | net/paths.rs | non-relaxed callers: net/paths.rs:647, :1136 (`route_hops_from`), :1187 (`route_exact_hops`), :1297 (`closing_hop`); perdir.rs:472 (`take_legs`); wasm/route_search.rs:58, :73, :136 (`HopMemo`) |
| `vias_now` | vias.rs:248 | world/reroute.rs:318 (`via_ops`, from :178) |
| T-5203 strip checks | wasm/vias.rs | wasm/vias.rs:80, :87, :93, :104, :109, :121, :139; wasm/crossovers.rs:2507-2517 |
| `broken` refusal (exact-only today) | wasm/crossovers.rs:1886 (`run_line_turnbacks_core`), :2496 (`apply_offer_inner`) | Add edits through it: wasm/platforms.rs:750 (`commit_line_in`, every stop click and platform click), wasm/lines.rs:934; wasm/vias.rs:85 (`put_line_via`), :169 (`drop_line_via`, becomes Removal); every accepted crossover offer. Removals (platforms.rs:711) are never refused |
| `Impact::LostVias` | world/impact.rs | :49 (count), :401: after this, only a deleted waypoint track lowers the count |

## Deletes
- wasm/lines.rs: `turned_ones`, and the turned-candidate block in `best_runs`.
- net/paths.rs: `find_hop_in`'s waypoint pass-over loop, its search without waypoints, and their T-4929/T-5175 comment.
- vias.rs: `vias_now`'s drop of a live waypoint the path misses.
- wasm/vias.rs: `count_matching_vias`, `verify_via_placed`. wasm/crossovers.rs: the T-5203 `survived` block, and
  the `line_exact` term in both `broken` closures.
- docs/track-rules.md: E5's old text.

## What the player will see
On a normal line, a stop you shift-clicked to serve one way keeps that direction. Adding other stops never moves it to
the other direction; before, a later click could flip it when that was quicker. A platform you picked by its circle
stays picked when you click that station's other-direction platform off, or shift-click the station. Before, the pick
was forgotten and the game chose the platform. A waypoint the line can no longer reach (its track made one-way the
wrong way, a switch taken out) now leaves the line broken and not running, with the waypoint still shown. Before, the
waypoint vanished and the line ran past it. Click the waypoint to take it out and the line runs again. A stop click,
platform click or waypoint placed on a normal line is refused when the line could not run with it. Before, such a
waypoint was placed and then quietly dropped. Exact lines already worked this way. Deleting the waypoint's own track still takes it out. No new
player text. One changelog item (routing, `--fix`). Ack: this changes how lines route, so the orchestrator files one.
Her answer already covers it.

## Edit time
No new scan. Clicks on lines with player one-way stops price one cycle fewer (5 to 4, notes/T-5685-plan.md). An
unreachable waypoint costs one hop search instead of up to one per waypoint plus one. `mark_one_way` is O(1). No
whole-save work per edit or preview.

## Derived state
None new. `vias_now` still rewrites each waypoint's `hop` and `hop_idx` from the path after an edit, as today. The
`line_ones` cache (`write_line_views`) is unchanged, until T-5687.

## Production files
wasm/lines.rs, runs.rs, wasm/platforms.rs, net/paths.rs, vias.rs, wasm/vias.rs, wasm/crossovers.rs, runs_tests.rs,
wasm/vias_tests.rs, docs/track-rules.md, docs/track-and-service.md, DECISIONS.md, changelog/next.json (through
`tools/changelog.py add`), notes/T-6022.md.

## Done command, stop rules, fixtures
- **Before any edit:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`.
  Record its NYC and Tallinn lines.
- **Premises first:** guards B and C on unfixed code, as above. If a shape doesn't reproduce in 2 runs, stop and
  report the shape needed.
- `agent_cargo.py test --full`. A failing test that asserts a waypoint is passed over or dropped while its track is
  there, or a one-way stop flipped by a later click, encodes the old rule. Rewrite it to the new rule and give the
  reason in notes/T-6022.md. A failing test where a click on a normal line used to commit a line that then showed
  broken, and is now refused: don't rewrite it. List it (test, edit, why no route) and report, because the `broken`
  widening may reach past waypoints. Any other failure: stop and report.
- **End:** `t5531_...` again. Its running and stopped counts equal the first run's, or every line that changed has a
  waypoint its route no longer reached. Name those lines in the report.
- `node trainworld/checks/gates.mjs --change fix`.
- **Budget:** "Trip figures, sim" with `--full`, because routes can move on lines with one-way stops. No WASM build or
  app typecheck (no app change). The orchestrator's NYC figure diff at landing: total rail trips, the lines that move
  most, and any line that stops running.

## Gaps (not in this landing)
- `hop_vias` (vias.rs:183-187, :193-194) leaves a one-way, unpaired waypoint off its run when the run's stops now
  name its hop reversed (Sort stops). With `vias_now` no longer dropping it, that waypoint stays listed but unrouted,
  and the line runs past it. Today it is dropped. Proposed task: `hop_vias` puts it on the run that passes it the right
  way, else keeps it on its own run so the line breaks.
- On a normal line, E21's departing copy of an extended end and `share_new_end`'s new end (runs.rs:322) turn Auto.
  Neither was clicked as that stop: the departing copy is a direction the player never set, and a one-way stop can't
  stay one-way as an end. So they are left out. The orchestrator checks that T-6019 treats the exact-line copies the
  same way.

## Estimate
- **Similar runs:** t6018 35 min (+35/-4), t5971b 38 min (+164/-125), t5978c 40 min (+114/-52), t5875 80 min
  (+112/-122; launches.jsonl:589, landings.jsonl).
- **T-6022:** about +70/-110 in three independent parts, 2 premises, 2 guards and docs, with 2 full-suite runs:
  **about 75 min** (the `broken` widening may need a look at a failing test or two), Gemini Neon.
- **Split if it runs over:** "One-way stops and circle picks stay on normal lines" (wasm/lines.rs, runs.rs,
  wasm/platforms.rs, Guard B; about 30 min), then "An unreachable waypoint breaks the line" (the rest; about 45 min).
  They share no file but docs.

VERDICT: simplest
edit time ok
derived state: none new
visible: one-way stops and circle picks on normal lines stay as set; an unreachable waypoint breaks the line instead of vanishing
gaps: hop_vias leaves a reversed one-way waypoint off both runs (new task); E21's departing copy and share_new_end stay Auto on normal lines
