# T-6073 plan: a plain loop's stops click in order, and its ends close it

Written 12-10 against master 4e2ded1b3, from artifacts/trainworld/review/t6073-diagnosis-2026-12-10.md (causes 1, 2, A)
and her correction (12-10): "it shouldn't actually require any reversals. i just have like A B C D assigned and it's
drawing as a line that turns at A and D. and i want to close it using the plain 2 track segment between A and D ...
accepting loops with reversals is secondary". Paths are under `trainworld/sim/src/track/` unless they start with `app/`
or `docs/`. Rules: R21, D1, D2, D4, R36, R51. Nothing here was run. Neon's check (notes/T-6073-check.md, PASS WITH
FIXES) is folded in: `turn_offers` keeps its partway gate, the doc readers of `cheapest_on_track` are listed, and
`beats_choice` breaks ties on proposed slots.

## Simplest model and invariants
- **One rule: an offer or a slot is priced as the cycle its commit builds.** The commit lays a new end's turnback
  (D2) and drops an old end's unused one, so pricing a slot on today's track charges it for crossovers the previous
  ends left. Two invariants follow:
  - **I-click:** a stop click ranks every slot by the cycle its commit would build, crossovers it would lay included
    at D1's 20 s each, so crossovers left by earlier ends never decide the order.
  - **I-close:** an open line whose last stop has plain track on around to its first is offered Close loop at both
    ends, and the closed lap makes no partway reversal there. Where a lap needs a crossover, the offer prices it as the
    edit lays it (R36: the offer and the edit agree).
- **Cheap gate for I-click.** Only a slot that moves a line end (append, prepend, a 1-to-2-stop pair) changes which
  turnbacks exist. An interior slot keeps both ends and their crossovers, so today's track is exactly what it builds.
  So the proposer (`propose_cycle`, existing track plus 20 s per laid crossover) prices end-moving candidates (at most 2
  of the 5) plus, as now, any candidate with no cycle on existing track. Waypoints already price this way and need no
  change (vias.rs: a waypoint never moves an end; the diagnosis' "as vias.rs does" is this same gate).
- **Nothing simpler.** Proposer on all 5 candidates is the same answer at up to 2.5x the cost. Laying turnbacks only
  after ranking (today) is the fault itself. Dropping the leftover crossovers before pricing needs a sketch per click.
- **The lie:** a new end's scissors are charged 20 s although D2 lays them anyway: a slight lean to keeping the ends.

## Step 1, before any production edit: the test that finds cause 2 (Rust)
Fixture `uneven_double_ring()` in wasm/tests/route_tests.rs: the hexagon of `a_long_stretch_without_stops_still_closes`
(r = 3 km), laid with `Tracks::new(2)` as `ring_of` does, stations at nodes 0, 2, 3, 4 only: A, B, C, D. Arcs: A-B 2/6
of the lap (over L/4), B-C and C-D 1/6, D-A 2/6 through node 5 with no station (her plain double). `test_util::api_rich()`
(auto crossovers and turnbacks on, as a player has them), never `construct_all` (her line is blueprint).
- **`t6073_ring_clicked_in_order_keeps_its_order`** (cause 1): new line on A, `add_stop` B, C, D. After C: stops
  [A, B, C] and run 0's path passes no D node (her "+1 station passed"). After D: [A, B, C, D]. Then `sort_stops`
  keeps A B C D or its reverse. Premise on master: fails after C with [A, C, B].
- **`t6073_plain_ring_closes_at_either_end_without_reversing`** (cause 2, her correction): the same clicks, then
  `order_stops(id, [A, B, C, D])` so it holds on master too (it commits with A and D as ends, scissors laid). Assert:
  `loop_tiers` gives 5 at A and at D; `set_stops(id, [A, B, C, D, A])` is 0 (what both right clicks send,
  lineTool.ts `toggle`); `net.line_loop` is Circle; `path_reversals(lap)` empty and `net.partway(&[lap], 0)` 0; every
  piece the lap runs from D to A is one of the two ring pieces there (no `is_crossover_single`).
  - On master it prints, before asserting: each gate of `close_offer` replayed in the test (`lines::set_stops_data`,
    `platforms::route_existing`, `cycle_gap`, the back-over count, both partway counts), the A and D copies of the
    candidate's runs (node, side, place, pin), the routed lap (piece, track key, where it reverses) and the open path.
- **What the print decides** (suspects in order of likelihood; fix the one it names, in its owner):
  - **S1, a stop held to the turning platform:** a closing copy of A (or D's copy) keeps the platform trains turned on
    as an end, and the lap reaches it only through the terminal crossover beside A, reversing; gate (4) or (2) refuses.
    Owner `runs.rs#autofill_in` (`keep_role` frees an end's platform only when neither order is closed). Fix: closing
    an open line frees its old ends' copies like any end that becomes a through stop, unless Pinned. **This is
    T-6030's subject** (end copies' pins): stop and report before editing; the orchestrator lands T-6030 first.
  - **S2, back-over on stored shunts** (T-5543): the open path's shunts on the D-A stretch make gate (3) count a piece
    the lap runs once. Owner `route_search.rs#close_offer`: count by track entry (`path_key`), not piece.
  - **S3, no lap on existing track** where the commit would lay one: `close_offer` takes the proposer's circle lap
    when `route_existing` finds none (below, done anyway).
  - **S4, the worker offers 5 on master:** the refusal is in the app (stopMarkers.ts, the `loopTiers` overlay onto
    `markerTiers`): stop, report, and the fix moves to App logic (one game run).
  - Anything else, or a cause inside `net/cycle.rs` (the router; T-6030 edits `CycleRuns::stop_nodes` there): stop
    and report with the print.

## Changes
- **wasm/platforms.rs `choose_runs_in`**: per candidate, as now `route_on_track` + `on_track_ok` + `line_cycle_cost`;
  then, where the candidate's run ends differ from `d0`'s (first or last `serves` of either run), also
  `propose_cycle` on the same post-split line, and rank by the proposal's cost when it lays a crossover and is lower
  (routed `LineData` then None, as the proposer branch gives now). No-cycle candidates unchanged. The `propose: bool`
  parameter goes. Docs of `choose_runs`/`choose_runs_cost` say "priced as the cycle its commit builds".
- **wasm/platforms.rs `beats_choice`** (Neon's check 3): it returns false when either tied candidate has no routed
  line, which proposer winners now are, so D4's click-order tie-break would be skipped. It reads `appended` from the
  candidate's `Runs` (run 0's first and last `serves` against `d0`'s) before it needs `Some(LineData)`; only the
  `stop_spread` step needs the routed line. The candidates' `Runs` are passed in beside the routed lines.
- **wasm/platforms.rs `cheapest_on_track`**: deleted.
- **wasm/lines.rs `sort_stops`**: replays clicks with `choose_runs_cost` (the click's own pricer). A winner with no
  routed line becomes `partial` with that candidate's runs, path cleared, stops synced. Doc drops "on existing track".
- **wasm/route_search.rs `close_offer`**: the partway comparison goes (her 12-10: "not clear to me why we would want to
  block closing a loop if it reverses"; the reversal is priced like any turn, R21). Where `route_existing` finds no
  lap, the proposer's circle lap (`CycleInput::of` on the closed `set_stops_data`) is the lap gate (3) checks; gate (2)
  only on a lap on existing track. Plus S1-S3's fix from step 1.
- **wasm/route_search.rs `turn_offers`: unchanged** (Neon's check 1). Its partway gate is what stops a "turn" that
  leaves a long or slow loop and just reverses at the old end: that costs the same as the open line's end turn
  (`dwell_s + change_ends` = `terminus_s`), so the cost gate alone passes it (turn_tests.rs `a_long_loop_is_not_offered`,
  `a_slower_end_loop_is_not_offered`). A turn lays no new end, so it isn't the I-click fault either.
  `line_partway_reversals` stays for it.
- **Refusal wording, no new worker read.** After gate (4) goes, every end refusal left (no lap even with crossovers,
  a lap running back over the line's own track, no route at all) means one thing: no track leads around. So the worker
  keeps its bool and the app says that one thing. A per-gate reason was considered: it would carry a code for one text.
  - app/src/map/stopMarkers.ts `noLoopWhy`: drops the `{ tram }` argument for `noLoopEnd`; its doc comment.
  - app/src/i18n/messages/en.json and context.json (meaning moved, note rewritten); other locales go stale and are
    re-translated by `checks/l10n.mjs` after her text ack (docs/text-style.md section 1).

## Player text (old -> new)
- `stopMarkers.noLoopEnd`, the tag under a station after a refused right click on a line's first or last stop:
  "Trains would have to reverse to close a loop" ("Trams ..." on a tram line) -> "No track leads around from the last
  stop to the first" (one text for trains and trams).

## Readers, from a search
| Thing | Owner | Readers |
|---|---|---|
| `choose_runs_in` | wasm/platforms.rs:525 | platforms.rs:586 (goes), :599 `choose_runs`, :609 `choose_runs_cost` |
| `choose_runs` | wasm/platforms.rs:593 | lines.rs:1133 `best_runs` (-> `add_stop_with` :1156 <- `add_stop`, `toggle_stop`, `click_path`'s dry toggle :428); platforms.rs:959, :1090 `plan_click`; :1118 `pick_best_runs` |
| `choose_runs_cost` | wasm/platforms.rs:603 | lines.rs:582-583 `one_way_stop`; new: `sort_stops` |
| `cheapest_on_track` (goes) | wasm/platforms.rs:580 | lines.rs:132 `sort_stops` |
| `close_offer` | wasm/route_search.rs:261 | lines.rs:49 `loop_offers` -> `loop_tiers` :854, `stop_tiers_with` :874; app clockQueries `loopTiers` -> stopMarkers.ts:437 |
| `turn_offers` | wasm/route_search.rs:317 | lines.rs:47 `loop_offers`, :957 `turn_end`; stop_pass_tests.rs:80 |
| `line_partway_reversals` (stays) | wasm/route_search.rs:250 | route_search.rs:282 (`close_offer`, goes), :323, :333 (`turn_offers`, stay) |
| `cheapest_on_track` in docs | docs | track-rules.md:125 (D4 code column), :127 (R51: "on existing track" and code column); track-and-service.md:1583; ui-building.md:1231. All say "the click pricer" / `choose_runs_cost` after; `track-rules.mjs --enforce` fails otherwise |
| `beats_choice` | wasm/platforms.rs:494 | platforms.rs:570 (`choose_runs_in` only) |
| `stopMarkers.noLoopEnd` | app/src/i18n/messages/en.json:2534 | stopMarkers.ts:1343; context.json:2509; docs/ui-building.md:453, :1333 |
Marker tiers for stations off the line (`tiers_in` -> `best_insert`, route_search.rs:473) keep their own `order_cost`
pricer; T-5537's later landings move them onto the one router. Not this task.

## Deletes
- wasm/platforms.rs: `cheapest_on_track`; `choose_runs_in`'s `propose` flag.
- wasm/route_search.rs: the reversal comparison in `close_offer` only.
- en.json: the `{tram, select}` in `stopMarkers.noLoopEnd`; stopMarkers.ts:1343's `tram` argument.

## What the player will see
Clicking a loop's stations one after another adds them in that order: four clicks around a ring give A B C D, and the
line turns at the last station clicked, not a lap and a bit around. Right clicking either end of a line like that
closes it into a loop over the track between its ends, with no reversing. A loop whose closing stretch would make trains
reverse partway now closes too, priced like any other turn ("Turn around loop" is unchanged). Where no track leads around, the tag says so: "No track leads around from the last stop to the first". This
changes a rule a player reasons about (how lines route): ack for closing only, with her 12-10 words. One changelog item (lines, `--fix`).

## Edit time
- Per stop click and per hover: up to 2 more `propose_cycle` calls (end-moving candidates only), each starting with the
  existing-track search `route_on_track` already did, then crossover passes bounded by it. Hover is one dry click per
  newly hovered station: lineToolAhead.ts `readFor` caches it per line, station and edits sent. No scan over the world
  inside a loop over stops or lines, no cache skipped, no whole-save work.
- `close_offer`: the proposer only where no lap closes on existing track, once per line refresh (`loop_tiers`).
- `sort_stops`: up to 2 proposer calls per replayed stop; a button press.
- **One `edit_bench` run asked**, NYC, `--only stop`, this tree against master in the same run (`--compare` master's
  hash), on "stop click, added: shows" and "line path". A figure at least twice master's goes to her; smaller is noted.

## Derived state
None. Prices are worked out per click; nothing new is stored.

## Production files (functions, for the overlap check)
- wasm/platforms.rs: `choose_runs_in`, `beats_choice`, `cheapest_on_track` (deleted), `choose_runs`/`choose_runs_cost` (docs only).
- wasm/lines.rs: `sort_stops`. (Only if step 1 says S1, and only after T-6030: runs.rs `autofill_in`.)
- wasm/route_search.rs: `close_offer`.
- wasm/tests/route_tests.rs: `uneven_double_ring`, the two tests.
- app/src/map/stopMarkers.ts: `noLoopWhy`. app/src/i18n/messages/en.json, app/src/i18n/context.json.
- docs/track-rules.md: "Editing and turnbacks" gets I-click as one sentence; D1's code column adds `choose_runs_in`,
  its check column the click test; R36's check column the close test; D4 and R51 drop `cheapest_on_track` (R51 loses
  "on existing track", names `choose_runs_cost`). docs/track-and-service.md:1583 (Sort stops sentence).
  docs/ui-building.md :453 and :1333 (the string, "round" -> "around"), :1231 (`cheapest_on_track`). DECISIONS.md Track: one line (Close loop is priced, not counted for reversals; Turn around loop keeps its count).
  notes/T-6073.md (step 1's print and the cause). changelog/next.json via `tools/changelog.py add`.
- **T-6030 (tree t6030):** in lines.rs it edits `open_loop` and `line_visits`; in platforms.rs `settle_edit` and a
  comment in `plan_click`. No function here is one of those: **no clash**, same files, rebase only. Its runs.rs and
  net/cycle.rs are not edited here unless step 1 names S1 or the router, and then the builder stops first.
- Other trees: t5900 (hotfix branch on an old base) edits lines.rs `two_way_stop_ways`/`stop_heading`; t5880 edits
  docs/track-rules.md elsewhere; t5978 edits stop_pass_tests.rs, not used here.

## Done command, tests, fixtures
- Step 1's two tests first, on unfixed code; record the print in notes/T-6073.md. A test of yours failing other than
  as stated: stop and ask (trainworld/CLAUDE.md).
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (routes move). Must pass unchanged:
  `the_first_stop_closes_and_opens_a_loop`, `a_long_stretch_without_stops_still_closes`,
  `t6043_a_line_turning_only_at_its_ends_counts_no_partway`, `a_ring_clicked_once_each_stays_open_until_closed_and_then_stops_once_each`,
  stop_edit_tests.rs `t5685_click_path_is_the_commit`, turn_tests.rs `t5682_loop_marker_parity_on_teardrop_tail`,
  `t5794_stop_tiers_equals_marker_tiers_overlaid_with_loop_tiers`, turn_tests.rs `a_long_loop_is_not_offered` and
  `a_slower_end_loop_is_not_offered`.
- `npm run check --prefix trainworld/app`; `node trainworld/checks/i18n.mjs`; `node trainworld/checks/track-rules.mjs --enforce`;
  `node trainworld/checks/gates.mjs --change fix`.
- Budget: "Trip figures, sim" (full suite) plus the one edit_bench run above (Edit speed row), run by the
  orchestrator's bench builder. No game run unless step 1 says S4.

## Estimate and builder
- Similar, launch to landing: t6043 62 min (+61/-36), t6027 64 min (+66/-50), t6021 83 min (+57/-72), t5877 93 min
  (+167/-180) (launches.jsonl, landings.jsonl).
- This: about +170/-70 (fixture and two tests, one gate in the pricer, beats_choice, sort_stops, close_offer, one delete, one
  string, docs), one full-suite run: **about 100-115 min**, one landing. Gemini Neon. If step 1 names S1, it waits for
  T-6030 (about 85 min) and resumes.

edit time ok (two proposer calls at most per click and hover; one edit_bench run asked)
derived state: none
visible: clicks around a loop keep their order; an end's right click closes a plain loop; one refusal tag reworded
gaps: cause 2's gate is found by step 1, not here (S1 would wait for T-6030); markers off the line keep `order_cost` (T-5537)
VERDICT: simplest
