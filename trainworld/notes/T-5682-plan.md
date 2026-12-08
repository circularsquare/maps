# T-5682 plan: loop turns on the stored loop, offers routed by the writer's router (read-only, 2026-12-08)

Master 53dfc92e2 (T-5668 landed). Stage 37-1 of artifacts/trainworld/review/track-split-plan-2026-12-07.md; design notes/T-5472-s3b.md
section 3, with notes/T-5658-design.md (rules L1-L11, row "T-5682 loop turns (37-1)"). Nothing built or run. Lines are master's, paths
under sim/src/track/. Advisor not called.

## 1. The rule after this landing, and the simplest model
**One owner: a loop marker is a dry run of its click.** Tiers 7 (turn an end), 5 (close into a circle) and 8 (open a turned line) are
each decided by building the exact LineData the click commits, with the function the click uses, and routing it with the writer's own
router (`route_on_track`, wasm/platforms.rs:440, plus the `runs_turn_back_past_end` filter commit_line_in applies at :591). Accepted:
- **turn (tier 7)**: a cycle on existing track, the lap reverses partway no more often than run 0 does now, the handed lap's kind (L2,
  `lap_kind`) is not None, and `cycle_cost` of the turned line <= `cycle_cost` of the line now. Same function both sides of each test.
- **close (tier 5)**: the set_stops data for `stops + [stops[0]]` routes, comes back a Circle, runs back over none of run 0's track,
  and reverses partway no more often than run 0 (today's :243-244 rule, on the writer's route).
- **open marker (tier 8)**: a balloon's branch stop read from its stored lap 0: the last stop at or before the first node the lap
  visits a second time (where it rejoins its own track). No routing: `open_loop` ignores the station, and a right click on any stop of
  a loop already opens it (app/src/map/stopMarkers.ts:1286, app/src/map/lineTool.ts:301-303), so this only places the hint.
`turn_end` finds the offer and commits that same data (one builder, `turn_data`); the tier-5 click (`setStops`) already goes through
`set_stops`, whose data-building lines (wasm/lines.rs:40-47) become the shared builder close_offer calls.
**What was derived and repaired:** a second cost model (`round_guess`, a rough round trip disagreeing with R21's `cycle_cost`); a third
router (`route_memo` / `route_plain_close` / `memo.hop` on the old stop-to-stop search) deciding offers the writer then routed again,
which is the T-4374 class of bug (tier 5 offered, the edit refused LinePath); the worked-out return (`net.back_path`,
route_search.rs:405) where the stored run 1 is the store; the open line re-routed and re-turned on every refresh to place tier 8.
Nothing new is stored: the loop kind (T-5667) and lap 1 (T-5668) already are.
**Why the turn still hands a lap (design kept, checked):** the handed lap is what sets `no_partway` (net/cycle.rs:70-74, L5/E10). Without
it the balloon-mode search is cheapest-first and on the teardrop a reversal at the end stop (dwell + TURN_MIN_S) can beat ~3.5 km round
the loop, so turn_tests `a_loop_past_the_end_stop_turns_at_the_end_stop` would lose its offer. The lap is only a hint: run 0, then
`loop_back`'s round, then the stored run 1 from the entry the round steps on to, else run 0 reversed. The hop-search tail
(route_search.rs:299-316) goes. `keep_kind` (platforms.rs:525-532, caller lines.rs:827) stays: the explicit kind is the lap's L2 kind.
**Rows enforced** (docs/track-rules.md, checked): R36 (marker = dry run of the click; add `wasm/route_search.rs` `turn_offers`,
`close_offer` to its code column and the new test to its check column), R20 (offers routed by the one router), R21 (one cost),
E10 (the handed lap's partway bound), E12 and E9 (a turned loop runs one way, run 0 only; unchanged), D2/L9 (the commit's Terminal
scissors at a balloon's first stop; unchanged). No new row. Not covered by a row: "a turn is offered only when no slower and no more
partway reversals" (T-5233 in DECISIONS.md, prose in docs/track-and-service.md:1764-1766). It is an offer filter, not how track runs;
I would keep it prose (question for the orchestrator, below).

## 2. Prerequisites (split plan: 72-1, 72-3c, 72-6a), all on master
- 72-1 = T-5666 (stage a, 1b04e1e0c; the rest done as T-5695 cbe2f11dc and T-5788 773ece2ed; ARCHIVE.md:53, :13, :10).
- 72-3c = T-5667 with T-5619 (324cb8e2d; ARCHIVE.md:5, :4). T-5619 switched all 20 loop tests back on: the "4 off in turn_tests.rs,
  6 off in stop_pass_tests.rs" the split plan counted are on already (rg `#\[ignore` finds none there, and none naming T-5682/T-5537/37-1).
- 72-6a = T-5668 (53dfc92e2). Not yet archived (still TASKS.md:637); the orchestrator closes it.

## 3. Census by search (production; rg -w on master)
| file:line | what it does | after |
|---|---|---|
| wasm/route_search.rs:229-245 `close_path` | tier 5: route_memo on stops+first, back_over, reversal count, Circle | `close_offer(net, line)` |
| route_search.rs:250-255 `Turn {stops, path, branch, balloon}` | the offer | `Turn {stops, lap, branch}` (kind = `lap_kind` of lap) |
| route_search.rs:262-274 `round_guess` | rough round trip | delete; `cycle_cost` (net/cycle.rs:1037) both sides |
| route_search.rs:276-322 `turn_last` | loop_back, match_run branch, found lap, hop-search tail | inside `turn_offers`; tail from stored run 1 else run 0 reversed |
| route_search.rs:324-343 `turn_first` | balloon first end -> circle (index logic) | inside `turn_offers`, same index logic, stored lap 0 |
| route_search.rs:345-366 `turned` | route_memo / route_plain_close / found; accept | `route_on_track(turn_data)`; accept as section 1 |
| route_search.rs:368-382 `route_plain_close` | old-router closing hop (only caller :365) | delete |
| route_search.rs:384-396 `turns`, :398-410 `turns_of` | ends of an open line; balloon first end; `back_path` at :405 | `turn_offers(net, line)`, no memo; run 1 from `line_back` / runs[1] |
| route_search.rs:419-431 `unturn_branch` | route open prefix, re-turn, compare | `unturn_at(net, line)`: read of stored lap 0 |
| wasm/lines.rs:764 `turns(net, line, memo)`, :765 `unturn_branch`, :777 `close_path` (per node, twice a refresh) | stop_tiers_with tiers 7, 8, 5 | the three offers, each computed once before the node loop |
| wasm/lines.rs:817-829 `turn_end` | turns() then autofill, `d.path = t.path`, kind from t.balloon | `turn_offers`, then commit `turn_data(&t)` via commit_line_in(keep_kind) |
| wasm/lines.rs:39-48 `set_stops` | edited_stops + autofill_with_path, commit_stop_edit | lines :40-47 become `set_stops_data`, shared with close_offer |
| wasm/platforms.rs:440 `route_on_track` (private; callers :495, :591) | the writer's route on existing track | pub(super) `route_existing` = route_on_track + the :591 filter; commit_line_in and the offers call it |
| net/paths.rs:1313 `loop_back` (callers route_search.rs:286, :331) | cheap filter, one Dijkstra per end | kept; budget = `cycle_cost` of the line now (s) |
| route_search.rs:387, :422 `memo.tram |= net.line_tram(line)` | side effect the later tiers 1-4 searches read | moves to the top of `stop_tiers_with` |
Kept unchanged: `every_pass` (route_search.rs:438; also lines.rs:1218, route_search.rs:500, :533, wasm/saves.rs:48), `open_prefix`
(:415; lines.rs:837 open_loop), `nodes_of`, `closed`, `turn_nodes`, `match_run` (perdir.rs:263), `stop_nodes_for`, `open_loop`.
Tests and text naming the moved functions: wasm/stop_pass_tests.rs:80 (`turns(&net, id, &mut HopMemo::new())` ->
`turn_offers(&net, id)`); derived_route_tests.rs:325 and app/src/map/stopMarkers.ts:1292 (comments naming turn_last / close_path).
wasm/tests/route_tests.rs:423-435 (`stop_tiers_with` memo parity) passes unchanged; it goes in 37-4.
One owner after: route_search.rs's three offers, each routing through `route_existing`; the two clicks commit the same data.

## 4. Still guessed or patched after this landing
- Non-exact lines still order and split stops with `edited_stops` (old stop-to-stop router) inside `set_stops` and route_on_track's
  `simple_split`; close_offer and turn offers inherit it through the shared builder, so marker and click still agree. Goes with 37-2b
  (T-5684).
- Tiers 0-4 and 9-11 still use the old search (`best_insert`, `stand_in_tier_with`): 37-3a (T-5685).
- The handed lap's way home falls back to run 0 reversed where stored run 1 does not meet the round. It is a hint the writer reroutes,
  never stored, so nothing repairs it.
- Where tier 7 shows (the branch stop) is worked out per refresh by `loop_back` + `match_run`. It depends on track, so storing it
  would need repair after every track edit: deriving it is the simpler model here.
One landing: no intermediate state.

## 5. Files, minutes, routes, money, tests
- Production files (from trainworld/): sim/src/track/wasm/route_search.rs, sim/src/track/wasm/lines.rs, sim/src/track/wasm/platforms.rs, app/src/map/stopMarkers.ts, docs/track-rules.md, docs/track-and-service.md
- Test files: sim/src/track/wasm/turn_tests.rs (new test), sim/src/track/wasm/stop_pass_tests.rs (:80), sim/src/track/derived_route_tests.rs (:325 comment).
- Docs: R36's code and check columns; docs/track-and-service.md:1764-1766 ("Offered only when a rough round trip ...") rewritten to
  the routed rule; docs/test-scenes.md's teardrop_tail note "No line yet: the writer cannot store a balloon lap until T-5667" is stale
  since 324cb8e2d (fix in the same pass, the new test leans on it).
- Minutes: about 70, one landing (split plan 75; `agent_tokens.py stats`: "Trip figures, sim" median 45 over 134 runs; T-5667, the
  nearest finished stage, was planned 65). Under 150: no split.
- Routes move: no existing line's route moves (no load pass, no reroute of stored lines). A new turn or close is written by the
  writer as since T-5667. Markers 7, 5 and 8 can appear or vanish at the margin where `round_guess` and `cycle_cost` disagreed; tier 8
  now shows on every balloon at its rejoin stop (today only where re-turning the opened line gives the same stops). No figure diff.
- Money: no pricing code touched. The clicks charge where they do today: turn_end -> commit_line_in -> run_line_turnbacks_kind
  (wasm/crossovers.rs:1872) lays and pays crossovers and Terminal scissors (D1, D2, L9) through `apply_paid` (world/history.rs:57);
  the close click -> set_stops -> commit_stop_edit (lines.rs:1032) -> commit_line, the same. The offers only route on existing track,
  never price.
- Tests: no switched-off test to turn on (section 2). Must pass unchanged: all of turn_tests.rs (6), stop_pass_tests.rs,
  save/tests.rs:2085 `t5729_balloon_flag_stored_saved_and_migrated` (turn_end on teardrop_tail), route_tests.rs:366-367 and :423-435,
  derived_route_tests.rs:326-338, balloon_tests, loop_way_tests. New, in turn_tests.rs, on the library scene `teardrop_tail`
  (docs/test-scenes.md), line First, Mid, K: premise first, `loop_back` from run 0's last entry finds a way round back onto run 0 (the
  scene has its loop); then for every station of `stop_tiers`: tier 7 exactly where `turn_end` succeeds (undo after each), tier 5
  exactly where `set_stops(stops + [first])` gives `line_loop == 1`; after the turn at Mid, tier 8 at Mid and `open_loop` gives the
  open stops back.
- Proof: G (`agent_cargo.py test`, gates); at landing `node trainworld/checks/t3021-loopback.mjs` (it times the worker's stop tiers:
  more than 10% slower than master goes in the report).

## 6. Overlap with open work
- T-5669 (perdir.rs, net/paths.rs, net/cycle.rs, service/build.rs, world/load.rs, wasm/saves.rs, wasm/vias.rs): no shared production
  file. Neither depends on the other: T-5682 reads the stored return directly, removing one reader on T-5669's keep list
  (route_search.rs:405). T-5669 may move routes; T-5682 moves none. **Can run beside T-5669.** Doc rows may touch neighbouring lines
  of docs/track-rules.md: the second rebases.
- Tree t5545 (T-5545, WIP 26bc3cf82: net/cycle.rs `CycleInput::of` exact ends and `apply_runs`, runs.rs, wasm/platforms.rs
  `pin_with_twin` :351): shares wasm/platforms.rs, other hunks (T-5682 edits :440 and :591). Textual rebase only. T-5545's apply_runs
  change is for open lines; turned lines are loops.
- Tree t5790 (T-5790, waits on her call: crossovers.rs, detour.rs, lines.rs, platforms.rs, turns.rs): shares lines.rs and platforms.rs,
  other hunks (it touches the reorder path).
- 37-2a (T-5683, after T-5681) edits wasm/lines.rs:226-275 (`order_gaps`, `order_fault`); T-5682 edits :39-48, :752-829.

## Question for the orchestrator (not Anita's)
- Keep "a loop turn is offered only when its lap costs no more than the line's cycle and reverses partway no more often" as prose in
  docs/track-and-service.md (my pick: it filters offers, it is not how track runs), or make it a track-rules row?
- The tier-8 placement change (every balloon, at its rejoin stop) is a visible call: decide, and tell her after.

## Deletes
symbols: round_guess, turn_last, turn_first, turns_of, turned, close_path, unturn_branch, route_plain_close
net lines: <= -60

## Brief decisions
1. A marker and its click build one LineData with one function (`turn_data`, the set_stops builder) and route it with `route_existing`
   (route_on_track + the turn-back-past-end filter); no other search decides an offer, and `turn_end` commits the offer's data as built.
2. Accept rules use `cycle_cost` and `partway_reversals` on both sides; keep the handed lap (run 0 + round + stored run 1's tail, else
   run 0 reversed) and `keep_kind`; delete the hop-search tail. Don't drop the lap: it is what keeps the turn going round the loop.
3. `unturn_at` reads stored lap 0 (last stop at or before its first revisited node), with no routing.
4. Move `memo.tram |= net.line_tram(line)` to the top of `stop_tiers_with`, so tiers 1-4 search as before.
5. Existing tests are the spec: don't edit their assertions or build new fixtures. The one new test runs on `teardrop_tail` and asserts
   its premise first. If an existing test fails twice, stop and report the premise it tests.
6. No WASM interface change; the app gets one comment reworded (stopMarkers.ts:1292).
