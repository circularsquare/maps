# T-5683 plan: stop markers read the stored route, as clicks do (folds in T-6006)

Written 12-10 against master 982a206ed (T-5686 landed at ad25cc6ad). Paths are under `trainworld/sim/src/track/` unless
they start with `app/` or `docs/`. Nothing here was run. Her yes to the marker detail: asks a-2026-12-08-9 ("yes notes
appearing only on hover is fine"). T-6024 (drag hints, `order_fault`, `no_route`, the directed reach walk) is not here.

## Simplest model and invariant
- **Invariant:** away from the pointer, a station's marker is read from what the line already stores (its runs, its
  path) and three walks over the track, each run once per refresh. The marker under the pointer is the click's own dry
  run (`click_path`), refusals included. Whether a station is "a stop" is one test, shared by the marker and the click.
- **Bulk tiers, in this order** (`tiers_in`): `tier_head` as now (10 port, 7, 6, 5, 8); **0** when any run stops at it
  (the shared test); the stand-in tiers (0 out, 1 pick, 2 swap, no route check); **3** when the stops' reach walk
  (`reach_from`, as now) misses it; **1** when the line has fewer than two stops, or the stored path passes it at a
  platform the click would use (`stopped_at`), or a walk out past either end of an open line reaches it without
  turning back; **2** for everything else. Tiers 4, 9 and 11 are no longer sent in bulk.
- **Hover:** `click_path` today sends -1 for every refused click, so the bulk tier stands. It now sends the refusal:
  `LinePath` 3, `TramTrack` 9, `OneWayReach` and `NoWayBack` 11. Any other refusal (`NeedCrossovers`, no room, money)
  still sends -1, and its click says why as today.
- **The shared test (T-6006):** `runs::stops_at(runs, n)`: some run's stop serves `n`. `toggle_stop` takes the station
  out when it holds (today it reads `line_stops`, which leaves out a stop only run 1 makes on exact and asymmetric
  lines); `tiers_in`'s tier 0 and `click_path`'s "was it a stop" read it too. A stand-in node stays with `stand_in`
  (E17), unchanged.
- **The app's estimate goes** (`stopTiers` in stopMarkers.ts, a second copy of the tier rule, from the drawn edges).
  Until the worker answers, the plan's stops show as stops and, on the same line, every other station keeps its last
  answer; a stop just taken out shows as "route", as `guessClick` already does.
- **Why nothing simpler:** asking the click per station is the per-station search this deletes (a cycle route per
  station per refresh). Dropping "past an end" from tier 1 would reverse T-237 for no saving. The directed walk that
  would put tier 11 back in bulk is T-6024's; it is not needed here, since the hover says it (her yes).

## Changes
- **wasm/lines.rs**
  - `tiers_in`: the order above. One `reach_from` (stops), one end walk per open end, `stopped_at` only for the
    stations the stored forward path passes (the list `passed_stations` builds), one `ComplexesOnce` for the refresh's
    `stand_in` calls. `memo`, `base_tram`, `one_way_cache` and the `best_insert` call go. Signature drops the memo.
  - `stop_tiers` calls `tiers_in` with the loop offers; `stop_tiers_with` goes. `marker_tiers` loses its `HopMemo`.
    Doc comment above `stop_tiers` rewritten: bulk sends 0-3, 5-8 and 10; 4, 9 and 11 come from `click_path`.
  - `toggle_stop` and `click_path`'s `adds` read `runs::stops_at`. `click_path` maps the dry run's refusal (`a.issues`
    inside the closure) as above.
  - `one_way_blocks_cached` goes; `one_way_blocks` and `train_kept_off` keep their refusal readers.
- **runs.rs:** `pub fn stops_at(runs: &Runs, n: u32) -> bool` beside `sync_stops`.
- **wasm/route_search.rs:** `reach_from`'s body becomes a walk from given edge end codes, with turning back at bare
  track ends on or off; `reach_from` seeds it from the stops with turning on (gap.rs keeps its call). The end walk
  seeds it with the code of `d.path`'s last entry going on, and of its first entry going back, turning off. Check the
  seed's bit against the walk's own convention (`end_node(st >> 1, 1 - (st & 1))`). No end walk for a closed line.
  `HopMemo` keeps only `hops`, `tram`, `new`, `of`, `get`, `hop` and `tram_for` (for `order_gaps` until T-6024).
- **wasm/standin.rs:** `stand_in_tier_with(line, n, cx: &ComplexesOnce)`; Swap gives 2. `stand_in_tier` (test only)
  passes a fresh one. The `distinct_stops` import goes.
- **net/paths.rs:** `PathTree`, its impl, `path_tree` and `search_hop` go; net.rs:1710's re-export and wasm.rs:20's
  import of it go. platgoal.rs:53's comment drops "`PathTree::path`".
- **perdir.rs:** `way_others` goes (its only reader was `best_slot`).
- **app/src/map/stopMarkers.ts:** `stopTiers` goes; the setter builds the waiting tiers as above. `revAt` goes
  (`tiersFrom` drops it; bulk never sends 4), and the "reverse" words read the hovered tier's station only.
  `guessClick` makes no guess when `hoverTier` says the click is refused (3, 9 or 11). Header comment, `tiersFrom`'s
  doc and `loopAt`'s comment rewritten.
- **Docs:** track-rules.md: a new exception to R36 at E24, "Markers away from the pointer read only the line's stored
  route and the track; a reversal or a refused click shows on hover." (code `wasm/lines.rs` `tiers_in`; check
  `wasm/tests/route_tests.rs` `stop_tiers_follow_the_line_tool`). R36's check column adds runs_tests.rs
  `t5416_group_b_asymmetric_exact_and_stop_tiers`. ui-building.md: the marker paragraph ("The tiers come from the clock
  worker trying each station...", "until the answer lands an estimate...") and the hover paragraph ("falling back to
  `stop_tiers`"; tier 11 now from the hover).

## Readers, from a search
| Thing | Owner | Readers |
|---|---|---|
| `tiers_in` (rewritten) | wasm/lines.rs:895 | lines.rs:835 (`marker_tiers`), :868 (`stop_tiers_with`, goes) |
| `marker_tiers` | lines.rs:829 | app clockQueries.ts:21 <- stopMarkers.ts:436; turn_tests.rs:331, :357, :365, :376 |
| `stop_tiers` | lines.rs:818 | app clockQueries.ts:20 (no asker in app/src); checks/t3021-loopback.mjs:74, t3734-stops-out.mjs:44; derived_route_tests.rs:112; runs_tests.rs:390; oneway_tests.rs:347; slot_parity_tests.rs:102; tests/route_tests.rs:116, :173, :185, :267, :289, :356, :462, :475; turn_tests.rs:66, :288, :330; oneleg_tests.rs:1003; plats_tests.rs:609 |
| `stop_tiers_with` (goes) | lines.rs:862 | lines.rs:824; oneleg_tests.rs:1004, :1008; plats_tests.rs:609; route_tests.rs:463, :467, :475 |
| `click_path` (refusal tier) | lines.rs:412 | app clockQueries.ts:19 <- lineToolAhead.ts:24 -> `hoverTier` <- stopMarkers.ts:1145 (+ `guessClick`); derived_route_tests.rs:143; runs_tests.rs:183; mend_tests.rs:156, :176; perdir_tests.rs:365; scan_tests.rs:87, :93; stand_in_tests.rs:148, :182; stop_edit_tests.rs:341, :467, :485, :487, :491, :528; route_tests.rs:130, :157, :165 |
| "is a stop" test (`stops_at`, new) | runs.rs | lines.rs:403 (`toggle_stop`), :428 (`click_path` adds), :916 (tier 0). App row and marker guesses read plan stops (lineTool.ts:251, :262; stopMarkers.ts:741): guesses only, settled by the worker |
| `reach_from` (body split) | route_search.rs:878 | gap.rs:16; route_search.rs:873 (`reachable_from` <- lines.rs:906) |
| `stand_in_tier_with` / `stand_in_tier` | standin.rs:44, :40 | lines.rs:918; stand_in_tests.rs:117, :147, :181, :207, :238 |
| `HopMemo` (shrinks) | route_search.rs:11 | lines.rs:263 (`order_gaps`, T-6024's); lines.rs:823, :834, :862, :895, standin.rs:41, :44 (go); oneleg_tests.rs:1004-1011, plats_tests.rs:609, route_tests.rs:463-475 (go) |
| `PathTree`, `path_tree`, `search_hop` (go) | net/paths.rs:226, :818, :843 | route_search.rs:48, :50, :65, :68; net.rs:1710; wasm.rs:20; comments platgoal.rs:53, route_tests.rs:469 |
| `way_others` (goes) | perdir.rs:177 | route_search.rs:493 only |
| `stopTiers` estimate, `revAt` (go) | stopMarkers.ts:137, :256 | stopMarkers.ts:417, :119, :125, :440, :455, :1155 |

## Deletes
symbols: best_insert, best_insert_with, best_insert_exact, best_slot, best_slot_among, OpenBase, back_run_memo, StopSearches, STOP_TREE_BUDGET, for_stop_scan, for_stop_scan_budget, try_station, PathTree, path_tree, search_hop, way_others, one_way_blocks_cached, stop_tiers_with, revAt
net lines: <= -350
- route_search.rs: the insert search (`best_insert` through `best_slot_among`), `back_run_memo` (no production
  reader since T-5686), HopMemo's tree cache and candidate scope. paths.rs: `PathTree`. stopMarkers.ts: the estimate.
- Tests: route_tests.rs `stop_tiers_cached_matches_uncached` and oneleg_tests.rs
  `t4045_stop_tiers_memo_matches_uncached_on_oneway_bypass` whole (they test the memo); plats_tests.rs:609's assert.
- What held each up: the per-station insert search (now the stored route); T-4255's tree budget (no hop search per
  refresh); the page's estimate (the worker's answer no longer waits on a search).

## What the player will see
While editing a line's stops, the markers away from the pointer show three kinds: on the route (on it, or past an end
the line can carry on to), joined by track, and not joined, plus stops, ports and the loop markers. "Trains reverse at
X", "Trains can't run on tram track" and "One-way track runs the wrong way" now show only when the pointer is over
that station; the dashed reversal ring and the greyed tram and one-way markers away from the pointer go (her yes).
Markers catch up faster after each click, since no station is searched any more. On entering stop editing the other
stations' markers show up when the worker answers, not an estimate first. A refused click no longer flashes a stop
before its reason. On a line where only the return trains stop at a station (exact lines, and returns that run their own way), a click
on that station, drawn as a stop, now takes it out; before, it added it again. No new strings. Changelog (area lines):
"While editing stops, markers update faster; notes on reversing and one-way track show when you hover a station."

## Edit time
- Per refresh: three walks of the whole track (reach, two ends), each once; `stopped_at` per station the line's path
  passes, each a match along the line's own path, not the world; `stand_in` per station node as today. Nothing runs a
  route search per station any more. No cache skipped, no whole-save work per edit.
- The hover's dry click now also runs over tram and one-way-blocked stations (they were gated as refused); still one
  read per station per edit (T-5875).

## Derived state
None. The page's carry-over of its last answer is the existing `fromWorker`.

## Production files (code)
wasm/lines.rs, wasm/route_search.rs, wasm/standin.rs, runs.rs, net/paths.rs, net.rs, wasm.rs, perdir.rs, platgoal.rs
(comment), app/src/map/stopMarkers.ts. Tests: tests/route_tests.rs, runs_tests.rs, oneway_tests.rs,
slot_parity_tests.rs, oneleg_tests.rs, plats_tests.rs, scan_tests.rs. Docs: track-rules.md, ui-building.md.

## Done command, tests, fixtures, stop rules
- **First, before any production edit:** add a "markers" phase to `edit_scans_real_nyc` (scan_tests.rs): `marker_tiers`
  on line 1 after "stop click" and before "service build", an eighth `BUDGET` row (array length 8). Run
  `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test edit_scans_real_nyc -- --nocapture` and copy master's
  "markers" line (seconds and counts; it may fail on seconds, record it anyway). At the end set the row from the new
  run by the file's own rule and report old and new seconds. **Stop** if the new markers phase is not faster than
  master's in that same tree.
- `agent_cargo.py test` while working (not `--full`: no route or trip moves); `npm run check --prefix trainworld/app`;
  `agent_cargo.py wasm`, then one `play.mjs` run on a new small game: stop editing on a line, one screenshot of the
  markers, the hover tag over a station that reverses. `node trainworld/checks/track-rules.mjs --enforce`;
  `node trainworld/checks/gates.mjs --change delete --deletes trainworld/notes/T-5683-plan.md`; `tools/changelog.py add`.
- **Tests restated** (bulk vs hover):
  - route_tests.rs `stop_tiers_follow_the_line_tool`: bulk wants facing_back 2; its click 4 at `last`; "other" stays
    bulk 3, and its click tier is now 3, not -1. The rest as is, including the lone line (1, 1, 3).
  - route_tests.rs `a_station_past_a_headshunt_reverses_at_the_track_end`: bulk br 1 (one stop: lone rule);
    `click_path(br)` gives (4, x).
  - oneway_tests.rs `t5193_one_way_branch_tier_and_refusal`, slot_parity_tests.rs `t5445_one_way_reach_at_a_slot_station`:
    bulk e is 1 (lone line); `click_path(l, e)[0]` is 11; the refusal asserts hold.
  - runs_tests.rs `t5416_group_b_asymmetric_exact_and_stop_tiers` (T-6006): B stays tier 0; `click_path(l, b)[0]` is -1;
    `toggle_stop(l, b)` returns 0 and B is in neither run.
- **Must hold as they are:** turn_tests.rs `t5794_...` and `t5682_...`; mend_tests.rs:150-180 (NeedCrossovers keeps -1);
  stop_edit_tests.rs `t5685_click_path_is_the_commit` and :460-495; stand_in_tests.rs; derived_route_tests.rs
  `t4036_reads_of_a_line_ending_at_anchor_as_split`. If that last one fails on a station behind the end on the end's
  own piece, mark only the stations past the end's window (`line_windows`) there; don't drop the end walk.
- A shape that doesn't reproduce in 2 runs: stop and report the shape needed.
- **Budget:** "App logic" plus the scan test: typecheck, one game run, no benchmarks. NYC figure diff: none expected.

## Estimate, builder, order
- Similar: T-5686 85 min (+171/-272), T-5875 80 min (+112/-122), T-6023 135 min (launches.jsonl:639, :589, :636;
  landings.jsonl:450, :407, :445). This: about +180/-650 with tests, five tests restated, two deleted, one scan phase,
  one app file, a wasm build and a game run. **About 115 minutes**, Gemini Neon, the usual Opus review. If long, drop
  the T-6006 part first (about 15 min) and file it back.
- **Order:** before T-6024 (both edit lines.rs and route_search.rs; T-6024 then deletes what is left of `HopMemo` and
  `route_memo` with `order_gaps`). Not alongside T-6030 or T-6040 (lines.rs).

VERDICT: simplest
