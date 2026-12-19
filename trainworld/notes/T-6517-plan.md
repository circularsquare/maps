# T-6517 plan: a line that can't turn back names the place

**Call made mid-build, 12-18 18:27 (orchestrator, to t6517):** Design round done: trainworld/notes/T-6517-plan.md now has a 'Design round 12-18' note at its top (re-check notes/T-6517-check2.md: PASS). The stored path is not at fault; the plan's gate was. Reason 3 applies to an open broken line with no dead entry and a step line_gap finds, without reading check_line's issue kind; turn_place uses invariants.rs dead_step (made pub(crate)) in place of your copied edge_ok loop; test 3 asserts tier 11 from click_path as you said; test 5 drops the check_line kind and has a stop rule (a dead entry after the edit means a cut missed carry_lines: stop and report which op); checks/track-rules.mjs UNKEYED gains gap_tests. Build that, then run the plan's done list (full Rust tests, wasm, typecheck, the Leeds game run, gates.mjs) and report. As always: ask before you change a test's expected result beyond what the plan now says, loosen a check or change a rule.

**Call made mid-build, 12-18 18:54 (orchestrator, to t6517):** Review: C:\Users\anita\projects\maps\artifacts\trainworld\claude-reviews\t6517-code.md (PASS WITH FIXES). Mid-build call on its PLAN CHANGE (finding 1), orchestrator 17: take it. The plan already says route_faults never reads past a dead entry; an entry on a live piece whose track is gone or runs against it is dead too. In turn_place also return None when any path or back entry has entry_track(p).is_none(), and add the test it names (a broken line with a live-piece, dead-track entry gets no reason-3 row). Take the review's other findings. Text pass: C:\Users\anita\projects\maps\artifacts\trainworld\gemini\t6517-text.md: use its final strings exactly (tram select on routeFault.noTurnNear, routeFault.noTurn and lineInspector.brokenNoTurn; brokenNoTurn drops 'Add a crossover near the end station.' and its period). Then run the full Rust tests, wasm, typecheck, i18n check and gates, and report with the final strings old -> new.

**Call made mid-build, 12-18 19:29 (orchestrator, to t6517):** Landing refused: 'New track tests no rule row names' for the eight new gap_tests (one_way_marks_against_track and seven more). The plan's design round said to add gap_tests to UNKEYED in trainworld/checks/track-rules.mjs, since these tests check where a fault is reported and prove no track rule; that edit is missing from your tree. Make it (UNKEYED only, no docs/track-rules.md change), run node trainworld/checks/track-rules.mjs and gates.mjs --change fix, and report. Your tree was rebased onto master; nothing else to change.

**Design round 12-18 (planner, read only, after t6517 stopped on E1):** the stored path is not at fault, so no new task.
Every op that cuts a piece under a line carries the line's path and return through `carry_lines` (`Op::Split`, station
cuts, joins, blueprint plans and unplans, removal's uncut), and `Op::Split` keeps the host's id for its first half, so a
split cannot leave an entry on a dead piece even if a rename were missed. A broken line keeping entries on track that was
*removed* is the existing model (reroute.rs `check`, T-859; I1 checks only running lines). What t6517 saw is the gate:
`check_run` tests `path_runs` before `check_line` reaches `line_gap`, and Sikora's stored reversal between the platform
and the crossover is a step the new branch takes away (`steps_on_at`: the stub or turn move is gone once the branch is on
that stretch), so the same broken step comes back as `LinePath`. Changed here: reason 3 no longer asks which issue
`check_line` names (item 3, gap.rs, test 5); one dead-piece check, I1's `dead_step`, shared instead of copied; test 3
reads tier 11 from `click_path`; the gap tests are exempt from the track-rule naming gate (they prove no track rule).

**Call made mid-build, 12-18 18:10 (orchestrator, to t6517):** From the orchestrator: the same two gap_tests (sikora_branch_between_platform_and_crossover_marks_turn_place, t6139_one_way_single_refusal_marks_track) failed twice. Before another run, read each failing assertion against the plan (notes/T-6517-plan.md: first named fault along the stops wins; gap, then one-way, then can't turn back) and say in your Before rerun section which is right, the test or the code. If the test's expected place or reason is what changed, stop and report it with your reading (that's an expected result: ask, don't change it). If the next run still fails the same two, stop and report rather than retry.

Landing 3 of `notes/loose-ends-design-2026-12-14.md` (table C), with T-6139 taken in. Written against master 626b70e34 by the
T-6517 planner, read only (nothing run). Sim paths are under `trainworld/sim/src/track/`. Builder **Gemini Neon**.
**Goals: none made less true.** No refusal, rollback or undone edit is added; nothing about what track does changes.

## What is wrong today
- **Sikora's line (E1):** a single joined between the platform and the turnback crossover stops the line (`check_line`
  says `NoWayBack`), and the alert says "Add a crossover near the end station" beside a crossover that is there.
- **One-way track:** the app guesses "goes the other way" from the stored path (`game/oneWay.ts` `brokenReason`), a
  second judge of "why is this line broken" that names no place. **T-6139:** a stop on a one-way single is refused "No
  track joins these stations with this stop inserted." (T-5919, 12-11).
- **One name, two meanings:** `NoWayBack` from `no_route` is one-way track on the way back; from `check_line` the
  cycle can't close. The app reads both as "can't turn back".

## Simplest model and invariant
**Invariant: why a line's route fails, and where, is one sim answer (`route_faults`), worked out from the track as it
is now and never stored; the map ring, the line alert and the Issues list all read that row.** The first named fault
along the stops (out, then back) wins:
1. **Gap** (T-6515, unchanged): a neighbouring pair with no joined track.
2. **One-way** (new): the pair is joined but a train only gets through against a track's way. Place: the middle of the
   first such track on the way with the fewest of them.
3. **Can't turn back** (new): an open line (not a closed loop) that is broken, every pair reaches, no stored entry names
   a dead piece (`dead_step`), and `line_gap` finds a step of the stored cycle no train takes. Place: the end node of
   the entry before that step (I1's own rule). Which issue `check_line` names doesn't matter: its `LinePath` from
   `path_runs` and its `NoWayBack` from `line_gap` are the same broken step, found in a different order. For Sikora's
   shape that is the branch or the end station; for a line with no stored way back, the end of its way out.

**One search for reach, with and without ways.** `hop_reaches(.., ways)` runs twice per blocked hop today.
`hop_way(a, b, tram, end_xo)` is one search where a step with the way costs 0 and a step only allowed ignoring ways
costs 1 (entering a track against its way, the `rev_one_way` reversal, the `unusable` link): it answers "not
joined", "reaches", or "reaches only against", with the first cost-1 track on the cheapest way. `first_blocked`
(so `no_route`, so every refusal notice) and `route_faults` read the same search, so the notice and the ring agree.

Why nothing simpler works: keeping `brokenReason` keeps two judges and sees no refused stop; a plain search ignoring
ways rings by fewest steps, possibly a track the player needn't touch; an E1 detector in `stub_walk` is a second rule
for where a turn fails, which `line_gap` already answers (it is what breaks the line); a reason stored on the line row
goes stale as nearby track changes (T-6515's reason).

**Track rules: adds 0, removes 0, rewrites 0.** Diagnostics only; no rule about what track does changes. Goal Track 8: no change.

## Split
- **This landing (T-6517):** reasons 2 and 3, the shared search, T-6139, the app reading the reasons.
- **New task, after this:** her 12-14 E2 answer, "offer both": one offer on the alert lays the crossover and sets the
  stretch both ways. Line track-rework; Goal "A line that needs a crossover and two-way track to get back gets one
  offer for both"; its own plan (one edit, one undo, a button), about 60 min. Until then E2 shows as reason 2.
- **No storage task (design round 12-18):** splits already rewrite stored paths (`carry_lines`), so E1 stays reason 3
  in this landing. Test 5's dead-entry stop rule is what would open one.

## Places that change
- **wasm/lines.rs:** `hop_reaches` becomes `hop_way` (0-1 search, parents kept per state as `seen` and `from_cut` are,
  so the first cost-1 track is read back from the target); `HopWay` its answer. `track_steps`' visit gets whether the
  step is allowed with ways on. `first_blocked` calls `hop_way` once per hop; same answers as today.
- **wasm/gap.rs:** `pair_gap` returns joined, gap, or unnamed (no shared part, tram only, missing crossover), so the
  hop search runs only on joined pairs. `route_faults`: per pair, gap, else `hop_way` (`end_xo` as `first_blocked`:
  open line, first pair of a run, turnbacks on); a "reaches only against" answer is reason 2, `from`/`to` the hop's
  stops, a = b at that track's middle (`rail(..).point`). With no row from the pairs, an open line asked as it stands
  that is broken (`line_broken`) gets reason 3 at `line_gap`'s place (new `turn_place`), `from` = `to` = its stop
  nearest the place, metres 0; none when `dead_step` finds a dead entry or `line_gap` finds no step. The doc comment
  lists reasons 1-3.
- **invariants.rs:** `dead_step` becomes `pub(crate)`, so `turn_place` reads I1's dead-piece check instead of a copy.
- **checks/track-rules.mjs** `UNKEYED`: `gap_tests` joins the exempt `wasm/` names. Its tests prove where a fault is
  reported, no track rule, so no row's Check cell can name them (the gate refused the six new ones).
- **app/src/game/routeFaults.ts:** `faultText` picks the alert by reason (1 as now, 2, 3); `REASON` names for 1-3.
- **app/src/map/routeMarks.ts** `hoverAt`: reason 2 reuses `stopMarkers.wrongWay`, reason 3 the new ring text.
- **app/src/ui/inspector/LineInspector.tsx:** with no row, the alert reads `st.issue` alone: `NoLapBack` its own text
  (the LoopDirection row now shows whenever the issue is `NoLapBack`, row or not), `NoWayBack` the shortened turn text,
  else "No route between these stops". **ui/TroubleList.tsx:** the same choice, reusing the LineInspector keys; the
  "Try:" line only for a gap or no-route text.
- **app/src/game/oneWay.ts:** `brokenReason` and `BrokenReason` go.
- **checks/t5419-tallinn-invariants.mjs** `reason` probe: asks `routeFaults` for the line, passes unless it names a gap
  (today: unless `brokenReason` says track gone). Same claim.
- **Docs:** `docs/ui-building.md` (a bullet after "The gap": reasons 2 and 3, one sentence each), `docs/ui-inspectors.md`
  (the broken alert lines), `docs/ui-panels.md` (Issues click: "with a marked place"), `docs/code-map.md` (`gap.rs`).

## Readers, from a search (owner after in bold)
| What | Read at | Owner after |
|---|---|---|
| `hop_reaches` | lines.rs:1270, :1271; trackrec_tests.rs:50, :53, :54 | **`hop_way`** |
| `first_blocked` | lines.rs:1249, :1254 | unchanged, one search |
| `track_steps` | lines.rs:1398 | `hop_way` only |
| `pair_gap` (gap.rs) | gap.rs:490 | **`route_faults`** |
| `route_faults` | clockQueries.ts:45; edit_fuzz.rs:373; gap_tests.rs:44 | gap.rs |
| `line_gap` (read only) | validate.rs:615; turns.rs:803; load.rs:80; invariants.rs:204; mend_tests.rs:358 | unchanged, + gap.rs `turn_place` |
| `dead_step` | invariants.rs:198 (`line_breaks`) | invariants.rs, + gap.rs `turn_place` |
| `UNKEYED` | track-rules.mjs:170 (`unnamedNewTests`) | track-rules.mjs |
| `NoWayBack` made | validate.rs:598, :616 (cycle); lines.rs:1255 (one-way way back) | unchanged; the row tells them apart |
| `faultText` | TroubleList.tsx:87; LineInspector.tsx:891 | **routeFaults.ts** |
| ring hover | routeMarks.ts:56 | routeMarks.ts |
| `brokenReason` | TroubleList.tsx:86; LineInspector.tsx:879; t5419-tallinn-invariants.mjs:86 | gone |
| `BROKEN_TIP` / `BROKEN_TEXT` | TroubleList.tsx:34-39; LineInspector.tsx:30-35 | **LineInspector's keys** |
| `stopMarkers.wrongWay` | stopMarkers.ts:529, :1189 | + routeMarks.ts |

## Deletes
- lines.rs: `hop_reaches`, and `first_blocked`'s second search.
- oneWay.ts: `brokenReason`, `BrokenReason` (and `edgesById`'s import if nothing else reads it).
- TroubleList.tsx: `BROKEN_TIP`. LineInspector.tsx: `BROKEN_TEXT`'s `trackGone` and `otherWay`.
- Keys: `lineInspector.broken`, `lineInspector.brokenOtherWay`, `troubleList.broken`, `troubleList.brokenOtherWay`,
  `troubleList.brokenNoRoute`, `troubleList.brokenNoTurn`, `troubleList.brokenNoLap` (en.json, context.json; other
  languages as `docs/localization.md` says, or listed in the report if no tool removes them).

## What the player will see
A line stopped by one-way track now says "One-way track runs the wrong way near {station}" in its panel and the Issues
list, and the map rings the track that runs the wrong way (one red ring, the gap mark's look), with "Show on the map"
and click to dismiss as for gaps. A line that can't turn back, like Sikora's after a branch was drawn between the
platform and the crossover, says "Trains can't turn back near {station}" and rings the place its turn fails.
Clicking a stop on one-way track that can't be served now names one-way track and rings it, where it said "No track
joins these stations". A line stopped for no reason the game can name says "No route between these stops", or the
turn text without "Add a crossover near the end station". One raw changelog item, area lines, `--fix`.

Strings, for her at landing (old -> new):
- new `routeFault.wrongWayNear`: "One-way track runs the wrong way near {station}" (alert, Issues hover)
- new `routeFault.noTurnNear`: "Trains can't turn back near {station}" (alert, Issues hover)
- new `routeFault.noTurn`: "Trains can't turn back here" (ring hover). The design's "past this branch" would need a
  rule that knows it is a branch; the ring sits on the branch when that is the place.
- reused `stopMarkers.wrongWay`: "One-way track runs the wrong way" (ring hover)
- `lineInspector.brokenNoTurn`: "Trains can't turn back at the end of this line. Add a crossover near the end
  station." -> "Trains can't turn back at the end of this line" (no row only; her 12-10: say what is in the way, not what to do)
- removed: "Track this line ran on is gone", "Track this line runs on goes the other way"; the Issues list's copies
  of the line panel's texts (same English, one set now)

## Not asked for
- Ring the other table C rows too (where tram track starts for a train line; the station whose set platform is gone)? Not built; I'd file a small task.
- Let a refused stop click's notice read the same row, so the notice and the ring can't disagree and the Seoul mislabel (`first_blocked` from the first stop only) goes? Not built.
- Tram lines read "Trains can't turn back", as today's alert does. Say "Trams" there? Not built.

## Edit time
ok. Nothing runs inside an edit, a preview or a hover. `route_faults` runs on the same asks as T-6515 (the marked line
if broken or refused, every broken line while Issues is open). It adds one `hop_way` per joined pair until the first
named fault, and one `check_line` and `line_gap` per line with no row. `first_blocked` does one search per hop where it did two.
**Stop rule:** in the game run, Issues open on Leeds with one line stopped by one-way track, time `routeFaults` and
`markerTiers` in the worker; if `routeFaults` is the slower, stop and report both.

## Derived state
None. Search states live for one call; the app keeps the last answer and asks again per world version, as T-6515.

## Production files
- `trainworld/sim/src/track/wasm/lines.rs#hop_way#HopWay#hop_reaches#first_blocked#track_steps`
- `trainworld/sim/src/track/wasm/gap.rs#pair_gap#route_faults#turn_place`, `trainworld/sim/src/track/invariants.rs#dead_step`
- `trainworld/checks/track-rules.mjs#UNKEYED` (design round: one name added to the exempt list)
- `trainworld/sim/src/track/wasm/gap_tests.rs#*`, `trainworld/sim/src/track/wasm/trackrec_tests.rs#t4031_a_loose_track_end_connects_nothing_across_its_node_and_keeps_through_save_and_undo`,
  `trainworld/sim/src/track/wasm/mend_tests.rs#open_balloon` (made `pub(crate)`)
- `trainworld/app/src/game/routeFaults.ts#faultText#RouteFault`, `trainworld/app/src/map/routeMarks.ts#RouteMarks::hoverAt`,
  `trainworld/app/src/ui/inspector/LineInspector.tsx#BROKEN_TEXT#LineInspector`, `trainworld/app/src/ui/TroubleList.tsx#BROKEN_TIP#itemsOf`,
  `trainworld/app/src/game/oneWay.ts#brokenReason#BrokenReason`, `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`
- `trainworld/app/src/map/stopMarkers.ts#activate` (check fix 1: a refused one-way stop click calls `refusedAt` as the "cut" branch does, so the ring is drawn)
- `trainworld/checks/t5419-tallinn-invariants.mjs` (check fix 2: its `why === 'noRoute'` assert matches the new `reason` probe; update both together)
- `trainworld/docs/ui-building.md`, `trainworld/docs/ui-inspectors.md`, `trainworld/docs/ui-panels.md`, `trainworld/docs/code-map.md`, `trainworld/changelog/next.json`
- **Overlap:** T-7005 (T-7000 L2: capacity.rs, track-and-service.md, wiki) and T-7007 (xo_room.rs, turn_end.rs,
  crossovers.rs `alt_ends_in`, runrows.rs, terminalBays.ts, clockBays.ts, ui-map.md) share no function or file with
  this plan; any order. T-6516 also edits gap.rs `route_faults` and routeMarks.ts: land one before launching the other.

## Tests, fixtures, done command
New tests in `gap_tests.rs` (its `route`, `station`, `line`, `faults` helpers), each failing on master as noted:
1. **One-way:** `scenes::straight(2, ..)` with three stations and a line; `set_tracks_way` turns the line's outward
   track on the middle piece against it. One row, reason 2, ring on that piece, `from`/`to` the hop's stops (master: none).
2. **Fewest:** a second way around, two pieces against the line, beside one piece against it: the ring is on the
   one-piece way.
3. **T-6139:** three stations on one single (`crate::track::tests` `single`), `set_edge_oneway`, a line at the first,
   add the second: refused `OneWayReach` or `NoWayBack`, `click_path` for that stop gives tier 11 (the bulk
   `marker_tiers` checks plain reach only and says 1, as on master: not asserted), and `route_faults` for the refused
   stop gives reason 2. **Stop rule:** if master's refusal there comes from outside `no_route`, `first_blocked` or `hop_way`, stop and report where.
4. **Balloon:** `open_balloon()` (mend_tests): reason 3, at the balloon's first stop (master: none).
5. **Sikora (E1):** `double_line(true, 0)` as in turns_tests.rs; draw a single joining the double between E's platform
   and the line's turnback crossover (t6517's run-3 setup: the arrival-side crossover, the branch on the track the
   train reverses along). The line is broken (`check_line` may say `LinePath` or `NoWayBack`: not asserted); the row
   is reason 3 and lies between E's node and the crossover's far end. **Stop rules:** if the line still runs, E1 is
   gone on master: keep test 4 only and report the shape. If `dead_step` finds a stored entry on a dead piece after
   the edit, a cut missed `carry_lines` after all: stop and report which op left it (that is a storage fault and its
   own task, not something `route_faults` reads past).
6. **Order:** a line with a one-way hop first and a gap later gets the one-way row.
7. Existing: T-6515's gap test and t4031's three reach asserts keep their answers. **Stop rule:** any refusal-kind or
   tier test that changes (t5193, t5445, t6024's, lane_preview_tests.rs:539) means `hop_way` is not the same reach: stop.

Done:
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (no route or capacity change, so not `--full`)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `npm run check --prefix trainworld/app`
- One game run on her Leeds save (US packs offline): `node trainworld/checks/play.mjs start
  artifacts/trainworld/scratch/t6904/trainsworld-leeds-day-2.save --port <yours>`; set a stretch under a running
  line one way against it (yes to the stopping question); Issues hover and click; ring hover; screenshot; undo. Then
  Sikora's shape at a line end if one fits; screenshot. The two timings. `play.mjs stop`.
- `node trainworld/checks/i18n.mjs`, then `node trainworld/checks/gates.mjs --change feature`
- Budget row "App logic" plus Rust tests; no benchmarks.

## Estimate
Similar: T-6024 (`hop_reaches`, `first_blocked`, 220+/92-) 82 min from launch to landing; T-6122 (a new broken
reason through the app, 96+/100-) 67. About 90 Rust lines, 130 of test, 40 TS lines net, 7 keys out and 3 in:
**80-90 min**, Neon. If it runs past 90, a second run in the same tree for the app part (the row is the seam), as T-6515.
After the design round: t6517 resumed in its tree, about 35-45 min (`turn_place`'s gate and `dead_step`, about 10
lines; tests 3 and 5; the exempt name; then the done list, which it has not run yet: cargo, wasm, typecheck, Leeds run).

VERDICT: simplest
