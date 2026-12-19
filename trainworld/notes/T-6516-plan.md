# T-6516 plan: mark the gap an automatic crossover gets around

**Call made mid-build, 12-18 20:38 (orchestrator, to t6516):** Orchestrator: the watch flagged three gap_tests runs without a pass. If this run still doesn't get the game to lay automatic crossovers around the gap, stop tuning the fixture: write in notes/T-6516.md the shape you need (which tracks, ways, stops) and why each try missed, then report. Don't start a fourth fixture variant.

**Call made mid-build, 12-18 21:03 (orchestrator, to t6516):** Diagnosis done (Opus, d6516): read '## Diagnosis' in notes/T-6516.md. Rebuild both gap tests by its recipe: ways set two-way on both sides of the cut, the line built from empty with set_line_with_trains, stops pinned by track key with platform_stop (copying reach_tests.rs t6932_short_crossover_room_refusal_names_stations); drop line(..) and pin_slot. In seoul_joint_marks_crossover_gap compute the expected point before the line is laid (the laid crossover splits xm), which changes how the point is worked out, not the expected answer. Then finish the plan's Done list: agent_cargo.py test (full), wasm, npm run check, the one game run with screenshots and the NYC timing, i18n.mjs, the changelog item, gates.mjs --change feature, and report.

**Call made mid-build, 12-18 21:42 (orchestrator, to t6516):** Opus review findings: artifacts/trainworld/claude-reviews/t6516-review.md (VERDICT FAIL, no plan change). Fix: (1) gap.rs:655, when net.grid.in_box returns None the 'ahead' marks are all dropped on small networks; the plan's call says no full edge scan, so find the cheap way the review suggests that still tests the nearby pieces; (2) gap.rs:606, the platform skip must not block the same-joint test (aside.py order: joint first); (3) test 3 uses the plan's fixture (turns_tests.rs double_line(true, ..)) and also asserts that a crossover exists, so 'no row' is meaningful. Strings stay as they are (crossover is the game's word). Then agent_cargo.py test --full, gates.mjs --change feature, and report.

**Calls before build (orchestrator 19, 12-18 20:15), from notes/T-6516-check.md (PASS WITH FIXES); these override the plan below:**
1. Edit time: in `route_faults`, make `NodeJoins::new` and both `Parts::new` lazy: build them only when a line takes the
   broken/refused path or has an automatic crossover or reversal to walk. A running line with neither allocates nothing.
   No full edge scan when `net.grid.in_box` returns `None`.
2. Missed reader `routeFaults.ts:117`: keep the marked line while the Issues panel is open
   (`refused?.line ?? markedLine.value`). TroubleList and LineInspector already gate on broken.
3. Tests: test 1's two ends are 0 m apart at `M`, so test 2's `add_route` has zero length. Build the gap across `M` (or a
   short gap between two nodes). The game run lays the gap the player's way (stop one track short of the other), since `unjoin` is test-only.

Her answers 12-18 (orchestrator 17): the mark only. "12-14: doesn't have to remove. no more remov auto crossover." No line
panel alert: "other alerts dont show up in line panel. its not necessarily a broken line, we might be misinterpreting something
so we shouldnt show very prominent unsilenceable alerts." No crossover hover: "no auto crossover doesnt need anything hover."
The sketched removal landing and its rule row are dropped.

Landing 2 of `notes/loose-ends-design-2026-12-14.md` (rule B). Written 12-18 by the T-6516 planner, read only (nothing
run), against master 5828e53b7 **with T-6517 as it will land** (tree t6517, uncommitted: `route_faults` reasons 1-3,
`PairGap`, `turn_place`, `REASON` in routeFaults.ts). Starts once T-6517 lands. Sim paths under `trainworld/sim/src/track/`.
Builder **Gemini Neon**.

## Goals: the second half, as asked, makes two less true (goes to Anita first)
Her 12-14 ask: "if the player connects the marked spot we should get rid of the no longer necessary crossover".
Removing the crossover when the player draws track at the spot changes a track the player did not touch:
- Track 1: "A placed track stays exactly where it is unless you edit that track or its own station."
- Track 2: "Laying or deleting a track only affects that track."

**Version that keeps the goals (this plan builds only this):** the mark. After the spot is joined the mark goes, and
the crossover stays (R32: lines the edit did not touch keep their cycle) until the player deletes it, which they can
do today (Track 7: every crossover can be selected and deleted); the line then re-routes over the joined track.
**Version as asked, only on her yes, as its own landing (about 60 min, Opus plan):** `add_route` sketches the drawn
route, then E32's three steps already in the code: `drop_turnback_ops` for the crossovers whose mark the route's
ends close, `relay_broken` (no refuse) for their lines, kept only if every such line `runs_join` and nothing new is
laid (that is D1's test); one batch, one undo, no refund (as any removed built track). Adds 1 row (17 words):
"Track drawn at a line's marked gap removes the automatic crossovers that line no longer needs (D1)."

## Simplest model and invariant
**Invariant: why a line turns aside, and where, is still the one `route_faults` row, worked out from the track as it
is now and never stored; the ring and its hover read that row.** A running line asked as it stands gets rule B:
4. **Gap a crossover gets around:** at each automatic crossover its stored runs cross (`is_auto_turnback`), walk on
   from the crossover along the track it left, in travel direction, and back along the track it returns to, against it.
5. **Gap a reversal gets around:** at each reversal away from its stops (`path_reversals` where `free_turn`), walk on
   straight ahead from where it turns.

The walk follows joined tracks one track at a time (`NodeJoins::pairs`, the partner most straight on), stops at 2 km
or the line's next stop, and tests the loose end it reaches. Skip an end at a platform or within 30 m past one (E14).
Then, nearest first: **same joint**, a free end of another piece at that node facing it (135 degrees or more apart),
2 m or less sideways; else **ahead**, a free end or a track's side of another piece within 50 m, within 20 degrees of
straight ahead (any angle within 4 m), meeting at 45 degrees or less, within half a level. These are the numbers and
order of `artifacts/trainworld/scratch/loose-ends/neartest.py` (`joint`, `ahead`) and `aside.py` (`walk`), which
the design measured on 9 saves; port them, don't retune. The first mark along the stored runs (out, then back) wins.

Why nothing simpler works: the pairs search T-6515/T-6517 use finds nothing on a running line, since every hop
reaches; a mark stored at lay time goes stale as soon as track nearby changes (T-6515's reason); marking every loose
end ahead (design option 3) has no line behind it and the most false alarms. End turnbacks need no exclusion: the
track a turnback leaves is joined on, so the walk finds no loose end (test 3 shows it).

**Track rules: adds 0, removes 0, rewrites 0** (diagnostics; the numbers are gap.rs constants and one docs line).

## Places that change
- **wasm/gap.rs** `route_faults`: a line asked as it stands (`station == u32::MAX`) that is not `line_broken` skips
  the pairs and `turn_place` (they can't fault on a running line; skipping saves a `hop_way` per hop) and gets
  `aside_place`. New `aside_place` (the per-crossover and per-reversal loop above, one `NodeJoins` per query as now),
  `walk_on` (the 2 km walk), `lined_up` (same joint, then ahead, via `net.grid.in_box` around the end). Row: reason 4
  or 5, `from`/`to` the stops either side, a = the loose end, b = the point it lines up with, `metres` between them
  (`k_at`), as a gap row. Doc comment lists reasons 1-5. Constants `ASIDE_WALK_M`, `JOINT_SIDE_M`, `AHEAD_M`,
  `CONE_DEG`, `MEET_DEG`, `LEVEL_GAP`, `PLATFORM_PAST_M` with one-line whys.
- **app/src/game/routeFaults.ts** `REASON` gains 4 and 5; `startRouteFaults` asks for the marked line whatever its
  status (today: only refused or broken). The Issues batch stays broken lines only.
- **app/src/map/routeMarks.ts** `RouteMarks::hoverAt`: reasons 4 and 5 give the gap's text plus a second line.
  `draw` unchanged: two rings and a dotted line, or one ring when the ends are close.
- **LineInspector.tsx and TroubleList.tsx: no change.** They read a row only for a broken line (readers below).
- **Docs:** `docs/ui-building.md` "The gap": one bullet for rule B with its numbers; `docs/code-map.md` gap.rs line.

## Readers, from a search (owner after in bold)
| What | Read at | Owner after |
|---|---|---|
| `route_faults` | clockQueries.ts:45; edit_fuzz.rs:373; gap_tests.rs:44 | **gap.rs** |
| marked-line status test | routeFaults.ts:121, :123 (t6517) | **routeFaults.ts** `startRouteFaults` |
| `REASON` | routeFaults.ts:59, :60; routeMarks.ts:5; TroubleList.tsx:19, :78 (t6517) | **routeFaults.ts** |
| `routeFaults` rows, broken only | LineInspector.tsx:869; TroubleList.tsx:76, :161 (t6517) | unchanged |
| `hoverAt` | main.ts:534, :788; trackHover.ts:457 | **routeMarks.ts** |
| `is_auto_turnback` | crossovers.rs:904, :907; lines.rs:746; saves.rs:442 | crossovers.rs, + gap.rs read |
| `free_turn`, `path_reversals` | compile.rs:1237; validate.rs:684, :730; runs.rs:156 | unchanged, + gap.rs read |
| `net.grid.in_box` | net/edit.rs:746; spread/lanes.rs:26, :107, :304; spread.rs:1368 | net, + gap.rs read |
| `NodeJoins` | gap.rs only | gap.rs |

## Deletes
None. (The `status === "broken"` test on the marked line goes; the Issues batch keeps its own.)

## What the player will see
Select a working train or tram line, or edit its stops, that crosses to another track because the track it was on
stops short of track it lines up with (gloomilktea's Seoul joint): a red ring at the loose end (two rings and a dotted
line when the ends are apart), with the gap's hover, "These tracks don't connect" or "No track here for {distance}",
and a second line, "Trains use a crossover to get around this". A line that runs to a loose end and reverses the long
way around gets the same mark with "Trains reverse to get around this". It stays while the player draws the missing
track, goes once the spot is joined, and a click dismisses it, as for gaps. The crossover is still built and charged
as today, and stays after the join. One raw changelog item, area lines.

Strings, for her at landing:
- new `routeFault.byCrossover`: "{vehicle, select, tram {Trams use a crossover to get around this} other {Trains use a crossover to get around this}}"
- new `routeFault.byReversal`: "{vehicle, select, tram {Trams reverse to get around this} other {Trains reverse to get around this}}"
- reused `routeFault.disconnected`, `routeFault.missing` (first line)

## Not asked for
- Say it in the line panel too, under the line's stats: "Trains use a crossover to get around a gap near {station}",
  with the locate button the broken alert has? Not built.
- In the version that keeps the goals: once the spot is joined, give the crossover's hover "{line} no longer needs
  this crossover" so the player knows it can go? Not built.
- Her 12-14 "this can happen in general ... like if someone puts a manual crossover that makes an auto one obsolete":
  only with the removal version, and its own task. Not built.

## Edit time
ok. Nothing in an edit, preview or hover. `route_faults` now runs for the marked line on each world version while a
line is marked (today: only if broken). For a running line that is the stored runs once, one walk of at most 2 km per
automatic crossover or reversal (usually none), and a grid box of about 100 m per loose end found; no pairs search.
**Stop rule:** in the game run, with a NYC line selected, time `routeFaults` and `markerTiers` in the worker; if
`routeFaults` is the slower, stop and report both.

## Derived state
None. The row is asked again per world version, as T-6515.

## Production files
- `trainworld/sim/src/track/wasm/gap.rs#route_faults#aside_place#walk_on#lined_up`
- `trainworld/sim/src/track/wasm/gap_tests.rs#*`
- `trainworld/app/src/game/routeFaults.ts#REASON#startRouteFaults`, `trainworld/app/src/map/routeMarks.ts#RouteMarks::hoverAt`
- `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json` (other languages as `docs/localization.md` says)
- `trainworld/docs/ui-building.md`, `trainworld/docs/code-map.md`, `trainworld/changelog/next.json`
- **Overlap:** T-6517 owns the same gap.rs and routeMarks.ts functions: launch only after it lands.

## Tests, fixtures, done command
New tests in `gap_tests.rs` (its `faults` helper; `api_bare` has automatic crossovers on), each failing on master:
1. **Seoul shape:** `scenes::chain_with_tracks(api, [2; 4], None)`, track 1's join at M cleared on both pieces (as
   `lanes_tests.rs` `unjoin` clears ends, one slot), a line W to E with both stops set on track 1, so the game lays
   crossovers around M. One row, reason 4, a and b within 2 m of M's track 1 ends (master: none).
2. **Joined:** draw the missing join at M (`add_route` between the two ends): no row, and the crossovers are still
   there (`is_auto_turnback`), the goal-keeping version.
3. **No false mark:** `turns_tests.rs`' `double_line(true, ..)` (an ordinary end turnback): no row.
4. **Reversal:** a line that turns back by a stub move past a branch (a `stubturn_tests.rs` scene) with another
   piece's free end lined up 30 m beyond the stub end: reason 5 at the stub end; the same scene with no end ahead: no row.
5. **Broken lines unchanged:** T-6515's and T-6517's gap_tests keep their answers. **Stop rule:** any of them changes
   means the running-line branch reached a broken line: stop.

Done:
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `npm run check --prefix trainworld/app`
- One game run, a save made on the current build (`play.mjs start`, own port): lay test 1's shape, select the line,
  hover the ring (screenshot), draw the join, the mark goes (screenshot); the NYC timing above. `play.mjs stop`.
- `node trainworld/checks/i18n.mjs`, then `node trainworld/checks/gates.mjs --change feature`
- Budget row "App logic" plus Rust tests; no benchmarks.

## Estimate
Similar: T-6515 (gap.rs and the ring, 844+/286-, Astra), T-6122 (a new reason through the app, 96+/100-) 67 min. About
130 Rust lines (a port of `walk`, `joint`, `ahead`), 120 of test, 20 TS, 2 keys: **70-85 min**, Neon. The task's 60
predates the T-6517 branch and the reversal walk.

VERDICT: simplest
