# T-7007 plan: single track stations turn by the same owner (T-7000 landing 4)

Written against master 59369537e (T-7000 L1 landed as 55a93b94f) by the T-7007 planner, read only (nothing run). Paths
are under `trainworld/sim/src/track/` unless they start with `app/` or `docs/`. Builder **Gemini Neon**. Parent plan:
notes/T-7000-plan.md (L4); its check: notes/T-7000-check.md.

**Goals: none made less true.** No refusal, rollback or undone edit. Lines 4 ("Trains are always drawn on the track
they run on") gets truer: trains stop being drawn on a drawn loop's second side, which is no track, and are drawn on a
real loop's second track where they turn on it.

## What is wrong today (master)
- **Real passing loop** (loops.rs: a short 2-track piece, single track joined to both tracks at the arrival side, no
  scissors): `Network::end_turn` gives an alt only where the finder finds two scissors legs, so a Terminal there gets
  1 place, no SPREADS and no alt row, while capacity (`turn_places`, E7 "all platform tracks at a Terminal") counts 2,
  and passloop_tests.rs `a_terminal_on_a_loop_turns_on_both_tracks` pins that 2. The same holds for any 2-track end
  station fed by single track, the terminus loop of T-6571 included.
- **Drawn loop** (one built track, both platforms on it; a loop that couldn't be laid): `end_turn`'s single-track
  branch, kept "until L4", sets `spreads` at a Terminal but `places` 1 (one EndTurn disagreeing with itself), and
  `terminalBays.ts` `terminalEnds` gives every splitting single-track end two places (`single: true`, kind 1)
  whatever the Terminal flag and whatever the sim says. Capacity counts 1.

## Simplest model and invariant
- **Invariant:** an end turns on two platforms exactly when `EndTurn::alt` is set, and every reader (waiting trains,
  bays, map rows, station picture, Edit stops) reads only that. `alt` is set where the line ends unpicked at a
  Terminal, turns back on the station's 2+-track piece, and the arrival track and its partner are joined on the
  arrival side by scissors or by a branch onto one track.
- **Store once:** `EndTurn` keeps `alt` alone; `places()` (1, or 2 with `alt`) and `spreads()` (`alt` is set) become
  methods, so the self-disagreeing single-track case can't be written again. `EndAlt`'s two leg fields become
  `legs: Option<[(u32, u32); 2]>` (trailing, facing), None where a branch joins the tracks.
- **A branch** is a node end on the throat walk where both tracks' `linked_ends` share one track end. It is found by
  the same walk as the scissors (`crossover_on_side_info`: 450 m `THROAT_MAX_M`, station obstacles, `pair_through_joint`
  steps), so "how far and past what" has one copy.
- **The app stops deciding:** a single-track end in `terminalEnds` has one place like any single-track end
  (null at a dead end, kind 0 through), since the owner never spreads on one track. The 2+-track path already reads
  SPREADS.
- **Why nothing simpler:** keeping the app's split rule keeps the two answers; treating loops as a named case
  (`loops::on_loop`) misses 2-track stubs fed by single track, which are the same shape, and adds a second rule.
- **Track rules: adds 0, removes 0, rewrites 0.** E7 already says what this makes true at a Terminal loop (all
  platform tracks); her pending ask a-2026-12-18-24 rewrites E30 to "... scissors or a branch join them" (28 words),
  and this landing makes its "branch" half true. Only E30's Check column gains the new test name. Goal Track 8: no
  change in count.
- **Order:** land before T-7005 (capacity reads `ends`): T-7005 then keeps `a_terminal_on_a_loop_turns_on_both_tracks`
  at 2 without changing an expected result. If T-7005 lands first, it must leave that test's figure to this landing.

## Places that change
1. **net/xo_room.rs:** the step loop of `Network::crossover_on_side_info` moves into a private generic
   `Network::throat_walk(station, edge, start_s, fwd, slots, at_node)`, `at_node` asked at each node end before
   stepping. `crossover_on_side_info` keeps its signature and answers, calling it with `crossover_at_node_info`.
2. **net/turn_end.rs:**
   - `EndAlt`: `legs` replaces `xo_trail`, `xo_face`; doc says scissors or a branch.
   - `EndTurn`: drop fields `places`, `spreads`; methods `places()`, `spreads()` from `alt`.
   - `Network::throat_branch(&TurnNeed) -> bool` (new, beside `throat_crossover`): `throat_walk` from
     `arrival_start`, `at_node` true where `linked_ends` of `slots[0]` and `slots[1]` at that end share an entry.
   - `Network::end_turn`: a single-track arrival piece gives `alt: None` (the "until L4" Terminal rule goes). On 2+
     tracks the gate stays (Terminal, not set, `turns_back`, departs on the station piece) but the departure may be on
     the arrival track or on `slot_alt` (see the probe); legs = both scissors legs if found, else None if
     `throat_branch`, else no alt.
3. **wasm/crossovers.rs `alt_ends_in`:** Step A stops on "both hosts seen" only when `legs` is set (with a branch it
   runs to where the pair ends, which is the branch); Step C pushes legs only when set.
4. **wasm/runrows.rs `line_run_rows`:** `ends[r].spreads()`.
5. **app/src/map/terminalBays.ts:** in `terminalEnds`, the single-track return becomes `edge.tracks < 2` alone (the
   `splitsAt` test and the split's kind-1 return go; buses on 2+ tracks unchanged); `TerminalEnd.single` goes and
   `assignBays`' pick loses its `!end.single` terms; header and `TerminalEnd` comments say the sim decides.
   **app/src/workers/clockBays.ts `endLook`:** drop the `single` bit.
6. **docs/ui-map.md "Places at a line's end":** the Terminal sentence says both platforms where the sim spreads the
   turn (scissors or a branch); the sentence on single-track split ends' two places goes (one place, as other singles).

## Readers, from a search (owner in bold)
- **`EndTurn::spreads` (owner `Network::end_turn`)**: wasm/runrows.rs:75, :93, then app runRows.ts:17, :33 to
  terminalBays.ts:304; clockPatchLines.ts:101 builds a blank one; tests clockPatchLines.test.ts:136, :268.
- **`EndTurn::places` (same owner)**: service.rs:530 `end_places`, read by service.rs:944 `reach_over`, :1211
  `hand_over`, service/tripkey.rs:103; tests crossover_tests.rs:233, :242, :252, :680, :688, :695; plats_tests.rs:65,
  :83, :143. Set only at service/build.rs:529-541 `rail_line`.
- **`EndAlt` legs (same owner)**: built turn_end.rs:145-147; read crossovers.rs:1306-1307, :1345, :1348, :1376.
- **`LineSvc::ends` via `alt_ends_in` / `terminal_alt_ends`** (pick up branch alts unchanged): polylines.rs:645;
  platpic.rs:538; platforms.rs:311; tests mend_tests.rs:1187, plats_tests.rs:20, crossover_tests.rs.
- **The throat walk (owner `crossover_on_side_info`)**: turn_end.rs:109; xo_room.rs:436 `turn_room`; wasm/turns.rs:491
  `lay_turn`; new `throat_branch`.
- **`TerminalEnd.single` (owner `terminalEnds`)**: terminalBays.ts:236, :303, :417; clockBays.ts:38.
- **Stay as they are:** `splitsAt` (terminalBays.ts:73, :85, stationTool.ts:785: the drawn split itself) and
  `SINGLE_SPLIT_LEAD_M` (terminalBays.ts:47, :71, :77); capacity's `turn_places` (passloop_tests.rs:179, :181; T-7005's).

## Deletes
- `end_turn`'s single-track Terminal rule; `EndTurn.places` and `EndTurn.spreads` as fields; `EndAlt.xo_trail`,
  `EndAlt.xo_face`.
- terminalBays.ts: the split single-track end (kind 1, `single: true`), `TerminalEnd.single`, its `assignBays` terms;
  clockBays.ts's `single` bit; ui-map.md's two-places sentence.

## What the player will see
At a Terminal on a passing loop, or at a two-track end station fed by single track, a line ending there now uses both
platforms: trains are drawn on both, two can stand at once, and the station picture and Edit stops show both as the
line's. Capacity already counted 30 an hour there, so the turning figure doesn't change; trips and waits on such lines
can move a little. Without a Terminal, or with the end platform picked, one platform as before. At a station on single
track whose loop is only drawn (it couldn't be laid), trains ending there stand one at a time on the one real track
instead of swapping between the two drawn sides. One changelog item, area lines, `--fix`.

## Not asked for
- D2 still lays scissors at a Terminal where a branch already joins both platforms, when they fit. Skip them there?
  Not built.
- A drawn-loop station can buy a Terminal that now changes nothing for turning. Say so in its hover? Not built.
- A station whose loop couldn't be laid could say why on its panel. Worth it? Not built.

## Edit time and derived state
- **Edit time ok.** `throat_branch` is one more walk of at most 450 m per Terminal end without both scissors legs,
  only in `rail_line` for lines re-serviced by the edit; no whole-world scan, no skipped cache, no work per preview.
- **Derived state: `LineSvc::ends`**, as L1, now with one stored fact per end (`alt`). Toggling the Terminal, a pick,
  or the loop's tracks touches the line's stop or arrival piece, which already re-services it
  (`world/history.rs` `lines_touched_with`). The test toggles the Terminal. **Stop rule:** if an end doesn't follow
  an edit, stop and report; never a scan over all lines.

## Production files
Prefix `trainworld/sim/src/track/` unless shown.
- `net/xo_room.rs#Network::crossover_on_side_info#Network::throat_walk`
- `net/turn_end.rs#EndAlt#EndTurn#EndTurn::places#EndTurn::spreads#Network::end_turn#Network::throat_branch`
- `wasm/crossovers.rs#alt_ends_in`, `wasm/runrows.rs#TrackApi::line_run_rows`
- `wasm/passloop_tests.rs#t7007_single_track_ends_turn_by_the_owner`
- `trainworld/app/src/map/terminalBays.ts#TerminalEnd#terminalEnds#assignBays`, `trainworld/app/src/workers/clockBays.ts#endLook`
- `trainworld/docs/ui-map.md` ("Places at a line's end"), `trainworld/docs/track-rules.md` (E30 Check column only)
- **Overlap:** T-7006 edits pair_walk.rs `pair_past_junction` and adds a test to crossover_tests.rs; this plan edits
  neither, and both only read `pair_through_joint`. If T-7006's plan edits `crossover_on_side_info` or
  `pair_through_joint`, land one first. T-7005 reads `EndTurn::places()`: launch it after this lands.

## Tests, fixture, done command
- **Probe first (prints, no code change):** in the fixture below after `reload`, print run 0's last and run 1's first
  entry (piece, key) at S2. If run 1 doesn't start on the loop piece (the turn is past the platform), stop and report
  the shape. Departing on the partner is why the gate allows `slot_alt`.
- **`t7007_single_track_ends_turn_by_the_owner`** (passloop_tests.rs). Fixture: `single_run(true, true)`, `drawn_loops`,
  Terminal on S2 and `line` over S0-S2, as `a_terminal_on_a_loop_turns_on_both_tracks`; `reload` lays the real loops.
  Must show: drawn loops: `end_places[0]` 1, SPREADS_0 clear, no `terminal_alt_ends` entry at S2 (fails today on
  SPREADS); real loops: `end_places[0]` 2, SPREADS_0 set, an entry at S2 whose alt track is the loop's other track
  (fails today on all three); Terminal off on the reloaded game: 1, clear, no entry.
- **Stop rules:** t6200, t5462, `t7000_a_terminal_missing_a_leg_turns_on_one_platform`, t6215,
  `t6973_scissors_past_a_fan_turn_on_both_platforms` and `t6973_her_leeds_regent_st_on_both_tracks` pass unchanged;
  if the gate's `slot_alt` departure changes any, drop that part and report. Any finder test in turns_tests.rs or
  crossover_tests.rs that changes after the `throat_walk` move means the move isn't behaviour-free: stop.
- **Expected results that may change** (ask before any other): `end_places` and SPREADS at Terminal ends joined by a
  branch, and at single-track Terminal ends.
- **Done:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`; `agent_cargo.py wasm`; `npm run
  check --prefix trainworld/app`; one game run on her Leeds save
  (`node trainworld/checks/play.mjs start artifacts/trainworld/scratch/t6904/trainsworld-leeds-day-2.save --port <yours>`,
  then `play.mjs do 'wait.final()'`): it loads and calculates trips with no new invariant banner; `play.mjs stop`;
  `node trainworld/checks/gates.mjs --change fix`. Budget row "Trip figures, sim"; NYC figure diff owed (US packs
  offline), the orchestrator's call.

## Estimate
Similar: T-7000 L1 (209+/118-) 34 min from launch to landing, T-6973 45, T-6215 64. About 50 Rust lines, 40 of test,
15 TS lines out, 4 doc lines: **50-70 min**, Neon.

VERDICT: simplest
edit time ok
derived state: LineSvc::ends, one fact per end (alt); places and spreads read from it
visible: Terminal loops and single-fed two-track ends turn on both platforms; drawn-loop ends stand one train on the one track
gaps: tail-merge narrowings (two tracks reaching one through a short single) aren't a branch here; D2's extra scissors where a branch joins is her call
