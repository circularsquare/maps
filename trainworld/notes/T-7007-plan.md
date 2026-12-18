# T-7007 plan: single track stations turn by the same owner (T-7000 landing 4)

**Call made mid-build, 12-18 17:55 (orchestrator, to t7007):** Review findings: C:\Users\anita\projects\maps\artifacts\trainworld\claude-reviews\t7007-code.md (PASS WITH FIXES). Mid-build call on its PLAN CHANGE (finding 2), orchestrator 17: take it. A branch only gives an end its alt when the line itself runs over that shared single track, so an arriving train can really reach the other platform (the only sane reading of goal Track 3 and E30); inside the hit, require (oe, okey) to be on one of the line's paths. Also take the ui-map wording fix and finding 3's pin (every row of the S2 TerminalAlt is on loop_e). Then run your full tests (agent_cargo.py test --full, since this moves where trains turn) and the held saves check (node trainworld/checks/held-saves.mjs), and report. As always: ask before you change a test's expected result, loosen a check or change a rule; fix everything else and carry on.

Rewritten against master a8d3a4965 (T-7006 plan 2 landed as 3d63b269f) by the T-7007 planner, read only (nothing run).
Folds in notes/T-7007-check.md's three fixes. Paths are under `trainworld/sim/src/track/` unless they start with
`trainworld/`. Builder **Gemini Neon**. Parent plan: notes/T-7000-plan.md (L4). Her yes: a-2026-12-18-26 (the
player-visible change, "7007: ok great yes"), a-2026-12-18-24 (E30 with "or a branch").

**Goals: none made less true.** No refusal, rollback or undone edit. Lines 4 ("Trains are always drawn on the track
they run on") gets truer: trains stop being drawn on a drawn loop's second side, which is no track, and are drawn on a
real loop's second track where they turn on it.

## What is wrong today (master)
- **Real passing loop** (loops.rs: a short 2-track piece, single track joined to both tracks at the arrival side, no
  scissors): `Network::end_turn` gives an alt only where `throat_scissors` finds both legs, so a Terminal there gets
  1 place, no SPREADS and no alt row, while capacity (`turn_places`, E7 "all platform tracks at a Terminal") counts 2,
  and passloop_tests.rs `a_terminal_on_a_loop_turns_on_both_tracks` pins that 2. The same holds for any 2-track end
  station fed by single track, T-6571's terminus loop included.
- **Drawn loop** (one built track, both platforms on it; a loop that couldn't be laid): `end_turn`'s single-track
  branch, kept "until L4", sets `spreads` at a Terminal with `places` from `platform_tracks` (one EndTurn stores two
  facts that can disagree with its `alt: None`), and `terminalBays.ts` `terminalEnds` gives every splitting
  single-track end two places (`single: true`, kind 1) whatever the Terminal flag and whatever the sim says.

## Simplest model and invariant
- **Invariant:** an end turns on two platforms exactly when `EndTurn::alt` is set, and every reader (waiting trains,
  bays, map rows, station picture, Edit stops, and T-7005's capacity after it) reads only that. `alt` is set where the
  line ends unpicked at a Terminal, turns back on the station's 2+-track piece, and the arrival track and its partner
  are joined on the arrival side by scissors or by a branch onto one two-way track.
- **Store once:** `EndTurn` keeps `alt` alone; `places()` (2 with `alt`, else 1) and `spreads()` (`alt` is set)
  become methods, so the self-disagreeing single-track case can't be written again. `EndAlt`'s `xo_trail`, `xo_face`
  become `legs: Option<[(u32, u32); 2]>` (trailing, facing), None where a branch joins the tracks. `EndAlt.branch`
  (T-7006) is filled for both: through the farther leg's host, or up to the branch.
- **One walk:** a branch is found by T-7006's `Network::throat_walk` (same 450 m, obstacles, fan pairs, line filter),
  with a new hit test; nothing else walks. `alt_ends_in` Step A already draws from `EndAlt.branch`, so it needs no change.
- **A branch** (check fix 1): at the far end of the walk's last piece, `linked_ends` of `slots[0]` and `slots[1]`
  share an entry whose track is single track running both ways (its compiled `partner` is itself, 05-sim 6). A one-way
  single, or a 4->2 narrow onto one track of a double, is no branch: trains couldn't come back out of both platforms.
- **The app stops deciding:** a single-track end in `terminalEnds` has one place like any single-track end (null at a
  dead end, kind 0 through), since the owner never spreads on one track. The 2+-track path already reads SPREADS.
- **Why nothing simpler:** keeping the app's split rule keeps two answers; treating loops as a named case
  (`loops::on_loop`) misses 2-track stubs fed by single track, which are the same shape, and adds a second rule.
- **Track rules: adds 0, removes 0, rewrites 0 here.** E7 already says what this makes true at a Terminal loop. E30's
  approved rewrite (28 words, "... scissors or a branch join them") is T-7005's (T-7000 L2 rewrites E30); this landing
  makes its "branch" half true and adds its test to E30's Check column. Goal Track 8: no change in count.
- **Order:** T-7005 must land after this one: it makes capacity read `ends`, which on master gives a Terminal loop 1
  place, so landing it first would drop `a_terminal_on_a_loop_turns_on_both_tracks` from 2 to 1 (30/h to 15/h) and
  then need this landing to change it back. T-7026 (the Terminal hover) also reads `alt`, so it shows no "missing
  crossover" at a loop.

## Places that change
1. **net/turn_end.rs:**
   - `EndAlt`: `legs` replaces `xo_trail`, `xo_face`; doc says scissors or a branch, and what `branch` runs through.
   - `EndTurn`: drop fields `places`, `spreads`; methods `places()`, `spreads()` read `alt`.
   - New `Network::throat_branch(need, line)` beside `throat_scissors`: `throat_walk` from `arrival_start`, hit as
     "A branch" above, returning the branch as `AltStep`s (the same `ThroatStep` to `AltStep` mapping as
     `throat_scissors`' first loop; share a small helper if it reads cleaner).
   - `Network::end_turn`: a single-track arrival piece gives `alt: None` (the "until L4" rule goes). On 2+ tracks the
     gate stays (unpicked, Terminal, `turns_back`, departs on the station piece); legs and branch from
     `throat_scissors`, else `legs: None` and the branch from `throat_branch`, else no alt.
   - **Departure track (check fix 2):** today the gate needs the departure on the arrival track. Only if the probe
     shows the loop's run 1 leaving on `slot_alt`, allow that, and only in the branch case; the scissors case keeps
     today's same-track test, so a double-track end that turned past the station can't gain an alt.
   - Module doc names `throat_branch`.
2. **wasm/crossovers.rs `alt_ends_in`:** destructure `legs`; Step C pushes the two legs only when `legs` is set.
3. **wasm/runrows.rs `line_run_rows`:** `ends[r].spreads()`.
4. **trainworld/app/src/map/terminalBays.ts:** in `terminalEnds`, the single-track return becomes `edge.tracks < 2`
   alone (its `l.bus` and `splitsAt` terms and the split's kind-1 return go); `TerminalEnd.single` goes and
   `assignBays`' pick loses its `!end.single` terms; the `TerminalEnd` and `terminalEnds` comments say the sim decides.
   **trainworld/app/src/workers/clockBays.ts `endLook`:** drop the `single` bit (keep the other bits' values).
5. **trainworld/docs/ui-map.md "Places at a line's end":** say both platforms where the sim spreads the turn (scissors
   or a branch at a Terminal); the sentence on single-track split ends' two places goes (one place, as other singles).
6. **trainworld/docs/track-rules.md:** E30 Check column gains the new test.

## Readers, from a search (owner in bold)
- **`EndTurn.spreads` (owner `Network::end_turn`, turn_end.rs:77, set :215-217, :235-237)**: wasm/runrows.rs:75, :93,
  then app runRows.ts:17, :33 to terminalBays.ts:304; clockPatchLines.ts:101 builds a blank one; tests
  clockPatchLines.test.ts:136, :268, repeatTrack.test.ts:7 (app shape only, unchanged).
- **`EndTurn.places` / `places()` (same owner, turn_end.rs:75, :81)**: service.rs:530 `end_places`, read by service.rs:944
  `reach_over`, :1211 `hand_over`, service/tripkey.rs:103; tests crossover_tests.rs:233, :242, :252, :681, :689, :696;
  plats_tests.rs:65, :83, :143. `EndTurn::default()` at service/build.rs:532, :535, :538 (1 place, as today's `max(1)`).
- **`end_turn` (turn_end.rs:202)**: service/build.rs:541 only.
- **`EndAlt` legs (same owner)**: built turn_end.rs:232-233; read crossovers.rs:1306-1307, :1359 (Step C).
- **`EndAlt.branch`**: built turn_end.rs:232-233 (`throat_scissors` turn_end.rs:140); read crossovers.rs:1321 (Step A).
- **`alt_ends_in` / `terminal_alt_ends` (crossovers.rs:1273, :1372)** pick up branch alts unchanged: polylines.rs:787;
  platpic.rs:538; platforms.rs:311; tests mend_tests.rs:1222, plats_tests.rs:20, crossover_tests.rs:170, :180, :231,
  :240, :250, :625, :679, :687, :694, :765.
- **`throat_walk` (owner `Network`, xo_room.rs:346)**: xo_room.rs:435 `crossover_on_side_info` (read by turn_end.rs:134
  and wasm/turns.rs:499), :507 `turn_room`; turn_end.rs:146 `throat_scissors`; new `throat_branch`. Unchanged.
- **`linked_ends` (conns.rs:1330)** and `Track.partner` (compile.rs:72): read only, by the new hit.
- **`TerminalEnd.single` (owner `terminalEnds`)**: terminalBays.ts:236, :303, :417; clockBays.ts:38. `terminalEnds` is
  called from clockMain.ts:670, :671 only.
- **Stay as they are:** `splitsAt` (terminalBays.ts:22, :73, :85; stationTool.ts:785: the drawn split itself),
  `SINGLE_SPLIT_LEAD_M` (terminalBays.ts:17, :71, :77; its :303 use goes), capacity's `turn_places` and `turn_spreads`
  (capacity.rs:624, :628, :726, :733; platforms.rs:133; tests passloop_tests.rs:179, :181, crossover_tests.rs:199,
  tram_tests.rs:176: T-7005's).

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
instead of swapping between the two drawn sides. All approved (a-2026-12-18-26). One changelog item, area lines, `--fix`.

## Not asked for
- D2 still lays scissors at a Terminal where a branch already joins both platforms, when they fit. Skip them there?
  Not built.
- A drawn-loop station can buy a Terminal that now changes nothing for turning. Say so in its hover? Not built.
- A station whose loop couldn't be laid could say why on its panel. Worth it? Not built.

## Edit time and derived state
- **Edit time ok.** `throat_branch` is one more `throat_walk` (at most 450 m, `WALK_LEGS` pieces) per unpicked
  Terminal end without both scissors legs, only in `rail_line` for lines re-serviced by the edit; no whole-world
  scan, no skipped cache, no work per preview.
- **Derived state: `LineSvc::ends`**, as since T-7000 L1, now one stored fact per end (`alt`, with its branch).
  Toggling the Terminal, a pick, or the loop's tracks touches the line's stop or arrival piece, which already
  re-services it (`world/history.rs` `lines_touched_with`). The test toggles the Terminal. **Stop rule:** if an end
  doesn't follow an edit, stop and report; never a scan over all lines.

## Production files
- `trainworld/sim/src/track/net/turn_end.rs#EndAlt#EndTurn#EndTurn::places#EndTurn::spreads#Network::throat_branch#Network::end_turn`
- `trainworld/sim/src/track/wasm/crossovers.rs#alt_ends_in`
- `trainworld/sim/src/track/wasm/runrows.rs#TrackApi::line_run_rows`
- `trainworld/sim/src/track/wasm/passloop_tests.rs#t7007_single_track_ends_turn_by_the_owner`
- `trainworld/app/src/map/terminalBays.ts#TerminalEnd#terminalEnds#assignBays`
- `trainworld/app/src/workers/clockBays.ts#endLook`
- `trainworld/docs/ui-map.md` ("Places at a line's end"), `trainworld/docs/track-rules.md` (E30 Check column only)
- **Overlap:** none with open trees by name (T-7021 crossovers beside a station pair, T-7024/T-7025 drawing); check
  `git status` and taking marks at launch. T-7005 and T-7026 read `alt`: launch them after this lands.

## Tests, fixture, done command
- **Probe first (prints, no code change; check fix 2):** in the fixture below after `reload`, print `carries_on[0]`,
  run 0's last and run 1's first entry (piece, key) at S2, and the loop piece's two keys. If `carries_on[0]` is true
  (the turn is past the platform, so `end_turn` isn't asked) or run 1 doesn't start on the loop piece, stop and report
  the shape. If run 1 leaves on the arrival track, keep the departure gate as master's; if on the other loop track,
  allow `slot_alt` in the branch case only.
- **`t7007_single_track_ends_turn_by_the_owner`** (passloop_tests.rs). Fixture: `single_run(true, true)`,
  `drawn_loops`, Terminal on S2 and `line` over S0-S2, as `a_terminal_on_a_loop_turns_on_both_tracks`; `reload` lays
  the real loops. Must show: drawn loops: `end_places[0]` 1, SPREADS_0 clear, no `terminal_alt_ends` entry at S2
  (fails today on SPREADS); real loops: `end_places[0]` 2, SPREADS_0 set, an entry at S2 whose alt track is the
  loop's other track (fails today on all three); Terminal off on the reloaded game: 1, clear, no entry.
- **Must pass unchanged** (stop rules): `a_terminal_on_a_loop_turns_on_both_tracks`,
  `t6200_a_set_end_keeps_its_platform_at_a_terminal`, `t5462_terminal_overlapping_x_scissors`,
  `t7000_a_terminal_missing_a_leg_turns_on_one_platform`, `t6215_a_terminal_x_takes_the_partner_track`,
  `t6973_scissors_past_a_fan_turn_on_both_platforms`, `t7006_scissors_on_the_outer_tracks_past_a_fan`,
  `t6973_her_leeds_regent_st_on_both_tracks` (ignored, run by name). If the `slot_alt` allowance changes any, drop it
  and report.
- **Expected results that may change** (ask before any other): `end_places` and SPREADS at Terminal ends joined by a
  branch, and at single-track Terminal ends.
- **Done:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`;
  `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6973_her_leeds_regent_st_on_both_tracks --ignored --nocapture`;
  `agent_cargo.py wasm`; `npm run check --prefix trainworld/app`; one game run on her Leeds save (US packs are
  offline): `node trainworld/checks/play.mjs start artifacts/trainworld/scratch/t6904/trainsworld-leeds-day-2.save
  --port <yours>`, then `play.mjs do 'wait.final()'`: it loads and calculates trips with no new invariant banner;
  `play.mjs stop`; `node trainworld/checks/gates.mjs --change fix`. Budget row "Trip figures, sim"; the landing's
  figure diff uses her Leeds save, not NYC (orchestrator's call).

## Estimate
Similar: T-7000 L1 (+209/-118) 34 min launch to landing; T-7006 plan 2 (+246/-104, a test and the Leeds run) 58 min;
T-6973 (+15/-4) 45. About 40 Rust lines in, 25 out, 40 of test, 15 TS lines out, 4 doc lines, a WASM build and one
game run: **45-65 min**, Neon.

VERDICT: simplest
edit time ok
derived state: LineSvc::ends, one fact per end (alt with its branch); places and spreads read from it
visible: Terminal loops and single-fed two-track ends turn on both platforms; drawn-loop ends stand one train on the one track
gaps: tail-merge narrowings (two tracks reaching one through a short single) aren't a branch here; D2's extra scissors where a branch joins is her call
