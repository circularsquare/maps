# T-7000 plan: one owner decides which platforms a turning end uses

**Call made mid-build, 12-18 14:11 (orchestrator, to t7000):** review findings: artifacts/trainworld/claude-reviews/t7000-review.md (FIX - 1, no plan change). Fix it, then run the full suite (agent_cargo.py test --full), gates --change refactor, changelog only if a player would notice, and report. A failing test: fix your own code; ask before changing an expected result, loosening a check or changing a rule.

**Call made mid-build, 12-18 19:30 (orchestrator, to t7005):** Review: C:\Users\anita\projects\maps\artifacts\trainworld\claude-reviews\t7005-code.md (PASS WITH FIXES). Take findings 1, 2 and 4 (4: rewrite the station-upgrades wiki line as plain sentences with no dashes). Call on finding 3's PLAN CHANGE, orchestrator 17: keep the plan; A stays on the station-wide count (it still means 'let the game pick the arrival platform'), and T-7026 covers telling the player when a missing leg stops a Terminal. Reword the line-capacity wiki line so it says what the code does. Then run your full tests (agent_cargo.py test --full, since this moves capacity) and the held saves check, and report. As always: ask before you change a test's expected result, loosen a check or change a rule.

**Call made mid-build, 12-18 19:40 (orchestrator, answering t7005's question 1):** Answer from the orchestrator: fix the three setups as you say (lay the Terminal scissors the way the game does). For the fourth, A: the new result is her approved rule (E30 rewrite, a-2026-12-18-24: 'partway reversal at a terminal: yes E30 fine'), so keep lines 601-617 with the fixed setup and make line 620 assert that partway_limits still reports T at 10 an hour with a Terminal at T, with a message naming E30. Then finish the full suite and held saves and report. Question: "Full test suite ran: 1063 passed, 4 failed. Three failures (a_terminal_stub_pools_over_both_rails, t6542_turn_limits_no_self_tie, shared_track_splits_its_capacity) are bare TrackWorld tests that flipped the TERMINAL flag without laying scissors, so updating their setup to lay Terminal scissors keeps every assert intact. The fourth, a_reversal_limits_its_line_only_when_tighter_than_its_ends (capacity/tests.rs:601-621), also flipped TERMINAL at m and br without scissors, AND its final assert (line 620) explicitly tests the old rule removed by T-7005: set_terminal(&mut w, t, true); assert!(partwa"

Written against master abe7e8859 by p7000, read only (nothing run). Paths are under `trainworld/sim/src/track/` unless
they start with `app/` or `docs/`. Builder **Gemini Neon** for every landing. Her words (12-18, on T-6973's wrong A):
"why do we have two methods for this that can disagree when picking the "A"? should these be unified in a more
general way?" Readers search: `artifacts/trainworld/scratch/p7000/readers.txt`.

## Today's deciders (four, plus one at single-track stations)
1. **Capacity and train bays:** `capacity::turn_spreads` (Terminal flag and end not picked) and `turn_places`. Never
   asks whether scissors exist, so a Terminal whose scissors didn't fit still counts 2 places and draws trains at both bays.
2. **Map, station picture, Edit stops:** `TrackApi::terminal_alt_ends` re-checks `turn_spreads`, then
   `other_platform_slot`, then both scissors legs through the finder, per line per draw.
3. **D2 placement and cleanup:** `turn_need_at` + `throat_crossover` (the same finder and `other_platform_slot`,
   composed a second time from the stored path instead of the service run).
4. **Placement past a fan:** `pair_past_junction`'s fan branch keeps the line's keys (or every other slot), while the
   finder keeps the neighbouring pair (`pair_through_joint`, T-6973 review finding 1).
5. **Single-track stations** (a passing loop, a single-track station's own split): `app/src/map/terminalBays.ts:303`
   draws trains across both sides whatever the Terminal flag; capacity uses `turn_spreads`; the map draws one.

Also: a non-Terminal end on a quad counts 2 places for one line, a 3+-track Terminal every track, a partway
reversal at a Terminal both; the map shows one, two and one.

## Simplest model and invariant
- **Invariant:** a turning end's platforms are decided once, when the line's service is built, and every reader
  (capacity, waiting trains, train bays, map, station picture, Edit stops) reads that one answer.
- **Model:** `Network::end_turn` (new `net/turn_end.rs`) gives `EndTurn`: the arrival platform track, and an alt track
  with its two scissors legs only where the end is at a Terminal, not picked, arrives and leaves on one track of a
  2+-track piece, `other_platform_slot` has a platform, and the finder finds both legs. Else the arrival track alone.
  `rail_line` stores `LineSvc::ends: [EndTurn; 2]`, so the decision lives with the runs it was made from.
- **One finder composition:** `TurnNeed`, `other_platform_slot`, `turn_need_at` (as `Network::turn_need`),
  `arrival_start` and `throat_crossover` move from wasm to `net/turn_end.rs`; `end_turn` and the wasm D2 callers both
  use them, so "which other track, which scissors" has one copy.
- **Why store, not call:** `end_places` is read per departure window and per trip key (service.rs:943, :1210,
  tripkey.rs:103), `terminal_alt_ends` by three readers per draw. Storing gives one answer per build and moves two
  walks per line end out of hot paths. Nothing simpler: a single function still runs in those paths, and keeping
  the Terminal flag rule keeps the disagreement.
- **The station pool stays.** `turn_places` keeps E7's whole-station count (every platform track at a Terminal,
  half elsewhere) for all turns together and for the A button (platforms.rs:133); it loses its `set` argument.
- **Partway reversals stand on their arrival track** (no bay, no alt row draws a second one); see Ask.
- **Track rules: adds 0, removes 0, rewrites 1** (E30, landing 2). The "unless" clause goes (Goal Track 8 counts it).
  E30 new, 28 words: "A turn stands on its arrival platform track, and on its partner too where a line ends unpicked
  at a Terminal and scissors or a branch join them." E7 unchanged. D2 and R80 get Code-column paths only.
- **Goals:** none made less true; no refusal, rollback or undone edit. Serves Track 3 and Lines 4 (trains turn and
  are drawn only where track lets them).

## Landings (about 250-300 min in all, so four)
**L1, T-7000: the owner and the non-capacity readers (Neon 75-95 min).**
1. `net/turn_end.rs` (new): moved `TurnNeed`, `other_platform_slot`, `turn_need`, `arrival_start`,
   `throat_crossover`; new `EndTurn`, `Network::end_turn(station, arrive, depart, set)`. Single-track shapes keep
   today's rule inside `end_turn` (Terminal and unpicked: every platform track) until L4.
2. `service.rs` `LineSvc`: field `ends`; `end_places` reads it (1 where trains carry on). `service/build.rs`
   `rail_line` sets it after `carries_on`, from `d_path_entry` of each run's last and the next run's first entry.
3. `wasm/runrows.rs` `line_run_rows`: SPREADS bits from `ends`. `wasm/crossovers.rs` `terminal_alt_ends`: reads
   `ends` for station, alt track and legs; keeps only the row building (Steps A-C). `wasm/platpic.rs`
   `station_picture`: drop its own Terminal check. `wasm/turns.rs`: callers point at the moved functions.
4. Comments naming `turn_spreads`: `app/src/map/runRows.ts`, `terminalBays.ts`. D2's Code column.

**L2, new task: capacity reads the owner (Neon 60-80 min, after L1).** `capacity.rs` `build_nodes`, `turn_at`: each
turn carries its place set (run ends from `ends`, partway the arrival track); one resource per distinct set smaller
than the pool, sized by the set (today's picked-platform resource is the 1-track case); the 25 s charge where
another line holds a track of the set. `turn_places` loses `set`; `turn_spreads` goes. Docs: E30 row,
`docs/track-and-service.md` turning paragraph, `wiki/read/line-capacity.md` and `station-upgrades.md` Terminal lines.

**L3, new task: placement's fan step (Neon 45-60 min, any time).** `pair_walk.rs` `pair_past_junction`: a plain
joint where the count changes steps with `pair_through_joint`; the line-key keep applies only at a junction (3+
ports). `far_cand`'s `PastJunction(None)` then also crosses split fans (route proposals can move). R80 Code column.

**L4, new task: single-track stations (Neon 60-80 min, after L2).** `end_turn` gives the other single where the
branch on the arrival side reaches it; `terminal_alt_ends` draws its row; `terminalBays.ts:303` reads SPREADS.

## Readers, from a search (owner of each in bold)
- **Spread, `capacity::turn_spreads` (capacity.rs:624)**, becomes `LineSvc::ends`: capacity.rs:630, :733 (L2);
  wasm/runrows.rs:76, read by app/src/map/terminalBays.ts:304 (bays); wasm/crossovers.rs:1352 (L1).
- **Places, `capacity::turn_places` (capacity.rs:628)**: capacity.rs:726 (L2); service.rs:529 `end_places`, read by
  service.rs:943 `reach_over`, :1210 `hand_over`, service/tripkey.rs:103 (L1 reads `ends`); wasm/platforms.rs:133
  `open_end` (pool, unchanged); tests passloop_tests.rs:179, :181, tram_tests.rs:176, crossover_tests.rs:199.
- **`other_platform_slot` (wasm/crossovers.rs:117)**, moves: crossovers.rs:1362; turns.rs:664; turns_tests.rs:590, :597.
- **`turn_need_at` (wasm/turns.rs:656)**, moves: turns.rs:678 `cycle_has_terminal_scissors`, :770 `line_turns`, read by
  crossovers.rs:1453, :1463, turns.rs:782, :784 `ensure_terminal_scissors`, :825 `line_scissors`.
- **`throat_crossover` (wasm/turns.rs:800)**, moves: turns.rs:679, :785, :827; crossover_tests.rs:648.
- **Finder `crossover_on_side_info` (net/xo_room.rs:336)**, unchanged: xo_room.rs:436 `turn_room`; turns.rs:491
  `lay_turn`; turns.rs:802; crossovers.rs:1368, :1371 (move into `end_turn`).
- **`terminal_alt_ends` (wasm/crossovers.rs:1323)**: polylines.rs:630; platpic.rs:538; platforms.rs:311, :1423;
  tests crossover_tests.rs:170, :180, :231, :240, :250, :625; mend_tests.rs:1187; plats_tests.rs:20.
- **`end_platform_set` (runs.rs:254)**: capacity.rs:705; service.rs:529; runrows.rs:76; crossovers.rs:1352. After L2:
  `rail_line` only.
- **Terminal flag read beside these**: platpic.rs:537 (goes, L1); turns.rs:253, :675 and propose.rs:192 (D2 placement and
  room, stay: they ask whether scissors belong, not which platforms are used); crossovers.rs:110 (moves).
- **Fan step `pair_past_junction` (pair_walk.rs:82)** via `Walk::PastJunction`: turns.rs:351, propose.rs:208 (L3).
  **`pair_through_joint` (pair_walk.rs:72)**: xo_room.rs:359, crossovers.rs:1417.

## Deletes
- L1: `TurnNeed`, `other_platform_slot`, `arrival_start` from wasm/crossovers.rs; `turn_need_at` and the body of
  `throat_crossover` from wasm/turns.rs (moved); `terminal_alt_ends`' own gate, partner pick and two finder calls;
  platpic.rs's Terminal check.
- L2: `capacity::turn_spreads`; `turn_places`' `set` argument; `TermUse`'s picked flag.
- L3: `pair_past_junction`'s fan branch and its `fan` local.

## What the player will see
Where a Terminal's scissors are both in place, nothing changes. Where only one leg fit, none fit, or the player
deleted one, trains now wait and are drawn at the arrival platform only, and (L2) that end turns as one platform:
15 trains an hour at 3 minutes, not 30. The map and Edit stops already showed one platform there. A line ending
unpicked at a 4-track station without a Terminal counts one platform (was two); a line ending at a 3- or 4-track
Terminal counts the two its scissors join (was all), while several lines there still share every track. A partway
reversal at a Terminal turns on one platform. L3: a turnback laid past a widening of the track joins the
neighbouring pair of tracks, so the map shows it on both platforms. L4: at a Terminal on a passing loop, the line
is drawn on both loop tracks; without a Terminal its trains stand on one. Changelog per landing, area lines, fix.

## Not asked for
- Draw a partway reversal on both Terminal platforms (alt rows and bays partway), so it keeps two places? Not built.
- Let D2's scissors be laid past a fan or merge when none fit before it (Walk::Throat stepping with `pair_through_joint`)? Not built.
- Say on a Terminal's station panel when its crossovers didn't fit, since it then turns trains on one platform? Not built.

## Edit time and derived state
- **Edit time ok.** `end_turn` runs per line end per service rebuild of affected lines only: two finder walks of at
  most 450 m, the same ones `terminal_alt_ends` runs today per line per draw, now gone from drawing. No whole-world
  scan, no skipped cache.
- **Derived state: `LineSvc::ends`**, built with the runs in `rail_line`, so it is as fresh as the service.
  Adding or deleting a leg splits or rejoins a host piece the arrival track runs on, and the Terminal flag and a
  platform pick touch the line's stop, which already re-service the line (world/impact.rs `affected_lines`). L1's test
  checks the deleted-leg case. **Stop rule:** if the line isn't re-serviced there, add the lines `crossover_users`
  already lists for that crossover to the edit's lines, or stop and report; never a scan over all lines.

## Production files
Prefix `trainworld/sim/src/track/` unless shown.
- L1: `net/turn_end.rs#*`, `net.rs#mod`, `service.rs#LineSvc#end_places`, `service/build.rs#rail_line`,
  `wasm/crossovers.rs#TurnNeed#other_platform_slot#arrival_start#TrackApi::terminal_alt_ends`,
  `wasm/turns.rs#turn_need_at#throat_crossover#line_turns#cycle_has_terminal_scissors`, `wasm/runrows.rs#line_run_rows`,
  `wasm/platpic.rs#station_picture`, `wasm/crossover_tests.rs#t7000_a_terminal_missing_a_leg_turns_on_one_platform`;
  `trainworld/app/src/map/runRows.ts#RunRows`, `trainworld/app/src/map/terminalBays.ts#terminalEnds` (comments);
  `trainworld/docs/track-rules.md` (D2 Code).
- L2: `capacity.rs#turn_spreads#turn_places#turn_at#build_nodes`, the L1 test, `capacity/tests.rs#t7000_quad_end_counts_its_own_platforms`,
  `turn_places` callers in passloop_tests.rs, tram_tests.rs, crossover_tests.rs; `trainworld/docs/track-rules.md` (E30),
  `trainworld/docs/track-and-service.md`, `trainworld/wiki/read/line-capacity.md`, `trainworld/wiki/read/station-upgrades.md`.
- L3: `pair_walk.rs#pair_past_junction`, `wasm/crossover_tests.rs#t7000_placement_past_a_fan_lays_what_the_finder_finds`.

## Tests, fixture, done command
- **L1 `t7000_a_terminal_missing_a_leg_turns_on_one_platform`** (crossover_tests.rs). Fixture: `w_e_line` and the
  setup of `t6200_a_set_end_keeps_its_platform_at_a_terminal` (Terminal on, construct, settle). Delete with
  `delete_edge` the scissors leg the line doesn't run over. Must show, after that edit: no `terminal_alt_ends` row
  for E, `picture_line_platforms` 1, `end_places[0]` 1, SPREADS_0 clear; after undo all back to 2 and set. It fails
  before the change on `end_places` and SPREADS. t6200 and t5462 pass unchanged.
- **L2** adds to that test: E's Terminus occupancy is the 1-place figure after the delete, the 2-place after undo.
  `t7000_quad_end_counts_its_own_platforms` (capacity/tests.rs, a quad scene from `wasm/tests/scenes.rs`): one line
  ending unpicked at a non-Terminal quad station has a 1-place turning resource, the pool stays 2.
- **L3** `t7000_placement_past_a_fan_lays_what_the_finder_finds`: copy `t6973_scissors_past_a_fan_turn_on_both_platforms`'
  fan with no room before the fan; the turnback the game lays for the line is the one `throat_crossover` finds.
  **Stop rule:** if the fixture doesn't lay past the fan within 2 tries, report the shape.
- **Expected results that may change** (ask before changing any other): `end_places` or turning occupancy where a
  Terminal lacks a leg, a non-Terminal end has 3+ tracks, or a Terminal has 3+ tracks; L3 placements past split fans.
- **Done, each landing:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`; `agent_cargo.py wasm`,
  then `node trainworld/checks/boot-smoke.mjs --city nyc`; `npm run check --prefix trainworld/app` (L1, L4); `node
  trainworld/checks/gates.mjs --change fix`. Budget row "Trip figures, sim"; the orchestrator's NYC diff at landing.

## Estimate
Similar: T-6200 (77+/47-) 75 min, T-6542 (90+/82-) 81, T-6215 (58+/61-) 64, T-6973 (15+/4-) 45. L1 about 130 lines,
mostly moved: 75-95 min; L2 about 50 plus docs: 60-80; L3 about 15: 45-60; L4: 60-80.

Ask Anita: a line reversing partway at a Terminal: turn on one platform (this plan; it halves that turn's room), or
draw it on both platforms and keep two (more work)?

VERDICT: simplest
edit time ok
derived state: LineSvc::ends, rebuilt with the line's service (leg-delete case tested)
visible: trains at a Terminal missing a scissors leg wait at one platform and count one; quad and 3+-track Terminal ends count the platforms they use
gaps: single-track stations wait for L4; partway reversals' second platform is her call
