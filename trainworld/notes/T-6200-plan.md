# T-6200 plan: a line ending at a Terminal keeps its picked platform

Written 12-11 against master 491a62ee5, read only, nothing run. From notes/line61-tallinn-diagnosis.md (her Tallinn line 61,
exact, Terminal at 1128 Vana-Tartu mnt). Paths are under `trainworld/sim/src/track/` unless they start with `app/` or `docs/`.
Rules: track-rules.md precedence 1 (a picked platform is a player act), "What the player set stays", D2, E7; new row E30.
Revised 12-11 after Neon's check (notes/T-6200-check.md, pass with two fixes, both folded in: E30's kind, and run 1's end
on a line whose stored run 1 is empty). Anita 12-11 on exact lines: "yeah i guess on exact lines a terminal can stop
doubling. hopefully we can get the more general terminal implementation out in 0.5.1 or something" (T-5456).

## Simplest model and invariant
- **Invariant (E30, exception to R28 beside E7):** a train turning back at a stop whose platform the player set turns on that platform alone, Terminal or
  not. A Terminal spreads a turn over every platform track only where the platform was left to the game. The Terminal still
  lays its scissors (D2 unchanged).
- **One answer, in capacity.rs (E7's owner):**
  - `turn_spreads(net, n, set)`: the turn stands on every platform track of a Terminal: not set, a Terminal at `n`, 2+
    platform tracks.
  - `turn_places(net, n, set)` (gains `set`): every platform track where it spreads, 1 where set or one track, else half
    (today's rule). It calls `turn_spreads`, so the two can't disagree.
- **"Set" is read, never stored:** new `runs.rs` `platform_set(runs, r, i, node)`: stop i of run r is at `node` and
  `RunStop::stand().pinned` is some (pinned with a side: an exact line's stops, a clicked platform). `end_platform_set(runs,
  r, node)` is the same for the run's last stop (the arriving copy, as `end_pin` reads it). Where stored `runs[r]` is empty
  (a one-way line, a balloon), it reads `runs[0]`, the run service copies for run 1 (service/build.rs:362 `first.clone()`).
  This is the check's fix 2 in the one place every reader goes through: a one-way exact balloon at a Terminal gets end
  places `[1, 1]`, not `[1, 2]`. Neon's alternative (`end_places` returns 1 for `r >= live_runs()`) would fix only
  `end_places`, not `line_run_rows` or a two-way balloon whose run 1 is a copy.
- **Readers, each asking the answer instead of `TERMINAL`:** capacity's turn and cross charge, `LineSvc::end_places` (trains
  waiting at an end), `terminal_alt_ends` (alt rows and badges), and the app's `terminalEnds` through a new pair of
  `line_run_rows` flags.
- **Why nothing simpler:** dropping the `TERMINAL` test in each place with its own pin read is three copies again, the cause of
  this bug. Storing a "spreads" flag per line end is derived state that buying or selling a Terminal and every pin edit would
  have to repair; the read is O(1).

## Changes
- **runs.rs:** new `platform_set` and `end_platform_set` beside `end_pin`.
- **capacity.rs**
  - `turn_places` gains `set`; new `turn_spreads` beside it. Rewrite the doc to state E7 and E30.
  - `TermUse` gains the turn's `spreads` bool; `turn_at` gains `set`, pools over `turn_places(net, n, set)` and stores
    `turn_spreads`.
  - `build_nodes`:
    - the run-end call passes `end_platform_set(net.line_runs(l), r, n)`;
    - the partway call passes `platform_set(.., r, j, n)` where the turn is at stop j, false at a shunt end (`run.ends`);
    - the Terminus loop's cross test reads each turn's `spreads` in place of `any` (a set end pays `CROSS_TURN_S` only
      where another line holds its own track, `t.5 == Some(x.1)`, as without a Terminal).
- **service.rs `LineSvc::end_places`** gains `l`; per run `turn_places(net, n, end_platform_set(..))`. Callers pass `l`:
  `reach`, `line_window_as`, service/tripkey.rs `trips_key` (its key then follows a pin change).
- **wasm/crossovers.rs `terminal_alt_ends`:** in the ends loop, the `TERMINAL` test becomes `turn_spreads(net, station,
  end_platform_set(net.line_runs(id), run, station))`. The doc says the answer is capacity's. polylines.rs step (c) and
  platpic.rs follow unchanged.
- **wasm/runrows.rs `line_run_rows`:** new flags `SPREADS_0 = 8`, `SPREADS_1 = 16`: the end of run 0 / run 1 turns on every
  platform of its Terminal (the same `turn_spreads` call at that run's last node). Run 0's bit is set outside the
  `drawn_run(id, 1)` block. Update the flag docs.
- **app/src/map/runRows.ts:** `RunRows.spreads: [boolean, boolean]`, parsed in `runRowsOf` from bits 8 and 16; header doc.
- **app/src/map/terminalBays.ts `terminalEnds`:** `terminal` = `!!l.runRows?.spreads[run]` in place of
  `hasUpgrade(node.upgrades, UPGRADE.terminal)`. A set end then gets kind 3 at a dead end and kind 0 through, as a station
  without a Terminal. Fix the comment naming `dead_end_places` to `capacity::turn_spreads`.
- **app/src/workers/clockPatchLines.ts `applyLinePatch`:** the stand-in `RunRows` literal gets `spreads: [false, false]`.
- **app/src/workers/clockPatchLines.test.ts:** the two `RunRows` literals get `spreads`.
- **Tests whose call changes (mechanical):** `turn_places(.., false)` at crossover_tests.rs:422, passloop_tests.rs:194, :196.
  crossover_tests.rs:1641 passes `true`: N and N2 are exact, so their turns at Fulton's 3-track station pool over 1 place,
  240 s where it was 120 s. That is E30, not a failure. Any other existing test that fails: if the line's end there is set
  (exact or clicked) and the failure is its places, occupancy, alt rows or badges, update it and quote old -> new in the
  report; anything else, stop and ask.
- **Docs**
  - docs/track-rules.md, after E29: `| E30 | A train turning back at a stop whose platform the player set turns on that
    platform alone, Terminal or not; the Terminal still lays its scissors. | exception to R28 | capacity.rs turn_places,
    turn_spreads; runs.rs platform_set; wasm/crossovers.rs terminal_alt_ends; wasm/runrows.rs line_run_rows;
    app/map/terminalBays.ts terminalEnds | wasm/crossover_tests.rs t6200_a_set_end_keeps_its_platform_at_a_terminal |`
    (code names in backticks as the other rows). The kind is `exception to R28` like E7 and E27: checks/track-rules.mjs
    allows only an R or D row as a parent (check fix 1). E30 does not collide with tonight's R70-R73.
  - docs/track-and-service.md, the turning paragraph (`capacity::turn_places`): one sentence for E30.
  - wiki/station-upgrades.md (Terminal) and wiki/line-capacity.md (Turning): one sentence each, e.g. "A line whose end
    platform you picked keeps to that one platform, terminal or not." Then `python trainworld/tools/wiki_build.py`.

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `capacity::turn_places` | capacity.rs:693 (def), :707 `turn_at`; service.rs:430 `end_places`; wasm/crossover_tests.rs:376, :422, :1641; wasm/passloop_tests.rs:194, :196 | capacity.rs |
| "Terminal = every platform" copies | capacity.rs:696 `turn_places`, :799 `any` (cross charge); wasm/crossovers.rs:1903 `terminal_alt_ends`; app/src/map/terminalBays.ts:287 `terminalEnds` | `capacity::turn_spreads` after |
| `LineSvc::end_places` | service.rs:426 (def), :848 `reach`, :1081 `line_window_as`; service/tripkey.rs:75 `trips_key` | service.rs |
| `terminal_alt_ends` | wasm/crossovers.rs:1855 (def); wasm/polylines.rs:570; wasm/platpic.rs:533; wasm/crossover_tests.rs:393, :403 | crossovers.rs |
| `line_run_rows` flags / `RunRows` | wasm/runrows.rs:67; app/src/map/runRows.ts:22-31; built at app/src/workers/stateRowsParts.ts:619, clockMain.ts:249, clockPatchLines.ts:59, :93; clockPatchLines.test.ts:133, :253 | runrows.rs |
| `terminalEnds` | app/src/map/terminalBays.ts:253 (def); app/src/workers/clockMain.ts:623, :624 (T-4291 check, both read runRows) | terminalBays.ts |
| Pin of a run's end | runs.rs:139 `end_pin`; wasm/polylines.rs:661 | runs.rs |

Not changed, read only: platpic.rs:532 keeps its `TERMINAL` prefilter (it then asks `terminal_alt_ends`);
`ensure_terminal_scissors` (D2); `assignBays`.

## Deletes
- capacity.rs `build_nodes`: the `any` local (per-node Terminal bit) in the Terminus loop.
- wasm/crossovers.rs `terminal_alt_ends`: its own `station_upgrades & TERMINAL` test.
- app/src/map/terminalBays.ts: the `hasUpgrade`, `UPGRADE` import and the `node.upgrades` read in `terminalEnds`.

## What the player will see
On a line whose end platform was picked (every exact line, or a platform clicked by hand) ending at a Terminal, the line is
drawn only to its own platform: no line colour on the Terminal's second platform or over the X, and the station picture shows
the line on one platform. Its trains all turn on that platform, one at a time, and its turning capacity there is one
platform's (15 an hour at 3 minutes, not 30). The X is still laid. The same holds at a 4-track station without a Terminal: a
picked end turns on one platform where it counted two. Lines whose platforms the game picked are unchanged. Gap: the full
terminus hover still says "A terminal lets trains turn here twice as often." at a station where every turning line's end is
picked, and that is now untrue for them (open, see the end; not part of this landing). No new player text. One changelog item, area schematic,
`--fix`: "A line whose end platform you picked now keeps to that platform at a terminal: its trains, drawn line and turning
capacity stay there."

## Edit time and derived state
- **Edit time ok.** `platform_set` is O(1) per turn; no new loop over lines, stops or the world. A pin change is a line
  edit and a Terminal change touches its station, which already marks the lines stopping there (world/history.rs
  `lines_touched_with`, `t.stations`), so capacity, `trips_key` and the app's line rows (with the new flags) are read again.
- **Derived state: none.** Set is read from the stored runs at each use.

## Done command, fixture, budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (capacity moves: her 12-08)
- `npm run check --prefix trainworld/app`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then one `checks/play.mjs` run on her save
  `artifacts/trainworld/scratch/line61/fetched/trainsworld-helsinki-day-112.save` (docs/test-scenes.md), line 61 = id 68 set
  to 2 trains: no `LINE_ALT` rows for line 68 in `line_polylines`, the 1128 station picture lists 68 on one platform, both
  trains stand on that platform. One screenshot.
- `python trainworld/tools/wiki_build.py`; `node trainworld/checks/gates.mjs --change fix`
- **New test** `t6200_a_set_end_keeps_its_platform_at_a_terminal` in wasm/crossover_tests.rs, fixture `w_e_line(false)` with
  Terminal at E and `construct_all`, as `t5462_terminal_overlapping_x_scissors` (:375). Shows:
  - unset: `terminal_alt_ends` has E, picture 2 platforms, end places 2, `line_run_rows` flags carry the spreads bit;
  - after `set_line_exact(l, true)`: no alt end at E, picture 1, end places 1, Terminus occupancy pooled over 1 place, no
    spreads bit, and the X still laid (`x_at` some);
  - `set_line_exact(l, false)` brings back the first state.
  - In runs.rs's own tests or the same test: `end_platform_set(runs, 1, n)` with `runs[1]` empty reads run 0's last stop
    (check fix 2), one assert on a hand-built `Runs`.
- **Stop rule:** the new test and the T-5228 assertion at crossover_tests.rs:1641 with `true`. The orchestrator runs the NYC
  figure diff at landing (exact lines ending at Terminals or 4-track stations are the ones that move).
- **Budget:** "Trip figures, sim" (`--full`), plus 1 game run. No benchmarks.

## Production files and overlap
- trainworld/sim/src/track/runs.rs#platform_set#end_platform_set
- trainworld/sim/src/track/capacity.rs#turn_places#turn_spreads#turn_at#build_nodes#TermUse
- trainworld/sim/src/track/service.rs#end_places#reach#line_window_as
- trainworld/sim/src/track/service/tripkey.rs#trips_key
- trainworld/sim/src/track/wasm/crossovers.rs#terminal_alt_ends
- trainworld/sim/src/track/wasm/runrows.rs#line_run_rows#SPREADS_0#SPREADS_1
- trainworld/sim/src/track/wasm/crossover_tests.rs#t5462_terminal_overlapping_x_scissors#t5228_third_track_bay_turnback_at_through_station#t6200_a_set_end_keeps_its_platform_at_a_terminal
- trainworld/sim/src/track/wasm/passloop_tests.rs#a_terminal_on_a_loop_turns_on_both_tracks
- trainworld/app/src/map/runRows.ts#RunRows#runRowsOf
- trainworld/app/src/map/terminalBays.ts#terminalEnds
- trainworld/app/src/workers/clockPatchLines.ts#applyLinePatch
- trainworld/app/src/workers/clockPatchLines.test.ts#*
- trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md, trainworld/wiki/station-upgrades.md,
  trainworld/wiki/line-capacity.md (and wiki/read/ from wiki_build)
- **Overlap:** none. t6189 edits wasm/draw.rs, wasm/route.rs, net/conns.rs; t6179 edits passing.rs, progress.rs, saves.rs,
  loops.rs, mend.rs, clockGround.ts. passing.rs reads `runs::runs_places`, which this plan doesn't touch.

## Gaps, with owners
- Several platforms picked for one end: T-5456 (P3).
- Two lines with picked ends on different platforms of one Terminal still pool in the station's one Turning resource, so
  together they count 15 an hour where the platforms could turn 30. Same simplification as at a station without a Terminal
  today (E7 pools per station); T-5456's redesign owns it.
- The leaving trip's `BAY_OTHER` start on an exact line that leaves on its arrival track (diagnosis "latent") happens with or
  without a Terminal, so it isn't this task's. Nobody has seen it on screen; no follow-up proposed.

## Estimate
About 110 production lines plus a 50-line test over 12 files, mostly one-line reads of the new answer. Similar: t6171 (122
added, 27 min launch to landing), t6183 (38, 51 min), t6150 (237, 141 min with reviews). **50-60 min, Gemini Neon.**

Answered (Anita 12-11): on exact lines a Terminal stops doubling; the general multi-platform Terminal is T-5456, hoped for
0.5.1. Still open, not blocking this landing: the full-terminus hover "A terminal lets trains turn here twice as often." is
now untrue at a station where every turning line's end is picked; the existing "Turn some trains at another station." could
be shown there instead.

VERDICT: simplest
edit time ok
derived state: none
