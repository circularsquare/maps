# T-6276 plan: a station's own tracks leave room to turn back before they narrow

**Mid-build call (orchestrator 10, 12-12 10:55, from notes/T-6276-diagnosis2.md):** (1) The regression fixture places B
with `add_station` (no faces, like an old save), asserts `!station_faced(b)` and a 240 m passing piece before the line,
and must fail on the untouched tree; only if it still passes, run diagnosis2's probe inside `t6179_day324_loads_in_time`
(test code only). (2) Faced stations already run l + 21 m past the platform (passing.rs:244-254) and need no more: the
one owner `turn_run_out` applies to both, and a station that already meets it keeps its length, so passing tracks at
faced stations get no longer.

**Mid-build call 2 (orchestrator 10, 12-12 12:00, from artifacts/trainworld/claude-reviews/t6276.md finding 1):**
`turn_run_out` rounds up to a whole metre (`.ceil()`), so the cuts land on the placement grid and the passing-tracks
quote matches the charge exactly; the test's 1e-6 tolerance stays.

Written against master 7e2972504 from notes/T-6276-diagnosis.md and the code. Paths are under `trainworld/sim/src/track/`
unless they start with `trainworld/`. Nothing here was run. Rows enforced: D1 (a crossover the cycle needs gets laid),
R27 (a train turns back only at a stop), R59 (no turnout in a station's spread), and one new row (below).

## Simplest model and invariant
- **Invariant: wherever a station's own tracks meet a different count of tracks and two or more carry on, they run
  `turn_run_out` past the platform (or past its spread's S) first: the room the placer needs to lay a turnback between
  the station's outermost tracks.** With one track beyond (a passing loop, a station kept double on single track) a
  turnout turns the train and `RUN_OUT_M` (20 m) stays.
- **One owner for "room for a turnback past a platform":** `throat.rs#turn_run_out(net, e, tracks)` =
  `AGGRESSIVE_PLAT_CLEAR` (1.5) + `min_radius_s_len(outermost pair spacing, kind's min_radius)` + `SPLIT_ROOM` (5) +
  `SNAP_SLACK_M` (2.5, the widening `spot_on_piece_ex` allows for `split_plan`'s 2 m snap). Built from the placer's own
  constants, moved beside it, so the cut and the placer cannot drift. About 41.5 m for A A B B (S 32.5 m at 3 pitches,
  the probe's figure), about 50 m for a quad taking passing tracks (5 pitches).
- **One owner for "how far a station's tracks run past its platform":** `loops.rs#run_out(net, e, here, beyond)`,
  beside `RUN_OUT_M`: `max(RUN_OUT_M, turn_run_out(net, e, here))` when `here != beyond` and both are 2 or more, else
  `RUN_OUT_M`. Every cut past a station reads it.
- **Aggressive fit, not the normal one:** the normal fit needs 5 + S + 20 (`BRANCH_CLEAR`), about 60 m on A A B B.
  Precedence 3 (cheapest automatic choice) beats 4 (looks), and `lay_turn` already falls back to the aggressive fit.
- **Faced stations measure from the S's end:** the turnback's S must sit where the rails are plain (`spot_on_piece_ex`
  prices non-plain rails at their true, wider spacing), so the run is `l + run_out` with `l` the spread's reach past the
  platform. The spread's own clearance (`l + SPREAD_CLEAR_M + 1`) stays as a floor; `run_out` exceeds it in practice.
  rebuild.rs and `station_windows` already measure from the S's end; passing.rs joins them.
- **Why nothing simpler works.** Raising `RUN_OUT_M` to 41 m lengthens every single-track loop for no turnback and is
  still short on a quad. Teaching the placer to walk through the cut's turnouts (`pair_on`) cannot help: past the
  merge the outer tracks are gone, so a crossover there is not between the platform's tracks. Storing anything: there is
  nothing derived to store; the run-out becomes laid track.

## The proposer change (diagnosis step 2): not in this landing
Decided: its own task, filed as a follow-up with its worth unsure (CLAUDE.md, her 12-10). Reasons:
1. Step 1 alone mends all nine: every refused offer was a turn at a passing-tracks station.
2. The honest proposer room is not `corridor_run`'s. The placer walks `Through::PastCrossover` (`pair_on`), lays the
   other diagonal alongside an existing crossover (T-5462 X, `x_host`) and parallel to a host (T-5181). A room that stops
   at the first non-inline node would stop offering a scissors' second leg whose first sits 1.5 m past the platform: a
   quiet regression on Terminal throats. Mirroring that walk in `net/` is a second copy of the placer's walk, or a move
   of `spot_on_side_ex` into `Network`; either is a design of its own, well past the diagnosis's 40 minutes.
3. It reprices every turn candidate (`fit` comes from `room`), moving routes wherever a proposal is made, and would
   blur which change mended or broke a Korea line.
Its gain without step 1's room: futile rounds end sooner at stations with a junction close behind the platform; it
makes no room. That is the follow-up's Goal.

## Changes
- **throat.rs:** `AGGRESSIVE_PLAT_CLEAR` and `min_radius_s_len` move here from wasm/crossovers.rs (`pub(crate)`), with
  new `SNAP_SLACK_M` and `turn_run_out`. The spacing is the outermost pair's at the piece's pitch
  (`edge_recs[e].pitch_m()` times `tracks - 1`), the base spacing `spot_on_piece_ex` reads as `base_d`.
- **wasm/crossovers.rs:** imports both from throat.rs. `spot_on_piece_ex`: the literal `1.5` in its sliding search
  becomes `AGGRESSIVE_PLAT_CLEAR`, the literal `2.5` becomes `SNAP_SLACK_M`. No behaviour change.
- **wasm/route.rs `drawn_crossover`:** import path of `min_radius_s_len` only.
- **loops.rs:** new `run_out`. `station_windows` and `anchors_reaching` take the run as a parameter in place of
  `RUN_OUT_M` (`loop_plans` passes `RUN_OUT_M`).
- **passing.rs:**
  - `passing_windows(net, n, l)` takes the spread's reach `l` (0 where none) and works the run out itself: an anchor
    from its home piece (`here` = the count `passing_tracks` gives, `beyond` = today's count), a node station per port
    piece through `station_windows(.., run_out(..))`.
  - `spread_room` returns `l` (the largest `p.l[0].max(p.l[1])`), not `l + SPREAD_CLEAR_M + 1`.
  - `passing_quote` takes `l` from today's `station_spread` as now, through the same function, so its copy of the
    spread formula goes. Quote and edit share one run rule.
- **wasm/rebuild.rs `windows`:** per piece, `run = loops::run_out(net, e, here, beyond)`: widening, `here` the new count
  and `beyond` today's; otherwise `here` today's and `beyond` the new count (`tracks`, or today's for a type change).
  `run` replaces `PASSING_RUN_OUT` as the margin and in both "keeps its track" cuts. `passing_keep` passes `RUN_OUT_M`.
- **capacity.rs `loop_reach`: unchanged.** Its `near` (:461) is reached only for single-track sections (:632-633), which
  passing tracks never border (`fits` wants 2+ tracks on every cut piece). Loops keep `RUN_OUT_M`.
- **Not changed, named:** a piece that ends at a junction inside the new run-out still ends the passing tracks there, as
  today; no turnback room there (the "junction close behind the platform" family, follow-up 3).
- **Docs:** docs/track-rules.md, a new row under "Turnbacks and auto-laid crossovers", next free R number at landing:
  "Where a station's own tracks meet a different count, two or more carrying on, they run far enough past its platform
  to lay a turnback." Code: `throat.rs` `turn_run_out`, `loops.rs` `run_out`, `passing.rs` `passing_windows`,
  `wasm/rebuild.rs` `windows`; check: the new test. docs/track-and-service.md: the passing-tracks paragraph (:974) and
  "Picking between stations" (:2393-2396). DECISIONS.md: aggressive fit and from the S's end; the proposer split off.
  Comments naming `PASSING_RUN_OUT` (rebuild.rs, double_tests.rs, rebuild_tests.rs) follow.

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `RUN_OUT_M` (loops.rs:17) | loops.rs:29 `loop_cap`, :114 `on_loop`, :190 `anchors_reaching`, :204, :208-209, :218-219 `station_windows`; passing.rs:12, :56; capacity.rs:461 `loop_reach`; wasm/rebuild.rs:53; wasm/stations.rs:1436, :1455, :1472 (loop lengthening); passloop_tests.rs:6, :86, :218, :371, :381, :735, :757, :784, :823, :838 (loops); lanes_tests.rs:1121 (doc) | loops.rs |
| `PASSING_RUN_OUT` (rebuild.rs:53) | rebuild.rs:1419, :1456, :1462 (`windows`) | goes; `loops::run_out` |
| `min_radius_s_len` (crossovers.rs:167) | crossovers.rs:465 `parallel_host_slot_free`, :706 `crossover_span_ex`, :1018 `plan_manual_crossover`, :1283, :1297 `spot_on_piece_ex`; route.rs:874 `drawn_crossover` | throat.rs |
| `AGGRESSIVE_PLAT_CLEAR` (crossovers.rs:172) | crossovers.rs:362, :372, :374 `busy_spans_aggressive`, :667 `anchor_obstacle_ex`; literal copy :1361-1363 `spot_on_piece_ex` | throat.rs |
| `station_windows` (loops.rs:198) | loops.rs:275 `loop_plans`; passing.rs:69 `passing_windows`; rebuild.rs:578 `passing_keep` | loops.rs |
| `anchors_reaching` (loops.rs:177) | loops.rs:215 `station_windows`, :246 `loop_stations` (keeps `RUN_OUT_M`) | loops.rs |
| `passing_windows` (passing.rs:21) | passing.rs:171 `passing_quote`, :191 `passing_ops`, :249 `spread_room` | passing.rs |
| `spread_room` (passing.rs:244) | passing.rs:190 | passing.rs |
| `passing_quote` | wasm/upgrades.rs:132 `passing_cost`; overtake/tests.rs:508 | passing.rs |
| `passing_ops` | passing.rs:495 `passing_batch`, :516 `lay_one_passing`; wasm/upgrades.rs:272 `passing_plan`; offset_tests.rs:2317 | passing.rs |
| rebuild `windows` | rebuild.rs:1684 | wasm/rebuild.rs |

## Deletes
- `PASSING_RUN_OUT` (rebuild.rs:53).
- `passing_quote`'s own copy of the spread-room formula (passing.rs:165-167), and the clearance arithmetic in `spread_room`.
- The literals `1.5` and `2.5` in `spot_on_piece_ex`.
- `min_radius_s_len` and `AGGRESSIVE_PLAT_CLEAR` in wasm/crossovers.rs (moved, not copied).

## What the player will see
New passing tracks run about 41 m past each end of the platform on a double (was 20 m), so about 21 m longer each side,
and about 50 m on a quad (was 20 m), for the track kind on her Korea save; tighter-curving kinds a little less. They
cost a little more, and the station panel's price says so. A station is now refused passing tracks when another
station's platform lies within that distance of its platform's end (was 20 m). A line that ends at a station with
passing tracks gets its turnback crossover there; on her Korea save lines 21, 66, 91, 99, 112, 129, 131, 138 and 159
run again. Old 0.4 saves get the longer passing tracks at load; a station too close to its neighbour now loads as a
plain station without them (Korea's count is in the report). Changing a stretch's track count next to a station
(double to quad or back) keeps the station's tracks about 41 m past its platform (was 20 m), so a stretch between two
close stations may be refused. Passing tracks already laid in a save stay as they are: a line ending at one still
gets no automatic turnback (follow-up 2). Changelog, area track, `--fix`: "Lines ending at a station with passing
tracks can turn back there. Passing tracks run about 20 m further past each platform end to make room." Ack (a rule
about what track can be laid): the orchestrator files it.

## Edit time and derived state
- Edit time ok: `turn_run_out` is arithmetic on one piece; no new scan, no per-preview work, no cache skipped.
  `passing_quote` (station panel) gains a few multiplications. Mend at load may get quicker (fewer refused rounds).
- Derived state: none. The run-out is laid as track.

## Test first: the fixture
`wasm/turns_tests.rs#t6276_a_line_turns_back_at_a_passing_station`, from `scenes::straight` (docs/test-scenes.md):
double track 0..6000, stations A (1500), B (3000), C (4500); B's platform set to 200 m (`set_station_props`, as
lanes_tests.rs t5722 does), Korea's length. By the player's path, as the Korea mend meets it: Add passing tracks at B,
then a line A, B with auto crossovers on (B is its end; track runs on past B to C, so no stub turn or far turn exists).
Prefer B without a spread, Korea's shape (on master its passing piece is 200 + 2 x 20 m); name in the test's doc which
it is. The test shows: the line runs (not broken), and a crossover single lies on B's passing piece between its
platform's end on the A side and the cut. Run it once on the untouched tree first: it must fail there.

## Done command and stop rules
Commands, from the tree root (allowlist-checked 12-12 for Gemini and Claude workers; the absolute `--save` path form
is refused, the relative one below is allowed):
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6276` (before the change, then after)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --save ../../artifacts/trainworld/scratch/t6243/fetched/trainsworld-a-realistic-united-korea-gloomilktea-day-1737.save t6179_day324_loads_in_time -- --ignored --nocapture`
  (once on the untouched tree as the baseline, once after; about 8 min each, under the test's 600 s default)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (it moves routes: her 12-08)
- `node trainworld/checks/gates.mjs --change fix`

Stop rules:
- (a) The new test passes on the untouched tree: the cause is wrong. Stop and report; the diagnosis's probe is next.
- (b) Korea after: any of the nine still broken, or any rail line running in the baseline run broken after, or any
  I1/I2/I5 break (the test asserts none). Stop and report the lines, with the two runs' broken and mended lists.
- (c) Korea's "N of 565 took passing tracks": every station in the baseline's list but not after is named in the
  report (not a stop: it is the refusal "What the player will see" names).
- (d) A failing test other than those whose expected figure is a passing piece's length or price, or a cut past a
  station: overtake/tests.rs `passing_tracks_price`, spread_tests.rs `t5170_...`, lanes_tests.rs `t5722_...`,
  offset_tests.rs `t5724_...`, trackflip_tests.rs `t4765_...`, rebuild_tests.rs cut positions. Those take the
  helper's value (never a new literal); any other failure is unexpected: stop and ask.
- Budget: "Trip figures, sim"; the orchestrator's NYC figure diff at landing as usual.

## The diagnosis's open point
Why old master mended the nine on the same geometry is not settled from code. The two Korea runs settle what matters:
if all nine mend after and none before, room was the only obstacle on today's network, and old master's way round it
(its one-station-at-a-time path, gone since T-6243) can't recur; the point closes. If some stay broken, stop rule (b).

## Production files
- trainworld/sim/src/track/throat.rs#turn_run_out#min_radius_s_len#AGGRESSIVE_PLAT_CLEAR#SNAP_SLACK_M
- trainworld/sim/src/track/wasm/crossovers.rs#min_radius_s_len#AGGRESSIVE_PLAT_CLEAR#spot_on_piece_ex
- trainworld/sim/src/track/wasm/route.rs#drawn_crossover
- trainworld/sim/src/track/loops.rs#run_out#station_windows#anchors_reaching#loop_plans
- trainworld/sim/src/track/passing.rs#passing_windows#spread_room#passing_quote#passing_ops
- trainworld/sim/src/track/wasm/rebuild.rs#PASSING_RUN_OUT#passing_keep#windows
- trainworld/sim/src/track/wasm/turns_tests.rs#t6276_a_line_turns_back_at_a_passing_station
- tests whose figures move (stop rule d), and the comments in double_tests.rs, rebuild_tests.rs
- trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md, trainworld/DECISIONS.md
- Read only: capacity.rs, net/propose.rs, wasm/turns.rs, net/corridor.rs

## Estimate and builder
Similar: T-6253's Astra runs with one Korea load took 19 and 24 min; "Trip figures, sim" median about 45 min. About 60
lines of code, one test, two Korea loads (16 min), the full suite and a few test figures: **about 65 min of one
agent**. **Builder: Astra** (`codex_agent.py`). One landing.

## Follow-ups (worth judged, for the orchestrator)
1. The proposer prices a turn's room as the placer does (diagnosis step 2, reasons above). Unsure it is worth it: it
   saves rounds and LAY_ROUNDS where no room exists; it makes none.
2. Passing tracks already laid in saves keep 20 m. A player sees a line ending there with no automatic turnback; the
   way out is removing and re-adding the passing tracks. Re-cutting them at load is save migration (her: a nicety).
3. A branch drawn from a station starts `BRANCH_CLEAR` (20 m) past the platform (docs/ui-building.md :347), the same
   fault for a line turning there. Changing it moves where branches start: a design call (R59, E29), likely an ack.
4. T-6195 (Add passing tracks lays the crossovers locals need) lays into the same run-out and should read
   `turn_run_out`.

VERDICT: simplest
edit time ok
derived state: none
visible: passing tracks about 21 m longer each side and a little dearer; refused where a neighbour's platform is within about 41 m; Korea's nine lines run
gaps: the proposer's room (follow-up 1, needs its own design); old saves' existing passing tracks (follow-up 2); branches drawn 20 m past a platform (follow-up 3)
