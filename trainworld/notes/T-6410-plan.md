# T-6410 plan: lengthening a platform finds the line somewhere to turn back

**Her answer (a-2026-12-13-55, orchestrator 10 11:40): build branch A only, the refusal.** "it should not use 0.4 turning. we should never be creating 0.4 turning due to an action the player takes. it should only be possible to create 0.4 turning when converting a legacy save. i think we can refuse. though ideally we should try quite hard to fit the crossover somewhere along the route". Branch B is dropped; D6 is unchanged. Lands after T-6390, whose turn past the platform is the "try hard" part; if the plan's own search leaves a common case refused (stations not "insanely close together"), say so in the report.

Written 12-13 against master f79cf2cb5 (T-6340 landed 85321a532, T-6313 L1 landed c88eeaf64). Read only, nothing run.
Paths under `trainworld/sim/src/track/` unless they start otherwise. Her words (ask a-2026-12-13-36, 12-13): "there's no
'this' crossover, theres nothig built ... if it's still possible for the line to find *somewhere* to turn back ... we
shouldn't be refusing. like we can go way past the station and add a crossover, or we can even use an earlier
crossover ... the number of refusals ... should be basically 0." Rows: E32, R27, D1, R64 (wording only), D6 (if she
says yes below).

## What the lengthen does today (from the code)
- `wasm/stations.rs` `lengthen_op` drops the automatic crossovers the longer platform reaches (`reached_turnbacks`),
  sketches the longer platform, then relays each line that used them with `wasm/turns.rs` `lay_line`. That is the same
  search every line edit uses (`set_line` through `crossovers.rs` `commit_line`, the load's mend): `lay_input` tries the
  existing track first (`existing_cycle`, so a crossover the line already reaches is used), then proposes candidates
  (`net/propose.rs` `propose_cycle`) and places them (`lay_turn` -> `spot_on_side_ex`), walking up to 450 m out from the
  platform past merges and junctions on the line's own leg (T-6313, R80).
- So there is no second search to add and no narrower one to widen. A refusal today means that shared search found no
  turn for the longer platform. It refuses with `Issue::TurnbackNeeded`, whose only string is R64's "The line needs this
  crossover to turn back." (removing a proposed crossover), which is wrong here: nothing is being removed.
- Where the shared search stops (each read in the code): another station's platform (`anchor_obstacle_ex`, the walk
  returns at it), a single track branching off the line's track (`turn_step_clear`), a ramp (`crossover_span_ex`), the
  double track ending, 450 m. Past the platform it offers a turn only toward a track end (`far_cand` needs `turn_end`).
  A lengthen moves the turn out by at most the extra platform, so 450 m never binds: refusals are the obstacles.

## Simplest model and invariant
- **Invariant: a lengthen is refused for turnback room only when the one turnback search every line edit uses finds no
  turn for the longer platform, and the refusal names the station that has no room.**
- The fix for "go way past the station" belongs in that shared search, not in the lengthen: T-6390 (planned, not built,
  notes/T-6390-plan.md) offers the turn past the platform on through track, a train length plus 40 m beyond a crossover
  (R27). With it, a station on through track whose approach side is blocked turns past the platform instead, for a
  lengthen, a new line and a load alike. **So T-6390 goes to P1 and lands first; T-6410 lands after it.**
- "Use an earlier crossover" is already true where the line can reach one: `existing_cycle` runs before any new
  crossover is laid. The test below pins it for the lengthen.
- What is left after T-6390 is a station at the end of its track with something right behind the longer platform
  (another station's platform, a single track branching off, a ramp, single track starting) within about 25 m of the
  new platform end. Only two things reach zero there, and both change a rule, so they are hers (ask below):
  - **v0.4 turning at that end** (D6's legacy end, its alert in the line panel). Built on what exists: `try_turns` with the
    station's end added to the line's legacy ends, as the load's mend does. My pick (branch B below; ask
    a-2026-12-13-55 is pending).
  - Trains running against their track's way through the other station to a crossover past it. Not my pick: the stub
    turn ends at the first platform (`stubturn.rs` `stub_walk`), and inside 450 m the capacity model skips wrong-way legs
    (throat.rs), so trains would run through a platform other lines stop at with nothing holding them.
- Why nothing simpler: a lengthen-only search past obstacles would be a second copy of the shared search (her and the
  brief's "reuse it"); clamping the platform to what keeps the turnback is still a refusal by another name.

## Changes (this landing, after T-6390)
Two branches, one per answer to ask a-2026-12-13-55. **Branch A (refusal only)** is built if she says refuse or has not
answered; **branch B (v0.4 turning)** is A plus one step, built only on her yes. The neon check found A clean and four
bugs in B's first draft, all folded below.

**Branch A, refusal only (both branches start here).**
- **wasm/stations.rs `lengthen_op`:** where a line that ran would stop running, refuse with
  `Issue::NoRoomForCrossovers { line, from, to }`: `from`, `to` from the relay's `Err((from, to))` (the stops either side
  of the candidate with no room: the station itself, for a turn), else the lengthened station twice when the relay
  returned Ok with the line still open. The app already words it (game/issues.ts `noRoomForCrossovers`): "No room for a
  turnback crossover at {station}." (reused string, `issues.noRoomForTurnback`).
- `TurnbackNeeded` stays for R64 (`turns.rs` `drop_auto_crossover`), where there is a crossover being removed.

**Branch B, v0.4 turning (only with her yes).** In the same loop over the affected lines, for a line that ran:
1. Take a mark on `laid` (`Laid::mark`) right before that line's `lay_line`, so a failed relay can be taken back alone
   (earlier entries in `laid` hold the dropped turnbacks, the resize and other lines' relays, which stay).
2. When the relay fails (`Err`, or Ok with the line still open), `unlay_to` that mark first: `try_turns` unlays only to
   its own mark, so without this the failed attempt's half-laid crossovers would stay in the edit.
3. Find the line's end at this station: of `runs::open_ends(line_runs(line))`, the one whose run stop at that end has
   `node` or `serves` equal to the lengthened `node`, taken as its `serves` id. `legacy_kept` (runs.rs) keeps only ends
   that are `open_ends`' `serves` values, so a raw `node` that is a stand-in would be dropped, and `try_turns`'s
   `line_legacy_ends(l) == set` test would fail. No such end (a loop, or a line that uses the crossover mid-run): skip
   to step 5.
4. The set is the line's stored legacy ends (`line_legacy_ends`) plus that end, deduplicated, in that order: a set of
   the end alone would overwrite a legacy end the line already has at its other terminus (`write_cycle_runs` assigns
   `d.legacy_ends` from the set). Call `try_turns(line, &[set], Some((built, MidRun::UntilClosed)), &mut laid, accept
   any)`; on true, keep the lengthen and go on to the next line.
5. On false, refuse with branch A's `Issue::NoRoomForCrossovers { line, from, to }` (the relay's stops, else the station
   twice). `try_turns` can still say no: the station is not an open end of the line, or with a legacy end set the line
   has a slow turn (R73) at an end (`slow_end`), or the cycle still doesn't close. So branch B does not take the
   refusal away; it leaves it only for those cases.
- **Docs:** track-rules.md E32 row written now (her answer is in): drop "(target: T-6340)"; Code adds `is_auto_turnback`,
  `wasm/saves.rs` `save`, `load`, `wasm/edits.rs` `run_charged_with` (notes/T-6340.md's proposed row); the clause "refused,
  naming the station, only when no turnback fits anywhere the line can turn" (branch B: "that end uses v0.4 turning
  where it can, else refused naming the station"); Check adds the t6340 and t6410 tests. Branch B only: D6's text gains
  "and a running line a platform lengthen leaves with no turnback room". track-and-service.md station lengthening (:100-102): the refusal sentence.
  app/src/i18n/context.json: `issues.turnbackNeeded` drops "or lengthening a platform"; `issues.noRoomForTurnback` adds
  "also when lengthening a platform leaves no room" (both branches: B still refuses in the cases its step 5 names).

## Readers, from a search (owners: `lengthen_op` in wasm/stations.rs; the search in wasm/turns.rs `lay_line`)
| Thing | Readers (file:line) |
|---|---|
| `lengthen_op` (stations.rs:1524) | stations.rs:1295 `set_station_props`, :1901 `platform_cost` (an Err quotes nothing: unchanged) |
| `Issue::TurnbackNeeded` | net.rs:971; wasm/copy.rs:98; world/history.rs:410; turns.rs:848 (R64, stays); stations.rs:1576 (goes); app game/issues.ts:89; tests reach_tests.rs:231, turns_tests.rs:677 |
| `Issue::NoRoomForCrossovers` | net.rs:1000; wasm.rs:605; wasm/copy.rs:98; crossovers.rs:1758, :2255; wasm/lines.rs:1067; wasm/platforms.rs:470, :803; app game/issues.ts:194; workers/clockEdits.ts:489 (via edits only) |
| `lay_line` (turns.rs:552) | crossovers.rs:1752, :2301; mend.rs:182, :257; stations.rs:1574; turns.rs:535 (`try_turns`) |
| strings | en.json:1255 `issues.turnbackNeeded`, :3889 `issues.noRoomForTurnback`; context.json:1253, :3859 |
| branch B: `try_turns` (turns.rs:527) | mend.rs:180, :203, :279; mend_tests.rs:108; stations.rs `lengthen_op` (new) |
| branch B: `legacy_ends` writers | turns.rs:453-455 `write_cycle_runs` (assigns the set); net/edit.rs:423 and save/decode.rs:1332 (`runs::legacy_kept`, runs.rs:19, filters to `open_ends`' `serves`, runs.rs:14-16) |
| branch B: `Laid::mark` (turns.rs:37), `unlay_to` (turns.rs:207) | turns.rs:443, :531, :543; stations.rs `lengthen_op` (new) |

## Deletes
- The `TurnbackNeeded` return in `lengthen_op` (its refusal becomes `NoRoomForCrossovers` in both branches; branch B
  reaches it only after `try_turns` says no).
- The "(target: T-6340)" in E32, and notes/T-6340.md's "Pending a-2026-12-13-36" section once the row is written.

## What the player will see
Lengthening an end station's platform goes through wherever the line can still turn back: on a crossover further out,
on one it already uses, or (with T-6390) on a crossover past the platform where the track carries on. If nothing fits
anywhere, the refusal now says "No room for a turnback crossover at Elm St." in place of "The line needs this crossover
to turn back." With her yes (branch B), the lengthen goes through and that end uses v0.4 turning, shown in the line
panel; the refusal stays only for a line whose station isn't one of its ends (a loop) or that can't run v0.4 turning
there. No new string. Changelog (track, `--fix`, `--note "fixes unreleased T-6340"`): "Lengthening a platform where no
turnback fits says which station has no room." Branch B instead: "Lengthening a platform where no turnback crossover
fits keeps the line running, with v0.4 turning at that end."

## Edit time and derived state
- No new search, no whole-world scan: the relay already runs. Branch B: one unlay and one more `lay_line` (inside
  `try_turns`) for a line that would otherwise refuse (the rare case).
- Derived state: none new. Legacy ends are `LineData::legacy_ends`, stored and saved as for loaded lines; branch B
  writes the line's existing ones back with the new end, so none is lost.

## Tests (fixtures: wasm/tests/reach_tests.rs `terminus_line`, `terminus_track`, `draw_xo`; `scenes::straight`)
1. **Fix test,** `t6340_short_room_squishes_then_refuses`, its refusal half (380 m with "Near" behind): expects
   `NoRoomForCrossovers` naming End (`issue_kinds` "NoRoomForCrossovers:<line>:<End>:<End>"), cash, platform and
   crossovers unchanged. Fails on master (TurnbackNeeded). Rename to `..._then_names_the_station`. Branch B: it
   instead shows the lengthen kept, End in `line_legacy_ends`, the line running, no crossover left from the failed
   relay (the line's crossovers are those before the edit less the dropped one).
2. `t6410_lengthen_uses_a_crossover_it_already_reaches`: `terminus_line(true)`, finalize, a crossover drawn beyond
   where the moved one would go, placed so no new crossover fits between the 340 m platform's end and it. Must show: the
   lengthen goes through, the line's crossovers include the drawn one, no new automatic crossover, `runs_join`.
3. `t6410_lengthen_turns_past_the_platform` (needs T-6390): T-6390's fixture shape (`scenes::straight(2, 6000, ...)`, a
   double branch past B, `construct_all`), but C's platform 60 m behind B, so the turnback fits before B until B is
   lengthened over that room. Must show: the lengthen goes through, the line turns on a crossover past B's platform
   (a shunt on the return), `runs_join`, no legacy end.
4. Branch B only, `t6410_lengthen_keeps_the_other_ends_legacy_turning`: test 1's refusal shape, with the line's far end
   already a legacy end (set as the load's mend leaves one, `try_turns` on that end). Must show both ends in
   `line_legacy_ends` after the lengthen, the line running.
- Stop rules: test 2 or 3 failing for a reason other than the shape (say, the relay refuses) is a finding: stop and
  report. Every other t6315, t6340, t6390 test passes unchanged.
- Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6410`, `test t6340`, `test t6315`, `test t6390`,
  then the full default suite; `npm run check --prefix trainworld/app` (context.json); `node trainworld/checks/gates.mjs
  --change fix`. Budget: "App logic" without a game run (sim, a context string); no benchmarks.

## Production files
- trainworld/sim/src/track/wasm/stations.rs#lengthen_op
- trainworld/sim/src/track/wasm/tests/reach_tests.rs#t6340_short_room_squishes_then_refuses#t6410_lengthen_uses_a_crossover_it_already_reaches#t6410_lengthen_turns_past_the_platform (branch B adds #t6410_lengthen_keeps_the_other_ends_legacy_turning)
- trainworld/docs/track-rules.md (E32; D6 in branch B), trainworld/docs/track-and-service.md (station lengthening),
  trainworld/app/src/i18n/context.json, trainworld/notes/T-6340.md (pending section removed)

## Order, overlap, estimate, builder
- **T-6390 first, raised to P1** (its plan is ready, about 125 min; builder Astra, not the plan's Neon, per the
  orchestrator's rule). T-6390's own verdict was "not now" for want of a Korea station; her zero-refusals ask is the
  player-facing reason now. T-6410 starts after T-6390 lands (test 3 needs it; nothing else shares a function).
- No open tree edits `lengthen_op` or reach_tests.rs that I can see in TASKS' taking marks.
- Similar: T-6340 (Astra 6.7 min last run, +157/-101, three mid-build calls), T-6361 (Astra 11.6 min). This is about 40
  lines plus three tests: **25-35 min** for branch A, **40-50** for branch B (its five steps, about 30 more lines, and
  test 4). One landing either way. Builder: Astra.

Ask Anita: when no turnback crossover fits anywhere (say a line ends at the end of its track and another station's platform starts 20 m past the longer platform), should lengthening go through with that end using v0.4 turning (shown in the line panel), or be refused with "No room for a turnback crossover at Elm St."? I'd let it through.

VERDICT: simplest (the lengthen already uses the one shared search; the widening belongs to that search as T-6390; this landing fixes the message and pins the cases)
edit time ok; derived state: none new
