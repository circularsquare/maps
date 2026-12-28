# T-8157 plan: riders board where trains stand again after turning past the station

**Call made mid-build, 12-28 12:18 (orchestrator, to t8157):** Review passed (C:\Users\anita\projects\maps\artifacts\trainworld\review\t8157-T-8157-code-written-20261228121753655911-opus.md). Finish the tests, notes and changelog.

Written 2026-12-28 by the track lead against master d6f93d919, read only. The player's save was read with the built simulation (no
build, no trip calculation). Paths are under `trainworld/sim/src/track/` unless they start otherwise. One landing.

**Plan check, 12-28: PASS** (`notes/T-8157-check.md`). Changed after it: `demand_islands` is out of this landing. The check found that trips keep one platform per stop, so a
second one would replace the first there. Leaving it out also means no figures change on a save without platform marks. Nothing was added.

## Cause (shown on the player's save)

Save: `artifacts/trainworld/feedback/discord/bug-reports/1586993979713519668-1-trainsworld-game-day-9.save`, line 1 at Xinzhuang.

- Trains arrive at a platform marked disembarking only, turn on the track beyond the station, and come back through the other platform,
  marked boarding only. They do stand there: `Run::end_back` (T-5200) holds that second stand, and the timetable and the capacity count it.
- What riders may do at a stop is folded in `rail_line` (T-7180, 12-19). It asks for the platform at `run.stop_idx[k]` only. For the first
  stop of the way back that is the platform the train arrived on. So "disembarking only" is applied to the departure, and `end_back` is never asked.
- What trips are told (`line_span`) for the way back's first stop: -1 at line 1's both ends, "nobody boards or disembarks", because the player
  also set the line itself to boarding only there. Where he hadn't, it is -2, "nobody boards". The second stop is normal. That is his report word for word.
- It is not one line: all 14 ends in his save where trains turn past the station are closed to boarding, on lines 1 to 9. The
  arriving side is right at 13 of them. The 14th, line 5 at Xinzhuang, has the line's own two settings the other way round, so it stays closed after this fix
  (see "Left out").
- The task's guess is wrong: no second visit from an end click is involved (each run lists Xinzhuang once), and T-8050 doesn't change this.

**Is it one cause with T-7911? No.** Trains already stand at both platforms at such an end (lines in Auto stops), so what T-7911's second landing
was to add for riders is here already, apart from this fold. T-7911 is about how many platforms an end turns on. This goes alone and first.

## Model

**Invariant: what riders may do at a run's stop is the line's own setting plus what the platforms its trains stand at for that stop have in
common; a train that stands at two platforms lets riders do whatever either of them allows.**

- One new read, `Run::stands`: for each stop of the run, the places along its way where trains stand for it. That is `Run::visits` without the stops
  they pass, plus `end_back` as a stand of the first stop. It reads what the run already stores.
- The fold takes the marks of a stop's stands together by AND (as `face_only` already does for a platform with two edges), then adds the line's
  setting by OR, as now. Off-only and board-only together leave both allowed.
- The station picture (`station_rows`) reads the same function, so the station panel lists the line at both platforms.

Why nothing simpler: reading `end_back` in the fold alone is about three lines shorter, and leaves the station picture missing the second platform, which is
how this bug came about. Making `end_back` an ordinary second visit (`Run::revisits`) would delete the field, but it moves departure times at the first stop
and the dwell count for every such line. That is a change of figures for a P2 fix that should go out now; it is noted in `notes/T-7911.md` for its second landing.

Rule rows: none added, changed or removed. `docs/track-and-service.md` already says "Riders follow the edges as the panel shows them".

## What changes

1. `service.rs`: `Run::stands` (new). An iterator of stop row and node index. A stop passed (`passes`) gives none for its own place; row 0 also gives
   `end_back`'s node when there is one, even where the first platform is passed.
2. `service/build.rs` `rail_line`: the fold asks `stop_platform` for every stand of the stop, and combines as above. A stop in `away` stays left out, as now.
   A stand with no platform record adds no mark and doesn't cancel another's.
3. `wasm/platpic.rs` `station_rows`: goes over `stands` in place of `visits` plus its own passed test. Which platform a place on the way
   means (its `i == 0` case included) stays as it is.
4. Tests, below. 5. Docs: one clause in `trainworld/docs/track-and-service.md` "What an edge is for", and the same in `trainworld/docs/demand-kernel.md` at the -2 mark.
6. Changelog: one raw item, `--area track --fix`: riders didn't board at end stations where trains turn beyond the
   station and the arrival platform is disembarking only.

## Readers

`end_back` (owner `build_run`; unchanged):
- service/build.rs:136, 196, 202, 355, 359, 362, 407, 769, 788; service.rs:93, 289; capacity.rs:482; wasm/lines.rs:775, 1551
- tests: wasm/balloon_tests.rs:281, wasm/oneleg_tests.rs:83, 106

`LineSvc::only` (owner `rail_line`; read through `stop_only_at`): span.rs:283, 329; span/gaps.rs:81; gap_pass.rs:566, 704, 719. None changes. `span_key` hashes
it, so trips for these lines are worked out again by themselves.

`Run::visits`: net/detour.rs:39, 41; service/build.rs:363; wasm/platpic.rs:467; wasm/related.rs:16. Only platpic changes. `detour.rs` and `build.rs` need passed stops;
`related.rs` lists stations, where a second platform of the same one changes nothing.

`stop_platform`: service/build.rs:549; service.rs:179 (`platform_span`); the tests in service/edge_use_tests.rs. Unchanged.

`two_way_stop_ways` (wasm/lines.rs) keeps its own reading of `end_back`: it wants the heading a train leaves by, not every stand.

## Deletes

- the passed test written out in `station_rows`
- the `passes` test and single `stop_idx` read inside `rail_line`'s fold

## What the player will see

At an end station where trains turn beyond the platforms, with one platform set to disembarking only and the other to boarding only, riders get off at the first
and board at the second. Lines already built this way get their riders when the save is opened in the new version and trips are calculated. The station panel
lists the line at both platforms; today it can list it at the arrival platform alone. Track, routes, timetables and prices don't change.

## Not asked for

Nothing new to approve. The line shown at the second platform is a correction: its trains stop there.

## Left out, and why

- **Line settings the wrong way round.** At four of his ends (line 5 at Xinzhuang and three with no platform marks) the line's own setting is "boarding only" on
  the arriving trains and "disembarking only" on the leaving ones, so nobody can use the end. At Xinzhuang this comes from T-8160's bug: setting line 1 also set line 5, which
  leaves in the direction line 1 arrives. T-8160 (built, waits to land) stops new ones. Saves keep those already made; the player sets them back in the line's panel.
- **Changing across the platform** (`demand_islands`): trips keep one platform per stop, the arrival one here, so a change at the second counts the ordinary walk. T-7911's.
- **The minutes riders spend turning.** The first departure is timed from the arrival platform, so the way back counts the turn beyond the station in riders' trip.
  Small, the same for every such end since T-5200, and T-7911's.
- **A first stop whose own track has no platform**, but where trains stand on the way back (`passes(0)` with `end_back`): `line_span`, `gaps.rs` and `gap_pass.rs` ask
  `passes`, so nobody boards there either. Found by reading, not in his save; since T-7671 the router makes such a line stop after its turn. No task until a save shows it.
- **Ends where trains share two platforms with different marks** (`EndAlt`): only the main platform's mark counts. T-7911's first landing takes it in.

## Edit time and derived state

Edit time: no scan added. The fold already runs over each stop of a line being rebuilt, and asks for one more platform at the first stop of a run with an `end_back`.
Derived state: none. `stands` is computed from the run each time and stores nothing. No save change.

## Tests

- New, in `service/edge_use_tests.rs`, next to `t7180_riders_obey_a_platform_edge` and extending it: an open line that turns past its first station, on the
  scene `teardrop_tail` (`wasm/tests/scenes.rs`; `wasm/balloon_tests.rs` `t7671_a_tail_turn_before_the_stop_is_the_ends_own` and the scene's own use there show the line).
  It must first show its premise: the run has `end_back`, and its two stands are different platforms. Then:
  - arrival platform off-only, other platform board-only: riders may board on the way out (`line_span` is neither -1 nor -2 there), and arriving trains still let riders off
  - with the line itself also set to off-only arriving and boarding only leaving (the player's case): still boardable
  - both platforms off-only: nobody boards
  - the station picture lists the line at both platforms
- To keep the count of tests level, put it in the same test function as t7180's cases if it reads well there; otherwise name the test it replaces in the report.
- First 10 minutes: show that the first case fails on master. If the scene doesn't give two different platforms in 2 tries, stop and report the shape needed.
- Existing tests must pass unchanged. A changed expected result outside this plan: stop and ask.

Done command: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (riders at such ends change; no route or capacity does). No figure diff: the landing
runs it, and a save with no platform marks must show no change. No game run needed in the tree.
After it lands the track lead opens the player's save on 8800 and checks Xinzhuang.

## Production files

- `trainworld/sim/src/track/service.rs#stands` (new function)
- `trainworld/sim/src/track/service/build.rs#rail_line`
- `trainworld/sim/src/track/wasm/platpic.rs#station_rows`
- `trainworld/sim/src/track/service/edge_use_tests.rs#t7180_riders_obey_a_platform_edge`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/demand-kernel.md`

Estimate: about 40 minutes. Builder: Gemini Neon.

VERDICT: simplest
