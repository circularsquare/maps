# T-6933 plan: "No room for crossovers" says turnback only at a real turnback

**Call made mid-build, 12-18 02:08 (orchestrator, to t6933):** Opus review of this build: PASS (artifacts/trainworld/claude-reviews/t6933b.md). Run the full Rust suite (agent_cargo.py test --full) and the gates, and report. A failing test: fix your own code and carry on; ask (question.py) before changing a test's expected result, loosening a check or changing a rule.

**Calls:** 12-18 design round after the Opus review FAIL (artifacts/trainworld/claude-reviews/t6933.md). What changed
and why: `no_room_stops` becomes one rule with no run-index arithmetic (the tree had two different "is this a run end"
tests in one function); every place that makes the issue's station pair uses it, including the failed slot lookup in
`lay_candidate` (it called `stops_beside` directly) and the station-edit fallback in stations.rs (it still says
"turnback at" for a through stop); the turnback test walks to the nearest **stop of the line**, not the nearest
platform, which also closes the review's gap (a far turn running past an unserved platform beyond the end stop); the
test asserts `no_room_stops` itself, folded into R80's t6390 fixture, and R80's cell goes back to master (t6313 back,
nothing added). The earlier mid-build calls (12-17 21:51 and 22:08) were about a reach_tests.rs refusal fixture that
could not be built; that test is gone and this plan replaces them.

Written 12-17 against master 6ddeb4219, rewritten 12-18 against master f2119bad0 and tree t6933 (working tree on
ed07ba31b). Paths are under `trainworld/sim/src/track/` unless they start with `app/`. Nothing here was run.
Diagnosis: notes/discord-seoul-refusals-2026-12-17.md, fault 2.

## Simplest model and invariant
- **Invariant:** a `NoRoomForCrossovers` refusal has from == to only when the crossover is a reversal whose nearest
  stop of the line, walking the cycle back and walking it forward from the crossing, is the same stop, and that stop
  is the first or last stop of one of the line's runs. Every other refusal names two different stations
  (`stops_beside`), or one and `u32::MAX` where no second exists.
- The app already reads from == to as "turnback at", two names as "between", and a missing name as the plain text
  (`noRoomForCrossovers`, app/src/game/issues.ts:134-143). So the fault is only in which pair the sim builds. No app
  change, no new format, no new text.
- **One owner:** the pair is made in exactly two places on master (all others pass it through, grep below):
  `lay_candidate`'s Err (wasm/turns.rs) and the station-edit fallback (wasm/stations.rs:1573). Both go through the
  rule: `lay_candidate` calls `no_room_stops` on every failure exit; stations.rs has no crossing to walk, so it uses the
  same end-stop test (`ends_line`) on the edited station: (node, node) if it ends the line, else (node, `u32::MAX`).
- **Why the review's model, with one change:** its rule (same nearest platform station both ways, and an end stop)
  is right and is one predicate. Walking to the nearest *stop of the line* instead of any platform station is the same
  cost and answers the actual question ("whose turnback is this?"): an unserved platform between the end stop and a far
  or lent turn point no longer hides the end stop. `stops_beside` keeps platform stations: it answers a different
  question (which stations the spot lies between, for the player to find it), so the two walks are not copies.
- **Why the end-stop test is needed and the index test is not:** a reversal partway along a run (the proposer running
  in behind a through stop's platform) has the same stop both ways but is not a turnback; the end-stop test catches it.
  A turnback past the platform reverses on bare track inside run 1, so `i + 1 == runs[0].len()` misses it; the stop
  walk finds the end stop one entry back. Stops come from the stored stop lists already passed to `lay_candidate`
  (`runs.runs`, the pending edit's stops), so no new state.
- **Why not `run_turns`** (net/validate.rs:771, which owns run-end turns for timing): it needs the serve-walk visits;
  far heavier for naming a refusal, and the stop walk now gets the far-turn case right too.
- **Track rules:** the preamble's "refused with its reason" and R80's refusal (`lay_candidate` is in R80's code
  column). Rows added: none. Rows removed: none. Rule text changed: none (R80 is at 27 of 30 words).

## Changes
- **wasm/turns.rs**
  - `crossing_at(net, all, c)` and `stops_beside(net, all, i)`: keep as in the tree, signatures unchanged.
  - New free fn `ends_line(stops: [&[u32]; 2], st: u32) -> bool`: `st` is the first or last stop of a non-empty run.
    (Not `runs::open_ends`: it skips loops and reads `RunStop.serves`; the cycle's stops are nodes.)
  - `no_room_stops(net, stops: [&[u32]; 2], all, i) -> (u32, u32)`: replaces the tree's version (which takes
    `&Cycle`). If entries `all[i]`, `all[i + 1]` (wrapping) run opposite ways: walk `net.path_nodes(..).1` back from
    `i` and forward from `i`, both including `i`, at most one lap each, to the first node that is in either stop list;
    if both find the same node and `ends_line(stops, it)`, return (it, it). Otherwise `stops_beside(net, all, i)`.
    No index arithmetic on `runs[0].len()`, no `platform_len` in the turnback test.
  - `lay_candidate`: every failure returns `Err(no_room_stops(&self.w.net, runs.runs, &all, i))`: the failed slot
    lookup, `lay_turn` false and `lay_on_part` false. Simplest shape: one `laid: bool` from the three branches and one
    exit at the end, so a later branch cannot skip the rule.
- **wasm/stations.rs `lengthen_op`** (:1573, pre-existing): `relay.err().unwrap_or((node, node))` becomes
  `unwrap_or((node, if ends_line(stops, node) { node } else { u32::MAX }))`, `stops` the line's stop nodes
  (`run_stop_nodes`, net/cycle.rs, on its LineData). This branch runs when nothing was refused but the runs don't join
  (the proposer's room gate dropped every candidate, T-6932's territory): an end stop keeps "turnback at", a through
  stop gets the plain "No room for a crossover here." instead of a wrong "turnback at".
- **net.rs** `Issue::NoRoomForCrossovers` doc line (tree has one): "`from == to` only for a turnback at one of the
  line's end stops; `to == u32::MAX` names no second station."

## Places that build `Issue::NoRoomForCrossovers` (grep on master f2119bad0)
- Origins of the pair: wasm/turns.rs:305, :324-326, :329 (`lay_candidate`'s three Err exits) and wasm/stations.rs:1573.
- Builders of the issue, all passing the pair through unchanged:
  - wasm/crossovers.rs:1484 (`run_line_turnbacks_core`, from `lay_line` at :1478);
  - wasm/crossovers.rs:1993 (`finish_placer`, from `PlacerOutcome::NoRoom` made at :1975 out of `lay_input` at :1959);
  - wasm/platforms.rs:959 and wasm/lines.rs:1138 (from `PlatReach::NoRoom`, made at platforms.rs:1098 from the
    placer and at :584 `reach_of` from the issue);
  - wasm/stations.rs:1574 (`lengthen_op`, pair from :1573).
- Readers: wasm.rs:606 kind string; copy.rs:98; platforms.rs:38 (hover numbers); app issues.ts:134-143, :184-187,
  stopMarkers.ts:526, lineTool.ts via `refusalText`; clockEdits.ts:493 (presence only). Ignored `lay_line` results:
  crossovers.rs:2046, mend.rs:245, :328, turns.rs:631, detour.rs:105. Owner of all: track-rework (this task).
- Tests that read the pair: reach_tests.rs:259 (`t6340_short_room_squishes_then_names_the_station`) expects `n:n`
  for an end station's turnback past its platform: stays, now via the stop walk. crossover_tests.rs:269 expects no
  refusal: unaffected.

## T-6932
- `crossing_at` and `stops_beside` keep their signatures. `no_room_stops` changes to take the stop lists
  (`[&[u32]; 2]`) instead of `&Cycle`. T-6932's `short_room` must return `no_room_stops(net, inp.runs().runs, &all, i)`
  at the short candidate's crossing, not `stops_beside` (its own check, item "run-end turnbacks in short_room", asks
  for this). When T-6932 later reaches station edits, `short_room` can replace stations.rs's `ends_line` fallback.

## Deletes
- From the tree's `no_room_stops`: the index test (`i + 1 == cycle.runs[0].len() || i + 1 == n`), the second
  `platform_len == 0` branch with its own walks and `run_end` closure, and the `&Cycle` parameter (and its import if
  nothing else uses it).
- The tree's test `t6933_stops_beside_names_stations_either_side` (turns_tests.rs:788-807): its claim moves into t6390.
- The tree's edit to R80's Check cell in docs/track-rules.md: the file goes back to master's text exactly.
- `near` and the `stops` closure (already gone in the tree).

## What the player will see
- Daebang on line 14, before: "No room for a turnback crossover at Yongsan." After: "No room for crossovers between
  Noryangjin and Yongsan." (the stations either side of the spot; which two depends on the save).
- Yongsan on line 14 (a through stop), before: "No room for a turnback crossover at Yongsan." After: "No room for
  crossovers between Yongsan and Seoul." (or the station before it).
- A real turnback, at the end stop's platform or past it: unchanged, "No room for a turnback crossover at {station}."
- Lengthening a through stop until a line breaks (automatic crossovers on), before: "No room for a turnback crossover
  at {station}." After: "No room for a crossover here." Lengthening an end stop: unchanged.
- New player text: none. All three strings are already in the game (reused): en.json `issues.noRoomForTurnback`,
  `issues.noRoomForCrossoversBetween`, `issues.noRoomForCrossover`. No changelog item (only an alert's wording).
- **Not asked for:** nothing added. The station hover for these clicks still shows the bulk tier; T-6932 fixes that.

## Edit time
- Nothing on the success path. On a refusal, two walks of at most one lap with a stop-list lookup per step
  (stops times entries, a few thousand comparisons on a big line), only after the placer already failed; dry-click
  hovers that end in this refusal pay the same.

## Derived state
- None. The stops are the pending edit's stored stop lists; the stations are read from the cycle being laid.

## Production files
- `trainworld/sim/src/track/wasm/turns.rs#lay_candidate#crossing_at#stops_beside#no_room_stops#ends_line`
- `trainworld/sim/src/track/wasm/stations.rs#lengthen_op`
- `trainworld/sim/src/track/net.rs#Issue`

## Done command and tests
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `node trainworld/checks/gates.mjs --change fix`
- **Test:** fold into `t6390_a_line_turns_back_past_the_platform` (wasm/turns_tests.rs:150, already in R80's Check
  cell). Its fixture is exactly the shape: line A (1500) to B (3000) passing platform station C (2860) without
  stopping, turning back past B's platform. After its existing asserts, build `all` = `line_path(0)` then `back_path(0)`
  and `stops` = `[&[A, B], &[B, A]]` (or the line's own stop nodes), then assert:
  - at the reversal past B (the `i` where `all[i]`, `all[i + 1]` share a piece and run opposite ways, nearest B):
    `no_room_stops == (B, B)`: a real turnback past the platform;
  - at the wrap reversal at A: `(A, A)`;
  - at the run-0 entry whose `path_nodes(..).1` is C (a through station, the Yongsan shape): `(A, C)`, and at the
    run-1 one: `(B, C)`: never `(C, C)`;
  - at the same reversal past B with stops `[&[A, C], &[C, A]]` (so B is not an end): a pair with from != to: a
    reversal that is not at an end stop is never named a turnback.
  If a value comes out different from these, stop and report the fixture's actual pair before changing an expected
  result. `t6340` keeps `n:n`.
- **Track rules:** no new test name, so no Check cell grows. t6313_a_line_turns_back_past_a_junction goes back under
  R80 (it proves R80's placement past a junction, and the tree's swap left it in no row); R80's cell is master's.
- Budget: "Trip figures, sim", no `--full` (no route or capacity moves); no figure diff.

## Goals
- Refusal text only; no new refusal. Track 4 and 9 (refusal lists) are about drawing track and placing stations, not
  stop clicks; Track 8 gets no new row. Performance 1 and 2: no new work on the success path. No goal gets less true.

## Estimate
- On the existing tree: about 25 changed lines in turns.rs and stations.rs, minus about 20 (the tree's second branch
  and its test), plus about 15 test lines in t6390, and one docs revert. With one `agent_cargo.py test` run and the
  gates, **20-30 min** for a **Neon** builder (sim only).

VERDICT: simplest
edit time ok
derived state: none
visible: through-stop refusals name the stations either side; a through stop lengthened past room says the plain text; real turnbacks unchanged
