# T-6933 plan: "No room for crossovers" says turnback only at a real turnback

**Call made mid-build, 12-17 21:51 (orchestrator, to t6933):** Diagnosis by Opus (read trainworld/notes/T-6933-diagnosis.md in your tree first): your code is right; the test's fixture is at fault. Tightening the gaps also blocked the fixture's own move of the express onto the other track, so the test failed in its setup. Change only t6933_through_crossover_refusal_names_both_stations, in the order the diagnosis gives: add Mid at 120 m, move both stops to the express track while Mid is still 120 m, then set Mid to 280 m, then finalize and add_stop(l, mid); keep half_gap and the asserts as they are. If setting Mid to 280 m is refused because of a leftover crossover, assert line_crossovers is empty after the moves and report instead of retuning. Then run your full tests (agent_cargo.py test --full) and report. A failing test otherwise: fix your code and keep going; ask before changing any test's expected result, loosening a check or changing a rule.

**Call made mid-build, 12-17 22:08 (orchestrator, to t6933):** Thanks, the assert did its job: the moves onto the express track leave crossovers, so the setup can't be done by moving stops. Build the line on the express track from the start instead: place the line's end stops directly on express_key's platforms when you create it (no platform_stop moves, so no lane-change crossovers), assert line_crossovers(l) is empty, then set Mid to 280 m, finalize_line_crossovers, add_stop(l, mid), existing asserts unchanged. One try: if the line can't be created on that track directly, stop and report which call refuses. Also add the test's name to the docs/track-rules.md Check cell the gate asks for (t6902 is not editing it now; docs never clash). Then agent_cargo.py test --full and report.

Written 12-17 against master 6ddeb4219. Paths are under `trainworld/sim/src/track/` unless they start with `app/`. Nothing
here was run. Diagnosis: notes/discord-seoul-refusals-2026-12-17.md, fault 2.

## Simplest model and invariant
- **Invariant:** a `NoRoomForCrossovers` refusal names the two stations either side of the spot the crossover needed,
  read off the line's own cycle; it names one station twice (from == to) only for a turnback at the end of a run.
- The app already reads from == to as "turnback at" and two names as "between" (`noRoomForCrossovers`, app/src/game/issues.ts).
  So the fault is only in what `lay_candidate` (wasm/turns.rs) returns, and the fix is there. No app change, no new
  format, no new text.
- Today `lay_candidate` returns (station, station) in three places, two of them wrong:
  - the slot lookup fails (`recs.slot_of`): (station, station) for any crossover;
  - the stops-either-side walk (`near`) reads the *end* node of the crossover's entry both ways, so for a through
    crossover whose piece ends at a station (Yongsan) both walks stop there: (Yongsan, Yongsan);
  - the turn branch at a station with a platform: right only when that reversal is at a run end.
- **Why nothing simpler works:** changing only the app (treat from == to as "between X and X") prints nonsense; adding a
  turnback flag to the issue is a second piece of state that must agree with from/to, and every reader of the kind
  string and `PlatReach::NoRoom` would carry it. The pair already encodes it; make the sim keep the encoding true.
- **Track rules:** this is the preamble's "refused with its reason" and R80's refusal (`lay_candidate` is in R80's code
  column). Rows added: none. Rows removed: none.

## Changes
- **wasm/turns.rs**
  - New free fn `crossing_at(net, all, c)`: the index where cycle entries `all` cross candidate `c` (the `at` search now
    inline in `lay_candidate`). T-6932 reuses it.
  - New free fn `stops_beside(net, all, i)`: the nearest station with a platform behind the start of entry `all[i]`'s
    part (walking the cycle back from i) and the nearest at or ahead of its end (walking forward from i), so a through
    crossover on a piece that ends at Yongsan gives (the station before, Yongsan). A station is either an entry-end node
    with `platform_len > 0` or a station anchored on the part (`anchors_by_record`); the builder checks which form the
    Seoul stations take (node 91 is Yongsan) and covers both. Where the forward walk would find only the backward
    station again (a one-station loop), `to` is `u32::MAX`, which the app already shows as the plain "No room for a
    crossover here." It replaces `near` and `stops`.
  - `lay_candidate`:
    - the failed slot lookup returns `stops_beside`;
    - the turn branch returns (station, station) only when the reversal is at a run end (i + 1 is the length of
      `cy.cycle.runs[0]`, or the last entry of the cycle) and the station has a platform; every other reversal (one
      partway along a run, such as running in behind a through stop's platform) returns `stops_beside`;
    - the through branch returns `stops_beside`.
- **net.rs** `Issue::NoRoomForCrossovers`: one doc line on the variant: from == to is a turnback at that station.

## Readers of what moves (lay_candidate's Err and the issue it becomes), by grep
- turns.rs:513-535 `lay_input` (keeps the stops of the last refused candidate) -> crossovers.rs:1959/1975 placer
  `PlacerOutcome::NoRoom` -> crossovers.rs:1993 `finish_placer`, platforms.rs:1094 `commit_order` (stop edits).
- turns.rs:657 `lay_line` -> crossovers.rs:1478/1484 (line turnbacks), stations.rs:1571/1574 (station edits). Ignored at
  crossovers.rs:2046, mend.rs:245, :328, turns.rs:631, detour.rs:105.
- The issue: wasm.rs:606 kind string; copy.rs:98; platforms.rs:38, :580, :955; lines.rs:1138; app issues.ts:135-143 and
  :185-187, stopMarkers.ts:526 (platform hover), lineTool.ts:262 and :322 (through `refusalText`). All read the pair
  as they do now. Owner of all: track-rework (this task).
- Tests: reach_tests.rs:259 expects `n:n` for an End station's own turnback: stays (a run-end reversal at a platform).
  crossover_tests.rs:269 expects no refusal at all: unaffected.

## Deletes
- `near` and the `stops` closure in `lay_candidate` (replaced by `stops_beside`). Nothing else.

## What the player will see
- Daebang on line 14, before: "No room for a turnback crossover at Yongsan."
  After: "No room for crossovers between Noryangjin and Yongsan." (the stations either side of where the crossover
  goes; which two depends on the save, these are the likely ones).
- Yongsan on line 14 (a through stop between Yeongdeungpo and Seoul), before: "No room for a turnback crossover at
  Yongsan." After: "No room for crossovers between Yongsan and Seoul." (or the station before it).
- A real turnback (a line ending at a station with no room behind its platform): unchanged, "No room for a turnback
  crossover at {station}."
- New player text: none. Both strings are already in the game (reused, en.json `issues.noRoomForCrossoversBetween`,
  `issues.noRoomForTurnback`). No changelog item (only an alert's wording).
- **Not asked for:** nothing added. The station hover for these clicks still shows the bulk tier (a dry click that
  ends in this refusal sends tier -1); T-6932 fixes that, since it adds the same refusal on more clicks.

## Edit time
- No new work: `stops_beside` replaces `near` (the same walk, at most one lap of the cycle), and runs only when the placer
  already failed. Hovers' dry clicks do nothing more.

## Derived state
- None. The stations are read from the cycle being laid.

## Production files
- `trainworld/sim/src/track/wasm/turns.rs#lay_candidate#crossing_at#stops_beside`
- `trainworld/sim/src/track/net.rs#Issue`

## Done command and tests
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `node trainworld/checks/gates.mjs --change fix`
- **Test** (in wasm/tests/reach_tests.rs, beside `t6340_short_room_squishes_then_names_the_station`), one fixture:
  scene 9 `straight(3, ...)` from wasm/tests/scenes.rs, with the middle station's platforms on two of the three tracks
  (`Build::station`'s count, as scene 5 `four_track` sets it) and lengthened until less than the tightest S is left at
  its ends (the squeeze `t6340` does with `least`); an express line on the third track passing it. Adding the middle
  station to the express refuses with `NoRoomForCrossovers:{l}:{a}:{b}`, a != b, the stations either side of the
  crossover's spot. `t6340` keeps `n:n`.
- If the fixture's refusal comes out as `LinePath` (the proposer finds no candidate at all), that is T-6932's case:
  move the shape there and build the T-6933 test on a 4-track squeeze instead; stop after 2 tries and report the shape.
- Budget: "Trip figures, sim", no `--full` (no route or capacity moves); no figure diff.

## Goals
- Refusal text only; no new refusal. Track 4 and 9 (refusal lists) are about drawing track and placing stations, not
  stop clicks; Track 8 gets no new row. Performance 1 and 2: no new work. No goal gets less true.

## Estimate
- About 40 changed lines plus one test. T-6340's builder runs (a similar refusal in turns.rs, Astra 6.7 min plus two
  short Opus runs, agent-tokens.jsonl) suggest **25-35 min**, builder **Neon** (sim only).

VERDICT: simplest
edit time ok
derived state: none
visible: two refusals name the stations either side instead of "turnback at Yongsan"; real turnbacks unchanged
