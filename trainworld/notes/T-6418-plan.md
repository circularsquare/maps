# T-6418 plan: passing tracks added at an end station show as added

**Mid-build call (orchestrator 10, 12-13 13:15, review artifacts/trainworld/claude-reviews/t6418-review.md, PLAN CHANGE settled: yes):** the joins-on-one-side, ends-on-the-other case counts as passing tracks only when the station has more than 2 tracks, the same threshold as the button's guard (passing.rs:42). A 2-track terminus fed by a single track, both tracks two-way, has no passing tracks yet.

Read-only plan, written 12-13 against master 72ad2a515. Nothing was run. Paths are under `trainworld/sim/src/track/`
unless they start with `app/`, `docs/` or `wiki/`. Triage: notes/triage-2026-12-13-players.md item 2. Her 12-13: "it
should show the statin as having passing tracks so it stops adding more."

## First step (about 10 min): show the fault on master
Write the new test (below, `t6418_end_station_passing_tracks_count_once`) before any code change and run
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6418`. On master it must fail at "state after the
first click": `station_passing_state` is 0 and the second `add_passing_tracks` is accepted (4 tracks become 6). If it
passes on master, stop and report: the cause is elsewhere.

## Simplest model and invariant
- **Two questions, two owners, one walk.**
  - "Can a stopped train be overtaken here?" is `Network::passes_beside` (capacity, overtakes). Unchanged: a train can
    only pass where the two tracks part behind and meet ahead.
  - "Does this station have passing tracks?" is `Network::station_passing_state`, its one owner, read by the panels,
    by the button's guard (`passing_windows`) and by Construct (`links.rs`). Today it asks the overtake question, which
    can't be true at a dead end: the new tracks run into the buffer and never meet ahead.
- **Invariant (I-6418):** a station has passing tracks when, for each way its piece runs, a track of that way and
  another of the same way **join on one side, and on the other side join too or both end**. Adding passing tracks
  always makes this true (the new tracks meet the old at every cut by `Auto`'s rule, and at a dead end both end), so
  after one click the state is planned or built and the button stops.
- **One walk, three answers.** The side walk inside `passes_beside_track` (`meet`) returns a small enum instead of a
  bool: Joins (they reach a common track within `PASS_REACH` nodes), Ends (neither has a move onward), Parts
  (anything else). `passes_beside_track` keeps "Joins both sides"; a new sibling for the station reads "Joins or Ends
  on each side, not Ends on both". No second boolean, no end-station branch.
- **Nothing stored.** The tracks are the record, as since T-3972 ("Nothing is marked: overtakes read the tracks").
  A stored flag on the station was ruled out: every track delete, split, join, undo and old-save load would have to
  repair it, and old saves have no flag to read.
- **Why nothing simpler works.** Counting platform tracks against the tracks beyond (the triage's idea) is a new
  measure that junctions and joints across pieces confuse; dropping the meet-ahead test in `passes_beside_track` would
  move capacity figures (overtakes at dead ends). The enum keeps both readers on one walk.

## The intermediate-station follow-up
- Same rule, as far as the code shows. At a mid-line station every cut is a plain joint, or the piece end at a
  junction, and the new tracks join every same-way track across by `Auto`'s rule while the old track joins its own
  partner, so both sides Join. The one shape where a side doesn't Join is a side where the tracks end, which the new
  rule covers. I found no mid-line shape that still reads "none" after a click.
- Without the acquaintance's save this can't be confirmed. If one comes, it is a new check, not part of this task.

## Changes
- **compile.rs**
  - New `enum SideMeet { Joins, Ends, Parts }` beside `PASS_REACH`.
  - `passes_beside_track`: its `meet` closure becomes a method `side_meet(e, t0, t1, dir, ahead, include_planned)`
    returning `SideMeet`; Ends when both move lists are empty at the same step. `passes_beside_track` keeps its
    meaning (Joins both sides).
  - New `passing_pair_track(e, t0, dir, include_planned)`: another laid track of the same way with each side Joins or
    Ends and not both Ends.
  - `station_passing_state`: `has` and `has_planned_pass` call `passing_pair_track` instead of `passes_beside_track`.
    Doc comment states I-6418.
- **passing.rs** `passing_windows`: no code change; its guard (`ps > 0 && node_tracks > 2`) now refuses the second
  click. Fix the module doc's "Nothing is marked" line only if it names the overtake test as the station's test.
  `outer_plat_ops` stays on `passes_beside_track` (it moves stopping lines for overtakes; at a terminus none happen).
- **wasm/tests/reach_tests.rs** new test `t6418_end_station_passing_tracks_count_once`, on `terminus_track(3000.0)`
  with the end station placed as `t6315_click_short_of_a_loose_end_places_an_end_station` does (x 40). It must show:
  state 0 and a finite quote before; after `add_passing_tracks`, state above 0, `passing_cost` NaN, a second
  `add_passing_tracks` refused and the station's piece still at 4 tracks; after `construct_all`, state 2 and still
  refused.
- **docs/track-rules.md**, Stations and platforms: one new row at the next free number: "A station has passing tracks
  when each way it serves has two tracks joining on one side and joining or both ending on the other." Code
  `compile.rs` `station_passing_state`, `passing_pair_track`; check the new test.
- **wiki/station-upgrades.md** "Passing tracks": add "At an end station they add two more platforms; nothing
  overtakes there." (wiki text is not reviewed, but keep her voice).

## Readers, from a search
- `station_passing_state` (owner: compile.rs:925):
  - sim: passing.rs:41-42 (guard); wasm/links.rs:219-220 (Construct runs `outer_plat_ops` where it is 1);
    wasm/upgrades.rs:142-143 (API).
  - app: workers/clockQueries.ts:33, :38; game/upgradeRules.ts:14, :29, :40, :50, :56, :123;
    ui/inspector/StationUpgrades.tsx:63-86; ui/inspector/CrowdingUpgrades.tsx:234-271.
  - tests: overtake/tests.rs:263-276, :448-454, :575-588, :621-628; wasm/addtrack_tests.rs:726;
    wasm/spread_tests.rs:2528-2529; wasm/trackflip_tests.rs:444 (`t4765_an_aa_anchor_takes_passing_tracks`: an A A
    double between plain doubles, both sides Part, so still offered).
- `passes_beside_track` / `passes_beside` (owner: compile.rs:883-921, unchanged meaning): compile.rs:951, :967 (move
  to the new sibling); passing.rs:337; overtake.rs:44; capacity.rs:570, :578, :583; overtake/tests.rs:802.

## What the player will see
At an end station, Add passing tracks lays two more tracks once, as at a through station. The station panel and
the crowding panel then show passing tracks as on (planned until constructed), and the button is not offered again,
so no more tracks are charged. An end station whose platform tracks already join into fewer tracks on the line side,
such as a quad end station fed by a double, also shows passing tracks as on and is not offered them, as a quad
through station fed by doubles at both ends already is. Through stations are unchanged, and overtaking and line
capacity don't change anywhere. No new player text.

## Edit time and derived state
- Edit time ok: the same walk per station, no new scans; the panel calls it once per station as now.
- Derived state: none.

## Deletes
- The `meet` closure in `passes_beside_track` (replaced by `side_meet`).

## Production files
- trainworld/sim/src/track/compile.rs#passes_beside_track#station_passing_state#SideMeet#side_meet#passing_pair_track
- trainworld/sim/src/track/wasm/tests/reach_tests.rs#t6418_end_station_passing_tracks_count_once
- trainworld/docs/track-rules.md
- trainworld/wiki/station-upgrades.md
- Read only: passing.rs, wasm/links.rs, app/src/game/upgradeRules.ts.

## Done command, budget, builder
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (the overtake tests must pass unchanged: capacity is
  untouched), `node trainworld/checks/gates.mjs --change fix`.
- Budget row "Trip figures, sim" without `--full` (routes and capacity don't move); no figure diff needed, since
  `passes_beside` is unchanged. No game run.
- Changelog: one raw item, area stations, `--fix`, `--note "beta only"`: passing tracks added at an end station
  show as added and aren't offered again.
- Overlap: T-6416 and t6405 touch compile.rs (other functions); launch after t6405's tree lands or check the
  functions at launch.
- Builder: Gemini Neon. Estimate **35-45 min**: about 50 changed lines plus one test, like T-6114's second run (54 min
  launch to landing, +74/-111) and smaller than T-6276 (+91/-58).

VERDICT: simplest
edit time ok
derived state: none
visible: end stations stop re-offering passing tracks; quad end stations fed by a double show passing tracks as on
gaps: the acquaintance's intermediate case is unconfirmed without a save
