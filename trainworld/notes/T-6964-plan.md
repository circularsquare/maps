# T-6964 plan: a room refusal at a line end reads as one station, by design

Written 12-18 against master 9457597eb and tree t6934 (T-6934 not landed yet; this plan is {after:T-6934}, since the
test it edits exists only in that tree). Paths are under `trainworld/sim/src/track/` unless they start with
`trainworld/`. Read-only: nothing here was run. Sources: notes/T-6934-diagnosis.md, the t6934 tree's notes/T-6934.md
"Before rerun 10", notes/T-6933-plan.md (owner of the pair rule), notes/T-6932-plan.md.

## How the message reads today
- The app never shows a name twice. `noRoomForCrossovers` (app/src/game/issues.ts:134-142) reads `from == to` as a
  turnback: en.json `issues.noRoomForTurnback`, **"No room for a turnback crossover at {station}."** Two names give
  "No room for crossovers between {from} and {to}."; a missing name gives "No room for a crossover here." All three
  hover and alert paths go through that one function (stopMarkers.ts:532, :1167, :1307; issues.ts:186).
- So T-6934's fixture (line A to C on the express track, click B, whose 400 m platform leaves no room for a crossover
  beside it) shows **"No room for a turnback crossover at C."** (or "at A": the refused candidate's end).
- That sentence is true and already the "at X" form the goal allows. The pair (C, C) comes from `no_room_stops`
  (wasm/turns.rs), which returns one station twice only for a reversal whose nearest stop both ways is the same end
  stop of the line (T-6933's invariant; `stops_beside` alone can never return a pair with from == to, since its
  second walk skips `from`). Here the refused candidate really is that: after the crossovers beside B are out (master:
  refused by the placer; T-6934's tree: dropped by the proposer's room test), the remaining way to serve B is to turn
  back at C onto a platform track, and C's own platform fills its end piece, so that turnback has no room either.
- Master and the tree give the same pair (t6934 notes, "Before rerun 10"). The only fault is T-6934's test, which
  copied t6932's "two adjacent stations" check; the orchestrator dropped that assertion rather than pin a value.

## Simplest model and invariant
- **Invariant:** a `NoRoomForCrossovers` refusal names one station (from == to, read "turnback at X") only when the
  refused crossover is a turnback at an end stop of the line; every other refusal names the stations either side.
  This is T-6933's rule, already true on master and in the tree; nothing in production changes.
- The plan is only to make T-6934's test say what it expects: the click on B is refused with the pair (X, X), X one of
  the line's end stops A or C, never B and never two stations that are not beside each other.
- **Why nothing simpler works, and why no fix:** the task asked to "name the stations either side", but the stations
  either side of a turnback at the line's last stop are that stop and nothing (the run ends there), so "at C" is the
  only honest name for that spot. Changing which refused spot is named (the first or cheapest instead of the last) is
  a different question; it is under "Not asked for" with its cost.
- **Track rules:** the preamble's "refused with its reason" (track-rules.md line 21) and R80 (whose code column has
  `lay_candidate`). Rows added: 0. Rows removed: 0. No Check cell grows: the test is T-6934's, not named in any row
  (E25 names t6932's).

## Changes
- `wasm/tests/reach_tests.rs` `t6934_platform_filled_part_offers_no_through_crossover`, after its existing refusal
  checks (kind is `NoRoomForCrossovers`, line is `l`): parse from and to as t6932 does and assert
  - `from == to`: the refusal is a turnback at one station;
  - that station is `st_a` or `st_c` (an end stop of `[A, B, C]`), with a one-line comment: the crossovers beside B
    don't fit, so the last refused candidate is a turnback at a line end, read "No room for a turnback crossover at X".
  - The test's doc comment drops "naming the adjacent stations either side" for "naming the end stop it would turn
    back at".
- If the run gives anything else (B, or two stations), stop and report the pair and the refused candidate's kind;
  don't widen the check (trainworld/CLAUDE.md "A failing test").

## Readers of the pair (grep, master 9457597eb; owner of all: track-rework, `no_room_stops` in wasm/turns.rs)
- Made: wasm/turns.rs:365 (`lay_candidate`), :380 (`short_room`; `name_short` in the t6934 tree, turns.rs:386-392);
  wasm/stations.rs:1573-1577 (`lengthen_op` fallback, `ends_line`).
- Passed through: wasm/crossovers.rs:1484, :1993; wasm/lines.rs:1064 (tier 12), :1131, :1178; wasm/platforms.rs:586,
  :961; wasm.rs:606 (kind string); copy.rs:98.
- Read as text: app/src/game/issues.ts:134-142, :184-186; app/src/map/stopMarkers.ts:532, :1167, :1307;
  app/src/workers/clockEdits.ts:493 (presence only).
- Tests reading it: turns_tests.rs:183-191 (t6390, the rule itself); tests/reach_tests.rs:259 (t6340, `n:n` at an end
  stop), :483-505 (t6932, including (C, C) on B's two-way side-0 button: the same case, already pinned); this test.

## Deletes
- Nothing in production. In the test, the doc comment's wrong promise ("adjacent stations either side").

## What the player will see
Nothing changes. A stop click refused because no crossover fits near a line's last stop keeps saying "No room for a
turnback crossover at {station}." with that end station's name. New or changed in-game strings: none. Changelog: none
(test only).

## Not asked for
Nothing in the build. Ideas, a question each for Anita:
- When a click is refused for room at more than one spot, the message names the last spot tried. On T-6934's fixture
  that is the turnback at C, though the line's quickest route would cross over beside B, the station clicked. Should it
  name the spot on the quickest route instead ("No room for crossovers between A and B")? It costs one more route
  search on refused clicks (the relaxed search `name_short` already runs when nothing was refused), on the clicks
  T-6934 just made faster. About 30-40 min, wasm/turns.rs `lay_input` only.

## Goals
Adds no refusal, rollback or undone edit; Track 4 and Track 9 are untouched. No goal gets less true.

## Edit time
None: no production code changes.

## Derived state
None.

## Production files
- `trainworld/sim/src/track/wasm/tests/reach_tests.rs#t6934_platform_filled_part_offers_no_through_crossover`

## Done command and tests
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6934_platform_filled_part_offers_no_through_crossover`
- `node trainworld/checks/gates.mjs --change fix`
- Fixture: the test's own (copied from t6932's `scenes::straight(3, ...)`); no new fixture.
- Budget row "Trip figures, sim", the one test only: no `--full` (nothing moves), no WASM, no game run, no benchmark.

## Estimate and builder
- About 10 changed lines in one test. Similar: T-6340's test fix (Astra, 6.7 min), T-6933's design-round rerun (8.6
  min). With one run and the gates, **about 10-15 min**. **Builder: Gemini Neon** (sim/). If T-6934 hasn't landed,
  build in the t6934 tree or wait for it; the orchestrator could also fold this into T-6934's landing.

VERDICT: simplest
edit time ok (none)
derived state: none
visible: nothing; the line-end refusal keeps reading "No room for a turnback crossover at {station}."
