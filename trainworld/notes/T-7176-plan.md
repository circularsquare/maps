# T-7176 plan: one track of a double keeps its set way past a crossover

**Call made mid-build, 12-19 15:57 (orchestrator, to t7176):** Review passed: trainworld/notes/T-7176-review.md (on master); fix any nit in it that is a real fault. Then run your full tests (agent_cargo.py test), agent_cargo.py check and gates.mjs --change fix, and report. Ask before changing any other test's expected result, loosening a check or changing a rule.

**Call made mid-build, 12-19 16:18 (orchestrator, to t7176):** Landing stopped: the full Rust suite (agent_cargo.py test --full) on your tree, rebased onto master, has 3 failures: track::her_cases_tests::her_t5348_turn_past_crossover (her_cases_tests.rs:205), track::wasm::tests::diamond_tests::t5121_s4_non_adjacent_crossover_conflicts_only_crossed_slot (diamond_tests.rs:174), track::wasm::tests::gap_tests::one_way_marks_against_track (gap_tests.rs:102). Your earlier run was filtered, not the full suite. Your tree is rebased and its work uncommitted again. For each, read which is right, the test or your change, against the plan's invariant (one step for every track count, never into the crossover, never past a fork); fix your code where it is wrong. her_t5348 is one of her own cases: do not change its expected result. Ask (question.py) before changing any test's expected result, with the test, what it expected and got, and your read. Then run agent_cargo.py test --full and report.

**Call made mid-build, 12-19 16:20 (orchestrator, answering t7176's question 1):** Orchestrator answer: OK on (1) and (2) as setup fixes, keeping every assert. For (3) take (3a): reversing a track now reverses the whole rail the player sees, the piece holding A included, so the expected point moves to piece A's midpoint; keep auto-crossovers on, as the game lays them. In your report, say plainly for her_t5348 what a player doing her Layout 4 steps now sees differently (setting the tails two-way now also makes W..E two-way) and that one more step restores her old layout, so I can tell her. Then run agent_cargo.py test --full and report. Question: "Full suite has 3 failures, all from T-7176 carrying set_tracks_way past single crossovers (invariant holds): (1) her_t5348_turn_past_crossover (her_cases_tests.rs:205): Layout 4 calls set_tracks_way on tails x=1000 and x=5000 expecting only tails to become two-way while W..E stays one-way; now W..E becomes two-way too so trains skip the crossovers. Fix setup only (keep all asserts): include the W..E pieces as one-way in that set_tracks_way call. (2) t5121_s4_non_adjacent_crossover_conflicts_only_crossed_slot (diamond_tests.rs:174): line 160 sets d.e2 slots 0,2 west_way, which now carries past "

Planner p7176, 12-19, read-only, against master 552d3d711 (T-7117 landed as 5e6fed496; ways.rs, wasm/oneway.rs and
wasm/oneway_tests.rs unchanged since). Paths are under `trainworld/sim/src/track/` unless they start otherwise. One
landing.

**Differs from the task in two small ways.**
- The Goal says "the same run the automatic way reads". A double's automatic way is per track by the running side
  (`default_way`), with no run walk, so there is no automatic run to match. The plan reads the Goal as: one track of a
  double carries on by the same step a single's set way takes since T-7117 (`single_step`).
- A scissors (two crossovers on the same stretch of a double, crossing each other) still stops the way. Its nodes have
  four ends, and T-7112's step only passes a node with three. Folding it in changes what counts as a crossover for the
  automatic way too, so it is a separate question under "Not asked for".

## Simplest model and invariant
- **Invariant:** one step decides where a track carries on at a node, whatever its track count: the other end at a
  2-end node, else past a crossover's end (`crossover_through`), never into the crossover, never past a fork. A set
  way, the double-click pick and the automatic single run all use it.
- Today `track_trace` has two steps: single track uses `single_step`, 2+ track has its own copy of the 2-end case only.
  The doubles' copy is the whole bug. A crossover drawn on a double splits it into three pieces, and the two split
  nodes have three ends (piece before, host piece, crossover), so the 2+ walk stops there.
- **The change:** `track_trace` uses the shared step for every track count. Its own checks stay (same track count,
  not seen, `joint_slot` pairing), so slot pairing across the crossover node is read from the stored joins as today:
  `joint_slot` only looks at the host piece's slots, so the crossover's join at that node doesn't confuse it.
- **Why it already fits:** `crossover_through` looks at piece ends only, not track counts. At a double's crossover
  node, the crossover is the one `crossover_across` end (the two doubles are not `in_run`), and the two doubles sit on
  opposite sides, so it returns them. A branch off one track (a single to elsewhere, bare or joined to a line) is not
  `crossover_across`, so the step stops there, as on singles.
- **Why nothing simpler works:** `track_on_past_crossover` (net/conns.rs) also walks past crossovers, but it stops at
  every station, and a set way runs through stations (her decision 10). Using it would be a second rule for the same
  walk.
- The single-only guards in `track_trace` (`single && crossover_across(..)`) go too: a piece of 2+ tracks is never
  `crossover_across` (it isn't `in_run`), so the check is the same for every count, and the `single` flag disappears.

## Track rules (docs/track-rules.md): 0 added, 0 removed, 0 reworded
No row says how far a set way spreads. That lives in docs/track-and-service.md "A set way spreads". R12 still holds
(only ways change, no joins). Its Check column gains the new test. R65 (`agreed_way`) is unchanged: it still votes at
the stretch's two ends, which now sit past the crossover nodes, the same as T-7117 did for singles.

## Goals
No refusal or rollback is added. Track 6 ("anything you pick ... stays as you picked it"): a way set on a stretch
still overwrites the pieces it reaches, as it always has, and now the stretch is the whole track out to its forks. Same
as T-7117, no goal made less true. Track 8: no rows added.

## Changes
- **ways.rs**
  - Rename `single_step` to `track_step`. Doc: "the end a track carries on to at node `n` from end `here` ...". It is
    now the one owner of "where a track carries on". `run_through` changes only at its call site.
  - `track_trace`: one step for all track counts (`track_step`), with the `single` flag, the 2+ branch and the
    `single &&` on both `crossover_across` checks removed. Doc comment: "...and past a crossover end; never into a
    crossover", with "on single track" dropped.
  - Module doc (lines 3-5): "past crossover ends" without "on single track".
- **wasm/oneway.rs** `trace_track`, `spread_ways`, `set_tracks_way`: doc comments only. Drop "on single track" after
  "past crossover ends".
- **docs/track-and-service.md** "A set way spreads": drop "on single track" before "past a crossover's end".
- **wiki/tracks.md** "Setting a way": "A way set on a track goes along it to the junctions at both ends, carrying on
  past a crossover ..." ("single track" becomes "a track"). Then `python trainworld/tools/wiki_build.py` for `read/`.
- **docs/track-rules.md** R12 Check column: add the new test.
- `app/src/wasm/track/sim.d.ts` carries `trace_track`'s doc comment. It is generated by the WASM build. Don't hand-edit.

## Readers, from a search (master 552d3d711)
| Thing | Reader (file:line) | Owner |
|---|---|---|
| `single_step` (becomes `track_step`) | ways.rs:290 (`track_trace`), ways.rs:465 (`run_through`) | ways.rs |
| `track_trace` | ways.rs:320 (`agreed_way`, read by wasm/oneway.rs:83 `agreed_ways` and app/src/game/blueprintPick.ts:334, :356); wasm/oneway.rs:230 (`trace_track`, the double-click pick: app/src/workers/clockQueries.ts:64, blueprintPick.ts:115, app/src/map/blueprintBox.ts:602); wasm/oneway.rs:441 (`spread_ways`, read by `oneway_plan` :398, so by `set_tracks_way` :70 and `set_edges_oneway` :59; `oneway_reach` :223; `track_way_reach` :89, app/src/game/oneWay.ts:28; sim/src/bin/edit_fuzz.rs:428); tests wasm/oneway_tests.rs:190, :239, wasm/tracksel_tests.rs:46 | ways.rs `track_trace` |
| `crossover_through`, `past_crossover`, `crossover_across` | unchanged; read through `track_step` and as T-7117's review lists | ways.rs |

Every reader wants the same stretch: the edit sets it, the reach names it in the notice, the pick shows it,
`agreed_way` votes at its two ends.

## Deletes
- `track_trace`'s 2+ step (the near-copy of the 2-end case T-7117's review named).
- The `single` flag in `track_trace` and its two `single &&` guards.

## What the player will see
Pick one track of a double (One in the Select bar) and set it one way, Reverse direction or Use automatic way, where a
crossover joins it partway along. The way now runs on past the crossover, out to the junctions or track ends. The
crossover and the double's other track keep their own ways. Before, it stopped at the crossover, so the rest of that
track kept its old way. Double-clicking one track of a double picks the same longer stretch, since it reads the same
walk. A scissors still stops it. Changelog, one raw fix item (`--fix`, area track, `--note "T-7117's double cousin"`):
"Setting one track of a double one way now sets it past a crossover too, not only up to it." No new player text.

## Not asked for
- **A scissors on a double still stops a set way.** Both legs share one host piece, so the nodes have four ends, and
  `crossover_across` reads the two legs as a passing loop (two singles between the same two nodes). The fix: count a
  crossover laid on a host (`is_crossover_single`) as `crossover_across`, and let `crossover_through` set aside every
  crossover end, passing when exactly two ends are left on opposite sides. That is the same rule for any number of
  crossovers. It also changes a single's automatic run at a node where two crossovers meet it, which is rare, and needs
  a figure diff at landing. Terminal scissors are the commonest crossovers on doubles, so I'd file it as its own task
  (about 45 min). Worth it?
- The open question from T-7117's review now covers doubles too. A one-piece connecting curve from one track of a
  double to another line counts as a crossover, so a set way carries on past it. Drawn as two pieces, it stops there.
  It's her call already (T-7117's ask), nothing new.

## Edit time
No whole-world scan in a loop. At a 3-end node, `track_step` runs `crossover_through` (three `crossover_across`
calls). On a double's node those return at once: the doubles aren't `in_run`, and the crossover walks one single. It
runs only at nodes the trace reaches, once per click or pick. No cache skipped, no per-edit work added.

## Derived state
None. Set ways are stored per track (`TrackRec::way`, `set_slot_way`) by the edit, as today.

## Production files
- `trainworld/sim/src/track/ways.rs#track_step#track_trace#run_through` (`single_step` renamed; plus the module doc)
- `trainworld/sim/src/track/wasm/oneway.rs#trace_track#spread_ways#set_tracks_way` (doc comments)
- `trainworld/sim/src/track/wasm/oneway_tests.rs#t7176_double_track_way_carries_past_a_crossover_to_a_fork`
- `trainworld/docs/track-and-service.md`, `trainworld/docs/track-rules.md` (R12 Check), `trainworld/wiki/tracks.md`
  (and `wiki/read/tracks.md` from wiki_build)

## Test (what it must show)
Fixture: `api()`, a double laid by `add_route(..., 2, ...)` along y = 0 from 0 to 3000, a crossover drawn with
`test_util::draw_xo` (as her_cases_tests.rs does, e.g. 1000,2 to 1110,-2), and a single branch drawn off the south
track at 2000 to a bare end (route end on the piece, `set_route_join` as in `draw_xo`). No new scene.
- `t7176_double_track_way_carries_past_a_crossover_to_a_fork`: premise, the crossover is `is_crossover_single` and
  the double is in three pieces west of the branch. `track_way_reach` from the west piece's slot of the north track
  names every double piece from 0 to the branch node, across both crossover nodes, and none east of it. After
  `set_tracks_way` turns that track one way: every piece of the stretch has that track one way (in its own sense), the
  other track's ways are unchanged on every piece, the crossover keeps its way, pieces east of the branch are
  untouched. A second call with way 0 (Use automatic way) puts the whole stretch back on every piece.
- Existing tests (t6069 on `double_line`, t6135, tracksel_tests `leg_ways`, T-7117's two, and every
  `set_tracks_way` caller in the suite) keep their results. `double_line`'s terminal scissors have four-end nodes, so
  t6069's trace should still stop there.

## Stop rules
- An existing test's expected result or premise changes (t6069's "main meets a double-track piece at each scissors"
  is the likeliest, if the terminal scissors turn out to be two separate crossovers): stop and ask with the test,
  what it expected and got, and the trace it read (CLAUDE.md).
- `held-saves.mjs` not needed: nothing on the load path changes.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7176`, then `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `python trainworld/tools/wiki_build.py`, `node trainworld/checks/gates.mjs --change fix`
- Budget row: "Trip figures, sim" (Rust tests; routes move only when a player sets a way, so no `--full`).

## Estimate and builder
About 10 lines of code removed or changed in ways.rs, a test of about 50 lines, 4 doc lines. Similar: T-7117 (same
function, same files, 37 added and 21 removed) took 32 minutes from launch to landing. **About 35 minutes, one
landing.** Builder: Gemini Neon (track work). Overlap: T-7128's plan also edits ways.rs (`run_through`, the run
group) and oneway_tests.rs. The rename touches `run_through`'s call site, so whichever lands second rebases one line.

VERDICT: simplest
