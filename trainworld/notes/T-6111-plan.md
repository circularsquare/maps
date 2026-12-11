# T-6111 plan: ghost crossing links (grey X marks) on lines 4, 2 and 17

Written against master b3ed93199, read only. Paths are under `trainworld/sim/src/track/` unless they start with
`trainworld/`. Her save was read with a scratch copy of readsave.py and loaded into the track model in Node (her
build's WASM from .tw-snap; the 16:42 12-10 build, before T-6098) to list `leads_at` (`track_rows`). No game run.

## What her save shows (corrects the brief's read)
- **The crossovers are fine.** All 91 crossover singles on her save are `Join::Link` at both ends, each end paired
  with exactly one track. None is joined "to both tracks".
- **The X is a pair of leads between the two tracks of a double that carries on as a double**, at nodes where a
  third piece also meets (a crossover end or a branch single). Each is `leads_at`'s second branch (multi-track to
  multi-track, "an old save's junction"), e.g. node 449: from piece 331 along 332, -2 m to +2 m and +2 m to -2 m.
  On lines 2, 4 and 17: nodes 300, 303, 402, 449, 450, 451, 454, 458, 460, 494, 503, 505. Also 817 and 821 (lines
  37 and 39).
- **They draw real stored moves.** Node 449's pairs went from `331.0-332.0, 331.1-332.1` on day 97 (bastioni save) to
  all four `331.i-332.j` on day 105. 402, 450, 451, 454, 458, 460, 494, 505 the same. 300 and 303 hold no pairs
  (Auto), and compile every end across. In both cases the corridor's track 0 is now two-way and set (`w3s`; day 97:
  `w2`), so ways no longer hide the cross moves.
- **Trains take them.** Line 2 changes track without a crossover at 450 (59 slot 1 to 332 slot 0), 454, 303 and
  300, line 17 at the first three (pieces running the same way, slot changes). A hidden crossover at each such node.
- **How it got there.** A track made two-way along a corridor (D5's exact-stop flip, `platforms.rs`
  `flex_way_ops_for`, or Reverse, `oneway.rs` `set_tracks_way`) calls `oneway.rs` `way_conns`. That pairs the changed
  track with every end `Auto` connects across (T-4949, on purpose: "so lines keep running as at old saves'
  junctions"). `net/conns.rs` `auto_rank` ranks track for track only at a node of exactly two ports. Where a
  crossover or branch single makes a third port, `Auto` connects every end across, so the double gets a full X.
- **Not T-6098.** T-6098 changed only `leads_at`'s single-track branch. The X comes from the multi-track branch,
  unchanged since before it. The 16:42 build (before T-6098) draws the same X at nodes 817 and 821 on the day-97
  save. Its new leads on her save are one each at 404, 408, 417, 419 (passing-loop ends) and four at 623 (line 18).
  Putting T-6098's gate back would not remove one X, and hiding leads would break R9 while trains still take them.
  So the fix is in the stored joins and the rule that writes them. T-6098 stays.

## Simplest model and invariant
- **Invariant (R13, R9):** at any node, two pieces with the same count of 2 or more tracks on opposite sides meet
  track for track (rank to rank across the node, as `auto_rank` does at a plain joint), whatever else meets there.
  A train changes track only on a crossover single. So no stored pair and no compiled move joins different ranks
  of two such pieces, and `leads_at` never draws a lead from one along the other.
- **Store once:** the rule lives in one place, `auto_rank`. Everything that writes or reads `Auto`'s connections
  goes through `connector`: the compile (no ids), `convert_node`, `way_conns`, `loop_link_ops`. All of them follow
  without their own change. Old saves' stored cross pairs are dropped once on load by the same rule.
- **Why nothing simpler works:** drawing the leads differently leaves the hidden crossovers that trains use. Fixing
  only `way_conns` leaves 300 and 303 (Auto, no pairs), and old saves' pairs that `convert_node` wrote. Narrowing to
  "the one same-count piece across" leaves double junctions (503, 516) cross-paired, and needs geometry.
- **Cost:** this reverses T-4949 and the A A part of T-4772. A reversed or two-way track is no longer fed at a
  branch by both tracks across. A line reaches it through crossovers, which the proposer lays (D1) when its cycle
  needs them. That is a rule a player reasons about (how lines route): the orchestrator files an ack.

## Steps
1. **`net/conns.rs` `auto_rank` / `connector`:** keep the two-port rule as it is. Add: at a node of 3+ ports, the
   ends of any two pieces on opposite sides with the same track count (2 or more) connect only rank to rank (order
   by `pos` within each port). Ends of other pieces (singles, different counts) connect as now: every end across,
   joins and ways deciding, explicit pairs first. Reword the doc of `auto_rank` and the module doc.
2. **Load step, `net/conns.rs` (new `Network` fn, e.g. `drop_cross_pairs`):** for each node with pairs, keep a
   pair between ends of two such pieces only where `connector(.., false)` connects them. It returns the nodes it
   changed. It is called in `wasm/saves.rs` `load` after `decode_at` and before `TrackWorld::loaded` (node ports are
   built by then; `fold_links` reads them). It runs on every load and does nothing on a save written after this
   landing. No save level.
3. **Lines on dropped moves, `wasm/saves.rs` `reroute_against_ways`:** its test widens from "an entry runs against
   its way" to "or its route check fails (`check_line`) and its path or return passes a node step 2 changed or one
   with no pairs and 3+ ports". Same handling: `on_track`, else left broken (as now).
4. **Stop rule (real saves):** add an ignored test in `wasm/mend_tests.rs` (`t6111_her_day105_crossover_nodes`, path
   from env `T6111_SAVE`, as `T6098_BASTIONI`). It loads her save, then prints the pairs dropped per node, the lines
   rerouted (old and new path pieces at 300, 303, 450, 454), and the lines left broken. It asserts no `Lead` whose
   piece and single both have the same count of 2+, and no new I1/I5 break (`load_breaks`). Run it and
   `t5531_real_saves_hold_invariants` (NYC, Tallinn). **Stop and report the printout** if any line ends broken that
   ran before, on any of the three saves. Lines 2 and 17 not reaching their stops on track then goes to her.
5. **Delete the second copy:** `bundle_ways.rs` `through`'s fallback ("where it connects to several ... the i-th
   track of the one piece across with as many tracks, counted as `auto_rank` does") can no longer be reached: a
   same-count piece across now connects one to one. `through` keeps "the one track taking its way it connects to".
6. **Tests that change on purpose** (stated here, so not an unexpected failure):
   - `wasm/trackflip_tests.rs` `t4949_a_track_reversed_past_a_junction_pairs_with_every_track_across`: renamed for
     T-6111. At X (a double, a double and the bypass single) the reversed track pairs with its own rank across
     only. No compiled move joins different ranks of W-X and X-M. `leads_at` at X returns no lead along W-X or X-M.
     Undo still gives back every byte.
   - `t4772_lines_keep_their_platforms_at_an_aa_station`: the scene turns auto crossovers on for this test, as the
     game has them. Line 2 still takes the other platform, now through crossovers the router lays. If it can't,
     stop and report.
   - Any other failing test: stop at the first, and report the test, what it expected and got (CLAUDE.md).
7. **Docs:** `trainworld/docs/track-rules.md` R13: "A crossover is an ordinary single track joining two tracks,
   laid by the player wherever it fits; pieces of the same track count meet track for track, so it is the only way
   from one of their tracks to another." Code: add `net/conns.rs` `auto_rank`. Check: the renamed t4949 test and
   the real-save test. `ends.rs` `leads_at` doc, second bullet: "pieces of different counts". `DECISIONS.md` track
   area: T-6111 reverses T-4949's feed at junctions (line 98 stays true: a reversed track keeps its own pair).
   `trainworld/docs/test-scenes.md` "Her saves": a new row (below).

## Readers (grep, master b3ed93199)
| Thing | Readers | Owner |
|---|---|---|
| `auto_rank` | net/conns.rs:172 (`connector`) | net/conns.rs |
| `connector` | compile.rs:625 `compile_node`; net/conns.rs:203 `convert_node`, :265 `bundle_pick`, :544 `home_mate`, :579 `has_track_partner`, :595 `track_partner_inner`; bundle_ways.rs:39 `node_at`; loops.rs:328 `loop_link_ops`; wasm/oneway.rs:410 `way_conns`; wasm/route.rs:1580 `carry_pick_across` | net/conns.rs |
| node pairs (`node_conns`) | written by `set_conns` (net/conns.rs:98), `fold_links` (save/decode.rs:1792); the load step is a new writer | net/conns.rs |
| `reroute_against_ways` | wasm/saves.rs:137 (`load`) | wasm/saves.rs |
| `through` rank fallback | bundle_ways.rs:48-67 (`through`, its only use) | bundle_ways.rs |

Every `connector` reader gets rank-to-rank at 3+ port nodes for same-count pieces. `bundle_pick`, `home_mate` and
the partner lookups ask "which track across carries on", which this answers more exactly. `way_conns` and
`convert_node` store fewer pairs.

## Deletes
- `bundle_ways.rs` `through`: the several-connections rank fallback (step 5).
- Nothing in `leads_at`: its multi-track branch still draws moves between pieces of different counts (quad to
  triple at her nodes 692, 693, 968).

## What the player will see
The grey X marks go from lines 2, 4 and 17 (and lines 37 and 39) on load. Lines 2 and 17 no longer jump between
the two tracks of the double at the three or four places where no crossover is built. On load they are routed again on the track
that is there: through the real crossovers near Bastioni, or on the other platform. Step 4 shows which, and stops if
either can't run. Making a track two-way or reversing it no longer joins it to the other track at crossovers and
branches. A line that needs to reach it gets crossovers from the router, as anywhere else. Changelog draft (area
track, `--fix`, note "fixes hidden switches since T-4949"): "Changing a track's direction no longer links the two
tracks of a double where a crossover or branch meets it, and the grey X marks there are gone". No other player
text.

## Edit time
`auto_rank` counts tracks per port at the node it is asked about, which `compile_node` and `connector` already
walk: no new scan. The load step reads each node's own pairs once per load. The reroute test runs per line on load
only. Nothing per edit or per preview.

## Derived state
None new. Pairs stay stored once. The load step rewrites them by the one rule, and writers obey it after.

## Production files
- trainworld/sim/src/track/net/conns.rs#auto_rank#connector#drop_cross_pairs
- trainworld/sim/src/track/wasm/saves.rs#load#reroute_against_ways
- trainworld/sim/src/track/bundle_ways.rs#through
- trainworld/sim/src/track/ends.rs#leads_at (doc only)
- trainworld/sim/src/track/wasm/trackflip_tests.rs#t4949_a_track_reversed_past_a_junction_pairs_with_every_track_across#t4772_lines_keep_their_platforms_at_an_aa_station
- trainworld/sim/src/track/wasm/mend_tests.rs#t6111_her_day105_crossover_nodes
- trainworld/docs/track-rules.md, trainworld/docs/test-scenes.md, trainworld/DECISIONS.md

## Done command and tests
- Fixture: her save, copied by the orchestrator to `artifacts/trainworld/scratch/t6111/fetched/her-helsinki-day-105.save`
  (+ `diagnostics-18.json`). test-scenes row: "X marks: doubles on lines 2, 4, 17 cross-paired at crossover and
  branch nodes after a track was made two-way; lines 2 and 17 change track there". Unit scene: trackflip_tests
  `scene()` (doubles W-X-M-Y-E, single bypass X-Y), the same shape as node 449.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6111_her_day105_crossover_nodes -- --ignored --nocapture`
  (step 4's printout in notes/T-6111.md)
- `agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture` and
  `t6098_bastioni_last_stop_round_trips` (stay at 0 breaks)
- `agent_cargo.py test --full` (routes move: her 12-08 budget row "Trip figures, sim")
- `node trainworld/checks/gates.mjs --change fix`. The orchestrator runs the NYC figure diff at landing.

## Estimate and builder
About 90 min: about 40 for steps 1-3 and 5, the rest for the real-save runs, the two tests and the full suite.
Similar: T-5880's invariant fix 68 min, T-6098's plan 70 (notes/agent-tokens.jsonl). If step 4 stops: about 45.
If more than t4949 and t4772 fail, it stops at the first. Builder: Gemini Neon (track work).

## Also seen (not this task)
Node 623 (line 18): linked singles 529 and 531 and double 528 each pair with both tracks of double 780 (8 pairs; on
day 97 a quad stood there and each paired once). T-6098 now draws four crossing leads there. Rule 1 drops 528's
cross pairs. A linked end paired with two tracks is a different fault (a link means one track). Worth a task only if
she sees it on line 18; the orchestrator can ask.

VERDICT: simplest. One rule in `auto_rank` that every writer already reads, a load step by the same rule, and one
deleted copy. The cost is reversing T-4949's hidden feed, which goes to her as an ack.
