**Call made mid-build, 12-20 20:02 (orchestrator, to t7292):** Build 2 failed review (artifacts/trainworld/review/t7292-review2.md). The plan is rewrite 3 on master: git -C C:/Users/anita/projects/maps show HEAD:trainworld/notes/T-7292-plan.md (checked: notes/T-7292-check3.md). Your tree's diff stays; add its three fixes (a dropped end row passes its outer node to the row beside it; both stop_stands_in picks step off a zero-length segment through one helper; split_row_at keeps a break only when more than SAME_S from both neighbours) and extend the W, M, E test with a line ending at M from each side. Then agent-tree.mjs rebase t7292, agent_cargo.py test, npm run check, gates, and report. Ask before changing any other test's expected result, loosening a check or changing a rule.

**Call made mid-build, 12-20 20:20 (orchestrator, answering t7292's question 1):** Yes to the first option if the row dump confirms that hop is terminal: it's the plan's rule (a dropped row hands its outer node to the row beside it) applied at a terminal, and it stays inside line_polylines_by. Don't change the I5 checks or any reader. If yet another case fails after this, stop and report it instead of adding another branch. Question: "T-7292 rewrite 3 full tests: only the new W-M case fails, line 1 node 2 run 0 branch 0 ends (2,14) not on spine. end_walk already omits the empty anchor-to-joint hop when the platform extends past the anchor piece. I propose naming the actual spine stop as the first terminal row start in line_polylines_by when that hop is empty, preserving the existing branch check. Alternatively propagate a joint-to-anchor mapping to all branch endpoints. I prefer the first if confirmed terminal by the row dump. OK?"

Rewrite 3 (12-20, second design round): the empty part stays in routing; build 2 is finished with review2's three fixes under one rule.

# T-7292 plan: no drawn line row has zero length, and nothing names a dropped one

Written 12-20 against master 63ef9cf7f (tree t7292 on 577698307; none of the files below changed on master since).
Read: review 1 and 2 (artifacts/trainworld/review/t7292-review.md, t7292-review2.md), the tree's diff (`git -C`), and
the code named below. Nothing was run. Paths are under `trainworld/sim/src/track/` unless they start with `app/`.

**Before anything else**
- **Asked for: the model where the empty part never exists. Verdict: clearly worse; this plan finishes build 2.** The
  reason is in "Why the empty part stays". Nothing here differs from her ask, makes a goal less true, or adds a refusal.
- **Where the empty part comes from (unchanged from rewrite 2).** Since T-6485 (12-18) and T-7062 (12-19) every
  station click is an anchor click: at a 2-port joint, `station_at` (wasm/stations.rs) places an anchor on one
  incident piece at `s = 0` or `edge_len`. An anchor is its own node with no ports, so the joint and the station are two
  nodes at one point, and `derive_parts` (derived.rs) joins them with a part `[len, len]`. Every line through or ending
  at such a station has that part as a path entry, and `line_polylines_by` makes a zero-length row of it.

## Why the empty part stays (the source models, judged)
The part is the routing graph's only link between two nodes at one point. Removing it needs one node there, or no
coincidence:
- **A. The station is the joint node (a node station, `Where::End`).** Routing, stands and saves for these exist (old
  saves load them). Cost: brings back the node-station builder T-7062 deleted the day before (about 200 lines) and
  reverses T-6485's "nothing a player does builds a node station"; T-7062's notes plan the opposite (convert node
  stations to anchors so `StationJunction` and `StationFamily` can go). Load conversion renumbers stop node M to the
  joint in every line's stops, paths, stored runs, links, demand rows and station record, and must merge two anchors
  sitting at one joint from both pieces. Players would see it: a joint station refuses a third track
  (`StationJunction`), can't be dragged along its piece, and reads count changes through `home_track`. Three or more
  landings, and the wrong direction for the code.
- **B. The cut node stands in for the joint in routing (no part, M aliases the joint's ports).** Path entries must
  chain node to node (`path_nodes`, store.rs), and an anchor has no junction by design (`d_inner_to`, `table_from`).
  Every reader of cuts would change: `anchor_of` has 268 uses in 84 files; `cuts_of`, `stops_cut_on`, `part_nodes`,
  `at_cut`, `from_cut` about 40 more (derived.rs, shunt.rs, throat.rs, gap.rs, kept.rs, move_plan.rs, route_search.rs,
  remap.rs, reroute.rs, ops.rs, paths.rs, spread). Biggest of the three.
- **C. No anchor stands within some distance D of its piece's ends.** A made-up D (her rules forbid invented
  thresholds), one new track rule row against R43 ("places the station at the clicked point"), every writer of an
  anchor's middle kept to it (placement, split, join, relay, paste, move plan, load), and a D-long row still drawn at
  every joint station. Clamping only in `recut` instead would make the stored middle and the cut disagree, and the
  readers that find a part by `partition_point(c.1 < mid)` (wasm/stations.rs, polylines.rs, shunt.rs) would quietly
  pick the wrong one.
So the empty part is the anchor model's honest form of "a station on a joint", and it is free in routing (zero time,
already handled: shunt.rs's equal-chainage case, mend_tests.rs's zero-window skips). The fault is only that the map
draws it. The drawing owns the fix.

## Simplest model and invariant
- **Invariant (R37, E19, I5): every row `line_polylines` emits is longer than `SAME_S` (1 mm), and every row, node or
  entry a stand, branch or join names is one it emits.**
- **One owner for rows: `line_polylines_by`.** One pass before `cut_rows` drops routed rows of `<= SAME_S` (the tree
  has this), and where a dropped row is the first or last of its run and branch, it hands its outer node to the row
  beside it (the row before takes its end node; the row after takes its start node). Both nodes are one point, so the
  kept row's nodes stay true; a middle drop needs nothing, as its two nodes are already on its neighbours. This answers
  review2 finding 2 at the source: terminal and alt branches attach at M again, with no change to either I5 check.
- **Sub-rows: `split_row_at` owns their length.** It keeps a break only when it is more than `SAME_S` past the last
  boundary kept and more than `SAME_S` before the row's end, so no cut can make a short row (review2 finding 3). The
  `comp_breaks` dedup stays as it is: it keeps a component's members cut alike.
- **Stands stand on a segment with length.** In `stop_stands_in`, both picks (the stop's own segment and the `run_ins`
  arrival hop) go through one helper that steps off a zero-length segment to the nearest one with length in that run:
  backward when the stop ends the run, else forward. The point is the same (one point), the tangent is that segment's,
  and `via_entry` and the rail name a row that exists (review2 finding 1).
- **Joins by order (the tree has this).** `consecutive_rows` and `consecutiveRows`: same run and branch only.
- **Track rules:** adds 0 rows, removes 0. R37's checks column may name the new test.

## Changes
1. **Rebase** the tree onto master (no conflicts expected; the files are untouched there since 577698307).
2. **Keep the tree's diff** (all of it): the `retain` before `cut_rows` and the alt rows' own check deleted;
   `consecutive_rows`/`consecutiveRows` on run and branch; `ChainRow` without `entry` and `piece`; `drawnEnd` on
   `acrossAt` with `laneVal * LANE_M * k / 2` and a per-row miss; drawnJoins.test.ts's 2 m control; `i5_breaks`'s
   row-length assertion and "entries never go back"; the W, M, E test; notes/T-7292.md.
3. **`line_polylines_by`:** turn the `retain` into the drop pass above (drop, and hand the outer node on at a run and
   branch's end).
4. **`stop_stands_in`:** the shared "segment with length" helper at both picks.
5. **`split_row_at`:** the spacing rule above.
6. **Tests** (polylines_tests.rs, the tree's new test extended): on `chain` with the tool station at M, add a line W, M
   and a line M, E (trains set), so a line ends at M from each side and one of them has the zero entry at its end
   (whichever piece the anchor took). `check_i5` must pass for both (no "stand's entry" panic, no "branch off its
   spine", no stand off its line), and no row of any of the three lines is `<= SAME_S`. A balloon is not needed: the
   stand now names a kept row whether or not a terminal row is drawn.
7. **notes/T-7292.md:** last section rewritten to this fix and why the empty part stays (the A, B, C costs, short).
8. **Stop rule:** any other test whose expected result names a dropped row or a node that moved between rows: stop and
   ask (question.py) with the test, expected and got.

## Readers, from a search (file:line on master)
| Thing | Defined | Readers |
|---|---|---|
| routed rows | polylines.rs:1058 spine, :1089 turn, :1120 terminal, :1143 alt | `cut_rows` :1147 (only reader), then `stroke_groups`, `rejoin_lone` |
| row nodes (columns 11, 12) | `LineRow::put` polylines.rs:560-561 | polylines_tests.rs:101-111 (`i5_breaks` spine nodes, branch ends); app railPolylines.ts:162-163 parse, :287-310 (`i5Breaks`); nothing else in app/ |
| stand segment pick | polylines.rs:1225 (own), :1236 (`run_ins` hop) | `via_entry` :1250-1253; polylines_tests.rs:408-414; railPolylines.ts:234 (`standRows`), :312-316 |
| sub-row windows | `split_row_at` polylines.rs:685, called :727, :814, :820 | `stroke_groups`, `rejoin_lone` |
| `consecutive_rows` / `consecutiveRows` | polylines.rs:928; railPolylines.ts:261 | `row_pair_targets` :955, :958; `i5Breaks` :298; drawnJoins.ts:110; networkLines.ts:690 |
| `end_walk` | polylines.rs:178 | polylines.rs:1104; runrows.rs (keeps its own `SAME_S` filters) |
| `drawnEnd`, `drawnJoinBreaks` | drawnJoins.ts:50, :102 | clockInvariants.ts:44; drawnJoins.test.ts |

One owner each: rows and their nodes are `line_polylines_by`'s; sub-rows `split_row_at`'s; a stand's segment
`stop_stands_in`'s helper; the join rule `consecutive_rows` with its app copy `consecutiveRows`.

## Deletes
- Already in the tree: the build 1 `drawnEnd` fallback, `readAcross`/bandConstants.ts, the NYC zero-stroke case, the
  alt rows' own `SAME_S` check, the entry arithmetic in both join rules, `HALF_GAP_M` in drawnJoins.ts.
- No system is replaced and saves are untouched (rows are rebuilt from the network on load), so there is no old model
  to convert. The empty routing part is kept on purpose (above), not left as a fallback.

## What the player will see
At close zoom, a line on double track through or ending at a station placed on a track joint no longer draws two stray
dots of its colour between the rails there, on track that doesn't run east-west. On 8800 and dev builds, the red "I5
parted rails" banner stops showing for these lines. No new text. A changelog `--fix` item (area schematic) only if the
worker's game run shows the dots on master.

## Not asked for
- Nothing for the player. Internal, for the orchestrator: model A is the route if node stations ever come back; the
  T-7062 direction (anchors only) keeps the empty part, and this plan's rule covers it.

## Edit time and derived state
- **Edit time ok.** One pass over a line's rows per `line_polylines_by` call, a constant-time step in the stand pick,
  one comparison per break. No whole-world scan, no skipped cache, no per-edit work added.
- **Derived state: none new.** Rows are rebuilt per line from the network.

## Test and fixture
- Fixture: `chain(api(), None)` (tests/scenes.rs, docs/test-scenes.md) plus `tool_station` (tests/util.rs) on node M,
  as the tree's test already does.
- **Done:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, then `agent_cargo.py wasm`;
  `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app src/map/drawnJoins.test.ts`; one
  play.mjs rerun of the two NYC `across` edits on the worker's own Vite: no I5 banner. Then
  `node trainworld/checks/gates.mjs --change fix`.
- **Budget:** "Trip figures, sim" row without `--full` (no route or capacity change) plus the one game run. No benchmarks.

## Production files
- `sim/src/track/wasm/polylines.rs#line_polylines_by#consecutive_rows#stop_stands_in#split_row_at` (plus one new helper fn beside `stop_stands_in`)
- `sim/src/track/wasm/polylines_tests.rs#i5_breaks#double_track_with_islands_and_turnback_crossovers`
- `app/src/workers/railPolylines.ts#consecutiveRows#ChainRow`
- `app/src/map/drawnJoins.ts#drawnEnd#drawnJoinBreaks`
- `app/src/map/drawnJoins.test.ts#*`
- `notes/T-7292.md`; `docs/track-rules.md` R37 checks column only if the test is named there
- Overlap: check the "taking" marks for polylines.rs and railPolylines.ts before starting.

## Estimate and builder
- About 45 min of one worker: 5 min rebase, 15 min the three sim changes and the test, 15 min Rust suite and WASM,
  5-10 min NYC rerun and gates (the app side is done).
- Similar: the t7292 build runs (16 and 18.5 min each, one fix apiece), T-7008 (a polylines.rs pair fix, +154/-7).
- Builder: resume the t7292 Astra worker in its tree (it holds the repro); Gemini Neon fits as well.

VERDICT: simplest (of the drawing-side fixes; the routing-side models A, B, C are each bigger, reasons above)
