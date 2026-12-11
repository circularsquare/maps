# T-6141 plan: the unusable badge marks only track no move uses (crossovers and two-way track lose it)

**Call mid-build (orchestrator 8, 12-11, after her question on ack a-26):** a train reversing over a crossover uses it, so a
stub turn (reverse) that starts or ends on an end counts as a move for the badge test. A crossover set one way in the
direction trains reverse over it (a terminus turn-back) gets no badge; one no train can use even by reversing keeps it.
Add a test for each. The stop rule's count on her save may then drop below 5: report the new count and which went.

Written 12-11 against master f9da30c69, from the diagnosis in notes/T-6141.md (tree t6141). Paths are under
`trainworld/sim/src/track/` unless they start with `trainworld/`. Nothing here was built or run except a read of the
diagnosis probe's output (`artifacts/trainworld/scratch/t6141/converge-29037-11406.tsv`, master's moves per badged node).

## Simplest model and invariant
- **Invariant (R58): a track end that its node should connect (a one-way single, or an end paired across the node) is
  badged when no move through the node starts or ends on it.** Bit `UNUSABLE_IN` if its track carries trains in,
  `UNUSABLE_OUT` if it carries them out; a two-way end no move uses gets both.
- **One test for every end, no branch on its way.** For a one-way end this is exactly today's test (a move can only use
  it its one way). For a two-way end it asks "is it used at all" instead of "is it used each way".
- **Why this and not the diagnosis's two-branch rule.** The diagnosis proposed: one-way ends keep today's test, two-way
  ends are badged only when no move uses them either way, counting stub turns. The first two halves are this rule
  written twice. Stub turns need not be counted: a two-way end paired across always has a move with its partner (a
  two-way track fits any partner's way), so every crossover end already has a node move. Counting stub turns and shunts
  would also need a path-entry lookup per end, for no badge in her save.
- **Why nothing simpler works.** Dropping the filter (check every end) would badge loose ends and a narrowing's unpaired
  stubs (the T-6085 and T-6081 rules). Going back to "one-way singles only" (before T-6081) loses T-6081's dead
  opposite-way joins of doubles, which she asked to see (her 12-10).
- **What went wrong.** T-6081 (e286160bd) widened the filter to paired ends but kept the per-direction test, written for
  one-way singles. A crossover on a double is trailing (or facing) on both tracks, so one direction of it never has a
  node move (trains use it by reversing: stub turns and shunts, stubturn.rs). Every crossover got a badge. Track
  directions do not change at load: her save is not damaged.
- **Matches the rules already on record.** R58's text ("that no move uses") and T-3164's "one way into a two-way piece:
  no badge" (lanes_tests.rs `t3164_one_way_pieces_no_train_can_use`, checks/t3164-unusable-oneway.mjs:76) already say
  this; the code drifted from them.

## What the probe shows (her save, master)
- 140 badged nodes. Under the new rule 135 clear: 105 at crossovers on doubles, 13 at scissors and other two-way
  singles (including e629, a two-way single after a one-way single, exactly T-3164's "fine" case), and 17 of the 21
  "2+ track" nodes, which are two-way tracks inside doubles (way 3) checked one way, e.g. n502, n656, n666.
- **5 stay, and look real**: a one-way lane of a wide piece that no move reaches, where track counts meet unevenly:
  n532 (4-track e534 meets doubles e526, e527, e778), n500 (7-track e399 meets 3-track e400 and 5-track e401),
  n370 (6-track e276 meets 5-track e277), n392 (4-track e661 meets doubles e287, e288), n701 (4-track e588 meets
  double e587 and crossover e589). Ids are as `load_real` numbers them; the done test prints their places.

## Changes
- **compile.rs `Network::node_unusable`**: the use test becomes "some move of `nt.moves` starts or ends on end k"; if
  not, set `UNUSABLE_IN` when `x.arrive` and `UNUSABLE_OUT` when `x.leave`. The filter (`one_way_single` or
  `ends_paired`), the `one_sided` and station early return stay. Rewrite its doc comment and the `UNUSABLE_IN` /
  `UNUSABLE_OUT` const comment to the invariant above.
- **wasm/stubturn_tests.rs, new `t6141_crossovers_show_no_unusable_badge`**: on `arrival_pair()` (two trailing
  crossovers on a one-way double) and on the facing crossover of `t5415_stub_turn_facing_manual`'s shape, first assert
  each drawn crossover is two-way, then that every live node has `node_unusable` 0. Fails on master.
- **wasm/mend_tests.rs, new `#[ignore]` `t6141_her_tallinn_badges`**: loads her save (`T6141_SAVE`, default
  `artifacts/trainworld/scratch/t6141/fetched/her-helsinki-day-106.save`, path built as `t6118_her_single_used_one_way`
  does) with `load_real`. Prints each badged node (id, place, bits, its unused ends with piece and track count).
  Asserts every unused end at a badged node is one-way, that no badged node holds a crossover single's end
  (`crossover_host_chain` is some), and that 5 nodes are badged.
- **Stop rule**: if `t6141_her_tallinn_badges` finds a badged node with a two-way end or a crossover, or a count other
  than 5, stop and report the printed rows. If `t6141_crossovers_show_no_unusable_badge` finds a drawn crossover
  one-way, stop and report (that is the one-way crossover gap below, not this fix).
- **Keep unchanged and passing**: `t6081_opposite_ways_join_shows_unusable_badge` (one-way ends only, both cases), its
  OneWayReach assert, `t3164_one_way_pieces_no_train_can_use`, `t6081_a_loose_node_of_several_pieces_shows_no_marker`.
- **trainworld/docs/track-rules.md R58**: "...that no move uses, either way, at a two-sided non-station node...";
  test column adds the two new tests.
- **trainworld/docs/ui-map.md** "One-way track no train can use" bullet: it still says one-way singles only; say a
  one-way single or a track end paired across the node (T-6081) that no move uses at all.
- **trainworld/docs/test-scenes.md "Her saves"**: add `scratch/t6141/fetched/her-helsinki-day-106.save` with what it
  shows (140 false badges at crossovers on 12-11's master; 5 real unfed lanes) and T-6141.

## Readers, from a search
- **`node_unusable`** (one owner: compile.rs), every caller inherits the fix, none edited:
  - wasm/snapshot.rs:781 `node_info_into` flags bits 2-3; app reads them at workers/stateRows.ts:631,
    workers/stateRowsParts.ts:527 and :540, workers/protocolState.ts:242, map/networkMarks.ts:445-447 (the badge).
  - wasm/flip.rs:28, :44 `flip_right_hand`'s `FLIP_UNUSABLE` rows; app ui/SideSwitch.tsx:89 ("sideSwitch.unusable").
    Same fault today: after a side flip, two-way tracks in doubles could be listed as newly unusable. Fixed by this.
  - wasm/lines.rs:1331 `track_steps`' `unusable` fallback (only from `hop_reaches` with ways ignored, :1384), which
    decides OneWayReach against LinePath. Not the same fault: at the nodes that drop out, every paired link it adds is
    already a move, so no refusal changes. T-6081's OneWayReach assert covers the node that keeps its badge.
  - Tests: lane_preview_tests.rs:348, :573, :580, :586, :601; lanes_tests.rs:598-599, :617-618, :629, :655, :657, :660.
  - Standing check: checks/t3164-unusable-oneway.mjs:59-100 (one-way singles; unchanged).
- **`ends_paired`** (compile.rs:1136): compile.rs:1163 and lines.rs:1338. Unchanged.
- **`UNUSABLE_IN` / `UNUSABLE_OUT`** (compile.rs:33-34): compile.rs only, lanes_tests.rs:587.
- No other code checks a track end one direction at a time against the node's moves (grep of `node_unusable`,
  `ends_paired`, `UNUSABLE_`, `x.arrive &&`, `x.leave &&` in sim/src).

## Deletes
- In the repo: none.
- Scratch, after the her-save test lands: `artifacts/trainworld/scratch/t6141/probe.rs`, `classify.py`,
  `pieces-29037-11406.tsv`, `converge-29037-11406.tsv` (the test replaces them). Keep `fetched/`.

## What the player will see
On her Tallinn save the red "Unusable diverging one-way track" and "Unusable converging one-way track" badges go from
every crossover, scissors and two-way track in a double: 140 badges become 5. The 5 left are real: places where a wide
track meets fewer tracks and one of its one-way lanes has no way on or in (near nodes n532, n500, n370, n392 and n701;
the done test prints their map positions for her to look at on 8800). After switching the running side, the "To fix"
list no longer lists two-way track. Her save was never damaged: no track changed direction at load. No new player text.
No changelog item: T-6081, which brought the false badges, is unreleased (next.json c509); report "fixes unreleased
T-6081" so the batch pass knows.

## Edit time
- `node_unusable` is not stored. It runs on read: once per node in `nodes_info` (each snapshot, already a whole-network
  pass), and twice per node in a side flip.
- Per node: the filter stays O(ends x ends) `ends_paired` binary searches; the use test becomes one pass over the
  node's moves per checked end instead of up to two. No new whole-world scan, no per-edit or per-preview work.

## Derived state
None. The badge is worked out from the compiled moves on each read, as now.

## Production files
- trainworld/sim/src/track/compile.rs#node_unusable
- trainworld/sim/src/track/wasm/stubturn_tests.rs#t6141_crossovers_show_no_unusable_badge
- trainworld/sim/src/track/wasm/mend_tests.rs#t6141_her_tallinn_badges
- trainworld/docs/track-rules.md
- trainworld/docs/ui-map.md
- trainworld/docs/test-scenes.md
- Read only: stubturn.rs, wasm/lines.rs, wasm/flip.rs, wasm/snapshot.rs.
- Overlap: t6137 edits docs/ui-map.md's Direction display bullet (another section). No open tree touches compile.rs.

## Done command, fixture, budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (no `--full`: no route, capacity or figure moves;
  routing never reads the badge except the refusal-kind fallback above).
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6141_her_tallinn_badges -- --ignored --nocapture`
- `node trainworld/checks/gates.mjs --change fix`
- No WASM build, no app typecheck, no game run: nothing in app/ changes.
- Fixtures: `arrival_pair()` and the facing-crossover shape in wasm/stubturn_tests.rs (`double`, `station`,
  `draw_xo` from tests/util.rs, docs/test-scenes.md "A crossover on a straight double"); her save as above, loaded
  with mend_tests.rs `load_real`.
- Budget: "Trip figures, sim" row without `--full` and without the NYC figure diff (no figures can move).

## Gaps, with owners
- **One-way crossovers** (a crossover set one way, used only by reversing) keep a badge at their entering end, as they
  have since T-3974. Trains can use them by a shunt. None in her save. Fixing it means counting stub-turn and shunt
  moves per end; not worth a task unless a player meets it (orchestrator: an ack for her, not a task).
- **The 5 real badges** in her save are hers to look at (unfed lanes where track counts meet unevenly).
- **Task fields**: title "Crossovers and two-way track show a false unusable badge"; Goal "Her Tallinn save shows the
  unusable badge only where a one-way track has no move" (the worker reports them; the orchestrator rewrites).

## Estimate
- Similar: T-6085 (one predicate and one test, +13/-11) took 26 min from launch to landing; T-6138 (+13/-9) 41 min
  (launches.jsonl:674, :735; landings.jsonl:479, :537).
- This: about 6 changed lines, two tests (about 50 lines), three doc rows, one real-save load. **About 35-40 min,
  Gemini Neon.**

VERDICT: simplest (the diagnosis's rule reduces to this one test; stub turns need not be counted)
