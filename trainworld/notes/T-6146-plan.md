# T-6146 plan: a single track joins only the track it's drawn on

**Second call (12-11 13:30, after run 8's stop on t4914):** notes/T-6146-design2.md wins over everything below. A way
change never moves a non-linked single beside a piece that carries on (`beside_through` in net/conns.rs; skip in
oneway.rs `set_way` and `way_conns`); t4914 part 2 now expects `w0` and `Join::Auto`; `off_track_in` stays. Stop rule
there: one `--full` run; any other failure from a single no longer moving, or `t3137_setting_a_way_moves_the_join`
failing, means stop and report.

**Call after the close check (12-11, design round):** these three win over everything below.
1. **Rebuild asks the owner; no second ordering.** Delete the `sign`/`off` loop in `rebuild.rs` `keep_rebuild_conns`.
   `net/conns.rs` `node_ends` becomes `node_ends_with(n, over: impl Fn(edge, w) -> Option<&[u32]>)` (a rebuilt end's new
   ids in slot order; `node_ends(n)` is it with no override), so the place formula lives once. Rebuild keeps its
   old-to-new mapping by piece (T-4914) and runs item 2's filter on `node_ends_with(node, <reps' new ids>)`.
   `branch_track`/`off_track` count each port's tracks from the ends list, so `port_counts`, `branch_track_with`,
   `off_track_with`, `keep_on_track_ports` go. Rebuild's older copies (`rep_other`'s sign sort, `rep_rep`'s `flip`) stay;
   name them in your report.
2. **No `counts < 2` exception; the writers' filter is I6 itself.** Its content is true (a single breaks R13 only when
   it meets 2+ tracks of a piece that carries on; with one pair and no Left/Right join, `ends.rs` `end_target` draws it
   onto that pair's track, so no mark), but it hand-copies `off_track_pairs`' `meets.len() >= 2`. Split that into
   `off_track_in(p, ends, pairs)` (`connector` reads the pairs given, not `conns_at`): `off_track_pairs(n)` calls it on
   the stored node, and `keep_on_track(p, ends, pairs)` drops exactly what it returns, for route.rs and rebuild. Route
   maps `MeetEnd` to `EndAt` with `linked = onto`, never `false`; `branch_track` is `None` for a linked single (a
   crossover's end). Add to `off_track_in`: a single whose Left/Right join names another track than its one pair onto a
   continuing piece is off track (`end_target` draws the join's track: a lead). If that fires in a test, stop and report.
3. **t6022: put the double back.** A single `ja-jb` makes a passing loop, which T-6146 doesn't touch, so the tests stop
   covering what broke. The fault is the fixture: the bypass lies on the double's centre line for 500 m, past `RANK_D`
   (200 m), so the rank ties on edge id (north). Restore the double and original waypoints in both tests, and give `d1`
   at ja and `d3` at jb the side join naming the south (eastbound, right-hand) track, as the drawing tool records it.
   - `t6022_one_way_by_track_loop_with_forward_via_stays_running`: eastbound on its own track; every assert as it was.
   - `t6022_runs_once_moves_or_refuses_return_via`: part 1 and the [2,1,1] break keep their asserts. Part 2's westbound
     run reaches the bypass only over a crossover on `jb-b`: if `set_line_one_way` lays it (D1), keep the asserts and
     add that a crossover piece lies on jb-b; if it refuses, lay that crossover in the fixture first (as
     `scene_with_crossovers`) and keep every assert. Anything else: stop and report.

**Call from the plan check (orchestrator 8, 12-11; notes/T-6146-check.md, PASS WITH FIXES):** fix the two gaps its item 5
lists for landing A; they win over the text below. This task is landing A only: landing B is T-6149, C is T-6150.

Written against master aec30a1ff, read only; nothing built or run in the sim. Paths are under
`trainworld/sim/src/track/` unless they start with `trainworld/`. Her day-107 save
(`C:\Users\anita\Downloads\trainsworld-helsinki-day-107.save`) was read with a scratch reader (pieces, joins and pairs
per node: scratchpad `t6146/nodes.py` on top of `artifacts/trainworld/scratch/diag-oddxover/full.py`).

## Her rule and the invariant
- **Her words (12-11):** "yeah we should make sure only crosses are real crossovers that are deletable, otherwise it
  just feels buggy." Settled before: a-2026-12-10-30 "no hidden track switches on a double".
- **Invariant, in her terms:** every mark drawn as a crossover is a crossover piece the player can select and delete;
  nothing else draws as one.
- **How the code holds it:** a mark between two tracks is drawn for every stored move between track ends that don't
  meet (`ends.rs` `leads_at`, R9, I5: "every stored move is drawn"). So no such move may exist where a piece carries
  on across a node: there, a track reaches another of its tracks only over a crossover piece. T-6111 made that true
  between same-count pieces. This task adds: **a single track beside a 2+ piece that carries on across the node (a
  piece of the same count on the single's side) meets at most one of its tracks**, the one it is drawn onto.
- **Which one** (only where a writer must choose, or a load drops extras): a single with a counted Left/Right join,
  the track its join names (the slot `ways.rs` `join_away` reads); otherwise the 2+ piece's outer track on the single's
  side of the piece it carries on into (by port rank). That is the track `ends.rs` `end_target` draws it onto, and the
  one T-5121's drawing tool already pairs it with.
- **Why nothing simpler works:** hiding the leads keeps the moves trains use (a hidden switch, R9 broken). Fixing only
  `way_conns` leaves the drawing tool's both-track pairs (node 623) and old saves' pairs (402, 458, 460, 623). A rule
  for every single at every 2+ piece breaks real switches: a passing loop's ends (404, 408, 417, 419 on her save, two
  pieces only: single into double) are turnouts where both tracks rightly meet the single and nothing is crossed.

## What the diagnosis missed
1. **404, 408, 417, 419 are not this fault.** Each is a 2-port node, an `Auto` single onto a double (a passing loop's
   end): a real turnout. They stay as they are. Only 402 (single 293, join right, double 91 into 292), 458, 460 and
   623 are singles beside a double that carries on.
2. **Another source of undeletable crossover marks: different-count pieces whose meetings cross.** `leads_at`'s second
   branch draws them. Her save: node 504 (a triple meeting a double, every track to every track, 7 pairs) and 692,
   693 (a quad meeting a triple and a double end to end with no ids, so `auto_rank`'s two-port rule, "counts differ",
   connects every end across). Ordered fans (381 and 767, a double into a quad, each track into its own two) are
   tapers and fine. To make her invariant fully true this needs a follow-up (landing C below).
3. **Her save's crossovers are fine:** every crossover single pairs once at each end (T-6111's count, 91 of them), and
   a dropped game-laid crossover, Terminal scissors included, is not laid again (`turns.rs` `on_dropped`, R63).
   Flat crossings (R10) are two pieces crossing with no switch, each deletable. Leads are the only crossover-looking
   mark that is not a piece.
4. **The test fixture encodes the hidden switch.** `wasm/trackflip_tests.rs` `scene()` pairs the bypass single with
   both tracks of the double at X and Y on purpose ("so both lines can detour over it"); 20 tests use it.
5. **A Left/Right join and a pair are the same fact stored twice** (join for drawing and ways, pair for moves). On her
   save the kept pair matches the join at 402, 458 and 460. Folding the joins into pairs is T-3137's stage c; not here.

## Split (structural track work over 90 min)
- **A, T-6146 "A single track joins only the track it's drawn on"** (about 80 min, Neon): the rule in `net/conns.rs`,
  the check (I6) and the fixture. Writers obey it from then on.
- **B, new task "Old saves drop a single's hidden switches on load"** {after:T-6146} (about 45 min, Neon): a save level
  gates T-6111's load step again; lines that used a dropped link get crossovers or stop with the notice.
  Context: her day-107 save keeps the marks at 402, 458, 460, 623 until it loads through this step.
- **C, new task "Tracks of different counts meet without crossing"** (P2, line track-rework; size it after B). Context:
  node 504's triple-double X and 692/693's quad tapers draw undeletable crossover marks (finding 2). Goal: across a
  node, two pieces' meetings never cross; a wider piece's extra tracks merge into the narrower one's outer track on
  their side (as `bundle_widen` already pairs a drawn taper). The orchestrator files it as an ack if unsure.

## Landing A: changes
- **net/conns.rs**
  - New private `Network::branch_track(p, ends, s, q)`: for single end `s` and a 2+ piece end port `q` across,
    `Some(index)` of the one track of `q` that `s` may meet where `q`'s piece carries on (a piece of its count on `s`'s
    side), by the join-or-side rule above; `None` elsewhere.
  - `connector`, the 3+ port Auto branch: `is_same_count_cross` becomes one predicate `off_track(..)` that also
    refuses a single and any track of such a piece other than `branch_track`'s. So `compile_node` (ends with no id),
    `convert_node`, `oneway.rs` `way_conns`, `loops.rs` `loop_link_ops` all follow without their own change.
  - `off_track_pairs` (I6, and the load drop): add the single case. A single meeting 2+ tracks of a piece that
    carries on (`connect` as now) is broken; its stored pairs to that piece other than `branch_track`'s are returned.
  - `nearest_pairs`, the per-port else branch: when the group across is one single and another port across holds as
    many tracks as the drawn group (the drawn piece carries on), pair the single with only the drawn track on its side
    of that port (compare `pos`; `MeetEnd.pos` is the compiled place, one lateral frame per node). Taper (no such port)
    and every other case as now.
  - Module doc and `auto_rank` doc: the single rule beside the same-count one.
- **wasm/oneway.rs `way_conns`:** doc of the Bundles bullet ("every end across onto singles" no longer true where the
  piece carries on).
- **wasm/trackflip_tests.rs `scene()`:** drop the loop that pairs the bypass with both tracks; lay two crossovers
  instead (on W-X and Y-E, between the track the bypass meets and the other, `plan_manual_crossover`'s API as
  `crossover_tests.rs` does), so both lines still detour. Comment: "T-6146: the bypass meets one track; crossovers
  carry the rest."
- **Tests that change on purpose:** every `scene()` test whose pair count or path at X or Y changes because of it
  (expected: `t6111_a_track_reversed_past_a_junction_pairs_rank_to_rank`'s "the other keeps its pairs" count). Update
  the value with that comment, keep every other claim. A player act refused, a line no longer running, or an I1-I6
  break in any test: stop at the first and report test, expected, got (CLAUDE.md).
- **New tests** (what each must show):
  - trackflip_tests `t6146_a_track_reversed_past_a_branch_keeps_the_single_on_its_track` (both hands): on `scene()`,
    reverse then make two-way the W-X track the bypass doesn't meet. The bypass still pairs with exactly one W-X track
    at X, the same as before; no compiled move from the other to the bypass; `leads_at` at X lists no lead on the
    bypass; `off_track_pairs(x)` empty; undo gives back every byte.
  - conns_tests `t6146_a_double_drawn_past_a_branch_pairs_the_single_once`: 623's shape (a double and a linked single
    leaving a node; draw a double into it from the other side, as `t4913_a_double_from_a_crossover_node_skips_its_single`
    draws). The drawn double pairs track for track with the double; the single pairs with one drawn track, the one on
    its side; I6 clean.
  - Stop rule: if `branch_track` picks a different track from the one T-5121's drawing paired in `scene()` (the
    bypass's existing pair at X), stop and report: the rank-side reading is wrong, not the test.
- **docs/track-rules.md R13, rewritten** (her words first): "Every mark drawn as a crossover is a crossover piece the
  player can select and delete. So tracks meet across a node only where no crossover would be drawn: same-count (2+)
  opposite pieces meet track for track, and a single beside a 2+ piece that carries on meets one of its tracks, the
  one it is drawn onto." Code: add `net/conns.rs` `branch_track`, `nearest_pairs`. Check: add the two t6146 tests.
  (R65 is taken by T-6069; this keeps R13.)
- **docs/track-and-service.md** "Where tracks are drawn": the sentence "A two-way single drawn onto one track that the
  compile also connects to the double's other track has that move listed as a lead" gets "only where the double ends
  there (a passing loop's end); where it carries on, the single meets one track". **DECISIONS.md** track area: T-6146
  extends T-6111's reversal of T-4949 to singles beside a double.

## Landing B: changes
- `save.rs`: new `BRANCH_TRACK_LEVEL` (literal, this build's level) replaces `TRACK_FOR_TRACK_LEVEL`;
  `trainworld/sim/save-levels/T-6146.level` ("T-6146: a single beside a 2+ piece that carries on meets one of its
  tracks"). `save/decode.rs` `decode_at`: `conns_old` reads it. The two tests reading `TRACK_FOR_TRACK_LEVEL - 1`
  (lane_preview_tests.rs:687, trackflip_tests.rs:973) read the new one. `drop_cross_pairs` body unchanged: it drops
  `off_track_pairs`, which landing A widened; doc names the new level.
- `wasm/saves.rs` `has_auto_cross_jump` -> `has_auto_off_track_step`: its hand-written rank test goes; a path step
  between two pieces at an unconverted 3+ port node counts when the one owner refuses it (`connector(.., false)` on
  `node_ends`). So a line stepping from a double's far track onto a branch single at a node with no ids is mended too.
- New ignored test, wasm/mend_tests.rs `t6146_her_day107_branch_singles` (env `T6146_SAVE`, as `T6111_SAVE`): load her
  day-107 save. Assert: 402, 458, 460, 623 each keep one pair per single onto the through double, the join's track at
  402/458/460; 404, 408, 417, 419 keep both pairs; every dropped pair was in the decoded save's `off_track_pairs`;
  `load_stopped_links` empty, else stop and report its printout (lines named, which node); no I1/I5/I6; its own save
  reloaded drops nothing. Print which lines stepped over a dropped pair and what the mend laid.
- Orchestrator: copy her save to `artifacts/trainworld/scratch/t6146/fetched/her-helsinki-day-107.save` and add a
  `docs/test-scenes.md` "Her saves" row: "Singles paired with both tracks of a double that carries on (402, 458, 460,
  623); undeletable crossover marks east of Bastioni kaigud and at Suur-Ameerika."

## Readers (grep, master aec30a1ff)
| Thing | Readers | Owner |
|---|---|---|
| `connector` | compile.rs:566 `compile_node`; net/conns.rs:255 `off_track_pairs`, :337 `convert_node`, :459 `bundle_pick`, :725 `home_mate`, :760 `has_track_partner`, :776 `track_partner_inner`, :823 `carried_partner`; bundle_ways.rs:26 `through`; loops.rs:328; wasm/oneway.rs:355 `way_conns`; wasm/route.rs:1580 | net/conns.rs |
| `is_same_count_cross` | net/conns.rs:234 only (folded into `off_track`) | net/conns.rs |
| `off_track_pairs` | invariants.rs:436 (I6); net/conns.rs:313 `drop_cross_pairs`; tests lane_preview_tests.rs:680, :692; mend_tests.rs:662, :694; trackflip_tests.rs:969, :975 | net/conns.rs |
| `nearest_pairs` | wasm/route.rs:2021 `pair_route_ends`; comment wasm/draw.rs:968 (2+ branches, landing C's case) | net/conns.rs |
| `conns_old` / level | save/decode.rs:85; net/conns.rs:308; wasm/saves.rs:175; net.rs:1448; net/store.rs:216; `TRACK_FOR_TRACK_LEVEL` save.rs:360, lane_preview_tests.rs:687, trackflip_tests.rs:973 | save.rs |
| `has_auto_cross_jump` | wasm/saves.rs:181, :182 | wasm/saves.rs |
| `scene()` | wasm/trackflip_tests.rs, 20 uses | that file |

`track_partner_inner` and `home_mate` gain answers: a through double's far track was not 1-to-1 while it also reached
the branch single; now it is. Expected, and more exact.

## Deletes
- `is_same_count_cross` (its test lives on inside `off_track`).
- `scene()`'s both-track pairing loop (wasm/trackflip_tests.rs, the T-5121 comment with it).
- Landing B: `TRACK_FOR_TRACK_LEVEL`, and `has_auto_cross_jump`'s rank test.

## What the player will see
The short diagonal marks east of Bastioni kaigud and the zigzag at Suur-Ameerika go once her save loads through
landing B. Where a single track branches off a double that carries on, a train reaches the single only from the
track it is drawn onto; from the other track it needs a crossover. The router lays one where a line needs it (D1),
as anywhere else; on an old save a line that used the hidden link gets one as it loads, free and built, and if none
fits it stops and the existing notice names it ("Some lines changed track without a crossover, and no crossover fit
there, so they stopped running.", reused). Making a double's track two-way past a branch no longer joins it to the
single, and drawing a double past a branch joins the single to one track. Passing-loop ends are unchanged. Changelog
(landing B, area track, `--fix`, note "fixes hidden switches since T-4949; extends T-6111"): "Crossover marks you
couldn't delete next to single track branches are gone". No new player text. This changes how lines route: an ack.

## Edit time
No new scan. `branch_track` reads the node's own ports (a handful), inside `connector`, which `compile_node` and the
writers already build per node. `off_track_pairs` stays per node (I6 at touched nodes only). The load step runs once
per old save. Nothing per preview beyond what `connector` already costs.

## Derived state
None new. Pairs stay stored once; the Auto rule decides only where an end has no id, and the load drop rewrites old
pairs by the same predicate once.

## Production files
- Landing A:
  - trainworld/sim/src/track/net/conns.rs#branch_track#off_track#connector#off_track_pairs#nearest_pairs#auto_rank
  - trainworld/sim/src/track/wasm/oneway.rs#way_conns (doc only)
  - trainworld/sim/src/track/wasm/trackflip_tests.rs#scene#t6111_a_track_reversed_past_a_junction_pairs_rank_to_rank#t6146_a_track_reversed_past_a_branch_keeps_the_single_on_its_track
  - trainworld/sim/src/track/wasm/conns_tests.rs#t6146_a_double_drawn_past_a_branch_pairs_the_single_once
  - trainworld/docs/track-rules.md (R13), trainworld/docs/track-and-service.md, trainworld/DECISIONS.md
- Landing B:
  - trainworld/sim/src/track/save.rs#BRANCH_TRACK_LEVEL#TRACK_FOR_TRACK_LEVEL, trainworld/sim/save-levels/T-6146.level
  - trainworld/sim/src/track/save/decode.rs#decode_at
  - trainworld/sim/src/track/net/conns.rs#drop_cross_pairs (doc)
  - trainworld/sim/src/track/wasm/saves.rs#load#has_auto_off_track_step
  - trainworld/sim/src/track/wasm/mend_tests.rs#t6146_her_day107_branch_singles
  - trainworld/sim/src/track/wasm/lane_preview_tests.rs, trackflip_tests.rs#t6111_old_clip_with_full_x_pastes_rank_to_rank (constant only)
  - trainworld/docs/test-scenes.md
- Overlap: t6141b adds a test to mend_tests.rs (append only); t6119b is under review, check its files at launch.

## Done command and tests
- Fixtures: trackflip_tests `scene()` (node 458's shape: a double carrying on at X with the bypass single beside it);
  conns_tests t4913's drawing for 623's shape; her day-107 save for landing B.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6146` (both landings), then `test t6111`, `trackflip`,
  `conns_tests`, `crossover_`, `invariants_tests`
- Landing B: `agent_cargo.py test t6146_her_day107_branch_singles -- --ignored --nocapture`, and
  `t5531_real_saves_hold_invariants` and `t6111_her_day105_crossover_nodes` (stay at 0 breaks, nothing stopped)
- `agent_cargo.py test --full` in each landing (routes move: "Trip figures, sim" row); `node trainworld/checks/gates.mjs --change fix`.
  The orchestrator runs the NYC figure diff at landing B.

## Estimate and builder
A about 80 min (rule and writers 30, fixture and up to a few scene tests 25, runs and full suite 25); B about 45
(level and load 15, her-save test 10, runs 20). Similar: T-6111's pair-rule landing (309587ced, +387 lines, about 140
min across three runs with its reruns), T-6111c 46 lines. If more than two scene tests fail on anything but a pair
count, A stops at the first: about 30 more. Builder: Gemini Neon (track work).

VERDICT: simplest. One predicate in conns.rs beside T-6111's, which every writer and the load drop already read; no
second copy of the rule (B deletes the load's hand-written one).
