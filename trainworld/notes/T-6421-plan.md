# T-6421 plan: junction marks only where tracks really cross or branch at a node

**Calls before launch (orchestrator 13, 12-13, the Neon check's fixes, notes/T-6421-check.md):** (1) Edit time: `compile_node` reads unpushed end offsets and sample points (`track_laid_at` plus the unpushed E16 link, `linked_rail_source` + `track_laid_at`), never `track_end_offs`/`new_rail`, which call `spread_all()` on trials and rollbacks; station pushes are excluded anyway. (2) Readers the table missed, which follow `TrackEnd::pos` unchanged: kept.rs `n.move_at` (incremental conflict pairs, `flag_nodes`) and conns.rs `te.pos * pos_sign`; list them in the report. (3) The drawn-order test compares the two tracks' points at `d` against the left normal of the local leaving heading at `d` (from `pos_at`'s heading, oriented away from the node), not the node's heading, so curves of more than 90 degrees within `d` don't split parallel tracks; "run together" is false where `edge_pieces(e)` is empty. Done command uses `agent_cargo.py test --full` (runs `edit_scans_real_nyc`).

Written 12-13 against master 4746a0c52 (T-6416 landed as fa3305c86), read only; nothing was built or run. Paths are
under `trainworld/sim/src/track/` unless they start with `trainworld/`. Sources: notes/T-6416-plan.md "Follow-up
task" (the starting point; two changes to it below), notes/T-6416.md, notes/T-6416-check.md (the `MEET_M` note), her
save `artifacts/trainworld/scratch/t6416/fetched/trainsworld-niigata-day-5.save` (docs/test-scenes.md), DECISIONS
Track 12-13 (each track as if stored as a single track; "branch" only for one track becoming two), track-rules R1,
R4, E16, R9, and the "Branch" and "Carry on" words.

## The fault (from `compile_node`, not yet run)
- Node 407 (and 408): quad e329 on one side; on the other, e331 (its tracks drawn at +6 and -6: own +6 and +2, the
  second with a -8 m whole-piece profile) and e332 (drawn at +2 and -2). Four tracks carry on one to one; no branch.
- `compile_node` gives each piece end a block: blocks in `rank` order, half their own-offset widths plus `END_GAP_M`
  apart, then each track at `place + sign * tr.off`. e331 and e332 end at the same far node, so `rank` ties (broken by
  end id) and they become two blocks 8 m apart, with the -8 m profile unread. The quad's moves then swap order across
  the node and `junction_crosses` marks a Y. The same block rule is right where pieces really part (two doubles
  leaving a double: their tracks meet at the node and cross just past it, inside `SHARED_NODE_CLEAR`, where only the
  node's order finds the conflict).

## Invariant and model
**Invariant (I-6421):** two moves through a node cross only if their tracks' drawn left-to-right order swaps across
it. Piece ends on one side whose drawn tracks stay apart and keep one order run side by side as drawn; all others
sit side by side by rank, as now. One owner: `compile_node`'s `TrackEnd::pos`, which every junction reader takes.

**Model:**
- **Each track end's offset is where its track is drawn at the node** (`Network::track_end_offs`: own offset, stored
  profile, E16 linked end; no station push), in the node's heading frame (`sign`), not `tr.off`.
- **Two piece ends on one side run together** when, for every pair of their tracks (one from each), the two are at
  least half a track pitch apart at the node (`TRACK_PITCH_M / 2`: less is two tracks meeting, which is a branch) and
  lie in the same left-to-right order at the shorter of the two pieces' lengths and `RANK_D` from the node (the
  drawn rail's point there, as a lateral in the node's heading frame, the way `derive_node` reads `lat`).
- **Groups:** walk a side's non-`onto` ends in rank order; an end joins the current group if it runs together with
  every member, else starts a new one. Groups sit in rank order, the next at the previous place plus the previous
  group's highest offset minus the next one's lowest plus `END_GAP_M` (extents, so a single with a base offset or an
  eased end never overlaps its neighbour). A track end's `pos` is its group's place plus its offset.
- **Onto ends** (`linked_onto`, T-3974) still take no room; each takes the `pos` of the target track's end it lies
  on. `linked_target` returns that track's id instead of its offset.
- This folds in T-3969 (parted singles sharing both ends: drawn at their linked tracks, they run together and order
  by them) and T-4727's "own offset counted once" for crossover singles.

**Why nothing simpler:**
- Order by drawn offset alone, no blocks: two doubles parting from a double meet at the node (both at +/-2), and
  their real crossing just past it would vanish. Blocks stay for every end that meets another or swaps order.
- The follow-up section's tie test (centre-line `lat` within 2 m, ties by rank): her island singles e327/e328 off
  node 400 have centre lines that cross at about 76 m and 260 m while their rails stay 4.08 m apart, so their rank
  order can be the reverse of their drawn order; and a short or gentle double Y (branch piece 50 m long) sits within
  2 m and would lose its real mark. Testing the drawn tracks needs no new tolerance, and `derive_node` is untouched.
- Storing each track's order per node: derived state to repair after every ease, link or reshape.
- Each track as its own piece (T-5489, someday) still meets two singles sharing both nodes: the same rule.
- **The lie (DECISIONS):** tracks that swap order beyond `RANK_D`, or swap and swap back inside it, read as side by
  side at the node; such a crossing is `find_crossings`' (as for any pieces whose centre lines cross).

## Steps
1. **Repro on master, about 10 min.** Extend the real-save test (step 4) and run it on master first: print, at nodes
   407, 408 and 400, `junction_crosses`, `node_move_places`, and each end's port, `pos` and drawn end offset; and the
   count of nodes with `junction_crosses` in Niigata, NYC and Tallinn, listing each node id. Stop rule: if master
   shows no crossing at 407 or 408, stop and report (the loaded save differs from the file read).
2. **compile.rs `compile_node`:** the model above. `piece_width` stays for wasm/flyover.rs:477-478 but
   `compile_node` no longer calls it. Rewrite its doc comment (the I-6421 sentence).
3. **compile.rs `linked_target`, `linked_onto`:** return `(port, TrackId)`; every other reader uses `.is_some()`.
4. **Tests.**
   - wasm/connect_tests.rs `t6416_four_singles_between_quads_cross_nothing`: also `junction_crosses` false at both
     quad nodes (`l`, `r`). If master already shows none there (step 1, same run), keep the assert and say so.
   - wasm/mend_tests.rs `t6416_her_niigata_parallel_tracks_cross_nothing`: asserts `junction_crosses` false at 407
     and 408, keeps step 1's prints and the three saves' node lists. Stop rule: a node that gains a mark against
     master's list in the same run, in any save: stop and report it. Each node that loses one is listed in the report
     with its grouped ends (each must be pieces whose drawn tracks stay apart and keep order).
   - Stay green unchanged (the guard that real junctions keep their marks): conns_tests.rs:525-526 (T-3969, both
     ways), :807, :941; flyover_tests.rs:38, :57, :385; lanes_tests.rs:131, :934; and every other `junction_crosses`,
     `node_move_places` and `pos` assert in the readers table. First unexpected failure: stop and ask.
5. **Docs:** track-and-service.md, the "Each end's tracks lie across the node about a place of its own" sentence and
   "their lanes' positions in opposite order": where the tracks are drawn at the node, ends that run side by side
   sharing a place. track-rules.md: a new row under "Branches, crossings and levels" (next free R number at landing):
   "Two moves through a node cross only where their tracks' drawn order swaps across it; tracks carrying on side by
   side never mark a junction." Code `compile.rs` `compile_node`, `capacity.rs` `junction_crosses`; Check the two
   tests. DECISIONS Track: the lie above.

## Readers of `TrackEnd::pos` (from grep; owner `compile_node`)
| What | Where | Effect |
|---|---|---|
| Order across the node: Y mark | capacity.rs:426-433 `junction_crosses` via compile.rs:1105-1115 `node_move_places` -> wasm/snapshot.rs:905; wasm/draw.rs:173 (preview); wasm/flip.rs:27, :41; wasm/flyover.rs:747; bin/lanes_parity.rs:235 | false Y goes |
| Order: train delay | capacity.rs:754-756, :769-771 `build_nodes`, :1206 `move_conflicts` via derived.rs:454 `d_move_at` -> compile.rs:1097-1102 `move_at`; capacity.rs:1234 `conflict_nodes` -> wasm/snapshot.rs:189, wasm/kept.rs:1402 | false junction resource goes |
| Order: refusal | net/stations.rs:1687-1699 (platform walk, `Meets::Junction`) | false refusal goes |
| Within a port or nearest | compile.rs:565 `EndAt` -> net/conns.rs:129 `auto_rank`; compile.rs:597 (straightest first); net/conns.rs:835 `meet_ends` -> :1154-1209 `nearest_pairs`; net/derive.rs:577; wasm/flyover.rs:495; wasm/oneway.rs:425; wasm/rebuild.rs:702; wasm/route.rs:1979 | follow |
| Tests | conns_tests.rs:393, :425, :466, :607, :1319, :1407, :1541; crossover_tests.rs:88; lane_preview_tests.rs:546; trackflip_tests.rs:163-168; mend_tests.rs:1632 | stay green |

Values change only for ends whose drawn offset differs from `tr.off` (eased or E16-linked ends), 1-track pieces with
a base offset (extents instead of a centred width), and grouped ends; plain pieces keep today's numbers exactly.
`linked_target` / `linked_onto` (owner compile.rs): compile.rs:502 (uses the track), :524 (deleted), :761, :768,
:809; net/conns.rs:834; wasm/crossings.rs:378; wasm/draw.rs:929; wasm/route.rs:1597, :2152, :2570 (all `.is_some()`).

## Deletes
- `compile_node`'s T-3969 block (`shared_other` and its sort by `linked_target`), the `onto` offset arithmetic
  (T-4727 "counted once"), and its `piece_width` spacing.

## What the player will see
The two Y marks at the ends of her four singles between the quads go, and trains there lose the junction's delay.
Tracks that carry on side by side off a bundle (singles parted from a double, her island station's two tracks) never
show a Y. Real junctions, where one track becomes two or tracks cross at the node, keep their marks and delays. No new
player text. Changelog (`--fix`, track area, `--note "follows T-6416"`): "Tracks drawn side by side no longer show a
junction mark where they meet other track, or slow trains there". No ack: no control and no rule a player reasons
about changes.

## Edit time and derived state
- Per compiled node: one `track_end_offs` per track end (a plain rail returns its own offset), and for sides with 2+
  piece ends one rail point per track at the sample distance. Only nodes an edit or preview already compiles; at load,
  each node once. No whole-world scan, no loop over stops, pairs or lines. The first `Rail` may rebuild the spread
  index inside `compile_node` if derive dropped it (moved, not added; `spread_all` reads only stored records). The
  real-save test prints NYC's load seconds: compare with master's from step 1.
- Derived state: none new; `pos` is derived on every compile as now. Station pushes never swap or join tracks, so no
  order a junction reader uses can go stale when a spread edit leaves a node uncompiled.

## Production files (for --files)
- trainworld/sim/src/track/compile.rs#compile_node#linked_target#linked_onto
- trainworld/sim/src/track/wasm/connect_tests.rs#t6416_four_singles_between_quads_cross_nothing
- trainworld/sim/src/track/wasm/mend_tests.rs#t6416_her_niigata_parallel_tracks_cross_nothing
- trainworld/docs/track-and-service.md, trainworld/docs/track-rules.md, trainworld/DECISIONS.md

## Done command, budget, overlap, estimate
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (junction resources move capacity);
  `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6416_her_niigata_parallel_tracks_cross_nothing --
  --ignored --nocapture`; `node trainworld/checks/gates.mjs --change fix`.
- Budget "Trip figures, sim": no benchmarks; the orchestrator's NYC figure diff at landing (no change expected unless
  step 4 lists NYC nodes that lose a mark). Fixtures: T-6416's unit scene (built from the T-6186 one) and her save.
- Overlap: t6422 (running) adds a test to wasm/connect_tests.rs, another function: rebase only. T-6424 changed
  other compile.rs functions (landed). T-6414 L1 and T-6121 L2 are in spread.rs. Check open trees at launch.
- Builder Gemini Neon. Similar: T-6416 94 min launch to landing (+192/-98, two reruns), T-6394 71 (+119/-71). About
  +90/-50 here: **60-75 min** (step 1 included; the drawn-order test adds about 5 to the follow-up's 55-70).

VERDICT: simplest
edit time ok
derived state: none
visible: no Y where tracks carry on side by side, nor its delay; real junctions unchanged
gaps: swaps beyond 200 m read as side by side (DECISIONS lie); departs from the follow-up section in two places (drawn-order test instead of a centre-line tie; derive_node unchanged)
