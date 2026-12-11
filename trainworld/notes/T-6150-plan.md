# T-6150 plan: tracks of different counts meet in fans

## Call after the full-suite diagnosis (12-11 ~16:30; notes/T-6150-diagnosis.md)
9 tests failed under the call below; the diagnosis sorts them. Do exactly this, nothing outside it:
1. Rule fix: an odd extra track's place in a taper is fixed in the wider piece's own frame (running side looking from its
   end a to end b, the same at both ends), so each wider track meets the same narrower rank at both ends; even extras
   unchanged. Add one 2-3-2 assertion to the t6150 conns test. t4033 and t4035's return run should then pass unchanged.
2. Fixture setups that only worked through hidden switches (every assert kept): trackdraw_tests four_tracks (t4034,
   t4814, vias): the double's key matches the fan; trackplat_tests triple (t4035 x2): single-track two-way approaches;
   plats_tests t4772 and quad_stations (t5199): a crossover plus two-way W-J.
3. t4796 (orchestrator's call): give the fixture's terminal throats crossovers, as a real station has, so a local on the
   inner main reaches the outer passing tracks; keep every assert. No change to passing.rs.
4. Remove the debug eprintln in overtake/tests.rs t4796. Then one full run (agent_cargo.py test --full).
Stop rule: any failing test not named here, or any of these still failing after its fix, means stop and report it
(test, expected, got, your read) before changing anything else.

## Call after the Code-written review (12-11)
Her words (12-11, on this task's ack): "i think it just draws from the two closest tracks to wherver you click, and
matches their directions. which i like. id like to keep it this way". So nothing here changes which tracks a drawn
piece joins or their ways. The tree's `nearest_pairs` keeps master's window (same shift); each drawn track loses only
its second link, to the nearest opposite-way track, which was the crossing mark. Way code is untouched.

**The rule.** Where pieces of different counts meet across a node:
- **The wider piece carries on** (a piece of its count lies on the narrower one's side: `branch_track`'s test): its
  tracks carry on one to one into that piece, and the narrower piece is a branch. Each narrower track meets one wider
  track at a turnout, one to one and in order; nothing merges. Auto (nothing stored) takes the wider's tracks flush on
  the narrower's side; a stored set is valid wherever it sits if it is one to one and in order (the drawing's pick).
- **The wider piece ends** (a taper): the narrower's tracks carry on one to one into a window of the wider's, and each
  extra wider track meets the narrower's outer track on its side at a turnout; no two meetings cross. Auto centres the
  window (odd one toward the running side); a stored fan is valid wherever it sits.
- A single is k = 1 of both (T-6146's `branch_track`; a passing-loop end), same counts is k = n: one window rule
  replaces `off_track`'s three cases. Splits (a quad meeting two doubles, nothing stored) stay out, as the plan says.
- Load drop of a broken stored set: keep the stored pairs on the window holding the most stored meetings (plus merges
  at a taper), ties to Auto's window. Stored pairs are the player's (precedence 1-2); Auto's position is only looks (4).

The review's rule is right and simpler (it folds a case in instead of adding one). R66: a station's end is a taper end;
drawing there stores one to one with the rest ending, a valid fan; Auto's merges reach only old unstored ends. E29:
the branch it slides past the curve meets a station piece that carries on, so it is the branch case. Kept from the
plan: Auto defers to stored pairs, the fan check, the level, the mend. Out: "What the player will see"'s line that a
double off W W E E takes the two left tracks, both one way; it becomes her words above.

**Findings.**
1. Fix: the window rule above. I6 checks one to one at a branch and the fan at a taper; Auto and the drop use the window.
2. Fix as the review says: one ranking over non-loose ends, linked included; drop the `usize::MAX` return. No third ranking.
3. Fix: check only the half across. Assert her words: the double joins the two tracks nearest the click, one each, in
   order, and each drawn track runs the way of the track it joins; that half carries on into the other track for track.
4. Not a finding: matching ways is her call. No router assertion.
5. Fix: the drop's window choice above.
6. Fix the docs to what the code does: each drawn track meets the one nearest track across, by position; drop "never
   crossing to an opposite-way track".
7. Not the worker's: the orchestrator checks the level number at landing, as for `BRANCH_TRACK_LEVEL`.

**Stop rule** (report test, expected, got; change neither): a t6146 or t6111 test changes result once the single case
folds in; the drawing test shows other tracks than the two nearest the click, or ways that don't match them; her
day-107 save drops pairs anywhere but 504, 692, 693 (print node and pairs). The same worker resumes in its tree.

Written against master fa56ecc1e with T-6146's tree diff (`.tw-trees/t6146`, read with `git diff`, not built), read
only. Builds on T-6146 as landed: `Network::off_track`, `branch_track`, `keep_on_track`, `has_auto_off_track_step`,
and its save level. Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/`. Her day-107 save
(`artifacts/trainworld/scratch/t6145/fetched/trainsworld-helsinki-day-107.save`) was read with scratch readers
(`artifacts/trainworld/scratch/plan6150/nodes.py`, `fans.py`; output beside them).

## What her save shows
- **38 places** where two pieces of different counts (both 2+) meet across a node. 35 are already fans: no two
  meetings cross, and each meeting has a track that meets nothing else of the other piece (381 and 767 full fans;
  722, 896, 370 and all her splits, 392, 500, 522, 523, 532, 706, 968, 998, 999, one-to-one windows).
- **504**: triple e400 x double e404, all 6 pairs stored (every track to every track): the crossing marks. Its third
  port, e407, is a linked crossover single with its own pair; it stays.
- **692, 693**: plain joints, quad x triple and quad x double, no end ids: `auto_rank`'s two-port rule "counts
  differ" gives `None`, so every end across connects (12 and 8 moves), each drawn as a lead.
- T-6146 does not touch these: its `off_track` returns false for two 2+ pieces of different counts.

## The invariant
- **Her rule (12-11):** every mark drawn as a crossover is a crossover piece the player can select and delete.
- **For different counts:** between two pieces of different track counts (2+) across a node, the meetings are a fan:
  no two cross (in within-port `pos` order), and no meeting joins two tracks that each meet another track of the
  other piece. A fan draws as merging tracks; anything else draws a diagonal between two tracks that both carry on.
- **Auto's fan** (where nothing stored decides): the narrower's active tracks (not loose, not linked) carry on rank to
  rank into a window of the wider's active tracks; the wider's tracks outside it merge into the narrower's outer
  track on their side. The window is centred; an odd one out leaves it toward the running side, looking out of the
  node along the wider piece (`bundle_widen`'s carry with no lean). Equal active counts give rank to rank, and a
  single gives every track to it, so this one rule is also today's two-port rule for those cases.
- **Auto defers to stored pairs:** between two such pieces that already have a stored pair at the node, Auto adds
  no meeting. A way change (`way_conns`) or a fresh end (`convert_node`) then never adds a switch beside a drawn
  window.
- **Why nothing simpler works:** hiding leads keeps the moves (a hidden switch, R9 broken). Rank to rank only (extras
  unconnected) cuts 692's and 693's outer quad tracks off and stops their lines; the fan keeps every track reachable
  and is what her drawn tapers already are. An Auto fan that ignores stored pairs breaks drawn windows: a double on the
  left two of six tracks, then the third reversed, would pair it with the double's left track, across the window's.
  A rule over a whole side of the node (one wide piece splitting into several narrower ones) is bigger, and needs no
  change today: drawing pairs splits in order (R57), and her splits are all stored and clean.

## Changes (net/conns.rs unless named)
- **`off_track`**: a third case, two pieces of different counts not decided by T-6146's `branch_track` (both 2+, or a
  single whose 2+ piece does not carry on): off the track iff not on Auto's fan. Active ranks are computed once per
  `connector` call, as the port ranks are (`auto_rank` returns both); nothing per pair beyond an index.
- **`connector`** calls `off_track` at every node with 2+ ports, not only 3+. **`auto_rank`** keeps only the
  rankings: its two-port branch goes, since the fan gives the same answer for same counts, equal active counts and
  singles. In the Auto branch, two different-count 2+ pieces with a stored pair between them do not meet (a port pair
  set read once from `conns_at(n)`).
- **`off_track_pairs`** (I6, the load drop): add the different-count 2+ case. Broken when two meetings cross or a
  meeting joins two tracks that each meet another of the other piece; then return its stored pairs `off_track`
  refuses. For 504 that keeps exactly Auto's fan (all six include it).
- **`keep_on_track`** (T-6146, the drawing filter): leaves different-count 2+ pairs alone (judged as a set by I6, not
  pair by pair, so a drawn window off-centre is kept).
- **`nearest_pairs`**: a drawn track meeting a 2+ group across pairs with the one nearest track (T-5121's branch,
  now for any drawn count), not the nearest leaving and nearest arriving. That is R57's "one to one in lateral
  order"; the old rule crossed the track between on A A B B. A single across keeps today's branch.
- **wasm/saves.rs `has_auto_off_track_step`**: counts unconverted 2-port nodes too (692, 693), not only 3+.
- **save.rs**: a new level replacing T-6146's (`trainworld/sim/save-levels/T-6150.level`, "T-6150: pieces of
  different counts meet in fans"); `save/decode.rs` `decode_at` and the two tests reading the old constant minus 1
  read it. Saves made between T-6146 and this (8800) then get the drop and mend too.
- **Docs and comments**: module doc and `auto_rank`, `nearest_pairs` docs; `wasm/oneway.rs` `way_conns` Bundles doc
  ("every end across onto other different-count pieces" becomes "by the fan, none beside stored pairs");
  `wasm/draw.rs` `branch_slots` comment. **docs/track-rules.md R13** adds: "Pieces of different counts meet in fans:
  each extra track merges into the narrower piece's outer track on its side, and no two meetings cross." Code adds
  `off_track`; check adds the t6150 tests. **docs/track-and-service.md**: the drawing paragraph (each drawn track
  pairs with the nearest track across; drop "on A A B B one of them crosses the track between") and the plain-joint
  sentence ("else onto every track across whose way fits" becomes the fan). **DECISIONS.md** track area: T-6150
  reverses T-4913's nearest-leaving-and-arriving pairing for 2+ groups under her 12-11 rule.
- **Tests that may change on purpose:** a pair count or mate list at a different-count node. Update the value with a
  "T-6150: fan" comment and keep every other claim. A player act refused, a line no longer running, or an I1-I6 note
  in any test or scene: stop at the first and report test, expected, got (CLAUDE.md). An I6 note from a writer this
  plan doesn't name is a writer to find, not a test to change.

## New tests (what each must show)
- conns_tests `t6150_a_wider_end_meets_a_narrower_one_in_a_fan`, for counts (3, 2), (4, 2), (4, 3): draw the wider
  route, then the narrower one from its end (the player's path; T-6146's t6146 conns test draws the same way). Then
  write the node's pairs as her 504 (every wider track to every narrower one; one raw `set_conns`, as
  `t6111_old_clip_with_full_x_pastes_rank_to_rank` does). `off_track_pairs` lists exactly the pairs off Auto's fan.
  Paste the save as a clip at the old level: the pasted node holds Auto's fan (each wider track one narrower track,
  none crossing, every narrower track met), I6 clean, and `leads_at` there has no lead whose two tracks each meet
  another of the other piece.
- conns_tests `t6150_a_double_off_a_grouped_quad_meets_one_track_each`: `four_track()` (ways W W E E), a double drawn
  mid-way off Main to one side (as `t3969_branch_off_aabb_quad_flies_over` draws it, ramps off). At the branch node
  each branch track has one mate per quad half, the two tracks on its side; I6 clean; no lead across a quad track.
  Stop rule: if master's run of the same drawing pairs no track across another (no crossing to remove), stop and
  report: the reading of `nearest_pairs` is wrong.
- mend_tests `t6150_her_day107_tapers` (ignored; env `T6146_SAVE` and the loader of `t6146_her_day107_branch_singles`):
  load her day-107 save. At 504, e400 and e404 keep 3 pairs, each triple track one double track, none crossing, and
  e407's pair stays (master's decode has 7 at 504: print both counts). At 692 and 693 the compiled moves between the
  quad and the triple or double are Auto's fan (4 each). No lead at 504, 692, 693 joins two tracks that each meet
  another of the other piece. Every dropped pair was in the decoded save's `off_track_pairs`. `load_stopped_links`
  empty, else stop and report its printout. No I1, I5, I6. Its own save reloads dropping nothing. Print the lines
  that stepped over a dropped or refused move and what the mend laid.

## Readers (grep, master fa56ecc1e; conns.rs lines move with T-6146)
| Thing | Readers | Owner |
|---|---|---|
| `connector` | compile.rs:567 `compile_node`; bundle_ways.rs:26 `node_at` (ends.rs `end_target`, `opened_spreads`); net/conns.rs:255 `off_track_pairs`, :337 `convert_node`, :459 `bundle_pick`, :725 `home_mate`, :760 `has_track_partner`, :785, :801 `track_partner_inner`, :848 `carried_partner`; loops.rs:328 `loop_link_ops`; wasm/oneway.rs:361 `way_conns`; wasm/route.rs:1557 `carry_pick_across`; T-6146 tree wasm/saves.rs `has_auto_off_track_step` | net/conns.rs |
| `auto_rank` | net/conns.rs:219 `connector` only | net/conns.rs |
| `off_track` (T-6146) | `connector`, `off_track_pairs`, `keep_on_track` (T-6146 tree) | net/conns.rs |
| `off_track_pairs` | invariants.rs:436 (I6); net/conns.rs:313 `drop_cross_pairs`; tests lane_preview_tests.rs:680, :692; mend_tests.rs:662; trackflip_tests.rs:969, :975 | net/conns.rs |
| `drop_cross_pairs` | wasm/saves.rs:185 `load`; wasm/copy.rs:162 (paste) | net/conns.rs |
| `keep_on_track` (T-6146) | wasm/route.rs `pair_route_ends`, after `nearest_pairs` (T-6146 tree) | net/conns.rs |
| `nearest_pairs` | wasm/route.rs:1994 `pair_route_ends`; comment wasm/draw.rs:968 | net/conns.rs |
| save level | save.rs:360 (`TRACK_FOR_TRACK_LEVEL`, T-6146 renames); save/decode.rs:85; net.rs:1446; net/conns.rs:305; lane_preview_tests.rs:687; trackflip_tests.rs:973 | save.rs |

`end_target` (via `node_at`) gains the "one track" answer for an Auto extra track, so a laid taper's extra track eases
onto the track it merges into. `track_partner_inner` and `home_mate` get 1-to-1 answers where every end connected.

## Deletes
- `auto_rank`'s two-port branch (ranks among active ends, `None` when the counts differ): the fan covers it.
- `nearest_pairs`' nearest-leaving-plus-nearest-arriving pairing for a 2+ group across.
- wasm/draw.rs `branch_slots`' opposite-way extra slot and its comment (it mirrored that pairing for station clearance).
- T-6146's save level constant (replaced) and the A A B B crossing sentence in docs/track-and-service.md.

## What the player will see
The crossing marks where three tracks meet two (her node 504) and where her four-track piece meets three and
two tracks end to end (692, 693) go when her save loads. Where pieces of different track counts meet, each track of
the wider piece carries on into one track of the narrower, and its extra tracks merge into the outer one on their
side. A train changes between those tracks only over a crossover: a line that used a removed link gets one as the
save loads, free and built, or stops with the existing notice (reused). Drawing a double (or any 2+ route) off a wider
piece joins each drawn track to one track: off a quad running W W E E, a double leaving to the left takes the two
left tracks, both one way, and a line running both ways there needs a crossover, which the router lays (D1). No new
player text. Changelog (area track, `--fix`, note "extends T-6146"): "Crossover marks you couldn't delete where tracks
of different counts meet are gone". It changes how lines route and what drawing joins: an ack.

## Edit time
No new scan. The fan reads one node's ends, ranked once per `connector` call; the stored port pairs are read once
from that node's pairs. `compile_node` and the writers already build `connector` per node. I6 stays at touched nodes.
The load step runs once per old save (as T-6111's and T-6146's), now also walking line steps at 2-port nodes with no
pairs. Nothing per preview beyond what `connector` already costs.

## Derived state
None new. Pairs are stored once; Auto decides only ends with no id, and the load drop rewrites old pairs once by the
same predicate. `bundle_widen` holds the same fan for a drawn taper by drawn place (uneven spacing included); a second
copy, not folded here, named for the code health review.

## Production files
- trainworld/sim/src/track/net/conns.rs#off_track#auto_rank#connector#off_track_pairs#keep_on_track#nearest_pairs#drop_cross_pairs
- trainworld/sim/src/track/wasm/saves.rs#has_auto_off_track_step#load
- trainworld/sim/src/track/save.rs (level), trainworld/sim/src/track/save/decode.rs#decode_at, trainworld/sim/save-levels/T-6150.level
- trainworld/sim/src/track/wasm/oneway.rs#way_conns (doc), trainworld/sim/src/track/wasm/draw.rs#branch_slots
- trainworld/sim/src/track/wasm/conns_tests.rs#t6150_a_wider_end_meets_a_narrower_one_in_a_fan#t6150_a_double_off_a_grouped_quad_meets_one_track_each
- trainworld/sim/src/track/wasm/mend_tests.rs#t6150_her_day107_tapers
- trainworld/sim/src/track/wasm/lane_preview_tests.rs, trainworld/sim/src/track/wasm/trackflip_tests.rs (level constant only)
- trainworld/docs/track-rules.md (R13), trainworld/docs/track-and-service.md, trainworld/DECISIONS.md, trainworld/docs/test-scenes.md (her day-107 row: add 504, 692, 693)
- Overlap: launches after T-6146 lands (same files). Check other open trees at launch.

## Done command and tests
- Fixtures: the route tool for the taper test (as T-6146's conns test); `four_track()` (docs/test-scenes.md) for the
  branch; her day-107 save for the mend test.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6150`, then `t6146`, `t6111`, `conns_tests`,
  `lane_preview_tests`, `branch_tests`, `scene_tests`, `invariants_tests`
- `agent_cargo.py test t6150_her_day107_tapers -- --ignored --nocapture` (env `T6146_SAVE` = her save), and
  `t6146_her_day107_branch_singles`, `t5531_real_saves_hold_invariants`, `t6111_her_day105_crossover_nodes` (stay at
  0 breaks, nothing stopped)
- `agent_cargo.py test --full` (routes move: "Trip figures, sim"); `node trainworld/checks/gates.mjs --change fix`.
  The orchestrator runs the NYC figure diff at landing.

## Estimate and builder
About 90 min: rule and writers 35, tests 25, runs and full suite 30. Similar: T-6111's pair-rule landing (309587ced,
+387 lines, 139 min launch to landing with reruns), T-6111c (+46, 37 min); T-6146 was planned at 80 + 45 for the same
machinery, which this reuses. If it outgrows one run, split by landing: first "Drawing joins one track of a wider
piece" (`nearest_pairs`, `branch_slots`, `keep_on_track`, docs; about 35 min, no I6 change), then the rest (Auto fan,
I6, level, mend, her-save test; about 65). Builder: Gemini Neon (track work).

VERDICT: simplest. One case added to T-6146's `off_track`, which Auto, I6, the load drop and the drawing filter
already read, plus one condition in `nearest_pairs`; the two-port special case goes. The one thing left out, a wide
piece splitting into several narrower ones with no stored pairs, has no instance in her save and is not made by
drawing.
