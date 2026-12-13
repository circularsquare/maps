**Mid-build call 3 (orchestrator 13, 12-13 15:45, design round after three stops):** L2 is built to notes/T-6121-design3.md and the calls at its top, which supersede mid-build call 2 below where they differ: one way_out walk filtered by a station's stored pushes (`Covered`); a restricted refit caps the station's S at any fork whose branch tracks aren't covered, including the end of any admitted way whose outgoing tracks are all unadmitted (design 3's cap, its check's fix 2); a branch is admitted only when its parent is (review 3, claude-reviews/t6121b-review3.md); `Forks` goes and the sibling rule is derived from the pushes. From the gap diagnoses (claude-reviews/t6121b-gaps.md, t6121b-heading.md, the t6121c measurement): a branch takes its start heading from the half of the track it continues, at a joint (`End::Node`) and at a split (`End::Edge`).

**Mid-build call 2 (orchestrator 10, 12-13 14:10, notes/T-6121-diag2.md, plan gap):** tracks that leave one turnout are not each other's neighbours within the S: `spread_group` returns each fork's sibling pieces within reach, and `spread_clear` skips a pair of sibling pieces from one fork as it skips pieces sharing a node (spread.rs:1350). This removes the false StationThroatRoom for a double branch whose diamond lies past the next joint; no fixture or expectation changes.

**Mid-build call (orchestrator 10, 12-13 11:30, review artifacts/trainworld/claude-reviews/t6121-review.md finding 1, PLAN CHANGE settled: yes):** where a branch end connects to several tracks of one piece, the branch walk follows every one of them, not only the rank partner (each track is its own unit, DECISIONS Track 12-13); this closes T-6111's 2.67 m gaps. The walk moves to `net/spread/way.rs`.

# T-6121 plan: a branch can start on a station's curve

Written 12-13 against master e3f38e815, read only; nothing here was run. The five fixes and the visited-set guard of
the Neon check (notes/T-6121-check.md) folded in after reading the code. Paths are under `trainworld/sim/src/track/`
unless they start with `trainworld/`. Sources: her 12-13 yes on a-2026-12-13-52 and her -31 ("we shouldn't be
refusing things on station's curves in general"), notes/her-answers-2026-12-13.md section 6 and Round 2 part 31,
notes/T-5880-plan.md, notes/T-6395-plan.md, notes/T-6394-plan.md. **Two landings** (the estimate there, about
2 hours, is over one run): L1, the station's curve runs on through a branch; L2, a branch may start on the curve.

## What happens now
- A station's S is laid by net/spread.rs `spread_group`. `way_out` walks each moved track through nodes where it has
  one partner (`Through::PastCrossover`); a branch node stops it (only legacy load walks past one), so `room_out`
  calls it a hard stop and the S is fitted to end 20 m before it, slower, or the edit is refused ("No room to spread
  out tracks here"). That is what lengthening a station near a branch does today (her-answers R2-31).
- A new branch on the curve: wasm/draw.rs `branch_end` slides the click past the push's throat (E29, T-6395), and
  ends.rs `opened_spreads` refuses a laid end that meets a pushed track it does not carry on from one to one
  (`StationCurve`, R59). The refusal came from T-5880: a branch's end kept its own copy of the push in its stored
  ease, and deleting or changing the station left its rails 3-8 m off.

## Simplest model and invariant
- **Invariant: a branch's first stretch on a station's curve is one more leg of that station's S, stored once in
  `Station::spread` like the legs it already runs onto across plain joints (T-4940, T-6394).** Every station change
  (move, lengthen, delete, re-spread) works the push out again with the main track, so the rails meet within 1 mm.
  The branch's own stored ease never holds a push (T-5880's rule, kept): it is laid onto the unpushed rail.
- The branch leg takes the main track's S as it continues past the node (`on_leg`, the mapping the emit loop already
  uses), so at the node the branch has the main rail's place and slope, then runs out the rest of the S.
- **Every track beyond the node is a branch way, whatever its width.** Where the station's track stops at a node it
  doesn't pass plainly, each track its end connects to there becomes a branch way, the same-width one included; the
  main way ends at the node as it does today. So `2 -> 2 + 2`, `1 -> 1 + 1` and a single off a double are one case,
  and every reader of the main legs sees what it sees now.
- **Why nothing simpler:**
  - Drawing the branch's end where the main rail is, live (E16's `linked_end_offs`): singles only (it refuses wider
    pieces so it cannot recurse), so a double off a quad's pair (R69) is left out, and it is a second way for a
    push to reach a rail.
  - Fitting the S as a hard stop before the branch (T-6395's closing note): shortens and slows the curve and puts
    the branch off it, which her R2-31 answer turned down.
  - Keeping the refusal: her -31.

## Changes, L1: the station's curve runs on through a branch
- **net/spread.rs `way_out`:** its walk is unchanged. Where it stops at a node that is neither a loose end nor a
  station, it returns every track this track's end connects to across that node, whatever the width (the node's pairs,
  `node_at(n)`'s `conn`, as `opened_spreads`' `connects_key` reads them; crossover singles excluded, E16), each as a
  branch way: its own `way_out` from that end, its legs' `at` counted on from the node. `track_step` with
  `Through::PastTurnout` is no use here: it returns None as soon as a second same-width piece leaves the node
  (net/corridor.rs:110-114), which is the `2 -> 2 + 2` and `1 -> 1 + 1` shape of t5880, t6395 test 1 and t6115 part 4.
  Branch ways nest (a ladder inside the S) and all of one call share one set of visited pieces with the main way, so a
  short loop or yard ladder can't fan out or walk a piece twice. The return becomes a small struct (legs, ended,
  branches).
- **net/spread.rs `spread_group`:** per side, the stop is the nearest of the main way's and each branch way's
  (`room_out` on each). The main way's end at a node with branch ways is not a stop of its own (its `ended` reads false
  for `room_out`). On a branch way, `Stop::Loose` is ignored (the branch carries the push to its own loose end; today a
  `Loose` would set `open[side]` on the main track) and `Stop::Station` counts as `Stop::Hard(dist)` (the seam arm
  looks its piece up in the main way, `way.iter().find(..).unwrap()`, and would panic; a station on a branch is not
  seamed to). `Moved` keeps the branch ways; the emit loop pushes onto branch legs with the same reach and `on_leg` as
  main legs, but from each branch way's first leg: `pushed_legs` skips leg 0 because on the main way that is the
  station's own piece, so it takes how many legs to skip (1 on the main way, 0 on a branch way). T-6394's parting
  logic reads the main legs only.
- `spread_affected_by` and `own_way` read the main legs (`own_way` must not count a branch as the station's track);
  stored branch pushes are checked by `spread_affected_by` like any stored push.
- **Docs:** docs/track-and-service.md, the S paragraph: a branch off a station's track no longer ends its curve; the
  curve runs on into the branch's first stretch. No track-rules row changes in L1 (R59's refusal still holds).
- **Changelog** (area track, `--fix`): "Lengthening or moving a station near a branch keeps its full curve, and the
  branch moves with it."

## Changes, L2: a branch may start on the curve
- **ends.rs `opened_spreads`:** returns three lists, and judges per track of the laid end, not per piece end. For each
  track slot of the laid piece `e`: if it connects across the node to two or more tracks the station pushes apart
  there, the node goes to `refused` (one track can't meet two rails held apart: t5880's 1-track dead-end case);
  otherwise each pushed track it connects to and does not carry on from sends the owner and `e` to a new `branched`
  list. Counting per piece end, as the loop does today, would refuse a double branch off a double or a side-platform
  quad, whose two tracks each meet one pushed track. **world/reroute.rs:** `branched` joins `plan.opened`, so the station re-spreads and L1 gives the branch
  its leg. **world/load.rs `ends_push_free`** (old saves only) keeps `branched` ends as saved, as it keeps refused
  ones today. **wasm/mend.rs** rejects `branched` like `refused`, as today.
- **wasm/draw.rs `branch_end`:** `edge_reaches` drops its stored-push arm; platform reaches (`PLAT_TURNOUT_CLEAR`)
  stay, so a click on a platform still moves off it, and a click on the curve stays where it is. Doc comment.
- **Text:** `issues.stationCurve`: "Track can't branch where a station is curving tracks apart." -> "Track can't join
  both tracks where a station is curving them apart." context.json: "Refusal of a track that would join two of a
  station's tracks where the station curves them apart." Other locales through checks/i18n.mjs.
- **Docs:** docs/track-rules.md R59: "A branch may start on a station's curve; the station moves its first stretch
  with its own tracks." E29 (exception to R59): "A track joining two tracks where a station holds them apart is
  refused." R8 adds "or a branch starts on its push". docs/track-and-service.md: T-6395's "20 m past the curve"
  sentence for branches goes. DECISIONS.md: the 12-10 refusal entry marked superseded (her 12-13 -31, -52).
- **Changelog** (area track): "Track can branch off a station's curving tracks, and stays joined when the station
  changes."

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `way_out` | net/spread.rs:602 (`spread_affected_by`), :1148 (`own_way`), :1180 (lanes), :1414 (`pushed_pieces`, test) | net/spread.rs |
| `Leg` / `pushed_legs` / `on_leg` | built net/spread.rs:1429; `room_out` :1452; `pushed_legs` :1269, :1408, :1415; `on_leg` parting.rs:4, called :1270, parting.rs:30 | net/spread.rs |
| `track_step` `PastTurnout` (read, unchanged) | net/corridor.rs:75, None at :110-114 on a second same-width piece; `way_out`'s legacy and `allowed` arms (net/spread.rs:1426, :1433); stubturn.rs:276 | net/corridor.rs |
| node pairs (read) | `node_at(n)` `ends`/`conn`, as ends.rs:336-341 `connects_key` reads them | net |
| `spread_group` stops on a branch way | net/spread.rs:1197-1222 (`Loose` sets `open`; `Station` looks its piece up in the main way, :1211) | net/spread.rs |
| `opened_spreads` | world/reroute.rs:106; world/load.rs:263, :273, :286; wasm/mend.rs:165; spread_tests.rs:3730-3731 (t6070 case 6, a 2-tuple and `!pre_r.is_empty()`) | ends.rs |
| `SpreadPlan::refused` -> `StationCurve` | world/ops.rs:998, :197, :207-212 (unchanged, merges only) | world/ops.rs |
| `StationCurve` text | net.rs:1054; wasm/copy.rs:93; wasm/rebuild.rs:975; app/src/game/issues.ts:43; en.json:1229; context.json:1227; 17 locale messages/ and sources/ files | net.rs `Issue` |
| `edge_reaches` push arm (goes) | wasm/draw.rs:1069-1078; read by `hit_on_edge` :1081, `owner_reach_on` :1096 (`from_node_station` :1119), `slide_from_edge` via `hit_on_edge` | wasm/draw.rs |
| `Push::throat` after L2 | net/spread.rs:585 (`spread_affected_by`), world/ops.rs:503 (`spread_zone_hits`): overlap checks only; spread_tests.rs:1630 (t6395 test 1, goes), :3452 (t6115) | net/spread.rs |
| Stored pushes (now also on branch pieces) | as in notes/T-6414-plan.md's table: `pushes_price` net/spread.rs:1722 (a branch's first stretch is priced like any moved track), `spread_clear` :1283, `slow` :1600, drawn.rs:145, world/ops.rs prune in `apply_raw` (a deleted branch's pushes go) | `Station::spread` |

## Deletes
- L1: none in code (`way_out` gains its branch ways; its walk, legacy's `PastTurnout` arm included, is unchanged).
- L2: `edge_reaches`' push arm; `opened_spreads`' refusal of a single branch; R59's old text and E29's slide;
  T-6395's branch sentence in docs/track-and-service.md; the slide expectations in the tests below.

## What the player will see
L1: lengthening, moving or re-placing platforms at a station whose curve reaches a branch keeps the full curve: no
shorter, slower curve and no "No room to spread out tracks here". The branch's start moves with the station's track.
A station whose curve was shortened for a nearby branch gets its full curve back at its next platform edit, moving
that branch's start. L2: a branch clicked on a station's curve starts where clicked instead of 20 m past the curve,
and stays joined when the station is moved, lengthened, deleted or re-spread. One reworded refusal, for a track
joining both of a station's spread tracks. A station's spread price includes its branches' first stretch.

## Edit time
L1: per moved track, one extra `way_out` and `room_out` per branch track within the S's reach, and pushes on those
legs for `spread_clear` to sample (at most the S's remaining length). One visited set per call bounds nested branch
ways to each piece once. No whole-save scan, no cache skipped. L2: less
work (no slide).

## Derived state
None. Branch pushes live in `Station::spread` and are worked out by the same triggers as every other push, plus a
branch laid on a push (L2, R8).

## Production files (for --files)
- L1: trainworld/sim/src/track/net/spread.rs#way_out#spread_group#pushed_legs#spread_affected_by#own_way#pushed_pieces
- L1: trainworld/sim/src/track/wasm/spread_tests.rs (new test), trainworld/docs/track-and-service.md
- L2: trainworld/sim/src/track/ends.rs#opened_spreads
- L2: trainworld/sim/src/track/world/reroute.rs#apply_rerouted_inner, trainworld/sim/src/track/world/load.rs#ends_push_free, trainworld/sim/src/track/wasm/mend.rs#keeps_mend
- L2: trainworld/sim/src/track/wasm/draw.rs#branch_end
- L2: trainworld/sim/src/track/wasm/spread_tests.rs#t5880_branch_on_station_s_moves_past_it#t6115_tracks_carry_on_one_to_one_from_a_station_curve#t6395_a_branch_past_a_station_curve_leaves_its_spread_as_laid#t6070_old_station_ends_lose_the_push_on_load (and new test)
- L1: trainworld/sim/src/track/wasm/spread_tests.rs#t6395_carrying_on_into_a_junction_just_past_a_station_says_why
- L2: trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json, trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md, trainworld/DECISIONS.md

## Tests, done command, fixtures
Each landing first writes its new test and runs `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6121`
on master's code; it must fail as said. If it passes on master, stop and report.
- **L1, `t6121_a_station_curve_runs_on_through_a_branch`:** `island_across_joint` (spread_tests.rs:1658). A single
  branch off track 0, clicked 40 m past the stored push's throat end; then `set_station_props` lengthens the platform
  until the branch node is inside the new S (assert `spread_push_at` > 0.1 there). Must show: no issue; the main
  track's S lengths equal a fresh `compute_station_spread_full` of the same station with the branch deleted, within
  0.01 m (master: shortened before the branch, or refused); the branch rail meets the main rail at the node within
  1 mm; after `remove_station` they meet within 1 mm and no push is left; after `undo`, within 1 mm again. A second
  case on the same fixture with a double branch off the double (`2 -> 2 + 2`): both branch tracks meet their rails
  within 1 mm, each pushed from its first piece.
- **L1 rewrite (planned):** `t6395_carrying_on_into_a_junction_just_past_a_station_says_why` (a `2 -> 2 + 2`
  junction 30 m past a station) now succeeds, since the junction is no longer a stop. To keep testing
  `StationThroatRoom`, its obstacle becomes another station's platform 30 m past, a real stop.
- **L2, `t6121_a_branch_starts_where_clicked_on_a_station_curve`:** same fixture, single branch clicked at 1060 (the
  t5880 from-edge click): its node is at the click or the joint it snaps to (`JOINT_SNAP`), preview and edit have no
  issue, rails meet within 1 mm; then lengthen, shorten, `remove_station`, `undo`: within 1 mm after each. (JOINT_SNAP
  is 8 m, so a 1060 click stays off the 1080 joint.) Second case,
  a double off a quad's pair on a quad island's curve (t6183's `make_fixture`, the pick as conns_tests.rs's t6188
  test sets it): the same checks. If the pick does not reach the pair, report it.
- **L2 rewrites (planned expectation changes):** `t5880_branch_on_station_s_moves_past_it`: the first loop's branch
  sits at the click with rails joined, and the main track's pushes are unchanged; the plain-joint case may branch
  at the joint; the platform-spanning case and the 1-track dead-end refusal stay. `t6115` part 4: the branch from
  `nb` lands `platform_reach + PLAT_TURNOUT_CLEAR` past the station, no issue, rails joined. `t6395` test 1: the
  throat assertion goes; stored equals fresh stays. `t6070_old_station_ends_lose_the_push_on_load` case 6
  (spread_tests.rs:3729-3731): destructures three lists, and its 1-track branch off slot 0 now lands in `branched`, so
  the assertion becomes "opened and branched both non-empty, refused empty"; its load checks stay (`ends_push_free`
  keeps branched ends as saved). L2 also adds a double branch off a double to its new test: no refusal.
- **Stop rules:** any other failing test (t6183, t6197, t6394 pair, offset_tests' StationCurve
  ghost test, branch_tests, mend_tests): stop at the first, report test, expected, got, and which is right.
- **Done:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`; L2 also `npm run check --prefix
  trainworld/app` and `node trainworld/checks/i18n.mjs`; `node trainworld/checks/gates.mjs --change fix` (L1) and
  `--change feature` (L2).
- **Budget:** "Trip figures, sim", without `--full`. NYC figure diff at L1's landing (S caps can move where a
  station's curve met a branch). No WASM build, game run or benchmark.

## Order with T-6414, and overlap
- L1 and T-6414 L1 both change net/spread.rs `way_out` and `spread_group`: never together. **This task first:**
  T-6414 L1 makes some station curves up to 4x longer, and until L2 here a branch clicked on them slides past or is
  refused.
- L2 and T-6414 L2 share ends.rs only, in different functions (`opened_spreads`, `end_eases`): together is fine,
  rebase only. L1 and T-6414 L2 share no file.
- Suggested: T-6414 Step 0 now; T-6121 L1 beside T-6414 L2; T-6121 L2; then T-6414 L1.

## Estimate and builder
Builder Astra (codex_agent.py). Similar: T-6394 71 min start to landing (+119/-71, same function); T-6395 about
60 min with strings and docs; T-5880 68 min (Opus) for the refusal it lifts. L1: about 80 production lines (branch
ways of any width, the stop rules on them, the visited set), one test with two cases, one rewritten: **75-90 min**. L2:
about 40 lines out, 25 in (the per-track count), one new test and four rewritten, strings and docs: **55-65 min**.

VERDICT: simplest
edit time ok
derived state: none
visible: a station near a branch keeps its full curve and carries the branch with it (L1); branches start where
clicked on a station's curve and stay joined (L2)
gaps: mend still never lays a branch on a curve; old saves' branch ends on a curve stay as saved; a branch leg's S is
the main track's remainder (T-6414 L1 may later make it carry straight on)
