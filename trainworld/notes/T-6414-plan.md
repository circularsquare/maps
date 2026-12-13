# T-6414 plan: new track runs straight and closes up only as needed

**Orchestrator 10, 12-13 11:20, before the plan check: build L1 only.** Step 0 is dropped: she said afterwards that shape 19's tracks don't cross ("the tracks dont actually cross, they just kinda come close to crossing but it marks it as a flat junction"); that X is a false flat-crossing mark, T-6416 (crossings found between piece centre lines, net/derive.rs find_crossings). L2 is dropped too: it would change the last-80 m bend she just approved on 8800 ("i htink the single off a quad takes the correct path / it looks fine"). Revisit L2 only if she raises it. Order with T-6121 (both change spread.rs way_out/spread_group, never together): T-6121 L1, T-6121 L2, then T-6414 L1.

Written 12-13 against master e3f38e815, read only; nothing here was run. Paths are under `trainworld/sim/src/track/`
unless they start with `trainworld/`. Sources: her 12-13 answers (asks-log -19, -29, -43, -50, -51; DECISIONS Track
2026-12-13), notes/her-answers-2026-12-13.md sections 4, 5 and Round 2, notes/T-6394-plan.md, T-6396-plan.md,
T-6397-plan.md. **Step 0 plus two landings**, each one Astra run: L1 (the station's curve) and L2 (a drawn track's
far end). Order against T-6121 at the end.

## What happens now
- **Station side** (net/spread.rs `spread_group`, T-6394): where a station's tracks carry on as another bundle (a
  parting, or fewer tracks, R66), each track gets an S back to its own line: for a lone single or an evenly pushed
  pair, a bend toward the centre line of the piece it came off. Part 1 closes before a parting on an S down to
  40 km/h (her -43: no). Part 2 holds the push to a parting and lengthens the S only until the rail "moves only
  outward" (`outward_length`), else master's S. Her quad (side platforms on a quad: gaps 4/10/4, pushes +3, +3, -3,
  -3): a double off the top two is pulled 3 m toward the quad's middle though already 4 m apart.
- **Route side** (ends.rs `end_eases`, `lateral.rs` `taper_lens`): a new track whose far end meets track at a
  different sideways place eases over its last 80 m (single) or 40 m (bundle) (T-6396, her -51: change it).
- **Shape19** (her 8800 screenshot, her-8800-1213-shape19.png): an island station's two tracks meet at one point
  about 160 m past the platform and swap sides. Cause not known from the code alone: Step 0.

## Simplest model and invariant
- The true model is rails stored per track (T-5489), about 50 landings, someday. Within today's storage the station's
  push stays stored once in `Station::spread` (T-5880: no stored ease or base offset holds a push), so deleting or
  re-spreading a station still moves both sides of every joint together. Only how far the push runs changes.
- **L1 invariant:** past a station's platforms, a bundle the station's tracks carry on onto as another bundle, whose
  every track the station pushes by the same amount ("pushed evenly": a single, or the top two of her quad), keeps
  that push: held to the joint and spread over the room ahead, up to 4x the full curve. Every other bundle closes on
  the station's normal full-speed S, which already crosses such joints (master). No shortened, slower S before a
  joint (her -43); where the full S fits before the joint it ends there anyway (her -50, "keep the normal curve").
- **L2 invariant:** a track the player draws spreads any sideways difference between its two ends over its whole
  length, so it runs straight between where it really starts and ends (her -51); no 80 m or 40 m end ramp.
- **Why nothing simpler:**
  - The pushed place as the leaving piece's own line (base offset): T-5880's jump when the station is deleted.
  - Splitting each push into a kept part and a closing part (two records per track): readers assume one push per
    (owner, piece, key) (`room_out`'s `has_push`, the T-5088 cap loop, `spread_clear`'s base). Only a bundle pushed
    unevenly in one direction would need it; no template makes one (island double: +3/-3; side quad: +3/+3 and
    -3/-3; island quad: +6, 0, 0, -6, where the closing S moves only the pushed track, already "only as needed").
  - Keeping part 2's outward search: it is the bend her quad example rejects, and Step 0 may show it in shape19.
  - Blending to the track's real end with no cap: `spread_clear` samples every 5 m along each push against every
    piece near it, so a 3 km blend costs about 20x today's per spread compute. 4x full (400-700 m) is T-6394's
    existing cap; 3 m over 400 m is under half a degree. That is the lie, recorded in DECISIONS.

## Step 0, about 15 minutes, before either landing (can run now, alone)
A one-off ignored cargo test in the worker's tree, deleted before the report: `mend_tests::load_real` on
`C:\Users\anita\Downloads\trainsworld-niigata-day-5.save`, the station named "Nakanoyama 2-chome". Print its stored
pushes, and for every piece within 400 m along its tracks: track count, what meets at each end node (parting,
crossover, branch, plain), stored eases per track, and each track's `track_off_at` and `spread_push_at` every 10 m.
Classify where the two rails meet:
- (a) a station push brings them together (part 1 or part 2 of T-6394): L1's case; copy the shape (platform end to
  joint distance, angles) into L1 test 2 below.
- (b) stored end eases bring them together (a double's end eased onto two singles that start on one point, or the
  reverse): L2's ground or R5's; stop and report the shape as a question about docs/track-rules.md R5.
- (c) anything else (a crossover's own shape): stop and report.

## Changes, L1 (station side)
- **net/spread.rs `Leg`:** `parted` becomes `leaves`: entered where the station's tracks carry on as another bundle:
  `parts_at` (as now) or onto a piece with fewer tracks than the one before. **`way_out`** sets it (one more test).
- **net/spread.rs `spread_group`:** the per-lane loop splits in two passes over the same work. Pass 1, per moved lane
  and side: the walk and its stop (`way_out`, `room_out`), as now. Then one map: each `leaves` leg's piece with the
  push every station track reaching it carries there (the lane's `d`, signed as `on_leg` signs it). A leg is
  **even** when every track of its piece is reached and all pushes agree within 1 mm. Pass 2, per lane and side:
  the first even `leaves` leg before the stop, closer than `full + SPREAD_CLEAR_M`, and not excluded by the R3 filter
  (T-6394's: a leg whose piece and key already hold this owner's push in a restricted refresh). If there is one: re-walk
  to `at + 4 * full + SPREAD_CLEAR_M` (as now), room = the lesser of `4 * full` and the stop less the clear and `at`;
  hold = `at`, the S length = room, its speed `vt` from `full` up, else `fit_room`'s; below `least`, the Hard arm's
  refusal. Otherwise master's match. Part 1's Hard stop at the parting goes: with `full` as its condition it is
  master's S.
- **net/spread/parting.rs:** `outward_length` goes; `on_leg` stays (the emit loop's one mapping).
- The T-5088 cap loop keeps held sides with the hold in their extent (unchanged).
- **Docs:** docs/track-rules.md new row R82 (T-6394's proposal, reworded, 23 words): "Past a station's platforms,
  tracks carrying on as a bundle the station pushes evenly run straight on; others close up as at any station."
  Code: `net/spread.rs` `spread_group`, `way_out`; Check: the L1 tests. docs/track-and-service.md: the S paragraph
  T-6394 added becomes this rule in two sentences. DECISIONS.md: the 4x full lie, under the 12-13 Track entry.
- **Changelog** (area track, `--fix`, `--note "supersedes T-6394's"`): "Tracks carrying on from a station as a single
  or an evenly spread pair run straight on instead of curving back toward the station's other tracks."

## Changes, L2 (route side)
- **lateral.rs:** `laid_lens(d, len)`, beside `taper_lens`: the whole piece for each end that owes.
- **ends.rs `end_eases`:** a piece in `laid.runs` (a stroke the player drew: `LaidEnds::run`, set by draw.rs
  `push_pieces`) takes `laid_lens`; every other laid piece keeps `taper_lens`. That leaves passing tracks
  (passing.rs), loops (loops.rs), R70's added track (crossings.rs `drawn_added_track`), reshapes, moves, Construct
  and old-save loads as they are: their tracks leave and come back, and a whole-piece ramp would lay them on top of
  the track beside. Worker check: whether route.rs `part_route`'s pieces (its `Op::Laid`, `runs: vec![]`) are parts
  of the drawn stroke; if so they join `runs` there.
- **Docs:** R6 (24 words): "A new track lies on its off-centre end's line and spreads any sideways difference
  between its ends over its whole length, else is refused." docs/track-and-service.md "On the track's line": the 80 m
  end ease sentence goes.
- **Changelog** (area track, `--fix`): "A track drawn onto other track off to one side runs straight between its
  ends instead of bending over its last 80 m."

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `Leg::parted` -> `leaves` | set net/spread.rs:1436 (`way_out`); read :1187 (`spread_group`) | net/spread.rs |
| `parts_at` | net/conns.rs:1134; read net/spread.rs:1436 only | net/conns.rs |
| `outward_length` (goes) | net/spread/parting.rs:16; called net/spread.rs:1231 only | - |
| `on_leg` | net/spread/parting.rs:4; net/spread.rs:1270 (emit); parting.rs:30 (goes with `outward_length`) | parting.rs |
| `way_out` | net/spread.rs:602 (`spread_affected_by`), :1148 (`own_way`), :1180 (lanes), :1414 (`pushed_pieces`, test) | net/spread.rs |
| Stored pushes, longer on even legs | Push::throat net/spread.rs:585, world/ops.rs:503, wasm/draw.rs:1075 (gone after T-6121 L2); `pushes_price` net/spread.rs:1722; `spread_clear` :1283; `slow` :1600 -> `track_limits` :1621; drawn.rs:145; ends.rs:295; loops.rs:216, :226; passing.rs:179; compile.rs:329, :336; wasm/across.rs:514; wasm/beside.rs:229; wasm/draw.rs:627, :1037; wasm/move_plan.rs:608-629; wasm/rebuild.rs:1438; wasm/stations.rs:1646; world/history.rs:291; world/load.rs:258, :283; world/ops.rs:160-309, :577, :1120, :1162; save/encode.rs:1102, :1111 | `Station::spread`, unchanged |
| `end_eases` | world/reroute.rs:396 (`end_ops`: reroute.rs:98, mend.rs:189, history.rs:456 ghost, load.rs:290); world/load.rs:219; tests (save/tests.rs:1946, offset_tests.rs, spread_tests.rs settle checks: `is_empty` holds, already-met ends owe nothing) | ends.rs |
| `taper_lens` | ends.rs:254 (non-run pieces after L2); drawn.rs:24 (E16 live links, unchanged); wasm/crossings.rs:496 (unchanged) | lateral.rs |
| `LaidEnds::runs` | set ends.rs:62 (`run`), wasm/draw.rs:535 (`push_pieces`); read reroute.rs (`carried_ways`), and `end_eases` after L2 | ends.rs |

## Deletes
- L1: `outward_length`; part 1's Hard stop at a parting; `Leg::parted` (renamed); T-6394's two sentences in
  track-and-service.md; the t6394 tests' "outward" and "closes down to 40 km/h" assertions (rewritten below).
- L2: the 80 m / 40 m end ramp for drawn strokes; the "eases over 80 m" sentence in track-and-service.md.

## What the player will see
L1: a single or an evenly spaced pair carried on from a station's end (a double off the top two tracks of a quad with
side platforms, two singles parting just past an island) carries on from where the platforms pushed it, drifting
back over a few hundred metres, with no bend toward the station's other tracks and no new speed limit. A double that
stays a double past the station still closes up on its normal curve, and where it parts further out the normal curve
comes first. No shorter, slower curve before a parting any more. Where a station's curve is longer, its spread costs
a little more (more track is moved, priced as today). L2: a track drawn onto other track off to one side runs straight
between its ends; a track drawn into open ground, and the start of a branch off a quad's outer track, are unchanged.
Track already laid keeps its shape until its station is edited (L1) and never changes (L2). No new text.

## Edit time
L1: no new scan; one small map per spread compute; even legs' pushes run up to 4x longer, so `spread_clear` samples
them up to 4x as often (T-6394's part 2 already did, for partings). L2: one membership test per piece.

## Derived state
None. Pushes stay stored once in `Station::spread`; ramps are stored on the track as laid.

## Production files (for --files)
- L1: trainworld/sim/src/track/net/spread.rs#Leg#way_out#spread_group
- L1: trainworld/sim/src/track/net/spread/parting.rs#outward_length
- L1: trainworld/sim/src/track/wasm/spread_tests.rs#t6394_a_station_closes_up_before_its_tracks_part#t6394_tracks_parting_right_past_platforms_carry_on_outward (and new tests)
- L1: trainworld/docs/track-rules.md (R82), trainworld/docs/track-and-service.md, trainworld/DECISIONS.md
- L2: trainworld/sim/src/track/lateral.rs#laid_lens
- L2: trainworld/sim/src/track/ends.rs#end_eases
- L2: trainworld/sim/src/track/wasm/offset_tests.rs#t6396_a_branch_with_ends_on_different_lines_leaves_its_track#t6397_a_squeezed_lead_in_keeps_its_track
- L2: trainworld/docs/track-rules.md (R6), trainworld/docs/track-and-service.md

## Tests, done command, fixtures
Each landing first writes its tests and runs `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6414` on
master's code; each must fail on master as said. One that passes on master: stop and report the shape.
- **L1 test 1, `t6414_a_double_off_a_quad_carries_straight_on`:** t6183's `make_fixture` with `TEMPLATE_SIDE` on the
  quad (gaps 4/10/4); a double from the top two (t6115's `set_route_join` on keys 0 and 1). Must show: the
  station's pushes on the double's two tracks are equal, held from the joint, S length at least `full` (on master,
  `full` with no hold, so this fails); the two rails stay 4.0 m apart (1 mm) every 5 m; `track_limits` equals
  `edge_limits` on the double; after `remove_station` the rails meet at the joint within 1 mm (T-5880).
- **L1 test 2, rewrite of `t6394_tracks_parting_right_past_platforms_carry_on_outward`:** Step 0's shape (a), else
  T-6394's fixture. Must show: each single holds the station track's push to the parting; sampled every 5 m to
  400 m, the distance between the two singles' rails never shrinks by more than 1 mm (no crossing); no S cap on a
  single; `remove_station` joins within 1 mm.
- **L1 test 3, rewrite of `t6394_a_station_closes_up_before_its_tracks_part`:** her -43 case, platform end 80 m before
  the parting. Must show: no push on the double ends before the parting (held), no S cap on the double, the singles
  carry the push. The delete-and-redraw half stays.
- **L2:** t6396 and t6397's "offset stays 2.0 (6.0) m to 80 m before the far end" becomes "the offset moves from the
  near end's value to the far end's, never back, over the whole piece, and the far end meets its track within 1 mm".
- **Stop rules:** any other failing test (t6115, t6183, t6197, t5880, t6070, t6233, t6186, branch_tests, mend_tests,
  passing and loop tests): stop at the first, report test, expected, got, and which is right. No other expectation
  changes.
- **Done:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`; `node trainworld/checks/gates.mjs --change fix`.
- **Budget:** "Trip figures, sim", without `--full`; the orchestrator's NYC figure diff at landing for L1 only (speed
  caps move only near stations' leaving tracks). No WASM build, game run or benchmark.

## Order with T-6121, and overlap
- L1 and T-6121 L1 both change net/spread.rs `way_out` and `spread_group`: never together. **T-6121 (both
  landings) before L1:** L1 makes even legs' curves up to 4x longer, and until T-6121 L2 a branch clicked there
  slides past the whole curve (`branch_end` reads `Push::throat`) or is refused. L2 shares no function with T-6121
  (ends.rs `end_eases` vs `opened_spreads`) and can run beside either. Step 0 can run now.

## Estimate and builder
Builder Astra (codex_agent.py). Similar: T-6394 71 min start to landing (+119/-71), T-6396 17 min, T-6397 12 min
(agent-tokens.jsonl). Step 0 about 15 min. L1: about 60 production lines in, 70 out, three tests: **70-85 min**.
L2: about 15 production lines, two rewritten assertions, two doc lines: **25-35 min**.

VERDICT: simplest
edit time ok
derived state: none
visible: evenly pushed tracks carry straight on from a station; drawn tracks run straight to a sideways end
gaps: the blend stops at 4x full, not the track's real end (DECISIONS lie); unevenly pushed one-direction bundles
keep master's S (no template makes one); a multi-piece stroke spreads its end difference over its last piece only;
E16 linked singles keep 80 m live ramps; shape19's cause waits on Step 0
