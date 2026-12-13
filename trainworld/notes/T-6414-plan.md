# T-6414 plan: new track runs straight and closes up only as needed

**Mid-build call (orchestrator 15, 12-13 16:45, on review claude-reviews/t6414-review.md):** (1) the Station arm keeps master's seam: its seam test and hold run on `stop.dist()`, not from `at`, with room capped at `stop.dist() - full_m - SPREAD_CLEAR_M`, so a station and the station ahead agree on their seam; the hold from `at` applies to the Hard and Loose arms only. (2) The Hard arm holds to the joint only when `stop.dist() - at - SPREAD_CLEAR_M >= full`; otherwise it lays master's curve, so holding never refuses a station master accepts (her 12-13: refusals basically 0). (3) Test 4 moves the joint about 120 m past the platforms so the outer curve fits before its loose end, and the cap compares `ext < x - 1e-6`; check the singles' `track_limits` in the hold test.

**Mid-build call 4 (orchestrator 15, 12-13 17:15, on claude-reviews/t6414-classify2.md; reverses call 1's room cap and replaces call 3):** in the Station arm's no-seam branch the room is master's, `fit_room((dist - SPREAD_CLEAR_M).min(full))`; `full_m` stays only in the seam test (`full + full_m > dist`), and this arm never uses the 4x-full cap. The reserved room for the facing curve made placement order matter and refused shapes master places (T-5088's test). Her rule: refusals basically 0.

**Mid-build call 3 (orchestrator 15, 12-13 17:00, on r-5d24b2d3):** the Station arm reserves room for the facing station's curve only when the facing track actually has a push there; beside an unpushed platform the room stays as on master. Her rule decides it: refusals basically 0 (12-13), and call 1's aim is only that the two stations agree. The eight full-suite failures (all `NoRoomToSpread`) are expected to clear with this; any that don't are reported with the shape.

**Mid-build call 2 (orchestrator 15, 12-13 17:15, on claude-reviews/t6414-classify.md):** (a) an outer lane whose track ends loose at or before the point where the inner lane on the same side is held stays open to its loose end (master's Loose hold, T-5089) instead of closing; set it in a pass from the inner lanes outward after the holds are picked, and remove the `ends` field and its filter from the cap loop. (b) Drawing order must not matter (her 12-13: consistency over the smallest change): a track end drawn within `full + SPREAD_CLEAR_M` past a station's joint re-spreads that station, not only when the stored push at the joint is nonzero (ends.rs `opened_spreads`). (c) Test 4 is rewritten: singles first then the station, and also station first then the singles; both give no refusal, both outer tracks open to their ends, the inner singles held.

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
  and side: the walk and its stop (`way_out`, `room_out`), as now; after T-6121 L1 `way_out` returns its struct (legs,
  ended, branch ways), and Pass 1 and Pass 2 read the main legs only, while branch ways take the lane's push, hold
  included, through the emit loop as T-6121 L1 lays it out. Then one map, keyed by `(piece, slot)` so one track reaching
  a two-track piece from both ends counts once: each `leaves` leg's track with the push every station track reaching
  it carries there (the lane's `d`, signed as `on_leg` signs it). A leg is **even** when every track of its piece is
  reached and all pushes agree within 1 mm. Pass 2, per lane and side: the first even `leaves` leg before the stop and
  closer than `full + SPREAD_CLEAR_M`. If there is one: re-walk to `at + 4 * full + SPREAD_CLEAR_M` (as now), hold =
  `at`, and the re-walk's stop goes through the same three arms as the first walk's, measured from `at` (`dist - at`,
  capped at `4 * full`): **Hard** fits the S in that room, speed `vt` from `full` up, else `fit_room`'s, below `least`
  refused as the Hard arm does; **Loose** (a short dead-end stub ahead) holds open to the end as the Loose arm does
  (T-5089) when no S fits; **Station** seams onto a matching station ahead as the Station arm does. The three-arm match
  becomes one helper called on both stops, so there is one copy of it. Otherwise master's match. Part 1's Hard stop at
  the parting goes: with `full` as its condition it is master's S.
- **T-6394's R3 filter goes** (spread.rs:1187-1191, `allowed.is_some() && stored_spread(n)` holds this owner's push on
  that piece and key). With `leaves` true on the first narrower piece, the first single drawn already gets the held
  push; when a second single is drawn, `plan.opened` re-spreads with `allowed` (world/ops.rs:309-311) and the filter
  would drop the first back to master's S, moving it: the opposite of R3, failing t6394's "drawing the second single
  moved the first" (spread_tests.rs:3865) and the delete-and-redraw half (:3851-3853). Without it R3 holds by
  construction: a leg's push depends only on its own track's walk, so drawing a sibling gives the same answer.
- **The T-5088 cap loop** (spread.rs:1241-1260): a lane whose track ends at a loose end sets no cap past that end, so an
  inner lane held to or beyond it is not capped by it. Today an outer lane pushed the same way and ending loose at
  `at` (S fitted inside, `open` false) caps an inner lane carrying on as a single there (hold `at`) at `need = cap -
  ext < 0`, and the station is refused though the outer track has ended. `Moved` keeps where each side's track ends
  (the Loose stop's distance, else none); `spread_clear` still checks the two tracks' clearance before that end.
- **net/spread/parting.rs:** `outward_length` goes; `on_leg` stays (the emit loop's one mapping). The even-leg map and
  Pass 2's pick go here, where `outward_length` was: net/spread.rs is just under 2,000 lines and T-6121 L1 adds to it first,
  so the landing gate (DECISIONS 12-03, 2,000 lines) would flag growth there.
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
| R3 filter (goes) | net/spread.rs:1187-1191; `allowed` from world/ops.rs:309-311 (`plan.opened`), :1003 (`stored_subset_pushes`); pinned by spread_tests.rs:3851-3853, :3862-3865 | net/spread.rs |
| `spread_group` stop arms (one helper after) | net/spread.rs:1197-1222 (first walk), :1224-1234 (part 2's re-walk) | net/spread.rs |
| T-5088 cap loop | net/spread.rs:1241-1260 (reads `Moved` `open`, `hold`, `ls`) | net/spread.rs |
| `parts_at` | net/conns.rs:1134; read net/spread.rs:1436 only | net/conns.rs |
| `outward_length` (goes) | net/spread/parting.rs:16; called net/spread.rs:1231 only | - |
| `on_leg` | net/spread/parting.rs:4; net/spread.rs:1270 (emit); parting.rs:30 (goes with `outward_length`) | parting.rs |
| `way_out` | net/spread.rs:602 (`spread_affected_by`), :1148 (`own_way`), :1180 (lanes), :1414 (`pushed_pieces`, test) | net/spread.rs |
| Stored pushes, longer on even legs | Push::throat net/spread.rs:585, world/ops.rs:503, wasm/draw.rs:1075 (gone after T-6121 L2); `pushes_price` net/spread.rs:1722; `spread_clear` :1283; `slow` :1600 -> `track_limits` :1621; drawn.rs:145; ends.rs:295; loops.rs:216, :226; passing.rs:179; compile.rs:329, :336; wasm/across.rs:514; wasm/beside.rs:229; wasm/draw.rs:627, :1037; wasm/move_plan.rs:608-629; wasm/rebuild.rs:1438; wasm/stations.rs:1646; world/history.rs:291; world/load.rs:258, :283; world/ops.rs:160-309, :577, :1120, :1162; save/encode.rs:1102, :1111 | `Station::spread`, unchanged |
| `end_eases` | world/reroute.rs:396 (`end_ops`: reroute.rs:98, mend.rs:189, history.rs:456 ghost, load.rs:290); world/load.rs:219; tests (save/tests.rs:1946, offset_tests.rs, spread_tests.rs settle checks: `is_empty` holds, already-met ends owe nothing) | ends.rs |
| `taper_lens` | ends.rs:254 (non-run pieces after L2); drawn.rs:24 (E16 live links, unchanged); wasm/crossings.rs:496 (unchanged) | lateral.rs |
| `LaidEnds::runs` | set ends.rs:62 (`run`), wasm/draw.rs:535 (`push_pieces`); read reroute.rs (`carried_ways`), and `end_eases` after L2 | ends.rs |

## Deletes
- L1: `outward_length`; part 1's Hard stop at a parting; T-6394's R3 filter; part 2's own stop handling (folded into
  the one three-arm helper); `Leg::parted` (renamed); T-6394's two sentences in track-and-service.md; the t6394 tests'
  "outward" and "closes down to 40 km/h" assertions (rewritten below).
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
- L1: trainworld/sim/src/track/net/spread.rs#Leg#way_out#spread_group#Moved
- L1: trainworld/sim/src/track/net/spread/parting.rs#outward_length (goes) and the new even-leg map and pick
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
- **L1 test 2, rewrite of `t6394_tracks_parting_right_past_platforms_carry_on_outward`:** T-6394's fixture
  (`parting_double`; Step 0 is dropped). Must show: each single holds the station track's push to the parting; sampled
  every 5 m to 400 m, the distance between the two singles' rails never shrinks by more than 1 mm (no crossing); no S
  cap on a single; drawing the second single leaves the first's stored push unchanged (its R3 assertion, kept);
  `remove_station` joins within 1 mm.
- **L1 test 4, `t6414_an_outer_track_ending_leaves_the_inner_held`:** `TEMPLATE_SIDE` quad, its two outer tracks
  ending loose at the joint where the two inner ones carry on as singles. Must show: no refusal, the inner singles
  held from the joint (on master this shape gets part 2's outward S or master's, not a hold, so the hold assertion
  fails).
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
(agent-tokens.jsonl). Step 0 about 15 min (dropped). L1: about 70 production lines in, 90 out (the R3 filter and the
duplicate stop arms go, the cap-loop end added), four tests: **75-90 min**.
L2: about 15 production lines, two rewritten assertions, two doc lines: **25-35 min**.

VERDICT: simplest
edit time ok
derived state: none
visible: evenly pushed tracks carry straight on from a station; drawn tracks run straight to a sideways end
gaps: the blend stops at 4x full, not the track's real end (DECISIONS lie); unevenly pushed one-direction bundles
keep master's S (no template makes one); a multi-piece stroke spreads its end difference over its last piece only;
E16 linked singles keep 80 m live ramps; shape19's cause waits on Step 0
