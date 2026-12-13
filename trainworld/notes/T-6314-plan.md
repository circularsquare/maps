# T-6314 plan: every track of a wide station moves out for its platforms (one landing)

Written 12-13 against master 92bf1a468 from the code; nothing built or run. No save or screenshot of the player's
station (Discord only). Builds on the 12-12 diagnosis in notes/T-6314.md. Paths are under `trainworld/sim/src/track/`
unless they start with `app/` or `docs/`. Rows: R16 (platforms shift the station's own tracks to make room), E15 /
`beside_level` (a click beside a station joins it). No row changes.

## Cause
- **No count cap.** `MAX_TRACKS` 16 a piece (tracks.rs:18), the lane search reaches `MAX_TRACKS * LANE_GAP_M` = 136 m
  (net/spread.rs:228), every loop over lanes is unbounded, stored pushes are a Vec, the platform strips have no per-track
  array (app networkStations.ts:597-634). Ten tracks fit everywhere.
- **The cut-off is the lane run, measured in the wrong frame.** `lanes_around_in` (net/spread.rs:215-301) takes the
  hovered piece's tracks at their *laid* offsets (`place`, :225-227, no spread) and pieces beside at their *real* centre
  line (:256, :270-271), then stops the run at the first gap over `lane_gap_max` (8.5 m, corridor.rs:14 and :335-342;
  break at spread.rs:289-296).
- **Drawing beside a spread station jogs the new route out round the pushed rails** (T-5437, wasm/beside.rs:226-260
  `beside_jogs`, line at `line_off`, :300-302), keeping 8 m (`BESIDE_CLEAR_M`) from the *pushed* outer rail. So at the
  platforms the new piece is 8 m plus the push from the *laid* rail: an island on a double pushes 3 m, so 11 m, over 8.5,
  and the run ends there. A station built in steps (tracks, platforms, more tracks beside, more platforms: how a 10-track
  Barra Funda gets built) is cut off after the first batch:
  - the new tracks are not in the run, so a platform facing the gap between old and new tracks is no strip in any
    group (spread.rs:808-809 only pushes gaps inside one run) and nothing moves;
  - `beside_level` (wasm/stations.rs:1225-1248) reads the same run, so the click does not join the station;
  - the click window (wasm/across.rs:122) stops at the old tracks too.
- **"Don't show up":** a strip is drawn between its two tracks' drawn offsets minus a track width each side
  (app rendererShaders.ts:1051-1053) and dropped under 0.75 px (:1073). With tracks left 4 m apart that is the result.
  The platforms exist; there is no room drawn for them.
- **Not a deliberate limit.** 8.5 m is "side by side" (one station's tracks against a neighbouring line); it stays.

## Simplest model and invariant
- **I1: a piece beside is judged as it was laid beside the station, with its own jog taken out.** Its jog is how much
  further its centre line sits from the hovered piece at the click than just past the end of the station's S-curves on
  its side. The gap test (and the `LANE_SAME_M` merge) uses its offset minus that jog; the hovered piece's own lanes stay
  at their laid `place`, as today. Every lane keeps its real `off` for the shift arithmetic. A piece laid straight
  has no jog and is judged exactly as today. (Revised after Neon's check: the first I1, "read drawn offsets", split
  every island station and broke t5088; see Check findings.)
- **I2: a track moves only as far as the gaps between it and the station's middle need.** Each gap needs `TRACK_PITCH_M`,
  plus `PLATFORM_STRIP_M` where a face stands in it. Walking out from the middle, a track's new offset is its laid one,
  or its inner neighbour's new offset plus the need, whichever is further out. Today `lane_shifts` adds every strip's
  push to every track past it (spread.rs:821-822), so a jogged piece already 8 m clear would be pushed a second time
  once I1 puts it in the run. Inside one 4 m piece I2 gives today's numbers exactly (the gap is the need); the strip at
  the middle still splits half each way.
- **Why nothing simpler works.** Nothing new needs storing: pushes are stored once (`Station::spread`) and the drawing
  reads them. The jog is baked into the beside piece's PIs, so it can only be read back from where the piece lies, and a
  track pushed toward an independent line looks the same as a line jogged toward a track at the click. They differ only in
  whether the piece beside moves with the push along the S-curves, which is what I1 reads.
  - Reading drawn offsets: refuted by Neon (Check findings).
  - Dropping the jog (T-5437): puts new track 8 m from the laid rail, so 5 m from the pushed one, and reverses a landed
    design.
  - Raising `LANE_GAP_M`: pulls unrelated lines into stations.
  - I1 without I2 pushes the jogged piece twice; I2 without I1 never sees the new tracks.

## Places that change
- `sim/src/track/net/spread.rs#lanes_around_in`: each piece beside gets a jog, used only in the gap test and the
  `LANE_SAME_M` merge. Where the hovered piece's track nearest that side has a stored push at the click (spread index by
  piece, `Spreads::on`), take that push's far S end on the side away from the click (`s[0] - l[0]` or `s[1] + l[1]`),
  project that point onto the piece beside, and read its lateral distance from the hovered piece there the same way `aside`
  does. The jog is the lateral at the click minus that one. It is 0 where there is no push, or where the end point is off
  the piece beside's corridor (`corridor_span`), which is today's behaviour. `Lane.off` and `out` keep their real values.
- `sim/src/track/net/spread.rs#lane_shifts`: shifts by I2 instead of the cumulative sum, same return shape.
- `docs/track-and-service.md`, "Across pieces" (:851-855) and "Platforms take room" (:883-888): a piece drawn beside
  that jogs out around a station's spread is judged on its gap without the jog; a gap wider than its need takes up a move before it reaches the tracks past it.
- `sim/src/track/wasm/spread_tests.rs`: one new test (below).

## Readers (grep `lanes_around(_in)?\(|lane_shifts\(`), owner `Network::lanes_around_in`
| Reader | Use | After |
|---|---|---|
| net/spread.rs:369 `spread_covers_member` | cluster member check | more lanes only where a piece beside jogs round a spread |
| net/spread.rs:716 `expand_cluster` | side-by-side cluster | jogged neighbour joins the cluster (wanted) |
| net/spread.rs:771 `lane_shifts` -> :852 `station_track_shift`, :917 `spread_shifts_with_nodes`, :1072 `spread_group` | shifts | I2 |
| net/spread.rs:1937 `legacy_cluster_around_spans` | legacy load (spreads not yet stored) | no pushes yet, unchanged |
| wasm/across.rs:122 | click window over pieces | reaches the new tracks |
| wasm/stations.rs:1230 `beside_level` | E15 join | joins across the jog |
| wasm/layout.rs:51 | Copy layout | sees the whole station |
| wasm/demand.rs:122 | lanes for demand | more lanes at such stations |
| wasm/wedge.rs:472, :570, :687, :832 | island wedges | check its tests pass unchanged |
| tests: demand.rs:336-432, lanes_tests.rs:1328, template_tests.rs:165-186 | | must pass unchanged |

## What the change breaks, and how tests change
- **I1 changes nothing without a jog.** A piece laid straight beside a spread station (t5088's `e2`, a separate line 9-11.5
  m away) has jog 0, so it is judged on its laid gap exactly as today: t5088 still refuses B with `NoRoomToSpread`. The
  hovered piece's own tracks are never judged on drawn offsets, so an island's 10 m gap can't split the run. Every
  existing test passes unchanged under I1.
- **I2 changes one kind of case: a push carried across a gap wider than it needs.** Example: an island on one double with
  a second double 8 m beside it and no platforms. Today the island splits 3/3 and the beside double moves 3 m with it;
  under I2 it stays (gap 8 m, so 5 m after the push, need 4 m). Cases that stay the same: island or side platforms inside
  one 4 m piece (the gap is the need), two doubles 8 m apart with Side on each sharing one strip (t4941 case 2: +1/-1),
  and islands on both pairs of an old two-pair quad (case 3: outer +-6, inner 0).
- **Tests whose expected values change:** any spread, cluster, legacy-upgrade or wedge test asserting that a track
  *without* a face in its gap moves because a strip further in pushed it across a gap wider than 4 m. The builder lists
  each one with its old and new number in the report and updates it to I2 (an intended rule change, named here). Any
  other change of result: stop and ask.
- **Pricing:** `pushes_price` / `spread_price` charge fewer moved tracks in those cases (cheaper). No other reader changes.

## Check findings (Neon, notes/T-6314-check.md, 12-13)
- **The first I1 split every spread island station: right.** Island gap drawn 4 + 6 = 10 m, over `lane_gap_max` 8.5 m
  (corridor.rs:335-342; same-piece lanes are `joined`, so `LANE_GAP_M.max(pitch + slack)` = 8.5 m). The run would break
  inside the hovered piece (spread.rs:289-296). Fixed: the hovered piece's lanes stay laid; only a beside piece's own
  jog comes out.
- **The first I1 broke t5088: right.** spread_tests.rs:1185-1198: doubles 13 m apart (9 m inner gap); after A's island the
  drawn gap is 9 - 3 = 6 m, so `e2` would join A's run, and B would coordinate where it must refuse. No single drawn or
  laid threshold separates this from the jogged piece (laid 9 vs 11, drawn 6 vs 8). What does separate them is whether
  the piece beside follows the push along the S-curves. Fixed by that rule (I1 above).
- **Separate parallel line 9-11.5 m away joining on click: right for the first I1, gone now.** It has no jog.
- Edit time, derived state, readers, fixture, done command: as checked.

## Deletes
- The cumulative `shift[..=g]` / `shift[g + 1..]` loop in `lane_shifts` (replaced by I2). Nothing else.

## What the player will see
Tracks drawn beside a station that already has platforms now count as that station's tracks. Adding platforms on them
joins the station, pushes every track apart enough for each platform, and the platforms show on the map. Tracks that
already have room no longer move: a double drawn 8 m beside a station keeps its place when the station's island pushes
its own tracks 3 m. Adding platforms on the new tracks re-spreads the whole station from its middle, as a 4-track piece
does today, so the first tracks' S-curves can shift. A separate line laid parallel more than 8.5 m from a station's
tracks stays its own, as today, even where the station's platforms push its tracks toward it. No new control, text or rule a player reasons about; one changelog
item (track area, `--fix`): "Platforms added on tracks drawn beside a station now push those tracks apart and show on the
map."

## Edit time and derived state
- In `lanes_around_in`, one lookup in the cached `spread_all` index by piece (spread.rs:1581-1625) for the hovered piece's
  outer track on each side. Where that track has a push, one extra `project` and `pos_at` per piece beside. No new scan,
  no loop over stops or lines, no whole-save work per edit or preview. Unspread stations do no extra work.
- Derived state: none new. The spread index is already rebuilt when a spread is stored.

## Production files
- `trainworld/sim/src/track/net/spread.rs#lanes_around_in#lane_shifts`
- `trainworld/sim/src/track/wasm/spread_tests.rs#t6314_station_spreads_over_tracks_drawn_beside`
- `trainworld/docs/track-and-service.md`

Clear of the open trees (t6313, t6283b, t6361): none of their files or functions.

## Test (fails on master first)
`t6314_station_spreads_over_tracks_drawn_beside`, fixture copied from `beside_curves_round_a_station`
(wasm/beside_tests.rs:113-172, flat frame only): a double, an island station on it (`TEMPLATE_ISLAND`), a double drawn
beside with `set_route_beside` (it jogs), then island platforms clicked on the new double level with the station. It must
show:
1. `lanes_around` at the station holds all four tracks (master: two);
2. the new platforms are a stop of the first station (`beside_level` joined it);
3. at the platforms every gap holding a strip is at least 4 + 6 m drawn, and the gap between the doubles is at least 4 m;
4. respreading the first station alone (before step 3's click) leaves the new double's drawn offset as it was (I2: no
   second push);
5. the same station with a double laid straight 13 m away (t5088's layout) keeps `lanes_around` at two tracks: no jog,
   no join.
Stop rule: if 1 already passes on master, the cause is not this; stop and report (next suspects: the parallel test
`LANE_PARALLEL_M`, spread.rs:264, and `whole`, :245). t5088 and the t4941 cases above must pass unchanged. An existing
test changing in the I2 way ("What the change breaks") gets updated and listed; any other change: stop and ask
(CLAUDE.md), with what it expected and got.

## Done
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (whole suite; spreads change track lengths only at
  stations, so not `--full`), `node trainworld/checks/gates.mjs --change fix`.
- One screenshot on the builder's own Vite: the test's four-track station at zoom 17, all platforms drawn
  (`node trainworld/checks/play.mjs`, built by the player's path). Into `artifacts/trainworld/t6314/`.
- Before or beside the build, the orchestrator asks the player in Discord for the save (list it under "Her saves" in
  docs/test-scenes.md); if it shows all ten tracks laid before the first platform, this plan is wrong (see stop rule).

## Estimate and builder
About 90 min of one Gemini Neon (track work): two functions in one file, one test from a fixture that already exists.
Most of the time goes on the jog read, I2's middle split, and the existing tests I2 moves.

VERDICT: simplest (revised after Neon's check: I1 now reads the beside piece's own jog, not drawn offsets; t5088 and
existing islands are unaffected by I1)
EDIT TIME: ok (index lookup per side, only at spread stations)
DERIVED STATE: none
