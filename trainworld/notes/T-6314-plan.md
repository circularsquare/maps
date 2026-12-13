**Mid-build call 1 (orchestrator 4, 12-13, from notes/T-6314-diag.md):** spread_group gives `beside: None` to a lane whose piece shares a bundle with the station track, read through one shared helper `same_bundle` (net/corridor.rs) used by both `lane_gap_max` and spread_group. A bundle member lies beside the station track by construction, so room_out's branch-distance test does not apply to it; spread_clear still checks clearance. This is the planned fix's missing reader (the plan's table left out room_out's branch test), not a special case.

**Mid-build call 2 (orchestrator 4, 12-13, answer to a-2026-12-13-18):** a bare gap within rounding (the existing `QUANT`) of the required pitch counts as meeting it, so a float shortfall never relays existing rails (track-rules precedence); the due-north fixture stays unchanged.

# T-6314 plan: every track of a wide station moves out for its platforms (one landing)

Written 12-13 against master 92bf1a468 from the code; nothing built or run. No save or screenshot of the player's
station (Discord only). Builds on the 12-12 diagnosis in notes/T-6314.md. Paths are under `trainworld/sim/src/track/`
unless they start with `app/` or `docs/`. Rows: R16 (platforms shift the station's own tracks to make room), E15 /
`beside_level` (a click beside a station joins it). No row changes. Third design, after two Neon checks
(notes/T-6314-check.md, T-6314-check2.md; see Check findings).

## Cause
- **No count cap.** `MAX_TRACKS` 16 a piece (tracks.rs:18), the lane search reaches `MAX_TRACKS * LANE_GAP_M` = 136 m
  (net/spread.rs:228), every loop over lanes is unbounded, stored pushes are a Vec, the platform strips have no per-track
  array (app networkStations.ts:597-634). Ten tracks fit everywhere.
- **The cut-off is the lane run's gap test.** `lanes_around_in` (net/spread.rs:215-301) takes the hovered piece's tracks
  at their laid offsets (`place`, :225-227) and pieces beside at their real centre line (:256, :270-271), then stops the
  run at the first gap over `lane_gap_max` (corridor.rs:335-342: 8.5 m, or the pieces' own pitch plus 0.5 m when both
  are in one bundle; break at spread.rs:289-296).
- **Drawing beside a spread station jogs the new route out around the pushed rails** (T-5437, wasm/beside.rs:226-260
  `beside_jogs`), keeping 8 m (`BESIDE_CLEAR_M`) from the pushed outer rail. At the platforms the new piece is 8 m plus
  the push from the laid rail: an island on a double pushes 3 m, so 11 m, over 8.5 m, and the run ends there. A station
  built in steps (tracks, platforms, more tracks beside, more platforms: how a 10-track Barra Funda gets built) is cut
  off after the first batch:
  - the new tracks are not in the run, so a platform facing the gap between old and new tracks is no strip in any group
    (spread.rs:808-809 only pushes gaps inside one run), and nothing moves;
  - `beside_level` (wasm/stations.rs:1225-1248) reads the same run, so the click does not join the station;
  - the click window (wasm/across.rs:122) stops at the old tracks too.
- **"Don't show up":** a strip is drawn between its two tracks' drawn offsets minus a track width each side
  (app rendererShaders.ts:1051-1053) and dropped under 0.75 px (:1073). With the tracks left 4 m apart there is no room.
  The platforms exist but nothing is drawn for them.
- **Not a deliberate limit.** 8.5 m is "side by side" for unrelated track (one station's tracks against a neighbouring
  line). It stays for unrelated track.

## Simplest model and invariant
- **The stored fact already exists: the bundle.** A single or double drawn beside track shares a bundle with the run's
  pieces it lies along (T-3949, wasm/route.rs:153-176 `beside_bundle`, called at :223 for `tracks <= 2`). It is written
  once, when the route is laid, with or without a jog, and saved in `LBN1` (save.rs:166; encode.rs:755; decode.rs:726).
  Ten tracks built as doubles, each drawn beside the last, are one bundle id (each new route takes the id of the piece
  it is beside).
- **I1: two pieces of one bundle are side by side at a station wherever they run parallel there.** `lane_gap_max`
  places no gap cap between lanes on two pieces of one bundle. The `reach` (136 m), the parallel test over the platform
  span (spread.rs:264), level, kind and `whole` still apply. Unrelated pieces keep 8.5 m. The test is symmetric and
  reads no spread, so it gives the same answer from either piece and after any re-spread.
- **I2: a track moves only as far as the gaps between it and the station's middle need.** Each gap needs `TRACK_PITCH_M`,
  plus `PLATFORM_STRIP_M` where a face stands in it. Walking out from the middle, a track's new offset is its laid one,
  or its inner neighbour's new offset plus the need, whichever is further out. Today `lane_shifts` adds every strip's
  push to every track past it (spread.rs:821-822). Once I1 puts the jogged piece in the run, that would push it a second
  time when the first station is re-spread. Inside one 4 m piece, and across an old two-pair quad (`QUAD_SPACING` 8 m
  centres, so a 4 m gap), I2 gives today's numbers exactly, because the gap equals the need. The strip at the middle still
  splits half each way. I2 holds unchanged from the first design.
- **Why not store something new.** A per-piece jog or a "laid beside piece X" link would be a second copy of what the
  bundle already says for singles and doubles. It would need a save block, encode and decode (held by the open tree
  t6283b), and keeping up through splits and joins, which the bundle already gets (paths.rs:673-674 carries it across a
  split). Storing it again is worse: more bytes and a second owner for one fact. Re-deriving the jog from the spread's
  S-curves (the second design) fails as soon as the spread changes (Check findings).
- **The limit, stated plainly:** a route of 3 or more tracks drawn beside is not bundled (route.rs:222 returns before
  `beside_bundle`), so it is still cut off after a jog. Bundling those too means changing `beside_bundle`, whose
  readers (`pair_beside`, crossings.rs:705 auto crossovers between bundle neighbours, stroke.rs:477) assume pieces of up
  to two tracks. That is out of scope here. File it only if the player's save shows a 3+ track piece drawn beside
  (see Done).

## Places that change
- `sim/src/track/net/corridor.rs#lane_gap_max`: same bundle id gives no cap (`f64::INFINITY`), so the gap rule applies
  only across unrelated pieces. The `joined` pitch rule (same corridor) stays as it is.
- `sim/src/track/net/spread.rs#lane_shifts`: shifts by I2 instead of the cumulative sum, same return shape.
- `docs/track-and-service.md`, "Across pieces" (:851-855): pieces of one bundle (track drawn beside track) are side by
  side however far a station's spread has jogged them; the 8.5 m gap is for unrelated pieces. "Platforms take room"
  (:883-888): a gap wider than it needs takes up a move before it reaches the tracks past it.
- `sim/src/track/wasm/spread_tests.rs`: one new test (below).
- `lanes_around_in` itself does not change.

## Readers
`lane_gap_max` (grep `lane_gap_max\(`): one caller, spread.rs:279 inside `lanes_around_in`; owner `Network::lane_gap_max`.
So every `lanes_around` reader sees I1 (grep `lanes_around(_in)?\(|lane_shifts\(`):
| Reader | Use | After |
|---|---|---|
| net/spread.rs:369 `spread_covers_member` | cluster member check | bundled jogged piece counted |
| net/spread.rs:716 `expand_cluster` | side-by-side cluster | bundled neighbour joins the cluster (wanted) |
| net/spread.rs:771 `lane_shifts` -> :852 `station_track_shift`, :917 `spread_shifts_with_nodes`, :1072 `spread_group` | shifts | I2 |
| net/spread.rs:1937 `legacy_cluster_around_spans` | legacy load | bundled pieces beyond 8.5 m join (none in practice: legacy saves have no jogs) |
| wasm/across.rs:122 | click window over pieces | reaches the new tracks, from either piece |
| wasm/stations.rs:1230 `beside_level` | E15 join | joins from either piece |
| wasm/layout.rs:51 | Copy layout | sees the whole station |
| wasm/demand.rs:122 | lanes for demand | more lanes at such stations |
| wasm/wedge.rs:472, :570, :687, :832 | island wedges | must pass unchanged |
| tests: demand.rs:336-432, lanes_tests.rs:1328, template_tests.rs:165-186 | | must pass unchanged |
`edge_bundle` writers (no change): route.rs:153-176, store.rs:582 `set_bundle_of`, legacy.rs `find_bundles`, decode.rs:726.

## Old saves and save size
- No new bytes: no format change.
- Saves after T-3949 carry `LBN1`. Every save with a jogged piece is one of them, since T-5437 came after T-3949.
- Saves from before bundles find them once on load (`legacy::find_bundles`, the old two-doubles-8-m rule). They have no
  jogs, so I1 changes nothing for them.
- A tool-built real network (`realsave`) finds bundles on load the same way. Its stations come through
  `legacy_cluster_around_spans`, and are unchanged unless a found bundle has pieces more than 8.5 m apart and parallel,
  which the old rule does not find.

## What the change breaks, and how tests change
- **I1 only touches bundled pieces more than 8.5 m apart.** Beside drawing keeps 8 m between the nearest tracks
  (`beside_gap`, beside.rs:211-215), and wide-pitch bundles were already allowed their pitch (T-5413). So in practice that
  means jogged pieces, plus a bundled piece the player later reshaped to run parallel further out. Unrelated pieces are
  untouched: t5088 (doubles 13 m apart by `add_route`, no bundle), t5418_t5413_unrelated_stay_apart, spread_tests.rs:2438,
  :2710, :3954 all keep 8.5 m and pass unchanged.
- **I2 changes one kind of case: a push carried across a gap wider than it needs.** Example: an island on one double with
  a second double 8 m beside it and no platforms. Today the island splits 3/3 and the beside double moves 3 m with it.
  Under I2 it stays: the gap is 8 m, so 5 m after the push, and it needs 4 m. Cases that stay the same:
  - island or side platforms inside one 4 m piece;
  - t3976_island_on_a_pair_of_an_old_quad_moves_the_pair_beside (4 m gap, carried in full);
  - t4941_side_by_side_stations_on_parallel_pieces_share_one_strip case 2 (+1/-1) and case 3 (outer +-6, inner 0).
- **Tests whose expected values change:** any spread, cluster, legacy-upgrade or wedge test asserting that a track with
  no face in its gap moves because a strip further in pushed it across a gap wider than 4 m. The builder updates each one
  to I2 and lists it with its old and new number. This is an intended rule change, named here. Watch spread_tests.rs:229-450
  (track added beside a built spread station, quotes): those pieces are excluded by `allowed` in stored-subset pricing, so
  they should pass. Any other change of result: stop and ask.
- **Pricing:** `pushes_price` / `spread_price` charge fewer moved tracks in the I2 cases (cheaper). No other reader changes.

## Check findings
First check (notes/T-6314-check.md), against "read drawn offsets":
- **Every spread island station split: right.** The island gap is drawn at 4 + 6 = 10 m, over 8.5 m, inside the hovered
  piece. I1 now reads no offsets at all.
- **t5088 broke: right.** The drawn gap 9 - 3 = 6 m let the unrelated `e2` join. I1 now needs a bundle, and `e2` has
  none.
- **A separate parallel line 9-11.5 m away would join on click: right.** It is unrelated, so it keeps 8.5 m.

Second check (notes/T-6314-check2.md), against "take the beside piece's jog out, read from the station's S-curves":
- **Asymmetry, so clicking the jogged piece found no jog: right** (`beside_level` / `lanes_at` with the jogged piece
  hovered). The bundle test is symmetric.
- **The station splits again after a re-spread leaves the inner tracks unpushed: right** (spread.rs:1097 stores no
  zero push). The bundle does not depend on the spread.
- **The corridor spans do not reach the far S end: right** (spread.rs:228-231, :243 against 140-350 m S-curves). Nothing
  reads S ends now.
- **Unclamped jog sign, and loose-end spreads with no far S end: right.** No jog is computed.
- **"Store it once at `set_route_beside`": taken.** It is already stored, as the bundle, for singles and doubles. The
  3+ track gap is stated above.

## Deletes
- The cumulative `shift[..=g]` / `shift[g + 1..]` loop in `lane_shifts` (replaced by I2). Nothing else.

## What the player will see
Singles and doubles drawn beside a station that already has platforms now count as that station's tracks. Adding
platforms on them joins the station from whichever track is clicked, pushes every track apart enough for each platform,
and the platforms show on the map. This keeps working as more pairs are added beside, and after the station's platforms
are edited again. Tracks that already have room no longer move: a double drawn 8 m beside a station keeps its place when
the station's island pushes its own tracks 3 m. Adding platforms on the new tracks re-spreads the whole station from its
middle, as a 4-track piece does today, so the first tracks' S-curves can shift. A separate line laid parallel more than
8.5 m from a station's tracks stays its own, as today, even where the station's platforms push its tracks toward it. A
route of 3 or more tracks drawn beside a station that already has platforms is still not joined (unchanged). No new
control, text or rule a player reasons about. One changelog item (track area, `--fix`): "Platforms added on tracks drawn
beside a station now push those tracks apart and show on the map."

## Edit time and derived state
- `lane_gap_max` already reads `edge_bundle` for both lanes. I1 changes the value it returns, with no new lookup. I2
  stays linear in the run's lanes. No new scan, no whole-save work per edit or preview.
- Derived state: none new. `bundle_members` is already kept with `edge_bundle` (store.rs:582-604).

## Production files
- `trainworld/sim/src/track/net/corridor.rs#lane_gap_max`
- `trainworld/sim/src/track/net/spread.rs#lane_shifts`
- `trainworld/sim/src/track/wasm/spread_tests.rs#t6314_station_spreads_over_tracks_drawn_beside`
- `trainworld/docs/track-and-service.md`

None of these files or functions is held by the open trees (t6313, t6283b, t6361). Bundle save code is read, not
changed.

## Test (fails on master first)
`t6314_station_spreads_over_tracks_drawn_beside` copies its fixture from `beside_curves_round_a_station`
(wasm/beside_tests.rs:113-172, flat frame only). Build: a double, an island station on it (`TEMPLATE_ISLAND`), a double
drawn beside with `set_route_beside` (it jogs and is bundled), then island platforms clicked on the *new* double level
with the station. It must show:
1. `lanes_around` at the station, from either piece, holds all four tracks (master: two);
2. the new platforms are a stop of the first station (`beside_level` joined it from the new piece);
3. at the platforms every gap holding a strip is at least 4 + 6 m drawn, and the gap between the doubles is at least 4 m;
4. re-spreading the first station alone (before step 3's click) leaves the new double's drawn offset as it was (I2: no
   second push);
5. after step 3, a third double drawn beside the second and an edit of the first station's platforms: still one run of
   six tracks (the second check's split);
6. the same first station with a double laid by plain `add_route` 13 m away (t5088's layout) keeps `lanes_around` at two
   tracks.
Stop rule: if 1 already passes on master, the cause is not this. Stop and report (next suspects: the parallel test
`LANE_PARALLEL_M`, spread.rs:264, and `whole`, :245). If the drawn-beside double is not bundled in the fixture
(`edge_bundle` none), stop and report: the design rests on it. t5088, t3976 and the t4941 cases must pass unchanged. An
existing test that changes in the I2 way gets updated and listed; any other change: stop and ask (CLAUDE.md), with what
it expected and got.

## Done
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (whole suite; spreads change track lengths only at
  stations, so not `--full`), and `node trainworld/checks/gates.mjs --change fix`.
- One screenshot on the builder's own Vite: the test's four-track station at zoom 17 with all platforms drawn, built
  through the player's path with `node trainworld/checks/play.mjs`. Saved to `artifacts/trainworld/t6314/`.
- Ask the player in Discord for the save (list it under "Her saves" in docs/test-scenes.md). It shows whether the extra
  tracks were doubles drawn beside (this fix) or 3+ track routes (the stated limit).

## Estimate and builder
About 70-80 min of one Gemini Neon (track work): a one-line rule in `lane_gap_max`, I2 in one function, one test from a
fixture that already exists. Most of the time goes on I2's middle split and the existing tests I2 moves.

VERDICT: simplest (third design: reuses the stored bundle, no new state, no derivation from spreads)
EDIT TIME: ok (no new lookup)
DERIVED STATE: none
