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
- **I1: the run is read where the tracks are drawn.** Two tracks are side by side at a station when their *drawn*
  centres there (laid plus stored spread pushes) are at most `lane_gap_max` apart. A lane keeps its laid `off` for
  the shift arithmetic; only the gap test reads the drawn offset.
- **I2: a track moves only as far as the gaps between it and the station's middle need.** Each gap needs `TRACK_PITCH_M`,
  plus `PLATFORM_STRIP_M` where a face stands in it. Walking out from the middle, a track's new offset is its laid one,
  or its inner neighbour's new offset plus the need, whichever is further out. Today `lane_shifts` adds every strip's
  push to every track past it (spread.rs:821-822), so a jogged piece already 8 m clear would be pushed a second time
  once I1 puts it in the run. Inside one 4 m piece I2 gives today's numbers exactly (the gap is the need); the strip at
  the middle still splits half each way.
- **Why nothing simpler works.** Storing nothing new is already the case: pushes are stored once (`Station::spread`) and
  the drawing reads them. Only reading the jog back out of the beside piece's geometry would avoid I1, and the jog is
  baked into its PIs. Dropping the jog (T-5437) puts new track 8 m from the laid rail, inside the pushed one. Raising
  `LANE_GAP_M` would pull unrelated lines into stations. I1 without I2 double-pushes; I2 without I1 never sees the
  new tracks.

## Places that change
- `sim/src/track/net/spread.rs#lanes_around_in`: the gap test (and `LANE_SAME_M` merge) compares drawn offsets: each
  lane's `off` plus its track's stored push at its chain (`spread_push_at(piece, key, chain, &[])`, drawn.rs:171, times `k`,
  negated on a turned lane). `Lane.off` and `out` stay laid.
- `sim/src/track/net/spread.rs#lane_shifts`: shifts by I2 instead of the cumulative sum, same return shape.
- `docs/track-and-service.md`, "Across pieces" (:851-855) and "Platforms take room" (:883-888): the 8.5 m gap is read as
  drawn, spreads included; a gap wider than its need takes up a move before it reaches the tracks past it.
- `sim/src/track/wasm/spread_tests.rs`: one new test (below).

## Readers (grep `lanes_around(_in)?\(|lane_shifts\(`), owner `Network::lanes_around_in`
| Reader | Use | After |
|---|---|---|
| net/spread.rs:369 `spread_covers_member` | cluster member check | more lanes only at spread stations |
| net/spread.rs:716 `expand_cluster` | side-by-side cluster | jogged neighbour joins the cluster (wanted) |
| net/spread.rs:771 `lane_shifts` -> :852 `station_track_shift`, :917 `spread_shifts_with_nodes`, :1072 `spread_group` | shifts | I2 |
| net/spread.rs:1937 `legacy_cluster_around_spans` | legacy load (spreads not yet stored) | no pushes yet, unchanged |
| wasm/across.rs:122 | click window over pieces | reaches the new tracks |
| wasm/stations.rs:1230 `beside_level` | E15 join | joins across the jog |
| wasm/layout.rs:51 | Copy layout | sees the whole station |
| wasm/demand.rs:122 | lanes for demand | more lanes at such stations |
| wasm/wedge.rs:472, :570, :687, :832 | island wedges | check its tests pass unchanged |
| tests: demand.rs:336-432, lanes_tests.rs:1328, template_tests.rs:165-186 | | must pass unchanged |

## Deletes
- The cumulative `shift[..=g]` / `shift[g + 1..]` loop in `lane_shifts` (replaced by I2). Nothing else.

## What the player will see
Tracks drawn beside a station that already has platforms now count as that station's tracks. Adding platforms on them
joins the station, pushes every track apart enough for each platform, and the platforms show on the map. Tracks that
already have room no longer move: a double drawn 8 m beside a station keeps its place when the station's island pushes
its own tracks 3 m. Adding platforms on the new tracks re-spreads the whole station from its middle, as a 4-track piece
does today, so the first tracks' S-curves can shift. No new control, text or rule a player reasons about; one changelog
item (track area, `--fix`): "Platforms added on tracks drawn beside a station now push those tracks apart and show on the
map."

## Edit time and derived state
- One `spread_push_at` per lane in `lanes_around_in`: reads the cached `spread_all` index by piece (spread.rs:1581-1625),
  no new scan, no loop over stops or lines. No whole-save work per edit or preview.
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
   second push).
Stop rule: if 1 already passes on master, the cause is not this; stop and report (next suspects: the parallel test
`LANE_PARALLEL_M`, spread.rs:264, and `whole`, :245). Any existing spread or wedge test that changes result: stop and ask
(CLAUDE.md), with what it expected and got.

## Done
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (whole suite; spreads change track lengths only at
  stations, so not `--full`), `node trainworld/checks/gates.mjs --change fix`.
- One screenshot on the builder's own Vite: the test's four-track station at zoom 17, all platforms drawn
  (`node trainworld/checks/play.mjs`, built by the player's path). Into `artifacts/trainworld/t6314/`.
- Before or beside the build, the orchestrator asks the player in Discord for the save (list it under "Her saves" in
  docs/test-scenes.md); if it shows all ten tracks laid before the first platform, this plan is wrong (see stop rule).

## Estimate and builder
About 80-90 min of one Gemini Neon (track work): two functions in one file, one test from a fixture that already
exists; the time is in I2's middle-split and whatever existing spread tests it touches.

VERDICT: simplest
