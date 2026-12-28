# T-8153 plan: the track panel lists the picked track's own lines

**Call made mid-build, 12-28 11:54 (orchestrator, to t8153):** Review passed (C:\Users\anita\projects\maps\artifacts\trainworld\review\t8153-T-8153-code-written-20261228115254852433-neon.md). Finish the tests, notes and changelog.

**Call made mid-build, 12-28 12:17 (orchestrator, to t8153):** Yes: one more browser try. Pick the track panels on a piece clear of the station (177 or its neighbour between two stations), check the line lists on the four tracks and the Speed hovers against the station panel, and take one screenshot. No code change and no other rerun unless that shows a fault. Then report in 8 lines with Fate.

**Call made mid-build, 12-28 12:21 (orchestrator, to t8153):** One last short look, authorized: with no build tool active (plain pointer mode, not the Select tool), do a real mouse click through play.mjs at the pixel of piece 177, fraction 0.1, which you verified by hovering; a first click picks all four tracks, a second click at each track's own pixel picks that one track. Read the panel's line list for slots 1 to 4 and take one screenshot. Expected: line 17 on the outer two only, line 33 on the tracks it runs through. If the panel can't be opened in two tries, stop and report exactly what the click did. No code change. Report in 6 lines with Fate: done if the lists are right.

Written 2026-12-28 against master db5135510, by reading. Nothing was built or run. One landing. Sim paths are under `trainworld/sim/src/track/`, app
paths under `trainworld/app/src/`.

**The fault is still on master.** T-7302 (93a0b5253) touched none of the three places it lies in (`wasm/runrows.rs`, `map/runRows.ts`,
`TrackInspector.tsx`). T-7971 changed only the highlight. It has been there since T-5690 (a6f962865, 12-07).

## The rule
**A track of a piece is named by its slot, counted from the left looking from the piece's end a to its end b, wherever a line's run says which
track it is on.** The sim writes that slot (`Tracks::slot_of`), and nobody converts it.

Why nothing simpler works: converting inside the panel (`DrawnEdge.order`) would be fewer lines, but it leaves two numberings under one name
and adds a second conversion beside the Speed view's. That is how the panel went wrong.

## Cause
The sim has two orders for the tracks of a piece:
- **Slot**: from the left. The save, the pick, the station panel, platforms and waypoints use it.
- **Id order**: tracks running a to b first, from the right, then the others, from the right (`compile.rs` `layout`).

`runrows.rs` `rows` sends each run's track as its place in id order. `TrackInspector.tsx` `OneTrackPanel` asks `runsOnTrack(rr, o.edge, o.slot)`,
and `runsOnTrack` compares the two numbers as if they were the same.

What the panel shows today, from `layout`:

| Tracks | The panel for each track, from the left, lists the lines of |
|---|---|
| 6, three each way, as at Shin-Osaka | 3 2 1 6 5 4 if the left three run a to b (6 5 4 3 2 1 if the right three do) |
| 4, left-hand running (Japan, UK) | 2 1 4 3: inside and outside swapped each way |
| 4, right-hand running (New York) | 4 3 2 1: hidden where a line uses the matching track each way |
| 2, right-hand | the other track; hidden while a line runs there and back on the pair, wrong for a line that uses only one of them |
| 2, left-hand; 1 | right |

## The two reports
- **1798408322, Shin-Osaka: explained in full.** In picture 1 track 4 is picked and the panel lists the blue local. In picture 2 the station panel
  has the orange express on 4 and the blue local on 6, and the blue train stands on the sixth track. The table's first row gives 6 for track 4.
  Left-hand track running a to b on the left gives the first row, whichever end is a. Station panel, trains and highlight are right; only the
  track panel is wrong.
- **1798209216, Andy at Alabang: not explained.** His pictures show Edit stops and the station panel, never the track panel, and neither of those
  reads run rows. Track numbers agree there: the circle tagged "Track 4" is the outer northbound one, as in the panel. Edit stops lights the
  platform stored for the stop (`platforms.rs` `station_platforms`, from `line_plats`); the station panel lists the platform the trains' run stops at
  (`platpic.rs` `station_rows`). For SC these differ (4 and 3), and SQ, picked on 3, is on no northbound track. So a stored pick and the trains'
  route disagree, or the pictures were taken either side of an edit. Needs his save. Stop storage changed a lot since 0.5.1 (T-7993, T-8050,
  T-8054, T-8099), so it may be gone. Leave it out of this task; follow-up below.

**Read in the pictures:** what each panel lists, which track is highlighted, where the trains stand. **Read in the code:** both orders and the
comparison. **Inferred:** the table, which nobody has run, and that Shin-Osaka's six tracks run three and three as the panel's arrows show.

## Who works out "which track is this" today

| Place | Names it by | Now | After |
|---|---|---|---|
| click on the map, `map/trackPick.ts` `trackUnder` | slot of the nearest drawn rail | right | same |
| selection bar and panel title, `game/oneTrack.ts` `placeTracks` | slot, numbered by where it is drawn | right | same |
| station panel arrows, `platpic.rs` `station_picture` | slot, sent by the sim | right | same |
| station panel lines, `platpic.rs` `station_rows` | the track itself, in the sim | right | same |
| trains and line strokes, `run_samples`, `line_polylines` | the track itself, in the sim | right | same |
| platform circles, `map/stopCircleLayout.ts` `trackNumber` | slot (`place_slot`) | right | same |
| a run's rows, `runrows.rs` `rows` | **id order** | source of the fault | slot |
| track panel lines, `runRows.ts` `runsOnTrack` | reads id order as slot | **wrong** | right |
| Speed view, `networkLines.ts` `lineTrainSpeeds` | id order, converted by `order[rail - 1]` | right | reads the slot, no conversion |
| a Terminal's other platform, `crossovers.rs` `alt_ends_in`, read by `polylines.rs` `line_polylines_by` | id order both sides | right | slot both sides |

**Owner:** `Tracks::slot_of` in the sim, sent through `runrows.rs` `rows`.
`ClockEdge.offsets`, `spread`, `loose` and `planned` stay in id order: they go with the rails, `DrawnEdge.order` converts them in one place, and no
run row meets them any more.

## Every reader of a run row's track column (grep of `runRows`, `rr.own`, `rr.back`, `ROW`, `alt_ends_in`)
- Uses it: `map/runRows.ts` `runTracks` (:154), `runsOnTrack` (:184); through `runTracks`, `map/networkLines.ts` :255 and :1222;
  `ui/inspector/TrackInspector.tsx` :155; `game/repeatTrack.ts` :10 (compares rows with each other, so either order works);
  `wasm/polylines.rs` :1108.
- Reads other columns only: `game/stretchMoney.ts` :373, `map/lineRows.ts` :10, `map/terminalBays.ts` :289, `runRows.ts` `foldPath`,
  `foldedRowWindows`, `piecesReached`; `checks/t4153-net.mjs` :141-276.
- Compares whole rows for change: `workers/clockMain.ts` :240.
- `runTracks`' `1 - track` for a mirrored pair still holds: only two-track pieces pair (`drawn_by_track`), and slot 0's partner is slot 1.
- `workers/clockPatchLines.ts` `applyLinePatch` fills in track 0 for a way back until the full state arrives. It is a filler today too, and stays.

## Changes
1. `runrows.rs` `rows`: the track column is the slot of the entry's key; `pair` is the lower slot of the two. The list of the piece's tracks
   collected per entry goes. Say "slot" in the header, in `rows`' comment and in `runRows.ts`'s.
2. `crossovers.rs` `alt_ends_in`: its rows carry the slot. `polylines.rs` `line_polylines_by` finds the track from it with `gap.rs` `slot_track`,
   opened to the module.
3. `runRows.ts` `runsOnTrack`: answers from `runTracks`, so the rule for a mirrored run stands once.
4. `networkLines.ts` `lineTrainSpeeds`: a stroke's rail is its slot plus 1, so it compares directly.
5. `TrackInspector.tsx` needs no edit: it already asks by slot.

The WASM and the app land together, as every landing does. Nothing here is saved, so no save converts.

## The test that fails first
`wasm/runrows_tests.rs` `t4814_by_track_return_sends_back_rows`, on its own fixture `trackdraw_tests::four_tracks()`: L0, L1 and L2 run on slots 0, 1
and 2 of the four-track pieces, and L2 comes back on slot 3. Show that each line's rows there name exactly those slots. On master L0 reads 2 and
L2 reads 0, since that piece's id order is 2, 1, 0, 3.

Expected results that change, because the number now means the slot:
- `t4811_a_loop_terminal_sends_run_1_round_the_loop`: on the stem, the way out goes from track 0 to 1 and the way back from 1 to 0.
- `crossover_tests.rs` `t6973_scissors_past_a_fan_turn_on_both_platforms` and `t7006_scissors_on_the_outer_tracks_past_a_fan`: the same slots are
  expected, read straight from the row; their conversion goes.

No TS unit test and no new standing check.

**One game run:** the typical player save, piece 177 at Inazawa (Japan, four tracks). notes/T-6212.md has line 17 on the outer tracks and line 33 on the
inner two. Pick tracks 1 to 4 in turn: the panel should list 17, 33, 33, 17, as the station panel does. Master should give 33, 17, 17, 33. One
screenshot with an inner track picked. Then the Speed view hover over the four tracks: still about 52, 157, 159, 51 km/h.

## What the player will see
Click one track at a wide station and "Lines here" lists the lines whose trains run on that track. They are the same lines the station panel shows
beside that track number, and the same trains drawn on it. Before, on four or more tracks, it could list the lines of the track beside it or of
the one opposite. Nothing else changes: the highlight, the numbers, the trains and the Speed view stay as they are.

No in-game text changes. Changelog, area track, `--fix`: "fixed the track panel listing another track's lines at stations with four or more tracks"
(0.5.2 has the bug and a player reported it).

## Not asked for
Nothing.

## Deletes
- `runRows.ts` `runsOnTrack`'s own walk over the rows and its copy of the mirrored-run rule.
- `networkLines.ts` `lineTrainSpeeds`' slot-to-id conversion.
- `runrows.rs` `rows` and `crossovers.rs` `alt_ends_in`: the collected track lists and the id-order lookups.
- The two id-order conversions in `crossover_tests.rs`.

## Production files
- `trainworld/sim/src/track/wasm/runrows.rs#rows`
- `trainworld/sim/src/track/wasm/crossovers.rs#alt_ends_in`
- `trainworld/sim/src/track/wasm/polylines.rs#line_polylines_by`
- `trainworld/sim/src/track/wasm/gap.rs#slot_track`
- `trainworld/sim/src/track/wasm/runrows_tests.rs#t4814_by_track_return_sends_back_rows#t4811_a_loop_terminal_sends_run_1_round_the_loop`
- `trainworld/sim/src/track/wasm/crossover_tests.rs#t6973_scissors_past_a_fan_turn_on_both_platforms#t7006_scissors_on_the_outer_tracks_past_a_fan`
- `trainworld/app/src/map/runRows.ts#runsOnTrack`
- `trainworld/app/src/map/networkLines.ts#lineTrainSpeeds`

Overlap: the plans of T-7249, T-7805, T-8158 and T-8161 (open 12-28) name none of these files. T-7249 holds the station picture's rows (station_rows), only read here.

## Track rules and goals
- Rows added 0, removed 0, reworded 0. The nearest is R37, which this keeps: "The map draws trains, lines and track only along the sim's per-track
  paths; the track tool snaps to them too, at the planned place where track has a planned move." Its check column already names the test extended here.
- `docs/ui-building.md` already says the panel has "the lines that run on it [T-5690]", so no doc changes.
- No goal is made less true. No refusal, rollback or undone edit is added.
- Stops and waypoints: neither changes. Both already name a track by its slot.

## Edit time and derived state
- Edit time: a little less work. A row's track is one search of the piece's records in place of a list built per entry. Row counts and merging are
  unchanged. No scan, cache or per-edit work is added.
- Derived state: none. `runTracks` is already kept per `RunRows` object and is rebuilt with it.

## Done command and budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `npm run check --prefix trainworld/app`
- the game run above, `node trainworld/checks/gates.mjs --change fix`
- Budget row: App logic, plus the Rust tests. No `--full`: no route or capacity moves. No benchmarks.

## Follow-ups to file (not in this landing)
- **A platform picked in Edit stops and the one the station panel lists can differ.** Context: Andy, 1798209216, 0.5.1, Alabang: SC picked on
  track 4 and listed on 3; SQ picked on 3 and listed on no northbound track. Goal: both show the platform the trains use, or the line says why
  not. Needs his save, tried on master first. A player would see it whenever it happens; how often is unknown.
- **`line_path_tracks` and `line_back_tracks` go.** They still give id order, and no app code reads them. `checks/lib/edit-steps.mjs` :399 passes one
  as the slot of `via_path` and `add_line_via`, so its waypoint steps can land on another track than meant. No player sees it. Kept apart because
  the script runs on the tree and on master, and changing what it asks changes both counts.

## Estimate
**40 minutes**, one agent, one landing. T-7971, a fix of similar size in this area, took about 40 minutes from its plan to its landing
(commits 382748284 and adb5951cf). Builder: Gemini Neon.

VERDICT: simplest
