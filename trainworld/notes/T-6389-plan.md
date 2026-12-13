# T-6389 plan: track direction set from the platforms view

Written 12-13 against master b486e24ac by an Opus planner; nothing was run. Paths are under `trainworld/` unless they
start with `app/` (`trainworld/app/src/`) or `sim/` (`trainworld/sim/src/track/`). The platforms view is the station
panel's platform picture (`app/ui/inspector/PlatformPicture.tsx`, sim `wasm/platpic.rs` `station_picture`).

## What exists
- **The platforms view** draws one stroke per track (`.pp-track`): red where trains head right, blue left, grey with
  both arrows for two-way, a tag "Track 1, Eastbound" (`stopMarkers.platformTrack`) or "Eastbound track" on single
  track (`trackInspector.oneTrack`). The stroke takes no click today; only platform blocks, dashed boxes, "+" and line
  bullets do. Each row carries piece, track **key**, way (1 right, 2 left, 3 both), platform, x, y, lat, lines.
- **The direction edit, one copy** (T-6135, T-6295): `app/game/blueprintPick.ts` `directionActs` (one-way: turn,
  toggle; two-way: toggle; then auto when `canMakeAuto`), `directionGesture`, `directionHint`, and `directTracks(target,
  act)` with target `{ single: TrackEdge[] }` or `{ multi: {edge, slot}[] }`. It calls `setOneWays` / `setTrackWays`
  (`app/game/oneWay.ts`), which go through `confirmWays`. Sim: `set_edges_oneway` / `set_tracks_way` (`wasm/oneway.rs`),
  both `oneway_plan` then `run_way_plan`. The arrows UI is `app/ui/TrackArrows.tsx`: `mouseActions` (gestures, tag),
  `TouchArrows` (a button opening `DirectionsPop`, the box of Flip / Make one-way / Make two-way / Make automatic).
- **What the edit does to a line through the changed track:**
  1. The way spreads along that track out to the nearest junctions both ways (`spread_ways`, her decision 10, T-3957),
     so it changes beyond the station too. Nothing is re-laid (R12); two-way turned one way takes R65's direction.
  2. The app first runs the real edit dry (`track_way_effects` / `oneway_effects_many`, R36) and gets rows per line:
     kind 0 no way left, 1 takes another way, 2 stops at another platform at a station (`effect_rows`).
  3. **Any kind 0: refused before editing**, notice "{line} has no other way between its stations." (`confirmWays`'s
     `stuck`). The sim alone would apply it and mark the line broken (R33, since T-5417), but the app never sends it.
  4. Kinds 1-2: the question "Reverse this track?" / "Run trains one way on this track?" / "Run trains both ways on
     this track?" listing "{line} takes another way" / "{line} will stop at another platform at {station}"; yes runs
     the edit, re-routing those lines in the same undo step (R32, R33). No lines: applied at once.
  5. Afterwards, where it spread past the asked pieces: "Reversed 1.7 km of track, out to the junctions." (and the
     one-way, both-ways, automatic forms). Free on built track (T-4520); platforms stay on their track and side (R60).
- **So a direction change never stops a line through this edit**: it is refused with the notice above. The platforms
  view reuses that refusal, unchanged.
- **Rule rows:** R12, R65, R55, D5, R17, R24, R33, R36, R60. No row states the refusal in 3; it lives only in
  docs/track-and-service.md (one-way section). This plan adds it as R82 (below). D5 says "only the arrow tool sets a
  direction"; its wording widens to the direction actions, which this view now shares.

## Simplest model and invariant
- **Invariant:** every place that shows a track's direction acts on it through the one `directTracks` with the one
  `directionActs` list; the platforms view names a track by (piece, slot), the same identity the edit takes.
- The picture names tracks by **key**, the app's edit by **slot**, and the app has no key-to-slot map (`TrackEdge` holds
  no keys). Store the slot once: `station_picture` emits each row's slot (`edge_recs[piece].slot_of(key)`). Matching
  the rows to `placeTracks` by position, or the rail nearest the row's x, y, would be a second copy of the geometry
  that a spread station could disagree with.
- The box and gestures already exist; the only UI change is that `TouchArrows` becomes an exported `DirectionToggle`
  whose child is whatever is drawn (the stacked arrows, or a platform-picture stroke). Nothing simpler: without the
  slot the view cannot address a track of a double.

## What the player will see
How it differs from now: today a stroke only has a tag. To change a platform track's direction the player closes the
panel, selects the track on the map and uses the selection bar's arrows. After this, from the station panel:
1. Open a station (station view, or a station and its twin under "Platforms"). The picture is as now.
2. Hover a track's stroke (mouse). The tag is as now ("Track 1, Eastbound"), then the selection bar's lines: one-way
   "Right-click to flip direction", "Shift-click to turn two-way"; two-way "Shift-click to turn one-way"; plus
   "Shift-right-click to make automatic" where the player set the way or it is off its usual way.
3. Click (mouse) or tap (touch) the stroke. The directions box opens beside it, the one the selection bar uses on
   phones: one line per track of that station in the picture's order, the clicked track's arrow bold, the others faint,
   then a button per action: Flip direction (one-way only), Make one-way or Make two-way, Make automatic (where it
   applies). On a mouse each button's name shows as its tag. A click outside, or on the stroke again, closes it.
4. A button, or the right-click / Shift-click / Shift-right-click shortcut, does exactly what the same act does on the
   selection bar's arrows, to that one track. Results, all existing:
   - no line runs against it: changes at once;
   - a line takes another way or stops at another platform: the question in "What exists" 4 first;
   - a line would have no way left: nothing changes, notice "Red has no other way between its stations." This is the
     usual result of flipping one track of a plain two-way double line, since both tracks would then run one way;
   - after a change that spread past the station's piece: "Reversed 1.7 km of track, out to the junctions."
5. The picture redraws: the stroke's colour and arrows change, and each line's bullet moves to the track it now stops
   at. Platforms stay where they are. One undo puts it back. Built track changes at once, free, as on the map.
6. A single-track station's passing loop (two rows on one track) takes no clicks; its strokes keep today's tags.
- No new player text. Reused: `trackPicture.reverse`, `.makeOneWay`, `.makeTwoWay`, `.makeAuto`, `.flip`, `.oneWay`,
  `.twoWay`, `.automatic`; `stopMarkers.platformTrack`; `trackInspector.oneTrack`; every `oneWay.*`;
  `issues.oneWayNoWay`. Changelog (area track): "Track directions can be changed from a station's platform picture:
  click a track."
- It adds a control: the orchestrator files "ack: track directions in the platforms view"; work doesn't wait.

## Changes
- **sim/wasm/platpic.rs** `station_picture`: each row gains its slot after `edge_price`, before the lines; doc comment
  updated. New `pub(crate) const PICTURE_ROW: usize = 11` (fixed numbers per row) beside it.
- **Test parsers** use `PICTURE_ROW` in place of the literal 10: platpic_tests.rs `picture`, `key_rows`, `twin_place`;
  crossover_tests.rs `picture_line_platforms`; exact_tests.rs `t5249_remove_platform_with_stopping_lines`;
  spread_tests.rs `edges_of`, `t5024_older_built_old_quad_keeps_zero_spread_until_construct`,
  `t5024_older_use_only_beside_other_track_is_free_and_unspread`, `t4998_edge_add_price_and_station_faces_uses`.
- **New test** platpic_tests.rs `t6389_picture_slot_names_the_track_its_direction_edit_sets`, on `run(2)` with no
  line: every row's slot is `slot_of` its key; `set_tracks_way` on row 0's (piece, slot) with its other way swaps row
  0's picture way 1/2 and leaves row 1's; undo restores the picture.
- **app/ui/TrackArrows.tsx:** `mouseActions` exported as `directionMouse`. `TouchArrows` becomes exported
  `DirectionToggle({ rows, class, label, mouse?, children })`: a button whose click opens `DirectionsPop` for `rows`;
  with `mouse` (a row), Shift-click and the right-click gestures act on that row (as `directionMouse`) and the tag is
  its lines. `TrackArrows` keeps its two paths (touch: `DirectionToggle` around `Arrows`; mouse: `Arrows` with
  gestures). `DirectionsPop` buttons get `data-tip` = their label when `!touchInput.value`.
- **app/ui/inspector/PlatformPicture.tsx:** `Row` gains `slot`; `parse` reads it and steps 11 + lines. In
  `PlatformPicture`, per non-looped group, one `TrackArrowRow` per row: dir from way (1 -> 1, 2 -> -1, 3 -> 0), label
  `trackTip`, `oneWay: way !== 3`, target `{ single: [edge] }` on a 1-track piece else `{ multi: [{ edge: piece, slot
  }] }`, `canAuto: canMakeAuto(target)`, `act: (a) => directTracks(target, a)`, no `pick`. The `.pp-track` stroke
  becomes `DirectionToggle` with the group's rows (this row bold) and `mouse` = this row. Looped groups unchanged.
- **app/ui/style-inspector.css:** `button.pp-track` reset (no border, background or padding, full width, today's
  16 px height; not the bar's 36 px `.directions-toggle`).
- **docs/ui-inspectors.md** "Station view": one sentence on the strokes' direction box and shortcuts (T-6389), the
  passing loop excepted. **docs/ui-building.md** "Building by touch", Track directions: "or a track in the station
  panel's platform picture".
- **docs/track-rules.md:** D5's "only the arrow tool sets a direction" -> "only a track direction action sets one".
  New R82 in "Track edits under lines", exception to R33: "A direction change that would leave a line with no way is
  refused, naming the line; lines that re-route are listed first." Code `app/src/game/oneWay.ts` `confirmWays`,
  `wasm/oneway.rs` `track_way_effects`; check `wasm/oneway_tests.rs` `a_line_with_no_other_way_refuses_it_naming_the_line`.

## Deletes
- `TouchArrows` (folded into `DirectionToggle`); PlatformPicture's bare `data-tip={trackTip(...)}` on non-looped strokes.
- The nine hand-written row strides of 10 in the sim tests (now `PICTURE_ROW`).

## Readers, from a search (owner in brackets)
- `station_picture` row layout [platpic.rs `station_picture`]: PlatformPicture.tsx:39-46 (`parse`); tests
  platpic_tests.rs:15-17, :32, :83; crossover_tests.rs:1859-1864; exact_tests.rs:949-958; spread_tests.rs:614,
  :963, :1027, :1973. Header or first-row reads, unaffected: lines.rs:1812 and move_plan_tests.rs:512 (`[10]`),
  joins_tests.rs:26, platpic_tests.rs:214, :246, :380, :522, spread_tests.rs:572, :681; calls only: edit_fuzz.rs:534,
  t4116_tests.rs:79. Query: clockQueries.ts:36. Check reads: checks/lib/reads.mjs:150-153 (`.pp-track` tip, no exact
  compare anywhere in checks/).
- `TouchArrows` / `DirectionsPop` / `mouseActions` [TrackArrows.tsx]: TrackArrows.tsx:61, :77, :86 only.
- `directTracks`, `canMakeAuto` [blueprintPick.ts:489, :502]: TrackPicture.tsx:81, :84; directionClicks.ts:34;
  trackHover.ts:357; new PlatformPicture.tsx.
- `TrackArrows` [TrackArrows.tsx]: ToolBar.tsx:142; TrackPicture.tsx:95.

## Edit time and derived state
- **Edit time ok.** One more number per picture row; `slot_of` scans at most the track limit of records per row. The
  per-row `canMakeAuto` and `w.edges.find` are what TrackPicture already does per row. The edit itself and its dry run
  are unchanged. No scan in a loop, no cache skipped, nothing per edit or preview.
- **Derived state: none.** The slot is read from the stored records at each query; the box's open flag is local.

## Production files (launch `--files`)
trainworld/sim/src/track/wasm/platpic.rs#station_picture#PICTURE_ROW,
trainworld/sim/src/track/wasm/platpic_tests.rs#picture#key_rows#twin_place#t6389_picture_slot_names_the_track_its_direction_edit_sets,
trainworld/sim/src/track/wasm/crossover_tests.rs#picture_line_platforms,
trainworld/sim/src/track/wasm/exact_tests.rs#t5249_remove_platform_with_stopping_lines,
trainworld/sim/src/track/wasm/spread_tests.rs#edges_of#t5024_older_built_old_quad_keeps_zero_spread_until_construct#t5024_older_use_only_beside_other_track_is_free_and_unspread#t4998_edge_add_price_and_station_faces_uses,
trainworld/app/src/ui/TrackArrows.tsx#directionMouse#DirectionToggle#TrackArrows#DirectionsPop,
trainworld/app/src/ui/inspector/PlatformPicture.tsx#Row#parse#PlatformPicture,
trainworld/app/src/ui/style-inspector.css, trainworld/docs/ui-inspectors.md, trainworld/docs/ui-building.md,
trainworld/docs/track-rules.md
- **Overlap:** tree t5900 changes docs/ui-inspectors.md (check the Station view paragraph at rebase); no open tree
  touches the rest.

## Done command, fixture, budget ("App logic" row, plus Rust tests for the sim column)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`; `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`;
  `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change feature`.
- **Fixture:** sim `run(2)` in platpic_tests.rs (its `double_track_station` is the shape). Game: `?new=1` (no slot),
  double track with three stations and a line through them, laid by the player's path.
- **One game run** (`checks/lib/play.mjs`, as T-6295's run): mouse at desktop size: open the middle station's view;
  read `see.platformPicture().tracks`; right-click track 1's stroke; expect the notice naming the line and both tips
  unchanged. Delete the line, right-click again: track 1's tip swaps bound, track 2's does not; screenshot. Click a
  stroke: screenshot the box. Touch at 390 x 844: tap a stroke, screenshot the box, tap Flip direction, read the tips.
  **Stop** if a stroke's act changes another track, or differs from the selection bar's right-click on the same track.

## Estimate
- Similar: T-6295 L1 (Astra, TrackArrows box, +157 / -57) launched 18:21, landed 19:09: 48 min. T-6135 about 100 min.
- About 120 lines, a WASM build and the Rust suite: **50-65 min**. **Builder: Astra.**

## For Anita (her review before building)
- Desktop: click a stroke opens the box (above, more findable, clicking a stroke does nothing today), or mouse keeps
  only the selection bar's right-click and Shift-click shortcuts with no box? I'd open the box.
- Flipping one track of a two-way double line is refused (no way back). Swapping both tracks in one act isn't offered
  here or anywhere; I'd leave it until a player asks.

VERDICT: simplest
edit time ok
derived state: none
visible: a click or tap on a platform track opens the directions box; right-click and Shift-click shortcuts on a mouse
gaps: R82 documents the existing refusal (T-5417's unanswered Q2, refuse vs ask "stops running", stays as is); the picture row width is a Rust const and an app literal with no stride check between them
