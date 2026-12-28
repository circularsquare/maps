# T-7883, stage 4: a player can build a cable car

Planning session (T-7581), 12-28, read against trees t7795 and t7883. Design: notes/T-7883-track-design.md. Drawing: notes/T-7883-draw-plan.md.
The template is T-7998 (rubber-tired metro, commit 68319932f): the same tables get the same kind of row. Below is only what a cable does differently.

**Order**: the cable drawing and T-7795 are on master (12-28, a9364c9d2), so one set of rules and no `next: true`. Shares params.rs and the map files with T-7999: one after the other.
**Anita's yes, 12-28** ("yes of course!"): goal Track 4's two lines as drafted below, and US$10M a km with the towers included. Nothing here waits for her any more.

## What the player gets

A Cable car button in the track bar and in the Modes window under Own track, unticked at first like Monorail. It draws at +3. Click, click, click: a tower at each click, more in between where two clicks are over 300 m apart. Stations go on with the station tool. A line on it runs cabins.

## 1. A tower a click, with the track tool as it is

**No new drawing tool and no new edit.** Read, not run: a segment from a track's end already leaves along the heading, turns on the design radius until it faces the click, then runs straight to it (docs/track-and-service.md "The segment's shape"). At a cabin's 21.6 km/h that radius is about 33 m, so a cable bends within some 9 m of the click for a 30 degree turn and 33 m for a right angle. So the bend belongs to the click before it, and Shift, Backspace, undo and the ghost work already.

What is missing is a tower where the cable goes straight on, since `cable_towers` puts a piece's end halfway between two. New rule, shorter than the old one:

- **One bend, one tower.** Consecutive corners of a piece, each less than 40 m along it from the one before, are one bend (a run of three too), and its tower stands in the middle of it. A click at a right angle needs one: `tangent_arc` turns about 95 degrees to reach it and makes two corners 27 m apart.
- A tower stands at every bend and at every end of a piece, one per node.
- A node gives its tower up when the cable goes on past it (never at a free end) and a piece at it has a corner within 40 m of that end and nearer to it than to the piece's other end: that bend is the same click's. So a piece shorter than 40 m doesn't take the tower from both its ends.
- Between two of those, as few as leave no gap over `TOWER_GAP_M`, evenly spaced. None within `TOWER_STATION_M` of a stop, as now.

The halfway case for piece ends goes. The tower counts and places in `t7883_cabins_go_round_at_both_ends` change with it: approved, list old and new.

**The station tool snaps to a clicked tower already**: it snaps to a node on the track, and a click is a node. Towers in between don't pull; the station goes where it is clicked.
**No towers on the ghost**: a click lays the piece at once and its towers show then. (Reverses "towers while drawing" in the design; one preview less.)

**Check first, before anything else**: one cable of clicks going straight on, 30 degrees off and 90 degrees off, one picture. Each click after the first shows one tower. If the cable swings wide of a click or a tower stands visibly off the bend, stop and report.

## 2. The bar

Row `cable` in `TRACK_TYPES` after rubberTyred: mode `cable`, look `cable`, `snaps: null`, `real: null`, `plain: true` (no track count, ways, target speed or spacing: always two tracks, one each way).

`plain` was written for the busway and means two things too many for a cable:

- **Ramps**: `routeSettings` and the gear's ramp switch leave ramps out for plain kinds. A cable keeps them, so it goes over track in its way by itself. Give the row its own `ramps` (false for the busway alone) and read that in both places.
- **Design speed**: `designKind` gives plain kinds the tram's 75 km/h, which would bend a cable on some 400 m. Ask for the tram look instead of `plain`: the same answer for tram and busway, and the cable's own 21.6.
- **Spacing**: `routeSettings` sends the rail's spacing for a plain kind while `tangentSpec` uses 4 m. A cable must get 4 m, as in the pictures. Read what the sim does with it for a busway, then send one value from one place.

**Starting level** (hers, 12-27: +3): `setTrackType` starts Tram at 0 and gives the next type its old level back. Make that 0 a value of the row (`startLevel`: 0 for tram and busway, 3 for cable, none for the others), read there and where `buildLevel` starts. +1 and +2 can be picked; `lowestLevel` 1 already keeps 0 and below out.

## 3. Its own mode everywhere

`cable` in `TransitMode`, `TRANSIT_TYPES`, `MODES`, `GearMode`, `ModeIconKey`, `MODE_BIT` (the next free one: 256 if maglev, T-7999, is in and has 128), `LOOK_MODES`, the rail set in lineVisibility.ts (next to monorail and rubberTyred). Stage 1's stand-ins go: `cabin: "train"` in trainTypes.ts, `mode: "train"` in fleets.ts, the `cars` case in MoneyTab.tsx, `blueprint.lengthLevel` in Blueprint.tsx, the `cabin` exception in trainPicks.test.ts. `TRANSIT_TYPES` goes in after monorail.

**Hiding cable cars hides their towers**: towers are marks, and gradeMarks.ts reads the hidden levels and blueprints but not the hidden modes. While `hidden.modes` has the cable's bit, `GradeMarks.draw` passes `u_tower` as zeros: no new uniform, and gradeMarks.test.ts stays as it is.

Check that nothing keeps the mode bits in a byte: 256 is the ninth.

- **Icon**: a cabin hanging from a sloping cable, drawn in icons.tsx in the bar's line style.
- **Colors**: the builder picks one for the icon and one for the statistics bar, by the rule at `TRANSIT_COLOURS`. Near-equal is fine (Anita, 12-27: people hover for the breakdown).
- **Station kind** `cable`: `STATION_TRACKS` platform 20 m (the only length, so no length stepper), saved as `cablePlatform`, name and icon as above. The station bar's template and track buttons are hidden for it if a cable refuses them: read `add_station_as` for a ring kind.
- checks/lib/actions.mjs: both name tables.

## 4. Prices

- **Station: US$10M at any level**, over water too (mine, 12-26). `station_flat` can't say "the same at every level": `None` for the share adds the train station's steps. Replace the pair of options by one enum with a case for each of today's three answers (train formula, flat plus its steps, share of a train station) and a fourth, flat everywhere. The other kinds' prices stay to the bit.
- **Track**: US$10M a km, towers included, one number in place of 7.0 in `CABLE_TRACK`. Anita's yes, 12-28.
- **Upkeep** (added 12-28 after the pictures; this plan had left it out): US$10k a km at every level (`upkeep: 0.2` of the viaduct's 50k, `upkeep_cut` 0), a station US$2k plus US$10 a rider, as a port. Hers, 12-24 ("okay upkeep seems fine"), notes/T-7581-plan.md "Upkeep by use" and the sheet.
- `trackSpecs.ts` is written by `write_track_specs`; if the app prices a station itself anywhere, it takes the same case.

## 5. Refusals

Today a cable gives `Issue::Tracks` for everything ("That track layout isn't valid here."). Give it `Issue::Cable { edge, why }`, as `AddTrack` has, in the three places that ask `ring`, keyed `Cable:Branch`, `Cable:Shared`, `Cable:Pair`:

- validate.rs `check_node_with` (a third piece at a node): Branch
- reroute.rs, `ring_shared` (a second line, or joining two cables with a line each): Shared
- validate.rs `check_edge` (one track, a third track, a changed way): Pair

platforms.rs near 1010 matches the ring case of `Tracks`; it and the other matches (history.rs, rebuild.rs, copy.rs, reroute.rs, crossings.rs) take the new one. `t7883_what_a_cable_refuses` asks for the new reasons, and for the key of a cable drawn across train track.

**A crossing on the cable's own level**: `Issue::FlatCrossing` gets `cable: bool`, set where the issue is made (validate.rs `crossing_issue`, and rebuild.rs near 833 from the net it reads), and is keyed `FlatCrossing:Cable`. It has to be in the issue: `issue_kinds` runs after the trial edit is taken back, when the new piece is no longer in the net. `Issue::Cable` carries its `why` for the same reason. Never look a kind up in `issue_kind`.

issues.ts takes both `JoinsOwnOnly:Cable` and `KeepsKind:Cable` to `issues.cableJoin`, as monorail's two.

**Water: the 1 km limit goes, and `water_span_m` with it.** It was mine, never hers, and real cables don't fit it: the one to Hon Thom in Vietnam runs 7.9 km across the sea on 6 towers, some of them on islets (Doppelmayr, Nhan Dan). A cable takes the 30 km limit every viaduct has. One rule and one column less. The test's "1.2 km of water" case becomes allowed: approved.

## 6. The 12 s gap

- The line panel's limit has place kind -1 for it, "no track". It gets its own sentence (`schedule.limitCable`): `limitsFrom` in LineInspector.tsx makes the `Limit` from the kind, so it says there that this one is the cable's, and `limitText` picks the sentence.
- **No exact schedule and no exact stops on a cable line** (mine, 12-28, from T-8117's plan): cabins go round at one even spacing, and a stop has one track each way, so there is nothing to set by hand. This also closes the gap that an exact day isn't held to 12 s.

## 7. Not offered where a cable has no use for it

| What | Where it is hidden | The simulation |
|---|---|---|
| Exact schedule (the Simple / Exact switch) | SchedulePanel.tsx, as for buses | `set_line_daily_mode` and `edit_daily_count` (wasm/schedule.rs) refuse it as they do a bus |
| Use exact stops | LineInspector.tsx, `ExactToggle` | `set_line_exact` (wasm/lines.rs) refuses it as it does a bus |
| The train length row (always 1 cabin) | LineInspector.tsx `TrainLength` | nothing, one cabin is already the most |
| Terminal, in the station panel and in the bulk list | upgradeRules.ts `upgradeCellState`: ineligible on cable | refuses it already |
| Passing tracks, the same two places | the same function: ineligible on cable | quotes a price for them today; `can_add_track` (addtrack.rs) and `passing_candidate` (passing.rs) refuse a `ring` kind |

The first two ask one question: does the line hold track? Buses, ferries and cables don't. It is the type's own `holds_track` column, read in both places, never a list of kinds:

- Simulation: `Network::line_holds_track` beside `line_type` (net/edit.rs), called from the three edits in the table in place of their bus and ferry tests. It answers for a bus first: a bus line has no train type, and `line_type` must not be asked for one. `LineSvc::holds_track` can't answer here: a line with no route may have no train there.
- App: `holdsTrack` goes into the generated table (app_tables.rs), with one helper in trainTypes.ts for both panels.

Reading a save stays as it is: no save has an exact cable line, and the edits no longer make one. Waiting room and park and ride stay.

## Strings (new, for Anita's review)

| Key | Text |
|---|---|
| toolBar.cable, transitModes.cable | Cable car |
| toolBar.cableStation | Cable car station |
| toolBar.priceTipCable | {level}, cable |
| blueprint.lengthLevelCable | {distance} cable, {level} |
| issues.cableJoin | A cable can only join another cable. |
| issues.cableBranch | A cable can't branch. |
| issues.cableShared | Only one line can run on a cable. |
| issues.cablePair | A cable always has two sides, one each way. |
| issues.cableCrossing | A cable can't cross track on its own level. |
| schedule.limitCable | Cabins can't be closer than {time} apart. |
| moneyTab.cableCarTip | A cabin costs {price}. Running costs {cost} per {unit}. Cable car lines use only these. |

Changed, one case each: moneyTab.fleetName (Cable car cabins), lineInspector.sub and brokenSub (their case is the train type, so `cabin {cable car}`), stationInspector.scheduledMode (# scheduled cabin / cabins), widgets.modeToggle (Hide cable cars / Show cable cars), trackInspector.kind (`cable {cable}`) and trackInspector.name (`cable {Cable}`). All 16 languages, context.json, no changelog item of its own beyond the new modes' one.

**Not here: "trains" where a cable car has cabins** ("62 trains"). `Vehicle` has four nouns and 122 texts choose by them, most with "boat" as what is left over, so a fifth noun means going through all 122 in 16 languages. T-8117, before 0.6 is published. Until then a cable car line says trains, as a monorail does.

## Goals

- **Track 4** (what a drawn track is refused for): a cable adds two cases, a crossing on its own level and a branch, and the "joins only its own kind" line covers the rest. Anita's yes to these words, 12-28 ("yes of course!"), two lines in the list:
  - *a cable car's cable would cross other track on the same level*
  - *a cable would branch, or join two cables that each have a line*
- **Track 9** (stations): "the track is the wrong kind for it" covers a cable station. No new case.
- **Track 1, 2**: kept. Going on from a built cable's end moves nothing.
- Track rules: R115 and R116 stand. No new row.

## Tests and budget

Row "App logic" plus "Trip figures, sim" for the Rust tests: typecheck, `agent_cargo.py test`, one game run.

- Rust: `t7883_what_a_cable_refuses` (reasons, water), `t7883_cabins_go_round_at_both_ends` (towers), params.rs's station prices (three old kinds unchanged, a cable 10 at +1, +3 and +30, wet and dry).
- App: trackKinds, stationKinds, fleets and trainPicks tests take the cable's rows.
- Rust: the three exact edits refused on a cable line, one of them on a line with no route; passing tracks at a cable station have no price and are refused. App: upgradeEligibility.test.ts gets a cable station.
- Game run with the real bar: tick Cable car, pick it (level +3), five clicks with a turn, over a rail line at ground, three stations with key 2, a line, Construct, cabins running. Hide cable cars: cables, cabins and towers go. Then pick Train: the level is back at the player's own.
- Pictures for Anita in the worker's own scratch folder, `artifacts/trainworld/scratch/<tree>`: the bar with the button, and the cable being drawn.

## Production files

- `trainworld/sim/src/track/params.rs#*`
- `trainworld/sim/src/track/cost.rs#station_cost_k`
- `trainworld/sim/src/track/net.rs#Issue`
- `trainworld/sim/src/track/net/validate.rs#*`
- `trainworld/sim/src/track/net/move_plan.rs#*`
- `trainworld/sim/src/track/net/edit.rs#line_holds_track`
- `trainworld/sim/src/track/addtrack.rs#can_add_track`
- `trainworld/sim/src/track/passing.rs#passing_candidate`
- `trainworld/sim/src/app_tables.rs#*`
- `trainworld/sim/src/track/world/reroute.rs#*`
- `trainworld/sim/src/track/world/history.rs#*`
- `trainworld/sim/src/track/wasm.rs#*`
- `trainworld/sim/src/track/wasm/copy.rs#*`
- `trainworld/sim/src/track/wasm/schedule.rs#set_line_daily_mode`
- `trainworld/sim/src/track/wasm/schedule.rs#edit_daily_count`
- `trainworld/sim/src/track/wasm/lines.rs#set_line_exact`
- `trainworld/sim/src/track/wasm/rebuild.rs#*`
- `trainworld/sim/src/track/wasm/platforms.rs#*`
- `trainworld/sim/src/track/wasm/crossings.rs#*`
- `trainworld/sim/src/track/wasm/snapshot.rs#cable_towers`
- `trainworld/sim/src/track/wasm/edit_table_tests.rs#t7883_what_a_cable_refuses`
- `trainworld/sim/src/track/wasm/tests/fleet_tests.rs#*`
- `trainworld/app/src/game/trackSpecs.ts#*`
- `trainworld/app/src/game/trackKinds.ts#*`
- `trainworld/app/src/game/trackKinds.test.ts#*`
- `trainworld/app/src/game/ui.ts#*`
- `trainworld/app/src/game/modes.ts#*`
- `trainworld/app/src/game/transitModes.ts#*`
- `trainworld/app/src/game/trainTypes.ts#*`
- `trainworld/app/src/game/trainPicks.test.ts#*`
- `trainworld/app/src/game/fleets.ts#*`
- `trainworld/app/src/game/palette.ts#*`
- `trainworld/app/src/game/issues.ts#*`
- `trainworld/app/src/game/lineVisibility.ts#*`
- `trainworld/app/src/game/stationKinds.test.ts#*`
- `trainworld/app/src/map/visibility.ts#*`
- `trainworld/app/src/map/icons.tsx#*`
- `trainworld/app/src/map/trackDraw.ts#*`
- `trainworld/app/src/map/gradeMarks.ts#*`
- `trainworld/app/src/map/rendererDraw.ts#*`
- `trainworld/app/src/ui/ToolBar.tsx#*`
- `trainworld/app/src/ui/Blueprint.tsx#*`
- `trainworld/app/src/ui/MoneyTab.tsx#*`
- `trainworld/app/src/ui/inspector/schedule.tsx#*`
- `trainworld/app/src/ui/inspector/LineInspector.tsx#*`
- `trainworld/app/src/ui/inspector/SchedulePanel.tsx#*`
- `trainworld/app/src/ui/inspector/StationUpgrades.tsx#*`
- `trainworld/app/src/ui/inspector/CrowdingUpgrades.tsx#*`
- `trainworld/app/src/game/upgradeRules.ts#upgradeCellState`
- `trainworld/app/src/game/upgradeEligibility.test.ts#*`
- `trainworld/app/src/i18n/context.json`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/messages/ar.json`
- `trainworld/app/src/i18n/messages/ca.json`
- `trainworld/app/src/i18n/messages/de.json`
- `trainworld/app/src/i18n/messages/es.json`
- `trainworld/app/src/i18n/messages/fr.json`
- `trainworld/app/src/i18n/messages/id.json`
- `trainworld/app/src/i18n/messages/it.json`
- `trainworld/app/src/i18n/messages/ja.json`
- `trainworld/app/src/i18n/messages/ko.json`
- `trainworld/app/src/i18n/messages/pl.json`
- `trainworld/app/src/i18n/messages/pt.json`
- `trainworld/app/src/i18n/messages/ru.json`
- `trainworld/app/src/i18n/messages/tr.json`
- `trainworld/app/src/i18n/messages/zh-Hans.json`
- `trainworld/app/src/i18n/messages/zh-TW.json`
- `trainworld/app/src/i18n/sources/ar.json`
- `trainworld/app/src/i18n/sources/ca.json`
- `trainworld/app/src/i18n/sources/de.json`
- `trainworld/app/src/i18n/sources/es.json`
- `trainworld/app/src/i18n/sources/fr.json`
- `trainworld/app/src/i18n/sources/id.json`
- `trainworld/app/src/i18n/sources/it.json`
- `trainworld/app/src/i18n/sources/ja.json`
- `trainworld/app/src/i18n/sources/ko.json`
- `trainworld/app/src/i18n/sources/pl.json`
- `trainworld/app/src/i18n/sources/pt.json`
- `trainworld/app/src/i18n/sources/ru.json`
- `trainworld/app/src/i18n/sources/tr.json`
- `trainworld/app/src/i18n/sources/zh-Hans.json`
- `trainworld/app/src/i18n/sources/zh-TW.json`
- `trainworld/checks/lib/actions.mjs#*`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/ui-building.md`
- `trainworld/docs/ui-map.md`
- `trainworld/docs/ui-panels.md`

## Done when

A player ticks Cable car, draws one by clicking, puts stations on it, runs a line and reads only the words above when something is refused. Prices as in section 4. No stand-in from stage 1 is left. Docs say it.

Checked 12-28 (notes/T-7883-bar-check.md): simplest, five gaps, all folded in above. Second check (notes/T-7883-bar-check2.md): passes, its two additions are in. Section 7 came after it and is checked too (notes/T-7883-bar-check3.md), its fixes in.
