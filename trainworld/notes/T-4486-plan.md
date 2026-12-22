# T-4486 plan: monorail in the track and station tools (stage M4 of T-4335), with T-7341 before it

**Call made mid-build, 12-21 08:19 (orchestrator, answering t7341's question 1):** Yes: --area track --fix. My mistake in the brief; there is no building area. Question: "T-7341 asks for area building, plan says build, but changelog.py AREAS only has track for this. Use --area track --fix? I would use track as the building area."

**Call made mid-build, 12-21 08:22 (orchestrator, answering t7341's question 2):** Yes, update the field names in both: the same track type and four tracks asserted, only read from track and tracks. Take the kind numbers from the written table, not as bare 1 and 3, so the check follows the simulation. Name both lines, old and new, in your report, and say that master's quad:true reading was already stale. Question: "T-7341 check readers t3153:139 and t3166:171 expect hsr/tram and quad:true in previewKey. Master routeReq already sends tracks:4 and no quad field. OK to read track:1 or 3 and tracks:4 for the same high-speed/tram four-track expectation? I would update both stale field names, keeping all behavior assertions."

**Call made mid-build, 12-21 08:31 (orchestrator, answering t7341's question 3):** Yes, finish that one read in the hosted game: the placing tag's text and the price row's hover for high speed over hills and water. The numbers must be what master shows for the same route (terrain and water chips already divided by the 1.5 scale). A screenshot of the tag is enough if the selectors still return nothing. Close the game after it. Question: "T-7341 NYC probe passed all 4 types, crossings, old settings and stale hsr rejection. High speed across Hudson recorded hills, mountains, water, price and preview multiplier, but the DOM selectors returned empty for the tag and hover. OK to complete just that read in the hosted game (play.mjs do) given the one game run budget? I would finish that one read."

**Call made mid-build, 12-21 08:32 (orchestrator, answering t7341's question 4):** Yes, fix the setup: I checked, and master fails the same way, since platFor there ignores the spot and nothing in this check picks the tram station kind. Pick the station kind for each family the way a player does (the station bar's kind) before reading platFor; expected lengths and the accept and refuse assertions stay as they are. Say in the report that the check was already broken on master. One thing to look at in your own diff while you are there: in tools.ts noSnap was '!tramTrack', so true for a busway too, and now asks for snaps === 'rail', which is false for a busway. If that changes what holding the no-snap key does with a busway picked, keep master's answer. Question: "T-7341 stop rule: t3078 failed tram length expected 40 got 400. All other assertions passed including track id 3, tram40 accepted and tram400 refused. Master Tools.platFor(_s) ignores the spot and uses stationOnTram; this check never picks the tram station tool. Plan says same result as master and stop on test failure. Stop now or update the setup to pick stationChoice for each family before platFor, keeping expectations? I would fix setup and continue if authorized."

**Call made mid-build, 12-21 08:35 (orchestrator, answering t7341's question 5):** Move them, renderer and all, into one test-only module outside track/ (for example sim/src/app_tables.rs, cfg(test)): they check a file the app reads, not a track rule, so no Check cell should name them and no gate is overridden. The gate then asks each test for the other thing it accepts, a comment above it naming the docs heading it follows: use the section that says the app's track kinds come from TRACK_SPECS (docs/track-and-service.md 6.1, or the heading in docs/code-map.md where you describe the generated file), word for word. The module reads TRACK_SPECS through what params.rs already exposes; add no test-only renderer to params.rs. Leave purpose.rs as it is. If the docs have no fitting sentence yet, add one line there, since the generated file needs describing anyway. Question: "T-7341 gates.mjs requires naming write_track_specs and track_specs_file_is_current in docs/track-rules.md. R109 and R10 already have five tests, both tests are generation checks and plan says zero rules changed. I recommend moving just the generation tests to a test module outside track/ (sim/src/lib.rs) calling a cfg(test) params.rs renderer, unless you prefer a specific Check cell or orchestrator gate override. Which approach?"

**Call made mid-build, 12-21 08:37 (orchestrator, answering t7341's question 6):** Yes. Your arithmetic holds: (374.24 - 190) / (292.36 - 190) = 1.800. Set scene B at level +1, so no road is crossed at ground and the 1.8 assertion compares track alone; the assertion and its tolerance stay. Same for t3166's tram ghost only if it fails for the same reason, with the same arithmetic shown. In the report, say in one line that the 190M of road crossings at ground is the same for double and four tracks and comes from the simulation as on master, not from this change (read the simulation's crossing price to confirm it, no extra run). Question: "T-7341 stop rule: t3153 all pass (including track and tracks) except 1.8 times high speed double price. Level 0 quad 374.24360152648603 vs double 292.3575564036033. Both include $190M road crossings, without that exactly 1.8. No sim behavior changed. May I set up B at level +1 so the existing price assertion compares only track, unchanged? Would do same for the t3166 tram ghost only if needed."

**Call made mid-build, 12-21 08:46 (orchestrator, answering t7341's question 7):** Go on: these failures are master's, not yours. I ran master's own t3166-quad.mjs on master's sources just now: 19 failed, the same 18 in A, C and E with the same figures ([43.56417775873149,7,7], 43.564 against 42.518, the line planned to broken, C 4 pieces, E 7, undo and Construct), plus B's stale quad:true reading that you fixed. Log: artifacts/trainworld/scratch/orchestrator/t3166-on-master.log. Edit no assertion there; say in your report that t3166 fails 18 on master too, with that log. Finish the remaining six checks. If another fails, run nothing twice: compare what it asserts with your diff, and ask me only if your change could cause it, naming the assertion and its figures. I will run master's side. Question: "T-7341 stop rule: t3166-quad failed 18 assertions in A/C/E. B tram ghost and price passed. A expects Add a track on one segment, got [43.56417775873149,7,7], price expected 42.51783872709689, planned line became broken. C got 4 pieces and E 7 with undo and construct assertions failing. Looks like station/crossover expectations on master. No sim logic changes. I recommend stop as brief directs unless you have master failures to compare and want me to finish remaining six checks. No assertion edits."

**Call made mid-build, 12-21 08:51 (orchestrator, answering t7341's question 8):** Yes, rerun t1898 once. 'Run nothing twice' was about assertions that fail for an unknown reason. A rerun after fixing a mistake in your own check edit is always fine, for this and the remaining checks, without asking. If it then fails on an assertion, compare it with your diff as before. Question: "T-7341 t1898 passed through Regular puts it back, then my import of TRACK_SPECS in the wrong page.evaluate caused a ReferenceError at the two routes. I moved the import into the right closure. OK to rerun this one after my fix, despite run nothing twice? I would rerun once."

**Call made mid-build, 12-21 09:05 (orchestrator, answering t7341's question 10):** Compared: master fails all four checks the same way, so none is yours. On master's sources just now: t3137-single-join fails the same 20 (null joins, D-upper join 1 drawn 2.002 crosses false, E way 0, and F), t2232 9 (Behind slower trains undefined, no passing tracks at the five stations, then a timeout), t3007 its first stop count then a timeout, t2233 stops on STEP_KM is not defined. Yes: migrate F's setup in t3137-single-join and the one request in t3137-way-switch.mjs:36 to the join form the simulation takes now, keeping the join each one means; touch no assertion and nothing else in either. No more runs of these five. Say in your report that they fail the same on master (logs artifacts/trainworld/scratch/orchestrator/t3137-single-join-on-master.log and the three beside it); repairing or deleting them is a separate task I am filing. Then finish: gates, notes, report. Question: "T-7341 follow-up: grep for join: [ found a sibling route request in checks/t3137-way-switch.mjs:36 outside the nine. Its join is also now refused by validation. I would migrate that one request alongside t3137-single-join, leaving expectations alone. OK to include that sibling? No additional runs unless asked."

**Call made mid-build, 12-21 09:18 (orchestrator, to t7341):** Neon's review: artifacts/trainworld/review/t7341-neon-review.md, one finding to fix (1: old busway settings leave Snap to streets off when switching to Tram). Check it against the code, fix it if real, nothing else. The missing master comparison is done: t3162-branch-hit fails the same 29 on master and t3078 the same tram length check (logs *-on-master.log in artifacts/trainworld/scratch/orchestrator/). Repairing or deleting the outdated checks is T-7346, so they are not part of this task's Goal: say so and end with Fate: done if the fix passes typecheck and gates. No browser checks.

Written 12-21 against master 85af5ee8a; revised the same day at af2e716c2 with the plan check (notes/T-4486-check.md and its three reads). By reading; nothing was run. In prose and tables, paths are under `trainworld/app/src/` unless they start with `sim/`, `docs/` or `checks/`. "The switch" is defined under "Hidden until the chain ends".

**The ids:** landing A is T-7341. T-4486 is landing B; ARCHIVE.md has it as "closed without code: folded into T-4335 as stage M4" (T-4487 to T-4490 too), so reopen it or land it under T-4335.

**Differs from the task text, plainly:**
- **Split in two landings.** The app takes "any track kind number" to mean tram in about 20 places. Landing A gives it one table, read from the simulation, and changes those places once. Landing B is then mostly rows and texts.
- **Levels below ground are left out, not greyed.** The design greyed them with a hover; her 12-20 answer is "should not be offered in the UI".
- **No text for monorail below ground.** No tool can ask for it once the levels are not offered (T-4335's plan listed one).
- **The rule is R109, not R108** (R108 became the curve rule).
- **The mode gear is hidden from everyone today** (`SHOW_MODES_GEAR` false since 12-02; T-6597 brings it back), and while it is hidden `modeShown` answers yes for every mode. A monorail row "unticked at first" would show to all players. The switch below hides it, never the gear's default.

## Goals and track rules
- Track 4 (what may refuse a drawn track) gets truer: today train track drawn onto a busway snaps to it and is refused, a reason not in the list. After A it passes across. Track 5 ("starts and ends on the track you actually clicked") holds for every kind that can join; a click on track of a kind that can't join is a point on open ground there.
- Track rules: adds 0, removes 0. R109 (joins) and R10 (flat crossings) already say it.

## Simplest model and invariant
- **Invariant: the app asks one table what a track is.** `TRACK_SPECS`, written from the simulation's, says what differs between kinds; `TRACK_TYPES` says what the track bar offers for each type; no other file tests a kind number except to ask "is this a busway" where a busway is truly drawn or picked as a road.
- **Why nothing simpler works:** adding a sixth entry to each list leaves "kind means tram" as the default in every place missed (four readers of the code each found places the others missed). Asking the simulation at run time doesn't work: the page needs the table before any WASM loads. A file written by a Rust test is what `game/purposeTable.ts` already does, and its test fails when the file is stale.

## Landing A, T-7341: "The app's track kinds come from the simulation"
- **sim/src/track/params.rs tests:** `write_track_specs` (ignored; writes `game/trackSpecs.ts`) and `track_specs_file_is_current`, copies of the pair in sim/src/demand/purpose.rs. Per kind: number, name, family, join group, lowest level, top speed, smallest curve, price scale, price by level, terrain, water, upkeep, platform range, quote rows. Also the base price, single-track share and station price constants that `ui/trackPrice.ts` keeps by hand; its comment says cargo tests check them, and no such test exists.
- **High-speed's 1.5 is written once, as the price scale.** The simulation holds 1.5 inside high speed's levels, terrain and water. The file gives level price, terrain and water **divided by the kind's price scale**, and the scale beside them. Every reader that wants the full price multiplies by it once: the track bar (`trackMult`), and the price row's hover (`rowTip`, whose "high-speed track" line becomes the scale of any kind whose scale isn't 1).
  - Today's placing tag is right, not a bug. Its "3.50x" is already divided by the scale (`preview_out`, `price_scale`), so for high speed on a mountain at ground it reads 3.50x with "+3.0" beside it, and water "+2.5"; the charge is 1.5 times that, 5.25. Writing the simulation's raw numbers would show "+4.5" and "+3.75" beside the same 3.50x, and count 1.5 twice in the price row's hover.
- **Upkeep once too:** `edgeUpkeepAt` takes the factor of any kind from the table and stops reading `upkeepHsr`; `upkeepMult` passes the kind to it and drops its own factor. Reading the table on top of the high-speed flag would give 2.25.
- **game/trackKinds.ts:** keeps the level maths; its hand table goes. Adds `kindOf(edge or node)` (high speed is a flag beside the number), `specOf`, `joins(a, b)` by join group, and `TRACK_TYPES`: per track type its kind, look (rail, high speed, tram), the snaps it offers (rail, tram, none), the real network it follows, and "plain" for busway (always double, no ramp switch, no target speed).
- **game/ui.ts:** `trackType` becomes the one stored signal. `highSpeed`, `tramTrack` and `buswayTrack` become read-only answers from it, or go where a caller really asks for a `TRACK_TYPES` field. `setTrackType` restores level, speed, snaps and count by the row, not by pairs of types. Saved as `build.type`. **One `savedType`, read before anything else, takes `build.type` or, once, the old `hsr`/`tram`/`busway`;** all five starting values that read those fields today use it (`buildLevel`, `snapStreets`, `defaultDesign`, `quadTrack`, `singleTrack`). The old fields are no longer written.
- **Edits to the worker:** `RouteAsk` and a free `StationAt` carry `track` (the kind number, 0 to 5; none is regular) in place of `hsr`, `tram`, `busway` and `street`. It can't be called `kind`: the preview message and `StationAt` already use that word for their own type. `routeArgs`, `addStation`, the station preview and `routeKey` read it. (`routeKey` leaves busway out today, so a busway and a tram route with the same points share a key.) `edgePis` and node drags keep `hsr`.
- **An unknown field is refused.** `routeArgs` and the free-station path throw, naming the field, on any key outside a list the typecheck keeps equal to the type's. Without it a check still sending `hsr: true` would quietly lay regular track.
- **map/trackSnap.ts, four places:** the node loop, the loose double end loop (single track, zoomed in), the piece loop and `danglingEndSnap` pass over track the type picked can't join; the station tool takes pieces by the station kind's family. `tramEdgeSet` and `buswayEdgeSet` become one set by family. Snap beside keeps offering any track: it places track alongside and joins nothing.
- **Every "kind means tram" reader** (table below) asks `specOf`. A station or its box is a tram stop's only when its family is tram (or it is a BRT station).
- **workers/clockSnapshot.ts:** the station row gains `kind` (as the node view has), so panels and layouts ask the table; `tram` stays for its many readers. Its `lines` part already passes the simulation's own `tram` answer, which is false for monorail and right; the line's car kind is M5's.
- **`crossingCheapest`** (the road crossings chip's shade) uses the kind's terrain share. Today it uses the +1 level's price as a stand-in: 0.6 for trams, where the simulation charges 0.25.

## Landing B, T-4486: "Monorail in the track and station tools" (after A)
- **Track bar:** a `monorail` row in `TRACK_TYPES` (kind 5, train look, rail snaps, target speed 80, no real network until M6) and in `trackTypeIcons`. It offers single, double and More, the ramp switch, Advanced, Snap to roads and Snap beside; Snap to real world network is not shown for it yet.
- **Levels:** `offeredLevel` also keeps to the picked type's lowest level, and the effect that calls it follows the type, so -2 becomes ground when Monorail is picked and comes back with another type (as leaving Tram does). `LevelButtons` and its Any level stepper take a lowest level and leave out what is under it. main.ts's level keys do nothing for a level not offered. `crossingCheapest` never names a tunnel for a kind that can't go below ground.
- **Select bar:** its type buttons are the types that pass `trackTypeShown` **and** are in the join group that can be retyped (regular, high speed, tram), so Monorail is never there, switch or not. Without this, `trackTypeIcons`' new row would show a Monorail button to every player, and clicking it would make tram track. `RebuildKind`, `kindPicked` and `rebuild.ts` `KIND` keep to those three types, so a fourth fails the typecheck. `pickedState` gains the highest lowest level among the picked pieces, given to the bar's level buttons and the level keys. Monorail counts as neither rail nor tram there, so the type row doesn't show for monorail alone; in a mixed pick the simulation leaves monorail as it is and the notice says why.
- **Station bar:** `StationKind` gains `monorail`, with its own remembered length (40 to 120 m, starts at 80). `platFor`, the bar's stepper, the station panel's length stepper and the line panel's cars stepper take their range from the station's track kind; `TRAM_PLATFORM`'s range goes. On open ground it lays monorail track at the drawing level, or ground if that is lower.
- **Auto:** the probe sees only track whose station kind is shown (a set of families in place of the yes/no `autoProbe`), so with the switch off, monorail under the pointer is no kind at all, never a train station. The kind comes from the family under the pointer; train still wins where it overlaps other track. A snap is reused only when every candidate is of the picked kind's family.
- **Line panel:** the Normal / High speed choice is hidden for a line stopping on monorail. Otherwise a click is refused with "Trains per hour cannot be negative."
- **Track panel and hovers:** monorail's name and "monorail track"; the track count icon takes its colour.
- **Icon and colour:** both bars need them to be usable, so B adds a first icon and one `MODE_ICON_COLOURS` entry. The final pair is M5's, shown to her there.

## Hidden until the chain ends: one switch
- `MONORAIL_ON` in `game/modes.ts`: true only when `localExtras()` is (a dev server, or port 8800 without `?published=1`) and either the address has `monorail=1` or Vite was started with `VITE_MONORAIL=1`. The second is for the checks, which build their own addresses. `trackTypeShown` and `stationKindShown` ask it; nothing else does.
- **Anita:** http://localhost:8800/trainworld/?monorail=1. **An agent:** the same, or the variable, on its own Vite. `checks/lib/actions.mjs` `TRACK_TYPES` and `STATION_KINDS` gain Monorail, so `act.tool` can pick it.
- Without the switch, a browser that had Monorail picked, or a copied monorail station's layout, falls back to Regular and Train station (the effect in modes.ts).
- A save, shared link, pasted copy or copied line with monorail opens without the switch and offers no monorail tool; its panels name it.
- The turn-on landing deletes the switch and the variable.

## This landing and M5
- **B:** the type and station kind, levels, lengths, snapping, refusals, price rows, panel names, a first icon and colour.
- **M5:** monorail as a mode: its `MODES` row and map-filter bit, Lines tab type, diagram button, mode bars, Money tab fleet rows, default headways, the gear box, final icon and colour.
- **Until M5** a monorail line reads as a train line in every list, and the Money tab and the "cars bought" hover use train cars' price (US$2.5M, not 3M). What is charged is right. **Until M6** its track is drawn as train track.

## What the player will see
**A:** train or tram track drawn over a busway, or a busway over them, no longer snaps and gets refused: it passes across. For trams on hills, the road crossings chip on the placing tag can change shade (it could say a tunnel was cheapest where a viaduct is). No price or figure changes. **B:** nothing, in any published game. With the switch: a Monorail type in the track bar and a Monorail station kind in the station bar, levels from ground up, prices from US$45M a km at ground, curves to 30 m. Monorail joins only monorail and crosses other track flat, or ramps over it with the ramp switch on.

## Not asked for
- Nothing visible is added beyond the design. Idea for M6: monorail could start with Snap to roads on, since real ones mostly run above avenues. Off, as for train track, unless she likes it.

## Texts (B; old -> new; all shown only with the switch)
| Key | Where | Old -> new |
|---|---|---|
| `toolBar.monorail` | track type button | new -> "Monorail" |
| `toolBar.kindMonorail` | station kind button | new -> "Monorail station" |
| `toolBar.priceTipMonorail` | hover on the price | new -> "{level}, monorail track" |
| `blueprint.lengthLevelMonorail` | price row | new -> "{distance} monorail track, {level}" |
| `trackInspector.nameMonorail` | track panel's title | new -> "Monorail track" |
| `trackInspector.kindMonorail` | under the title | new -> "monorail track" |
| `issues.monorailJoin` (`JoinsOwnOnly:Monorail`) | refusal | new -> "Monorail track can only join other monorail track." |
| `issues.monorailTrack` (`KeepsKind:Monorail`) | why a picked piece stayed | new -> "Monorail track can't become another type." |

Reused: "Platforms are {min} to {max} long." with 40 and 120 m. Each new key gets its context.json note; translations wait for the text pass. A has no new text and one changelog item (area build, `--fix`): "drawing track over a busway no longer tries to join it". B has none.

## Readers, from searches on 12-21
The last search, over all of app/src, was for `!!x.kind`, `x.kind ||`, `x.kind ?`, `x.kind &&`, `!x.kind`, `kind >= 1 or 2`, `[2, 3]` and `kind === 2 or 3`; other hits are other things' kinds (quote rows, stops, markers).
**Treat any kind number as tram; ask `specOf` (A):** game/pieceAhead.ts:29, :34, :111; game/regionRules.ts:170; game/blueprintPick.ts:462, :546; map/edgeEdit.ts:57; map/lineAhead.ts:150; map/networkEdges.ts:596, :652; map/networkLines.ts:1047; map/networkStations.ts:512, :528, :725; map/stationTool.ts:719; map/trackHover.ts:260, :277; map/trackStrokes.ts:392; map/visibility.ts:86; ui/inspector/PieceLimit.tsx:18; ui/inspector/TrackInspector.tsx:45, :51, :54.
**Name tram's numbers; right, but move to the family (A):** map/capacityMarkers.ts:162, :289; map/trackSnap.ts:486, :491, :500; workers/clockSnapshot.ts:436.
**Right as they are, "not plain rail":** blueprintPick.ts:470; PieceLimit.tsx:70; workers/stateRowsParts.ts:537, :558; map/movePlan.ts:278; clockSnapshot.ts:217, :444 (they pass the number on). clockDemand.ts:431 asks for street tram.
**Right as they are, "a busway is a road":** lineActions.ts:122; stretchMoney.ts:228; buswayLines.ts:19; directionClicks.ts:21; lineTool.ts:133; networkEdges.ts:187, :587-610; networkMarks.ts:166, :369; pick.ts:604; clockPatch.ts:88; PlatformPicture.tsx:281; TrackPicture.tsx:77.
**`TRACK_SPECS` (A):** game/issues.ts:22; pieceAhead.ts:34; regionRules.ts:170; ui.ts:580-581, :711-724; map/toolMarks.ts:357; map/trackTagRows.ts:183-190; ui/Blueprint.tsx:92, :102, :110; LineInspector.tsx:532; PieceLimit.tsx:18; ui/trackPrice.ts:26, :39-41.
**The three flags, owner `ui.ts trackType` (A):** game/buildMode.ts:12; issues.ts:15-17; main.ts:648-649; map/blueprintBox.ts:502; map/edgeEdit.ts:176; map/nodeDrag.ts:205; map/toolMarks.ts:357; map/tools.ts:270, :301-302, :410, :418; map/trackDraw.ts:281, :312-313, :323, :373-374, :435, :526, :665; map/trackTagRows.ts:308; workers/clockClient.ts:1568-1577; ui.ts:536, :568, :581, :608-637, :731-733, :783.
**`RouteAsk` and `StationAt` (A):** workers/clock.worker.ts:495, :864, :1126; clockEdits.ts:202, :257, :806-822; map/stationFree.ts:108; map/ghostLocal.ts:96, :134, :178.
**Checks that send or read the old fields (A):** t1898:197, :202; t2232:57, :61; t2233:55, :58, :67; t3007:29, :32; t3078:40, :42; t3137:79; t3153:46, :115; t3162:44; t3166:98, :125-127, :190.
**Station kinds (B):** game/modes.ts:132, :146; ui.ts:504-507, :532; ui/ToolBar.tsx:266-275, :295; map/stationAuto.ts:16-34, :54; map/stationFree.ts:79-80, :97; map/stationTool.ts:502, :541, :579, :802, :822; map/toolMarks.ts:253, :381-382; map/tools.ts:231, :444, :449, :581, :641; game/stationLayout.ts:15-17; issues.ts:42; StationInspector.tsx:491; LineInspector.tsx:409, :508; checks/lib/actions.mjs:35, :39.
**Track types and levels (B):** ui/Blueprint.tsx:275-276, :302, :333; blueprintPick.ts:545; rebuild.ts:52, :61, :107; ui.ts:536-546; ui/widgets.tsx:304-378, :479-484; ToolBar.tsx:192, :203, :213-232, :248; main.ts:830-834, :881-882; trackTagRows.ts:183.

## Deletes
- A: trackKinds.ts's hand table; the three stored track flags in ui.ts and their saved fields; `RouteAsk.hsr/tram/busway/street`, `StationAt.hsr/tram`; `tramEdgeSet`, `buswayEdgeSet`; `edgeFamily` in trackHover.ts; Blueprint.tsx's row numbers and its "6 or more is single" test; the hand constants in trackPrice.ts.
- B: `TRAM_PLATFORM`'s range (its starting length stays); `stationOnTram` where a platform range or family is what is asked.
- Later: `MONORAIL_ON`, by the turn-on landing.

## Edit time and derived state
Edit time ok: the snap filter reads one field per nearby piece, as today's tram set does; no new pass over the world. Derived state: none. `trackSpecs.ts` is a written copy that its test keeps in step.

## Production files
**A (T-7341)**
- trainworld/sim/src/track/params.rs#kind_tests
- trainworld/app/src/game/trackSpecs.ts#*
- trainworld/app/src/game/trackKinds.ts#*
- trainworld/app/src/game/ui.ts#trackType#setTrackType#highSpeed#tramTrack#buswayTrack#buildLevel#snapStreets#defaultDesign#quadTrack#singleTrack#snapMode#besideOn#load
- trainworld/app/src/game/buildMode.ts#buildMode
- trainworld/app/src/game/issues.ts#TEXT
- trainworld/app/src/game/pieceAhead.ts#kindOf#keptLimit#pieceGuess
- trainworld/app/src/game/regionRules.ts#edgeUpkeepAt
- trainworld/app/src/game/blueprintPick.ts#pickedState#kindPicked
- trainworld/app/src/game/types.ts#StationInput
- trainworld/app/src/map/trackSnap.ts#snap#danglingEndSnap#tramEdgeSet#buswayEdgeSet#tramSpot
- trainworld/app/src/map/tools.ts#freeClick#streetSwitch
- trainworld/app/src/map/trackDraw.ts#routeReq#streetReq#realReq#tangentSpec
- trainworld/app/src/map/ghostLocal.ts#TangentSpec
- trainworld/app/src/map/stationFree.ts#piece
- trainworld/app/src/map/stationTool.ts#*
- trainworld/app/src/map/edgeEdit.ts#edgePreviewStrokes
- trainworld/app/src/map/toolMarks.ts#*
- trainworld/app/src/map/networkEdges.ts#*
- trainworld/app/src/map/networkLines.ts#tramEdge
- trainworld/app/src/map/networkStations.ts#*
- trainworld/app/src/map/trackStrokes.ts#*
- trainworld/app/src/map/lineAhead.ts#*
- trainworld/app/src/map/visibility.ts#edgeMode
- trainworld/app/src/map/trackHover.ts#edgeFamily#countIcon
- trainworld/app/src/map/trackTagRows.ts#crossingCheapest#placementTag
- trainworld/app/src/map/capacityMarkers.ts#*
- trainworld/app/src/workers/protocolEdits.ts#RouteAsk#StationAt
- trainworld/app/src/workers/clockEdits.ts#routeArgs#apply
- trainworld/app/src/workers/clock.worker.ts#routeKey
- trainworld/app/src/workers/clockSnapshot.ts#*
- trainworld/app/src/ui/trackPrice.ts#trackMult#upkeepMult
- trainworld/app/src/ui/Blueprint.tsx#rowName#rowTip
- trainworld/app/src/ui/ToolBar.tsx#TrackBar
- trainworld/app/src/ui/inspector/PieceLimit.tsx#kindTop
- trainworld/app/src/ui/inspector/TrackInspector.tsx#TrackInspector
- trainworld/checks/t1898-select.mjs, trainworld/checks/t2232-passing-panels.mjs, trainworld/checks/t2233-passing-map.mjs, trainworld/checks/t3007-passed-shared.mjs, trainworld/checks/t3078-hsr-platform.mjs, trainworld/checks/t3137-single-join.mjs, trainworld/checks/t3153-trackmode.mjs, trainworld/checks/t3162-branch-hit.mjs, trainworld/checks/t3166-quad.mjs
- trainworld/docs/ui-building.md

**B (T-4486)**
- trainworld/app/src/game/modes.ts#MONORAIL_ON#trackTypeShown#stationKindShown#STATION_KIND_MODE
- trainworld/app/src/game/trackKinds.ts#TRACK_TYPES
- trainworld/app/src/game/palette.ts#MODE_ICON_COLOURS#TRACK_TYPE_COLOURS
- trainworld/app/src/game/ui.ts#StationKind#TrackType#offeredLevel#setTrackType#buildTramPlatform
- trainworld/app/src/game/blueprintPick.ts#pickedState#kindPicked
- trainworld/app/src/game/rebuild.ts#RebuildKind#tramOffered
- trainworld/app/src/game/stationLayout.ts#*
- trainworld/app/src/game/issues.ts#TEXT
- trainworld/app/src/map/stationAuto.ts#kindAt#autoPick
- trainworld/app/src/map/trackSnap.ts#snap#danglingEndSnap
- trainworld/app/src/map/stationFree.ts#platform#piece
- trainworld/app/src/map/stationTool.ts#*
- trainworld/app/src/map/toolMarks.ts#KIND_ICON#KIND_COLOUR
- trainworld/app/src/map/tools.ts#platFor#autoProbe#tapNow
- trainworld/app/src/map/trackTagRows.ts#crossingCheapest
- trainworld/app/src/map/icons.tsx#Icon
- trainworld/app/src/main.ts#*
- trainworld/app/src/ui/widgets.tsx#LevelButtons#LevelStepper#trackTypeIcons
- trainworld/app/src/ui/ToolBar.tsx#TrackBar#StationBar
- trainworld/app/src/ui/Blueprint.tsx#*
- trainworld/app/src/ui/inspector/TrackInspector.tsx#TrackInspector
- trainworld/app/src/ui/inspector/StationInspector.tsx#*
- trainworld/app/src/ui/inspector/LineInspector.tsx#*
- trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json
- trainworld/checks/lib/actions.mjs, trainworld/docs/ui-building.md

## Done command and tests
- Both: `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change refactor` (A) or `feature` (B). Both also `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`. Budget row "App logic": one game run each, plus the checks named here.
- **A:** `track_specs_file_is_current` passes, and the old hand table's figures equal the written ones times the price scale (compare once in the scratchpad). The nine checks in the file list give master's result in the same run. A route request with a field `hsr` is refused by name. The game run draws one piece of each type by the bar: price, kind and speed match master's; high speed over hills and water shows the same tag and price-row hover as master. Then train track across a busway makes a crossing, also with single track zoomed in by the busway's loose end. A browser with old settings (tram, busway, high speed, each once) opens on the same type, level, count and speed.
- **B, new:** the game run on a new NYC game with the switch: monorail at +1 and at ground, a branch joined to it, a flat crossing with train track, one ramped over, a station placed on it, by Auto and on open ground, and a line between two; no level under ground in the bar, by the keys or for a pick; no Monorail button in the Select bar; stations drawn at train size. Then the same page without the switch: neither button, no Monorail in the Select bar, and Auto over the monorail track places nothing. One screenshot of both bars. In a cargo test (copy `t4484_monorail_ramps_over_rail_and_never_under`): monorail whose free end lies on train track is laid.
- **B, the existing checks once with the switch on:** t1811, t1898, t3153 and t3166 on a Vite started with `VITE_MONORAIL=1` give master's result. smoke.mjs runs on master, not in agent trees, and 5 of its 20 checks fail there today (T-7325): the orchestrator runs it at landing against a Vite with the variable, and the same checks may fail, no others.
- **Stop rule:** if monorail's free end on train track is refused, stop and report: it would be a refusal Track 4 doesn't list. If any other test's expected result would change, stop and ask.

## What must land first
- **T-7299 before B** (saves and crash recovery keep owned monorail trains). It edits clockEdits.ts and clock.worker.ts in other functions than A, so A and T-7299 can go in either order; the second rebases. T-7299 itself waits on T-7329.
- **T-7335 and T-7329:** no overlap (A's only sim edit is a test in params.rs). Tree t6366 has unlanded edits in ui.ts and en.json: rebase only.

## The rest of the chain
- **M5 (T-4487) stays**, about 75-90 min. It also sends each line's car kind in place of the tram flag, so fleet prices need no test per mode.
- **M6 (T-4488) stays**, about 75-90 min: the beam, the real monorail snap, train track no longer following real monorails.
- **M7 (T-4489) shrinks to "Turn monorail on"**, about 45 min: delete the switch, one full game run, wiki page, changelog. The docs go with each landing. It needs T-6597 (the Choose modes gear) landed first, or monorail has no box to be unticked in.
- **M8 (T-4490) stays last and holds nothing up**, 60-120 min: monorail can be released before the real-network starts are rebuilt.
- Order: A, B, M5, M6, turn on, M8. About 8.5 h.

## Estimate
- A: about 380 changed lines, half of them deletes, **90-105 min**. If it must fit 90, `RouteAsk`'s one field with its nine checks is the piece to land by itself. B: about 260 lines, **85-100 min** with the four checks. Similar landings: T-7202 (+264/-288), T-7310 (81 min of worker time). Gemini Neon for both.

VERDICT: simplest
edit time ok
derived state: none
visible: A, track passes across busways where it was refused, and a chip's shade for trams on hills; B, nothing without the switch
