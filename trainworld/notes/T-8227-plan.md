# T-8227 and T-8250: new stations and bus stops get names the player would choose

**Call made mid-build, 12-29 10:56 (orchestrator, to t8227):** The demandKept failure isn't yours: it passes here on master and in your tree, it only fails on a busy computer. Neon's review (artifacts/trainworld/review/t8227-T-8227-final-20261229105201953586-neon.md) has two mends, both right: 1. key namesOut by ticket, so two quick clicks with the same name don't erase each other. 2. one table test in the naming owner's test: the same name allowed within 150 m of the real station with a neighbour within 500 m nearest to it, and refused at 151 to 300 m, beyond 500 m, and when the neighbour's nearest real station is another. One small look: the heading reads 'New station names   Name after'; take out 'Name after', the rows say it already, and its string and translation context. New picture of the Defaults area. Typecheck, app tests, gates, i18n, then report with Fate: done if all is green.

**Call made mid-build, 12-29 11:22 (orchestrator, answering t8227's question 1):** The ledger is fine: I checked at 11:21, cores.py list answered in a second and there is no lock left behind. It was only busy with a long queue. Claim again the normal way; the queue is shorter now. Question: "Two cores.py claim 1 t8227 calls ended with cores.json.lock held for 45 s after a long queue. Both the game and my app tests need cores. Can you check and clear a stale shared lock if appropriate? I will leave the shared file alone and retry the normal claim once you confirm."

**Call made mid-build, 12-29 11:24 (orchestrator, answering t8227's question 2):** The hosted game gave up while waiting in a long queue for cores. Use a small probe of your own instead: lib/play.mjs openGame against the Vite on 6128 that is already up, cores claimed by the checks runner, the script in your scratch folder. One picture of the Defaults area is all it needs. If Vite on 6128 is down too, report with the picture named as missing and I have it taken here; don't hold the report for it. Question: "The hosted NYC game on :6128 shows failed in play.mjs status and reload answers no core from the ledger. Please restart the hosted game for t8227 so I can capture the required new Defaults screenshot. The brief prohibits starting it myself. I am separately queued for one core for the full app tests."

**Call made mid-build, 12-29 11:24 (orchestrator, to t8227):** Correction: a probe through openGame can't claim cores from inside your sandbox either (t8261 just hit that), so don't try it. Finish the app tests, then report with the picture of the Defaults area named as missing; a helper here takes it.

**Call made mid-build, 12-29 11:55 (orchestrator, answering t8227's question 3):** Report done now with both outcomes written out (the green full run, then demandKept 655 and 749 after a comment-only change); no further rerun. The landing runs the app tests again, and I file the test itself as a fault of its own. Question: "The full app suite passed including demandKept. After adding ONLY the docs pointer comment above my new table for gates, the final suite passed except demandKept line 655 and that file run alone then failed at 749, different assertions both after await settled(). All other gates green. May I treat this as the known busy-machine failure and report done with both outcomes, or would you prefer a further rerun here? I recommend done on the complete green run with identical code."

Orchestrator plan, 12-29. Read-only review of master. No files changed.

## Calls of 12-29 (orchestrator; they win over the text below)

Three landings, each its own run. Landing 1 below is split, so the part without a save change goes first:

1. **Now, T-8227 part 1, app only:** steps 1 to 3 and 5 for stations and ports: the Defaults area, the two rows Train and metro stations and Tram stops, one naming function, the 300 m, the same name for two stations at one real station (500 m, both nearest to it, also on another line). Trams start on Cross street, cable cars follow trains. Ferry ports keep today's order until part 2.
2. **T-8250 with the Bus stops row:** steps 4 and 6 (names kept in the save, the crossing street, bus stations and ports follow the Bus stops row). A save level, so it waits for the T-8179 stack. Before it starts, its worker settles the old-save conversion and the crossing test from our road data, and stops with a question if either isn't cheap.
3. **Landing 2, the list in the name field.** After 1.

**Part 1, settled after the check (notes/T-8227-check.md):**

- **Same name twice:** only when the new station is within 150 m of the real station itself, and your other station within 500 m is nearest to the same one. That keeps two stops in a row on one line from sharing a name, with no rule about lines. The 300 m reach is for a free name.
- Monorail, rubber-tired metro, maglev and cable cars follow Train and metro stations, 300 m too. Bus stations and ports keep today's order and 150 m until part 2.
- `nextSuggestion` (the cycle button, StationInspector.tsx) behaves as today until the list replaces it; `endsInStation` and `placeName` stay exported.
- `namesOut` keeps the position too, so two quick clicks see each other. `NAME_M` stays 150 for its other readers.
- The settings search aliases for shapes move to the Bullet shapes group.
- **Done when, part 1:** typecheck, app tests, gates, i18n, one game run (train at 250 m from a real station, a metro stop beside it with the same name, two quick clicks, a tram stop on a street, each choice in the settings, existing names untouched) and a picture of the Defaults area. Nothing from the Rust or bus rows below.

**Context.** [trainworld/TASKS.md:97-102], [trainworld/notes/T-8227.md:112-148], [artifacts/trainworld/review/station-names-design.md:44-96]. Anita's decisions on 12-29 supersede the recommendation against settings.

**Simplest model.** Choose a name once when placing a stop. Keep it with the stop. One function finds nearby names for every kind of stop, both when placing one and when the player asks for suggestions. Nothing recalculates a saved name.

VERDICT: simplest

**Why.** The bus panel currently deals out names in stop order and remembers them for the page [trainworld/app/src/ui/inspector/BusInspector.tsx:115-145]. The route already stores its ends and manually placed stops [trainworld/sim/src/track/bus.rs:244-251,314-325]. Give those records their names. No table matching names to stops after an edit.

**Landings.** Two independently playable changes. Land T-8250 with the first part of T-8227. Finish T-8227 with the second. Give each landing its own plan file because the launcher accepts one production block per plan [trainworld/tools/tasks.py:548-555].

# Landing 1. Settings and names that stay

**Rule.** A new stop takes the first available name from the source you picked for that kind of stop. It keeps that name until you rename it.

**Settings.** Rename Default bullet shapes to Defaults. Keep the shape pickers together under Bullet shapes. Put New station names above them, with the three choices below, Language and the existing complex checkbox. These are the player's settings across games, available before opening a save.

| Name after | Real station | Cross street | Neighborhood | Starts on |
|---|---|---|---|---|
| Train and metro stations | yes | yes | yes | Real station |
| Bus stops | yes | yes | yes | Cross street |
| Tram stops | yes | yes | yes | Cross street |

- **Trams.** I propose Cross street. Players use street names nearly four times as often for trams as for trains, and real station names much less often [trainworld/notes/T-8227.md:84,95-100]. Real station remains the second choice.
- **Cable cars.** Follow train and metro, as another station on its own track. **Ferry ports.** Follow bus stops for the preference, retaining today's exclusion of real stations from automatic port names. With no road to cross, use the nearest eligible named street. Both are proposals.
- Bus stations follow Bus stops. Read the actual station kind, including Auto, free placement and road stations. Waypoints have no station name, so need no change [trainworld/CLAUDE.md:95-99].
- Keep the existing language choices and complex binding. Changing a preference never renames existing stations. Preserve the separate, explicitly confirmed Rename all stations action [trainworld/app/src/ui/SettingsTab.tsx:368-392].

**Do.**

1. Store and validate three preferences alongside `stationNameLang` [trainworld/app/src/game/ui.ts:148,240,332]. Move the two existing controls from Localization and Game [trainworld/app/src/ui/SettingsTab.tsx:238-240,258-264,399-403]. Preserve their stored values.
2. Make [trainworld/app/src/map/stationNames.ts:295-320] the single owner. Move the preferred source to the front, then try the remaining sources in today's order, skipping the one already tried.
   - Real station → Cross street → Neighborhood → nearest listed place → town → place on the loaded map → Station N.
   - Neighborhood first means the small neighborhood comes first, then Real station and Cross street, before the broader place choices. Preserve shortening, language and existing place disambiguation.
3. Real station reaches 300 m for train and metro. Keep 150 m for the other eligible kinds. Use the nearest real station. Allow its name again beside another of the player's stations at that same real station, including on another line. Keep rejecting unrelated distant duplicates.
   - Compare the real station candidate at placement using its location and the existing station locations. No saved association or later synchronization. Remove both unconditional duplicate checks [trainworld/app/src/map/realStations.ts:224-229], [trainworld/app/src/map/stationNames.ts:304-305].
   - I propose the design's 500 m neighbor distance, with both stations nearest to the same real station. Drop the earlier 150 m reuse restriction and same-line restriction unless Anita wants them [trainworld/notes/T-8227.md:138-141].
4. For a street bus stop, use the road the route actually follows at the stop. Choose a named street crossing that road nearby. Exclude the road itself, including another piece of it, parallel roads and streets that merely pass nearby. An angle alone cannot establish a crossing [trainworld/app/src/map/stationNames.ts:235-273].
   - Use the route's local road segments [trainworld/app/src/workers/protocolState.ts:434-447] and loaded street geometry. If the road or crossing cannot be established, skip that choice. Keep today's track-direction rule for rail.
   - Below zoom 13, or without loaded street names, skip Cross street immediately. A bus stop then takes a real station if available, otherwise a neighborhood or the remaining place choices. Zooming in later never renames it [trainworld/app/src/map/stationNames.ts:20-25,258-261].
5. Use the same function for station clicks, speculative names, free placements and both port paths [trainworld/app/src/map/stationTool.ts:41-54,165-228,342-347], [trainworld/app/src/map/stationPort.ts:124], [trainworld/app/src/map/ferryDraw.ts:782]. Include kind and current preferences in speculative lookup validity.
6. **T-8250.** Give each saved street end and manually placed street stop its automatic name when created. Keep the existing scope of automatic names. Ordinary intermediate automatic stops stay grouped. A stop at a station uses that station's name.
   - Carry the name with the existing end or `HandStop` through redraw, insertion, removal, direction changes, switching spacing and undo [trainworld/sim/src/track/wasm/bus.rs:119-168,235-242,357-371,410-442]. A genuinely new end gets a new name.
   - Supply names with the creating edit, using the existing asynchronous placement pattern where needed. Never assign a delayed result by today's stop index. A save made immediately after placement must contain the name. No additional undo step.
   - Preserve explicitly named kept stops and their connections. A player's name wins. Never create a kept stop just to hold an automatic name, because that can change other lines' stops [trainworld/docs/track-and-service.md:3521-3535].
   - Add one save block for automatic end and manual stop names, following the existing route record encoding [trainworld/sim/src/track/save.rs:138-143,403], [trainworld/sim/src/track/save/blocks/mid.rs:258-302]. Add the save-level declaration as in [trainworld/sim/save-levels/T-8198.level:1-2].
   - Convert old saves once on opening. Preserve player names. For missing automatic names use the old place-only choices in route order once, then save the result. The old page's unsaved choices cannot always be recovered. Delete the old naming path.
   - Expose saved names through `ClockBus` and the existing stop-name reader. Remove `endNames`, `nameEnd` and `useEndNames` from both consumers [trainworld/app/src/ui/inspector/BusInspector.tsx:462-508], [trainworld/app/src/ui/inspector/CrowdingPanel.tsx:366-378,414,453]. Keep automatic names distinct from the custom-name flag [trainworld/app/src/game/stops.ts:53-78].

**Done when.** Typecheck, gates, Rust save round trip and one app-logic game run. Extend the existing bus save case [trainworld/sim/src/track/wasm/loop_tests.rs:403-433]. Cite [trainworld/docs/track-and-service.md:3432,3521-3535].
- On a current Hong Kong game, place two street ends and insert a manual stop between them. Save, reload, insert another, undo and redo. Every surviving stop keeps its name in the line, stop and crowding panels. Check an explicitly renamed stop and unchanged service.
- Check a crossing, a parallel road, a bend, zoomed-out placement, all three preferences, adjacent train and metro stations at one real station, and a distant duplicate. Changing settings leaves existing names alone.
- Master evidence is the recorded Kau Pui Lung → Ma Tau Wai failure [trainworld/TASKS.md:101]. I haven't reproduced it. If it doesn't reproduce in 2 runs, stop and report the shape you need.
- Old saves test conversion only. Use the existing save checks [trainworld/checks/INDEX.md:30-31,73]. No benchmark or new standing check.

## Production files
- `trainworld/app/src/game/ui.ts`
- `trainworld/app/src/ui/SettingsTab.tsx`
- `trainworld/app/src/map/stationNames.ts`
- `trainworld/app/src/map/realStations.ts`
- `trainworld/app/src/map/stationTool.ts`
- `trainworld/app/src/map/stationPort.ts`
- `trainworld/app/src/map/ferryDraw.ts`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/app/src/ui/SettingsSearch.tsx`
- `trainworld/docs/ui-panels.md`
- `trainworld/docs/ui-inspectors.md`
- `trainworld/docs/track-and-service.md`



## Files of part 2, T-8250
- [trainworld/app/src/game/ui.ts] [trainworld/app/src/game/stops.ts] [trainworld/app/src/ui/SettingsTab.tsx]
- [trainworld/app/src/map/stationNames.ts] [trainworld/app/src/map/realStations.ts] [trainworld/app/src/map/stationTool.ts]
- [trainworld/app/src/map/stationPort.ts] [trainworld/app/src/map/ferryDraw.ts] [trainworld/app/src/map/busDraw.ts] [trainworld/app/src/map/busStops.ts]
- [trainworld/app/src/workers/protocolEdits.ts] [trainworld/app/src/workers/protocolState.ts] [trainworld/app/src/workers/clockEdits.ts] [trainworld/app/src/workers/clockDemand.ts] [trainworld/app/src/workers/clockSaveOpen.ts]
- [trainworld/app/src/ui/inspector/BusInspector.tsx] [trainworld/app/src/ui/inspector/CrowdingPanel.tsx]
- [trainworld/sim/src/track/bus.rs] [trainworld/sim/src/track/wasm/bus.rs] [trainworld/sim/src/track/save.rs] [trainworld/sim/src/track/save/blocks/mid.rs] [trainworld/sim/save-levels/T-8250.level]
- [trainworld/app/src/i18n/messages/en.json] [trainworld/app/src/i18n/context.json]
- [trainworld/docs/track-and-service.md] [trainworld/docs/ui-panels.md] [trainworld/docs/ui-inspectors.md]

# Landing 2. Pick a name in the name field

**Rule.** Open a station, port or bus stop's name field to pick a nearby name or type your own.

**Do.** Replace `nextSuggestion` and the cycle button with the same naming function's suggestions [trainworld/app/src/map/stationNames.ts:325-338], [trainworld/app/src/ui/inspector/StationInspector.tsx:268-280,326-337].
- Offer up to eight names, in preferred-source order within the existing design's allowance of two real stations within 1 km, two streets, two neighborhoods, one town and one of your stations within 500 m [trainworld/notes/T-8227.md:123-131]. Names in use are allowed. Remove identical choices. Show the source beside each.
- The longer distances apply only to the list. Include real stations for a deliberate port rename. Apply the bus crossing rule here too. No street rows without the loaded streets.
- Give `NameEdit` optional suggestions only for these callers [trainworld/app/src/ui/inspector/NameEdit.tsx:14-35,63-105], [trainworld/app/src/ui/inspector/BusStopInspector.tsx:64-80]. Fetch once on opening. Ignore late answers after closing or changing selection.
- R, double click and the pencil open the field. Up and Down select, Enter commits, Escape cancels, a tap picks. Preserve typing, composition, clearing a bus name, and the existing rename target for a complex. A pick counts as a player's rename. No bulk rename, filter or language-rule change.

**Done when.** Typecheck, gates, one game run covering all three callers, keyboard and touch, no suggestions, missing streets and a name already in use. A narrow-panel picture shows the field and readable choices. No unrelated name field changes.

## Files of the list
- [trainworld/app/src/map/stationNames.ts] [trainworld/app/src/map/realStations.ts]
- [trainworld/app/src/ui/inspector/NameEdit.tsx] [trainworld/app/src/ui/inspector/StationInspector.tsx] [trainworld/app/src/ui/inspector/BusStopInspector.tsx] [trainworld/app/src/ui/style-inspector.css]
- [trainworld/app/src/i18n/messages/en.json] [trainworld/app/src/i18n/context.json]
- [trainworld/docs/track-and-service.md] [trainworld/docs/ui-inspectors.md]

## Player text for both landings

Exact existing English from [trainworld/app/src/i18n/messages/en.json:2297-2304,2357-2361,2414-2426,2534-2536]. Proposed keys for new strings. Review before release, without holding up building or landing [trainworld/CLAUDE.md:30-38], [trainworld/docs/text-style.md:9-37].

| Key | Where | Old | New | Why |
|---|---|---|---|---|
| settingsTab.lineShapes | Section | Default bullet shapes | Defaults | Anita |
| settingsTab.bulletShapes | Group | (new) | Bullet shapes | Keep shapes identifiable |
| settingsTab.stationNameLang | Group | New station names | New station names | Reused |
| settingsTab.language | Row | Language | Language | Reused |
| settingsTab.stationNameLangTip | Hover | Language for new station names. Auto uses your language where available. | Language for new station names. Auto uses your language where available. | Reused |
| settingsTab.stationNameAuto/English/Local | Choices | Auto / English / Local | Auto / English / Local | Reused |
| settingsTab.bindNew | Checkbox | Name new stations after their complex | Name new stations after their complex | Reused |
| settingsTab.nameAfter | Column | (new) | Name after | Design |
| settingsTab.nameRail | Row | (new) | Train and metro stations | Anita |
| settingsTab.nameBus | Row | (new) | Bus stops | Anita |
| settingsTab.nameTram | Row | (new) | Tram stops | Anita |
| settingsTab.realStation | Choice and list | (new) | Real station | Anita |
| settingsTab.crossStreet | Choice and list | (new) | Cross street | Anita |
| search.placeKind | Choice and list | Neighborhood / Village / Town / City | Neighborhood / Village / Town / City | Reuse applicable existing outputs |
| nameEdit.yourStation | List | (new) | Your station | Design |
| stationInspector.nextName | Button and hover | Next suggested name | (removed) | List replaces button |
| stationInspector.noName | Notice | No other name is suggested here. | (removed) | Empty list leaves typing available |
| T-8227 | Changelog, other | (new) | choose what new stations, bus stops and tram stops are named after | Setting |
| T-8250 | Changelog, other, fix | (new) | fixed bus stops changing names after loading a save or adding stops | Reported bug |
| T-8227 | Changelog, other | (new) | pick a nearby name when renaming a station, bus stop or ferry port | List |

## Plan check

edit time risk: Bound placement to the new records, loaded tiles and existing spatial searches. No per-stop world scan. Keep speculative lookup behind the existing idle gate. The old-save conversion needs a verified way to obtain place names without delaying the visible city.
derived state: none added. Suggestions are temporary. Automatic names are saved inputs. Existing kept-stop behavior is unchanged.
visible: as asked, with the tram, cable car, port and duplicate-distance proposals identified above.
limits: ok. No track refusal, pricing, speed or memory limit changes. No new switch starting off.
gaps: on the edge. I haven't verified the exact old-save conversion hook, whether loaded road geometry distinguishes every crossing, or the complete Rust caller list after changing the currently Copy `HandStop`. Resolve these before launch. The worker allowlist accepted typecheck, gates, WASM, Rust tests, play and i18n through its in-memory verdict function. No game or build checks ran.
goals: none further away in the proposed model. Neither task has a goal tag. Preserve Saves 1 and Performance 3 [trainworld/GOALS.md:43-50].
CHECK: PASS WITH FIXES
