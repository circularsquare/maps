> **Not to be built as written (orchestrator, 12-29).** With this rule a bus line whose stops are 300 m apart would list the same place name several times in a row, which is worse than names that change. A station gets its name once, when it is placed, and keeps it; a bus stop should do the same: named when it is placed or first shown, different from its neighbours, saved with the stop, kept when others come and go. That belongs with T-8227 (settings for station names), so the two are designed together after Anita's answers there.

# T-8250 plan — Bus stops keep their names after a save is loaded

One landing. Master `779a5e055`, 12-29. Read-only review. No game or tests run.

**Decision for Anita:** Two stops whose best place name is the same will have the same automatic name. This changes today's preference for different names. Existing automatic names can change once when opening an older game. Names players gave their stops stay as they are.

## Simplest model and invariant

**An unnamed street stop takes its name from its own place, independently of every other stop and station.**

- Keep today's preference for a small neighbourhood, then a nearby place, then a settlement, then the existing translated “End”.
- Allow the same answer twice. No direction, number, compass word or second-best place to distinguish neighbours.
- A name the player gave takes precedence, through the existing kept-stop model.
- The invariant assumes the same place data and naming language. Moving a stop can change its automatic name.
- A stop's position already exists. Saving the automatic answer as well would introduce another value to maintain when stops are replaced, moved or joined.
- Doing less and merely sorting the stops before naming them would still let an added stop take another's name.

Master's cause is visible in `trainworld/app/src/ui/inspector/BusInspector.tsx:115-145`. The first lookup at a rounded position wins for the page, and each lookup excludes earlier answers. The task's reproduction is `trainworld/TASKS.md:103-105`.

**On the edge:** The existing settlement lookup also depends on what has loaded. It requests lists within 6 km but searches loaded lists out to 20 km (`trainworld/app/src/game/placeList.ts:119-131,218-224`). A place-only rule needs a fixed set of candidate lists. I would address that within the lookup, without changing station naming.

## Fit with the other work

- **T-8198:** Two opposite-direction stops 20 m apart on Argyle Street can share a name. Each still has its own stop, direction and marker. A flip consumes no name. See `trainworld/notes/T-8198-plan.md:3,7-10` and `trainworld/notes/T-8198.md:5-14`. This work is still awaiting landing (`trainworld/TASKS.md:203-205`).
- **T-8227:** A future choice from a list can use the same saved-name path as typing. Keep real-station suggestions, settings and naming distances out of T-8250. Those questions are unanswered (`artifacts/trainworld/review/station-names-design.md:67-82,114-116`).
- **Waypoints:** Bus routes have no separately named waypoints. Train waypoints are unaffected (`trainworld/notes/T-8198-plan.md:22`).
- **Track rules:** R103 covers the saved game's continuity (`trainworld/docs/track-rules.md:174`). No track behaviour changes. **0 rows added, 0 removed, 0 rewritten.**
- **Goals:** None further away. No refusal, rollback, change to a player's route or change to save conversion. Track 4, 8 and 9 and Saves 1 remain intact (`trainworld/GOALS.md:8-34,48-50`).

## What the player will see

Adding a stop in the middle of a bus line and opening the saved game again leaves the other stops with the same names. Two stops near the same place can both use its name, including stops on opposite sides of a road. A name the player typed still wins. An older game's automatic names may settle on different places the first time it opens, because the old game never saved those names.

## Not asked for

These wait for Anita's answer under `trainworld/docs/orchestrator.md:141`.

- Should the stop's own panel and map hover use the line panel's automatic place name too?
- Should players be able to pick a nearby real station's name from the suggestions when renaming a bus stop?

Neither is in this landing.

## Changes

1. **`game/placeList.ts` — `around`, `placesNear`, `townsNear`, new `busPlacesNear`.**
   - Give the bus lookup one fixed collection of nearby lists, in catalogue order, through the existing cached place loader.
   - Use the existing search distances and ranking for neighbourhoods, nearby places and settlements. Load the lists the settlement search actually needs.
   - Share the distance and ranking work with the current functions. Keep their station callers' candidate selection unchanged.
   - Equal distances retain catalogue and source-list order, independent of which request finished first.
2. **`ui/inspector/BusInspector.tsx` — `nameEnd`.**
   - Read the bus candidates. Keep the existing station-word exclusion and neighbourhood preference.
   - Use the existing place-name selection with no excluded names. Never consult the line or another station.
3. **`BusInspector.tsx` — `endKey`, `endNames`, `useEndNames`.**
   - Keep the lookup cache as a performance aid. Identify an answer by the actual coordinates and naming-language inputs. Rounding must never give one stop another's answer.
   - Resolve each distinct position independently. Preserve the hook's index-to-name result for the current render and existing asynchronous redraw protection.
   - Keep the existing eligibility of ends and Manual street stops.
4. **`BusInspector.tsx` — `BusInspector`; `CrowdingPanel.tsx` — `CrowdingBody`.**
   - Remove both station-name exclusion sets and the hook argument. Preserve existing saved-name precedence, station rows, folded Auto rows and ferry behaviour.
   - Crowding continues to use automatic names only for ends. Its other unnamed stops retain their existing numbered labels.
5. **`docs/ui-inspectors.md` — “The bus line panel”, Stops.** State the place rule, shared names and precedence of names the player gives. The stop's own panel keeps its documented title.

## Readers, from a search

Paths below are relative to `trainworld/app/src/`. References are master search results.

| Thing and single owner | Readers |
|---|---|
| Automatic name cache and key — `BusInspector.tsx` | `ui/inspector/BusInspector.tsx:115-116,131,137-139,145` |
| `nameEnd` — `BusInspector.tsx` | `ui/inspector/BusInspector.tsx:121,138` |
| `useEndNames` — `BusInspector.tsx` | `ui/inspector/BusInspector.tsx:128,462`; `ui/inspector/CrowdingPanel.tsx:34,366-367` |
| Automatic answers in line rows — `BusInspector` | `ui/inspector/BusInspector.tsx:503-508,511-512,534,581,584,587,593,609,626-627` |
| Automatic answers in crowding — `CrowdingBody` | `ui/inspector/CrowdingPanel.tsx:414,420,453` |
| `around` — `placeList.ts` | `game/placeList.ts:119,138,220` |
| `placesNear`, `townsNear` — `placeList.ts` | `game/placeList.ts:136,218`; `map/stationNames.ts:10,298-299`; `ui/inspector/BusInspector.tsx:40,122` |
| `hoodsNear` — `placeList.ts` | `game/placeList.ts:202`; `map/stationNames.ts:10,305`; `ui/inspector/BusInspector.tsx:40,124` |
| Place spelling — `stationPlaceName` | `game/placeList.ts:90-106`; `map/stationNames.ts:10,340` |
| Place selection — `stationNames.ts` | `map/stationNames.ts:305,317,339-353`; `ui/inspector/BusInspector.tsx:41,124` |
| Station-word exclusion — `stationNames.ts` | `map/stationNames.ts:231,264,285,302`; `ui/inspector/BusInspector.tsx:41,123-124` |
| Saved overrides, unchanged — `stopsOf` | `game/stops.ts:86,114-143`; `game/world.ts:24`; `map/busLayer.ts:44,1415`; `ui/inspector/BusInspector.tsx:36,89,467-468,503,508`; `ui/inspector/CrowdingPanel.tsx:25,378,414` |

The unrelated `game/today.ts:204` `endNames` supplies schedule and line-list labels. Leave it alone.

## Deletes

- Delete the station exclusion sets, the accumulated taken-name set, its updates and the ordering dependency between lookups.
- Delete rounded coordinate identity for automatic names and the hook's station-set argument.
- Keep no old allocation path, compatibility switch or second naming rule.
- Old saves already hold player-given names as kept stops (`trainworld/SPEC.md:360-362`). Read those normally. Automatic answers were never serialized, so there is no old automatic-name field to convert or recover.
- No save version, Rust migration or follow-up deletion.

## Edit time and derived state

- Remove the whole-station-list work in both panels.
- No new whole-world scan inside the stop loop. Obtain the relevant zone lists once per uncached position, sharing the existing catalogue lookup and cached files. Do not add another catalogue pass for settlements.
- The wider settlement candidate coverage can fetch additional nearby lists on first use. Keep it lazy, off the edit and preview paths.
- No whole-save work per edit, preview or load. No fare, quote or construction changes.
- **Derived state:** Only the disposable automatic-name cache. Its inputs belong in its key. The rendered index map follows the current stops. No invalidation after insertion, removal, reversal or direction changes.

## Production files

- `trainworld/app/src/game/placeList.ts#around#placesNear#townsNear#busPlacesNear` — `busPlacesNear` new.
- `trainworld/app/src/ui/inspector/BusInspector.tsx#endNames#endKey#nameEnd#useEndNames#BusInspector`
- `trainworld/app/src/ui/inspector/CrowdingPanel.tsx#CrowdingBody`
- `trainworld/docs/ui-inspectors.md`

No new standing check or permanent test file. Use one scratch game probe. The regression concerns the interaction between page lifetime, the asynchronous lookup and saving, which the game run exercises directly.

## Done command, fixture and budget

**App logic.** Typecheck and one game run, no benchmarks, Rust tests or standing suite (`trainworld/CLAUDE.md:119,124-129`).

- `npm run check --prefix trainworld/app`
- Runner-hosted Hong Kong game. Refresh the tree's app with `node trainworld/checks/play.mjs reload`.
- `node trainworld/checks/play.mjs do --file artifacts/trainworld/scratch/t8250/names.js`
- Reload the game saved by that probe in the same hosted session and compare its rows after the names resolve.

**Fixture:** Copy T-8198's Argyle Street camera and Manual panel read from `artifacts/trainworld/scratch/t8198/pics2.js:4`, `artifacts/trainworld/scratch/t8198/e.js:2-6` and `artifacts/trainworld/scratch/t8198/route.js:1-8`. Use the player actions and settled reads in `trainworld/checks/play.mjs:25-52`. Build the line on the current build. If it doesn't reproduce in 2 runs, stop and report the shape you need.

**The run must show:**

1. Record automatic names by physical stop, insert a stop before an existing one, save and reopen in a fresh page. Every unchanged stop keeps its answer.
2. Two stops with the same best place both use it. If T-8198 has landed, use its opposite-direction pair and flip one.
3. A typed name survives insertion and reload. An end's name agrees in the line and crowding panels.
4. A nearby station taking the same name does not displace the bus stop's answer.

**Master result:** The reported game test changed Kau Pui Lung to Ma Tau Wai after reload (`trainworld/TASKS.md:104`). No existing standing game check is requested. I have not independently reproduced that result.

**Stop rule:** Fail the named reload comparison if any unchanged stop changes its resolved name. Report the coordinates and before/after names. Do not add a repair pass.

**Command verification:** The Gemini runner explicitly allows the typecheck and play commands (`trainworld/tools/gemini_agent.py:154-161,283`). I could not complete `worker_allowlist.py` verification because Python found no usable temporary directory in this read-only session. The exact scratch save/export procedure remains unverified.

**Changelog:** One fix, area `bug`, under `trainworld/docs/changelog-style.md:8-12` and `trainworld/tools/changelog.py:60`. “Fixed bus stops changing names after loading a save.” No new in-game strings.

## Estimate

**40–55 minutes, Gemini Neon, one landing.** T-5699/T-5700's bus-list and route fixes took about 25 minutes from launch to landing, 37 lines added and 31 removed (`trainworld/notes/launches.jsonl:332`, `trainworld/notes/landings.jsonl:188`, `trainworld/ARCHIVE.md:2473-2474`). Allow the additional time for the place-list boundary and actual reload comparison.

VERDICT: simplest
