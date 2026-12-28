# T-8164 plan: station length set on Auto holds for every kind

**Call made mid-build, 12-28 10:37 (orchestrator, answering t8164's question 1):** Neither: do the game run in one scratch script of your own (your scratch folder, .mjs) that starts a second Vite for your tree with startVite from trainworld/checks/lib.mjs on a free port, for example 6191, opens the game with openGame from trainworld/checks/lib/play.mjs as other builders do, places the two stations, reads 300 m and 80 m and the bar's 15 cars, and closes both at the end. Leave the one on 6189 alone. If a command is refused, don't look for another way: report with the test, typecheck and gates, and name the refused command. Question: "The pre-started Vite on :6189 is still serving the pre-edit src/game/ui.ts after play.mjs reload nyc (fetch /src/game/ui.ts with no-store lacks autoPlatform, and play.mjs says reload keeps the same Vite cache). Since play.mjs stop/start is disallowed for workers, how should I run the one game run against my edited app code? Options: (1) you restart :6189 and I rerun the probe, (2) I report with stationKinds.test.ts + typecheck + gates and leave the live game check for landing. I prefer (1) so I can verify the live game run directly."

**Call made mid-build, 12-28 10:47 (orchestrator, to t8164):** Opus's review: PASS (artifacts/trainworld/review/t8164-T-8164-code-written-opus.md). Two changes: finding 3's simpler version, which replaces the plan's point 6: Copy layout always picks the station's own kind in the bar and writes that kind's length, so it never changes Auto's number and trainworld/docs/ui-inspectors.md is true as it stands. And finding 1's test: a second load with autoPlatform 300, and one with a bad value. Then stationKinds.test.ts, typecheck, gates. No game run again. Fate: done.

**Checked 12-28 (notes/T-8164-check.md, simplest, pass with fixes). Settled:**
- Auto steps from the shortest to the longest of all kinds, whichever modes are ticked. A length none of the offered kinds can have goes down as the closest one, the same rule as a
  tram stop at 15; the bar isn't narrowed, so no saved length can fall out of its range.
- `boarding.ts` makes no import loop: `ui.ts` holds the length with `stepPlatform(track, length, 0)`, no second copy of the hold.
- The hover saying the length ("4 cars") stays out unless Anita says yes.

Her words (12-28): "whatever i set in auto mode just like applied to whatever im placing in auto mode. liek if i have it set to 15, it tries to place 15 car high speed or normal
train or maglev or tram. tram obviously maxes out at 4 so it would just place 4 car then cuz its closest it can get to 15. then like the mode specific numbers are saved and only
applied when uve selected a specific mode."

Written 12-28 against master aa17e40b2. Paths are from `trainworld/`. Nothing was run. App only, no sim change, one landing.

**Correction to the task text:** cars are not different lengths by kind. Every car is 20 m (`CAR_M`; `PLATFORM_STEP` in params.rs), so lengths stay stored in metres and 15 cars is 300 m for every kind.

## Model
**Invariant: the bar steps one stored length, the pick's own (Auto is a pick with its own), and everything placed reads that length held to the shortest and longest of the track under it.**
- `buildPlatforms` gets an `auto` entry beside the five kinds, saved as `autoPlatform`. Its range runs from the shortest to the longest of all kinds (1 to 20 cars), worked out from `STATION_TRACKS`.
- `stationPlatform` stays the signal the bar steps: `auto` on Auto, else the picked kind's.
- New computed `stationLength` (a number) is `stationPlatform` held to `stationTrack`'s `platform` range. It does nothing for a picked kind and needs no branch per kind.
- Nothing simpler works. Writing Auto's number into every kind would lose the kinds' own lengths, and without the hold the sim refuses a 15-car tram stop (`Issue::PlatformLength`, stations.rs:1079).
- Track rule rows: 0 added, 0 removed. Goals: none further away; no new refusal.

## Changes
1. `game/ui.ts`
   - `load`'s type gains `autoPlatform`. `buildPlatforms` gains `auto`, checked on load as the others are (in range, whole cars).
   - With no valid `autoPlatform` saved, Auto starts at the loaded train length. No `VERSION` bump.
   - The save effect writes `autoPlatform`.
   - `stationPlatform` picks the entry. New `stationLength`, and new computed `platformRange` (Auto's range, or the picked kind's track's) for the stepper.
   - The hold is written here: `boarding.ts` imports map code, so importing `stepPlatform` risks a loop.
2. `game/boarding.ts` `stepPlatform`: its first parameter needs only `platform`, so it takes Auto's range too.
3. `ui/ToolBar.tsx` `StationBar`: step within `platformRange`, not `stationTrack`.
4. `map/tools.ts`: `platFor` and the constructor's redraw effect read `stationLength`.
5. `map/stationFree.ts` `piece`: reads `stationLength`.
6. `game/stationLayout.ts` `copyStationLayout`: after setting the kind, write the length to `stationPlatform`'s signal, not `buildPlatforms[kind]`. The tool can stay on Auto there, and the copied length would otherwise be ignored.

## Readers (grep)
| Reader | After |
|---|---|
| ui/ToolBar.tsx:291, :313-316 (number shown, stepper) | `stationPlatform`, `platformRange` |
| map/tools.ts:222 (redraw), :450 `platFor` | `stationLength` |
| `platFor`: stationTool.ts:229 (click), :425 and :795 (ghost), :868 (hover check); tools.ts:844 (check key); trackSnap.ts:234 (order of overlapping tracks) | unchanged, through `platFor` |
| map/stationFree.ts:95 (open ground: ghost, price, click) | `stationLength` |
| game/stationLayout.ts:18 (Copy layout) | writes `stationPlatform` |
| game/ui.ts:841 (save), stationKinds.test.ts:20 | per kind, plus `auto` |
| `stepPlatform`: StationInspector.tsx:509, stationKinds.test.ts:24 | unchanged |

Owner of the placed length: `stationLength`. The hover on track shows no price today; the blueprint's price comes from the station as placed.

## Settled
- **Bar on Auto:** always Auto's own number, whatever the pointer is over. Today it changes with the pointer.
- **Is the shorter tram stop visible?** Only as the ghost's length, drawn to scale. No text says "4 cars" until the station's panel is opened.
- **Bus, BRT and ports:** untouched. Bus ghosts use `BRT_STATION_PLATFORM` (toolMarks.ts:282), and ports have no length.
- **Open ground:** Auto never starts a station there, so only picked kinds' lengths apply.
- **Blueprints:** stations already drawn keep their length; constructing doesn't read the bar.
- **Template and platform count:** one setting each for all kinds (`stationTemplate`, `stationTracks`), so they already hold on Auto.
- **Only Train left in Modes:** Auto falls back to Train station as now, with the train's own length.

## What the player will see
Set 15 cars on Auto and each station placed is 15 cars, or the nearest its kind allows: train, high speed and maglev 15, rubber-tired metro 10, monorail 6, tram 4. The bar keeps saying 15. Picking a kind brings back that kind's own length, and changing it there leaves Auto's alone. Auto starts at the player's train length. If Copy layout leaves the tool on Auto (it does today when Auto last found that kind), the copied length becomes Auto's.

## Not asked for (out of the build until she says yes)
- Should the hover say the length when it differs from the bar, such as "4 cars" over tram track?

## Deletes
- The direct `buildPlatforms[kind]` write in `copyStationLayout`, and both `stationPlatform.peek().peek()` reads. No old path stays.

## Edit time and derived state
No scan, cache or per-edit work added. `stationLength` and `platformRange` are computed signals; nothing to keep in sync.

## Production files
- `trainworld/app/src/game/ui.ts#load`
- `trainworld/app/src/game/ui.ts#buildPlatforms`
- `trainworld/app/src/game/ui.ts#stationPlatform`
- `trainworld/app/src/game/ui.ts#stationLength`
- `trainworld/app/src/game/ui.ts#platformRange`
- `trainworld/app/src/game/boarding.ts#stepPlatform`
- `trainworld/app/src/game/stationLayout.ts#copyStationLayout`
- `trainworld/app/src/ui/ToolBar.tsx#StationBar`
- `trainworld/app/src/map/tools.ts#platFor`
- `trainworld/app/src/map/tools.ts#constructor`
- `trainworld/app/src/map/stationFree.ts#piece`
- `trainworld/app/src/game/stationKinds.test.ts#*`
- `trainworld/docs/ui-building.md#*`

## Tests and done
- Extend `stationKinds.test.ts`; no new file. Change the fixture's train length to one in range and not the default (monorail's 200 still covers out of range). It must show:
  - with no saved Auto length, Auto starts at the train's;
  - at 300 m on Auto, `stationLength` over rail, tram, monorail, rubber-tired and maglev is 300, 80, 120, 200, 300, while `stationPlatform` stays 300;
  - at 20 m, each kind gives its shortest;
  - picking a kind gives its own length, unchanged by Auto's, and stepping it leaves Auto's alone;
  - the stored settings hold `autoPlatform` and the kinds' own lengths (catch `setItem`).
- Done command: `node trainworld/checks/ts-test.mjs trainworld/app/src/game/stationKinds.test.ts` (Gemini and Claude may both run it), then the typecheck.
- One game run (`play.mjs`, the App logic budget row): draw rail and tram track, `tool('station', { kind: 'auto', lengthSteps: 5 })` from a new browser's 10 cars, place one on each. The stations read 300 m and 80 m and the bar says 15 cars.
- Changelog, area `track`, not a fix: "station length set on Auto now goes for every kind of station, as close as each allows".

## Estimate
About 30 min: my guess from the size, as landings.jsonl records no durations. Builder: Gemini Neon.

VERDICT: simplest

### Critical Files for Implementation
- C:/Users/anita/projects/maps/trainworld/app/src/game/ui.ts
- C:/Users/anita/projects/maps/trainworld/app/src/ui/ToolBar.tsx
- C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts
- C:/Users/anita/projects/maps/trainworld/app/src/game/stationLayout.ts
- C:/Users/anita/projects/maps/trainworld/app/src/game/stationKinds.test.ts
