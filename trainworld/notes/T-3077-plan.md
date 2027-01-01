# T-3077 plan: trips between cities on the world map hover, before a solve

Written 2027-01-01 against master fed72bc15, by reading and by one 19 s script over files on disk (`artifacts/trainworld/scratch/plan3077/sums.py`, output `out.txt`). The game was not run. Lands after 0.6.

**Still missing, and wider than the task says.** The hover has two rows: trips within the city, and trips between it and other places (longer trips + commutes + everyday outings across the city's edge).

| City hovered | "between" row today | Where |
|---|---|---|
| No result yet (new-game map, a save whose trips are still being calculated) | left out | intercityView.ts:446-448 |
| Never opened, in a game that has a result | shown, but without most everyday outings: they are read only from open cities' files (sim build.rs:604-621). They are 40% of the row at the median city (14% at the 10th percentile, 71% at the 90th) | corridorFigures.ts:45-62 |
| Opened, with a result (solved now, or kept with the save: demandClientCache.ts:390-394) | shown with its mode bar. It lacks outings that start in a neighbour whose file isn't open: at most 19% of the row at the median city | same |
| Intercity trips switched off | left out | stays so |

The city panel's "To other places" has the same gap for a city never opened: with no stations it already works from the market rows (corridorFigures.ts:139-172), but everyday outings are 0 (CityInspector.tsx:70).

## Simplest model
**Invariant: a city nobody has opened shows the same trips to other places before and after a solve, in the hover and in the panel.** The registry stores two numbers per city, `interTrips: [longer trips + commutes, everyday outings]`, on the average day, with no rail. One app function picks: the first from the market's result once there is one, else stored; the second from the market's result for an opened city, else stored. One number isn't enough: the market already gives the first part for every city on the shown day, and only the second part is missing there.

## The data is already on disk, no solve needed
- **Longer trips and commutes:** `app/src/game/market-corridors.bin` (T-4199) holds each place's sums, the same bits the game uses after a solve. Times `longDay(AVERAGE_DAY)` (1.167) and `workDay(AVERAGE_DAY)` (0.801), which the panel already uses with no solve.
- **Everyday outings:** the `everyday_*` lists in `data/packs/*.market.json`, both legs times each purpose's average-day rate, counted at both ends, pairs within one place left out (as sim zone_legs.rs `each_everyday`).
- **Checked:** the file's commute legs are exactly twice the commuters in market-rows.json for all 4,881 places with over 100. All 4,950 cities get a figure above 0. The longer trips match a solve by reading only; `checks/t1148-market-rule.mjs` is the standing check of that rule and was not run. **Examples a day:** New York 3.72M, London 4.14M, Tokyo 2.69M, Paris 2.08M, Lisbon 507k. The region goals' trip counts don't help: they come from a game's own result.

## Changes
**Data tool and pipeline** (code here; world data's session runs it, after 0.6's release branch is made):
1. New `tools/inter_trips.mjs`: loads the app's own day rules through `loadApp` as `corridor_file.mjs` does (no second copy of the rates), adds up the two sources, prints `{id: [a, b]}` at 3 significant digits. It refuses if the place count differs, or if a place's commute legs aren't twice its commuters in market-rows.json (a stale corridor file).
2. `pipeline/zones.py`: `inter_trips(reg)` runs the tool and writes the field; `--inter` runs it alone. It covers the whole world each time (about 20 s), since a rebuilt city moves its neighbours' figures too.
3. `pipeline/world_run.py` `drives()`: run it after `@corridors` succeeds. `pipeline/light_pass.py` `trips()`: run `@corridors`, then the trips step with `inter_trips` added. Otherwise the field goes stale at the next data batch. `localTrips` can't carry this: its step runs before the corridor file is made.

**App:**
4. `game/cities.ts`: `interTrips?` on `City`. Missing field: as today, so code can land before the data.
5. `game/corridorFigures.ts`: new `outsideTrips(city)` giving all, rail, air and walking by the rule above; nothing stored when `marketOff()`.
6. `map/intercityView.ts`: `total()` and `interWalk` read it, so the row, dot size, sort and label agree. The row shows when the figure is above 0. The mode bar still waits for a result.
7. `ui/inspector/CityInspector.tsx`: everyday outings of a city not opened come from it.

**Readers of the figure** (grep): intercityView.ts:375, 388, 406, 409, 440-448 and CityInspector.tsx:70-76 move to `outsideTrips`. `corridorSums` (achievements.ts:436) and the trip panel (tripView.ts:253-259) stay.

## Deletes
The T-3074 and T-3658 "leave the row out" branch in `tag()`, and `noPairs` (intercityView.ts:209, 375).

## What the player will see
- **Before:** on the new-game map, hovering London says only how many trips are within London. **After:** also "4.14M trips a day between London and other places". Same words as today, no new strings. In a running game, cities you haven't opened show more trips to other places than now. Dots of unopened cities grow a little before the first result and no longer change size when it comes.
- Known lies: on a Saturday or holiday view the everyday part stays the average day's, as the "within" row already does; an unopened city's mode bar counts its everyday walkers as driving.

## Not asked for
- **Opening a city can lower its figure**, by up to 19% at the median city, until its neighbours are open too. Using the stored everyday total for opened cities as well would end that, but it lowers their train share slightly. Should opened cities count those outings too? I'd do it, as its own task.

## Cost
- **Download:** 31.7 KB gzipped on a registry of 391 KB (8%); 45 KB without rounding. No new request. **Edit time:** none. **Derived state:** the registry field, remade by steps 2 and 3. **Track rule rows:** 0 added.

## Proof
- The tool's figures match `scratch/plan3077/sums.json` within rounding, or the data moved since: then rerun `sums.py` first. The corridor file's world key (bytes 8-16) is the same before and after the field is added.
- `node trainworld/checks/t1148-market-rule.mjs` passes; typecheck; `venv/Scripts/python.exe -m unittest` on the light pass tests.
- One game run with the field in the tree's registry (not committed): hover London on the new-game map (screenshot); on the typical save, one unopened city shows the same figure in hover and panel, and an opened city's figures equal master's in the same run.
- Docs: docs/zones.md "Zoomed far out", docs/architecture.md (the registry's fields), docs/world-run.md. Changelog: "Hovering a city on the world map shows its trips to other cities before you build there."

## From world data's session (January 1; the data part is theirs to run)
- Hold shared_lock "registry" round the whole read, tool run and write (read_json, write_atomic), as light_pass's trips step does. Run it as its own process from world_run.py, like @corridors: a failure is a problem line and doesn't stop the freeze.
- If @corridors failed, don't run it, and say so in the report. Old numbers stay; a new zone has none and the app treats it as today.
- light_pass.py has no corridors step today, so that one is new there too. It needs the demand WASM: wait for a rebuild under way, as drives() does (wait_app).
- The code may land before 0.6's release branch. `zones.py --inter` and the freeze run after it, with the new attractions list.

## From the check (notes/T-3077-check.md; all to be built in)
- corridorFigures.ts:47-56 already puts open neighbours' outings into an unopened city's totals: `outsideTrips` takes those (`pairsIn.everyday[3*z]`) out again and drops their train and walk shares for an unopened city; the same in CityInspector.tsx:70-76.
- The tool reads the packs of the cities in the registry, never every *.market.json in the folder.
- The world map redraws when trips between cities are switched off or on: `marketOff()` is missing from `inputs`, and `display.value.intercityTrips` / `marketRun.value` from the effect (intercityView.ts).
- "Open" means `cityDemandViews.has(city.id)`, so a city just opened doesn't dip before its first result. `pairsIn` still gates the mode bar, not the row.
- A missing `interTrips` falls back to today's figure after a solve, never to 0.
- A sandbox's own border multipliers don't scale the stored figures: note it in the docs, nothing more.

## Production files
trainworld/tools/inter_trips.mjs (new)
trainworld/pipeline/zones.py
trainworld/pipeline/world_run.py
trainworld/pipeline/light_pass.py
trainworld/app/src/game/cities.ts#City
trainworld/app/src/game/corridorFigures.ts#outsideTrips (new)
trainworld/app/src/map/intercityView.ts#renderCities
trainworld/app/src/ui/inspector/CityInspector.tsx#CityInspector
trainworld/docs/zones.md
trainworld/docs/architecture.md
trainworld/docs/world-run.md

One landing, about 75 minutes (a guess, not from landings.jsonl), Sonnet or Neon; then world data runs `zones.py --inter` and freezes. VERDICT: simplest
