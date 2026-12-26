# T-7922: the station tool always says something about trips nearby (plan, 12-26, by reading; revised after T-7922-check.md, all three fixes taken)

Lines are master's at 2359babe3. Nothing here was run. What was seen in the game: T-7922.md. No decision or answer of Anita's about this count was found that the change goes against.

**Rule:** the count adds up the same trips as the bubbles, from every city zone its circle touches. While one of those zones has no trips yet, the tag says "Calculating trips". Exceptions: "Limits" below.

## Cause
1. `map/cellLegs.ts#askLegs` returns without asking while no figures are published (`!dv`), so a loading save has no count until its first figures.
2. After that it asks only `cellModes`, which busy solving workers answer late or empty. The bubbles have a way round that (`game/cityBubbles.ts`: after 1 s, `firstModes` asks the helper worker alone). The count never got it.
3. It holds one zone, `activeCity`, and drops it when the focus changes. Over a neighbor, or with a bubble picked in another city, no cell is in the circle.
4. `map/stationTool.ts#tripsNear` returns null for "not in yet", "wrong zone" and "nobody lives here" alike, and `map/toolMarks.ts#helpLines` then leaves out the row, with its kind icon.

## Change
- **`cellLegs.ts`: one `CityBubbles` per zone**, instead of its own asking and retrying. The host's `last` gives nothing, `drawn` says what is held, `draw` waits for `cityCells(zone)`, refuses a different cell count, and keeps `{xy, legs, first, key}`, the key as it was when asked.
  Zones: `activeCity` (only with a `viewedZone`), and for the station tool `nearbyZones`; only those `isActive` and `zoneShown`. Purpose "all".
  One effect wants each zone again when `gameDemandView`, the zones, the tool, `demandAskTurn` or `numberedAt` changes, unless a full answer is held for the same `legsKey`, version, round, day and `final`. A zone that leaves the list is stopped and dropped. Another tool stops the asking and keeps what is held.
  A changed `numberedAt` drops everything (today the last game's count can stay on the new one).
  **Estimates (T-7919: every stored answer says if it is one; trips to other places are left out for every purpose until the final).** The count follows the bubbles: an estimate is shown as the count, unsaid. It never counts as the final's answer:
  at the final each zone is asked again until its final trips come, the estimate stands in only until then, and a late estimate never replaces them (`CityBubbles`' `still`).
- **`near(lng, lat, r)`** there returns `{ legs, coming }`, or null. Zones touched: `zonesTouching` on the circle's box, then `distanceTo(footprint) <= r`; an outline not loaded counts as touched. Zones not `isActive` or not `zoneShown` are left out first, so a hidden realm gives 0 trips, not null. `legs`: the sum over held touched zones.
  `coming`: a touched zone in the list isn't held, `demandComing` is true, and it isn't in `zoneFailures`. Null: nothing held or coming, and a touched zone isn't in the list. No zone touched: 0 trips.
- **`cityBubbles.ts`: two askers can share a zone's bare copy.** `bubblesDone` closes it for both today. Keep the set of askers per zone (added before `firstModes`). An asker that is done or stopped leaves it, and calls `bubblesDone` whenever the set is then empty, also if it never was in it (`cityBubbles.test.ts` L198-204).
- **`zoneFocus.ts#nearby`**: neighbors count with the bubbles off too while the station tool is on (read `tool` in its effect). They open as they do with bubbles on, loading bars included.
- `tripsNear` only formats; `askLegs` goes from the pointer path and `tools.ts`. `nearKept` and `stationKey` use a number that rises, with `onLegsReady` called, when anything held changes or `demandComing`, `zoneFailures`, `zonesLoaded` or the zones listed do; else "Calculating trips" could stay after a failure. `tripView.ts#snapToDemandCell` reads the focus zone's legs, so it also snaps during a load.
- **Cousin, the attraction hover** (`map/attractionMarks.ts`): its "23% by transit" row is just missing while its zone has no answer, and an empty answer isn't asked again. Read `demandAskTurn` in its effect. Say so in that row's place only if `demandComing`, and the attraction's zone (`placeAt`)
  is active, hasn't failed, is the focus or in `nearbyZones`, and has no `modesOf` entry for the day. A `noShare` answer (a line just reached the city) isn't stored: today it reads "0% by transit".

**Other design, not taken:** read the legs the bubbles on screen hold. It asks nothing extra, but has none with bubbles off or a purpose filter on, so it needs this one as well.

## What the player sees (all strings reused, no new keys)
| State | Tag today | Tag after |
|---|---|---|
| Save loading or trips calculating, nothing in hand | no row | kind icon + "Calculating trips" (`networkTips.calculating`), until the gray bubbles' trips are in |
| First trips or estimates in hand | no row, or the count | "12k trips within 1km" and its bar. Up to about 5% low without trips to other places, unsaid, as on the bubbles |
| Final, or an edit calculating | count | the same; the last count stays until the new one |
| Circle over a border, one zone not in | count of one zone | the count so far and its bar, then "Calculating trips"; only that row if the count so far is 0 |
| Focus held by a bubble in another city; pointer over a neighbor | no row | the count there |
| Nobody within the circle | no row | "0 trips within 1km" (bus: "0 trips within 500 m") |
| Attraction hover, share not in | no row | "Transit share still calculating" (`commuterView.shareComing`) |

**Limits, still no row:** trips off or failed (the game says so elsewhere); a city beyond the three neighbors that get bubbles; a neighbor when zoomed out to one bubble per city; the view's center over empty land or sea with that city not in hand. A refused spot shows only its reason, and a port has no count, both as designed.
**Cousins that are fine:** line, station and train hovers, the Profit rows, the city panel and the trip panel already say it. The zoomed-out city hover leaves out an unknown figure on purpose (T-3074, T-3658). Airport marks don't show at all until answered; left alone.

## Test
New `map/cellLegs.test.ts`, set up like `cityBubbles.test.ts`: station tool on, no figures published, `cellModes` never answers, `firstModes` does. `coming` at once, a count within 1.5 s. Master fails: `heldLegs()` stays null for good. More rows in the same file: a neighbor held and not held, and one asker finishing while the other still needs the copy.
Then `cityBubbles.test.ts`, the typecheck, and one game run: player-typical opened from the start menu, station tool on during the load, a screenshot of "Calculating trips" and one of the count.

## Work
- **Per pointer move:** one pass over the cells of the zones touched: one zone as today (about 150,000 cells in New York, from the 4.9 MB answer), more only at a border, plus one grid lookup and a distance per zone nearby. The ask per move goes.
- **Per new result, tool on:** the focus zone shares the bubbles' answer; each neighbor (up to 3) is asked once more. With nothing in hand, one helper-worker question per zone. Memory: 4 bytes a cell per zone, under 1 MB each.

## Production files
- `trainworld/app/src/map/cellLegs.ts#askLegs#heldLegs#onLegsReady#near`
- `trainworld/app/src/game/cityBubbles.ts#CityBubbles`
- `trainworld/app/src/map/stationTool.ts#tripsNear#sumTripsNear`, `trainworld/app/src/map/toolMarks.ts#helpLines#stationKey`, `trainworld/app/src/map/tools.ts#Tools`
- `trainworld/app/src/map/tripView.ts#snapToDemandCell`, `trainworld/app/src/map/zoneFocus.ts#startZoneFocus`, `trainworld/app/src/map/attractionMarks.ts#startAttractionMarks`
- docs: ui-building.md "Placement help" (it still says 600 m for a bus station; the code has 500), demand-runtime.md "The first drawing". Changelog, one item: "the station tool always shows trips within 1km, or says they're still calculating"

**Builder:** Astra, the default for app code; the design is settled here. About 130 changed lines plus the test. **T-7919:** goes first; its rule for stored answers may touch `cityBubbles.ts` and its test as well. **T-7920:** it deletes `gameDemandView` and edits `attractionMarks.ts`, so the later one switches `cellLegs.ts` to `demandView`.
