# T-8703 plan: station dots hide where stations crowd together, and big interchanges stay

Plan, 2027-01-01, by reading the code and a script over five saves; revised the same day after its two checks (`T-8703-check1.md`, `T-8703-check.md`). No build, no game run. After T-8701 (landed, 766861a4d).
Anita, 01-01: "we should maybe make it density sensitive." "by crowding: yeah looks good. tho i'd prefer if we still keep drawing some of the major hubs in crowded centers."
On the drawing with hubs: "yup stations look good! we can do 20 px maybe have it be less aggressiev but doesnt matter tha tmuch".

Pictures, drawn by the script with straight lines between stops. **They show the numbers before her last word (28 px and 24 px); the plan's are 24 and 20, so the game keeps more dots than they do.**
- `C:\Users\anita\projects\maps\artifacts\trainworld\review\dots-by-crowding-vienna2.png`: now, by crowding, by crowding with hubs
- `C:\Users\anita\projects\maps\artifacts\trainworld\review\dots-by-crowding-tokyo.png`: the same for Tokyo's real network
- `C:\Users\anita\projects\maps\artifacts\trainworld\review\dots-by-crowding-poland.png`: zoom 9.07, now and with both. The two look the same, as they should

## The rule
Each train station and tram stop gets one number, its **hide zoom**, the lower of two. The two distances are constants side by side in `dotCrowding.ts`: `CROWD_GAP_PX = 24`, `HUB_GAP_PX = 20`.
1. **Crowding.** The zoom at which its 8th nearest station is **24 px** away, averaged once with its 8 nearest of the same kind. Train stations count train stations only; tram stops count both.
   Stations within 200 m of each other on the map's flat plane (about 130 m on the ground in Vienna) count as one neighbor: every distance here is a screen distance, so none is corrected for latitude.
   A station whose 8th neighbor is 24 px away already at zoom 9 is **never hidden by crowding** and not averaged, so a line with room keeps its dots (in its neighbors' averages it counts as 8). So is one whose result is 9 or less.
   Members of one interchange and one kind share their average. The highest hide zoom is 12.8.
2. **Hubs.** An interchange with **at least 3 lines** is measured only against interchanges that rank above it: its hub zoom is where the nearest of those is **20 px** away.
   Rank is the number of lines, a tram line counting half, then train lines, then the lowest station id. The dots kept are its train stations, or its tram stops if no train calls.

So two hubs kept this way are never closer than 20 px at any zoom (checked over Vienna, Tokyo, Osaka and a 5,771 station save). No city needs its own setting.

**Which stations.** Ferry ports (`StationInput.port`), bus rapid transit stations (`brt`) and bus stops (not in `save.stations`) stay as now: never hidden by crowding, and nobody's neighbor. Blueprint stations follow the rule and count.

**Which lines make a hub.** Lines on rails (`LineStats.type` is set; it is not for a bus or boat) that carry trains (`status` "running"). Planned, inactive and broken lines don't count. A line whose trains are still being worked out ("owed")
keeps its last answer, and counts if it has none, so an edit or a load doesn't make a hub come and go. A tram line is `LineStats.tram`, its stored type. Its stops are `LineInput.stops` and `LineStats.backStops`.

**Lines, not riders.** Riders change every game hour and are missing until trips are calculated. Ties go to the older station, so nothing flips by itself.
One more line at the tenth-ranked hub moved 4 stations' zooms in Vienna and none in the other three saves.

**With the slider and the size rule.** A dot shows as the lower of a size fade and a crowding fade. From 12.8 to 13 every dot fades in, and none shows below zoom 9, both as today.
- Size fade: today's test on the radius of a train station with several lines, for all dots. At 85% and over it hides nothing from zoom 9; at 70% everything goes below 9.3, at 50% below 10.2.
  T-8701's own tram test goes: it would hide every tram stop below zoom 10, crowded or not.
- Crowding fade: 0 to 1 over 0.15 zoom, **half way at the hide zoom**, which is also where a dot can first be clicked. Station size moves it by log2 of the size: one zoom sooner at 50%, one later at 200%.

## No popping
One rule: **a dot changes only by zooming, or by a fade of 250 ms when a new result comes in.**
- After an edit every station keeps its old hide zoom (kept by station id) until the new result is in, then fades to it. A new station shows when built and fades out if it turns out crowded, so the player sees what they just placed.
  (Starting it with its neighborhood's zoom would hide the station the moment it is built.)
- On loading, every dot starts hidden, as if its hide zoom were 12.8, and fades in with the first result. One path for small and big saves: the first result takes 57 to 133 ms of work, which straddles the 100 ms line. It is worked out
  as soon as the world is there, in message tasks (`yieldNow`), not idle time, and needs no trips. From zoom 13 in the dots show at once, as always.
- How: **the shader does it from one time value.** Each dot carries its old and its new hide zoom, and the shader mixes the two fades. So a result costs one `syncSelection`, as selecting a station does, and the frames of the fade cost no upload.
  A result that comes in during a fade waits for its end.
- Clicks go by the new zoom, so they don't depend on the fade.

## Dots shown at 100% (train, tram)
| Save | Zoom | Now | By crowding | With hubs | Interchanges the hub rule adds |
|---|---|---|---|---|---|
| Vienna (219, 529) | 9.5 | 219, 0 | 138, 34 | 158, 34 | 7 |
| | 10 | 219, 0 | 192, 90 | 203, 92 | 5 |
| | 11 | 219, 529 | 219, 445 | 219, 445 | 0 |
| Tokyo (1,931, 0) | 9.5 | 1,931 | 1,175 | 1,303 | 21 |
| | 10 | 1,931 | 1,512 | 1,612 | 17 |
| | 11 | 1,931 | 1,931 | 1,931 | 0 |
| Poland (930, 111) | 9.07 | 930, 0 | 930, 61 | 930, 61 | 0 |

Counts are of the whole save, a dot counted from half shown. An interchange can have up to ten stations in these networks, whose dots overlap. With 28 and 24 px, as drawn, Vienna had 133, 19 at 9.5 and 187, 51 at 10.
The script calls a stop a tram stop when a tram line calls there (the game goes by `StationInput.tram`) and counts planned and broken lines too, so the game's counts can differ a little.

**The cost of hubs:** a line through the center now shows a dot here and there. Lines whose dots go on and off more than twice, Vienna at 9.5: none of 43 by crowding, 9 with hubs. That is what keeping hubs means.

**Tried and dropped** (with 28 px for crowding): 40 and 60 px between hubs (one hub added in Vienna at 9.5); at least 2 lines (in the 5,771 station save 159 interchanges added at 9.5 in place of 74, hardly major);
a test that a hub has more lines than a next stop (changed at most one at 9.5).

## Steps
1. `app/src/map/dotCrowding.ts` (new, pure): a generator that takes typed arrays (station id, x, y, kind, interchange, line counts) and returns the hide zooms in **one pass**, crowding then hubs, giving way every few hundred stations.
   The reference is `hideZooms` in `artifacts/trainworld/scratch/t8679/crowd2.mjs`. Positions are `StationInput.x, y`; a screen px at zoom z is 2 * pi * 6,371,000 / 512 / 2^z of them (the game's Earth radius, not 6,378,137).
   It gives each as a **level**, a whole number: 0 never hidden by crowding, else the hide zoom is 9 + level / 16, rounded up (so hubs stay 20 px apart), at most 61 (12.8).
2. `app/src/map/dotZooms.ts` (new): runs it in the app. On a new `world` it stops at once if `worldDiff` has no changed stations or lines; else it gathers the inputs, compares them with the last run's, and stops if they are equal
   (a line's figures change often, its stops seldom). One run at a time: a run finishes, then runs again if the inputs changed meanwhile, so steady building can't starve it. Slices of 4 ms through `whenIdle` (`cellIndex.ts`), the first run of a
   save through `yieldNow`. The result is a `Uint8Array` of levels indexed by `StationInput.num`. Another save starts over. If it fails, all 0: every dot shows.
   Not in the clock worker: there even a sliced run would sit between previews and edit answers, and it needs a message of its own.
3. `main.ts`: one effect starts it, hands results to the renderer and asks for frames (`overlay.invalidate`) for the 250 ms. The renderer keeps the new levels and the ones before (all 61 before a save's first result), sets `selDrawnKey = ""`
   and notes the time.
4. `syncSelection`: for a plain station, code = new level + 64 * old level (0 to 3,965), and `a_sel` is -code / 10,000, so never under -0.4. Hidden stays -1, kept 0.25, selected 1. The shaders test `a_sel` only with `< -0.5`, `> 0.0` and `> 0.5`,
   so platforms and the culling copies don't change. `a_bflag.y` is the blueprint bit plus twice a code: the higher of the two ends' levels, new and old each, or 4,096 where both ends always show. Station size is in neither number, so no setting of it
   can reach the special values.
5. Shaders: `u_fades[5]` becomes one `vec4 u_dot` (size fade, zoom plus log2 of the size, the fade from 12.8 to 13, how far the 250 ms are; below zoom 9 the first and third are 0, so nothing shows). STATION_VS and BRIDGE_VS share one GLSL function
   with a TypeScript twin in `stationGeometry.ts`, `dotFade`. `dotRank` goes, in both copies.
6. Clicks: `dotShown` looks the new level up by station id and asks `dotPickable(style, level)`. The delete tool already asks `dotShown`.
7. Stations drawn apart from the network (`uploadRawStations`: planned ones, and stand-ins until an edit's network lands) keep `a_sel` 0: never hidden by crowding. **Dots of a move in progress** get 0.25, always shown, and aren't drawn below zoom 9
   (`stationStyle.hidden`); `movePlanStationAt` takes every one of them from zoom 9. So what is drawn can be clicked.
8. Docs: `ui-map.md` Dots, `ui-panels.md` Station size.

## What stays
Selected and hovered stations, and the stops of a selected or edited line, always show. A connector fades with its less visible end. Names and platforms are as now. Hidden lines still count, so hiding a line moves no other dot.

## Cost
- Each frame: four numbers sent, two subtractions and clamps per dot. No new buffer, and no upload while a fade runs.
- Calculation: 57 ms for Vienna, 80 ms for Tokyo, 133 ms for 5,771 stations, by the plain script in Node on a busy computer; so about 15 to 35 idle slices. Previews and edit answers never wait for it.
- Production: about +200 lines, -30 [estimate].

## How it is proven
- `dotCrowding.test.ts` (new): a lone line is never hidden; a tight grid goes, its middle first; hubs kept by the hub rule are at least `HUB_GAP_PX` apart at every zoom; the same input in another order gives the same zooms; a tie goes to the
  lower id; no lines at all works; a port or bus rapid transit station changes nobody's zoom.
- `stationWidth.test.ts`: the cutoff table becomes the size fade alone (expected results change: for the orchestrator to approve), the GLSL and TypeScript twins agree, and codes at the ends of the range (levels 0 and 61, old and new) come back whole.
  `station-geometry.mjs` and `worldCopies.test.ts`: their styles; a hidden dot isn't picked, a kept one and one being moved are.
- `npm run check --prefix trainworld/app`, `node trainworld/checks/shader-varyings.mjs`. `edit-work.mjs` typical: the clock worker's work must be unchanged.
- Game pictures: Vienna (`artifacts/trainworld/perfbench/saves/ref-vienna.save`, center [16.371, 48.208]) at 9.5, 10 and 11; 10 with a tram line selected; 10 at 50% size. Poland at 9.07.
  Then Vienna from 11.5 to 9 in steps of 0.1: no dot comes back once it has gone. Loading at zoom 9.5: no frame shows a dot that later goes. A station built in the center at 10: it shows, then fades, and no other dot jumps.

**Strings:** none. **Player notices:** yes. Changelog draft: "zoomed out, station dots hide where stations are crowded, and big interchanges stay". The line about a smaller station size (T-8392) still holds.
**Time:** about 2.5 hours [estimate; T-8392 was planned at 80 minutes, without a calculation or a fade].

## Production files
trainworld/app/src/map/dotCrowding.ts
trainworld/app/src/map/dotZooms.ts
trainworld/app/src/map/stationGeometry.ts
trainworld/app/src/map/rendererShaders.ts
trainworld/app/src/map/renderer.ts
trainworld/app/src/map/rendererDraw.ts
trainworld/app/src/map/rendererSelect.ts
trainworld/app/src/map/movePlan.ts
trainworld/app/src/main.ts
trainworld/app/src/map/dotCrowding.test.ts
trainworld/app/src/map/stationWidth.test.ts
trainworld/app/src/map/worldCopies.test.ts
trainworld/checks/station-geometry.mjs
trainworld/docs/ui-map.md
trainworld/docs/ui-panels.md
trainworld/changelog/next.json
