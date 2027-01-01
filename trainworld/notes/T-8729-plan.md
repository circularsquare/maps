# T-8729 plan: riders changing stations walk inside the white

Anita 01-01: "when theres a station complex, and people transfer from one station to another, they go as a grey bubble straight line. would be cool if we could have them travel along the passageways and along the platforms so taht they never actually leave the white station area".

Read on master 2027-01-01. Nothing was built or run in the game. The counts come from a Node script on the saves (`artifacts/trainworld/scratch/plan-t8729/measure6.mjs`, the game's own network build with the walks worked out after it).

**Where the result differs from her words** (for her to know):
- The middle of the bubble stays in the white. A bubble over about 90 riders is wider than a passage, so its edges stick out of it (question 1).
- A change between stations that are no complex (up to 300 m over the street) keeps the straight line. There is no white between them.
- In 16 of 2,694 station-to-station directions on the big save the platform only touches its building's edge, or is otherwise not joined. Those keep the straight line too. The other three saves have none.

## What is drawn today
- `TransferBubbles.sync` makes one bubble per pulse of the boarding hour (a train's riders changing to one platform), from the middle of the platform left to the middle of the next, in a straight line, over the walk the boarding account gives (`pulses` in boarding.rs: node to node, x 1.3, at 1.2 m/s). Drawn from zoom 14, with the crowds.
- **Inside one station** (same station, other line): walk 0, no bubble. Stays.
- **Two stations of a complex**, joined by a built passage, by touching boxes, by a passage drawn free (`complexPassages`), or by a building's floor: straight line today. This is what changes.
- **On foot over the street**: straight. Stays. 129 such pairs within 300 m on the big save, 8 on the typical one.
- **A BRT station's join with no passage**: the bus layer's dashed line, no white. Straight, stays.
- Bus stops feed no pulses (ferries do).

## The model
**Invariant: the walk between two stations of a complex is one stored polyline, worked out where its passages are, from the same joins that are drawn. The bubble only reads it.**

The white is already made of centre lines and joins, so no outline or area routing is needed. Every step runs on one of:

| White piece | The step | Where it exists today |
|---|---|---|
| a platform box | along its centre line (`stationLine`, 13 points, follows curves and rotated boxes) | `buildStations` |
| a passage, built or free | its drawn ends (`linkEnds`) | `buildStationsRest` |
| two boxes that touch or cross | a short step between the two centre lines, at most `BOX_TOUCH_M` | `complexPassages` finds these pairs and throws them away |
| a building's floor | a straight step between centre-line points of two members inside the outline, crossing no edge of it | `buildingsDrawn` has outline and members |

- **Where to step across** (touching boxes and floors, which have room to choose): the pair of centre-line points that makes the walk from middle to middle shortest. Without this, two parallel platforms would be crossed at their far end.
- **The path** is the shortest walk over those steps from the middle of one platform to the middle of the other (Dijkstra over the joins of one complex; going along a platform costs its length along the centre line). Points that bend the line by under 0.5 m are dropped.
- **Levels**: ignored. A platform over another joins where they cross, as the white does. Bubbles are already drawn over all station levels.
- **Several passages**: the shortest walk wins. **A passage not built yet** does not exist in the network, so nothing walks it. **A blueprint station** is never walked through: its joins are left out.
- **No path**: no row is stored, and the bubble uses the two-point line it has today. That is the same code path with a two-point polyline, no second drawing mode.
- **Why nothing simpler works**: working the walks out on the page needs the touching pairs again, with a second copy of the gap rule. My copy disagreed with the worker at 16.5 m against 16. Splitting each bubble into one instance per bend multiplies the bubbles (41,880 in New York's busiest hour) by about 2 to 9.

Track rule rows: none added, none removed. Goals: none touched, nothing is refused.

## Changes by place
1. **New `app/src/map/stationWalks.ts`**: `complexWalks` takes one complex (members' centre lines, joins with ends, floors) and gives its pairs' polylines. Pure, no page or worker state.
2. **`networkStations.ts`**
   - `complexPassages` also keeps the touching pairs, in `PassageEntry` beside `joins`.
   - `buildStationsRest` calls `complexWalks` per complex after the links are decided (so a floor or a BRT join is already told apart), and keeps the result with the complex's `PassageEntry`. It is reused while that entry is reused and the floors, blueprint flags and BRT flags of its members are the same.
   - Result: `walkRows` (station id, station id, first point, point count, one row per unordered pair) and `walkPts` (x, y offsets from the first station, as `stationLine` is from its node). Offsets and ids mean that an anchor move, or a station added elsewhere, leaves both arrays alone.
3. **`networkTypes.ts`, `network.ts`, `clockPost.ts` `SAME_FIELDS`**: the two arrays as `stationWalkRows` and `stationWalkPts`. An unchanged array is not posted and keeps its identity on the page.
4. **`transferBubbles.ts`**
   - `sync`: for each station pair used this hour, its polyline is put once into a small texture (x, y, length so far), turned round where the walk goes the other way; a pair with no row gets its two middles. A bubble holds its start station's place, its polyline's first point and count, and its times, riders and line as now. Same number of bubbles.
   - The rule that keeps bubbles over an edit also asks that the two walk arrays are the same objects as last time. This covers a passage added or removed, which moves no station.
   - The shader keeps its early exit for bubbles not walking now, then finds its stretch in one loop with one texture read place (code-map's rule for Windows' compiler).
   - `at` (the hover) walks the same points from the CPU copy. `fastest` uses the polyline's length.
5. **`docs/ui-map.md`** "Riders changing trains": rewritten in place. Changelog: one raw item.

## Time and speed of the bubble
The sim is not touched: same walk time, same arrival, same riders. The bubble moves at its polyline's length over that walk time, so it sets off as the train stops and arrives exactly when the crowd jumps. Length against the straight line:

| Save | half of pairs | 9 in 10 | longest |
|---|---|---|---|
| typical | 1.0 | 4.1 | 12.4 |
| big | 1.1 | 1.4 | 3.6 |
| New York, real lines | 1.0 | 1.4 | 8.0 |

The long ones are two parallel platforms joined by one passage at their ends: the bubble hurries down one platform and back up the other. 11 of the typical save's 34 drawn passages could stand nearer the middle at the same length, 28 of 349 on the big one. Left alone: it is how the passage is drawn.

## Cost and edit time
| | typical | big | New York |
|---|---|---|---|
| stations | 690 | 5,884 | 1,756 |
| complexes of 2+ / largest | 92 / 11 | 914 / 6 | 459 / 21 |
| pairs stored | 213 | 1,339 | 2,345 |
| points a walk, half / most | 2 / 13 | 3 / 8 | 3 / 16 |
| all complexes from nothing, my unoptimised script (ms) | 57 | 161 | 190 |

- **When**: at load once, in the clock worker's last network piece. After an edit, only for complexes whose stations, passages or floors changed. The script also repeats the gap search the game already does, so the real addition is smaller (by how much was not measured).
- **No whole-world scan is added.** `complexPassages` already visits every complex on each build and compares it with its entry. The new work sits behind the same hit.
- **Posting**: an estimated 200 kB at most on New York, compared byte for byte like the other tables, then left out when unchanged.
- **Page**: per game hour as now, plus a few thousand points. An edit that touches a complex makes the bubbles once more; any other edit keeps them as today.
- **Frame**: one draw call, same instances. Only walking bubbles read the texture.
- Bubbles on the big save were not counted (that needs demand). New York's 41,880 an hour is from notes/archive/t1000-1499/T-1121.md.

Derived state: the walks, per complex, in `PassageEntry`. Refreshed by the same test that refreshes its joins, plus floors, blueprint and BRT flags. `?patch=check` compares the two new fields with a build from nothing without further work (`checkNet` goes over every field).

## Other places that show walks
- **Trip explorer and "Random rider"**: both draw a route with `legPart` in tripView.ts. A walk between stations is a dashed straight line between the two station dots. Nothing moves along it. It could read the same rows: "Not asked for" below.
- **Travel time map and Navigation window**: draw no walk between stations.
- **`commuters.worker.ts`**: home and job bubbles, unrelated.

## Readers (searched on master)
Drawn passages, owner `buildStationsRest`; the plan adds no reader and changes none:
```
app/src/map/joinButtons.ts:80   app/src/map/network.ts:322-323   app/src/map/renderer.ts:956
app/src/map/rendererDraw.ts:646, :649, :701-703, :972-974, :1336, :1390
app/src/map/rendererSelect.ts:35, :266   app/src/map/stationCull.ts:182   app/src/workers/clockPost.ts:148
```
`complexPassages`: app/src/map/networkStations.ts:746 only. `PassageEntry`: network.ts:50, :94; networkStations.ts:67, :119, :161, :165, :251.
Bubbles, owner `TransferBubbles`: renderer.ts:480, :1409; rendererDraw.ts:52, :1039-1040; trackHover.ts:194.
Walk rows, owner `complexWalks`: new, read by `TransferBubbles.sync` only.

## Deletes
- The straight from-to pair per bubble (`a_path` as two places) and its `mix` in the shader and in `at`. Nothing else is replaced, no save data, no old path kept.

## What the player will see
From zoom 14, riders changing between stations of a complex walk along the platform they got off at, through the passage or across the building's floor, and along the next platform to its middle, arriving when they do today. Where stations have no white between them they still go straight.

## Not asked for
- Dashed walks in the trip explorer could follow the same passages (question 2). Own task, about 30 minutes, after this one.

## Production files
- `trainworld/app/src/map/stationWalks.ts#*` (new)
- `trainworld/app/src/map/stationWalks.test.ts#*` (new)
- `trainworld/app/src/map/networkStations.ts#PassageEntry#complexPassages#StationsRestResult#buildStationsRest`
- `trainworld/app/src/map/networkTypes.ts#NetworkBuffers`
- `trainworld/app/src/map/network.ts#networkStepsFrom`
- `trainworld/app/src/workers/clockPost.ts#SAME_FIELDS`
- `trainworld/app/src/map/transferBubbles.ts#*`
- `trainworld/docs/ui-map.md`
- `trainworld/docs/code-map.md`
- `trainworld/changelog/next.json`

## Tests and done
- `stationWalks.test.ts`, on hand-laid centre lines (its input is plain arrays, so no scene is needed). It must show:
  - a walk through one passage and through two in a row; the shorter of two passages;
  - parallel touching platforms crossed between their middles; platforms that cross, at the crossing;
  - a curved platform's walk stays on its centre line;
  - a floor with a notch is not cut across; a member off the floor gives no row; nor does a pair with no join;
  - every point of every walk lies on a centre line, a passage, a touching step or inside a floor.
- Done command: `npm run check --prefix trainworld/app`, then `npm run test:ts --prefix trainworld/app src/map/stationWalks.test.ts`.
- Cache against a fresh build, once (added by this plan, since it changes a kept pass): `node trainworld/checks/t4153-net.mjs 1 6 <the typical save's path>`. If master fails the same way, give master's result.
- One game run on the typical save, clock running, zoom 16: a shot at its 11-station complex and one at a passage between two stations, bubbles in the white, and the hover on a bubble still naming riders and line.
- No benchmarks in the tree. For the orchestrator's landing check: the last network piece at load and the draw time at New York's Penn Station, each against master in the same run.

## Estimate
75 to 90 minutes, one landing. Estimated from the size of the change; I did not match it to a finished task's time. Builder: Opus or Gemini Neon. The texture and shader part is the one to review.
If it runs long, split after step 3 (the walks stored and tested, drawn by nobody yet), then step 4.

## Questions for Anita
1. A passage is thinner than a platform, so a bubble of more than about 90 riders is wider than the passage and its edges stick out while it walks through. Keep bubbles their size, or squeeze them to the passage's width while inside? My pick: keep, since the size says how many people it is.
2. The trip explorer and "Random rider" draw a change between stations as a straight dashed line. Should that follow the passages too? My pick: yes, as a small task after this one.

VERDICT: simplest

**The orchestrator's calls (01-01):** bubbles keep their size in a passage; Anita judges it on 8800. The dashed line of the trip explorer and Random rider follows the same stored walks in a small landing right after this one. Look at the fastest bubbles in the game (walks over 4 times the straight line): if they look silly, say so in the report with the count, don't add a rule.
