# T-4248 — The walk across the cut

**Verdict: not small.** Keep the empty cut in plan 2. Allowing a short gap is a reasonable later landing, considerably simpler than carrying track across it.

I read `trainworld/notes/T-4248-plan-2.md:3–29,49–85`, `trainworld/notes/T-4248-ring.md:85–89`, the text guide and source at `origin/claude/t-4248-l3` (`f692d0316`). Static review only. No changes or tests.
Paths below use **S** = `trainworld/sim/src/track/`, **D** = `trainworld/sim/src/demand/`, **A** = `trainworld/app/src/`.

## Simplicity first

One plane per network, one position per node, no hidden joint. The ordinary walk is the connection. **No new saved connection or special station type is needed.**
The short gap need only qualify when choosing where to move the cut. Making its two stations permanent guardians of the cut would introduce unnecessary upkeep after edits.
The difficulty is that the existing 6 km rule also protects measurements between *different* objects. Removing that protection exposes real readers.

## 1. Choosing the gap and measuring across it

**Load already accepts a short gap.** `pick_seam` keeps 180 if clear, otherwise takes the widest positive gap without a minimum. S`net/seam.rs:232–259`, S`world/load.rs:69–72`.
**Live edits don't.** `make_room_for` rejects widths below 6,000 plane metres, including a perfectly good 200 m walk. S`wasm/seam.rs:102–128`. Movement remains test-only at `trainworld/sim/src/shared/frame.rs:66–71`.
**Real change** to choose the widest *eligible* gap. The existing scan knows spans, not which stations face each other. A 500 m empty gap elsewhere mustn't hide a qualifying 200 m gap. Check ground distance including north–south separation, not just longitude. S`net/seam.rs:156–181,232–245`, S`wasm/joins.rs:35–36`.

**Reader count — 12 groups, 4 work already, 4 small changes, 4 real changes.** Classification is my inference, assuming cross-cut offers may be suppressed.

| Reader | Count | What I found |
|---|---|---|
| Passages | Small | S`net/costs.rs:550–553` wraps, so S`wasm/links.rs:17–33,940–942` can sell one across the cut. Exclude it from offer and purchase together. A`game/links.ts:86–94,128`. |
| Station building membership | Works | Raw bounds exclude the far side before testing platform contact. S`building.rs:348–357`. |
| Join to station | Works | Ordinary pairs use raw x and return `JoinFar`. Island pairs bypass distance, which I haven't proved safe independently. S`wasm/joins.rs:30–44`. |
| Automatic complexes | Real | Both grid and distance exclude the other side. Moving the cut can therefore change membership. S`complexes.rs:90–101,138–155`. |
| Node and rail snapping | Small | The map finds visible neighbours even across the cut. Suppress incompatible construction targets while retaining ordinary picking. A`map/snapIndex.ts:53–61`, A`map/trackSnap.ts:513–530`. |
| Flyovers | Works | Follow connected branches at a three-ended joint. Generated geometry still goes through normal validation. S`wasm/flyover.rs:318–355`, S`net/validate.rs:278–283`. |
| Crossings | Small | Copy searches and alignment shifts remain. With disjoint spans, ordinary centre lines cannot intersect across the cut. Check removal as planned in L8. S`cross.rs:200–231,287`, S`net/derive.rs:612–615`. |
| Draw alongside | Works | Follows connected pieces through ports. S`wasm/beside.rs:425–447`. |
| Parallel track and platform clearance | Real | Candidate grid, wrapped projection and lateral measurements must agree. S`net/stations/beside.rs:42–58`, S`net/paths.rs:477–493`, S`net/spread/lanes.rs:108–127,217`. |
| Parallel strokes and pairing | Real | Wrapped lateral placement meets raw point separation. Don't pair across the cut. S`wasm/polylines.rs:446–455,628–656`, S`wasm/stroke.rs:461–474`. |
| Broken-line gap report | Real | Raw pruning and final distance, but shifted intersections. A nearby break can be reported as thousands of kilometres. Suppress that diagnosis across the cut. S`wasm/gap.rs:432–443,494–509,535–537,981–997`. |
| Passage drawing | Small | A bridge's endpoints are held together. An existing passage cut by a later move needs consideration too. A`map/network.ts:407–416`, A`map/networkStations.ts:763–766`. |

**On the edge:** I haven't established that every parallel-track candidate can be excluded at one shared search, or that platform and offset rail extents always stay inside the stored spans. I found no demonstrated crash. I cannot certify crash freedom by reading.

## 2. Refusing the closing object

- **Track.** Preview and commit enter at S`wasm/draw.rs:294,760`. After trying to move the seam, vertices run on the short way and leave the allowed interval, producing `OutsideWorld`. S`net/store.rs:60–61,1021–1032`, S`net/validate.rs:278–283`, S`wasm/seam.rs:64–78`.
- **Rail line.** A line needs connected live pieces and legal steps. No direct step across the gap exists. A route round the other way remains legal. S`net/validate.rs:653–670`.
- **Bus.** Every consecutive pair is checked before measuring the route. Refusal is `LinePath`. S`bus.rs:740–745`, S`wasm/bus.rs:44–49,64–71,451–456`.
- **Building.** Every side including the closing side is checked. Refusal is `BuildingCorners`, before payment. S`building.rs:364–367`, S`wasm/buildings.rs:37–46,59,106`.
- **Undo/redo.** Already asks for room. Recheck the short-gap choice here. S`wasm/edits.rs:1414–1417`. Existing generic refusals don't explain the ring.

## 3. Will riders walk?

**At 180, not reliably.** L2 explicitly records that the market has no walk across 180. `trainworld/docs/world.md:128–134`.
City packs can see across it through `fromLonLatNear`. A`game/cities.ts:93–95,115–117`, A`workers/demandWorkerTools.ts:106–121`.
The station cluster grid still subtracts raw folded x. So do the demand merge grid, transfer search and walk times. A`workers/demandClusters.ts:132–145`, D`api/service.rs:57–71,122–123`, D`kernel/search.rs:407–425,448–464`. **Real change.**
**Elsewhere**, folded positions are neighbours in ordinary demand coordinates, so I expect the walk to work within reach, unless explicitly separated. The planned folding itself is still outstanding at A`workers/clockDemand.ts:446,820`. The limit is D`kernel.rs:402`, with bus exceptions at D`network.rs:162–166`.
**One complex?** Normally no across either cut. Raw x defeats both the 100 m centre and 50 m platform rules. Existing links or shared station identity can still unite them. S`complexes.rs:13–17,94–101,185–199`. A walk alone needn't make a complex.
Making them one complex just to force demand through would give the wrong walk time at 180. D`kernel/search.rs:433–453`.

## 4. Both sides in view

**At 180**, L3 already draws and picks both sides in a close view. `trainworld/docs/world.md:136–141`, A`map/geo.ts:84–92,166–184`.
**Elsewhere**, real work overlaps L5. The anchor's round-view decision specifically tests 180. Drawing and picking must choose the same visible copies even when the network cannot move away. A`map/geo.ts:169–174`, A`map/snapIndex.ts:53–61`.
**Trains** never traverse this gap. No special train joint is needed. Verify adjacent samples stay together when the anchor turns, including bends and the opposite side of a wide view. A`workers/clockMain.ts:91–112`, A`map/network.ts:407–415`, A`map/trainEval.ts:72–77,139`.

## 5. Smaller gaps and no gap

300 m is a maximum walk, not a minimum opening. A 30 m gap qualifies if the stations actually lie within walking distance. Below 100 m, demand merging and complex membership can disagree.
A positive opening must survive millimetre rounding of the midpoint. S`net/seam.rs:245`, S`params.rs:1355–1358`. At zero width `widest_gap` returns `None`. Refuse the closing piece. Track may approach from both sides without joining. A load's fallback to 180 is no proof that an entirely occupied ring is safe.

## 6. Size and wording

I estimate **300–600 additional production lines, 3 landings plus tests**, beyond plan 2. Low confidence. Roughly 80–150 for gap choice and refusals, 120–250 for demand and complexes, 100–200 for tools and map verification or changes. Keep the ordinary L5 and L8 work out of this count.
Suggested refusal: **“Track can’t go all the way round the Earth, but riders can walk up to 300 m between stations.”**
This gives the alternative without an instruction, following `trainworld/docs/text-style.md:126,130–136`. Use the game's formatted distance. Draft only, no text pass run.

**VERDICT: NOT SMALL — later landings after plan 2.** The walk is the simplest model. The market's missing walk at 180 is the strongest reason to keep it separate.

## For whoever plans it (track lead, 12-29; a guess at the size, recount with the plan)

**Superseded 12-29 by `T-8265-plan.md`, a simpler rule in one landing. Points 1 to 3 are no longer the plan.**

1. The short gap is never at 180 itself, so demand sees both stations as ordinary neighbours and the walk needs no work for the ring. Two stations
   a walk apart over 180 get no walk, with or without a ring: accepted for plan 2 (orchestrator: hardly anyone builds that; write it in world.md).
2. The opening between everything on both sides is at least 60 m on the ground: over the complexes' 50 m between platforms, and platforms of 40 m or
   more put the centres over 100 m apart. So no pair is a complex wherever the cut is. The planner checks each reach of parallel track, strokes and platform clearance against it.
3. Left: choosing the gap with its refusals; passages, snapping and the gap report not offered across the cut.
4. The pair laid by itself: end to end the centres are the opening plus one platform length apart, so 60 m and a 300 m walk allow platforms up to
   240 m. Longer ones need another answer, such as the two stations side by side.

Order: T-4248's landings 1 to 8 with the 6 km rule, then this gap, then the pair laid by itself (T-4248-auto-gap.md).
