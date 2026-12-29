**T-4248 — Keep the limit.** The plain-track fallback is substantially more work than another choice in `pick_seam`.

I read `trainworld/notes/T-4248-plan-2.md` and searched/read the sim and app at `origin/claude/t-4248-l3`, commit `f692d0316`. No changes, builds or tests.
**Simplicity first.** The present model has one place per node and one plane per network. The proposal introduces two valid places for the same joint. A clear 12 km strip cannot prevent that. A piece can be 500 km long (`trainworld/app/src/map/toolParts.ts:85`), ending at a complicated junction far outside the strip.
The branch still has seam movement enabled only in tests (`trainworld/sim/src/shared/frame.rs:71`). I distinguish existing machinery from the remaining planned work.

### 1. Reader inventory
**38 reader groups found — 14 work already, 12 small changes, 12 real changes.** Counts group callers sharing a calculation. These are static-review classifications, not a proven exhaustive call graph.
Paths below use **S** = `trainworld/sim/src/track/` and **A** = `trainworld/app/src/`.

**Works already (14)**
1. Piece shape runs continuously from A. S`net/store.rs:1021–1032`.
2. Shifted rail ends use the short direction. S`net/rail_end.rs:164–182`.
3. Length, terrain fit and running time use folded geometry. S`net/seam.rs:278–297`, S`net/derive.rs:143–152`.
4. Speed limits use fitted pieces and chainage. S`net/store.rs:55`, S`wasm/limits.rs:23`.
5. Path connectivity uses node IDs and sides. S`net/store.rs:1044–1050`, S`net/validate.rs:657`.
6. Circuit search and returning to the start use IDs. S`net/cycle.rs:1058,1244`, S`net/validate.rs:881–896,984`.
7. Projection and lateral placement already wrap. S`net/paths.rs:477–493`.
8. Port ordering wraps the difference from the node. S`net/derive.rs:459–476`.
9. Piece cutting starts from continuous geometry. S`net/paths.rs:857–883,996–999`.
10. Move-plan fitting unwraps successive vertices. S`net/move_plan.rs:511–514`.
11. Track rebuilding and kind upgrades unwrap vertices. S`wasm/rebuild.rs:455–463,774,972`.
12. Whole-piece deletion identifies pieces by ID. S`wasm/links.rs:85–88,657–675`. Joining survivors is separate below.
13. Individual rail drawing samples one piece. S`wasm/polylines.rs:123–136`.
14. Save coordinates already fold. S`save.rs:642–643`.

**One small change each (12)**
15. Proposed edge geometry needs the same unwrap as stored edges. S`world/join.rs:10–16`, S`net/rail_end.rs:337–348`.
16. Straight-joint tests subtract the neighbouring corner directly. S`net/rail_end.rs:303–310`.
17. Joining surviving pieces concatenates different copies. S`world/join.rs:21–37,109`.
18. Drawing alongside several pieces does likewise. S`wasm/beside.rs:313–333`.
19. Branch direction and station stub extension mix ends and corners. S`wasm/draw.rs:184–191,253–260,1602–1604`.
20. Flyover departure compares a probe with the previous end. S`wasm/flyover.rs:355–365`.
21. Platform orientation before fitting uses raw node differences. S`net/stations.rs:212–218`.
22. Related-line route samples append without aligning copies. S`wasm/related.rs:51–77`.
23. Paired train positions wrap separation but average raw x. S`wasm/service.rs:835–842`.
24. Train bend detection interpolates raw positions. S`service/bends.rs:32–45,81–89`.
25. Rail continuity checks would report false breaks. A`workers/railPolylines.ts:471–475,490–491`, A`map/drawnJoins.ts:96–104`.
26. Demand positions need the already-planned folding. S`wasm/demand.rs:36–42`, A`workers/clockDemand.ts:446,820`. No extra ring-specific demand work expected.

**Real changes (12)**
27. Seam eligibility, including plans, crossings and ramps, before load-time derivation. S`net/seam.rs:156–180,223–227,250–259`.
28. Construction, preview, refusal and retry must distinguish permitted crossings. S`wasm/seam.rs:64–78,102–128`, S`net/validate.rs:278–283`.
29. Reshaping moves neighbouring joints using mixed coordinates. S`wasm/edits.rs:568–584,638–658`.
30. Node movement rotates corners and constructs leads against the far node. S`wasm/edits.rs:1227–1264`, S`wasm/stroke.rs:657–664`.
31. Route construction homes each input separately and chooses direction from it. S`wasm/draw.rs:293–294,759–760`, S`wasm/route.rs:1490–1495`.
32. Gap finding prunes candidates and measures rails in different copies. S`wasm/gap.rs:250,308–320,509–536,570–571`.
33. Crossing and terrain/road spatial queries need consistent coverage beyond the new cut. S`cross.rs:214–231`, S`net/derive.rs:613`, S`net/edit.rs:829–830,865–885,910–917`.
34. Paired strokes measure and average two rails, including different pieces. S`wasm/polylines.rs:66–78,453–455,628–656`.
35. Map geometry and node positions must agree across independently drawn pieces. A`workers/clockMain.ts:468–479`, A`map/networkStations.ts:376–395`, A`map/networkLines.ts:419–450`.
36. Train samples, bend offsets and partial updates need continuous intervals. A`workers/clockMain.ts:91–115`, A`map/network.ts:407–415`.
37. Picking, snapping and dragging must use the displayed copy. A`map/snapIndex.ts:229,279–293`, A`map/trackSnap.ts:168,513–530`, A`map/edgeEdit.ts:140–155`, A`map/nodeDrag.ts:178–183`, A`map/trackDraw.ts:635–639`.
38. Load and undo must reproduce a legal cut or handle its absence. S`world/load.rs:70–77,792–794`, S`wasm/edits.rs:1414–1417`, S`net/seam.rs:185–219`.

### 2. Could one rule cover them?
Only partly. S`net/rail_end.rs:337–348` is the natural place for continuous piece vertices. S`net/rail_end.rs:330–334` already hands out the end in the piece's copy. The remaining question is **which piece's copy** when two meet. A full lap necessarily finishes one world width from its start in continuous coordinates. No single stored node position resolves every reader.

### 3. What players would see — inferred
- **Round and round.** Routing should work. A train can jump or its stroke separate at the joint unless sampling and drawing agree.
- **Parallel tracks.** Two rails belonging to one piece are easier. Independently laid pieces facing opposite ways can have a world-width apparent separation or a midpoint half a world away.
- **Planned station.** Moving the seam first is necessary. With no other eligible strip, the station or other edit must be refused even though the ring already exists. S`wasm/stations.rs:152–187`.
- **Load.** The current fallback is 180 (`S net/seam.rs:259`). It need not be plain track. Crossing and ramp eligibility before derivation is **on the edge** because I haven't established that stored records alone suffice.

### 4. Cost and risk — estimate
Approximately **600–1,200 additional production lines, 4–6 landings**, plus tests, relative to completing plan 2. Low confidence. Some of the planned deletions at `trainworld/notes/T-4248-plan-2.md:79` would have to stay. Zero risk elsewhere is unproven because fitting, edits, sampling and map caches are shared.

### 5. Verdict
A round-the-world railway would be lovely, but this shortcut makes ordinary track joints behave differently whenever the map's invisible cut passes through a piece. Even a station hundreds of kilometres away can be affected. I'd keep the gap for this release and treat unrestricted rings as a separate design decision. The existing empty-gap rule removes that entire class of problems.

VERDICT: FAIL - redo simpler: keep one continuous plane per network and put its seam only in an empty gap.

## A changed rule for the later task (track lead, 12-29; by reading, not counted)

Split the piece at the cut with a hidden plain joint in the middle of the clear 12 km. Every piece then lies on one side of the cut and every
real joint has one place, however far away or complicated. The only joint with two places is the hidden one: straight through, two ends, nothing within 6 km.

- The split exists: `add_point` puts a plain node on built track, shape unchanged, lines still running.
- One new rule for shapes: a piece ending at the cut takes its other end's copy.
- The joint is stored, so a load knows where the cut was (reader 38). Moving the cut joins the two halves again.
- Probably smaller or gone: readers 17 to 20, 29 to 34, 37. Still there: 22 to 25, 34 to 36 (strokes, paired rails, trains passing the joint), 27 and 28 (choosing the place), and moving it.

First step of the later task: recount with this rule. Before it ships: a line all the way round the Earth, run with the cut in two different places,
has the same riders (Anita asked on 12-29 whether passengers can cross the cut).

## Settled with Anita (12-29, through the track lead)

A network can go all the way round the Earth; one line doesn't have to ("i just want peoples *networks* to be able to go around the entire world").
So nothing crosses the cut, and the gap may be as short as a walk between two stations: track ends at a station on each side, riders change on foot.
The full ring for one line and the hidden joint above are dropped. The count for the short gap: notes/T-4248-walk-gap.md.

She added (12-29): "ideally players would be able to just draw a track across and it would automatically build this sort of setup so that they dont
have to think about it lol." Counted apart in notes/T-4248-auto-gap.md, so the walkable gap can go in first.
