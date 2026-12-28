# T-8172 plan: a lead is drawn as track, and a track that only leads reach ends where they do

**Call made mid-build, 12-28 18:19 (orchestrator, to t8172):** Three runs of single_track_with_loops_joins_and_stands_on_its_rails without a pass: no fourth run before you know the cause. Write down, from the code and the three outputs, what the test expects, what it got, and whether your change or the test's scene is wrong. If it is your code, fix it and run once. If it would need a changed expected result, stop and ask with question.py. If it fails the same way on master, say so and go on.

**Call made mid-build, 12-28 18:44 (orchestrator, to t8172):** Opus reviewed the diff: VERDICT FIX 1, 2, 3, 4, C:\Users\anita\projects\maps\artifacts\trainworld\review\t8172-T-8172-code-written-20261228184127653445-opus.md. I agree with all four, take them. The shape to aim for, one fact in one place each: 'this piece is drawn track by track' is stored once on the edge entry, and railLook, tracksOf's cache key and the speeds read it; 'this lead is built' is worked out once in polylines.rs from both pieces and neither track being planned, and both the row's column and closes read it; the lead is drawn by the line's own rule (stored_at(s) of the reached track plus the offset difference fading to 0 over the reach), so lead, line and cut track meet exactly. If the reviewer is wrong somewhere, say why in the report with the code. Take the two uncounted points too if each is a line or two: the stale turnback: false in bandConstants.test.ts, and aheadStrokes copying the leads. Then everything left, in this order: the Rust test and check, test --full once, WASM, edit-work on typical, typecheck, one game session for the pictures (Boston at zoom 18 and an ordinary merge, before and after, saved in artifacts/trainworld/scratch/t8172/, for Anita), gates, one changelog item. A world run holds 5 cores, so builds queue a little. Report with Fate: done.

**Checked 12-28 (notes/T-8172-check.md, simplest, pass with fixes); its item 6 counts as part of this plan:** (1) a lead at a
piece's b end runs b to a, so reverse it for `segsOn`, and make `src` an array before pushing a lead's entries; (2) `railLook`
asks whether strokes are drawn track by track, not `!lp.more?.length`; (3) column 2 of `rail_polylines_in` holds the closed
track's `tr.key`, and the game run finds the merge through `state.render.edgeRails`.

Written 2026-12-28 against master 210d47670, with T-8019's tree (`.tw-trees/t8019`) read beside it. Nothing was run. Each cause is marked read (in the code) or inferred.
T-8170 is a different fault (a pretend second track at a station) with its own plan. One rule doesn't cover both.

A "lead" is the 40 m diagonal the sim sends where two track ends that a train can move between don't meet (`Network::leads_at`).

## Cause
1. **Gray rails on top of the line (read).** Leads aren't in the map's track strokes. They have a stroke set of their own (`leadStrokes`, `F_TURNBACK`, `rnd.turnback`), and `strokesPass` draws it after `trackStrokes()`, which has already drawn the lines. `trackStrokes(cap)` does the same through station boxes. T-5198 put track under lines for every other track; this set was left out.
2. **The bare stub (read, and it matches `ordinary-merge-master-0.png` and `boston-tree.png`).** `rail_polylines_in` sends every track over its whole piece. Where a track's end is reached only by leads, no train runs its last 40 m: they leave it along the lead. A line's row follows the lead (`lead_ends`), so nothing covers that end.

It is every such merge, not only Boston's: a passing loop's end has the same two faults.

## The rule
**A lead is track, drawn like the rest of it. A track's end that trains reach only over leads is drawn from where the leads meet it.**

- Nothing simpler works. Moving the one draw call fixes cause 1 only. Cutting the stub alone would leave a 40 m hole at zooms where leads are hidden today ("close in only", the shader's lane mode test). Drawn as plain track, the lead fills it at every zoom.
- Not chosen: bending the track's own rail onto the lead. R4 says a rail's path is its own stored profile, and `check_i5` holds every rail row to `track_pos_at`. Picks and the track tool also need the real end, so a player can still extend it. The rail rows stay whole. Only the bare stroke is cut.
- Track rules: 0 rows added, 0 removed, none reworded. R4, R9, R37 and R38 are enforced.

## The change
**Sim**
- `drawn.rs` `Lead`: gains the track it reaches (it holds only that track's offset today).
- `ends.rs` `leads_at`: fills it in.
- `wasm/polylines.rs`:
  - `rail_polylines_in`: a lead row's key column (always -1 today) names the track it closes, else -1. Its way column (always 0 today) says at which end, 0 a or 1 b. The stride stays 11.
  - A lead closes a track when every end that track's end moves to (`reached`) has a lead onto it along its own piece. One direct meeting, or one move whose lead runs along the other piece, and it closes nothing.
  - A built track is closed only by built leads, so it keeps its end until Construct.
  - `lead_ends`: may match on the reached track in place of comparing offsets. Do it only if every test stays as it is.

**App**
- `railPolylines.ts` `PlaneRails`, `railsByPiece`, `sameRails`, and `protocolState.ts` `EdgeRails`: per lead, the track and end it closes, or none.
- `networkEdges.ts` `buildEdges` (`piece`), strokes only:
  - A piece with a closed end draws its tracks one by one, as a piece pushed apart by a station does. The closed track starts at the lead's far point (`fractionAlong` gives the place; `windowPoints` in networkLines.ts cuts, exported or moved beside `segsOn`).
  - Each lead is then added to the piece's own strokes as one more single track: the piece's flags, `F_FADED` when the lead isn't built (as today), no way look, and its `src` from `segsOn`, as further tracks have.
  - `lpts`, `lane`, `more`, `rails` and `edgeDraw` stay whole. `clockPatch.ts` works `edgeDraw` out again with `isApart`, so `isApart` must not change.
- A busway draws no leads: it is one road over both lanes.
- Remove the old set (Deletes).

## Who reads what moves (grep on master)
```
leads:      networkEdges.ts:291 leadStrokes; clockMain.ts:482 worldRails; railPolylines.ts:101-113; trackWorld.test.ts:23 (fixture)
lead rows:  polylines.rs:124 rail_polylines_in, :986, :1205; service.rs:748, :861; snapshot.rs:194 track_rows (its own 6 numbers, unchanged)
rail rows:  clockMain.ts:379, :497, :512; movePlan.ts:54, :68 (tracks only); stations.rs:441; move_plan.rs:707, :806; held-saves.mjs:75
lead rows in tests: spread_tests.rs:2890; T-8019's part of polylines_tests.rs
turnbacks:  networkStations.ts:280, :390-399, :736; network.ts:110, :139, :291, :422, :429, :446; networkTypes.ts:48, :369;
            renderer.ts:89, :816; rendererDraw.ts:415, :481; rendererShaders.ts:441-515; strokeWidth.test.ts:814
track strokes, by edge id: pick.ts:480, :565; lineAhead.ts:388-404; renderer.ts:818, :820 (first and last flags)
```
Owner of "which track a lead closes": `rail_polylines_in`, for all of them. `renderer.ts:818` reads the last stroke's blueprint flag: a lead takes its piece's flag, so that holds.

## The same fault elsewhere
- **Trams, high speed, monorail, maglev:** same path, fixed by it. A lead now also takes its track's look (tram width, high speed's stripe) in place of plain gray.
- **Buses:** busway leads go, above. **Cable cars:** a cable can't branch, so none.
- **Waypoints and stops:** neither draws track. Nothing to do.
- **Dark mode:** the same strokes with that theme's colors. Nothing of its own.
- **Schematic:** no file under `app/src/diagram` reads leads or rail rows. Nothing to do.
- **Level, Speed, Profit and Direction views:** a lead gets its piece's color, as its track does.
- **The track tool's ghost and a pending move** (`preview_route_pieces`, `movePlan.ts`): these never drew leads and keep whole tracks. Left alone.

## Deletes
- `networkTypes.ts` `F_TURNBACK`, `NetworkBuffers.turnbacks`
- `networkEdges.ts` `leadStrokes`, `StrokeLog`, `sameCalls`, `StrokeAdd`; `trackStrokes.ts` `worldStrokes` (no other caller)
- `network.ts` cache `turnStrokes` and the `turnbacks` handling; `networkStations.ts`' lead step
- `renderer.ts` `turnback`; both `rnd.turnback` draws in `rendererDraw.ts`; every `turnback` term in `rendererShaders.ts`
- `strokeWidth.test.ts`' turn-back width case

## What the player will see
Where tracks merge, the line runs over its rails and no loose piece of track sticks out between them. Without a line, the track itself is a clean Y. Zoomed out nothing changes: the two are 4 m apart. Hovering a diagonal now picks its piece of track.

**Not asked for:** none that needs a yes. The tram and high-speed look of a lead follows from the rule.

**Goals:** none less true. Track 7 reads "Every crossover mark is a real crossover you can select and delete"; it doesn't say that all drawn track is real, as the brief put it. Lines 4 comes nearer.

## Edit time and derived state
- One look over a node's ends per lead already found. No scan, no skipped cache. The app loses a pass over every edge on every build (`leadStrokes` with `sameCalls`); leads are made again only with their piece, through `railsGiven`.
- Derived state: none new, one cache fewer (`turnStrokes`).

## Must be on master first
- **T-8019, required:** `ends.rs#leads_at`, `drawn.rs#lead_len`, `polylines.rs#lead_into`, and its test, which this extends. Without it Boston has no leads.
- **T-7911 landing 1, not required:** it owns `networkLines.ts#*`, where only `windowPoints` would be exported. If it is still out, move nothing there and cut in `networkEdges.ts`.
- **T-7911 landing 2** holds `wasm/polylines.rs#*`. Land this before it starts or after it is in, never beside it.
- **T-7883 stage 4 and T-8140:** no shared function. T-8140 changes no map drawing at all (`terminal_whys`, the hover). Stage 4 touches `snapshot.rs#cable_towers` and tool files.
- **T-8180 (maglev look):** also changes `STROKE_VS` and `networkTypes.ts`. Whichever is second rebases.

## Tests: what fails today
1. `polylines_tests.rs` `single_track_with_loops_joins_and_stands_on_its_rails`, extended (R9 and R37 have five tests each, so no new one). In T-8019's joint: with both moves, both leads name the third single and its joint end; with one move, the lead names the track it reaches; a passing loop's end names the loop's second track; a single joined to double track that carries on names none. Fails today: the column is always -1.
2. `trackWorld.test.ts`, extended: a double with one lead that closes a track. The track strokes hold the lead, and the closed track's stroke starts at the lead's far point. The same lead closing nothing leaves both tracks whole. Fails today: no lead is in the track strokes.
3. One game run, two pictures at zoom 18, against the ones in `artifacts/trainworld/scratch/t8019/`: Boston at node 8427 (`boston-tree.png`) and the ordinary merge (`ordinary-merge-master-0.png`; `check_ordinary_merge.mjs` finds it through `net.turnbacks`, which is gone, so use its place).

## Production files
- `trainworld/sim/src/track/drawn.rs#Lead`
- `trainworld/sim/src/track/ends.rs#leads_at`
- `trainworld/sim/src/track/wasm/polylines.rs#rail_polylines_in#lead_ends`
- `trainworld/sim/src/track/wasm/polylines_tests.rs#single_track_with_loops_joins_and_stands_on_its_rails`
- `trainworld/app/src/workers/railPolylines.ts#PlaneRails#sameRails#railsByPiece`
- `trainworld/app/src/workers/protocolState.ts#EdgeRails`
- `trainworld/app/src/map/networkEdges.ts#buildEdges#leadStrokes#StrokeLog#sameCalls`
- `trainworld/app/src/map/networkStations.ts#buildStations`
- `trainworld/app/src/map/network.ts#networkStepsFrom#newNetCache`
- `trainworld/app/src/map/networkTypes.ts#F_TURNBACK#NetworkBuffers`
- `trainworld/app/src/map/trackStrokes.ts#worldStrokes`
- `trainworld/app/src/map/renderer.ts#NetworkRenderer`
- `trainworld/app/src/map/rendererDraw.ts#strokeDraws#strokesPass`
- `trainworld/app/src/map/rendererShaders.ts#STROKE_VS`
- `trainworld/app/src/map/trackWorld.test.ts#*`
- `trainworld/app/src/map/strokeWidth.test.ts#*`
- `trainworld/docs/ui-map.md` ("Single-lead crossovers": rewritten to the rule)

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, then `agent_cargo.py wasm`
- `npm run test:ts --prefix trainworld/app src/map/trackWorld.test.ts`, and the same for `strokeWidth.test.ts`
- `npm run check --prefix trainworld/app` (for a Gemini builder the orchestrator runs it)
- the game run above

**Stop rule:** stop and report if a test other than T-8019's part of the one above needs a new expected result, if a rail row's points would have to change, or if the Boston or ordinary picture still shows a stub or a hole after two tries.

**Changelog:** `--area schematic --fix`: "fixed bare rails drawn over a line where tracks merge"

**Estimate:** 80 minutes, a guess from the size: about 60 lines added and 90 removed, 11 code files. If it runs over, land the app's draw order and deletes first (a lead as plain track, no cut) and the cut second. **Builder:** Gemini Neon.

VERDICT: simplest
edit time ok
derived state: none (one cache removed)
visible: as asked
