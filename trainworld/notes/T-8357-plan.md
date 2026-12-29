# T-8357 plan: stations are drawn by one loop, flags have names

**After the check (12-29):** follow section 6 of notes/T-8357-check.md, its points win over the text below: the flag constants also replace the copies in lineAhead.ts, pieceAhead.ts and logoNetwork.ts; the unused `fault` import goes; run t4153-net.mjs on master first and give both results; if a planned station move or a wedge isn't found in 2 runs, stop and say which shape you need.

Read from master on 12-29 (031b352c6); nothing was run. Source: notes/code-health-2026-12-29-drawing.md, findings 2, 4 and 6.

**Worth doing**, about 75 lines fewer. Checking the flags turned up a dead one, the best part of it: step 1.
**The rule afterwards:** stations drawn apart from the network's own are uploaded by `uploadRawStations` and drawn by one
loop. Each station flag has one name, in stationGeometry.ts, and each is read by something.

## Claims checked
- Three equal draw blocks (`standVao`, `movePlanStVao`, `planVao`) and three equal wedge tests in `stationsPass`: right.
- `planVao`'s upload in `setNetwork` is `uploadRawStations` written out again: right. `extraVao` differs: its selection buffer
  is written later, so it stays.
- Flags 2 and 8 have local copies (movePlan.ts, stationAhead.ts) and stand bare elsewhere; overlay.ts's hook has no user: right.
- **Not in the finding:** flag 4, "a line runs through this station", is written and nothing reads it, in the shaders or the
  app. networkStations.ts keeps a whole set for it (`lined`), patched on every edit, only to write that number.
- Cutting the 487-line `stationsPass` into helpers: **dropped.** They would take a dozen of its values each and remove nothing.

## Steps

1. networkStations.ts: delete `lined`, `linedNew` and their patching, the flag, and `linedNew` in the test for `stDirty`.
   network.ts: delete `cache.lined`. Other causes that make a station dirty stay: its ways' order (`waysNew`), its stops
   (`counted.stops`), its edges.
2. checks/t4153-net.mjs: its self-tests `lined` and `st-lined` plant faults in what step 1 deletes, so both go, with their scene
   and header lines. The check itself, patched network against one built whole, byte for byte, stays as it is.
3. stationGeometry.ts: export `ST_SHARED = 1` (more than one line stops), `ST_BLUEPRINT = 2`, `ST_OFF = 8`, `ST_DOUBLE = 16`. Use
   them in networkStations.ts, movePlan.ts (which also stops setting 4), stationAhead.ts, rendererDraw.ts, rendererHidden.ts,
   rendererSelect.ts and the station and platform shaders. The strokes' own flags in the same shader file (lines 420-626)
   are other numbers with the same values: leave them.
4. renderer.ts, `setNetwork`: `[planVao, planLineTex] = this.uploadRawStations(ps, this.res)`.
5. rendererDraw.ts, `stationsPass`: one loop over the three (count, box list, line texture) in today's order: stand-ins,
   planned moves, planned platforms. One helper goes through the wedges visible in a pass, for rim, fill and platforms.
6. overlay.ts: delete `onMovingFrame`, `lastMapFrame` and the clock read on every map frame that fed them.

Lines, my estimate: networkStations.ts and network.ts -30, rendererDraw.ts -30, renderer.ts -11, overlay.ts -7, names +3.

## What must stay the same: every pixel, and every drawn number but flag 4

- `npm run check --prefix trainworld/app`, and `test:ts` for stationWidth, networkEval, curvedTerminus and crossoverPick.
- `node trainworld/checks/t4153-net.mjs 2 12 nyc` (about 2 minutes by its header; it needs the tree's WASM,
  `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`). If a patched station differs from a whole one, a real input
  was marked only through `linedNew`: name it and mark it itself.
- One game run, a screenshot each: a planned station move beside built stations, and a station with a wedge.
- Expected results: none changes but the two self-tests removed in step 2. No new test. Edit time: one patched pass fewer.
- Docs: none. Player: notices nothing, so no strings and no changelog line. About 45 minutes. Astra.
- Waits for T-8356 (both edit rendererShaders.ts, which has one line to spare until then). t7791 changes another part of
  renderer.ts. No other open tree touches these files.

## Production files

- `trainworld/app/src/map/networkStations.ts`
- `trainworld/app/src/map/network.ts`
- `trainworld/app/src/map/stationGeometry.ts`
- `trainworld/app/src/map/movePlan.ts`
- `trainworld/app/src/map/stationAhead.ts`
- `trainworld/app/src/map/rendererDraw.ts`
- `trainworld/app/src/map/rendererHidden.ts`
- `trainworld/app/src/map/rendererSelect.ts`
- `trainworld/app/src/map/rendererShaders.ts`
- `trainworld/app/src/map/renderer.ts`
- `trainworld/app/src/map/overlay.ts`
- `trainworld/app/src/map/lineAhead.ts`
- `trainworld/app/src/game/pieceAhead.ts`
- `trainworld/app/src/map/logoNetwork.ts`
