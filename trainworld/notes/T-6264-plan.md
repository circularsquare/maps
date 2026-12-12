# T-6264 plan: packed row columns read by name, not number

**Plan check (notes/T-6264-check.md): PASS WITH FIXES.** Its gaps list is part of this plan: apply each item (extra readers, files, deletes and done-command fixes) as if written here; where it corrects a file or function name, the check wins.

Written against master 3fab14956 from the Fable survey (artifacts/trainworld/claude-reviews/refactor-survey-2026-12-12.md #1). Paths are under `trainworld/`. Nothing here was run.

## The survey's claims, checked
- `app/src/workers/infoRows.ts` names every column: right (EDGE_COL :6-17, NODE_COL :21-32, LINE_COL :36-51).
- "Only capLoad.ts uses them": **corrected.** EDGE/NODE/LINE_COL are read by capLoad.ts, capLoad.test.ts and checks/t2935-held-count.mjs; HELD_COL also by ui/inspector/LineInspector.tsx:135-162; PICK_COL by map/stationTool.ts.
- About 70 bare reads in 14 worker files: right in size. 76 matches of `row[i + n]` over 20 files; the info-row ones are 15 worker files (list below). clockDemand.ts:868, clockWordPieces.ts:26, clockPatch.ts:116: right. clockMain.ts's `info[k + n]` (:685) is `crossings_info`, another answer: out of scope.
- Cargo test at sim/src/track/wasm/snapshot.rs:709-717 (`t5113_ts_wasm_stride_and_price_parity`, :689) checks strides and two HELD_COL keys: right. Row builders `edge_info_into` :766 and `node_info_into` :782: right; `lines_info` is :267-301 (the survey left it out).

## Simplest model and invariant
- **Invariant:** every read of an `edges_info`, `nodes_info` or `lines_info` row past its id names the column from EDGE_COL, NODE_COL or LINE_COL, and a cargo test proves each named column holds what the Rust builder writes there.
- infoRows.ts is already the one owner; this only routes the readers through it. Nothing simpler: a generated TS file is more machinery, and a reader object per row would allocate in stateRows' walk over every edge and node.
- The id at offset 0 stays `row[i]` (a row starts at its id); the triple columns read as `COL.tph + k` (`lineRowOf`'s `t3` takes `LINE_COL.tph`, `.roundTrip`, `.trains`, `.delay`).
- Node flag bits (`ni[i + 6] & 1`, `& 2`, `& 16`, `>> 2 & 3`) keep their bit numbers: only the column becomes `NODE_COL.flags`.

## Readers, from a search (owner: infoRows.ts)
- clockDemand.ts:333-334, :521, :601, :604, :868, :891, :911, :918
- clockEdits.ts:49, :407, :566, :736; clockGround.ts:492, :737; clockMoney.ts:168-169; clockPatch.ts:116; clockPatchLines.ts:52
- clockSaveOpen.ts:169-170, :204, :207; clockState.ts:140; clockWordLines.ts:21; clockWordPieces.ts:26
- lineProfile.ts:137, :188; regions.ts:123, :133, :150, :159
- stateRows.ts:387-388, :414, :476, :498, :501, :607, :629-631, :640-641, :771-779, :897, :966, :971
- stateRowsParts.ts:285, :291-296, :479-481, :494, :501, :506-521, :527-531, :538-541
- Tests that build fake rows: clockPatchLines.test.ts:88-91, clockWordPieces.test.ts:37-39 (write through the tables too).

## The test
Extend `t5113_ts_wasm_stride_and_price_parity` (no new test):
- a `parse_cols(src, obj)` beside `parse_col` returning every key and index;
- for each of the three tables: the columns cover 0..stride once, the four triple LINE_COL columns taking 3 each;
- on the fixture it already builds (1 edge, 2 nodes, 1 line, colour 0x1f77b4, dwell 30, turn 300): each plain-field column of the live row equals the world's field (edge id, a, b, tracks, built, length, cost; node id, x, y, ports, platform, built, heading; line id, colour, ok, running, broken, cars, dwell, turn). Each assert's message names the fix ("update EDGE_COL in app/src/workers/infoRows.ts").

## Deletes
- Nothing but the bare numbers. No new file.

## What the player will see
Nothing. Every read gets the same number from the same place.

## Edit time and derived state
- Edit time ok: a constant property read on a frozen object, inlined by the JIT; no new loop or call.
- Derived state: none.

## Production files
- app/src/workers/stateRows.ts#begin#edges#walkEdges#nodeRead#walkNodes#complexesDiffer#lines#newLineRow
- app/src/workers/stateRowsParts.ts#lineIssue#lineRowOf#edgeRow#edgeSame#nodeOwnOf#nodeRow#nodeSame
- app/src/workers/clockDemand.ts#stationGeo#buildSnapshot#stationsKey#complexOfNodes
- app/src/workers/clockEdits.ts#hsrShare#applyInner#stepPastedNames
- app/src/workers/clockGround.ts#blueprintPolylines#masksForLoaded
- app/src/workers/clockMoney.ts#regionLines; clockPatch.ts#patchOutside; clockPatchLines.ts#movedPaths
- app/src/workers/clockSaveOpen.ts#drawSummary; clockState.ts#runTail; clockWordLines.ts#colourOfLine; clockWordPieces.ts#table
- app/src/workers/lineProfile.ts#lineProfile; regions.ts#sync#syncTouched
- app/src/workers/clockPatchLines.test.ts#*; app/src/workers/clockWordPieces.test.ts#*
- sim/src/track/wasm/snapshot.rs#t5113_ts_wasm_stride_and_price_parity

## Done command and tests (budget: App logic)
- `npm run check --prefix trainworld/app`
- `npm run test:ts --prefix trainworld/app src/game/capLoad.test.ts`, then the same for `src/workers/clockPatchLines.test.ts`, `src/workers/clockWordPieces.test.ts`, `src/workers/stateRowsParts.test.ts`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/boot-smoke.mjs --city nyc` (the one game run)
- `node trainworld/checks/gates.mjs --change refactor`
- No benchmarks.

## Estimate and builder
- Similar: T-5815 (the HELD_COL fold plus parity test, +93/-73 lines) ran launch to landing in about 95 min with review; this is more sites but each is one token. About 80 lines touched: **45-55 min**.
- Builder: Neon (gemini-4-neon-medium) until 04:02, Astra after; the orchestrator picks.

VERDICT: simplest
edit time ok
derived state: none
visible: nothing
gaps: node flag bits stay numbers (no slip seen, so no table for them); offset-0 id reads stay `row[i]`
