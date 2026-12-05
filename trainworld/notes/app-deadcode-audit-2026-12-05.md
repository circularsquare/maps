I found three batches that can be deleted safely in `app/src`, about **-300 to -330 net non-test lines** together. None of them touches `sim/src/track/`, `lineBands.ts`, `corridors.ts` or `bandSweep.ts`, and none changes anything a player sees. Every symbol was checked with a whole-word grep across `trainworld/` (rs, ts, tsx, py, mjs, js, css), which is the same scope `checks/deletes.mjs` uses.

The app has almost no whole files that nothing imports. I checked all 68 `ui/*.tsx` files and about 40 of the less-used worker modules, and every one has an importer. So the removable code is debug-only URL modes and repeated small helpers, not dead modules.

## Batch A: drop the `?synth=1` and `?demandTest=1` test modes (≈ -245)

| Where | What goes |
|---|---|
| `app/src/map/synth.ts` (135 lines) | whole file; `makeSynth` is only used at `main.ts:72,416` |
| `app/src/workers/demandTest.ts` (98 lines) | whole file; `demandTestSnapshot` is only used at `demandClient.ts:97,1431` |
| `app/src/main.ts` | import :72, `SYNTH` :168, the `if (SYNTH)` branch :415-419 (keep the `else` body), and the `!SYNTH` guards at :506, 608, 610, 618, 626, 628, 640, 642, 644, 757, 1039; comment :215 |
| `app/src/workers/demandClient.ts` | `TEST` :1408, :1418-1419, :1431, :1439, :1444, :1449, the `TEST` argument at :504; comment :23 |
| `clockClient.ts:426` (`testPage = fresh`), :595; `clockSaves.ts:198` (`CHOICE_PARAMS`), :237; `StartMenu.tsx:46,80`; `slots.ts:76`; `protocolEdits.ts:390` | the `synth`/`demandTest` parts only. `testPage` stays for `?new=1` |
| `checks/i18n.mjs:217` | drop `workers\/demandTest\.ts$\|` from `SKIP` |

- No check or tool passes either parameter. T-2360 (notes/T-2360.md:156-160) already proposed this: drop `demandTest`, and keeping `synth` as a stress tool is the orchestrator's call.
- `LEVEL` (`demandClusters.ts:16`) stays, because `demandPack.ts:28` still uses it.
- Docs to fix: `docs/architecture.md:561,871,1163`, `docs/ui-panels.md:1290,1755`, `docs/code-map.md:464,480`.
- Risk: low. Player-visible: no.

```
## Deletes
symbols: makeSynth, demandTestSnapshot, SYNTH, demandTest
files: trainworld/app/src/map/synth.ts, trainworld/app/src/workers/demandTest.ts
net lines: <= -230
```
VERDICT (Batch A): PASS

## Batch B: drop the `?patch=0`, `?patch=walk` and `?patch=shiftcheck` arms, plus the no-op `setNetCheck` (≈ -60)

| Where | What goes |
|---|---|
| `game/complexView.ts` | :18-23 (`wholeKey`, `whole`, `nearWholeKey`, `nearWhole`, `keyOf`), :73-79, :92-96; then the `buildComplexes` and `withBuildingLinks` imports are unused (:7, :9) |
| `map/stationLabels.ts` | :234 `PATCH_MODE !== "0" &&`, :251 |
| `workers/clockPost.ts` | `checkShift` :389-410, and the `"0"`/`"walk"` parts of :210, :260, :557, :569-570 |
| `workers/clockMain.ts` | :250-251, :447 condition, :533, :535-539, :896-897, `checkShift` import :25 |
| `workers/clockDemand.ts` | :226-227 (always `phaseTablesNow`), :451, :876-877 |
| `workers/stateRows.ts` | `static bounded` :137-138 and the `!StateRows.bounded \|\|` parts of :335, 337, 426, 910, 925. Keep calling `a.set_line_stamps(true)` at :329, since that sim API is out of scope |
| `map/networkEdges.ts:56-58` | `setNetCheck(_on) {}` is an empty function. Also its re-exports `network.ts:26,71`, the call `clock.worker.ts:222` and its import :19, and `checks/t4153-net.mjs:61` |

- These were A/B timing arms from T-1029, T-1170 and T-4113. No check or tool passes `0`, `walk` or `shiftcheck`. Mode `0` has already broken once without anyone noticing (notes/T-4300.md:173). `?patch=check` stays.
- Docs to fix: `architecture.md:111,327` and the header of `game/patchMode.ts`.
- Risk: low to medium, because the `stateRows` hot-path conditions get simpler. With the default `patch=1`, nothing changes. A game run with `?patch=check` on a fresh NYC game is the test.
- Follow-up for after T-5472: the sim's `set_line_stamps(false)` path (`touched.rs:229`) becomes unused, but that is sim-side.

```
## Deletes
symbols: checkShift, setNetCheck, wholeKey, nearWholeKey, nearWhole
net lines: <= -50
```
VERDICT (Batch B): PASS

## Batch C: one copy of "same numbers" and one of "same bytes" (≈ -30)

There are about 17 hand-written copies of these two comparisons. Two of the exported names clash with different meanings: `sameFloats` compares bits in `networkEdges.ts:42` but uses `Object.is` in `clockDemand.ts:37`, and `sameBytes` exists in both `clockPost.ts:221` and `demandClientCores.ts:403`. Keeping one copy of each rule is what CLAUDE.md asks for.

| Fold into `sameNumbers` (element by element, `Object.is`) | Fold into `sameBytes` (bit for bit) |
|---|---|
| `networkEdges.ts:34-39 sameArray` (used in networkLines, networkMarks, networkStations) | `networkEdges.ts:42-47 sameFloats` |
| `complexBuilder.ts:496-500`, `clockDemand.ts:442-446`, `trainGuard.ts:84-89` (accepts a missing list), `busLayer.ts:469`, `facilityPlace.ts:151` (all `sameNums`) | `rendererSelect.ts:319-324 sameWords` (also used in renderer.ts:49,706) |
| `clockDemand.ts:37 sameFloats`, `clockMoney.ts:305 sameFloats64` | `demandLayers.ts:25 sameWords` |
| `demandShown.ts:146-157` (`sameArr`, `sameBits`), `demandLayers.ts:26 sameI16`, `clickMap.ts:243 samePts`, `demandClientCores.ts:403 sameBytes` | `rendererStrokes.ts:755-761 sameBits` |

- Put the two helpers, `stateRowsParts.ts:313 sameNumbers` and `clockPost.ts:221 sameBytes`, in one new small module that imports nothing. `map/` should not import `clockPost.ts`, a worker module, because that would pull worker code into the page.
- The only difference in behaviour: copies that used `===` would now treat 0 and -0 as different, so at worst a cache rebuilds once more than it needs to.
- `sameArr`, `sameBits` and `samePts` can't go in the symbols line: the same names still exist in `corridors.ts:235`, `checks/t2195`, `t2196`, `t325` and `busDraw.ts:84`.
- Left alone: `corridors.ts sameArr` and `lineBands.ts sameTracks` (hands-off files), and `networkLines.ts:876 sameLayout` (a different rule).
- Risk: low. Player-visible: no.

```
## Deletes
symbols: sameArray, sameNums, sameFloats, sameFloats64, sameI16, sameWords
net lines: <= -20
```
VERDICT (Batch C): PASS

## Checked and left out

| Candidate | Why it is not a quiet delete |
|---|---|
| `perfOff` switches | All but one name in the type list has a caller (`split` is read separately in `exactSum.ts:18`). Two cleanups already happened (T-2370, T-3874). |
| `legacyTime` old speed buttons (`TopBar.tsx:258-282`) | Since T-3847, new players start on these buttons on purpose. |
| `game/bridge.ts` (833 lines) | It is the public mod entry point, `window.trainsworld.bridge` (`modded.ts:48`). Removing it would be Anita's call. |
| `crossoverOffer.ts`, `complexes.ts`/`buildings.ts` copies, legacy-station prompt, old frames | Each needs `sim/src/track` changes, or is already waiting on her word (audit items 6-8). |
| Repeated `segDist` (`diagram/draw.ts:960`, `layout.ts:780`, `coastRound.ts:43,268`, `map/tripView.ts:544`) | Real duplicates, but only about -15 lines, so it can ride along with any batch. |

I did not sweep all ~790 `map/` exports for missing importers. Grep can't do that cheaply. A one-off script in a scratchpad that lists exports with no importer would find the rest.

**Conflicts:** Batch B touches `clockMain.ts`, `clockPost.ts` and `stateRows.ts`. If T-5472 Stage 1 changes those worker files, expect small rebase conflicts. Batches A and C don't touch them.

Each batch fits the "App logic" testing row: typecheck plus one game run. For B, that run uses `?patch=check`.

Nothing new for Anita. Read-only audit: no files edited (I couldn't write the plan file, since this session has no Write tool), no commands run, 0 benchmark runs, 0 minutes of game checks.

VERDICT: PASS, three batches (≈ -300 to -330 lines) ready to land beside T-5414, T-5476 and T-5472.
