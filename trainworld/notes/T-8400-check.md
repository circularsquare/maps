Read by hand only: no command, test or game run, so the cause below fits the numbers but hasn't been reproduced. Paths are under `trainworld/app/src` unless they start with `trainworld/`.

## The three questions

**(1) Is the first cause right? No.**
- A kept curve row holds a row of the places table and a share, not segment numbers (`map/bandConstants.ts:105-122`).
- A patch copies moved bands unchanged and only appends to the places table (`map/strokePost.ts:238-258`). So the kept row equals a fresh one for a line whose strokes only moved.
- When the lines mode is "whole", there is no kept list and every row is rebuilt (`map/rendererTrains.ts:71`).
- A player sees nothing from it. The plan's test would already pass on master.
- The T-4274 error fits the **fill** table, which is checked at `map/renderer.ts:641`.

**(2) The one cause of both errors: pressing New line while another line has its own return row.**
1. With one such line, `lineTable` has 2 rows (length 8): line 1, then its return run (`workers/clockMain.ts:604, 620`). `meta` says 1 line.
2. New line sends an `addLine` with no stops (`game/lineActions.ts:109`). That gets a trains-only post (`workers/clockDemand.ts:411-422`, `workers/clock.worker.ts:864`, `workers/clockFollowUp.ts:118`).
3. The sim counts the empty line at once (`trainworld/sim/src/track/wasm/kept.rs:1116-1158`). The post replaces `phases` and `meta` only (`workers/clockMain.ts:1024-1039`, `map/rendererTrains.ts:101-112`). Now `meta` says 2 lines and the table is old.
4. `backBaseOf` works out where return rows begin from `meta`'s line count (`map/trainEval.ts:109-120`). `8 >= 16` is false, so it returns 0, and line 1's return row is read as line 2's own row.
5. **T-4153:** the check counts that row's samples as line 2's (`map/demandLayers.ts:355-365`). The line 1 in `k3.js` is about 1,353 m, and ceil(1353/50)+1 = **29**. Line 2 would give 45. Both bases of 0 are correct: they are line 1's two rows.
6. **T-4274:** the fill is built for keys 0 and 2 while the slots are for 0 and 1. Slot 1 keeps old values (`map/trainSlots.ts:361-369, 398-419`).

It lasts from New line until the next network with fresh tables, paused or not. The report's "after line 2 gets trains" is probably when it was noticed.

| How a network reaches the page | Can it mix two moments? |
|---|---|
| Whole network | no |
| Patch, kept rows | no, compared by bytes with the posted one |
| Trains only | **yes, this is the cause** |
| Owed trains (T-8348) | **yes, inherited**: it takes `meta` and `lineTable` from `posted.net` (`workers/clockMain.ts:746-751`), and the guard at `:1020` asks `meta`, so line 2 can take line 1's return row |
| Built before the line's strokes exist | no, its samples are -1 |
| Copy between workers | no, sliced before transfer |

Separate hazard, not this task: the redraw at `workers/clockMain.ts:979-986` may send a `sampleStroke` that a half-finished build wrote in place (`map/networkLines.ts:1036-1048`). It needs the draw anchor to move between two pieces of a build. I didn't check whether that can happen.

**(3) One root rule: yes.** The line table alone says where its return rows begin. Always lay both halves, so the split is `lineTable.length / 8`, and no reader asks `meta`.

## Settled steps for the builder

1. **Reproduce on master.** Sandbox game with `?patch=check`, `artifacts/trainworld/scratch/looks1/k3.js`'s double-track line with trains, then New line with no stop.
   - Expect both errors, `renderer.net.lineTable.length` 8 and `renderer.net.meta[2]` 2.
   - If two runs don't show it, stop and report the numbers.
2. **`workers/clockMain.ts:604`:** always allocate `Math.max(1, nLines) * 8`.
3. **`map/trainEval.ts:109-120`:** `backBaseOf(table)` = `Math.floor(table.length / 8)`, and `backSlotOf(table, line)`. Drop the `meta` parameter so the typecheck finds the callers:
   - `demandLayers.ts:204, 314`; `networkEval.ts:248`; `networkLines.ts:772, 1057`; `networkMarks.ts:532`
   - `rendererDraw.ts:1382`; `rendererTrains.ts:125, 153`; `trainCull.ts:131`; `trainEval.ts:131`; `trainSound.ts:267`
4. **`map/trainGuard.ts:1585`** uses `metaLines` as the split, so the typecheck won't flag it. Change it by hand and check `:263-265`.
5. **`workers/clockMain.ts:1020`:** compare `l.id` with `backBaseOf(r.lineTable)`, so a line newer than the kept table goes by rows only.
6. **Hand-made tables.** Any with two or more rows and no second half would now be misread, so give them both halves. Change setup only, no expected results.
   - `map/logoNetwork.ts:273` (shipped code)
   - `trainworld/checks/picking-stacking.mjs:35` (outside the typecheck)
   - `demandLayers.test.ts:64`, `networkEval.test.ts:310, 479`, `curvedTerminus.test.ts:56, 215`
7. **Empty return rows (count 0)** must read as "no own way back". The train shader does this (`trainEval.ts:211-213`), and so does `terminalBays.ts:316`. Check its shader twin near `:406`, `u_tail_rows` (`rendererDraw.ts:1383`) and `wayLines` (`networkLines.ts:772`).
8. **Test** in `map/demandLayers.test.ts`, patch=check block: one line with a return row, then `meta` of two lines on the same network. `buildLayers` must raise no error. Confirm it fails on master. Leave `trainNames` and `rendererTrains.test.ts` alone.
9. **Same game run in the tree:** New line, two stops, trains, then undo the new line. Both checks stay silent. Then the typecheck and `npm run test:ts --prefix trainworld/app src/map/demandLayers.test.ts`.
10. **Changelog** only if the run shows a train on the wrong track.

## Verdicts

**1. FAIL.** simpler exists: the line table always has both halves and alone says where return rows begin; no `trainNames` change.
rule: a train is drawn on the track it runs on, also while a new line has no stops; exceptions: none

**2. PASS.** edit time ok: New line stays a trains-only post, no loop is added, and it costs 16 bytes a line on saves with no return rows.

**3. FAIL.** derived state: the plan adds a comparison to a kept list, while the fault is a split worked out from another array. None after the steps above.

**4. PASS.** visible: as asked. While the fault lasts, `u_back_base` is 0 for **every** line (`rendererDraw.ts:1382`), so return trains are drawn on the outward row reversed. Plain double track looks nearly the same. Where the way back differs (loops, one-way track), they would jump to the wrong track.

**5. PASS.** limits: ok

**6. FAIL.** gaps:
- Cause 1 is false, and its test can't fail on master.
- Cause 2 was left open, and the 29 samples were read as line 2's.
- The plan misses these readers: `trainGuard`, `trainCull`, `trainSound`, `rendererDraw`, `networkMarks`, `clockMain.ts:1020`.
- Inferred from the count of 29, not seen in code: that `k3.js`'s line has its own return row. Step 1 settles it.
- Not checked: whether undoing an empty line is also a trains-only post. Step 9 covers it.

**Goals:** T-8400 names no goal id in `trainworld/TASKS.md:475-477`.
goal Lines and trains 4: true after the steps above for this case; not true after the plan as written
goals: none further away

VERDICT: FAIL - redo simpler: the line table always has both halves and alone says where its return rows begin

CHECK: FAIL
