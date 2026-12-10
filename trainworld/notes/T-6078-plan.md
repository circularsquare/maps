# T-6078 plan: delete the per-line band sweep

The plan is section L4 of notes/draw-redesign-design.md, with every finding of its Neon check (notes/T-6078-check.md,
PASS WITH FIXES) taken (orchestrator 18, 12-10 18:50):

- `RECIPE` in bandConstants.ts stays (ribbonSlots.ts, trafficBands.ts read it); `CORRIDOR_EASE_M` and `profileAt` go.
- `Nums` and `Int32Nums` move into lineBands.ts before bandSweep.ts is deleted.
- checks/t2222-band-sweep.mjs and its checks/INDEX.md row stay (they test live strokeLod and band limits); in
  t4153-net.mjs only the `--self-test=splice` and `window` modes go.
- lineBands.ts: the dead code from `:1494`, `:1201-1253`, `keptDiffer`/`netRecText`, `opts?.debug`,
  `spliceSelfTest`/`windowSelfTest` and dead `bandWork` fields go; `bandLaps` and the live `bandWork` counters stay;
  `LineBands` folds to `{ order, rule, ribbon }` with `ribbon` required.
- Docs: track-rules.md (`lineBands.test.ts` -> `ribbonSlots.test.ts`), memory-breakdown.md, the t1799-bands.mjs comment.
- Shape B from lineBands.test.ts moves into ribbonSlots.test.ts. Done adds
  `npm run test:ts --prefix trainworld/app -- src/map/ribbonSlots.test.ts` and `... src/map/bandConstants.test.ts`.

What the player will see: nothing; dead code and its checks go. Budget row: UI (typecheck + 1 screenshot of Line view).
About 75 min, Opus tw-builder (map work stays on Opus, her 12-10).

VERDICT: simplest
