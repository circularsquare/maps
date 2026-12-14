VERDICT: simplest
Storage already holds each piece start-to-end across station anchors; deleting `BpPicked.parts`, [pickParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/pickParts.ts), and the post-edit `partsAgain`/`pickNow` re-read loop in [blueprintPick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/blueprintPick.ts#L51-L95) removes the cut and its repair machinery together.

2. edit time ok
Drops the `partsAt` worker query on track clicks ([blueprintPick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/blueprintPick.ts#L70)) and the `partsAgain` re-read on every world change while a part is picked ([blueprintPick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/blueprintPick.ts#L792)). No new scans or loops added.

3. derived state: none
Removes the derived `BpPicked.parts` state and its re-read sync ([blueprintPick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/blueprintPick.ts#L42), [blueprintPick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/blueprintPick.ts#L792-L797)).

4. visible: as asked
Clicking track picks whole pieces through stations while the Delete tool stays unchanged ([toolDelete.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolDelete.ts#L325), [toolDelete.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolDelete.ts#L535-L538)). Optional follow-ups (restoring between-stations picking, legacy unmerged station nodes, non-branching joints) sit in "Not asked for".

4b. limits: ok
No fixed speed/memory stop rule, and no penalty, rule, or test limit removed.

5. gaps: three small plan fixes
- Missing reader and production file for `picked` (step 5): [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L697) and [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L733) destructure `picked` from `applied` and forward it in the `"edited"` message; add `workers/clock.worker.ts` to Readers and Production files so removing `Applied.picked` / `protocolState.ts:760` compiles.
- `WHOLE_PIECE` still has three readers, not two: [blueprintPick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/blueprintPick.ts#L742) still needs `WHOLE_PIECE` in `removeTracks` for the Delete tool's `number[]` parts (import from `../workers/protocolEdits` alongside [toolDelete.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolDelete.ts#L6) and [pieceAhead.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/pieceAhead.ts#L18)).
- Done command check detail: [reads.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/reads.mjs#L341-L353) (`reads.picked()`) only returns `{ edges, stations, nodes, built, tracks }` and never exposes `parts`; verify the whole-piece selection via `edges` + the plain-select highlight screenshot (or read `bpPicked.peek()` directly if checking absence of `parts`).
- Verified OK: all five whole-piece WASM exports (`set_edges_kind`, `set_edges_tracks`, `set_edges_level` in [links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L484-L539); `rebuild_quote`, `rebuild_pieces` in [rebuild.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/rebuild.rs#L1868-L1943)) already exist; fixture `artifacts/trainworld/scratch/orchestrator/fetched/niigata-day-26.save` exists; no tests in `checks/` or [clockWordPieces.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockWordPieces.test.ts#L154-L165) break (the latter only passes `parts` on `removePieces`); pricing/charging is unchanged.

CHECK: PASS WITH FIXES
