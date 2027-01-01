# T-8690 plan: platforms show arrows when all their lines only board or only disembark

Taken out of `notes/T-8689-plan.md` (its second landing, checked with it: `T-8689-check1.md`, `T-8689-check2.md`). T-8689 is on master since 16eef884b.

**A platform on the map shows arrows when every line and direction stopping at it is boarding only, or every one is disembarking only; otherwise none.** "Lines stopping there" are those the station panel lists beside it.
- One walk over the lines (`platform_marks`, new, beside `station_rows`, which shares its "which platform" part). With no line setting anywhere it ends after one look at each line. Kept as one list, compared after each service update; stations whose mark changed are named through `Touched::note_nodes`, so only their rows are read again. `station_faces` fills bits 2 to 5 from it, on every side the platform has, and the map code stays as it is.
- At a last stop where trains arrive and leave at one platform, arriving disembarking only and leaving boarding only differ, so nothing shows.
- Strings: none. Changelog: "a platform shows arrows when all its lines only board or only disembark there".
- Tests: one line, two alike, two that differ, setting cleared, stop removed, undo. One screenshot; `edit-work.mjs` typical, then big.
- Done when: a stop set through the line shows its arrows at the next redraw, and a second line without the setting takes them away.
- Start it with `--files`: `trainworld/sim/src/track/wasm/platpic.rs`, `.../wasm/stations.rs`, `.../wasm/touched.rs`, `.../wasm/service.rs`, `trainworld/app/src/workers/stateRowsParts.ts`, `trainworld/docs/ui-map.md`, `trainworld/changelog/next.json`.

VERDICT: simplest

## Production files
- `trainworld/sim/src/track/wasm/platpic.rs`
- `trainworld/sim/src/track/wasm/stations.rs`
- `trainworld/sim/src/track/wasm/touched.rs`
- `trainworld/sim/src/track/wasm/service.rs`
- `trainworld/app/src/workers/stateRowsParts.ts`
- `trainworld/docs/ui-map.md`
