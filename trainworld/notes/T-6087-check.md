VERDICT: simplest
Reuses `overlap.mjs`'s existing `boardTrees` (`declared`) and `owners`/`partsOf` (`changed`) through one new `unplanned` function called by both `gates.mjs` and `watch.py`, with a small two-line fix in `partsOf` ([overlap.mjs](file:///C:/Users/anita/projects/maps/.tw-trees/t6086/trainworld/checks/overlap.mjs#L184-L195)) instead of a separate tracker or fallback. No new state is stored beyond `watch.py`'s existing `told` set ([watch.py](file:///C:/Users/anita/projects/maps/.tw-trees/t6086/trainworld/board/watch.py#L473-L477)).

2. edit time ok
Tooling only; touches no game, sim, or save code. Adds one `overlap.mjs unplanned` call (~3 s) to the 5-minute watch tick and one `owners` scan per worker `gates.mjs` run.

3. derived state: none
Coverage is computed on demand from the board row's stored `files` and git (`owners`/`partsOf`). `watch.py`'s `told["unplanned"]` is send-once notification memory matching `told["clash"]` ([watch.py](file:///C:/Users/anita/projects/maps/.tw-trees/t6086/trainworld/board/watch.py#L210-L211)).

4. visible: as asked
Agent tooling only; nothing player-facing, no player text or changelog item.

4b. limits: ok
Both stop rules in section 9 compare against before-edit output or the live board's declarations (no fixed speed or memory numbers). Replaces only the written `"a Neon worker asks at once"` rule in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L123-L125) with the mechanical `gates.mjs` + watch check per Anita's 12-10 ask.

5. gaps: three small implementation guardrails to make explicit before launch (readers table, callers, fixture, and done commands all check out: `agent_watch.py:99-100` reads only the last line of `gates.mjs` stdout so prefixing `Changed outside...` lines is safe; `worker_allowlist.py:57-60` allows `-m unittest` and `checks/*.mjs`; `test_watch.py:224,245,262` are the only `tick` callers):
- **Undeclared file with only `use`/import edits (`overlap.mjs` `unplanned`):** when a file is not declared at all and `partsOf` returns `{'use'}`, dropping `'use'` leaves an empty `fns` list; ensure the file is still reported as `{ file }` (without `fns`) rather than treated as covered.
- **Windows path casing in `gates.mjs` `unplannedLines(dir)`:** `dir` from `fileURLToPath` ([gates.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/gates.mjs#L129)) and `maps()` ([twpaths.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/twpaths.mjs#L17)) can differ in drive-letter casing on Windows; compare `<maps>/.tw-trees` case-insensitively when checking whether `dir` sits under it.
- **No-task trees in `watch.py` `unplanned_lines`:** when `tree_tasks(root)` has no task ids for a tree (`--no-task` launch), format `(<tasks>)` with a fallback (`no task`, matching `quiet_lines` at [watch.py](file:///C:/Users/anita/projects/maps/.tw-trees/t6086/trainworld/board/watch.py#L165)) instead of `()`.

CHECK: PASS WITH FIXES
