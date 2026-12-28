1. VERDICT: simplest
   Deleting `HOTSPOTS` instead of special-casing `--files none` removes the stale pre-`plan_entries` guard in one place ([overlap.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/overlap.mjs#L25-L32), [overlap.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/overlap.mjs#L502-L506)).
   rule: Tools-only (players never meet it); internally, a launch is refused only for files it named, and a `## Deletes` block with `symbols:`/`files:`/`net lines:` may list nothing (`none` or empty); exceptions: none.
2. edit time ok
   Tools-only (`checks/overlap.mjs`, `checks/deletes.mjs`, `tools/tasks.py`); no game, sim or app code touched.
3. derived state: none
   Removes `HOTSPOTS` and adds no cache, table or duplicate decision logic.
4. visible: as asked
   Tools-only; no player-visible text, UI or changelog item.
5. limits: ok
   No fixed speed or memory numbers, no track rules. Names what the removed `HOTSPOTS` refusal held up (early refusal of hand-run undeclared launches while a hotspot is held; `brief.py` already requires files via [tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L543-L552) and `treeFiles` still catches clashes).
6. gaps: none
   - `HOTSPOTS`, `launchBlocks` and `launchRefusals` have no code readers outside [overlap.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/overlap.mjs#L27) (`:465`, `:510`, `:519`, `:521`, `:543`).
   - `parseDeletes` / `deleteFailures` / `deletesIn` callers ([deletes.test.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/deletes.test.mjs#L4), [gates.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/gates.mjs#L244), [landing-checks.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/landing-checks.mjs#L22)) stay compatible; keeping `parseDeletes` truthy for a free-text `## Deletes` block and refusing it in `deletesIn` keeps `landing-checks.mjs:22` from silently skipping `--deletes`.
   - Master claims verified: [tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L39) (`T-6086` hotspot text), [tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L543-L552) (`plan_entries`), [brief.py](file:///C:/Users/anita/projects/maps/trainworld/tools/brief.py#L505-L506) (omits `--files` when empty), [deletes.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/deletes.mjs#L18-L74), [test_overlap.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_overlap.py#L120-L150).
   - Worker allowlist ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L215), `:279`, `:332`, `:378`, `:658`, `:684`): all three check commands are allowed for Gemini and Claude workers; no new tests added and no game runs.

## Goals

No goal tag on `T-7715` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L631)).
goals: none further away

CHECK: PASS
