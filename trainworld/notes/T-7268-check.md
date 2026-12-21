VERDICT: simplest
Reuses the existing hourly watch loop ([watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/watch.py#L528-L533)), existing task-filing deduplication ([recurring.py](file:///C:/Users/anita/projects/maps/trainworld/tools/recurring.py#L86-L118)), existing core-claim exit code ([cores.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/cores.mjs#L37)), and folds the two duplicated `start_hidden.ps1` spawns ([load-invariants.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/load-invariants.mjs#L72-L73), [walk.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/walk.mjs#L61-L62)) into one helper. Results live once in `artifacts/trainworld/standing/state.json`, replacing the empty hand-maintained `BROKEN` dict ([checks_index.py](file:///C:/Users/anita/projects/maps/trainworld/tools/checks_index.py#L20)).

2. edit time ok
Tooling only (`checks/`, `tools/`, `board/`, `docs/`); touches no `app/` or `sim/` code and adds nothing to any edit, trial, or preview path.

3. derived state: none
`checks/INDEX.md`'s new `master` column is regenerated from `state.json` and `notes/recurring.json` whenever [checks_index.py](file:///C:/Users/anita/projects/maps/trainworld/tools/checks_index.py#L103-L122) runs; no derived state needs to be kept in sync across edits.

4. visible: as asked
No player-facing changes, strings, or changelog items; only board tasks and `checks/INDEX.md` change.

4b. limits: ok
The stop rule compares each `state.json` result with running that check directly in the same tree (no fixed speed or memory threshold; [T-7268-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7268-plan.md#L170-L171)). The only removed job (`settings-matrix` in [recurring.py](file:///C:/Users/anita/projects/maps/trainworld/tools/recurring.py#L41-L44)) is now run by the nightly pass itself. 0 track rule rows added or rewritten.

5. gaps:
- **Own-Vite port collision in invocation inference ([T-7268-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7268-plan.md#L56), [:160](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7268-plan.md#L160)):** The plan passes the shared Vite's port to `Number(process.argv[2] ?? <port>)` and uses `t1053-load-check.mjs` as its test case. However, [t1053-load-check.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t1053-load-check.mjs#L16) (`L43-45`) starts its *own* Vite via `createServer({ ..., server: { port, strictPort: true } })`, and [loadfail.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/loadfail.mjs#L11-L12) calls `startVite(port)`. Passing the shared Vite's port will fail with port-in-use. Check for own-Vite (`startVite`, `launchGames`, or Vite `createServer`) *before* port-arg matching, and ensure `Number(process.argv[2] ?? <n>)` does not match non-port args like `SEEDS` in [incremental-complexes.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/incremental-complexes.mjs#L13), [incremental-labels.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/incremental-labels.mjs#L13), and [incremental-strokes.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/incremental-strokes.mjs#L15).
- **Done command `--state <scratch>` vs `checks_index.py` ([T-7268-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7268-plan.md#L167-L169)):** `standing.mjs run --only ... --state <scratch> --no-file` writes `state.json` to `<scratch>`, so a subsequent bare `checks_index.py` reading `artifacts/trainworld/standing/state.json` will not show those results unless `checks_index.py` also accepts `--state <dir>` (and the done command passes it). Also state explicitly that `--only` skips the `smoke.mjs` canary ([T-7268-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7268-plan.md#L52)).
- **`tasks.py` Context word limit ([tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L113), [:1106-1107](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L1106-L1107)):** `FIELD_WORDS["Context"]` is 60 words (`Goal` is 30). Including an uncapped 3-line log tail ([T-7268-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7268-plan.md#L74)) will cause `tasks.cmd_add` to refuse filing on verbose logs; `standing.mjs` must cap the context to <= 60 words.
- **Missed readers / doc / dirty-check items:**
  - [test_recurring.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_recurring.py#L71) (`text.index("- T-43 ")`) also breaks when `settings-matrix` leaves `JOBS` (plan only listed `:64, :66`).
  - [code-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/code-map.md#L536) still lists `settings matrix` under `recurring.py` (plan only edits the `checks/: standing checks` section).
  - Running `checks_index.py` at the end of a pass ([T-7268-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7268-plan.md#L78)) modifies git-tracked `trainworld/checks/INDEX.md` in the main tree; exclude `checks/INDEX.md` from step 1's uncommitted `checks/` check ([T-7268-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7268-plan.md#L51)) so a pass does not flag its own prior index write as dirty.

6. goals: none further away
No `{goal:...}` tag on [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L1159), and no player-facing, track, rendering, performance, or demand goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is affected.

CHECK: PASS WITH FIXES
