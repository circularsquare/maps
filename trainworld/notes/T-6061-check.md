VERDICT: simplest
Nothing new is stored beyond the `#fn1#fn2` suffix on the existing `board-live.json` `files` entry ([tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L601-L603), [overlap.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/overlap.mjs#L68-L78)); open trees' edited parts are read live from `git diff -U0`, bare declarations keep whole-file semantics, and no `.gitattributes` side effects are added.

2. edit time ok
Tooling only (no game code); `launch` and `watch` only run `git diff -U0` and read the file for files shared by two owners.

3. derived state: none
Parts are computed from git on every call; only the launch declaration sits on the board row, as today ([overlap.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/overlap.mjs#L8)).

4. visible: as asked
Tooling only; no player-visible change.

4b. limits: ok
Stop rule compares `overlap.mjs --json` against master in the same run; no penalty, rule, or test limit is removed.

5. gaps: four small fixes needed so the check can only err towards refusing and passes tests cleanly:
- **4-space nested `fn` inside a col-0 `fn` causes a false-allow**: [impact.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L114-L115) has `pub(super) fn op_info` at col 0 with `    fn walk` at 4 spaces (same pattern in [ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L1085) and [reroute.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L394)). An edit in `op_info` below `walk` would scan up to `walk`, letting a second launch declaring `impact.rs#op_info` through. Fix: in `.rs`, ignore 4-space items while inside a col-0 `fn` (only treat 4-space items as items inside `impl`/`trait`/`mod`, or also include the enclosing col-0 `fn`).
- **Owner's declared names not checked against `fileItems`**: the plan ([T-6061-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6061-plan.md#L50-L53)) validates only the *launch's* `#fn` names against `git show master:<file>`. If tree A launched first (uncontested) with a typo `lines.rs#typo` and hasn't edited `lines.rs` yet, tree B declaring `lines.rs#real` would see A holding `{"typo"}` instead of whole-file and pass. Fix: validate the owner's declared names against `fileItems(master:<file>)` too (any unknown name -> whole file).
- **`use` line rule**: match `use` only at col 0 (an indented `use` inside a function body would otherwise report only `use` and miss the enclosing function, a false-allow), and allow `pub(?:\([^)]*\))?\s+use` so `pub(super) use` in [lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L6) counts as `use`.
- **Wiring details in [overlap.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/overlap.mjs)**:
  - `isDoc` ([overlap.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/overlap.mjs#L66)) must strip `#...` via `declEntry(f).file` before `.endsWith('.md')`.
  - `launchRefusals` ([overlap.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/overlap.mjs#L102), `:138`) must take `root = twMaps()` so `git show master:<file>` reads `--maps` in [test_overlap.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_overlap.py#L83), not the real repo.
  - `partsOf` must treat empty `git diff` output (untracked file in `o.changed`) as whole-file (`null`), not empty set, and split on `/\r?\n/` for CRLF files.
  - `clashes()` must omit `fns` on whole-file clashes (keeps [test_overlap.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_overlap.py#L96-L99) green) and default `o.declared ?? []` for [agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L1297).
- Readers table verified complete ([tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L434), [watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/watch.py#L105), `:192`, [agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L1295), [brief.py](file:///C:/Users/anita/projects/maps/trainworld/tools/brief.py#L116-L141), [test_running_now.py](file:///C:/Users/anita/projects/maps/trainworld/board/test_running_now.py#L179)).

CHECK: PASS WITH FIXES
