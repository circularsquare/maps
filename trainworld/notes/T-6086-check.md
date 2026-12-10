VERDICT: simplest
Refusing bare code files and folders at launch in [overlap.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/overlap.mjs#L65-L72) and deleting the prose-scraping `PLANNED_PATH`/`planned_paths` in [tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L326) and [tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L434-L449) stores no new state and removes `meets` and its folder branches. (Note: `next_launch` can be even simpler by dropping its now-dead `overlap_refusal` loop—see gaps below.)

2. edit time ok
Tooling-only change ([overlap.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/overlap.mjs), [tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py), [watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/watch.py), tests, docs); no game code, preview, or save path is touched.

3. derived state: none
Declarations stay stored once on the board row as typed ([tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L686), [overlap.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/overlap.mjs#L223-L233)); owners and parts are still read from git on every call.

4. visible: as asked
Internal launch tooling only; nothing changes for the player.

4b. limits: ok
The stop rule in [T-6086-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6086-plan.md#L97-L99) compares `overlap.mjs --json` before and after with no fixed speed or memory number. The only deleted test (`test_start_carries_fn_suffixes_from_plan_and_drops_bare_mentions` in [test_watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/test_watch.py#L169-L182)) guarded the deleted `planned_paths` regex scrape.

5. gaps: three fixes needed before build (readers table, fixtures, and Neon allowlist in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L60) and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L158-L165) all check out)
- **`next_launch` calling `overlap_refusal(r, tree, [])` breaks whenever any tree holds a hotspot:** in [overlap.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/overlap.mjs#L320), an empty `declared` list skips per-file checks and refuses *every* launch if any running tree holds a `HOTSPOTS` file (e.g., `t6030` currently holds `save/decode.rs` in [board-live.json](file:///C:/Users/anita/projects/maps/trainworld/notes/board-live.json#L23)). In [watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/watch.py#L103-L114), `next_launch` would run `overlap.mjs` 3 times with `[]`, fail all 3, and falsely print `no free Up next task in the top 3: ... meet running trees' files` even though the orchestrator will pass `--files` from the plan; when no hotspot is held, it always returns `""` and never skips. Drop the `overlap_refusal` call and `tries` loop from `next_launch` (pick `pool[0]` directly), and update the overlap-skip assertions in [test_watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/test_watch.py#L150-L163) and [test_upnext_short.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_upnext_short.py#L64-L65).
- **`declProblems` vs `declEntry` for `path#*`:** [T-6086-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6086-plan.md#L36-L41) maps `*` to `fns: null` in `declEntry`, so `declProblems` must check the raw `#` parts (not `!declEntry(raw).fns`) or it will refuse `path#*` as a bare code file.
- **Minor formatting/comment:** in `declProblems` ([T-6086-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6086-plan.md#L38-L39)), ensure a `/` before `x.rs#fn1#fn2` when `<p>` is an existing directory passed without a trailing slash (e.g. `sim/src/track`); also drop the stale `A path ending in / is a folder.` sentence in [overlap.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/overlap.mjs#L19).

CHECK: PASS WITH FIXES
