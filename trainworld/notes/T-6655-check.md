VERDICT: simplest
One writer (`rebuildq.py`) under the existing `rebuildq` lock ([rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L311)), incremental `problems()` gate, structured holds reusing `tasks.py`'s wait vocabulary ([tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L268-L281)), done jobs leaving the file on completion, and `world_run` emitting its own `RESULT` end line via [run_report.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/run_report.py#L123-L150) directly fix the root causes without adding repair passes.

2. edit time ok
World-data tooling only (`tools/`, `pipeline/`, `docs/`); no `app/` or `sim/` code is touched.

3. derived state: none
"Hold over" and "task closed" are computed on read in `job_status()` from `TASKS.md` and `asks.json`, never written back; done records remain only in `state.json`.

4. visible: as asked
No game files, player-visible strings, or changelog items.

4b. limits: ok
No fixed speed or memory stop rules. Removing `log_reason`'s `": PARKED: "` and `": FAILED ("` greps ([rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L294)) is replaced by `world_run`'s `RESULT` end line while keeping the other fallbacks; removing the hand-edit/BOM doc rules is backed by one locked writer.

5. gaps: four plan fixes needed
- **`tasks.py` close refusal placement ([T-6655-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6655-plan.md#L65-L66)):** Putting the unfinished-queue-jobs check inside `open_work()` ([tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L1147-L1171)) and running `open_work()` for `close` has two bugs: (1) `done_refusal()` ([tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L1181-L1182)) returns `""` before calling `open_work()` when `--rest` is passed, letting `tasks.py done --rest` bypass the refusal; (2) running `open_work()` for `close` would make `tasks.py close` refuse tasks with `Fate: left` reports or `## Not done` headings. Check `unfinished_jobs(None).get(a.id)` directly in `finish()` ([tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L1190-L1210)) for both `done` (before `--dry-run` returns) and `close`, separate from `open_work()`.
- **Missed reader and broken tests in [test_stalled.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_stalled.py):** Missing from the Readers table and Production files, yet in the Done command. Three breakages: `:61,65` uses string `hold` values; `:49,58` tests `log_reason`'s `": PARKED: "` parsing (which the plan deletes); `:70` uses default `task="T-1"` (`:27`) which is not in `test_stalled.py`'s `TASKS` (`:18-24`), so `mine` will report `"waits"` (closed task) instead of `"blocked"` (`after big`). Add `trainworld/tools/test_stalled.py` to Production files and update those three tests.
- **Missing `TASKS.md` in [test_rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_rebuildq.py):** Only one test (`:127`) writes `TASKS.md`. Calling `tasks.ends_of(root, queue_rows=[])` when `TASKS.md` does not exist raises `FileNotFoundError` ([tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L217-L219)), and treating a missing `TASKS.md` as empty `open_heads` would mark every test job's task as closed. Treat a missing `TASKS.md` as "openness unknown" (skip the closed-task wait). Also update `test_rebuildq.py`'s direct `job_status(job, st, taken)` calls (`:130-131`) if the 3rd arg changes.
- **`folded_into` vs `done` in `problems()` ([T-6655-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6655-plan.md#L48-L49)):** Allowing `folded_into` to reference a `done` job not in the file contradicts [rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L1200-L1201) and would leave an unfinished folded job waiting forever. Only `after`, `again_after`, and `after_chain` should accept a `done` record in `state.json` (and `again_after` at `:1225` must skip the `by_id[again]` task-id lookup when `again` is done and gone).
- **Done command ([T-6655-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6655-plan.md#L151-L152)):** Add `trainworld/tools/test_done_guard.py` (which tests `tasks.finish` for `done` and `close`, [test_done_guard.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_done_guard.py#L45), [L165](file:///C:/Users/anita/projects/maps/trainworld/tools/test_done_guard.py#L165)).

6. goals: none further away
T-6655 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L65)) has no `{goal:...}` tag; no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is made less true.

(a) tasks.py: keep
`tasks.py` already imports `rebuildq` and owns `unfinished_jobs()` ([tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L237-L253)), so refusing `done`/`close` in `finish()` is a ~6-line guard that prevents closed-task jobs at the source (and costs trainworld tasks nothing) rather than letting them pile up for cleanup after `rebuildq status`.

(b) holds: structured
Two dict shapes (`{"until": [...], "why": ...}` and `{"her": {"on", "words"}}`, matching existing `asked` at [rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L1162-L1164)) are simpler and less fragile than regex-parsing free-text holds that mix task ids, `" | "` separators, and quotes of her words, especially since `rebuildq.py hold` is the only writer.

CHECK: PASS WITH FIXES
