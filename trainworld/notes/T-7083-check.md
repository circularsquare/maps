VERDICT: simplest
Running the draft close check inside the single shared runner gate (`gemini_agent.report_held`, already called by all four report paths) instead of from inside a worker avoids `twpaths.main()` / `twpaths.writable()` refusals ([twpaths.py](file:///C:/Users/anita/projects/maps/trainworld/tools/twpaths.py#L118-L128), [twpaths.py](file:///C:/Users/anita/projects/maps/trainworld/tools/twpaths.py#L225-L234)), avoids exposing `gemini_audit.py`/`claude_audit.py` inside a worker sandbox, and prevents a worker from looping to tune to the checker. One write-once marker file per run folder and one `fate_of` helper in [tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L1211-L1216).

2. edit time ok
Tooling-only change; touches no game edit path, scan, or cache. Adds one 2–10 min reviewer wait per `Fate: done` worker run before its report arrives.

3. derived state: none
`close-check-draft.txt` is a write-once record that the draft check ran, not a copy of mutable state that must be kept in sync.

4. visible: as asked
No player-visible changes, strings, or changelog items.

4b. limits: ok
No fixed speed/memory stop rules, no removed penalties/limits, and no track rule rows added or edited.

5. gaps: three fixes needed (one logic bug, one breaking test mock, one un-suffixed artifact) plus two small notes:
- **`Code written` / `Fate: left` reports poison `close-check-draft.txt` and skip the later `Fate: done` check.** The plan writes `close-check-draft.txt` whenever `report_held` runs `close_check.py --draft` ([T-7083-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7083-plan.md#L53-L56)), including when `close_check.py` returns exit 0 `"Close check: not run (Fate is not done)."` ([T-7083-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7083-plan.md#L43-L44)). Because `--resume` ([gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L1010-L1035), [claude_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/claude_agent.py#L615), [codex_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/codex_agent.py#L516)) and builder `SendMessage` ([builder.py](file:///C:/Users/anita/projects/maps/trainworld/tools/builder.py#L292)) reuse the same run folder, a worker that reports `Code written` (or `Fate: left`) creates the marker on that first report, so its resumed `Fate: done` report is never close-checked — missing the exact post-review case in [T-7083.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7083.md#L6-L11). **Fix:** check `tasks.fate_of(text)` in `report_held` first and return early (without spawning `close_check.py` or writing `close-check-draft.txt`) unless Fate is `done`; keep the check in `close_check.check` as a direct-CLI guard.
- **Breaking test mock in `test_gemini_agent.py`.** [test_gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_gemini_agent.py#L105) defines `def fake_held(_tree, _say, _state=None):` with no `**kw`. Changing `turn_end` ([gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L685)) to pass `text=reply, run_dir=run_dir, kind="gemini"` will raise `TypeError` in `test_at_report_with_held_and_message_carries_both_in_one_turn` (contrary to [T-7083-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7083-plan.md#L71-L73)). **Fix:** update `fake_held` to accept `**_kw`.
- **`after_patch` misses the `-draft` suffix.** When a task had a `"Code written"` commit, [close_check.py](file:///C:/Users/anita/projects/maps/trainworld/tools/close_check.py#L267) writes `close-{name}-{tid}-after.patch`. Add `-draft` to `after_patch` in draft mode too so it never overwrites the landing's file.
- **Minor:** `tasks.open_work` ([tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L1211-L1216)) uses the report line number (`report line {n}`) in its refusal text, so `tasks.fate_of(text)` should return `(line_no, bare_line)` or `None`. Also, [board/build.py](file:///C:/Users/anita/projects/maps/trainworld/board/build.py#L334-L358) is an unlisted reader of live `close_check.py` processes (benign: shows the draft check under "Under review").
- Done command (`unittest`, `ruff check trainworld/tools`, `gates.mjs --change tooling`) is allowed for all workers ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L190-L194), [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L482), [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L630)) and adding `close_check.py` to `REFUSED_SCRIPTS` does not block `test_close_check.py`.

6. goals: none further away
[TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L1169) carries no `{goal:...}` tag, and all goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) are about the game; this tooling change affects none of them.

CHECK: PASS WITH FIXES
