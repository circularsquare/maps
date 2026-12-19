VERDICT: simplest
Storing one `bannerTask` id in [play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L276) and filtering `g.checkInvariants()` by `formatInvariant`'s existing `, since opening` tag ([reads.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/reads.mjs#L253-L255)) deletes `knownInvariants`, its prefix slice, and the reload exemption ([play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L293), [play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L365-L373)). Validating the id in [twpaths.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/twpaths.mjs#L1-L17) reads the main checkout's `TASKS.md` once without a second list per save.

2. edit time ok
Agent tooling only (`checks/play.mjs`, `checks/lib/reads.mjs`, `checks/twpaths.mjs`, `tools/gemini_agent.py`); no sim, app, or edit-path changes.

3. derived state: none
`state.bannerTask` stores the single CLI id directly; `openTask` reads `TASKS.md` on `start` (and `reload`) with nothing cached or repaired after edits.

4. visible: as asked
No player-facing UI, text, or gameplay changes.

4b. limits: ok
No fixed speed/memory stop rule, no penalty/rule/test limit weakened, and 0 track rule rows added or rewritten.

5. gaps: five small fixes needed before building
- **Resume drops `--banner-task`:** [gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L777), [claude_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/claude_agent.py#L408), and [codex_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/codex_agent.py#L274) persist `game_arg` and `pool` in `state.json`, which `resume_run` ([gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L1063-L1065)) restores. Save `"banner_task": getattr(a, "banner_task", None)` in all three `run()` functions and pass `banner_task=r.get("banner_task")` in `resume_run` (so `claude_agent.py` and `codex_agent.py` do need a 1-line edit each).
- **Namespace callers of `run_args`/`prepare_run`:** [test_cores.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_cores.py#L236-L238), [test_gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_gemini_agent.py#L322-L325), and [builder.py](file:///C:/Users/anita/projects/maps/trainworld/tools/builder.py#L541-L543) pass `Namespace` objects without `banner_task`; use `getattr(a, "banner_task", None)` in `run_args` and `prepare_run` (as `pool` already does at [gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L1032)).
- **`GAME_TEXT` formatting in `_dry_run`:** [claude_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/claude_agent.py#L367) and [codex_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/codex_agent.py#L232) call `GAME_TEXT.format(what=a.game, port=6100)`; append the banner-task sentence in `open_game` (like `loading` at [gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L370-L372)) rather than adding a `{...}` placeholder to `GAME_TEXT`.
- **`reload` validation:** [play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L252-L255) (`client` `reload`) must also validate `opt['banner-task']` with `openTask` before posting to `serve`, not only `start`.
- **`start` reading opening banners across processes:** Deleting `knownInvariants` from `state` ([play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L293)) leaves `start` ([play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L195-L205)) with no field to inspect unless `open()` writes the opening banner list (e.g. `openingBanners`) into `state` (or `serve` checks `uncoveredBanners` itself).
- Verified ok: all other readers in the plan's table match `git grep`; both fixtures (`artifacts/trainworld/held-saves/saves/trainsworld-helsinki-day-121.save` and `trainsworld-helsinki-day-77.save`) exist; done command covers `play-invariants.test.mjs`, `test_gemini_agent.py`, live `play.mjs` run, and `gates.mjs --change tooling`.

6. goals: none further away
[TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L1192) carries no `{goal:...}` tag on T-7149, and this agent-tooling change makes no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L44) less true.

CHECK: PASS WITH FIXES
