1. VERDICT: simplest
One hand-written source file (`trainworld/pipeline/survey_targets.json`) and one ~120-line reader (`trainworld/pipeline/survey_targets.py`) store each survey figure once in the game's trip unit with no conversion at point of use. Taking the caller's own band edges (`trip_bands --json` `"bands"` in [trip_bands.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/trip_bands.rs#L406-L410) and `BANDS` in [longhaul_fit.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/longhaul_fit.py#L88)) avoids any sim change or duplicate band table.

2. edit time ok
All changes are in `trainworld/pipeline/`, `trainworld/research/intercity/`, `trainworld/docs/`, and one comment in [intercity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity.rs#L251). Nothing runs during a player's edit, a solve, or a render frame.

3. derived state: none
`survey_targets.json` is written by hand as the single source of truth; nothing builds or caches it, and `nhts_long.json` and the Japan survey JSON remain as read-only evidence.

4. visible: as asked
No trip figure moves, no pack is rebuilt, and no player-facing behaviour or UI changes ([T-5976-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5976-plan.md#L3-L5), [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L88-L90)).

5. gaps: no missed survey/target code reader, and all three done commands (`unittest`, `py_compile`, `gates.mjs --change tooling`) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L60) and [gates.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/gates.mjs#L15), but two small plan gaps remain:
- Readers verified by grep: [longhaul_fit.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/longhaul_fit.py#L34-L53) (`nhts_long.json`, `ABROAD`, `US_ABROAD`), [market_fit.py](file:///C:/Users/anita/projects/maps/trainworld/research/intercity/market_fit.py#L1-L3) (deleted), [nhts_long.py](file:///C:/Users/anita/projects/maps/trainworld/research/intercity/nhts_long.py#L3) (docstring updated), and the untracked scratch scripts are all accounted for; `notes/T-3240/bands.py` is already gone.
- [intercity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity.rs#L251) is omitted from `--files` (line 60) even though Decision 4 edits its `DECAY_A` comment (and that comment cannot cite a deleting commit hash before the commit exists; reference `T-5976` instead or add the file to `--files`).
- `py_compile` on [longhaul_fit.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/longhaul_fit.py) only checks syntax; `test_survey_targets.py` should also exercise `longhaul_fit`'s ported `ABROAD`/`US_ABROAD` lookup and its expected T-5960 refusal in `targets()`.

Sizing: [T-5976-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5976-plan.md#L43) is now **one landing of ~100 min** (not two landings of 75+45 min; Decision 6 on line 95 still has a stale "L2's landing" reference), which is well-sized under the 150-min single-landing limit once NHTS moves to T-5960.

END OF CHECK
