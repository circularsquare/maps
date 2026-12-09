VERDICT: simplest
One hand-written source file (`trainworld/pipeline/survey_targets.json`) and one ~120-line reader (`trainworld/pipeline/survey_targets.py`) store every survey figure once in the game's trip unit with no conversion at point of use. Taking the caller's own band edges (`"bands"` from [trip_bands.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/trip_bands.rs#L406-L410) and `BANDS` in [longhaul_fit.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/longhaul_fit.py#L88)) avoids any sim edit or duplicate band table.

edit time ok
All changes are in `trainworld/pipeline/`, `trainworld/research/intercity/`, `trainworld/docs/`, and a comment in [intercity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity.rs#L251); nothing runs on a player's edit, solve, or frame.

derived state: none
`survey_targets.json` is written by hand as the single source of truth; nothing generates or caches it, and `nhts_long.json` and the Japan survey JSON stay as read-only evidence.

visible: as asked
No trip figure moves, no pack is rebuilt, and no player-facing behaviour changes ([T-5976-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5976-plan.md#L3-L5), [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L88-L90)).

gaps: no survey/target reader is missed and all three done commands are worker-allowed, but `--files` on [T-5976-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5976-plan.md#L60) still omits `trainworld/sim/src/demand/intercity.rs` (contradicting lines 93 and 98).
Verified every code reader by grep: [longhaul_fit.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/longhaul_fit.py#L34-L54) (`nhts_long.json`, `ABROAD`, `US_ABROAD`), [market_fit.py](file:///C:/Users/anita/projects/maps/trainworld/research/intercity/market_fit.py#L1-L3) (deleted), [nhts_long.py](file:///C:/Users/anita/projects/maps/trainworld/research/intercity/nhts_long.py#L3) (docstring), and untracked scratch scripts are all covered, and `notes/T-3240/bands.py` is already gone.
All three done commands (`unittest`, `py_compile`, `gates.mjs --change tooling`) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L59-L60) and [gates.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/gates.mjs#L15); add `trainworld/sim/src/demand/intercity.rs` to line 60's `--files` and align its wording with line 93/98 (`T-5976` instead of "the deleting commit").

Sizing: [T-5976-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5976-plan.md#L43) is now one landing of about 100 min (not two landings of 75 and 45 min), which is well-sized under the 150-min single-landing cap once NHTS moves to T-5960.

END OF CHECK
