# Text for the publish skill, waiting for "settings changer" (edits under .claude are refused to the orchestrator)

1. Under "Before asking for the yes" (T-6338; Anita's yes 2026-12-12 to converting the real networks before each publish):
   - **Real network starts** (T-6338): `freeze.py build` converts them. To check right after the cut: `venv\Scripts\python.exe <release tree>\trainworld\pipeline\realnet.py resave trainworld\data\frozen\<stamp>\packs\real artifacts\trainworld\publish\<stamp>\starts` (about 4 min on 1 core, plus a compile on 3). Add `nyc osa` for those two (under 1 min). Good: exit 0 and "41 starts, N of 1838 lines run" (1,808 on 12-23; stopped lines are listed). Failed: a traceback, with "panicked at" naming the file. Never `ship` them.
2. Step 10, the speed test (T-7306; Anita 12-23: "set up a standard procedure so we dont make the same mistakes every time... compare like to like"): the text in the landed .claude/skills/publish/SKILL.md of T-7306, if the landing had to leave it out.
3. When a beta merges into the main game (T-7548): take `channel: "beta"` off that series' changelogs in app/src/ui/updates.ts, or main game players never see them.
