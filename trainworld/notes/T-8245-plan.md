# T-8245 plan

**Call made mid-build, 12-29 05:39 (orchestrator, answering t8245's question 1):** Yes, add it in your own tree with changelog.py: the changelog merges at the landing. Question: "T-8245 reproduced a click deleting track in empty space between rails, so a noticeable fix. next.json is listed for t8237 and the brief says leave their files alone. Should I add the raw changelog item in my own tree with changelog.py (my pick since separate worktrees), or leave it for landing?"

**Call made mid-build, 12-29 05:49 (orchestrator, to t8245):** Neon: FIX 1, artifacts/trainworld/review/t8245-T-8245-final-20261229054449508324-neon.md in the main folder: track placed since the drawn network was last built is only in clickNet, so Delete can't take it at once any more (T-4214, checks/t4214-waiting-clicks.mjs). Check it against the code; it looks right. Use the simplest form that keeps the gap fixed: where trackAt finds nothing, hit-test only the pieces the drawn network doesn't have yet, by their rails (railAt), with the same reach; no centre line. Then run checks/t4214-waiting-clicks.mjs once and your gap check once more. Typecheck, gates, short report.

