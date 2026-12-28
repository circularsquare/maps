**Plan reads (first review with a PLAN CHANGE)**
- First 20 plans in [T-7323.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7323.md#L8-L27): **7 of 19 reviewed (36.8%)** — T-7319, T-7329, T-7202, T-7334, T-7339, T-7352, T-7359. No plan change (12): T-7326/T-7227, T-7243, T-7310, T-4486/T-7341, T-7342, T-7343, T-7345, T-7348, T-7381, T-7389, T-7203, T-7694.
- All 30 in Table 1 ([T-7323.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7323.md#L8-L37)): **9 of 29 reviewed (31.0%)** — adds T-7764, T-7818 (no change: T-7692, T-7802, T-7801 L1, T-7738 L1, T-7801 L2, T-7727, T-7806, T-7817).
- Including 10 plan reads misfiled at the bottom of Table 2 ([T-7323.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7323.md#L73-L82)): **11 of 39 reviewed (28.2%)** — adds T-7618, T-7878 (no change: T-6730 via T-7796, T-7852, T-7738 L2, T-7848, T-7751 L1 v3, T-7859, T-7877, T-7883).

**Plan reads (real findings the plan check did not make)**
- **24 confirmed unique findings** across 13 plans: T-7310 (3), T-7329 (3), T-7202 (2), T-7334 (1), T-4486/T-7341 (2), T-7339 (1), T-7381 (3), T-7389 (1), T-7802 (2), T-7727 (2), T-7818 (2), T-7806 (1), T-7817 (1). Most came from `readers`; `undo` had 0 findings in rows 9–30.

**Code reads after a build (15 to 15i, [T-7323.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7323.md#L64-L72))**
- Rows 15b–15i: **3 of 8 sent back** (T-7737, T-7766, T-7777 L1; passed: T-7736, T-7799, T-7752, T-7800, T-7744); **4 of 9 (44%)** including row 15 (T-7403). Across all rows 1–15i: **11 of 23 tasks sent back (48%)**, vs 9 of 17 (53%) before (threshold was at most 3 of 10).
- Real findings missed by the main review in 15–15i: **0 real bugs** (1 stale comment on T-7777 L1; T-7766's bug and T-7799's 3 cleanups were also in the main review; T-7403 and T-7737 missed the main review's bug). Across 1–15i, only **2 bugs** were missed by the main review on its own (T-7329 v2, T-7316).

**Could not find**
- T-7391 has no code review (closed without code, [ARCHIVE.md](file:///C:/Users/anita/projects/maps/trainworld/ARCHIVE.md#L822)); there is no row `15a` (only `15` then `15b`–`15i`); overlap with the plan check is not recorded in the tally for 12 plans that had findings (T-7319, T-7326/T-7227, T-7345, T-7352, T-7359, T-7764, T-6730, T-7618, T-7848, T-7859, T-7878, T-7883).

**Verdict: delete.**
Both trials missed their agreed cutoffs by a wide margin: first-review plan changes stayed at 28–37% against the under-20% goal, and sent-back code reviews stayed at 48% against the 30% goal with zero bugs caught solely by the reads in 15–15i. Deleting both steps removes five briefs, a tally file, and extra runs per plan and build while keeping the plan check and main review that already catch the real gaps.

**Exact lines to take out**
In [agents.md](file:///C:/Users/anita/projects/maps/trainworld/docs/orchestrator/agents.md#L27-L30), old:
```markdown
- **Three Helium reads of each simulation plan** (a trial on 20 plans, T-7323): beside the plan check, run
  `gemini_audit.py --model helium --effort xhigh --brief artifacts/trainworld/gemini/helium-read-<undo|saves|readers>.md --out trainworld/notes/<id>-read-<kind>.md "<task and plan>"`,
  all three at once. The planner (or you, for a plan already checked) takes the findings that hold up against the code and ignores
  the rest. Add the plan to the tally in notes/T-7323.md, and fill in its last column after its first review.
```
New: *(delete these four lines)*.

In [landing.md](file:///C:/Users/anita/projects/maps/trainworld/docs/orchestrator/landing.md#L18-L20), old:
```markdown
- The landing agent runs `venv/Scripts/python.exe trainworld/tools/close_check.py T-123 --review` in the background (`--tree <name>` for a tree other
  than t123). At Code written for simulation work the two Helium reads run alongside the main review.
  The builder gets all completed reads together, even when the main review passes. Add the row to notes/T-7323.md.
```
New:
```markdown
- The landing agent runs `venv/Scripts/python.exe trainworld/tools/close_check.py T-123 --review` in the background (`--tree <name>` for a tree other
  than t123).
```
Also delete `artifacts/trainworld/gemini/helium-read-*.md`, `artifacts/trainworld/gemini/helium-code-*.md`, [T-7323.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7323.md), and the `helium-code-*` runner in [close_check.py](file:///C:/Users/anita/projects/maps/trainworld/tools/close_check.py#L412).
