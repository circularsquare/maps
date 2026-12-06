# T-5524 Rules Audit — Anita's Answers (2026-12-06)

Apply ALL approved deletions + conflict picks cleanly at one orchestrator handover (after K2 is settled):

- **47 deletions:** All 47 approved (0 kept).
- **K1:** **(b)** — allow a generated property test only as the invariant-fix step, written after the fix, checking the stated invariant (does not hunt for new failures).
- **K2:** **(a)** — keep the 2,000-line landing gate strict as-is (no tool tweak during track core; drop the conflicting 1,500-line mechanical-split prose if redundant or clarify it applies only when a file causes 2+ compactions).
- **K3:** **(b)** — orchestrator delegates failure/trend diagnosis to a read-only subagent (10–30 lines) and writes `--diagnosis` from that.
- **K4:** Keep **10–30 lines**; fix `.claude/skills/takeover/SKILL.md:44` (10 -> 30) and `notes/rule-history.md:51`.
- **K5:** **(a)** — **two** planned divergences: Terminal-station scissors (`D2`) and crossover proposer (`D1`); `orchestrator.md` points to `docs/track-rules.md` D rows (already aligned by `T-5521`).
- **K6:** Yes — remove "Rust" from the hand-claim list (`agent_cargo.py` claims its own cores).
- **K7:** Current settings wins (calling Fable is fine); drop the outdated `notes/rule-history.md` line; keep "agents don't call the advisor unless the brief says so".
- **K8:** **8** (whatever is in `docs/orchestrator.md` "Current settings"); ask before going above it.
- **K9:** Cross-model review follows `docs/orchestrator.md` "Current settings"; reference says "saves review before landing".
- **K10:** One unified retry/circuit-breaker rule preserving the **full gravity** of BOTH: (1) stopping after 2 fix/review rounds to diagnose/redesign before a 3rd run (`tasks.py` refuses 3rd run or >2h without `--diagnosis`), AND (2) the hard 6-run / 6-h ceiling requiring `--anita-ok` (don't water down the 2-round / pre-3rd-run diagnosis stop).
- **K11:** Orchestrator's pick -> adopt the cleaner SHA wording in `CLAUDE.md` (stash with a unique name, apply by SHA, drop by name).
- **Additional 12-06 updates to fold in at handover:**
  - Replace the "repeat unanswered items needing Anita in every message" rule (`docs/orchestrator.md:41`, `SKILL.md:24`) with: track unanswered asks in `asks.json` without repeating them every message; when Anita asks for a summary, present all unanswered items in plain English with full context.
  - Clarify `docs/orchestrator.md:87` that `--review` applies to all read-only launches (reviews, diagnoses, and surveys), not only code reviews.
