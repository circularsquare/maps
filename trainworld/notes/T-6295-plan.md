# T-6295: the no-cut documents made one consistent set, duplicates removed

Her 12-12: "lets first make documents uniform and consistent, and remove duplicates. be methodical about this, as it
matters a lot that it's clear. and lmk for any non obvious calls you make". Why: talking with agents she felt "pulled in
weird directions", because the plan lived in several documents written at different times that disagree.

## The source of truth

`notes/no-cut-plan.md` (rewritten 12-12 by the world-data orchestrator, her decisions of 12-12 in it) and the four
DECISIONS.md Demand entries dated 2026-12-12. Where another document differs from them, the other document changes.
If you think no-cut-plan.md itself is wrong or unclear, say so in the report; don't change its decisions.

## Documents in scope

- Plans: notes/no-cut-plan.md, notes/europe-rebuild-plan.md, notes/T-5548-plan.md, notes/T-5548-europe-plan.md,
  notes/T-5548-europe-check.md, notes/T-5548-europe-speed.md, notes/border-falloff-question.md,
  notes/T-6292-plan.md (its "within 20%" band and gate become her 40%).
- Decisions: DECISIONS.md Demand and World data entries on the cut, seams, near-line taper, state lines, curves
  (12-06 T-4053, 12-07 T-5548, and any other).
- Spec and docs: docs/demand-worldwide.md (commutes between zones, borders), docs/zones.md, docs/demand.md index,
  docs/demand-plain.md, SPEC.md lines on commuting across zone lines, docs/world-run.md if it names the cut,
  wiki pages that state the cut (wiki/RULES.md first).
- Tasks: TASKS.md blocks of T-5548, T-5549, T-6263, T-5960, T-6292, T-6293, T-6294 and any other open task about the
  cut, seams, taper, state lines or commute curves; LINES.md's line for them.

Out of scope: notes/T-5548.md and notes/T-6294.md (agents are writing them now), notes/handoff*.md, code and data
files (borders.json included), TODO.md and todo.txt (hers).

## The rules to apply

1. **One home per thing.** The plan: no-cut-plan.md (plain, hers). Working detail for Europe's queue jobs:
   T-5548-europe-plan.md. Every other plan file either holds something nothing else holds, or its live content moves
   to one of those two and the file goes to notes/archive/ with a one-line pointer left where links point at it.
   europe-rebuild-plan.md is her name for the Europe round: merge it into no-cut-plan.md as a Europe section unless
   that makes the page unreadable; say which you chose.
2. **The spec says what is true now.** Today most countries still have the cut; Japan has none. Spec text describes
   the live mechanism plainly and points to no-cut-plan.md for what is changing, never states a plan as current, and
   never contradicts no-cut-plan.md about what is decided.
3. **DECISIONS.md**: entries the 12-12 ones overturn are edited or removed per the rules at the file's top (one
   copy of each choice; the 50-word limit; a source named).
4. **Tasks**: each open task's title, Context and Goal match the plan; a task the plan has made moot gets closed with
   `tasks.py close <id> --reason "..."`; nothing about these is left duplicated across two tasks.
5. Plain words, her project's vocabulary; no section numbers or code names standing alone in text she reads.

## Report

Every non-obvious call, one line each, marked "Call:" (she asked to hear these). A list of files changed, moved or
archived. Anything still contradictory that you could not settle. `tasks.py check` and `gates.mjs --change docs` pass.
