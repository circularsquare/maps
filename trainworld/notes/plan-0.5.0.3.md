# Plan: beta 0.5.0.3, a hotfix for track faults

Kept by the trainworld orchestrator; rewritten in place. Last updated 2026-12-14 16:20 by orchestrator 15.
Anita, 12-14 16:08: "yeah so i think our goal is mostly to get these fixes in as a 5.0.3 hotfix tbh." Features and speed moved to notes/plan-0.5.0.4.md.

## The aim

Adding or deleting a track changes only that track, lines keep running, and lines are drawn with an even width. Her Berlin game
(artifacts/trainworld/scratch/orchestrator/berlin/) is the test.

## Must be in

| Task | What it does for players | Where it stands |
|---|---|---|
| T-6569 (her: "lets definitely fix this first") | No crash when editing a game that has run for many days (bzhc, the Japanese player) | Cause found and fix measured (3.9 GB to 0.25 GB); building, Neon, since 16:20. First in line |
| T-6501, T-6512 | Extending track never moves a station's placed track; no crash on a line that no longer exists | T-6501 landed 12-14 (3fd43c4c4). T-6512 waits for cores: rerun its landing |
| T-6551 | Deleting or adding a track leaves the other tracks' joins alone; old saves repaired | Building, Neon, since 16:28 |
| T-6554 (takes in T-6555) | Adding or deleting a track never moves placed track, and an added track never overlaps its neighbor | Planned as one landing, about 115 min, after T-6551; plan check running |
| T-6570, T-6571 | Passing tracks run straight beside the platforms, and adding them never breaks the line | Regression in 0.5.0.2, cause found (notes/passing-tracks-shape-2026-12-14.md); 60 and 45 min after T-6501; plans needed |
| Line width | A line keeps its width, and a lone high-speed line its stripe | Cause found (notes/line-width-changes-2026-12-14.md); goes into T-6176 (lands before T-6201). T-6568 is the rest, 0.5.0.4 |

Right after these fixes, not before (Anita 12-14: "try to keep it somewhat light. we can do this afterward"): T-6519 (any edit that moves placed track fails its test) and T-6573 (one table of track edits at every landing).

## In if ready, small and safe

T-6550 (red banner on far lines), T-6540 (Save and quit right after opening a game), T-6553 (buttons after a waypoint), T-6201 (trains on their
own track), tools and docs (rel0502, T-6546, T-6548).

## Held until the release branch is cut

Finished or building work that moves figures or rules: T-6525 (fares), T-6542 (terminal platforms), T-6366, T-6462, T-6522, the speed landings.
They keep building in their trees; they land right after the cut.

## Before publishing

Cut a release branch, changelog and translations on it, new strings OK'd by her, one light smoke run, speed tests on the three saves, her
Berlin save opened and her steps replayed, her yes. Steps: the `publish` skill.
