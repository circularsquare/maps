# Plan: beta 0.5.0.3, a hotfix for track faults

Kept by the trainworld orchestrator; rewritten in place. Last updated 2026-12-14 18:40 by orchestrator 16.
Anita, 12-14 16:08: "yeah so i think our goal is mostly to get these fixes in as a 5.0.3 hotfix tbh." Features and speed moved to notes/plan-0.5.0.4.md.

## The aim

Adding or deleting a track changes only that track, lines keep running, and lines are drawn with an even width. Her Berlin game
(artifacts/trainworld/scratch/orchestrator/berlin/) is the test.

## Must be in

| Task | What it does for players | Where it stands |
|---|---|---|
| T-6569 | No crash when editing a game that has run for many days (bzhc, the Japanese player) | Landed 12-14 (4771efa67) |
| T-6501, T-6512 | Extending track never moves a station's placed track; no crash on a line that no longer exists | Landed 12-14 |
| T-6551 | Deleting or adding a track leaves the other tracks' joins alone; old saves repaired | Reviewed, last tests running |
| T-6554 (takes in T-6555) | Adding or deleting a track never moves placed track, an added track never overlaps its neighbor, and Add passing tracks no longer pulls a line apart | Reviewed and fixed; rebases onto T-6571, then T-6551 |
| T-6571 | New track, passing tracks and loops keep their spacing along the whole platform | Landed 12-14 (14b401939) |
| T-6570 | Passing tracks, the rest (lengthening a station, an island near a merge) | Left the hotfix 12-14 18:30, for 0.5.0.4 |
| Line width | A line keeps its width, and a lone high-speed line its stripe | Only if it fits alongside (her 16:45); T-6176 paused |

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
