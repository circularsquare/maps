# Plan: beta 0.5.0.2 and what comes after

Kept by the trainworld orchestrator; rewritten in place as things land. Last updated 2026-12-14 02:50 by orchestrator 2.
0.5.0.1's plan is notes/plan-0.5.0.1.md (shipped to the beta 12-13 00:38).

## The aim for 0.5.0.2

Real world network starts run their lines, and the beta's fixes since 0.5.0.1 reach players: removing track takes its
stations, quick stop clicks show up sooner, no sideways jump when drawing off a bundle. Release timing is loose: when
the blockers below are done. Publishing still waits for Anita's yes.

## What goes in, and where each stands

| Task | What it does for players | Where it stands |
|---|---|---|
| T-6451 | Real-network packs' lines run again (no turnbacks were laid since strict routing) | Landed 12-14: Chengdu 0 of 23 lines running before, 23 of 23 after. Was the publish blocker |
| T-6434 | Chengdu's real network ships with lines 7 and 14 running | World data's: its data steps and ship, now that T-6451 landed |
| T-6330 | More than 99% of real world network starts' lines run | Probe re-run on current master owed (not started) |
| T-6441 | Removing selected track also removes the stations on it | Landed 12-14 |
| T-6426 | Quick stop clicks on a big save show up much sooner | Landed 12-14 (measured: 42-63% sooner on boblovespi's save) |
| T-6452 | Track drawn off a bundle has no sideways jump (her R6 wording; E36 dropped) | Built, full tests pass; Neon is fixing three review findings |
| T-6428 | Weik's Singapore line reaches Kuala Lumpur, Padang Besar turns back | Her check on 8800 after a rebuild |
| T-6429 | No directions box on a desktop click in the platform picture | Her check on 8800 after a rebuild |
| T-6088 | Her Tallinn line shows one tram | Her check on 8800 after a rebuild |
| T-6310 | The beta shows its changelog on the landing page | Her board read of the changelog |

Also landed since 0.5.0.1 and going in: T-6442, T-6448, T-6440, T-6445, T-6443, T-6444, T-6446, T-6447, T-6453
(ferry ports list x), and the code health landings (no player change).

## Before publishing

- 8800 rebuilt from master so she can do T-6428, T-6429 and T-6088 (8800 is at ebd40a6b, about 70 commits behind).
- T-6330's probe re-run on master.
  Both start about 06:00 on 12-14 (her 12-14: "sure can start those at like 6am ish").
- The release prep step (the `publish` skill): the real network packs converted with this release's repairs (T-6338),
  the changelog for her look, and her yes.
- A short-lived release branch cut at the tested commit (her 12-13, DECISIONS Tooling and process).

## Beta exit conditions (when 0.5 stops being a beta)

Unchanged from 0.5.0.1's plan: no line newly not running on the community saves we hold; more than 99% of the real world
network starts' lines running (T-6330); first map, loads and edits within 20% of 0.4.7 on the three test saves; every
track tool usable by tap. They don't gate 0.5.0.2, which is another beta.

## After 0.5.0.2, in order

1. **Stop editing speed** (T-6311): T-6454 measures where a stop click's 1.4 s goes on boblovespi's save, then cuts the
   biggest part; T-6460 (her yes 12-14) shows the new stop list before the trains update.
2. **Code health** (her 12-13): the track and drawing areas' remaining findings (T-6455, T-6456), then the next areas.
3. **Then** the track model clean-ups and how lines and bundles are drawn.

## Not in this plan

World data's work (Europe's no-cut re-solve T-6263, T-5548, T-6386, T-5959) runs on its own track.
