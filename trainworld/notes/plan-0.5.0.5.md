# Plan: beta 0.5.0.5, the last update before the beta merges into the main game

Kept by the trainworld orchestrator; rewritten in place as things land. First draft 2026-12-19; rewritten 2026-12-20 17:30.
The live game is still 0.4.7.4. Publishing waits for her yes, as always.

## The aim

Her call (12-20): 0.5.0.5 is the last update before the beta merges into the main game, game-breaking fixes only.
She plays it on 8800 tomorrow morning (12-21); publish after that. The merge follows a few days later as 0.5.1, with the
held tasks and more changes. Everything else waits for 0.5.1.

## What goes in

| Task | What it does for players | Where it stands |
|---|---|---|
| T-7258 | Lines in a bundle stop flip-flopping width and order | On master |
| T-7260 | Deleting track just past a station is allowed | On master |
| T-6566 | An unbuilt station leaves built rails alone | On master |
| T-7263 | Waiting room box keeps one size | On master |
| T-7264 | Walking transfer dots no longer come from 2 km away | On master |
| T-7283 | Reach tool gets a skinnier eyedropper | On master |
| T-7261 | Impossibly tight curves can't be placed or built | On master |
| T-7245 | Train lines drop their stops at BRT stations on load | On master |
| T-7253 | Sao Paulo Line 2 no longer turns 3 km late | Done in tree t7253; lands when world data's Indonesia run ends (about 19:15; refused while it runs) |

Brazil's rebuild is synced to master (09036bcb7), so her Sao Paulo saves load again.

## Must before publishing

1. Land T-7253 once the Indonesia run is over (`agent-tree.mjs finish t7253`, no pin).
2. Release checks from docs/orchestrator/publish.md "Release prep":
   - one Gemini adversarial pass over everything since the last publish, then one fix round;
   - text and translation sweep across all locales, and her OK on any new strings;
   - `agent_cargo.py test --full` and `held-saves.mjs` on all 40 saves;
   - smoke and perf_bench on the three saves;
   - a release branch on the tested commit's freeze, merged back after the deploy.
3. The 0.4-conversion count on the held 0.4 saves: lines not running, and lines more than 5% longer.
4. Her Sao Paulo saves: T-7264 (no long walking dots) and T-7253 (Line 2 turns at the right place). If the 40-save check flags
   held save trainsworld-sao-paulo-day-925 line 17, pin it with the reason.
5. Rebuild 8800 with the cut for her playtest, then the publish waits for her yes.
6. Release findings since 0.5.0.4 (T-7131 to T-7133, all P3) don't block. Changelog pass and her board review as usual.

## After 0.5.0.5 (lands into 0.5.1)

Done and held: T-6532, T-7226, T-7198, T-7255, T-7254, T-7250, T-4483 (tree t4335), T-7286, T-7287, T-7289 (fixing a review
finding), T-7252 (timing compare running). Then T-7288, T-7292, T-7295, T-7192 and followers, T-7265, T-6558, T-7219, the
loading tasks, and the beta exit list plus memory before the merge.
