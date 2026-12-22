# Plan: beta 0.5.0.6, a small update for the lag after an hour

Kept by the trainworld orchestrator; rewritten in place. First draft 2026-12-21 20:55. The beta is at 0.5.0.5, live at 0.4.7.4.

## The aim

Her words (12-21 ~20:50): "we should prob get this memory leak fix out asap tbh. cant deploy until im home unfortunately". She is home about
14:00 on 12-22. Everything is built, checked and waiting by then; publishing waits for her yes. She agreed to the plan at 21:00: "hotfix seems good." 0.5.1 stays a few days later with everything on
master (notes/plan-0.5.1.md).

It is cut from 51ade46f3, the last commit of 0.5.0.5's release branch, not from master: master has hundreds of commits since, meant for 0.5.1's full round of checks. (Until 12-21 22:20 this said 9433eb1f5: that is the merge back into master, which also holds four game changes 0.5.0.5 never shipped: 9baa2425d fare limit, ed6f60828, f5b13ffd9, 13661bb03. Found by T-7414's builder.)

## What goes in

| Task | What it does for players | Where it stands |
|---|---|---|
| T-7397 | The game stops slowing down over a long session | on master (a0009ab22), reviewed; being carried over (T-7414, tree t7414) |
| T-7407 | Money no longer jumps by billions after an intercity change | on master (77c41b39f); its review says it carries over cleanly, all but changelog/next.json |
| T-7254's one formula | No long spikes on wide lines when zoomed out (PC report 12-21) | on master; only the formula, if it can be taken alone |

Not in: T-7408 (Android spikes, unproven), T-7409, anything that changes a save's format, a track rule or a route.

## Where it stands, 12-22 02:30

- **Build:** artifacts/trainworld/publish/20261220-192931-v0.5.0.6/dist, publishable, beta channel, from tw/t7414 at aa629f3dc (changelog entry and 15 translations in). Rebuild it if she rewords a line. No sim/ change since 0.5.0.5, so no held saves. The tree was parked 12-22 02:14 (build folders only; branch and files intact).
- **Smoke:** the 15 checks that play the build all pass (scratch/orchestrator/smoke-0506-c.log, master's checks on the release build). The other 17 read source files, and in that run they read master's, so they say nothing about this build. On the release branch itself (smoke-0506.log) 13 of the 17 pass. shader-varyings fails the same way on 0.5.0.5 (one line shader over 8 vectors; fixed on master for 0.5.1). removed-zone-ids names 33 Canadian zones first registered 12-21 18:35, after this release's freeze, so none was ever published. picking-stacking and demand-local-steps failed on faults in the checks that master has fixed; the fixed versions could not be run on the branch (the worker's permission check refused the copies), so both were judged by reading (scratch/t7414/source-checks.md): both faults are in the checks, demandSteps.ts is unchanged since 0.5.0.5, and pick.ts means the same as before (it only holds its network weakly). Stacked line clicks are read, not run, on this build. The worker's two copies, trainworld/checks/zz-picking-stacking.mjs and zz-demand-local-steps.mjs, are still in tree t7414, untracked and not in the build: deleting them was refused to the worker, so Anita is asked.
- **Pictures (3b):** KEEP. Spikes gone, nothing worse (scratch/t7414/visual-review.md).
- **75 minutes (4):** memory between finished calculations grew 198 MB from minute 5 to 70 (0.5.0.5: 996). Panning the same all through. One 0.84 s pause at the end against 1.65 s and rising. The 0.5.0.5 run was on Vite, so freezes compare only roughly (scratch/t7414/session.md).
- **What still grows:** nothing without a limit. It is zoom shapes in use, a calculation under way and small capped lists (scratch/t7414/leak.md). The leftovers (up to about 200 MB after many edits) are fixed for 0.5.1 (T-7423, landed); 0.5.0.6 stays as reviewed and tested.
- **Money (Asia save):** fixed; Taiwan line 201's Saturday income dipped from $485M to $413M on 0.5.0.5 and stays 472 to 488 on 0.5.0.6. **New York memory:** same as 0.5.0.5 within noise, 3 runs each (scratch/t7414/money.md).
- **Release leak check:** passes, the same counts through all five rounds (scratch/orchestrator/leaks-0506.log).
- **Left:** her OK on the four English lines, her publish yes, the server deploy yes; then deploy, website push, verify, merge back, open-source sync (docs/orchestrator/publish.md).

## Before it is offered to her

1. The fixes land on master with their reviews.
2. A tree from 51ade46f3 with the fixes carried over by an Opus builder, on 0.5.0.5's own data freeze (T-7414).
3. On that tree: typecheck, the TypeScript tests, `agent_cargo.py test --full` only if sim/ changed, held saves, smoke, one perf_bench on New York
   (bytes and memory against 0.5.0.5).
3b. The spike fix, in pictures: 0.5.0.5 against the test build at the same spots, Traffic and Line view, zooms 11 to 17: where it spikes (Tokyo: Shinagawa, Ueno,
   Nihonbashi) and where it doesn't (steep swaps, joins and ordinary bundles in New York, Tokyo and her Warsaw save). Her 12-21: "i was seeing those spikes too ... i hope
   the fix doesnt make other places look worse". If any ordinary place looks worse, the fix is left out.
4. The 75-minute session again on that build, on the same save, overnight: memory kept and freezes at 75 minutes against notes/T-7397.md.
5. Changelog entry (Neon), translations; the start-menu line is hers, on the board.
6. The live game (0.4.7.4) has two of the three leaks. It gets the fix with 0.5.1 unless she asks for more.

## Server deploy, same time, her yes

shonei-server: players per build (T-7293), game version on shares (T-7296), saved games limit 128 to 256 MB an account (her yes 12-21).
