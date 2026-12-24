# Plan: 0.5.1.1, a hotfix

Kept by the trainworld orchestrator; rewritten in place. Anita, 12-24: "hotfix cut seems fine. also in general i wanna make sure people
arent unintentionally running with intercity trips disabled". Her yes covers the cut, the build and the tests; publishing is asked again.
Live: 0.5.1 (branch tw/r051 at f6be01da7, tree .tw-trees/r051, freeze 20261223-183010).

## The aim

10 of 26 in-game reports from 0.5.1 are lost map graphics, and one phone can't start its game. Small safe fixes only: no save level, no
track rule beyond T-7641's, no new data, no curve fix.

## What goes in

| Task | For players | Source on master |
|---|---|---|
| T-7628 | Lighter settings after the map's graphics die; a phone that lost them goes back to one core; after two losses while calculating, the game opens without trips (her yes, 12-24) | 967ac4f30, de08065ba |
| T-7630 | Running out of memory no longer turns intercity trips off for every game; a note says when they are off | f40aed7a7 |
| T-7664 | Save and reload doesn't leave two copies of a game on the account | scratch/t7505/account-r051.patch |
| T-7623 | Copying a bus line works again | scratch/t7623/r051.patch (master 960ba09e9) |
| T-7641 | No false level crossings on real networks (her OK on R10, 12-24) | cf3b9679d |
| T-7650 | The map draws track plainer when the graphics card refuses its buffers | 6594681ac |
| T-7629 | Cards, panels and menus fit the window | d1add8da3 |
| T-7616 | Prices stay on Construct buttons | 8853a4fdd, 4a7b7638a |
| T-7606 | Trips don't go missing when figures are kept through edits | c27e5e623 |
| T-7605 | Satellite pictures in Korea and southern Canada | 733c9f4a0 |
| T-7602 | Line groups don't nest | db64c7ab9 |
| T-7604 | New lines don't skip a number | 9105a7162 |
| T-7554 | Loops whose second lap skips a stop earn money again (0.5.1: running cost, no income) | in work, tree t7554; not chosen yet between two fixes, not built on r051 |

Not in: T-7617 (curves), T-7631, T-7552, T-5907, T-7460, T-7646. T-7642's text only if she acknowledges it in time.

## Where it stands, 12-24 10:20

The twelve fixes are on tw/r051 (44b681e59 to 76df44b79) with two review fixes (9e1bd751a). Both reviews done (artifacts/trainworld/review/r0511-neon-start.md and
r0511-neon-play.md). Full suite and held saves run; both run again once T-7554's fix is in. Translations and the build wait for her OK on the texts.

## Before publishing

1. The fixes on tw/r051, one commit each; typecheck, gates, the full Rust suite, held saves.
2. A build on freeze 20261223-183010, smoke, `perf_bench ... --leaks`, one game on a phone-sized page with the graphics lost twice.
3. A release review of the difference to 0.5.1.
4. Changelog on the board, translations of new strings, her OK on new player text (sections A and B of
   artifacts/trainworld/review/text-for-anita-2026-12-24.txt).
5. Her yes.

## Save level

The build must say save level 110: `node artifacts/trainworld/scratch/r0511/level.mjs <the build's track WASM>`. The tree's test build said 112 on 12-24 (notes/T-7668.md); release builds count it afresh.

## Changelog

On the board: Changelog, "Hotfix 0.5.1.1" on the switch. It is tree r051's own changelog/next.json, so use that tree's tools/changelog.py. T-7554's line is r051-7, hidden:
`changelog.py hide r051-7 --show` once its fix is in. After Anita's edits: translate, then `changelog.py publish --version v0.5.1.1` from r051 (it needs her start-menu line). No
`agent-tree.mjs finish` on r051 before that. Afterwards take the entry out of serve.py's CHANGELOGS and hide the shipped copies in master's list: c1057 c1058 c1059 c1061 c1063 c1065 c1070 c1073 c1075 c1083.

## Added on 12-24, after the cut

- T-7554's small loop fix (both ways, Exact stops off, a second lap with fewer stops). Master gets a wider rule; on the merge back master's version stays.
- T-7670: one line, `precision highp int;` in the station shader, for stations that don't draw on one Android phone. The cause is likely (about 75%), not proven.

## State, 12-24 11:05

r051 at d8cc91819 has everything. Full suite 1,365 passed, level 110, held saves (landing set, 10 saves) 0 failures; all 41 were clean before the loop fix. ad71140bcb914d42f makes the test build
(artifacts/trainworld/publish/20261223-183010-v0.5.1.1-t1) with smoke, perf_bench, the phone game and an address on 8800 for Anita. The final build comes after her changelog edits, their translation and `changelog.py publish`.

Anita playtested the test build t1 on 12-24 about 11:45: "playtested. everything esems fine far as i can tell". Not a yes to publish. Left: her changelog edits and start-menu line, their translation, `changelog.py publish`, the final build with its checks, her yes.

State, 12-24 12:35: the final build has passed everything: publish/20261223-183010-v0.5.1.1-r1 (r051 at d85d89fc7, build 11674), on 8800 as trainworld0511. Save level 110, held saves 41 of 41 (1,849 lines), smoke 32, leak check exit 0, changelog in English and Turkish, a loop line earning, the same as 0.5.1 in the comparison (one count, 23 periods solved at load against 22, not looked into). Full Rust suite ran on the same sim code. Logs scratch/r0511/build2. Waiting for Anita's yes to publish.

**Published 12-24 about 13:20**, on Anita's yes ("yeah we can publish"): build my1szh8z, data folder v0.5.1.1 on R2, website 7baf519, every check of `deploy.py --verify --page` passed once the cached page had expired. The open-source copy is committed in ../trainsworld-export (23fabec) but not pushed: the push was refused, and Anita is asked. tw/r051 is being merged back.
