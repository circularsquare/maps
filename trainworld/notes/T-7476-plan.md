# T-7476 plan: prune the nightly checks and make the run short

**Changed after the review (12-22), over anything below:** the first part of `t3239-hsr-market-route.mjs` stays and runs nightly: no browser, under a second, it checks `marketFareWeight` and `fareFactors` for every country in market-rows.json. Its browser part and `demandClient.marketTrip` still go. Nothing kept covered the fare weighing that once sent most long high-speed trips onto slower lines.

**Settled after the plan check, 12-22 (orchestrator):**
1. Files are deleted with `git rm trainworld/<file> ...`, not `agent-tree.mjs delete`.
2. `stagedAt` goes from rendererTrains.ts too, where it is written.
3. Approved changes to expected results: the ones section 3 lists, and standing.test.mjs's line that expects "not due" for exit code 3.
4. The comment in t3225-real-load.mjs that names t2850 goes.
5. "Fold into" means the kept check already covers it: the kept file is not edited.
6. Only `--record` claims cores under the name `standing`.
7. If a check on the delete list has changed on master since the plan (t3346 landed with T-7473; tree t5906 may touch t2215), it is still deleted.

## 1. Summary for Anita

- Every night the game is run through a set of automatic checks. There are 163 now. **59 stay, 93 are deleted, and 11 leave the nightly run** but are kept for when they are needed.
- A full run should take **about 50 to 60 minutes**, down from over 17 hours. It stops by itself at 90 minutes.
- What stays:
  - saves load and don't get lost
  - the game recovers from a crash or a stalled download
  - fares and rider figures come out right
  - clicks and edits land where they should
  - the tutorial can be finished
  - the game works on non-default settings
  - the tools that land our work don't lose any
- What gets deleted:
  - **Drawing details (31):** line bands, arrows, the schematic's rivers, train overlaps. Each was made to finish one task, and many no longer match the game.
  - **Mouse walks of one tool (32):** track, station, bus, ferry, flyover. One walk that builds a line with the mouse and by touch stays.
  - **One panel or label each (12):** a wrong label is seen quickly and costs a player nothing.
  - **Doubles (9):** for example a second tutorial walk, and three fare checks that other tests cover.
  - **Measuring scripts, and scripts that can't run on their own (9).**
- The 11 that leave the run: 3 need the account server, 3 belong to adding a city or a world data run, 3 test our own tools or old saves and are slow, and 2 are already run by the main smoke check.
- The run went wrong because it read files that were changing under it, and waited for free cores before every check. It will now use its own frozen copy of the game and take its cores once.
- After the first short run, each real failure becomes its own task. I expect 5 to 9.
- Four checks being deleted may have seen real faults. They are listed in section 7 so they aren't lost.

**One landing, about 80 minutes of one worker.** Goals: none further away.

## 2. Every check

- Seconds are from last night. `*` means it failed, so the number is mostly a 180 s timeout and not its real length.
- "Run" means last night's failure came from files changing mid-run. "Outdated" means the check no longer matches the game. "Real?" means it may be a fault in the game.
- I read every header, the failure logs and the assertions of the borderline ones. I did not trace a Rust test for each deleted mouse walk. Those go because they fail test (a) or no longer build their layout.

### Keep (59)

| File | Sec | Why | Last night |
|---|---|---|---|
| smoke.mjs | 687 | does the game start and play; runs first | ok |
| settings-matrix.mjs | 290 | only check of non-default settings | ok |
| t1826-saves.mjs | 188 | save safety | ok |
| t1053-load-check.mjs | 59* | saves naming removed zones load | Real? A line note's city is wrong, twice |
| t3302-player-saves.mjs | 186* (3 min) | a player's save hung on load | Run |
| t3734-two-tabs.mjs | 186* (75 s) | two tabs overwriting one save | Run, likely |
| t3734-load-gap.mjs | 186* (5 min) | edits lost while another game loads | Run, likely; also T-7092's timing fault |
| t3734-stops-out.mjs | * (1 min) | stop clicks lost on save or quit | Run |
| t1007-panic.mjs | 181 | track worker crash recovers | ok |
| t1174-panic-recover.mjs | * (4-8 min) | demand worker crash recovers | Real? Figures equal, station not answered |
| t2704-worker-retry.mjs | 186* (1 min) | failed worker download is retried | Real? Timed out before the export fault too |
| t3196-download-stall.mjs | 186* (3 min) | Construct survives a stalled download | Run, likely |
| t3303-fare-spike.mjs | * (2 min) | a huge fare must never pay out | Run |
| t3303-local-fares.mjs | * (2 min) | early results don't pay wrong fares | Run |
| t4055-stale-final.mjs | * (2 min) | final figures use the packs open now | Run |
| t2793-figure-dips.mjs | 884, cut to about 330 | riders and money don't dip after an edit; run with 3 of its 8 edits | ok |
| t1270-terrain.mjs | 56 | terrain reaches the track price | ok |
| t1148-market-rule.mjs | 91 | app's copy of the trip rule equals the sim's | ok |
| t1177-cross-everyday.mjs | 21* | everyday trips across a zone line | Real or outdated: Boston figures don't move (T-6065) |
| t301-worker-check.mjs | 62 | real demand worker's figures | ok |
| t325-bare-check.mjs | 23 | zone with no station equals the full solve | ok |
| t409-worker-check.mjs | 57 | market pairs split by network | ok |
| t1862-noise-keep.mjs | 115 | kept results stay right | ok |
| t3925-restart-solve.mjs | 253 | interrupted solve equals a full one | ok |
| t4220-aside-equal.mjs | 113 | side solve equals the main one | ok |
| t3903-view-fields.mjs | 5 | no network field lost on the way to demand | ok |
| t2935-held-count.mjs | 7 | held trains count | ok |
| t4117-coarse-goals.mjs | 0.5 | stars count rough figures | ok |
| t3373-plan.mjs, t3373-sums.mjs | 0.5 | demand split rules | ok |
| t5382-aux-invariants.mjs | 0.2 | demand split rules | ok |
| t5453-split-balance.mjs, t5453-standin.mjs | 4 | demand split, kept results | ok |
| t4153-net.mjs | 188* | drawn network equals a full rebuild | Real? Line 221's end, twice (T-6974) |
| t4170-one-path.mjs | * (2 min) | edits shown at the click are not lost | Run |
| t4214-waiting-clicks.mjs | * (1 min) | a click after an edit acts on the new map | Run |
| t4509-zoom-edits.mjs | * (1 min) | edits while zoomed out draw | Run |
| t3556-play.mjs | * (5 min) | the one mouse and touch walk that stays | Run |
| t671-station-snap-check.mjs | 0.5 | proof of two track rules | ok |
| t2192-ferry-routes.mjs | 14 | ferries stay on water | ok |
| t2123-tutorial.mjs | * (4 min) | a new player can finish it | Real? First card stays on "line", twice |
| gates.test.mjs | 41 | tool test | ok |
| landings.test.mjs | 26 | tool test | ok |
| remove.test.mjs | 14 | tool test | ok |
| t5149-locks-settle.mjs | 26 | landing locks | ok |
| t5411-line-limit.mjs | 3 | landing gate | ok |
| l10n-write, progress, ledger-changes, held-saves, landing-checks, track-rules, tree-links, standing, deletes, park, play-invariants, linecounts-board, wasm-count (13 `.test.mjs`) | 15 in all | tool tests, nearly free | ok |

### Leave the nightly run, keep the file (11)

| File | Sec | Who runs it |
|---|---|---|
| held-saves.mjs | 921* | a landing that changes save loading. Real? Two New York lines are 654 m and 102 m off their pinned routes |
| chain.test.mjs | 644 | the worker changing the landing tool |
| landing-commit.test.mjs | 226 | the same |
| t5495-clock-msg-table.mjs | 0.6 | smoke already runs it |
| t3225-real-load.mjs | 2700* | smoke runs New York; all cities before a release. Run |
| t2213_packs_load.py | skipped | world data run (docs/world-run.md) |
| t066-worker-check.mjs | 16 | adding a city (docs/adding-a-city-by-hand.md) |
| t149-worker-check.mjs | 46 | the same |
| t988-cloud.mjs | skipped | account changes; needs shonei-server |
| t2614-cloud-fail.mjs | skipped | the same |
| t3395-saves.mjs | skipped | the same |

### Delete, or fold into a kept check (93)

**Drawing details (31)**

| File | Sec | Why |
|---|---|---|
| t1071-train-count.mjs | 83 | delete: a Rust timing test holds a nearby rule |
| t1168-layout.mjs | 11 | delete: one panel diagram |
| t1791-layout.mjs | 13 | delete: one panel diagram |
| t1792-idle-bullets.mjs | 70 | delete: dimmed bullets |
| t1799-bands.mjs | 186* | delete: band order |
| t1965-follow.mjs | 186* | delete: outdated, 0 frames sampled |
| t2018-trail.mjs | 186* | delete: outdated, 0 frames sampled |
| t2217-buildings.mjs | 2 | delete: station building shapes |
| t2222-band-sweep.mjs | 186* | delete: band widths |
| t2232-passing-panels.mjs | 186* | delete: outdated |
| t2233-passing-map.mjs | 208 | delete: a look at passing tracks |
| t2261-graph-anchor.mjs | 186* | delete: schematic internals |
| t2290-line8-game.mjs | 0.2* | delete: makes a fixture for deleted checks |
| t2405-diagram-hidden.mjs | 20 | delete: loads 0 lines and passes (T-6755) |
| t2405-express-game.mjs | 0.2* | delete: makes a fixture for deleted checks |
| t2580-sheet-water.mjs | * | delete: outdated, save missing |
| t2980-terminus.mjs | 292 | delete: look of trains at a line's end |
| t2991-arrows.mjs | 186* | delete: outdated |
| t3082-tight-curve.mjs | 186* | delete: outdated; rule R108 has Rust tests |
| t3117-flyover.mjs | 186* | delete: outdated |
| t3134-single-ghost.mjs | 186* | delete: outdated |
| t3157-look.mjs | 186* | delete: flyover look |
| t3161-single-lead.mjs | 186* | delete: one join's look |
| t3164-unusable-oneway.mjs | 186* | delete: one badge |
| t3264-overlaps.mjs | 186* | delete: a survey of overlaps |
| t3297-mirror.mjs | * | delete: outdated |
| t3358-river-banks.mjs | 101* | delete: schematic rivers |
| t3364-off-sheet-water.mjs | 58 | delete: schematic rivers |
| t2901-terrain-world.mjs | 69 | fold into t1270 |
| t2613-terrain-net.mjs | 81 | fold into t3196 |
| t671-ghost-hover.mjs | * | delete: ghost's first frame |

**Mouse walks of one tool (32).** t3556 stays as the general walk.

| File | Sec | Why |
|---|---|---|
| t1811-track-tool.mjs | 186* | fold into t3556 |
| t1869-drag.mjs | 186* | delete: platform drag |
| t1870-station-follow.mjs | 114 | delete: ghost follows pointer |
| t1898-select.mjs | 298 | delete: Select tool |
| t2194-ferry-tool.mjs | 186* | delete: outdated button text |
| t2430-station-tag.mjs | 186* | delete: outdated |
| t2683-keep-names.mjs | 186* | delete: outdated |
| t2764-line-colour-quick.mjs | 186* | delete: outdated |
| t2766-stopwait.mjs | 186* | delete: stop click waits; t4214 is near |
| t2899-loops.mjs | 99 | delete: bus and ferry loops |
| t2951-add-point.mjs | 62 | delete: one drag |
| t2981-oneway.mjs | 186* | delete: outdated |
| t2987-top-speed.mjs | 186* | delete: outdated |
| t2992-bus-transfers.mjs | 186* | delete: outdated snap |
| t3007-passed-shared.mjs | 59 | delete: one button |
| t3021-loopback.mjs | 186* | delete: outdated |
| t3059-rebuild.mjs | 186* | delete: outdated |
| t3078-hsr-platform.mjs | 30 | delete: one station length |
| t3083-build-exits-view.mjs | 186* | delete: outdated |
| t3084-bus-edit.mjs | 67 | delete: bus editing |
| t3093-single-track.mjs | 186* | delete: its rule changed in T-3352 |
| t3094-oneway.mjs | 186* | delete: outdated |
| t3109-loopclick.mjs | 123 | delete: clicks per job |
| t3137-single-join.mjs | 85 | delete: one join |
| t3149-clicks.mjs | * (10 min) | fold into t3556 and t4214 |
| t3153-trackmode.mjs | 186* | delete: one mode |
| t3162-branch-hit.mjs | 186* | delete: one hit area |
| t3166-quad.mjs | 186* | delete: quad track walk |
| t3169-flyover-speed.mjs | 186* | delete: already stale (T-7115) |
| t3241-rebuild-stations.mjs | 186* | delete: one rebuild case |
| t5419-tallinn-invariants.mjs | 247* | delete: edits an old save, against her 12-14 rule |
| t6713-crossover-undo.mjs | skipped | delete: a one-off probe |

**One panel or label (12)**

| File | Sec | Why |
|---|---|---|
| t1832-keep.mjs | skipped | delete: one dot |
| t2125-edit-note.mjs | * | delete: see section 7 |
| t2215-no-route.mjs | 186* | delete: one label's count |
| t2365-trip-graph.mjs | 186* | delete: one graph |
| t2411-profit-map.mjs | * | delete: see section 7 |
| t2787-line-money.mjs | 186* | delete: one chart |
| t3144-community.mjs | 186* | delete: mocked server, outdated |
| t3316-currency-default.mjs | 0.2 | delete: unlikely to break |
| t3346-schedule-panel.mjs | 186* | delete: panel walk |
| t3385-diagnostics.mjs | 32 | delete: the next player report would show it |
| t3521-weekends.mjs | 186* | delete: panel walk |
| t3768-panel-gaps.mjs | 186* | delete: spacing |

**Doubles (9)**

| File | Sec | Fold into |
|---|---|---|
| t2213_islands.py | * | nothing: its data file is gone |
| t2266-fare-lag.mjs | 186* | the two t3303 checks |
| t2682-editnote.mjs | * | same subject as t2125, deleted too |
| t2773-pending-dip.mjs | * | t2793 |
| t2794-phone-tutorial.mjs | * | t2123 |
| t2850-main-menu.mjs | 39 | smoke's start menu part |
| t3239-hsr-market-route.mjs | * | t1148 and t409 (nearest cover, not identical) |
| t3567-line-fare.mjs | * | Rust `a_fare_multiplier_on_one_line_loses_its_riders_and_scales_its_fares` |
| t3578-line-base.mjs | * | Rust `a_lines_own_base_multiplier_reaches_the_solve_and_the_fares` |

**Measuring scripts and ones that can't run alone (9)**

| File | Sec | Why |
|---|---|---|
| t1205-memory.mjs | * (20 min) | delete: memory-breakdown.mjs measures this |
| t2088-ridership.mjs | 896 | delete: information only; riders_check.py does it per release |
| t2794-mobile-memory.mjs | 112 | delete: measurement |
| t2802-memory.mjs | 138 | delete: measurement |
| t3160-phone-start.mjs | * | delete: needs a production build |
| t328-cache-check.mjs | skipped | delete: needs a prepared profile |
| t3599-replay.mjs | skipped | delete: tuning tool |
| t3599-time-left.mjs | * | delete: tuning tool |
| t4075-on-track.mjs | skipped | delete: noise (T-7116) |

### Expected length

| Part | Minutes on one lane |
|---|---|
| smoke, alone first | 11.5 |
| saves | 14 |
| crash and download recovery | 15 |
| money and figures in the browser | 13 |
| figures without a browser | 13 |
| map and edits | 12 |
| settings, tutorial, tool tests | 11 |

After smoke that is about 78 minutes over two lanes, so 39. The total is about 51, plus retries and making the copy.

## 3. The run

**Invariant: every process of a run reads one checkout, at one commit, that nobody edits. The checks that run, and how each is started, are written down once in one list.**

**Simplest model.** The run is an ordinary agent tree named `standing`. No new copy mechanism is built. I passed over 8800's copy (`.tw-snap`) because it is rebuilt during the night and its production build can't serve the source files these checks import.

### `trainworld/checks/standing.mjs`

- **The list.** One table, `NIGHTLY`, holds each file and its arguments. It replaces `EXCEPTIONS`, `invocation` and the name-pattern selection in `plan`.
  - Before editing, run `standing.mjs plan` and copy each kept check's mode into the table.
  - t2793 gets the edits `headwayFast,dropStop,openZone`.
  - A check not in the table is run directly with `node`. `--only` takes listed names only.
- **`due`** (still called hourly by the board, still in the main tree on master)
  - It starts a run only from 01:00 to 04:59, at most once in 20 hours, and only if app, sim or checks changed since the last complete run.
  - It also waits for the next hour when the main tree's WASM is stale or being rebuilt. It reads `mainWasmFresh` from agent-tree.mjs, which gets exported.
  - It writes `run.cmd` with four steps: remove a leftover `standing` tree, make a new one at the recorded commit, run that tree's own `standing.mjs run --record`, remove the tree. Both removes use `--force`. The steps run in order, so the tree goes even when the run fails.
- **`run`**
  - `--record` is allowed only from the `standing` tree. State, logs, tasks and messages already resolve to the main tree through `maps()` and `twpaths`.
  - **Cores:** one `cores.py claim 6 standing --pid <run> --timeout 1800` for the whole run. Every check gets `TW_CORES=3`, so two lanes use exactly six. The wait before each check is deleted. If six cores don't come free in 30 minutes it exits without setting `started`, and the next hourly look tries again.
  - `started` is saved after the claim.
  - **Time limit:** each check's timeout is the smaller of 15 minutes and what is left of 90. After 90 minutes the rest are recorded "not run", `checked` is not advanced, and the message to the orchestrator says how many.
  - A failed check is retried at once in its lane, not in a second pass.
  - Results of files no longer in the list are dropped from state.json.
- **Failures:** each confirmed failure files its own task under `standing:<file>`. `failureKey`, `rollup`, `openRollup` and first-pass.md go.
- **Also deleted:** the INDEX regeneration at the end (it would write into the frozen tree), the `dirty` field, the INDEX exclusion, and exit code 3.

### Other places

- **`trainworld/checks/settings-matrix.mjs`:** delete its own ledger, the once-a-day refusal, `--force`, `--last` and `--no-ledger`. runs.jsonl already records each run.
- **`trainworld/tools/checks_index.py`:** delete `--json`, `--state`, `master()` and its column, and the two diagram names in `HELPERS`.
- **`trainworld/checks/standing.test.mjs`:** replace the invocation test with "every listed file exists". Replace the first-pass test with "two failures file two tasks, each context within 60 words". These two changed expected results are approved by this plan.
- **`trainworld/checks/t671-station-snap-check.mjs`:** drop the import of t671-ghost-hover.
- **`trainworld/checks/lib/memory.mjs`:** fix the header; delete `contexts` if nothing else uses it.
- **App:** delete the `twGraphs` hook in `view.ts`. Delete `stagedAt` in `renderer.ts` if it is only written. In the other six files only a comment names a deleted check.
- **Docs:** remove each mention of a deleted check. `code-map.md` gains two lines: how a check joins the nightly list, and who runs the 11 that left. `agents.md` says `--only` takes listed checks.

### Known limits

- `data/` is shared with the main tree, so a world data run can still change packs mid-run. That gives a few false failures, not dozens. Copying the packs every night isn't worth it.
- `agent-tree.mjs new` also copies the main tree's uncommitted game json. It is frozen for the run, and it matches the packs.

### Turning it on again

After the landing, the orchestrator:

1. Deletes the `started` line from `artifacts/trainworld/standing/state.json`. The next look after 01:00 starts the run.
2. In `trainworld/notes/recurring.json`, removes `standing:first-pass` and points `standing:t3734-load-gap.mjs` at T-7092 and `standing:t1177-cross-everyday.mjs` at T-6065, so those don't file twice.
3. Closes T-6755, T-7115 and T-7116 (their checks are gone), and cuts T-6065 to t1177, since the other three pass.

## 4. Deletes block

`files` must stay on one line, because the parser keeps only the last `files:` line.

## Deletes
symbols: failureKey, openRollup, twGraphs, expressStations
files: trainworld/checks/t1071-train-count.mjs, trainworld/checks/t1168-layout.mjs, trainworld/checks/t1205-memory.mjs, trainworld/checks/t1791-layout.mjs, trainworld/checks/t1792-idle-bullets.mjs, trainworld/checks/t1799-bands.mjs, trainworld/checks/t1811-track-tool.mjs, trainworld/checks/t1832-keep.mjs, trainworld/checks/t1869-drag.mjs, trainworld/checks/t1870-station-follow.mjs, trainworld/checks/t1898-select.mjs, trainworld/checks/t1965-follow.mjs, trainworld/checks/t2018-trail.mjs, trainworld/checks/t2088-ridership.mjs, trainworld/checks/t2125-edit-note.mjs, trainworld/checks/t2194-ferry-tool.mjs, trainworld/checks/t2213_islands.py, trainworld/checks/t2215-no-route.mjs, trainworld/checks/t2217-buildings.mjs, trainworld/checks/t2222-band-sweep.mjs, trainworld/checks/t2232-passing-panels.mjs, trainworld/checks/t2233-passing-map.mjs, trainworld/checks/t2261-graph-anchor.mjs, trainworld/checks/t2266-fare-lag.mjs, trainworld/checks/t2290-line8-game.mjs, trainworld/checks/t2365-trip-graph.mjs, trainworld/checks/t2405-diagram-hidden.mjs, trainworld/checks/t2405-express-game.mjs, trainworld/checks/t2411-profit-map.mjs, trainworld/checks/t2430-station-tag.mjs, trainworld/checks/t2580-sheet-water.mjs, trainworld/checks/t2613-terrain-net.mjs, trainworld/checks/t2682-editnote.mjs, trainworld/checks/t2683-keep-names.mjs, trainworld/checks/t2764-line-colour-quick.mjs, trainworld/checks/t2766-stopwait.mjs, trainworld/checks/t2773-pending-dip.mjs, trainworld/checks/t2787-line-money.mjs, trainworld/checks/t2794-mobile-memory.mjs, trainworld/checks/t2794-phone-tutorial.mjs, trainworld/checks/t2802-memory.mjs, trainworld/checks/t2850-main-menu.mjs, trainworld/checks/t2899-loops.mjs, trainworld/checks/t2901-terrain-world.mjs, trainworld/checks/t2951-add-point.mjs, trainworld/checks/t2980-terminus.mjs, trainworld/checks/t2981-oneway.mjs, trainworld/checks/t2987-top-speed.mjs, trainworld/checks/t2991-arrows.mjs, trainworld/checks/t2992-bus-transfers.mjs, trainworld/checks/t3007-passed-shared.mjs, trainworld/checks/t3021-loopback.mjs, trainworld/checks/t3059-rebuild.mjs, trainworld/checks/t3078-hsr-platform.mjs, trainworld/checks/t3082-tight-curve.mjs, trainworld/checks/t3083-build-exits-view.mjs, trainworld/checks/t3084-bus-edit.mjs, trainworld/checks/t3093-single-track.mjs, trainworld/checks/t3094-oneway.mjs, trainworld/checks/t3109-loopclick.mjs, trainworld/checks/t3117-flyover.mjs, trainworld/checks/t3134-single-ghost.mjs, trainworld/checks/t3137-single-join.mjs, trainworld/checks/t3144-community.mjs, trainworld/checks/t3149-clicks.mjs, trainworld/checks/t3153-trackmode.mjs, trainworld/checks/t3157-look.mjs, trainworld/checks/t3160-phone-start.mjs, trainworld/checks/t3161-single-lead.mjs, trainworld/checks/t3162-branch-hit.mjs, trainworld/checks/t3164-unusable-oneway.mjs, trainworld/checks/t3166-quad.mjs, trainworld/checks/t3169-flyover-speed.mjs, trainworld/checks/t3239-hsr-market-route.mjs, trainworld/checks/t3241-rebuild-stations.mjs, trainworld/checks/t3264-overlaps.mjs, trainworld/checks/t328-cache-check.mjs, trainworld/checks/t3297-mirror.mjs, trainworld/checks/t3316-currency-default.mjs, trainworld/checks/t3346-schedule-panel.mjs, trainworld/checks/t3358-river-banks.mjs, trainworld/checks/t3364-off-sheet-water.mjs, trainworld/checks/t3385-diagnostics.mjs, trainworld/checks/t3521-weekends.mjs, trainworld/checks/t3567-line-fare.mjs, trainworld/checks/t3578-line-base.mjs, trainworld/checks/t3599-replay.mjs, trainworld/checks/t3599-time-left.mjs, trainworld/checks/t3768-panel-gaps.mjs, trainworld/checks/t4075-on-track.mjs, trainworld/checks/t5419-tallinn-invariants.mjs, trainworld/checks/t671-ghost-hover.mjs, trainworld/checks/t6713-crossover-undo.mjs, trainworld/checks/diagram-game.mjs, trainworld/checks/diagram-saves.mjs, trainworld/checks/lib/express.mjs, trainworld/notes/settings-check-ledger.jsonl
net lines: <= -300

## 5. Production files

- trainworld/checks/standing.mjs
- trainworld/checks/standing.test.mjs
- trainworld/checks/settings-matrix.mjs
- trainworld/checks/agent-tree.mjs#mainWasmFresh
- trainworld/checks/t671-station-snap-check.mjs
- trainworld/checks/lib/memory.mjs
- trainworld/checks/INDEX.md
- trainworld/tools/checks_index.py
- trainworld/app/src/diagram/view.ts
- trainworld/app/src/map/renderer.ts#stagedAt
- trainworld/app/src/map/rendererTrains.ts#stagedAt
- trainworld/checks/t3225-real-load.mjs
- trainworld/app/src/map/lineBands.ts
- trainworld/app/src/game/income.ts
- trainworld/app/src/game/editLeft.ts
- trainworld/app/src/game/groupLayout.ts
- trainworld/app/src/game/relatedLayout.ts
- trainworld/app/src/workers/demandClient.ts
- trainworld/docs/architecture.md
- trainworld/docs/code-map.md
- trainworld/docs/code-tour.md
- trainworld/docs/demand-worldwide.md
- trainworld/docs/ui-diagram.md
- trainworld/docs/ui-inspectors.md
- trainworld/docs/ui-map.md
- trainworld/docs/ui-panels.md
- trainworld/docs/world.md
- trainworld/docs/orchestrator/agents.md
- trainworld/docs/orchestrator/player-reports.md
- trainworld/checks/diagram-game.mjs
- trainworld/checks/diagram-saves.mjs
- trainworld/checks/lib/express.mjs
- trainworld/notes/settings-check-ledger.jsonl
- trainworld/checks/t1071-train-count.mjs
- trainworld/checks/t1168-layout.mjs
- trainworld/checks/t1205-memory.mjs
- trainworld/checks/t1791-layout.mjs
- trainworld/checks/t1792-idle-bullets.mjs
- trainworld/checks/t1799-bands.mjs
- trainworld/checks/t1811-track-tool.mjs
- trainworld/checks/t1832-keep.mjs
- trainworld/checks/t1869-drag.mjs
- trainworld/checks/t1870-station-follow.mjs
- trainworld/checks/t1898-select.mjs
- trainworld/checks/t1965-follow.mjs
- trainworld/checks/t2018-trail.mjs
- trainworld/checks/t2088-ridership.mjs
- trainworld/checks/t2125-edit-note.mjs
- trainworld/checks/t2194-ferry-tool.mjs
- trainworld/checks/t2213_islands.py
- trainworld/checks/t2215-no-route.mjs
- trainworld/checks/t2217-buildings.mjs
- trainworld/checks/t2222-band-sweep.mjs
- trainworld/checks/t2232-passing-panels.mjs
- trainworld/checks/t2233-passing-map.mjs
- trainworld/checks/t2261-graph-anchor.mjs
- trainworld/checks/t2266-fare-lag.mjs
- trainworld/checks/t2290-line8-game.mjs
- trainworld/checks/t2365-trip-graph.mjs
- trainworld/checks/t2405-diagram-hidden.mjs
- trainworld/checks/t2405-express-game.mjs
- trainworld/checks/t2411-profit-map.mjs
- trainworld/checks/t2430-station-tag.mjs
- trainworld/checks/t2580-sheet-water.mjs
- trainworld/checks/t2613-terrain-net.mjs
- trainworld/checks/t2682-editnote.mjs
- trainworld/checks/t2683-keep-names.mjs
- trainworld/checks/t2764-line-colour-quick.mjs
- trainworld/checks/t2766-stopwait.mjs
- trainworld/checks/t2773-pending-dip.mjs
- trainworld/checks/t2787-line-money.mjs
- trainworld/checks/t2794-mobile-memory.mjs
- trainworld/checks/t2794-phone-tutorial.mjs
- trainworld/checks/t2802-memory.mjs
- trainworld/checks/t2850-main-menu.mjs
- trainworld/checks/t2899-loops.mjs
- trainworld/checks/t2901-terrain-world.mjs
- trainworld/checks/t2951-add-point.mjs
- trainworld/checks/t2980-terminus.mjs
- trainworld/checks/t2981-oneway.mjs
- trainworld/checks/t2987-top-speed.mjs
- trainworld/checks/t2991-arrows.mjs
- trainworld/checks/t2992-bus-transfers.mjs
- trainworld/checks/t3007-passed-shared.mjs
- trainworld/checks/t3021-loopback.mjs
- trainworld/checks/t3059-rebuild.mjs
- trainworld/checks/t3078-hsr-platform.mjs
- trainworld/checks/t3082-tight-curve.mjs
- trainworld/checks/t3083-build-exits-view.mjs
- trainworld/checks/t3084-bus-edit.mjs
- trainworld/checks/t3093-single-track.mjs
- trainworld/checks/t3094-oneway.mjs
- trainworld/checks/t3109-loopclick.mjs
- trainworld/checks/t3117-flyover.mjs
- trainworld/checks/t3134-single-ghost.mjs
- trainworld/checks/t3137-single-join.mjs
- trainworld/checks/t3144-community.mjs
- trainworld/checks/t3149-clicks.mjs
- trainworld/checks/t3153-trackmode.mjs
- trainworld/checks/t3157-look.mjs
- trainworld/checks/t3160-phone-start.mjs
- trainworld/checks/t3161-single-lead.mjs
- trainworld/checks/t3162-branch-hit.mjs
- trainworld/checks/t3164-unusable-oneway.mjs
- trainworld/checks/t3166-quad.mjs
- trainworld/checks/t3169-flyover-speed.mjs
- trainworld/checks/t3239-hsr-market-route.mjs
- trainworld/checks/t3241-rebuild-stations.mjs
- trainworld/checks/t3264-overlaps.mjs
- trainworld/checks/t328-cache-check.mjs
- trainworld/checks/t3297-mirror.mjs
- trainworld/checks/t3316-currency-default.mjs
- trainworld/checks/t3346-schedule-panel.mjs
- trainworld/checks/t3358-river-banks.mjs
- trainworld/checks/t3364-off-sheet-water.mjs
- trainworld/checks/t3385-diagnostics.mjs
- trainworld/checks/t3521-weekends.mjs
- trainworld/checks/t3567-line-fare.mjs
- trainworld/checks/t3578-line-base.mjs
- trainworld/checks/t3599-replay.mjs
- trainworld/checks/t3599-time-left.mjs
- trainworld/checks/t3768-panel-gaps.mjs
- trainworld/checks/t4075-on-track.mjs
- trainworld/checks/t5419-tallinn-invariants.mjs
- trainworld/checks/t671-ghost-hover.mjs
- trainworld/checks/t6713-crossover-undo.mjs

## 6. Done

**In the worker's tree** (no game run needed; files are deleted with `agent-tree.mjs delete`). I did not run these through `worker_allowlist.py`, so the plan check should.

1. `node --test trainworld/checks/standing.test.mjs` passes (master: ok, 0.4 s).
2. `node trainworld/checks/standing.mjs plan` prints 59 lines.
3. `node trainworld/checks/standing.mjs run --only ledger-changes.test.mjs,t4117-coarse-goals.mjs --state <scratch folder> --no-file` gives two ok (master: both ok, 2.2 s and 0.5 s). It must not claim cores under the name `standing`.
4. `npm run check --prefix trainworld/app` passes.
5. `node trainworld/checks/gates.mjs --change tooling` and `node trainworld/checks/deletes.mjs <this plan>` pass.
6. A grep for each deleted name finds nothing outside notes, archives, changelogs and INDEX.md.

**By the orchestrator**

1. At landing, regenerate INDEX.md with `checks_index.py`.
2. Turn the run on as in section 3. The morning after, all of these hold:
   - last.log shows one core claim and no waiting between checks
   - every result has the same commit
   - the run took under 90 minutes with nothing "not run"
   - there is one task per failure
   - `.tw-trees/standing` is gone
3. If it went past 60 minutes, drop or shorten the slowest check. Don't raise the limit.

## 7. For the orchestrator

**Possible real faults seen by checks being deleted.** Look at each once in the game before filing anything:

- **The edit note** never appeared in a new New York game within 150 to 300 s. Two separate checks agree (t2125, t2682).
- **Profit map:** a line's pieces don't add up to its share of upkeep, by up to $12,244 (t2411).
- **Schematic:** 24 of 805 station pairs are on the wrong bank of the Thames, and the Harlem River isn't drawn (t3358).
- **Riders and fares** dip for 3 to 7 lines after edits (t2773), while the similar kept check passes (t2793).

**File now:** held-saves.mjs fails on master for two New York lines. It leaves the nightly run, so nothing else would file it.

**Follow-up task, about 40 minutes:** remove code that only deleted checks used.
- `sim/src/bin/lanes_parity.rs`, with its Cargo entry and two accessors in `track/wasm.rs`.
- The JavaScript copy of the schematic's solver in `sheetLines.ts`. The code tour says it stays only because three of these checks run it. Confirm the game never falls back to it first.

It is separate because it touches the Rust code and needs a rebuild and the full tests.

Nothing was run or changed for this plan.
