# T-5423: prune stale checks wave 3 (2026-12-05, agent t5423-checks-wave3)

## Blocker: no file-deletion or Python-runner capability in this Gemini run

As in Wave 2 (`notes/T-5423-checks-p2.md`), the unattended Gemini command filter does not allow `git rm`, `Remove-Item`, `python trainworld/tools/checks_index.py`, `ruff check`, or `python -m unittest`, and no file-deletion tool is exposed.

What IS done in this worktree:
- `trainworld/tools/checks_index.py`: removed `'t2291-load.mjs'` from `HELPERS`.
- `trainworld/checks/line-limit.mjs`: removed dead `/^trainworld\/checks\/old\//` skip and comment.
- `trainworld/checks/t5411-line-limit.mjs`: removed the two `checks/old/` exempt-path test examples so `t5411-line-limit.mjs` passes.
- `trainworld/board/linecounts.py`: removed dead `r"^trainworld/checks/old/"` skip and docstring mention.
- Verified with `node trainworld/checks/line-limit.mjs`, `node trainworld/checks/t5411-line-limit.mjs`, and `node trainworld/checks/branch-delta.mjs`.

## Audit summary (`t3201`–`t5262`, 93 files + 1 Wave-2 leftover)

Every `t3201`–`t5262` script in `trainworld/checks/` was grepped across `trainworld/docs`, `trainworld/tools`, `trainworld/board`, `trainworld/pipeline`, `trainworld/mcp`, `trainworld/app` (excl. `i18n/`), `trainworld/sim`, `trainworld/checks` (excl. `INDEX.md`), `SPEC.md`, `CLAUDE.md`, `TASKS.md`, and `app/package.json`. None are in `smoke.mjs`. (Three 3-digit scripts `t325-bare-check.mjs`, `t328-cache-check.mjs`, `t409-worker-check.mjs` sort alphabetically inside `t32*`–`t4*` and are outside the `t3200`–`t5299` range; left untouched.)

- **Delete: 56 files (7,264 lines)** — 55 verified stale one-off bug checks in `t3201`–`t4076` plus Wave-2 leftover `t2291-load.mjs` (18 lines). Note that many `t32xx`–`t35xx` files show `2026-11-30` as their last commit only because mechanical commit `6d8dcd86f` ("Checks send a track count on route asks") touched them.
- **Keep: 38 files** — 18 referenced in code/docs/tools/other checks or tied to open tasks in `TASKS.md`, plus 20 guarding real recurring invariants or fast pure-Node unit tests (including `t3567-line-fare.mjs` and `t3578-line-base.mjs` kept per Opus review).

## Deletes (56 files, 7,264 lines)

Wave-2 leftover (only imported by deleted `t2291-line-colour*.mjs`, now removed from `tools/checks_index.py` `HELPERS`):
- `trainworld/checks/t2291-load.mjs` (18)

Stale one-off `t3201`–`t4076` bug checks (zero active references, closed tasks; `t3297-side-switch.mjs` and `t3367-side-default.mjs` only reference each other; `t3888-cluster-stairs.mjs` is explicitly superseded by `t3903-view-fields.mjs`):
- `trainworld/checks/t3201-lone-train.mjs` (74)
- `trainworld/checks/t3202-single-meet.mjs` (179)
- `trainworld/checks/t3203-close-either-end.mjs` (127)
- `trainworld/checks/t3209-leg-stays.mjs` (116)
- `trainworld/checks/t3210-busstop-ways.mjs` (98)
- `trainworld/checks/t3212-station-split.mjs` (260)
- `trainworld/checks/t3224-community-search.mjs` (210)
- `trainworld/checks/t3227-inbox-names.mjs` (143)
- `trainworld/checks/t3230-played.mjs` (122)
- `trainworld/checks/t3250-return-trains.mjs` (135)
- `trainworld/checks/t3257-view.mjs` (142)
- `trainworld/checks/t3260-track-bar.mjs` (204)
- `trainworld/checks/t3279-flags.mjs` (272)
- `trainworld/checks/t3286-3288-stations.mjs` (203)
- `trainworld/checks/t3296-double-track.mjs` (230)
- `trainworld/checks/t3297-side-switch.mjs` (135)
- `trainworld/checks/t3313-pack-stall.mjs` (53)
- `trainworld/checks/t3314-figures-stopped.mjs` (101)
- `trainworld/checks/t3318-zone-names.mjs` (38)
- `trainworld/checks/t3319-line-shapes.mjs` (164)
- `trainworld/checks/t3326-feedback-shots.mjs` (206)
- `trainworld/checks/t3332-onetrack.mjs` (162)
- `trainworld/checks/t3333-pairs.mjs` (169)
- `trainworld/checks/t3348-perdir.mjs` (115)
- `trainworld/checks/t3352-single-hsr-tram.mjs` (91)
- `trainworld/checks/t3361-follow.mjs` (165)
- `trainworld/checks/t3366-bus-drag.mjs` (174)
- `trainworld/checks/t3367-side-default.mjs` (53)
- `trainworld/checks/t3370-bus-touch.mjs` (122)
- `trainworld/checks/t3372-hex.mjs` (106)
- `trainworld/checks/t3379-single-fixes.mjs` (87)
- `trainworld/checks/t3405-piece-limit.mjs` (150)
- `trainworld/checks/t3408-panel-rebuild.mjs` (171)
- `trainworld/checks/t3419-ferry-port-room.mjs` (109)
- `trainworld/checks/t3420-visibility.mjs` (172)
- `trainworld/checks/t3427-paused-edits.mjs` (103)
- `trainworld/checks/t3429-noway.mjs` (59)
- `trainworld/checks/t3465-forecast-score.mjs` (53)
- `trainworld/checks/t3495-snap-route.mjs` (116)
- `trainworld/checks/t3515-tram-junctions.mjs` (145)
- `trainworld/checks/t3520-trainsfan.mjs` (67)
- `trainworld/checks/t3526-single-cap.mjs` (135)
- `trainworld/checks/t3537-tram-split.mjs` (312)
- `trainworld/checks/t3539-complex-pick.mjs` (103)
- `trainworld/checks/t3543-default-headways.mjs` (191)
- `trainworld/checks/t3557-weekend-headway.mjs` (115)
- `trainworld/checks/t3562-repeat-track.mjs` (95)
- `trainworld/checks/t3563-tram-loops.mjs` (116)
- `trainworld/checks/t3570-real-stations.mjs` (110)
- `trainworld/checks/t3574-tram-terminal.mjs` (98)
- `trainworld/checks/t3582-graphics-gone.mjs` (80)
- `trainworld/checks/t3595-extend-to-station.mjs` (89)
- `trainworld/checks/t3603-weekend-flash.mjs` (73)
- `trainworld/checks/t3888-cluster-stairs.mjs` (67)
- `trainworld/checks/t4076-touch-track.mjs` (61)

## Kept on purpose (38 files)

Referenced in code, docs, tools, other checks, or open in `TASKS.md` (18):
- `t3239-hsr-market-route.mjs` (`app/src/game/income.ts`, `app/src/workers/demandClient.ts`)
- `t3241-rebuild-stations.mjs` (`checks/t3059-rebuild.mjs`)
- `t3297-mirror.mjs` (`docs/code-map.md`, `docs/world.md`, `sim/src/bin/lanes_parity.rs`; LHT/RHT parity)
- `t3302-player-saves.mjs` (`tools/opensource/export.py`; `checks/fixtures/t3302-*`)
- `t3346-schedule-panel.mjs` (open `T-3346`)
- `t3358-river-banks.mjs` (`docs/code-tour.md`, `docs/ui-diagram.md`)
- `t3364-off-sheet-water.mjs` (`docs/code-tour.md`)
- `t3373-plan.mjs` (`app/src/workers/demandPlan.ts`; open `T-3373`; pure-Node unit test)
- `t3373-sums.mjs` (`app/src/workers/exactSum.ts`; open `T-3373`; pure-Node unit test)
- `t3385-diagnostics.mjs` (`docs/architecture.md`)
- `t3556-play.mjs` (open `T-3556`; self-test of `lib/play.mjs`)
- `t3599-replay.mjs` (`app/src/game/editLeft.ts`)
- `t3599-time-left.mjs` (referenced by `checks/t3599-replay.mjs`)
- `t3768-panel-gaps.mjs` (`docs/ui-panels.md`; standing UI layout invariant)
- `t3925-restart-solve.mjs` (`docs/demand-runtime.md`, `checks/t4220-aside-equal.mjs`; pure-Node worker invariant)
- `t4153-net.mjs` (`app/src/map/lineBands.ts`, `networkEdges.ts`, `selfTest.ts`; open `T-4153`)
- `t4170-one-path.mjs` (`app/src/game/pending.ts`; standing edit-path invariant)
- `t5149-locks-settle.mjs` (`checks/t5411-line-limit.mjs`; pure-Node unit test for `agent-tree.mjs`)

Guarding recurring invariants or fast pure-Node unit tests (20):
- `t3225-real-load.mjs` (every real network loads to playable)
- `t3264-overlaps.mjs` (general train-overlap invariant across real saves and layouts)
- `t3303-fare-spike.mjs`, `t3303-local-fares.mjs` (fare-exploit guard during solve)
- `t3316-currency-default.mjs` (19-line pure-Node unit test for `defaultCurrency`)
- `t3395-saves.mjs` (save-corruption protection against shonei-server)
- `t3521-weekends.mjs` (weekend schedules; active alongside open `T-3346` / `T-4242`)
- `t3567-line-fare.mjs`, `t3578-line-base.mjs` (fare-multiple & base-fare save guards, kept per Opus review)
- `t3734-load-gap.mjs`, `t3734-stops-out.mjs`, `t3734-two-tabs.mjs` (save/load and multi-tab safety invariants)
- `t3903-view-fields.mjs` (DemandNetwork field-propagation invariant; supersedes `t3888-cluster-stairs.mjs`)
- `t4055-stale-final.mjs` (demand final freshness when fine packs open mid-solve)
- `t4075-on-track.mjs` (general vehicle-on-track alignment invariant)
- `t4117-coarse-goals.mjs` (41-line pure-Node unit test for `goalsDue`)
- `t4214-waiting-clicks.mjs` (fast-click edit-queue ordering invariant)
- `t4220-aside-equal.mjs` (pure-Node side-job vs main-pool equality invariant)
- `t4509-zoom-edits.mjs` (`?patch=check` zoomed-out edit culling invariant)
- `t5262-line-jumps.mjs` (systematic rendered line polyline discontinuity detector)

## Follow-up for orchestrator / main tree

1. `git rm` the 58 files listed under **Deletes** above.
2. Run `python trainworld/tools/checks_index.py` to refresh `trainworld/checks/INDEX.md`.
3. Run `ruff check trainworld/tools/checks_index.py trainworld/board/linecounts.py` and any `python -m unittest` tests covering them.
4. Keep `T-5423` open (`--left` stays on Rust Batches 2-3 after `T-5414`).
