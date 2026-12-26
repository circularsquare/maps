# What a loading save still hides or skips (T-7914, part 3, 2026-12-26)

By reading master 8448a6140; nothing run or changed. What notes/T-7914.md covers is left out. **Two waits:**
- **First figures**: 44 s on the typical save (one run, 2 solving workers), over 122 s on the big one (stopped there; end never seen).
- **The hold**: until the city in view has its final. 53 s on the typical save, minutes on the big one. Closing the card doesn't end it.
A save with a kept result has figures in seconds and its hold ends once its network is in, so most rows are about a first opening.

## Change, worst first

| # | What the player misses | How long | Where | Reason for it | Do |
|---|---|---|---|---|---|
| 1 | All city bubbles, the gray first ones too, city circles, city outlines, shade, airport marks | to first figures | `mapBlank` (`game/loading.ts` L142); `intercityView.ts` L491 sets `cityOverview`, which `commuterView.ts` L493 and L537 read as "no bubbles" | T-1051: everything arrives in one step. Looks only | see below |
| 2 | Any figure for the city in view, or one panned to | to the whole solve's first round | `canEstimateZone` (`demandClient.ts` L463), used in `demandClientSolve.ts` L122 and `demandAside.ts` L244 | memory and CPU, measured (T-7305) | see below |
| 3 | Turning bubbles on: Homes, Destinations, Total and the D key do nothing | to first figures | `demandReady` (`DemandSelector.tsx` L70) | none once gray bubbles need no figures | ready when a city is in view |
| 4 | Bubbles of the cities beside the one in view; they lie gray | the hold | `nearbyOpen` (`demandClientPacks.ts` L316), also in `drawnZones` L963 | they queue in the helper worker, and memory per city | on computers, open them after the city in view's copy; phones keep it |
| 5 | Traffic widths, even when a kept result has final ones | to the whole final, past the hold | `demandViews.ts` L89: `gameReady` and `!demandUpdating` | widths shouldn't step through rounds; a kept result is final | take a kept result's days at once |
| 6 | Status tag: "Terrain could not load" (click to retry), slow map tiles, what a click waits for | while the card is up | `StatusTag.tsx` L235, L239 | the card says the load, but none of these | hide only the load's own lines |
| 7 | A city's own loading bar and its hover | the hold, also with the card closed | `zoneLoading.ts` L113 `cardUp` | the card has one bar, for the whole load | show them; at least once the card is closed |
| 8 | Notice that an edit left a line inactive; "calculating" on a line edited mid-load | the hold | `lineFigures.ts` L117-128 (`clock.held` read as "another game's lines") | right for the load's first state only | skip that first state, not the whole hold |
| 9 | "Updating the network" after an edit | while the card is up | `BusyTag.tsx` L10 | "the card already says it": it doesn't | drop the condition |
| 10 | Why the base map is empty when its tiles are blocked | the hold | `BasemapNote.tsx` L16 | none found | drop `gameReady` |

**1 undercuts T-7914's general fix.** The builder's tree (t7914, uncommitted, read 12-26) asks for bubbles without figures, but both effects still stop at
`overview`, true while `mapBlank` is. On a first opening gray bubbles would still wait for first figures. `mapBlank` should mean only "no game's map to
show yet": the start menu, and until the opened game's own state is in. After that `loadFailure`, `demandIdle` and figures don't matter. Shade and
outlines come from the save, so they can come then. Check that nothing of the last game shows in between.

**2 is where the quick first figures went.** T-1533 and T-2045 (November) showed the city in view at 6.5 to 11 s on Tokyo and the New York save. T-7305
(e7cde1b8e, 12-21, in 0.5.1.1) stopped both early solves under the hold, for 11-18% less peak memory (Tokyo 3,018 to 2,675 MB, Belgrade 5,174 to 4,256) and
32-37% less CPU. Its note calls them the load's work "behind the card"; it doesn't mention first figures. `perf_bench` has no mark for them, so it showed no loss.
The saving is real, so don't undo it. Allow only the main workers' one-city estimate (`pool === "main"`): no second pool, and T-2045's "before" rows, which had
only that, reached first figures as soon (6.4-8.5 s Tokyo, 8.9-11.8 s New York). Unknown: its cost to the final now, and on a phone. One `perf_bench` run,
plus a time to first figures. Different builds and dates, so 6.5-11 s against 44 s is a sign, not a measurement.

## Keep

| What waits | Reason |
|---|---|
| The clock; its buttons are dimmed and the hover says why | money and days on unfinished trips; Anita's call (T-347) |
| Score, achievements, `settledDemand` | they need finals, loading or not |
| No solve while the network is on its way (`netOnItsWay`) | the network in hand is the last game's |
| Detail levels, closing spare cities, re-solves, growing workers | reopening cities mid-solve makes the final later; the player sees slightly coarser figures at most |
| Cities only track crosses (`openCrossed`); the bare start's early open (`prefetchViewed`) | nobody rides there; a bare start loads in seconds |
| Riders today cleared (`today.ts` L396) | the clock is held, so there are none |
| Low-memory note, install banner, backup nudge, stopped-figures notice | not about the map; the card has its own watchdog |
| Copied track pasted from another tab (`clips.ts`), the "redraw old stations?" question (`ToolNotes.tsx` L298) | could come sooner, small; the question lands mid-build when a load ends |

One more, for a decision: an edit under the hold sends the whole solve again (`dispatch`; `firm` is false for a load's solve), where in a running game it waits
or is solved locally. So building while trips calculate puts the end off each time. I didn't trace how much the workers reuse.

## Text that still says it

- docs/ui-map.md L1340-1345 (map blank while a game loads), docs/demand-runtime.md L663 and L702 (estimates skipped behind the card).
- docs/ui-panels.md L260, L1995, L2017 (busy tag, terrain, waiting click say nothing while the card is up).
- Comments: `loading.ts` L138-144, `demandClient.ts` L331 and L462, `demandClientPacks.ts` L213 and L312, `zoneLoading.ts` L8, `BusyTag.tsx` L2, `StatusTag.tsx` L238.

## Part C: early colors

Moved to [T-7919.md](T-7919.md), with the times measured on player-big.
