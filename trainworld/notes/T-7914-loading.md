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

## Part C: early colors while a save loads (plan, 12-26, by reading; lines are master's)

**Bringing back the estimate alone would not bring back colors.** In my first opening the figures were in at 44.1 s, but every request for colors came back empty
until the final (64.5 s). `cellModes` (`demandQueries.ts` L854) also wants the city's airport trips and trips with other places, which a busy solving worker
doesn't answer in time. T-7305's second pool was excused from that; the main workers' estimates never were. So two changes:

1. **Estimates need no trips with other places.** `demandClientPublish.ts` beside `legsKey` (L154): one helper, true when the view is not final and either the
   figures are the focus pool's or `marketVersion` is undefined. Use it for `legsKey`'s "none" (L155) and for the skip at `demandQueries.ts` L854. The key then
   changes at the final, so colors are asked again, and `writeCache` (`demandClientCache.ts` L289) can't keep an estimate's colors as the final's.
   This colors the whole solve's own rounds too, on phones as well, with no extra solving. It is worth having even if change 2 has to wait.
2. **The one-city estimate under the hold.** `canEstimateZone` (`demandClient.ts` L463): for "main", `!hold || cacheShown() || !auxShared`; "focus" as now.
   `flush` (`demandClientSolve.ts` L122) already asks it. Then:
   - `roughSoon` (L209): with the hold on and no kept result shown, treat `shown` and `onFinal` as false (as `dispatch` does at L263). Else a second game opened
     in the same page takes the last game's figures for its own. Mark this solve `cityOnly` (new flag on `Solve`, beside `rough`).
   - `publish` (`demandClientPublish.ts` L270): pass `[]` for the layout when `s.cityOnly`, so no line or station gets a one-city figure.
   - `publishCluster` (`alone`): also true when the view shown is a `cityOnly` solve's and all its cities are in `c.cities`. Else that cluster's lines wait longer than today.
3. Part A's row 1 (`mapBlank`) must be in, or nothing is drawn before the first figures. Rewrite demand-runtime.md L663 and the comment at `demandClient.ts` L462.

**Reverting e7cde1b8e instead:** it no longer applies (`submitNetwork` in demandClient.ts, `stationsAhead` in demandClientPacks.ts). By hand it brings back the
second pool (343 MB on Tokyo, 918 MB on Belgrade, about a third of the load's CPU) and drops its fixes for a kept result that lacks a city. No part is better as a revert.

**What the player sees.** Gray, then estimate colors from the city alone, then the whole solve's rounds, then final. Colors drawn stay until better ones come; the final is
never followed by an estimate, since only a view that isn't final takes this path. The hover has the usual count and bar, with fewer trips than the final
(none with other places yet) and nothing saying so; the top bar's hover does say it is recalculating. No new text. Lines, stations and money read as
they do today before figures. Without `cityOnly` they would show one city's riders as the whole line's, and lines outside a finished cluster could be paid on them once the clock runs.
Still gray until later: the Purpose colors, a city panned to after the whole solve has started (until its first round), and phones until that round.

**Cost.** Memory: no second copy of a city; I expect no change in the peak. Final: later by about one city's first pass, since the packs waiting in that worker open after it.
T-1533 measured that pass at 12-17 s for New York on a busy machine, with the final within noise. If every pack opens before the estimate is done, the whole solve replaces it: a little work lost.

**Tests, failing before and passing after**
- `demandKept.test.ts`: hold on, the city in view open, another pack still opening: `flush` posts a solve with `only: [view]`. The same with `auxShared` posts none.
  With a last game's final in the days, the estimate still shows. Its published view has the city and no lines.
- `cityBubbles.test.ts`: a view at round 0, its sums in, solving workers silent: the answer is full colors. At the final, `legsKey` differs and colors are asked again.

**The one comparison:** player-big, first opening, bubbles on, camera on one of its cities from the start, same worker count, one after the other: this build with A and B, then with C too.
`perf_bench` with `--focus` gives final and peak memory; add a mark for the first full color answer (`queries.modesP` resolved, not `first`), which stays, since its lack hid this.
`diag7914/first.mjs` moves the camera only when the hold ends, too late for this. Good: colors well before today's first figures, peak within noise, final later by no more than one pass.

## For T-7919: measured on player-big, 12-26

Build of T-7914 just before its second-game rule changed, 3 cores, Cairo in view, seconds from opening. First opening: lines 42.5, gray bubbles 54.0,
card gone 532, first full result 714.5, final 829.5, first colored bubbles 831. The bubbles stayed gray through that first full result until a second
solve ended. Reopened after a reload: lines 40.9, card gone 47.9, bubbles 53.7, already colored.
