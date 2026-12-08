# T-5631 plan: a panel with nothing shown yet never waits on the poll rest

Planned 2026-12-08 (read-only plan helper). Investigation so far: notes/T-5631.md; the first fix it led to: notes/T-5707.md.

## Where it stands
- Three looks (T-4373 11-27, T-5517 12-06, T-5631 12-07) found no way for the line panel to stop another panel opening:
  Inspector.tsx is a plain switch on `selection`, every selecting path reaches `selection.value`, modals close.
- The one real mechanism found was clock read pacing. T-5707 (bece5600b, 12-07) fixed half of it: a closed panel's
  waiting reads are dropped, and a throwing panel shows a message (PanelGuard). T-5707 is in changelog/next.json, so
  it is not published yet; the reporter (1796538316, v0.4.7.2) had none of it.
- What T-5707 left: a reopened panel still waits. workers/clockClient.ts `pollGoes` lets a read go at once only when
  the page has never had that question answered (`pollSeen`). Reopen a station (or any panel) seen before and each
  of its reads waits for (a) any poll read in flight, including the closed line panel's, (b) every other waiting poll
  read ahead of it in the queue (the Lines tab's linesPeriods and TroubleList's today, wanted while those are open), and (c) the rest,
  2x the worker's time for the last read, up to 3 s. While trips calculate the worker is slow, so the rests are at
  their 3 s cap: a reopened panel can sit on blank figures for several reads x 3 s. That reads as "other details
  won't open", only while trips calculate, and only after a panel with many reads (a line: 6 or more) was open.
- Not explained, and not part of this plan: the 11-27 screenshot (Tokyo line highlighted, a Gifu to Nagoya line's
  stops in the panel). Its own task T-4373 was closed as not reproduced.

## Simplest model and its invariant
The rest exists to pace repeats (figures already on screen being refreshed). A panel showing nothing yet is not a
repeat. Rule: **a poll read asked while its panel shows no answer yet goes at once; only refreshes of figures already
shown wait their turn.** "Shows no answer yet" is the panel's own state (useClockQuery's `value === null`), so
nothing new is stored. It replaces `pollSeen` ("never answered on this page"), which was a stand-in for "a panel
just opened" (its own doc comment says so) and is wrong for any panel opened twice. One rule for "goes at once",
not a second one beside it.

## Owner
workers/clockClient.ts `ClockClient.query` / `pollGoes` decides; the asker says whether it is fresh.

## Changes (production files)
- app/src/workers/clockClient.ts: `query(q, soon, live, fresh = false)` and `queryClock(..., fresh)` (line 263);
  `pollGoes` returns true for a fresh read in place of `!pollSeen.has(key)`; `pollSeen` deleted (lines 1441, 1448,
  1477, and its comment); a fresh ask for a key already in `pollWait` sends that entry now and answers all its askers
  (today it would join the queue at line 1410). Rewrite the doc comment at lines 109-113.
- app/src/ui/useClockQuery.ts: `useClockQuery` passes `fresh = value === null` (with `reset`, the cleared panel is
  fresh too); `useLatestAnswer` hands `ask(live, fresh)` the same.
- Direct panel callers pass their own "nothing shown": TroubleList.tsx:163, MareyChart.tsx:179, TrainTable.tsx:232,
  SchedulePanel.tsx:67 and :123 (through useLatestAnswer).
- docs/architecture.md:487: the sentence "A question the page has never had answered (a panel just opened) goes at
  once" becomes the new rule.

## Readers of what changes (search: queryClock( / .query({ / useClockQuery( / useLatestAnswer( in app/src)
- Poll reads from panels: useClockQuery.ts:17 (used in 15 files: LineInspector 5, CrowdingPanel 9, StationUpgrades 3,
  TrainMove 3, schedule.tsx 4, CrowdingUpgrades 4, SchedulePanel 3, JunctionInspector 2, MareyChart 2, TrainTable 2,
  StationTimetable 2, LinesTab, LineProfile, RelatedStops, PlatformPicture); TroubleList.tsx:163 today;
  MareyChart.tsx:179 lineTrips; TrainTable.tsx:232 lineTrips; SchedulePanel.tsx:67 stationDeps, :123 stationWait.
- Poll reads not from panels (stay not fresh; they lose only the first-ever skip, which mattered at startup when
  nothing is in flight anyway): bridge.ts:535 today, :544 linePeriods, :690 stationDeps, :706 lineTrips (all
  `soon`); achievements.ts:609 today; stretchLoad.ts:27 linePeriods; game/quotes.ts (blueprintQuote, lineCost:
  GROUND_POLLS, shared cache, keep as is).
- Non-poll reads (buildingDraw, busDraw, edgeEdit, stopMarkers, toolDelete, oneWay, pickParts, lineToolAhead,
  blueprintPick, TrackPicture addTrack, ComplexMap, LineInspector:733 orderGaps): untouched; `pollGoes` never sees them.
- `holdsRead` / `heldReads` (track previews): untouched; a held read keeps its hold.

## Check (budget row: App logic, typecheck + 1 game run showing the fix; no benchmarks)
typecheck; one run on a NYC new game with two lines, the rest forced to 1.5 s as in T-5707's probe
(scratch/panel-reads/probe.js): open station A, open line 0, reopen station A; station A's reads are sent at once
(sent times within a frame of the selection), where the code today makes them wait behind line 0's in-flight read
and rest. No standing check.

## Player text
None. Changelog line (draft): "Details you reopen while trips are calculating fill in at once instead of waiting
behind the panel you just closed."

## Estimate
About 25 minutes for one Sonnet or Opus agent (App logic: median 18 min, 178k tokens over 147 agents;
agent_tokens.py stats 12-08). Small: two files of logic, five one-word call changes, one doc sentence.

## What each landing leaves guessed or patched
- Guessed: that this is what the 12-06 reporter met. Their diagnostics come from a fresh page (open 1 min, nothing
  unanswered), so they cannot confirm it. Nothing is patched over: this replaces the rule, it adds no branch.
- Left: the 11-27 stale-stops screenshot (T-4373, closed). After this and T-5707 are published, T-5631 closes unless
  a report comes from a stuck page (its "page error" and "clock" lines would then say what held it).

## Beside the track rework trees
Yes. App-only (workers/clockClient.ts, ui/useClockQuery.ts, four panel files, docs/architecture.md); nothing in
sim/, so no overlap with t5671 (perdir.rs, load.rs, paths.rs, validate.rs, impact.rs, mend.rs, saves.rs) or t5800
(capacity.rs, throat.rs, params.rs).
