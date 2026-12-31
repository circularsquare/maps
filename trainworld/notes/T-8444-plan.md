# T-8444 plan: Open timetable chart where its trains are

**Fault and cause:** In [TrainTable.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainTable.tsx#L507-L509) and [TrainTable.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainTable.tsx#L586-L596), opening a line with no trains locks `placedFor.current = k` on the empty `both = [[], []]` while `scale` is clamped to the 24 h minimum `lo`, setting `leftT.current = now - 6 h` (before `day0`). When the first own trains arrive, `opens` updates `scale` to `openingScale`, but `placedFor.current === k` skips re-placing `leftT.current`, so `xFor` clamps to `0` (`day0`, 1–2 h before `now`) and the chart shows empty hours before the first train. Tree `t8314` does not touch `TrainTable.tsx` or `MareyChart.tsx` (only `SchedulePanel.tsx` and `stopTime.ts`).

**Rule:** Opening zoom and opening scroll placement both wait for the line's first own trains (unless the player zoomed first), and opening placement anchors on the first own train at or after the default anchor whenever the default window contains no own trains.

**Steps:**
1. In `TrainTable.tsx` (lines 508, 586–596), share `const hasOwn = cols.some((c) => c.rank === 0)` between `opens` and the placement `useLayoutEffect`; only commit `placedFor.current = k` when `hasOwn` is true (removing the premature empty-table lock).
2. In `zoomAt` (`TrainTable.tsx` lines 606–617), also commit `placedFor.current = k` so a player who zooms an empty chart before adding a train is not jumped away when that train appears.
3. When computing the unpicked opening `leftT.current` (`TrainTable.tsx` line 594), keep `anchor = viewing === null ? now : day0 + 6 * HOUR`; if `hasOwn` and no rank-0 column lies in `[anchor - 0.25 * span, anchor + 0.75 * span]`, replace `anchor` with the first rank-0 column at or after `anchor` (wrapping to the first rank-0 column if none).

**Proof:** One game run on `helsinki-day-121`: open Line 42 (0 trains), set Exact and 288/day, and verify the chart immediately shows trains starting at `now` instead of empty 18:00–19:50; also verify a line that already has trains still opens with `now` a quarter of the way in.

**Strings / changelog:** No string changes. Changelog: "fixed the timetable chart opening empty on a line that just got its first trains"

**Settled (orchestrator):** step 3 as written, also for a line that runs only at other hours.

**Was unsure:** Whether a line that *already* runs only outside the current window (e.g. morning-only opened at night) should snap to its next train as step 3 does, or stay on `now`; step 3 matches the task title and never moves lines running near `now`.

Budget: logic

## Production files
- `trainworld/app/src/ui/inspector/TrainTable.tsx`
- `trainworld/docs/ui-windows.md`

## From the check (12-31, notes/T-8444-check.md), all taken
The fault is still there on master in a narrower form (T-8454 fills an Exact line's past hours; a line on Simple is still empty, and Exact opens at the start of the day). Hoist `k` so `zoomAt` can commit it; the line numbers have moved, see the check; the proof is its (a) and (b) on helsinki-day-121; docs/ui-windows.md says when the chart opens where.
