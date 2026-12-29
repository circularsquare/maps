The model in these two commits is simple and direct (a signal backing `netVersion`, releasing staged states when paused, `windowFor`, `ownWeekends`, and `boardOf` per-course caching).

### Four points from [T-7791-review-2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7791-review-2.md)

1. **Rings and snaps die after every drag — Settled.**
   - [renderer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L1108-L1110): `netVersion` is now a getter/setter over `readonly netShown = signal(-1)` (`peek()` on read so other callers don't subscribe).
   - [rendererTrains.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererTrains.ts#L299-L304): `releaseStaged` skips `time < s.at` when `!running`, so staged train edits apply as soon as their trips arrive while paused (`client.onTrips` in [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L492) and `clock.onChange` in [overlay.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/overlay.ts#L176-L180) both invalidate the overlay).
   - [MareyChart.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/MareyChart.tsx#L283-L286): `MareyBody` subscribes to `netShown.value` (`netIn = live.overlay?.renderer.netShown.value === w.version`) and gates `askSingles` on `exact && netIn`, so rows-only states do not read the old network/guard and mark the answer as new.

2. **A longer line's train is missing — Settled.**
   - Verified in [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L1625): `line_window_as` returns every trip overlapping `[t0, t1)` (`t.draw < t1 && t.end > t0`), so longer lines' active trains were already included; what was missing was a third train that finished before the window after delaying one of them.
   - [MareyChart.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/MareyChart.tsx#L145-L153) and [mareyMeet.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/mareyMeet.ts#L107) widen `t0` back by `own + Math.max(own, ...runs)` across all lines sharing single track (`windowFor`), covering both longer lines' trains and earlier clashes that could delay them.

3. **Weekend and weekday taken for two kinds — Mostly settled, one stale-closure gap (see fault 1 below).**
   - [SchedulePanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/SchedulePanel.tsx#L341-L344) passes `ownWeekends={daily.hasWeekend}` to `TrainTable`, and [TrainTable.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainTable.tsx#L491) gates `isWeekendAt` on `ownWeekends && ...`, which fixes opening a same-every-day line. However, toggling Same/Custom weekends while the panel is open can leave `meeting` holding the old `weekendAt` closure (below).

4. **First hover on each train re-walks all trains/places — Settled.**
   - [mareyMeet.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/mareyMeet.ts#L75-L102) (`boardOf`, `placesFor`) groups trains by `Course` and caches `Map<Course, Place[]>` per course pair inside `meeting` ([MareyChart.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/MareyChart.tsx#L309), [L336](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/MareyChart.tsx#L336)), and [mareyMeet.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/mareyMeet.ts#L188) iterates only courses with meeting places. Covered by [mareyMeet.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/mareyMeet.test.ts#L91-L96).

### New / remaining faults

1. **Stale `weekendAt` closure in `meeting` after toggling Same/Custom weekends** ([MareyChart.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/MareyChart.tsx#L339), [L344](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/MareyChart.tsx#L344)):
   - `daily.hasWeekend` (`ownWeekends`) comes from an async `useClockQuery({ what: "lineDaily", ... })` in [SchedulePanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/SchedulePanel.tsx#L420-L424) with `reset = false`, so it retains the old `hasWeekend` while in flight after `setDailyWeekendSame` ([SchedulePanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/SchedulePanel.tsx#L303)).
   - Because child `useEffect` (`MareyBody`) runs before parent `useEffect` (`SchedulePanel`), `answer` and `singles` can resolve (or `meeting` can compute on an un-staged state / undo) while `ownWeekends` is still stale; `meeting`'s `useMemo` captures the stale `weekendAt` closure in `snapsFor` and caches `known`.
   - When `lineDaily` then resolves and `ownWeekends` flips, `meeting` does **not** recompute because neither `weekendAt` nor `ownWeekends` is in its dependency array ([MareyChart.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/MareyChart.tsx#L344)), so snaps across Friday/Sunday midnight stay wrongly refused (or wrongly allowed) until the next edit or hour turn. Memoizing `isWeekendAt` on `[ownWeekends, country, shift]` in `TrainTable` and including `weekendAt` in `meeting`'s deps fixes it.

VERDICT: FIX 1
