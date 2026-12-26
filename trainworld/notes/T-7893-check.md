VERDICT: simplest

1. Single rule (`Boarding::trip_kind(line, departure, shift)` = `kind_at(departure + shift, line)`) replaces the hour's-day lookup in [hour.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding/hour.rs#L293-L312), [boarding.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding.rs#L897-L912), [boarding.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding.rs#L1465-L1472), and [TrainInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainInspector.tsx#L70-L103), with no old-day fallback kept beside it and the dead `tph`/`trains <= 0`/`loads`/`figuresFit` guard deleted.
   rule: a running train keeps the riders of the day it left on after midnight, while station platforms show the crowd of the current hour; exceptions: after you edit that line right after midnight, a train from the day before briefly shows "Calculating trips" until the other day's account finishes updating (keep — avoids rebuilding two days' accounts synchronously on every edit, [boarding.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding.rs#L815-L841)); disembarking faces at a stop right after midnight can be slightly off because the platform uses the new day's boardings ([stationLife.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationLife.ts#L255-L256)) (keep — visual detail only, ends with the trip).

2. edit time ok
   `ensure_hours_some` ([boarding.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding.rs#L815-L841)) is unchanged and builds no second day's account on an edit; `stepBoarding` ([clockDemand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockDemand.ts#L78-L84)) already finishes the other day-kinds in the background and re-sends both hours. Per hour sent, `hour_blocks` ([hour.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding/hour.rs#L316-L358)) adds one local-day comparison per trip in the existing trip-counting loop and only recomputes a line's hour share when a cross-midnight trip's prior-day account id changes. Nothing per hover or preview.

3. derived state: none
   No new cache or table is added. The existing `kept_hours` cache ([hour.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding/hour.rs#L120-L148)) adds the prior day's account `id` to its per-line `share_keys` hash so a kept hour refreshes when `stepBoarding` rebuilds that account.

4. visible: as asked
   Matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L205-L207): a running train crossing midnight (and any line with 0 night `tph`) keeps its riders in the panel, hover, and map colour instead of showing "Calculating trips" or the new day's figure; `OnBoard` uses the same `own !== null` guard as the train hover ([networkTips.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkTips.ts#L102-L111)).

5. limits: ok
   No fixed speed/memory stop rule, no track-rule rows added or rewritten, and no sim rule, penalty, refusal, or test limit removed or loosened.

6. gaps: two minor fixes
   - **Half-hour timezones in the local-day check** ([T-7893-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7893-plan.md#L25)): the plan says *"A kind of day is looked up there only for a trip that left on an earlier local day."* Because `epoch` is a whole UTC hour and `ls.shift` ([net/service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/service.rs#L818-L835)) can be a half-hour/45-minute offset (e.g. India UTC+5:30), `epoch + shift` can be 23:30 local time while a trip in `[epoch, epoch + 3600)` leaves at 00:15 on the **next** local day. Use `trip_local_day != hour_local_day` (not `<`) in `hour_blocks` and `fill_trip_loads` so both earlier and later local days are handled at the same cost.
   - **Changelog area** ([T-7893-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7893-plan.md#L75)): `--area other --fix` is valid in [changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L58), but [changelog-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/changelog-style.md#L12) and [changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L56-L57) say a fix takes its closest area (e.g. `scheduling`) or `--area bug --fix` when no area fits (`other` is for non-fixes).
   - Verified with no gaps: all readers of `fill_trip_loads`, `trip_loads`, `share_key`, `share_keys`, `line_alight`/`lineAlight`, `trip_account`, and `tripLoad` match section 4 (plus `clockClient.ts:86,121` query-name lists, unaffected by renaming `epoch` to `dep`); all 4 done commands are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L280-L296) and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L845) and fit the App logic / sim budget ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L118-L120)); existing tests only are extended (with the 2-run master-failure stop rule on `a_weekend_hour_reads_the_weekend_account`); no off-by-default mode; no post-edit pricing step.

## Goals

- No goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L205-L207).
- goals: none further away

CHECK: PASS WITH FIXES
