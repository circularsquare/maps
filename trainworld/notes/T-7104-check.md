VERDICT: simplest
Dropping the `g - W` floor (and redundant `0` clamp) from `lineSpreadPx` / `LINE_SPREAD_GLSL` ([strokeWidth.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.ts#L159-L166)) and deleting `coverTracks` from `WIDTH_CHANGES` ([strokeWidth.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.ts#L136-L139)) removes the sole cause in its single owner; every downstream reader (`strokeEnd`, `lineShiftPx`, `oneWayMarks`, `pick`, `drawnJoins`, T-7087's crossover colour gate) follows with no extra files or repair steps.

2. edit time ok
Removes one `max(..., g - W, 0)` from `lineSpreadPx` and `LINE_SPREAD_GLSL`; no new loop, scan, cache bypass, or per-edit/frame/preview work.

3. derived state: none
Pure formula simplification plus deletion of one static `WIDTH_CHANGES` test-metadata entry.

4. visible: as asked
Lines keep one width past island platforms until double track starts to widen, matching Anita's 12-14 T-6176 decision ([DECISIONS.md](file:///C:/Users/anita/projects/maps/trainworld/DECISIONS.md#L432)) and 12-18 `a-2026-12-18-12` (settled `a-2026-12-19-7`); island crossovers staying grey until the gap opens is the existing T-7087 rule ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L552-L561)).

4b. limits: ok
No fixed speed/memory stop rule; the T-5878 pair-row check compares against master in the same tree ([T-7104-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7104-plan.md#L110-L111)). The one narrowed assertion (lane 2.5 in [strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L775)) is explicitly named with what it held up (T-6900's rails-inside floor at islands, superseded by `a-2026-12-19-7`). 0 track rule rows added or rewritten (`R38` in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L176) stays unchanged and gets truer).

5. gaps: none
- All code readers of `lineSpreadPx`, `LINE_SPREAD_GLSL`, `WIDTH_CHANGES`/`coverTracks`, and `lineShiftPx` match the plan's table (minor line-number drift in unedited files after T-7086 `c8ec0f96c`: `TRAIN_VS` `LINE_SPREAD_GLSL` is now [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L1556), `shiftAt` `lineShiftPx` is [:1577](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L1577), and `networkEval.ts` is [:371](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEval.ts#L371)).
- Note for landing/docs: [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L713) supersedes the plan's `--goal-ok a-2026-12-18-12` with `a-2026-12-19-7`; cite `a-2026-12-19-7` (with `a-2026-12-18-12`) in [ui-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-map.md#L148-L150) and at landing.
- Done commands, tests (`strokeWidth.test.ts`, `bandConstants.test.ts`, `drawnJoins.test.ts`, `crossoverPick.test.ts`), and sweep fixtures (`trainsworld-berlin-day-2.save`, `t6900/berlin.save`, `sweep_berlin.js`) all exist; no new mode/option starting off; no pricing/charging touched.

6. goal L1 still untrue: a lone line's width still changes in the remaining three `WIDTH_CHANGES` cases (`parting` close up, `stationBox` cap, `plannedDouble` blueprint middle), plus Traffic ridership scaling and Line-view tram 0.75x; held by nobody.
goal L3 further away: beside island platforms (from ~z15.2 trams / z15.6 trains until double track starts to widen at ~z15.7 / z16.1 at Berlin), a lone line no longer widens to cover both tracks, leaving tracks and trains ~3.4–4.6 px outside at a 10 m island and up to ~12 px at a 20 m island. Approved/settled via Anita's 2026-12-14 T-6176 decision ([DECISIONS.md](file:///C:/Users/anita/projects/maps/trainworld/DECISIONS.md#L432)) and `a-2026-12-18-12` in `a-2026-12-19-7` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L713)); recorded in [ui-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-map.md#L148-L150) as a gap rather than a rule, with follow-up task `"Lines cover the tracks beside an island platform" {goal:L3}` named in [T-7104-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7104-plan.md#L89). No other goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is made further away.

CHECK: PASS
