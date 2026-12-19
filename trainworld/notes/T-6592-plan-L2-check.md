VERDICT: simplest
One static list `WIDTH_CHANGES` in [strokeWidth.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.ts#L80-L117) (matching `VIEW_DIFFERENCES`) plus one shader-driven loop in [strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L796-L873) and one sentence in [ui-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-map.md#L120-L155). No runtime code, no second width owner, and no repair step; the visible island-widening change is properly split to `T-7104` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L729-L732)).

2. edit time ok
`WIDTH_CHANGES` is constant test metadata; no shader, renderer, `networkLines.ts`, or sim file is changed, so there is zero work added per edit, frame, trial, or preview.

3. derived state: none
`WIDTH_CHANGES` is static data read only by [strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts).

4. visible: as asked
Nothing drawn on screen changes; no player text is added or changed.

4b. limits: ok
No fixed speed or memory stop rule. Zero track-rule rows added or rewritten (`R38` at [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L176) is untouched). The one removed assertion ([strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L775)) is named with what it held up; note that line 775 also ran over Traffic `wmul` values in `spreadViews` ([strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L746-L751)), though lines 772–774 still assert `pair.pairW === spread` and `pair.w === expectedW` for all four `spreadViews`.

5. gaps: two test-baseline bugs in the new loop spec (plus two minor notes)
- **Planned single compared against built single will fail at every zoom:** the plan's loop compares every case (including `planned = true, lane = 0, cap = 0`) against the *built* plain single ([T-6592-plan-L2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6592-plan-L2.md#L59-L62)), while `WIDTH_CHANGES` only exempts `plannedDouble` (`planned && lane > 0`, [T-6592-plan-L2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6592-plan-L2.md#L44)). On master, a planned single draws blueprint's middle `(u_bp.x * tk) * muteW + extra` ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L316), [strokeWidth.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.ts#L139-L141)), not built `lineWidthEased(u_width.x * LINE_K * tw, ...)` ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L307)). **Fix:** compare planned strokes against the *planned* plain single (`lane = 0, cap = 0, same planned`), matching the plan's own description at [T-6592-plan-L2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6592-plan-L2.md#L31-L32), or widen the `WIDTH_CHANGES` entry from `plannedDouble` to `planned`.
- **`mode = 1` (built HSR `hsrFill`) and `mode = 3` (planned parted track 2) cull `lane = 0`:** in [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L485-L496), `drawnOf` returns `null` for `lane = 0` in `mode = 1` (built) and `mode = 3` (planned), while returning a stroke for `lane > 0`. **Fix:** evaluate the plain-single reference in its drawn mode (`mode = 0` for built; `apart ? 2 : 0` for planned) and skip culled (`null`) cases.
- **Minor:** [strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L8) needs `F_PAIR_XO` added to its `./networkTypes` import; `u_cap` readers in `rendererDraw.ts` are at `:263, :385, :428, :453, :977` (unchanged); the island sweep sheet (`berlin.save` and `sweep_berlin.js` exist) is now optional since `T-7104` already records Anita's 12-18 answer `a-2026-12-18-12` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L730)). Done commands, gates, and harness are otherwise complete; no setting starts off, no pricing/charging touched.

6. goal L1 still untrue: a lone line's width still varies in the four `WIDTH_CHANGES` cases (`coverTracks` / island widening, `stationBox` cap, `plannedDouble` / planned blueprint middle, and `parting` geometry) plus Traffic riders and Line-view tram `0.75x`; held by `T-7104` (island widening) and `nobody` (station box cap, planned double, and geometry `parting`, waiting on Anita's calls).
goals: none further away
Nothing drawn changes. Ensure the new sentence in [ui-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-map.md#L120-L155) describes `WIDTH_CHANGES` as the current exception list (like `VIEW_DIFFERENCES` at [ui-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-map.md#L226)), not as a permanent rule enshrining the island-widening gap.

CHECK: PASS WITH FIXES
