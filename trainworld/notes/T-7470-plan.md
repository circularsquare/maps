The plan is below. I only had read tools, so it isn't saved as a file and nothing was run.

# T-7470 plan: the timetable panel shows the headway a line really runs

Written against master 0eb469bb1. Starts after T-7473 lands (same panel). Paths are under `trainworld/app/src/` unless they start with `trainworld/`.

**Goals (GOALS.md):** none further away. No refusal, rollback or undo is added.
**Differs from her words:** no. The line, bus and ferry panels draw the same table, so they show it too.

## Simplest model and invariant
- **Invariant:** the Headway column always shows the settled rate the line runs at. On a line set by headway, the set value stays in the stepper, and the real one appears under it when it is longer.
- **The number already exists.** The sim settles it for both kinds of line and the page already holds it, per row:
  - `st.rows.tph` for weekdays and `st.rows.restTph` for weekends, both from sim `line_rows`.
  - Count lines already show it. Headway lines never read it.
  - So there is no sim change, new query, stored value or save change.
- **One cell for both kinds:** a new `HeadwayCell` replaces the four separate headway cells (weekday and weekend, count and headway).
- **Why nothing simpler works:**
  - Replacing the stepper's value with the real headway loses what the player set.
  - A hover alone doesn't show on phones, and her yes was to show it.
  - Working it out from the track limit would be a second source for a number the sim already settles.
- **Track rules:** 0 rows added, 0 removed. No row in `docs/track-rules.md` covers this.

## Changes
- **`ui/inspector/schedule.tsx`**
  - **`HeadwayCell` (new).** It takes the rate that runs, the warning colour, the hover and, for a headway line, the stepper with its set seconds.
    - Count line: prints the real headway, as now.
    - Headway line: prints the stepper, then "Runs every ..." under it.
    - The second line shows only when all of these hold:
      - the line is running and the row's rate is above 0;
      - no schedule edit of this line is on its way;
      - the real headway is longer than the set one by more than `AUTO_SLACK` (the 0.5% the sim already allows);
      - the two read differently at the precision the panel prints.
    - It uses the `headway` formatter, as count lines do.
    - It carries the existing `waitTip` hover. Weekend headway rows go red today with no hover, so this gives them one.
    - Colour comes from the cell's existing red. If the track limit isn't the reason, the text stays plain.
  - **`LevelCells`, `WeekendCells`:** use `HeadwayCell` in both modes. For a headway line they pass `st.rows.tph[lev]` or `st.rows.restTph[lev]`. The weekend stepper keeps showing the asked headway (T-3603).
  - **`rowLimit`:** unchanged. It still decides red.
- **`game/world.ts` `scheduleEditPending` (new):** true while any of `pendingRowTrains`, `pendingRowHeadway` or `pendingRowWeekend` holds the line. Those signals are private to this file. Without it, a click would briefly compare the new setting with the old rate.
- **`ui/style-inspector.css`:** the second line is a block at 12 px, aligned like the cell.
- **`i18n/messages/en.json`, `i18n/context.json`:** one new key, `schedule.runsEvery`, and its note. Other languages wait for the release sweep.
- **Docs, rewritten in place:**
  - `trainworld/docs/ui-inspectors.md` "Schedule and trains": the Headway column, and "every cell one line".
  - `trainworld/docs/ui-panels.md` "Schedule panel": "its headway the rate settled for weekends" is already wrong for headway lines.

## Readers, from a search
**The settled rate per row** (owner: sim `line_rows`, `trainworld/sim/src/track/wasm/schedule.rs:421`)
- `workers/clockSnapshot.ts:20` (`rowFigsOf` splits it into `tph` and `restTph`)
- `ui/inspector/schedule.tsx:121` (`rowTph`), used at `:171`
- `game/world.ts:693` (`restRowTphShown`)
- `ui/inspector/StationTimetable.tsx:70`, `game/bridge.ts:335`: read only, unchanged

**`restRowTphShown`** (unchanged)
- `ui/inspector/schedule.tsx:223`, `game/world.ts:707`

**`headway()`** (owner: `game/format.ts:350`)
- `ui/inspector/schedule.tsx:187`, `:265`: both move into `HeadwayCell`

**`waitTip`**
- `ui/inspector/schedule.tsx:138`, `:161`, `:187`, `:203`, `:226`, `:265`

**`LevelCells`, `WeekendCells`**
- `ui/inspector/schedule.tsx:405`, `:475`

**`<Schedule>`**
- `ui/inspector/LineInspector.tsx:910`, `ui/inspector/BusInspector.tsx:555`, `ui/inspector/SchedulePanel.tsx:327`, `:351`

**Checks that read the table's text**
- `trainworld/checks/lib/reads.mjs:44-50`: the `headway` string gains the second line where it shows.
- `trainworld/checks/t3521-weekends.mjs:245-247`: takes the first "N min" in the row, which is still the stepper's.
- `trainworld/checks/t3346-schedule-panel.mjs:156`, `:162`: count the stepper buttons, unchanged.
- `trainworld/checks/t3556-play.mjs:68-70`: a count line, unchanged.

## Deletes
- `rowTph` in `ui/inspector/schedule.tsx`; its one caller reads `st.rows.tph` directly.
- The four separate headway `<td>` blocks in `LevelCells` and `WeekendCells`.
- No old system stays beside the new one, and saves are untouched.

## What the player will see
Two lines share full track and one is set to every 4 minutes. Its row still shows the 4 min stepper, in red. Under it, small and red, is "Runs every 8 min", the headway its trains really keep. Hovering it says what limits the line, in the words the game already uses. When the track has room again the second line goes away. Weekend rows do the same. Lines set by train count look as they do now. In rare cases a line runs slightly less often for a reason other than full track, and the text is then plain, not red. After a change of periods, the old rate can show for a moment until the trains catch up, as it already does on count lines.

**Player strings, for her review**

| Key | Where | Old | New |
|---|---|---|---|
| `schedule.runsEvery` | under the headway stepper | (new) | Runs every {headway} |
| `schedule.limitWait` | hover on that line | reused, unchanged | {place} takes one train every {time} at most, so the trains past that wait at the ends |

Example: "Runs every 8 min", "Runs every 7.5 min".

**Changelog:** one item, area `scheduling`: "lines set by headway show the headway they really run when the track is full".

## Not asked for
Not in the build until she says yes.
- **Hover wording:** should a headway line's hover end "so it runs less often than you set"? It now says the extra trains "wait at the ends", but the game usually drops those trains from a headway line.
- **Lines list:** should the list mark lines that run less often than set, so you can find them without opening each one?

## Edit time
Fine. Each row shown does one comparison on numbers already in the page. There is no scan, query, cache change or per-edit work.

## Derived state
None. The text is worked out from the settled rate each time the panel draws.

## Production files
- trainworld/app/src/ui/inspector/schedule.tsx#HeadwayCell (new)#LevelCells#WeekendCells#rowTph
- trainworld/app/src/game/world.ts#scheduleEditPending (new)
- trainworld/app/src/ui/style-inspector.css
- trainworld/app/src/i18n/messages/en.json
- trainworld/app/src/i18n/context.json
- trainworld/docs/ui-inspectors.md
- trainworld/docs/ui-panels.md

## Done command, fixture, budget
- **Budget row:** "App logic": typecheck and one game run. No benchmarks, standing checks or Rust tests.
- **No new unit test:** the rate itself is already covered by `t7203_headway_and_count_share_full_track_equally`.
- **Fixture:** that test's shape (`long_line`, `second_line`, `run_every` in `trainworld/sim/src/track/wasm/t1071_tests.rs`), built in a new game:
  1. Lay one line with `play.mjs edits` and its `line` form.
  2. Copy it with `copyLine`.
  3. Set both to 240 s in every row with `setRowHeadways`. Send it twice per line, because the first only switches the line from counts.
  - If neither line runs less often than set after 2 runs, stop and report the shape you need.
- **The game run must show:**
  1. In the schedule panel, both lines keep 4 min in the stepper. "Runs every" matches `st.rows.tph` for weekdays and `st.rows.restTph` for weekends.
  2. The line panel shows the same text for the same row.
  3. With the copy's headways set to none, the text goes away on the first line.
  4. With the copy switched to train counts on full track, its headway cell looks as on master.
  5. At 420 px wide, the panel scrolls sideways no more than master does with the same two lines.
- **Screenshot:** one, of the schedule panel's left side with both sections.
- **Commands:**
  - `npm run check --prefix trainworld/app`
  - `node trainworld/checks/i18n.mjs`
  - `node trainworld/checks/play.mjs start nyc --port <the brief's>`, then `edits`, `do` and `stop`
  - `node trainworld/checks/gates.mjs --change feature`
- **Results on master:** I haven't run `i18n.mjs` there. If it fails, compare with master before blaming the change.
- **Stop rule:** if the text shows on a line that shares no track and has room to spare, stop and report its set and settled rates. Don't widen the tolerance.

## Estimate and builder
- **35-45 min, one landing.** About +45/-25 lines.
- Launch to landing for similar tasks:
  - T-7468: 31 min (three small check fixes).
  - T-7137: 61 min (+105/-184, sim).
  - T-5702: 114 min (+93/-68, headway stepper and sim).
- **Builder:** Gemini Neon. The open choices are settled above.
- **Overlap:** T-7473 has `SchedulePanel.tsx`, `TrainTable.tsx` and `style.css` in its tree. This plan edits none of them, but needs its phone width fix for item 5.

VERDICT: simplest
