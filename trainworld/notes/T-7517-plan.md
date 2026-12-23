# Plan T-7517: the headway box shows what runs

**Settled (orchestrator, 12-22), over anything below:** the check's four gaps stand and are part of landing 2. Landing 1 (equal shares) changes other lines' trains, so it was put to Anita on 12-22; nothing is built before her answer. Weekend headway rows that buy more trains than fit: file after landing 2.

Written from reading the code; nothing was run. I only have read tools, so this is printed, not saved. Builds after T-7499 lands. Paths are under `trainworld/`.

**The panel change is small, but it can't land alone.** The sim's rule for sharing full track would make the box's + and − jump. So this is two landings: the sharing rule, then the panel.

**Goals (GOALS.md):** none further away.

**Differs from an earlier answer of hers:** partly. For T-7203 (12-19) she said lines on full shared track should "behave consistently and both run a little less often". That stays true for lines asking for the same service. A line that asks for less than an equal share would no longer be cut. This needs an ack.

## Why the sharing rule has to change

`Capacity::fill` (`sim/src/track/capacity/fill.rs:9`) cuts every line on full track in proportion to what it asks for. Once the box hides the asked value, that hidden number decides what a press does.

Take her case: two lines set to 4 min, on track that turns one train every 4 min.

| Press on line A | Today's rule | Equal shares |
|---|---|---|
| start | A 8, B 8 | A 8, B 8 |
| + (asks 9) | **A 13**, B 5.7 | A 9, B 7.2 |
| − | asks 12, **gets 16** | A 8, B 8 |

**New rule:** lines on full track get equal trains an hour, and a line asking for less than that keeps what it asked.

- "The shortest that fits" then means one thing: the equal share. Asking for less than that can't take trains from another line.
- It is the same for headway lines and train count lines.
- `fill` stays the only owner of the rule.

**Ruled out**
- **Step the hidden asked value instead:** on a line held by its own track, + from 4 to 5 would change nothing on screen.
- **Store the snapped value:** see the next section.

## Decisions

### 1. What is stored: the asked headway, as now. The box shows what runs.

| When | Asked value stays stored (chosen) | Stored value snaps |
|---|---|---|
| Track is added | Goes back to 4 min by itself | Stays 8 until she resets it |
| Another line takes the room, then leaves | 8, then 4 again | Stays 8 for good |
| Undo | Nothing extra to restore | Must also restore other lines' settings |
| Blueprint constructed | Shows 4 while planned, 8 once running | Another line drops to 8 for good |
| 0.4 save opens | Asked value kept, box shows what runs | Load rewrites her settings |

- Snapping also needs a sim write on every settle and new undo state. The chosen way changes no save.
- The cost: a line can go back to 4 min by itself and take on trains. It already does that today.

### 2. Defaults and "Apply to all lines"
- **"Set as default" sends the value shown.** She presses it looking at 8, so the default list must say 8.
- **"Use default" sends the default as asked.** The box then shows what runs.
- **"Apply to all lines" sends only the weekend percent**, so nothing changes.
- The two default buttons grey out separately:
  - Set, when the shown values equal the default.
  - Use, when the asked values do.

### 3. Rounding
- A running headway shows to the nearest 5 s from a minute up, and to the second below that. This is the rounding a typed headway already gets.
- 7 min 50 s shows as "7.83 min". + gives 8, and − gives 7.83 again.
- Typing 7.83 stores 470 s and shows 7.83, so every value shown can be reached.
- The hover still says "7.8 min at most", as limits print today.

### 4. The hover's ending goes for train count lines too
- `schedule.limitWait` is deleted. The alert under the line panel's table already says "1 train held out of service".

## The rule
**"The headway box shows the headway the line runs, and − stops at the shortest its track allows."**

| Exception | Why |
|---|---|
| A planned line shows its set headway | It runs nothing yet |
| While an edit is on its way, the box shows what was pressed | Fast clicks count from it |

## What the player sees
1. Two lines are set to 4 min on track that fits one train every 4. Both boxes say "8 min", in red.
2. Hovering the number or − says "Turning at West takes one train every 8 min at most".
3. Pressing − shakes and knocks. Nothing is sent.
4. Pressing + gives 9 min on that line, and the other goes to about 7.2. Pressing − gives 8 and 8 again.
5. Typing 4 stores 4, shows 8 and shakes.
6. Clicking the number and leaving it unchanged does nothing.
7. Deleting the other line, or adding track, brings back 4 min.
8. If full track leaves a row no trains at all, the box says "none" and the hover names the place.

- **First press at the limit:** on a line exactly at its limit, the first − is sent, shows 7 while calculating, then comes back as 8. The panel can't know another line's fair share beforehand. Later presses shake.
- **Red stays.** It is the only sign that the row would run more often with more room.

## Landing 1: equal shares (sim)
- **`capacity/fill.rs` `fill_pass`:** replace the common scale with a common rate.
  - Each line gets the smaller of what it wants and the level its fullest place allows.
  - Take the place with the lowest level first, fix its lines, and repeat.
  - Keep the rounding down at the end, and "a rate that fits comes back unchanged".
- Nothing else in the settle changes.

**New Rust test, `t7517_a_longer_headway_on_full_track_is_kept`**, on `long_line` and `second_line`:
1. Set both to 240 s: equal rates.
2. Set A to 540 s: A runs 540 s within 1%, and B gets the rest.
3. Set A to 480 s: equal again.
4. Set A to 420 s: the same rates as step 3.
5. Repeat step 2 with B on 10 trains.

Run it on master first. Step 2 should give A about 13 min. If it doesn't, stop.

**Expected results this plan approves changing:** only `a_new_count_or_headway_on_full_track_takes_its_share` (`fleet_tests.rs:413`).
- It asserts that a shorter headway, or more trains, always runs more often. That becomes "never less often", and its "1.3 times" line goes.
- It skips itself without `lon_real.twt2`, which my search didn't find. Report whether it ran.

## Landing 2: the panel
- **`game/world.ts`**
  - `headwayRuns` (new) takes the asked headway and the settled rate, and gives the value to show. It returns the asked value when the line is planned, has an edit on its way, or runs within `AUTO_SLACK` of it. The rate comes from `st.rows.tph` and `restTph`, the only source.
  - The 5 s rounding moves out of `headwayFromMinutes` so both use one copy.
  - `stepRowHeadway` steps from the shown value, and returns false for − when that is longer than the asked one. `Stepper` already shakes and knocks on false, so `refusedRaise` isn't needed.
  - `stepRowWeekendHeadway` does the same, but refuses only when the row is also at its train cap. Weekend counts are capped at one train past what fits, so without this − could stick early.
  - `restRowTphShown` keeps giving the asked value, so stepping one weekend row doesn't rewrite the others.
- **`ui/inspector/schedule.tsx`**
  - Weekday and weekend steppers show, step from and type from `headwayRuns`.
  - `rowLimit` still compares the asked headway. Its hover becomes `limitText` alone.
  - The weekend number gets the hover it lacks today.
  - `DefaultHeadways` gets the two separate greyed states.
- **`game/newHeadway.ts` `makeDefaultHeadway`:** uses the shown values.
- **`ui/inspector/SchedulePanel.tsx` `switchPeriods`:** its question ("will run every 4 min") uses the shown values.

**Deleted:** `HeadwayCell`'s second line and its `set` branch, `headwayPrinted`, `.sched-runs`, `schedule.runsEvery` and `schedule.limitWait`.

## Strings

| Key | Old | New |
|---|---|---|
| `schedule.runsEvery` | Runs every 8 min | deleted |
| `schedule.limitWait` | Turning at West takes one train every 8 min at most, so the trains past that wait at the ends | deleted |
| `schedule.limit` (reused) | | Turning at West takes one train every 8 min at most |

`limitWait` must also go from every language's `messages` and `sources` file.

**Changelog**
- Landing 1, `scheduling`: "on full shared track, lines now get equal numbers of trains, and a line that asks for fewer keeps them". Note: `builds on c970`.
- Landing 2, `scheduling`: "the headway box shows the headway a line really runs, and can't be set shorter than its track allows". Note: `supersedes c1011`.

## Production files
**Landing 1**
- trainworld/sim/src/track/capacity/fill.rs#fill#fill_pass
- trainworld/sim/src/track/wasm/t1071_tests.rs (test)
- trainworld/sim/src/track/wasm/tests/fleet_tests.rs (test)
- trainworld/docs/track-and-service.md ("Capacity limits in the clock worker": both "in proportion" sentences)
- trainworld/wiki/line-capacity.md ("When it fills up": one sentence on sharing)
- trainworld/DECISIONS.md (the 12-21 T-7203 line)

**Landing 2**
- trainworld/app/src/game/world.ts#headwayRuns (new)#headwayFromMinutes#stepRowHeadway#stepRowWeekendHeadway#typeRowWeekendHeadway
- trainworld/app/src/ui/inspector/schedule.tsx#HeadwayCell#rowLimit#LevelCells#WeekendCells#DefaultHeadways
- trainworld/app/src/ui/inspector/SchedulePanel.tsx#switchPeriods
- trainworld/app/src/game/newHeadway.ts#makeDefaultHeadway
- trainworld/app/src/game/format.ts#headwayPrinted
- trainworld/app/src/ui/style-inspector.css
- trainworld/app/src/i18n/context.json, `messages/*.json`, `sources/*.json`
- trainworld/docs/ui-inspectors.md ("Schedule and trains"), trainworld/docs/ui-panels.md ("Schedule panel")

## Checks
**Landing 1, row "Trip figures, sim"**
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
- `node trainworld/checks/gates.mjs --change feature`
- At landing, the orchestrator runs the real New York save: total trips and the lines that move most.

**Landing 2, row "App logic"**
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/i18n.mjs`
- `node trainworld/checks/gates.mjs --change feature`
- One game run with `play.mjs`, on T-7470's two-line setup:
  1. Both boxes read 8 min, weekday and weekend, in the line panel and the schedule panel.
  2. − shakes and sends no edit. + then − returns to 8.
  3. Typing 4 shows 8. Opening the box and leaving it sends nothing.
  4. "Set as default" lists 8.
  5. Deleting the second line brings back 4, and undo gives 8.
  6. A planned copy shows 4 until constructed.
  7. A bus line steps as on master.
- One screenshot of the schedule panel.

No new app test.

## Stop and report if
- any other existing test's expected result changes
- the New York save moves a line that isn't on full track, or total trips by more than 1%
- + then − doesn't return to the same value on either line
- the box differs from the asked value on a line with room to spare

## On the edge
**Weekend train counts.** A weekend percent can count, and buy, more trains than full track runs, because only weekday counts are trimmed. The headway shown will be right, but the count beside it can be too high. T-7499 doesn't fix this. I'd file it separately: "Weekend headway rows buy only the trains that fit".

## Estimate
- **Landing 1: 60-80 min, Opus.** A wrong share would look plausible. T-7203, in the same settle code, took 70.
- **Landing 2: 35-45 min, Sonnet.** T-7470, the same cells, took 32.
- **Total: about 95-125 min of one agent.**

## For Anita
`Ask Anita:` (ack, work doesn't wait) When shared track is full, lines will get equal numbers of trains, and a line that asks for fewer keeps them. Today every line is cut by the same percentage. Without this, pressing + on a line showing 8 min could jump it to 13.

VERDICT: PASS - simplest, as two landings with the sharing rule first. The panel change alone would be a FAIL.
