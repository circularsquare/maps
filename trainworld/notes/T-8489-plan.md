# T-8489 plan: a line's speed limit makes it slightly cheaper to run

**Call made mid-build, 12-30 22:27 (orchestrator, to t8489):** Review passed (C:\Users\anita\projects\maps\artifacts\trainworld\review\t8489-T-8489-code-written-20261230222428000060-neon.md). Finish the tests, notes and changelog.

**Call made mid-build, 12-30 22:35 (orchestrator, to t8489):** The wrap is fine: at 390 px in German the row above (the Limit button) wraps too, and the saving above the stepper reads well. The plan's rule for that picture is dropped; no layout change. Finish: one picture in English at desktop width, the line panel with a limit that saves something (crop to the panel, 2x scale), saved as artifacts/trainworld/scratch/t8489/speed-limit-desktop.png, then gates, the full Rust run (its tests with a limited line may change running costs: list each changed expected result, old and new, and ask first if the plan doesn't name it), WASM and edit-work typical, then big. Report with Fate done.

**Call made mid-build, 12-30 22:40 (orchestrator, answering t8489's question 1):** Leave both edit-work counts to the landing: master moves again tonight, and the joint tree gets its own count before it lands. No rebase now. Finish the rest (picture, gates, full Rust run) and report with Fate done, with a line saying the counts are left to the landing. Question: "The first typical count waited on a master WASM rebuild. Master now has sim changes ff69ed6dd and f5e234ff5 after our branch, so edit-work requires a rebase before either count. Worker rules allow continue only. Can you rebase t8489 and tell me when ready, or should I leave both counts to landing? I recommend rebase then rebuild here for a valid comparison."

**Call made mid-build, 12-30 22:42 (orchestrator, to t8489):** Good work. One look thing in your desktop picture, in the row you changed: the speed limit's stepper is broken up, the box around '80 km/h' has no room (the text touches its left edge) and stands apart from the + button with a gap. Find out whether master draws it the same way; either way mend it, so minus, value and plus sit together as in 'Train length' above, with the green saving to its left on the same middle line. Check the longest value (a high-speed line, 320 km/h, and mph). One picture of the row, typecheck, gates, report with Fate done. No Rust run, nothing else changes.

**Call made mid-build, 12-30 22:47 (orchestrator, to t8489):** The row looks right now, thank you. Anita changed the two strings (12-30): she wants the word off removed, since the arrow already says it, and her own words on hover. So: (1) beside the arrow only the percent, as pctWhole gives it; the string lineInspector.limitSaving goes everywhere it exists (all languages), nothing replaces it. (2) lineInspector.limitSavingTip becomes exactly: Lower speed limit reduces running cost. No period. If other languages already hold the old tip, handle them the way the i18n rules say for a changed English string. Docs or wiki that quote the old words follow. Typecheck, gates, one picture of the row, report with Fate done. No Rust run.

## Settled after the check (12-30, notes/T-8489-check.md; this wins over the text below)
- The new Rust assertions extend `a_piece_limit_is_kept_within_its_kind` in `limits_tests.rs` (rule row R96); no new unmapped test.
- No saving where a stretch has no speed or length (`free`, the hop length or the total is 0), so no NaN reaches the money.
- Read `track_limits` and `wrong_slow` once per segment and take the line's limit off after, so a limited line does the work once.
- Build after the joint C and D round is on master (it changes the same sim files).

Planned from the code on 12-30; nothing built, run or tested. Each fact is marked **read** (in the code), **worked out** (a small script using the
sim's own acceleration bands and braking) or **guessed**. Facts and options before her answer: `notes/line-speed-cost-2026-12-30.md`.

Anita, 12-30: "okay. maybe 10% off at 70% of train's top speed. we can also show like next to where we set the speed limit, a little green money icon
with a down arrow with like 2% off to indicate that the cost is lower". She agreed that it counts only where the limit really slows the trains.

## Rule
**Each stretch between two stops costs less by how far the limit is below the speed trains would reach there without it: nothing at that speed, 10% at
70% of it, a straight line between, and 10% below that. The line's saving is the average over its km.**

- `share = 10% x clamp((1 - limit / free) / 0.3, 0, 1)`, `free` = the highest speed on that stretch with the line's limit off and all else as it is
  (stop spacing, curves, ramps, track caps, limits on pieces of track). `saving = sum(km x share) / sum(km)` over the runs that carry trains.
- A line whose trains reach their top speed on every stretch gets exactly her numbers.
- **Why `free` and not the train's top speed.** A metro with stops 600 m apart only reaches 82 km/h (worked out). Measured from its top speed of 100, a
  limit of 90 would pay 3.3% and slow nobody. Measured from `free` it pays nothing.
- **Why by stretch and not the line's highest speed.** One long stretch at the end of a line would otherwise earn the discount for all the
  short ones. Fourteen 700 m stretches and one of 5 km at a limit of 80: 6.7% by highest speed, 4.1% by stretch (worked out). It also is what she was told:
  it counts *where* trains are slowed. Both need the same work, so the simpler-sounding one saves nothing.
- **No jump anywhere**: it starts from 0 at the speed trains reach, so a small edit to the track moves it a little and never switches it on or off.
- A limit on a piece of track gives no saving. She was asked about the line's limit only.

**What it takes off**: the running cost (per train-km and per car-km), at every hour, weekdays and weekends. Not upkeep, not the price of cars, nothing else.
The two constants go in `params.rs`: `SLOW_SAVING_MAX` 0.10, `SLOW_SAVING_AT` 0.70.

## What the code has today
- **Read**: every running cost comes from one place, `TrackApi::line_run_rates` (`wasm/money.rs`). The clock's charges, the ledgers, region split, line profit,
  the Profit map view, the edit note, points and the money sent with demand all read it. One multiplier there reaches all of them.
- **Read**: the sim does *not* have the speed without the limit. `line_stretch_speeds` gives the reached speed and the best the track allows, both already
  capped by the limit. The best the track allows would be a poor stand-in: it ignores how close the stops are.
- **Read**: `build_run` makes a run's limits, then its stop-to-stop motion (`profile::hops`, no waiting for other trains). The same two calls with the train
  type's own top speed give the true answer, so no stand-in is needed.
- **Read, and easy to miss**: what trains pay towards track upkeep is worked out *from the running cost* (`wearShare`, `app/src/game/runningCost.ts`, used by the
  page and the clock). A cheaper running cost would quietly cut upkeep too. `wearShare` has to divide the saving back out.
- **Read**: lines are left alone when a rebuild would give the same service (`same_build`). It must compare the new figure: with a limit on, a straightened
  curve can raise `free` while the trains run exactly as before.

## Steps
1. `params.rs`: the two constants. `profile.rs`: `limit_saving(limit, free)` (the share above) and `Hops::peaks()` (highest phase speed of each hop).
2. `service/build.rs#build_run`: where `line_run_top < line_top`, the loop that fills `raw` fills a second list at `line_top` too (same `track_limits`, wrong-way
   cap and windows, so the two can't drift apart). After `run.hops`: widen it, take its hops over the same stops (`with_ends` where there are any), and set
   `run.saving`, the km average over the hops. With no limit, or one at or over the train's top speed, nothing extra runs and it is 0.
3. `service.rs`: `Run::saving`, and `LineSvc::saving()`, the live runs' average by length. `same_build` compares `saving` (its field list won't compile without it).
4. `wasm/money.rs#line_run_rates`: `trip x (1 - s.saving())`.
5. `wasm/snapshot.rs#line_rows_for`: a 27th number, the saving, after `built` (0 in the `None` arm). `LINE_INFO_STRIDE` 27, and `infoRows.ts` with it (`LINE_COL.saving` 26, its comment).
   A column rather than a call: both readers already have this row in hand, and a changed number refreshes the page's kept row by itself (`sameNumbers(raw, prev.raw)`).
6. App: `lineRowOf` -> `ClockLine.saving?` -> `LineStats.saving?` (absent at 0, so fixtures stay). `wearShare(type, cars, saving = 0)` divides by `1 - saving`;
   `lineWearADay` passes `st.saving`, `regionLines` in `clockMoney.ts` passes the column.
7. `LineTopSpeed.tsx`: the tag, below.
8. **A crash found on the way** (read, not run): a cable car's top speed is 21.6 km/h and the lowest limit is 40, so `kmh.clamp(40, 22)` in `set_line_limit`
   panics, and the Limit button is offered on cable car lines. Leave the button out where the type's top speed is at or under 40, and use
   `LINE_LIMIT_MIN.min(top)` in Rust. Same two functions, two lines. If it has to wait, it needs its own task.
9. Docs, wiki, changelog.

## The tag
In the "Speed limit" row, left of the stepper, so the stepper doesn't move when it comes and goes: `Icon.money`, `Icon.arrowDown`, "2% off", all in `--good`
(the green the changelog's money icon has), icons 14 px. Icons and colour exist already; one small CSS rule.
- Whole percent (`pctWhole`). Hidden when that rounds to 0.
- Hover: "Lower running costs". The tag alone doesn't say which cost, and upkeep stays the same.
- While stepping, the limit shows at once and the percent follows with the line's new figures, as the Top speed row does (read). No guess in between.
- Pressing Limit starts at the reached speed rounded down to 10, so the tag is usually absent until the first step down. A line that reaches 82 starts at 80: 1%.
- Shown on a line still in blueprint too: it says what the limit will do.

Checked in the screenshot: the row at 390 px wide, in German (longest label).

## Cases
- **Train types**: a line has one type (read). Its own top speed and acceleration are used.
- **Changed mode**: the stored limit stays (read). High speed at 200, changed to metro (top 100): the limit slows nobody, saving 0. Changed back, it counts again.
- **Buses and ferries** ignore limits: 0. **Cable cars** can't have one under their top speed: 0. **Trams, monorail, rubber-tired metro, maglev**: the same rule.
- **High-speed trains on ordinary track** reach 160 there, so a limit of 160 or more saves nothing on those stretches.
- **Exact timetables, waiting, passing**: speeds are from the run with no waiting, so the timetable and other lines never move the saving. Cost stays per km run.
- **Loops**: a loop run one way counts one run, as its km do. **Passed stops** aren't ends of a stretch.
- **Headway lines** may need another train, bought once, as today. **Lines with a set number of trains** run fewer trains an hour when slowed, as today, and the saving comes on top.
- **Past money**: ledgers and charts keep what was paid. New hours are charged at the new rate. No chart changes.
- **Points**: a line whose fares don't cover its running cost gets slightly more points (up to about 11% at a 10% saving), as points follow fares over running cost.
- **Edit note**: `lineLimit` isn't among the edits with an instant estimate (read), so no profit gain flashes up before the lost riders are counted.
- **Old saves**: a line with a limit already set gets cheaper on load. Nothing to convert, and nothing is stored: **the save level doesn't change**. How many players
  have limits set isn't known.
- **Demand**: routes, times and riders don't change. Fares don't either.

## Work per edit
A click on the stepper rebuilds that one line already. It gains one more limits list and one more set of hops per run (guessed: under a fifth of that line's own
rebuild). No pass over other lines, no new call between app and sim. Lines without a limit do nothing new. Settling reads the stored figure.

## Worked examples
US prices, the facts note's lines (18 h/day). Running cost per game day; round trips worked out here, and equal to the note's at full speed (50.1, 65.1 and 93.1 min).

| Line | Limit | Off | Running cost | Round trip | Trains |
|---|---|---|---|---|---|
| Metro, 15 km, stops 1 km apart, 6 cars, every 5 min | 90 of 100 | 3% | $14.26M -> $13.78M | 50.1 -> 50.4 min | 10 -> 11 |
| | 80 | 7% | $13.31M | 51.3 | 11 |
| | 70 or lower | 10% | $12.83M | 52.9 at 70 | 11 |
| Commuter, 40 km, stops 4 km apart, 6 cars, every 15 min | 130 of 140 | 2% | $10.94M -> $10.68M | 65.1 -> 66.4 min | 5 |
| | 100 | 10% (9.5) | $9.90M | 73.5 | 5 |
| High speed, 200 km, 3 stops, 8 cars, every 30 min | 300 of 320 | 2% | $47.52M -> $46.53M | 93.1 -> 97.3 min | 4 |
| | 250 | 7% | $44.06M | 111.3 | 4 |
| | 220 | 10% | $42.77M | 123.3 | 5 |
| Metro, stops 600 m apart (reaches 82) | 90 | 0 | unchanged | unchanged | same |
| | 70 | 5% | $14.26M -> $13.58M | 67.0 -> 67.6 min | not worked out |

An extra metro train is $15M once, about 11 game days of the saving at 70. Lost riders come off that; they were not worked out.

## Corrections to the facts note
- Section 2 says the per-train-km cost *includes* $0.50 of track wear. It doesn't: that is charged on top, as upkeep, and only worked out from the running cost.
- Section 5 stops at 75% of the top speed. She said 70%.
- Section 5's fix, "only discount below reached", would jump: a line reaching 75 of 100 gets nothing at 75 and 8% just under it. Measuring from the reached speed has no jump.
- Section 4's savings were guesses at real energy use. The table above replaces them.
- Confirmed: a metro with 600 m stops never reaches 100 (82).

## Tests
- `sim/src/track/tests.rs`, inside `a_line_speed_limit_caps_its_trains_and_saves` (no new test): high-speed line, 320 km/h. Limit 224 gives 10%, 272 gives 5%, 120 gives 10%, 0 gives 0.
- The same scene with a station at the middle joint, one half ordinary track (`hsr_world([true, false], true)`): a limit of 160 gives 10% on the fast half and 0 on the slow one, so
  about 5%. Then the slow half becomes high-speed track with the limit still on: 10%. That covers `same_build`.
- `sim/src/track/wasm/limits_tests.rs`: `line_run_rates` with a limit is the rate without it times one minus the saving; a limit on a piece of track leaves the rate alone; a limit
  over the speed reached leaves it alone. A cable car line takes a limit call without a panic.
- `app/src/game/moneyRules.test.ts`: what trains pay towards upkeep is the same with and without a saving. `clockMoney.test.ts`: the same for the clock.
- No expected result should change: no other test reads a cost on a line with a limit (searched, not run).
- Row "Trip figures, sim": Rust tests, typecheck, WASM build, one game run with a screenshot of the panel (metro at 80, and in German at 390 px).
  Then `edit-work.mjs <tree> --saves typical` once: the count should equal master's.

## Strings (for Anita's list)
| Key | Where | Old | New |
|---|---|---|---|
| `lineInspector.limitSaving` | green tag beside the speed limit stepper | new | {share} off (her words: "2% off") |
| `lineInspector.limitSavingTip` | its hover | new | Lower running costs |

Both get a note in `context.json`. Other languages follow `docs/localization.md` after she has seen the English.

Changelog, area `fares`: "lines with a speed limit cost up to 10% less to run, where the limit slows trains. this includes limits you already set". One item for the cable car fix
only if v0.5.2.1 has the crash: "fixed a crash when limiting the speed of a cable car line" (`--fix`, area `track`).

## Docs and wiki
- `docs/track-and-service.md`: the rule under "Running cost" in "Blueprint, trains and running costs"; a pointer from "A line's speed limit"; "Track upkeep by trains" says the saving leaves upkeep alone.
- `docs/ui-inspectors.md`, "Top speed": the tag.
- `wiki/train-speed.md`, "Speed limit": two sentences with figures from the constants: "Slower trains are cheaper to run. At 70% of the speed they would reach, the line's running
  costs are 10% lower, and that is the most you can save." `wiki/train-length-and-cars.md`: one sentence linking there. Then `wiki_build.py`.

## Landing
One landing, no save level, no server change. Estimate: 45 to 60 minutes for a builder (guessed). Sonnet can build it.

## Production files
- `trainworld/sim/src/track/params.rs#SLOW_SAVING_MAX#SLOW_SAVING_AT` (new)
- `trainworld/sim/src/track/profile.rs#limit_saving#peaks` (new)
- `trainworld/sim/src/track/service.rs#Run#LineSvc#saving`
- `trainworld/sim/src/track/service/build.rs#build_run#same_build`
- `trainworld/sim/src/track/wasm/money.rs#line_run_rates`
- `trainworld/sim/src/track/wasm/snapshot.rs#line_rows_for#LINE_INFO_STRIDE`
- `trainworld/sim/src/track/wasm/lines.rs#set_line_limit`
- `trainworld/sim/src/track/tests.rs`
- `trainworld/sim/src/track/wasm/limits_tests.rs`
- `trainworld/app/src/workers/infoRows.ts#LINE_COL#LINE_INFO_STRIDE`
- `trainworld/app/src/workers/stateRowsParts.ts#lineRowOf`
- `trainworld/app/src/workers/protocolState.ts#ClockLine`
- `trainworld/app/src/workers/clockSnapshot.ts`
- `trainworld/app/src/workers/clockMoney.ts#regionLines`
- `trainworld/app/src/workers/clockMoney.test.ts`
- `trainworld/app/src/game/types.ts#LineStats`
- `trainworld/app/src/game/runningCost.ts#wearShare`
- `trainworld/app/src/game/profitEstimate.ts#lineWearADay`
- `trainworld/app/src/game/moneyRules.test.ts`
- `trainworld/app/src/ui/inspector/LineTopSpeed.tsx#LineTopSpeed`
- `trainworld/app/src/ui/style.css`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/ui-inspectors.md`
- `trainworld/wiki/train-speed.md`
- `trainworld/wiki/train-length-and-cars.md`
