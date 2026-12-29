# T-8341 plan: fewer long trips on weekends

**Call made mid-build, 12-29 18:24 (orchestrator, to t8341):** Opus reviewed it: trainworld/notes/T-8341-review.md in the main checkout. The rule and the average are right; four things are left. (1) purposeTable.ts isn't regenerated, so the app wouldn't load: run agent_cargo.py test --demand write_purpose_table -- --ignored, then the typecheck, the test purpose_table_file_is_current and checks/t1148-market-rule.mjs. Wait for cores for this one, up to an hour, with --min 2: nothing can be landed without it. (2) test_longtrip_fit.py: expect 0.17532, I approve it, the plan's figure was rounded wrongly. (3) wiki/between-cities.md: drop "each weekday" from the 0.107 trips, then wiki_build.py. (4) SPEC.md 143 and 152 and the comment in days.ts 14-15: longer trips on rush days are 1.885 times a weekday's, and the weekend rates of longer trips are Anita's choice of 12-29 (1.40, 1.30), no longer NHTS 2017's; edit these yourself. I write the DECISIONS line. The other Rust tests of days, intercity and t4720 in the same claim if you can. Report with Fate; the full run and the figures on the typical and big saves are the landing's.

Anita, 12-29: "maybe lets do sat 140 sun 130". Research and sources: notes/T-8341-saturdays.md (its own proposal, 1.00 / 1.10, is not what she chose).
Figures here are worked out by hand; nothing has been built or run.

## Rule

- Long trips are 1.40 of a weekday's on Saturday and 1.30 on Sunday (today 1.69 and 1.48).
- The week keeps its long trips: 5 + 1.69 + 1.48 = 8.17 of today's weekdays. So a weekday has 8.17 / (5 + 1.40 + 1.30) = **1.06104** times today's, and the
  average day stays 8.17 / 7 = 1.16714 of today's weekday. The levels were fitted to a year / 365 on the average day, so nothing is refitted.
- A going-out or coming-back day stays as busy as now: 2.0 of today's weekday, which is 2 / 1.06104 = **1.88494** of the new one.
- The touristy extra (`day_tour` 0.5) stays and comes on top of the weekend rates. Hours of the day (`day_out`) stay. Local trips stay.

In units of today's weekday: weekday 1.061 (was 1), Saturday 1.485 (1.69), Sunday and days away 1.379 (1.48), rush days 2.0 (2.0), average 1.167 (1.167).

The one thing that doesn't stay exact: the touristy extra is a share of weekend trips, so its average falls with them (average tilt 0.194 to 0.175). A pair
with a lift like Tokyo - Osaka's loses about 0.8% on the average day; the most touristy pair possible about 2.6%. Accepted, no refit.

## Where the constant goes: the day factors, not the market

The stored trips (`eachway`, the rows' `near`, the corridor table, `cw.daily`) keep today's figures and mean "trips per weekday before the day factor". Every
daily or period figure already passes through `days.rs` or `SHARES`, so the constant goes there once. This keeps the world rows, the `min_trips` cut and the
sampling as they are, and there is no way to apply it twice through `near`.

1. `purpose.rs`: `day_rate: [1.40, 1.30]` on `LONGER_ROW`; `pub const LONGER_WEEK: f32 = 8.17;` (a week's long trips in stored weekdays, what the levels were
   fitted with). `render_ts` writes it to `purposeTable.ts` as `export const LONGER_WEEK = 8.17;`. A later change of the rates then keeps the average by itself.
2. `days.rs`: `weekday_rate(p)` = `LONGER_WEEK / (5 + r[0] + r[1])` for `LONGER`, else exactly 1. Units become "per stored trip":
   - `weekday_shares`, `day_rate` (`WEEKDAY`, `AVERAGE`, `AWAY`, Saturday, Sunday) and `share` all take it. `load_factor` stays a ratio to the weekday, exactly 1 on a weekday.
   - `RUSH_LONGER` stays 2.0, in stored trips: **don't multiply it**. In `share`'s `BACK` arm, `RUSH_LONGER / r[1] * on(1)` must divide by the weekday rate too once `on` holds it.
   - `tour_tilt`'s `AVERAGE` arm needs it in the numerator, since `day_rate(AVERAGE)` below it now has it.
   - Rewrite the comments that say "per weekday trip", and `RUSH_LONGER`'s. In the module comment: the long trips' rates are Anita's (T-8341), NHTS measured 1.69 / 1.48.
3. `intercity.rs`: `SHARES` = `LONGER_ROW.out` times the weekday rate (adds up to 1.06104). It feeds the solve, the totals and `corridor_shares`.
4. `marketRule.ts` `longerShare`: the same factor, from `LONGER_WEEK`, on every kind of day except the two rush days (`RUSH_LONGER` stays 2). `borderMults.ts` `longDay` and `rowsAnswer` follow; no edit there.
5. `longtrip_fit.py` `day_factors()`: read `LONGER_WEEK` from `purpose.rs`; the average is `LONGER_WEEK / 7` and the tilt's top line takes the weekday rate.
   Both fitting scripts get it: `border_fit.py` uses this `Market`'s `day` and has no figure of its own. Its results must not move, apart from the tilt.

First step for the builder: grep for a reader of a pair's daily long trips that uses neither `SHARES`, `share_out`, `day_rate`, `load_factor` nor `longerShare`.
I found one, `IntercityApi::info` (`cw.daily`, for checks). If another shows a player a weekday or average total, stop and report it.

## Fares, for Anita (estimates; today's weekday = 100)

| Network | Rates | Weekday | Saturday | Sunday | Average day |
|---|---|---:|---:|---:|---:|
| Japan-like (26% of weekday fares from long trips) | today | 100 | 100 | 84 | 98 |
| | 1.40 / 1.30 | 102 | 94 | 81 | 98 |
| London-like (3%, assumed) | today | 100 | 79 | 68 | 92 |
| | 1.40 / 1.30 | 100 | 78 | 67 | 92 |

## What else moves

- **Points and the leaderboards** count a forecast weekday (20 a rail trip, 1 a passenger-km), so they rise by up to 6.1% of the part long trips make. No rate changes.
- **Goals and stars** are rail shares on the average day: thresholds stay. **Achievements**: thresholds stay, an earned step stays earned; a figure read on
  a weekday (busiest line, trips) can come slightly sooner on a long-distance network.
- **Old saves**: no format change; new figures from the first solve. Japan-like: Saturdays earn about 6.5% less, Sundays 4% less, weekdays 1.6% more, a week about
  0.3% less. London-like: within 1%.
- **Weekday trains on long lines** carry up to 6.1% more long-trip riders, so a line already full on weekdays gets fuller. Measured below.
- **T-8271** (airport trips by car at 1.5) shares no figure with this, but edits the same files: `purpose.rs` (another row), `intercity/tests.rs`, `demand-rules.md`,
  `demand-runtime.md`, `changelog/next.json`. It is nearly done: land it first and start this tree after it, so each landing's figure diff shows one change.

## Docs and wiki

- `docs/demand-rules.md`: M45 (long trips' rates are Anita's, T-8341, below NHTS's 1.69 / 1.48; a weekday has 1.061 of the stored trips so the week's total holds); M51 (the
  touristy extra comes on top of the day's rate); M52 ("almost twice a weekday's, 2.0 stored", and the test's new name, in M53 too); M149 and M153 (0.107 and 0.00551 are before M45's 1.061); "Day rates by purpose" 1.40 | 1.30.
- `docs/demand-market.md` "A superholiday's lean and the zone pairs": the average day's tilt is about 0.18. `docs/demand-runtime.md` "Kinds of day": the long trips' weekday rate and where it is applied.
- `wiki/weekends-and-holidays.md`: the table follows by itself (140% / 130%). The rush line's `{{...RUSH_LONGER|0}} times as many as` becomes "almost twice as many as".
- `wiki/between-cities.md` "When.": the touristy extra is "on top of the weekend's own rise". Then `python trainworld/tools/wiki_build.py` for `wiki/read/`.
- `DECISIONS.md` (the orchestrator adds it): "T-8341, Anita 12-29: long trips at 140% on Saturday and 130% on Sunday; the average day's total unchanged, so weekdays rise 6.1% and rush days stay as busy."
- Changelog, one item: `python trainworld/tools/changelog.py add "fewer long trips on weekends, slightly more on weekdays" --area demand --task T-8341`.

## Tests

| Test | Old | New |
|---|---|---|
| `days.rs`, new assert: `day_rate` of LONGER on weekday, Sat, Sun, average, out, back | 1, 1.69, 1.48, 1.16714, 2, 2 | 1.06104, 1.48545, 1.37935, 1.16714, 2, 2 |
| `days.rs` `rush_days_are_...twice_a_weekdays_longer_trips`: riders over a weekday's (rename to `..._with_the_rush_longer_trips`) | 2.0 | 1.88494 |
| `days.rs` `weekends_and_away_days_tilt_...`: tilt x rate on the average day | 0.22643 | 0.20463 |
| `days.rs` `the_average_day_is_...`: long trips' average | (5 + r0 + r1) / 7 | `LONGER_WEEK` / 7; other purposes unchanged |
| `intercity/tests.rs` 97: sum of `SHARES` | 1 | 1.06104 |
| `intercity/tests.rs` 472: going-out day | weekday x 2.0 x (1 + lean) | weekday x 2.0 / weekday rate x (1 + lean); 474 (coming back) holds as written |
| `intercity/t4720.rs`: bubble and far zones against the corridor | corridor | corridor x weekday rate (the explorer's line above them holds) |
| `purpose.rs` `purpose_table_file_is_current` | | after `agent_cargo.py test --demand write_purpose_table -- --ignored` |
| `checks/t1148-market-rule.mjs` period shares: `SH[q]` x load factor | | also x the sim's weekday `day_rate`, read from `day_factors()`; must fail if only one side has the constant |
| `pipeline/test_longtrip_fit.py`, new: `day_factors()` | (1.16714, 0.19400) | (1.16714, 0.17533) |

Another test that compares a weekday's long trips with `eachway` or `cw.daily` gets `day_rate(WEEKDAY, LONGER)` on that side; never a wider tolerance. List each in the report.

## Commands and measurements

- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (every load moves), then `agent_cargo.py wasm`, `node trainworld/checks/t1148-market-rule.mjs` (the one standing check to run, since the task edits it),
  `venv/Scripts/python.exe trainworld/pipeline/test_longtrip_fit.py`, `npm run check --prefix trainworld/app`, `python trainworld/tools/wiki_build.py --check`. No figure diff and no timed run: the landing runs it.
- In the game, master against the tree, on the `typical` and `big` saves of checks/player-saves.json, one after the other
  (`play.mjs start <save> --port <port>`, `do 'wait.final()'`, then a `do --file` probe; notes/T-7995-tools/probe.mjs shows the reads):
  1. fares on a weekday, a Saturday and a Sunday: `aDay` of `incomeByDay.value[0..2].perHour`, and long trips' share of rides;
  2. for the 10 lines with the most long-trip riders, the weekday's busiest load against crush (`boarding.ts` `loadShare`), before and after, and how many lines pass 100% that did not before.
- Expected: Saturday and Sunday fares lower, weekday fares up by less than 2%, the week within 1%. Stop and report if a week moves by more than 2%, or if more than 3 lines newly pass 100%.

## From the plan check (wins over the text above)

- No tree against master game runs by the builder: the landing measures the typical and the big save (fares by kind of day, lines over 100% on weekdays). The builder does
  the Rust tests (`--full`), the pipeline test, typecheck, the app tests it touched and `t1148-market-rule.mjs` (if that fails, run it on master's main checkout
  before calling it a fault).
- `days.rs` `share()`: the going-out and coming-back days are 2.0 times the weekday as stored, before the 1.061. Apply the weekday rate only on the other kinds, so the rush
  isn't raised twice.
- `intercity/tests.rs`: the test that compares `place_trip_bands(.., WEEKDAY)` with the stored `trips_at` needs the rate on one side. Approved.
- The Python test goes into `AverageDay`, whose comment already names its doc section.

## Production files

- `trainworld/sim/src/demand/purpose.rs`
- `trainworld/sim/src/demand/days.rs`
- `trainworld/sim/src/demand/intercity.rs`
- `trainworld/sim/src/demand/intercity/tests.rs`
- `trainworld/sim/src/demand/intercity/t4720.rs`
- `trainworld/app/src/game/purposeTable.ts`
- `trainworld/app/src/game/marketRule.ts`
- `trainworld/pipeline/longtrip_fit.py`
- `trainworld/pipeline/test_longtrip_fit.py`
- `trainworld/checks/t1148-market-rule.mjs`
- `trainworld/docs/demand-rules.md`
- `trainworld/docs/demand-market.md`
- `trainworld/docs/demand-runtime.md`
- `trainworld/wiki/weekends-and-holidays.md`
- `trainworld/wiki/between-cities.md`
- `trainworld/wiki/read/weekends-and-holidays.md`
- `trainworld/wiki/read/between-cities.md`
- `trainworld/changelog/next.json`
