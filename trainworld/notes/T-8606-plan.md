# T-8606 plan: running cost follows the speed trains really reach

**Changed 2026-12-31 21:04, Anita: "running cost: no we should stick to iriginal, like 10% cost saving at -30% speed".** The saving stays 10% at 70% of the
speed and never more; it is measured against the type's top speed (her 20:35), with or without a limit. Every 20% and "half" below is superseded:
`share = 10% x clamp((1 - reached / top) / 0.3, 0, 1)`. Metro peaking at 70: $9.50M to $8.55M a day, and a lower limit saves no more. The saving ends at metro 70, Train 98,
intercity 112, high speed 224, monorail and rubber-tired 56, tram 52, maglev 420, so the stepper's stops are the tens plus that one speed. No line gets dearer still holds.

**What changes for a player.** A line whose trains never reach their top speed is cheaper to run by itself. A lower speed limit makes it
cheaper still, down to half the trains' top speed. The line panel shows the saving in green, now without a limit too. No line gets dearer.

US prices, 18 hours a day, both ways. "Today" is T-8489's rule.

| Line | Speed reached | Today | After |
|---|---|---|---|
| Metro (top speed 100), 10 km, stops about 400 m apart, 6 cars, every 5 min | 70, no limit | $9.50M/day | $8.36M (12% off) |
| | limit 60 | $9.05M (5%) | $7.98M (16%) |
| | limit 50 or lower | $8.60M (10%) | $7.60M (20%, the most) |
| Intercity (top speed 160), 100 km, stops 20 km apart, 8 cars, every 30 min | 160, no limit | $17.28M/day | $17.28M (full cost) |
| | limit 130 | $16.20M (6%) | $15.98M (8%) |
| | limit 80 or lower | $15.55M (10%) | $13.82M (20%) |

Planned from the code on 12-31. Nothing built, no game run. Money figures: a node script over the track WASM on disk.
## Anita's words (12-31)
"u should only actually be paying full running cost if u actually reach 100 ... automatically give some running cost reduction for liens that only
ever achieve like 70km/h ... then u can manually lower it further and increase the cost reduction even more ... past the point where u stop getting
any benefits, u should like snap to that if u click the speed limit down and it owuld go past that. clicking agian juts forces it past that."
## Rule
**Running cost is full where trains reach their type's top speed, 20% lower where they reach half of it or less, and in a straight line between.**

- `share = 20% x clamp((1 - reached / top) / 0.5, 0, 1)` for each stretch between stops; the line's saving is the average over its km. Exceptions: none.
- `reached`: the highest speed on that stretch with everything that holds trains (stop spacing, curves, ramps, track, a limit on a piece, the
  line's limit), ignoring waits for other trains. `top`: the train type's own top speed.

Chosen, with why:
- **20% at half speed.** At 70% it gives 12%, near her "maybe 10% off at 70%", and leaves room for a limit to save more. 10% at 70% going on to 20% at
  40% is the same slope as today, but a monorail's 32 and a tram's 30 can't be set (40 is the lowest limit). 15% at half speed would make some limited lines dearer.
- **Per stretch, as now.** By line, one long stretch where trains reach 100 would take the saving off all the short ones, and a short extension could
  raise a whole line's cost by up to 20%.
- **A piece's limit, a curve or a ramp saves too.** Her rule says so, and it needs no exception in the code.
- **Only the running cost**, as now: track upkeep by trains (`wearShare`), cars and stations stay.
## Modes

| Type | Top speed | Full cost from stops about | At 1 km stops | Most saved at |
|---|---|---|---|---|
| Metro | 100 | 1.0 km apart | 0% | 50 |
| Train | 140 | 2.2 km | 12% | 70 |
| Intercity | 160 | 3.1 km | 16% | 80 |
| High speed | 320 | 18 km | 20% | 160 |
| Maglev | 600 | 47 km | 20% | 300 |
| Monorail, rubber-tired metro | 80 | 0.6 km | 0% | 40 |
| Tram | 75 | 0.5 km | 0% | 37.5 (lowest limit 40: 19%) |
| Cable car | 21.6 | always | 0% | no limit button |

(Worked out on straight level track.) Street tram track holds trams to 60, so trams there save 8%. High-speed trains on ordinary track reach 160 and save 20%.
Buses and ferries: unchanged, 0. Their runs come from other builders, which leave `saving` at 0, and they have no limit.
## Money
Full-service day at world prices, this rule against today's (no line in these saves has a limit):

| Save | Running cost | By type |
|---|---|---|
| typical (50 lines) | -6.8% | Train -6.0%, high speed -9.0% |
| big (336 lines) | -4.5% | Train -5.2%, high speed -4.2%, tram -0.2% |
| Sao Paulo, day 925 | -7.6% | Train -8.1%, tram -3.5% |
| Delhi, day 244 | -3.3% | Train -3.7%; buses 0 |
| Helsinki, day 121 | -1.4% | Train -10.9%, tram -6.2%; ferries and buses are most of its cost |

Against the saves' own ledgers (last 7 days): typical pays $626M/day and makes $1,589M, so about $43M/day or **2.7% more profit**; big pays $1,025M and
makes $3,398M, so about $46M/day or **1.4% more**. The median Train line saves 4 to 9% (Helsinki 20%, stops close together). None of these saves has a Metro line, so none was measured.
**Leave base costs alone**: the gain is small, and "we have a lot of room" (Anita). Raising them would make fast lines dearer.

Consequences to know: the Train type on a 70 km/h line saves 20% where Metro saves 12%, so Metro's gap in running cost grows (6 cars: $19 and $22 a km today,
$15.2 and $19.4 after). Metro still speeds up faster and stands shorter. Straightening a curve can raise a line's cost a little, never above today's.
A line whose fares don't cover its running cost earns up to 25% more points.
## Old games
Nothing stored, no save level. **No line gets dearer**: with limit L and speed F without it (F <= top T), today saves `(1 - L/F)/3` up to 10%; the new rule saves
at least `0.4 x (1 - L/T)`, which is never less, and where today's reaches 10% the new one is at least 12%. Past ledgers stay as paid.
## Readers (none needs new code unless listed below)
- `line_run_rates` (`wasm/money.rs`) is the one place with the running cost; clock, ledgers, regions, line profit, edit note and points read it.
- `LineSvc::saving` also goes out in `lines_info` column 26, to `LineStats.saving`: `wearShare` (clockMoney, profitEstimate) and `LineTopSpeed`.
- `same_build` keeps comparing `saving`.
- **Train length hover**: "Running costs on this line: 0.39x" gets `x (1 - saving)`, or its per-km prices would be wrong for most lines. Same text, a truer number.
- **Modes window**: unchanged. Its break-even load is for trains at full cost, so a slow line needs up to 20% fewer riders than it says. T-8605 owns that hover.
- **Money tab**: unchanged, its factor is the country's.
## Changes by file
1. `params.rs`: `SLOW_SAVING_MAX` 0.20, `SLOW_SAVING_AT` 0.50.
2. `profile.rs`: `limit_saving(limit, free)` becomes `speed_saving(reached, top)`, same body; 0 where `reached` or `top` is 0.
3. `service/build.rs#build_run`: delete `unrestricted`, the `push` closure's second list and the second `widen` and `hops`. Use `track_cap(..).min(top)` with
   `top = line_run_top`, as before commit 9bc892ccc. After `run.hops`, one loop over its `peaks()` with the same metres as now, against `net.line_top(l)`.
   Simpler than today, and less work for a limited line; for others one pass over the line's own stretches. No edit-time risk, no count needed.
4. `LineTopSpeed.tsx`: the green tag becomes one `const`. It sits left of the stepper when there is a limit (as now) and left of the speed in the Top speed row when there is none.
   The stepper goes to the next ten: down `(ceil(limit / 10) - 1) * 10`, up `(floor(limit / 10) + 1) * 10`, then clamped as now.
5. `LineInspector.tsx`: the factor above, one expression.
6. `runningCost.ts`: the comment on `saving` only. `context.json`: the tip's note.

**The snap needs no extra rule.** Half the top speed is a ten for every type with a limit that low (40, 50, 70, 80, 160, 300 km/h: 25, 31, 43, 50, 99, 186 mph), so a click down always lands on
it, and the next click goes 10 km/h past it with the saving still 20% (monorail and rubber-tired metro end there: 40 is the lowest limit). Today only a limit of 75 (a tram's top speed) is off the tens and would step 75, 65; it now goes 75, 70.
## Texts

| Where | Old | New |
|---|---|---|
| Hover on the green percent, line panel (`lineInspector.limitSavingTip`) | Lower speed limit reduces running cost | Lower speed reduces running cost |
| Green percent beside Top speed, no limit set | (nothing) | icons and "12%" (reused) |

Changelog, area scheduling, `--note "supersedes c307"`: "trains that don't reach their top speed cost up to 20% less to run, and a lower speed limit saves more".
The 15 translations of the tip go stale and show English until redone: one short string, for the release sweep.

Wiki, `train-speed.md` "Speed limit": "You save on running costs wherever trains don't reach their top speed between stops, because of a speed limit, a bend or stops close together.
At {{SLOW_SAVING_AT}}% of it or slower you save {{SLOW_SAVING_MAX}}%, the most you can save." `train-length-and-cars.md`: "You can lower running costs with a [[train-speed|speed limit]] on the line."
-> "Trains that don't reach their top speed cost less to run, so a [[train-speed|speed limit]] saves money." Then `wiki_build.py`.
Docs: `track-and-service.md` "Line speed limits" paragraph and its pointer, `ui-inspectors.md` "Top speed", `SPEC.md` line 222.
## Tests (no new ones; existing expected results this plan changes)
- `tests.rs#a_line_speed_limit_caps_its_trains_and_saves`, high speed, top 320: limit 224 0.10 -> 0.12; 272 0.05 -> 0.06; 120 0.10 -> 0.20; add 160 = 0.20; no limit stays 0.
  Its half-and-half line: drop the limit of 160. Ordinary half reaches 160, fast half 320: 0.10 (was 0.05). After the upgrade 0 (was 0.10); its "same time" assert goes, as the trains now speed up.
- `limits_tests.rs#a_piece_limit_is_kept_within_its_kind`: pieces held to 100 and 40, top 140: rates were unchanged, now x (1 - 0.1142857), with a line limit of 120 too. Line limit 80: 0.0667 -> 0.1714286.
- Running cost written out by hand, stops too close for 140 km/h: `blueprint_tests.rs:751` (about 1.4 km, near 8%), `ground_tests.rs:412` (1 km, near 12%), `t1071_tests.rs:492`. Each gets
  `x (1 - saving)`, read from the line, plus one assert in the first that the saving is between 0.05 and 0.12.
- Should hold unchanged: `fleet_tests.rs` 333, 339, 421 (trains reach their top speed), ferries, buses. `balloon_tests.rs:83` compares two lines on one ring; if their stopping points
  differ by metres, divide each side by its `1 - saving`.
- TypeScript money tests: unchanged.
- Commands: the filtered Rust tests while building, then `agent_cargo.py test --full` once, typecheck, WASM. Any other changed result: stop and ask.

**One game check** (`play.mjs`, typical save): open a Train line whose Top speed is over 80 and under 140. The tag shows beside Top speed with no limit. Press Limit, step down to 70: 20%. Once more: 60, still 20%.
One screenshot before Limit and one at 70, cropped to the panel.
## Time and landing
About 35 minutes for a builder, guessed: 10 of edits, the rest Rust, WASM and the game check. Then the long tests (60 to 90 min). One landing fits before tomorrow afternoon if it starts tonight or in the morning.
If time runs short, split: first steps 1-3, their tests, docs and wiki (needs the long tests; the tag then shows only beside a limit). Second steps 4-6 and the text, app only.
## Production files
- `trainworld/sim/src/track/params.rs`
- `trainworld/sim/src/track/profile.rs`
- `trainworld/sim/src/track/service/build.rs`
- `trainworld/sim/src/track/tests.rs`
- `trainworld/sim/src/track/wasm/limits_tests.rs`
- `trainworld/sim/src/track/wasm/t1071_tests.rs`
- `trainworld/sim/src/track/wasm/tests/blueprint_tests.rs`
- `trainworld/sim/src/track/wasm/tests/ground_tests.rs`
- `trainworld/app/src/ui/inspector/LineTopSpeed.tsx`
- `trainworld/app/src/ui/inspector/LineInspector.tsx`
- `trainworld/app/src/game/runningCost.ts`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/ui-inspectors.md`
- `trainworld/SPEC.md`
- `trainworld/wiki/train-speed.md`
- `trainworld/wiki/train-length-and-cars.md`
(The balloon test's file is held by T-8580; its comparison is adjusted, if needed, after that lands.)

## Risks
- The percent is an average, so a line can show Top speed 140 km/h and still 6%. The hover doesn't explain that; the wiki does.
- Removing the second limits list touches the speeds every line runs at. The full Rust run and the landing's figure diff must show no change in run times.
- `en.json` is also changed by T-8605 and T-8608.
