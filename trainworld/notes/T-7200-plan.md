# T-7200 plan: the line panel shows how long trains wait at each end

Written 12-24 against master fb66d4b5d (Opus, read-only; no tree, no code changed). The saves were read in Node with
master's track model (app/src/wasm/track, built 07:16 today). Nothing else was run.

## What the end wait is today

**`end_wait` is gone.** T-7192 landed (12-21), then T-7202 replaced the field the same day. The task's Context names the
old one. What holds the wait now:

- `Network::line_end_k` (sim/src/track/net.rs:1401): per line, per slot, `[k0, k1]` whole gaps between trains. `k0` is
  the stand after run 0, at the line's last stop. `k1` is the stand after run 1, at its first stop. So it is **per end**.
- **Per period:** one value a slot, so rush, midday and night can differ.
- **Weekday and weekend:** sized on weekdays. Weekend trains stand the same seconds (`Network::weekday_tph`). The panel's
  round trip is the weekday one on every day, so the row agrees with it.
- **Both kinds of line:** headway lines (`search_headway_end_k`) and lines set by train count (`count_end_wait_k`).
- **Never** on loops, lines run one way (`own_end_slot`, `count_own_end_slot`), buses or ferries (they have no passing
  waits). For count lines also never when the line shares a merge with another line, is on a daily timetable, or has one
  train.
- It is inside the round trip (`LineSvc::round_trip_at`), and the panel's "Running" is what is left after the other
  parts, so today the wait is counted as running time.

**How often it is above 0:** 55 kept saves opened (perfbench/saves and held-saves/saves), about 27 different
games. 5 games have it: boblovespi's New York, the asianita game, Belgrade, Shanghai and a world sandbox. Not read, stopped
for time: player-big and the unconverted asianita copies.

- **Headway lines: real and big.** In boblovespi's New York (day 511) 11 lines have it, out of 15 that wait at passing
  stations. LIRR Cranford's evening round trip is 198 min, and 40 of them are 20 min at each end, shown as "Running".
- **Lines set by train count: 0 in every kept save**, and these are the lines her yes was about. 8 of the games have count lines
  that wait for faster trains, about 150 lines, and none has a stored value, not even a stored 0.
  The likely reason: `count_own_end_slot` refuses a line that shares a merge with any other line. In the 5 saves looked
  at closer, all 63 count lines that wait for expresses also lose time at a merge. So on real networks T-7192's rule
  has not reached a count line yet: they keep the averaged waits (`floor`). The row is still worth building for headway
  lines, and it will show for count lines the day that refusal goes. Changing the refusal is not part of this task.

**An odd number the row will make visible:** in the same New York save the A (rush) stands 10 gaps, 60 min, at Marble
Hill, plus 12 min at Battery Pl, in a 221 min round trip (its midday trip is 126 min). Nobody has checked whether 10 gaps
is right. Worth its own look at `missed_gaps` and the A's waits. This task shows the figure as the sim uses it.

## Simplest model and invariant

**Invariant: the rows under "Round trip" add up to it, and each names where its time goes.** The wait at each end becomes
a part the sim hands over with the round trip it belongs to. Nothing new is stored or kept in sync.

- `line_rows` already sends each period's round trip, trains and delay to the panel. It gets two more numbers per row:
  the wait at the last stop and at the first stop, s. They reach the panel in the same message as the round trip, so
  "Running" never shows a wrong figure for a moment.
- Both are worked out from the stored gaps by the function that already splits a round trip into its parts
  (`LineSvc::trip_parts`), so they can't disagree with it.
- Why not a separate question like `line_waits_in`: its answer comes later than the round trip, so "Running" would jump,
  and `AverageSpeed` would need the answer too. A separate export with its own message field touches 3 more files.
- Why not `gaps_s`: it uses the settled rate, which can differ slightly from the gap the round trip was built with.
- Track rules: rows added 0, removed 0.

The rule for a player: "The round trip lists the time trains wait at each end for faster trains." Exceptions: none.

## What the player will see

A row right under "Waiting for faster trains", with each end that has a wait under it, longest first:

    Waiting at the ends for faster trains     40m00s
      At Babylon                              20m00s
      At Plainfield                           20m00s

- "Running" drops by the same amount, and the round trip stays as it is.
- **Hidden** when both ends are under 0.5 s: no stored wait, or an ordinary turnback (that stays in "Turning at the
  ends"). An end with no wait of its own gets no line under the row. `delayRow` already does both.
- It follows the period running now, like the other rows. A line can have it at rush hour and not at night.
- "Average speed" stays as it is. Anita didn't ask for a change there.

**If T-7653 lands first** (notes/T-7653.md; not decided yet): `line_end_k` still holds whole gaps per end and period, so
nothing in this plan's code changes. The numbers get smaller: a line set by headway keeps a gap only where at least 1 in 4
of its trains needs it. Then Cranford has no row at all, the A in the rush shows 12 min at Marble Hill and 6 at Battery Pl
(60 and 12 today), and the row is on 15 lines in place of 38 in the 7 saves that have any. The proof line changes with it (below).

## Strings, for Anita to read later

| Key | Where | Old | New |
|---|---|---|---|
| `lineInspector.endWaits` | row label in the round trip | new | Waiting at the ends for faster trains |
| `lineInspector.endWaits`, tram line | the same | new | Waiting at the ends for faster trams |
| `lineInspector.spotAt` | place under the row | At {name} | reused as it is |

- It copies the grammar of the rows around it ("Waiting at busy track", "Waiting for faster trains"). No hover: the label
  gives the reason. If she finds it long, the shorter one is "Extra wait at the ends", which loses the reason.
- Message: `{vehicle, select, tram {Waiting at the ends for faster trams} other {Waiting at the ends for faster trains}}`.
  Note for context.json: "Row label in the round trip rows of a line view: extra time trains stand at the line's two
  ends, on top of turning back, so that trains held up by faster trains still leave on time. vehicle: train or tram."
- English and the note only. Other languages follow in the normal translation pass.
- Changelog, `--area scheduling`: "a line's round trip lists how long trains wait at the ends for faster trains"

## Steps

1. **sim/src/track/service.rs.** Take the gap out of `trip_parts` into a private `end_gap(net, l, lev, trip) -> f64`
   (headway slot: the set headway; count slot: `trip / n` while `k < n`, else 0). `trip_parts` calls it, same results. New
   `end_waits(net, l, lev) -> [f64; 2]`: `k0` and `k1` times `end_gap` of `self.round_trip[lev]`, `[0, 0]` with none stored.
2. **sim/src/track/wasm/schedule.rs `line_rows`.** 7 numbers a row: the two waits after the weekend rate. Row stride in one
   constant, `ROW_FIGS_STRIDE`. Where a row covers several slots, take **both waits from the slot whose round trip the row
   shows** (the longest), never the largest wait of any slot, or the parts could pass the whole. `[0, 0]` without a service.
   Rewrite the doc comment ("5 numbers each").
3. **app/src/workers/infoRows.ts** `ROW_FIGS_STRIDE = 7` beside `HELD_STRIDE`; **clockSnapshot.ts `rowFigsOf`** reads by it
   and adds `endWaits: [number, number][]` (last stop, first stop); **game/types.ts `RowFigs`** the field, with which end is
   which; **protocolState.ts** the comment "five each".
4. **LineInspector.tsx `RoundTrip`.** `const ends = st.rows.endWaits[lev] ?? [0, 0]`. Subtract their sum in `running`. One
   more `delayRow` after `fasterTrains`, its places `spotAt` with the names of the line's last and first stop. `RoundTrip`
   has only `num` and `st`, so pass the two names in as an optional prop `ends`, from `name` and `l.stops` in
   `RailLineInspector`. `BusInspector` passes nothing and never has the row.
5. **en.json, context.json**: the message and its note.
6. **tools/old-save-survey.mjs:97** splits `line_rows` by a fixed 5 and reads two builds side by side. Use
   `flat.length / api.line_period_count(id)` as the stride. Its named figures are the first five, unchanged.

## Readers, from a search

Everyone who takes the round trip apart:

| Reader | What it does | Change |
|---|---|---|
| LineInspector.tsx:227 `RoundTrip` (rail, bus, ferry) | running = whole minus parts | yes, step 4 |
| schedule.tsx:630 `AverageSpeed` (rail, bus, ferry) | whole minus turning | no: left out, Anita didn't ask for it |
| schedule.tsx:122 `busyTip` | compares rows' trips, quotes the delay only | no: what it says stays true |
| clockMain.ts:958 `moneyLag` | (whole minus turning) / 2 as a typical run, for when money lands | no: it reads `lines_info`, is averaged over all lines and shown nowhere. Name it in the report |
| sim `trip_parts`, `busy_trains`, settle.rs:693, :713, wasm/service.rs:461 | already split off the gaps | no |
| boarding/day.rs:469, spacing.rs:228 `end_stand` | one end's turnaround plus gaps | no |
| bridge.ts:334, :508, world.ts, `lines_info`, `line_summary` | the whole only | no |

Everyone who reads `line_rows`: stateRowsParts.ts:243 and stateRows.ts:919 (copy and compare at any length),
clockSnapshot.ts:18 (step 3), wasm/touched.rs:117 (stamps the whole array, so a wait that moves from one end to the other
refreshes the panel), bin/edit_fuzz.rs:542 (ignores it), wasm/tests/line_tests.rs:251 (below), old-save-survey.mjs:97.

## Tests

- **New, `t7200_line_rows_carry_each_ends_wait`** (sim/src/track/timing/tests.rs, beside
  `t7202_headway_end_gaps_are_stored`), on `shinkansen()` with
  `set_passing(&n[1..6])`, read through `TrackApi::of_world`:
  - headways 10/30 min, as in `t7202_headway_end_gaps_are_stored`: the local's rush row gives `k0 x 600` and `k1 x 600`;
  - counts 11/12 at a phase with a stored wait, as in `t7192_end_k_survives_a_reload`;
  - on both, for each row that runs: round trip minus the two waits is `round_trip_of` of that slot's two run times and
    turnarounds, within 1e-6 s;
  - the express, with nothing stored: both waits exactly 0.
- **Changed expected result, approved here:** line_tests.rs:252 `rows.len()` 15 -> 21, and its row slice 5 -> 7.
- The rule it checks is the bold paragraph "Round trips on the trains' own waits" in docs/track-and-service.md (:1538).
  timing/tests.rs needs no doc heading named in the test's comment.

## Done command and proof

Budget row: **App logic** (typecheck and 1 game run). sim/ is touched, so its Rust tests run too. No figure moves, so
no `--full`, no figure diff and no benchmark.

1. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7200`, then `... agent_cargo.py test`, then `... wasm`.
2. `npm run check --prefix trainworld/app`, `node trainworld/checks/i18n.mjs`.
3. One game run: `node trainworld/checks/play.mjs start
   C:/Users/anita/projects/maps/artifacts/trainworld/held-saves/saves/trainsworld-new-york-boblovespi-day-511.save --port <yours>`,
   open **LIRR Cranford**, one screenshot of the round trip rows.
4. `node trainworld/checks/gates.mjs --change feature`.

**Numbers that end it:**
- Each end shows a whole number of the line's gaps for the period on screen. In the model alone: 10 min at Babylon and 10
  at Plainfield from morning to afternoon (10 min headway), 20 and 20 in the evening (20 min headway). The full game may
  settle on another whole number; compare with `line_rows` read in the page, not with these.
  **After T-7653**, open **LIRR Main Line DT** in place of Cranford: 12 min at Stony Brook from morning to afternoon and 20 there in the
  evening, nothing at World Trade Center (counted from today's timetables, so read `line_rows` here too).
- The rows add up to "Round trip", within 1 s per row shown for rounding.
- In the night period the row is gone (Cranford stores no wait there). If the clock isn't there, the unit test's zero is enough.

**Stop and report** if the rows don't add up, or if any Rust test other than line_tests.rs:252 changes its result.
If the save doesn't show the row in 2 runs, stop and report what `line_rows` gives.

## Docs and wiki

- trainworld/docs/ui-inspectors.md "The round trip": the new row, when it shows, `line_rows` as its source.
- trainworld/wiki/stop-times.md: "Waiting" goes from up to three rows to up to four. Rebuild read/ with `python trainworld/tools/wiki_build.py`.
- trainworld/wiki/slower-trains.md "Averages in the figures": one sentence, the line panel lists this wait in the round trip.
- docs/track-and-service.md already states the rule for the wait and doesn't change. No DECISIONS entry.

## Production files

- trainworld/sim/src/track/service.rs
- trainworld/sim/src/track/wasm/schedule.rs
- trainworld/sim/src/track/timing/tests.rs
- trainworld/sim/src/track/wasm/tests/line_tests.rs
- trainworld/app/src/workers/infoRows.ts
- trainworld/app/src/workers/clockSnapshot.ts
- trainworld/app/src/workers/protocolState.ts
- trainworld/app/src/game/types.ts
- trainworld/app/src/ui/inspector/LineInspector.tsx
- trainworld/app/src/i18n/messages/en.json
- trainworld/app/src/i18n/context.json
- trainworld/tools/old-save-survey.mjs
- trainworld/docs/ui-inspectors.md
- trainworld/wiki/stop-times.md
- trainworld/wiki/slower-trains.md

## Shared with other trees

- **t7505:** its first part landed today (0579ee362) and the tree is gone. Its second part, the Cities panel button, will want
  en.json and context.json.
- **t6490, t7631:** no file in common. Both hold docs/track-and-service.md, which this plan leaves alone. Neither holds
  service.rs, wasm/schedule.rs or line_tests.rs.
- **t6089 and t6366** hold en.json and context.json: one added key each, an easy rebase.
- r051 (the release branch) and the old t5900 differ from master in types.ts, schedule.tsx and ui-inspectors.md; r051 also
  in clockSnapshot.ts, t5900 also in line_tests.rs.

## Cost, derived state, goals

- Edit time: a few additions per line already being read, and two more numbers per row in the message. No scan added.
- Derived state: none. The waits are worked out from `line_end_k` each time the row is read.
- Goals: none made less true; no refusal, no limit, no save level.
- **Estimate: about 35 min, one builder, one landing**, about 60 lines. The median for App logic is 13 min and for sim work
  24 (`agent_tokens.py stats`); this has a little of both and one game run. Sonnet or Neon fits: every choice is made above.
