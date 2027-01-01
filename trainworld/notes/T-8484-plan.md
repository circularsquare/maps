# T-8484 plan, landing 4: a row in the issues list for each line full track lowered

**Settled (orchestrator, 2026-12-31 20:15):** built for 0.6 after Anita's yes ("ok sure. yeah these are addressable by the player"). A line lowered only on weekends: the click selects the line and opens its timetable window too, since the panel has no weekend numbers; Anita is told. No figures in the hover now. No lower limit on how much a line lost: the row follows the same memory as the clock button.

Written 12-31 from master 22a71adee. Landings 1 to 3 are on master (3485290ce, 35f6c9db9, 1c6e49e9e); their plan, with
the calls made while they were built, is this file at f0e9f48e5, and what was built is in `notes/T-8484.md`.
Anita's yes, 12-31: "um... ok sure. yeah these are addressable by the player so i think its fine."

**Where this differs from the brief: the row follows the old number, not the red.** Red means the row is at its track's
limit. A line can be red while running exactly what it was set to, and a lowered line stops being red once there is room,
though it still runs less than set. What means "runs less than it was set to" is the number the line remembers, which the
red number's second hover line ("Was 6 min") and the clock button already read. The row reads that same number.

## Model
**Invariant: a running line has a row exactly while the sim remembers a headway or train count that full track took off
one of its rows.** The memory is `Network::line_lost`, sent as `RowFigs.was` and read through `rowWas`. The list
calculates nothing and compares nothing.

- **Appears** with the edit (or the load) whose trains, once worked out, were lowered. **Goes** when the line runs the old
  number again, or the player sets another number, switches between headways and counts, changes the number of periods,
  goes to an exact timetable, or undoes the cut. All of that is the sim's (`remember_cut`, `take_asked`, `forget_reached`).
- **Nothing simpler works**: comparing what runs with what is set finds nothing, since a lowered box holds what runs. The
  red test needs each line's limits, which only an open panel asks for.
- **A lost weekend percent alone gives no row**: a percent the player raised past what fits was never run, and the sim
  doesn't keep such numbers for rows either. The panel's percent button stays as it is.
- **No flicker**: the remembered number and the trains come in one line row from the worker. While trains are being worked
  out, other lines keep their whole last row, so a row neither blinks out nor appears early. It can stay for the moment
  between pressing the clock button and the trains being worked out. Trips and demand don't touch it.
- **Which lines**: status `running` only. That includes a built line that got no trains at all because the track was
  full. A broken line and one with no stations have their own rows and never get this one too. A line in an inactive city and a
  blueprint line get none. A line the player set to no trains has nothing remembered.
- **Buses and boats**: no mode check. They take no place on track (`holds_track`), so nothing is ever taken off them.
  Trams, monorails and maglevs can have a row. A cable car can at its shortest gap.
- A line can have this row and a crowding row: they are two problems.
- **Ignoring**: the list has no dismiss for any row, so none here.

Track rule rows: 0 added, 0 removed. Goals: none less true, no refusal added.

## What changes
1. `TroubleList.tsx` `itemsOf`: after the broken check and before the lines with no counts for the day are skipped (or
   the row would wait for the day's figures), a running line with an old number in some row gets one item. Lead: the line's chip, as
   the other line rows. Value: the grey alert mark of the "No stations" row. Click: `goLine`, which moves the camera to the
   line and selects it. Hover: none, except "Weekends" (the existing `schedule.weekends`) when only weekend rows were
   lowered, since the line's panel shows weekdays.
2. Order: after trains that left full, before lines with no stations. So this is tier 6 and no stations becomes 7; the
   comment on `tier` says both. Size 0: these rows keep the lines' own order and don't jump as figures move.
3. `style-screens.css`: this row's text wraps. The list is 300 px wide and cuts labels with "...", so "Raritan Valley
   Line running less often than set" would lose its last words, and more in German. Only this row, keyed on a class its value has.
   Other rows stay on one line.
4. `en.json` and `context.json`: the one text.
5. `docs/ui-panels.md` "Trouble list": the row, its place in the order, and that it follows `RowFigs.was`.
6. Changelog, area scheduling: "the issues list has lines running less often than you set".

No Rust, no WASM, no worker change.

## Readers
Nothing is moved or changed for the existing readers. `git grep rowWas` and `itemsOf`:
- `rowWas` (owner `game/world.ts:758`): `world.ts:762` (`setRowBack`), `ui/inspector/schedule.tsx:198` (the Was line and the
  clock button), and now `ui/TroubleList.tsx`.
- `itemsOf`: `ui/TroubleList.tsx:168`, `ui/troubleList.test.ts:28`.
- `tier`: only inside `TroubleList.tsx` (69, 83, 92, 97, 105, 137, sorted at 149).

## Deletes
None: nothing is replaced.

## What the player will see
With the issues list open, each line that lost trains to full track has a row near the bottom: its bullet, "Red Line running
less often than set" and a grey mark. A click goes to the line and selects it, where the number is red with "Was 3 min" on hover, or has
the clock button if there's room now. The orange count goes up by one per such line. On a phone it is the same list: the
text wraps, and a tap selects the line.

**How many rows**, counted by loading player saves with the track code alone (master's WASM of 12-31 19:50). None of
these saves was made since landing 3, so these are only the lines lowered while the save opens; later edits add more.

| Save | Lines | Rows | Only weekends |
|---|---|---|---|
| Big save (Arab homeland day 2305) | 336 | 0 | 0 |
| Boston day 1287 | 279 | 18 | 2 |
| Singapore day 292 | 203 | 5 | 0 |
| Korea day 1737 | 161 | 2 | 0 |
| New York day 511 | 93 | 4 | 0 |
| Shanghai day 8 | 87 | 0 | 0 |
| Poland day 15922 | 70 | 0 | 0 |
| Typical save | 50 | 0 | 0 |
| Sao Paulo day 925 | 30 | 5 | 0 |

**Many are small cuts.** Of Boston's 18, 12 lost about 5% or less, such as 15 min now 15:30. The text is true for them and the line's panel
says the same, so they are listed. Leaving small ones out would need a second rule with an invented limit.

## Not asked for (out of the build until she says yes)
- **Should a click on a line lowered only on weekends also open its timetable window?** The line's panel has no weekend
  numbers, so after the click she would see nothing wrong there. Recommended: yes. Crowding rows already open their window the same
  way. Without it the hover "Weekends" is the only hint.
- **Should the hover give the figures, as "High: 8 min, was 6 min"?** It would tell a small cut from a big one without a
  click. It is a second text to translate. Recommended: later.

## Cost
- Per frame: nothing. The list is worked out when the world, the period, the hour or the day's counts change, as now.
- Per edit: for each line one look at whether `was` is there, and only for lines that have it a pass over at most 10
  numbers. Several hundred lines are already walked in that loop. No worker question, no loop over stops or pairs, no cache skipped.
- List shut: only the count is drawn. Open: one more list row per listed line (18 on Boston).
- Derived state: none.

## Strings
| Key | Where | Old -> new |
|---|---|---|
| `troubleList.below` | issues list row | new: "{name} running less often than set" |
| `schedule.weekends` | hover of a row lowered only on weekends | reused: "Weekends" |

The builder writes English and its `context.json` note (name: a line's name; it runs fewer trains than its timetable was set
to because the track is full). The other 15 languages come from the release sweep (`docs/localization.md`), never by hand.
**This has to land before that sweep runs, or the row shows in English in 0.6.**

## Tests and done
Extend `app/src/ui/troubleList.test.ts` (passes on master, run 12-31); its `world` helper gets lines. It must show:
- a running line with an old weekday number has one row, also with no counts for the day yet; the same line without one has none;
- a broken line, a line with no stations and a blueprint line, each with an old number, don't get this row;
- old numbers only on weekends give the "Weekends" hover; a lost percent alone gives no row;
- the order: crowded line, this row, line with no stations.

Commands, all allowed for a Claude worker:
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/ts-test.mjs trainworld/app/src/ui/troubleList.test.ts`
- `node trainworld/checks/gates.mjs --change feature`
- One screenshot with `checks/play.mjs` on `artifacts/trainworld/held-saves/saves/trainsworld-sao-paulo-day-925.save`, list
  open: R2, R3, R4, R5 and Red Line Rush, long names wrapped. In the same run click one and see its panel's "Was" or clock button.
  If the rows differ from those five, report which; if there are none in 2 runs, stop and report. Not run on master: it has no such rows.

Budget row: UI. No benchmarks, no save checks, no Rust tests.

## Production files
- `trainworld/app/src/ui/TroubleList.tsx#itemsOf#Item`
- `trainworld/app/src/ui/troubleList.test.ts#world`
- `trainworld/app/src/ui/style-screens.css`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-panels.md`

Shared with open trees: `en.json` and `context.json` (r0522, stack104, stack105, stack126, stack151, t5900, t8590, t8591);
`docs/ui-panels.md` (r0522, stack104, stack105, t5900, t8590). No open tree changes `TroubleList.tsx`.

## Estimate and builder
20 to 30 min to build, then the landing. Nearest: T-8311 in the same file, 27 lines added. Builder: Claude Sonnet, since Gemini
can't run `play.mjs`. This closes T-8484.

For the orchestrator when it lands: DECISIONS.md:291 still says a line at the track's limit has "no alert". That stays
true for a line that is only at its limit; add that one lowered below what it was set to has a row in the issues list (Anita 12-31).

VERDICT: simplest
