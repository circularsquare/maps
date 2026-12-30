# T-8358 plan: one table of blueprint prices, no kind left out

Read from master 031b352c6 on 12-29; nothing was run. Source: notes/code-health-2026-12-29-game.md, finding 1.

**A real fault that players see.** The Build tab's Cost breakdown leaves out four kinds of price that are in the total
above it. A planned ferry line with two ports and three boats reads "$44M" and opens to an empty list, with an empty "By
kind" under it. So since ferries came (11-03), and for bus stations since 11-21.

| Kind | What it is | Price | Shown today |
|---|---|---|---|
| 12 | planned ports | $10M each | nowhere |
| 13 | boats to buy | $8M, $15M or $50M each | nowhere |
| 14 | planned ferry routes, by length | free | nowhere |
| 17 | planned bus stations (BRT) | $2M each | nowhere |

`KindRows` goes through its own list of headings, and these have none, though `rowName` and `rowTip` have their words. The
parts above can't show them either: `blueprintParts` leaves out ports and bus stations (`isStation`). The total and
Construct's charge are right. docs/ui-building.md already promises ports, boats and ferry routes as kind rows and that parts
plus rows "add to the total", so this needs no yes from Anita.

**The rule afterwards:** every price row the simulation sends is shown under its kind's heading. A kind is one row of one
table: heading, words, hover noun, and whether it also stands in the list after the parts.

## Steps, all in Blueprint.tsx

1. `QUOTE_KINDS`, a map in the order shown: kind -> `{ heading, name, noun?, apart? }`. `name(r)` is `rowName`'s branch for
   it, `apart` replaces `NOT_TRACK`. Order: as today to Buses, then the new Bus stations, Ports, Boats, Ferry routes, then
   Tram cars, Cabins, BRT, Moved track. `apart` for 5, 10, 11, 13, 14, 15, 16, 19 as today, and for 12 and 17.
2. `quoteKind(k)` looks a kind up and throws on an unknown one, as `quoteSpec` does for track rows.
3. `KindRows({ items, apart })` groups the rows it was sent, looks each up with `quoteKind` and sorts by the table. A kind
   without a table row then fails at the first try instead of vanishing.
4. `rowTip` takes its noun from the table; its price branches stay. A second, small fault goes with it: tram cars' noun
   matches no choice in the message, so the hover reads "Base cost $2M per item". It becomes "car".
5. Kind 6 (terrain) is never sent, so it gets no row. Its message goes with `schedule.many` in the next message clean-up.

Deleted: `KINDS`, `NOUN`, `NOT_TRACK`, `rowName`, the list inside `KindRows`. No new file: `blueprintQuote.ts` would only
move code out of a 510-line file. Production lines: 510 -> about 500 (my estimate; the finding's -35 doesn't hold).

New headings: "Bus stations", "Ports", "Boats", "Ferry routes" (`blueprint.kindBusStations`, `kindPorts`, `kindBoats`,
`kindFerryRoutes`), each with its note in context.json. The rows' own words are there already. Translations follow later.

## What stays the same, and the checks

- Order, words, prices and hovers of the kinds shown today, but for step 4. The simulation isn't touched; `ferry_tests.rs`
  and `fleet_tests.rs` hold its rows. No expected result changes, no new test.
- Left: a waiting room on a planned port or bus station ($5M) shows only in By kind, since the simulation sends all
  stations' upgrades as one row. Rare; name it in the report.
- `npm run check --prefix trainworld/app`, `node trainworld/checks/i18n.mjs`, one game run: a ferry line with two new
  ports, breakdown and By kind open, one screenshot. The rows add up to the total.
- Docs: ui-building.md, the sentence on kind rows gains bus stations, tram cars and cabins.
- Changelog: `changelog.py add "fixed ports, boats, ferry routes and bus stations missing from the blueprint's cost breakdown" --area bug --fix`
- About 30 minutes. Astra. Waits for nothing: t8334 (quotes.ts, money.rs) doesn't touch this file, t7911c changes other
  parts of ui-building.md, and t3418b and t8343 also add messages to en.json and context.json (a plain merge).

## Production files

- `trainworld/app/src/ui/Blueprint.tsx`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-building.md`
