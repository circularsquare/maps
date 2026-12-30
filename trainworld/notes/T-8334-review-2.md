I found one fault: the rates mend covers its own scene but not every case. The second mend holds. I only read the code; I ran no tests and haven't reproduced this in a game.

## 1. The price can still flatten a bus line's rates

**Where:** `construct_batch` (`sim/src/track/wasm/links.rs:289-352`), before the trial's snapshot exists.

**How it happens:**
- When the blueprint has a station that a built crossover is in the way of, or anything `turned_past` finds, `construct_batch` sketches the whole act first (`sketch_act`, `links.rs:247-248`). It then takes it back with `unsketch_laid` (`links.rs:349`, `wasm/turns.rs:457-461`).
- That act includes the `Op::Line` for a running bus route with BRT lanes in the blueprint (`links.rs:487-496`).
- Both the sketch and its inverse go through `write_line_with_service`. Each rebuilds `line_tph` from rows (`net/edit.rs:599, 655-657`), so the per-slot rates are lost.
- `ahead.snap` is captured later, in `commit_with` (`world/history.rs:1437`), so it already holds the flattened rates. The early stop (`history.rs:1448`) puts those back, and so does `restore` on the later stops.

**What a player would do:** the two new test scenes together. A 3-row bus route has different midday and rush rates, another line is on 5 rows, and BRT lanes are planned. A planned station also reaches a built crossover. The blueprint price then changes the route's midday and afternoon rates, and the next save keeps them. This happens whether the price finishes or is called off after the sketch.

**Same cause, no cancel needed:** when Construct all would be refused, `apply_checked_core` takes the edit back with a bare `apply_raw(inv)` (`history.rs:1561`). It returns through the `?` at `history.rs:1442`, which skips the new branch.

Both paths are on master too, so the diff didn't add them. They are the same loss the mend was meant to stop.

**Simpler fix:** have the inverse carry the exact rates. `Op::RestoreLine` would hold the line's old `line_tph` slots, and `apply_raw` would write them after `put_line_with_service`. That covers `roll_back`, `unsketch`, plans taken back and refusals, and the line at `history.rs:1448` can go. Add a cut test with both scenes in one network, and one refused price.

## 2. Price asked again too early: mended
- `applied` arrives before the early or patched answer and sets the hold. The skipped price then waits, even if its callback runs late, and the new version asks by itself.
- Refusals, no-ops and saves still get their one retry. Service edits and renames send their state before their answer, so they don't ask early either.

## Does the early stop change anything else?
I found nothing else changed by writing the line twice:
- **Not touched before the services run:** phases, spans, weekend rates, kept lists and end stands. Auto-space and end stands are cleared only when a line is deleted, which Construct never does.
- **Own hours, rows, weekend settings, one-way and loop kind:** these are in `LineData` and come back with it. The undo path skips autofill.
- **`line_x.tph`:** this can differ afterwards, but `line_data` rebuilds it, and neither the save nor the undo comparison reads it.
- **Table length:** the snapshot can't come back too short, because a Construct price adds no lines.

## Tests
- **Cuts:** the new scenes stop at every look until the price finishes.
- **What they compare:** the whole save, a week of timetables by bits, weekend rates, phases, spans, money and undo, against an unquoted twin.
- **Would they have failed before?** The bus scene would, at the stop right after the trial edit. The rail scene would probably have passed, since its line's service settings don't change. The retry test covers the early-answer order, but only in the `PriceRetry` class, not through `ClockClient` and `quotes.ts`.
- **Undo is weaker than it looks:** the bus scene sets its rates by hand after the last edit. If that edit moved the route's rates, undo settles again instead of putting exact rates back. The direct rate comparison still catches the loss.
- **Gap:** no scene has both a planned BRT route and a sketched act, which is why fault 1 gets through.

I found no new fault added by the mend.

VERDICT: FIX 1
