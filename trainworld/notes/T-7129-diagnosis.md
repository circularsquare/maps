# T-7129 diagnosis: what grows with game time (d7129, 2026-12-19, read-only)

Scripts and outputs: `artifacts/trainworld/scratch/d7129/` (`sizes.py` save stores, `probe.mjs` ledger costs with the
app's own `foldLedger` and `diffValue`, Discord and inbox dumps).

## What the player said

Discord #general, 12-19, one player: "i accidentally let my game run in the background for 5 in game years", then
"lagging really badly", "and yes it made a 440 billion profit", "at the end it's all in vain cuz it's so frustratingly
broken i had to create a new save file", and to "whys it lagging?": "potato ass laptop probably". No save, no
diagnostics, no inbox thread. Nothing says which part lags (clock, edits, panning or saving). The same player on 12-14
had a Netherlands network of 271 lines and 3,470 stations that was already "extremely laggy" and took "like 10
minures just to load". 5 game years is about 7 wall hours at the slider's top speed (100x) and 45 at the third button.

## What grows with game days

| Store | Where | Growth per game year | Worst reader, how often |
|---|---|---|---|
| Each region's day ledger | `regions` in `workers/clockMoney.ts` (saved `regions`) | 365 entries a region until it spans 90 weeks (about 630 days), then folded (T-3757) to 120 days + 12 a year | `moneyState` copies every entry (`keptCopy`) and `moneyPost` diffs every entry: every game hour and every state post (each edit); the save writes all of it each autosave (60 s wall) and crash copy |
| Network day ledger | `cs.ledger` | the same, one list | the same readers; small beside the regions |
| Daily fold | `foldLedger` on each new day | from about 630 days on, every game day | the fold removes a day from the middle of each list, so `diffValue` (index by index, drop only at the start) resends all ~120 kept days of every region: one big patch a game day |
| Hour ledgers | network and each region | capped at 48 | per hour; not growing |
| Line days | `lineDays` | capped at 31 a line | per hour; not growing |
| Holiday calendars | `holidayCalendar.ts` per country | one small table a year | per lookup; trivial |
| Stars, goals, achievements | `cs.stars`, `cs.goals`, `cs.achievements` | fixed by regions and kinds | per state |

Checked and not growing with time: undo history and eras/shifts (grow with edits; eras pruned at edits), the boarding
account (one day, from service and riders), trip memo and boarding hour caches (old hours removed), `hourShape`,
`faresKept`, `sentHours`, the row log (64), trouble list, station sounds, frame rings. Train and transfer times reach
the GPU relative to the hour (float32 under 3600 s), so no precision loss over years. The save body (track) holds no
time series; the header's growth is the ledgers.

## Measured (her Asia save's shape, 243 regions; Node on this desktop; a slow laptop maybe 2-4x)

| Game age | Entries a region | Hour post | New-day post (patch) | Regions in the save (json / gz), write |
|---|---|---|---|---|
| day 634 as saved (regions from day 381) | 157 | 31 ms | 33 ms (45 kB) | 4.7 MB / 0.59 MB, 168 ms |
| 1 year | 413 | 118 ms | 96 ms (46 kB) | 11.9 MB / 1.13 MB, 510 ms |
| just before the fold (90 weeks) | 677 | (folds within the run) | | |
| 2 years | 190 | 69 ms | 435 ms (3.2 MB) | 5.4 MB / 0.70 MB, 261 ms |
| 5 years | 226 | 65 ms | 353 ms (3.2 MB) | 6.6 MB / 0.92 MB, 263 ms |
| 10 years | 286 | 74 ms | 345 ms (3.2 MB) | 8.5 MB / 1.23 MB, 342 ms |

Shape: cost climbs for the first 1.7 years, falls at the fold, then grows by 12 entries a region a year. After the
fold every game day adds a 3.2 MB patch (structured clone, then applied on the page).

## Could it make a 5-year game slower? (estimates)

- Many-region save (243 regions) at 100x: the hour post is 65 ms every 0.6 wall s (about 11% of the clock worker),
  the new day 350 ms every 14 s (about 2.5%), plus about 65 ms on each edit's state post. Worse at year 1 than at
  year 5. Noticeable on a slow laptop, not a freeze.
- This player: the Netherlands has about 18 zones, so about a twelfth of the above: about 5 ms an hour, 30 ms a day,
  0.5 MB in the save. Not what made their game lag. Their lag is most likely the network itself on a weak laptop, as
  on 12-14, not its age; without their save or diagnostics nothing in the code points at game time.

## Fix I would plan (one task, app only)

Rule: anything read every hour or every state reads only what changed since the last read; a kept history changes
only at its ends.

1. Post the ledgers as their changed tail (today, this hour, and a day folded) keyed by day, not as whole lists the
   post copies and diffs every hour: cost by regions, not by regions x days.
2. Keep the folded months and the kept days as two lists, so a fold drops the start of one and changes the end of
   the other (no middle removal, no 3.2 MB daily patch).
3. Fold days older than 120 into weeks at once (the chart's week columns), months past 90 weeks: a region then
   never holds more than about 200 entries + 12 a year, removing the year-1 peak (and half the save at year 1).
