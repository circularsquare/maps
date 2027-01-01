# T-8624: read the driving times table without decoding it

App only, for 0.6 if it is done and clean by the afternoon of January 1. Starts from master with T-8615's landing 1 in it (`leastRt` is new there).

**Why.** `setMarketDrives` (`app/src/game/marketRule.ts`) turns market-drives.bin (about 12 MB, 4 bytes a pair, about 3 million pairs) into one object and one Map entry
a pair: 0.3 to 0.5 s in one piece, once, and about 80 MB held for as long as the page is open (T-8615's measurements). Phones run out of memory.

**What changes.** The file's own bytes are the table. A player sees the same figures, less memory, and no half second stop when the market rows load.
- Keep the bytes and, by place, where its zone's pairs start and how many there are (two typed arrays from `drivesHead`'s counts, and the place's index in the file).
- `driveOf(a, b)` finds the pair by a binary search in the list of the zone that comes first in the file, and works out `rt` and `rk` from the two bytes there, with the
  same rounding (`Math.fround(Math.exp(Math.fround(q / 64)))`; 256 possible values, so a small table of them once).
- Ferries (few): a Map by the pair's number in the file.
- `leastRt`: one pass over the bytes with plain numbers, as now, no objects.
- Callers keep `driveOf`, `setMarketDrives` and `leastDriveRatio` as they are.

**Read first, and stop if it isn't so:** each zone's pairs are sorted by the other zone's number and hold only later zones (`pipeline/market_drives.py` writes them,
`sim/src/intercity/drives.rs` `Drives::decode` reads them); no pair is in the file twice; a zone id without a place today is left out the same way. Look also at who else
decodes the file (`detoursIn`, workers): name them, change them only if they hold the same objects.

**Done when** every pair of the file gives the same `Drive` as the old code (one-off script in the scratch folder, old function against new over all pairs, the ferries, and
10,000 pairs not in the file), the memory after loading the typical save's page is lower by about the amount above (one `perf_bench` run, bytes only), and the longest task while
the rows load is counted before and after.

**Checks:** typecheck, gates, the ts-tests that name marketRule, `t1148-market-rule.mjs`, one game look (Trip panel for a pair with a ferry). No change to expected results.
No strings, no changelog item. Review: Opus (a wrong figure here would be quiet).

## After the plan check (Neon, 12-31; notes/T-8624-check.md)

- The order isn't promised by the pipeline: `write_table` appends in the rows' order, which happens to be sorted, and the sim sorts for itself (`sim/src/demand/intercity/drives.rs`).
  So the `leastRt` pass checks each zone's list as it goes (each number above the one before and above the zone's own) and sorts that zone's records, 4 bytes each, if it isn't.
  One test with an unsorted list.
- Nobody else holds decoded pairs: the workers and the sim read the bytes. `driveOf` runs in no per-frame loop; the most is about 35,000 calls once per place in `placeTable`.
