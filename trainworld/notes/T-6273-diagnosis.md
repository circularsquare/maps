# T-6273 diagnosis: why stop edits show up slower than 9b8f226c (2026-12-12, read only)

Code, ledger and git only; nothing built or run. NYC ledger rows, ms (one run each except the baseline):

| action | 9b8f226c 12-06 | 6148bc6a+T-5853 12-09 | t6261 12-12 | master f95668205 |
|---|---|---|---|---|
| stop reorder: shows / built | 95 / 175 | 99 / 171 | 1589 / 1589 | 1703 / 1703 |
| stops: order changed, network (orderStops) | 849 | 671-717 | 892 | 1486 |
| stop click removed: shows / line path | 28 / 431 | - / 318 | 185 / 874 | 192 / 991 |
| group panel: drop an end stop, network | 705 | 419-472 | 1059 | 1212 |
| groups: name, rows | 62 | 65 | 173 | 140 |

Window: 6148bc6a..b51ff13c (12-09 13:34 to 12-12 06:56). "delete a line" did not move (229 -> 259). Path: edit_bench.mjs:599-607 -> `world.ts#edit({op:'setStops'})` (stops i, i+1 swapped mid-line, biggest line) ->
`clock.worker.ts#handleEdit` -> `clockEdits.ts:435` -> `lines.rs#set_stops` (`edited_stops`, `autofill`) ->
`platforms.rs#commit_line_in` -> state with net -> worker line build (`networkLines.ts`: `lineBands` + corridors, then
`ribbonSlots`) -> page `setNetwork` -> draw = "built"; world.ts:244 then sends `finalizeLineCrossovers`.

## Cause 1, the reorder's 10x: the bench now times a different edit (high confidence)

- 640b4bda0 (T-5684, 12-09 20:26, just after the last fast run) removed `straighten` from `edited_stops`. At 9b8f226c a
  setStops swap on a line not ordered by hand went back to the straight order: close to no change, 175 ms. Now the
  order is kept, so the line runs A, C, B, D with two partway reversals (and the turnback crossovers or offer those
  need): the same edit as the panel's `orderStops`, which never straightened.
- Numbers agree: reorder now (1.6-1.7 s) sits with orderStops (0.9-1.5 s); at 12-09 setStops was 171 ms and orderStops
  671 ms on one build. Master's run also has no undo row after the reorder; a crossover offer box would explain
  Ctrl+Z not landing (not checked).
- Reorder shows = built and stop click shows 28 -> 185-192: 39db0abfd (T-6075, 12-10) turned `LINE_PATH_AHEAD` off
  (`clockWord.ts#pathWord` sends no line ahead). Intended.
- "Within 10% of 175 ms" needs straightening back. Fair comparison: orderStops, 617-1231 ms over 12-06..12-09.

## Cause 2, every line-moving network is dearer since 12-10 (medium: code plus T-6261's laps, not timed on a stop click)

Stop click line path +450-560 ms, group panel +230-500, orderStops +400-800. A removed stop is not priced yet slowed as
much as an added one, so the cost is the shared step: the worker's line build after an edit that moves a line.
- `ribbonSlots` (631342e6e T-6077 12-10; sole source after 3d2672b9e T-6078 12-10), ribbonSlots.ts: :97 a line whose
  strokes differ in anything, `stretch` included, is `moved`; :110-111 every edge of its old and new strokes goes into
  `dirty`; :116-131 walk out to every track linked beside those "however many tracks away"; :131/:139 every line on
  any of them gets a full `lineSlots`. A stop added or dropped renumbers `stretch` on every later stroke
  (networkLines.ts:1094-1095), and a ribbon's identity holds each member's stretches (`ribOf`, :226-227). So one stop
  click on the big Manhattan line re-derives nearly every line along its route. T-6261 timed this lap
  (`n.lines.slots`) at 182-823 ms on a station removal.
- Corridors: `steadyBeside` (ca6ab7895 T-6079) gets the moved lines' whole paths (lineBands.ts:800-801), 100-210 ms in
  T-6261, dearer with packing (502b49acc T-6181; on in dev, which edit_bench times, lineBands.ts:25). 58412bf43 fixed
  only `besideSamples`: hence t6261 100-600 ms under master here.
- Groups rows (2x) are a panel frame, not the network: not explained by this; separate, low priority.

## Fix shapes

1. Task and bench (10 min, orchestrator): retarget T-6273's reorder goal on orderStops' history, or re-baseline
   `reorder` on master. No game change.
2. Slots, store once (90-120 min, Opus): a ribbon is its members in order, stretches out of its identity (Traffic reads
   each line's own stroke stretch); dirty only edges whose stroke geometry (e, w0, w1, rev) changed. A renumber then
   relabels one line, and a stop click redoes only lines beside the changed stretch. Files: app/src/map/ribbonSlots.ts
   #ribbonSlots, #context (ribOf, valAt), #tableOf; app/src/map/networkLines.ts#planOf; the Traffic `SlotTable` reader.
3. Corridors (30 min, Sonnet): T-6261 plan 2's cut, `steadyBeside` without `delta.moved.edges` (lineBands.ts#bands).

First, one `edit_bench --only stop,order,reorder --steps` on master to read `n.lines.slots` and `b.corridors`. Bisect
only if it disagrees (3 builds): ca6ab7895^ (before corridors and slots), 3d2672b9e, 502b49acc.
