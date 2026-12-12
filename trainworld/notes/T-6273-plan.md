# T-6273 plan: a stop click rebuilds only the lines it moved

Written 12-12 against master f95668205, from notes/T-6273-diagnosis.md and the code. Read only; nothing built or run.
Paths are under `trainworld/app/src/` unless they start with `trainworld/`.

## The cost, in the code
- `ribbonSlots` (map/ribbonSlots.ts) keeps each line's strokes and slots between builds. `sameStrokes` (:84-85) compares
  `stretch` too, so a stop added or dropped on line X, which renumbers the stretch of every later stroke
  (map/networkLines.ts#planOf :1094-1095), makes X `moved` (:97).
- Every edge of every old and new stroke of a moved line goes into `dirty` (:101-111), the walk spreads that to every track
  linked beside them (:116-131), and every line on any of them gets a full `lineSlots` (:131, :138-139).
- Ribbons are interned by members and their stretch numbers (`ribOf`, :226-236), so the renumber also gives every ribbon
  X is in a new id: every line beside X really would get a different Traffic section. The stretch number is part of the
  identity, so the walk is not over-cautious; the identity is wrong.

## Simplest model and invariant
- **Invariant: a line's slots, and every ribbon's identity, depend only on its strokes' geometry (piece, window, way) and
  on which stretch each stroke is in, named by the stop it starts from; never on the stretch's number.** The number is
  only written into the Traffic table, read from the lines' current strokes when the table is built.
- **The stretch key** (new `SlotStroke.key`, set in `planOf`): for plan stretch s (as `planOf` already works it out,
  both spines in plan order), the node of `l.stops[s]` together with how many times that node came earlier in
  `l.stops` (a line through one station twice keeps two keys); -1 where the stroke is faded (stretch -1) or draws
  nothing. Node ids are the sim's stable ids (network.ts:255 maps them to slots), so a stop added or dropped changes the
  key only of the strokes in the stretch it splits or joins.
- **In `ribbonSlots`:**
  - Ribbons, `cov` and `valAt`'s ribbon of one line hold keys where they hold stretches now.
  - A line is redone when its strokes differ by (piece, window, way, key). Only the edges of strokes in its old list and
    not its new, or the other way, compared as a multiset by value (stroke order may shift), go into `dirty`. The line
    itself still gets one full `lineSlots`; the walk then only reaches lines beside the changed stretch.
  - Every line's kept strokes are updated each call, redone or not, so a later call compares against what is current.
  - `tableOf` writes each ribbon member's stretch numbers by looking each key up in that line's current strokes (a key
    no current stroke has, in a ribbon no line reads any more, is written as -1). It runs when any line's slots changed,
    as now, or when any line's stretch numbers changed (strokes differ by value at all), so the table stays the same
    object otherwise (clockPost.ts:221-225 sends it by reference).
- **Effect on a stop click on the Manhattan trunk line:** its strokes outside the split stretch are relabelled, not moved;
  their ribbons keep their ids; lines beside them keep their slots (the same objects, so networkLines.ts:1202 keeps their
  built strokes). The table is rebuilt once with new numbers; trafficBands.ts:175-187 sees those ribbons' contents changed
  (`sameRib`) and recomputes the Traffic shifts of the lines reading them, a per-segment pass it already does whenever
  riders change.
- **Why nothing simpler works:**
  - Ribbons by members alone (the diagnosis's first idea): at a stop of line Y between the same lines, the two sides
    would be one ribbon, and the Traffic view could not tell Y's width before the stop from after it. Traffic needs every
    member's stretch at every place, not only the asking line's.
  - Keeping stretch numbers in ribbons and renaming ribbon ids after a renumber is repairing derived state.
  - Moving the keys into Traffic (widths by key) would give Strokes and the sim's rider widths a second numbering;
    translating in `tableOf` keeps the table's format, so trafficBands.ts and bandConstants.ts don't change.
- Wrong or unstable keys cost only speed; distinct stretches with one key would draw wrong widths, hence the count.

## Step 1: stop rule on the timing split
A Sonnet builder is running `edit_bench --only stop,order,reorder --steps` on master (label t6273steps, rows in
`trainworld/notes/edit-ledger.jsonl`). Read its rows first. **If `n.lines.slots` is not the largest lap of the stop
click's and the group panel's line build in that run** (against `b.corridors` and the rest of the same row), stop
before coding and report the laps: the gap is then mostly T-6261's corridors cut. If the rows aren't there yet, ask the
orchestrator; don't run the bench.

## Changes
- **map/ribbonSlots.ts**
  - `SlotStroke`: `key` added; its doc says what names it.
  - `sameStrokes`: compares key, not stretch (the shape test). Table freshness uses a full by-value compare.
  - `ribbonSlots`: the stroke-multiset diff for `dirty`; cov updated whole per redone line (cheap) without dirtying every
    edge; kept strokes refreshed for every line; the table trigger above.
  - `coverOne`: stores (w0, w1, key).
  - `context`: `covers` collects keys; `ribOf` interns by keys (unchanged code, new values); `valAt`'s one-line ribbon
    takes the stroke's key (its parameter renamed).
  - `lineSlots`: passes `s.key` to `valAt`.
  - `tableOf`: takes the lines' strokes and writes numbers for keys.
  - `lineText` (the `?patch=check` compare) stays on keys: both states it compares are keyed.
- **map/networkLines.ts**
  - `planOf`: sets `key` on each stroke (both branches; per line one small map of node to count, linear in its stops).
  - `NO_STROKE`: key -1.
- **map/ribbonSlots.test.ts**
  - `strokesOf`: key = k, as stretch (so every existing shape tests the same thing).
  - New shape at the end (copy section 3's two-pass pattern at :263-268, `{ ...read, changed: new Set() }`, check on):
    a trunk of three pieces with lines 1 and 2 side by side, and line 3 beside line 2 on a branch piece apart from them.
    1. Pass 2 renumbers line 1's stretches (every stretch +1, keys the same): lines 1, 2 and 3 keep their `LineSlots`
       objects (===), the check reports nothing, and the table's members for line 1 read the new numbers
       (`readSlotTable`).
    2. Pass 3 gives one of line 1's strokes a new key (a stop added on piece 3): line 3 keeps its object; line 2 is redone;
       check clean.

## Readers, from a search (owner: ribbonSlots.ts, except the stroke values, owned by `planOf`)
- **`SlotStroke` and its stretch:** ribbonSlots.ts:26, :84-85, :101-111, :157-164, :305-307, :370;
  networkLines.ts:867, :1089-1108, :1110-1112; drawing reads `stretch` only, unchanged: networkLines.ts:1132, :1133,
  :1186; ribbonSlots.test.ts:43.
- **`SlotState.cov` (stretch becomes key):** ribbonSlots.ts:64, :106-107, :131, :157-164, :238-243 (`covers`), :363
  (`lineSlots` reads only the windows).
- **`SlotState.ribs` / `ribId` (stretches become keys):** ribbonSlots.ts:66-68, :93-94, :150 and :171-175 (`lineText`),
  :178-204 (`tableOf`), :226-236 (`ribOf`), :307 (`valAt`), :335-343 (`sameLines`, skips stretches, unchanged);
  ribbonSlots.test.ts:70-74 (`membersOf`, ids only), :91-96 (`trafficShift`: reads stretches from `st.ribs`; equal to keys
  in every existing shape, and the new shape reads the table instead), :120.
- **The Traffic table (format unchanged, numbers as now):** bandConstants.ts:90-106 (`readSlotTable`); trafficBands.ts:56-59
  (`parse`), :77-83 (`ribNums`), :117-131 (`placesOf`), :175-199 (`sameRib`, dirty lines); ribbonSlots.ts:207-221
  (`sameSlotTable`); clockPost.ts:221-225 (by reference), :387-388 (check); networkLines.ts:1300; network.ts:403.
- **`SlotState` holders:** network.ts:96-97, :136; networkLines.ts:863.
- 33 sites in 8 files; 4 files change.

## Deletes
- `cover`'s dirtying of every stroke edge of a moved line (ribbonSlots.ts:101-111), replaced by the stroke diff.
- The stretch number as part of ribbon identity (`ribOf` keys, `cov` triples).

## What the player will see
Nothing but speed. A stop click, a stop dragged in the stop list and an end stop dropped in the group panel show up
sooner on a big save, because the lines beside the edited line's route are no longer worked out again. Line and Traffic
view drawings are the same as before, numbers included. No new text, no changelog item beyond a speed line if the
orchestrator's edit_bench shows one.

## Edit time
- Adds per call: one key per stroke in `planOf` (linear in stops), a stroke multiset diff per changed line (linear in
  its strokes), a key-to-number map per line when the table is built (linear in strokes). No whole-world scan inside a
  loop over stops, pairs or lines; no cache skipped.
- Removes: on a stop click, the walk from every edge of the edited line, and the `lineSlots` of every line beside it.
- Traffic: lines reading a relabelled ribbon recompute their segment shifts on the main thread; this already happens
  after every edit once trips are calculated (widths change), so it adds no new wait in practice.

## Derived state
The table's stretch numbers are derived from keys plus the current strokes, rebuilt in `tableOf` only, whenever any
line's strokes differ by value. Nothing else is kept in sync.

## Production files
- `trainworld/app/src/map/ribbonSlots.ts#SlotStroke#sameStrokes#ribbonSlots#coverOne#tableOf#context#lineSlots`
- `trainworld/app/src/map/networkLines.ts#planOf#NO_STROKE`
- `trainworld/app/src/map/ribbonSlots.test.ts#strokesOf` (plus the new shape block at the end)
- Read only: map/trafficBands.ts, map/bandConstants.ts, workers/clockPost.ts, map/lineBands.ts (`steadyBeside`,
  `bands`: T-6261's, untouched).
- Overlap: the t6261 tree changes corridors.ts and lineBands.ts, not these files.

## Done
- `npm run test:ts --prefix trainworld/app -- src/map/ribbonSlots.test.ts` (all shapes, the new one included).
- `npm run check --prefix trainworld/app`.
- One game run (`node trainworld/checks/play.mjs`, own Vite) on `T-007-real-nyc.save` with `?patch=check`: click a stop
  onto the busiest Manhattan line, then click it off, Traffic view on. Shows: no "T-6077 check" console error and no
  `corridor` mismatch from the clockPost check; lines beside the route drawn as before (one screenshot).
- `node trainworld/checks/gates.mjs --change refactor`.
- Budget row "Edit speed": the worker asks for one `edit_bench --only stop,order,reorder --steps` on NYC, new build only;
  the orchestrator's builder runs it. Compare `n.lines.slots` with the t6273steps master row.
- The reorder's 175 ms goal is not this task's to meet (the diagnosis's cause 1: T-5684 keeps hand order); the
  orchestrator retargets it on `orderStops`' history.

## Estimate and builder
- About 120 lines (ribbonSlots.ts about 50, planOf about 10, test about 60). T-6163 changed ribbonSlots.ts and its test
  (+98/-39) in 19 + 6 min of Opus; "Edit speed" agents' median is 41 min (`agent_tokens.py stats`).
- **About 40-50 min, Claude Opus** (app code; a quiet wrong key would draw wrong Traffic widths).

VERDICT: simplest
edit time ok
derived state: the Traffic table's stretch numbers, rebuilt from keys in `tableOf` only
visible: nothing but speed
gaps: step 1's stop rule reads t6273steps; steadyBeside stays with T-6261; the reorder goal needs retargeting by the orchestrator
