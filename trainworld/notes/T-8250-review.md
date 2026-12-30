Read only, nothing run. Paths are under `.tw-trees/t8250/trainworld`. The model (a mark on each stop, one name list outside undo) is the simplest that works.

**Faults**

1. **An end loses its name on the second redraw after a cut.** `sim/src/track/bus.rs:1044-1049`
   - Cutting a route back to a placed stop gives the end that stop's mark. The hidden stop stays in `hand` and gets a new mark.
   - `bus_stop_marks` (`wasm/bus.rs:548`) never reports that new mark, because the end covers it, so it never gets a name.
   - On the next redraw, even of the far end only, `cut` matches the hidden stop again (under 50 m, mark not 0). The end takes the empty mark and its real name is dropped.
   - The player shortens a line to "Argyle St", later drags the other end, and "Argyle St" goes blank and is named again. The new name can differ if the setting changed or the first name came from an old save.
   - The new test makes this cut once and never redraws after it (`loop_tests.rs`, `redraw(3000.0, 100.0)`).
   - Fix: take a placed stop's mark only if it was not already hidden under the old end. Add the second redraw to the test.

2. **A name the player typed gets stored as the automatic name.** `app/src/map/busNames.ts:40`, used at `:47` and `:55`
   - `known()` returns the typed name first, and `shared` copies it into stops within 50 m.
   - A typed name also covers every bus stop of its place (`game/stops.ts:122-128`). So where two lines stop at one place, each stop reads "Home" from the other and stores it.
   - This hits old saves on first opening, and any new stop placed beside a named one.
   - When the player clears "Home", the stop still says "Home". The plan says clearing brings back the stop's own name.
   - Stop ids are positions in the line (`bus.rs:160`), so a lookup that finishes after another edit can also read a neighbor's typed name here.
   - Fix: `shared` reads only `p.name` and `answers`. Typed names may stay in `far`.

3. **A second save can differ from the first.** `sim/src/track/bus.rs:352-354`, `save/blocks/mid.rs:310-319`
   - Take a Manual loop with a named half-way stop and switch it to Auto or a spacing. `marks[2]` stays set, so `LNB1` writes slot 2.
   - On load `hand` is None, so `assign_marks` gives only two marks and `read_lnb1` drops the name. The next save lacks it.
   - The player sees little: back on Manual after a reload, the half-way stop may get another name. It does break the same-bytes rule.
   - Fix: write slot 2 only when `hand` is set and the route is closed, the test `assign_marks` uses.

4. **Naming an old save can freeze the page, one line at a time.** `app/src/map/busNames.ts:78-85`
   - The idle wait is per line. Inside `fill`, once the place lists are loaded, every `await` is a microtask, so a whole line runs without a frame.
   - Each stop filters every zone in the world twice (`placeList.ts:137`, `:219`) and scans the nearby place lists twice. A line can have 1,000 placed stops.
   - My estimate, not measured: 1-3 ms a stop, so 0.1-0.3 s for a 100-stop line and several seconds in all for 3,000 stops.
   - The player gets hitches while panning or making the first edits after a big save opens.
   - Fix: wait for idle every few stops.

5. **A brief network failure gives a permanent wrong name.** `app/src/map/streetNames.ts:74`, `app/src/map/stationNames.ts:310`
   - A 429 or 5xx tile answer is read as an empty tile and kept in the cache. A failed fetch becomes "no streets".
   - With the place list already loaded, the stop is then stored for good as a neighborhood, though Cross street is picked.
   - Failed place lists correctly write nothing. `busRoads.ts:171-172` already treats only 404 and 204 as empty.
   - Fix: do the same here, reject on anything else, and let the rejection leave the stop unnamed.

**Landing order with T-7193 (not counted)**
- Both trees come to save level 132 (59 + 73 files). T-7193 hard-codes `LOCALS_OUT_LEVEL = 132`.
- If T-8250 lands first, T-7193 must change it to 133, or level-132 saves skip its one-time sort of stops at passing stations.
- If T-7193 lands first, nothing changes here. It adds no block, so `BLOCKS` stays at 80.

**Your other questions**
- **Old saves:** they load without `LNB1`, and marks are assigned anyway. PASS.
- **New save in an older build:** the level file makes it refuse to open. Shared and downloaded games use the same bytes. PASS.
- **Undo, redo, late names:** names are outside undo and written only where empty. A stop deleted or undone first keeps its name for redo. PASS.
- **Two directions, one crossing, copies:** stops within 50 m share a name. Copies share a mark until a reload, then hold equal names. PASS apart from fault 2.
- **3,000 unnamed stops in a save:** no street tiles are fetched, only one place list per nearby zone. New stops read at most 4 tiles each, one stop at a time, with 12 kept. Names go in batches of 500. Opening itself doesn't wait.
- **Offline:** with no place list, the stop keeps "End" or "Bus stop near X" and isn't asked again until the next opening. It then gets a neighborhood name, never a cross street, as planned.
- **Strict place lists:** one missing or failed list for any zone within 6 km blocks the name, even when the street was found (`placeList.ts:61`). I didn't check whether every zone has a list.
- **Typed names overwritten:** never. They live in `LBK1` and win on display.
- **Languages and right to left:** names follow the existing language setting through the shared `nameOf`. No text direction code changed. PASS.
- **Work on every edit:** a loop over lines with a WeakSet check. Only changed lines' stops are read. PASS.
- **Clock worker's message table:** `busStopNames` is classed, goes ahead like `stationName`, is ignored for another game, and the check covers it. PASS.

**Typecheck**
- It fails until the tree's WASM is built. `app/src/wasm/track` has no typings for `bus_stop_marks`, `bus_stop_name`, `bus_mark_count` or `name_bus_stops`, used in `clock.worker.ts:1013`, `clockDemand.ts:652` and `:668`, and `clockNames.ts:11`. Run `agent_cargo.py wasm` first.
- After that I found no type error, unused import or Rust borrow problem by reading.

VERDICT: FIX 5
