I couldn't save the plan file: the Write tool is turned off for this session. The full plan is below so the orchestrator can save it as `notes/T-5647-plan.md`. It's written against master 5ccd23b4e. Nothing was run. The player's report (1796042211) is one line with no screenshot anywhere on disk, so step 0 checks the cause before any code changes.

# T-5647 plan: bus and ferry lines carried by the rail drawing's own map

## Context
- **How a bus or ferry line is drawn now** (`app/src/diagram/thin.ts:146-208`):
  - Its route goes through the carry's lattice (`carryMap`, `sheetLines.ts:1192`).
  - Each stop at a station is moved onto that station's pill (`:187-195`).
  - Every other stop keeps its own carried place (`:189`). The moves are blended between stops (`:196-208`).
- **Rail lines are drawn at the layout's own places** (`layout.x`, `layout.pieces`), not through the carry.
- **The carry only roughly meets each station:**
  - A station's weight is 1 (`sheetLines.ts:223`) against land links of 5 (`:63`). It is raised only for a station drawn off its own land (`:259-263`).
  - So a station's ground place, carried, lands near its drawn place but not on it.
  - Rivers have the same problem and fix it themselves (`riverRoute.ts:462-483`). Their comment says the carried map places a narrow river "only roughly".
- **Result:** a bus meets the rail drawing only at stations it stops at. Everywhere else it sits on the carried map, a pitch or more off the rail it runs beside or crosses. A bus with no stop at a station is off along its whole length.

## 1. Simplest model and invariant
**Invariant:** bus and ferry lines are carried by a map that agrees with the rail drawing.
- Every station's ground place goes to its drawn place.
- Every point of a hop's ground track goes to the drawn hop at the same share of its length.
- Both hold within 0.05 pitch.
- More than 1.5 km (`RAIL_FIX_M`) from every rail sample, the map is the carry unchanged.

**The model, `railMap`:** the carry plus the rail drawing's differences from it, measured along each hop and at each station.
- A place moves by those differences, weighted 1/(d²+1) − 1/R², fading to nothing at R. This is the kernel rivers already use (`riverRoute.ts:475-481`).
- It is built once per layout from what that layout already stores, and cached per `Carry` the way `carryFits` is (`sheetLines.ts:1202-1207`).
- Nothing is repaired after edits: a new layout brings a new `Carry`.

**Why nothing simpler works:**
- **Meeting stations hard inside the carry** (raise `ws` at `sheetLines.ts:223`) kinks the water and borders around every station. It still misses a hop's bend between stations. It also edits the frozen schematic water (`handoff.md:247`, an outside contributor).
- **Anchoring each bus to every station it passes** fixes stations but not a bus beside a bent hop. It is a repair inside each line, where `railMap` is one rule every thin line gets.
- **Laying buses out with the rail** (`mergeBuses`, "Redraw with buses") breaks her rule that buses never move the rail layout (`docs/ui-diagram.md:108-110`).

**On the edge:** hops are sampled along each piece's centre line, as rivers do. Where `besideShifts` moves a piece aside (`draw.ts:208`, `:330-334`), a bus beside it can still be up to a bundle width off. Leave it unless the step 7 screenshot shows it.

## 2. Steps
0. **Confirm the cause** (script in the scratchpad, not `checks/`):
   - Copy `t3358-river-banks.mjs:13-20` and `:41-49`: `openSave('nyc')`, `rubberSheet`, `sheetLayout(g, sheet, [], false, null)`.
   - Print, in pitches, how far each station's carried place lands from its drawn place: median, 90th percentile, max.
   - Also print, in metres, how far `s.ground(g).frame` is from the graph's stored frame.
   - **Stop rule:** if the 90th percentile is under 0.3 pitch, stop, report both numbers and ask for the reporter's screenshot.
1. **`app/src/diagram/layout.ts`, new `drawnHops(layout, n, k)`** beside `Piece` (`:155`). It returns each hop as drawn, in pitches, keyed `min*n+max`. The body is `riverRoute.ts:413-419` as it stands.
2. **`app/src/diagram/sheetLines.ts`:** add `export` to `hopPts` (`:88`). This is the only edit to a water file.
3. **`app/src/diagram/thin.ts`, new exported `railMap(lines, real): CarryMap`**, cached in a `WeakMap<Carry, CarryMap>`:
   - `base = carryMap(lines.carry)`.
   - **Samples:**
     - Each station: real place → `layout.x/k − base.at(...)`.
     - Each edge: `hopPts(real, e)` against `drawnHops`, at shares j/m. m = clamp(ceil(length / 100 m), 1, 64).
   - **Storage:** Float32Arrays on a grid of 1.5 km cells.
   - **`at(x, y)`** = `base.at(x, y)` + Σ w·r / (1/R² + Σ w), over the 3×3 cells around the point.
   - Rewrite the header comment (`:1-4`). The pill anchors (`:184-208`) stay.
4. **`app/src/workers/diagram.worker.ts:120`:** `thinLines(m.lines, railMap(s.sheet.lines, s.sheet.real), ...)`. Drop `carryMap` from the import at `:23`; `:120` was its only use there.
5. **`docs/ui-diagram.md`, "Buses and ferries", first bullet (`:112-119`):** the rule and its numbers (100 m, 64 samples, 1.5 km).
6. **Changelog** (`tools/changelog.py add`, schematic, `--fix`): "Bus and ferry lines in the schematic line up with the rail lines they run along or cross."
7. **Check:**
   - Rerun step 0 through `railMap`: every station and every hop's middle within 0.05 pitch, with the before and after 90th percentiles.
   - One `play.mjs` run: a new New York game, a 3-station rail line up an avenue, a bus drawn along it (`t3084-bus-edit.mjs:15-38`) stopping at the middle station, and one bus crossing it. Take one schematic screenshot into `artifacts/trainworld/t5647/`.

## 3. Readers, from a search
- **`carryMap`** (owner `sheetLines.ts:1192`, unchanged): `sheetLines.ts:801`, `diagram.worker.ts:120` (replaced), `checks/t2580-sheet-water.mjs:98`. New reader: `railMap`.
- **`CarryMap` type** (owner `sheetThin.ts:407`): `thin.ts:8`, `:131`; `riverRoute.ts:13`, `:402`; `sheetLines.ts:19`.
- **`hopPts`** (owner `sheetLines.ts:88`): `:400`, `:893`, and the new reader in `thin.ts`. Copy: `riverRoute.ts:420`, read at `:421`, `:539`.
- **`drawnHops`** (owner `layout.ts`, new): read by `railMap`. Copy: `riverRoute.ts:413-419`, read at `:467`, `:537`.
- **`thinLines`** (owner `thin.ts:131`): only `diagram.worker.ts:120`. Signature unchanged.
- **`OnSheet.real`** (owner `diagram.worker.ts:73`, set at `:184`): new reader at `:120`.
- **`Carry`** (owner `sheetLines.ts:79`, used as the cache key): never written after `sheetLines` returns, which `carryFits` (`:1207`) already relies on. Also read by `cutLand` (`:1181`) and `drawnMass` (`:1212`).
- **Bus ground metres:** `view.ts:394-395`, through `zoneFrame` (`view.ts:248-264`). Unchanged here.

## 4. Deletes
None in this landing, so it stays clear of the frozen water code. The follow-up fold deletes:
- `riverRoute.ts:413-420`: its own `hopPoly` and `hopPts`.
- `riverRoute.ts:132-139`: `cumOf` and `at`, plus the small copy step 3 adds to `thin.ts`.
- On the edge: the crossing fix `riverRoute.ts:462-483` and `CORR_M` (`:46`). This changes river drawings and needs t3358-river-banks.

## 5. What the player will see
In the schematic, a bus or ferry line runs along the rail line it follows on the ground and crosses rail lines where it really crosses them. A bus stop beside a station is drawn beside that station's pill, not a pitch or two away. A bus on the same street as a rail line is now drawn along that line, mostly under it, since buses are drawn under rail. Buses more than 1.5 km from any rail track look as before. Rail lines, stations, names, water and borders don't move. There is no new control or player text, and there is one changelog fix item.

## 6. Edit time
- **Edit time is fine.** `railMap` runs only in the diagram worker, and only while the diagram is open and a region has bus or ferry lines.
- **Build cost:** once per layout. NYC is about 10k samples; at most it is 64 per hop. It is cached per `Carry`, so a bus-only change reuses it.
- **Per point:** each route point reads 9 grid cells. There is no scan of all samples inside a loop over stops.
- **Elsewhere:** nothing runs on the main thread or in the clock worker, and there is no work per edit or preview.

## 7. Derived state
`railMap`'s samples, built on first use and cached by `Carry`. Nothing to keep in sync: a new layout is a new `Carry`.

## 8. Production files
- `app/src/diagram/thin.ts`
- `app/src/diagram/layout.ts`
- `app/src/diagram/sheetLines.ts` (one `export`)
- `app/src/workers/diagram.worker.ts`
- `docs/ui-diagram.md`
- `changelog/next.json`

No new tests or standing checks.

## 9. Done command, tests and fixtures
- **Done command:**
  - `npm run check --prefix trainworld/app`
  - `node trainworld/checks/gates.mjs --change fix`
  - the scratch residual run, before and after
  - one `play.mjs` run with its screenshot
- **Fixtures:**
  - Node: `t3358-river-banks.mjs:13-20`, `:41-49`.
  - Game: `checks/lib/actions.mjs` `act.tool('track'/'station')` for the rail line, and `t3084-bus-edit.mjs:15-38` for the bus.
- **Budget and review:** "App logic", no benchmarks. A Neon audit before landing (`orchestrator.md:16`).

## 10. Estimate and builder
- **Similar finished work:**
  - outline-twice T-5564: Opus, +101/−22, 24.5 agent minutes.
  - car-ferries T-2426: Opus, +64/−30, 16.9 minutes.
- **This task:** about +90 lines plus the scratch run and the game run, so about 45-60 minutes. No split needed.
- **Builder: Claude Opus.** This is diagram code, not track work, so it isn't Neon's (`orchestrator.md:14-15`). Neon audits it.

## Gaps, each with an owner
- **Fold, after the schematic freeze (new task):** riverRoute takes `drawnHops`, `hopPts` and one share helper. On the edge: rivers also take `railMap` and drop their crossing fix.
- **Ground frame, after the freeze (new task):** `view.ts` `zoneFrame` (`:248-264`) and its copy in `checks/diagram-saves.mjs:84-97` fit a frame from the stations' longitude and latitude. The graph already stores the exact frame (`origin`, `mid`, `k`), which `nearestNode` uses (`view.ts:158-170`). Store it once. Step 0 prints how large the fit's error is.
- **Beside-shifted pieces:** only if the screenshot shows them.

VERDICT: simplest
edit time ok
derived state: railMap's samples, once per layout, cached by Carry, nothing kept in sync
visible: buses and ferries meet the rail lines they run along or cross; a bus sharing a street with rail is drawn along it, mostly under it
gaps: three, with owners: riverRoute fold after the freeze; ground frame stored once after the freeze; beside-shifted pieces only if seen

---

**For Anita (to relay)**

Check
- Once this lands, look at a bus that shares a street with a rail line in the schematic. It will be drawn along that rail line, mostly hidden under it (buses are drawn under rail). Is that the look she wants, or should those buses sit beside the rail?
