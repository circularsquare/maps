# T-7191 plan: bus lines share busway upkeep; + on a busway opens the bus tool

**Call made mid-build, 12-19 20:38 (orchestrator, to t7191):** Anita answered the plan's extras (now a mid-build call at the top of notes/T-7191-plan.md on master): (1) N key stays as it is; (2) yes, the busway's upkeep hover adds 'The bus lines here share it by their buses per day.' (list it old -> new in your report); (3) yes, a bus line pays road upkeep only on km off busways, so busway km are not paid twice. Build (2) and (3) with the rest; keep it one landing.

**Call made mid-build, 12-19 20:40 (orchestrator, answering t7191's question 1):** Yes, as you propose: exempt only the km matched to busway pieces by the same matching as Network::bus_busways; planned pieces count in construction quotes only; road upkeep comes back where a busway piece is removed, and a built route keeps paying road upkeep until its busway piece is built. Upkeep follows what is actually built and paid for. Question: "T-7191 road upkeep: when a marked busway is partly deleted or still planned, should only the live matched km be exempt, or all marked km? I would count the same matched samples as Network::bus_busways for live pieces including planned ones in construction quotes, restore road upkeep where removed, and keep charging a built route until the matching piece is built. This keeps upkeep tied to what is paid for."

**Call made mid-build, 12-19 20:44 (orchestrator, to t7191):** Heads-up: t7162 also changes app/src/i18n/messages/en.json (removes 4 stopMarkers keys) and lands first (within the hour). Before you report, run node trainworld/checks/agent-tree.mjs rebase t7191; on a conflict keep both changes and run agent-tree.mjs continue t7191.

**Call made mid-build, 12-19 20:53 (orchestrator, to t7191):** The failing test a_bus_line_pays_its_share_of_the_busway is your own new test, so CLAUDE.md 'A failing test' applies: find whether the code or the fixture is wrong (a fixture may change to branch the busway the way the game lays it: one busway piece split into two at the branch), fix it and keep going; ask with question.py only before changing its expected result. Then run agent_cargo.py test (full), the typecheck, and one game run showing the Profit view share and + on an empty busway opening the bus tool (screenshot to artifacts/trainworld/review/t7191-*.png). t7162 is landing now with en.json changes: once it is on master, run agent-tree.mjs rebase t7191 again before reporting.

**Call made mid-build, 12-19 21:11 (orchestrator, answering t7191's question 1):** Don't wait: t7162 is still landing (full Rust tests). Report now as you are; the landing rebases your tree and I will resume you if en.json conflicts. Question: "T-7191 tests, typecheck and game run passed. T-7162 has not reached master yet after about 18 minutes. Is that landing still in progress? I would keep waiting for it before the requested rebase if so, or rebase onto current master and finish if it is on hold."

**Call made mid-build, 12-19 21:19 (orchestrator, to t7191):** Reviews: artifacts/trainworld/gemini/t7191-review.md (Neon: add trackInspector.buswayUpkeepTip to app/src/i18n/context.json; and use the wording 'The lines here share it by their buses per day.' to match the train upkeep hover) and artifacts/trainworld/review/t7191-visual.md (Opus screenshots: in the Profit view, a busway the bus line runs on draws and hovers the bus line's own stretch, its colour and money rows, the way a train line's stretch does on track, instead of plain track with a tag and no money; no colour break between stops). This changes the plan's 'busway has no money of its own' choice: the money shows on the line's stretch. t7162 has landed: run agent-tree.mjs rebase t7191 first. Then the full Rust tests, typecheck, and a new Profit view screenshot to artifacts/trainworld/review/t7191-profit2.png, and report.

**Mid-build call (orch 20, 12-19 21:05, her answers to the plan's "Not asked for"):**
- N key: no change. Her words: "no N key opens train line tool. bus has its own key."
- Busway upkeep hover says who pays: yes ("irdrc. sure."). Add the line "The bus lines here share it by their buses per day." to the busway's upkeep hover (new player text: list it old -> new in the report).
- Road upkeep on busway km: yes ("bus road charge: yes it shoudl not double count"). A bus line pays road upkeep only on the km it runs off busways; on busway km it pays only its busway share.

Written against master 513fcc311, after T-7169 landed (b314112fa). Paths are under `trainworld/`. Nothing here was run.

**Two choices her words didn't name, needed by the yes itself (say so to her):**
- A bus line's busway share is spread over its stretches by length, the way its route's own upkeep already is. It is not placed only on the stretches that run along the busway.
- In the Profit view, a busway whose upkeep running buses pay has no money of its own. It is drawn as plain track and its hover has no money rows; the money is on the bus routes.

No goal in GOALS.md is made less true (edit time below; P1 holds).

## Simplest model and invariant
- **Invariant: a constructed piece's upkeep is split among the running lines that use it, by vehicles a day.** A rail line uses its path's pieces (`lines_on_edge`). A bus line uses its busways (`Network::bus_busways`, T-7169). A line's Profit-view stretches sum to that share.
- **One owner for the split:** a new `money.rs` helper, `edge_shares`. It takes the piece, the bus lines on it and the weights, and returns each line's part, or all of it to the rest when no line weighs. Today the same arithmetic is written twice, in `upkeep_shares_of` and in `Kept::edge_unit`. Both now call the helper, so trains and buses share one rule.
- **One owner for "a bus line's busways":** `Network::bus_busways`, already read by the line list, Construct and R56. Kept stores it as the bus line's share pieces (`LineK.edges`, empty for buses today), like a rail line's path pieces.
- **Why nothing simpler works:**
  - Adding buses to `lines_on_edge` would put them into capacity, passing, spacing and reroute code that is rail-only by design (T-7169's reason).
  - An app-only change (dropping stretchMoney's bus filter) would make the Profit view disagree with the line panel's profit, which comes from the sim (`line_upkeep_periods`).
  - A bus-only copy of the split in kept would be a second copy of the rule.
- **Track rules: 0 rows added, 0 removed.** No row states upkeep. R56 is untouched.

## Changes
1. **sim/src/track/wasm/money.rs**
   - New `edge_shares` (above).
   - `upkeep_shares_of` first builds busway -> bus lines once from `n.bus_lines()` and `bus_busways`, with the grid fetched once. Its edge loop then calls `edge_shares`.
   - The bus route's own upkeep and the station loop are unchanged.
2. **sim/src/track/wasm/kept.rs**
   - `line_units`: a bus line's `edges` are its busways (`bus_busways`, sorted), using a grid its caller fetches once. A rail line's are its path pieces, as now.
   - `units_key`: for a bus line with any `K_BUSWAY` mark, the key also takes the busway key (`Network::busway_key`), computed once per refresh by the caller. Without this, a busway split under an unchanged route keeps the old piece ids. That is the quiet stale case to guard.
   - `Kept` gains `bus_at` (piece -> bus lines). It is filled in `lines_all` and kept in `lines_noted` from each bus line's `edges` symdiff, the way `stop_at` is from stops.
   - `LineK` gains `bus: bool`, set by `line_units`. `lines_noted` reads it from the old and new `LineK`, never `is_bus(l)` from the network. A deleted bus line has `line_bus[i]` cleared, so only the old `LineK` says its pieces were a bus line's: the old ones leave `bus_at` when `was.bus`, the new ones join it when `now.bus`. Step 6 of the Rust test covers this.
   - `edge_unit`: the lines on the piece are `lines_on_edge` plus `bus_at`, through `edge_shares`.
3. **app/src/game/stretchMoney.ts `stretchMoneyOf`**
   - `linesOf` loses the bus filter (`isBus` and its comment). `TrackEdge.lines` already lists busway bus lines (T-7169).
   - In the edge split, a bus line's part goes into a per-line busway total instead of a `whole` span. After the split, each bus line's total is spread over its `busFigs` stretches by km, next to its route upkeep.
   - A part of a busway whose upkeep went to buses is not bare (a running line uses it) and carries no amount.
   - Update the header comment's bus paragraph to match.
4. **app/src/map/trackHover.ts `profitRows`:** a stretch that is not bare and has no fares, running cost or upkeep gets no money rows. Only a bus-paid busway can be that (every rail line on track has running cost).
5. **app/src/game/lineActions.ts:** new `newLineOn(e)`: `newBusLine()` on a busway (`kind === 4`), else `createLine(e)`.
6. **app/src/ui/inspector/TrackInspector.tsx `LinesHere`**
   - The **+** calls `newLineOn(e)`.
   - On a busway its hover is the Bus tool's reused `buildTab.busTip` ("Draw a bus line (U)"), not `trackInspector.newLineTip`. The string takes `{key}`: pass `BUS_KEY.toUpperCase()` through `tipKeys`, as BuildTab.tsx:73 does.
   - The busway upkeep hover (`TrackInspector`) is unchanged: it states the rate, which is still true.
7. **Docs and wiki**
   - docs/track-and-service.md: the upkeep paragraph (`TrackApi::line_upkeep`): bus lines on a busway count, by buses a day. In "Busways", "its upkeep is still shared by no line" becomes "the bus lines on it share its upkeep as rail lines share track".
   - docs/ui-map.md Profit: a bus line's share of its busways goes onto its stretches by length, and a busway the buses pay has no figures of its own.
   - docs/ui-building.md track inspector: the **+** on a busway opens the bus tool.
   - wiki/upkeep.md (the "Your lines share the bill" line) and wiki/brt.md "Busways": one clause each. Then `tools/wiki_build.py`.

## Readers, from a search
- **`lines_on_edge` as the upkeep payers** (owner: `Network`, store.rs:1004): money.rs:362 (`upkeep_shares_of`) and kept.rs:1191 (`edge_unit`). Both go through `edge_shares`. The other readers do not price upkeep and are unchanged: capacity.rs:438, :987, :1233, :1795, :1867; passing.rs:371; spacing.rs:186; loops.rs:531; rebuild.rs:533; turns.rs:238; reroute.rs:361, :441; history.rs:616, :1654; derive.rs:306, :340; paths.rs:335; kept.rs:757-764 (platform spans).
- **`Network::bus_busways`** (owner, paths.rs:152): paths.rs:167 `line_constructed_with`; wasm/links.rs:239 `line_parts`; wasm/bus.rs:289 getter, which feeds `ClockBus.busways` (clockDemand.ts `busRow`) and then `TrackEdge.lines`. New: kept `line_units` and `upkeep_shares_of`.
- **`LineK.edges`** (owner, `line_units` kept.rs:295-298): kept.rs:1066 (symdiff in `lines_noted`), :1273 (a weighed line's pieces redone in `shares_named`). New: `bus_at`.
- **`units_key`** (kept.rs:398, bus part :416-425): kept.rs:332, :1033.
- **`Network::busway_key`** (store.rs:246): store.rs:262 `busways()`. New: the kept caller of `units_key`.
- **Line upkeep share out of the sim:**
  - `line_upkeep_periods`: stateRows.ts:928, :1010, giving `ClockLine.upkeep` then `LineStats.upkeep`.
  - `upkeepToday` (today.ts:229) is read by LinesTab.tsx:231, inspector/schedule.tsx:694-696 (line panel profit and its hover), stationLines.ts:20, achievements.ts:642, :648.
  - editNote.ts:140 reads `st.upkeep` directly.
  - All of these just get the bigger bus share, with no edit.
  - `line_upkeep` (money.rs:299): tests only (buildings.rs:229, ferry_tests.rs:75, :120, blueprint_tests.rs:294, ground_tests.rs:263-309) and bin/edit_bench.rs:36. None of them has a bus on a busway, so their results stay the same.
- **Everything that prices or shows piece upkeep:**
  - stretchMoney.ts:220-236 (change 3).
  - trackHover.ts:146-149 (bus stretch rows: the share shows up as their Upkeep row), :282-291 (change 4), :317 `edgeVehicles` (unchanged).
  - busLayer.ts:1207 (bus stretch ratios: redder, no edit); main.ts:391 and renderer.ts:468 (edge ratios).
  - TrackInspector.tsx:62-67 (the piece's own upkeep, no edit).
  - regionRules.ts:186 `upkeepSharesFor` (by region, per piece, not per line: unchanged).
  - kept.rs:1343 `upkeep_now` (network total: unchanged).
  - checks/t2411-profit-map.mjs:52-73. It skips bus lines and checks that stretches = rail lines minus bare track. That still holds, since bus money stays off the track stretches.
  - Docs: track-and-service.md:2659-2661, :3308-3309; ui-map.md:454-462; ui-inspectors.md:111 (generic "upkeep share", no edit); wiki/upkeep.md:24; wiki/brt.md:13.
- **The +:** TrackInspector.tsx:97 (`LinesHere`, used by the piece panel :70 and `OneTrackPanel` :146). `createLine` is also read by lineActions.ts:125 `newLineKey` (the N key), which stays as it is (see Not asked for).

## Deletes
- app stretchMoney.ts: `isBus`, the bus filter in `linesOf`, and the comment "a bus pays no share of a busway's upkeep".
- sim: the inline split arithmetic in `upkeep_shares_of`'s edge loop and in `Kept::edge_unit` (folded into `edge_shares`).
- docs/track-and-service.md: "its upkeep is still shared by no line".

## What the player will see
A bus line that runs on a constructed busway now pays part of the busway's upkeep. When it is the only line there, it pays all of it. The busway costs US$35k a km a day, so a bus line alone on 3 km of busway shows about US$105k a day less profit: in its line panel, the Lines tab, station panels and the Profit view's route hover (Upkeep row). Its Profit colours get redder along the whole route. Two bus lines on one busway split it by buses a day. The network's total upkeep and cash don't change: the cost moves from "track no line uses" onto the bus lines. A line near a profit achievement's threshold can drop below it. In the Profit view, a busway the buses pay for is drawn as plain track, and its hover has no money rows. A busway with no running bus still says "No trains run here" and its upkeep. Selecting an empty busway and clicking **+** opens the bus tool. That **+**'s hover is now "Draw a bus line (U)".

Strings: one changed hover, reused word for word: the busway **+** tip, "New line, starting at the stations on this track (N)" -> "Draw a bus line (U)" (`buildTab.busTip`, reused). Nothing new.

Changelog: two items. Area fares: "Bus lines on a busway pay their share of its upkeep." Area track, `--fix`: "The + on an empty busway opens the bus tool."

## Not asked for (out of the build: the first three are filed for her)
- **Should the N key on a selected empty busway open the bus tool too?** It is the **+**'s shortcut on rail track. With yes, `newLineKey` calls `newLineOn`: one line. I'd say yes.
- **Should the busway's upkeep hover say who pays?** For example "The bus lines here share it by their buses per day." That would be a new string. I'd say yes.
- **Should a bus stop paying road upkeep (US$3k a km a day) over the km it runs on a busway?** Today its route upkeep counts the whole route, busway included, so those km are paid twice. I'd say yes: a small follow-up in `bus_upkeep_with`.
- **Idea:** put a bus line's busway share only on the stretches between stops that run along the busway (from the route's `K_BUSWAY` marks), not spread over the whole route.
- **Idea (from T-7169):** a bare busway's Profit hover could say "No buses run here" (same string, `vehicles` "buses").
- **Code health, not hers:** `line_upkeep` / `upkeep_shares_of` is a whole-save twin of the kept shares that only tests and edit_bench read. Porting those tests to `line_upkeep_periods` would delete it.

## Edit time and derived state
- **Edit time ok.**
  - No new whole-save work on an ordinary edit.
  - Kept redoes a bus line's units only when its key moves.
  - The busway key is one scan of the piece kinds, once per kept refresh, and only when a noted bus line has busway marks. `Network::busways()` already runs the same scan on every bus row read (T-7169).
  - A busway edit already marks every bus line (`bus::lines_touched`). Each of them now also runs one more `bus_busways` pass (samples every 10 m against the cached grid).
  - `stretchMoneyOf` runs only while the Profit view is on, and gains one pass over the bus lines.
- **Derived state:**
  - `LineK.edges` and the new `Kept::bus_at` are copies of `bus_busways`, kept by the existing noted-line refresh plus the key change above. `kept_check` (money.rs:230) compares them against a whole rebuild.
  - `TrackEdge.lines` / `ClockBus.busways` are unchanged from T-7169.

## Production files
- sim/src/track/wasm/money.rs#edge_shares#upkeep_shares_of
- sim/src/track/wasm/kept.rs#line_units#units_key#lines_all#lines_noted#edge_unit#Kept
- sim/src/track/wasm/bus_tests.rs#a_bus_line_pays_its_share_of_the_busway (new test)
- app/src/game/stretchMoney.ts#stretchMoneyOf
- app/src/map/trackHover.ts#profitRows
- app/src/game/lineActions.ts#newLineOn
- app/src/ui/inspector/TrackInspector.tsx#LinesHere
- docs/track-and-service.md, docs/ui-map.md, docs/ui-building.md, wiki/upkeep.md, wiki/brt.md (and wiki/read/ from wiki_build.py)

## Done command, tests, fixture
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (no `--full`: no route or capacity moves), `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change feature`.
- **One Rust test** in wasm/bus_tests.rs. Copy the setup of `t6427_a_bus_line_needs_the_busway_it_was_drawn_along` (bus_tests.rs:1235: `api()`, a busway by `set_route_kind(Busway)` + `add_route`, a route with `K_BUSWAY` marks, `set_bus_line`, Construct). Hours: diamond_tests.rs's `[4, 6, 4, 6, 4]`. It must show:
  1. One bus line alone on the constructed busway: its `line_upkeep_periods` share equals its route upkeep plus the busway pieces' `edge_upkeep`. The `-1` rest drops by the same amount. `line_upkeep` gives it the busway too.
  2. A second bus line on the same busway at another frequency: the busway's upkeep splits between them by their weights.
  3. The first line redrawn off the busway (no marks): its share falls back to its route's, and the other line takes the whole busway.
  4. A second busway drawn from partway along the first, which cuts the piece under the routes in two: the shares follow the new pieces.
  5. `kept_check` is empty after every step. Step 4 is the `units_key` case.
  6. Deleting the second bus line: the first line takes the whole busway again, and `kept_check` is empty. That is the case where `bus_at` must lose a deleted line.
- **One game run** (budget "App logic"; `node trainworld/checks/play.mjs`). New game set up as `checks/t2992-bus-transfers.mjs` starts one. Lay and Construct a busway (`checks/lib/actions.mjs` track type `busway`). It must show:
  1. With the busway selected and empty, clicking **+** opens the bus tool (`tool` is `bus`).
  2. After a bus line is drawn along it and constructed, in Profit, the bus line's `stretchMoney` stretches' upkeep sums to `lineStats[id].upkeep` within US$1 and is above its route upkeep alone.
  3. One screenshot of the route's Profit hover.
- Stop rule: if step 2's sum misses twice, stop and report both numbers. Don't tune weights.

## Builder and estimate
- **Astra** (sim/ and app/).
- **About 70-85 min.** For comparison: T-7169 (the same busway plumbing, +28/-11 lines) took about 70 min from launch to landing (launches.jsonl, landings.jsonl). T-7102 (Astra, 42 min) and T-7053 (Astra, 25 min). This one has about 80 lines over sim and app, one Rust test, a WASM build and one game run. Under 90.
- Ack: it changes a cost rule. Her 12-19 yes (a-2026-12-19-61) is the ack.

VERDICT: simplest
