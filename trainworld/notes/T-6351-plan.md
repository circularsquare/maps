# T-6351 plan: the blueprint cost shows at once on very long lines

Written 12-13 against master 58b94f66d. Paths are under `trainworld/app/src/` unless they start with `trainworld/`. Nothing here was run. Evidence for the cause: notes/flicker-2026-12-12.md section 3 (her 1,760 km line: four quotes, each answered about 20 s after it was asked, each running only 221-242 ms).

## Simplest model and invariant
- **One rule says whether the ground under the blueprint is in: a sync verdict on what is in the track model now.** Construct already ends with that verdict (`groundForBlueprint`'s last lines: world water, terrain index, zone masks, terrain blocks, `roadFeed.missing`). Split it out so the quote reads the same verdict without waiting.
- **Invariant:** a blueprint or planned-line quote is the price on the ground in hand, answered without waiting for downloads, and carries `estimate` = "the ground verdict is not null right now". Only Construct waits (unchanged 20 s cap). Once the verdict is null the quote equals what Construct charges (T-5441's equality, now for final quotes only).
- **Refresh:** a price-changing landing already sends a state (roads clockGround.ts:542, blocks :267), so a new world version asks again. The one gap is ground finishing without moving the price: the worker then sends one new message, `blueprintGround`, and the page asks again only if its answer at this version is an estimate.
- **Why nothing simpler works:**
  - Answering at once with no mark shows a price Construct may not charge (T-5441 was exactly that bug).
  - Putting the flag in the state needs a state send when ground finishes. That is whole-save work, and it never fires when the price stays put.
  - Listening to the existing `roads` message would re-ask after every burst (about 130 on her line) and miss terrain blocks finishing last.
- **Stored or derived:** the flag is derived on each quote from the model's own sets (`masksIn`, `blocksIn`, `roadFeed.inModel`), the same owners Construct reads. Nothing new is stored on the page beyond the answer it already caches per version.

## Changes
- **workers/clockGround.ts**
  - New private `blueprintGroundNeed()`: lines, zones and road keys under the switched-on blueprint (the first lines of today's `groundForBlueprint`). Returns null for an empty blueprint.
  - New private `fetchBlueprintGround(need)`: the downloads in today's two stages (world water, terrain index, masks, roads; then `terrain_blocks_under(true)` blocks once the index is in). Not capped. Rejections are swallowed as today's call site does.
  - New private `blueprintGroundMissing(need)`: the sync verdict, `"TerrainMissing"`, `"RoadsMissing"` or null. Same checks and order as today's tail.
  - `groundForBlueprint()` becomes: need, `within(fetchBlueprintGround(need), until)`, then `blueprintGroundMissing(need)`. One overall 20 s cap; Construct behaves as today.
  - New export `quoteGroundIn(): boolean`. Takes the need and the verdict. If the verdict is not null, it starts `fetchBlueprintGround(need)` (not awaited); when that settles and the verdict is then null, it sends `{ kind: "blueprintGround" }`. Returns verdict === null.
- **workers/clockQueries.ts `QUERY_HANDLERS`:** `blueprintQuote` and `lineCost` answer `[ground in 1 or 0, ...today's values]`, a leading flag from `quoteGroundIn()`. Leading because `line_plan_info` is empty for bus and ferry lines, so no trailing slot is fixed.
- **workers/clock.worker.ts `onmessage`:** drop the ground wait before the queue (line 210). The two queries are enqueued like any other read. Construct's wait in `processMessage` (:649) stays.
- **workers/clockFollowUpOrder.ts, clockFollowUp.ts:** delete `waitsGroundBeforeQueue` and its re-export.
- **workers/clockClient.ts:**
  - Delete `GROUND_POLLS` and the `ground` argument and field it feeds (`query`, `sendQuery`, `pollsOut`, `pollGoes`, `pumpPolls`). The two reads no longer wait 20 s in the worker, so they need no separate poll slot.
  - Handle `blueprintGround` in the message switch beside `roads`: call listeners (`onBlueprintGround`, shaped like `onRoadsLanded`).
- **workers/protocolState.ts:** add `| { kind: "blueprintGround" }` to the worker-to-page union, with a one-line doc.
- **game/quotes.ts**
  - Parse the leading flag. The blueprint entry and `LineQuote` get `estimate: boolean`.
  - `useBlueprintQuote()` returns `{ items, estimate }`. `blueprintTotalNow` and `lineQuoteNow` return undefined while the answer is an estimate, so `pieceAhead` draws its "at least" guess and never an estimate as the charge.
  - `onBlueprintGround` listener: if the blueprint answer at the current version is an estimate, drop it and bump `quoteTick`. Drop estimate entries from `lines` too. `useLineQuote` adds `quoteTick` to its deps.
  - New `quoteMoney(us, estimate)`: `money(us)`, or `t("quote.estimate", { money })` while estimating. This is the one place the mark is made.
- **ui/Blueprint.tsx `BlueprintControls`:** the total is `quoteMoney(total, estimate)`. While estimating, its hover is `blueprint.totalTip` plus a new line, `quote.estimateTip`.
- **ui/inspector/ConstructButton.tsx `ConstructButton`:** `price` comes from `quoteMoney(q.build + q.trains, q.estimate)`. The tip gets `quote.estimateTip` as a last line while estimating.
- **ui/inspector/BusInspector.tsx** (the Construct button at :400): the same `quoteMoney`.
- **i18n:** `messages/en.json` and `context.json` get the two keys below. Other languages come in the next translation batch.
- **Checks:**
  - `trainworld/checks/t5495-clock-msg-table.mjs`: drop the `waitsGroundBeforeQueue` import (:22, :37) and its assertions (:119-123, :128, the :258 wiring regex). Section 6's comment loses the name.
  - `trainworld/checks/t1270-terrain.mjs:105-106`: the row loop starts at index 1.
  - `trainworld/checks/t3196-download-stall.mjs`: after "blueprint drawn" (tiles held), ask `blueprintQuote` once. It must answer within 2 s with flag 0. This is the 12-12 bug, and it would come back quietly.
- **Docs:**
  - docs/ui-building.md :73-75 (the quote paragraph): the quote is answered on the ground in hand. While the roads, terrain or water masks under the blueprint are still downloading, the total and Construct prices read "~$1.2B", and they are asked again when the ground is in. Only Construct waits.
  - docs/track-and-service.md :2314: "No preview or quote waits for tiles".

## Deletes
- `waitsGroundBeforeQueue` (clockFollowUpOrder.ts:114-116), its re-export (clockFollowUp.ts:5, :14), its import and use (clock.worker.ts:37, :210), and its t5495 assertions.
- `GROUND_POLLS` (clockClient.ts:120-122), with `pollsOut`'s `ground` field and `pollGoes`'s `ground` argument.
- The clock.worker.ts:207-209 comment.

## What the player will see
- **Draw or extend a long blueprint, or open the Build tab with one.** About a quarter second after the last edit (SETTLE_MS) plus the quote's own time (0.2 s on her line), the Blueprint total shows a price, for example "~$1.24B". On her line today it reads $0 for about 30 s.
- **While the roads and terrain under the blueprint are still downloading:**
  - the total keeps the "~" in front;
  - its hover reads "Total construction cost", then "Estimate until the roads and terrain under the blueprint download";
  - each landing that changes the price moves the figure, as it does now, still with "~".
- **When the last ground lands:** the "~" goes, and the figure is exactly what Construct charges.
- **A planned line's Construct button** (rail and bus) follows the same rule: "Construct for ~$1.24B", with the same hover line added. Its other wording is unchanged.
- **Construct pressed while "~" shows:** it still waits up to 20 s for the ground and charges the real price, or is refused with "The roads here did not load. Try again.", as today.
- **Ground that cannot be had** (tiles failing): the "~" stays, which is true, since Construct would refuse.
- **Short blueprints in a loaded city:** nothing changes, because their ground is in before the first quote.
- **Strings:**
  - new `quote.estimate`: `~{money}`. Context: a price shown before the ground under the track has downloaded; translators may use their language's "about" mark (in Japanese and Chinese "~" can read as a range).
  - new `quote.estimateTip`: `Estimate until the roads and terrain under the blueprint download`. Context: a hover line under the blueprint total and planned-line Construct buttons while that is true.
  - reused unchanged: `blueprint.totalTip` "Total construction cost", `constructButton.priced` "Construct for {price}", `constructButton.track`, `constructButton.crossovers`.
- **Changelog:** one item (build area, `--fix`). It is a slow price the player met.
- **Not a big design** by CLAUDE.md's test: no control is added, and no cost rule changes. It is a mark on an existing number.

## Readers, from a search
- **`blueprintQuote` answer** (owner clockQueries.ts:80): quotes.ts:38-45; checks/t1270-terrain.mjs:105-106 (raw rows); checks/t3196-download-stall.mjs:54 (length only, still > 0); checks/t4170-one-path.mjs:389 (through quotes.ts).
- **`lineCost` answer** (owner clockQueries.ts:84): quotes.ts:84-85.
- **`useBlueprintQuote`**: Blueprint.tsx:152. **`useLineQuote`**: ConstructButton.tsx:12, BusInspector.tsx:374. **`blueprintTotalNow` / `lineQuoteNow`**: pieceAhead.ts:93, :98. **`refreshBlueprintQuote`** (unchanged): crossoverOffer.ts:104, lineActions.ts:220, PlatformPicture.tsx:101, :112, StationInspector.tsx:235, :281, :301.
- **`groundForBlueprint`** (owner clockGround.ts:510): clock.worker.ts:210 (goes), :649 (Construct, stays).
- **`waitsGroundBeforeQueue`**: clockFollowUpOrder.ts:115; clockFollowUp.ts:5, :14; clock.worker.ts:37, :210; checks/t5495-clock-msg-table.mjs:22, :37, :120, :128, :258.
- **`GROUND_POLLS`**: clockClient.ts:122, :1436, :1453, :1469, :1474-1477, :1488, :1495.
- **Worker-to-page ground messages** (owner protocolState.ts:897-900): clockClient.ts:1190-1196; `onRoadsLanded` used at map/tools.ts:263.

## Edit time and derived state
- **Edit time ok.** Per quote it does the walk `groundForBlueprint` already did per quote: `blueprintPolylines` (`edges_info` plus `edge_render` per unbuilt edge), `roadKeys`, `zonesOfPoints`, `terrain_blocks_under(true)`. It now runs inside the queue instead of beside it, on the same thread. That is milliseconds on her line, against the 0.2 s quote. While ground is missing, a second walk starts the downloads.
- No new whole-save work per edit or preview, no scan inside a loop over stops, pairs or lines, and no cache skipped.
- With the poll slot shared again, a quote now holds other panels' polls for its 0.2 s, not 20 s.
- **Derived state: none new.** The flag is worked out per answer from the ground sets Construct reads. The page's per-version cache drops an estimate answer when `blueprintGround` arrives.

## Done command, fixture, budget
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/t5495-clock-msg-table.mjs`
- `node trainworld/checks/i18n.mjs`
- `node trainworld/checks/t3196-download-stall.mjs "http://localhost:<your port>/?new=1&debug=1&acct=off&notrack"` (the one game run; it holds the zoom-14 tiles, so the estimate is certain)
- `node trainworld/checks/gates.mjs --change fix`
- **Fixture:** t3196's own scene (a new NYC game, a 4 km route at -73.90,40.70 to -73.86,40.72 with tiles held). No new scene.
- **Budget:** "App logic" row (typecheck plus one game run), plus one screenshot of the Build tab total with "~" taken during that run's hold (UI row). No benchmarks.

## Production files
- trainworld/app/src/workers/clockGround.ts#groundForBlueprint#blueprintGroundNeed#fetchBlueprintGround#blueprintGroundMissing#quoteGroundIn
- trainworld/app/src/workers/clockQueries.ts#QUERY_HANDLERS
- trainworld/app/src/workers/clock.worker.ts#onmessage
- trainworld/app/src/workers/clockFollowUpOrder.ts#waitsGroundBeforeQueue
- trainworld/app/src/workers/clockFollowUp.ts#waitsGroundBeforeQueue
- trainworld/app/src/workers/clockClient.ts#GROUND_POLLS#onBlueprintGround#query#sendQuery#pollGoes#pumpPolls
- trainworld/app/src/workers/protocolState.ts#FromClock
- trainworld/app/src/game/quotes.ts#blueprintQuote#blueprintTotalNow#lineQuoteNow#lineQuote#useBlueprintQuote#useLineQuote#quoteMoney#LineQuote
- trainworld/app/src/ui/Blueprint.tsx#BlueprintControls
- trainworld/app/src/ui/inspector/ConstructButton.tsx#ConstructButton
- trainworld/app/src/ui/inspector/BusInspector.tsx (its Construct button)
- trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json
- trainworld/checks/t5495-clock-msg-table.mjs, trainworld/checks/t1270-terrain.mjs, trainworld/checks/t3196-download-stall.mjs
- trainworld/docs/ui-building.md, trainworld/docs/track-and-service.md


## Estimate
- **Similar landings:** T-6363 (+79/-34) 39 min launch to land; T-6353 (+70/-54) 40 min; T-6346 (+40/-15) 36 min; T-5631, the poll pacing in the same clockClient code (+60/-44), 23 min.
- **This one:** about 110 lines changed in 15 files, most of them small: **about 50 min**.
- **Builder:** Claude Sonnet. It is app logic, the calls are settled here, and success is easy to check (t3196 and a screenshot). It is not track work, so not Neon.

VERDICT: simplest
edit time ok (the ground walk each quote already paid moves into the queue; no new whole-save work)
derived state: none new; the estimate flag is read per answer from the ground sets Construct uses
visible: the blueprint total and planned-line Construct prices show within about a second with "~" in front until the ground under the blueprint is in, then the exact charge; two new strings (quote.estimate "~{money}", quote.estimateTip)
limits: a quote still waits behind an edit's follow-up like every panel read; the quote's own 0.2 s on her line is unchanged; "~" stays while a tile keeps failing, which is true
gaps: the RoadFeed PARALLEL 6 to 16 idea (flicker note) is left out (it would shorten the "~" time, not the first price, and needs the tile host checked for HTTP/2); "~" for Japanese and Chinese is a translator call, noted in context.json
