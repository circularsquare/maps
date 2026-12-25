# T-6172 plan: Construct for everything selected

**Call made mid-build, 12-25 15:19 (orchestrator, to t6172):** One small extra, same tree: in LineInspector.tsx the detour sentence (T-7681, on master) sits 40 px too far right, because it has class 'sub muted' outside .line-sub and .sub in style-inspector.css has a 40 px left margin meant for text under a name with a badge. Line it up with the stops and length line above it ('16 stops, 53.2 km, train'), reusing a class that is there. No separate game run: name it in the report.

**Call made mid-build, 12-25 15:42 (orchestrator, to t6172):** Reviewed: artifacts/trainworld/review/t6172-T-6172-final-20261225153758515465-neon.md. Two small fixes, then it lands. (1) The price stays in the button (the orchestrator's call, and Anita has been told so; change the plan's line to match). Only fix narrow and touch screens: put the price inside .bp-label so it hides with the word there, and the hover still carries it. One phone-width screenshot of the bar. (2) Don't add a refcount: give the bar's quote its own key, so clearing the pick can never evict the price a station panel is showing. Then typecheck, gates, rebase, and report with the two changes and the screenshot's full path.

**Call made mid-build, 12-25 15:47 (orchestrator, to t6172):** Not landed yet: node trainworld/checks/i18n.mjs fails in your tree with 15 faults. blueprint.constructTip lost ({key}) in English, but all 15 translations still have it and Blueprint.tsx no longer passes key, so those players would get the English hover. Keep the translations: in each messages/*.json take the bracketed {key} and the space before it out of that one string (full-width brackets too), and set the matching sources/*.json entry to the new English text; then make context.json's note match. Change nothing else in those files. i18n.mjs must exit 0; then typecheck and report in five lines. No rebase, no game run.

Track lead, 2026-12-25. Her words: 12-11, for later: with several blueprints selected, a Construct button that builds just the selected ones. 12-25 12:40, with a picture of 28 pieces
boxed with the 4 key: "i thought we added a feature to like construct a selection? this seems ot not work with the "4" key box select thing. like there should be a contsruct button here."

App only: no Rust, no save change, no track rule row added, changed or removed. One landing.

## Model

**Invariant: the selection bar's Construct builds and prices exactly the blueprint in the pick.** Today `pickedState.construct` is one piece's id and is null for any other pick, though the
sim's `construct`, `construct_cost` and `selection_ground` already take lists of pieces and stations. So the one id becomes the two lists, and the price question takes the same two lists.
The `piece` and `station` price targets are the one-item cases of that and go. Nothing simpler works: the button needs the lists, and a price asked piece by piece and summed would be wrong
(junctions, trains and crossovers are priced on the whole edit).

Rows it enforces, unchanged: R78 ("A station and its track are built and switched on or off separately; Construct on a line includes track under its stops, on a piece builds that piece alone.")
and R81 ("Construct all builds what is switched on; Construct builds the selected line, station or piece either way.").

## The questions, settled

- **What is built:** every picked piece with blueprint track in it (`hasBlueprint`: a blueprint piece, or a built one with tracks added, only those tracks) and every picked station that is
  blueprint. Disabled ones too, by R81: picking is the player's act, and the hover's price includes them.
- **Half inside the box:** nothing new. A box picks only pieces with both ends inside (T-2019, hers) and the stations inside; the white outline is what gets built. Crossovers are pieces like
  any other. A station whose track is outside the pick is built without it, and the other way round (R78). Zoomed out past where stations are drawn a box picks no stations, as for Remove and Disable.
- **Lines:** a line starts running once all it needs is built, as with any Construct. Crossovers a running line then needs come along and are in the price, since the price trials the same edit.
- **Price:** in the button, red when the player cannot pay, and in the hover, "Construct for $77M (C)". On narrow and touch screens the price hides with the button label.
- **Built and blueprint together:** a pick is one kind (`onlyOneKind`, hers, T-829): any blueprint in it drops the built track. So Construct and Rebuild show side by side only on a pick of built
  track where some piece has added tracks, as T-7431 does for one piece. A built piece's added tracks still drop out of a pick that also holds blueprint pieces; they aren't outlined either.
- **One track of each piece picked:** Construct builds every blueprint track on those pieces, as for one piece today (the sim builds by piece).
- **Refused or too dear:** the whole Construct is refused with the reason, as Construct blueprints does. No new refusal.

## Changes

1. `app/src/game/blueprintPick.ts` `pickedState`: `construct` becomes `{ edges, stations } | null`, filled in the passes over the pick it already makes; null when both are empty. A pick of
   stations alone counts.
2. `app/src/workers/protocolEdits.ts` `ClockQuery` `constructCost`: targets `piece` and `station` become one, `pick`, with `edges` and `stations`. `app/src/workers/clockQueries.ts` `constructCost`
   passes them on.
3. `app/src/game/quotes.ts`: `useConstructQuote` and `constructTotalNow` take the target itself (line id, move root, or the two lists), with one function making its key.
   - **While a box is dragged the pick changes every frame** (`blueprintBox.ts`), and each price is a trial build in the clock worker. So the bar's price, whatever the pick's
     size (a box passes through one piece on its way), is asked only once the pick has stood still for `SETTLE_MS`, by a timer the hook cancels when the pick changes. The bar asks for this wait;
     the panels (station, line, move) ask at once, as now.
   - The bar drops its kept answer when the pick changes, so old picks don't pile up in `constructPrices`. An edit elsewhere still keeps the old price on show until the new one.
4. `app/src/game/lineActions.ts` new `constructPieces(edges, stations)`: the `construct` edit with its refusals shown, then for stations the held-platform clearing (`setHeldStation(n, null)` for all of
   each station's `stationNodes`, as the panel's `nodeNums`) and `refreshBlueprintQuote`
   that `StationInspector`'s own `construct` does today. It returns the answer; the caller says its message. The station panel and the bar both call it.
5. `app/src/ui/Blueprint.tsx`: `ConstructPiece` becomes `ConstructPick`, for the two lists, in the same place in the bar. It says the existing "Constructed for {cost}." (`lineActions.constructed`).
6. `app/src/game/pieceAhead.ts` `pieceGuess` `construct`: the `single` test goes; the price comes from `constructTotalNow` for the edit's lists (none with `buses`), so several pieces turn
   built at the click like one does.
7. `app/src/ui/inspector/StationInspector.tsx` `StationConstruct`, `construct`: the new target and shared function. Same text and message.
8. Docs: `docs/ui-building.md` the letter keys ("C constructs all blueprints") near its top, the selection bar's "Bottom row" and the later line "One piece with blueprint track in it also gets **Construct**". `notes/T-7431.md`: its "Several pieces: no Construct" line.

## Readers (grep on master, 12-25)

- `pickedState.construct`: `ui/Blueprint.tsx:313` only. Owner: `blueprintPick.ts:430`.
- `constructCost` query: `game/quotes.ts:43`, `:138`; `workers/clockQueries.ts:110`; `workers/clockClient.ts:119` (a list of names, unchanged); `workers/protocolEdits.ts:643`.
- `useConstructQuote`: `Blueprint.tsx:216` piece; `StationInspector.tsx:214` station; `BusInspector.tsx:414`, `ConstructButton.tsx:12` line; `MovePlanActions.tsx:11` move. The last three only change how they
  name the target.
- `constructTotalNow`: `pieceAhead.ts:92` piece or station, `:100` line.
- `trackInspector.constructed`: `Blueprint.tsx:219` only. `lineActions.constructed`: `lineActions.ts` `constructBlueprints`.

## Deletes

- `ConstructPiece` in `app/src/ui/Blueprint.tsx`
- the `piece` and `station` targets of `constructCost`
- the `single` test in `pieceGuess`
- the string `trackInspector.constructed`, with `node trainworld/checks/l10n.mjs drop trackInspector.constructed` (it is in `messages/`, `sources/` and `context.json`)

## What the player will see

Box, Shift-click or double-click some blueprints, and the bar has Construct before Disable and Remove. Its label and hover give the price for all of them. Clicking it builds only those. The rest of the
blueprint stays. C does the same while the button shows. The message says "Constructed for $77M." Pieces that were built leave the selection, as they do now.

Strings: no new ones. `blueprint.constructTip` loses its "({key})", which `dock.tabTip` adds back, so it reads the same. After constructing one piece the message changes from "Track constructed for {price}." to "Constructed for {cost}." (reused), since a selection can hold stations.

## The C key (her yes, 12-25: "yeah sure", to "Should it build only the selection when there is one?")

**C presses the Construct button on show:** the bar's while it has one, else Construct blueprints. "The bar has one" is `pickedState.construct` set with the Select tool or plain selecting, the
test the Shift+1 to Shift+7 keys make in `main.ts`. A selection with nothing to construct has no button, so C builds every blueprint as now.

- `app/src/main.ts`, the `ACTION_KEYS` branch: calls `constructPick()` when the bar has the button, else `constructBlueprints()`.
- `app/src/game/lineActions.ts` new `constructPick()`: `constructPieces` with the pick's lists, then the message. The bar's button calls it too.
- Hovers: the bar's button says "Construct for $77M (C)", made with the existing `dock.tabTip` ("name (key)"). While the bar has the button, Construct blueprints on the Build tab doesn't show its C, on the button
  or in the hover: `blueprint.constructTip` becomes "Construct every blueprint piece" and takes the key through `dock.tabTip` when C is its own.

## Cost

- Edit time: none added to an edit. The price is one trial build of the pick, no dearer than the whole-blueprint price the Build tab asks after each edit, asked only at rest and only while the
  bar shows. Clicking builds what Construct blueprints would, or less.
- Derived state: none. The price cache exists and is still cleared when the world changes.

## Production files

`trainworld/app/src/game/blueprintPick.ts#NOTHING_PICKED#pickedState,trainworld/app/src/game/quotes.ts#Target#lastAnswers#constructTotalNow#useConstructQuote,trainworld/app/src/game/lineActions.ts#constructPieces#constructPick,trainworld/app/src/main.ts#ACTION_KEYS,trainworld/app/src/game/pieceAhead.ts#pieceGuess,trainworld/app/src/workers/protocolEdits.ts#ClockQuery,trainworld/app/src/workers/clockQueries.ts#constructCost,trainworld/app/src/ui/Blueprint.tsx#ConstructPiece#ConstructPick#BlueprintBar#BlueprintControls,trainworld/app/src/ui/inspector/StationInspector.tsx#StationConstruct#StationInspector,trainworld/app/src/ui/inspector/BusInspector.tsx#useConstructQuote,trainworld/app/src/ui/inspector/ConstructButton.tsx#ConstructButton,trainworld/app/src/ui/inspector/MovePlanActions.tsx#MovePlanActions,trainworld/app/src/i18n/messages/en.json,trainworld/docs/ui-building.md,trainworld/notes/T-7431.md`

## About those files

(`constructPieces`, `constructPick` and `ConstructPick` are new. The other files under `app/src/i18n/` change only by the dropped string.)

**Overlap, 12-25:** t7681's plan has `protocolEdits.ts`, `clockQueries.ts` and `en.json`, so this starts after t7681 lands. T-7806's plan names `blueprintPick.ts` and `ui-building.md`: launch checks the functions.
`blueprintBox.ts` (t7815) is not touched.

## Done

Budget row "App logic": typecheck and one game run. No unit test: the lists go straight to a sim call that has its own tests (`t6362_station_over_built_and_planned_track`, `t7339_*`).

- `npm run check --prefix trainworld/app`
- One game (`node trainworld/checks/play.mjs start`, a new sandbox, track and stations laid the game's way), all in it:
  1. A blueprint line of several pieces with stations, and one more blueprint piece away from it. Box the line with the Select tool, zoomed in so its stations are picked. Construct shows, and its
     hover's price equals what the click charges.
  2. After the click the boxed pieces and stations are built, the other piece is still blueprint, and the message is the one above.
  3. Two built pieces with a track added to one: Construct and Rebuild both show, and Construct builds the added track only.
  4. Drag a box slowly over many pieces: the `constructCost` queries sent are counted, and there is one after the drag rests, none during it.
  5. C with a selection builds only it. C with nothing selected builds the rest.
  6. One screenshot of the bar with several pieces picked, for her.
- Changelog: one item, area as for T-7431's.

**Stop and report** if a pick's price and its charge differ in step 1.

Estimate: 50 to 70 minutes. T-7431, the one-piece version, was 17 lines added; this adds the price question and the shared function. Neon.

The C key section was added after the check.

**Plan check (Neon, `notes/T-6172-check.md`): pass with three fixes, all taken in:** the wait covers a pick of one piece too, the string is dropped with `l10n.mjs`, and held platforms are cleared on
all of a station's nodes. The three Helium reads are for simulation plans; this one changes no simulation code.

VERDICT: simplest
