# T-6773 plan: placed track stays drawn when the map's anchor moves

**Call made mid-build, 12-16 23:59 (orchestrator, answering t6773's question 1):** Cores are free now (7 of 14). Stop the stuck game and rerun play.mjs with --cores 4 (play.mjs claims them itself; don't also hand-claim). One retry only. If setup is still blocked after that, skip the master baseline: the cause is already shown by the code and her diagnostics (notes/T-6766-diagnosis-2026-12-16.md), so implement the plan, then make the one game run on your build with --cores 4 to show the stand-in stays within 2 m across an anchor change. If that run also can't get going, report what blocks it with the log lines. Question: "T-6773 baseline setup on hosted :6147 one core: day-792 save ready after reload timeout, act.tool setup timed out before camera or frame log, a toolbar read took 165s and returned empty, still at NYC. No anchor probe yet. I would retry once when responsive then stop if still blocked, or can you arrange a more responsive hosted game as the plan assumed 6 cores? Do you prefer implementing if the setup remains blocked?"

**Call made mid-build, 12-17 00:00 (orchestrator, answering t6773's question 2):** I restarted your hosted game on :6147 from my side with 4 cores (same day-792 save, your tree); it is loading now. Wait on it with play.mjs status or a do 'wait.final()', not a sleep. Skipping the master baseline is fine, as you said: implement, then the one probe on your build. After a Vite restart use play.mjs reload as the launch says. Question: "T-6773 launch explicitly forbids play.mjs stop/start, only do|sim|edits|reload|status on hosted game. Existing page responded before your answer, one retry failed locator.click timeout on Track with Downloading terrain. I will skip baseline as authorized and implement. For fixed probe I would keep hosted :6147 via reload per launch. Can you arrange 4 cores from your end or should I use the existing single core?"

**Call made mid-build, 12-17 00:09 (orchestrator, to t6773):** Neon's review passed (C:/Users/anita/projects/maps/trainworld/notes/T-6773-review.md). The I5 drawn-gap banner is not from your change: drawnJoinBreaks skips far endpoints until the anchor moves near them, so old gaps on this save show as 'found later' after a pan; T-6767's tree saw the same banner. Leave it. What's left: the one probe on your build. Your hosted game on :6147 has 4 cores now (play.mjs status); place a segment, wait for any loading card to clear before the second click, pan far enough to move the anchor (more than 100 km at zoom 10 or deeper), and read the stand-in's drawn position each frame until the answer arrives: within 2 m. If the anchor can't be made to move in 2 tries, report the shape you need. Same Fate line.

**Call made mid-build, 12-17 00:13 (orchestrator, answering t6773's question 1):** Done: day-792 is hosted on :6133 (your tree) with 4 cores, ready. Use it for the two tries. Question: "Only :6133 nyc 1 core is present per play.mjs status. :6147 is gone. Can you host day-792 on 4 cores as last time? I would use that for the two tries since the previous one-core setup timed out repeatedly. Otherwise I can reload day-792 on :6133."

Written against master (52ed039a5 era, 12-16) from notes/T-6766-diagnosis-2026-12-16.md and the code. Read-only; nothing
was run. Paths are under `trainworld/app/src/` unless they start with `trainworld/`. One landing, Astra (app code).

## Simplest model and invariant
- **Invariant:** every pending entry's positions are in the units of one anchor that the entry stores. What is drawn
  ahead is always the entries moved to the anchor in force. So a stand-in is drawn where it was placed, whatever the
  anchor, until a network holds it or it is refused.
- **Store once:** `Entry` (game/pending.ts) gets `anchor: Anchor`, the `anchor()` in force when its show was made.
  One helper, `atNow(e)`, moves `e.show` by `anchorShift(e.anchor, anchor())` (map/geo.ts) and sets `e.anchor = anchor()`,
  only when they differ. It runs at the one read point (`compose`) and before each write that merges new parts into
  a show (`pendingSent`, `pendingWord`). So one show never mixes two anchors. No hook on the anchor move.
- **Which entries can cross an anchor move:** only those still waiting for their network. An entry armed at or below a
  redraw state's number is cleared by that same state (`pendingTaken({ net })` in main.ts `onState`). Words after the
  move are built at the new anchor (patches carry `MapPatch.anchor`, `takePatch` refuses another). In practice that
  means click stand-ins and guesses (stamps, station boxes, editGuess parts). The rule still covers every entry, so
  nothing depends on that reading.
- **The redraw at the move:** the redraw state sets `anchor()` (clockClient.ts `atAnchor`) before `onState` runs.
  `pendingTaken` is already called with `net` just before `renderer.setNetwork`. It also recomposes when any map entry
  is at another anchor, so `setNetwork` builds the moved stand-ins.
- **Why nothing simpler works.** We could keep positions in mercator or lng/lat instead. Every `ahead()` caller,
  editGuess, and the renderer's ahead buffers would then change, for no gain over one stored anchor.
  We could also draw each entry with its own anchor's camera (gl.ts `localCamera`), as the demand views do. But the
  ahead track is joined into one buffer (lineAhead.ts `aheadParts`, `joinStrokes`), so each anchor would need its own
  buffer. Moving an entry costs its few points once per anchor move.
- **Word station boxes need no anchor on `applied`.** `EditWord.stations` has no producer in the worker (grep below); the
  page reads it in `wordShow` only. Every other word part is ids (edges, lines, stations hidden, colours). It is deleted
  rather than given an anchor.
- **Track rules:** 0 rows added, 0 removed. docs/track-rules.md says nothing on what is shown ahead.

## Changes
- **game/pending.ts**
  - `Entry`: `anchor: Anchor` (import `anchor`, `anchorShift`, type `Anchor` from ../map/geo, as game/trackZones.ts does).
    Set to `anchor()` where entries are made: `ahead`, `pendingSent`'s new entry, `pendingWord`'s new entry.
  - `Ahead.set`: the new show is at `anchor()`, so set `e.anchor` with it.
  - `atNow(e)` and `moveShow(show, dx, dy)` (new, private). `moveShow` returns a show with these moved:
    - `track` and `lineStrokes`, through network.ts `movedStrokes`;
    - `rawStations`, through lineAhead.ts `movedRawStations`;
    - `stations`, through lineAhead.ts `movedBox`;
    - `pieces` (x, y, z triples; z kept).
    Ids, looks, fields, cost and `buses` are untouched: bus routes are in pack units (busAhead.ts `routeLL`).
  - `compose`: `atNow(e)` for each entry with `map` before reading its show.
  - `pendingSent`: `atNow(e)` before `mergeShow(guess, e.show)`.
  - `pendingWord`: `atNow(e)` on an existing entry before `late` and `fromWord` are merged in. Both are at `anchor()`:
    `late` is read off the click map only when its patch was laid at `anchor()`.
  - `pendingTaken`: with `what.net`, also go on (map changed, `build` false) when an entry with `map` has
    `e.anchor !== anchor()`, so the composition is redone before `setNetwork`.
  - `wordShow`: drop the `stations` line.
  - Header comment: one line on the stored anchor.
- **map/network.ts**: `movedStrokes(s, dx, dy)` (exported). It repacks (T-4187) and adds (dx, dy) to `seg`, taken out of
  the `strokes` closure in `shiftNetCache`. `shiftNetCache` keeps its per-object memo and calls it, so the rule has one copy.
  Only `seg` holds positions drawn ahead: stamps strip `marks` and `chevrons` (trackDraw.ts, pieceAhead.ts), and ahead
  chevrons come from edges (renderer.ts `aheadChevrons`).
- **map/lineAhead.ts** (owns `RawStations` and `standInStations`):
  - `movedRawStations(r, dx, dy)`: `st` x and y every 3, `shape` mx and my every 4, `line` every x, y pair. `axis` is
    a direction and stays.
  - `movedBox(b, dx, dy)`: `lx`, `ly`, and each of `ways` (x, y, z triples, as stationGeometry.ts `heading` reads
    them). `way` stays: it is offsets from (lx, ly) (protocolState.ts `StationBox`).
- **workers/protocolState.ts**: `EditWord.stations` deleted.
- **workers/clockClient.ts** `toCurrentAnchor`: its dx, dy from `anchorShift(from, to)` (same numbers; one copy of the rule).
- **trainworld/docs/architecture.md**, the pending paragraph (beside "An undo is not drawn ahead across a move of the
  draw anchor"): each entry keeps the draw anchor its positions were made at and is drawn moved to the anchor in force [T-6773].

## Readers, from a search (owner in bold)
- `Entry`, its `show`, `compose`, owned by **pending.ts**: entries made at :201 (`ahead`), :286 (`pendingSent`),
  :378 (`pendingWord`); show written at :219 (`set`), :282, :382; read only inside pending.ts (`compose` :155-183,
  `priced` :305, `panelFields` :523, `cashShown` :543, `arm` :315-317).
- `Composed`, owned by **pending.ts**: aheadShow.ts:22 `draw` (`setAheadSink` :51), then renderer.ts:1029 `setAhead`.
- `ahead()` callers, all at `anchor()` when made: trackDraw.ts:132, :137; stationTool.ts:189, :211 (`atWord` ->
  `placedBox`, at word time), :224 (`set`); stationFree.ts:167; pieceAhead.ts:152; rebuild.ts:220 (edges only);
  links.ts:130, StationUpgrades.tsx:102, :182, CrowdingUpgrades.tsx:52 (cost only).
- `pendingTaken`, owned by **pending.ts**:422: main.ts:436 (`net`, just before `setNetwork`); clockClient.ts:1037, :1141, :1148 (rows, money).
- `pendingSent` clockClient.ts:1536; `pendingWord` clockClient.ts:1347.
- `atAnchor`, owned by **clockClient.ts**:985: :999 (states), :1174 (`trackAhead`, empty games only).
- `anchorShift`, owned by **geo.ts**:115: commuterView.ts:131, :1131; clock.worker.ts:1151; clockMain.ts:1008.
- `shiftNetCache`'s strokes closure, owned by **network.ts**:161-169; `shiftNetCache` called at clockMain.ts:1008.
- `toCurrentAnchor`, owned by **clockClient.ts**:430: :1376-1381, :1388.
- `EditWord.stations`, owned by **protocolState.ts**:715: read at pending.ts:396 only. Grep of workers/clockWord*.ts
  and clock.worker.ts finds no producer.
- `undoGuess` (pending.ts:344) already refuses across an anchor move; unchanged.
- clickMap.ts `clickNetIn` (:65) re-lays later patches on a new network without an anchor test. This is safe by order:
  the worker sends the redraw state before any patch made after the move, and `takePatch` refuses a patch at an
  anchor the page isn't on. No change here.

## Deletes
- `EditWord.stations` (protocolState.ts) and its read in `wordShow` (pending.ts).
- The copy of the strokes shift inside `shiftNetCache` (now `movedStrokes`).
- The hand-written dx, dy in `toCurrentAnchor` (now `anchorShift`).

## Not in this landing: tool state (a separate task)
The track tool's points also outlive an anchor move: `tk.flying` pts (tools.ts:87; pushed trackDraw.ts:157; read by
`ownTrackOut`), `tk.clicked.onward` lx/ly (:115, has lng/lat beside them), `tk.start` (:79), `tk.lastPreview` and `tk.bent`
(:108, :111; `toCurrentAnchor` moves a preview as it arrives, not afterwards).
Different owner (Tools), and none of them is the placed track she saw vanish. Without a fix, a far pan in the middle
of a run can draw the ghost off its start, and a click on a segment not yet answered can miss it. The map click itself
still waits (T-6766 L1). Proposed follow-up, worth doing only if mid-run far pans happen: line edit-speed, "Track
tool's in-flight points follow an anchor move". Goal: after a far pan mid-run, the ghost still starts where the run
ends. Unsure it is worth it: file as an ack.

## What the player will see
On a big save, track placed right after a long pan stays where it was placed until it is built, instead of vanishing
for the seconds the game takes to redraw the map. The same goes for a station box placed then. Nothing else changes.
No new player text. Changelog: one item, area track, `--fix`: "Track placed right after a long pan no longer
disappears until it shows up".

## Not asked for
Nothing.

## Edit time and derived state
- **Edit time ok.** `compose` already walks every entry. The move is the entry's own points, once per entry per anchor
  move. No scan, no per-edit or per-preview work in the normal case: `atNow` is a single comparison.
- **Derived state: none.** `Entry.anchor` is the unit of `Entry.show`. They are written together: at creation, in
  `Ahead.set`, and in `atNow`. Nothing else reads it.

## Production files
- trainworld/app/src/game/pending.ts#Entry#ahead#pendingSent#pendingWord#pendingTaken#compose#wordShow#atNow#moveShow
- trainworld/app/src/map/network.ts#shiftNetCache
- trainworld/app/src/map/trackStrokes.ts#movedStrokes (check finding 1: network.ts is worker-only, so the shared helper lives here)
- trainworld/app/src/map/lineAhead.ts#movedRawStations#movedBox
- trainworld/app/src/workers/protocolState.ts#EditWord
- trainworld/app/src/workers/clockClient.ts#toCurrentAnchor
- trainworld/docs/architecture.md

## Done command, test, fixture
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change fix`; one changelog item.
- **One game run, her save, master first, the same probe.**
  - The save: artifacts/trainworld/scratch/t6766/fetched/trainsworld-north-america-day-792.save.
  - Use your own Vite with `play.mjs start <save> --cores 6`. Dev Vite runs the I5 sweep, which lengthens the
    worker's waits, as on 8800.
  - Probe in your scratch (`play.mjs do --file`). At zoom 10 or deeper, move the camera more than 100 km
    (`ANCHOR_REACH_M`) to open ground. At once, draw two segments with the track tool (`act.press`, Shift on the first).
  - Log each animation frame until the drawn network holds both edits:
    - `anchor().version`;
    - for the renderer's ahead track, its first segment end turned to lng/lat with `toLngLat` at `anchor()`;
    - its distance in metres from the first click's lng/lat.
  - **Must show:** on master, the distance jumps past 100 km on the frame the anchor version changes (the bug). With the
    change it stays under 2 m on every frame, and the segments are in the network afterwards.
  - **Stop rule:** if master shows no anchor change before the words in 2 tries, the trigger was not met. Stop and report
    both logs; don't widen the probe.
- Orchestrator at landing: checks/t4214-waiting-clicks.mjs and checks/t4170-one-path.mjs (the pending paths).
- **Budget:** App logic (typecheck and one game run on both builds; no benchmarks). Her save loads slowly (L1's run
  took minutes): one start, two calls.

## Estimate
- About +70 / -25 lines. Similar: T-6760 (+111/-47, Astra, 26 min); T-6766 L1's runs on this save (Astra, 9 min of code,
  slow loads after). **40-50 min**, most of it the save's load and the two probe runs.
- Overlap: T-6766 L2 rewrites `Composed` and `pieces` in pending.ts. Land this first; L2 keeps `Entry.anchor` and `atNow`.

VERDICT: simplest
