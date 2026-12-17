# T-6766 diagnosis: blueprint track vanishes after a tool switch (her North America save, 63b2ceb0a)

Read-only, from the code (app code on the ahead/click-map path is the same on master and 63b2ceb0a) and her
diagnostics `Downloads/trainsworld-diagnostics (28).json` and `(29).json` (12-16 19:47 and 19:49). No game run.

## What the player's track goes through (track tool, then station tool)
1. Click: `map/trackDraw.ts segmentClick` stamps the ghost as the segment's stand-in, `ahead({ track: [stamp] }, { atWord: fromMap })`
   (game/pending.ts). Stored once, drawn from the stamp.
2. Its word (a few ms later): `pending.ts pendingWord` calls `fromMap`, which swaps the stamp for `{ track: [], pieces }`:
   the edge ids the patch added to the tools' map (`clickMap.ts patchFresh`). From here the stand-in is **derived**:
   every redraw (`map/aheadShow.ts draw`) rebuilds it from those ids, keeping a piece only if
   (a) `clickMap.ts openUnder` finds its id in the click view (drawn network + patches still laid), and
   (b) `edgeOf(clickWorld(), id)` finds its row in the click world (last state's rows + `patchLog`).
   A piece failing either is silently dropped (`aheadShow.ts draw`, `laid` flatMap; `openUnder` line 163).
3. The entry itself stays until the first network that arrived after the word (`pendingTaken({ net })`), correctly.
4. The station tool snaps on the same two stores: `stationTool.ts` reads `tk.pickNet` (= `clickNet`) and
   `clickWorld()` / `edgeOf(cw, h.edge)`. So **both of her symptoms (track gone, no station on it) are one fault: the
   click view/world lost the segment while the drawn network does not hold it yet.** The stamp kept at step 1 would
   still draw it; nothing keeps it.

The stores are reset by order, not by content: `clockClient.ts takeStateNow` (`setClickWorld(null)`, `patchLog`
filtered to `order > state`), `clickMap.ts clickNetIn` (patches with `order <= network`), and `takePatch` refusing a
patch at another anchor (then not laid at all: the station click waits up to 5 s in `toolWait.ts` and is carried out
on a map without the track). Which of these fires on her save is the one thing the code and diagnostics do not
settle (the diagnostics record no pending entries or click-map state). Everything else above is read from code.

## Why ~15 s on her save (from (29))
- Run at 287.9-289.5 s, station click 292.2 s: the station edit queued **5.1 s**, of which its timing names 0.55 s
  (a `blueprintQuote` question, 541 ms); clock heartbeat gap 5.5 s ending 303 s; the next network reached the page
  ~304 s. Track clicks to drawn network: about 15 s.
- Run at 343.7-347.1 s: segments 104-106 queued **6.4 s** behind unnamed work (0.6 s named), heartbeat gap 5.35 s,
  then 104 was refused and 105-106 with it (run ends; their stand-ins drop, which is correct for a refusal).
- So after every pause the clock worker blocks 5-6 s on work its laps do not name, plus blueprint quotes of 0.5-0.85 s,
  and the network holding the run comes after all of it. A stand-in that drops early is shown missing for that whole
  wait. Likely unnamed block: the quiet-moment autosave (`clock.worker.ts tick` -> `slots.ts autosave`, async, so
  outside the "tick" lap; fires `QUIET_MS` 1.5 s after the last edit, exactly when she stops to switch tools). Not
  confirmed; a lap around `saveBytes` would say. Worth its own task: it also delays every click after a pause.

## Commit
The derived stand-in is T-4214 stage E, `4a2ab2d37` (11-25); the order-based click-world reset is stage C,
`7306795f3` (11-24). Neither is a 12-15/16 landing. What made it visible is the wait on the big save, not a change in
which layer carries the track. None of T-6562/6563/6675/6701/6713/6717/6760 or the blueprint-node landings
(T-6564/6710/6702) touches `pending.ts`, `aheadShow.ts`, `clickMap.ts` or the stamp path.

## Invariant
Track drawn at a click stays drawn, and stays in the map the tools pick on, from its click until a drawn network
holds it (or the edit is refused). Nothing derived from the click stores may take it away.

## Simplest fix (store once)
- `trackDraw.ts segmentClick` / `fromMap`: at the word, store each new edge's row and points in the entry
  (`pieces` id -> { pts, row }), not ids to look up later.
- `aheadShow.ts draw`: draw stored pieces from their stored row; `edgeOf(clickWorld())` only for edges a later
  edit changed. `clickMap.ts openUnder`: a stored piece missing from the view is drawn, not dropped, unless a later
  edit's `hideEdges` names it.
- Click stores: `clockClient.ts takeStateNow` and `clickMap.ts clickNetIn` drop a patch only when the state taken
  holds its edges (check the ids it set are in the state's rows / `edgePts`), not by arrival order alone, so the
  station tool can place on the segment while the network is still coming.
- One generated check of the invariant after the fix (the stand-in's ids drawn or held by the drawn network at every
  `draw`).

## One measurement that settles the trigger
On her save at 8800, draw 3 segments, switch to the station tool, and log on every `aheadShow.ts draw` and every
`takeStateNow`/`clickNetIn`: `pendingNow().entries`, `aheadNow().pieces`, whether each piece id is in
`clickNet(renderer.net).edgePts` and in `clickWorld()`, and the kind (rows / network / anchor) and order of the state
just taken. The first draw whose pieces shrink, and the store that lost the id, names the trigger.
