# T-6766 plan: blueprint track stays shown, and pickable, after switching tools

Written against master 85e80f7de from notes/T-6766-diagnosis.md and the code. Paths are under `trainworld/app/src/`
unless they start with `trainworld/`. Nothing here was run. One landing, one worker run.

Calls from the plan check (orchestrator 19, 12-16, notes/T-6766-check.md item 5): (1) the `pendingTaken` variant applies the
same anchor check as `clickNetIn` (against the network's anchor version and the patch's), so an entry's old-anchor pieces are
never left drawn at shifted local coordinates; (2) the probe presses the station with `act.hover` + `act.press`, so it
verifies the placed station node on segment 2's edge from the settled world or log, not from `act.placeStation`'s answer.

## Simplest model and invariant
- **Invariant:** an edit's patch stays laid on the map the tools pick on (`clickNet` points, `clickWorld` rows), and a
  segment's stand-in stays drawn, until the drawn network (points, stand-in) or the state taken (rows) actually holds
  its edges, or the edit is refused.
- **Model: "held" is read off what arrived, not inferred from when it arrived.** Today three places drop by arrival order
  alone: `clickMap.ts clickNetIn` (patches with `order <= network`), `clockClient.ts takeStateNow` (`patchLog` filtered
  to `order > state`, then `setClickWorld` from the state), and `pending.ts pendingTaken` with a network (an armed
  entry's map part). A message that arrives after a word but lacks its edges takes the segment out of all three at once:
  that is both of her symptoms (stand-in gone; station tool's `tk.pickNet` and `edgeOf(clickWorld(), ...)` lack it).
- **The rule, one helper in clickMap.ts (`heldBy`), used at all three drop points:** a patch (or an entry's pieces) goes
  only when arrival order says the state or network holds it **and** its content agrees: every new edge id it set is
  there and every edge id it took out is not.
  - Ids that a later patch still laid takes out are not checked (a station cutting the new segment: the later patch owns
    those). Exemptions are worked out over all patches before any is dropped, so two held at once both go.
  - A network at another draw anchor than the patch's holds it by order alone (its points cannot be laid there).
  - Backstop: held by order but not by content for longer than pending.ts `ARMED_MAX_MS` (30 s, the entries' existing
    backstop, exported, no new number) drops it with a `console.warn` naming T-6766, as the entry sweep does.
- **Why not the diagnosis's stored rows in the entry:** with the patch kept, the row and points are already stored once,
  in the click map; the entry's `pieces` already holds the points (copied from `patchFresh` at the word). A copy of the
  row in the entry would be a second, hand-synced copy, and would miss a later edit's row change (a one-way toggle on the
  fresh segment) that `clickWorld` shows today. So `aheadShow.ts draw`, `openUnder` and `stationTool.ts` need no
  change: they read the click map, which now keeps the segment. `openUnder` then drops a piece only when a later patch
  took its id out, which is the "unless a later edit hides it" case.
- **Why not content alone (no order):** an edge re-set in place (new points or row, same id) cannot be told by id, and
  point equality between `clockPatch.ts` and the network builder is not promised (T-4401 merges).
- **Why not tag each state with the newest edit seq it holds:** the cleaner fact, but outside patches (station names,
  T-4506 re-pricing) have no seq, and it means proving the worker's follow-up machinery (`clockFollowUp.ts`
  `standAside`, `goesAhead`) reads the model once per state. If step 0 shows the worker posting a state that lacks an
  edit whose word went first, that is filed as its own task (line, title, context in the report); this page rule holds
  whatever the order.
- **Track rules:** no row added, none removed (nothing in docs/track-rules.md covers edits shown ahead).

## Step 0: show it dropping on master (about 15-20 min)
- Copy `C:\Users\anita\Downloads\trainsworld-north-america-day-792.save` into the worker's scratch folder; its own Vite
  on master's code; `node trainworld/checks/play.mjs start <scratch>\trainsworld-north-america-day-792.save --port <p>
  --cores 3 --timeout 170`. No `wait.final()` needed.
- One probe file (scratch, `play.mjs do --file`), no code edits: as checks/t4214-waiting-clicks.mjs does, import
  `/src/game/pending.ts`, `/src/map/clickMap.ts`, `/src/map/aheadShow.ts`, `/src/game/worldDiff.ts`; wrap
  `tw.client.receive` to log each message's kind, `orderOf`, seq, whether it had a patch, and for states rows/net/anchor
  version; wrap `tw.client.takePatch` to log its return. A `requestAnimationFrame` sampler logs per frame:
  `pendingNow().entries`, `aheadNow().pieces`, and for each piece id whether it is in `clickNet(tw.renderer.net).edgePts`,
  in `edgeOf(clickWorld(), id)`, and in `tw.renderer.net.edgePts`. Also keep page `console.error`s (DEV `checkPatched`
  "patched in, not in the state" is the same evidence).
- Actions: camera to open ground beside her newest track; `act.tool('track')`; three segments by `act.press` with
  `{ shift: true }` on all but the last (not `act.drawTrack`, which waits for each state and so hides the fault);
  `act.tool('station')`; `act.hover` then `act.press` on the middle of segment 2; `wait.until` the drawn network's
  version equals the world's and no entry is left (timeout 40 s); read the log and `act.placeStation`'s answer.
- **Read it:** the first frame whose pieces shrink while `tw.renderer.net` lacks the id names the store that lost it; the
  last message before it names the trigger (its order against the segments' word orders).
- **Stop rules:**
  - Trigger is a state or network taken after the word that lacks the segment's ids: build the fix below.
  - Trigger is `takePatch` returning false at the word (patch never laid; stand-in is the stamp): stop and report the
    log. The fix is laying the patch at the current anchor, a different change.
  - No drop on master in two runs: stop and report both logs. Do not emulate the wait by holding states in the page
    (holding reorders arrival and would create the fault being looked for).

## Changes
- **map/clickMap.ts**
  - `Patch` gets the anchor version of the network it was laid on, and its arrival time (`patchClickNet` sets both).
  - New `heldBy(has, order, set, gone, later)`: the rule above; `has` answers whether an edge id is present (a network's
    `edgePts`, or a world's `edgeOf`), so one test serves points and rows. Exported with a variant for pending.ts that
    takes a network and an armed order and uses the click map's own laid patches for the exemption.
  - `clickNetIn`: keep a patch unless `heldBy` the network; the rest as now (view reset, `rebuild` with what is kept).
  - Header comment: "A network set drops the patches it holds" (by order and content), replacing "that arrived before".
- **workers/clockClient.ts**
  - `takeStateNow`: `patchLog` keeps an entry unless it is a no-patch marker with `order <= state` (as now) or its patch
    is `heldBy` the new world's rows; the kept ones are laid again in order, as now.
  - `takePatch`: the `patchLog` entry carries its arrival time (for the backstop).
- **game/pending.ts**
  - `pendingTaken`: `net` becomes the held test for the network being set (from main.ts). An entry with `pieces` loses
    its map part only when that test holds its piece ids; any other entry as now (order alone). Export `ARMED_MAX_MS`.
  - Header comment: an armed entry's map part goes with the first network that holds it (order, and its edges for a
    segment's pieces).
- **main.ts** `client.onState` `put`: pass the held test for `s.net` to `pendingTaken`; call order unchanged
  (`pendingTaken`, `setNetwork`, `clickNetIn`, `aheadMapMoved`, `pendingNetIn`).
- **map/aheadShow.ts** `draw`: the invariant's check, DEV only, after the fix: every id in `c.pieces` not named in
  `c.hideEdges` is in `laid` or in the drawn network, else `console.error` naming T-6766 with the id and which store
  lacks it. Cheap (pieces only); stays, like main.ts `checkHeld`.
- **trainworld/docs/architecture.md** (the clickMap paragraph): "A state taken drops the patches whose edges it holds
  and lays later ones on it again; a network set does the same for the points."

## Readers, from a search (owner in bold)
- `clickNetIn` (**clickMap.ts**:66): main.ts:442.
- clickMap `patches` (**clickMap.ts**:30): :55, :68, :73, :80 (all inside clickMap.ts).
- `patchClickNet` (**clickMap.ts**:52): main.ts:424.
- `patchLog` (**clockClient.ts**:627): :821, :835, :851, :1021, :1022, :1078, :1338, :1348.
- `pendingTaken` (**pending.ts**:424): main.ts:436 (`net`), clockClient.ts:1024 (rows, money), :1143, :1150 (money).
- `ARMED_MAX_MS` (**pending.ts**:109): pending.ts:130.
- Unchanged API, read more often holding the segment now: `clickWorld` (stationTool.ts:62, :93, :483, :740;
  toolDelete.ts:41, :157; trackSnap.ts:27, :284; lineTool.ts:117), `Tools.pickNet` (tools.ts:412), `openUnder`
  (aheadShow.ts:32, :57, :66).

## Deletes
- The order-only filters in `clickNetIn` and `takeStateNow` (replaced by `heldBy`).
- The architecture.md sentence "drops the patches that arrived before it" (rewritten).
- Step 0's probe stays in the worker's scratch; nothing lands from it.

## What the player will see
On a big save where the network comes seconds after the clicks, blueprint track just placed stays drawn when she
switches to the station tool, and a station can be placed on it at once. Nothing new on screen. One changelog item,
fix (track area, `--fix`): blueprint track no longer disappears for a while after switching tools on a big map. No
player text.

## Not asked for
Nothing goes in the build. Idea for her: the station click still waits in the worker behind the 5-6 s block after a
pause (T-6767); the fix here does not depend on it, but she will only see the whole wait go once T-6767 lands.

## Edit time and derived state
- **Edit time ok.** Per network or state: for each laid patch, its new and gone ids looked up (Map lookup in `edgePts`,
  binary search in `edgeOf`). Patches are the edits since the last network, a handful. No whole-world scan in a loop.
  A patch kept past a state is laid again by `layPatch`, the same work later patches already get.
- **Derived state:** the click map stays derived from the drawn network plus the laid patches; what changes is only when
  a patch leaves. `clickMap.ts patches` and `clockClient.ts patchLog` are two lists of the same patches (an existing
  second copy, the clickMap header's "Pairs"); both now go through `heldBy`. Name it for the code-health review.

## Production files
- trainworld/app/src/map/clickMap.ts#clickNetIn#patchClickNet#heldBy#Patch
- trainworld/app/src/workers/clockClient.ts#takeStateNow#takePatch
- trainworld/app/src/game/pending.ts#pendingTaken#ARMED_MAX_MS
- trainworld/app/src/main.ts#onState
- trainworld/app/src/map/aheadShow.ts#draw
- trainworld/docs/architecture.md

## Done command, fixture, budget
- `npm run check --prefix trainworld/app`
- Step 0's probe again on the same save after the fix, in the same session as the master run: no frame where a piece
  leaves while the drawn network lacks it; the station lands on segment 2 (`act.placeStation` ok, its node on that
  segment's edge); no T-6766 `console.error`; no backstop warn. Report both logs' key lines side by side.
- `node trainworld/checks/gates.mjs --change fix`; `tools/changelog.py add` as above.
- **Fixture:** her save only (docs/test-scenes.md "Her saves": the orchestrator lists it if it is not there). No unit test:
  the rule is one helper with a probe on the real save.
- **Budget:** "App logic": typecheck and the game runs above, no benchmarks. The standing check nearest this is
  checks/t4214-waiting-clicks.mjs (patches and waiting clicks); the worker names it in the report for the orchestrator
  to run at landing.

## Estimate and builder
- Similar finished work: T-6717 (edit-speed, app logic, +62/-18) 13 min; T-6729 (fix, +140/-63) 46 min. This is about
  +70/-20 plus two runs of a big save (load about 1-2 min each) and step 0's reading.
- **60-80 min**, about 20 if step 0 stops it. Builder: Gemini Neon (track tool behaviour; `play.mjs` and `gates.mjs` are
  on its allowlist).

VERDICT: simplest
edit time ok
derived state: click map unchanged in kind; its two patch lists share one held test
visible: track stays drawn and pickable after a tool switch; one changelog fix item
