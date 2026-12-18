# T-6772 plan: the street-snap ghost keeps up with the pointer

Written 12-18 against master aa342a5d1, from notes/T-6772-diagnosis.md and the code as it is now. Nothing here was run.
Revised 12-18 for the Neon check's three gaps and its edit-time point (notes/T-6772-check.md sections 2 and 5).
Scope (the orchestrator's): the diagnosis's parts 1 and 2. Its part 3 (one turn search per segment start) is out unless
step 0 below shows the search is the big cost; then it is a follow-up, not this landing.

## Simplest model and invariant
- **Invariant: the street ghost only ever waits on work for the pointer's newest spot.**
  - (a) A preview the ghost waits on (street and real snap) is never held back by T-4142's rest. That rest exists to keep
    the clock worker at a third of a core while trips calculate (notes/T-4142.md: unpaced previews took Asia from 47 to
    3-18 fps), and it costs nothing only where the page lays the ghost meanwhile (`tangentTo`, `drawGhost`'s bend). Street
    and real snap have no page-laid ghost (`tangentTo` excludes both), so for them the rest is pure lag.
  - (b) The newest spot's street search and fit start while an older spot's preview is still out. The pointer waits
    only while the router is fitting (T-3263's reason: dropping a fit at every move left the ghost behind for as long as
    the pointer moved). Previews still go one at a time through the client's slot, answered in the order asked.
  - (c) What the street snap has on the map says which spot it is for, stored once: `StreetSnap.shown` becomes the kind
    plus that spot's seq. A route answer draws unless what is shown is a newer spot's route, red line or ordinary
    segment ("none"). The street-line stand-in never blocks a route: it is only a placeholder (T-2996), and if it
    counted, a sweep on a fresh segment would replace it with a newer line at every move and no fitted route would
    show until the pointer stopped (Neon check gap 1). This lets (b) keep T-3263's point (an answered route still
    shows) without an older route drawing over a newer refusal.
  - (d) Nothing asked before the snap was dropped draws after it. `drop` without `keep` (segment placed or dropped,
    `begin`, the switch off or a profile change through `setOn`, which leaves `from` set) records the seq it dropped
    at; a preview answer for a spot at or below it never draws (Neon check gap 2).
- **Ghost step after the change:** about max(preview, search + fit) instead of search + fit + preview + rest (rest =
  2x the preview, 50-250 ms, while trips calculate).
- **Why nothing simpler works:**
  - Part 1 alone still adds search + fit + preview end to end; part 2 alone still waits 3x the preview during a calculation.
  - Lowering `PREVIEW_CALC_REST` for everyone gives back T-4142's frames on the plain track tool, which needs no help.
  - Laying the street ghost on the page (the searched street line moving with the pointer, as the bent ghost does)
    would keep the rest, but it changes what she sees ("Not asked for").
- **The flag is "the ghost waits on this answer"**, set by the caller. That is the honest seam: only the caller knows
  whether the page draws something meanwhile. `requestPreview`, edge, node and box drags keep the rest as today.
- **Track rules:** none touched (preview pacing and ghost ordering are app plumbing). Rows added 0, removed 0.

## Changes
- **app/src/workers/clockClient.ts**
  - `ClockClient.preview` takes a third argument, `ghostWaits` (default false).
  - The previews slot (`previews`, a `Newest`) carries the flag with each waiting request. Every place that parks or
    re-sends a waiting preview passes it on: `ask`'s busy branch, its rest timer, and the `answered` re-send in
    `case "preview"`.
  - `ask`: a request with `ghostWaits` waits only for the idle spacing (`previewSentAt + PREVIEW_MIN_MS`), never for the
    calculating rest. The rest is still worked out when an answer comes (`case "preview"`) and applies to every other preview.
  - `ask` keeps one rest timer, always for the newest request: it clears any pending `previewTimer` (and the parked
    entry) before deciding, then either sends at once or parks this request and arms the timer for this request's own
    wait. Today every preview shares one rest, so a pending timer always outlasted a new ask; with two waits, an old
    timer could fire later and send a stale paced request after a street preview went at once (Neon check gap 3).
  - `previewEdge`, `previewNode`, `previewNodes` unchanged (paced).
  - The T-4142 comment above `PREVIEW_MIN_MS` says which previews skip the rest and why.
- **app/src/map/streetSnap.ts**
  - `shown` becomes the kind ("route", "line", "red", "none" for an ordinary segment's ghost) plus the seq of the spot
    it was drawn for, or null with no segment. One private helper sets it; `display`, `redLine`, the line stand-in in
    `ask`, and the "far" branch go through it. `tag` reads the kind as now. The stand-in in `ask` still draws only
    where no route shows, as now.
  - `move`: a spot in "preview" no longer parks the pointer in `next`. Only "fit" does.
  - `answer`: once a spot leaves "fit" (preview asked, or refused as too tight), a parked `next` goes at once instead
    of waiting for the preview (`finish` keeps doing it for the other endings).
  - `fit`'s preview callback: asked with `ghostWaits`. It draws when its spot is above the last drop's seq (d) and
    `shown` allows it (c). It finishes the spot (waiters, phase "done") only when that spot is still `this.spot`.
    `last.previewMs` is still set only for the current spot.
  - Two numbers on the snap: the newest seq it has a preview out for (set at the ask, cleared by that spot's answer;
    a newer ask overwrites it, and answers come in the order asked) and the seq of the last drop without `keep`.
  - `drop`: with `keep` (a newer spot takes over), the client's preview is left alone. The newer spot's own ask
    replaces anything waiting, and the in-flight answer may still show. Without `keep`, it calls `dropPreview` whenever
    the snap has a preview out, whatever the current spot's phase (today only when the current spot is in "preview",
    which misses an older spot's preview while the newest is fitting), clears that number, and records the drop seq.
  - The doc comments on `next` and in `move` (T-3263) say the pointer waits only on a fit.
- **app/src/map/realSnap.ts**
  - `answer`'s preview (the route's first price) is asked with `ghostWaits`. `reprice` (road tiles landed: same ghost,
    new price; tiles land in bursts) stays paced.
  - RealSnap drops its spot at every move and searches only after a 120 ms rest, so part 2 does not apply to it.
- **docs/track-and-service.md**, the street-snap paragraph: "A route being fitted or priced is finished and shown, and
  only the pointer's newest spot is asked next (T-3263)" becomes: a route being fitted is finished first; while one is
  priced, the pointer's newest spot is searched and fitted, and an answer for an older spot shows only if nothing newer has.
- **docs/architecture.md**, "Previews" bullet: one clause on T-4142's rest while trips calculate, and that previews the
  ghost waits on (street and real snap) skip it. The rule lives only in a code comment today.

## Readers, from a search
- **`ClockClient.preview`** (one owner: clockClient.ts): trackDraw.ts:351 (`requestPreview`, stays paced);
  streetSnap.ts:428 (`fit`); realSnap.ts:333 (`reprice`, stays paced), :452 (`answer`).
- **Shared `ask` and its slot** (clockClient.ts): `previewEdge` :1548, `previewNode` :1553, `previewNodes` :1557
  (callers edgeEdit.ts:165, nodeDrag.ts:183, blueprintBox.ts:471; all paced); slot use at :1349, :1594-1613; `dropPreview` :1571.
- **`previewRestUntil`** (clockClient.ts): set :1335, field :1583, read :1600.
- **`dropPreview` callers:** blueprintBox.ts:256, :493; edgeEdit.ts:125; nodeDrag.ts:200, :218; tools.ts:707;
  realSnap.ts:356; streetSnap.ts:314 (the only one this plan changes, with `keep` only).
- **`StreetSnap.next`** (streetSnap.ts only): :97, :232, :238, :241, :309, :336-339.
- **`StreetSnap.shown`** (streetSnap.ts only): :103, :259, :319, :327, :346-347, :387-388.
- **`StreetSnap.drop` without `keep`** (streetSnap.ts only): `setOn` :168 (leaves `from` set), `begin` :192, `reset` :297.
- **`StreetSnap.phase` outside:** checks/lib/reads.mjs:514 (`drawing` read); checks/lib/actions.mjs:241 waits until
  street is not in search, fit or preview. Still right: `phase` names the newest spot, which ends in done or none.
- **Tools' show callback** (tools.ts:284-290): `showPreview` for a route, else an ordinary segment's ghost. Unchanged;
  it is why "none" needs a seq (an older route must not replace the ordinary segment's ghost).

## Deletes
- Nothing removed. `next`'s hold during "preview" goes (one condition in `move`).

## What the player will see
With Snap to streets (tram) or Snap to roads (rail), the ghost follows the pointer about as fast as one preview takes,
also while trips are calculating, where today it steps once per search, fit, preview and a rest of twice the preview.
Real-network snap prices a route a little sooner during a calculation. No new text, no changelog wording beyond one
`--fix` item in the track area ("the ghost follows the pointer faster while snapping to streets"). Frame rate while
street-snapping during a calculation may drop somewhat (more previews per second); the stop rule below bounds it.

## Not asked for
- Should the street ghost move with the pointer on the page, drawn from the street search the page already does,
  until the fitted route's preview lands (as the bent ghost does for plain track)? It would remove the remaining
  one-preview lag and let street snap keep T-4142's rest. The ghost would briefly follow the street's centre line
  rather than the fitted curves. Not in this build.

## Edit time
- No whole-world scan added on the page, no cache skipped, no work per edit.
- The cost of (a): while street-snapping during a calculation, each preview's whole-save `trial_light` work runs up to
  about 3x as often on the clock worker. What bounds it, besides the frame stop rule:
  - One preview in flight (`Newest`): the clock worker never takes more than its one core, the same load as drawing
    while no trips calculate. The demand workers are separate; they lose at most that one core's share of the machine.
  - A new street preview is asked only after its own spot's search and fit, so starts come at most once per
    max(preview, search + fit), never faster than the idle spacing (16 ms).
  - Only while the pointer moves to a new spot (4 px); a resting pointer asks nothing, so the extra load ends with the drag.
  - Edits are unaffected: they already wait behind at most one preview, with or without the rest.
- No extra bound is added: any rest for these previews is lag the player sees, and the frame rule measures the harm
  T-4142 fixed. The after-sweep also records how long the calculation took beside master's; reported, not a gate.

## Derived state
- `StreetSnap.shown`, now with the spot's seq, set in one helper wherever the snap draws.
- Two seqs on the snap: the newest preview it has out (set at the ask, cleared by its answer or a drop) and the last
  drop's. Both live in streetSnap.ts and change only in the ask, its callback and `drop`. Nothing persists.

## Production files
- app/src/workers/clockClient.ts#ClockClient.preview#ClockClient.ask#ClockClient.receiveMessage#ClockClient.previews#PREVIEW_MIN_MS (comment only)
- app/src/map/streetSnap.ts#StreetSnap.move#StreetSnap.drop#StreetSnap.display#StreetSnap.redLine#StreetSnap.ask#StreetSnap.answer#StreetSnap.fit#StreetSnap.tag#StreetSnap.shown#StreetSnap.next
- app/src/map/realSnap.ts#RealSnap.answer
- docs/track-and-service.md, docs/architecture.md

## Done command, game run, stop rules
- **Step 0, before any edit, on the worker's own Vite (master as in its tree):** `node trainworld/checks/play.mjs start
  berlin --port <its port>` (a new game; US packs are offline and no Port-au-Prince save is under "Her saves").
  - Build one line with `edits` (`{"across": [13.40, 52.52], "km": 2}`). Tram in hand, Snap to streets on, first click
    on a street in Mitte.
  - A probe (scratchpad, not checks/) hooks `overlay.renderer.setPreview` for ghost step times, counts frames by
    requestAnimationFrame, and per step reads `tools.street.last` (searchMs, fitMs) and `demandUpdating`. Take the
    preview's own time from post to answer: `last.previewMs` includes any rest.
  - Sweep the pointer about 1 km along streets at 60 Hz for 2.5 s, twice: idle, and right after an edit while trips
    calculate (split steps by `demandUpdating`).
  - The same calculating sweep with the plain track tool (no snap) gives master's T-4142 frame figure.
- **If median searchMs is larger than median preview time in step 0:** say so in the report as the follow-up for the
  diagnosis's part 3 (one search per segment start). Not built here.
- **After the edits, same game, same sweeps.** Stop and report the table if either holds:
  - median ghost step while calculating is not below master's from step 0;
  - frames while street-snapping during a calculation fall below master's plain track tool figure from step 0.
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change fix`.
- Budget: "App logic" (typecheck plus one game run; the before and after sweeps are that run). No benchmarks, no
  unit test: the rule needs a live map, and no test harness for the snaps exists.

## Goals
- No goal made less true; no refusal or rollback added. Serves Performance 2 (editing within 20% of 0.4.7): the task's
  goal is the ghost as quick as on v0.4.7.

## Estimate and builder
- Astra app-logic landings this week: T-6948 33 min, T-6951 4 min, T-6949 4 min (agent-tokens.jsonl). About 40 changed
  lines plus two sweeps: **40-50 min**. Builder: **Astra** (app code).

## Gaps, for the orchestrator to judge
- `requestPreview` to a node or beside track has no page-laid ghost either and keeps the rest. Its ghost end sits on a
  fixed node, so the lag shows less; unmeasured. File only if a player reports it.

VERDICT: simplest
