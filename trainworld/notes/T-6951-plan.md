# T-6951 plan: zone arrivals tell the network's readers only when one of their answers could change

**Call made mid-build, 12-18 00:50 (orchestrator, answering t6951's question 1):** Try play.mjs reload berlin once more and run your do in the same call if play.mjs allows chaining (how-to at its top). If status still says no game open, report Code written with the game check left, and paste play.mjs's exact output lines for the reload and the status: play.mjs changed an hour ago (T-6940, readiness and refused-load messages), so this may be a play.mjs bug I need to fix. Question: "play.mjs reload berlin succeeded then play.mjs do and status report no game open on 6176. Can you restore the hosted game for the Berlin check or should I report code written with the game check left? I prefer restoring it for verification."

Written against master 2d59288dc by p6949 (read-only). Profile: notes/T-6946.md cause 3. Nothing here was run.

## Model and invariant
- **Invariant: `zonesIn()` (and the page's `zonesLoaded`) moves only when a batch of boundaries can change an answer a
  network reader was given.** A settled answer (`placed` entry with `at = -1`) never changes; only a stand-in can. So a
  batch bumps it only if `placeAt` gave a stand-in to anyone but the view since the last bump.
- Today every 250 ms batch bumps it and every listener redoes the whole network (money for all lines, region shares,
  achievements, lists, transit modes, Cities, the demand resubmit). Over new ground the only asker is the view
  (zoneFocus's `placeAt` of the centre, `zonesInBox` for nearby zones); her network's places are all settled.
- The view still needs every batch: zoneFocus re-places the centre and the nearby zones on each. So zonePlace keeps a
  private count of every batch (`landed`), which keys the stand-in entries of `placed` and drives a raw listener list
  (`onBoundaries`) that zoneFocus uses instead of its `zonesLoaded` effect.
- Why not the suggested spatial test (an arrived zone holds a built station or node): network readers also place edge
  midpoints and 200 m pieces of bus routes (regionMoney.ts:76, regionRules.ts:141, :191), which can lie in a zone that
  holds no node; a stand-in there would never be corrected. The stand-in flag covers every place by construction.
- A missed `view` flag is safe: a caller that forgets it gets today's behaviour. Worker threads have no view caller, so
  they keep today's rule minus empty batches. Track rules rows: 0 added, 0 removed.

## What the player will see
Panning over ground not seen yet no longer hitches each time zone boundaries arrive. Names in the top bar and nearby
bubbles update as before. Not asked for: nothing.

## Readers (grep; one owner: game/zonePlace.ts)
- `zonesLoaded` (network, unchanged contract): money.ts:119, regionMoney.ts:33, :55, achievements.ts:269, :345, :416,
  listScope.ts:57, :74, transitModes.ts:60, Cities.tsx:200, DiagramButton.tsx:52, diagram/view.ts:953,
  stationLife.ts:131 (peek). View: zoneFocus.ts:71 (moves to `onBoundaries`).
- `zonesIn()` keys: moneyRules.ts:98, :212, :333, pointsRules.ts:67, regionRules.ts:46, :207 (`midZone`),
  clockWorked.ts:84, :145; `stationZone` cache zonePlace.ts:103. `onZonesIn`: zones.ts:31, clockWorked.ts:92,
  demandClient.ts:332. `flushZonesIn`: demandClient.ts:606, demandClientCache.ts:406, :428 (bumps both counts).
- `placeAt` callers (default: network): achievements.ts:497, regionMoney.ts:76, :108, :116, :121, regionRules.ts:141,
  :210, tripView.ts:539, locate.ts:166, zonePlace.ts:106; view: zoneFocus.ts:37 only.
- Not through placeAt, read on the spot with no cache: `zoneAt` callers, `zoneUnsettled` (demandClientCores.ts:469 goes
  on to `stationFareCity` -> `stationZone`, which flags).

## Changes
- zonePlace.ts: `landed` (every batch) keys stand-in entries in `placeAt`; `placeAt(lon, lat, view = false)` sets a
  module flag when it returns a stand-in and `view` is false; the batch timer bumps `landed`, calls `onBoundaries`
  listeners, and bumps `arrivals` and calls `onZonesIn` listeners only if the flag was set (then clears it).
  `flushZonesIn` bumps both. File header: the rule in one sentence.
- zoneFocus.ts `startZoneFocus`: `placeAt(..., true)`; `onBoundaries(() => place(true))` replaces the effect.
- No doc states the every-batch bump (docs/zones.md:736 is about stand-ins, still true): no doc change.

## Deletes
- zoneFocus.ts's `zonesLoaded` effect.

## Production files
- trainworld/app/src/game/zonePlace.ts#placeAt#bumpLoaded#flushZonesIn#onBoundaries
- trainworld/app/src/map/zoneFocus.ts#startZoneFocus

## Done command and tests
- `npm run check --prefix trainworld/app`; `node trainworld/checks/play.mjs`: a fresh Berlin game, build a station in a
  zone whose boundary is not in (far from the start), the Stations list names its zone within a second; pan to a new
  city, the top bar names it. Gates `--change fix`. No unit test (one flag; the play check shows both paths).
- Timing (a Claude builder; `node <own scratch>/probe2.mjs` allowed for Claude only): scen3.json's `far-z9` (Kansas,
  zoom 9, below any anchor move) on artifacts/trainworld/perfbench/saves/asianita-day633.save after the trips card is
  gone, before and after in one run on its own Vite (function names unminified). Report frames over 50 ms, worst frame,
  and LoAF entries naming money/achievements/`submitNetwork`. Stop rule: none of those in after, worst below before.

## Estimate and builder
About 30 min of code plus ~20 for timing. Astra (app only). No function shared with T-6949 or T-6952.

## Plan check, answered
1. VERDICT: simplest (one flag on the answer that can change; the spatial node test misses edge and bus-route places).
2. edit time ok (an edit's readers are unchanged; batches with no stand-in cost nothing).
3. derived state: none new (`landed` is a counter like `arrivals`; the flag is cleared at each bump).
4. visible: as asked.
5. limits: ok (stop rule compares with before in the same run; no number removed).
6. gaps: none; goal P1 still untrue as a whole (this is a pan hitch, not an edit wait); held by other edit-speed tasks.
