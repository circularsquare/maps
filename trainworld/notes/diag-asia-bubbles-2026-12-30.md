# No demand bubbles in the big Asia save, 2026-12-30

Sources: `trainsworld-diagnostics (73).json` (exported 15:30:06 EST, the newest in Downloads at 15:37), the save inside it,
code at 7e514953a. Session started 15:25:49, recorded 256 s, Cores Auto, 2 workers. (69) is another game (NYC start, no
inactive cities), so there is no working recording of this save to compare with.

## Cause: the cities she looked at are deactivated (T-7505)

Measured:
- The save's header has `inactive`: 168 cities, among them tyo osa ngo hij szo shg seo bei sha hon tai (Japan, Korea, China, Taiwan).
- 290 lines run in the save's `running` list, 297 lines in the game, 24 in the trip calculation. The 71 zones solved are the rest
  (Bangkok, Kuala Lumpur, Singapore, Hanoi and around).
- From 87 s on she was closer than zoom 8.5, where a city's own bubbles show. Every city in view then was osa, shg, ngo or szo,
  all on the list. She laid track there.
- In each of those records: bubbles "none", asking null, empty null, hidden false, tag null, card null. So nobody asked for
  bubbles. That is what `commuterView.ts` does for an inactive city (`if (!d.commuters || overview || isInactive(focus)) return unwant(focus)`).
- The list is not new: the kept trips of 2026-12-28 00:54 UTC also had 24 lines, none added or gone since.

Read, not measured (who picked them is not in the file): only the pick in the Cities panel plus "Save and reload" changes the list (docs/ui-panels.md, "Inactive cities").

Ruled out by the file: workers (2/2 ready, no restart, no error), packs (71 zones and 153 market packs open), memory (353 MB of 432),
queue, bubbles switched off (demand was "work", then "both"), trips off, a load failure. Zoom: at 8.5 and under one bubble per city
shows instead, and a deactivated one is plain gray.
First trips: network in at 42 s, first figures at 47-52 s, final at 60 s; one edit's pass final at 73 s. All done 14 s before she zoomed in.


## Why nothing said so

- `focusMissing` (game/cityBubbles.ts) needs `isActive(id)`, so `bubblesWaiting` is false and StatusTag returns null. Right as far as it
  goes (nothing is coming), but no other branch says why the map is empty.
- An inactive city is named only in: the Cities list ("Inactive"), the city's panel ("Inactive"), an inactive line's panel and hover,
  a note when an edit makes a line inactive, gray bubbles zoomed out. With bubbles on, close in, over the city: nothing.

States with bubbles or figures missing or stale, and what the player gets (StatusTag.tsx, loading.ts, read):

| State | Sign |
|---|---|
| Loading with the card up, or trips calculating after an edit | card, tag |
| Held while paused, pack failed, first bubbles late | tag |
| **City in view deactivated** | **none** (this report) |
| **Quiet whole solve after edits (T-2188)** | **none**; by design, demand.ts:732 says so. Here 193.2-205.9 s, 12.7 s |
| **Edits made, solve not started yet (`editsSettling`)** | **none**; up to 46 s between edit 17 and the pass (she kept editing) |
| Trips off (`tripsOff`) | no tag; not checked whether another note covers it |

The last three don't leave bubbles missing: the previous ones stay. Drift after the quiet solve is small (T-2188: under 0.01% in total).

## "Travel time to here" does nothing

Read: `placeTravelPin` (map/travelTime.ts) sets no pin when the city under the click is inactive, is water, has no city or is in a
realm not shown. The key then still says "Click a spot on the map". So over a deactivated city every click is dropped with no word.
Same root as the bubbles; it is not waiting for them. When it does wait for trips (`travelVersion` undefined), the key says
"Calculating travel times".
Not measured: (73) has no record of the mode, so which spot she clicked is a guess.

## The 426 in the console

- shonei-server sends 426 in one place: PUT `/trainworld/score/<game id>` from a page that isn't the published game (trainworld.go:750, code
  "unpublished"). The game sends that PUT from account.ts:550 and handles 426 at :566.
- "_core/3jihhipg2w88" is most likely Chrome's shortened "...core/3jihhipg2w88", from `trainworld/score/3jihhipg2w88`; the id has the
  form of a game id. No "_core/" path exists in the server, the game, or the built app.
- 8800 calls the live server without `?acct=live` in the address when it was given once: account.ts keeps it in localStorage
  (`?acct=off` forgets it). So she is probably signed in on 8800 from an earlier visit.
- Nothing in the bubble or trip code reads it. Harmless and expected on a local build. No request was sent to the server for this.

## Earlier tasks, and master since

- T-7505, T-7848, T-7817 (deactivating, gray bubbles zoomed out) are done; none covers a sign close in. T-7919, T-8385, T-8323, T-8327,
  T-1493 are about loading and calculating. No open double found by grep. T-8482 (travel mode follows the mouse) touches the same travel code.
- Since 7e514953a: no change to StatusTag, cityBubbles, inactiveCities, travelTime or travelState. commuterView has 4 changed
  lines (180 degree shift), unrelated.

## Fix

Rule: with bubbles or travel times on and a city in view that will never get any, say why.
- One computed beside `focusMissing` in game/cityBubbles.ts: the inactive city in view, when bubbles are on and not zoomed out.
- ui/StatusTag.tsx: a branch for it after the failure, waiting and calculating ones, no bar. Text naming the city.
- map/travelTime.ts, travelState.ts: a refused spot sets `travelStatus` to the reason (deactivated city; the rest one general text). With T-8482.
- i18n/messages/en.json, docs/ui-demand-views.md.
Draft text for review: "Osaka is deactivated", hover "Activate it in the Cities panel to see its trips".
