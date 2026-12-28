# T-8113 plan: the trip tool answers for the city clicked

Written 12-28 by reading master b11793f8c. Nothing was run; the game was not repeated (T-7647's builder saw it twice in two just started Cosenza games).

**Proposal: build.** One function gets shorter.

**One case answers differently, with a sentence the game already has.** A click inside the focused zone but over 600 m from any home or job (a lake, a forest) today shows the trips to a neighbouring city. After this the panel says "One of the two places is outside the city's homes and jobs.", its text for a point with no answer. Same words as today, no new string.

## Cause
`farEnd` (map/tripView.ts) takes the far end from the trips worked out so far, not from the click:
- first the nearest 6 km area that has trips with the start, whatever city it is in;
- then the nearest *place* that has trips, by the average point of its trip ends, within 60 km.

In a game that has just started, Reggio had no trips from that part of Cosenza in the first answer, and Messina, across the strait, did. So Messina was the nearest place on the list. By the next ask Reggio was on it.

The same function already does it right for the holidays and longer trips filters: `pair` holds the two clicked places, and only their areas and places count. Its comment says "A nearby flow may belong to a different city from the one clicked."

## The rule
**Each end of a trip belongs to the place clicked. The trips decide only how closely that place can be answered: an area, then the place whole.**

## Changes, all in `farEnd`
1. `pair` (the two clicked places, `placeOf`) is worked out for every filter. Where the two are the same place the answer is null, as the filter has it now.
2. `matches` always asks for the clicked place.
3. The far place is that one, if it has trips. The sort by average trip end, its `isFinite` test and its 60 km test go. If it has none yet, `places()` answers, as it does now when nothing is found.
4. `places()` uses `pair`, so its own `placeOf` calls and its test for one place go.
5. The comment above it, and docs/ui-trip-explorer.md "Which ends": the far area and the far place are the clicked city's.

`placeOf` keeps `FAR_PLACE_M`: a click at sea still goes to the city whose center is nearest.

## Readers
```
farEnd        map/tripView.ts:409 explore (the panel), :473 riderTrip (a sampled rider's trip); both keep null and undefined as now
FAR_PLACE_M   map/tripView.ts:568 placeOf (stays), :607 (goes)
FAR_ZONE_M    map/tripView.ts:585 places, :605 the far area (both stay)
intercitySelection   map/tripView.ts:597, map/intercityView.ts:700 (unchanged)
```

## What the player will see
Click Cosenza, then Reggio, right after starting: the panel is about Reggio the first time. While Reggio's own trips aren't worked out yet it shows the two cities as wholes, and turns to the closer answer as they come in. Clicking near a city's edge no longer answers for the next city's nearest area.

Changelog: "fixed the first trip click in a new game sometimes answering for a neighboring city".

## Proof
Typecheck and gates. One game run with artifacts/trainworld/scratch/t7647/cosenza.js in a new Cosenza game: the first ask's far place is Reggio (master gave place 455, Messina), twice in two games. No new test: the function needs the workers' answers, and the rule is one filter.

If master's run no longer gives Messina in two tries, say so and land it on the code's reading.

Edit time: untouched. One question fewer to the workers in some cases, none more. Derived state: none.

## Production files
- `trainworld/app/src/map/tripView.ts#farEnd`
- `trainworld/docs/ui-trip-explorer.md`

## Waits for
Nothing. No open tree has these files.

## Estimate
20 minutes, Sonnet.

VERDICT: simplest
edit time ok
derived state: none
visible: as asked, plus the lake case above
