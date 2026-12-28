VERDICT: simplest

1. Simplest model: `farEnd` ([tripView.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tripView.ts#L552-L608)) gets shorter by unifying the all-purposes path with the existing `long` path (`pair`), deleting the mean-trip-end sort, `isFinite`, and 60 km check on `flowsOf.places`, and removing duplicate `placeOf` calls in `places()`.
   rule: each end of a trip tool click belongs to the city clicked, and the trips decide only whether to answer for a 6 km area or the whole city; exceptions: (1) a click outside every zone's boundary (+ 40 km `ZONE_REACH_M`) falls back to the nearest city centre within 60 km (`placeOf` keeps `FAR_PLACE_M`, [tripView.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tripView.ts#L565-L574)) — keep (clicks at sea or near a coast still find the nearby city).

   Answers to the specific questions:
   - **Does any useful click lose its answer?** No normal click does. The only master-non-null → plan-`null` cases are:
     1. Both clicks in the focused city, one > 600 m from any cell (and > 1 km from any non-zero cell so `snapToDemandCell` at [tripView.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tripView.ts#L71-L83) didn't snap — e.g. a lake or forest): today it wrongly answers for a neighbouring city within 60 km; after this it returns `null` ("One of the two places is outside the city's homes and jobs."). Uncommon.
     2. One click in the focused city's cells, the other in dead space (> 40 km outside every zone boundary and > 60 km from every city centre) while still ≤ 60 km from some city's mean trip end: `placeOf` is `-1`, so it returns `null`. Very rare, dead-space only.
     3. Border mismatch: one click within 600 m of a cell of focused city A, but `placeAt` ([zonePlace.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/zonePlace.ts#L90-L111)) assigns it to neighbour B, and the second click is in B (`pair` is `[B, B]` → `null`). Very rare, and already true for `long` filters.
   - **Both clicks in one city:** Both in focused-city cells never reach `farEnd` (`commute.outside` is false, [tripView.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tripView.ts#L406)). Otherwise (one click outside cells, or both clicks in another city) `pair[0] === pair[1]` returns `null` → `tripInspector.outside` ([TripInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TripInspector.tsx#L439)), or `noLongTrips` for `long`, and `OneRider` draws another rider ([OneRider.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/OneRider.tsx#L67-L71)).
   - **One click in a place without its own trips:** If the clicked far city has no trips yet with the near cell in `intercitySelection`, `flowsOf.zones` and `flowsOf.places` have no match for that city, so `farEnd` falls through to `places()` ([tripView.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tripView.ts#L582-L594)) → two 6 km areas or two whole places (`exploreMarket` falls back to `rowsAnswer` at [tripView.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tripView.ts#L518-L525)). If one click is in dead space (`placeOf === -1`), it returns `null`.
   - **Is the 60 km test at line 607 needed for anything else?** No. `flowsOf.places` has at most one entry per place ([demandSums.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandSums.ts#L140-L153)), dead space is already gated by `FAR_PLACE_M` in `placeOf` ([tripView.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tripView.ts#L568)), and dropping `dist(place) <= FAR_PLACE_M` only affects clicking the far edge of a > 60 km zone (keeping `(cell, whole place)` instead of falling through to `places()`).

2. edit time ok — `farEnd` is called only by `explore` ([tripView.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tripView.ts#L409)) and `riderTrip` ([tripView.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tripView.ts#L473)), never on track/station/line edits.

3. derived state: none — `pair` is computed locally in `farEnd` from `placeOf` with no cache or synced state.

4. visible: as asked — returning the existing `tripInspector.outside` message for a lake/forest click inside the focused city instead of a neighbouring city is a direct consequence of the fix, with no new string.

5. limits: ok — no fixed speed/memory stop rule, no penalty/rule/test limit removed, not a track rule.

6. gaps: three small fixes to include before/during build:
   - Check `pair[0] < 0 || pair[1] < 0 || pair[0] === pair[1]` at [tripView.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tripView.ts#L577) (not only `pair[0] === pair[1]`): otherwise a click in dead space (`-1`) with one end in the focused city still sends a wasted `intercitySelection` ask to the workers before `places()` returns `null`; with that guard, `places()` can also drop its `if (!(pa >= 0 && pb >= 0 && pa !== pb)) return null;` check ([tripView.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tripView.ts#L584)).
   - Update the stale comment on `FAR_PLACE_M` ([tripView.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tripView.ts#L541), currently "for a far place's mean trip end") once line 607 is removed, since it now applies only to city centres in `placeOf`.
   - When updating [ui-trip-explorer.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-trip-explorer.md#L157-L163) "Which ends", also fix its existing drift (it currently says the two ends' own 6 km areas come before the cell's far area/place, whereas `farEnd` tries cell → far area → far place → `places()`).
   - Readers (`farEnd`, `FAR_PLACE_M`, `FAR_ZONE_M`, `intercitySelection`), [cosenza.js](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7647/cosenza.js), allowlisted commands ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py)), App logic budget ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L118)), and master result + 2-try stop rule all check out.

## Goals

No goal tags on T-8113 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L136-L138)).
goals: none further away (checked all sections in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md)).

CHECK: PASS WITH FIXES
