**T-7124 review (tree t7124): it passes.** The key now goes all the way from the worker to the screen. No translated label is read back anywhere. English colours, merging and order are the same as before.

**1. No reader of the old names is left**

I searched `app/src`, `checks/` and `tools/` for `ROW_NAMES`, `EVERYDAY_NAMES`, `purposeLabel`, `LONGER_ROW`, `purposeNames`, `.names` on `purposes`/`bareFlows` messages, `PurposeTrips`, `.purposes`, `purposeColour` and the English row words ("Leisure", "Airports", "University"). Nothing reads the old ids.

Every place that sends or reads `purposes` / `bareFlows` and its `keys` field:
- `workers/demandProtocol.ts:683`, `:715` (the type)
- `workers/demandWorkerQuery.ts:275-276`, `:396-398`, `:475`, `:485` (all four sends)
- `workers/demandQueries.ts:1217` (bare branch); `:1243` pushes the `purposes` reply itself as a part, so its `keys` field type-matches `PurposePart`
- `workers/demandSums.ts:220`, `:254-262`, `:273`, `:280`; the sums worker gets the same `PurposePart[]` (`demandSums.ts:947`, `demandSums.worker.ts:19`)
- `checks/t066-worker-check.mjs:61`, `:65`; `checks/t325-bare-check.mjs:129`
- `checks/t149-worker-check.mjs:82`, `:94` and `workers/demandWorkerQuery.test.ts:49-56` read only `work`, `everyday` and `mask`. No change needed.

Readers of `PurposeTrips`:
- `purposeRows.ts`, `selectionTotal.ts:57-64`, `commuterView.ts:1158-1170` and `:1206`/`:1262`, `CommutersInspector.tsx:69`, then `PurposeBreakdown.tsx`.
- `trip.ts:745` `busiestPeriod` reads by position. It never read the name. See below.

Every `purposeColour` caller passes a `PurposeKey`:
- `DemandSelector.tsx:179`, `OneRider.tsx:129`, `PurposeSplit.tsx:56`, `TripGraph.tsx:60` and `:168` (passed as a function), `PurposeBreakdown.tsx:28-29`, `:33`, `:102-103`.

Same-named functions left alone, correctly: `shownName` in `realStations.ts:87`, `Leaderboard.tsx:95`, `CityInspector.tsx:95` and `stateRows.ts:876`, and `LONGER_ROW` in `sim/purpose.rs` and `pipeline/longtrip_fit.py`.

Saves and caches: nothing persisted holds `PurposeTrips`. `demandCache.ts:262`/`:291` stores the DemandView's `purposes` map, which was already keyed by PurposeKey. `commuterPick` is in memory only.

PASS

**2. Merged rows merge the same purposes**

- `ROW_PURPOSES` used to be `[key, membersOf(key) → names]`. Now `purposeRows.ts:50` filters on `shownKey(p.key) === key`. `membersOf` is the exact inverse of `shownKey` (`purposes.ts:29-33`), so school still takes university and nothing else changes.
- The "known" set at `:46-47` and the new-row key at `:69` (was `names[0]`, i.e. "School"; now `school`) are the same as before.
- `restRows` (`selectionTotal.ts:60`): university goes to school as before. A row with no entry gets `EMPTY` through `endOf` (`:21`), as the old undefined key did.
- `PurposeBreakdown.tsx:67-75` used to group by the translated label (school and university were both the school label). It now groups by `shownKey`: the same groups, in the same first-seen order.

PASS

**3. English colours, labels and order are unchanged**

- Before, `purposeColour("Work")` missed the `in COLOUR` lookup because of the capital W, and the regexes matched it to work's colour. The same held for School, Leisure, Errands, Airports, Medical and Attractions.
- English `purposes.intercity` is "Long trips" (`en.json:1904`). It matched no regex, so it came out grey `#8a817b`. Now `COLOUR.longer` is the same `#8a817b`. The grey row is still only the long trips row.
- Labels: `purposeName(shownKey(k))` gives the same `t()` keys `purposeLabel` used, including longer → `purposes.intercity` and university → `purposes.school`.
- The hovers in `coverage` and the four "not modeled" checks now test the key. In English they give the same results as the old regexes.

PASS

**4. Nothing new per frame or per edit**

Everything changed runs when a selection's rows arrive or when the panel renders. `purposeName` is one `find` over 8 entries per row, the same order of cost as the old switch. The `JSON.stringify` compare in `flowsBody` is unchanged.

PASS

**Not blocking**
- **Already there before this change:** `game/trip.ts:745` `busiestPeriod` picks rows by position (`f.purposes[0]`, `f.purposes[1 + k]`), not by `p.key`. It still works, because `flowsBody` writes work first and then the everyday kinds in order. But it is the same "derived from order" shape this task removes, and the rows now carry keys, so `f.purposes.filter((p) => shownKey(p.key) === key)` would remove the coupling. A possible follow-up, not this task's.
- **On the edge:** the wire `keys` list is always `EVERYDAY_KEYS.slice(0, purpose_count())`, and `mergeEveryday` (`demandSums.ts:278`) already reads `EVERYDAY_KEYS[kind]` directly. So the list carries only its length. Sending just the count would be a little simpler, but it is the plan's chosen rename and is harmless.
- **Not run, as the plan says:** `t066-worker-check.mjs` and `t325-bare-check.mjs` were edited but not run in the tree. The new t066 expected list matches `PURPOSE_KEYS.slice(1, -1)` (`purposeTable.ts:5`). The orchestrator still needs to run both checks once at landing.

VERDICT: PASS
