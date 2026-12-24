# T-7662 plan: a line's upkeep is what the player pays for it

Written 2026-12-24 from the code; nothing was run.

**The claim holds.** The player is charged the whole upkeep times `cs.upkeep.active` (`clockMoney.ts:222`), the part outside
inactive cities. A line's own figure comes from the track model (`edge_shares`, `wasm/money.rs`), which leaves nothing out. So a
running line that passes through an inactive city without stopping shows that track as its cost. The line panel, Lines tab, station
lists, edit note and profit achievements all read that figure. A bus route passing through has the same fault. A station there is
no problem for a running train line, which can't stop at it.

## Rule

What is built in an inactive city costs nothing to keep. The total is the lines' shares plus what no line uses. No exceptions.
"Where" is as now: track by its middle, a station by its own place, a bus route by the middle of each stretch of its road.

## What the player sees

Such a line shows less upkeep and more profit. The total, cash and the cities' figures stay as they are. Nothing changes in a
game with no inactive city. No string is added or changed.

## Model

Today the app takes a fraction off a total the model worked out whole, so the lines never hear of it. Instead the track model,
which already asks the app whether a stop is in an inactive city (`track/inactive.rs`), asks the same of what it charges for. Its
total and line shares then agree, and the app's fraction is deleted. (Sending each line's free part
from the app instead would be a second sum to keep in step after edits.) The app keeps the split of the total between cities (`upkeepSharesFor`) and the per-piece figures for hovers (`edgeUpkeepHere`,
`nodeUpkeepHere`). They use the same city outlines, through `placeAt`.

Edit time: with no inactive city, one check for "none" per piece an edit names. With some, one question to the app per such piece;
the app remembers each place's answer. No new pass over the network.

## Steps

1. `inactive.rs`: `inactive_at(x, y)`, used by `stops_inactive` too.
2. `wasm/money.rs`: `edge_upkeep` gives None for track whose middle (between its two nodes, with `wrap_dx`) is inactive.
   `upkept_station` and `upkept_port` are false for one there. `edge_shares`, `node_unit`, `edge_now` and `node_now` follow.
   `Network::upgrade_upkeep_by_node` (`net/costs.rs`), which `line_upkeep` reads, leaves out a building with no constructed station
   whose first corner is inactive, the same rule as `empty` in step 3.
3. Upgrades, passages and buildings (`kept.rs` `upkeep_now`) are summed as whole prices today. Sum each station's kept
   part (`up`) where the station is upkept instead, ports apart, plus `empty` (a building with no constructed station), which counts
   only if its first corner is active. Then `NodeK::ups`, `NodeK::port`, `Kept::own` and `Kept::at_ports` go, and
   `Network::upkept_upgrades_value` if nothing else reads it.
4. Buses: `LineK::paid`, the share of the route's road outside inactive cities, worked out in `line_units` (kept until the route
   changes) for blueprint lines too, which `Blueprint.tsx` prices. The road is cut as the app's `busKmByRegion` cuts it: pieces of 200 m
   or more between route points, each by its middle. `bus_km` is multiplied by `paid`, as the track's km leaves out free track. `bus_upkeep_with` takes it, at its three callers. New export `bus_paid_share(line)`; the app's bus row carries it as
   `paidShare`, absent when 1. `stretchMoney.ts` and `Blueprint.tsx` read that, and `busUpkeepShare` is deleted.
5. App: delete `active`, `charged` and the resend of money when `active` moves. `upkeepSharesFor` returns the shares alone, so
   `regionMoney.ts:56` drops its `.shares`, and `cs.upkeep` is the shares. `inactiveAtLoad` keeps `dropEmpty` and still sets them;
   its `sendMoney()` goes, since the `sendState()` just before it carries the same money (`clockMain.ts:785`). `MoneyState.upkeep` keeps only `total`, since nothing reads
   its other nine fields.
6. `placesUsed` also counts the cities a bus route's road passes (the keys of `busKmByRegion`, "" as none) and each building's first
   corner. Otherwise `dropEmpty` could take such a city off the list after the model has priced it as free, and the figures would be
   wrong until the next load. The corners are in the model's metres, so `inactiveAtLoad` passes them in as lng, lat
   (`packLngLat` over `st.state.buildings`).
7. `docs/track-and-service.md` 6.5: one sentence on this. About 60 lines to come and 60 to go, without tests.

## Tests

Rust, in `service/inactive_tests.rs` (needs no track rule row):
- New: a line runs through an inactive city without stopping. It runs, its share falls by its part of that track, the shares plus
  the rest equal `upkeep()[0]`, and `kept_check` is empty after an edit. The same for a bus route.
- New: a station with an upgrade and a passage, in the inactive part, costs nothing. The passage's other half still does.
- New: a building with no constructed station costs nothing there, in `upkeep()` and `line_upkeep` alike.
- **Changed expected result, approved by this plan:** `stops_and_comes_back` line 42 has `off.upkeep() == on.upkeep()`. It
  becomes lower while off, and equal once back.

App, `moneyRules.test.ts`: the four checks on `.active` go (the Rust tests take their place). The check that the active
cities share the whole charge stays. New: `placesUsed` counts a city with only a bus route's road, or only a building's corner.
Then `agent_cargo.py test --full`, the typecheck, and one game run: `player-typical.save` with Tokyo inactive, as in notes/T-7505.md.
Upkeep is 158.300 $M a day there on master, and 194.545 with Tokyo back. If the save has no running line through Tokyo, the Rust test
covers that part; don't look for another save.

## Risks

- `upkeep()[1..]` becomes what is charged, not what is built. Only tests read it.
- Summing upgrades by station moves the total by rounding only (tests allow 1e-9).
- The model takes a middle on the map plane, the app in degrees. A hover could differ for a piece with its middle on a border.

## Landing

One landing, after T-7653, which changes `wasm/kept.rs`, `clockDemand.ts` and `protocolState.ts`. It shares `wasm/bus.rs` with
T-7544: one after the other. T-7505 is unreleased, so there is no changelog item.

## Production files

- trainworld/sim/src/track/inactive.rs
- trainworld/sim/src/track/wasm/money.rs
- trainworld/sim/src/track/wasm/kept.rs
- trainworld/sim/src/track/wasm/bus.rs
- trainworld/sim/src/track/net/costs.rs
- trainworld/app/src/game/regionRules.ts
- trainworld/app/src/game/regionMoney.ts
- trainworld/app/src/game/stretchMoney.ts
- trainworld/app/src/ui/Blueprint.tsx
- trainworld/app/src/workers/clockDemand.ts
- trainworld/app/src/workers/clockMoney.ts
- trainworld/app/src/workers/clockState.ts
- trainworld/app/src/workers/clockWorked.ts
- trainworld/app/src/workers/protocolState.ts
- trainworld/docs/track-and-service.md
