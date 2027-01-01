# T-8636 plan: one rule for home parking in the Trip panel

Starts once T-8615's landing 2 is on master: it adds `cell_home_park` (0 where nobody lives) to `sim/src/demand/trip.rs`.

- **A player sees:** in the Trip panel, a start where nobody lives (a park, an airport, an office block) gets no home parking, whether or not a station is in reach. Today the same start is charged up to 20 min of it when either end has no station in reach.
- **Change:** the branch for ends without a station calls `cell_home_park` like the other one. Look for any third place that charges home parking by cell and give it the same call.
- **Only the panel** uses this code: no rider's choice, trips or money change. Say so again from the code before changing it.
- **Test:** a start with no people and no station in reach: Parking is the pin's share alone, and equals the same start's with a station in reach; a start with people is unchanged.
- **Docs:** the sentence about home parking in docs/ui-demand-views.md loses its exception, if it has one. Wiki: none expected.
- **Changelog:** none (too small to notice).

## Production files
- trainworld/sim/src/demand/trip.rs: small
