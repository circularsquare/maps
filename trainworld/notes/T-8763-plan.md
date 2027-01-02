# T-8763: demand can be told each line's weekend trains

Landing 2 of `T-4242-plan.md`, whose sections "Landings" 2, "Readers", "Derived state" and "Done command and checks" are the plan, checked in
`T-4242-check.md` and `T-4242-check2.md`. Anita's yes: 01-01 19:33. This file holds only this landing's files. Nothing turns the weekend on here:
`serviceFromSnapshot(s, weekend = false)`, and with false the network and its keys are today's to the byte. No new strings, no changelog item.

VERDICT: simplest

## Production files
- trainworld/sim/src/track/service/lattice.rs#demand_tph#weekend(new)
- trainworld/sim/src/track/wasm/schedule.rs#line_demand_tph
- trainworld/sim/src/track/wasm/service.rs#line_rest(new)
- trainworld/sim/src/track/wasm.rs#TrackApi
- trainworld/app/src/workers/clockDemand.ts#buildSnapshot
- trainworld/app/src/workers/protocolDemand.ts#SnapshotLine
- trainworld/app/src/workers/demandClientCores.ts#Service#serviceFromSnapshot
- trainworld/app/src/workers/demandPack.ts#packService
- trainworld/app/src/workers/demandProtocol.ts#ToDemand
