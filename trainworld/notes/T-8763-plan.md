# T-8763: demand can be told each line's weekend trains

**Call made mid-build, 01-02 02:21 (orchestrator, to restsnap):** Good work, and small. Opus reviewed it: artifacts/trainworld/review/restsnap-T-8763-code-written-20270102021834094918-opus.md, read it whole. Both findings are right, fix them as it says. (1) demandCache.ts canonical names both new fields and adds them to the text only where present; you may touch that file, and the sentence in notes/T-8763.md is corrected. (2) The sim's one rule for 'moved for demand' also compares weekend rates, applied to the lines the weekend settle returns; no snapshot flag on the edits. You may touch world/history.rs and world/settle.rs for it. Tests, seen to fail first: a weekend-only edit marks its line for demand; one that moves no rate marks none; two networks that differ only in weekend trains have different texts with the parameter on and the same one with it off. Then the rest of the list: typecheck, filtered Rust tests (hours, weekend, settle, history), held-saves, edit-work typical and big, gates; the byte comparison with the parameter off on both real saves, before and after; and what rest costs per snapshot on the big save, in KB and ms, with the share of a weekend edit's whole wait that the extra snapshot adds. Over 3% of any edit's work comes back to me. trapped (T-8234) lands within the next hours in the same service.rs; rebase only when I say so. No test --full.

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
