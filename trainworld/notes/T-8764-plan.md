# T-8764: city and outing populations solve on a second train set

Landing 1 of `T-4242-plan.md`, whose sections "Landings" 1, "Measured", "Derived state" and "Done command and checks" are the plan, checked in
`T-4242-check.md` and `T-4242-check2.md`. Anita's yes: 01-01 19:33. This file holds only this landing's files. Rust only, no figure moves, nothing
calls the twin yet. No new strings, no changelog item.

VERDICT: simplest

## Production files
- trainworld/sim/src/demand/everyday.rs#EverydayApi#EverydayPack(new)#twin(new)#beside#mem_into
- trainworld/sim/src/demand/api.rs#DemandApi#twin(new)

The twin's own bytes are counted in `everyday.rs#mem_into`; `demand/mem.rs` is held by tree boardstop and stays as it is.
