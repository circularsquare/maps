# T-7264 plan: walking transfer dots only join stations a transfer really links

From the Neon diagnosis in notes/T-7264.md (code reading, her Sao Paulo save day 926).

**Call before building (orch 10):** the Opus plan check (notes/T-7264-check.md, VERDICT: simplest, PASS with fixes) confirmed the cause against master and asks for four fixes; build them as part of this plan: one shared mapping of layout rows to (line, run) instead of a second copy; the reversed station order on the return run; the two existing tests it names updated for the new pair; and the cousin readers it lists. It also found Line 0's crowd timing got the fake feeders: the fix removes that too.

## Cause
`platformTransfersAt` (app/src/workers/demandQueries.ts) runs `Number(id)` on the layout row of an asymmetric line's return run (`id "<n>:back"`, `backOf`), which gives NaN; `Boarding::set_transfers` (sim/src/track/boarding.rs) casts it with `as u32`, which turns NaN into 0, so every transfer from a return run becomes Line 0, run 0, stop i, and `pulses()` walks riders from Line 0's stop, kilometres away. A second, passing cause: after a stop edit, stored stop indexes point at other stations until demand settles again.

## Invariant
Every transfer the boarding model holds names a real line, run and stop, and the two stations demand linked; a dot is drawn only when the live stops still are those two stations. Nothing non-finite is ever cast to an id.

## Change
- `platformTransfersAt`: a `backOf` row maps to `[Number(backOf), 1, i]` for its own stops (skip the shared tail `i >= n`), a non-finite id is skipped, and each pair carries its from and to station node ids (from `solve.layout` stops/back).
- `Boarding::set_transfers`: refuse non-finite entries; `Feeder` stores `from_node` and `to_node`.
- `Boarding::pulses`: skip a feeder whose live `stop_node` or target node differs from the stored pair. No distance cap (complex walks can be long and are real).

## Production files
- trainworld/app/src/workers/demandQueries.ts#platformTransfersAt
- trainworld/sim/src/track/boarding.rs#set_transfers#pulses#Feeder

## Tests
A Rust test: a transfer list with a NaN line id stores nothing for it; a feeder whose stop now resolves to another station emits no pulse. On her save (scratch/orchestrator/her-saopaulo-day926-2026-12-20.save), one screenshot at Palmeiras-Barra Funda: no dot trail from the southeast.

## What the player will see
Grey transfer dots walk only between stations a transfer really joins. The 2 km trail into Palmeiras-Barra Funda is gone, and no trail appears briefly after a stop edit. Changelog (fix): "Transfer dots no longer walk in from far-away stations."

## Size
Astra (app and sim), about 45 minutes.
