# T-7264 plan: walking transfer dots only join stations a transfer really links

**Call made mid-build, 12-20 12:36 (orchestrator, to t7264):** The Sao Paulo save failed for a reason outside your change: Brazil's packs were rebuilt and wait for a joint solve (world data, freeze expected 14:30-15:30), so the market rows on master point at places the new packs lack. Brazil saves won't load until then. Check your fix on a non-Brazil save instead: the real NYC save (T-007-real-nyc.save) or another save with a line whose two directions have different stop counts. Show one thing: no transfer dot walks in from a far station, and a valid return-run dot still shows. One game run, one screenshot. The Sao Paulo check happens at landing after the Brazil sync. Then report with Fate: done if it holds.

**Call made mid-build, 12-20 12:41 (orchestrator, answering t7264's question 1):** Report now with the screenshot check as the one thing left; your NYC wait.final pass (109 lines, no backRun rows) goes in the report. I'll resume you with the game reopened by the runner. Two hosted games lost their play.mjs state within minutes of each other, and I'm looking into why. Question: "T-7264: the hosted game on 6142 loaded T-007-real-nyc.save and wait.final passed, 109 lines, no backRun rows. play.mjs status lost its state file during that wait and play.mjs do now says no game open on :6142. I cannot start a game per worker rules. Can you restore the hosted game for the screenshot, preferably on the NYC save, or resume me with a new one? I would check a valid ordinary run 1 dot and all drawn walks against demand pairs there."

**Call made mid-build, 12-20 12:52 (orchestrator, answering t7264's question 1):** Use the browser-only replay of the real worker pairs for the screenshot, no source edits. In your report, say plainly whether the mask-0 rejection also happens on master without your change (would a player on NYC see no walking dots at all?), with the exact steps or read that shows it, so it can be filed as its own task. Question: "NYC final has zero drawn transfers. Both workers return thousands of transfer pairs but mask 0 and popMasks, so unchanged transferParts rejects them before the fix runs. Should I report blocked or use a diagnostic replay of the real worker pairs with verified period coverage in the browser only? I recommend replay for screenshot plus flagging the separate mask bug. No source edits."

**Call made mid-build, 12-20 13:02 (orchestrator, to t7264):** Mid-build call (orch 12): fold the mask-0 rejection into this task, since it is the same function and the same dots. First one read on master's code path that confirms it (your NYC game is closed; reason from the code and your replay data if a run can't get cores). Then state the rule: a transfer pair whose worker reply carries mask 0 but whose population masks cover its periods counts as present. Fix it at the one place transferParts reads masks, with no second check elsewhere. Run typecheck and the affected tests, then report. One screenshot without the replay on NYC if the game reopens; say if it couldn't.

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
