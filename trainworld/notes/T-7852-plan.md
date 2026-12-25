# T-7852 plan: trains don't come back by themselves (T-7739 comes out)

Checked 12-25: `T-7852-check.md` (pass with two fixes to the checks, both in) and three reads (`T-7852-read-*.md`, nothing missed).

Anita, 12-25: "hm ok wait i think this 'line thats short of trains gets them back by itself once theres room' is a bit confusing for this reason. maybe it was just not worth doing this whole first come first serve thing. idk.", then, asked whether to take out only this part and keep T-7517: "ok idk. lets take out trains come back by themselvves." This replaces her 12-24 "when full track cuts should it revert: yes".

The fault that led here (notes/T-7852.md): the room a line leaves for a moment goes to waiting lines, so taking a stop off and putting it back cost 51 of 148 lines trains that live keeps.

**The rule**: no line gets more trains because of an edit to another line. A line that full track cut stays at what runs until the player raises it, resets it or undoes. That is T-7517 as live 0.5.1.1 has it: "Full track is first come, first served" in docs/track-and-service.md stays, and so does everything it says about cuts, new lines and the boxes.

Never released: T-7739 (25a8e83e4, 12-25) is on master and on 8800 only.

## What comes out
Everything 25a8e83e4 added, by hand, reading its diff file by file; not with a plain revert.
- **Sim:** the waiting targets on a line (`set`, `LineAsk`'s boxed rows, the map in net), `raise_waiting`, `room_grew`, `Begun::waiting`, `prev.waiting`, and the pricing that keeps returning trains apart from an edit's own cost. `world/settle.rs`: what only the return used goes; what was moved there from history.rs stays there (history.rs is held under 2,000 lines).
- **App:** the target in `ClockLine.rows`, `RowFigs`, `rowLimit` and both cells of the schedule; the string `schedule.goesBack` and its translator note.
- **Docs, wiki:** the paragraph "When room returns", the half sentence "and waiting lines share any extra room left after the edit" where only the return made it true (compare with the text before 25a8e83e4), the sentence in ui-inspectors.md, the paragraph in wiki/line-capacity.md and its read copy (through the wiki's own build).
- **Changelog:** the item c1133, "trains cut because the track was full come back when there is room again".
- **Tests:** the nine return scenarios and the test setups 25a8e83e4 changed only for the return (slot_tests, loop_way_tests, tram_tests, t1071_tests, listed in notes/T-7739.md) go back to what they were. Every other expected result stays: a changed one is a stop.

## What stays
- **Saves made on 8800 since 12-25 must open.** `sim/save-levels/T-7739.level` stays, and `LWT1` stays in `BLOCKS` as a read-only block (as `LBS1` and `LFR1` are): the reader steps over its numbers and keeps nothing. They open with the trains each line runs. No new level.
- T-7831's one notice with both costs (it uses `trains_bought`, which is older), T-7818's change to net.rs, wasm/edits.rs and history.rs (580f6f136), and T-7738's kept money (landing 1).
- The older, smaller loss that live has too (a line set by count whose last train waits takes room inside the settle): not in this landing.

## Production files
- trainworld/app/src/game/types.ts, trainworld/app/src/ui/inspector/schedule.tsx, trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json
- trainworld/app/src/workers/clockSnapshot.ts, trainworld/app/src/workers/protocolState.ts, trainworld/app/src/workers/stateRows.ts, trainworld/app/src/workers/stateRowsParts.ts
- trainworld/sim/src/track/capacity.rs, trainworld/sim/src/track/capacity/limits.rs, trainworld/sim/src/track/net.rs, trainworld/sim/src/track/net/service.rs, trainworld/sim/src/track/net/store.rs
- trainworld/sim/src/track/save.rs, trainworld/sim/src/track/save/blocks/late.rs
- trainworld/sim/src/track/wasm/edits.rs, trainworld/sim/src/track/wasm/money.rs, trainworld/sim/src/track/wasm/schedule.rs, trainworld/sim/src/track/wasm/touched.rs
- trainworld/sim/src/track/world.rs, trainworld/sim/src/track/world/history.rs, trainworld/sim/src/track/world/load.rs, trainworld/sim/src/track/world/settle.rs
- trainworld/docs/track-and-service.md, trainworld/docs/ui-inspectors.md, trainworld/wiki/line-capacity.md, trainworld/wiki/read/line-capacity.md, trainworld/changelog/next.json

One word outside the list: the `settle_with` call in the rebuild module loses its last argument, as it was before T-7739. T-7806's landing 2 holds that file (its ramps, other lines); change only that call, and name it in the report.

T-7853 changes `capacity.rs` (`display_kind`) and lands first: rebase on it.

## Checks
1. **One new load test**: a save with an `LWT1` block opens, every line runs what it ran when it was saved, and saving it again writes no `LWT1`. Extend an existing save block test. Make the bytes with master's code before the removal, or take a save made on 8800 since 12-25.
2. **The replay** of notes/T-7852.md (Hong Kong LRT 610's save, stop off and back, and the 51 lines): the numbers equal live 0.5.1.1's on the same clicks. The scripts (`r610.mjs`, `cmp.mjs`, `fin.mjs`) and live's figures (`cnt-live-hk.json`, `cnt-live-1..6.json`) are in artifacts/trainworld/scratch/t7836/p2/: copy them to your own scratch folder artifacts/trainworld/scratch/t7852/ and point them at your tree's WASM there (r610.mjs names .tw-snap's). LRT 610: 15, 13, 15.
3. The normal test run while working, `node trainworld/checks/edit-work.mjs <tree> --saves typical`, then once `--saves big`: no step above master's in the same run. The full Rust run after review.
4. One game run on artifacts/trainworld/review/detour-tour/saves/3-hong-kong.save, or the paused New York sandbox of notes/T-7739.md (if neither shows it in 2 runs, stop and report the shape you need): a line on full track, room freed by pausing the other line: its count doesn't move and its hover has no "Goes back to".

Edit time: less work than master (one settle fewer where a line was raised). Derived state: one table fewer. Rule rows: 0.
Estimate: 60 to 90 minutes, Claude Opus. Stop if anything beyond this list turns out to lean on the targets, and say what.
