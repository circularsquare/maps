# T-7599 plan: setting stops on huge saves doesn't crash the game

From reading only (12-23): master, the tag v0.4.7.4, and the bytes of that release's track module. Nothing was built or run.
**What failed is known (memory ran out). What asked for the memory is not.** Step 1 finds it; steps 2 and 3 are right either way.

## The report

In-game 1798071765, v0.4.7.4, Chrome, 32 GB, about 7,000 stations, 478 lines, page open 5 minutes. Setting a line's stops is slow, the
game stops again and again, and the change is lost. The diagnostics end in `track model down after a panic`, `Rust panic in query:
unreachable`, `sim_bg-B08CvErh.wasm:wasm-function[1932]:0x2b5cf9`. No save came with it, and it is an anonymous report.

## Cause, first half: the track model ran out of memory

- `wasm-function[1932]` in that release (kept at `artifacts/trainworld/perfbench/dist/v0.4.7.4-own/assets/`) is 62 bytes: it stores
  its two arguments, loads a hook from a fixed address, takes a default when the hook is null, calls it, then `unreachable`. That is
  Rust's `rust_oom`, which runs when an allocation fails. The names are stripped, so this is by shape; notes/T-6513.md has the same
  failure with names on.
- It fits the text. A real panic leaves its message in `last_panic()`; `rust_oom` aborts without the panic hook, so only
  `unreachable` is left. An index or borrow panic, such as the ones T-4519 fixed, would have named its file and line.
- The module's memory has no maximum of its own (its memory section has only a minimum of 18 pages), so it either reached WebAssembly's 4 GB or Chrome
  refused to grow it. The report doesn't say which.
- **Why the game then stops for good:** the repair makes a new model in the same WebAssembly memory (`clockPanic.ts` `newModel`,
  `replaceModel`) and leaves the old one there on purpose. The memory is still full, so the rebuild fails too. T-6513 saw exactly this.

## Cause, second half: ruled out, and still open

- **Not T-6569** (over 4 GB on one edit of an old game, fixed 12-14, in 0.5.1). Its table is in `sim/src/track/gap_pass.rs`, added
  11-28 on master; v0.4.7.4 was cut from an older branch and has no such file.
- **Not slow growth over hours:** the page had been open 5 minutes.
- "in query" doesn't clear the stop edit: a stop click is answered first and its timetable work can be left owed, to be run by what comes next
  (`pay_owed`, `settle_owed`; T-4272). Which message ran it here isn't in the report.
- Normal size is far below the limit: the clock worker's module holds 257 to 289 MB on saves of 2,200 to 2,600 stations
  (docs/memory-breakdown.md). So one step asks for gigabytes; the save isn't simply too big.

## What is left (orchestrator, 12-24): steps 2 and 3 only

Step 1 is done (notes/T-7599.md): the read that filled the memory is gone since 0.5.0.2, so no table changes and no Rust test for one. Step 3 goes by the memory held: a failed allocation while the module holds 2 GB or more skips `rebuildModel` and goes to `stopModel`; under 2 GB the repair is tried once, as now, since the machine may have been short for a moment. Any second memory failure in the same session goes straight to `stopModel`. T-7628 (de08065ba) landed since this was written: read how it opens a game after lost graphics and keep the two apart.

## The fix

1. **Measure first (no code).** On master's build, open the largest converted saves in `artifacts/trainworld/perfbench/saves/`
   (`player-big.save` first) and any player save on disk of 5,000 stations or more. In node, straight on the track module: add, remove and reorder a stop on
   the 10 lines with most stops, then on the 10 that share track with most other lines; call `settle_owed` after each and read the memory's size.
   The size never shrinks, so a new module for each line shows which edit grew it. Do it at the save's own day and at day 4,000.
   - Any edit that grows it by over 300 MB is the cause or its cousin: fix that step so its tables follow what the edit
     touches, never days or every pair of lines. Write the step here before coding.
   - None does: the crash belongs to 0.4.7.4's code. Say so, close that part, and still do 2 and 3.
2. **The game says "out of memory" when that is what happened.** `heap.rs`: when `alloc`, `alloc_zeroed` or `realloc` returns null, keep the
   size asked for in a static number (no allocation there). Export `failed_alloc() -> f64`; the panic hook sets it back to 0, so
   a later real panic isn't misnamed. `clockPanic.ts` `panicWhy` reads it before `last_panic()` and answers `out of memory: N bytes asked,
   M MB held`, which `isMemoryFailure` already matches. This also ends the stale text T-6513 noted.
3. **No repair inside a full memory.** `clockPanic.ts` `repair`: on a memory failure, skip `rebuildModel` and go straight to
   `stopModel`. The stopped notice's Reload button (`ui/ModelStopped.tsx`) already opens the same game in a fresh memory. This saves the
   repeated freezes, not the last edits: those since the last autosave are lost, as today.
   Keeping them (write `kept` and the journal, then reload by itself) is a separate task; don't add it here.

## Production files

- trainworld/sim/src/heap.rs
- trainworld/sim/src/track/wasm.rs
- trainworld/app/src/workers/clockPanic.ts
- trainworld/docs/architecture.md
- whatever step 1 names, added to this list before it is edited

No new player text.

## How to prove it

- Rust: a test for the step that step 1 names, asserting its table's size on a small fixture late in a game, as `gap_pass_tests.rs` does.
- Unit test of `panicWhy`: with `failed_alloc` above 0 the text matches `isMemoryFailure`; after a real panic it is that panic's own text.
- Browser: `debug_panic`'s neighbours in `checks/t1007-panic.mjs`. Add a debug call that asks for more than can be given; the notice comes up
  once, nothing is rebuilt, Reload opens the game.
- Step 1's script again afterwards: the largest growth of any stop edit, before and after.

## What could go wrong

- A code path that survives a failed allocation (`try_reserve`) would leave the number set. The hook's reset covers a later panic; grep for such paths first.
- `heap.rs` serves the demand workers' module too. Export the number from the track module only, or its glue changes as well.
- Skipping the repair costs a player whose memory failure was brief (a machine short of memory for a moment) a reload. If wanted, try the rebuild once when the module holds under 2 GB.
- If step 1 finds nothing, don't call the player's crash fixed. The next report from 0.5.1 will carry the size asked for, and up to 1,100 characters of
  the trace (already in master, 2a98b3ade). **Missing until then: this player's save.** The report is anonymous, so nobody can be asked for it.
