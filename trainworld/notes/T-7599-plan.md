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

## What is left (orchestrator, 12-24): this replaces everything below it

Step 1 is done (notes/T-7599.md): the read that filled the memory is gone since 0.5.0.2, so no table changes. The query's name is already in the panic text on master. Two things are left.

**Rule: when the track model runs out of memory, the game stops at once and asks for a reload; it never rebuilds in place.** No size limit and no counter (the check of 12-24 showed a 2 GB line leaves out phones and 32-bit browsers, which run out well below it). A rebuild there puts a second copy beside the full one. A player loses the edits since the last autosave, as today.

1. **The memory failure has its name.** `sim/src/heap.rs`: when `alloc`, `alloc_zeroed` or `realloc` returns null, keep the size asked for in a static number (no allocation there). `sim/src/track/wasm.rs` exports `failed_alloc() -> f64` from the track module only (the demand module has its own). Reading it changes nothing; the panic hook and `newModel()` set it to 0, so a later fault isn't misnamed. `clockPanic.ts` `panicWhy` reads it before `last_panic()` and answers `out of memory: N bytes asked, M MB held`, which `isMemoryFailure` already matches. It is called twice on one panic, so it must give the same answer twice.
2. **No repair.** `clockPanic.ts` `repair`: on a memory failure go to `stopModel`, before the `if (preview)` branch. The notice and its Reload button (`ui/ModelStopped.tsx`) stay as they are. T-7628's reload after lost graphics is separate and untouched.

### Production files

- trainworld/sim/src/heap.rs
- trainworld/sim/src/track/wasm.rs
- trainworld/app/src/workers/clockPanic.ts
- trainworld/app/src/workers/clockPanic.test.ts (new)
- trainworld/app/src/workers/protocolEdits.ts (the debug call only)
- trainworld/app/src/workers/clock.worker.ts (the debug call only)
- trainworld/checks/t1007-panic.mjs
- trainworld/docs/architecture.md

No new player text.

### Proof (budget row: App logic)

- Master's result of `node trainworld/checks/t1007-panic.mjs` first (the builder runs it once in its tree before any change and writes the result here).
- `clockPanic.test.ts`: with `failed_alloc` above 0 the text matches `isMemoryFailure`, twice in a row; after 0 a real panic gives its own text.
- `t1007-panic.mjs` gains a debug call that asks for more than can be given: the notice comes up once, nothing is rebuilt, Reload opens the game. An ordinary panic is still repaired in place. This is the one game run.
- Done when that check, `agent_cargo.py test`, `agent_cargo.py wasm`, `npm run test:ts --prefix trainworld/app src/workers/clockPanic.test.ts`, the typecheck and `node trainworld/checks/gates.mjs --change fix` pass.

