# Edit speed, the guard: the same edit at one, two and four New Yorks

About 120 minutes, Gemini Neon, one landing (sim and worker). The page part is its own 45 minutes inside landing 8. Waits on nothing.
Design: notes/edit-independent-of-save-size-2026-12-14.md. Read only; nothing below was run.

## Model and invariant
**The same edit, with the same surroundings, runs each piece of code as often on a save four times as big.** The counts come from the compiler and from the JavaScript engine, so nobody places
counters and nobody can forget one.

**The rule that tells a scan from a search.** Each edit runs on NYC once, twice and four times over.
- A loop over the save grows by N, then by 2N. A search in a sorted list grows by 1 a call, then by 1 a call again.
- A block fails when its growth from two to four copies is over 1.5 times its growth from one to two, and over 16 runs.
- So no percentage is needed, and log-time lookups pass however often they are called.

## The fixture
- **A whole copy, made in Rust** from the loaded network: every table copied with its ids shifted and its places moved, then derived once. `TrackApi::clip` and `paste` won't do: they leave out bus and ferry lines, broken lines, buildings and kept stops.
- **No table can be left out:** the copier takes the network struct apart by name with no `..`, so a new table fails to compile until someone says how it is copied.
- **Enough of everything:** before copying, the seed NYC gets at least 20 each of broken lines, bus, busway and ferry lines, buildings, passages, kept stops, separated pairs, planned moves, stations with spread tracks, blueprint pieces and stations.
- The copies stand where NYC's own land is, far enough apart that no search reaches across; water and terrain are off in all three sizes.
- It must load with the same running and broken lines per copy as the first. Cached in artifacts, keyed by a hash of the save and the copier.

## Counting
- **Sim:** a native test binary built with `-C instrument-coverage` in its own target folder, so `agent_cargo.py`'s builds stay warm. The test reads the counter array in the process before and after the edit and compares it index by index: the same binary, so the same index is the same block.
  Names for a failure need `llvm-profdata` or `llvm-cov`, which **aren't installed** (checked). Installing Rust's llvm-tools is a download, so the orchestrator decides. Without it, a failure names the function only if its record can be matched to a symbol.
- **What that can't see:** one call that copies or searches a whole table inside the standard library counts once. So the test also counts bytes allocated in the edit, by the same rule. A plain `contains` over a whole list is still missed.
- **Worker:** V8's precise coverage in Node, with the worker's rows and patch code against the WASM model, as incremental-state-rows.mjs runs it. Same rule.
  Typed-array copies and posted messages count once: add up the byte lengths of what the simulation returns and of what is posted, by the same rule.
- **After the edit too:** the window closes when the follow-up steps, the rows, the network post and the live money have run, not at the answer.

## No false alarms
One warm-up edit before counting. A fixed clock and no timers, so holds and sweeps run the same number of times. Copies and hash order fixed by seed. Each size is run twice; a block whose two runs differ is reported as unstable, not failed.
Compaction (`maybe_compact`) is the one thing that runs only now and then: the test forces it once and counts it, and it goes on the list with its reason.

## The edits
Track in open ground; on from a built end; a branch off the busiest running piece; a station on built track and beside a built station; a crossing over built track; a crossover between two built tracks; a planned line and a stop
on it; a busway piece; a drag; a delete; each one's hover, undo and redo. Construct and a stop on a running line are run and listed, not failed, until landing 12.

## The list
`checks/reach-known.json`: the blocks that grow today, by file and function, each with the landing that removes it. It may only shrink: a new entry fails, and an entry that no longer grows fails until it is taken out. Empty after landing 12.
What is whole on purpose (autosave, load) isn't in the window.

## Where it runs
Sim count: landings that touch sim/src/track. Worker count: landings that touch app/src/workers. Both only at landing, not in each worker's tree. Page count (landing 8): landings that touch app/src/map, workers or game/world.ts, never for ui/ alone. If either takes over 5 minutes, run it
nightly on master and say so in the report.

## What the player will see
Nothing. No question for her.

## Tests and done
- A scan put in on purpose (a loop over every piece, one over every line in TypeScript, a clone of a whole table) fails; a sorted lookup called a thousand times passes.
- The first run's list is in the report, worst first. Expected on it, from reading: kept.rs, the 8 track tables, `Frozen::capture`, `line_rates_all`, crossings sorted at each derive. One of these missing means the guard is blind there: stop and say so.
- **Step 0, 15 minutes:** the counter array can be read and reset inside the test process on this machine's toolchain. If not, stop and report.
- Commands: `agent_cargo.py test`, the two new checks, `node trainworld/checks/gates.mjs --change tooling`.

## Derived state, readers, deletes
None changed in the game. `mod scans` in track/mod.rs (hand-placed counts) stays until the list is empty, then goes: say so in that landing.

## Production files
```
trainworld/sim/src/track/reach_tests.rs#* (new: the copier, the edits, the counts)
trainworld/sim/src/track/mod.rs#reach_tests
trainworld/tools/agent_cargo.py#reach (new subcommand: the separate build)
trainworld/checks/edit-reach.mjs#* (new: the worker count)
trainworld/checks/reach-known.json (new)
trainworld/checks/gates.mjs#* (which landings run it)
trainworld/checks/INDEX.md
trainworld/docs/code-map.md
```

## Estimate
120 minutes, a guess: nothing like it has landed. The copier is the risk. If it isn't loading right after 60 minutes, land it with the sim count and file the worker count as its own.

VERDICT: simplest
