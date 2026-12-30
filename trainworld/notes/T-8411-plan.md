# T-8411: the three trip calculators share fares, lines and readers

**Call made mid-build, 12-30 03:05 (orchestrator, to t8411):** Opus review: trainworld/notes/T-8411-review.md in the main folder: the merge is right, FIX 1, tests only. (1) The three ferry fan tests (api/tests.rs:1515, everyday/tests.rs:1190 and :1227) compare a ferry with a plain run that now counts as a train, so 'more riders' can hold with the fan code broken: set train_in_min and train_out_min to 0 in both runs, as api/tram_tests.rs:79 does; for the third also show that the track mark of line 250 doesn't move its figures. Show that each fails with the fan code switched off. (2) The three small ones: stale names in demandProtocol.ts:376 and :648 and kernel.rs:461; FareIn says which lists go by route node and which by station and how a zone code is packed; the setters! arguments if it gets shorter. (3) Trim FareIn's comment to what the code doesn't show. Then all demand tests, check, WASM, typecheck, gates. Also list in the note the files it touches that the plan didn't name. Leave the built WASM: the landing compares trip figures.

From the scan `code-health-2026-12-30-demand-ui.md`, points 1 to 4. Astra, about 2 hours, one tree, sim/src/demand and two worker files.
**Nothing a player sees changes, and every trip figure stays the same to the last bit.** No changelog, no strings, no new stored value.

## Now
`DemandApi` (local), `EverydayApi` and `IntercityApi` (longer trips) take the same inputs and answer the same questions, each with its own copy:
- `set_ferry` tells them again which lines are ferries, though `NetIn.kind` already does (`Service.kind`, `Network.line_kind`).
- About ten `set_fare*`, `set_base*`, `set_per_stop` calls, in an order that matters (`set_fare_weight` before `set_fares`; a wrong order was T-3512).
- Eleven readers (`forget_period`, `dropped`, `seg`, `board`, `alight`, `base_extra`, `fare_extra`, `transfers_in`, `transfers_day`, `load_of_crush`, `solved_mask`).
- Five exports nobody calls from the app: `crowd`, `selection` with `selection_day`, `cell_modes`, `forget_corridors`, `sub_sums`.

## Change, each step compiles and passes its tests before the next
1. **Ferries.** Read the kind the network already has; `set_ferry` and the two `ferry` lists go. The mode is read, never guessed. Tests set `NetIn.kind`.
2. **Dead exports.** Leave the WASM interface: plain Rust functions where Rust still calls them, deleted where only a test did and the test checks nothing else. The worker calls `sub_sums_day(day)`.
3. **Fares.** One `FareIn` like `NetIn` (same way of making sure every field is named, `allNamed` / `satisfies` in demandWorkerTools.ts), one `set_fare_inputs` per calculator that applies it in the right order inside Rust. The single setters stay private for tests only where that is shorter than building a `FareIn`.
4. **Readers.** One shared piece in sim/src/demand/ that works on what all three have (`Service`, the solved periods); each export is one line. `load_of_crush` goes back beside the others. Where one of the three differs on purpose, keep the difference and say in the note what it is; don't make them alike.

If a step comes out longer than what it replaces, leave it out and say so.

## What could go wrong
- A copy that differs quietly (a bound, a default, an empty list): compare the copies line by line first and list the differences in the note. One that changes a figure is a question, not a tidy-up.
- Order of the fare inputs, and which of them survive a new network: today a setter called once keeps its value; `FareIn` must be sent wherever any of them was.
- WASM memory: a struct with typed arrays is freed once, as `NetIn` is.
- src/bin/calib.rs and src/bin/demand_mem.rs call some of these too.

## Checks
Rust: the demand tests by filter after each step, `agent_cargo.py check`, then WASM and the typecheck. No figure run in the tree: the landing compares the trip figures of the typical save, equal to the last digit. Report the net lines and each difference found between the copies.

## Docs
docs/code-map.md only if it names a moved file.

## After the check (this wins over the steps)
From T-8411-check.md (simplest, pass with fixes; its section 6 lists every difference with file and line: read it first).
- **Step 1:** the path without ferries asks whether any line's kind is a ferry, not whether the list is empty; otherwise every network pays for the ferry work. The two tests of a wrong length go over to `NetIn.kind`, which already refuses one.
- **Step 2:** `cell_modes` stays public in Rust or calib.rs calls `cell_modes_day(0)`, whichever is shorter.
- **Step 3:** "no fare limit" is an absent value, never 0 (0 caps every fare at $0). `set_fare_inputs` comes after `set_network`; the special case for a changed `fare_w` in `EverydayApi::set_fare_weight` then goes, once you have shown that neither `set_network` nor `set_network_ll` reads it. The transfer fare is for local and everyday trips only: longer trips leave it out as today, inside Rust, not in the worker. `set_fare_factors` stays a method of longer trips alone. calib.rs, frontier.rs and the `SetOn` macro in network.rs use `FareIn` too: one way to give fares.
- **Step 4:** shared are the readers that are the same: `forget_period`, `dropped`, `seg`, `board`, `alight`, `transfers_in`, `load_of_crush`, `solved_mask`, `base_extra`, and `fare_extra` if the transfer part falls out by itself for longer trips. `transfers_day` differs on purpose (each has its own share by day): it stays three.
- The error text of longer trips' `set_fares` may become the common one; nobody but us reads it.
- An Opus review follows, as it touches fares. Done when the figures are equal to the last digit at the landing.

## Production files
- `trainworld/sim/src/demand/network.rs`
- `trainworld/sim/src/bin/frontier.rs`
- `trainworld/sim/src/demand/api.rs`
- `trainworld/sim/src/demand/api/setup.rs`
- `trainworld/sim/src/demand/api/fares.rs`
- `trainworld/sim/src/demand/api/solve.rs`
- `trainworld/sim/src/demand/api/pass.rs`
- `trainworld/sim/src/demand/api/views.rs`
- `trainworld/sim/src/demand/everyday.rs`
- `trainworld/sim/src/demand/everyday/selection.rs`
- `trainworld/sim/src/demand/intercity/exports.rs`
- `trainworld/sim/src/demand/intercity/selection.rs`
- `trainworld/sim/src/demand/intercity/build.rs`
- `trainworld/sim/src/demand/trip.rs`
- `trainworld/sim/src/bin/calib.rs`
- `trainworld/sim/src/bin/demand_mem.rs`
- `trainworld/app/src/workers/demandWorkerTools.ts`
- `trainworld/app/src/workers/demandWorkerState.ts`
