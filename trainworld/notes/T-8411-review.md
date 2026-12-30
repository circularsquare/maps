**Faults**

1. **Three ferry fan tests no longer isolate the fans** (tests only, a player sees nothing). They compare a run with a ferry against a "plain" run.
   - Before, both runs used the same line kind and only the `set_ferry` flags differed. Now the plain run treats the ferry line as a train.
   - A train pays 2 + 2 minutes to get in and out, and a ferry pays neither (`kernel.rs:331-332`, `network.rs:262`, `kernel/search.rs:488-492`). Track lines are also marked separately at `search.rs:250`. So "more riders with a ferry" can now hold with the fan code broken.
   - Places:
     - `sim/src/demand/api/tests.rs:1515-1529`: `line_b(&fans) > line_b(&plain)`, and the rail trips.
     - `sim/src/demand/everyday/tests.rs:1190-1204`: errands, visits and rail trips.
     - `sim/src/demand/everyday/tests.rs:1227-1252`: the 1.04 threshold. Its control used to be a ferry without fans. The note's "Fixtures" section mentions the swap but not that the test got weaker.
   - Fix: set `train_in_min` and `train_out_min` to 0 in both runs, as `api/tram_tests.rs:79-80` does. For the third test, also check that line 250's track flag doesn't move its figures.

**Nits, not counted**
- Stale names: `demandProtocol.ts:376` and `:648` say `sub_sums`, and `kernel.rs:461` says "before `set_fares`".
- `FareIn` (`api/fares.rs:9-28`) doesn't say which lists are per route node or per station, nor how a zone code is packed. The deleted setter comments did, and `NetIn` does.
- `network.rs:643-644`: the `setters!` macro now takes `p, self, Ok(())` for two of its three uses.

**What I checked (by reading; nothing was run)**
1. **Readers and setters: PASS.**
   - Bounds, empty results and the crush formula match the old copies. `base_extra` and `fare_extra` use the period's own weight, and a changed weight drops the period, so it equals the old base weight.
   - The weight can move after the network: `fare_w` is read only in `fares.rs` and the trip answers. The market's window search doesn't read it.
   - The `to_bits()` case can go. `set_network` refreshes the `same` mask before the fares arrive, so a repeated send keeps the periods. The worker always sends the network first, then every fare, as before.
   - If a later field fails, earlier changes still drop the periods.
   - The travel pin keeps its stricter length checks. It now sets the zones before the per-stop fare, and neither reads the other.
2. **Limit, transfer, countries: PASS.** An empty limit is none, and `[0, 0]` caps at zero. Longer trips drop the transfer fare inside Rust, and their transfer cost stays 0. `set_fare_factors` is unchanged, and borders only lost a wrapper.
3. **Ferries: PASS.** `ferry_lines()` is empty unless some line is a ferry, so train networks skip the port and fan work. Kinds come from the same `m.kind`, and a line without a kind is no ferry. Stopped ferries still count as ferries, as before. Every caller already has a network, so `svc()` can't fail there.
4. **WASM objects: PASS.** `FareIn` is passed by value, so the call frees it once, also on an error. Each call makes a new one.
5. **Macros: PASS.** `period_readers!` is justified: `wasm_bindgen` can't export trait methods, and plain functions would still need about ten wrappers in each of three places. `test_fares!` serves two types and is acceptable.
6. **Removed exports: PASS.** I found no caller left in `app/`, `checks/` or `tools/`. `calib.rs` still reaches `cell_modes`, which stays public in Rust.
7. **Tests: FIX**, fault 1. No expected number changed. `same_fare_weight_keeps_periods` now follows the worker's order, which is fair.
8. **Files: PASS.** The 34 files in the diff all belong. The five missing from the diff (34 of 39) I could not see, so I can't vouch for them.

**Simplicity:** this is the simpler model. The second ferry list and the setter order are gone, and nothing is repaired afterwards.

The bit-for-bit promise holds on reading; the landing's figure comparison still has to confirm it.

VERDICT: FIX 1
