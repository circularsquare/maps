# T-8083 and T-8084: trip calculations hold only the stations they use

**Checked 12-27 (Neon): PASS WITH FIXES, notes/T-8083-check.md. The builder takes in every point under its "gaps"** (reserve_exact per row in `skims_extend`, no edit-work run, a unit test for a ferry port, the missed readers and files, no extra browser loads).

Two landings, one rule. A = T-8083 (a city's commutes and everyday trips), B = T-8084 (the long trips' pass). Anita asked for both
on 2026-12-27. Written from the code at master `a588cf7b4`; no code was changed. Nothing here has been built, so every saving is an estimate
until step 1 of each part.

**Not in it:** fewer workers, restarting workers, a lower `WINDOW_STRATEGY_BYTES` (it searches again, so it trades speed for memory).

## Why both
WASM memory never shrinks, so a worker keeps its highest moment for good. On the big player save the three workers hold 2,243 MB and use about
1,040 of it at rest. Native runs of `demand_mem` on that save's network (12-27, one thread, a build from an agent tree, S about 4,960 by
fitting the sizes; the count of stations was not printed):

| What ran | Held after commutes | Peak above what was held before |
|---|---|---|
| `dut` (tiny) | +141 MB | 235 MB |
| `tel` | +157 MB | 263 MB |
| `riy` | +183 MB | 293 MB |
| long trips, 108 market packs, period 0 | - | about 380 MB above rest (peak 613) |
| Belgrade alone (8,512 stations with bus stops) | +410 MB | peak not read natively; 706 MB in the browser (0.5.0.5) |

- 141 MB for a tiny city is 6 bytes x S². The city part is mostly the network's size, whatever the city.
- The two parts peak at about the same height on the big save, so A alone saves little there. A alone should help a save with cities and few long trips.
- **Guess for both: 0.5-0.8 GB off the big save, almost nothing on the typical one** (its workers have 27-32 MB unused at most).

## Simplest model and invariant
**Invariant: a table in a trip calculation is sized by the stations its trips can start or end at, never by the network.**
Same numbers added in the same order, so loads and figures stay bit-identical. Nothing a player sees changes, and nothing in GOALS.md moves further away.

- **One numbering, already there:** `DemandApi::od_st` / `od_at` (`api/setup.rs` ~282) list a population's access stations in rising order and
  give each its place. A uses it for the tables that are S x S today; K is its length.
- **Rising order is part of the rule.** Riders are added up over start stations in station order; another order changes the last bits of the sums.
- **Why nothing simpler works:** clearing sooner doesn't help, the tables are all live at the peak. Halving the number size (f32 to u16) changes figures.

## A: city trips (T-8083)

Today, at the peak: `Skims::r` + `walk` (6 bytes x S²), `mo.od` (4 x S²), `ExpRows` rows of length S, strategies per searched destination.

1. **Count first (no code kept).** Print S, K and D (destinations searched) for `dut`, `riy`, `tel` on the big save and for `beg` on Belgrade.
   **If K and D are over 80% of S on Belgrade, that save gains little from A: say so in the report and carry on, the big save decides.**
2. **`Skims`** (`kernel/search.rs`): `r` and `walk` become one row per start station, each row one entry per searched destination, at `slot[dst]`
   (`next`, `board`, `entry` are per slot already).
   - One `Vec` per row, so `skims_extend` pushes the new destinations onto each row. A flat table would have to be copied whole when it
     grows, and both copies would be live: worse than today on Belgrade.
   - Rows, not columns: `ExpRows::ensure` reads a start station's whole row, and columns would make each read a cache miss.
   - `Skims::cost(a, t)` and `Skims::walked(a, t)` give `INFINITY` and `u16::MAX` for a destination not searched, as the full table does now.
   - The spare table keeps its rows for reuse.
3. **`mode_choice_with`** (`kernel/mode.rs`) runs in K numbers. It already takes `s` as a parameter: pass K, the access entries' places in `od_st`
   instead of `sz.acc_st`, and a K-long list of slots for its two reads of the skims (`ExpRows::ensure`, the `till` walk).
   `till`, `till_er`, `od`, `od_fan` and the padding station `s` then shrink with no change to the hot loops.
4. **`api/pass.rs`**: `compact_od` reads the K x K table straight; the turn-round for the trips home loops over K; `assign_inner` reads
   `od` through the start station's place (no place = 0) and skips destinations with no place.
5. **`everyday.rs`** (~1262): `od` K x K; `Columns::pack` writes real station numbers, so `assign_lanes` stays as it is.
6. **Ferry fans** (`kernel/fans.rs`): `cost` and `via` in the same numbers. **Ports must be in the list**, because fans' trips go into `od` at
   ports that may be in nobody's access list. With ferries the list is access stations plus ports, merged in rising order, and `SubOut::od`
   keeps to `od_st` alone. Only `add_rides` / `add_fan_rides` need the ports' real numbers.
7. **The long trips' explorer** (`intercity/market_trip.rs` 257, 392, 514): `entry_r` and `pair_km` give columns, and it calls
   `rail_logsum_cols`, which the pass uses already. `rail_logsum_x` and the S x S form of `FareX::dist` go.

**Every reader of the old layout:** `kernel/mode.rs` 35-41, 122, 877; `kernel/choice.rs` 135, 169; `kernel/fans.rs` 93, 122, 132; `kernel/assign.rs` 82, 88,
180; `trip.rs` 113-133; `api/pass.rs` 81; `everyday.rs` 605, 816; `intercity/logsum.rs` 266-268; `intercity/market_trip.rs`; tests in `api/tests.rs`,
`kernel/tests.rs`, `trip/tests.rs`, `everyday/lod_tests.rs`, `intercity/tests.rs`, `intercity/t2216.rs`. The tests change how they read the table, never what they expect.

**Deletes:** `rail_logsum_x`, S x S `pair_km`. `station_exp` and `ExpSrc::Table` are used by tests only today (`api/tests.rs`, `kernel/tests.rs`, `trip/tests.rs`,
through `mode_choice` and `mode_choice_fans`): they go if those tests can take `ExpSrc::Skims` without a different expected result, else they stay.

## B: long trips (T-8084, after A)

Today `pass_window` (`intercity/pass.rs` 77-810) gives every open station a set of columns, each S long. An open trip slot has the longer
trips (1), their weighted copies (`WEIGHTS`, 3), commutes (1) and one for each everyday purpose the market has (up to 7); a window doubles that for
the trips turned round. Up to 48 bytes x S a slot, 96 in a window, held from the first zone that touches the station to the last. The kept
strategies (up to 192 MB) stay.

1. **Count first (no code kept).** On the big save's market run, print the `WINDOW_STATS` peaks, S, M (stations in any access list of the market)
   and the bytes in columns at the peak. **Stop and report if the columns are under a quarter of the pass's peak above rest, or M is over 70% of S:**
   then the kept strategies are the cost, and this plan doesn't touch them.
2. **One list of the market's stations** in rising order with each station's place, built where its access lists are (`intercity/setup.rs`),
   rebuilt with them.
3. **Trip slot columns M long** (`odc`, `cc`, `odw`, `ec`, `mo`, `mcc`, `mw`, `mec`, and the sums `ecol`, `mecol`). Writes (~518, ~575, ~633) go through the place.
   The reads at assignment (~672-735) go through it too, no place = 0.
4. **Read slot columns M long** (`rc`, `rec`, `kmc`): the search still fills one full column, then the M entries are copied out.
5. `LEAN_OD_BYTES` (~202) switches the weights off when S x S x 4 passes 256 MB. **Leave its test on S.** On M it would switch the weights on
   for networks that go without today, and their figures would change. Name it in the report as a possible follow-up.

## Order and size
- After T-8081: it edits `kernel/assign.rs`, `kernel/tests.rs`, `everyday.rs` and `intercity/pass.rs`.
- A is the larger, about 300 changed lines with the tests' reads. B about 150.
- A lands by itself if B stops at its count: it is no worse anywhere, and the numbering is what B builds on.

## Checks
Each compares the tree with master in the same run; no fixed numbers.

| What | How | Passes when |
|---|---|---|
| Figures | `demand_mem` on the big save's network, `dut,riy,tel` with the 108 market packs, both trees; for A also `beg` | loads hash, market loads hash and rail trips are equal |
| Memory | the same runs, `--stages` | A: every city's peak falls on the big save, and `beg` is no higher. B: the market pass's peak falls |
| Speed of an edit | `edit-work.mjs <tree> --saves typical`, then `--saves big` | WASM instructions and bytes copied no higher than master |
| Rust tests | `agent_cargo.py test --full` | pass; `pairs_reproduce_mode_choice` (with and without ferries) and `check_lanes` cover the ferry and purpose paths |
| Browser, after B | one `perf_bench` run on the big save | each worker's `wasm` falls. Report every number it gives |

- **Ferries:** the hash run must include a save with a ferry line, or the port rule in A6 is untested on real data. Check that the big save has one;
  if not, add a player save that does.
- **If a hash differs:** a sum's order changed. Fix the order; don't accept the difference.
- **If the edit count rises:** the extra lookup sits in a hot loop. Turn the access lists into places once, at setup, instead of looking up at each write.

## What else changes
Auto picks its number of workers from the measured peak (`needOf`, `demandClientMemory.ts`). A lower peak may let Auto run more workers on big saves: faster
loads, and part of the memory saved is spent. The benchmark fixes workers at 3, so it won't show this. After B, load the big
save once on Cores Auto and report the worker count and total memory, before and after.

No player text and no changelog item from A. After B, one item if the browser run shows the fall.

## Production files
A:
- `trainworld/sim/src/demand/kernel/search.rs`
- `trainworld/sim/src/demand/kernel/mode.rs`
- `trainworld/sim/src/demand/kernel/choice.rs`
- `trainworld/sim/src/demand/kernel/fans.rs`
- `trainworld/sim/src/demand/kernel/assign.rs`
- `trainworld/sim/src/demand/api/pass.rs`
- `trainworld/sim/src/demand/api/setup.rs`
- `trainworld/sim/src/demand/everyday.rs`
- `trainworld/sim/src/demand/trip.rs`
- `trainworld/sim/src/demand/intercity/logsum.rs`
- `trainworld/sim/src/demand/intercity/market_trip.rs`
- `trainworld/sim/src/demand/intercity/setup.rs`

B:
- `trainworld/sim/src/demand/intercity/pass.rs`
- `trainworld/sim/src/demand/intercity/setup.rs`

Docs: `trainworld/docs/memory-breakdown.md`, the worker rows, after B.
