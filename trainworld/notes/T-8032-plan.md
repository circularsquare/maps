# T-8032 plan: three unused switches go, and the old market pack leaves the game build

**From its check (T-8035-check.md, simplest, PASS WITH FIXES):** built and landed together with T-8035, after it, in the same tree. Run `agent_cargo.py` without `--tree`. The task's Goal has the wording from below.


Read 12-27 on master 6456cf59f and in tree t7840's diff. Nothing was built or run. Paths without a folder are in `trainworld/sim/src/demand/intercity/`.
**Differs from the task's Goal:** `closed` and the old pack's reader stay, as test code. Only its commutes, its parking and its place in the game build go. Why: "Left out" below.
**Order:** the Rust half after T-7840 and T-8035, best as the second step of T-8035's tree and landing (five shared files). The app half shares no file with
either and could go at any time.

## Rule
The game has one way to draw trains at a line's end, one rule for keeping workers' spare memory and one for the focus pool, with no switch back. The
game build reads one kind of market, a world composition. The old single pack is a test fixture and is compiled only for tests.

Nothing simpler works: the switches are already single tests of a flag, and the fixture can't go without changing expected results.

## Readers
`git grep` over app, sim, checks, tools, pipeline, docs:

| Thing | Read by |
|---|---|
| `perfOff("bays")`, `BAYS` | map/rendererParts.ts:81; map/rendererTrains.ts:15, 344; docs/ui-map.md:849 |
| `perfOff("focus")` | workers/demandAside.ts:131; docs/demand-runtime.md:721 |
| `perfOff("keepSlack")` | workers/demandClientMemory.ts:481 |
| the list of names | perfFlags.ts:25; tools/code_health.py:188 (reads the type; still fits with two names) |
| `LegacyPack` | intercity.rs:192; build.rs:18, 817 |
| `single_pack` | build.rs:18, 817 |
| `Rule::closed` | intercity.rs:75; build.rs:66 |
| `Built.closed` | set at build.rs:66, 84, 781 and corridor_file.rs:262; read at build.rs:217, 302, 355, 550, 580 |
| `Built.legacy_commutes` | set at the same four places; read at build.rs:551 |
| a header with `"sites"` at its top | tests.rs only: 28 tests, half of them through `api()` |

No check or tool names the three switches. `t2793-figure-dips.mjs` passes on whatever `TW_PERFOFF` holds, `t3303-local-fares.mjs` uses `fareHold`, and `edit_bench.mjs` uses a
made-up name to miss the cache; all three still work. `"sites"` in the pipeline and `market_check.py` is a place's own list inside a composition, another thing.
The app opens markets through `MarketPacks`; `bin/market_pack.rs` is the only non-test caller of `IntercityApi::new`, always with a composition.

## Change
**App half**
1. Remove `bays`, `focus` and `keepSlack` from `perfFlags.ts` (names and comments). Keep `carryWasm`, `fareHold`, the `focusWorkers` line and `twPerfOff`.
2. `rendererParts.ts`: `BAYS` and its import of `perfOff` go. `putTrips` in `rendererTrains.ts` keeps the check on the length of `bays`.
3. `startFocus` in `demandAside.ts` and `memCheck` in `demandClientMemory.ts` drop the switch's test and the import. The other conditions stay as they are.
4. The two docs lose the mention.

**Rust half**
5. Delete `legacy_commutes` from `Built` and everything that fills or reads it, and `commute_home`, `commute_work`, `commute_trips` and `site_park` from `LegacyPack` with their handling in
   `single_pack`. No fixture gives any of them.
6. `LegacyPack`, `legacy_markets`, `default_trip_rate`, `Rule::closed` and `single_pack` become `#[cfg(test)]`, and so does the `"sites"` branch of `parse_built`. They may sit together in one
   test-only file if that reads better; then name it in the report. In the game build such a header is refused as an invalid composition.
7. The comments that offer the old pack as an input (`IntercityApi::new`, the top of `intercity.rs`) say it is a test fixture.

## Left out, and why
**Turning the 28 fixtures into compositions and deleting `closed`** (the finding: 45 minutes). It is more than a rewrite of the header:
- A composition always has a map frame, so distances are on the globe. The fixtures are on a flat plane, and one test is about exactly that difference.
- It scales each place's draw by people over people plus twice the jobs. `closed` doesn't. In `intercity_prunes_symmetric_pairs_after_averaging` the two places have different
  ratios, so its 0.01575 and which pairs survive would change.
- It takes each zone's sum over the others (`zone_nh`) from the file. `closed` works it out, so the helper would have to redo that.
- New expected results in tests that are right today, to save about 20 lines in `build_for`: three short branches that cost the game nothing. Not worth it.

Reword the task's Goal to: "The bays, focus and keepSlack switches and `legacy_commutes` are gone, and the old single pack is compiled only for tests."

## What was wrong in the findings
- UI finding 8 is right about the three names; the saving is about 10 lines, not 15 to 25.
- Demand finding 7 is right that only tests use the old pack. It doesn't say 28 tests depend on its flat plane and its own scaling, and its 45 minutes and 110 to 140 lines assume they convert as they are.

## Traps
- `closed` is then never true in the game build. Keep it a plain field; don't put `cfg` on the branches in `build_for`.
- T-7840 adds code beside the branches of `build_for`. Work on the file after it.
- `default_zone_m` stays: a place's own part of the market uses it too.
- `memCheck`: only the last condition of that `if` goes. Dropping the whole test would restart workers on a big save.
- Keep every bad header in `compact_pack_accepts_metadata_and_rejects_malformed_sites`: they must still be refused.

## What the player will see
Nothing. No player text, no changelog. **Edit time:** no change. **Derived state:** none. **Track rules:** none added or removed. **Goals:** none touched.
Figures are the same to the bit: no fixture and no real pack reaches a deleted line, and each switch keeps the side the game already runs.

## Deletes
- The three switches and `BAYS`; `legacy_commutes`; four fields of `LegacyPack` and their checks. About 45 lines net (an estimate), and about 60 more leave the game build.

## Proof
- Typecheck, and the app's own tests that import the changed files.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py --tree <name> test --full`: no new failures against master, no expected result changed, no unused-code warnings. Shared with T-8035 in one landing.
- `agent_cargo.py check` for `market_pack`, and `agent_cargo.py --tree <name> wasm` for the build without tests.
- `git grep` finds no `keepSlack`, `legacy_commutes`, `perfOff=bays` or `perfOff=focus` outside notes, TASKS.md and the archives.
- One game run on the typical save: it loads, the zone in view gets its trips, and trains stand on both tracks at a line's end. No benchmark.

## Production files
trainworld/app/src/perfFlags.ts
trainworld/app/src/map/rendererParts.ts
trainworld/app/src/map/rendererTrains.ts
trainworld/app/src/workers/demandAside.ts
trainworld/app/src/workers/demandClientMemory.ts
trainworld/sim/src/demand/intercity.rs
trainworld/sim/src/demand/intercity/build.rs
trainworld/sim/src/demand/intercity/corridor_file.rs
trainworld/sim/src/demand/intercity/exports.rs
trainworld/docs/demand-runtime.md
trainworld/docs/ui-map.md

## Test files
None change: the fixtures in trainworld/sim/src/demand/intercity/tests.rs stay as they are.

## Size
About 25 minutes on top of T-8035 in the same tree (Neon). Alone: 35 minutes, Helium, since every place is named and the tests decide.

VERDICT: simplest
