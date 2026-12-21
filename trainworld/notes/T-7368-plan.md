# T-7368 plan: redraw 1a, neighbours and bundles in Rust

Planned 12-21 against master b7ad42684, from reading only; nothing here was run. Design: notes/T-7302-build-plan.md ("Speed", "The model", landing 1a). Anita 12-21: "we should just start on the rust rebuilt for line drawing, and taht whole chain. lets try it."
Rust paths are under `trainworld/sim/src/track/`. The mock-up to port is `artifacts/trainworld/scratch/t7302-landing0/` (called L0 below): `fast/f.mjs`, `fast/rule.mjs`, `rust/near.rs`.

**Two landings, one after the other.** 150 minutes is over one worker run. Builder of both: Gemini Neon.
| | Holds | Minutes (guess) |
|---|---|---|
| **A** (T-7368) | tracks from the sim's rows, places by need, the neighbour search, the timing script, a first stop | 80 |
| **B** (new task, after A, before T-7370) | strands, bundles, strays, the full test list, the real timing stop | 90 |

A's goal: Rust finds what runs beside each place of every line, inside half the time of today's drawing. B takes T-7368's goal as it stands.

## Model
**Invariant: for one zoom, every place on a line's track is in one bundle or none, and that follows only from the tracks, their widths and the zoom.** Nothing simpler works: today's drawing decides it pair by pair along pieces, and repairs it afterwards.
- **Input is the sim's own rows.** `wasm/polylines.rs#line_polylines_in` for all lines, read in its packed form (its strides are `pub(super)` constants there). Used: rows with `drawn_by` -1, and the stroke rows. A crossover folded into a pair (a routed row with `drawn_by` set) is not a track, as the mock-up's `skip`. No edit to polylines.rs.
- **Work in the sim's plane.** One plane unit is the same number of px everywhere at a zoom (512 x 2^zoom px round the world), so px need no latitude. Thresholds in metres go through `net.k_at(y)`. "Zoom" is the map's own zoom.
- **Points come a to b or b to a:** rows are in travel order, and both runs of a line may use one track. Nothing may depend on it.

## Inputs, all arguments of one function, none read from anywhere else
- Zooms: 15, 14, 13 (key 12 is dropped). The bundles at 15 serve every closer key.
- Per zoom: the line's px width and the gap in px. Per line: its width as a share (rail 1.24, tram 0.93: `app/src/map/strokeWidth.ts` `LINE_K`, `TRAM_WIDTH`), and in a bundle at most 0.8 of a line (`bandConstants.ts` `BAND_SHARE`). The caller passes them; Rust holds no second copy.
  - So in Line view a tram takes the same place in a bundle as a train line. Its own width starts to matter for Traffic (landing 4) and alone (1b).
- Planned track is a row like any other, same width (`LINE_BLUEPRINT` is not looked at).
- Constants kept from `f.mjs` `P`: `reach` 200, `cos` 0.85, `spine` 45, `spineM` 45, `fill` 90, `short` 70, `ONE_M` 40.
- **Anita's coming rule about when bundles open changes nothing here.** Its numbers are the swap's length (0.2), the "fifth", and 15.5 to 17, all first used in 1b. Don't add them, or a guess at them, in A or B.

## Landing A
1. **Tracks** (`near.rs`): rows into strokes, strokes that go on into each other into one chain. Port `rule.mjs` `joints` (ends within 3 m, going on in line) and `f.mjs` `chainsOf` with its loose ends (`tie`). A single that meets a double eases to the double's middle first, as `rule.mjs` `build` does under `DD`.
2. **Neighbour search** (`near.rs`): `L0/rust/near.rs` `Grid` and `crossing`, with the chain in each answer. A place's segment is never longer than a grid square (60 px), or the search misses it.
3. **Who belongs together at a place** (`bundle.rs`): `cluster` and `slotW`.
4. **Places by need** (`near.rs`): first one place every 100 m; then every 10 m in each stretch, and within 200 m of it, where the two ends differ in who belongs together, or a member moved over 1.5 m sideways; also 200 m round a chain's ends and joints. This is `L0/need.mjs`'s rule, decided before bundles exist.
   - Between far places a curve is read from the track's own points plus the distance from it, never as a straight line across 100 m (that alone strays over 1 px on a 500 m curve).
   - Smoothing weighs by length along the track, since steps are uneven.
5. **Export for timing only** (`wasm/bundles.rs`): one call that does it all for the zooms given and returns counts: km, chains, places, questions asked, hits. Landing 3 replaces it.
6. **The timing script**, below, and the first stop.

## Landing B
1. `strands` (which of a line's two tracks count apart) and `wander` (the steadiest track leads). `strands` reads the answers A already has at each place; it doesn't ask again.
2. `curveOf`, `smooth`, `bundles`, `addRun`, `strays`. Take the mock-up's `PURE` way: what lies beside a bundle is read whichever other bundle holds it.
3. `bundles` leaves out `bridges` (1b's joint rule replaces it), order, places, widths and edits (all 1b). Keep whole-save loops as functions over a list of chains, so 1b can hand them only the ones an edit touched.
4. The export also returns bundles, km of bundle, and lines per bundle.
5. The timing stop.

## Timing (both landings)
Seconds on their own are not judged (Anita 12-21). This is a ratio of two things in one process on the same held cores.
- **Build at full strength first.** `agent_cargo.py wasm` compiles at level 1 and must never be timed. Use:
  `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Timeout 3600 -Run "node trainworld/tools/perf_bench.mjs build . --label t7368"`
  It leaves the full build in the tree's `app/src/wasm` (`full.json` beside it). Any later `agent_cargo.py wasm` undoes that.
- **Script:** `artifacts/trainworld/scratch/t7368/time.mjs`, from `L0/game.mjs`, which already runs today's `lines.bands` and `lines.slots` in Node. Change: load the app and the WASM from this tree, not the main one; set `globalThis.location.port` to something other than 8800 before loading (that is "packing off", what players have; `app/src/game/localExtras.ts`); refuse to run if `full.json` is missing; a progress line per round.
  `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Timeout 3600 -Run "node C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7368/time.mjs nyc"` (then `asia`).
- **Rounds:** one thrown away, then 3, each today's drawing and Rust one after the other, the order swapped every round. Each round gives one ratio: Rust's ms over (`lines.bands` + `lines.slots`). About 50 s for New York, 100 s for Asia, since each round of today's drawing drags the rest of the network build along (9 s and 21 s).
- **Answer:** all three ratios on one side of a half: that is the answer. Split: 4 more rounds, and the middle one of the 7 decides. If today's own readings differ by over a quarter within a run, run it again.
- Also write the counts for both saves; they don't vary, and later landings compare with them.

**The stop:** Rust over half of today's packing-off time, on either save. Landing A holds its smaller part to the same line. Reference (measured in L0): today 4.7 s New York, 7.7 s Asia.
**It may well trip.** The mock-up asked 861,000 questions at zoom 15 in New York, 1.75 s in Rust. By need, A should be 1.4 to 1.6 s against 2.35 allowed. B asks again along each leading track, so it could land either side.

**If it trips**, try these once each, only where the bundles come out identical, then time again:
- `strands` or `bundles` still asking a question A answered: read A's answer.
- Search a narrow window first and widen it only while the cluster reaches its edge (the widest Line bundle measured is 117 px; `reach` looks 200 px both ways).
- Arrays grown inside loops: reuse them.
Still over: stop. Change no constant, drop no zoom, loosen no test. Leave the tree as it is, write the ratios, the counts and the ms per step in notes/T-7368.md, and report. The orchestrator decides with Anita whether T-7370's stop (the whole layout) is still worth reaching; T-7347 is the fallback.

## Tests
New, in `wasm/places_tests.rs`. Lay track the game's way (`wasm/tests/util.rs`, `wasm/polylines_tests.rs` helpers), or copy a shape from a real save. What each must show:
- A: the chains of a line are the same whichever way its rows run. The grid gives the same answers as comparing every pair, on one small network. Places by need agree with a place every 10 m on who belongs together, at 15, 14 and 13.
- B: tracks too close to fit are one bundle, and the same tracks at a wider zoom are not. A hook or a gap inside a bundle stays in it. A line crossing at a right angle never joins. A tram beside a train line, and planned beside built, bundle like two built lines. The bundle's middle by need is under 1 px from every 10 m, on a curve too. Prymasa (Warsaw): the two pairs give two groups. The order of lines in the input changes nothing.
- B, real save, `#[ignore]`: loads `trainworld/T-007-real-nyc.save` through `mend_tests.rs#load_real` and checks that every place is in at most one bundle.
- **Against the mock-up, once, in the scratch folder:** New York has 4,494 km of drawn line, and 186, 119 and 122 bundles at 15, 14 and 13 (`L0/out/sp-nyc-10m.log`). Km within 1%. Print both bundle counts and explain any gap; the mock-up's were made without `PURE`.

**Existing tests that change: none.** Nothing existing is edited but two module lists. If one fails, the new code is wrong.

Commands: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py check`, then `... agent_cargo.py test places`, and for the real save `... agent_cargo.py test <name> --save trainworld/T-007-real-nyc.save --ignored --nocapture`. Last: `node trainworld/checks/gates.mjs --change feature`.

## Fixtures
- New York: `C:/Users/anita/projects/maps/artifacts/trainworld/perfbench/saves/T-007-real-nyc-converted.save`. Asia day 568: `asianita-day568-converted.save` in the same folder.
- Warsaw (Prymasa): `C:/Users/anita/Downloads/trainsworld-trainsworld-warsaw-day-356-day-382.save`.

## Readers, deletes, state
- **Readers:** none in the game. `places/` is called only by `wasm/bundles.rs`, and that only by the timing script, so no `?places=1` check is needed here. Its next readers are 1b, then landing 3 (table in the build plan).
- **Deletes:** none here; landing 6 deletes the old drawing. The timing script stays in the scratch folder for 1b.
- **Edit time:** nothing runs on an edit or a load. **Derived state:** none kept between calls.
- **Track rules:** none added or removed. **Goals:** none made less true. Lines 3 is being reworded by Anita and is not a stop.

## Running beside T-7369
Yes, both can run at once. Shared: one `mod` line each in `wasm.rs` (and a line in docs/code-map.md). Whoever lands second rebases. T-7369 owns `wasm/places.rs`; don't create or edit it here. `places/mod.rs` is this task's.

## Production files
- A: `trainworld/sim/src/track/places/mod.rs#*`, `trainworld/sim/src/track/places/near.rs#*`, `trainworld/sim/src/track/places/bundle.rs#cluster#slot_width`, `trainworld/sim/src/track/wasm/bundles.rs#*`, `trainworld/sim/src/track/wasm/places_tests.rs#*` (all new), `trainworld/sim/src/track/mod.rs` (module list), `trainworld/sim/src/track/wasm.rs` (module list), `trainworld/docs/code-map.md`
- B: `trainworld/sim/src/track/places/near.rs`, `trainworld/sim/src/track/places/bundle.rs#*`, `trainworld/sim/src/track/wasm/bundles.rs`, `trainworld/sim/src/track/wasm/places_tests.rs`

## What the player will see
Nothing. No text, no changelog item. **Not asked for:** nothing.

VERDICT: simplest
