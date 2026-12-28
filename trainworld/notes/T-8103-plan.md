# T-8103 A refused turnback says why, and another place is tried

Read 2026-12-27 on master and in `.tw-trees/t8094`. Real: 8 of the 16 lines the three trial cities lose, all in Melbourne, and about 35 of the 51 the shipped cities would lose on a rebuild.
**Start after T-8094 and after T-7751's landing 2**, which is changing `turns.rs` and `crossovers.rs` now. It needs nothing from T-8102. Game code (Rust) and one line of the pipeline.

## Present state
- `realsave` asks `mend.rs#cycle_line` for a line's crossovers. `cycle_line` lays them on a sketch that nothing checks (`turns.rs#lay_ops` -> `sketch_cuts`), throws the answer
  away (`let _ = api.lay_line(..)`) and hands back one batch. `realsave` applies that whole: one fault refuses all of it and the line has no way back.
- The search already goes on to the next place when the placer finds no room (`lay_input`, `cands.disabled`). It never hears of these faults.
- **Some of the faults were there before.** Imported track is never checked: Melbourne's has 27 `Geom` and 93 `PlatformRoom` faults with nothing laid. An edit lets a fault go that was there before
  (`history.rs#apply_checked_core`), but knows it by piece number and point number. A crossover cuts a piece, the far half gets a new number, and its old fault counts as
  new. That fits the too-tight curve at point 12 of Northern Victoria's 24 km piece. **By reading, not proven; step 1 settles it.**
- Others are new: at Sandringham (SHM, five lines) the crossover's joint ends 3 m inside the 200 m platform (room 197.04); the 96's is 4 m short (35.9 of 40).
- A line with no crossover laid and no refusal is logged under "turnbacks laid".

## Rule
Cutting a piece never makes its old fault a new one. A crossover that makes a new fault is taken off again and the next place tried. A line left without a way back
says which stops and why.

## Change
1. **Look first, no code kept:** `realsave` on Melbourne's kept first build (`mel_first_real*.json` copied to a scratch folder as `mel_real*.json`) with a print, for each refused line, of
   the same fault on the uncut piece before the edit. Table in the report: refused fault, there before or new.
2. **`history.rs`:** the three places that drop old faults (`sketch`, `sketch_spread`, `apply_checked_core`) call one function. It follows the edit's cuts (`Touch::cuts`, `TrackRemap::Split`):
   a fault on a half is old if the piece it was cut from had that kind of fault at that place on the ground, not by point number. `recheck_issues` must look at that piece too, since the half
   doesn't exist before the edit. This runs only when an edit has a fault, so a passing edit costs nothing more.
   **Skip this step if step 1 finds no old fault.**
3. **`turns.rs#lay_ops`:** where `Laid` asks for it, the sketch is checked. A refused crossover is taken off, its first fault kept in `Laid`, and `lay_candidate` answers as when there is no room,
   so `lay_input` goes on to the next place by itself. Only `cycle_line` asks: in the game a click keeps its unchecked sketches and its speed.
4. **`mend.rs#cycle_line`** asks for it, calls `lay_line` with `refuse` true and returns the op and, where no way back was laid, the reason: the kept fault, else
   `NoRoomForCrossovers` with its two stops. Its callers in `bench.rs` and the tests take the op alone.
5. **`realsave.rs`:** prints `line N (name) turnbacks refused: ..` for those lines too, with station names, and counts as laid only lines that got a way back. `realauto.py` reads that same line
   already, so `left_out` has the reason with no change there; check that `refused` is never null for a `NoWayBack`.

Goes: `let _ =` in `cycle_line`, and the loose count.

## What a player can notice
Step 2 only: an edit that cuts old track with a fault an earlier rule allowed is no longer refused for it. No text changes. Nothing else in the game asks for checked sketches.

## Checks
Sim row: Rust tests with `--full`, `edit-work.mjs` the same count as master. Two tests: a piece with a too-tight curve near its far end takes a crossover near its other end and keeps no new
fault; `cycle_line` where the first place is refused lays the second (and where there is none, returns the reason). No test for a new too-tight curve being
refused beside an old one unless none exists; look first.

**Then the orchestrator builds Melbourne again, and Sydney and Chicago to see nothing changed.** With T-8102 in:

| | Left out after T-8102 | After this | Routes lost |
|---|---|---|---|
| Sydney, Chicago | 0 | 0 | none |
| Melbourne | at most 8 | at most 1: Northern Victoria, Macedon to Riddells Creek | none |

That one's reason is `LinePath`: OSM lists its stops out of order (Macedon, Kyneton, Woodend, Riddells Creek, Clarkefield, Riddells Creek), so its track doubles back. Not this task's.
If this lands before T-8102, Melbourne comes to at most 3 (that one and the 11's two).
The shipped cities' 35 are counted at their next rebuild. Every line left out anywhere has a reason in `auto_<city>.json`.

## Stop and report if
- step 1 finds neither old faults nor a second place to try for at least 5 of the 8: then the placer's own measure is wrong and that is a different fix;
- `edit-work.mjs` moves, or a test that places crossovers changes its result;
- a line that runs in the three cities today stops.

## Production files

- `trainworld/sim/src/track/world/history.rs#sketch#sketch_spread#apply_checked_core#recheck_issues`
- `trainworld/sim/src/track/world/reroute.rs#same_issue`
- `trainworld/sim/src/track/wasm/turns.rs#Laid#lay_ops`
- `trainworld/sim/src/track/wasm/mend.rs#cycle_line`
- `trainworld/sim/src/track/bench.rs`
- `trainworld/sim/src/track/tests.rs`
- `trainworld/sim/src/track/gap_pass_tests.rs`
- `trainworld/sim/src/track/wasm/mend_tests.rs`
- `trainworld/sim/src/bin/realsave.rs`

Size: about 90 lines of Rust with the tests. Opus.
