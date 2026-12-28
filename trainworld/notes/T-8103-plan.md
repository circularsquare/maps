# T-8103 A refused turnback says why, and another place is tried

Read 2026-12-27 on master and in `.tw-trees/t8094`. Real: 8 of the 16 lines the three trial cities lose, all in Melbourne, and about 35 of the 51 the shipped cities would lose on a rebuild.
**Start after T-8094 and after T-7751's landing 2**, which is changing `turns.rs` and `crossovers.rs` now. It needs nothing from T-8102. Rust only.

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
Cutting a piece never makes its old fault a new one. Constructing a blueprint that is too tight is still refused (R108). A crossover that makes a new fault is taken off again and the next place tried. A line left without a way back
says which stops and why.

## Change
1. **Look first, no code kept.** The builder adds a print to `history.rs#apply_checked_core`, where the faults from before and after are both at hand: for each fault it refuses, the piece it was
   cut from, the fault's place on the ground, and that piece's own faults before the edit with theirs. Then builds and hands over; a worker may not run `realsave`, so the orchestrator does (below).
   Steps 3 to 5 don't wait for the answer.
2. **`history.rs`:** the three places that drop old faults (`sketch`, `sketch_spread`, `apply_checked_core`) call one function.
   - **Which piece a half came from:** follow `Touch::cuts` (`TrackRemap::Split`) back until a piece no cut made. One crossover cuts the same piece twice, so one step back isn't enough.
   - **Before the rollback**, note for each `Geom` fault the ground place of its point; afterwards the half is gone. `recheck_issues` is asked about the piece it came from.
   - A fault on a half is old if that piece had the same kind of fault within 1 m of that place. The point's number doesn't count. `GroundOverWater` goes by the piece alone, as `same_issue` does.
     A cut inside the tight curve itself moves its point: that stays refused, and step 3 tries the next place.
   - **`built_up`** compares a half's constructed tracks with those of the piece it came from. Today it asks for the half's own, which are 0 after the rollback, so every half of
     constructed track counts as newly constructed and keeps its fault. A blueprint being constructed still has 0 before, so a tight one is still refused.

   This runs only when an edit has a fault, so a passing edit costs nothing more. **Skip this step if step 1 finds no old fault.**
3. **`turns.rs#lay_ops`:** where `Laid` asks for it, the sketch is checked. `sketch(op, true)` drops the cuts that `lay_input` needs, so `sketch_cuts` takes `checked` and
   returns them either way, and `sketch` is that without the cuts. A refused crossover is taken off, its first fault kept in `Laid`, and `lay_candidate` answers as when there is no room,
   so `lay_input` goes on to the next place by itself. Only `cycle_line` asks: in the game a click keeps its unchecked sketches and its speed.
4. **`mend.rs#cycle_line`** asks for it, calls `lay_line` with `refuse` true and returns the op and, where no way back was laid, the reason: the kept fault, else
   `NoRoomForCrossovers` with its two stops. Its callers in `bench.rs` and the tests take the op alone.
5. **`realsave.rs`:** prints `line N (name) turnbacks refused: ..` for those lines too, with station names, and counts as laid only lines that got a way back. `realauto.py` reads that same line
   already, so `left_out` has the reason with no change there; check that `refused` is never null for a `NoWayBack`.

Goes: `let _ =` in `cycle_line`, and the loose count.

## What a player can notice
Step 2 only: an edit that cuts old track with a fault an earlier rule allowed is no longer refused for it. No text changes. Nothing else in the game asks for checked sketches.

## Checks
Sim row: Rust tests with `--full`, `edit-work.mjs` the same count as master. Two cases:
- **New, on row R108** (it has 4 tests, 5 is the most): a constructed piece with a too-tight curve near its far end takes a crossover near its other end, which cuts it twice, and keeps the one old
  fault. Beside it `t7261_construct_refuses_a_tight_blueprint` must pass unchanged.
- **Added to `t7404_a_turn_past_the_platform_costs_what_it_was_quoted`** (`turns_tests.rs`, row R80, which is full): `cycle_line` on a line whose first place makes a new fault lays the second; with
  no second place it returns the reason. If its scene can't hold that, merge two of R80's tests and say which.

**For the orchestrator, step 1 and again at the end.** The builder builds, in its own tree:

    venv/Scripts/python.exe trainworld/tools/agent_cargo.py cargo build --no-default-features --features demand,track-api --bin realsave

and saves this as `artifacts/trainworld/scratch/t8103/try_mel.py`:

    import pathlib, shutil, subprocess, sys
    top = pathlib.Path("C:/Users/anita/projects/maps/artifacts/trainworld/scratch")
    src, out = top / "t8073/realnet-t8094b", top / "t8103" / sys.argv[2]
    out.mkdir(parents=True)
    for a, b in (("mel_first_real.json", "mel_real.json"), ("mel_first_real_corridors.json", "mel_real_corridors.json"), ("mel_real_geom.json", "mel_real_geom.json")):
        shutil.copyfile(src / a, out / b)
    with open(out / "mel.log", "w", encoding="utf-8") as log:
        subprocess.run([sys.argv[1], "--dir", str(out), "--city", "mel", "--out", str(out), "--shared", "--slow", "--left"], stdout=log, stderr=log, check=True)

`mel_real_geom.json` is the last build's, with 121 lines for 131: with `--shared` the program opens it and uses nothing in it. The orchestrator runs
`venv/Scripts/python.exe artifacts/trainworld/scratch/t8103/try_mel.py <the built realsave.exe> look` (then `after`), about 5 minutes.
- `look/mel.log` should have the 10 `turnbacks refused` lines of the last first build (96, 30, 109, Northern Victoria twice, SHM five times), `turnbacks laid: 121 lines (10 refused)`,
  `reload check: 121/131 active`, and the new print. I expect "there before" for 30, 109 and Northern Victoria and "new" for the 96 and SHM.
- `after/mel.log`: `reload check` at least 128/131, and a reason on a `turnbacks refused` line for each line that isn't running. The seconds of `load + derive` beside the 193 of the last build: checked
  sketches cost something here, and I haven't measured it.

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
- `trainworld/sim/src/track/wasm/spread_tests.rs`
- `trainworld/sim/src/track/wasm/turns_tests.rs`
- `trainworld/docs/track-rules.md`
- `trainworld/sim/src/bin/realsave.rs`

Size: about 110 lines of Rust with the tests. Opus.
