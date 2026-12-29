# T-8257 plan: lines that overshoot a stop and come back

VERDICT: simplest. Route every line again on the finished network, over the track that is there, with the function that already does it for old saves. It mends the two real faults, both in Melbourne.

**Changed since the check (2026-12-29):** no second `cycle_line`, so no new crossovers, and the old way stays unless the new one is better. The claim that the way out is kept was wrong: routing again writes both directions. Tried on all 42 shipped files and in a real build. Done command, budget row and docs heading added.

## Rule
**Each line of a real network runs its quickest round trip on the finished network.** This is track rule R21 applied to the build. No new row.

## Cause
- `sim/src/bin/realsave.rs`, the loop calling `cycle_line`: lines get their turns one after another. A line laid early can't use a nearer crossover a later line lays.

| Melbourne line | Now | After |
|---|---|---|
| 72, Stop 57 High Street to Stop 58 Bell Street | 1,096 m | 291 m |
| CBE, Dandenong to Lynbrook | **68,150 m** (map 8,420): on past Dandenong for 30 km, then back | 8,409 m |

- CBE is the worst case: a train's round trip takes 130 minutes at the busiest hour, 32 after. Nobody listed it because `detours` reads only the way out, and this is the way back.
- Not known: why CBE's own pass laid no crossover near Dandenong.

## Changes
1. `sim/src/track/wasm/mend.rs`: a small public function beside `cycle_line`, under the same `cfg`, that takes the world, calls `relay_load_lines(<all rail lines>, None)` and gives the world back. That call lays nothing. It keeps a new round trip only where the line still passes its check and the trip is both quicker and shorter; otherwise the line keeps what it had.
2. `realsave.rs`: call it once, after the turnback loop and before trains are given out. Print each line whose length changed.
3. `realsave.rs`, `_real_track.json`: write per line the metres between stops in both directions, from the game's own `runs[r].stop_s`.
4. `realauto.py` `detours`: compare those with the model, both directions. Its walk over the save's edges goes; `hop_metres` stays for the model side. Limits stay (300 m more and 1.5 times).

## Proof
A scratch probe made the same choice with the sim's public calls (`CycleInput::on_track`, `cycle_rank`, the line check, the length). It did not call `relay_load_lines` itself.
- All 42 shipped files, 1,840 lines: **only 72 and CBE change.** 1,823 lines come out on the same route. 13 come out on another route that is no quicker, so they keep theirs. 2 seconds at most a city.
- In a real build of Melbourne from its inputs: the same two lines, all 108 running. Ten other cities built the same way: no line rerouted.

## The check overstates the rest
`hop_metres` adds up whole pieces of the save's path. Where a train turns just past a station, that piece is counted out and back in full, though the train goes only to the crossover.

| Hop | Check | Real | Map | What it is |
|---|---|---|---|---|
| Melbourne 72, High Street to Bell Street | 1,524 | 1,096 | 291 | real fault, mended |
| St Petersburg T1, museum to Vasileostrovskaya | 1,726 | 1,435 | 1,017 | turns about 200 m past its first stop, normal |
| Munich N20, Hauptbahnhof to Hauptbahnhof Nord | 7,121 | 527 | 241 | the map's line reverses here too |
| Munich S3, Ostbahnhof to Rosenheimer Platz | 2,352 | 1,817 | 1,090 | the same, about 360 m past |
| Munich S5, Ostbahnhof to Sankt-Martin-Strasse | 2,543 | 2,014 | 1,286 | the same |
| Prague 23, Kralovka to Malovanka | 4,948 | 322 | 72 | turns about 125 m past its first stop, normal |
| Budapest N19, Szent Gellert ter to Rudas | 1,579 | 1,188 | 960 | the map's line reverses here too |

T1 does not pass Vasileostrovskaya and return, as the task says.
After the fix the new check lists, on 39 builds: S3, S5, Moscow trams 23 and 30 at Voykovskaya (936 m, map 588) and Osaka KB at Suzurandai (1,436 m, map 730). Each turns at the nearest crossover, under 400 m past its stop. **Leave these.**

## Readers
- Train counts, round trips and capacity: worked out after this step, so they follow. CBE goes from 14 trains to 3 once T-8248's step has run too.
- `detours` in `auto_<city>.json`: read by `print_detours` and `cmd_ship`. Same shape, plus the direction.
- `relay_load_lines` itself does not change, so loading old saves is untouched.
- The crossover 72 used before may now be spare. It stays. Not checked.

## Tests and done
- Rust, `sim/src/track/wasm/mend_tests.rs`, under rule R21: a line ends at a through station and turns far beyond it; a second line lays a nearer crossover. After the call the first turns there, a line already on its quickest trip keeps its route, no piece is added, and a second call changes nothing.
- Python, `pipeline/test_realauto_places.py`: `detours` lists a hop long only on the way back, and not a normal turn on a long piece.
- Done command, together with T-8248: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, then `venv/Scripts/python.exe -m unittest trainworld/pipeline/test_realauto_places.py`. Both allowed for a Gemini and a Claude worker.
- Budget row: **Trip figures, sim** (`--full`, as routes move). No benchmark, no game run.
- Docs: `docs/architecture.md` "Real networks", one sentence.
- World data, after the rebuild: CBE from Dandenong to Lynbrook under 9 km, 72 at 291 m, no line lost.

## What the player sees
In a new Melbourne game CBE trains turn at Dandenong, and tram 72 leaves High Street straight away. Games already started keep the long way until the line is edited. A mend on load for one line in one city isn't worth it.

## Rebuild and shared files
Only Melbourne changes. One worker builds this and T-8248 on top of T-8256, in `realsave.rs`, `realauto.py`, `docs/architecture.md`. None of T-8252's files (`save.rs`, `runs.rs`, `wasm/saves.rs`, `wasm/lines.rs`).
