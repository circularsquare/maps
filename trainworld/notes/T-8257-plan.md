# T-8257 plan: lines that overshoot a stop and come back

VERDICT: simplest. Run the build's turnback step a second time, and let the check read the lengths trains really run. It mends the two real faults, both in Melbourne. The other listed hops are normal turns or were overstated by the check.

## Rule
**Each line of a real network takes its quickest round trip on the finished network, not on the part laid before it.** This is track rule R21 (one router, quickest full round trip) applied to the build. No new rule row.

## Cause
- `sim/src/bin/realsave.rs`, the loop calling `cycle_line` ("Lay each line's turnback crossovers"): lines get their turns one after another. A line laid early can only use the crossovers there at that moment, plus its own. A later line's nearer crossover is never offered to it.
- Shown by running the same loop again on the finished shipped files: in Melbourne two lines take a shorter way with no new crossover, and in the 32 other files built the current way nothing changes at all (9 older files not tried).

| Melbourne line | Now | After a second pass |
|---|---|---|
| 72, leaving Stop 57 High Street | 1,096 m to Stop 58 | 291 m |
| CBE, leaving Dandenong | **68,150 m to Lynbrook** (map 8,420): on past Dandenong for 30 km, then back | 8,409 m |

- **CBE is new and the worst case.** A train's round trip takes 130 minutes at the busiest hour, and the line has 14 trains. Nobody listed it because `detours` (`pipeline/realauto.py:1651`) reads only the way out, and this is the way back.
- Not known: why CBE's first pass did not lay its own crossover near Dandenong. The second pass answers it either way.

## The check overstates
`hop_metres` adds up whole pieces of track from the save's path. Where a train turns just past a station, the piece it turns on is counted out and back in full, though the train uses only the part up to the crossover. The game's own lengths (`svc.lines[l].runs[r].stop_s`, metres along the run):

| Hop | Check | Real | Map | What it is |
|---|---|---|---|---|
| Melbourne 72, High Street to Bell Street | 1,524 | 1,096 | 291 | real fault, mended by the second pass |
| St Petersburg T1, museum to Vasileostrovskaya | 1,726 | 1,435 | 1,017 | turns about 200 m past its first stop, normal |
| Munich N20, Hauptbahnhof to Hauptbahnhof Nord | 7,121 | 527 | 241 | the map's line reverses here too, normal |
| Munich S3, Ostbahnhof to Rosenheimer Platz | 2,352 | 1,817 | 1,090 | the map's line reverses here too, about 360 m past |
| Munich S5, Ostbahnhof to Sankt-Martin-Strasse | 2,543 | 2,014 | 1,286 | the same |
| Prague 23, Kralovka to Malovanka | 4,948 | 322 | 72 | turns about 125 m past its first stop, normal |
| Budapest N19, Szent Gellert ter to Rudas | 1,579 | 1,188 | 960 | the map's line reverses here too, normal |

So T1 does not pass Vasileostrovskaya and return, as the task says. It runs a little past the museum stop and comes back through it.

## Changes
1. `realsave.rs`: run the turnback loop once more over all lines, each with its stored way back cleared (`d.back = None`) and its way out kept. Take the new way only if the line still runs. One function called twice. On the second pass print the lines whose length changed.
2. `realsave.rs` `_real_track.json`: write per line the metres between stops for both directions, from `stop_s`.
3. `realauto.py` `detours`: compare those with the model, both directions. The walk over the save's edges goes; `hop_metres` stays for the model side. Limits stay (300 m more and 1.5 times).

Cost: 0.1 to 21 s a city (Osaka), in the build only. No change for players' edits, loading or speed.

## What the new check lists
Tried on 39 builds. Besides 72 and CBE: Munich S3 and S5, two Moscow trams (23 and 30) at one place by Voykovskaya (936 m, map 588), Osaka KB at Suzurandai (1,436 m, map 730). Each turns at the nearest crossover, 170 to 370 m past its stop. Over 400 m longer one way than the other, but not on that list: Melbourne WIL, Osaka Wakayama Line, a Guangzhou line at Zhuliao, and New York G (no map figure to compare).
**Leave these.** They are few, trains do turn beyond the platform there, and each costs under a kilometre.

## Readers
- The way back a line runs: train counts, round trips and capacity all follow in the build, since trains are given out after the loop. So the second pass goes before T-8248's fitting of trains. CBE will need fewer trains or run more often.
- `detours` in `auto_<city>.json`: `print_detours` and `cmd_ship`. Same shape, plus the direction.
- A crossover the first pass laid and nobody now uses may stay (72). It costs nothing to leave. Not checked.

## Tests
- Rust, on a small network: a line ending at a through station, then a second line whose crossover lies nearer. After both passes the first turns at the nearer one, and a third pass changes nothing.
- Python, `detours`: a hop long only on the way back is listed; a normal turn on a long piece is not.
- After the rebuild: Melbourne's CBE from Dandenong to Lynbrook under 9 km, 72 at 291 m, and no line lost in any city.

## What the player sees
In a new Melbourne game, CBE trains turn at Dandenong and no longer run 30 km on towards Pakenham, and tram 72 leaves High Street straight away. Games already started keep the long way until the line is edited. A mend on load for one line in one city is not worth it.

## Rebuild and shared files
- Only Melbourne changes. It comes with the joint rebuild for T-8248 and T-8256. If that waits long, Melbourne alone is worth shipping for CBE.
- Moscow: two lines get no way back on the second pass and keep what they had, as step 1 says. All 103 still run.
- Shared with T-8248 and T-8256: `realsave.rs` (T-8256 before the first pass, this right after it, T-8248 after trains are given out), `pipeline/realauto.py`, `docs/architecture.md` "Real networks".
- None of T-8252's files. `cycle_line` (`wasm/mend.rs`) is called, not changed.
