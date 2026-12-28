# T-8185 plan, part 1: a station's push holds to the end of its piece

Track lead, 12-28. [M] = measured on Anita's save by the orchestrator's agent, [R] = read on master, [I] = inferred. I ran nothing. Part 2 (the false junction at the same place) is another cause and gets its own plan; this part doesn't wait for it.

**Hers, 12-28**, on 8800, a new Hong Kong game, Tong Mi's north mouth: "line still having weird issues again. thought we fixed these darn." Picture: `artifacts/trainworld/t8185-master-north.png`. Save: `C:\\Users\\anita\\Downloads\\trainsworld-hong-kong-day-1.save` (work on a copy).

## Cause
- [R] A station that moves tracks aside stores a push per track: from `s[0]` to `s[1]`, with a curve of length `l` at each end. `l` 0 means there is no curve back: the track goes on at its pushed place, either past the piece's end, or into the next station's push on the same piece.
- [R] `push_at` (`net/spread.rs`) tells those two apart by distance: `s[1]` within 0.000001 m of the piece's length is the end, and the last point is pushed; anything shorter is a seam, and the last point is left to the neighbor. `s[0]` has the same test.
- [M] At Tong Mi (node 36, piece 60, 330.5 m) both outer tracks have such a push, 6 m, to chainage 330.532 at the mouth (node 35). 5 m before the end the track is 12 m out, at the end 6. The singles it meets are at 12, so they do meet; only that last point is wrong.
- [I] The two lengths differ by a hair because one is a stored sum and the other is worked out again whenever the piece is fitted again. The agent is measuring by how much.
- [M] From that one wrong point come the four gray rails (two 40 m links that aren't needed, and the outer tracks bent to the wrong point) and the line's swing: it ends at 12, so 6 m is eased onto a track that has its 6 m already, and it reads 17.25 m at 5 m in.
- [R] `is_held` (`net/spread/parting.rs`), which decides whether a neighbor's push carries on, has the same test with the same 0.000001 m.

## Rule
**A push without a curve at an end holds up to the piece's end when it stops within half a metre of it.** No rule row changes; R4, R37 and R38 are what this makes true again.

Half a metre is what `Op::JoinSpread` already uses for "these two pushes meet". It can't swallow a real seam: the neighbor's push would have to lie whole within the last half metre of the piece.

## Change
1. `net/spread.rs`: one function on `Push` answers "does this push hold at `s` on a piece `len` long", with the half metre as one named constant. `push_at` and `is_held` both ask it, for both ends, and their own tests go. `JoinSpread` (`world/ops.rs`) takes the constant for its 0.5.
2. Nothing is written to saves, and nothing stored is corrected: the stored end stays as it is, and is read right. Her save draws right as soon as it is opened.
3. **A check that would have caught it.** In `invariants.rs`, with I3: at each end of each piece with a push, the rail's offset at the end and 0.1 m inside it differ by less than 0.5 m. It runs where I3 runs (dev builds, the pieces an edit touched), and once over all pushed pieces where `check_invariants_lines` runs. It reads two points per track end, only on pieces with pushes.
   Not chosen: comparing every point of a line's row with its rail. A line rightly leaves its rail along every link between track ends, so that check needs exceptions, and here the rail itself was wrong.

**First step:** print, on her save, the piece's length minus `s[1]` for every push with `l` 0, on every held save too. If any lies between 0.05 m and 5 m from its end with no neighbor's push starting there, stop and report: the constant would then be a guess.

**Stop and report** if any existing test's expected result changes, or if a track of a held save moves anywhere but in the last metre of a piece.

## What else reads it
`Rail::push_excluding` (`drawn.rs`), so rails, links, lines, trains, platforms, picking and `Ports` places all get the same answer from it; `invariants.rs`, `net/spread/lanes.rs`, `net/spread/way.rs`, `wasm/stations.rs`, `world/load.rs`. Nobody keeps a copy of the test after this.
- Stops and waypoints: neither reads pushes. Trams, metro, high speed: the same code. Schematic: doesn't read offsets.
- T-8179's landing 1 edits `spread_all` and what is around it in `net/spread.rs`: other functions. This one lands first and is small; T-8179 rebases.

## Check
- One test, beside the seam tests in `wasm/spread_tests.rs`, named on the row R4: a pushed track whose stored end is 0.4 mm short of its piece's end reads the same at the end as just inside, at both ends; two stations sharing a seam in the middle still read one push there, not two. It fails on master.
- The new check run over every held save after load: how many pieces it finds on master, how many after. List the saves and stations it finds on master: those are places players see this too.
- One picture of her save at Tong Mi's north mouth, zoom 18, and one at its south mouth.
- Changelog, area `track`, a fix: "Fixed lines swinging off their track at the edge of some stations".

Size: about an hour, Opus (it is the sim's one source for where every rail lies).

## Production files
trainworld/sim/src/track/net/spread.rs#push_at#Push#zero_seam_meets, trainworld/sim/src/track/net/spread/parting.rs#is_held, trainworld/sim/src/track/world/ops.rs#JoinSpread, trainworld/sim/src/track/invariants.rs#*, trainworld/sim/src/track/wasm/invariants.rs#*, trainworld/sim/src/track/wasm/spread_tests.rs#*, trainworld/docs/track-rules.md

## Verdict
VERDICT: simplest (one answer in place of two copies of a test; no stored data changes)
derived state: none
visible: the line and its track run straight on through the station's edge, and the gray rails there are gone
goals: none further away
