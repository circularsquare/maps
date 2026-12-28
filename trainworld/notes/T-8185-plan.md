# T-8185 plan, part 1: a station's push holds to the end of its piece

Track lead, 12-28. [M] = measured on Anita's save by the orchestrator's agent, [R] = read on master, [I] = inferred. I ran nothing. Second version: the first allowed half a metre and failed its check (`T-8185-check1.md`), which was right; its findings are worked in. The second check passed with three fixes (`T-8185-check.md`), also in. Part 2 (the false junction at the same place) is another cause and gets its own plan; this part doesn't wait for it.

**Hers, 12-28**, on 8800, a new Hong Kong game, Tong Mi's north mouth: "line still having weird issues again. thought we fixed these darn." Picture: `artifacts/trainworld/t8185-master-north.png`. Save: `C:\Users\anita\Downloads\trainsworld-hong-kong-day-1.save` (work on a copy).

## Cause
- [R] A station that moves tracks aside stores a push per track: from `s[0]` to `s[1]`, with a curve of length `l` at each end. `l` 0 means there is no curve back: the track goes on at its pushed place, either past the piece's end, or into the next station's push on the same piece.
- [R] `push_at` (`net/spread.rs`) tells those two apart by distance: `s[1]` within 0.000001 m of the piece's length is the end, and the last point is pushed; anything shorter is a seam, and the last point is left to the neighbor. `s[0]` has the same test.
- [M] At Tong Mi (node 36, piece 60, 330.5 m) both outer tracks have such a push, 6 m, to chainage 330.532 at the mouth (node 35). 5 m before the end the track is 12 m out, at the end 6. The singles it meets are at 12, so they do meet; only that last point is wrong.
- [M] The piece's length minus `s[1]` is 2.6 mm at Tong Mi and 6.4 mm at the save's other such station (station 27, two pushes, piece 6). Its other 6 pushes of this kind are within 0.00000001 m. [I] It drifts because one is a stored sum and the other is worked out again whenever the piece is fitted again.
- [M] From that one wrong point come the four gray rails (two 40 m links that aren't needed, and the outer tracks bent to the wrong point) and the line's swing: it ends at 12, so 6 m is eased onto a track that has its 6 m already, and it reads 17.25 m at 5 m in.
- [R] Two more places have the same test: `slice_push` (`lateral.rs`), which moves a push's ends when its piece is cut, and the caller of `is_held` in `net/spread/way.rs`, which decides whether a neighbor's push carries on. A push that stops 3 mm short is missed by both.

## Rule
**A push without a curve at an end holds to the piece's end when it stops within 5 cm of it.** No rule row changes; R4, R37 and R38 are what this makes true again.

- 5 cm is eight times the worst drift measured, and far below any real distance on track.
- Not half a metre: two stations' pushes can meet a little past a joint, and the second would then be read twice from the joint to where they meet. Within 5 cm of a joint that can still happen in theory; the new check would show it. Left as it is.
- Not a stored "to the end" mark: it changes the save format, still needs a distance to sort the saves there are, and has to be kept right through every cut and join.

## Change
1. One named constant and one function on `Push`, in `net/spread.rs`: "does this push reach end `w` of a piece `len` long" (no curve there, and within 5 cm). Who asks it in place of its own 0.000001 m:
   - `push_at`: where it reaches the end it holds all the way to `len` (or 0), not only to its stored `s`.
   - `slice_push` (`lateral.rs`), added to its own test, not in place of it: a push with a curve whose flat part runs past the piece's end keeps its handling.
   - `is_held` (`net/spread/parting.rs`): it takes the piece's length and asks this function, and `net/spread/way.rs` passes 0 or `len` where the push reaches the end. Changing only one of the two would make a drifted push read as not held.
   - `spread_clear` (`net/spread.rs`) looks as far as the piece's end where the push reaches it.
   - `shares_at` (`invariants.rs`).
   `zero_seam_meets` and `JoinSpread` ask another question (do two pushes meet) and stay.
2. Nothing is written to saves, and nothing stored is corrected: the stored end stays as it is, and is read right. Her save draws right as soon as it is opened.
3. **A check that would have caught it.** In `invariants.rs`, with I3: at each end of each piece with a push, the rail's offset at the end and 0.1 m inside it differ by less than 0.5 m. It runs in `EditProbe::after` on the pieces an edit touched, and over all pushed pieces once when a game is opened (`clockInvariants.ts`, under `if (sweptGame !== game)` alone, before `sweptGame` is set; the block around it also runs each time a sweep ends). Not inside `check_invariants_lines`, which runs after every edit and on every tick. It reads two points per track end, only on pieces with pushes.
   Not chosen: comparing every point of a line's row with its rail. A line rightly leaves its rail along every link between track ends, so that check needs exceptions, and here the rail itself was wrong.

**First step:** the piece's length minus `s[1]`, and `s[0]`, for every push with `l` 0 on every held save (the orchestrator's agent has a scan of this running: use its figures). If any lies between 2 cm and 1 m from its end with no other push starting there, stop and report: 5 cm would then be a guess.

**Stop and report** if any existing test's expected result changes, or if a track of a held save moves anywhere but in the last 5 cm of a piece and in the links from there to the next track (up to 40 m).

## What else reads it
`Rail::push_excluding` (`drawn.rs`), so rails, links, lines, trains, platforms, picking and `Ports` places all get the same answer from it; `invariants.rs`, `net/spread/lanes.rs`, `net/spread/way.rs`, `wasm/stations.rs`, `world/load.rs`. Nobody keeps a copy of the test after this.
- Stops and waypoints: neither reads pushes. Trams, metro, high speed: the same code. Schematic: doesn't read offsets.
- T-8179's landing 1 edits `spread_all` and what is around it in `net/spread.rs`: other functions. This one lands first and is small; T-8179 rebases.

## Check
- One test, in `wasm/offset_tests.rs` (spread_tests.rs is held by T-8144), named on the row R4: a pushed track whose stored end is 6 mm short of its piece's end reads the same at the end as just inside, at both ends, and still does after the piece is cut elsewhere; two stations sharing a seam in the middle still read one push there, not two. It fails on master.
- The new check run over every held save after load: how many pieces it finds on master, how many after. List the saves and stations it finds on master: those are places players see this too.
- One picture of her save at Tong Mi's north mouth, zoom 18, and one at its south mouth.
- Changelog, area `track`, a fix: "Fixed lines swinging off their track at the edge of some stations".

Size: about an hour, Opus (it is the sim's one source for where every rail lies).

## Production files
trainworld/sim/src/track/net/spread.rs#push_at#Push#spread_clear, trainworld/sim/src/track/net/spread/way.rs#*, trainworld/sim/src/track/net/spread/parting.rs#is_held, trainworld/sim/src/track/lateral.rs#slice_push, trainworld/sim/src/track/invariants.rs#*, trainworld/sim/src/track/wasm/invariants.rs#*, trainworld/app/src/workers/clockInvariants.ts#*, trainworld/sim/src/track/wasm/offset_tests.rs#*, trainworld/docs/track-rules.md

## Verdict
VERDICT: simplest (one answer in place of several copies of a test; no stored data changes)
derived state: none
visible: the line and its track run straight on through the station's edge, and the gray rails there are gone
goals: none further away
