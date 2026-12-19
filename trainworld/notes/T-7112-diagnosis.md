# T-7112 diagnosis (d7112, 12-19): Friesenstrasse turnback between two singles

Read-only. Code read on the 0.5.0.4 snapshot (`.tw-snap`, 3cf521f8d); probes with that snapshot's WASM in Node
(`artifacts/trainworld/scratch/d7112/probe.mjs`, results `p55.json`, `p55-oneway.json`, `p48.json` there).

## Her layout (trainsworld-berlin-day-55.save, 12-19 08:34; diagnostics (38))
- Friesenstrasse (330), 80 m platform on double 292 (331-332, 98.7 m), bare west end. The platform ends about 9.4 m
  before node 332, where 292 splits: upper single 291 -> 295 -> 290 to the quad at 321, lower single 293 -> 296 to 321.
- Double 292's tracks are one-way (733 way 1, 734 way 2). **Every single is two-way** (track way 3, `edge_way` 0).
- Her manual crossover was piece 294 (334-335) in this save; the session log shows `removeEdge 294` at 93 s, then seven
  refused stop clicks on Golssener Strasse (333) and station 324. Day-48 (12-17) has the same shape, crossover 293.

## 1. Why T-6889's test passed and her case fails
- `t6889_her_friesenstrasse_gets_an_auto_crossover` (and T-6822's `t6822_her_friesenstrasse_turns_at_her_crossover`)
  load her day-48 save, then **rewrite the five singles one-way** (`dirs = [1, 2, 2, 2, 2]`) whenever the save stores
  them otherwise, which it does (way 3). So both tests check a layout she never had. Same track, same ends, same split
  distance; the only difference is the singles' way. The synthetic `t6889_*` scenes (`scenes::one_way_legs`) are one-way too.
- Probes on the 0.5.0.4 WASM, new line Friesenstrasse then Golssener Strasse:
  - day-55 as stored: refused, `LinePath` (auto crossovers on and off).
  - day-55 with only the singles set one-way like the fixture: **added**, an automatic crossover laid past the split
    (path `292+ 291+ 295- 316- 318+ 317+ 287+ 297+ 305+`); auto off gives the offer (`NeedCrossovers`).
  - day-48 as stored (her crossover 293 present, singles two-way): `NoRoomForCrossovers:330:330`, auto on and off.
- Both her-save tests are `#[ignore]`d, so only named runs see them (T-6889, T-6930); about 19 track landings since
  never ran them. On 12-17 she said two-way singles worked: likely through v0.4 turning, which T-6668 removed on 12-18
  (a2b56adcd), after T-6889. Nothing tested two-way singles at that point.

## 2. Why the line ignores her manual crossover
- The turn she wants is a stub turn (R73; R27 lets it turn at the stop): westbound in on one single, across her
  crossover, then against the way of 292's other track into the platform, turn, out the right way.
- `stubturn.rs` `stub_track` (l.193): a 1-track piece takes part only if `edge_way(e) != 0`. `stub_at` returns at once
  when the crossover's end piece is a two-way single, and `stub_walk` skips two-way singles. So the wrong-way leg W
  from her crossover through the two-way single 293/296 to the one-way platform track is never built, and the router
  (`cycle.rs` `stub_steps`) has no turn there. This contradicts `stub_for_walk`'s own comment ("W may be two-way in
  part: only its one-way pieces are wrong-way legs") and T-6822's stated invariant (turning depends on tracks, R1).
- `turn_room`'s `mate` cannot see it either: `crossover_at_node_info` only finds crossovers across a host double
  (`pair_on` fails at the split).

## 3. Why the automatic path says "No room"
- A crossover on 292 itself needs `xo_least` (an S over 4 m pitch at the kind's min radius), far more than the 9.4 m
  between platform and split: `turn_room.walk` false. `mate` false (above). Only `split` remains (T-6889's
  `lay_past_split`), and the crossover it lays needs the same stub leg through a two-way single to the platform, so no
  cycle closes over it. The proposer then names Friesenstrasse as short of room (`name_short`, from == to: "No room for
  a turnback crossover at Friesenstrasse"); `toggle_stop` itself reports `LinePath` on day-55 (the masking
  T-6889-diagnosis-2 already noted). Not pinned without an instrumented build: whether the proposer or the placer
  refuses first. The cause is the same either way: setting the singles one-way alone makes it work.

## 4. The general fault and where else it bites
- Whether a train may turn back is decided by the stored way of single-track pieces, not by the tracks it actually runs
  against. Any stub turn whose W passes a two-way single fails: a double splitting into two-way singles at a terminus
  (this case), a two-way single branch into a one-way double's end station, a two-way single between a crossover and
  a platform. Players draw two-way singles whenever they set "both ways", and setting both ways spreads "out to the
  junctions" (day-55's quad outer tracks are two-way too).
- Test practice: her-save tests rewrote her save before testing and sit outside the suite. A her-save test should load
  the save as stored, and run in the full suite (or a fast named list the landing gate runs).
- Rows: R73 (its one-way-single limit lives only in code), R80 (T-6889's check name), R27, R1.
