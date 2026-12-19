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
  - **Corrected in round 2:** this holds only for ways *pinned* per single (`set_edges_oneway`, what the fixture and
    the probe do). Set the game's way (one-way on the quad's track, which singles then follow as their automatic way),
    the same values fail. "Setting the singles one-way alone makes it work" is wrong as stated.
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
  refuses first. (Round 2: pinning the singles one-way makes it work; one-way by the game's automatic way does not.)

## 4. The general fault and where else it bites
- Whether a train may turn back is decided by the stored way of single-track pieces, not by the tracks it actually runs
  against. Any stub turn whose W passes a two-way single fails: a double splitting into two-way singles at a terminus
  (this case), a two-way single branch into a one-way double's end station, a two-way single between a crossover and
  a platform. Players draw two-way singles whenever they set "both ways", and setting both ways spreads "out to the
  junctions" (day-55's quad outer tracks are two-way too).
- Test practice: her-save tests rewrote her save before testing and sit outside the suite. A her-save test should load
  the save as stored, and run in the full suite (or a fast named list the landing gate runs).
- Rows: R73 (its one-way-single limit lives only in code), R80 (T-6889's check name), R27, R1.

## Round 2 (day-56, one-way singles)
d7112b, read-only. Probes `artifacts/trainworld/scratch/d7112b/probe2.mjs` (results `*.json` there) on the 0.5.0.4 WASM
(`.tw-snap`, 3cf521f8d) and on master's (main-tree build of 07:49, at 98d1d5bad): same answers on both.

**What she did (diagnostics (39), the same session as (38)).** Crossover 294 deleted at 93 s. At 944-976 s: one-way on
the quad's outer tracks (287/297/305, slot 3 way 1 and slot 0 way 2) and on single 296 (explicit). Stop clicks on
Golssener at 962 s and 986 s refused, **with no crossover between the singles**. At 1038 s she drew one (nodes 354-355),
undo was refused three times, she deleted it (1061 s), clicks refused. She never clicked a stop while it existed.
- Q1. Stored ways equal the probe's: 291 way 1, 293/295/296/290 way 2 (plus 316/317 from the split), all agreeing with
  the platform tracks (eastbound chain 291-295-316-290 to the quad's -6, westbound 317-296-293 from +6). The difference is
  how they're held: 293/296/317 pinned (`edge_oneway` 2, from her click on 296); **291/295/316/290 automatic**
  (`edge_oneway` 0, following the quad's one-way -6 end, R55). The probe pinned all five.
- Q2. Day-56 as stored: `LinePath`, auto on and off (hover tier 3). Pinning 290/291/295/316 to the same values and
  nothing else: added, auto crossover laid (auto off: `NeedCrossovers`). So the refusal comes from the automatic way:
  - `ways.rs` `link_vote`: a single linked at a run's end votes "both ways". Any crossover laid onto an automatic
    one-way chain (the player's or the planner's) re-derives that chain two-way. Shown directly: drawing 354-355 on
    day-56 turns 290/291/295/316 to way 3 (`m56.json`).
  - Auto path: `plan_crossovers_for_edit_inner` plans the cycle on the current ways, lays the candidate on a sketch
    (chain turns two-way), then verifies the line on the sketch; that fails, outcome `Unreachable`, so `toggle_stop`
    says `LinePath`, not an offer or "no room". (Inferred from the pinned/automatic A-B; not instrumented.)
  - Manual crossover: seen. Redrawn on day-56 it is used (accepted, auto off too) only because the westbound chain is
    pinned and the stub turn runs on it. With both chains automatic (`m56auto.json`) every single turns two-way and
    the click says `NoRoomForCrossovers` at Friesenstrasse: round 1's point 2 (`stub_track`, two-way singles).
- Q3. Master: identical results (`M-*.json`) for stored, pinned and redrawn-crossover cases.
- Q4. Rule: drawing or auto-laying a crossover changes no track's way (R12: no track's direction changes to let a
  train turn; precedence: player act and existing track stay put). Her crossover between two singles is used whenever
  a train can run through it, whatever the singles' stored way; deleted, the planner lays one where there is room.
  Breaks: (a) `ways.rs` `link_vote` (a crossover single votes "both", flipping automatic singles; R55 as written
  allows it, R12 forbids it); (b) `stubturn.rs` `stub_track` (two-way singles can't carry a stub turn, R73);
  (c) the planner verifies on ways the lay changed, and maps that to `LinePath`. Fix (a) removes (c).
- Q5. Both her-save tests pin the ways with `set_edges_oneway`, a path no player has: the game sets ways on the
  double or quad and singles follow automatically. And they're `#[ignore]`d. A test that catches it: day-56 as
  stored, checked in, run in the suite: (1) new line Friesenstrasse then Golssener is added with an auto crossover and
  every track's way unchanged; (2) crossover drawn 354-355 by `add_route` leaves every way unchanged and the click is
  accepted with auto off.
- Side findings: Golssener's crossover 299 joins -6 to +2, and +2 leads to the south-west double, not to +6 where
  the westbound single starts. So no short way back exists: the accepted lines run wrong-way on +6 for about 430 m
  (auto case) or turn beyond Golssener (manual case). The three refused undos at 1057 s are unexplained.
