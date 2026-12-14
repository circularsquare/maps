# T-6491 plan: an added track connects by itself

## Settled (orchestrator 9, 12-14; wins over "Question for Anita" below)
- **Joins only a loose end it lines up with** (Anita 12-14 16:05, after Berlin Central: "they can join a loose end they line up with and not merge into the track beside them"). This wins over the table and rule below: the row "No free track; its neighbour carries on: merges" goes, and so does curving onto a track that isn't loose. With no such end, the added track stays loose.
- **Direction:** an added track runs the same way as the track it joins (R68, Anita 12-11).
- **Two clicks on a double with no side chosen:** she has no preference ("whatever we currently do, we can juts keep it like that"). What two clicks give today is two tracks
  each way, so that result stays: the second track goes to the side whose direction has fewer tracks, where neither side has less room. A side the player chose always wins.

Read from master 8dc155a1a; nothing built or run. Paths are under `trainworld/sim/src/track/` unless they start with `app/`.
**Two landings.** **1, this task** (about 75 min): Add a track connects. **2, to file** (about 35 min): saves that already have the break are joined on load.
One answer from Anita is needed before landing 1 starts ("Question for Anita" below).

## The 11-21 call, and what replaces it
Anita doesn't recall it because it was an answer to a bundled question and never reached DECISIONS.md. Where it is written:
| Place | Words |
|---|---|
| `notes/asks-log.jsonl` line 173 (a-2026-11-21-21, asked) | "should a new track connect at the junctions at the ends of the run ... or end loose until Build crossovers lands ...? I'd connect it, else no line can use it until 8b." |
| same file, line 174 (her answer as logged by the orchestrator) | "loose, manual connection only; two added at once connect to each other" |
| `notes/T-4023.md` line 46 | "Added track: loose at both ends, manual connection only; two tracks added at once connect to each other." |
| `wasm/crossings.rs`, comment on `add_track` | "connects to nothing at the segment's ends (her 11-21 call: connections are manual)" |

**Replaced by her 12-14 words:** "i guess we ned to have add a track connect a new track by itself, yes" and "i think we can just reverse the 11-21 calll completely."
One DECISIONS.md line (Track), quoting both and naming a-2026-11-21-21 as reversed.

## Model and invariant
**An added track's end joins what a single track drawn by hand onto the same spot would join.** Add a track stops making loose ends where there is track to join.

Add a track has no click, but it can name one: the track end a player would click. So:
1. The new track is laid beside its neighbour as today.
2. At each end of the stretch, **the pick is the track end across the joint nearest the new track's drawn end**. A free end (one that carries on to nothing) wins a tie. Ends further in than the track its neighbour carries on to are left out, so the new track never crosses the one beside it.
3. That pick goes through T-6476's `clicked_ends`, and `link_end` writes the join. Both are what a drawn single uses. No second matcher.
4. The lay step already eases a laid end onto the rail it joins (`end_eases`), so an end beside the track, not on it, curves in by itself. Only the new track bends.

| At the joint | What the new track does |
|---|---|
| A free track ends exactly there (gloomilktea) | Carries straight on into it |
| A free track ends a little to the side | Curves onto it |
| No free track; its neighbour carries on | Merges into that neighbour's track, as a drawn single would |
| Another added track from the same edit | They join each other, in any order of the pick |

**Why not simpler.** Storing `Join::Auto` in place of `Join::Loose` is one word, but ends with ids join only by stored pairs (T-4826), so gloomilktea's joint would stay broken. Joining exact ends only leaves every ordinary added track dead at both ends, which is the call she reversed.

## What still doesn't connect
Only what a drawn track couldn't join either:
- **Nothing across:** the stretch ends at a bare track end, or all other track leaves on the same side.
- **Another kind:** a busway, or rail against street tram, wherever `clicked_ends` gives no target.
- **The middle of a crossover**, or a single already merging onto another track there.
- **No room for the curve:** the track ends too close for its smallest radius. A drawn track is refused; here the track is still added and that end stays loose.
- **It would move placed track or stop a running line.** That end stays loose. This should never show; it is the guard for "nothing placed may move".

Connecting by hand stays, with its tag "Draw from here to connect this track".

## Changes, landing 1
1. **wasm/crossings.rs `add_track_plan`**: after the accepted stretches are known, lay them on a sketch and join their ends there, one at a time, each on the sketch with the one before it. One at a time because `link_end` takes one join a node per call. The joins go in the same batch, so it is one undo and the preview sees them. A join that is refused, moves a placed rail or stops a line is left out; the track itself never becomes refused.
2. **wasm/crossings.rs, new `added_pick`**: step 2 of the model, from `Network::meet_ends`. "Free" is asked of `track_partner`, never of the stored pairs: a joint nobody has edited stores none and still connects by rule (see North America below).
3. **wasm/crossings.rs `segment_ops`**: the new track's ends start unjoined, not loose. A two-way single made double keeps today's path (`clear_end`), where the rule already pairs a double to a double.
4. **Direction**: the added track takes its way from `carried_ways` for its own slot, as `drawn_added_track` does (R68). Where that gives none, today's rule stays (opposite its neighbour). See the question.
5. **ends.rs `opened_spreads`**: an added track's end never opens a station's spread. It goes the way T-6478 sends a branch: it takes the rest of the curve as its own stored push (`carried_pushes`), and the station isn't laid again. `LaidEnds` says which ends were added.
6. **Joining a track that had merged.** Add on stretch A merges its end into the neighbour; a later Add on stretch B meets it there. The two join, and `keep_on_track` drops the old merge, as it does for drawn track (R13). If a line runs over that merge, the line keeps it and B's end stays loose.
7. **Docs.** docs/track-rules.md: one new row, "An added track's end joins what a single drawn to the same spot would join." docs/track-and-service.md "Add a track": the way, ends and connecting sentences. docs/ui-building.md: "(an added track's loose end)". wiki/tracks.md "More tracks". docs/test-scenes.md: a row for this save. DECISIONS.md as above.

## Landing 2, to file: old saves join on load
- **What joins:** an end stored loose and a free end across the joint, where the drawn rails meet within `MEET_M`, the level is the joint's, and a train could run through in at least one direction. Found by the same `added_pick`, written by the same `link_end`.
- **What doesn't:** no merges and no curves. Those would add track shape to a finished map. So no rail moves and no ease or push is touched.
- **Where:** wasm/saves.rs, after the old off-track links step, once, for saves below a new level (`trainworld/sim/save-levels/T-6491b.level`; a level only, no new block).
- **Lines:** a join only adds ways through, so stored routes stay valid. A check in the tests: the lines that ran before run after, on the same paths.
- **What a player notices:** nothing on opening. On gloomilktea's save the six proposed crossovers stay until a stop of that line is next edited. Then the route is worked out again and the ones no line uses are removed. The waypoint still sends trains to Yongsan twice until it is removed.

**Where it would act (read from the saves, with stored eases and station pushes counted in):**
| Save | Joint | Found | Joins? |
|---|---|---|---|
| gloomilktea, Seoul | 543 m from Yongsan | 2 ends at +10 and +6 m, exact, same ways | **Yes, both** |
| Her Tallinn (day 121) | 161 m from Northwest Sojamae | a double meets a double, one track of two joined; exact, same way; no line uses either | **Yes** |
| Her Tallinn | 252 m from Kriidi | the same; line 29 runs both ways on the other track | **Yes**; line 29 keeps its route |
| Her North America (day 640) | 107 m from Dey St Passageway | third tracks of two three-track pieces, both loose, exact; one is one-way, one two-way | **Yes** |
| Her North America | 87 m from Beaubourg | ends line up, but the double across is already joined to the other two tracks (line 217 runs over it) | **No.** My first scan was wrong here: it read "no stored pairs" as "free" |

No station push touches any of these ends.

## Fits with T-6476
**Order: T-6478, then T-6476, then this.** T-6478 gives `carried_pushes`. T-6476 makes `clicked_ends` the one list of ends a click means. This task only adds a caller. Nothing in T-6476's plan changes. If it lands in another shape, use whatever the drawn single calls by then; don't write a list here.
- **T-6467** (running) edits `drawn_added_track` in the same file. Start after it.
- **T-6483** deletes `link_ends` and `link_pick`; `link_end` stays and has this new caller, so tell its planner.
- **T-6487** (reversing never moves what a track joins) makes these joins safe to reverse. No order needed.

## Deletes
- `Join::Loose` as Add a track's default at a stretch's ends, and the comment quoting the 11-21 call. `Join::Loose` itself stays: old saves hold it, and an end with nothing to join is still loose.
- The sentences in the docs and wiki that say an added track connects to nothing.

## Readers (from a search; tests left out)
```
Join::Loose written      wasm/crossings.rs:261 (only writer)  tracks.rs:60 (load)
Join::Loose read         compile.rs:461  net/conns.rs:228 789  net/corridor.rs:68 119  tracks.rs:81 535 642  ways.rs:192
                         wasm/draw.rs:987  wasm/oneway.rs:308  wasm/rebuild.rs:777 797  wasm/route.rs:1026 1778 1794 1862 2121
link_end                 wasm/route.rs:1823 (owner) 1889  wasm/crossings.rs:506
carried_ways             net/conns.rs:1070 (owner)  wasm/crossings.rs:519  world/reroute.rs:405
opened_spreads           ends.rs:312 (owner)  world/reroute.rs:98  world/load.rs:269 280 293  wasm/mend.rs:252
widen_piece              wasm/crossings.rs:283 (owner) 272 469
roomier_left             wasm/crossings.rs:195 (owner) 138  wasm/rebuild.rs:1175
add_track_plan           wasm/crossings.rs:127 (owner) 32 43
loose_track_ends         wasm/snapshot.rs (owner)  app/src/workers/stateRowsParts.ts:415
add_track from the app   app/src/workers/clockEdits.ts:255 785
```

## Tests, landing 1, in wasm/addtrack_tests.rs
- **First, and it must fail on master: gloomilktea's joint by hand.** Six tracks, each pair running both ways; a double drawn on from their middle two; Add a track twice on the side where two tracks are free. Both new tracks carry on into the free ones, the ways agree, and a line set to the outer pair on both sides gets a round trip with no crossover laid. On master the new ends join nothing and the line needs crossovers. Both running sides.
- **An ordinary double between two junctions:** the added track merges at both ends and a train can run through it.
- **An end to the side** curves on, and an end with no room stays loose while the track is still added.
- **Order:** two stretches picked at once, and one after the other, end the same.
- **Nothing placed moves**, checked with `assert_rails_kept` in every test here, plus one with a station's curve across the joint and one with a platform on the stretch.
- **Preview equals edit**, and one undo takes out track and joins.
- **Tests that state the old rule and change with it:** in `t4024_double_to_four_tracks_in_two_adds` the direction and unjoined checks; others in that file only where they say an added end joins nothing. List each in the report with its old and new line. Any other failure: stop and report.

**Landing 2:** an ignored test on the real save (`load_real` in wasm/mend_tests.rs shows how), `artifacts/trainworld/scratch/discord-1214/fetched/1582042052181499904-1-trainsworld-seoul-day-26.save`: before, the two ends join nothing; after, they join, no rail moved, and every line that ran still runs on its path. A hand-built one of the same shape stays in the suite, with a second joint like Beaubourg's that must be left alone.

## Question for Anita
**Which way should an added track run?** Today it runs opposite to the track beside it. If it merges into that track at each end, it would meet trains head on and nothing could use it.
- **My pick: the same way as the track it joins**, as a drawn track does. A third track is then a passing track at once. With no side chosen, a second click goes on the other side, so two clicks on a double give two tracks each way, beside each other (A A B B). That is already how a drawn four track comes out.
- The cost: two clicks no longer give two doubles side by side (A B A B), except where the new tracks line up with ones laid that way, as on gloomilktea's map. Directions can still be changed afterwards.
- Other way: keep opposite. Then an added track beside a plain double can't usefully connect at all.

It follows from "as a drawn track would", but it changes what a click gives, so it is hers. The side choice is a small part of `roomier_left`: where neither side has less room, the side whose direction has fewer tracks.

## What the player will see
Adding a track to a stretch gives a track trains can use. Where it lines up with a track that stopped at the joint, it carries on into it. Elsewhere it curves into the track it meets. Nobody has to find the loose end and draw to it. Track already on the map stays where it is.
Changelog (track): "adding a track now connects it at both ends". No new in-game text. The hover "Each segment goes to the next junction or track end" stays true.
**Not asked for:** nothing beyond the question above.

## Edit time and derived state
- **Edit time:** a few joint lookups and sketches per stretch, on a click and on its price hover. No whole-world scan and no cache skipped. If the hover on a large selection is slower than master's in the same run, report it.
- **Derived state:** none new. The join is a stored pair, the bend a stored ease, as for drawn track. Landing 2 runs once per old save.

## Done command
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, `node trainworld/checks/gates.mjs --change fix`, and one game run after `agent_cargo.py wasm`: add a track to a double between two junctions, ghost and placed. Landing 2: the same, plus opening gloomilktea's save and editing one stop of its third line after taking out the waypoint: no crossover near Yongsan.

## Production files
Landing 1, plus wasm/addtrack_tests.rs:
```
trainworld/sim/src/track/wasm/crossings.rs#add_track#add_track_plan#added_pick#segment_ops#roomier_left
trainworld/sim/src/track/ends.rs#LaidEnds#opened_spreads
trainworld/sim/src/track/world/reroute.rs#apply_rerouted_inner
trainworld/docs/track-rules.md
trainworld/docs/track-and-service.md
trainworld/docs/ui-building.md
trainworld/docs/test-scenes.md
trainworld/wiki/tracks.md
trainworld/DECISIONS.md
```
Landing 2, plus wasm/mend_tests.rs:
```
trainworld/sim/src/track/wasm/saves.rs
trainworld/sim/src/track/save.rs
trainworld/sim/save-levels/T-6491b.level
trainworld/docs/track-and-service.md
```

## Estimate
Gemini Neon. Landing 1 about 75 minutes (first test 10, joins 30, direction and station curve 15, tests and gates 20), about 120 lines. Landing 2 about 35, about 50 lines. Nearest landings by size: T-6186 (+378/-92, the last track added beside a piece with joins) and T-6141 (+37/-22). The minutes are a guess: the token log has no builder rows for those two.

**Least sure of:** change 5. It leans on T-6478's `carried_pushes`, which is not landed. If that takes only whole drawn pieces and not one track of a wider piece, an end on a station's curve stays loose in this landing, and the rest is its own task.

VERDICT: simplest
