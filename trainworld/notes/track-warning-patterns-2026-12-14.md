**Summary for Anita**
- Yes, there are patterns. I sorted 157 finished track fixes since 11-25 and 29 open ones; nearly all come from five things the game works out in more than one place.
- Three of the five already have plans that remove the cause, being built now: trains off their track, new track joining a different track than you clicked, and lines bunching at big stations. Let those finish.
- The biggest group has no such plan: track near a station that moves, kinks or is refused when you draw beside it (46 fixes, 6 open). A station still re-lays its own curve when you extend track from its end. I would end that: only editing the station moves its tracks.
- The red banner is both noisy and blind. It lists one cause once per join (boblovespi's 196), counts gaps far smaller than a pixel, shows nothing new after 200, and stays quiet when a station moves your track.
- Lines that stop running are mostly old saves meeting the new turnback rule. That model is fine.
- First: the banner (about 90 minutes), then the station change (two landings, about 105 minutes).

**How I counted.** Read only; nothing was run or changed. I read all 621 track-tagged archive titles dated 11-25 to 12-14, `notes/repeats.md`, the plans and the diagnosis notes, then sorted the tasks about these faults. A title can hide a second cause. Features, panels and speed work are left out.

**1. Cases by root cause**

| # | Cause | Fixed | Open | Examples | Gone? |
|---|---|---|---|---|---|
| C | A rail's sideways place is a sum of layers, and a station re-lays its curve after track edits | 46 | 6 | T-5230, T-5880, T-6121, T-6414, T-6433; open T-6478, T-6304, T-6479 | Patched. Branches leave it with T-6478; carrying straight on does not |
| F | Lines stop running: old saves and turnback room under the real-crossover rule | 35 | 5 | T-6299, T-6336, T-6410, T-6428; open T-6338, T-6366 | Model fine (route stored once); cases come from converting saves |
| A | Where a line's stroke lies and how two strokes meet at a join, worked out by the page | 32 | 3 | T-5349, T-6004, T-6405, T-6431, T-6473; open T-6495, T-6432, T-5464 | Patched. T-6495 fixes where it starts from, not the joins |
| D | Which track was clicked, guessed again at each step | 22 | 8 | repeats.md's ten (T-3190 to T-6417), T-5194, T-6146; open T-6476, T-6481 to T-6483, T-6485 to T-6488 | Gone once the T-6476 family lands |
| E | Which track end joins which | 17 | 4 | T-4826, T-6111, T-6150, T-6416; open T-6491, T-6494, T-6467, T-5499 | Mostly gone. Left: junctions nobody has edited, added tracks |
| B | Where a train sits across its track, a second copy on the page | 5 | 3 | T-4075, T-4816, T-5459; open T-6201, T-6480, T-6477 | Gone after T-6201 and T-6477 |

T-6115, T-6183, T-6197 and T-6417 belong to both C and D; they are counted under D, as repeats.md has them.

**2. The one fact in each big group**
- **C.** A rail's place is stored offset + end easing + the station's push + linked-end follow, summed in `drawn.rs` `Rail`. A track edit re-works the push: `opened_spreads` (ends.rs:312), then `apply_spread_updates` (world/ops.rs), then `spread_group` and `even_stop`. Three readers each test "is this on the station's curve" their own way (notes/T-6304-diag.md, part A). The rules page gained R59, R66, R85, R86, R87 and E29 for this one thing.
- **A.** The sim sends rows on rails. The page then places each stroke end from the piece's centre line (`placeAt` in ribbonSlots.ts, `bandPoints` at networkLines.ts:379) and reconciles the two sides of a join afterwards (`joinLineAxes`, networkLines.ts:561-585). The check works it out a third time (`drawnEnd`, drawnJoins.ts:9-24).
- **D.** The pick is re-read by `bundle_pick` (net/conns.rs:580), `single_track_pick` (wasm/route.rs:1534), `link_pick` (wasm/draw.rs:954), `carry_pick_across` (wasm/route.rs:1499) and `pointerJoin` (trackSnap.ts).
- **B.** The sim gives the centre line every 50 m; `makeSamples` (networkLines.ts:717) and the shader add the track offset and blend it.

**3. Where the checks are the noise**
- **One row per join.** runtimeInvariants.ts:17 keys a break on its full text (piece ids, distance to two decimals). notes/T-6405.md counts boblovespi's banner at 200 shown, 195 of one kind.
- **Nothing new after 200.** runtimeInvariants.ts:28 drops every break past 200, so on that save a moved rail or broken line reported after loading can never show. Game runs exit 1 on the banner there (T-6405.md:43), and edit timing now runs on that save.
- **Smaller than a pixel.** drawnJoins.ts:45-51 allows 0.5 m on the ground at fixed band ends, at no zoom (T-6473.md:52). At zoom 14 that is under a tenth of a pixel. The largest on boblovespi is 3.3 m.
- **False alarms.** 5 of 20 on her Tallinn save (T-6473). The 3 slot flips in T-6432 look like the same one.
- **Blind where she complains most.** The moved-rail check samples only the pieces an edit names (invariants.rs:448) and credits any change in station push (invariants.rs:525-532). By my reading it said nothing at Nisu, where placed track moved 3 m (T-6478's plan, causes 1 to 3). Not run.
- The code has I0 to I6 only; there is no I7 to I9.

**4. Changes that end the most at once**

**a. No track edit re-lays a station's curve.** New.
- Model: a station's push is written only by a station or platform edit. New track of any kind stores the push of the rail it joins, as T-6478 does for a branch. Its plan says its own change 3 "already does what that needs" for carrying straight on.
- Deletes: the one-to-one list in `opened_spreads`, `apply_spread_updates` on track edits, `even_hold` on edits, "No room to spread out tracks here" when drawing, and the wait behind T-6479's slow ghost.
- Would have prevented 17: T-5127, T-5230, T-5343, T-5399, T-5880, T-6115, T-6121, T-6170, T-6183, T-6197, T-6394, T-6395, T-6414, T-6417, T-6433, T-6443, T-6478.
- Replaces T-6479 and T-6304's refusal form. Makes T-6491's station step smaller.
- Two landings after T-6478, Neon: about 60 minutes (T-6478 was planned at 50), then about 45 for deletes and rule rows.
- Risk: where a stored curve closed early, the new track's curve back is tighter and slower. Train speed there changes, so run the full suite. Old saves keep their kinks.
- Players see: extending from a station never moves placed track and is no longer refused for spread room.
- On the edge: the fully simple model is each rail storing its own line (T-5489, about 50 landings, which she put off). This gets the station part for two.

**b. A banner she can trust.** New, about 90 minutes: 60 on the page (Astra), 30 in the sim (Neon).
- One row per cause with a count and the worst case; never drop a new kind.
- Mark breaks present when the save opened apart from ones an edit just caused.
- Measure joins in pixels at the stored zooms.
- The moved-rail check covers every rail the edit touched and allows no move unless the edit is a station or move edit. That only becomes exact after (a).
- Deletes the 200 cap and the push credit. Ends the per-save hunts (T-6405, T-6431, T-6470, T-6473, T-6432: five in two days).
- Risk: a pixel measure hides a real gap close in, so keep 0.5 m at the closest stored zoom.

**c. T-6495 landing 1: a join is one stored thing.** Amend the plan, about 30 minutes more.
- The plan matches stroke ends "where their rails meet" by distance and calls that "the risky part". That would be the seventh reconcile step.
- The sim already knows which rows follow each other (`consecutiveRows`). It can send a join id, and the page stores one axis and one place per id.
- Deletes `joinLineAxes` and most of `drawnJoinBreaks`. On the edge: I did not size the shared-stroke case, where one stroke serves both directions.

**Already covered, nothing to add:** B by T-6201 and T-6477; D by T-6476, T-6481, T-6482, T-6483; E's added tracks by T-6491 and T-6494. Each stores the fact once and deletes the guesses. T-6478 covers C for branches only.

**5. If she also means the alerts on a line's panel**
- Turnback and v0.4 turning alerts are group F: the route is stored once, and the cases come from old saves. Her 12-12 goals already cover it.
- False junction and converging marks (T-6416, T-6421, T-6085, T-6141) came from reading centre lines where rails were meant. They are fixed and need no new work.

**6. First, and what to stop**
- First (b), then (a) straight after T-6478, with (c) folded into T-6495's brief.
- Stop closing banner rows join by join and save by save.
- Stop adding a rule row for each new shape of a station's curve.
- Stop adding new runtime checks to the banner (T-6481 plans one) until it groups.
- Stop accepting "her save opens with no banner" as done while the banner cannot see a station moving track.

Ask Anita: when you carry straight on from a station's loose end, should placed track stay exactly where it is even if the new curve is tighter and slower there? I'd say yes. It is the question T-6478's plan left open.

VERDICT: FAIL - redo simpler: a station's curve is written only by station edits, every new track stores once the push of the rail it joins, and the moved-rail check then allows no movement at all.
