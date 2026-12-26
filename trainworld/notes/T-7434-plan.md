# T-7434: track that lies fully on top of another track is refused

**Calls made mid-build, 12-26 (track lead, on the straight case still being laid):**

0000. **The two pairs left in `t7360_04` (7 and 9, 10 and 12), 12-26 (newest): the test's fake save makes them; fix the test, not the load or the rule.**
   - Why they stay unjoined: `strip_and_encode_04` sets every single's ends to `Auto`, the line's own crossovers too, but leaves the double beside each with `Link` ends. `connector_with` never pairs an `Auto` end with a linked one, so nothing joins them. 0.4 can't write that file: its code has no `Join::Link`, and it laid no crossovers for a line. Its crossover tool joined two pieces side by side, on four nodes.
   - The nearest a player could get in 0.4 is a single drawn by hand between two points of one double. Drawn in 0.4.7.4's own build at 58, 200 and 600 m and opened in the 12-25 build: it comes out on one of the double's tracks at both ends, never down the middle (`artifacts/trainworld/scratch/t7434lead/from04.mjs`). That is track on top in an old save, which call 2 forgives.
   - Held saves: the builder's count with the 3 m rule read all 41 and would have listed this shape (2 m off, no host); it lists none. Counted apart, after a load: none in five of the six saves from 0.4 (`census.mjs`; day 324 not finished). No further count, and nothing for 0.5.2.
   - The fix: `strip_and_encode_04` skips singles that are a line's crossovers (`is_crossover_single`), so they keep their joins; the test is about the legs. No other assert changes, and `assert_no_overlap` stays after all five loads. If an old assert then fails, or a pair is still marked: stop.
000. **Three answers, 12-26, on the new `lies_on`.**
   - **The limit is 1.75 m (`0.4375 * TRACK_PITCH_M`), not 1.5.** The 40 m case is right as it is: a track that eases over half a spacing, 2 m, along its whole length. Such an ease changes 1.0 m across the middle half if it is straight and 1.4 to 1.6 m if it is smooth. A change of track is a whole spacing, so 2.0 m at the least, and it is also 3 m off at one end of the middle half. 1.75 m is clear of both sides. Keep the 40 m case.
   - **The 58 m pairs in `t7360_04`: leave the rule.** (See 0000: loading does not join these up again.) By reading, they come from the test: `strip_and_encode_04` takes the joins off every single to make an old save, the line's own crossovers too, and a crossover without its joins is drawn down the middle of its double, 2 m from both. Loading refuses nothing and joins them up again. The held saves were counted with the 3 m rule, which would see a leftover one, and none was printed. To be sure: after each `load` in that test, assert that `crossings` holds no `Overlap`. If one is left: stop, and say which piece and whether its ends are joined.
   - **`crossover_pair_exempt` first, as put back: agreed.** The one drawing still laid is a single from one track of a double to its other track, between that double's own two ends, with a corner that puts it on a track for most of the way. Known gap, no task: a line can use it to change tracks, and nobody has reported one. One comment line at the call in `find_crossings` says why the order is so.
00. **Call before that, 12-26, after the landing's full run: a crossover is told by its middle, not by its two ends.** Leaving crossovers and scissors legs alone is right. The test for it, "the distance aside changes by over 3 m from end to end", also lets go of what this task is for, and a player can draw that: two doubles joined by a single from track 0 to track 0, then a second single from track 1 to track 0 with one corner on the first, 15 to 90 m from the junction. It lies on the first for 70 to 99% of its length, and master lays it in one piece (both its hits are within 25 m of the shared ends). Replayed on master with the drawn rails, both rules worked out from them (`artifacts/trainworld/scratch/t7434lead/near.mjs`, `mid.mjs`).
   **The rule in `lies_on`: one rail of each, the same two at all five points of the middle half, under 3 m apart, and their distance aside (left or right, signed) changes by less than 1.75 m (`0.4375 * TRACK_PITCH_M`; it was 1.5, see 000) between two and six eighths.** It takes the place of `across`; the two ends are no longer looked at.
   - Track on top, all scenes: changes 0 to 1.1 m. A straight or S-shaped change of track, 60 to 3,000 m: 2.0 to 3.0 m. Scissors legs, by the builder's 2.8 m at a quarter: about 5.6 m. So the limit is clear of both.
   - The same two rails throughout, where `any` now picks anew at each point: a bent single weaving across four tracks (`t7631`) is near some rail everywhere, but on top of none.
   - Two cases more in the test, on two doubles 1,000 m apart joined by a single 0 to 0: a second single 1 to 0 straight is laid; with a corner 60 m in, on the first one's track, it is refused.
   - The same drawn between a double's own two ends (track 1 to 0, a corner 60 m in) may still be let go by `crossover_pair_exempt`. Try `lies_on` before that call, after the `edge_sep` return, since real crossovers now pass `lies_on` by themselves. If any other test fails, put it back and say so in the report: rare, not worth more.
   - Any of the 15 failing again: stop, with the five distances for the two rails.
   - The two scenes whose corners had 3 numbers: right to fix, no expected result changed.
0. **Call before that, 12-26: a single drawn from one track of a double to its other track is a crossover, however long, and stays allowed.** `crossover_pair_exempt` is right to pass it and nothing moves above it. It isn't track on top of track: trains use it to change tracks, and a single drawn between two different tracks has always been laid as a crossover (`drawn_crossover`).
   What tells the two apart is where it ends. Same scene, the double's own two ends, with tracks picked:
   - from a track to the other one (0 to 1): laid, a crossover. This replaces the "down the middle, refused" test, which drew exactly this.
   - from a track to the same one (0 to 0): refused as on top. If it is laid, it is exempt though it changes no track: exempt only a single whose two ends are on different tracks of its host. If that takes more than `crossover_pair_exempt`, stop.
   The readings are confirmed: Helsinki is on top (caught, forgiven as old). Sao Paulo day 925 too: the pair lies on one track for more than half its length and parts only near one end. No further count.
1. **The rule (second version, 12-26, after the 2 m run): a second track between the same two ends is on top of the first when, over the whole middle half, it stays under three quarters of a track spacing (3 m) from it.** Measured on the drawn rails at 2, 3, 4, 5 and 6 eighths of the way, under `0.75 * TRACK_PITCH_M`, less than a level apart. All five: refused. Any one at 3 m or more: laid, as today.
   - Why 3 m: a single down the middle of a double (Delhi day 244) is exactly 2 m from both rails, so 2 m let rounding decide. Tracks trains can pass on are 4 m apart. 3 m is a metre clear of both, so rounding can't flip either.
   - Why only the middle half: near the ends a track eases to its own place in the bundle there. Two tracks that part at the ends and lie on each other between them are on top; other tracks that share only a stretch are refused already.
   - Why not the centre lines: they are the same straight for two singles that go to different tracks of a wide bundle and visibly part. Rails are what the player sees.
   - A real passing loop is 4 m out through its middle, however close it lies, so it is laid. No loop under 50 m in the test.
   - Tests: as they stand (all refused, all loops laid, the 4 m one too) and the two cases in call 0.
2. **Overlaps already in a save are forgiven**, by what is there: loading doesn't validate, and an edit is only refused for what it adds (`apply_checked_core` drops every issue that was there before, by the pair of pieces). No new code for it. An edit that cuts one of the two pieces makes a new pair, and by reading master refuses that already. It stays so: few held saves have one, and the player can delete either track.
   - Check on the Polska pair (day 15922, pieces 1628 and 1630), this tree and master: it opens with the line running; a track drawn that joins next to the pair, a station put on one of the two, and + on one of them give the same answer on both. Then a branch joined onto one of the two: only report what each says. Any other difference is a stop.
3. **Read the Helsinki pair before the count** (day 121; the other 12 are the same game): print each piece's length and tracks, and rail distance and height at all seven eighths. The 0.5 m rule saw it on top at 2, 4 and 6 eighths, so something at another eighth let it go. Then:
   - under 3 m at all five middle points: the rule above catches it; expected, go on.
   - a whole level apart anywhere in the middle half: two tracks, rightly left alone; go on.
   - 3 m or more at 3 or 5 eighths on the same level: a stop, send the numbers to the lead.
   Then count the 41 saves once more. Print the distances of any pair besides Polska, Delhi and Helsinki; one that reads as two real tracks (a line on each, or a loop) is a stop.

Written 2026-12-25 by the track lead; her last word is the top one below. One landing, Claude Sonnet, budget row "Trip figures, sim". P3, after T-7868, not for 0.5.2. Plan check 12-25: PASS WITH FIXES (`notes/T-7434-check.md`), all in below.

## Anita's words

- 12-25, shown the second single lying on the first: "ok i think this should reject. i dont think we should have a track with the exact same endpoints as another track."
- 12-25, after that: "in general we might want to avoid track being drawn directly over each other cuz its confusing / not interpretable by the player and it does not reflect reality." So the test is lying in the same place. Then: "my issue is just with if they actually like fully overlap. if they have same endpoitns but curve differently thats totally fine." and "its not really about endpoitns".
- **The rule is about lying in the same place, never about endpoints.** The shared ends only explain why today's check misses this case. Comments, test names and the report say "on top of", not "same ends".
- Goal Track 4, her list of what is refused: "it runs directly over an identical track". So this is a miss in the check, and no new refusal.
- 12-25, on + beside a single that splits into a double: joining is "kinda on the plyaer". + stays as it is, with loose ends. The design for joining (version A, 12-19) is in this file's first version, 3ca702d1a.

## What happens

Where a single splits into both tracks of a double at each end, a second single drawn from double to double is laid on the first. Replayed on master (`artifacts/trainworld/scratch/ontop/on.mjs`): accepted for every pair of picked tracks and with none picked, with nothing said. A lone single or double drawn over end to end is refused already, for another reason (`Geom:Reversal`).

Other ways to lay track on track, replayed 12-25 (`scratch/ontop/over.mjs`, `over4.mjs`): along the middle, longer than the old one, from before it onto its middle, and a branch that runs along it 500 m or more are all refused already. Between the same two ends only the straight one over it is wrong; a loop 10 m out and a way round 300 m out are laid, as they should be.

## Cause, read in code

For two lines that run together, `cross.rs` reports the two ends of the shared stretch and nothing between. `find_crossings` (`net/derive.rs`) skips a hit near a node both pieces share, so a branch may leave along its main line. Two tracks with the same two ends have both hits at shared nodes, so both are skipped.

## The change

In `find_crossings`, one direct test before the search for hits: when the two pieces have the same two end nodes, compare their **drawn rails** at every eighth of the middle half (five points). If at every point a rail of one lies less than three quarters of a track spacing (3 m) from a rail of the other and less than a whole level apart in height, push one confirmed `CrossKind::Overlap` at the middle and return. The refusal and its text exist: "The new track would run on top of existing track."

Why not from the hits (the first version of this plan): a straight has hits only at its two ends, a curve of two parts gives three, and `rail_hits` would drop a mark put in the middle. Comparing points has none of that, works on pieces under 50 m, and costs nothing for pairs that don't share both ends. One middle point alone isn't enough: two mirrored S-curves meet there.

It comes after the `edge_sep` and `crossover_pair_exempt` returns, so real twin tracks, crossovers and scissors stay out of it. Use `same_copy` and `canon_x` as the function does (180th meridian).

Still allowed, unchanged:
- two tracks with the same two ends that take different ways, such as a passing loop drawn by hand: they don't run together, so there is no shared stretch from end to end;
- the same line on levels a whole level apart (goal Track 4 names 0 to 1);
- a second single whose ends lie beside the first one's: R70 makes it one more track beside it, as now. `drawn_added_track` runs before this and isn't touched.

**Old saves:** a save may hold such a pair. Loading must not drop, refuse or stop anything because of it, and an edit elsewhere must still go through. First step: count the pairs on the held saves. If a line runs on one, say so in the report; nothing is converted. The check read the code: load doesn't validate, and an edit elsewhere filters out what was there before. Two readers take every crossing without looking at its kind (`stations.rs`, `shift.rs`), so a station put over such a pair would meet a crossing in its middle: skip overlaps there.

## Production files

- trainworld/sim/src/track/net/derive.rs#find_crossings
- trainworld/sim/src/track/net/stations.rs#check_station
- trainworld/sim/src/track/net/stations/shift.rs#span_obstacles
- trainworld/sim/src/track/wasm/connect_tests.rs#t6186_two_singles_double_to_double_make_one_double
- trainworld/changelog/next.json

T-7868 is on master, so this waits for nothing (read 12-26).

## Tests

Extend `t6186_two_singles_double_to_double_make_one_double` (R70, three tests now): a single split into a double at both ends, a second single over it, straight, curved and 40 m long, tracks picked and not: refused as `CrossingOverlap`, nothing laid. Beside it, a passing loop drawn by hand between the same two ends, a 200 m one and one 4 m out too, is laid.

One game run on the tree's WASM (`agent_cargo.py wasm`): lay the single and the two doubles, then draw the second single with the pointer; the ghost is red with that text. Not reproduced in two tries: stop and report what the pointer sent. Then `agent_cargo.py test --full`. Changelog: one item. No new strings, no rule row changed.
