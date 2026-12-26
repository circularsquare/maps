# T-7434: track that lies fully on top of another track is refused

**Calls made mid-build, 12-26 (track lead, on the straight case still being laid):**

1. **The rule: a second track between the same two ends is on top of the first when it never gets half a track spacing (2 m) away from it.** Measured on the drawn rails, at every eighth of the way (seven points), under `TRACK_PITCH_M / 2`, not `LEAD_M`. All seven under it: refused. One at 2 m or more: laid, as today.
   - Why 2 m: a single drawn to one track of a double eases up to half a spacing aside, and that is still the same track to a player. Tracks a train can pass on are a whole spacing (4 m) apart.
   - Why not the centre lines: they are the same straight for two singles that go to different tracks of a wide bundle and visibly part. Rails are what the player sees.
   - A real passing loop, however close, is 4 m out for most of its way, so it is laid. The 40 m loop 2 m out is rightly refused or not, whichever the rule gives: no train could pass there. Drop it from the test, and don't look for a loop under 50 m.
   - Tests: the straight cases with no track picked are refused, all others stay as the test has them. Add a loop drawn 4 m out over 1,000 m: laid.
2. **Overlaps already in a save are forgiven**, by what is there: loading doesn't validate, and an edit is only refused for what it adds (`apply_checked_core` drops every issue that was there before, by the pair of pieces). No new code for it. An edit that cuts one of the two pieces makes a new pair, and by reading master refuses that already. It stays so: 14 held saves, one pair each, and the player can delete either track.
   - Check on one of the Helsinki saves, this tree and master: it opens with the line running; a track drawn that joins next to the pair, a station put on one of the two, and + on one of them give the same answer on both. Then a branch joined onto one of the two: only report what each says. Any other difference is a stop.
3. **Count again on the held saves with 2 m**, and print the seven distances of each pair not in the 14 already found. A pair among them that reads as two real tracks (a line on each, or a loop) is a stop.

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

In `find_crossings`, one direct test before the search for hits: when the two pieces have the same two end nodes, compare their **drawn rails** at every eighth of the way (the ends always meet). If at every point a rail of one lies less than half a track spacing (2 m) from a rail of the other and less than a whole level apart in height, push one confirmed `CrossKind::Overlap` at the middle and return. The refusal and its text exist: "The new track would run on top of existing track."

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
