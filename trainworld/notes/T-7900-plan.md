# T-7900: an island fits between tracks at an angle with the shortest platforms too

Calls made mid-build, 2026-12-26 (orchestrator): the island counts on the typical and big saves are dropped. The script was refused to the builder, master counts 0 on both, and the review found by reading that saved islands are worked out again from the track and never judged by the changed code. After the review the pointer's side is read at its own place on the track, with a curved case in the test. The too-far message is in, on Anita's yes to the plan and its text.

Written 2026-12-26 by the track lead, rewritten the same day when Anita found that 4 cars works and 3 doesn't. One landing, Claude Sonnet,
about 45 min. After T-7546 (it holds `issues.ts` `TEXT`, `net.rs` `Issue` and the strings).
Code read on master. The answers below come from the WASM in `app/src/wasm/track` of 12-26, asked in Node
(`artifacts/trainworld/scratch/t7900lead/probe*.mjs`). Not tried in the game itself by me.

**Anita, 12-26:** "it seems like currently they need to be quite parallel"; "it would be nice to get island platforms between different mostly
parallel track working in more cases"; about two tracks 6.6 degrees apart: "i can't really get it to place anywhere"; then "i got it to work if i used a
4 car+ station for some reason. it just didtn work with 3 car."

**Anita, 12-26, on this plan and the new text:** "yeah that sounds good. not urgent to get this in."

## Cause

`island_stretch` (`wasm/wedge.rs`) wants the part where both platforms face each other to be at least the shortest platform long: 60 m for
trains, 20 m for trams. A 3-car platform **is** 60 m. At any angle the two platforms share a little less than their whole length, so a 60 m
platform never qualifies. Two singles 17 m apart, one click on the track:

| Platform | Places up to |
|---|---|
| 60 m (3 cars) | 0.4 degrees |
| 80 m (4 cars) and longer | 20 degrees (the most I tried) |

Both her pictures are this: a 60 m platform, tracks 16 to 19 m apart at 1.8 degrees, and about 8 to 40 m apart at 6.6 degrees. Drawn again in Node with 60 m, her
second pair refuses everywhere along both tracks; with 80 m it places along almost half of them.

Two facing side platforms use the same function, so by reading 60 m ones at an angle don't join either. It isn't the 1 m rule for tracks side by side
(`LANE_PARALLEL_M`): that is asked first, and `wedge_parts` then asks every nearby track, joined in a Y or not.

## The rules

1. **An island needs two thirds of the shortest platform where both platforms face each other**: 40 m for trains, about 13 m for trams.
   Two 60 m platforms on straight tracks share at least 42 m (worked out in `probe5.mjs`) at every angle and distance the other limits allow (45 degrees, 34 m), so angle alone never refuses one.
2. **Hovering a single track with Island looks on the pointer's side first. Where nothing is there, it looks on the other side.** Today a pointer
   over 2 m to the outer side of its track asks that side only and refuses. On the map that is a few pixels at her zoom.
3. **Where the only track beside is too far, the refusal says so.**

## The change

1. `island_stretch`: `min_len` becomes two thirds of `spec_a.platform.0`, one named constant beside the other limits. It is used for the two platforms' own
   length on their pieces and for the shared stretch, as now. Everything else reads the same function: the click, a facing side platform placed
   later (`facing_island_partner`), **Join to station** (`join_island_pairs`, `can_join_island`), which so joins the shorter overlaps too, and
   `station_islands_list` (what is drawn, and the changes that take no time).
2. `wedge_parts`: search the pointer's side (both sides within 2 m, as today). On a single track, when that gives neither an island nor
   "too narrow", search the other side. Track with two or more tracks is unchanged: the pointer past its outer track asks that side only.
3. `is_narrow_wedge` becomes the one place that says why a pair doesn't fit: too narrow somewhere, else too wide somewhere, else nothing to say.
   `WedgePick` gets `TooWide`, **only for a single track**: on two or more tracks the island goes between its own tracks, as today. It refuses with a
   new `Issue` and the string below. "Too narrow" wins over "too wide". "Too wide" counts only up to 60 m between the two tracks' centres at the
   platform's middle, on either side; past that there is no second track, and the old text stays. The search box already reaches about 108 m,
   so nothing new is looked up. The reason is only worked out once no island fits, so hovers that place pay nothing for it.
   **The new kind stays out of `LAYOUT_ISSUES`** (`toolParts.ts`), as `IslandHere` does: that list is for refusals the page's own layout finds
   (T-1870). The track under the pointer is asked again on every move, so its text can't stick. Only a second track under the same
   pointer keeps an answer for 16 px, and only while the first is refused, as with `IslandHere` today.
4. Near a track's end (within about half a platform) Side platforms slide back onto the track and Island refuses. **Check first:** pass
   `wedge_parts` the slid place (`pick_s`, when `pick_e == e`) in place of `s`. If it takes more than that, leave it out and say so in the report.
5. **Test**, in `island_auto_wedge_in_y_and_undo` (`wasm/wedge_tests.rs`; no new test, since no rule row names these). With `hover_is_click`: two singles
   6.6 degrees apart that never join, 17 m apart at the click, 60 m platform, pointer on the track, and again 5 m to its outer side. `station_islands` has one
   row afterwards. Then 45 m apart: the new refusal; 80 m apart: the old one. The 60 m platform on the track fails without change 1.
6. **Docs:** `docs/track-and-service.md` "Joined island platforms and tapering wedges" and `docs/ui-building.md` (Island platform): the new minimum, the
   pointer's side. "between two diverging legs of a Y" in the first and "in a Y between diverging tracks" in the second become "between two tracks, joined in a Y or separate".
7. **Changelog:** one item.
8. **Screenshot:** her second picture again, two singles 6.6 degrees apart with 3 cars.

## String (new)

`issues.islandTooFar`: "These tracks are too far apart for an island platform."
Shown when hovering a single track with Island, where a second track on either side is over 34 m away and no more than 60 m. The old one stays where there
is no second track within 60 m: "An island
platform goes between two tracks."

Its note in `context.json`: "Refusal of placing a station with the Island platform choice on single track, where the nearest other track is too far away."

## What stays as it is

- **Distance:** 8 to 34 m between the tracks' centres, a platform 4 to 30 m wide (hers, 12-02, and 12-25 for the 4 m).
- **Angle** up to 45 degrees, heights within 2 m, the same kind of track, and no other track between.
- **Too near** (under 8 m and at an angle): "No room to spread out tracks here." Parallel tracks that near are pushed apart; at an angle that
  is another job.
- **Parallel tracks place as today.**

## What else it touches

**Old saves:** a station whose facing platforms share a shorter stretch than counts today becomes an island on load, so changing trains there takes no extra
time: 40 to 60 m for trains, about 13 to 20 m for trams, 27 to 40 m for monorail. No track moves. In the report, the number of islands before and after:

`node artifacts/trainworld/scratch/t7900lead/islands.mjs <tree> typical` and the same with `big` (the tree's own WASM, seconds each, run both at once).

Master, 12-26: 0 and 0 (the count does see a placed island: `count1.mjs`, same folder). If either changes by more than a few, ask the orchestrator before landing.

**Tests:** App logic's row, plus `agent_cargo.py test --full`, since free changes can move trips.

**Hover cost**, in WASM instructions: hovers that place today cost the same. A refused hover on the outer side goes from 0.08 M to about
0.4 M, and where it now places it costs about 1.8 M, what the inner side costs today.

## Production files

- trainworld/sim/src/track/wasm/wedge.rs#island_stretch#is_narrow_wedge#wedge_parts
- trainworld/sim/src/track/wasm/across.rs#resolve_edge_pick
- trainworld/sim/src/track/wasm/copy.rs#named
- trainworld/sim/src/track/net.rs#Issue
- trainworld/app/src/game/issues.ts#TEXT
- trainworld/app/src/i18n/messages/en.json
- trainworld/app/src/i18n/context.json
- trainworld/sim/src/track/wasm/wedge_tests.rs#island_auto_wedge_in_y_and_undo
