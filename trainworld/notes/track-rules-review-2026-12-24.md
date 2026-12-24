# Track rules review, 2026-12-24

Anita, 12-24: "i dont like the word 'corners'. ... i do think some of them probably aren't really track rules. they're just changes that
are already reflected in other rules." This answers it for the eight rows. Proposals only: `docs/track-rules.md` is unchanged.

**Result**: drop R110 and R111. Shorten R44, D1, R6, R82, R97, D3. R97's new wording also takes in its neighbour R98. 107 rows become 104.
Every new wording passes the row checks in `checks/track-rules.mjs` (at most 30 words, one condition).

## What happens to a test whose row goes

`checks/track-rules.mjs` asks for a row only for a **new** test under `sim/src/track/`. A test already on master keeps running with no
row, so dropping a row loses no check (T-7617 left R6's five old tests unnamed the same way). It needs a row again only if it is renamed.

## The eight rows

**R44: keep, fewer words.** No other row says where a stop goes when its own station can't serve that direction, and R67 points to it. The
last "else passes" is R24 ("A train stops only at a platform serving the track and direction it arrives on"), so it goes.
- Old: An Auto stop whose station can't serve its run's direction uses its previous complex station, else passes where a listed one serves, else takes the nearest, else passes.
- New: An Auto stop whose station can't serve a run's direction uses the stand-in it had, else the nearest in its complex unless another listed stop there serves that way.

**D1: keep, without the bracket.** The 20 s lives only here. The 5% is how one step of loading an old save works, which no player decides by.
- Old: The game lays new crossovers only where the line has no round trip without them, or one saves more than 20 s (a load's last try: also 5%).
- New: The game lays new crossovers only where the line has no round trip without them, or one saves more than 20 s.
- The 5% moves to `docs/track-and-service.md`, the old-save paragraph, after "may then get a crossover anywhere an edit would lay one.":
  "Once the line has a round trip, that last try keeps another crossover only if it also makes the trip at least 5% shorter."
- `t7526_a_last_try_keeps_a_crossover_only_for_five_percent` stays named in D1.

**R6: keep, fewer words.** R5 covers the two ends and R66 which tracks join, but only R6 gives the shape in between. Its last part goes: R89
says where spacing changes ("New track changes its spacing only between a platform's end and the next platform").
- Old: A drawn stroke is one line between the middles of the rails it takes, through its clicked corners, and its tracks leave that line only where their spacing changes.
- New: A drawn track is one smooth line from the middle of the rails it starts on to the middle of those it joins, bending where you clicked.
- All five tests stay. `docs/ui-building.md` line 326 links R6 for the "smooth ramp"; that is R89 now.

**R82: keep, fewer words.** It decides when the Passing tracks button refuses. "Crossovers aside" was a bug fix: a crossover joins two tracks of the
same line, so it was never a track leading on. The comment on `fed_by` in `compile.rs` already says crossovers count as none.
- Old: A station already has passing tracks and cannot add more when at least one side continues and each continuing side, crossovers aside, feeds fewer tracks than the station has.
- New: A station already has passing tracks, and can't add more, when its track continues and every side that does has fewer tracks than the station.
- All five tests stay. T-7659 (loose outer tracks) would change this row again, so settle the two together if it is near.

**R97: keep, fewer words, and fold R98 into it.** What only R97 says: passing tracks join the line again. The length is R74's. The list of things that stop
them is how the code gets there, and `docs/track-and-service.md` "Passing tracks" has it in full, crossovers and loose ends included.
- Old: Add a track lays along a station's platform to R74's reach, past crossovers, and joins the line at a branch, count, kind or way change, platform, slope or end.
- New: Passing tracks run far enough past each platform end to lay a turnback (R74), less where something is in the way, and join the line there.
- R98 now: "Obstructions shorten each passing track approach independently to the turnback or curve minimum or the last plain joint at least 20 m out, preserving
  legacy cuts." The new R97 says the part that matters; the same docs paragraph has the minimums, the joint and the old cuts. Add `R98>R97` to "Folded".
- Tests: R97's four plus R98's `t6579_node_station_shortens_at_a_slope`. R98's other two keep running, unnamed.

**D3: keep, back to the old wording.** The added part is R18 ("A line's stops are in two runs, out (run 0) and back (run 1)") plus the page's own word
list ("Lap: one trip around a loop (run 0 or run 1)"). D3 must stay: it is a planned difference, and E9 and E26 are exceptions to it.
- Old: A loop set both ways runs two independent laps in one line, one each way around, which list their stops as an open line's two ways do.
- New: A loop set both ways runs two independent laps in one line, one each way around.
- Both `t7554` tests stay named here. The docs already have the detail ("Reversals and loops": "As on an open line, a stop only one lap makes ...").

**R110: drop.** It tells a programmer where to read a position from. R4 has the same idea ("A rail's drawn path depends only on the offset profile stored on its own track record").
- Was: A node says which pieces meet; where a piece's line or rails lie there comes only from its own line end and rails.
- It already lives in the comment at the top of `net/rail_end.rs`. Its only test, `t7617_joints_whose_lines_do_not_meet`, keeps running, unnamed.

**R111: drop, and it can go now.** D1 says "only where", so an edit that lays fewer crossovers doesn't break it.
- Was: Partway along a run, only a stop edit or a load's last try lays a new crossover to save time.
- `docs/track-and-service.md` "Crossover offers" already says it: "Waypoint edits, turning a line's end and track edits lay a mid-run crossover only for a line that can't run without it".
- Its only test, `t7618_a_waypoint_click_builds_what_its_hover_showed`, runs unnamed until T-7727 B changes its result and names it in R53, as planned. That plan's "R111 out" is then already done.

R112, listed beside R111 in the file she read, is already gone from master (49641a67c). Its fact is in the same docs paragraph.

## The word "corner"

| Where | Old | New |
|---|---|---|
| R6 | through its clicked corners | bending where you clicked (whole row above) |
| R70 | A single drawn with no corners between the two ends of a piece it runs along joins that piece as one more track, on the side its ends lie. | A single drawn with no clicks between the two ends of a piece it runs along joins that piece as one more track, on the side its ends lie. |
| `edgeEdit.dragCorner`, hover on a square while reshaping track | Drag to move corner {num} | Drag to move |
| `buildingDraw.addCorner`, hover on a building outline's edge | Drag to add a corner | Drag to add a point |
| `issues.buildingCorners` | A station building has 3 to 24 corners. | A station building has 3 to 24 points. |
| `issues.buildingTooWide` | Keep the corners within {distance} of each other. | Keep the points within {distance} of each other. |
| `toolNotes.buildingHead`, both halves | {# corner} other {# corners} | {# point} other {# points} |
| Wiki, `wiki/station-buildings.md` (its `read/` and `html/` copies are generated) | It takes 3 to 24 corners | It takes 3 to 24 points |

- "Drag to move" and "Drag to add a point" are already in the game. The squares carry no number, so "corner 2" named nothing; `num` goes from `edgeEdit.ts` too.
- "Point" is what the bus tool calls the same thing ("Drag to add a point", "3 points"). Translations of the changed keys go stale and are redone.
- `changelog/next.json`: nothing to do. "Sharp corners by wide stations" was already reworded to "sharp bends".
- Leave: two published changelog lines in Anita's own wording (`updates.v042Change8` "real tram corners", `updates.v040Change22` "shifted corners"), and "The corner shop" in
  `wiki/who-travels.md`, which is a shop. If she wants the first two changed: "real tram bends" and "shifted bends".
- "Corner" in R7 and R37 is only in test and code names, so it stays.

## Other rows that seem to say nothing of their own (not worked through; R98 is folded above)

- **R7** (what a split stores, the 1 mm grid): code detail. What it protects is R3, "A placed rail moves only in an edit of that rail".
- **R4** (a path depends only on its own stored profile): code detail behind R3 too.
- **R40** (a train's stand point lies on its platform's track): R24 (stops at a platform serving its track) and R37 (drawn on the sim's paths) give this.
- **R19** (out-and-back writes run 1 as run 0 reversed): how the editor fills in R18's two runs. E20 is an exception to it and would hang on R18.
