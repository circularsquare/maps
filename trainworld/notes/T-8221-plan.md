# T-8221 plan: a flyover goes once, to the level the branch ends on

**Call made mid-build, 12-29 02:59 (orchestrator, to t8221):** Right to stop at the planned move: the track lead has your measurement and answers; leave that one row as it is and expect it to fail. Go on with the rest now: the moved ends at 500 and 600 get their new numbers (that call is given), your new rows, agent_cargo.py test --full, typecheck, gates, held saves, and the one game look at the two doubles 40 m apart (0 to -1: down once, stays), saved as C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8221/mended-doubles-laid.png, plus the same to +1 if the page is open anyway. Report with only the planned move left. Cores are short: wait for them, don't cut the checks.

**Call made mid-build, 12-29 03:12 (orchestrator, to t8221):** Reviewed: two mends, then finish. Read artifacts/trainworld/review/t8221d-opus.md in the main folder. 1. The single span is taken only if holding the new level goes over no water on the ground (geom::low_wet on the line's water) and lies along no other track; otherwise today's separate spans. Rows: +1 to 0 over a +1 line and then a river, both ways round, laid as master lays it. 2. The near-end span ends at the largest end over all spans, not the last span's (its example: a crossing at 420 m, and one at 500 m with a station up its track): a row. 3. The track lead has said yes to the planned move: [121, 321] becomes [123, 323] (his reason in notes/T-8221-plan.md on master). His point about curved routes is filed apart; word the docs sentence so that it promises only straight and lead-in routes as they are. Then all of it: rebase on master (T-8170, T-8230 and T-7992 came in), agent_cargo.py test --full (the review is done now), typecheck, app tests, gates, held saves, and the picture of the two doubles 40 m apart: C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8221/mended-doubles-laid.png. No more reading round after it.

**Call made mid-build, 12-29 03:13 (orchestrator, to t8221):** For your rebase: T-7992 (1b036923d) is on master; line calls no longer take the two times. A call that still passes them gives a compile error: drop those two arguments (applyInner in clockEdits.ts, one test each in edit_table_tests.rs and flyover_tests.rs).

**Two calls by the track lead, 12-29 evening, from the pictures and tree t8221 (read, nothing run).**

**1. The climb between two doubles is part of T-8221, and its cause is the drawing, not the flyover.** `bridge::over` raises or lowers only the stretch over each crossing and comes back wherever two ramps fit before the next one; the route's own end at the new level counts as one more such stretch. So a route from 0 to -1 that crosses a double at 0 dips, comes back and dips again, with no flyover in it at all. `early_ramp` then moves the first dip and keeps the rest.
- **Rule: a drawn route whose ends are one level apart, and that has to clear track on the first of them, changes level once.** It goes to its end's level before the first such crossing and stays there (drawn the other way: it leaves that level after the last one).
- **Change:** `wasm/bridges.rs#ramped` only. Where exactly one end of `shape` is at `to`, give `bridge::over` one span in place of the crossings: from the first crossing's start to `f.len` if the far end is at `to`, or from 0 to the last crossing's end if the near end is. `ramp_leg` does the same with its spans. Water in the same pass (`wet`) is in that span.
- **Fallback:** if that one span has no room at any of the four lengths, or the line then crosses track flat at `to`, try today's separate spans as now. So nothing that can be laid today is refused.
- **Not changed:** `bridge::over` and `bridged` (water alone). Track drawn on from a high bridge still comes down soon after it, and doesn't stay up to the next river far off.
- **`flyover.rs` needs nothing:** the route it gets has one ramp, which `early_ramp` moves as it does for one double.
- **Price:** +1 and -1 cost the same per km as the ground (docs, 2582), so staying down costs no more by itself. Under water it does, as today.
- **Tests:** two rows. No flyover: a double drawn from 0 to -1 across two doubles 40 m apart and across two 900 m apart, both ways round, has one ramp and no flat crossing; the same to +1. Flyover: her case with the second double, one ramp on each leg and none past J3. One fallback row: other track at -1 past the crossing, laid as today.
- **Expected results that may change:** only rows where a route with its ends a level apart loses a climb. List them old and new. Anything else: stop and report.
- Docs: "Ramping over track" (814) gets the rule in one sentence. No track rule row. The changelog item covers drawn track too, not only flyovers.
- It is about ten lines. If it goes past an hour, land T-8221 without it and file it; I tell Anita only once both are in.

**2. The ramp positions in `t8192`'s rows: later is right, and the numbers may change** for "a moved end" at 500 and 600. I worked out where the branch crosses the other track for a curve of radius R from (2400, 0): the old ramps (901, 1006) start right at the crossing for R = 708 m, the new ones (966, 1073) right at it for R = 833 m, both rows with the same R. So the wider curve reaches the other track 65 m later and the ramp still starts within a meter past it.
- **The planned move, 123 to 323 for 121 to 321: right, the number may change** (12-29, after the builder's measurement). Nothing crosses near it, so my 1 m rule was the wrong test. A change of level puts its ramp on a straight, 1 m past the end of a curve (`rebuild.rs#ramp_in_at`, `q.s0 + 1.0`). With the design speed's 1,796 m (`R_CAP`) the first curve ends 122.03 m along, so the ramp starts at 123. The same curve puts the other track at (3528.436, 168.193), 529.470 m along, which is what the builder measured. The old 121 fits a curve of about 1,768 m, ending at 120.

Drawing path for the first call. `route_op_ramped` tries directions through `route_op_as`. The normal, floor and extended drawings use `shaped`, and the lifted retry calls `ramped` directly. Both the preview and construction use that drawing. Keep the four length choices and the `flat_spans` check together for either span layout. The sibling `ramp_leg` already holds the level to the meeting point. Leave `bridged`, the water extension and `bridge::over` alone.

By the track lead, 12-28. [R] = read on master (after T-8186), nothing run. **After T-8192**, which it uses. Checked (`T-8221-check.md`, pass with fixes, worked in).

**Call by the track lead, 12-29, on the builder's question (read on c52108f24, nothing run): the moved ramp may leave no more flat crossings than the route had as drawn.** This replaces "only one without a flat crossing" in step 2.

- Why: a branch to -1 that crosses a line at -1 further out has that flat crossing already as drawn. Going over and back doesn't avoid it, so it is no reason for the hill she asked to lose. Anita allows flat crossings on a level change anyway (12-28, T-8166).
- **Counting alone doesn't do it.** `clear_of` takes the fewest flat crossings first, so it would still put the ramp past that line and leave no room for J3. The moved ramp comes earlier, never later: also close the stretch past the point where the route reaches the first level as drawn (`s0 + drawn` in `early_ramp`), beside the stretch before the start that is closed now.
  The crossing further out then counts the same for every place and no longer pulls the ramp.
- In `plan_flyover`, count the route's flat crossings before the sketch and after it: more than before is refused, as any is now.
- `ramp_leg` stays: the crossing leg itself crosses nothing on its new level.
- **Tests:** the row "a branch that crosses other track on its own new level, further on" turns round, for -1 and -2: one ramp on the crossing leg, and one flat crossing, as drawn. New row: other track at -1 between the main and the drawn ramp, with no place for the ramp past it: over and back, as today. If any other row changes, stop and report it.
- The docs' Flyovers paragraph and the comments at `early_ramp` say it the same way.
- The flyover at the second end is right as built (step 6). It keeps its own line and picture.
- Still owed from the plan: pictures in the game of her two cases and of the second end, and the count for one hover on the big save.

**Hers, 12-28:** "if we are auto flyovering, say, from a 0 level track and then want to ramp to a -1 level, it flies over when itwould be more intuitive if it flied under and the track that has to pass just lowered to -1 and stayed there. and the track that doesnt have to pass maybe lowers a bit early. or like on
the other hand, even if we're ramping up to +1 would be nice if we didn't like fly over, go back to 0, then back up to 1."

## Cause [R]
A drawn route is one stretch between two clicks (the drawing tool sends no corners in between), so a level change is one ramp, in the middle of it. The flyover (`wasm/flyover.rs`) lets the two one-way legs meet again (J3) only on the main's own level, so always before that ramp. The leg that crosses
therefore has to come back to the main's level, and it goes up first from ground, whatever the route does later.

## Rule
**Where the drawn route ends a level or more from the main, both legs go to the first level that way and meet there; the crossing leg ramps once.** Where that doesn't fit, and where the route ends on the main's level: as today. No track rule row changes.

## Change, all in `wasm/flyover.rs`
1. **`lay_flyover` gets one more value: `meet`, the level the legs meet on.** Today it is always the main's. It is what the J3 spot must be level at, what the cut's node must be on, and the level of the leg's last point. `plan_flyover` tries `meet` one level toward the route's end first, through all speeds and ramp lengths, and then the main's level.
   No second copy of the search.
2. **The route's ramp comes early.** For the first try, the ramp nearest J moves toward J: it starts where the route is `GAP` (12 m) off the main, or where it was drawn if that is nearer. T-8192's search then finds the place at or after that point where it clears other track, only one without a flat crossing. It goes in at its drawn length first, then at each shorter length `ramp_tries` has, before the search falls back to the main's level: otherwise a long ramp that doesn't fit gives over and back where a shorter one would have fitted. Where it climbs more
   than one level, only its first level moves; the rest stays where it was drawn, and J3 goes between the two.
   The moved ramp is one op on the route's piece, ahead of the cut, sketched in before the search, so the search reads heights as they will be. If no flyover fits, it is dropped and the route keeps the ramp as drawn.
3. **`ramp_leg` with `meet` off the main's level:** only toward `meet`, and level at it from the crossing to J3. One span from the crossing to the leg's end does that in `bridge::over`, which already takes an end that is up; without that span it comes back down wherever there is room.
   The leg's last point is now on `meet`, so fitting it puts a ramp at its end. Look for the track it crosses at the main's level (`flat_spans`) with the leg level all the way, as today, or crossings under that ramp are missed.
4. **Room at J3:** a leg that needs no ramp after the crossing needs only the level track beside the main and the 20 m `ramp_room` adds, without the ramp's length. At J nothing changes: `room_j` keeps the whole `ramp_room`, it may not shrink with `room_j3`.
5. **The hover must show the moved ramp.** `preview_drawn` reads the ramps' marks and speeds from `route_line`, set before flyovers are laid. `with_flyovers` puts the moved ramp there too, in drawing order. A route laid as several pieces (the real network snap) keeps today's flyover.

A route drawn into the main is walked from J as well, so it needs nothing of its own, but its piece runs the other way: turn the ramps with `heights::flip`, keep the ramp off the `GAP` stretch at the piece's J end whichever end that is, and write op and `route_line` unturned.

6. **The second junction of a route between two lines.** [R] `with_flyovers` names the route's pieces once, before the first flyover cuts the route, so the far half (`e3b`) isn't among them, and a junction there stays flat without the "No room" note. The docs say each end gets its own flyover. Add the cut half to the list.
   The first junction takes the route's level change; the second then sees a route on its own main's level and gets today's flyover. If this is more than adding the piece, leave it out and report it.

## Readers
- `ramp_leg`: `flyover.rs` only. `with_flyovers`: `wasm/route.rs` `route_op_at` only, for each ramp length `route_op` tries. `route_line`: set in `wasm/route.rs` `route_op_ramped`, read in `wasm/draw.rs` `preview_drawn`.
- `bridge::over`: `wasm/bridges.rs` three times, `flyover.rs` once. It doesn't change.

## Deletes
Nothing is replaced: over and back stays for a route that ends on the main's level.

## What the player will see
- A double-track branch from level 0 to -1: the track that crosses dips under the main once and stays at -1, and the other one starts down a little earlier than before. From 0 to +1 the same, upward. Both join at the new level.
- It takes less room, so some branches that said "No room for a flyover here" now get one.
- Track drawn from one double track to another gets a flyover at both ends where they fit. Today the second end stays flat.
- A branch that ends on the main's level looks as today. Where the new shape doesn't fit (water, a track in the way at that level, a very short branch), it is laid as today. Track already placed doesn't change.

## Not asked for
The flyover at the second end: a fault against the docs, in the same function. Report it as its own line, with its own picture.

## Edit time
Drawing only, with ramps on, and only where the route ends on another level: one more search of at most twice `RAMP_TRIES` legs for each ramp length tried (three at most), before today's, and none after one fits. No whole-world scan. Derived state: none. In the game run, on the big save: count the edits sketched for one hover of a 0 to -1 branch off a busy double, before and after, with a counter that is taken out again. Report both, also for a branch too short for either shape.

## Tests
Rows in `t3092_flyover_lays_two_one_way_legs` (R11 names it), no new test:
- 0 to -1 and 0 to +1, both running sides, the branch on both sides, drawn out of the main and into it: the crossing leg has one ramp, J3 is on the new level, the plain leg has one ramp, no flat crossing, no moves crossing at J or J3, the route's far end as drawn. A line out and back runs on different legs. Must fail on master.
- 0 to -2: J3 at -1, the rest of the ramp where it was drawn.
- Track in the way at -1 under the crossing: today's flyover, the ramp where it was drawn.
- A branch where the drawn ramp's length doesn't fit but a shorter one does: still one ramp on the crossing leg.
- A level route between two doubles: a flyover at each end.
- The preview's ramp marks equal the laid ramps, drawn out and drawn in.
- **Must stay:** every row there now, `t8186_a_ramp_beside_a_junction_clears_what_it_crosses`, `t4484_monorail_ramps_over_rail_and_never_under`. If any expected result changes, stop and report it.
- One picture in the game of each of her two cases, before and after.

**Stop and report** if step 2 needs more of T-8192's helper than the ramp, its piece and where it may not go.

Docs: the Flyovers paragraph of `docs/track-and-service.md` (its "No room" list says J3 can't be on another level). The wiki says nothing about this. Changelog, area `track`: "automatic flyovers ramp straight to the level the branch ends on". No text in the game changes. Rust tests, one game run; about 75 minutes. Astra can build it, with an Opus review (Anita's yes to Astra on track with a checked plan, 12-28). The review looks hardest at step 2 (op ahead of the cut, turned pieces) and at the fallback leaving the route's ramp as drawn.

## Production files
- `trainworld/sim/src/track/wasm/flyover.rs#ramp_leg#with_flyovers#plan_flyover#lay_flyover`
- `trainworld/sim/src/track/wasm/flyover_tests.rs#t3092_flyover_lays_two_one_way_legs`
- `trainworld/docs/track-and-service.md`

VERDICT: simplest (one more value in the search there is, and a ramp moved by T-8192's search)
edit time: ok
derived state: none
visible: as asked
goals: none further away
