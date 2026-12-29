# T-8192 plan: ramps are laid clear of crossings wherever there is room

**Calls by the track lead, 12-28 evening.** Read, nothing run. Where the steps below say otherwise, these hold.

1. **A new flat crossing is allowed, on built track with lines too.** Anita, 12-28 (T-8166): "yes allow flat crossings when change level, unelss its really hard." A level or type change is checked by the same rules as drawing, and by nothing else; a moved end and a bridge too.
2. **But a place without one comes first.** Between two levels one side of the crossed track usually gives a flat crossing and the other passes a full level clear, and `clear_of` takes whichever is nearer. Someone who raises track to get over another would then get a flat crossing with room
   for the bridge. So each ramp takes the place with the fewest flat crossings, and of those the nearest. (Fewest, since a flat crossing elsewhere on the piece must not let this ramp choose a flat one.) A junction's own crossing on one level isn't a flat crossing: `to_clear` knows which those are but drops it, so `Crossed` has to carry it. This goes into `clear_of` itself, so drawn track gets it too (T-8186, not released yet).
3. **Only after a refusal: yes.** An accepted edit keeps its ramps where they are now.
4. **One search for the four acts, not one each.** The helper of step 2 owns the order: fewest flat crossings first, then the longest ramp, then the nearest place. An act hands it the ramps it laid, the stretches they may not enter, the lengths allowed, and (type) that no
   crossing may change between flat and clear. No act has a loop of its own. The bridge's "every length as placed first" is the refusal it starts from; its last length has to be sketched too, which `route_op` skips today, water with its shore is a stretch it may not enter, and the length stored is the one that fitted.
5. **Tests to add,** as rows in the same test: both sides have room and the flat one is nearer, for a level change on built track with a line, a moved end and a drawn branch: the clear side is taken. Only the flat side has room: accepted, and the price has the crossing in it.
   By reading, no expected result changes: in `t8186_a_ramp_beside_a_junction_clears_what_it_crosses` one drawing with a tie now passes clear instead of flat, and the row still holds. If one does change, stop and report it. `docs/track-and-service.md`'s ramp paragraph says "fewest flat crossings first".
6. The second act being narrower than the task said: agreed, the plan has it right.
7. **From the check (`T-8192-check.md`, pass with fixes, read before these calls):**
   - A moved ramp on the piece whose level was asked for leaves at least 1 m of that piece at that level (between the two ramps, where both ends keep theirs). No place left: refused as today.
   - `move_draw.rs`: `laid_drawing` and `bent_back` call the same helper on the ops they return, as the moved end does. The builder says in the report where the sketch is made.
   - Its question to Anita about flat crossings on built track is answered by call 1. The price carries the crossing, as for any level change since T-8166; no new words in the confirm dialog.
   - Checked again with these calls (`T-8192-check2.md`, pass with fixes): worked into calls 2, 4, 5 and the first point here.
8. **A crossing left at the old place of a planned move is no gap (12-28, on the builder's question).** Only blueprint track is let off, and only at its old place (`only_moving_blueprint`, `waits_to_move`): the map doesn't show it there, no train runs there and nobody can build it there. The planned place is checked in full. Built track is never let off.
   Any edit that ends the move without building it checks the old place and is refused if it doesn't fit (`stuck_at_old_place`, `MoveKeepsTrack`). Refusing earlier would refuse for something the player can't see (T-7546's plan, step 4). Laying the ramp clear there where it fits is still good: fewer discards are refused.
9. **Which ramp past a station is the station's (12-28, after the reviews): no save field.** The nearest ramp is the station's when it stands where the station would lay one of that length now, whoever laid it. Every other ramp is placed track and stays.
   - **Work it out from the ramp itself:** its own length per level, as near the platform as it goes, then `clear_of` with that one length. The three guessed lengths go. So that a shortened ramp is found again, a station's ramp tried at a shorter length starts from that length's own nearest place, not from the middle of the longer one.
   - **A player's ramp exactly there** goes with the station on purpose: no better place is nearer the platform, so nothing would fit in front of it.
   - **The crossing track was deleted in between:** a nearer place is free, so the ramp counts as placed. Where the new ramp fits in front it stays, with the hill; the player sees it before confirming and can put that piece on the level. Where it doesn't fit, the two become one, as on master (12-29, on the builder's question: right as built. A full level never fits there, and one ramp, or none after lowering again, is better than a hill). A stored mark would have to survive every cut, join, redraw and drag, for a case nobody has met.
   - Tests: raise twice, and raise then lower, with the crossing there: one ramp, then none. The same for a piece with its own 300 m ramps and for one that was shortened. Crossing deleted, and a player's ramp 50 m further out: that ramp doesn't move.

Cloud, 12-29, on master 177765662. [T] = tried with a prototype, since removed; [R] = only read.

**Rule.** None changes (R11, R114, R42 keep their text). Whatever act lays a ramp, `heights::clear_of` moves it by the least that puts all track it crosses on one level with it or a full level away. An act only says where its ramp starts out and which stretches it may not enter.

## The four, on master and after
All refusals below say "One track is still on its ramp where they cross." [T]

| Act | Where | Today | After |
|---|---|---|---|
| Changing a level (blueprint and built) | `wasm/rebuild.rs:205` `ramp_in_at`, from `:198`, `:533`, `:538` | A single off the far rail, radius 1,000 m: 600 m long is refused, 260 m too | Ramp at 91 to 291 m; the short one gets a 120 m ramp at 100 to 220 m |
| Another track type | `wasm/rebuild.rs:550` `lay_again` | A 120 m ramp grows to 200 m over a crossing 20 m away: refused | It grows away from the crossing |
| An end moved to another level | `wasm/move_plan.rs:177` `between` | A branch dragged up its track, other track under its middle: hover and drop refused | Ramp moves 26 or 71 m; hover and drop agree |
| A bridge over water | `wasm/bridges.rs:19` `bridge::over` | Track a level up, 20 to 110 m from the shore: refused | Ramp ends before that track, which it then crosses on one level |

**The second is narrower than the task says.** A faster type doesn't lengthen ramps: the length per level is stored with the piece, and 160 and 200 m ramps stayed so on high-speed track. Only a ramp shorter than its piece's own length grows (one squeezed at a bridge or by a reshape).

**Other callers.** Already on it: drawn track (`bridges.rs:142`). With the third act: a change made to track with a planned move, `wasm/move_draw.rs:321` and `:401` [R]. Left as they are:
- `edits.rs:1664` `keep_on_ground`: a reshape keeps a ramp where it is (R114).
- `save/decode.rs:230`, `:245`: old saves load as they were. `wasm.rs:692`: tests and tools.
- `bridges.rs:192` (ramp over crossed track), `:99` (a loose end raised), `flyover.rs:152`: they already keep clear of the track they climb over, and have another way to try when refused. Sliding the first turned a monorail's clean pass under rail into a flat crossing, and failed `t4484_monorail_ramps_over_rail_and_never_under` [T].

## Change
1. `heights.rs` `clear_of` also takes the stretches a ramp may not enter or pass. It must tell "clear already" from "can't be": both are None now, and a shorter ramp that was clear as laid was thrown away [T].
2. `bridges.rs`: `to_clear` also reads a laid piece (its own rails, not itself). One helper lays an edit's ops as a sketch, and moves the ramps **that edit laid** and that cross too close. A ramp the edit didn't change is never moved, even on a piece it touches.
3. **Level:** used where the whole pick is refused for a crossing; at the length laid, then the shorter ones `ramp_lengths` has. Not where refused pieces are tried one by one: there it left a piece half lowered, and failed `one_refused_piece_does_not_leave_the_rest_ramping_at_every_node` [T].
   A ramp laid on built track past a station is priced by how far the track changes, so that is measured again after the move. `ramp_in` (`:186`) knows such a ramp again by laying it anew; it must do so with the move, or a second change keeps the first ramp [R].
4. **Type:** the ramp stays between the crossings it is between now, so an upgrade never makes a bridge over track a flat crossing, or the reverse. No room there: refused as today.
5. **Moved end:** in `joints_follow`, on the sketch it makes anyway.
6. **Bridge:** `route_op` tries every length as placed first, as now, and only then each again with the ramps moved, away from the water only. Track 150 m from the shore keeps the 120 m ramp it gets today, with no flat crossing [T].

**Stations.** A ramp may not enter or pass a platform (1 m clear) or a planned junction. With a platform from 260 to 340 m the ramp is 120 m long, at 91 to 211 m; from 340 m it is 200 m, at 91 to 291 m [T]. **No room:** the same refusal, and nothing changes.

**Delete tool** (`heights::off_cuts`, `claude/t-8208`): stays its own function. It moves a ramp onto track that is about to go, so what the ramp would cross there doesn't matter; what stays is checked as now. The two touch different functions of `heights.rs`, so either can land first [R].

## Edit time
Only work after a refusal, on a small network [T]: a level change that moves its ramp 0.4 to 0.9 ms, one refused for no room 0.2 to 0.35 ms, a drag up 0.1 ms (gone with step 5's sketch), a bridge no slower. Accepted edits do nothing new, but for one more check where a bridge ends up with its shortest ramps. `checks/edit-work.mjs` on the big save before landing.

## Tests
Rows in `t8186_a_ramp_beside_a_junction_clears_what_it_crosses` (R11 has its five tests). **Fail on master [T]:** the table's four, level both up and down and built and planned, and the two platforms. **To write, should fail on master:** a level change of track with a planned move; the price past a station; a second change past one. **Pass on master, must stay:** the bridge 150 m from the shore; an upgrade that would change how two tracks cross, refused; a built ramp the edit doesn't lay keeps its place.

**Expected results that change: none.** With the prototype all existing tests pass: 1432, and 1771 with `demand`. It left out `move_draw.rs`, the price and second change of step 3, and the check of step 2 that the edit laid the ramp. For approval instead: the four acts accept what they refuse today, and a moved ramp may leave a flat crossing, as drawn track's may since T-8186.

**Production files:** `sim/src/track/heights.rs`; `sim/src/track/wasm/` `bridges.rs`, `rebuild.rs`, `move_plan.rs`, `move_draw.rs`, `route.rs`. Docs: R11's code cell, the ramp paragraph of `docs/track-and-service.md`. Changelog: "changing track's level or type, moving a junction and bridges over water now place ramps clear of other track where there is room". No new text in the game.

**Not covered:** crossings away from a junction are judged at the center lines, not at each rail (T-8190). A longer ramp that would reach under a platform is refused as today, not moved.
