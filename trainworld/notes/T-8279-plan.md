# T-8279: crossovers fit where the player can fit them

Counted 12-28 in notes/T-7751-count-l3-result.md, part 3; traced 12-25 in notes/T-7558-trace.md. **Recommendation: close it. No known line is left that it would help.**
If it is built anyway: medium, not for 0.6.

**What a player sees.** A branch of single track joins one track of a double. To come back, a train needs a crossover starting at that junction. The game lays none because the
piece of track past the junction is a few metres short, and the line goes the long way round. The player can draw the crossover there by hand.

**The cause.** `join_room` (`net/xo_room.rs:315`) measures room along one piece and stops 5 m before its end, even where the double runs straight on into the next piece.
The player's tool (`plan_manual_crossover`, `wasm/manual_crossover.rs:243`) takes a chain of pieces and runs on through such a plain joint.

**The three lines it was filed for, loaded on master today (WASM of 12-31 23:38):**

| Line | Now | Would this help? |
|---|---|---|
| C19 L19 (18.4 m of 19.6, the double runs on) | runs, and the game's detour measure finds none | It was the one real case. Cured some other way; which change did it wasn't traced |
| C19 L42 (32.5 km from Umetsubo to Toyotashi where 1.5 would do) | still a detour | No. A platform takes the room, and the player's tool refuses there too. First cause: no lane change is tried from a stop on a track that runs the other way |
| S29 L29 Tarnow - Kielce (15 m of 28) | stopped, as in the held saves' approved list | No. A platform takes the room, and the player's tool refuses there too until the platform is cut from 200 to 160 m |

So the goal ("wherever the player's own tool does") already holds on every line we can name. The hand-drawing results are from T-7558's run of 12-25, not repeated.
L42's other cause fits T-7961 (crossovers where trains must turn away from a stop): add the line there as a case.

**The rule that should hold.** A crossover runs along the double. A plain joint, where the same tracks carry on, is not the end of its room. A junction, platform, ramp,
another crossover or a change in the number of tracks is.

**If it is built (about 80 to 150 lines).**
1. `join_room` walks on through plain joints with `corridor_step`, as the player's tool does, and stops at the first thing that ends the room. It returns the chain.
2. `build_joins` (`net/propose.rs:244`) uses that room. `Candidate` holds one piece, so it also needs the chain or a way to walk it again from its first piece.
3. `lay_join` (`wasm/turns.rs:671`) hands the chain to `plan_manual_crossover`, which takes one already.
4. What the player removed (R63) is remembered by spot on one piece (`find_join_for_spec`, `wasm/crossovers.rs:786`; `drop_spot`): a crossover over a joint has to be found again by either piece.
5. Leave `xo_room` (crossovers inside one piece) alone: no case is known there.

**What could go wrong.** Lines being drawn get these crossovers too, since `build_joins` runs for them. On an old save's load, a line that ran the long way gets a new crossover and
a new route, and lines sharing its track can change their trips: with L19's drawn by hand, three neighbours each lost a full gap between trains and one gained (T-7558).

**Question, only if it is built: may loading an old save move a line onto a shorter route through a crossover the game adds?** D1's text already allows one where it saves over 20 s,
so no rule text changes. I recommend yes for lines drawn or edited after the update, and no for loads, as no old line is known to gain.

**Tests if built:** T-7401's `Fork` scene with the double cut 23 m past the junction: the crossover is laid over the joint; removed by the player, it isn't laid again (R63); with a
platform there, none is laid. `old-save-survey.mjs` before and after: no line stops, and every line that moves is listed.

## Production files
None if closed. If built:
- `trainworld/sim/src/track/net/xo_room.rs`
- `trainworld/sim/src/track/net/propose.rs`
- `trainworld/sim/src/track/wasm/turns.rs`
- `trainworld/sim/src/track/wasm/crossovers.rs`
- `trainworld/docs/track-rules.md`
- `trainworld/docs/track-and-service.md`
