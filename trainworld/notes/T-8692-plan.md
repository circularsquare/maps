# T-8692 plan: an express loses only what its own meetings cost

Plan, 2027-01-01, after 0.6. [M] = measured today, [R] = read in the code, [E] = estimate. Scratch: `artifacts/trainworld/scratch/t8692/`.
**Don't build a new placement rule.** On players' saves a better place is worth almost nothing. Build a smaller fix instead: an express pays the average delay and then its own delay on top. It goes after T-8651 and T-8652 (one tree, `t8651`).

## How a line's place is chosen [R]
- `spacing::place` runs for the lines an edit changed directly, in id order, each against the others as they stand. It tries 24 places across the headway, and up to 9 shares of spare time.
- A pair with passing stations is scored by its overtake plan: 0 at the plan's best offset, 1 at its worst, plus 50 where the slower train would miss its next departure. Merges weigh 25, other meetings 1.
- A line keeps its place unless another cuts the score by more than 10%. Lines on Exact, or with an Offset or a moved train, are never placed.
- Placing comes before timing (`world/settle.rs`), so the score never sees the real timetable.

## Why the scene ends badly [M]
One passing station, local every 8 min, express every 12, both on Simple.
- **The 10% rule, the order of lines and merges are not the cause.** The log gives the place now 0.00 and the best 0.00, for either line. The plan believes it is perfect, and the real trains then lose far more.
- **Part of the cause, found**: `lead_in` times an express behind a local on top of the slot's timetable, which already holds the average delay. Every express pays the average, and those behind a local pay twice. The fastest express takes 10.4 min where 8.6 is possible (a scratch build with the average taken out). `following` takes the average out first; `lead_in` does not.
- **The rest, not pinned down**: the plan rates offsets 30 to 120 s the same, and the real trains don't.
- "Both lines" below is the running time of all their trains in a day, in hours. "Scene" is the save as loaded, "best" the lowest of the places forced in turn.

| Build | Scene, express min each way | Both lines | Best place | Gap |
|---|---|---|---|---|
| master | 12.5 / 14.5 | 157.2 | 137.0 | 15% |
| T-8651 + T-8652 | 12.8 / 11.2 | 150.2 | 136.5 | 10% |
| the same + this fix, after edits of both lines | 11.8 / 9.7 | 143.9 | 136.9 | 5% |

- T-8651 alone changes nothing here (one station, one stretch) [R]. T-8652 helps, by changing the plan's figures. T-8683 (tree `endcap`) caps gaps at line ends on lines set by train count: not this scene, and placement doesn't read those gaps [R].
- The same place can give different timetables after different edits (138 and 142 h at one place on the branch). Not explained.

## Is a better place worth it on players' networks? [M]
82 express lines in 29 saves, each put at 12 places across its headway, on master. Big save not run; on the largest saves only 3 to 5 lines each.

| Gain at the best place | Median | 9 in 10 under | Most |
|---|---|---|---|
| Both lines' running time | 0.2% | 1.5% | 7.1% |
| The express, minutes a trip | 0.0 | 0.5 | 3.1 |

Over 5%: 2 of 82, both in one 213-line save. So the goal (within 5% of the best) is already met for 80 of 82. Each gain is against the same small edit with today's placement.

## Rule
**An express runs at its own speed, and loses only the time its own meeting with a slower train costs.**
No row in `docs/track-rules.md` covers it; R28 (a train turning back stands at least 60 s) still limits what one may lose. It goes in `docs/track-and-service.md`, beside the sentence on lines timed behind one slower line.

## Steps
1. `lead_in`: take the average delay's hold out of the profile the trains are timed from, as `following` does. Room = that average + the stand at the far end less 60 s. `base_dur` stays the slot's averaged profile, so round trips and fleets are still sized on the average.
2. Write the timetables for every train of such a run, also when none is behind a local. Otherwise they fall back to the averaged one.
3. `tail_follow`: `used` may be negative (a train quicker than the average has that much more room).
4. One helper for "the profile without the averaged loss", used by `following` and `lead_in`.

## What it changes for players [M]
Same edit with and without the fix, on the branch: 24 express lines in 7 saves (typical included).
- 6 are quicker by 0.5 to 1.9 min a trip, 1 is slower by 0.4, 17 move by 0.4 or less. Typical save: 0.1 min at most.
- Their slow lines: up to 1.1 min longer. Trains needed: two pairs +1, one -1.
- **No line should jump because of it**: the placing rule is untouched, and the scene kept its place (only its share of spare time shifted). Saves get the new timetables when they load [E].

## What a placement rule would have cost
- To score by the real timetable, each candidate place needs its group timed again. One settled edit took about 0.3 s on the typical save and 0.9 s on a 130-line one (unoptimised scratch build, edits and undos alike), so 8 candidates add roughly 2 to 7 s to an edit there [E]. Big save not timed.
- **Jumps**: an edit elsewhere moves no one, today and in any version. But editing a line moves its own trains often already: first edit after loading 33 of 38, the same line edited again 26 of 76 (8 saves). The results went both ways, some pairs better and some worse. A second score would add to that.

## Cost of this fix
One more profile per express run and slot, kept in the same memo. Count it with `edit-work.mjs --saves typical`, then `big`. [E] under 1% of an edit.

## Test
- **First, safety, not checked yet**: does an express ever run through a local? `counted_expresses_never_run_through_locals` tries all 24 places with `bad_passes`; it must pass unchanged.
- New Rust test, the scene's shape (one passing station, 8 and 12 min): the fastest express takes its free time within 15 s, at every place.
- `agent_cargo.py test --full`; list each expected figure that changes. The landing's figure diff shows riders.
- If step 1 brings bad passes that the limit on loss can't explain, stop and report.

## Worth it?
Yes as a small P3: one function, and about a quarter of the expresses tried get 0.5 to 2 min quicker. The placement rule: no. Reopen it only if a player's pair turns up with a gap over 5% after this.

## Production files
trainworld/sim/src/track/timing.rs
trainworld/docs/track-and-service.md
