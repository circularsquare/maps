# T-8288: close, today's code already does it

T-7193 (a834b352d, December 30) rewrote how lines are sorted at passing tracks, after T-7416 was measured. `move_stops` in `sim/src/track/passing.rs` now first searches with every stop held to its
platform, which is the search T-7416 found missing, and only then freely.

Read on master's build of January 1 (`artifacts/trainworld/scratch/t8625p/fulton.mjs`): in New York day 489 (2) and day 506, after loading, the A stops at Fulton St on the two outer tracks (3 one way,
0 the other) and the C on the two inner ones (2 and 1). Both lines run. The AX there is broken and doesn't count.

The same function runs after every edit, so new lines get it too. What can still keep a local in: every platform choice would take it another way (over 100 m longer or past other stations).
That is R117's own limit, and the player can pick the platform by hand. No rule changes.

## Production files
None.
