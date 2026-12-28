# T-6187 plan: the ghost of wide track on tight curves matches the track

From notes/T-6187.md (read there first). On an ordinary two-track curve the ghost's band and rails can't disagree any more: one shape,
one shader pass. What is left: `ghost_tangent` uses `kind.spec().min_radius` where the worker uses `route_min_radius(kind, tracks, pitch)`,
so with 3 or more tracks, or tracks further apart than 4 m, the ghost curves tighter than what is laid.

- Use the worker's function in `ghost_tangent`. No second radius rule stays on the page's side.
- One look in the game: a tight U-turn off a track end, two tracks and four, regular and tram, pointer moving, still, then placed: the
  ghost before the worker's answer, after it, and the laid track are the same curve. One picture of the four-track case, before and after.
- If two tracks do show the 12-11 fault, stop and report with the picture: the note is then wrong.
- After T-7999 is on master.

VERDICT: simplest

## Production files
- `trainworld/sim/src/track/wasm/stroke.rs#ghost_tangent`
