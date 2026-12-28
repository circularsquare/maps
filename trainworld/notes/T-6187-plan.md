# T-6187 plan: the ghost of wide track on tight curves matches the track

**Call made mid-build, 12-28 09:10 (orchestrator, to t6187):** Opus's review: PASS, nothing blocks. The 1 mm refusal and the reshaping corner (design_corners) are T-8144, leave both. Now: take the test's debug eprintln! lines out; build the tree's WASM and app and take the game look the plan asks for, with your own page server, never 8800: a tight U-turn off a track end, two tracks and four, regular, tram and maglev, pointer moving, still, then placed: the ghost before the worker's answer, after it, and the laid track are the same curve. Pictures into artifacts/trainworld/scratch/t6187/: the four-track case with the old ghost (tree stack20 has it, or stash nothing and use master's) and with the new one. Open them and say what is on them. No full Rust run here: GitHub does it after the rebase over maglev, which I do. Fate: left, waiting for the rebase, when all is as expected.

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

**Call at the end, 12-28 (orchestrator):** the game look for two maglev tracks stops at moving against still; the placed track was compared with four. That is enough: the Rust test compares the preview with the routed track for two maglev tracks at both spacings. No further check.

