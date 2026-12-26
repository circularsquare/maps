# T-7886: a one-way loop from 0.4 gets its short way back

Written 2026-12-26 by the track lead. Cause found by a read-only helper on Polska day 15922 (scripts and exports: `artifacts/trainworld/scratch/line24why/`). One landing, Claude Sonnet, about 45 min plus the comparison of the saves. P3, after T-7847 landing 2 (same test file).

## What happens

Opening the 0.4 save sends line 24, a one-way loop, 96.06 km round where 0.4 ran about 55: 48.69 km between two stops where 7.36 km of track is there. Live since 0.5.

## Cause

1. The first repair on load (`mend_old_cycles`) runs before 0.4's track joins are stored (`settle_old_joins`). The short way turns at a platform over a join (piece 982) that isn't stored yet, so the repair doesn't find it and takes the long way. **Read, not traced**: no export shows the network in the middle of a load.
2. T-7847 landing 1 added a second try for just this, `relay_detours`, after the joins are stored. It asks `has_detour`, and `each_detour` answers "none" for every one-way loop. **Run**: the loaded save's line 24 is among the mended lines, and its detour list is empty beside the 48.69 km hop.

Shown on the loaded save with automatic crossovers off: setting the loop two-way and back to one-way routes it again, 96.06 -> 54.72 km and 5,023 -> 3,296 s a round, no track added, no other line longer or broken. So the second try would keep it (quicker and shorter).

## The rule

**A line the load repaired gets its second try whatever its shape.** Skipping one-way circles is right for the grey detour in the line view: such a line goes round one way on purpose, so a hop can be long because the short way is against its direction (`docs/track-and-service.md`, "Long detours"). It is wrong for the load's question, which only decides whether to try once more; a false hit costs one try and changes nothing, since a new route is kept only where it is quicker and shorter.

## The change

`wasm/detour.rs`: the `line_runs_once` test moves from `each_detour` to `line_detours`, its early return. `has_detour` then sees one-way loops. Nothing in `relay_detours` changes. `line_hops` copes with a loop's empty second run (read: no stops, so no hops).

It reaches two groups: one-way loops this load repaired, and one-way loops in saves from 0.5 below level 116 where the player picked nothing (`routed_by_game`), on existing track only.

**Not done, on purpose**
- Storing the joins before the first repair is the deeper fix. The comment in `load` says the repairs need the original joins to place turnbacks, so it could move any repaired line. Not for one line in 41 saves.
- No new save level. A 0.4 save is tried at every opening, whenever this lands. Only a copy saved again by a build at level 116 or later keeps the long way. Copies saved by 0.5.1.1 aren't cured either: the 19 stops it added cut the long hop into short ones.
- The crossover the first repair laid for the long way (e2141) stays, unused.

## Production files

- trainworld/sim/src/track/wasm/detour.rs#each_detour#line_detours
- trainworld/sim/src/track/wasm/turns_tests.rs#check_saved_detours
- trainworld/docs/track-and-service.md
- trainworld/changelog/next.json

## Checks

- `check_saved_detours` gains a one-way loop with nothing picked, stored on a long way: opened at `DETOURS_LEVEL - 1` it comes back on the short way, at `DETOURS_LEVEL` it keeps the long one. If the shape doesn't come in 2 runs, leave the test out, say so, and rest on the Polska save.
- The existing assert that a one-way circle has no `line_detours` (`gap_tests.rs`, the `double_ring` scene) passes unchanged.
- Build the tree's WASM first: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`.
- Polska day 15922 opened once in the tree's build: line 24 near 54.7 km a round, running, no new crossover for it.
- `agent_cargo.py test --full` (a load moves routes), then the 41 saves, tree against master, in `artifacts/trainworld/held-saves/saves/`, with copies of `artifacts/trainworld/scratch/livevsnew/real.mjs` and `longer.mjs` in the builder's own scratch. `real.mjs` has its two builds written in: change `live` to master's `trainworld/app/src/wasm/track` and `new` to the tree's, with `sim.js` for both. `longer.mjs` reads the folder it is run from. List every changed line with its length before and after. Saves can run beside each other within the claim.
- Docs: the load repairs in `track-and-service.md` say one-way loops are included. Changelog, one item: `tools/changelog.py add "opening a v0.4 save no longer sends some one-way loops a long way around" --area track --fix --task T-7886`, with `--note "fold into c1154 (T-7847)"` while c1154 is still in `next.json`. Rule rows: none. Goals: none less true.

**Stop** if line 24 doesn't come back near 54.7 km (then cause 1 is wrong: report it, don't look further), if any line in the 41 saves gets longer or breaks, if any line other than a one-way loop changes, or if an existing expected result changes.
