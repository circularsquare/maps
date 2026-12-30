# T-8418: making a long line's track one way takes seconds (plan, 2026-12-30, reworked after the check)

**Call made mid-build, 12-30 09:45 (orchestrator, to t8418):** Your stop was right. StationFamily refuses a tram piece at a train station, so that shortcut can't exist in the game. Try the case as a player could have it: the shortcut from A to B over two plain nodes, only the middle piece being track the line may not use. If the game refuses that join too, a barred piece can never lie on a way between two stops of the line: then drop that case from the test, and drop the edge_barred condition from direct_s if nothing else can reach it (say what you found). Then finish: the module's tests, gates, tree WASM, edit-work typical then big (each with its own claim), and hour-long detours counted on the held saves are the orchestrator's. An Opus review of your code runs meanwhile. R123's wording is with Anita. Report Fate: done with the edit-work verdicts.

**Call made mid-build, 12-30 09:48 (orchestrator, to t8418):** Stop here, please: the Opus review (C:/Users/anita/projects/maps/trainworld/notes/T-8418-review.md) finds that the limit inside the label search has faults of its own (first hop, labels shutting out legal ones, circles, hops just under). The planner looks at a simpler model, a check of the found lap, before you go on. Start no edit-work or new test runs; report what you found about the tram shortcut, Fate: left: waits for the new plan. None of this is your slip: the plan had it.

**What happens.** The click (never a hover) asks which lines change (`trackWays` / `oneWays`), then the edit searches again. On player-big, before T-8370: 5 s for the question, 12 to 55 s for the edit.
**Cause.** The click turns the whole stretch between two junctions one way. The return must serve the stops there against the only way left, so it runs a whole lap of the network per stop: line 35 goes from 970 to 15,385 km. Each lap floods the network again, and the edit then works out the timetable of a line that long. A way is found, so the no-way question at 20,000 states has nothing to prove.

**Rule.** A train never takes a way that reaches its next stop over an hour later than the quickest way along the track, whichever way that track runs. Anita said yes on 2026-12-30.

**New row in track-rules.md, needs her OK (29 words):** "No train reaches its next stop over an hour later than by the quickest track, either direction, unless a waypoint sends it; a line with no other way stops."

**Fix, all inside `Pass::search` (`net/cycle.rs`, line numbers of master after T-8370).**
1. `const HOP_LATE_S: f64 = 3600.0`, by `NO_WAY_AT` (799).
2. `Label` (718) gets `left_at: f64`: the cost without crossover charges when the train left its last stop, its stand there included. The start (1146) sets it to `cost`. A step to a later stop (`k2 > ku`) sets `cost - charged + stand`; any other step copies it.
3. After `let rest` (1332): `took = c2 - charged - left_at`, plus the hop's own part of the estimate (`arriving`, without `base`). If `took <= HOP_LATE_S`, go on as today. Else ask `direct_s(k, past)`, and drop the step if `took > direct_s + HOP_LATE_S`. A drop doesn't set `cut`: under the rule there is no way.
4. `direct_s(k, past)`: the least time from the hop's last stop to its next over track taken either way, kept in the `Pass` so each hop asks once for each `past`. It is a fresh `SideTable` (not in `HopBounds`) whose steps pass a filter: never a piece `edge_barred` for this line (trams, trains); with `view.built_only` and a step not `past`, only pieces that are built, the line's `own`, or a planned crossover the view allows (the tests in `waits_on`, asked of the piece, as one planned track doesn't make a piece unbuilt). A `past` step, or a planned line, compares with all track. No such way: no limit, as today.
5. A hop with a waypoint has no limit: the player set it (`hop_start[k] < k`, or layer `k` is a `Via`).

**Why the estimate itself can't be the yardstick.** It walks blueprint and barred track and must go on doing so, since the search may fall back on blueprint. A built line would lose its way to a shortcut that is only drawn (R33). `least_hop_m` can't be used either: it follows only tracks running that way, so on one-way track it would measure the lap itself.
**Cost.** Nothing new is searched until some train is over an hour from its last stop. Then it is one search between two stops, once per hop (twice if the way also meets blueprint). An ordinary edit pays one subtraction and one comparison per step.

**What changes for players.** Such a line stops with "no other way". If a blueprint way is within the hour, it waits for that instead. Lines drawn or extended and repairs on opening follow the same rule. Saved routes stay until something routes them again. The old trial (550 clicks) changed two: line 35, and line 89 at piece 2138 (1,747 to 2,276 km). Line 115's laps are just under an hour, so it stays slow. Those figures are from the earlier formula and code: only a guide.

**Proof, the worker's.**
- `net/cycle_tests.rs`: replace `capped_search_repeats_only_over_blueprint` (no row names it) with a test holding its checks and, on the same `ring` helper made over an hour long: the built way is kept with the short way in blueprint (`AsBuilt`), also with a built tram shortcut for a train line; with a built two-way shortcut it takes that; with that shortcut one way against the return, there is no way; with a waypoint on the long way it is still taken. Name the test on the new row.
- `agent_cargo.py test --full`.
- `edit-work.mjs <tree> --saves typical`, then `--saves big`, with two steps added to the tree's `checks/lib/edit-steps.mjs` and taken out before the report: the longest line's middle piece made one way on all tracks (question and edit), and the same piece deleted. Pass: in the tree one-way costs no more than deleting; no other step is up over 1% on master in the same run.

**The orchestrator's.**
- `held-saves.mjs` on all held saves, against master's result: no line newly stopped or rerouted without Anita's word.
- In the game: draw a new line whose return has only laps, and one with an ordinary one-way loop.
- The 550 clicks again, master against the tree (`artifacts/trainworld/scratch/t8418/sweep.mjs`, its `root` pointed at each; compare with `cmp.mjs`): list every changed answer.

## Production files
- `trainworld/sim/src/track/net/cycle.rs`, `trainworld/sim/src/track/net/aims.rs` (the filter), `trainworld/sim/src/track/net/cycle_tests.rs`
- `trainworld/docs/track-rules.md` (a new row, id R123 as T-6334 drafts R122), `trainworld/docs/track-and-service.md` (by "Long detours"), `trainworld/changelog/next.json`
