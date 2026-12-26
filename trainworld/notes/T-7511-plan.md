# T-7511: undone plans stop working out stub turns (landing B, rewritten 12-26)

## Context
A big save from version 0.4 takes 1 to 12 minutes to convert, once, when it is first opened. The goal is save C08 in
under 5 minutes. Landing A (2672f8eb1, published in 0.5.1) is done: plans that are undone check no lines, a search that
met no blueprint isn't repeated, and the passing tracks' one edit skips lines already known to have no route.
This landing takes the next piece, in about 40 lines. It replaces the old landing B (a stored list of the nodes each
stub turn read), which was easy to get wrong and isn't needed for most of the gain.

## What is slow
`derive_with` (`net/derive.rs`) runs after every small apply. Each time it walks the whole joined network
(`track_part`), works out the stub turns of every single on it (`update_stub_turns`) and rewrites the line views
(`update_line_views`: `line_plats`, `line_ones`, `line_beside`).

While converting, most of that is for **plans**: edits applied only to read the network, then undone. Each station's
passing tracks take four such derives (`passing_batch`, and `station_add_ops` inside it), each old loop group up to four
(`loop_edit`). When a plan is undone the network is what it was, so its stub turns and line views are too.

Seconds in that work, from T-7504's profiles of 12-22 (read by me 12-26; agent build, before landing A, profiler on):

| Save | All of it | In plans | In real edits and mends |
|---|---|---|---|
| C06 | 113 of 208 | 57.5 (passing 36.2, loops 21.3) | 53.6, and 2.3 not placed |
| S33 | 98 of 367 | 58.7 (passing) | 18.3, and 20.6 not placed (mostly line repairs) |

## The rule
**While a plan is on, stub turns and line views are not worked out. When the last plan is taken back, the stub turns kept
from before the first plan go back, and the views of the lines the plans wrote are worked out once.**

Why it is safe:
- The answers depend on the network alone. Test builds already assert that after every derive.
- `passing.rs`, `loops.rs` and `addtrack.rs` don't read either between a plan and its undo. They read lines only for
  which pieces they run on. I checked this by reading and with a rough call graph.
- One thing inside a plan does read stub turns: a split carries the lines over (`carry_lines`), and `sync_stops` asks
  where a line turns back to order its stop list. That list belongs to the plan: the undo puts each line's old data back
  whole (`Op::RestoreLine`), and the planner never returns line data.
- Track ids come back the same after an undo (T-4116, `Compiled::homes`), so the kept table still names the right tracks.
- `stub_parts` is not touched while a plan is on. Views are otherwise written only with their line's data (`net/edit.rs`),
  which always puts the line in `touch.lines`, so every other line's views are still right after the undo.

It must hang on `apply_plan` and `take_back_plans`, **not on `LineChecks::Kept`**, which other callers of `roll_back` use.

## Steps
1. `net.rs`, `Network`: one new field, `plans: Option<HeldPlans>`: how many plans are on, the stub turns from before the
   first, and the lines written since. Default `None` in `net/store.rs` `new`; add it to the field list in
   `net/service.rs` `line_tables`. Never saved.
2. `net/derive.rs`, two small functions on `Network`:
   - `hold_plan`: the first takes `self.stubs` out, leaving it empty as `derive_with` does while it compiles, so nothing
     reads a dead track id. Later ones add to the count (plans nest: `station_add_ops` runs inside `passing_batch`'s).
   - `release_plans(n)`: takes `n` off. At zero, puts the table back and calls `update_line_views(&lines, &[], &[])` on
     the noted lines, sorted, each once. Not `refresh_line_views`: that does every line in the save, and hovers and edits
     plan too (`wasm/crossings.rs`, `wasm/stations.rs`). With `n` 0 it does nothing.
   And `take_touch` adds its `lines` to `plans` while one is on. Not `derive_with`: a refused apply never gets there.
3. `derive_with`: while `plans` is set, skip `track_part`, `update_stub_turns` and `update_line_views`. Everything else
   runs as now. In the test block at its end, skip the stub and line view asserts while `plans` is set; keep
   `check_blueprint_nodes`.
4. `world/reroute.rs` `apply_plan`: `hold_plan` before the apply, `release_plans(1)` if it is refused.
   `apply_and_derive_inner`: `debug_assert` that no plan is on unless `checks` is `Kept`.
5. `world/history.rs` `take_back_plans`: count the inverses, `roll_back`, then `release_plans(count)`. In test builds,
   once none is left, `release_plans` asserts `stubs == compile_stub_turns()` and runs `check_line_views()`.
   `roll_back`'s own test check of the line flags reads stub turns, so for plans it must run **after** the release.
6. Delete the test-only `TrackWorld::plans_on` (`world.rs`, `world/load.rs` `opened`); the new count replaces it.

## Production files
- trainworld/sim/src/track/net/derive.rs#derive_with#take_touch
- trainworld/sim/src/track/net/derive.rs#hold_plan#release_plans (new)
- trainworld/sim/src/track/net.rs#Network
- trainworld/sim/src/track/net.rs#HeldPlans (new)
- trainworld/sim/src/track/net/store.rs#new
- trainworld/sim/src/track/net/service.rs#line_tables
- trainworld/sim/src/track/world/reroute.rs#apply_plan#apply_and_derive_inner
- trainworld/sim/src/track/world/history.rs#take_back_plans#roll_back
- trainworld/sim/src/track/world.rs#TrackWorld
- trainworld/sim/src/track/world/load.rs#opened

## What to expect
Agent build, CPU seconds. "Now" was measured by T-7511's builder on 12-23. The gains are **estimates**: the stage times
of T-7504's probe (12-22) against A's, times the share in plans above.

| Save | Now | Off | |
|---|---|---|---|
| C08 | 594 | about 135 | 23% |
| C06 | 182 | about 57 | 31% |
| S33 | 268 | about 48 | 18% |
| C13 | 41 | about 3 | 7% |

On the shipped build C08 took 410 s (0.5.1, T-7643, 12-24), so about **315 s** after this (estimate): just over the goal.
T-7618 changed the searches since, and nobody has timed C08 on master after it. The read lists would take about 5% more
off C08 (estimate), about 295 s. That isn't worth their risk; what is left is searching, which is T-7512.

## Checks
Must stay the same on C06, C08, C13 and S33: the saved bytes, and every line's path, stops and running state.
0. **Before any edit**: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` in the clean tree, then copy its
   `trainworld/app/src/wasm/track` to `<scratch>/wasm-master/` (`tools/worker_copy.py`). It can't be built later.
1. `agent_cargo.py test --full`. No new test: the asserts cover every test that lays loops or passing tracks. Then `wasm`,
   copied to `<scratch>/wasm-tree/`.
2. The four saves, tree against master. Copy `load.mjs`, `cmp.mjs` and the saves from `artifacts/trainworld/scratch/t7511/`
   to `<scratch>`. `node <scratch>/load.mjs <master|tree> <save>`, then `node <scratch>/cmp.mjs master-C08.json
   tree-C08.json`; full paths for the scripts, or they are refused. The 12-23 results are too old to compare with.
3. The asserts on a real save: `agent_cargo.py test t6179_day324_loads_in_time --ignored --nocapture --save <path> --secs
   1800` on C06 (it has loops and passing tracks). If its last assert fails, give master's result.
4. `node trainworld/checks/held-saves.mjs --landing`: 0 failures. Without `--landing`, master (a1fb7c35c, 12-26) has 10:
   7 lines on game-day-324, 3 on polska-day-15922. Expect the same 10. The landing runs it too (`world/load.rs`).
5. `node trainworld/checks/edit-work.mjs <tree> --saves typical`, then `--saves big`. Must not rise.
6. `node trainworld/checks/gates.mjs --change refactor`.
7. The orchestrator times C08 on a shipped build, before and after.

## When to stop
- A stub turn or line view assert fails on a release: something isn't undone whole. Find what; don't work around it.
- Saved bytes or a route differ: something reads stub turns inside a plan. Report which.
- The passing tracks stage on C08 falls by less than half: report before going on.
- Leave out: the read lists, any change to trial crossovers (`wasm/turns.rs`), and search work.

## Dropped: trial crossovers that check no lines (the 12-24 idea)
Line checks in the mend's trials are 3% of C08, 4% of S31 and 2.5% of C06 (T-7504's profiles, read by me). On avtq36h9
they are about a third. It would touch `wasm/turns.rs`, which ordinary edits share, and a stale flag stops a line.

## Size and order
One agent, Sonnet, about an hour (estimate). No player text, no track rule rows; one changelog item. Merge near: T-7434
(`derive.rs`, another function), T-7546 (`reroute.rs`, `history.rs`), T-5900, T-7806 and T-7878 (`net.rs`).
