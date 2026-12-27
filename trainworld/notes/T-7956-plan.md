# T-7956: setting a loop to one way never refuses because of a waypoint

Call made mid-build, 2026-12-26 (orchestrator): when the second try has no route either, the moved waypoints are kept, so a loop that was broken before the switch loses nothing and One way can still repair it. This takes the place of asking whether the line is broken. One more test block for a broken loop.

Track lead, 12-26. Was landing 2 of T-7782; its check is in `T-7782-check2.md` ("Landing 2: PASS"). Sonnet, about 30 min. **Start after T-7727 landing 2 is on master**, before or after T-7782, not at the same time (same test files). Keeps R25 and R52. No rule row added, reworded or removed, no new text.

Her yes, 12-24: "yes ok to take off waypoints that work in other direction".

## What the player sees

A loop with a waypoint that only works the other way can be set to one way, and that waypoint comes off. Waypoints that also work the way that is left stay. Today the switch is refused.

## The change

- **`wasm/lines.rs` `set_line_one_way`**: waypoints that also work the remaining way move over, as today. The rest come off. If the line then has no route, those that moved come off too and it is tried once more. `had_ret_via` and its refusal go. `single_lap` (loading, closing a loop) keeps its test: nobody asked for a waypoint to go there.
- One undo brings back both the direction and the waypoints.
- **From T-7833, one test:** one-way track breaks a line that has a waypoint and stops on the way back, and its old route stays stored. Turning Exact stops off, or a loop one way or both ways, loses neither. If it fails, `set_line_exact` and `set_line_one_way` ask whether the line is broken, where they ask for an empty path today.

Stops need nothing here: a one-way loop has one list of stops already.

## Tests and done

No new `#[test]`: both go into tests that exist.

1. `t6022_runs_once_moves_or_refuses_return_via`: the switch goes in, the loop runs and the waypoint is off (was: refused). One undo gives back the way round and the waypoint. The part about a track edit that breaks the lap keeps its result.
2. T-7833's case, in the exact-stops test whose line has a waypoint and a stop on the way back.

Any other changed result: stop and report it.

```
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full
node trainworld/checks/gates.mjs
```

Changelog, one raw item, `--area track --fix`: "a loop can be set to one way when a waypoint only works the other way".

## Production files

- `trainworld/sim/src/track/wasm/lines.rs#set_line_one_way#set_line_exact`
- `trainworld/sim/src/track/wasm/vias_tests.rs#t6022_runs_once_moves_or_refuses_return_via`
- `trainworld/sim/src/track/wasm/exact_tests.rs`
- `trainworld/docs/track-and-service.md` ("Waypoints")
- `trainworld/changelog/next.json`

VERDICT: simplest
