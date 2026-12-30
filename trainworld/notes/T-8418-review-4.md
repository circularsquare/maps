From reading only: I ran no tests. Paths are under `.tw-trees/t8418/trainworld/`.

1. **Wrong station for the missing turn** (`sim/src/track/wasm/gap.rs:1023-1024`). When only the outward path is stored and the search says `turn: true`, the code still pushes `place`, the end of that path. It ignores the search's own `run` and `stop`.
   - Steps: line A to B is stopped with only its outward path stored. B can turn trains, A can't (its crossover is gone). The search fails at A (run 1, last stop), but the alert, panel and U-turn badge say "Trains can't turn back near B".
   - This breaks the settled rule and `docs/ui-building.md` ("A failed turn gets the badge at the turn-back stop"). Fix: when `missing_return` and the search fails, use the search's row. Keep `place` only for `Closes` or `None`.
2. **"No route" for a missing turn at the first stop on a big network** (`net/cut_off.rs:224`, `net/cycle.rs:1129-1137`, `gap.rs:1023`). After 20,000 states, `broken_hop` answers. For a failed turn at A it returns A's first layer (0) or the closing layer, and `last_stop` maps both to `turn: false` on a line of three or more stops.
   - Steps: as in 1, on a big save. The new filter drops the turn row, so the player gets "No route near ..." and loses the crossover advice. Lines with no stored path already did this; the diff extends it to outward-only ones. The tests miss it because small networks never reach 20,000 states.
3. **A search that runs out of memory counts as a failed hop** (`net/cycle.rs:1475-1482`). `route_reach` never checks `pass.stopped()`, so hitting `CYCLE_SETTLE_MAX` returns `Fails { turn: false, late: false }`.
   - Steps: open a stopped, outward-only line whose search hits the cap. It now says "No route" where it kept the turn badge before. The plan and `ui-building.md` both say no answer keeps the badge. Rare; fix by returning `None` when stopped.
4. **Cost with the Issues list open** (`gap.rs:1021`, `app/src/game/routeFaults.ts:193-203`). Each world version asks again for every broken line in one worker call, and `current` can't stop a call that has started. Each outward-only line now adds a full search, up to 3.6 million labels.
   - Steps: big save, 20 such lines, Issues open, make any edit. At the plan's 1.8 s per search that is about 36 s before the worker takes the next click. The plan accepted one search per line, but not this total. `OPPOSED_JOINT_MAX` (`params.rs:1159`) exists for this very case; this search needs a similar limit, or answers kept until the track or line changes.
5. **Show misses the mark on a long hop** (`routeFaults.ts:48`, `ui/locate.ts:200-201`, `map/routeMarks.ts:148`). If both stations don't fit at zoom 9, Show jumps to the first station only, while the badge sits at the midpoint.
   - Steps: a late hop of roughly 100 km or more (less on a phone), press Show: no badge and no second station on screen. `ui-building.md` says "Show frames both stations". Reason 6 already did this; reason 7 inherits it.

No fault found in station order, waypoints named as stations, closed laps, trams, double rows, or a stale `late` flag (`search` resets it each time).
VERDICT: FIX 5
