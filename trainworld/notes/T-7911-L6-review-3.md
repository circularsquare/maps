Read only, nothing run. The core of the mend is right: lay once the joins are stored, then light the ends. There are four faults, all in old saves.

**Faults**

1. **`nearest_open` gives lists to ends that must have none.** `save/migrate_runs.rs:62-67` calls it for every `why`, and it never checks `at.terminal` (75-87).
   - An old "any platform" end at a station without a Terminal gets no keys at line 51 (E30). `end_turn` then answers `NoTerminal`, and if the line was relaid and a way exists, it gets a list of two after all. When the player later adds a Terminal, `second_platforms` skips that end (`wasm/platforms.rs:792`).
   - The same happens for `Past`, where trains turn beyond the station.
   - Line 83 uses `runs[1 - r]`. Only Circle is skipped, so a Balloon is judged against the wrong lap (`runs::run_after` and `ls.after(r)` give the same lap).
   - Fix: call it only for `MissingCrossover` or `NoRoom`, and use `run_after`.

2. **With automatic crossovers off, the original fault remains.** `mend_cycles` lays the round trip's crossovers whatever the setting (`wasm/mend.rs:179`), now without the pair's. `relay_old_ends` goes through `relay_load_lines`, which lays none with the setting off (`mend.rs:261`).
   - The end loses its second platform for good. Stack94's `ensure_terminal_scissors` ran inside the mend with no such check.
   - The result also depends on the session. The app sends the setting again only after "loaded" (`clockClient.ts:1270`) and a new model starts with it on (`wasm.rs:418`), so the first save opened and a later one can differ.
   - Fix: this step lays whatever the setting, as `mend_cycles` does. Add an off case to the test.

3. **A line whose mend fails half-way is left out of `relaid`.** In `mend_one`, when the laid version is rejected, the line can still be kept through `mend_on_track` (`mend.rs:346-351`), but only line 339 records it. The on-track branch at 270 and `route_broken_lines` (294) don't record it either.
   - Such a line can end on another platform, yet gets neither the second laying nor the nearest platform: Helsinki's Line 27 again.
   - Fix: record it wherever a repair keeps new runs.

4. **The new step settles every line, after the steps that guard against that.** `relay_old_ends` passes `MidRun::Never`, so `only_better` is false and `settle_mended` gets `None` (`mend.rs:262, 279`). `settle_lines` then may re-split and re-route any open line over the new crossovers (`world/load.rs:493-548`).
   - It runs after `move_lines_once`, which avoids `settle_net` for this reason (`saves.rs:260`), and after `relay_detours`, which settles only its own lines. The earlier `UntilClosed` call ran before both.
   - A line moved this way isn't in `relaid`, so it can lose a platform. I found the path by reading and have no save that shows it.
   - Fix: settle only `kept` here.

**What you asked**
- **Today's level:** untouched. `relay_old_ends` and `light_old_ends` run only below `LIT_LEVEL` (`saves.rs:414`), and both flags are false at today's level.
- **Laid twice:** yes, on old saves only. The second pass lays only what is still missing. An end with no room is searched again for nothing.
- **Charged:** not on opening a save. Pasting an old clip opens it the same way (`copy.rs:131-143`), so crossovers laid there join the pasted track. I didn't check how they are priced.
- **Saved and opened again:** the same, since the lists are stored and the step doesn't run again.
- **Failed mend:** crossovers and joins are rolled back cleanly (`mend.rs:333-347`); only fault 3 remains.
- **Platforms the player chose:** kept. A fixed end asks for no pair (`turn_end.rs:199`) and `light_old_ends` skips it. Crossovers the player removed stay away (`on_dropped`, `turns.rs:1571`). Saves this old have no list to turn a platform off in.
- **Click, undo, blueprint:** not blocked. `conns_old` is always cleared during opening (`saves.rs:384-385`, `conns.rs:1004`), and a paste uses its own temporary model.
- **Another line's platform:** yes, it can take one. `nearest_open` never asks who uses it, while an edit prefers the least used (`platforms.rs:840-855`). On the edge: sharing is allowed, but `place_users` could break ties. Not counted.
- **Order:** the same on every opening. Lines go by id and platforms by distance then track order, apart from the setting in fault 2.
- **Cost with 500 lines:** one service build per relaid line, one check of all lines, a search per short line, and one full settle of all 500 if any is kept. Fault 4's fix removes that last part. Not timed.
- **T-8370:** no clash in behaviour. I read its plan and the local tree `t8370c`, not `origin/claude/t-8370`. Expect a text conflict in `docs/track-and-service.md` 507-513, and check `turn_end.rs`, which both change. Land this first; T-8370's plan builds on landing 6.

**Simpler model?** On the edge. `relaid` records which code path ran, which is why fault 3 exists. Comparing each end's platform before and after the repairs would need no list to maintain. Recording at every keep is enough for this landing.

VERDICT: FIX 4
