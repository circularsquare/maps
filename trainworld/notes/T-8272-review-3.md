I read the code only; nothing was built or run. Two faults are left. Both come from where the refusal is decided, and one change should fix both. Paths are under `.tw-trees/t8272/trainworld/sim/src/track/`.

## To fix

**1. A short leg down from a raised end is now refused where master builds it.**
- **Cause:** `bridged` sets `bridge_refused` whenever the bridge's own ramps don't fit (`wasm/bridges.rs:25`). `shaped` then still lays the drawing's own ramp (`wasm/bridges.rs:147`).
    - That ramp can be legal, because water under a ramp's upper half passes (`geom.rs:820`).
    - Master used the flag only to reword an edit that had already failed.
    - Now the flag alone refuses the drawing, in the preview (`wasm/draw.rs:390`) and in the placement (`wasm/draw.rs:769`).
- **Player's path:** a +1 end stands in a river with 50 m of water left. Draw 160 m down to the ground-level end of built track (a station or junction does the same).
    - **The bridge:** it must stay up to 64.5 m (50 plus the 14.5 m shore). That leaves 95.5 m, under the 120 m shortest ramp, so it is refused at every ramp length.
    - **The drawing's own ramp:** it runs from 0 to 160 m and is still 5.5 m up at the far bank, above the 4 m limit. Every check passes.
    - **Result:** master builds it. This tree says "BridgeNoRoomBuilt".
- **Not affected:** legs to a free click, because that end can stay up. The new raised-end tests only use free ends, so they miss this.

**2. 100 to 125 m of water can still be laid flat when the route also dips under other track.**
- **Cause:** when going over the crossed track has no room, `ramped` tries going under it. That try leaves water out of its spans (`wasm/bridges.rs:195-199`) and returns without calling `bridged`, so `bridge_refused` stays false. The water check there covers only the joined case (line 232). `check_edge` then allows up to 125 m (`net/validate.rs:320`).
- **Player's path:** start at the ground-level end of built track, with 110 m of water from 20 to 130 m and other ground-level track crossing at 1,000 m. Draw 2 km.
    - Going over fails at the first bank. Going under works, and the 110 m is laid flat.
    - Without the crossing track, the same water is refused. Master refuses both.
- **Same gap:** a drawing from level 0 to -1 with that water on its ground part. `bridge::over` returns "nothing to do" for those levels (`bridge.rs:57`).

**One fix for both:** decide the refusal in `shaped`, on the line it is about to return, whichever way that line was made. Refuse when that line lies low (`geom::low_wet`) over a span that `bridge::water` keeps. A bridge that doesn't fit should still trigger the lift and shorter-ramp retries, but should not refuse by itself. Add one test row for each path above.

## Your other questions

- **Far from water:** no new refusals found. With no water spans, `bridge::over` never fails, and crossovers and merges clear the flag (`wasm/route.rs:701`).
- **Preview against placement:** they agree. Both read the same flag after the same `route_op_placed` call, including when moves are planned. Both faults above show the same answer in each.
- **What a refused drawing leaves behind:** nothing.
    - The placement releases its new ids before any commit, so there are no pieces, levels or undo steps.
    - The preview drops the kept drawing and releases the ids once.
    - In the planned view, the temporary view is undone on an error too (`wasm/move_plan.rs:36-37`).
- **Water at new, raised and tunnel ends:** right in all the callers. `raise_end` now marks the lifted end, and any level off the ground counts.
- **Skipped approaches:** a shorter approach can't hide a longer one. A part is skipped only if it was already entered with at least as much water behind it, and the memory is cleared for each end.
    - One exception: in a loop of track entirely over water, the longer approach may have used the part the shorter one needs, so the walk can count short. It matters only near 30 km, and I would accept it.
- **Is the walk bounded:** in practice, yes.
    - Similar crossovers in a row add roughly the square of their number in steps, not a doubling each.
    - It is not a strict limit: many parallel routes of very different lengths, all over water, could still repeat work. I would accept that too.
- **Cached spans:** safe. They last for one check of one piece, and the network doesn't change during it.
- **Built track on opening:** unchanged. The diff doesn't touch loading or stored ramps, and I found no load step that calls these checks. They run on edits.

The model is still the simplest that works. The fix moves the one refusal rule to the final line and adds no stage.

VERDICT: FIX 2
