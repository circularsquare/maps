# T-7619: changing a station re-lays the track that joins it as one smooth curve

Landing 2 of notes/T-7617-plan.md, split off 12-23 (orchestrator 23) so each task is one landing. The design is there: section 3 (rows marked 2), section 4 "Landing 2", section 6 (tests marked 2, "The rest"). It uses the stored end distance T-7617 adds.

**Waits for Anita.** A station edit whose joining track has no room for its new curve would be refused. GOALS.md T9 lists the only reasons to refuse a station, and this isn't one; T1 is touched too, since the joining track's whole first curve moves. Ask her with the count T-7617's last step makes from her held saves. Before launch, run the plan check on this file with her answer in it.

## What the player will see

Widen or narrow a station, or add or delete a platform, and the track joining it is laid again as one smooth curve. Today the old track is slid sideways. Where there is no room for that curve, the edit is refused (her call).

## Production files

- trainworld/sim/src/track/net/relay.rs (new)
- trainworld/sim/src/track/ends.rs#end_eases
- trainworld/sim/src/track/lateral.rs#ramp_lens
- trainworld/sim/src/track/net/spread/way.rs#covered_shift_ends
- trainworld/sim/src/track/world/ops.rs
- trainworld/sim/src/track/world/reroute.rs
- trainworld/sim/src/track/wasm/edits.rs#moved_by_inner
- trainworld/sim/src/track/wasm/stations.rs
- trainworld/sim/src/track/wasm/links.rs
- trainworld/sim/src/track/wasm/mend.rs
- trainworld/sim/src/track/wasm/rebuild.rs
- trainworld/sim/src/bin/edit_fuzz.rs
- trainworld/docs/track-rules.md
- trainworld/docs/track-and-service.md
