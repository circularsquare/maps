# T-7619: changing a station re-lays the track that joins it as one smooth curve

Landing 2 of notes/T-7617-plan.md, split off 12-23 (orchestrator 23) so each task is one landing. The design is there: section 3 (rows marked 2), section 4 "Landing 2", section 6 (tests marked 2, "The rest"). It uses the stored end distance T-7617 adds.

**Anita's answer, 12-24: "lets refuse".** She was told the case (a station widened from 2 tracks to 4, the joining track only 25 m long) and the
count: 1 of 4,284 stations in 11 saves, more where an edit moves the track further (notes/T-7619.md). So a station edit whose joining track has no
room for its new curve is refused, and lays nothing. GOALS.md is hers: name the new reason in the report as a line she can add to T9. R91's and R59's
new wording (notes/T-7617-plan.md, Landing 2) goes to her before the landing.

## What the player will see

Widen or narrow a station, or add or delete a platform, and the track joining it is laid again as one smooth curve. Today the old track is slid sideways. Where there is no room for that curve, the edit is refused and the message says that the track joining the station has no room for its curve. The
plan names the exact string, reusing one the game already has if it fits.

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
