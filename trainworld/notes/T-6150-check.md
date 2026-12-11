1.
VERDICT: simplest
One case added to `off_track` (Auto's fan) removes `auto_rank`'s two-port special case ([conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L193-L212)), and broadening T-5121's single-nearest branch in `nearest_pairs` ([conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L1012-L1018)) to `group.len() >= 2` guarantees monotone, degree-1-on-drawn fan pairing while deleting the old opposite-way pairing and `branch_slots`' matching extra slot ([draw.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs#L968-L978)). No extra stage or repair loop.

2. edit time ok
Active ranks and the stored port-pair set are built once per `connector` call per node ([conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L218-L238)). `off_track_pairs` runs only on touched nodes in I6 ([invariants.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/invariants.rs#L428-L440)) and once per old save/clip in `drop_cross_pairs` ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L185), [copy.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/copy.rs#L162)). Expanding `has_auto_off_track_step` to unconverted 2-port nodes runs only once on old-save load ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L175-L193)).

3. derived state: none
Pairs stay stored once in `Network::node_conns`; Auto decides only ends with no id and defers where stored pairs already exist between two different-count 2+ pieces.

4. visible: as asked
Removes undeletable crossover marks where different-count pieces meet (her 12-11 rule) and mends affected old-save lines with free built crossovers or the existing notice. Drawing a 2+ route off a wider A A B B piece now joins each drawn track to one track on its side rather than crossing to an opposite-way track (flagged as an ack in the plan).

4b. limits: ok
No fixed speed or memory stop rules. Removing `nearest_pairs`' opposite-way pairing and `branch_slots`' opposite-way clearance slot explicitly names what it held up (T-4913) and records the reversal in `DECISIONS.md`.

5. gaps:
- **Refused command (t6146 diff unverified):** `git -C .tw-trees/t6146 diff master` was refused by the tool permission deny rule (`Permission denied for unsandboxed(git -C .tw-trees/t6146 diff master)`). Per `CLAUDE.md`, I did not work around it or read `.tw-trees/t6146` files, so overlap with tree `t6146` and whether its `keep_on_track` leaves different-count 2+ pairs alone could not be verified here (re-check once allowed or after T-6146 lands).
- **Readers table minor slip:** In [conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L760-L801), `:760` is `joined_ends` (not `has_track_partner`, which is at `:785`; `track_partner_inner` is at `:801`). `joined_ends` reads `connector(..., true)` and benefits from the fan rule; no breakage. All other readers of `auto_rank`, `off_track_pairs`, `drop_cross_pairs`, `nearest_pairs`, and `TRACK_FOR_TRACK_LEVEL` match master ([net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L1446) doc comment also names the save-level constant).
- **Builder note on `explicit == false`:** On master ([conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L220)), `pairs` is empty when `!explicit`, but both `way_conns` ([oneway.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneway.rs#L361)) and `convert_node` ([conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L337)) call `connector(..., false)`. Ensure the stored port-pair set for Auto deferral reads `self.conns_at(n)` unconditionally, not gated on `explicit`.
- Done command, fixtures, and pricing/charging (no new post-edit charge; load mend is free and built) are complete.

CHECK: PASS WITH FIXES
