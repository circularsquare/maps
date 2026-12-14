# T-6318 landing 2: platforms of different lengths on one piece of track

After landing 1 (notes/T-6318-plan.md, which has the model). From the code only, 2026-12-14. Gemini Neon, about 60 minutes. Paths are under `trainworld/sim/src/track/`.

**The gap.** On 4 tracks drawn as one piece, a 120 m local station and a 200 m express one can't stand level: the second click within 12% of the first joins its stop node and takes its length
(`anchor_joined`, `join_op`, and `planned_mid` for the ghost). On separately drawn tracks the second click keeps the bar's length.

**Invariant:** a click lays platforms of the length the bar shows, whichever piece they are on.

**Change.** Where the level station on this piece has another length, the new platforms become a second stop node of that station on the same piece, level with it, instead of joining its node. `check_anchor` already lets
stations on different tracks of one piece overlap lengthwise, and a station already holds several stop nodes, so nothing new is stored. The same length joins the node, as now. A built station gets a second
station named alike, as on separate track today, until landing 3.

**Places:** wasm/stations.rs `anchor_joined` (the one rule: same piece, level, same length), `planned_mid`, `beside_level` (it must also look at the clicked piece's own stations), `station_ops_with`; wasm/across.rs `place_planned`
(a click whose every track has a platform stays refused, whatever the lengths) and `station_pick_with` (rows already served by the other node show as held). The worker re-runs the reader search on these before coding.
`anchor_joined` is read at wasm/stations.rs:457, 666, 1204, wasm/across.rs:325, wasm/wedge.rs:548.

**Tests** (scene: one 4 track piece, as `t5034_a_second_pick_on_five_tracks_goes_on_the_tracks_clicked`): outer two at 120 m, then the inner two at 200 m: one station, two lengths, both lines run, no track pushed twice; save and load; lengthen each alone;
delete one; undo; ghost equals placed. Same lengths: one stop node, as on master. `t5067_merge_only_within_twelve_percent_...` may change only in its unequal length case. Any other failure: stop and report.

**What the player will see.** Adding platforms to a planned station with another length in the bar gives those platforms that length. The station panel lists each length on its own, as it does for joined stations.

**Not asked for.** Ask Anita: when you add platforms to a station on the same track, should the new ones take the length set in the bar, or the station's length as today? The bar's is what makes mixed lengths possible,
but a leftover length in the bar would then give an uneven station by accident. I'd go with the bar's, since the ghost shows it.

**Edit time ok. Derived state: none.** Biggest risk: code that expects at most one station per place on a piece (the picture, box drawing, station names over each other at one spot). One screenshot, in the station panel too.

**Files:** wasm/stations.rs#anchor_joined#planned_mid#beside_level#station_ops_with, wasm/across.rs#place_planned#station_pick_with, wasm/station_join_tests.rs, docs/track-rules.md (E15), docs/track-and-service.md, changelog/next.json.

VERDICT: simplest
