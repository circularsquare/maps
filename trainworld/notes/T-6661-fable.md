**T-6661 design review** (read from the code on master; nothing run)

1. **Model: PASS.** Following a platform track by track, with nothing new stored, is the simplest model. Storing the cover or re-cutting track would need repair after every edit. The price claim holds: every station field is equal within the rail pair and within the tram pair (`params.rs:438-505`, `cost.rs:625`).

2. **Spacing (L1): FAIL.** The spacing comparison at `net/stations.rs:1641` is the only guard on platform room across a spacing change.
   - The spread measures the gap between tracks once, at the station's middle, from the home piece's base offsets (`net/spread.rs:438`, `:552`; `spread/lanes.rs:50-55`).
   - An island clicked on the wide side of a wide|narrow joint gets no push, so at the narrow end the platform lies over the rails. The plan describes this only as "wider at one end".
   - This is a reader of the stored piece that the plan's own invariant missed. Fix inside the model, in L1: take each gap's shortfall at its narrowest point along the platform (`lane_corridor` already lists the pieces).
   - Add to the L1 test: an island each side of a wide|narrow joint keeps pitch plus platform strip along the whole cover.

3. **Count (L3): on the edge, PASS if the equivalence test holds.** Which tracks belong to the station still comes from the home piece (`spread.rs:440`, and R92 says so).
   - The same platform has 3 lanes clicked on the wide side and 2 on the narrow side. Verdicts match only because two different paths both refuse (`spread.rs:1266-1268`, and `spread_clear`). The plan should say so.
   - On the wide side, a station taking the track that ends is refused as "would run past the end of the track", with no end station offered (`stations.rs:62` wants a one-port node). The plan should state this.

4. **Naming (L1): FAIL, small.** A platform track that merges into a track another track also joins has no mutual partner (`conns.rs:1447`) and one move. The plan's rule names it End, so the player reads "run past the end of the track" at a merge. It should be Junction whenever the track has any move there.

5. **L2: FAIL on scope.** The walk replacing the join is right. Dropping the two-track condition (`wasm/stations.rs:968`) turns every station clicked on a single track's end from a node station into an anchor. That is the most common beginner station and is T-6485's subject. Take it out of L2, or give it its own plan and a line in What the player will see.

6. **Order: PASS with one gap.** 9a1, L1, L2, T-6610, L3, T-6492 is right. Missing: T-6702 (9b) moves port-count reads to one accessor, including ones L1 adds and L2 deletes (T-6564 plan `:158`, `:162`). Say which goes first. T-6492 rewriting L1's one-peer-piece test is acceptable, since L1 is small.

7. **Rules: PASS.** Removing R41 and rewording R42 as the list are sound (29 words; 107 to 106 is a real removal). Until T-6492, "junction" in R42 still covers a double parting into two singles, which the page's glossary calls carrying on. R97 still stops at "kind" and "count", against the invariant.

8. **Missing from What the player will see:**
   - Add a track stops at the type change partway along the platform (`addtrack.rs:358-363`), so new tracks end under it.
   - The station box may not follow the far tracks across a spacing change (listed under Left only).
   - The wide-side "end of the track" refusal from point 3.
   - Allowing regular|high-speed platforms reverses her 12-14 "leave trains as are".

VERDICT: rethink: L1 must make the spread measure platform room along the whole platform before the spacing check goes, and the single-track end change moves out of L2.
