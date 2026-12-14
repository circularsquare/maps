# T-6318 landing 3: joining a station that is already built, or across a wider gap

After landing 2. A sketch, not a brief: it needs its own plan, because the price of a half built station isn't settled. About 90 minutes, Gemini Neon, probably its own two landings if the price part grows.
From the code only, 2026-12-14. Paths are under `trainworld/sim/src/track/`.

**What is left after landings 1 and 2**
1. **Built stations** (the main part). A station placed level with a built one, or one with upgrades, is a second station with the same name (`joins_into`). Riders and the map treat the two as one complex, so the difference is in the panel: two entries,
   upgrades bought twice. On the same piece a built station already takes new platforms as blueprint (`FACE_BLUEPRINT`, T-5066). The same could hold for a new stop node: in the built station, all its platforms blueprint until Construct.
   Open: what Construct charges for that node (its base, level and length), and that its upgrades are paid too. `station_base_built`, `station_price_owed` and `blueprint_cost_items` are where that is read.
2. **Facing islands across 5 to 30 m** (`island_stretch`, `facing_island_partner` in wasm/wedge.rs) still need the same family. The test becomes landing 1's, and the shared stretch must be at least the shorter kind's least length
   (20 m with a tram stop, 60 m between trains). `wedge_parts` keeps its family test: it lays both platforms in one click, at one length.
3. **Passing tracks** at a station with several stop nodes are refused (passing.rs, `passing_windows`). Find out why before lifting it: each stop node has its own piece.

**What the player will see.** A station added beside a built one is part of it, paid on Construct. Trams and trains can share an island between tracks up to 34 m apart. Passing tracks can be added at joined stations.

**Biggest risk:** the price. Quote and charge must agree for a station that is part built, which is what went wrong in T-6362's review.
