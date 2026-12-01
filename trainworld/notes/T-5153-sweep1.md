# T-5153 Stage 1 Playtest Sweep (Gemini — `playtest-sweep-g1`)

Exploratory player-path sweep on `nyc` (normal mode, paused, `:6178`) using `checks/play.mjs` (`act`, `see`, `state`, `shot`), exercising 8 unusual real-world track setups. No `app/` or `sim/` code was edited. Screenshots live in `artifacts/trainworld/t5153-s*.png`.

## Summary of Findings (Prioritized)

| # | Category | Area | Finding | Screenshot(s) |
|---|---|---|---|---|
| 1 | **Bug / Page Error** | 4-track + Exact stops | `T-4214 check: the patched rows differ from the state's: line 1's paths` (and `line 0's paths; line 1's paths`) thrown when toggling Exact stops or constructing a crossover on a 4-track corridor with lines. | `t5153-s2-04-exact-waypoint.png`, `t5153-s2-06-4track-xover-open.png` |
| 2 | **Impossibility** | 4-track local stations | Impossible to build outer side platforms (`gap 3:0` / `3:4`) on a 4-track station: `Side platforms` template places two *inner* platforms (`3:1`, `3:3`), outer gaps have `hasPlatform: false`, and dragging a platform to `3:0` is a silent no-op. | `t5153-s2-02-4track-mid-side.png`, `t5153-s2-05-4track-outer-drag.png` |
| 3 | **Bug / Impossibility** | 3-track bundles | Default 3-track layout is `[Two-way, Westbound, Eastbound]` (two-way on the *outer* track, not center), AND clicking `Run trains one way` on `slot 0` (outer Two-way) does nothing — impossible to convert a 3-track bundle to `[Westbound, Two-way, Eastbound]`. | `t5153-s5-03-3track-mid-station.png`, `t5153-s5-07-3track-mixed-bar.png` |
| 4 | **Visual Mismatch** | 3-track stations | On a 3-track `Side platforms` station (`60th St`), the map draws Track 0 bypassing *outside* the station box, while the Platform Picture draws a solid platform in `3:1` directly between Track 0 and Track 1. | `t5153-s5-03-3track-mid-station.png` |
| 5 | **Bug / Friction** | Curved crossovers | Drawing a single-track crossover (`slot 0 -> slot 1`) on a tight curve at zoom 16.5 silently snapped both ends to `slot 1` (`offsets: [2, 2, 2]`), laying a duplicate overlapping single track directly on top of the existing rail for `$32.7M`. | `t5153-s4-03-curved-built.png` |
| 6 | **Bug / Visual** | Crossovers & stations | Drawing a single-track crossover whose start point falls inside a built 4-track station's footprint (`65th Street`) was accepted instead of refused, creating an overlapping 5th track inside the station (`offsets: [-6,-6,-6]`). | `t5153-s2-06-4track-xover-open.png` |
| 7 | **UI Text Bug** | Station refusal tag | Two station refusal reasons concatenate with no punctuation: `No room to spread out tracks here There is already a station here.` (both in hover tag and `#tool-notes`). | `t5153-s2-03-west-express-station.png` |
| 8 | **UI Text Bug** | Selection bar tooltip | `Remove` button tooltip in `.blueprint-bar` contains a stray backspace character `\b` (`\x08`): `Remove the selection (Delete)\n\bShift+click to skip confirmation`. | (observed in `see.blueprintBar()`) |
| 9 | **Friction** | Flying junctions | Rejoining two single-track flyover legs into a double-track branch end node has no clear per-slot target or direction-match preview; clicking near the endpoint snaps to the node with a tiny pixel offset, easily crossing tracks into a pretzel/teardrop loop. | `t5153-s1-01-flying-built.png`, `t5153-s1-01b-flying-rejoin.png`, `t5153-s1-01c-flying-line.png` |
| 10 | **Friction** | Silent knocks / feedback | Several rejections give no reason in `#tool-notes`: (a) unreachable stop in `newLine` stays on `"Now click the next station."`, (b) rejected rail waypoint click bonks (`knock`) with no message and `#tool-notes` doesn't even mention waypoints when armed, (c) refused crossover ghost (`ok: false`, `knock`) stays on `"Placing track"`. | `t5153-s1-01c-flying-line.png`, `t5153-s2-01-4track-xover.png`, `t5153-s2-04-exact-waypoint.png` |
| 11 | **Friction / UX** | 4-track station templates | On a 4-track trunk, `Island platform` template places only 1 center island (`2:2`), leaving outer tracks unserved; default 4-track directions are `W, E, W, E` rather than `W, W, E, E` (cross-platform same-direction express/local transfer). | `t5153-s2-03-4track-west-island.png` |
| 12 | **Friction / UX** | Platform edit apply | Dragging a station platform to the opposite side creates a pending edit that requires clicking `Construct station` in the station inspector while the Build tab shows `Blueprint $0` and `Construct blueprints` disabled; the map still shows the old south box until confirmed. | `t5153-s6-02-oneway-platform-dragged.png` |
| 13 | **Friction / UX** | Standalone tram ghost | When clicking off-track with the Station tool (e.g. after a failed track segment), it enters standalone placement (`Click to set the station's direction`) and leaves a floating vertical station ghost on screen even after `Construct blueprints`. | `t5153-s7-02-tram-transitions-built.png` |

---

## Detailed Scenario Reports & Reproduction Steps

### Scenario 1: Flying Junction (Grade-Separated Branch)
**Setup**: Queens ground-level (`level: 0`) double-track trunk `[-73.915, 40.760]` -> `[-73.885, 40.760]`; north single-track branch from `slot 0` (`frac 0.35`) to `[-73.893, 40.766]`; south flyover single-track from `slot 1` (`frac 0.30`) -> `[-73.902, 40.7585]` (level 0) -> `[-73.8975, 40.7620]` (level +1, crossing over main) -> rejoin double-track branch `[-73.890, 40.7675]` -> `[-73.884, 40.7705]`.
- **What worked well**: Single-track branches off a double track automatically inherited right-hand one-way directions (`way: 2` north, `way: 1` south), and the level `+1` flyover drew clean teal ramp arrows over the ground-level main line (`t5153-s1-01-flying-built.png`).
- **Friction (#9)**: Merging two single-track flyover legs back into a 2-track corridor is clunky.
  1. Aiming `fly3` near the end of `branchNorth` with `Snap beside track` ON snapped head-on to `branchNorth`'s end node (`node 4`) instead of running beside it.
  2. Drawing a double-track branch first and connecting `conn0`/`conn1` to its start node (`node 8`) snapped both to `node 8` with sub-2px slot separation at zoom 14.3, crossing the legs over each other and creating a teardrop loop (`t5153-s1-01b-flying-rejoin.png`).
- **Friction (#10a)**: Creating `Flyover Express` from `46th St` to `Bowery Bay Blvd` failed to add stop 2 with **zero error text** — `#tool-notes` remained `"Now click the next station."` (`t5153-s1-01c-flying-line.png`).

### Scenario 2 & 8: 4-Track Express-Local Corridor, Passing Stops, Crossovers, Exact Stops & Waypoints
**Setup**: Underground (`level: -1`) 4-track trunk `[-73.915, 40.750]` -> `[-73.880, 40.750]`. Three stations: `52nd St` (`island`, `-73.912`), `65th Street` (`side`, `-73.8975`), `83rd St` (`island`, `-73.883`). Lines: `Local 7` (`52nd -> 65th -> 83rd`), `Express 7X` (`52nd -> 83rd`).
- **Bug / Page Error (#1)**:
  - Repro: Create `Local 7` and `Express 7X` on the 4-track trunk, open `Express 7X`, enter `Edit stops`, toggle `Use exact stops` ON.
  - Observed: Page error `T-4214 check: the patched rows differ from the state's: line 1's paths`.
  - Constructing a crossover afterward triggered it on both lines: `T-4214 check: the patched rows differ from the state's: line 0's paths; line 1's paths`.
- **Impossibility (#2 — Outer side platforms on 4-track station)**:
  - Repro: Place a `Side platforms` station on a 4-track trunk (`65th Street`), select it, inspect `.platform-picture`, and drag slot 1 (`3:1`) to outer gap `3:0`.
  - Observed: `Side platforms` placed two *internal* platforms (`3:1` and `3:3`), outer gaps `3:0` and `3:4` have `hasPlatform: false`, and dragging to `3:0` is a silent no-op (`t5153-s2-02-4track-mid-side.png`, `t5153-s2-05-4track-outer-drag.png`). You cannot build a classic 4-track local station with two outer side platforms and two center express passing tracks.
- **Friction (#11 — 4-track island template & default track directions)**:
  - `Island platform` on 4 tracks (`52nd St`) places only 1 center island (`2:2`), leaving outer tracks 0 and 3 unserved (`t5153-s2-03-4track-west-island.png`). Default 4-track directions are `[W, E, W, E]` rather than `[W, W, E, E]`.
- **Bug (#6 — Crossover accepted inside built station footprint)**:
  - Repro: Start a single-track crossover at `edge 1, slot 0, frac 0.35` (`[-73.89766, 40.74994]`, inside `65th Street` station) -> `frac 0.55` (`[-73.89474, 40.75001]`).
  - Observed: Accepted (`Blueprint added: 0.25 km, $22.7M`), adding a 5th overlapping track (`offsets: [-6,-6,-6]`) through the station (`t5153-s2-06-4track-xover-open.png`).
- **UI Text Bug (#7)**:
  - Hovering/clicking to place an overlapping station on a 4-track corridor showed: `No room to spread out tracks here There is already a station here.` (missing separator between the two sentences; `t5153-s2-03-west-express-station.png`).
- **Friction (#10b, #10c — Silent knocks on crossover & waypoint)**:
  - Rejected crossover (`ghost.ok: false`, `knock`) left `#tool-notes` saying only `"Placing track"` (`t5153-s2-01-4track-xover.png`).
  - Arming `Add a waypoint after 52nd St` in `Use exact stops` mode kept `#tool-notes` on `"Click a circle to add or remove a stop. Right click one to loop back there. Press Enter when done."` (no waypoint instruction), and a rejected click produced a silent `knock` (`t5153-s2-04-exact-waypoint.png`, `t5153-s2-08-waypoint-open.png`).

### Scenario 3: Scissor Terminus
**Setup**: Ground-level 2-track corridor `[-73.920, 40.760]` -> `[-73.900, 40.760]`, `Steinway St` (west) and `Brooklyn-Queens Expy W` (east, `Terminal` upgrade enabled), X-shaped scissor crossover (`ramp: false`) at `frac 0.42 <-> 0.58` (~270 m).
- **What worked well**: Both diagonals (`offsets: [0, -2, 2]` and `[0, 2, -2]`) snapped cleanly to the exact same pair of nodes (`a: 4, b: 5`) and rendered a crisp real-world scissor diamond (`t5153-s3-01-scissor-blueprint.png`, `t5153-s3-02-scissor-built.png`). `Terminal` upgrade built cleanly (`$37.5M`, turning capacity 15 -> 30 tph).

### Scenario 4: Tight Curved Crossovers
**Setup**: Ground-level 2-track curve `[-73.920, 40.745]` -> `[-73.910, 40.745]` -> `[-73.903, 40.751]`.
- **What worked well**: Tight 121 m curved crossover (`frac 0.30 -> 0.42`) placed cleanly with `offsets: [0, -2, 2]` (`t5153-s4-01-curved-tight.png`).
- **Bug / Friction (#5 — Redundant overlapping track on curved crossover)**:
  - Repro: On the sharper curve (`edge 6`), at zoom 16.5, click `slot 0` (`frac 0.50`, `[-73.90340, 40.74840]`) -> `slot 1` (`frac 0.80`, `[-73.90299, 40.74994]`) with `tracks: 1, ramp: false`.
  - Observed: Both clicks snapped to `slot 1` (`offsets: [2, 2, 2], way: 2, oneWay: 2`), laying a duplicate single track right on top of the existing right-hand rail for `$32.7M` (`t5153-s4-03-curved-built.png`). The game should refuse or warn against laying a redundant single track directly on top of an existing rail in the same bundle.

### Scenario 5: Mixed-Way 3-Track Bundles
**Setup**: 3-track bundle (`tracks: 3`, tested both elevated `level: +1` in Queens and ground `level: 0` in LIC).
- **Bug / Impossibility (#3)**:
  - Default 3-track bundle directions are `slot 0: Two way track`, `slot 1: Westbound track`, `slot 2: Eastbound track` (the two-way track is on the *outside*, not the center).
  - Selecting the 3-track blueprint (`Select -> Blueprints or track`), clicking `slot 0` in `TrackPicture`, and clicking `Run trains one way` does **nothing** (`pressed["Run trains one way"]` stays `false`, `slot 0` remains `"Two way track"`). By contrast, toggling `slot 1` from Westbound to Two-way *did* work (`t5153-s5-07-3track-mixed-bar.png`). Thus a player cannot configure the standard real-world `[Westbound, Two-way, Eastbound]` 3-track express-local corridor.
- **Visual Mismatch (#4)**:
  - Placing a `Side platforms` station (`60th St`) on the 3-track elevated bundle draws Track 0 curving *outside* the station box on the map (bypassing), while the Platform Picture draws a solid platform in `3:1` between Track 0 and Track 1 (`t5153-s5-03-3track-mid-station.png`).
- **UI Text Bug (#8)**:
  - In `.blueprint-bar`, the `Remove` button tooltip contains a stray `\b` control character before `"Shift+click to skip confirmation"`.

### Scenario 6: Asymmetrical One-Way Stations
**Setup**: Single-track loop `[-73.916, 40.742] -> [-73.902, 40.742] -> [-73.902, 40.735] -> [-73.916, 40.735] -> close`. North station `56th St` (`single` template), south station `58th Pl` (`side` template).
- **What worked well**:
  - Placing `Side platforms` on a single-track line (`58th Pl`) automatically flared the single track into a clean 2-track passing-loop station (`t5153-s6-03-oneway-side-on-single.png`).
  - Dragging `56th St`'s single platform from south (`9:1`) to north (`9:0`) in `.platform-picture` worked (`t5153-s6-02-oneway-platform-dragged.png`).
  - `One-Way Loop` line routed cleanly between both stations (`t5153-s6-04-oneway-loop-line.png`).
- **Friction (#12)**:
  - After dragging `56th St`'s platform, the pending change only has a `Construct station` button inside the station panel; the Build tab shows `Blueprint $0` with `Construct blueprints` disabled, and the map retains the old south station box until `Construct station` is clicked (`t5153-s6-02-oneway-platform-dragged.png`).

### Scenario 7: Tram Street / Off-Street Transitions
**Setup**: Midtown Manhattan 42nd St: double-track tram with `Snap to streets: true` (`[-73.988, 40.7568]` -> `[-73.978, 40.7526]`), transitioning to off-street (`Snap to streets: false`, -> `[-73.973, 40.7505]`), transitioning to underground portal (`level: -1`, -> `[-73.969, 40.749]`), plus a single-track street-snapped loop branching off the west end.
- **What worked well**:
  - Street-running double track -> off-street double track connected cleanly at node 1 (`kind: 2` -> `kind: 3`) and routed a tram line across the transition (`t5153-s7-01-tram-transitions-blueprint.png`, `t5153-s7-03-tram-line.png`).
  - Single-track street-snapped tram loop branched cleanly off the double-track street tram with automatic one-way arrow (`t5153-s7-01-tram-transitions-blueprint.png`).
  - Off-street ground -> `level: -1` underground tram portal previewed cleanly with ramp arrow (`0.38 km, cost 0.56x, $15.7M, 0 -> -1, 75 km/h`; `t5153-s7-04-tram-tunnel-hover.png`).
- **Friction (#13)**:
  - Clicking off-track with the Station tool entered standalone station mode (`Click to set the station's direction`) and left a floating vertical blue station ghost on screen even after `Construct blueprints` (`t5153-s7-02-tram-transitions-built.png`).
