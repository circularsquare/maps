VERDICT: simplest
One turning resource per distinct platform set at a station (each picked turn loading its platform and the whole station) is the minimal model that enforces both E30 (1 place per picked platform) and E7 (whole-station pool) without breaking unpicked turns or future middle-station sets.

2. edit time ok
Work stays inside `build_nodes` ([capacity.rs:791-809](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L791-L809)) over the turns already collected per station. Incremental invalidation in `Capacity::update` ([capacity.rs:1907](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L1907)) and [places.rs:61](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity/places.rs#L61) already drops and rebuilds `Tag::Terminus` by node.

3. derived state: none
Sets are built on the fly in `build_nodes` and never stored or saved.

4. visible: as asked
Lines on different picked platforms of a Terminal stop blocking each other; no new control or text. Confirmed in [capacityMarkers.ts:150,236-245](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/capacityMarkers.ts#L150-L245) (`worstFirst` + `BoxGrid`) and [TroubleList.tsx:113-114](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/TroubleList.tsx#L113-L114) that multiple turning rows at one station still draw one worst mark.

4b. limits: ok
No fixed speed/memory stop rule; tests compare against `upgrades::pooled_turn_s`; E7 and E30 stay intact.

5. gaps: four fixes needed before build
- **Double-counted turning delay:** A picked line is `owner: true` on both `{p}` and `{all}` at the same station. When both have delay (e.g., two lines sharing `{p}` plus another line on another platform, or an overloaded `{p}`), `holds_with` ([capacity.rs:2168-2184](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L2168-L2184)) pushes two `Hold`s at the same `u.at`, and `line_delays_at` ([wasm/service.rs:425-451](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L425-L451)) + [LineInspector.tsx:101-102](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L101-L102) sum both delays for one station. Deduplicate turning delay per `(line, run, node)` (take the max across its turning resources at that station) in `holds_with` and `line_delays_at`.
- **`Capacity::turn_limits` self-tie:** The readers table (:63) claims `turn_limits` only takes the tightest, but [capacity.rs:301-315](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L301-L315) compares the two tightest resources `t[0]` and `t[1]` and skips if `t[1].0 - t[0].0 < TURN_LIMIT_MARGIN_TPH`. Two `Terminus` resources at the same `node` can occupy `t[0]` and `t[1]` and falsely suppress a partway-reversal warning; collapse `Terminus` resources by `node` when tracking `two`.
- **Partway halving wording:** Plan :54 says "Partway turns halve." Divide partway turns by the count of partway turns that line makes at that station (matching [capacity.rs:799-802](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L799-L802)), not unconditionally by 2, so a one-way or single-run partway reversal is not halved.
- **Missed test breakage at [crossover_tests.rs:1700](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossover_tests.rs#L1700):** The readers table (:69) says no picks exist except `:442`, but `:1691-1704` has two exact lines (`bn`, `bn2`) pinned to `bay_key` at 3-track station `fb` (1 place vs 2 whole-station places). Both resources will be built, so `position(...)` at `:1700` can return `{all}` and fail `:1704`; update `:1700` alongside `:442`.
- Done command (`agent_cargo.py test --full` + NYC/Sao Paulo diffs at landing), fixture (`w_e_line`), and edit pricing (no edit step added) are ok.

CHECK: PASS WITH FIXES
