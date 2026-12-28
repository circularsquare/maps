### Places that infer a mode (ordered by what a player could hit)

1. **[edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L119-L180) — `Network::line_tram`, `Network::line_type`, `Network::run_type`**
   - **Infers / from what:** Infers whether a track line is `Tram`, `Monorail`, `RubberTyred`, `Cabin` (cable car), or `Maglev` from `stops_family(self.line_stops(l))` (the `TrackKind::family` of the track under its stop stations), instead of storing the line's mode on the line (`line_pick` only stores rail picks: `Train`, `HighSpeed`, `Metro`, `Intercity`).
   - **Decides:** Vehicle physics, top speed, dwell/turnaround, `riders_scale`, max cars, fleet/running cost, `holds_track`, `edge_barred`, and what `TrackApi::line_type` / `line_tram` report to the app and demand.
   - **Player impact:** **Hittable today.** Removing all stops from a tram, monorail, rubber-tyred, cable car, or maglev line while editing makes `stops_family(&[]) == 0`, silently turning the line into a regular `Train` until a stop is added back. Converting a stop's track kind (e.g. to tram track) silently flips a rail line's mode while leaving `line_pick` as `Train` (as seen in [rebuild_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/rebuild_tests.rs#L1204) and [tram_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tram_tests.rs#L154)).
   - **Stored mode to read instead:** A stored per-line mode on `Network` / `LineData` (validated against stops' track families on edit rather than derived from them).
   - **Change size:** Large (touches `Network`, `LineData`, save format, `set_line`, `rebuild`, and tests).

2. **[LineInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L568-L578) — `stretchTip`**
   - **Infers / from what:** Infers street-running tram track (`"street"`) vs dedicated tram track (`"tram"`) from the stretch speed limit: `s.limit <= TRACK_SPECS.streetTram.vCapKmh + 0.5` (60.5 km/h).
   - **Decides:** The hover tooltip text on stop-to-stop times explaining what caps a tram stretch's speed.
   - **Player impact:** **Hittable today.** An elevated or underground street-tram stretch (`TrackKind::StreetTram` off-grade) has a 75 km/h cap (`v_cap_on`, [PieceLimit.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/PieceLimit.tsx#L19-L22)), so its hover tooltip mislabels it as dedicated tram track (`"tram"`) instead of street tram track (`"street"`).
   - **Stored mode to read instead:** `TrackKind` already read in `TrackApi::line_stretch_speeds` ([money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L333-L368)), exposed as a distinct `why` code for street tram track.
   - **Change size:** Small (~5 lines in `money.rs` and `LineInspector.tsx`).

3. **[service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/service.rs#L193-L214) — `demand_catches` (setting `Service::st_bus`, read by `Network::bus_only`)**
   - **Infers / from what:** Infers whether a demand station is a bus-only street stop (`st_bus[s]`) from whether every stop there has a bus catch polyline of `>= 2` points (`catch_n[k] >= 2`). Downstream flags/checks copied from `st_bus`: `Network::bus_only`, `walk_reach_m`, `connection_min` ([network.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/network.rs#L159-L174)), [access.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/access.rs#L216), [subzones.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/subzones.rs#L422), [subzones.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/subzones.rs#L581-L629), [trip.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/trip.rs#L559), and [busmerge.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/busmerge.rs#L144-L149).
   - **Decides:** Whether cells walk directly to the stop or only via bus corridor catches and `BUS_SLOTS`, transfer walk reach (150 m vs 300 m), +1 min `CONNECTION_MIN` penalty, and eligibility to merge along bus routes.
   - **Player impact:** **Edge-case hittable.** If a street bus stop ever has `< 2` catch points (e.g. a degenerate/zero-length bus stretch, or a caller sending `LineKind::Bus` without `bus_n`), `demand_catches` marks `rail[s] = true` -> `st_bus[s] = false`, treating that bus stop as a full train station (300 m transfer walk, no +1 min penalty, consuming train walk slots instead of `BUS_SLOTS`, and never merging).
   - **Stored mode to read instead:** A stored per-station kind (`NetIn::st_kind`, distinguishing street bus stop, BRT station, port, rail/tram station) packed from `ClockNode` / `StationInput`.
   - **Change size:** Medium (add `st_kind` to `NetIn`, pack in `demandPack.ts`, read in `service.rs` / `network.rs`).

4. **[rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L1657-L1669) — `TRAIN_VS` `main()`**
   - **Infers / from what:** Decodes 5 modes from the single float `rawCars` (`NetworkBuffers.lineCars[line]`, encoded in [networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L830)): `tram` (`rawCars >= 1.0 && fract(rawCars) > 0.25`), `boat` (`rawCars < 0.0`), `cabin` (`!boat && rawCars < 0.3`), `bus` (`!boat && !cabin && rawCars < 0.99`), else train.
   - **Decides:** Vehicle width (2.4 m tram, 2.5 m bus, 8.0 m boat, 3.0 m train, 3.0 m square cabin), minimum pixel dimensions, zoomed-out cabin culling, hull vs multi-car rendering (`v_boat`, `v_cab`), and inter-car gaps ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L1701-L1709), [L1822-L1825](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L1822-L1825)).
   - **Player impact:** **None today** with current fixed `BUS_CAR` (`0.6, 0.9`), `BOAT_CAR` (`-1.25, -1.75, -4.5`), `CABIN_CAR` (`0.15`), and `TRAM_MARK` (`0.5`). Breaks immediately if a bi-articulated bus reaches ≥ 20 m (drawn as a train), a short railcar is < 20 m (drawn as a bus), a cabin is ≥ 6 m (drawn as a bus and not culled zoomed out), or a non-tram train has fractional car length (drawn as a tram).
   - **Stored mode to read instead:** A `lineKind` channel in the `u_cars` texture (from a `NetworkBuffers.lineKind: Uint8Array` built from `ClockLine`).
   - **Change size:** Small–medium (`networkLines.ts`, `renderer.ts`, `rendererShaders.ts`).

5. **[networkTypes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkTypes.ts#L27-L29) & [L99-L102](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkTypes.ts#L99-L102) — `trainsDrawn`, `carsOf`, `vehicleLengthM`**
   - **Infers / from what:** `trainsDrawn` infers cable car from `0 <= raw < CABIN_BELOW` (`0.3`); `carsOf` infers tram from `raw >= 1` (`Math.floor(raw)` strips `TRAM_MARK = 0.5`) and bus/boat from `raw < 1` / `raw < 0`.
   - **Decides:** Whether vehicles on a line are drawn/picked when zoomed out (`trainsDrawn`), and the rendered car count / length (`carsOf`, `vehicleLengthM`).
   - **Player impact:** **None today**; breaks zoomed-out culling for any ≥ 6 m cabin or < 6 m non-cabin vehicle, and floors any fractional non-tram car count.
   - **Stored mode to read instead:** `NetworkBuffers.lineKind` plus plain vehicle length / car count without sentinel signs or `+0.5`.
   - **Change size:** Small (part of replacing `lineCars` sentinels).

6. **[trainGuard.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L261) — `setNetwork` ([L317](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L317), [L386](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L386), [L403](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L403)), `placeLines` ([L638](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L638)), and `holdAtConflicts` ([L1239](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L1239))**
   - **Infers / from what:** Infers non-rail (buses, boats, and implicitly cable cars) from `lineCars[l] < 1`; infers tram from `(lineCars[l] % 1) === TRAM_MARK` (`0.5`).
   - **Decides:** Whether a line is guarded for shared-track/junction/single-track/bay collisions (`guardedTrack`/`guardedAll`), whether its bounding box is built, and whether it yields to trains at flat rail-tram crossings.
   - **Player impact:** **None today** (cable cars have `holdsTrack: false` anyway, and only trams get `+0.5`). Any future < 20 m railcar would silently lose all collision/single-track guarding; any fractional-length train would falsely yield to other trains at flat crossings.
   - **Stored mode to read instead:** `NetworkBuffers.lineKind`.
   - **Change size:** Tiny (~5 lines once `NetworkBuffers.lineKind` exists).

7. **[trainSound.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainSound.ts#L391) — `updateTrainSound`**
   - **Infers / from what:** Infers non-rail (bus, ferry, cable car) from `(n.lineCars?.[l] ?? 8) < 1`.
   - **Decides:** Whether a line's vehicles are considered for train pass-by/rolling audio.
   - **Player impact:** **None today**; any < 20 m railcar would be silent, and any ≥ 20 m bus would play train sound.
   - **Stored mode to read instead:** `NetworkBuffers.lineKind`.
   - **Change size:** Tiny (1 line once `NetworkBuffers.lineKind` exists).

8. **[mareyShare.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/mareyShare.ts#L40) — `indexOf`**
   - **Infers / from what:** Infers bus/ferry/cable car from `(n.lineCars?.[l] ?? 8) < 1` (`// a bus runs on roads`).
   - **Decides:** Which lines are indexed into the Marey chart's shared-track overlay (`sharedStretches`).
   - **Player impact:** **None today** (buses/ferries have no track edges; cable cars don't share track); any < 20 m rail/tram vehicle would vanish from other lines' Marey charts.
   - **Stored mode to read instead:** `NetworkBuffers.lineKind`.
   - **Change size:** Tiny (1 line once `NetworkBuffers.lineKind` exists).

9. **[renderer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L846-L850) — `Renderer::setNetwork` (`cars` texture fallback)**
   - **Infers / from what:** When `n.lineCapacity` is absent, infers boat size and bus size by float lookup in `BOAT_CAR.indexOf(raw)` and `BUS_CAR.indexOf(raw)` to choose `BOATS[bi].ridersScale` or `BUSES[ui].cars`.
   - **Decides:** Load-bar capacity (`held`) in the train shader.
   - **Player impact:** **None today** in live play (`networkLines.ts:831` always sets `lineCapacity`). In synthetic/logo networks without `lineCapacity`, a cable car (`0.15`) falls through to `Math.max(1, carsOf(0.15)) = 1`, giving it 240-rider train capacity instead of 10.
   - **Stored mode to read instead:** Always provide `lineCapacity` (already computed via `accountCars` from stored mode) and remove the fallback.
   - **Change size:** Tiny (delete fallback, set `lineCapacity` in `logoNetwork.ts` / fixtures).

10. **[demandPack.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandPack.ts#L32-L37) — `lineKind`**
    - **Infers / from what:** Infers `LineKind.Bus` from the presence of the bus-corridor geometry field `l.catches` (`if (l.catches) return LineKind.Bus;`) instead of a stored mode field.
    - **Decides:** `NetIn::kind` sent to the demand engine (bus ride weight 1.1×, bus wait floor, bus crowding curve, `stairs_line`, `LineSlots`, and `lineFareMul` at [demandPack.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandPack.ts#L140)).
    - **Player impact:** **None today** in live play (`clockDemand.ts:558` always attaches `catches` on bus lines, even if empty). Any synthetic/test or future bus line without `catches` (e.g. a station-to-station BRT line without corridor polylines) would be packed as `LineKind::Train`.
    - **Stored mode to read instead:** A stored `kind: LineKind` on `SnapshotLine` / `Service["lines"][number]` set directly from `TrackApi` in `clockDemand.ts`.
    - **Change size:** Small (~15 lines across `protocolDemand.ts`, `clockDemand.ts`, `demandClientCores.ts`, `demandCache.ts`, `demandPack.ts`).

*(Checked `trainworld/pipeline` and `trainworld/checks`: **0** remaining mode inferences from vehicle size, capacity, speed, name, or price; pipeline scripts only classify external OSM/GTFS tags during import, and checks read `is_bus` / `is_ferry` / `st.type` directly.)*

---

### Places where the stored kind exists in two copies that could disagree

1. **Demand ferry list vs `LineKind::Ferry`:** `DemandApi::ferry` ([api.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api.rs#L257), [setup.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/setup.rs#L126)) and `EverydayApi::ferry` ([everyday.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/everyday.rs#L586), [L1618](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/everyday.rs#L1618)) store a separate `Vec<bool>` via `set_ferry`, duplicating `Service::kind` / `Network::line_kind` (`LineKind::Ferry`). Callers ([demandWorkerTools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerTools.ts#L142), [demand_mem.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/demand_mem.rs#L160-L161)) must manually keep them in sync; omitting or mismatching `set_ferry` makes ferry fans and `places` disagree with `line_kind`.
2. **`ClockEdge` / `TrackEdge` `hsr` vs `kind`:** [stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L548) & [L554-L558](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L554-L558) strip `TrackKind::HighSpeed` (`1`) out of `kind` (storing `0`) and keep it in a separate `hsr: boolean`; [trackKinds.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/trackKinds.ts#L14) (`kindOf`) gives `hsr` precedence over `kind`, while callers like [PieceLimit.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/PieceLimit.tsx#L74) inspect both.
3. **`ClockLine` / `LineStats` `tram` vs `type`:** [stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L307-L308) and [clockSnapshot.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSnapshot.ts#L564) copy `tram: type === "tram"` alongside `type`; callers read one or the other inconsistently (`vehicle.ts:13` reads `st.tram`, `vehicle.ts:23` reads `st.type`).
4. **`StationInput` / `ClockNode` `tram` vs `kind` (plus `port`, `brt`/`brtStation`, `bus`):** [clockSnapshot.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSnapshot.ts#L427) writes both `kind` and `tram: isTram(n)` onto `StationInput` alongside `port` and `brt`.
5. **`LineSvc` mode flags vs `Network`:** [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L267-L272) & [L374](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L374) stores `bus: Option<Plan>`, `ferry: bool`, `brt: bool`, and `train: Option<TrainType>` separately from `Network::line_bus` / `line_ferry` / `line_pick`. Crucially, `LineSvc::is_bus()` is `true` for ferries (`self.bus.is_some()`), whereas `Network::is_bus()` is `false` for ferries, forcing callers to remember `&& !ls.ferry` ([boarding.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding.rs#L1079), [boarding/hour.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding/hour.rs#L226), [wasm/service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L1188)).
6. **`SnapshotLine` / `Service["lines"][number]`:** [clockDemand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockDemand.ts#L547-L558) and [demandClientCores.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientCores.ts#L173) carry overlapping `railFare`, `ferry`, `boat`, `brt`, `tram`, `cable`, and `catches` flags instead of one `kind`, which `demandPack.ts` re-packs into `LineKind` while still reading `railFare`/`boat`/`brt` separately.
7. **`Network::line_pick` vs `Network::line_type`:** [net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L1356) stores `line_pick` (saved in `LHS1`/`LTY1`) while `line_type` ([edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L170-L180)) overrides it from `line_ferry` and `stops_family`.

---

### Summary

- **Count:** **10** remaining mode-inference sites (plus **7** duplicated-copy sites).
- **Would one change cover them?** **No** — they cross four separate boundaries, so no single field or function covers all 10:
  - **One field (`NetworkBuffers.lineKind`)** + a texture channel in `u_cars` covers **6 of the 10** (`rendererShaders.ts`, `networkTypes.ts`, `trainGuard.ts`, `trainSound.ts`, `mareyShare.ts`, `renderer.ts`) by retiring the `lineCars` sentinel encoding.
  - The remaining **4** each need their own boundary fix: `kind: LineKind` on `SnapshotLine` (`demandPack.ts`), `NetIn::st_kind` for station kind (`demand_catches` / `st_bus`), a street-tram `why` code from `line_stretch_speeds` (`LineInspector.tsx`), and (the only large one) storing the line's mode on `track::Network` instead of deriving it from `stops_family`.
