### Simplicity check
Yes — this is the simplest model that works. Track upkeep is one number (`upkeep: 0.2` on `CABLE_TRACK` in [params.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs), generated into [trackSpecs.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/trackSpecs.ts)), and station upkeep is one `StationRate::Cable` case in Rust ([money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L649-L660)) paired with one `s.kind === TRACK_SPECS.cable.id` check in the app ([regionRules.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/regionRules.ts#L180-L190)). Reusing `upkeep_rates().port` / `m.upkeepPort` avoids adding a new `money_params()` wire field (with the minor coupling that changing `UPKEEP_PORT` later would also change cable car station upkeep). No derived fixups or extra stages.

---

### Checklist

1. **Figures, units, and single source:**
   - **Track:** `CABLE_TRACK` has `lowest_level: Lv::of(1)`, `upkeep: 0.2`, `upkeep_cut: 0.0` in `sim/src/track/params.rs` (generated into `app/src/game/trackSpecs.ts` and verified by [app_tables.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/app_tables.rs#L74)). At every legal level (+1..+5), `track_upkeep_km` ([cost.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/cost.rs#L612-L621)) and `upkeepRateAt` ([regionRules.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/regionRules.ts#L167-L171)) return `UPKEEP_VIADUCT_KM` (`500` real US$), so both `cost::track_upkeep` and `edgeUpkeepAt` compute `500 * 0.2 * ECONOMY (100) = $10,000/km/day` (times `upkeepScale`, e.g. 1.35 in NY). `TRAIN_TYPES.cabin.wearTrainKm` is `0`, so cabins add no track wear.
   - **Station:** `StationRate::Cable` in [money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L649-L660) reads `upkeep_rates().port` (`20.0 * 100 = $2,000/day`, no one-platform discount); [regionRules.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/regionRules.ts#L183-L188) reads `m.upkeepPort` (sent from the same `upkeep_rates().port` via `money_params()` in [money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L69)). Riders use `upkeep_rates().rider` (`0.10 * 100 = $10`) via `m.upkeepRider` in [moneyRules.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/moneyRules.ts#L85-L106).

2. **Consistency across UI, clock, refunds/prices, and saved games:**
   - **Line panel / Lines tab / Profit overlay / Edit note:** all use `upkeepToday` ([today.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/today.ts#L230)) or `edgeUpkeepHere` + `nodeUpkeepHere` + `useByStop` ([stretchMoney.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/stretchMoney.ts#L220-L282)). Consistent.
   - **Track bar / level hovers / Track inspector / Blueprint total:** `upkeepMult` ([trackPrice.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/trackPrice.ts#L33-L46)) shows `0.3x upkeep` at +1..+5; `trackUpkeepLines` and `lineUpkeepLines` show `$10k/km` with no wear line; Blueprint total uses `edgeUpkeepHere` + `nodeUpkeepHere` and `stationUpkeepLine` shows `$2k/day, $10/rider` (minor note: if a blueprint has both a train station and a cable station above ground, both lines are labelled `"Station:"` without distinguishing them).
   - **Station panel:** the displayed upkeep figure (`nodeUpkeepHere(m, s) + stationUse(...)` in [StationInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/StationInspector.tsx#L530)) is right (`$2k * scale` + riders), **but its hover (`upkeepRule`) still shows the train station's `$10k` / `$40k underground` text** — see Finding 1 below.
   - **Money page & day's charge:** `upkeepPerDay()` ([clockMoney.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMoney.ts#L227)) multiplies `api.upkeep()[0]` by `cs.upkeepFactor` from `upkeepSharesFor` ([regionRules.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/regionRules.ts#L201-L223)), which matches the sim on world prices, and adds `useByStop` rider upkeep.
   - **Refunds / build prices:** neither uses upkeep (station upgrades go the other direction: build price -> `UPKEEP_SHARE` upkeep).
   - **Saved game opened again:** `node_kind` ([edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L100-L109)) derives kind from the station's anchor piece or incident edges, `nodeOwnOf` ([stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L583)) passes `kind` (`7 >= 2`) to `ClockNode`, `stationOf` ([clockSnapshot.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSnapshot.ts#L441)) copies it to `StationInput.kind`, and `clockMain.ts:897` runs `upkeepAtLoad()`. Consistent.

3. **No other mode's upkeep changes:** Confirmed. Only `CABLE_TRACK` (`upkeep: 0.2`, `station_rate: StationRate::Cable`), `StationRate::Cable`, and `s.kind === TRACK_SPECS.cable.id` changed; `trainForMode` in `lineUpkeepLines` maps every other rail/tram/monorail/rubberTyred/maglev/hsr mode to the same `TrainType` as before.

4. **$10 a rider — boarding vs. alighting:**
   - Both a boarding and an alighting are **each** charged `$10 * upkeepScale`: [moneyRules.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/moneyRules.ts#L105) computes `(at(board, p, k) + at(alight, p, k)) * each` per stop (falling back to `alight = board` when a cached result has no alightings).
   - That is **identical** to how master counts riders for a train station (and ports, tram stops, and bus stations — all go through the same `useByStop` loop, with train stations and ports also using `m.upkeepRider = 0.10`, i.e. `$10` per boarding and `$10` per alighting).

5. **Overcomplication:** None found beyond what is noted in the simplicity check above.

---

### Findings

1. **[StationInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/StationInspector.tsx#L482-L488) (`upkeepRule`)**
   - **What a player sees:** On a built cable car station's panel, the Upkeep row shows `$2k / day` (e.g. `$2.7k / day` in New York, plus rider use), but hovering over it says: *"Stations cost $10k per day and $10 each time a rider boards or disembarks. Underground stations cost $40k per day."* because `s.brt`, `s.port`, and `s.tram` are all falsy for a cable station and `upkeepRule` falls through to `stationInspector.stationUpkeepRiders`.
   - **Smallest fix:** In `upkeepRule`, handle `s.kind === TRACK_SPECS.cable.id` using `day(m.upkeepPort)` and `rider(m.upkeepRider)` (either reusing `trackInspector.upkeepStationRiders` if keeping zero new i18n keys, or adding a `stationInspector.cableUpkeepRiders` string matching `portUpkeepRiders` / `tramUpkeepRiders` / `brtUpkeepRiders`).

VERDICT: FIX (1)
