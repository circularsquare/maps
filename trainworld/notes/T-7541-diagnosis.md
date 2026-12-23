### 1. Which code writes the node in the quick reply, and why `upgradeUpkeep` is missing

- **Read:**
  - `TrackApi::link_stations` ([links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L15-L38)) calls `self.note_model_change(kept::ModelChange::Extras)` (line 32). That sets `self.kept.extras = true` ([kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L547)) and does **not** add either station to `self.touched.nodes`.
  - On `kept_now()`, `Kept::extras` ([kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L1225-L1288)) adds half the constructed passage's price to each end station's upgrade upkeep, updates `self.up_of` / `self.up`, and pushes those station IDs onto `self.flag_nodes` (line 1282). Complex/group recalculation also pushes affected stations onto `self.flag_nodes`.
  - The quick reply is built by `mapPatch` ([clockPatch.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPatch.ts#L53-L107)) → `StateRows.touchedRows` → `StateRows.touchedNodes` ([stateRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRows.ts#L755-L769)). Because `nodeIds` comes from `api.peek_touched()` ([clockPatch.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPatch.ts#L28-L34)), node 730 is **not** in `nodeIds`, so `touchedNodes` does not run `nodeRow` on it.
  - Instead, `StateRows.patchNames` ([stateRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRows.ts#L775-L810)) picks up node 730 from `a.peek_flag_nodes()` / `this.flagsOwed.nodes` into `others` (lines 776–778) and calls `nodeSetsOf(a, Uint32Array.from(others))` (line 781). `nodeSetsOf` calls `a.node_flags_of` ([stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L648-L669), [touched.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/touched.rs#L325-L329)), which **does** return the updated `upUpkeep` in `sets.upUpkeep`.
  - `patchNames` then **discards every field in `sets` except `complex` and `dots`**, copying the stale cached row `this.nodeRows.get(id)!`:
    ```ts
    for (const id of others) {
      const { complex, dots, ...r } = this.nodeRows.get(id)!;
      now.set(id, { ...r, ...groupFields(sets!, id) });
    }
    ```
    ([stateRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRows.ts#L782-L785)). Because `complex`/`dots` (or `name`/`hub`) changed, lines 802–808 push that stale row into `patch.nodes`.
  - In the full state that follows, `StateRows.nodes` ([stateRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRows.ts#L532-L543)) drains `take_flag_changes()`, patches `this.nSets` with `a.node_flags_of`, adds every flagged ID to `sc.nodes`, and builds the row via `nodeRead` → `nodeRow` ([stateRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRows.ts#L602-L615), [stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L589-L597)), which includes `upgradeUpkeep`.

- **Left out, 0, or meant to differ?**
  - **Left out (property omitted, not `0`)** (read + inferred): `nodeRow` omits the key when zero (`...(upgradeUpkeep ? { upgradeUpkeep } : {})`, [stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L595)). Because `patchNames` spreads the stale `this.nodeRows.get(730)` from the previous full read, `upgradeUpkeep` is absent on the patched node (*inferred:* either because Kings Hwy had 0 paid `upgradeUpkeep` before the new link—e.g. only passing tracks or blueprint upgrades—or because an earlier `upgrade` edit's `state()` was dropped part way in [t4153-net.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t4153-net.mjs#L932) between `begin()`'s `take_touched()` and `nodes()`, leaving 730 in `flagsOwed.nodes`).
  - **Not meant to differ** (read): both `checkPatch` ([t4153-net.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t4153-net.mjs#L443-L462)) and dev-mode `checkPatched` ([clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L832-L877)) enforce the invariant ([clockPatch.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPatch.ts#L1-L2), [stateRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRows.ts#L728-L731)) that every node row in `MapPatch.nodes` matches the `ClockNode` produced by the next full state.

---

### 2. Which commit since 12-19 changed it

- **Read:** Commit **`f3f377265`** (`f3f377265940b016231fbbe64ceb5dd1089d672b`, 2026-12-21, *"Station complexes are worked out only in the simulation, and the app's copy is gone."*).
- Before `f3f377265`, `ClockNode` had no `complex`/`dots` fields and `patchNames` did not read `peek_flag_nodes()`; it only emitted untouched stations whose folded `name`/`hub` changed. `f3f377265` added `complex`/`dots` to `ClockNode` and rewrote `patchNames` ([stateRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRows.ts#L775-L810)) to pull `others` from `a.peek_flag_nodes()` / `this.flagsOwed.nodes`, patch only `groupFields(sets!, id)` onto `this.nodeRows.get(id)!`, and emit them whenever `complex` or `dots` changed (line 804).

---

### 3. What a player would see, and for how long

- **Field trace (read):**
  - `ClockNode.upgradeUpkeep` → `StationInput.upgradeUpkeep` in `stationOf` ([clockSnapshot.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSnapshot.ts#L434-L442), line 440).
  - Read by:
    - `StationInspector.tsx` ([StationInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/StationInspector.tsx#L523-L524)): the station panel's **Upkeep** row (`nodeUpkeepOf(m, s)`) and its hover tooltip (`stationInspector.upgradesUpkeep`).
    - `nodeUpkeepOf` ([regionRules.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/regionRules.ts#L179-L180)), also called by `Blueprint.tsx` ([Blueprint.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Blueprint.tsx#L165)), `upkeepSharesFor` ([regionRules.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/regionRules.ts#L193)), and `stretchMoney.ts` ([stretchMoney.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/stretchMoney.ts#L255)).
- **Player impact and duration (read + inferred):**
  - **Nothing visible to the player.** All of those UI panels and money figures read the published `world.value`, which is **not** updated by `MapPatch`—it waits for the full `ClockState` ([clickMap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/clickMap.ts#L6-L7)).
  - `MapPatch.nodes` only feeds `clickWorld()` ([clickMap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/clickMap.ts#L40-L70)), which is read only by map tools (`trackDraw`, `stationTool`, `lineTool`, `toolDelete`, `blueprintPick`, `remove`, etc.) and `chargeShares` ([clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L1333-L1348))—none of which read `upgradeUpkeep` (*inferred* for `chargeShares`, which allocates construction charges rather than daily upkeep).
  - Even inside `clickWorld()`, the stale row only exists for the window between the `applied` reply and the full `state` message (typically tens to hundreds of milliseconds). In dev with `?patch=check`, `checkPatched` ([clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L875)) logs a console error.

---

### 4. Smallest fix with one place writing a node's fields, and verification

- **Simplicity check:** `nodeRow` ([stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L588-L597)) is already documented as *"the one place a row is made"*. The fault exists only because `patchNames` ([stateRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRows.ts#L781-L785)) became a second place hand-patching `ClockNode` fields onto `this.nodeRows.get(id)!` for flagged-but-untouched nodes instead of running them through `nodeRow`.
- **Smallest fix:**
  1. **`trainworld/app/src/workers/clockPatch.ts` — `patchIds`** ([clockPatch.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPatch.ts#L25-L35)): if `api.peek_flag_nodes()[0] === ALL` or `stateRows` has `flagsOwed.nodesAll` (or `nodeIds` + flagged nodes exceeds `PATCH_MAX`), bail out and return `undefined` just like `peek_touched()[0] === ALL`.
  2. **`trainworld/app/src/workers/stateRows.ts` — `StateRows.touchedNodes`** ([stateRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRows.ts#L755-L769)): union `nodeIds` with the live flagged node IDs (`a.peek_flag_nodes()` + `this.flagsOwed.nodes`, matching `StateRows.nodes` at lines 532–543) and build all of them through the single existing `a.nodes_info_of` + `nodeSetsOf` + `nodeOwnOf` + `nodeRow` loop.
  3. **`trainworld/app/src/workers/stateRows.ts` — `StateRows.patchNames`** ([stateRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRows.ts#L775-L810)): delete the `peek_flag_nodes()` / `nodeSetsOf` / `{ complex, dots, ...r }` / `groupFields` block (lines 776, 778, 781–785) and the `complex`/`dots` checks (line 804). `patchNames` then only folds complex display names (`shows`) for `live` and any untouched complex peers from `this.nameGroups(a, now.keys())` whose folded `name` or `hub` changed (plus `this.nameSent`). (`gone(nodeIds, liveN)` in `clockPatch.ts` lines 47 and 99 remains valid since `liveN` is a superset of live `nodeIds`.)
- **Would I change the check instead? No.** `checkPatch` ([t4153-net.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t4153-net.mjs#L449-L452)) and `checkPatched` ([clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L856-L865)) guard a real contract: patched `ClockNode` rows must equal full-state `ClockNode` rows. Relaxing the check would mask stale fields for every other flag-backed field too.
- **Test / check that proves it:**
  - `node trainworld/checks/t4153-net.mjs 2 12 nyc` (the failing check on the real New York save, which exercises `link`, `building`, `upgrade`, dropped states, and `checkPatch`).
  - A targeted unit test (e.g. in [stateRowsParts.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.test.ts) or a small `StateRows` test) running `touchedNodes` after a `link_stations` / `add_building` edit and asserting deep equality with `nodes()` for `upgradeUpkeep` and the other `node_flags_of` fields.

---

### 5. Any other field with the same fault

- **Read:** Every other field carried by `node_flags_of` / `NodeSets` ([touched.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/touched.rs#L323-L329), [stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L646-L662)) that `patchNames` fetches via `nodeSetsOf` and then discards at [stateRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRows.ts#L782-L785) and omits from its emit check at [stateRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRows.ts#L804):
  1. `stationOff` (`sets.offStations`)
  2. `named` (`sets.namedStations`)
  3. `own` (`sets.unbound` + `a.station_own(id)`)
  4. `one` (`sets.ones`) — along with its paired `NodeOwn` field `oneHeading` (`a.station_one_heading(id)` when `one === 1`, [stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L573))
  5. `onePlatform` (`sets.onePlatforms`)
  6. `fare` (`sets.fares`)
  7. `upgrades` (`sets.ups`)

Any station in `peek_flag_nodes()` or `this.flagsOwed.nodes` (from `ModelChange::Extras` edits like `link_stations` / `unlink_stations` / `add_building` / `remove_building`, or after a `state()` dropped between `begin()` and `nodes()`) that is not in `peek_touched()` will have stale values for all of these fields in `patch.nodes`. Routing flagged nodes through `nodeRow` in `touchedNodes` fixes all of them in one place.
