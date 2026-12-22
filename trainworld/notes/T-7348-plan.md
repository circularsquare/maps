# T-7348 plan: stations joined by a ferry port share one name

**Call made mid-build, 12-21 10:23 (orchestrator, to t7348):** The review passed (artifacts/trainworld/review/t7348-opus-review.md). Two things: 1) docs/ui-map.md line 723 says a port never gives the complex its name; that is not true yet in the Stations tab row, the station panel and the far-out map label, so word it to what is true now (T-7353 does the rest). 2) Your WASM bindings are old: run agent_cargo.py wasm before the typecheck. Then the closing steps, and the plan's one game run showing two stations joined by a port with one name, since no test covers the names in the app.

Written 12-21 by a read-only planner against master 75a773dc3 (T-7310 and T-7335 in). Nothing was run. Sim paths are under `trainworld/sim/src/track/`, app paths under `trainworld/app/src/`.

**At the top:** no goal less true, nothing refused, nothing saved. Track rules: 0 rows added, removed or reworded. Her answer: "do whatevers consistent".

## Invariant
**A complex's stations are its name group.** Today the simulation keeps a second grouping just for names, worked out with ports left out, so a port can join two stations on the map without joining their names. Delete that grouping. Nothing simpler: the names then read the number the map already uses.

A port still keeps its own name and never gives the complex one. The app already filters ports out when it picks and shows names (`isStation`), so it needs no new rule.

## Which name wins
The rule every complex uses (`nameSource`, game/complexLead.ts): the oldest station whose name the player typed; if none was typed, the oldest station. Oldest is the lowest station number. The port doesn't count.

**A name the player typed**
- It is never overwritten. If it is the oldest typed one, both stations show it.
- If both were typed, the younger station shows the older's name while they are joined, as in any complex. Its own stays stored: it comes back if the port goes, or with the link button beside its name ("Use the complex's name").
- A station not bound to its complex's name (the default for new players) keeps showing its own. Only the complex's name, in the complex panel's title and the Stations tab, becomes the same whichever station you open.
- Renaming either bound station renames the complex, so both.

**Old saves**
- Nothing in the save changes and nothing is converted. Names are worked out on load, so a save with such a port opens with the shared name.
- Saves from before stations could be unbound (level below 27): the existing step on load (`adopt_old_names`) sees the larger complex and unbinds a typed station whose name differs, so it keeps showing its own.
- Newer saves: a bound station with a younger typed name shows the older name after the update. That is what any complex does. A special step to unbind those would make ports the exception again, so none is added.
- A station building nobody named shows its complex's name, so its label can change the same way.

## Changes
- **wasm/kept.rs `Kept::groups`, `groups_named`:** two numbers per station (map, dots), no third. The separate pass over stations without ports goes, and so does the "no name group" marker.
- **wasm/stations.rs `name_groups`:** becomes `complex_members`: the members of those stations' complexes, by the map number, ports among them. `station_groups` drops its ignored third number.
- **workers/stateRows.ts `nameGroups`:** calls the renamed export. `foldComplex` and `patchNames` already drop ports and tolerate a member with no row; check both by reading.
- **docs/ui-map.md "Station complexes":** "Names use the same rule with ports left out" becomes: a port keeps its own name and never gives the complex its name. **docs/architecture.md:** "Name groups exclude ports" goes. **notes/T-7310.md** needs nothing.

## Readers (grep)
| Thing | Readers |
|---|---|
| `Kept.groups` (owner kept.rs:210) | kept.rs:740-782, :1626; stations.rs:80, :86-89, :100; related.rs:97; touched.rs:328; money.rs:236 (`kept_check`); kept_tests.rs:245-333 |
| third number | kept.rs:763; stations.rs:87, :89; kept_tests.rs. Nothing else |
| `name_groups` (owner stations.rs:84) | workers/stateRows.ts:679; kept_tests.rs:333 |
| `nameGroups` | stateRows.ts:671, :691, :802 |
| `nameSource` | stateRows.ts:708, :805, unchanged |
| `headOf`, `complexSize` (renames) | workers/clockDemand.ts:351-368, unchanged: they read what `foldComplex` keeps |

## Deletes
symbols: name_groups
The third grouping per refresh and its marker value.

## What the player will see
Two stations joined through a ferry port show one name on the map, in the Stations tab and in the complex panel, chosen as for any complex. The port keeps its own. Strings: none. Changelog, one fix: "Stations joined by a ferry port share one name".

## Not asked for
- If you open a complex from its port, the title is the port's name, and a port you named can also be the complex's name in the Stations tab and on the schematic. That happens today with one station and a port too. Should a complex always go by its station's name? I'd say yes, as a separate task: it also changes what renaming from the port does.

## Edit time and derived state
One grouping fewer when a station's surroundings change; edits away from stations still return early. No new state: two numbers kept where there were three, checked by `kept_check` as now. The list of flagged stations still covers every member of a group that changed, so adding or removing the port re-reads both stations.

## Tests and done command
- **wasm/kept_tests.rs `t7310_port_bridges_complex_but_not_names`:** its expected result changes, because the rule does by her answer; rename it to say so. It must show: with the port, one complex and both stations among its members; after the port is removed, and after undo and redo, the groups equal a whole build and both stations are flagged.
- The other `groups` assertions in that file only lose their last number. **No other expected result may change:** if one does, stop and report it.
- **One game run** (scene from that test, two stations 180 m apart with a port between): both typed and bound, the older name shows on both; rename one, both change; remove the port, each shows its own again. Do it with `?patch=check` on, so the immediate patch and the next state are compared. One screenshot.
- **Done:** `agent_cargo.py test`, `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, `npm run test:ts --prefix trainworld/app src/workers/stateRowsParts.test.ts`, `node trainworld/checks/incremental-state-rows.mjs`, `gates.mjs --change fix`. No benchmark, no held saves (the load path isn't touched).

## Production files
sim/src/track/wasm/kept.rs#Kept#groups_named, sim/src/track/wasm/stations.rs#station_groups#name_groups, sim/src/track/wasm/kept_tests.rs, app/src/workers/stateRows.ts#nameGroups, docs/ui-map.md, docs/architecture.md

## Order and estimate
T-7329 edits other functions of wasm/stations.rs: rebase only. No open tree edits kept.rs, and no file is shared with T-7344 or T-7345.
**About 35 minutes, Gemini Neon:** nearly all sim, one renamed call in the app. T-7335, the last task on this code, took 21 minutes to build.

VERDICT: simplest
