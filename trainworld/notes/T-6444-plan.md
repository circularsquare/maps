**Orchestrator calls 12-13 (orch 21), from the Neon check (notes/T-6444-check.md):** (1) "Not asked for 1", her answer 12-13: "idk just treat it the same way as a train station": in complex view opened from a port, show the port's upgrade row as a station's complex view does, Waiting room included (no extra condition). (2) The game run's last step must open the port in complex view (click the port after its first passage), not station view. (3) "Not asked for 2" (park and ride in a complex with a port) is not part of this task.

# T-6444 plan: ferry ports offer the passage

Her 12-13: "we can make a passageway from a train station to a ferry port but the ferry port doesnt offer the
passageway option. we should add that." The game calls it a **passage** (`stationUpgrades.passage`). Written
against master 9622367fe. Paths are under `trainworld/` unless they say otherwise. Nothing was run.

## What is wrong now
- The sim already links a port like any station. `link_stations` (sim/src/track/wasm/links.rs) asks only
  `is_station` (net/store.rs), which a port passes: its platform length is `PORT_PLATFORM` = 1 (sim/src/track/ferry.rs).
  ferry_tests.rs links two ports. The app's `linkRefusal` and `linkPicked` (app/src/game/links.ts) never look at
  the kind. A port's panel already lists its passages with Remove (`StationLinks`, no kind gate).
- Only the button is missing, in two places:
  - **Station view:** `StationUpgrades` (app/src/ui/inspector/StationUpgrades.tsx) draws `PassageButton` only when `!s.port`.
  - **Complex view:** `StationInspector` (app/src/ui/inspector/StationInspector.tsx) hides the whole "Station
    upgrades" heading and row when the clicked station is a port in complex view (T-3419). A port with one passage is
    in a complex, and a first click on it opens complex view. So even once station view has the button, the port
    would still not offer a second passage there, which a train station's complex view does.

## Simplest model and invariant
- **Invariant: every station panel has the Passage button, whatever kind of station it is (train, tram, BRT, port),
  in station view and complex view. A port's upgrade row is always its own row.**
- **One owner:** `StationUpgrades` decides what goes in the row from the station's kind. `StationInspector` always
  draws the heading and the row, and passes the complex's members only when the station is not a port.
- **Why a port keeps its own row in complex view:** the complex row's park and ride covers every member, and the sim
  refuses park and ride at a port for the whole edit (`set_station_upgrade`, `NotAtPort`, sim/src/track/wasm/upgrades.rs).
  T-3419 hid the row at ports for that reason. A port's own row has only what a port takes: the Waiting room
  (`upgradeCellState`, app/src/game/upgradeRules.ts) and now the Passage.
- **Why nothing simpler works:** dropping only the `!s.port` gate in `StationUpgrades` leaves the complex-view gap.
  A port joined once shows no passage until it is clicked a second time to open it alone. Showing the complex row
  at a port brings the park-and-ride refusal to the port's panel too (see "Not asked for"). The passage is a link,
  not a bit upgrade. So it needs no new rule in upgradeRules.ts and no sim change.

## Changes
- **app/src/ui/inspector/StationUpgrades.tsx `StationUpgrades`:** the station-view branch draws `PassageButton` for
  every station. The complex branch is unchanged.
- **app/src/ui/inspector/StationInspector.tsx `StationInspector`:**
  - the "Station upgrades" heading and `StationUpgrades` are always drawn;
  - `members` is passed only when `asComplex && !s.port`;
  - the T-3419 comment becomes one line on why a port's row stays its own (park and ride is refused at a port).
- **docs/ui-inspectors.md:**
  - The port panel paragraph ("A port's panel is a station's"): two upgrades, the Waiting room and the Passage. In
    complex view a port shows its own row.
  - "Passages: linking stations": the passage icon is in every station's row, a port's included.
- **Changelog:** one item through `tools/changelog.py add`, area the closest one in its list:
  "Ferry ports have the Passage button, as stations do." No new player text: `stationUpgrades.passage` and
  `stationUpgrades.passageTip` are reused as they are.

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| Passage gate in station view | StationUpgrades.tsx:71 | `StationUpgrades` |
| Row hidden at a port in complex view | StationInspector.tsx:364-366 | `StationInspector` (after: the `members` argument only) |
| `StationUpgrades` and its `members` prop | StationInspector.tsx:48, :366; StationUpgrades.tsx:48, :51 | `StationUpgrades` |
| `PassageButton` | StationUpgrades.tsx:54, :71, :195-215 | `StationUpgrades` |
| Starting a passage pick from a station id | links.ts:72 `startLink`; StationUpgrades.tsx:196, :211; StationInspector.tsx:358 (the picking hint, no kind gate) | game/links.ts |
| The pick itself (no kind check) | main.ts:703 `linkPicked`, :766 `linkHolds`; links.ts:87-96 `linkRefusal`, :101-133 `linkPicked`; joinButtons.ts:103; ToolBar.tsx:33 | game/links.ts |
| Sim accepts a port | sim/src/track/wasm/links.rs:21-44 `link_stations`; net/store.rs:343 `is_station`; ferry.rs:111 `PORT_PLATFORM`; ferry_tests.rs:154-156 | sim, unchanged |
| A port's passages listed | StationInspector.tsx:377 `StationLinks` (no gate) | `StationInspector`, unchanged |
| Which bit upgrades a port takes | upgradeRules.ts:96, :105-109; sim upgrades.rs:32-35 | unchanged (the passage is no bit) |
| Docs | docs/ui-inspectors.md:781-782, :1100-1104 | docs |

## Deletes
- StationUpgrades.tsx `StationUpgrades`: the `!s.port &&` before `PassageButton`.
- StationInspector.tsx `StationInspector`: the `(!s.port || !asComplex) &&` guard on the heading and on the row
  (twice), and the old T-3419 comment above them.
- docs/ui-inspectors.md: "no platform length and one upgrade, the Waiting room" is rewritten.

## What the player will see
A port's panel has the Passage icon beside the Waiting room. A click on it, then on a station up to 1 km away, joins
them into one complex, the same way as from a station: paid at once if both are constructed, else built with the
second. After that, a click on the port opens its complex, and the port's row is still there with the Waiting room
and the Passage, so it can take another passage. Before, that view had no upgrade row at all. The passages the
port already had are listed below with Remove, as before. Bus stops are unchanged: they keep Add connection.

## Not asked for
- **Port's own Waiting room in complex view.** Once a port is in a complex, its complex view now shows the port's
  own Waiting room button next to the Passage (before: no row). It is the same button as in the port's station view.
  It comes with "a port's row is always its own". Fine as is, or should that view show only the Passage? Hiding it
  needs one more condition, so I'd keep it. Orchestrator: tell her after, or hold it, your call.
- **Found by reading, not run: Park and ride never works in a complex that has a port.** In complex view the
  Park and ride button covers every member, the port too. The sim refuses park and ride at a port for the whole
  edit (`NotAtPort`), so clicking it from the train station in a train+port complex is always refused. The fix would
  be for `ComplexUpgrade` (StationUpgrades.tsx) to keep only the members `upgradeCellState` allows, instead of its
  own BRT-only filter. That is one owner for "who takes this upgrade". Should this go in as a new task? Probably P3.
  Players who link ports to stations would hit it.

## Edit time
No change. No new scan and no skipped cache. `PassageButton` runs `linksAmong` over the player's links on each
render, as it already does at every other station. Nothing runs per edit or over the whole save.

## Derived state
None. The button reads the station's kind and the saved links, as before.

## Production files
- trainworld/app/src/ui/inspector/StationUpgrades.tsx#StationUpgrades
- trainworld/app/src/ui/inspector/StationInspector.tsx#StationInspector
- trainworld/docs/ui-inspectors.md
- trainworld/changelog/next.json (through `tools/changelog.py add` only)

Read only: app/src/game/links.ts, app/src/game/upgradeRules.ts, sim/src/track/wasm/links.rs.
Overlap: no open tree has these two .tsx files changed. The stale release tree t5900 differs from master in
docs/ui-inspectors.md, but only in other sections (rebase risk only).

## Done command, test, fixture
- Budget: **App logic** row: typecheck + 1 game run. No sim change, no WASM build, no benchmark.
- `npm run check --prefix trainworld/app`
- **Game run** (`node trainworld/checks/play.mjs`, a new NYC game with `?new=1`, which writes no slot):
  1. Place a train station near the East River shore (`act.tool('station', { kind: 'rail' })`). Then place a port
     within 1 km of it (`kind: 'port'`).
  2. Select the port. `see('upgrades')` lists Waiting room and Passage.
  3. `stationUpgrade('Passage')`, then click the train station. The notice reads "Passage between A and B added."
  4. Click the port again (complex view). `see('upgrades')` still lists Waiting room and Passage.
  5. Take one screenshot of the port's panel after step 4, into `artifacts/trainworld/t6444/`.
  - If the port won't place in 2 tries, stop and report the spot you tried.
- No unit test. The sim side is already covered (ferry_tests.rs links ports), and the gate is two lines of JSX.
- `node trainworld/checks/gates.mjs --change fix`

## Estimate
- Similar Astra runs: T-6448 (one click rule, 17+/5-) took 5.3 min. Small App logic runs took 2-15 min: T-6286 3.8,
  T-6401 5.4, T-6427 5.1, T-6428 10.6, T-6305 15.0 (agent-tokens.jsonl).
- Here: about 10 lines of code, two doc sentences, one changelog item, and a game run that places a port.
  **About 20-25 min, builder Astra (codex_agent.py)**, one landing.

VERDICT: simplest
