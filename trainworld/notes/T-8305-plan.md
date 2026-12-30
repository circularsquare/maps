# T-8305 plan: a refusal says why

**Call made mid-build, 12-30 13:29 (orchestrator, to t8305):** An Opus review (notes/T-8305-review.md in the main checkout) passes prices, buttons, the five route saves and size, and finds one fault, older than your change: a refused ferry save leaves its new ports behind as blueprints, and each retry adds another, which Construct all would charge for. addPorts takes ports back only when a port itself is refused (app/src/workers/clockDemand.ts:742-746); ferryRoute returns the money refusal with its ports still in (clockEdits.ts:411-415), and addFerryLine has the same gap (402-409). Fix with one rollback for both edits: on any refusal, port or line, read the reason first, then take back every port added, with take_back() and not undo(), so Redo can't bring them back. One case in the test that covers ferry edits if there is one, otherwise one short game run: a new port with too little cash, refused twice, no port left, then saved once with the money: one port. Add to the changelog item or a second one in player words: fixed ports staying behind when a ferry route was refused. Typecheck and gates again; no full suite. Commit nothing.

App only. From reading the code at 253e5262e; nothing was built or tried in a game.
**The three.** `Issue` kinds with no entry in `TEXT` (`game/issues.ts`), so `describeIssue` falls to "That cannot be placed here."
Comparing the whole enum with `issues.ts` gives four, the three and `NoSuchKeep`. (`Alongside` is gone from the sim.)

| Kind | Decided in | How a player gets there | New text |
|---|---|---|---|
| `NotAtPort` | `wasm/upgrades.rs:54`, `net/stations.rs:1064` | Complex view, Parking lot, where the complex has a port | Ports can't have this upgrade. |
| `NotAtBrtStation` | `wasm/upgrades.rs:59`, `net/stations.rs:1075` | The same with a bus station in the complex | Bus stations can't have this upgrade. |
| `PortBerth` | `net/stations.rs:1067` (`ferry::berth_ok`: boat's place over 320 m from the port) | No way found: the tool searches 300 m. Maybe across the 180th meridian (Fiji), a guess | Too far from water. (reused, `ferryDraw.sayFar`) |
| `NoSuchKeep` | `wasm/keeps.rs`, `net/keeps.rs:42` | Only if a bus stop goes between pick and click; `links.ts` checks the rest first | That is not there any more. (reused, `issues.noSuchNode`) |

`net/stations.rs` also refuses track or a height there, but the tools stop those earlier with their own texts.

**The real fault is the button.** `ComplexUpgrade` (`StationUpgrades.tsx`) prices and sends Parking lot for every station of the
complex. One port or bus station in it refuses the whole edit, after a price that counted it. So no station there gets one.

**Rule.** A refusal carries its reason from where it is decided to the notice, and no kind may lack a text.

**Steps**
1. `ComplexUpgrade`: its list keeps only stations whose `upgradeCellState` isn't `ineligible` or `brtBuiltIn` (the rule the station
   panel and line crowding already use), in place of its own bus station test. Empty list: no button. Today a complex of bus
   stations only has a Waiting room button that looks planned and does nothing.
2. `issues.ts`: the four texts. Two new keys in `en.json` with their `context.json` notes; the other two reuse keys.
3. A small `routeRefusal(issues, general)` in `issues.ts`: the issues' own words, or `general` where there are none or only
   `LinePath`, whose text is about track ("No track joins these stations in this order."). Used by all five places a bus or ferry
   route is saved: `busDraw.ts` 1205 and 1215, `ferryDraw.ts` 1101, 1111 and 1156. The two in `busDraw` and the last in `ferryDraw`
   never read the reason. One a player can meet: redrawing a constructed bus line without the money for the longer road says "The
   route could not be changed. Try another." and will say "Not enough money. This costs ...".
4. `addPorts` (`clockDemand.ts`) undoes the earlier ports before anyone reads why the next was refused. It reads the issues first
   and returns them; `addFerryLine` and `ferryRoute` (`clockEdits.ts`) pass them on as `why`.

**Looked at and left**
- "Passing tracks can't be laid at this station." and "Additional track cannot fit here." each cover several causes. They name what
  was refused, and splitting them needs new kinds in the sim. A task of its own if she wants it.
- `remove.failed`, `tools.stopFailed`, `tools.cannotPlace`, the `cannotMove` texts, `issues.internal`: used only when the sim gave no reason.

**With others.** T-8458 changes where a notice is drawn, this what it says: no file in common. T-8454 edits `issues.ts` and `en.json` too.

**Tests**
- New `app/src/game/issueTexts.test.ts`: reads the `Issue` names from `sim/src/track/net.rs` and fails on any with no text in
  `issues.ts`. One exception, `NoTrackStop`, which the sim sends as `BrtStop` or `PortStop`. Fails today on the four.
  Also `routeRefusal`: `Money:` gives the money text; `LinePath` and an empty list give the general one.
- `app/src/game/upgradeEligibility.test.ts`: a train station, a port and a bus station. Parking lot keeps the first; the waiting room
  the first two. The list is made by a small function in `upgradeRules.ts`, so the test and the button share it.
- One game look once there is room: a complex with a port, Parking lot, built at the train stations at the price shown.
- `npx tsc --noEmit`, `checks/i18n.mjs`. New wording to Anita first, translations after. One changelog item (Parking lot in a complex).

**Size:** about 45 lines of code and 45 of tests. **Astra.** No sim change, no wasm build, no save change.
## From the check (12-30)
- `issueTexts.test.ts` cites a docs heading in its top comment (`docs/ui-windows.md`, the refusals' section) and imports `./testBrowser`, as `rowDot.test.ts` does. It also
  checks the sub-kinds (`Geom:*`, `Cable:*`, `AddTrack:*`, `JoinsOwnOnly:*`, `KeepsKind:*`), so a new one can't come without a text.
- In `ComplexUpgrade` return null for an empty list after `useClockQuery`, never before it.
- The game look: a complex with a port or bus station in it, on the typical save or built by the player's path. If neither shows it in 2 runs, stop and report the shape you need.
- Wording is listed for Anita; landing doesn't wait. Starts after T-8454 is on master (same `issues.ts` and `en.json`).

## Production files
- `trainworld/app/src/ui/inspector/StationUpgrades.tsx`
- `trainworld/app/src/game/upgradeRules.ts`
- `trainworld/app/src/game/issues.ts`
- `trainworld/app/src/map/busDraw.ts`
- `trainworld/app/src/map/ferryDraw.ts`
- `trainworld/app/src/workers/clockDemand.ts`
- `trainworld/app/src/workers/clockEdits.ts`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
