# T-6286 plan: a save loaded and saved again keeps its fares

Written 12-13 against master d66f54021, read only, nothing run. Neon's check (notes/T-6286-check.md, pass with
fixes) is folded in: the `lineNum` re-read after import in step 3, and the `NO_CITIES` reader. Diagnosis: notes/T-6286-diag.md. Scope is what is
left on master: by-city fare multiples follow a removed zone to its successor, and one save-load-save test. The
per-line fare fix is already on master (T-4713/T-4747, `savedLineRecords`); the live back-port is ask a-2026-12-13-34.
Train counts lowered at load by design (`lowerOverCap`, T-3165) are out of scope: ask a-2026-12-13-35.

## Simplest model and invariant
- **Invariant: a load is a fixed point.** Opening a save and saving it again with no edit writes the same `fares`
  (curve, kinds, country, city and line multiples) and the same hand-set train counts.
- **One owner for zone ids in the header: `currentZones`** (workers/saveFile.ts). Every header field keyed by a zone
  id passes through it at load, as `stars`, `goals`, `regions` and `notes` already do. `fares.cityScales` is keyed by
  zone id and is the one zone-keyed fare field it skips; `cityFares` (clockFares.ts) then drops the old key
  (`isCity` fails) and that city's multiple goes back to default after a data update.
- **Why nothing simpler:** storing the multiple once is already the model; the fault is that one zone-keyed field
  skips the one function that renames zone ids. Mapping it there (not in `cityFares`) keeps a single owner; `cityFares`
  stays the validator. Nothing is derived or repaired after edits.
- **Merge rule** (two keys landing on one zone; decided here, record in DECISIONS.md under fares): a zone still
  registered keeps its own multiple as set; otherwise the lowest of the removed zones' multiples that map to it; a
  removed zone with no successor is dropped (as today). Lowest is order-free (like a star's earliest time) and never
  raises a fare on a data update, which is what the report reads as a bug.
- **Same fault, one cousin found:** `schematic` (header zones the schematic shows) is also zone-keyed and skips
  `currentZones`; clockSaveOpen.ts:368 then filters out removed ids, so a schematic of a removed zone falls back to the
  whole network. One line in the same function, same Node check. **Include it** unless the launch line drops it. It
  must keep the `NO_CITIES` sentinel as is (`zoneNow` would turn it into null and drop it, which reads as "whole
  network", the opposite).

## Changes
1. **app/src/workers/saveFile.ts `currentZones`**
   - When `h.fares.cityScales` is present, write `out.fares = { ...h.fares, cityScales: mapped }` with the merge rule
     above; omit `cityScales` when nothing is left. `h` itself is not changed (the check asserts this).
   - `schematic`: mapped through `now`, `NO_CITIES` kept, order kept, once each (the `list` helper plus the sentinel).
   - Update the function's doc comment list of fields.
2. **checks/removed-zone-ids.mjs** (Node, in smoke's Node list): add to the test header `fares.cityScales` with a
   removed zone that has a successor (`wnd` to `hfd`), one with none (`lit`), a registered one (`nyc`), and two removed
   zones mapping to the same successor with different multiples while the successor has its own. Assert: `wnd`'s
   multiple lands on `hfd` only when `hfd` had none; the lower wins between two removed ones; `lit` is gone; `nyc` is
   untouched. Add `schematic: ['wnd', 'nyc']` (to `['hfd', 'nyc']`) and `[NO_CITIES]` (unchanged). The existing
   "a header naming only registered zones comes back equal" line gets `fares.cityScales` and `schematic` too, which is
   the fixed-point half: a second `currentZones` changes nothing.
3. **checks/t3567-line-fare.mjs `--quick` path**: becomes the save-load-save test (it already starts a new NYC sandbox,
   builds a line, exports and imports). Astra's allow rules list only check files present at launch, so extending
   this file is the way it can run the test; a new file would need the orchestrator to add it before launch.
   - Build: line "Gap" first, then "Fare Test" on the existing segment, then a second segment at another latitude
     with line "Second". Remove "Gap" (`removeLine`), so the two lines left have in-game ids 1 and 2 and load as 0 and 1.
   - Set: Fare Test 1.5x and Second 2x (`fareLine`), fares by city on (`fareByCity`) with a NYC multiple
     (`fareCityScale`), and hand-set counts on both lines through the schedule panel's typed stepper (the player path,
     which holds a count to its cap).
   - **Within caps, said in the check's comment and output:** each line has its own track and counts are set by the
     panel, so no count is over its cap at save and `lowerOverCap` has nothing to lower; a count lowered at load is
     T-3165's rule (ask a-2026-12-13-35), not this test's subject.
   - Export save 1, import it, export save 2. Must show: save 1's and save 2's decoded `header.fares` are deep-equal;
     save 1's `fares.lines` holds the two multiples under ids 0 and 1; each line's Fare multiple row and the counts the
     schedule panel shows (`rowTrainsShown`) after the load equal the values set before save 1, matched by line name.
   - Order: the existing "starts at 1.00x" row check on Fare Test runs before its 1.5x is set (or is dropped).
   - The existing 10x / US$1,000 steps stay after this, on Fare Test, but **re-read `lineNum` by line name after the
     import**: with Gap gone, Fare Test loads as id 0, not the id `addLine` returned. Every later `fares.lines[lineNum]`
     wait and `fareLine` call uses the re-read id, and its first step starts from 1.50x, not 1.00x.
4. **docs/architecture.md** "Removed zones" (section 11): add by-city fare multiples (with the merge rule in a few
   words) and the schematic's zones to the list of fields `currentZones` maps. No wiki page states this rule.

## Readers, from a search
- **`currentZones`** (owner of zone ids in a loaded header): clockSaveOpen.ts:310 (the only production caller,
  before `loadFares` at :351 and the schematic read at :368); checks/removed-zone-ids.mjs:54-67;
  checks/recent-builds-lod.mjs:63 (reads `demandBuilt` only, unaffected).
- **`fares.cityScales`** (owner of writes: the `fareCityScale` edit, clockEdits.ts:631-637; validator at load:
  `cityFares`, clockFares.ts:64-67):
  - fareCurve.ts:59 (type); fareDefault.ts:63, :86; moneyRules.ts:352, :368; MoneyTab.tsx:138;
  - clockFares.ts:55-56 (`cityFaresInUse`), :66; demandClusters.ts:473 (cache key); sharedSave.ts:60 (shared-save
    validation); type copies at demandClientCores.ts:187, demandProtocol.ts:67, protocolDemand.ts:26,
    protocolState.ts:127, saveFile.ts:128.
  - None reads a removed zone's key; all see the mapped keys after load.
- **`schematic`**: clockSaveOpen.ts:368 (`cs.diagramCities`, filters `isCity`, keeps `NO_CITIES`); sharedSave.ts:67
  (shape only); saveFile.ts:367 (known header keys); saveFile.ts:1683 (`NO_CITIES = "none"`, the sentinel kept as is).

## Deletes
- Nothing.

## What the player will see
After a data update that removes or merges a city's zone, a fare multiple set for that city (with fares by city on)
stays, now on the zone that took its place, instead of going back to the default. If two old zones merge into one
with different multiples and the new zone had none of its own, it takes the lower. A schematic set to a removed zone
shows its successor instead of the whole network. Nothing changes on an ordinary relaunch; the test only guards that
fares, line multiples and counts come back unchanged. No new player text. No changelog item (only at a data update
that removes a zone a player had set a multiple on; too rare to describe).

## Edit time
No edit or preview work. One pass over the save's city multiples at load, a few keys. No scan inside a loop over
stops, pairs or lines; no cache skipped.

## Derived state
None. The multiple is stored once under its current zone id; after one load the key is a registered id, so a second
load maps nothing (the Node check's equal-header line).

## Production files
- trainworld/app/src/workers/saveFile.ts#currentZones
- trainworld/checks/removed-zone-ids.mjs
- trainworld/checks/t3567-line-fare.mjs
- trainworld/docs/architecture.md
- trainworld/DECISIONS.md (one line: the merge rule, under fares)

## Done command, fixture, budget
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/removed-zone-ids.mjs`
- `node trainworld/checks/t3567-line-fare.mjs http://localhost:<own port>/ --quick` (needs the tree's WASM:
  `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` once if the tree has none)
- `node trainworld/checks/gates.mjs --change fix`
- **Fixtures:** the header in removed-zone-ids.mjs (its `wnd`/`nlc`/`lit` successor table); the `--quick` path's
  own line build in t3567-line-fare.mjs (`route`, `addStation`, `constructAll`, `addLine`) for both segments.
- **Stop rule:** if the save-load-save part fails, stop at its first unexpected failure and report which value moved
  (fare key, line, count before and after). A count that drops at load is the excluded T-3165 case only if the check
  shows it was over its cap; otherwise it is a finding, not something to work around.
- **Budget:** "App logic": typecheck plus the one `--quick` game run; the removed-zone-ids Node check is the save
  check near this change. No benchmarks.

## Estimate and builder
- **Builder: Astra** (GPT-6.3 Astra via codex). No track work.
- Similar: T-6392 on Astra, 17.6 min for +41/-13 lines in one Rust function (agent-tokens.jsonl). This is about
  15 production lines and about 70 check lines, plus a WASM build and one browser run on its own Vite.
- **About 40-50 min.**

VERDICT: simplest
edit time ok
derived state: none
visible: a by-city fare multiple survives a data update that removes its zone; nothing else changes
gaps: `schematic` included as the same fault (orchestrator may drop it from the launch); counts lowered at load stay ask a-2026-12-13-35
