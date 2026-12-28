# T-8046 plan: the figure comparison charges the save's own fares

**Call made mid-build, 12-28 17:32 (orchestrator, to t8046):** Good start: recording 64 worker calls before editing is the right proof. The failed run was only the scope of mul, a slip in your own edit before the comparison ran, so repeat proof 1 after fixing it: that needs no one's word (trainworld/CLAUDE.md, 'A failing test'). Then carry on with all the rest of the approved plan in this same run: the file writer, the Rust reader, the solver, tests, docs, check, gates. Stop only for a real question or a changed expected result. If proof 1 then differs in any fare, find the cause in the code and fix it; stop only if master itself is the one that is wrong. Report with Fate: done when all of it is in.

**Call made mid-build, 12-28 18:01 (orchestrator, to t8046):** Neon's review is in, so the full suite is allowed now: VERDICT FIX 1, C:\Users\anita\projects\maps\artifacts\trainworld\review\t8046-T-8046-code-written-20261228175838571489-neon.md. The model is right and every reader is consistent; the one finding: trainworld/checks/t8046-probe.mjs is a one time proof, so move it out of checks/ into your scratch folder (delete it from the tree) and run it from there. Then everything left: agent_cargo.py test --full, the WASM, typecheck, the one game comparison of proof 2, the typical save's figures (say how trips and the busiest lines shift now that the save's own fares are used), gates, notes. A world run holds 5 cores, so builds queue a little. A slip of your own: fix and repeat it without asking. Report with Fate: done.

Second landing of T-8043 (`notes/T-8043-plan.md`, "Left for a second landing"; on master as 86ddc4472). Written 12-28 by reading master (b9da8547c)
and tree t8151. Nothing was run. Checked 12-28 (notes/T-8046-check.md, simplest, PASS WITH FIXES); its four fixes are folded in here. App paths without a folder are in `trainworld/app/src/workers/`.

**Start after T-8151 is on master.** It is changing the same places: `netIn` and the `set_ferry` line inside `setUpPops` (demandWorkerTools.ts), the ferry list and the calls beside
`set_fares` in demand_mem.rs, and `GameNet::from_json` with its test in network.rs. Nothing here is worth starting before it.

## The rule
**One function in the app says what a population is charged. The game's worker applies its answer, and the comparison applies the same answer written to the file.**
No fare is worked out in Rust or in the script. Nothing simpler works: the net's own fare fields (`fareS`, `baseS`, `fareW`, `baseW`, `fz`) aren't what a population is given.
`setUpPops` first divides them by the population's own multiple, rounds a country's default fares, and weighs a dollar by country.

## Today
`demand_mem` gives every population 1.50 + 0.10 a km at one fixed weight for a dollar, and nothing else. What the two saves really hold (files in `artifacts/trainworld/scratch/t8043`):

| | Typical | Big |
|---|---|---|
| Curve | 1.55 + 0.1275 a km, bending at 20 and 100 km | 0 + 0.0617 a km, bending at 20 and 100 km |
| Stations by multiple of the curve | 644 at 1, 19 at 1.57 | 8 different multiples, 0.95 to 4.52 |
| Lines by kind (high speed, bus and so on) | 0.8, 1, 1.25 | 1, 1.25, 1.5 |
| Fare zones, fares by city, a transfer fare, a line's own fare | None | None |

## What the T-8043 plan left open, settled
1. **Zone boundaries in Node: the game's own files, by its own loader.** `loadFootprints` (cityReach.ts) fetches `packs/<id>.boundary.geojson`, and figure-net.mjs already answers those requests
   from `data/packs`. The script takes the steps of `submitNetwork` (demandClient.ts), in its order: `buildSnapshot`; `loadFootprints(missingStationFootprints(snapshot))`; `flushZonesIn`; `serviceFromSnapshot`.
   `buildSnapshot` places no station in a zone, so loading after it is in time, and `missingStationFootprints` (demandClientCores.ts, exported) asks for exactly the used stations, bus stops included.
   Then the service must not say `standInZone`; if it does, the script stops and names the stations (`zoneUnsettled`). That flag is the game's own "a boundary was missing". The coarse outlines aren't needed: they only stand in for a missing boundary.
2. **Fares by line:** already in the packed net (`fareW`, `baseW` from `packService`: a line's own fare, high speed, bus, BRT, ferry). The one function turns them into the array the solver takes. Nothing new to carry.
3. **File format:** the JSON gains `fares`, one entry a solved zone by its id and one called `market`: `weight`, `limit` (2 numbers), `base`, `perKm`, `mul`, `baseMul`, `baseAt`, `curve`, `zones` (its six lists), `transfer`,
   and for the market `factors` by country. `net` loses the nine fare keys these are made from: `fare`, `fz`, `fzDist`, `fzPassOff`, `fzPass`, `fareW`, `baseW`, `fareS`, `baseS`. `borders` stays "not used" (sandboxes only).
   - Whole lists for every zone, no sharing between zones of one country. Big: 103 zones of about 18,500 numbers, some 15 MB of text (an estimate), read and dropped before the solve.
   - A solved zone with no entry stops the program with its name. No flat fare as a fallback there.
4. **The check that the tool and the game charge the same:** see Proof. One standing test for the file-to-solver half; the app half needs none, since both call one function.

## The change
1. **New `popFares.ts`**: `popFares(net, city)` returns the plain record above (`city` null: the market). The arithmetic is moved out of `setUpPops` as it stands, with nothing tidied: every `Math.fround`, the "all the same" shortcuts and the order of multiplying decide the last bit.
   It imports only `game/` files and types, so Node can load it without the worker or its WASM.
2. **`setUpPops`** keeps the network calls and applies the record. The weight (and the market's factors) still go in before `set_network`, the rest after it, in today's order.
3. **`figure-net.mjs`**: the boundaries between `buildSnapshot` and `serviceFromSnapshot` (point 1 above), then `popFares` for each zone and for the market on the whole packed net, before `stXY` and the nine fare keys are taken out of it for the file. An optional third argument is a list of zones, for `--zones`.
4. **`agent_cargo.py player_figures`** passes `--zones` on to the script when it is given beside `--player`, so those zones have fares.
5. **network.rs**: `GameNet` takes `fares` by name into a struct `PopFares`. A key it doesn't know stops it, as for `net`. `PopFares::set_on` calls the solver's setters. The commute, everyday and market types have the same setter names but no shared trait, so a small macro writes it for the three; the market has no transfer fare, the others no factors.
   Each fare field gets its own `input` line and hash over all zones, so the network hash changes when a fare does and the line says which.
6. **demand_mem.rs**: `set_on` in place of the three `set_fares(1.5, 0.1, ..)`. The header no longer says "but not its fares".
7. **Docs**: landing.md (one short addition beside the figure commands: fares are compared, a sandbox's borders aren't), code-map.md (the new file).

**The flat fare stays for `--net nyc|tyo`** only: a real city's track with no save, used for memory runs, has no fares to read.

## Rejected
- **Working the fares out in Rust from `fare` and the multiples:** a second copy of income.ts, fareDefault.ts, fareCurve.ts and fareZones.ts. That is how T-8043's gap came about.
- **Calling `setUpPops` in Node with stand-in populations that write down what they are given.** No app change, but the script would depend on the worker's private state and break with it. Good enough for the one-time proof below.
- **One entry a country:** smaller, but wrong with fares by city, and Rust would need to know which country a zone is in.
- **Reading the boundaries with a new script of our own:** a second rule for which zone a station pays in.

## No figure in the game may move
The edit is a move of code. Where its result differs from the game's view of the network, by reading:
- The game solves each cluster on its part of the network, the comparison on the whole. A stop's fares depend only on that stop, the next one on its line, and the population's city. Each view carries `fareS` and `baseS` by its own stations (`SLICED`), so the values are the same.
- "No stop differs" is asked of the view, so one side may send a list of ones where the other sends none. The solver empties a list of ones (`route_mul`).
- **The market differs slightly:** its own multiple is the commonest among its stops, a cluster's there and the whole network's here. It is divided out again, so only the last digits can differ. Runs without `--market` don't have it.

## Proof
1. **The move changes nothing** (one time, scratch script, no browser). **Step 1 of the build, before any edit to demandWorkerTools.ts:** the script loads the tree's own copy through Vite as `t3903-view-fields.mjs` does, gives `setUpPops` stand-in populations that record each call,
   and writes the calls to a JSON file in the scratch folder. After the edit the same script runs again and compares with that file: every call's name, order, and every number to the bit. The tree must already have T-8151, and a rebase that changes `setUpPops` in between means recording again from the rebased, unedited file.
   Cases: Tokyo, New York and the market on the typical save's net, then the same net with fares by city, two fare zones, a transfer fare and one line at its own fare, which neither save has. **Any difference: stop.**
2. **The file is what the game charges** (the one game run, typical save). As T-8043's `net-probe.js` does, read the page's network, and run `popFares` in the page for its open zones. Every number equals the file's, to the bit. T-8043 found two stations whose fare city differed for want of boundaries; they must agree now.
3. **The standing test, in two halves**, both naming docs/demand-kernel.md as today's tests do. It catches a swapped pair, the mistake that would look like a plausible result.
   - **File to `PopFares`** (network.rs, extending `every_input_is_taken_or_refused`): a different number in every fare field, each found in its own field; a made-up fare key and a zone with no fares are refused by name.
   - **`PopFares` to the solver** (api/tests.rs, extending `every_network_input_reaches_its_field`): `set_on` on a small `DemandApi`, `EverydayApi` and `IntercityApi`; each number is found in its own field (`FareInputs`; base, weight and transfer in `Params`; the market's factors in `zone_fx`).
     It goes there because the small commute and everyday populations (`small`, `small_everyday`) are private to that file; the market one is made with `IntercityApi::new`, from a header that names a country, or `zone_fx` stays empty.
   - **Visibility this needs:** `engine` in `EverydayApi` (everyday.rs) is private, and `base`, `fares` and `zone_fx` in `IntercityApi` (intercity/api.rs) are `pub(super)`. All four become `pub(crate)`, as `DemandApi`'s `base` and `fares` already are. Nothing else in those two files changes.
4. `test_agent_cargo.py`: `--player` with `--zones` passes the zones on.

**At the landing:** typical and big, master and tree. All trip figures of the comparison change, which is the point: write the before and after in notes/T-8046.md. It isn't a pass or fail. 9,642,124 trips (typical, T-8043) can't be compared with later runs. The network hash differs because the list of inputs does ("the tool changed").

**Stop and report if** proof 1 or 2 has any difference, or a zone's boundary file is missing from data/packs for either save.

## Who reads what (grep)
```
setUpPops             demandWorkerTools.ts:93, :385, :677; demandWorkerSolve.ts:19; demandWorkerPlan.ts:49
set_fare_*, set_base_* from the app: demandWorkerTools.ts only, all inside setUpPops
set_fares in the tool demand_mem.rs:175, :180, :186
GameNet::UNUSED       network.rs:499, :552; demand_mem.rs prints it
figure-net.mjs        agent_cargo.py player_figures; test_agent_cargo.py:107
```
Owner after: `popFares` for what is charged, `PopFares::set_on` for putting it on in the tool.

## Deletes
The fare arithmetic inside `setUpPops`; the nine fare names in `GameNet::UNUSED`; the flat fare for a save's network. No old path stays for `--network`: a file without `fares` is refused.

## The rest
- **What the player will see:** nothing. No strings, no changelog item. What we notice: a change to a fare rule shows up in the landing's figures, where today they say "no change" whatever happens to fares.
- **Edit time:** the same work once a population, one small object more. **Derived state:** none.
- **Goals:** none less true. **Track rules:** none.
- **Stays different on purpose:** whole network and fine zones, no market unless asked (T-8043).

## Overlap
- **t8151** (running): demandWorkerTools.ts, demand_mem.rs, network.rs, api/tests.rs. This waits for it.
- **t7720** (T-7720, tree exists): other functions of demandWorkerTools.ts, but the import lines at the top touch. Whoever lands second rebases.
- **t8111**: other functions of agent_cargo.py; it also changes test_agent_cargo.py.
- t6187 and t8055 change demandPack.ts, which this doesn't.

## Production files
- trainworld/app/src/workers/popFares.ts (new)
- trainworld/app/src/workers/demandWorkerTools.ts#setUpPops#top
- trainworld/checks/figure-net.mjs
- trainworld/sim/src/demand/network.rs#GameNet#PopFares#every_input_is_taken_or_refused
- trainworld/sim/src/demand/api/tests.rs#every_network_input_reaches_its_field
- trainworld/sim/src/demand/everyday.rs#EverydayApi
- trainworld/sim/src/demand/intercity/api.rs#IntercityApi
- trainworld/sim/src/bin/demand_mem.rs#main
- trainworld/tools/agent_cargo.py#player_figures#figure_args
- trainworld/tools/test_agent_cargo.py
- trainworld/docs/orchestrator/landing.md
- trainworld/docs/code-map.md

## Commands
Proof 1's recording first, before any edit. Then `agent_cargo.py test every_input_is_taken_or_refused` and `agent_cargo.py test every_network_input_reaches_its_field`, `venv/Scripts/python.exe -m unittest trainworld/tools/test_agent_cargo.py` (proof 4),
`agent_cargo.py wasm` (sim/ changes, and `figures --player` refuses WASM of another sim/), the typecheck, proof 1's comparison, `t3903-view-fields.mjs` (passes on master at ef93347ce, all seven, by T-8151's note), the game run,
then `agent_cargo.py figures --player typical --rounds 3` once to see it run. The big save is the landing's.

## Estimate
**Astra, about 60 minutes**, plus the landing's runs. Compare: T-8043 took Opus 74 minutes with a larger Rust part; Astra's trip-figure runs since 12-20 have a median of 20 and a longest of 81 (`notes/agent-tokens.jsonl`; `landings.jsonl` holds no minutes).
Not Opus, though a wrong fare would be quiet: the open choices are settled here, and proofs 1 to 3 compare to the bit. If proof 1 can't be made to run, don't replace it with a look at totals: stop, and give the move to Opus.

VERDICT: simplest
