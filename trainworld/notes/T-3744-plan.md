# T-3744 — Fare per stop made

**Call made mid-build, 12-29 02:03 (orchestrator, to t3744):** Two reviews, both FIX: artifacts/trainworld/review/t3744-opus.md (5 points) and artifacts/trainworld/review/t3744-T-3744-code-written-20261229015734669217-neon.md (3 points), in the main folder. Check each against the code first; say where one is wrong. The orchestrator's call on Opus's simpler model: take it. A stop's discount is limited to the distance fare of the hop into that stop, and it is charged on that hop. It keeps Anita's rule (a ride never costs less than the base fare) by itself, so riders weigh, pay and see the same sum and nothing averages first and floors after. A positive amount has no limit. Where stops are unevenly spaced the discount is a little smaller than in the signed design: write that in notes/T-3744.md as the one difference, with an example in dollars. Then take out what the whole-ride floor needed (the charged undo pass, the FareWork branches it only served). For bent curves, zones and fares by city keep a floor on the ride only if a case can still go below the base, and show that case in a test; if none can, no floor. Also: point 3 (a rider aboard counts the stop they are at when they decide to stay), point 4 (ferries add only the stop amount, limited to that sailing's distance fare; master's other ferry pricing stays as it is), point 5 (each call takes its own station's multiple, as the km fares do), Neon 1 (0 km rides), 2 (no unwrap), 3 (the folded bus test). The hover text stays true. Tests: one small network with an express and a local on uneven stops, below, at and above zero: weighed, charged and shown agree to the cent; the loop goes the short way; and at 0 the arithmetic is master's. Filtered tests while building; the full suite once at the end (agent_cargo.py waits for cores). For the zero check run the typical save's riders in your tree against master's figures: 7,718,146 trips a day on the typical save (notes/landing-queue.md), to the last digit. No timed runs. Report 'Code written' again when done, Fate: left with what remains.

**Call made mid-build, 12-29 03:06 (orchestrator, to t3744):** Very good, and right to stop on the one trip. The difference is under one trip in 7.7 million, so settle what it is, not the figure: (1) master's exact value and loads hash for the typical save on YOUR base commit (master moved 40 commits since; the 7,718,146 may come from another base): if it is 7718146.6113 with the same hash, there is no difference. (2) If it differs, compare per line: if every line is within 1e-6 of master, it is the order of sums; name the place, and if zero can take master's exact path by one simple test at the top (no fare per stop anywhere: the scale is absent), do that, otherwise accept it and say so in the note. A line that moves more than that is a fault: find it. Then the rest: rebase on master, the full TypeScript tests, one game look (set -0.10 on a line with many stops: the field, the estimate, Trip Explorer's fare; undo), report. A second Opus reading of your diff runs meanwhile; its points come to you after the report.

Plan against master `88f776fa8`. All paths below are relative to `trainworld/`. Read-only review, no files changed.

## Simplest model and invariant
**Store one signed network fare. Charge it once for each intermediate stop a rider stays aboard for.**
The service already says where a train stops and the strategy says where riders board and leave. No saved counts, station lists, express classification or repairs after edits.
Keep Anita's Option A, `notes/T-3744.md:11-34,38-80,85-104,144-150`.
**One discrepancy.** `TASKS.md:116` and `DECISIONS.md:400` record her signed step as about $0.01. The design at `notes/T-3744.md:98-100,149-150` says $0.10. Use the signed $0.01, one currency price grain. I cannot verify a later instruction changing it.
Track rules added 0, removed 0. Read the existing directional stops under R18 and R49, `docs/track-rules.md:103,109`. No track edit, refusal or goal changes.

## What the player will see
In Advanced fares, directly under Transfer fare, a new Fare per stop row starts at `$0.00`. One minus click gives `−$0.01` in US dollars. A positive amount shows `+$0.01`. Players can type either sign. The row stays beside the boat prices when there are two columns, above the existing estimates and fare zones. The Money tab gains no control.
At `−$0.10`, a local making three intermediate stops costs 30 cents less than a nonstop express over the same distance, until the base fare is reached. A change halfway with one intermediate stop on each train saves 20 cents. At `+$0.25` those three stops cost 75 cents extra.
Trip Explorer includes it in the existing fare. Riders weigh it when choosing routes. Ctrl+Z and redo each make one fare edit and one recalculation.
**Zero leaves every save's figures exactly as they are**, including old saves, new games and a game whose player sets the amount back to zero. No extra field at zero.

## Exact strings
- New row, `advancedFares.perStop` — `Fare per stop`
- New input name, `advancedFares.perStopLabel` — `fare per stop`
- New hover, `advancedFares.perStopTip` — `Added to the fare for each intermediate stop a ride makes. Set below zero to discount rides that make more stops; a ride's fare never goes below the base fare.`
- Reused button names — `Less fare per stop` and `More fare per stop` (`app/src/i18n/messages/en.json:4015,4027`).
- Reused surrounding text — `Transfer fare`, `Estimated impact of fare change`, `Riders per day`, `Fares per day`, `fare`, `transfer fare` (`app/src/i18n/messages/en.json:1850,1853,1883,1890,3096-3097`).
- Raw changelog, area `fares` — `You can set a fare per stop in Advanced fares. Set it below zero to make rides with more stops cheaper.`

## Build and readers
1. **Setting.** `Fares` owns optional `perStop` in curve dollars. Read missing or invalid as zero, clamp finite values to ±US$1,000 before scaling, omit zero. Never cap it at the transfer fare or base (`app/src/game/fareCurve.ts:48-50,80-94,199`).
2. **Save.** Preserve it through curve replacement, line renumbering and load. Readers are `app/src/workers/clockEdits.ts:154-162,614-615`, `app/src/workers/clockSaveOpen.ts:43,394`, `app/src/workers/clockFares.ts:19-48,107-116`, `app/src/game/sharedSave.ts:61-63`. Add the required nested-header level (`docs/architecture.md:968-980`).
3. **Edit.** Reuse `fares` and its wide invalidation (`app/src/game/world.ts:192,754-755`, `app/src/workers/editTraits.ts:178`, `app/src/workers/clock.worker.ts:605-610`). A stop-only edit leaves the curve untouched. Extend the existing history's setting ends, recent values and equality checks (`app/src/game/fareUndo.ts:15-43,55-79`). Preserve interleaved curve, stop and border undo.
4. **Panel.** `KindFareRows` owns placement (`app/src/ui/AdvancedFares.tsx:150-169,246-250`). Reuse `Stepper` and the displayed country's or city's scale. Accept typed minus and Unicode minus, convert back once, retain the sign (`app/src/ui/widgets.tsx:123-150,159-181`, `app/src/ui/MoneyTab.tsx:339-349`, `app/src/game/currency.ts:17-38`).
5. **Estimate.** Today's estimate only compares curve points (`app/src/game/fareEstimate.ts:29-35,53-83,87-121`). Include the old and new stop amounts, estimating intermediate visits from existing passenger segment loads less boardings in its existing line loop. Apply the floor to its estimated ride. Keep the existing approximate feedback (`app/src/ui/MoneyTab.tsx:355-368`).
6. **Transport.** Snapshot and money readers already copy fares (`app/src/workers/clockDemand.ts:572`, `app/src/workers/clockMoney.ts:248`, `app/src/workers/demandClientCores.ts:422`). Include nonzero in `fareKey` for both signature readers (`app/src/workers/demandClusters.ts:469-470,485,529`). `app/src/workers/demandWorkerNet.ts:55-63` already compares the object.
7. **Scaling.** `popFares` owns the population's scale. Send signed dollars to all three APIs, including the market whose transfer fare is zero (`app/src/workers/popFares.ts:9-38,69-78`, `app/src/workers/demandWorkerTools.ts:92-133`). Keep market weighting and origin factors. Never multiply the amount by a line, boat, bus, BRT, high-speed or maglev multiple.
8. **Native figures.** `checks/figure-net.mjs:69,81-87` exports those same inputs. `sim/src/demand/network.rs:500-534,547-549,709-747` must accept and apply them, including missing zero. New-game-only `sim/src/bin/frontier.rs:327-339` stays zero.
9. **Simulation.** `FareInputs` owns the signed value, retains it across layout changes and converts it to perceived minutes once. Its graph readers are `sim/src/demand/api/solve.rs:51,86`, `sim/src/demand/everyday.rs:1679,1734`, `sim/src/demand/intercity/exports.rs:106`. Include it in `FareCurve`, already compared by `SkimKey` (`sim/src/demand/kernel/search.rs:147-156,3630-3641`).
10. **Counting.** Ordinary rides count hops minus ride legs. Use actual stopping calls in each direction and period. Exclude pass-throughs, waypoints, boarding, alighting and transfers, including free changes. Count boarding-only or alighting-only calls passed aboard. A through train's duplicated joining endpoint counts once (`sim/src/shared/mod.rs:94-103`, `sim/src/demand/kernel/search.rs:339-397`, `sim/src/demand/kernel/tests.rs:958-995`).
11. **On the edge — merged buses.** `sim/src/demand/busmerge.rs:617-633,763-774` folds real calls and chooses displayed endpoints later. Carry real stop contributions through the existing fold for expected demand, use the actual endpoints for the displayed route. A count of demand nodes alone loses stops. I am unsure exact boarding shares are available at search time. Keep the existing expected-endpoint approximation and test it explicitly.
12. **Search.** Charge the signed contribution on staying aboard through a served call, keeping the first hop free. Use the same nonnegative incremental cost in ordinary and chain search (`sim/src/demand/kernel/search.rs:2190-2242,2510-2538`). Keep crowding and ride time separate. Account for the actual clamped amount included in search when settling the fare. No negative heap edges or repeated charge on a change.
13. **Exact price.** One `FareCurve` helper prices the existing distance and zone amount above base plus the signed stops, floored at zero. Preserve today's base using endpoint scales and the largest own line multiple. Apply today's US$500 plus US$5/km ceiling after the adjustment, then paid transfers. The ceiling can still lower an exceptionally high base (`docs/track-and-service.md:3005-3012,3043-3045`). The signed hover describes the discount floor.
14. **Choice.** Use the existing backward strategy traversal and departure shares for expected stops, including forced first hops. Settle the difference once for normal and planned entry costs (`sim/src/demand/kernel/search.rs:1008-1041,1387-1460`). Enable km and limit work when needed even on straight curves (`sim/src/demand/api/fares.rs:109-151,220-233`).
15. **Income.** `FareWork` owns distribution for ordinary, everyday and combined market loads (`sim/src/demand/kernel/assign.rs:209-249,426-429`, `sim/src/demand/everyday/assign.rs:124,157-158`, `sim/src/demand/intercity/pass.rs:301-316`). Spread the final non-base charge by weighted km, preserving zone-run allocation and free-transfer refunds. A discount cannot make any line's non-base income negative. With zero weighted km use ordinary ridden km for a surcharge. Do not silently drop it.
16. **Zones and ferries.** `ZoneWork` owns run prices and free changes (`sim/src/demand/kernel/fare_zones.rs:86-99,179-214,419-478`). Keep passed fare zones out of stop counts. Ferry fans price and assign their own sailing separately (`sim/src/demand/kernel/fans.rs:57-98,327-350`, `sim/src/demand/everyday/assign.rs:283-306`). Use the same stop rule there without discounting money by the ferry time weight.
17. **Domestic and international trips.** Both use the market (`sim/src/demand/intercity/api.rs:134`). `fare_col` must include the adjusted amount before income-group weighting, for `sim/src/demand/intercity/pass.rs:385` and `sim/src/demand/intercity/market_trip.rs:270`. Keep market transfers free. No change to domestic trip generation (`sim/src/demand/intercity.rs:112-118`).
18. **Explorer.** Price each displayed route once using its own served calls, floor and limit (`sim/src/demand/trip.rs:324-397,457-511`). Existing readers `app/src/game/trip.ts:272,500-517,619-621` already separate fare and transfer fare. No new term or wire column.

## Deletes
Remove the curve-only assumption in fare history and the transfer-last description in `docs/ui-panels.md:1011-1015`. No system replaced, old-save branch, stored stop counts or second pricing model.

## Edit time and derived state
No new persistent derived state. Reuse existing period invalidation, graph construction, destination scratch and line estimate loops. No whole-save scan per preview or world scan inside a stop, line or pair loop. At zero skip stop arrays, traversal, search arithmetic and extra limit work. Preserve operation order and cache reuse.

## Production files
- `app/src/game/fareCurve.ts#Fares#perStopFare#tidyPerStop` (last two new)
- `app/src/game/world.ts#setFarePerStop` (new)
- `app/src/game/fareUndo.ts#Ends#what#isNow#send#canUndoFares#changeFarePerStop` (last new)
- `app/src/game/fareEstimate.ts#pending#noteFareEdit#curveChange#estimateFares`
- `app/src/game/sharedSave.ts#FIELDS`
- `app/src/ui/AdvancedFares.tsx#KindFareRows#Panel#FarePerStopRow` (last new)
- `app/src/i18n/messages/en.json`, `app/src/i18n/context.json`
- `app/src/workers/protocolEdits.ts#EditOp`, `app/src/workers/protocolState.ts#MoneyState`, `app/src/workers/saveFile.ts#SaveHeader`
- `app/src/workers/protocolDemand.ts#NetworkSnapshot`, `app/src/workers/demandProtocol.ts#DemandNetwork`, `app/src/workers/demandClientCores.ts#Service`
- `app/src/workers/clockFares.ts#loadFares`, `app/src/workers/clockEdits.ts#applyInner`, `app/src/workers/demandClusters.ts#fareKey`
- `app/src/workers/popFares.ts#popFares`, `app/src/workers/demandWorkerTools.ts#setUpPops`
- `sim/save-levels/T-3744.level` (new)
- `sim/src/demand/api/fares.rs#FareInputs#clear_layout#set_per_stop#put#limit_on` (setter new)
- `sim/src/demand/api/setup.rs#set_per_stop`, `sim/src/demand/everyday.rs#set_per_stop`, `sim/src/demand/intercity/exports.rs#set_per_stop` (all new)
- `sim/src/demand/network.rs#PopFares#setters#every_input_is_taken_or_refused`
- `sim/src/demand/kernel/search.rs#Graph#FareCurve#build_graph#Search#run#chain_step#DestSearch#run_by#trip_stops#stop_adjustment` (last two new)
- `sim/src/demand/kernel/assign.rs#FareWork#needed#spread#board_extra_in`, `sim/src/demand/kernel/fare_zones.rs#spread#spread_in`
- `sim/src/demand/kernel/fans.rs#FanCosts#new#add_rides`, `sim/src/demand/everyday/assign.rs#add_fan_rides`
- `sim/src/demand/busmerge.rs#Fold#in_hop#map_legs`, `sim/src/demand/trip.rs#routes#walk`, `sim/src/demand/intercity/setup.rs#fare_col`
- `sim/src/demand/kernel/tests.rs#trip_limit_agrees_in_choice_income_and_routes#split_line_rides_through_carry_on_end#fare_per_stop` (last new)
- `sim/src/demand/api/tests.rs#fare_limit_skips_ordinary_networks`, `sim/src/demand/intercity/tests.rs#income_groups_weigh_the_limited_fare`
- `app/src/workers/lineFaresSave.test.ts#*`, `app/src/workers/demandKept.test.ts#network`
- `SPEC.md`, `docs/track-and-service.md`, `docs/demand-mode.md`, `docs/ui-panels.md`, `wiki/fares.md`, `wiki/read/fares.md`, `changelog/next.json`

## Done, fixtures and estimate
- **Split by landing.** This exceeds one 90-minute run. Gemini Neon, first the kernel and accounting, then population APIs and market, folded buses and ferry paths, then the saved setting, UI and docs. Keep zero throughout until the last landing. Allow 80–90 minutes each. Comparable scope in `notes/landings.jsonl:845,1343` was 412 and 306 added lines. Elapsed launch-to-landing times include waiting, so the estimate is uncertain.
- Copy `common_test_net` and the fare fixtures at `sim/src/demand/kernel/tests.rs:25,335,403,536,682,958,3128-3186`. Cite `docs/track-and-service.md:2899` “Fares and the ledgers”. Prove 0/3/2 stops, both signs, express choice, asymmetric and through runs, all modes including cable cars and maglev, mixed zones, zero multiples, floor, limit, extreme discounts and nonnegative reconciled income.
- Extend `sim/src/demand/intercity/tests.rs:3237` for domestic and international factors. Exercise both signs and reset through the APIs. Run the full suite with the new nonzero cases enabled and again at default. Stop on a changed existing expectation or a zero-setting figure difference against master in the same run.
- From the maps root run `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, `node trainworld/checks/ts-test.mjs`, `venv/Scripts/python.exe trainworld/tools/wiki_build.py`, `node trainworld/checks/gates.mjs`.
- Budget “Trip figures, sim” plus one UI game run and screenshot. Use `checks/player-saves.json:2-6` on the worker's port. Verify placement, signs, estimates, undo/redo, save/reload and reset. Landing owns figure comparisons on both player saves. No worker benchmarks.
- No master game result measured here. `tools/worker_allowlist.py:911-930` could not complete its command checks because the read-only environment had no usable temporary directory. Worker permissions remain unverified.

VERDICT: simplest
