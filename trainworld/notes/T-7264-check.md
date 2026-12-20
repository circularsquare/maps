**Plan check, T-7264 (walking transfer dots from 2 km away)**

The plan is the right model and its diagnosis holds against the code. It needs four fixes before building: one shared mapping instead of a second copy, the reversed station order on the way back, two existing tests to update, and the cousin readers.

**Diagnosis, checked against master: confirmed**
- `demandPack.ts:83-84` turns an asymmetric exact line's return run into its own layout row, with id `"<id>:back"` and `backOf`. `demandPack.ts:163` keeps `backOf` on that row.
- `demandQueries.ts:1058` runs `Number(id)` on every layout row and ignores `backOf`, so a return run's route nodes get NaN for their line.
- `boarding.rs:638-639` casts with `c[0] as u32` and `c[3] as u32`. In Rust, NaN cast that way becomes 0. So a transfer from or onto a return run becomes Line 0, run 0, stop i.
- `pulses()` (`boarding.rs:1057-1060`) then measures the walk from Line 0's stop. No distance limit applies. `transferBubbles.ts:156-205` draws it.
- This also has a second effect the diagnosis doesn't mention. Transfers onto a return run are keyed to Line 0's platforms, so Line 0's crowd timing gets fake feeders. Line 0's share key also changes whenever those fake feeders change (`hour.rs:124-133`).
- The order matches: `demandClientCores.ts:197` says `backRun` is in travel order, so the back row's stop i is the simulation's run 1 stop i. The plan's `[Number(backOf), 1, i]` for i < n is correct. Skipping i >= n is safe: the back row's own run 1 is switched off (`SPAN_PASS`, `demandPack.ts:37`).
- The second cause also holds. `clockFeeds.ts:57-78` only sends transfers again when `demandView` changes, while `stop_node()` reads the live stops.

**1. Simpler model**

VERDICT: simplest

Storing the station pair a transfer joins and comparing it with the live stops is the "store once" model. It fixes both causes with no repair step and no distance cap. The line, run and stop must stay, because `pulses()` needs the train times from that account. Two notes:
- The `at` table should not be built again inside `platformTransfersAt`. `routeNodes()` (`demandQueries.ts:191-198`) already maps each route node to its station, including `back` and the reversed order of run 1. Teach `routeNodes` about `backOf` (parent line, run 1, stop k) and have `platformTransfersAt` read line, run, stop and station from it. That keeps one copy of the rule and fixes the cousins listed under 5.
- Whether the Rust refusal of non-finite values is needed is on the edge. With the source fixed and the node check in place, a coerced row can no longer draw anything. Keep it only as a one-line guard.

**2. Edit time**

Edit time ok. `platformTransfersAt` runs once per demand view that has settled, not per edit. `pulses()` adds two integer comparisons per feeder.

**3. Derived state**

Derived state: none. `from_node` and `to_node` are a stamp taken when demand was worked out. They are compared, never repaired.

**4. What the player sees**

Visible: as asked. Return-run transfers now walk from the right platform. After a stop edit, the dots for the edited stops stop until demand settles again. Those riders then count as steady arrivals instead.

**4b. Limits**

Limits: ok. No speed or memory number, no penalty removed, no track rule rows.

**5. Gaps**
- **Station order on run 1.** The plan says to take the node ids "from solve.layout stops/back". Run 1's stop j is `back?.[n-1-j] ?? stops[n-1-j]`, reversed, as `routeNodes` already does. Building it again by hand risks using `stops[j]`. That would suppress every valid run 1 dot without anyone noticing, because the comparison would always fail. Using `routeNodes` closes this.
- **Existing tests send the old 7-number format.** `boarding/tests.rs:1015` and `wasm/trip_memo.rs:209` call `set_transfers` with 7 numbers per pair. With 9, `chunks_exact(9)` reads them wrongly. The plan names neither test.
- **Doc comments on the packed format** need the two new numbers: `demand.ts:776-778`, `protocolEdits.ts:503-504`, `demandQueries.ts:1047-1049`, `boarding.rs:632-634`.
- **Cousin readers with the same fault.** `transfersAt` (`demandQueries.ts:1008-1024`), `tripAt` (`:1103`) and `marketTripAt` (`:1132`) take `line` from `routeNodes`. For a return run that is `"12:back"`, which matches no real line. The complex transfers panel and the trip explorer would show or drop return-run legs wrongly. If `routeNodes` handles `backOf`, all of these are fixed with no extra work.
- **Node ids in a Float32Array** are exact only up to 2^24 (about 16.7 million). Today's `pulseFrom` has the same limit, so the risk isn't new. The only change is that the comparison would hide a dot instead of drawing it in the wrong place.
- **The screenshot test** on her São Paulo save should pick a return-run transfer that does exist and confirm its dot still shows. Checking only that the false trail is gone would also pass if every dot vanished.

**6. Goals**

The task has no goal tag, and T-6017 touches none of these files.

Goals: none further away. The plan adds no refusal and no rollback.

**Fixes to make before building**
1. Build the mapping from route node to line, run, stop and station in `routeNodes()`, with `backOf` rows mapped to the parent line, run 1, stop k for k < n. Have `platformTransfersAt` read it.
2. Take run 1's station in reversed order: `back?.[n-1-j] ?? stops[n-1-j]`.
3. Update the 7-number calls in `boarding/tests.rs:1015` and `wasm/trip_memo.rs:209`, and the four doc comments.
4. In the screenshot test, also confirm a real return-run transfer still draws.

VERDICT: PASS (with fixes)

CHECK: PASS WITH FIXES
