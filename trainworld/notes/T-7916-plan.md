# T-7916: the loading card's time left stops jumping
Approved by Anita 12-27 ("loading card: okay yes"). Why, and the measurements: notes/load-time-left-plan.md ("Step A"). Third version, after notes/T-7916-check.md. Paths start at `trainworld/`; `workers/` and `game/` are in `trainworld/app/src/`. Every step is settled;
if the code disagrees with one, stop and report it.

## The rule
**Time left = what is left of opening the save + for each pass still to run, the busiest worker's unfinished pieces + 0.5 s.** A piece is one city's commutes, one city's everyday trips, or one connected group's trips between cities, for one of the five periods. It
counts at its guessed size times this load's own speed, and once it has run, at the time it last took. Exceptions: a piece the calculation says will rest counts zero in that pass and the ones after; an old save's conversion keeps its own counted bar. Why nothing
simpler: on player-big the opening and pass 1 take 160 s of the 405, and today's rule has only a guess until they end.

## What the player will see
Figures are from replaying 16 logged loads with exactly this rule (table below), starting at speed 1.
- **Card appears:** "Loading 0%" and no time for the first seconds, until the save's stations are read. Then a time at once; today a game never loaded in this browser waits for the network (10-34 s on big saves). The bar stops at half, as now.
- **During pass 1:** the time falls with the clock and is corrected by every finished piece. It can still go back up: by at most 36 s on player-big (97 today), 64 s on Belgrade's 8 minute load (50 today), 20 s or less on the others.
- **After pass 1:** within a quarter of the truth on 13 of 16; Shanghai reads 1.5 times, two loads of 9 and 14 s over twice. On player-big 205 s are shown with 243 left. The bar may go past half.
- **At the end:** near zero when the card goes. Under 30 s is not shown while over a minute is left in any of the 16.
- **A slow laptop or phone:** the first load in a browser starts too low and climbs during pass 1. Later ones start at the last load's speed, as today's estimate does.
- **An edit during the load:** the card's time doesn't change and the card goes on time (T-7944). An edit in the first 40%, from the first moment on, restarts the calculation; then the time goes up once, because the work really starts again.
- After the card, the status tag's time comes from the same rule, to the last pass.
**No "hold still in place of rising":** the time stood still for up to 54 s for no better average, and it goes against her 12-11 choice (DECISIONS T-6202: "just show our best estimate of remaining time").

## The replay, which the build must match
Rule / today, `load-time-left/replay7.mjs` with `rule3.json`. "Start" is the first time shown over the real time left at that moment (the rule's comes earlier than today's); "average miss" is from the end of pass 1 on.
| Load | took s | start | after pass 1 | average miss | biggest rise s |
|---|---|---|---|---|---|
| player-big (j-big) | 405 | 0.86 / 1.56 | 0.84 / 0.63 | 17% / 41% | 36 / 97 |
| New York (bob) (a-bob) | 66 | 1.01 / 1.77 | 0.97 / 2.37 | 9% / 21% | 6 / 3 |
| Egypt off (j-egypt-off) | 115 | 0.96 / 2.30 | 0.99 / 3.19 | 8% / 37% | 4 / 14 |
| bob, 1 worker (j-bob1) | 146 | 1.01 / 1.46 | 1.07 / 0.95 | 8% / 36% | 14 / 15 |
| six off (j-six-off) | 124 | 1.22 / 2.89 | 0.95 / 0.83 | 3% / 32% | 4 / 15 |
| 13 zones (j-13zones) | 105 | 0.91 / 1.39 | 1.22 / 0.92 | 18% / 60% | 15 / 25 |
| Belgrade (a-belgrade) | 510 | 1.72 / 2.52 | 0.86 / 0.81 | 10% / 24% | 64 / 50 |
| Shanghai (a-shanghai) | 68 | 1.15 / 1.32 | 1.54 / 1.27 | 27% / 60% | 20 / 0 |
| game 324 (a-game324) | 80 | 0.90 / 2.52 | 0.94 / 0.71 | 6% / 27% | 16 / 13 |
| na383 (a-na383) | 118 | 0.68 / 1.56 | 1.12 / 1.30 | 12% / 60% | 14 / 0 |
| Osaka (a-osa) | 76 | 1.22 / 1.66 | 0.97 / 1.31 | 5% / 44% | 4 / 0 |
| typical (a-typical) | 26 | 0.69 / 4.24 | 1.01 / 1.07 | 3% / 12% | 0 / 0 |
| Sao Paulo (a-saopaulo) | 12 | 1.24 / 10.45 | 1.09 / 1.04 | too short | 0 / 0 |
| Delhi (a-delhi) | 9 | 1.14 / 0.34 | 2.18 / 20.61 | too short | 2 / 56 |
| world 73 (a-world73) | 28 | 1.31 / 3.62 | 0.96 / 0.75 | 6% / 38% | 0 / 3 |
| Vienna (a-vienna) | 14 | 2.07 / 10.18 | 2.39 / 38.43 | too short | 0 / 0 |

## Formula and constants
Fitted on nine loads: typical, Sao Paulo, Shanghai, Delhi, game 324, world 73, Osaka, Vienna, na383 (3 workers). Constants: `artifacts/trainworld/load-time-left/rule3.json`; the rule in code: `replay7.mjs` there.
- **Size of a city**, ms over five periods: `0.0028 x stations x R + 5.5 x stations x sqrt(served trips in millions)`. `stations`: those whose `zoneAt` is the city. `R`: 2 x the line stops within its reach (step 2). Commutes 0.69 of it, everyday 0.31.
- **Size of a group**: `0.00268 x its stations x 2 x its line stops`.
- **Per period**: size x `PERIOD_COST[q]` / their sum. **Speed**, one for cities and one for between cities, over pass-1 pieces: `(ran + 0.2 x all x start) / (guess of those that ran + 0.2 x all)`, `all` being every pass-1 guess of that kind.
- **Start speed**: one number in localStorage, `anitabuilder-load-speed-v1`, 1 when there is none. Written when a game's load ends with a whole calculation of its own over 10 s (`PACE_SOLVE_MS`, the conditions `rememberPace` has now): the time of all pass-1 pieces over
  their guesses at speed 1, kept within 0.5 to 5. It does not scale the opening. Replayed with every other load as "the last one": the average miss before pass 1 ends is 25% (22 always starting at 1) on the fitting machine, 25% (37) on one 2 times slower, 25% (50) on
  one 4 times slower.
- **Passes** cost 1, 0.77, 0.57 of pass 1. Pass 4 (status tag only, after the card): 0.46, the mean of two logs (0.59, 0.33), not part of the fit; say so in the comment.
- **A piece in pass r**: its last time, or guess x speed before it has run, times `share[r] / share[k]`; `k` is the later of its last pass run and the last pass whose rest answer is in (step 8), at most 2. If it last ran before the pass in hand, also times `(is +
  w)/(was + w)`: this pass's times over the same pieces' times one pass earlier, `w` = 0.2 x pass 1's total. Resting pieces are left out of `is` and `was`.
- **Piece in hand**: take the time since that worker's last finished piece (or the pass's start) off its sum, at most the largest unfinished piece of the period it is in. No order of pieces is needed.
- **Opening**: `2 s + 0.32 s x cities + 6 s x line stops / 1000` from the save's stations arriving, minus the time gone, never under the downloads' own time left (`dataLeft`'s download half, kept). It ends at the first finished piece.
Known and accepted: the middle of pass 1 on a big save reads low (0.6 of the truth), a first opening reads long (Belgrade 1.7 times), small loads miss by more in percent. Don't tune these.

## Steps
1. **`game/loadLeft.ts` (new, pure, no text or signals):** `loadLeft(sizes, plan, tally, start, to, now)` with the constants, and the tally of a solve's finished pieces. The one place the rule lives.
2. **Sizes on the page, `workers/demandLoadModel.ts` `loadSizes(svc, zones, trips)` (new):** a line reaches a city from the first to the last of its stops that has the city in `marketZonesNear` (only `zones`), plus one stop each side. Groups: join the stations of a
   line, and stations sharing a city of `zones`. Trips from `packs.guessTrips`. A working version: `artifacts/trainworld/load-time-left/page-sizes.ts` (up to 66 ms on 8,500 stations). Keep the last result by network and zones.
3. **The start, before the network:** `TrackApi.save_line_stops` (new, beside `save_stations` in `sim/src/track/wasm/saves.rs`): per line its stop count, then each stop's place in `save_stations`' order. `workers/clockSaveOpen.ts` sends it as `lines` in `stationsAhead`;
   `activeStations` must drop inactive cities' stations from both alike. Pass it on through `protocolState.ts`, `clockClient.ts`, `main.ts` and `demandClient.ts` to `demandClientPacks.ts` `stationsAhead`, which keeps it for the bars. **Leave the service it builds with
   `lines: []`**: other readers take that as "no network yet". Bus lines have no stops there and count from the network on.
4. **The worker's own plan:** for a barrier solve that isn't `only`, `setupWork` sends one message, `pieces`: every piece this worker will run (cluster number, city or none, everyday or not, period; not those kept by `c.reuse`) and each group's stations and route nodes.
   **It replaces the page's guess for that worker, whole**: its groups and who runs what. City sizes stay the page's. Nothing is matched by overlap: until a worker's plan is in, its pieces are the page's groups, dealt by `holding.solver(unit)[q]` (`memCtrl.periodsOf`
   without a holding plan). **What the time does then:** nothing a player notices. The page's groups had the workers' stations in all 16 logs and their stops in 15 (Sao Paulo's one group 21% short), and the start figure moves by 0-2 s. Where the page joined two groups
   wrongly it steps once, down if they were too large and up if too small, before pass 1 and with the bar under half.
5. **Finished pieces:** one message, `pass`: version, round, period, cluster number, city or none, everyday or not, ms. Sent in `demandWorkerSolve.ts` `step()` where it calls `addPass`, for the same solves as step 4. One that isn't in the plan is added to it.
6. **Page:** `demandClientSolve.ts` `receive()` puts both messages in the solve's tally (on `Solve`, `demandClientCores.ts`), matched by `version`. When workers are dealt again, a worker's plan is dropped until it sends a new one.
7. **Readers**, `demandProgress.ts`: the card (`jobProgress`, to `HOLD_ROUND`), `solveLeft` and zone bars (`zoneProgress`, to `ROUNDS`), and `restarts()` in `demandClientSolve.ts` for a barrier solve (to `ROUNDS`; `unitsLeft` stays for edits). The card counts the
   solve's own network (`s.svc`), never `latest()`, so a waiting edit changes nothing. "Measured" = pass 1 is in and every pack is open, as now.
8. **"Nothing left to do", last:** steps 1-7 work without it; get them running first. In `sim/`, `rests(q, total) -> bool` on `DemandApi`, `EverydayApi` and `IntercityApi`, all `&self`: true when the next crowding pass would be skipped. Each kind's skip condition moves
   into one function that both `rests` and `crowd_*` call; `settled` splits into the comparison and the write to `seen`, which only `crowd_*` does. `rests` puts the totals through the same `fold.in_total(total)` first as `crowd_with_external`. In the worker,
   `runBarrier` asks for its own pieces of the finished pass, per group and period, as soon as every partner's loads are in `inbox`: after each unit and after the `go` wait, once each. It sends one message, `rests`: version, round, cluster number, period, and which of
   its pieces rest (none is an answer too). **Cost:** one adding-up of loads and one crowding check per piece and pass, under 1% of a pass (reasoned, not measured). Edits never reach it: `runBarrier` runs only for a load, a zone opened, or the same network solved whole
   again. **Why it is worth it:** without it the average miss after pass 1 is 31% on player-big and 28% on Belgrade (17 and 10 with it, 41 and 24 today).

## Deletes
`SOLVE_FIT`, `SOLVE_FIT_WORKERS`, `solveModelMs`, `solveMs`, `SOLVE_MS`, `solveRate`, `passesLeft`, `Pace`, `LOAD_PACE`, `loadPace`, `rememberPace`, `FIRST_PACE`, `LATER_GUESS`, `LATE_RATE_GUESS`, `lateRateOf`, `LOAD_TAIL_MS`, `lateRate` in `editLeft.ts`, `later` in the
solve message and `setupWork`, the `*Late` fields of `work` and of `WorkPart` (`game/demand.ts`; no edit's solve sets them), `lastWait` as the card's figure. Stay: `lastWait`/`rememberWait` (Settings' "a load takes about"), `waitOn`, `PACE_SOLVE_MS`, `leftOf`,
`tickWait`, `barPlace`, `GUESS_TOP`, `dataLeft` for a zone opened on its own.

## Traps
- **Edits must not get slower.** `zoneProgress` works out `unsent` on every call: make it lazy, only when a listed zone needs it, or every edit pays for `loadSizes`.
- **A group solved ahead** (`s.ahead`): the workers finish all its passes before the rest. When it ends the card, count only its pieces and its rounds (`s.got.clusterRes`). For the tag, add both parts.
- **`rests` must not write**, and each kind keeps its own condition: `IntercityApi`'s differs (`st.round == 0`), `DemandApi`'s sits under `sz.is_some()`.
- A new solve starts a new tally. A new game has no `stationsAhead`: sizes are zero and the opening counts from the job's start.

## Edit time, derived state, goals
Edit time: an edit's solve sends none of the three messages; the lazy `unsent` takes work away. Derived state: the tally and the workers' plans on the running solve, gone with it, the last `loadSizes`, and the one stored speed. The browser key
`anitabuilder-load-pace-v2` is no longer read. Goals: none made less true.

## Tests and budget
Budget rows: **App logic** (typecheck + 1 game run showing the fix, no benchmarks) and **Trip figures, sim** (Rust tests, without `--full`). No rider or route figure may change; test 4 proves it, asked for by the orchestrator on top of the row.
1. `workers/demandKept.test.ts` (its heading, docs/demand-runtime.md "Solving clusters"): approved changes, because the time is now known from the first moment. Its helper `ran(share)` sets `sentAt` from `loadLeft` in place of a made-up `work`.
   - "an edit during a load sends nothing": **old**, after two passes with no time known, 1 solve sent and the edit held. **New**, the same result, for a load past 40% (`ran(0.5)` before the edit).
   - "the edit waits for the load" (a worker out of memory): **old**, held after one pass with no time known. **New**, the same result, with `ran(0.5)` before the edit.
   - Same setup line, nothing expected differently, in "its zone refined aside before the load has shown anything". Added to the 40% loop: an edit before any piece has run starts the load again (2 solves sent, `restartFrom` set).
2. `checks/load-bar-model.mjs` (docs/ui-panels.md "Every wait's time left is worked out fresh"): its pass, pace, late-blend and "NY card" parts become `loadLeft`: the start equals the guess; a finished piece moves the speed; a worker's plan replaces the guess; a resting
   piece is zero; the stored speed sets the start and stays within 0.5 to 5; the last piece done gives zero. Bar and edit parts stay. Baseline on master a7649003e: all 27 lines pass. `demandKept.test.ts` passes there too.
3. Rust, beside `save_bus_points_are_the_loaded_bus_routes`: `save_line_stops` names the stations the loaded lines stop at; empty for bytes that aren't a save. Its comment cites docs/architecture.md "Loading, panics and memory".
4. Rust, `rests`: on a small network, for each of the three kinds, a yes means the next `crowd_with_external` leaves every load the same to the bit, and a no (a crowded network) means it changes them (`demand/api/tests.rs`, `demand/intercity/tests.rs`;
   docs/demand-runtime.md "Solving clusters"). **Riders unchanged:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py figures --player typical --rounds 3`, tree against master: `loads hash` and `market loads hash` equal.
5. One-off, in `artifacts/trainworld/scratch/<tree>/`, only reading from `load-time-left/`: run `loadLeft` at start speed 1 over the 16 logs. The logs hold no rest answers: read them off the piece times, as `idle` in replay7 does. The table above, within 2 s and 0.02; second by second: `node replay7.mjs rule3.json 1 j-big.json` (run in `load-time-left/`).
6. Game run: the typical save, the card's time each second against the real end. player-big (7 min) is the orchestrator's, before landing. Tree WASM: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`; tests: the same script with `test`.

## Docs, changelog, strings
- `docs/ui-panels.md` "Every wait's time left is worked out fresh"; `docs/demand-runtime.md` "A newer edit stops a whole solve under 40% done" (a load's time left is known from the start); `docs/architecture.md` "Loading, panics and memory" (`stationsAhead` has the
  lines' stops); `docs/code-map.md`.
- Changelog, area `demand`, `--fix`: "the time left while a save loads no longer jumps between seconds and minutes". Player strings: **none new or changed**.

## Order and size
- Lands after **t7790**; shared with it: `demandProtocol.ts`, `docs/code-map.md`, `changelog/next.json` and `intercity/exports.rs`, in other places. t7964 has `clockClient.ts` open (`#previewEdge`, another function), t8001 `docs/ui-panels.md`.
- About 550 lines changed, half of them deletes and tests. One Opus agent, 105 minutes: a wrong skip condition changes riders quietly (T-7944, same files, took 86 for 150 lines; T-6202 21 for 440). VERDICT: simplest

## Production files
trainworld/app/src/game/loadLeft.ts (new)
trainworld/app/src/game/loadBarCore.ts
trainworld/app/src/game/loadBar.ts
trainworld/app/src/game/editLeft.ts
trainworld/app/src/game/demand.ts
trainworld/app/src/game/loading.ts
trainworld/app/src/main.ts
trainworld/app/src/workers/clockSaveOpen.ts
trainworld/app/src/workers/clockClient.ts
trainworld/app/src/workers/protocolState.ts
trainworld/app/src/workers/demandProtocol.ts
trainworld/app/src/workers/demandClient.ts
trainworld/app/src/workers/demandClientCores.ts
trainworld/app/src/workers/demandClientPacks.ts
trainworld/app/src/workers/demandClientSolve.ts
trainworld/app/src/workers/demandLoadModel.ts
trainworld/app/src/workers/demandProgress.ts
trainworld/app/src/workers/demandWorkerPlan.ts
trainworld/app/src/workers/demandWorkerSolve.ts
trainworld/app/src/workers/demandWorkerState.ts
trainworld/app/src/workers/demandKept.test.ts
trainworld/sim/src/demand/kernel/stalls.rs
trainworld/sim/src/demand/api/solve.rs
trainworld/sim/src/demand/api/tests.rs
trainworld/sim/src/demand/everyday.rs
trainworld/sim/src/demand/intercity/exports.rs
trainworld/sim/src/demand/intercity/tests.rs
trainworld/sim/src/track/wasm/saves.rs
trainworld/sim/src/track/wasm/streets_rework_tests.rs
trainworld/checks/load-bar-model.mjs
trainworld/docs/ui-panels.md
trainworld/docs/demand-runtime.md
trainworld/docs/architecture.md
trainworld/docs/code-map.md
trainworld/changelog/next.json

## Added while building, agreed (12-27, orchestrator)

While the game isn't in yet and nothing has moved for 20 s, "No progress for 20 s" takes the time left's place; the time comes back with the
next progress. This replaces T-7937's plan, which had that line only while there was no time left to show: with a dead connection the card
would go on saying "About 20 s left". Once the game is in, the line doesn't show.
