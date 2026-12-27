# T-7916: the loading card's time left stops jumping
Approved by Anita 12-27 ("loading card: okay yes"). Why, and the measurements: notes/load-time-left-plan.md ("Step A"). Second version, after notes/T-7916-check.md.
Paths start at `trainworld/`; `workers/` and `game/` are in `trainworld/app/src/`. Every step is settled; if the code disagrees with one, stop and report it.

## The rule
**Time left = what is left of opening the save + for each pass still to run, the busiest worker's unfinished pieces + 0.5 s.** A piece is one city's commutes, one city's everyday trips, or one connected
group's trips between cities, for one of the five periods. It counts at its guessed size times this load's own speed, and once it has run, at the time it last took. Every pass still to run counts every piece.
One exception: an old save's conversion keeps its own counted bar. Why nothing simpler: on player-big the opening and pass 1 take 160 s of the 405, and today's rule has only a guess until they end.

## What the player will see
Figures are from replaying 12 logged loads with exactly this rule.
- **Card appears:** "Loading 0%" and no time for the first seconds, until the save's stations are read. Then a time at once; today a game never loaded in this browser waits for the network (10-34 s on big saves). The bar stops at half, as now.
- **During pass 1:** the time falls with the clock and is corrected by every finished piece. It can still go back up: by at most 13 s on player-big (97 today), 67 s on Belgrade's 8 minute load (50 today), 20 s or less on the other ten.
- **After pass 1:** within a quarter of the truth on 9 of 12. The others: player-big 0.66 (160 s shown with 243 left; 0.63 today), game 324 0.72 (0.71 today), Shanghai 1.35. The bar may go past half.
- **At the end:** near zero when the card goes. Under 30 s is never shown while over a minute is left.
- **An edit during the load:** the card's time doesn't change and the card goes on time (T-7944). An edit in the first 40%, from the first moment on, restarts the calculation; then the time goes up once, because the work really starts again.
- After the card, the status tag's time comes from the same rule, to the last pass.

**Left out on purpose, and what that costs.** The calculation skips a piece where nothing is crowded or little moved, and could say so ahead; that needs changes in `sim/src/demand/`, so it is not built. Without it the time after pass 1 reads lower
on player-big (0.66, with it 0.84), Egypt off (0.82, 0.99), six off (0.80, 0.95) and game 324 (0.72, 0.94), and the average miss from there on is larger: 31% against 17 on player-big (41 today), 28% against 10 on Belgrade (24 today).
**No "hold still in place of rising":** the time stood still for up to 54 s for no better average, and it goes against her 12-11 choice (DECISIONS T-6202: "just show our best estimate of remaining time").

## Formula and constants
Fitted on nine loads: typical, Sao Paulo, Shanghai, Delhi, game 324, world 73, Osaka, Vienna, na383 (3 workers). Constants: `artifacts/trainworld/scratch/t7916-plan/rule-norest.json`; the rule in code: `artifacts/trainworld/load-time-left/replay7.mjs`.
- **Size of a city**, ms over five periods: `0.0028 x stations x R + 5.5 x stations x sqrt(served trips in millions)`. `stations`: those whose `zoneAt` is the city. `R`: 2 x the line stops within its reach (step 2). Commutes 0.69 of it, everyday 0.31.
- **Size of a group**: `0.00268 x its stations x 2 x its line stops`.
- **Per period**: size x `PERIOD_COST[q]` / their sum. **Speed**, one for cities and one for between cities, over pass-1 pieces: `(ran + 0.2 x all) / (guess of those that ran + 0.2 x all)`, `all` being every pass-1 guess of that kind. It is 1 at the start.
- **Passes** cost 1, 0.77, 0.57 of pass 1. Pass 4 (status tag only, after the card): 0.46, the mean of two logs (0.59, 0.33), not part of the fit; say so in the comment.
- **A piece in pass r**: its last time x `share[r] / share[its last pass]`, or guess x speed x `share[r]` before it has run. If it last ran before the pass in hand, also times `(is + w)/(was + w)`: this pass's times over the same pieces' times one pass
  earlier, `w` = 0.2 x pass 1's total. A piece that took under 5% of its pass-1 time was skipped by the calculation: leave it out of `is` and `was`.
- **Piece in hand**: take the time since that worker's last finished piece (or the pass's start) off its sum, at most the largest unfinished piece of the period it is in. No order of pieces is needed.
- **Opening**: `2 s + 0.32 s x cities + 6 s x line stops / 1000` from the save's stations arriving, minus the time gone, never under the downloads' own time left (`dataLeft`'s download half, kept). It ends at the first finished piece.

Known and accepted: the middle of pass 1 on a big save reads low (0.6 of the truth), a first opening reads long (Belgrade 1.7 times), small loads miss by more in percent. Don't tune these.

## Steps
1. **`game/loadLeft.ts` (new, pure, no text or signals):** `loadLeft(sizes, plan, tally, to, now)` with the constants, and the tally of a solve's finished pieces. The one place the rule lives.
2. **Sizes on the page, `workers/demandLoadModel.ts` `loadSizes(svc, zones, trips)` (new):** a line reaches a city from the first to the last of its stops that has the city in `marketZonesNear` (only `zones`), plus one stop each side. Groups: join the stations of
   a line, and stations sharing a city of `zones`. Trips from `packs.guessTrips`. A working version: `artifacts/trainworld/load-time-left/page-sizes.ts` (up to 66 ms on 8,500 stations). Keep the last result by network and zones.
3. **The start, before the network:** `TrackApi.save_line_stops` (new, beside `save_stations` in `sim/src/track/wasm/saves.rs`): per line its stop count, then each stop's place in `save_stations`' order. `workers/clockSaveOpen.ts` sends it as `lines` in
   `stationsAhead`; `activeStations` must drop inactive cities' stations from both alike. Pass it on through `protocolState.ts`, `clockClient.ts`, `main.ts` and `demandClient.ts` to `demandClientPacks.ts` `stationsAhead`, which keeps it for the bars.
   **Leave the service it builds with `lines: []`**: other readers take that as "no network yet". Bus lines have no stops there and count from the network on.
4. **The worker's own plan:** for a barrier solve that isn't `only`, `setupWork` sends one message, `pieces`: every piece this worker will run (cluster number, city or none, everyday or not, period; not those kept by `c.reuse`) and each group's stations and route
   nodes. **It replaces the page's guess for that worker, whole**: its groups and who runs what. City sizes stay the page's. Nothing is matched by overlap: until a worker's plan is in, its pieces are the page's groups, dealt by `holding.solver(unit)[q]`
   (`memCtrl.periodsOf` without a holding plan). **What the time does then:** nothing a player notices. The page's groups had the workers' stations in all 16 logs and their stops in 15 (Sao Paulo's one group 21% short), and the start figure moves by 0-2 s. Where the
   page joined two groups wrongly it steps once, down if they were too large and up if too small, before pass 1 and with the bar under half.
5. **Finished pieces:** one message, `pass`: version, round, period, cluster number, city or none, everyday or not, ms. Sent in `demandWorkerSolve.ts` `step()` where it calls `addPass`, for the same solves as step 4. One that isn't in the plan is added to it.
6. **Page:** `demandClientSolve.ts` `receive()` puts both messages in the solve's tally (on `Solve`, `demandClientCores.ts`), matched by `version`. When workers are dealt again, a worker's plan is dropped until it sends a new one.
7. **Readers**, `demandProgress.ts`: the card (`jobProgress`, to `HOLD_ROUND`), `solveLeft` and zone bars (`zoneProgress`, to `ROUNDS`), and `restarts()` in `demandClientSolve.ts` for a barrier solve (to `ROUNDS`; `unitsLeft` stays for edits). The card counts the
   solve's own network (`s.svc`), never `latest()`, so a waiting edit changes nothing. "Measured" = pass 1 is in and every pack is open, as now.

## Deletes
`SOLVE_FIT`, `SOLVE_FIT_WORKERS`, `solveModelMs`, `solveMs`, `SOLVE_MS`, `solveRate`, `passesLeft`, `Pace`, `LOAD_PACE`, `loadPace`, `rememberPace`, `FIRST_PACE`, `LATER_GUESS`, `LATE_RATE_GUESS`, `lateRateOf`, `LOAD_TAIL_MS`, `lateRate` in `editLeft.ts`, `later` in
the solve message and `setupWork`, the `*Late` fields of `work` and of `WorkPart` (`game/demand.ts`; no edit's solve sets them), `lastWait` as the card's figure. Stay: `lastWait`/`rememberWait` (Settings' "a load takes about"), `waitOn`, `PACE_SOLVE_MS`, `leftOf`,
`tickWait`, `barPlace`, `GUESS_TOP`, `dataLeft` for a zone opened on its own.

## Traps
- **Edits must not get slower.** `zoneProgress` works out `unsent` on every call: make it lazy, only when a listed zone needs it, or every edit pays for `loadSizes`.
- **A group solved ahead** (`s.ahead`): the workers finish all its passes before the rest. When it ends the card, count only its pieces and its rounds (`s.got.clusterRes`). For the tag, add both parts.
- A new solve starts a new tally. A new game has no `stationsAhead`: sizes are zero and the opening counts from the job's start.

## Edit time, derived state, goals
Edit time: an edit's solve sends neither message; the lazy `unsent` takes work away. Derived state: the tally and the workers' plans on the running solve, gone with it, and the last `loadSizes`; nothing saved. The browser key `anitabuilder-load-pace-v2` is no longer
read. Goals: none made less true. **A slow device:** the speed starts at 1, the fitting machine's. Simulated on 9 logs, a device 2 times slower starts at 0.4-0.9 of the truth and 4 times at 0.2-0.4. The first pieces are too small to correct it: it reaches 0.6
at 15-40% of most loads, and by the end of pass 1 it is as good as anywhere. Not in this plan; the smallest fix is under "Left for later".

## Tests and budget
Budget row: **App logic** (typecheck + 1 game run showing the fix, no benchmarks), plus the Rust tests for the new save reader. No rider or route figure can change.
1. `workers/demandKept.test.ts` (its heading, docs/demand-runtime.md "Solving clusters"): approved changes, because the time is now known from the first moment. Its helper `ran(share)` sets `sentAt` from `loadLeft` in place of a made-up `work`.
   - "an edit during a load sends nothing": **old**, after two passes with no time known, 1 solve sent and the edit held. **New**, the same result, for a load past 40% (`ran(0.5)` before the edit).
   - "the edit waits for the load" (a worker out of memory): **old**, held after one pass with no time known. **New**, the same result, with `ran(0.5)` before the edit.
   - Same setup line, nothing expected differently, in "its zone refined aside before the load has shown anything". Added to the 40% loop: an edit before any piece has run starts the load again (2 solves sent, `restartFrom` set).
2. `checks/load-bar-model.mjs` (docs/ui-panels.md "Every wait's time left is worked out fresh"): its pass, pace, late-blend and "NY card" parts become `loadLeft`: the start equals the guess; a finished piece moves the speed; a worker's plan replaces the guess; the last piece
   done gives zero. Bar and edit parts stay. Baseline on master a7649003e: all 27 lines pass. `demandKept.test.ts` passes there too.
3. Rust, beside `save_bus_points_are_the_loaded_bus_routes`: `save_line_stops` names the stations the loaded lines stop at; empty for bytes that aren't a save. Its comment cites docs/architecture.md "Loading, panics and memory".
4. One-off, in `artifacts/trainworld/scratch/<tree>/`, only reading from `load-time-left/`: run `loadLeft` over j-big, a-bob and j-13zones and compare with `node replay7.mjs ../scratch/t7916-plan/rule-norest.json 9999 j-big.json a-bob.json j-13zones.json`
   (run in `load-time-left/`). Within 2 s.
5. Game run: the typical save, the card's time each second against the real end. player-big (7 min) is the orchestrator's, before landing.
Tree WASM: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`; tests: the same script with `test`.

## Docs, changelog, strings
- `docs/ui-panels.md` "Every wait's time left is worked out fresh"; `docs/demand-runtime.md` "A newer edit stops a whole solve under 40% done" (a load's time left is known from the start); `docs/architecture.md` "Loading, panics and memory" (`stationsAhead` has the lines' stops); `docs/code-map.md`.
- Changelog, area `demand`, `--fix`: "the time left while a save loads no longer jumps between seconds and minutes". Player strings: **none new or changed**.

## Order, size, left for later
- Lands after **t7790**; shared with it: `demandProtocol.ts`, `docs/code-map.md`, `changelog/next.json`, in other places. t7964 has `clockClient.ts` open (`#previewEdge`, another function), t8001 `docs/ui-panels.md`.
- About 450 lines changed, half of them deletes and tests. One Sonnet agent, 75 minutes (T-7944, same files, took 86 for 150 lines; T-6202 21 for 440). Move it to Opus if test 4 doesn't match at the second try.
- Left for later, not to be built: start at the speed of this browser's last load, one remembered number per kind (about 10 lines). It fixes every load on a slow device but the first. VERDICT: simplest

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
trainworld/sim/src/track/wasm/saves.rs
trainworld/sim/src/track/wasm/streets_rework_tests.rs
trainworld/checks/load-bar-model.mjs
trainworld/docs/ui-panels.md
trainworld/docs/demand-runtime.md
trainworld/docs/architecture.md
trainworld/docs/code-map.md
trainworld/changelog/next.json
