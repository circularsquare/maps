# T-7916: the loading card's time left stops jumping
Approved by Anita 12-27 ("loading card: okay yes"). Why, and the measurements: notes/load-time-left-plan.md ("Step A"). Paths start at `trainworld/`; `workers/` and `game/` are in `trainworld/app/src/`. Every step is settled; if the code disagrees with one, stop and
report it.

## The rule
**Time left = what is left of opening the save + for each pass still to run, the busiest worker's unfinished pieces + 0.5 s.** A piece is one city's commutes, one city's everyday trips, or one connected group's trips between cities, for one of the five periods. It
counts at its guessed size times this load's own speed, and once it has run, at the time it last took. Exceptions: a piece the calculation says will rest counts zero in that pass and the ones after; an old save's conversion keeps its own counted bar. Why nothing
simpler: on player-big the opening and pass 1 take 160 s of the 405, and today's rule has only a guess until they end.

## What the player will see
- **Card appears:** "Loading 0%" and no time for the first seconds, until the save's stations are read. Then a time at once; today a game never loaded in this browser waits for the network (10-34 s on big saves). The bar stops at half, as now.
- **During pass 1:** the time falls with the clock and is corrected by every finished piece. It can still go back up, one to four times a load: by at most 36 s on player-big (97 today) and 64 s on Belgrade's 8 minute load (50 today), about 20 s or less on the other ten.
- **After pass 1:** within a quarter of the truth on 11 of 12 logged loads (Shanghai reads 1.5 times); the bar may go past half. On player-big: 205 s shown with 243 left.
- **At the end:** near zero when the card goes. Under 30 s is not shown while over a minute is left, in any of the 12.
- **An edit during the load:** the card's time doesn't change and the card goes on time (T-7944). An edit in the first 40% can restart the calculation; then the time goes up once, because the work really starts again.
- After the card, the status tag's time comes from the same rule, to the last pass. **No "hold still in place of rising".** Tried on 11 loads: same average miss (23% against 22 on player-big), but the time then stands still for up to 54 s, and player-big after pass 1
  reads 0.69 of the truth in place of 0.84. It also goes against her 12-11 choice (DECISIONS T-6202: "just show our best estimate of remaining time").

## Formula and constants
Fitted on nine loads: typical, Sao Paulo, Shanghai, Delhi, game 324, world 73, Osaka, Vienna, na383 (3 workers). Judged on others. Copy: `artifacts/trainworld/load-time-left/rule3.json`; the rule in code: `replay7.mjs` there.
- **Size of a city**, ms over five periods: `0.0028 x stations x R + 5.5 x stations x sqrt(served trips in millions)`. `stations`: those whose `zoneAt` is the city. `R`: 2 x the line stops within its reach (below). Commutes 0.69 of it, everyday 0.31.
- **Size of a group**: `0.00268 x its stations x 2 x its line stops`.
- **Per period**: size x `PERIOD_COST[q]` / their sum. **Speed**, one for cities and one for between cities, over pass-1 pieces: `(ran + 0.2 x all) / (guess of those that ran + 0.2 x all)`, `all` being every pass-1 guess of that kind. It is 1 at the start.
- **Passes** cost 1, 0.77, 0.57 of pass 1. Pass 4 (status tag only, after the card): 0.46. That one is the mean of two logs (0.59, 0.33), not part of the fit; say so in the comment.
- **A piece in pass r**: its last time, or guess x speed, times `share[r] / share[k]`; `k` is the later of its last pass run and the last pass whose rest answer is in, at most 2. If it last ran before the pass in hand, also times `(is + w)/(was + w)`: this pass's times
  over the same pieces' times one pass earlier, resting ones left out, `w` = 0.2 x pass 1's total.
- **Piece in hand**: take the time since that worker's last finished piece (or the pass's start) off its sum, at most the largest unfinished piece of the period it is in. No order of pieces is needed (checked: same results).
- **Opening**: `2 s + 0.32 s x cities + 6 s x line stops / 1000` from the save's stations arriving, minus the time gone, never under the downloads' own time left (`dataLeft`'s download half, kept). It ends at the first finished piece. Known and accepted: middle of pass
  1 on a big save reads low (0.60 of the truth), a first opening reads long (Belgrade 1.7 times), small loads miss by more in percent. Don't tune these.

## Steps
1. **`game/loadLeft.ts` (new, pure, no imports of text or signals):** `loadLeft(sizes, plan, passes, rests, to, now)` with the constants, and the tally of a solve's finished pieces. The one place the rule lives.
2. **Sizes on the page, `workers/demandLoadModel.ts` `loadSizes(svc, zones, trips)` (new):** a line reaches a city from the first to the last of its stops that has the city in `marketZonesNear` (only `zones`), plus one stop each side. Groups: join stations of a line and
   stations sharing a city of `zones`. Trips from `packs.guessTrips`. Against the workers' own figures this is within 7% in total on 14 of 16 loads (Sao Paulo 16% low, game 324 11% high), and takes up to 66 ms on 8,500 stations. A working version:
   `load-time-left/page-sizes.ts`. Keep the last result by network and zones.
3. **The start, before the network:** `TrackApi.save_line_stops` (new, beside `save_stations` in `sim/src/track/wasm/saves.rs`): per line its stop count, then each stop's place in `save_stations`' order. `workers/clockSaveOpen.ts` sends it as `lines` in `stationsAhead`;
   `activeStations` must drop inactive cities' stations from both alike. Pass it on through `protocolState.ts`, `clockClient.ts`, `main.ts`, `demandClient.ts` to `demandClientPacks.ts` `stationsAhead`, which keeps it for the bars. **Leave the service it builds with
   `lines: []`**: other readers take that as "no network yet". Bus lines have no stops there and count from the network on.
4. **Finished pieces:** `demandProtocol.ts` gets one message, `pass`: version, round, period, the city or the group's first station (whole-network index), everyday or not, ms. Sent in `demandWorkerSolve.ts` `step()` where it calls `addPass`, only when `job.barrier` and
   not `only`.
5. **"Nothing left to do":** in `sim/`, `rests(q, total) -> bool` (`&self`) on `DemandApi`, `EverydayApi` and `IntercityApi`: true when the next crowding pass would be skipped. Each kind's skip condition moves into one function that both `rests` and `crowd_*` call;
   `settled` splits into the comparison and the write to `seen`. In the worker, `runBarrier` asks for its own pieces of the finished pass, per group and period, as soon as every partner's loads are in `inbox`: after each unit and after the `go` wait, once each. It sends
   `rests`: version, round, period, and which of its pieces rest. A group kept from before (`c.reuse`) is sent as resting from round 0. **Cost:** one adding-up of loads and one crowding check per piece and pass, under 1% of a pass (reasoned, not measured). Edits never
   reach it: `runBarrier` runs only for a load, a zone opened, or the same network solved whole again.
6. **Page:** `demandClientSolve.ts` `receive()` puts both messages in the solve's tally (`Solve` in `demandClientCores.ts`). Who runs a piece not yet run: `holding.solver(unit)[q]`, or `memCtrl.periodsOf` without a holding plan. Read it fresh, since workers can be dealt
   again.
7. **Readers**, `demandProgress.ts`: the card (`jobProgress`, to `HOLD_ROUND`), `solveLeft` and zone bars (`zoneProgress`, to `ROUNDS`), and `restarts()` in `demandClientSolve.ts` for a barrier solve (to `ROUNDS`; `unitsLeft` stays for edits). The card counts the
   solve's own network (`s.svc`), never `latest()`, so a waiting edit changes nothing. "Measured" = pass 1 is in and every pack is open, as now.

## Deletes
`SOLVE_FIT`, `SOLVE_FIT_WORKERS`, `solveModelMs`, `solveMs`, `solveRate`, `passesLeft`, `Pace`, `LOAD_PACE`, `loadPace`, `rememberPace`, `FIRST_PACE`, `LATER_GUESS`, `LATE_RATE_GUESS`, `lateRateOf`, `LOAD_TAIL_MS`, `lateRate` in `editLeft.ts`, `later` in the solve
message and `setupWork`; `lastWait` as the card's figure. The `*Late` fields of `work` go too, if no edit's solve sets them (check `work.plan` and `work.begin` calls outside `barrier`; else leave them and say so). Stay: `lastWait`/`rememberWait` (Settings' "a load takes
about"), `waitOn`, `PACE_SOLVE_MS`, `leftOf`, `tickWait`, `barPlace`, `GUESS_TOP`, `dataLeft` for a zone opened on its own.

## Traps
- **Edits must not get slower.** `zoneProgress` runs all the time and works out `unsent` on every call: make it lazy, only when a listed zone needs it, or every edit pays for `loadSizes`.
- **A group solved ahead** (`s.ahead`): the workers finish all its passes before the rest. When it ends the card, count only its pieces and its rounds (`s.got.clusterRes`). For the tag, add both parts.
- **`rests` must not write**: `crowd_*` compares with `seen` and then stores. A `rests` that stores would change riders.
- `IntercityApi`'s condition differs from the other two (`st.round == 0`); keep each kind's own.
- A piece's message can come from a solve already replaced: match `version`. A new solve starts a new tally.
- A new game has no `stationsAhead`: sizes are zero and the opening counts from the job's start.

## Edit time, derived state, goals
Edit time: nothing added to an edit's solve; the lazy `unsent` takes work away. Derived state: the tally on the running solve, gone with it; nothing saved. The old browser key `anitabuilder-load-pace-v2` is no longer read. Goals: none made less true; Performance 3 (the
city in view loads without waiting) is untouched.

## Tests and budget
Budget rows: **App logic** (typecheck + 1 game run showing the fix, no benchmarks) and, for `sim/`, **Rust tests** without `--full`: no route or rider changes.
1. Rust, `kernel/tests.rs` beside `crowding_rounds_stop_once_settled`: for each of the three kinds, `rests` says yes exactly when the next pass is skipped, and asking changes no loads. This guards the riders.
2. `checks/load-bar-model.mjs` (a smoke check already): its pass, pace and `lateRate` parts become `loadLeft`: at the start equal to the guess; a finished piece moves the speed; a resting piece is zero; the last piece done gives zero. Bar and edit parts stay.
3. One-off, in `artifacts/trainworld/load-time-left/`, not a check: run `loadLeft` over the logged loads and compare with (run in that folder) `node replay7.mjs rule3.json 9999 --sum j-big.json a-bob.json j-13zones.json`. Same numbers within 2 s.
4. Game run: the typical save, the card's time each second against the real end. player-big (7 min) is the orchestrator's to run before landing. Tree WASM: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`; tests: the same script with `test`.

## Docs, changelog, strings
- `docs/ui-panels.md` "Every wait's time left is worked out fresh": the card, the solve after it and zone items, and "goes up a little when a pass runs slower". `docs/demand-runtime.md` "A newer edit stops a whole solve under 40% done": a load's time left is
  `loadLeft`'s, known from the start. `docs/code-map.md`: the new file.
- Changelog, area `demand`, `--fix`: "the time left while a save loads no longer jumps between seconds and minutes".
- Player strings: **none new or changed** ("About 3 min left" and the rest stay).

## Order and size
- `sim/` must change (about 50 lines), so this is not an app-only landing. Without the rest answer the time after pass 1 on player-big is 0.66 of the truth, not 0.84; the page can't work it out without a second copy of the crowding rule.
- Tree **t7790** shares `demandProtocol.ts`, `sim/src/demand/intercity/exports.rs`, `docs/code-map.md` and `changelog/next.json`, in other functions. It doesn't share `clock.worker.ts`: this plan doesn't touch that. Land t7790 first; building can start now and rebase.
  t8001 also edits `docs/ui-panels.md`.
- About 500 lines changed (250 of them deletes and the check). One Opus agent, 90 minutes: T-7944, in the same files, took 86 for 150 lines, T-6202 21 for 440. Opus because a wrong `rests` changes riders quietly. VERDICT: simplest

## Production files
trainworld/app/src/game/loadLeft.ts (new)
trainworld/app/src/game/loadBarCore.ts
trainworld/app/src/game/loadBar.ts
trainworld/app/src/game/editLeft.ts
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
trainworld/sim/src/track/wasm/saves.rs
trainworld/sim/src/demand/kernel/stalls.rs
trainworld/sim/src/demand/kernel/tests.rs
trainworld/sim/src/demand/api/solve.rs
trainworld/sim/src/demand/everyday.rs
trainworld/sim/src/demand/intercity/exports.rs
trainworld/checks/load-bar-model.mjs
trainworld/docs/ui-panels.md
trainworld/docs/demand-runtime.md
trainworld/docs/code-map.md
trainworld/changelog/next.json
