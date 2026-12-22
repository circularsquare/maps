# Code health findings 2026-12-22: workers and game

I checked these by reading and searching only. I ran no tests and had no git history, so each cost comes from the code, comments and notes. Minutes are estimates, scaled from the 11-28 review's figure of about 25 minutes per file split. Paths are under `trainworld/app/src/` unless they start with `sim/`, `checks/` or `tools/`.

## 1. Two profit figures add up upkeep manually and leave out ports

- **What:** `dayProfit` (`game/profitEstimate.ts:49`) and `dayProfitByRegion` (`:81`) each add track + stations + buses.
    - The sim's total also includes ports (`sim/src/track/wasm/kept.rs:1473`), and the clock charges that total (`upkeepPerHour`, `workers/clockMoney.ts:227`).
    - The region split already gives ports a share (`nodeUpkeepOf`, `game/regionRules.ts:179`), so the by-region figure divides a total that lacks them.
- **Cost:** a real bug. The edit note's profit and the scores sent to the profit leaderboard (`game/account.ts:482-486`) are too high for any network with built ports. `checks/t2125-edit-note.mjs:46` copies the same sum, so it can't catch this.
- **Fix:** send the sim's total as `upkeep.total` from `upkeepNow` and read it in both places and in the check.
- **Lines removed:** 0. **Minutes:** 15. **P2.**
- **Player:** yes. Profit drops to the true figure on networks with ports. The check's expected value changes, so that needs approval in the plan.

## 2. Refusal codes from different edits share numbers

- **What:** in `workers/clockEdits.ts`, `CLIP_UNREADABLE` and `VIA_REFUSED` are both -5 (`:719`, `:758`), and `CLIP_NEWER` and `MOVE_REFUSED` are both -4 (`:719`, `:756`). `handleEdit` turns them into reasons with one long conditional (`workers/clock.worker.ts:756`) that tests `VIA_REFUSED` first.
- **Cost:** a real bug. A pasted clip that can't be read gets the waypoint reason, so `game/clips.ts:40` never matches and the player sees the general "none added" message. The -4 pair works only because the move branch also requires `why`.
- **Fix:** `applyInner` returns the reason in `Applied.why`, as `moveTrain` already does. The clip, waypoint, move and drop codes and the conditional go. The test at `clock.worker.ts:744` that decides whether to delete the clip reads the reason instead. Keep `FOLD_SPLIT` and `STOP_NOOP`, which the sim reserves.
- **Lines removed:** about 8. **Minutes:** 25. **P2.**
- **Player:** yes, the right message for an unreadable clip.

## 3. An hour's fares and rides are worked out by several groupings

- **What:** `settle` (`workers/clockMoney.ts:332`) gets the total from `localGroups` (`:303`), which groups lines by local time and country. `regionHour` (`:146`) works out the same fares per line for the regions, and the line history loop (`:393`) does it again. T-7463 fixed this for running cost only.
- **Cost:** the total and the regions can disagree. With several local times, a line whose local time is no longer in `running_shifts()` drops out of the total but still pays its regions. The gap is short, from a line stopping until `clockWorked.ts` `work` runs again. I found no report of it.
- **Fix:** work out each line's fare and rides once per hour, as `costs` is, and add those up for the total, regions and line history. `localGroups` and `CountryPart` go. So do `cs.incomePerHour` and `cs.ridesPerHour`, which only `localGroups` reads, and the code in `clockWorked.ts` `pay` that maintains them.
- **Lines removed:** about 35. **Minutes:** 40. **P2.**
- **Player:** no, beyond rounding and that short gap.

## 4. Edit ops that nothing sends

- **What:** I searched every op name, in either quote style, over `app/src`, `checks` and `tools`.
    - **No sender anywhere:** `edgeLevel`, `reverseStation`, `insertStop`, `weekendCounts`. `tools/edit_bench.mjs:517` only lists `insertStop` in a set of names.
    - **Sent only by one check:** `oneWay` (`checks/t3164-unusable-oneway.mjs:53`) and `lineGroup` (`checks/t3346-schedule-panel.mjs:206`). The page has `oneWays` and `groupMembers` for these.
- **Cost:** slow change. Each op has entries in `protocolEdits.ts`, `editTraits.ts` and `applyInner` (469 lines), and some also in `editCap.ts`, `pieceAhead.ts`, `paidFor`, `clockWord.ts` or `buildSound.ts`.
- **Fix:** delete all six and point the two checks at `oneWays` and `groupMembers`.
- **On the edge, leave for now:** `setTrainCount` and `setHeadway`. The page sends only `setHeadway` with null (`game/world.ts:512`), but about 30 check files send one or the other. `edgesTracks` is sent only by `tools/edit_bench.mjs`, and its timings depend on it.
- **Lines removed:** about 25. **Minutes:** 25. **P2.**
- **Player:** no.

## 5. Sim money functions the app doesn't call

- **What:** in `sim/src/track/wasm/money.rs`:
    - `running_cost_period_in` (`:193`) has no caller. A search of all of trainworld finds only its definition and the T-7463 note.
    - The eight single-fleet `*_needed` functions (`:44-118`) have no app or check caller, since the app uses `fleet_needed()`. Rust tests call them, and `src/bin/edit_fuzz.rs:505` calls `cars_needed`.
    - `moneyState` (`workers/clockMoney.ts:249-263`) calls eight fleet getters where one `fleets()` call gives them all.
- **Cost:** slow change. A new vehicle kind needs two more functions here, as small and large boats and articulated buses did.
- **Fix:** delete `running_cost_period_in` and the eight `*_needed` functions, and point their callers at `fleet_needed()`. `moneyState` reads `fleets()`, then the seven getters other than `fleet()` go too.
- **Lines removed:** about 60. **Minutes:** 35, with the Rust tests and a WASM build. **P3.**
- **Player:** no.

## 6. Each saved setting is still wired manually (old finding 6)

- **What:** open 24 days. `opened`, `demandFine`, `demandCosts`, `lineShape`, `newHeadway`, `hideLines`, `listOrder`, `home`, `guide` and `legacyAsked` each have their own message (`workers/protocolEdits.ts:441-574`), an entry in `clockFollowUpOrder.ts:86-104` and a handler. Many also have a sink in the `clockClient.ts` constructor (`:594-599`) and a send after loading (`clockMain.ts:802-837`).
- **Cost:** slow change, about eight places per setting. The 11-28 review tied one bug to a missed reset (T-3420).
- **Fix:** one `setting` message with a key, and one table giving each key its cleaning, default and reset. Start with `hideLines`, `newHeadway`, `home` and `legacyAsked`. Leave settings with real worker logic for later.
- **Lines removed:** about 30 for those four. **Minutes:** 60. **P3.**
- **Player:** no.

## 7. The edit handler and game start are still long (old finding 2, mostly done)

- **What:** the message table and `clockQueries.ts` are in. Left in `workers/clock.worker.ts` are `handleEdit` (`:672`, 188 lines), which can answer from several places steered by `early`, `stops`, `named`, `renamed` and `service`, and `init`, about 170 of `dispatch`'s 241 lines.
- **Cost:** 35 commits and 5 fixes to this file since 12-13. The 11-28 review found ordering bugs in these answer paths (T-4311, T-4307, T-4297).
- **Fix:** after finding 2, one small function picks when to answer (now, with rows, with the patch, after the state) and `handleEdit` follows it. Move `init` to its own function. The answer choice is the part worth doing; moving `init` alone only shifts lines.
- **Lines removed:** about 10. **Minutes:** 50. **P3.**
- **Player:** no.

## 8. Question answers are untyped number lists (old finding 4)

- **What:** open 24 days. Every handler in `workers/clockQueries.ts` `QUERY_HANDLERS` (`:31`) returns a `Float64Array`, for about 60 kinds of question. Each caller decodes its own.
- **Cost:** slow change. A changed layout has to be found in every caller, and typecheck can't help. I found no bug from it.
- **Fix:** a typed answer per kind with one decoder beside it, starting with kinds read in more than one place. Leave single-reader kinds alone.
- **Lines removed:** about 0. **Minutes:** 45 for the first batch. **P3.**
- **Player:** no.

## 9. `saveFile.ts` holds both the save format and the browser storage (old finding 10)

- **What:** open 24 days, and grown from 1,293 to 1,718 lines. The format ends and IndexedDB starts at `workers/saveFile.ts:668`. Backups, clips, demand caches and pending loads follow.
- **Cost:** slow change only. 49 files import it, many just for a type or a small helper.
- **Fix:** split at line 668 into format and storage. Two files are enough; the three proposed on 11-28 aren't needed.
- **Lines removed:** 0, and a few import lines are added, so it only just meets the "must not grow" rule. **Minutes:** 25. **P3.**
- **Player:** no.

## 10. Small second copies

- **What:**
    - The hours in each period are worked out in seven files: `game/editNote.ts:103`, `moneyRules.ts:28`, `points.ts:37`, `pointsRules.ts:20`, `profitEstimate.ts:23`, `workers/clockMain.ts:35`, `ui/inspector/PurposeBreakdown.tsx:12`.
    - The "Money:" refusal is written three times in `game/world.ts` (`:398`, `:524`, `:577`).
    - `edgeUpkeep` is only another name for `edgeUpkeepAt` (`game/regionMoney.ts:46`).
- **Cost:** none seen.
- **Fix:** export `PERIOD_HOURS` from `game/periods.ts`, add one refusal helper, and drop the alias.
- **Lines removed:** about 8. **Minutes:** 15. **P3.**
- **Player:** no.

## The other old findings

| 11-28 finding | Today |
|---|---|
| 1, edit traits | Done: `editTraits.ts` |
| 3, message order | Done on the worker side: `clockFollowUpOrder.ts` has one table, tested by `checks/t5495-clock-msg-table.mjs`. The page still has its own waiting rules in `clockClient.ts` |
| 5, row layouts | Done for lines, edges and nodes: `infoRows.ts`. I didn't search for other raw layouts |
| 7, two service models | Page functions done; the leftover ops are in finding 4 |
| 8, shared state | Partly done: `cs` and `markEdited()` exist. `clockMain.ts` and `clockMoney.ts` still import each other. Not worth its own landing |
| 9, money rules in `clockClient.ts` | Done: the constructor now calls `game/clockFeeds.ts` and `game/demandFeed.ts` |

## Looked at, not counted

- **Upkeep per line:** `stretchMoneyOf` (`game/stretchMoney.ts`) repeats the sim's split of upkeep between lines (`upkeep_shares_of` in `money.rs`). This is on the edge: the page needs it per stretch, which the sim doesn't give. I didn't confirm whether the two differ.
- **Running cost per day:** `runningADay` leaves out trains finishing after service ends, while the clock's `costHour` charges them. The T-7463 note has 162.0 against 175.2 US$M a day on the Helsinki save. Someone should decide whether the profit figures should include it; if so, it belongs with finding 1.

## Table

| Finding | Lines removed | Minutes | Priority | Round |
|---|---|---|---|---|
| 1. Ports missing from profit | 0 | 15 | P2 | A |
| 2. Refusal codes | 8 | 25 | P2 | A |
| 4. Unsent edit ops | 25 | 25 | P2 | A |
| 10. Small copies | 8 | 15 | P3 | A |
| 3. Fares worked out once | 35 | 40 | P2 | B |
| 5. Uncalled sim functions | 60 | 35 | P3 | B |
| 6. Saved settings, first four | 30 | 60 | P3 | C |
| 9. Split `saveFile.ts` | 0 | 25 | P3 | C |
| 7. Edit handler | 10 | 50 | P3 | D, after A |
| 8. Typed answers, first batch | 0 | 45 | P3 | alone |

- **Round A**, about 80 minutes: both player-visible bugs plus the app-only deletions. Findings 2 and 4 both edit `applyInner`, so one agent should do them.
- **Round B**, about 75 minutes: both touch `clockMoney.ts`, and finding 5 needs the Rust tests and a WASM build.
- **Round C**, about 85 minutes: independent of A and B.

I would do A first, then B.
