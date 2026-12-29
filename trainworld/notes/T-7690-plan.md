# T-7690 plan: no country counts as poorer than 0.02 of the US

**Call made mid-build, 12-28 22:48 (orchestrator, answering t7690's question 1):** Yes, all ten, and the fixed trip is right: 100 km rail against car by the game's formulas, no extra runs. Add a 10 km trip beside it, since most trips are local. Say in the table's heading that it is one worked example, not measured riders. The plan says trip counts don't change; if your figures say a share moves by more than about 2 points, say it in the report's first lines, since that would. Question: "The approved plan includes Nepal as a tenth country and no rail share scenario. Neither step 5 check measures share. For the requested before and after table I would include all ten and calculate an illustrative fixed 100 km rail vs car trip using game formulas without extra game runs. Is that the desired share or do you want another comparison?"

**Call made mid-build, 12-28 22:52 (orchestrator, to t7690):** fare_bits.mjs is run in your tree (Chrome 159, 239 countries' minutes a dollar and income groups; app/src/game/fareBits.json is changed). Go on with landing 2: docs, changelog, the ten countries' table with the 10 and 100 km examples, the two node checks (if a check is refused for the core ledger too, name it and I run it), typecheck, gates. The file changed 38 rows for ten countries: say in a line why the others move (float bits, or a country I should know about).

**Call made mid-build, 12-28 23:09 (orchestrator, to t7690):** Clean work; Neon passes it, and Opus finds the code right with two things about the landing (artifacts/trainworld/review/t7690-opus.md). My decision that both landings go in one tree was wrong: master's freeze list still names countryIncome.json, so agent-tree refuses a tree that edits it. The landing agent takes freeze.py, rebuildq.py, test_rebuildq.py and the world-run.md line out as landing 1; leave the files as they are. For you: (a) the income table is compiled into the demand WASM, but agent_cargo.py's DEMAND_PATHS (line 102) doesn't list it, so a plain wasm build skips the demand half; snap_wasm.py:52-54 does list it. Give both one shared list if that is small (about 20 lines), with a test beside the existing ones; else only the command in the note. (b) Correct notes/T-7690.md: the exact rebuild command after landing (agent_cargo.py wasm --all in the main tree), and Opus's point 3 on a stored reference country in place of 'keep their relative multiples'. Gates, the tool tests, five lines, Fate: done.

**Checked 12-28 (notes/T-7690-check.md, simplest, pass with one fix):** the worker can't run the two node checks of landing 2,
step 5, on master. The orchestrator has them run there first and puts the results in the brief. Build landing 1 and 2 once world
data says its night run is synced and the 1.2 is frozen.

Written 12-28 against master 6ddc7cdbb. Nothing was built or run; the figures are income.ts's formulas worked out on today's
table. Paths are from `trainworld/`.

Anita, 12-24: "didnt realize coutnries got that poor. we should probably floor income (used in all purposes) to liek 0.02.
i dont really wanna deal with weird consequences of extreme cases."

## Corrections to notes/T-7690.md and the first look
- **Ten countries in the game, not nine.** Nepal (0.017, 18 zones) has been added since.
- **Old saves don't keep their fares by themselves.** A save holds its start country's scale and the player's multiples, never a
  country's fare, so default fares follow the table on opening ("Saved games").
- **The table can't be edited in a landing today.** `countryIncome.json` is in `freeze.GAME`, and `agent-tree.mjs#preflight`
  refuses any landing that edits a file on that list. Hence landing 1.
- The world field's own table needs the floor too. One clamp at `market_zones.py#income` would miss `Field.inc` and border_fit.py.

## Simplest model and invariant
**Invariant: no income figure that any code reads is under 0.02 of the US's figure in the same table.** Readers keep their code.

There are two source tables, so two places:
1. **`app/src/game/countryIncome.json`**: the floored figures are written in the table. `usd` (market rates): 37 countries go up to
   1,801 (US 90,027). `gdp` (purchasing power): Burundi, the Central African Republic, Somalia and Mozambique go up to 1,539
   (US 76,931). `note` and `usd_note` say so. Its generators are archived one-off scripts (notes/archive T-1277, T-1521) that no
   longer find their folders, so a test guards the rule if the table is ever made again.
2. **The world field** (`data/built/world_field.countries.json`, purchasing power, for long trips): floored once as
   `pipeline/world_field.py#WorldField.__init__` loads the list, before anything is worked out from it. The built file stays.

Why nothing simpler works: a clamp in readers needs four copies (TypeScript, Rust, two in Python). Reading the field's income from
countryIncome.json would leave one table, but its figures are rounded, so every place's long trips would move a little.

**Landing 1 makes the table editable.** `freeze.GAME` is "every app/src/game file the pipeline writes", and nothing in pipeline/ writes
countryIncome.json (start_difficulty.py only reads it). Off that list:
- a landing may edit it, and a sync from an older freeze can't put the old figures back;
- a build on an existing freeze takes the commit's table with the commit's fareBits.json. Today it would pair the freeze's old table
  with new bits, and `corridor_file.mjs --strict` would stop the build.
- Jobs stay protected: `rebuildq.py#busy` names the table itself (`COMPILED_TABLE`).

Track rules: none touched, 0 rows added or removed. demand-rules.md has no row on income.

## Which countries change
After the floor all ten are alike: default fare $0.35, $0.90 at 20 km and $3.10 at 100 km; running costs 0.14 of US prices; upkeep 0.19
of France's; a dollar weighs 31 minutes ($1.93 an hour). Before:

| Country (zones) | Income, of the US's | Default fare: base, 20 km, 100 km | Running cost, x US | Upkeep, x France | Minutes a dollar ($ an hour) |
|---|---|---|---|---|---|
| Afghanistan (48) | 0.005 | $0.17, $0.45, $1.55 | 0.07 | 0.09 | 65 (0.93) |
| Syria (15) | 0.012 | $0.30, $0.75, $2.50 | 0.11 | 0.15 | 41 (1.48) |
| Lesotho (2) | 0.012 | $0.30, $0.75, $2.50 | 0.11 | 0.15 | 40 (1.50) |
| Nigeria (4) | 0.014 | $0.30, $0.80, $2.70 | 0.12 | 0.16 | 38 (1.59) |
| East Timor (4) | 0.015 | $0.30, $0.80, $2.70 | 0.12 | 0.16 | 36 (1.66) |
| North Korea (29) | 0.016 | $0.30, $0.85, $2.90 | 0.13 | 0.18 | 35 (1.71) |
| Myanmar (59) | 0.017 | $0.30, $0.85, $2.90 | 0.13 | 0.18 | 34 (1.75) |
| Nepal (18) | 0.017 | $0.30, $0.85, $2.90 | 0.13 | 0.18 | 34 (1.78) |
| Pakistan (196) | 0.018 | $0.30, $0.85, $2.90 | 0.13 | 0.18 | 33 (1.82) |
| Tajikistan (11) | 0.018 | $0.35, $0.90, $3.10 (no change) | 0.13 | 0.18 | 33 (1.84) |

- **Paid parking** weighs more: 0.11 to 0.23 of the full price in Afghanistan, 0.17-0.22 to 0.23 in the others. A few more riders in centres.
- **On long trips** the plane's fare and the car's fuel weigh fewer minutes, so rail loses a little to both, most in Afghanistan (their
  weight about halves). Not measured. The formulas are smooth, so these countries now act like a country at 0.02, just under
  Guinea (0.021). No trip totals change.
- The other 27 floored countries aren't in the game yet. They get the floor when they are added (Mali, the Gambia, Guinea-Bissau next).

## Saved games
- **Money**: cash and past days don't change. From opening on, running costs and upkeep in the ten countries are the new ones.
- **Default fares rise** to the table above, in a game started anywhere.
- **Fares the player set rise by the same share**, where they are kept as multiples of the country's default: a curve changed in a game
  started in Pakistan charges 7% more, in Nigeria 14%, in Afghanistan double. In a save from before 11-02 a country's own multiple is
  absolute and stays.
- **Should they? Yes, by "used in all purposes".** She didn't speak of saves, but holding the fares back while costs rise would cost these
  players money (Afghan costs double). Each fare weighs about the same with riders as before (within 6%), the rule the fare
  changes T-1521 and T-2670 followed. So no conversion and no save field. Goal Saves 1 holds: no line stops running.

## Market packs and rows
**None have to be built again.**
- `usd` is in no pack's trips. One trace: `cross.rs` uses parking for the walking share of outings between zones (`everyday_walk`), so the
  ten countries' packs keep shares made with the old parking until they are rebuilt for another reason.
- `gdp` moves only the pull of the four unbuilt countries on their neighbours' long trips (Mozambique 4%, Somalia 7%, the Central
  African Republic 25%, Burundi 29%). It comes in with the next run that makes packs or rows there.
- The next `market_zones.py --rows` does every row once (7-8 min), because the table is one of the simulation's sources.

## What the plan needs from world data
1. **Its word on 12-29 that Europe is synced or undone and that the 1.2 is frozen and synced.** The 1.2's check compares `tx` and the nearby
   sums to the digit, and a floored world field moves them, so landing 2 before it would fail that check.
2. **No queue job running at either landing** (`busy` refuses both). T-8110 and T-8162 come next, so agree a gap.
3. **After landing 2, `start_difficulty.py --tiers`** before its next freeze (it uses the measured lines again). On the 12-25 scores one start changes:
   Aleppo, medium to easy.

Building and reviewing in a tree can start now; only the landings wait. If world data prefers the list as it is, the other way is a queue
job that writes the table, freezes and syncs, with fareBits.json landing right after. Until then no 8800 build works.

## Readers, from a search
| Reader of countryIncome.json | Gets after |
|---|---|
| `app/src/game/income.ts:17`, `usd` (`gdpOf` :38, `runScale` :47, `upkeepScale` :53, `fareWeightOwn` :75, `incomeScale` :84, `fareFactors` :140) | floored; every fare, cost and weight in the app goes through these |
| `income.ts:164` `oldGdp`, `gdp` | floored; only saves from before T-1521, no country in the game changes |
| `income.ts:176` `car`, `:190` `quint` | unchanged |
| `app/src/game/fareBits.json`, through `income.ts:222` `fareBitsOwn` and `tools/fare_bits.mjs` | made again: `fw` of 37 countries |
| `sim/src/demand/api.rs:61` `country_gdp_usd` (setup.rs:94, cross.rs:217, parking) | floored, compiled in, so a WASM rebuild |
| `pipeline/start_difficulty.py:216` | floored at its next run |
| `tools/snap_wasm.py:54`, `tools/rebuildq.py:371` | the file's name only |

| Reader of the world field's income | Gets after |
|---|---|
| `pipeline/world_field.py:87` (`r5.gdp`, then r4 and r3) | floored |
| `pipeline/market_zones.py:195` `Field.inc`; `:577` `income`, from `zone_centres` and `:1096` | floored |
| `pipeline/border_fit.py:279` | floored |

`pipeline/fit_board.py:35` reads its own World Bank file, as a label on the fit page: left alone.
`freeze.GAME` (landing 1): freeze.py:450, :876, :1013; run_commit.py:39, :142, :272; world_run.py:1290; snap8800.py:109; through
`run_commit.OUTPUTS`: rebuildq.py:388, :1487, simbin.py:491, run_redirect.py:64 (its "app" entry covers the table).

## Tests
- **Fails today** (`app/src/game/moneyRules.test.ts`): every `usd` and `gdp` figure is at least 0.02 of the US's in the same list. Today it names 37
  and 4 countries. Beside it: a saved Pakistani game (start scale 1.5, untouched curve) charges $0.35, and a player's 2x multiple there is
  still 2x the default. Its comment cites track-and-service.md "Fares by country".
- `pipeline/test_market_zones.py`: a made-up country list with one under the floor comes out floored, the rest untouched.
- Landing 1, `tools/test_rebuildq.py`: the table is not among the runs' outputs, and `busy` still refuses it while a job runs.

## Production files

Landing 1, "The income table is not a run's output" (needs its own id, or `--left` on T-7690):
- `trainworld/pipeline/freeze.py#GAME`
- `trainworld/tools/rebuildq.py#main` (the `tables` exception goes)
- `trainworld/tools/test_rebuildq.py#test_tables_exclude_compiled_income`
- `trainworld/docs/world-run.md` ("Run commit": the list of files)

Landing 2, the floor:
- `trainworld/app/src/game/countryIncome.json`
- `trainworld/app/src/game/fareBits.json` (made by `tools/fare_bits.mjs`, never by hand)
- `trainworld/app/src/game/moneyRules.test.ts#*`
- `trainworld/pipeline/world_field.py#WorldField.__init__#floor_income` (`floor_income` is new)
- `trainworld/pipeline/test_market_zones.py`
- `trainworld/docs/track-and-service.md` ("Fares by country": the rule; Nigeria's scale 1.4 becomes 1.6)
- `trainworld/docs/demand-mode.md` (what a fare dollar weighs), `trainworld/docs/regional.md` (the income factor)
- `trainworld/wiki/fares.md` (one sentence; its `wiki/read/` copy as wiki/RULES.md says)

## Deletes
The `tables` exception in rebuildq.py.

## What the player will see
In the ten countries, default fares, running costs and upkeep go up as in the table, in new and saved games. The Money tab's multiples follow
(in a US game Pakistan reads 0.14x, was 0.13x). No new text in the game.

Changelog (`--area fares`): `fares and costs are higher in the poorest countries, most of all Afghanistan`

Not asked for: nothing.

## Edit time and derived state
Edit time: no change, the same lookups. Derived state: fareBits.json, as today; `corridor_file.mjs --strict` stops a build where it is stale.

## Done command
Landing 1: `venv/Scripts/python.exe -m unittest trainworld/tools/test_rebuildq.py`, then `node trainworld/checks/gates.mjs --change tooling`.

Landing 2, in this order:
1. `node trainworld/tools/fare_bits.mjs`
2. `npm run test:ts --prefix trainworld/app src/game/moneyRules.test.ts`
3. `venv/Scripts/python.exe -m unittest trainworld/pipeline/test_market_zones.py`
4. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, then the same with `wasm`
5. `node trainworld/checks/fare-multiplier.mjs` and `node trainworld/checks/t3239-hsr-market-route.mjs` (seconds, no browser), here and on master
6. one game run, a new game in Kabul: the Money tab shows $0.35 and running costs 0.14x
7. `npm run check --prefix trainworld/app`, then `node trainworld/checks/gates.mjs --change feature`

**Stop rule**: stop and report if fareBits.json changes in anything but `by` and the `fw` of the 37 countries, if a check in step 5 fails here and
passes on master, or if a landing is refused. Never land around a refusal.

## Estimate
Landing 1: 15 min (T-7807 7, T-8104 13, T-7974 38). Landing 2: 40 min (T-7825 40, T-8067 26, T-8086 55).
Builder: Claude Sonnet for both. Gemini workers are refused `fare_bits.mjs`.

VERDICT: simplest
