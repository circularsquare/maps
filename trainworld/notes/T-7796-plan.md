# T-7796: trips abroad take the domestic rule times one number per country pair, and a sandbox can set that number above 1

**Call made mid-build, 12-26 22:58 (orchestrator, to t7790):** Run 2's review (artifacts/trainworld/review/t7790-T-7796-code-written-20261226225251727026-neon.md): every formula, order and direction holds. One fix, finding 1, in pipeline/market_zones.py abroad_rates: guard each division (total(u), rest, base*q, u, ta) as it lists, so a country or place with nothing in it gives 0 and never NaN, and one empty place can't spoil fx for the others. Add the unit test it asks for (a place with zero ta and a country whose u sums to zero, the other places' fx unchanged and finite). As a last guard, stop the rows run with the place's name if any fx, tx or hx is not finite, before anything is written. Run that test file, ruff and gates. The full Rust suite is unlocked, but leave it: it runs after the rows. Write no rows. Stop at Code written.

**Call made mid-build, 12-27 00:07 (orchestrator, to t7790):** The final rows are made and every check of section 4 passes (scratch/t7600/rows/report.md, Step 6). One Rust test fails on its own fixture: pipeline_longhaul_and_borders_json_zero_drift_and_fi_ru_closed (sim/src/demand/intercity/tests.rs, about line 897). Run 1 added domestic to its comparison, but the fixture RULE says 1.0 and longhaul.json has 0.9993. The test exists to catch the fixture drifting from the file, so put 0.9993 in RULE and in the texts tests.rs 2802-2806 replace, if no other test's literal expectation moves by it; if one does, don't change that expectation: leave RULE at 1.0, compare domestic apart from it with the file's own value, and say which test it was. Then agent_cargo.py test --full. Change nothing else, write no rows (the old zone files are back in data/packs). Stop at Code written with the counts.

**Call made mid-build, 12-27 00:12 (orchestrator, to t7790):** Good call on the fallback; the expectation stays. The runner's rule is the right one here, so follow it: write the '## Before rerun 1' section in the tree's trainworld/notes/T-7796.md in 3 to 5 lines. What failed: pipeline_longhaul_and_borders_json_zero_drift_and_fi_ru_closed, in test --demand (104 passed, 1 failed) and test --full (1,762 passed, the same 1 failed). Why: run 1 added domestic to the comparison, the fixture RULE holds 1.0 and longhaul.json 0.9993; no trip is affected. The fix: domestic is compared apart, with the file's own value. Then agent_cargo.py test --full once. If anything else fails, stop and report it with what it expected and got; don't change it. If all passes: Code written, with the counts.

This is landings F and D of `T-6730-plan.md`, as one part to build. Built in tree t7790, on top of its uncommitted steps 1 to 4, as **two runs, one after the other**. The rule and why: `T-6730-plan.md`, "The rule" and "What is stored". Its check (`T-6730-F-check.md`) passed with fixes; they are all in here.
Where this file and `T-6730-plan.md` differ, this one is right.

## 1. The rule

rule: a trip abroad is what the domestic rule gives if the whole world were one country, with nearby trips at 30%, times one number for the pair of countries (each direction its own);
exceptions: none in the rule. A closed border is a pair whose number holds only the lift.

For place i in country A, place j in country B, d km apart, a weekday, no other factor:

    nearby  = n(A, B) x near_abroad x near_open_i x g_i x ground(d) x a_j
    faraway = n(A, B) x fx_i x tx_j x pop_i x tail(d) x ta_j          only where the places' centres are 250 km apart or more
    inside a country, as now:  domestic x g_i x ground(d) x a_j,  and  fh_i x th_j x pop_i x tail(d) x ta_j
    tail(d) = tail_on(d) x d^-domestic_fall                           one curve for both kinds

- `near_abroad` = 0.3, a new key in `longhaul.json`, beside `domestic`. `n` comes from the rule's new `border_table`. `near_open`, `fx` and `tx` are one number a place, in its row.
- **All of it goes in the pair's two factors** (`bg`, `bt`), where `fh` and `th` already are: `bg = n x near_abroad x near_open_i`, `bt = n x fx_i x tx_j`. A zone uses its place's. So `g`, `pop`, `a` and `ta` are the same for every pair, and `pair_rates` needs no argument for "one country or two".
- A sandbox's value v for a pair turns into k = v / own, where own is the pair's number over both directions. k multiplies both directions, with no cap.

derived state: `fx`, `tx`, `hx` in the rows, written beside `fh` on every rows run; `border_table` in the registry's rule, written by `registry_rule`; nothing refreshed in the game or after an edit.
edit time ok: a table lookup per pair of countries replaces two powers, once per composition.

## 2. Run 1: the sim and the app

### The sim

- **`Rule`** loses `g`, `d1_km`, `eps_t`, `tho`, `border_eps`, `u_mean_us`, `border`, `rt`, `open_area`, `open_area_border`, `border_floors`, `LonghaulDefaults` and the `default_*` functions. It gains `near_abroad` and `border_table`, both required: a rule without one is refused at load.
- **`border_table`**: `{"AE": "0 4.55 6.67 ...", ...}`, one string a country, its numbers separated by spaces, the columns in the order of the keys sorted, the country itself 0. `Rule::ok` refuses a table that isn't square, or has a number that isn't finite or is under 0.
  A country the table doesn't have gets 0 with every other (no refusal: the fit needs a new country's rows first; `market_check.py` fails on it).
- **`Rule::closed`** (the old single pack) has no far part. Today `rt == 0` says so. Give it a `tail_onset_km` past any distance on Earth instead (`[1e6, 2e6]`): `tail_on` is then 0, so `ground` never fades and `tail` is 0, and both `rt == 0` branches go with nothing in their place. Its table is empty and its `near_abroad` 1.
- **`domestic_factors`** drops its distance power, since `tail` has the whole curve now: `(domestic, fh x th)`, the second 0 under `near_km` as today. The abroad factors sit beside it as one function that `pair_trip_rule` and `TripPrep::factors` both call, with the same 0 under `near_km`.
- **Rows**: `Row` loses `t` and gains `fx`, `tx` and `hx` with `#[serde(default, skip_serializing_if = "is_zero")]`, exactly as `fh`: Python adds them after the packer, and `market_pack` opens its rows before that. So **the sim doesn't refuse a row without them**; `market_check.py` and `border_fit.py` do (run 2). The row writer in `build.rs` hands them on as it does `fh`. `hx` is for display (T-7842): nothing reads it yet.
- **`zone_nt`** and all that is made of it goes: `ZoneRaw`, `ZoneIn`, the check in `build.rs`, `site_mult`'s second number, `rate_t` of zones and places, `mem.rs`. Zone files that still have it stay valid: the key isn't read.
- **`PairRates`**: `t` is `pop` for every pair. `of(home, ...)`, both `pair_rates(home)` and every sum kept twice "for pairs abroad and at home" lose the argument and the second copy (`market.rs` `Apart`, `place_share`, `closed_places`; `selection.rs`'s `Own::sums`; `corridor_file.rs`; `api.rs`). `PairRule::home` goes too if nothing else reads it.
- **`rel`** (poorer places abroad draw less) goes everywhere: `PairRule`, `directed*`, `TripPrep`'s `rels`, `inc_id`, `general`, `floor`, `selection.rs`, `ClosedPlace`.
- **`borders.rs`** gets simpler:
  - `Borders` holds n x k for each ordered pair of countries, from the rule's table and the sandbox's. `long_b`'s cap at 1 goes, `border_factor` and `pair_floor` go.
  - **`near_scale` and `rule_b` go.** Both directions of a pair now move by the same k with no cap, so a near pair's total from the rows is simply times k.
  - **The world's `closed` list goes**: `WorldIn::closed`, `BorderIn::closed`, `closed_of`, `closed_borders`, `world_json`'s key. It only ever set long trips to 0. Commutes and everyday trips never read it: a closed border's factor of 0 is in the packs.
  - **`Ratios::named`** holds each hand-listed pack pair's final multiplier, used as given: `r.k.min(1. / f)` goes. The sim can't tell v >= 1 from k, so the page works it out (below). The comment on `table_of` and the one in `border_slice.rs` that quotes the old line follow.

### The app

- **`marketRule.ts`** mirrors the sim: `MarketRow` (no `t`; `fx`, `tx`, `near_open`), `Rule`, `tail`, `pairFactors`, `directed`. These go: `pairFloor`, `ruleBorder`, `border`, `nearScale`, `pairRates`, the `LONGHAUL` import and its three `DEFAULT_*`, `CLOSED`. `borderX` is the sandbox's k or 1. `placeTrips` near: the rows' trips x k.
- **`BorderSums`** becomes `{ out, back, commuters, named }`: the pair's trips at number 1 in each direction (the 0.3 in them), two numbers instead of two arrays. Its long trips at ratio k = k x (n(a, b) x out + n(b, a) x back). `borderShare` = the same at k = 1 over (out + back).
  A near pair's rows hold trips made with n, so each direction's part at number 1 is `2t x its part / (n(a, b) x part there + n(b, a) x part back)`, as `workSums` splits them now.
  **`free` in `workSums` works its trips out by itself**: it must use the same two factors as `pairFactors` (0.3, `near_open`, `fx`, `tx`). Take them from one shared function, and t1148 gets a case for it (section 4).
  `named` keys each entry by the pack pair, not by its factor, so that `borderTrips` can look up its multiplier.
- **`borderMults.ts`**:
  - `ownFactor` and `borderTrips` drop their closed cases. `NO_BORDER` goes: k = v / own (1 where own is 0 or missing).
  - `ratioOf`: what commutes made at factor f may rise to is `atMost(f) = v >= 1 ? 1 / f : Math.min(k, 1 / f)`. `kc = atMost(commuteFactor)`, or 1 where that factor is 0, and **the third part is each hand-listed pack pair's final multiplier, `atMost(its f)`**. `borderTrips` reads those multipliers, so page and sim can't differ. The comments and the type in `borderTable.ts` follow.
  - Steps: 0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5, 10, 20, 50, 100, and the pair's own. A step up past the last one stays where it is (a pair's own number can be over 100).
- **The limit**: `BORDER_TOP = 100` and one `isBorderValue(x)` (finite, 0 to the top) beside `savedBorders` in `saveFile.ts`, read by `savedBorders`, the clock worker's `border` op, `stepBorder` and `CountryView.tsx`, whose typed value is clamped to it. The page never sends a value the worker refuses: a refused one breaks undo.
  A pair whose own number is over 100 keeps it until the player changes it, and "Back to" always restores it (it sends null). Saved values from 0 to 1 load as they are.
- **`cities.ts`**: `CLOSED_BORDERS` and `closed` in `marketWorld` go.

No in-game text is added or changed. Hover "Multiplier applied to international travel with Germany" still holds.

### Tests of run 1

| Test | Change |
|---|---|
| `tests.rs` `RULE` | the new keys; a table for the countries the tests use |
| `open_border_area_takes_its_own_factor`, `border_floors_override_open_area_in_rule_and_trip_prep`, `legacy_registry_rule_without_open_area_keeps_eu_floor` | deleted: they check rules that go |
| `pipeline_longhaul_and_borders_json_zero_drift_and_fi_ru_closed` | keeps the comparison of `longhaul.json` with `RULE`, for the keys the rule still has. The closed list part goes: `cross.rs` and `test_crossunit_borders.py` hold it for commutes |
| `t4632.rs` `a_pairs_trips_scale_by_its_ratios` | its last assert (a huge ratio held at 1) becomes: the number times the ratio, with no cap |
| `t4632.rs` `a_hand_listed_pack_pair_is_held_at_one_over_its_own_factor` | the table gives the final multiplier and the sim uses it. Expected trips stay |
| `t4632.rs` `closed_borders_carry_no_long_trips` | deleted. New: a pair with a small number gets that number |
| `t4632.rs` `a_table_is_composed_without_the_corridor_file`, `bad_tables_and_closed_lists_are_refused` | their closed parts go; "another world's file" is made with another border table |
| `t7789.rs` | its fixture's `fx`, `tx`, `near_open`; no `home` argument |

New, in `t4632.rs`, citing `docs/regional.md` "5.1 The total travel market, then rail's share":
1. another number for one pair of countries moves that pair's trips by exactly the ratio, near and far, and no other pair's by a bit;
2. a place with every neighbor abroad sends n x its nearby rate, not the whole of it;
3. domestic trips are equal to the bit under two different tables;
4. a rule without `border_table` or `near_abroad`, and a table that isn't square, are refused.

### What run 1 can and can't check

`agent_cargo.py test --demand`, `agent_cargo.py wasm` and the typecheck. The tree's registry has no table and its rows no `fx` until the rows run, so **t1148, the game, and any test that reads the real registry's rule can't pass before section 4**. Name those tests in the report and leave their expected results alone.

## 3. Run 2: the pipeline and the text

- **`longhaul.json`**: out go `G`, `D1_km`, `eps_t`, `THo`, `Rt`, `u_mean_us`, `border_floors`. In come `near_abroad` 0.3 and `list_strength` 0.7 (from `holiday_places.py`, for both lists). `border`, `border_eps`, `open_area` and `open_area_border` stay: they weigh foreign neighbors in the domestic nearby sum (`zone_nh`), and nothing else.
- **`registry_rule`** leaves out those four, `list_strength`, `far_w` and `rich_draw`, and adds `border_table` from `border_factors.json`'s `factors`, in section 2's format. `assign_places` then writes it as it does now. A new table changes the rule's hash, so every row is redone: right, and about 8 minutes.
- **`fx`, `tx`, `hx`**: one function beside `domestic_rates`, called with it on every rows run and for every row, since one place moves its whole country's. For country B's places j, everything from the rows but the rooms:
  - `own` = `ta` x (1 - `hh`); `rooms` = 100 x rooms beyond the usual x (1 - the country's `home`), from one new method of `Holidays` beside `extras` that shares its `over`; `u` = `own` + s x `rooms`, s = `inc`^0.7.
  - `pr` = `u` / the sum of `u`. A listed place (a whole-place row with a `full_share`) has q = `pr` + `list_strength` x (`full_share` - `pr`).
  - `draw` = `Field.country_draw` of B x the sum of `own` x (q for a listed place, else (1 - the sum of q) x `u` / the sum of the unlisted `u`). **`tx` = `draw` / `ta`**.
  - **`fx` = `far_rate(F, cells, inc, None, makes_abroad, (km to every place, draw - country_draw x own))`**, `cells` the split world around the place (`F.cells(lon, lat, split=True)`), `makes_abroad` from `income_factors(places, "makes_abroad")`. Some of those extras are negative; `fx` still came out above 0 everywhere.
  - `hx` = 1 - `own` / `u`; listed: 1 - (`own` / the sum of `own`) / q, not under 0; left out where 0.
  - Rounded with `g7`. It needs a `Holidays` with `--rows` too, where `_main` makes none today (28 s); reuse the run's own otherwise. `fx` takes about a minute on one core: print progress as `domestic_rates` does.
  - A script that did all of this on 4,944 rows, to copy from: `artifacts/trainworld/scratch/t6730-plan/r17/fx73.py`.
  - A country that isn't in `border_factors.json`: print it by name.
- **`Field`**: `normalisers`, `_terms`'s far terms, `with_rule` and `trip_terms`'s last sum (today's far terms) go. `ground_sum`, `border_weights`, `_ground`, `cells` and the draws stay. `build` stops writing `zone_nt`. `NEAR_ABROAD` is read from `RULE`.
- **`borders.py`**: `long_factor` and `long_pair_floor` go. `long_floor_matrix` stays, without `border_floors`.
- **`longtrip_fit.py`**: `KNOBS`, `tables`, `scenario`, `Market.normalisers`, `Scenario` and its `ratios` and `gt` go. `both_ways`, `average_pair`, `parts`, `pair`, `legs` and `rates` become methods of `Market`. `directed(i, js, d)` follows section 1. `--check` = the registry's rule is the config files' (`registry_rule`), and every survey pair has trips. `tools/demandview/helper.py` calls `Market` directly.
- **`border_fit.py`**: `fx` and `tx` come from the rows, and rows without them are refused as those without `near_open` are. `field_legs` keeps the field sums for the day-trip multiple, with the rows' `fx`. `M0` and the "today" columns go. `today_from_rows` stays under a name that says what it is now, the game's trips by the rows, and the report prints it against the fit's own by pair: that is Done when 2 without the game.
- **`longhaul_fit.py`**: `--write` goes, or it would put deleted keys back.
- **`market_check.py`**: fails on a row with no `near_open`, `fx` or `tx` above 0, and on a country with rows that isn't in the registry's table. `zone_nt` leaves its length check.
- **`checks/landings.test.mjs`**: the line that wants `app trainworld/pipeline/longhaul.json` goes: the app doesn't read that file any more.
- **Where the sim's outside inputs are listed**: the sim's sources stop including `longhaul.json`, so `tools/snap_wasm.py`'s `INPUTS` drops it. `tools/country/setup_sim.py` and `pipeline/simbin.py` need no change, since a test still reads the file.
- **Tests**: `test_market_zones.py` (what is and isn't in the rule's hash: `list_strength` isn't, `near_abroad` and the table are; `fx`, `tx` on a small world: a country's `ta` x `tx` adds up to the same with and without holiday places, a listed place gets its share, no `makes_abroad` line uses the nearest), `test_holidays.py` (its last assert compared `ground_sum` with `normalisers`: goes), `test_longtrip_fit.py`, `test_border_fit.py` (the two tests on today's tail go, the third keeps all but its "today" asserts), `test_crossunit_borders.py` (`test_longhaul_open_area_and_border_floors` keeps the open area's list and 0.5, checked through `long_floor_matrix`).
- **`checks/t1148-market-rule.mjs`**: the `border_floors` case becomes a sandbox case (section 4, check 4).
- **Docs**: `regional.md` 5.1 (faraway trips abroad, "across a border", "Closed borders", "A border table"), `demand-worldwide.md` "Intercity", `ui-inspectors.md` "The country view" (the number, the steps, the limit; a closed border shows its number), `code-map.md`, `data-register.md` "Trips abroad by border", `adding-a-country.md` section 8 (after the rows: `border_fit.py`, then the rows again).
- **Wiki** `between-cities.md`, no review needed:
  - "Who goes": the sentence on the S-curve ends at "a tail of far trips that falls off much more slowly with distance". The `-G` marker and "for trips abroad" go.
  - "Crossing a border ..." becomes: "Crossing a border changes how many long trips people make. The game first works out the trips there would be if the whole world were one country, with the same rules as inside a country. Nearby trips over a border then count for {{pipeline/longhaul.json:near_abroad * 100|0}}% of that. Each pair of countries has a number that brings those trips close to how many people really travel, with some extra on top. Most are under 1. Some are over 1: far more Norwegians go to Spain than its size and distance would suggest. A closed border counts as having no real travel, so it gets only the extra."
  - "Each country's view ...": "lists its neighbours with the number for each border. In a sandbox you can change it: the trips across that border, commutes and everyday trips too, are scaled by the same ratio, and a higher number means more trips."
- **Changelog**, area demand: "trips between countries now follow how much people really travel between them. expect fewer trips between far countries like egypt and japan, and more on pairs like the us and mexico". And: "border multipliers in a sandbox can go above 1".

## 4. After both runs

The orchestrator's steps, in this order (writes shared data in the tree, or needs cores):

1. `rows/work/holswap.py put-new`: the 47 new zone files.
2. The rows with A3's table (`market_zones.py --rows`): the registry gets the table and `near_abroad`, the rows `fx`, `tx`, `hx`. **Base for every comparison with "before F": `artifacts/trainworld/scratch/t7600/rows/5-final`.** For "today", always `rows/0-before`.
3. `border_fit.py` on those rows. F's table is this one, not A3's.
4. The rows again. It doesn't need a second round: nothing the fit reads depends on the table.

Then the checks, by the builder (resumed) or the orchestrator:

1. **Domestic equal to the digit**: `artifacts/trainworld/scratch/t7600/s2/inventory/cmp_rows.py <old registry> <old rows> <new registry> <new rows> domestic`. The rule's deleted keys are printed, not failed.
2. **The game makes the fit's trips**: every pair over 100 a day within 5%, the world within 2%, on the average day, read from the game; Lesotho to South Africa and Cambodia to Vietnam by name.
3. Cairo to Tokyo and Dhaka to China under a tenth of `rows/0-before`. The fit's totals within 3% of targets 9.92M, lifted 11.53M, no border 40.9M. Every country's `ta` x `tx` summed equal to the same with no holiday places (1e-6). Each of the 59 listed places' part of its country's sum within 0.001 of `share_70` in `artifacts/trainworld/scratch/t6730-plan/r17/shares71.csv`, and its visitors from abroad within 10% of `at70_m` there, a wider gap explained.
4. **t1148**, two new cases: a sandbox table with one pair at 5 and one at 0.2, page against sim; and, for Norway, each pair's long trips in `countrySums` against the sum of `placeTrips` over its places, within 1e-6 (this one covers `free`).
5. **One game run**, in a sandbox: Germany to the Netherlands typed as 5 holds, survives save and reload; undo, then redo, returns to it after 3 s; a screenshot of Norway's view with numbers over 1.

Stop rules: any difference in check 1 stops the switch. A pair off in check 2 is explained, never tuned.

## Done when

| Check | In t7790 now | After |
|---|---|---|
| `node trainworld/checks/t1148-market-rule.mjs` | 3 PASS | all PASS, with the two new cases |
| `longtrip_fit.py --check` | no FAIL | no FAIL, in its new form |
| `market_check.py` | 0 problems, with the 47 new zone files in | 0 problems, with its new rules |
| `agent_cargo.py test --demand` | 97 passed | all pass; the deleted and new tests as listed |
| `pytest` on the five Python test files of section 3 | to be run first by run 2's builder | all pass |
| `npm run check --prefix trainworld/app` | to be run first by run 1's builder | clean |
| section 4's checks 1 to 5 | | as written there |

    venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand
    venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
    npm run check --prefix trainworld/app
    venv/Scripts/python.exe -m pytest trainworld/pipeline/test_border_fit.py
    venv/Scripts/python.exe trainworld/tools/wiki_build.py
    node trainworld/checks/gates.mjs --change feature

Guess: run 1 110 minutes, run 2 80. It lands with the switch's other steps and is only ever reverted with them.

**Not in this part**: `tools/gtmdview_plan.py` reads the old border rule and `M0`, so the GTMD viewer is broken from here until landing G. G also takes the `--near-open` command and what is left of `longhaul_fit.py`, whose model is gone from the game.

## Production files

(Run 2. Run 1 is written and reviewed, 12-26; its list is below.)

- `trainworld/pipeline/longhaul.json`
- `trainworld/pipeline/market_zones.py#Field#registry_rule#near_open#far_rate#domestic_rates#build#_main`
- `trainworld/pipeline/holiday_places.py#Holidays`
- `trainworld/pipeline/borders.py#long_pair_floor#long_factor#long_floor_matrix`
- `trainworld/pipeline/longtrip_fit.py#*`
- `trainworld/pipeline/border_fit.py#*`
- `trainworld/pipeline/longhaul_fit.py#*`
- `trainworld/pipeline/test_market_zones.py#*`
- `trainworld/pipeline/test_holidays.py#*`
- `trainworld/pipeline/test_longtrip_fit.py#*`
- `trainworld/pipeline/test_border_fit.py#*`
- `trainworld/pipeline/test_crossunit_borders.py#*`
- `trainworld/tools/demandview/helper.py#*`
- `trainworld/tools/snap_wasm.py#*`
- `trainworld/tools/pack_integrity.py`
- `trainworld/checks/market_check.py#*`
- `trainworld/checks/t1148-market-rule.mjs#*`
- `trainworld/checks/landings.test.mjs#*`
- `trainworld/docs/regional.md`
- `trainworld/docs/demand-worldwide.md`
- `trainworld/docs/ui-inspectors.md`
- `trainworld/docs/code-map.md`
- `trainworld/docs/data-register.md`
- `trainworld/docs/adding-a-country.md`
- `trainworld/wiki/between-cities.md`
- `trainworld/wiki/read/between-cities.md`
- `trainworld/changelog/next.json`

## Run 1's files (done)

- `trainworld/sim/src/demand/intercity.rs#Rule#LonghaulDefaults#longhaul_defaults#pair_floor#border_factor#ZoneRaw#ZoneIn#Row#WorldIn#Place#PairRates#PairRule#pair_trip_rule#Zone#domestic_factors`
- `trainworld/sim/src/demand/intercity/borders.rs#*`
- `trainworld/sim/src/demand/intercity/build.rs#compose#build_for#closed_borders#world_json#world_rows_for`
- `trainworld/sim/src/demand/intercity/corridor_file.rs#TripPrep`
- `trainworld/sim/src/demand/intercity/market.rs#directed#directed_by#directed_with#place_share#closed_places`
- `trainworld/sim/src/demand/intercity/selection.rs#*`
- `trainworld/sim/src/demand/intercity/api.rs#place_trip_bands`
- `trainworld/sim/src/demand/intercity/mem.rs#mem_report`
- `trainworld/sim/src/demand/intercity/tests.rs#*`
- `trainworld/sim/src/demand/intercity/t4632.rs#*`
- `trainworld/sim/src/demand/intercity/t7789.rs#*`
- `trainworld/sim/src/demand/border_slice.rs#*`
- `trainworld/app/src/game/marketRule.ts#*`
- `trainworld/app/src/game/borderMults.ts#*`
- `trainworld/app/src/game/borderTable.ts#*`
- `trainworld/app/src/game/cities.ts#CLOSED_BORDERS#marketWorld`
- `trainworld/app/src/workers/saveFile.ts#savedBorders`
- `trainworld/app/src/workers/clock.worker.ts#*`
- `trainworld/app/src/ui/inspector/CountryView.tsx#*`
- `trainworld/changelog/next.json`

## Fixes from the check (T-7796-check.md, 12-26; they win over the text above)

1. **A missing number stops a build (run 2):** `trainworld/tools/pack_integrity.py`, the gate before every build and freeze, also refuses a row whose `fx`, `tx` or `near_open` is missing or not over 0 where its country has a border number, and a registry whose market rule has no `border_table`. Otherwise the game would load such rows and quietly make no trips abroad. If some places rightly have 0, say which and why.
2. **Run 1 also leaves `pipeline_longhaul_and_borders_json_zero_drift_and_fi_ru_closed` (tests.rs) failing**, since `longhaul.json` gets `near_abroad` in run 2. From run 2 on that test adds an empty `border_table` itself. `corridor_file()` takes `BorderIn::default()` once `closed` is gone.
3. **A sandbox value of 0 on a named pair (run 1):** the pair's number is now the final multiplier, so `borders.rs` accepts 0 (it drops `f > 0.`). Changed expected result, approved: `t4632.rs`, `{"p0|p1": 0}`, from `base.0 * 20.` to 0.
4. **`tools/snap_wasm.py`'s `INPUTS` line moves to run 2**: T-7947 holds that file while run 1 builds.
