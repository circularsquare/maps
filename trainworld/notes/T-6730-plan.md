# T-6730 plan: trips abroad are the domestic rule over the whole world, times one number per country pair

Rewritten 12-24 (night) after Anita agreed the model; it replaces every earlier version (this file's git history). Her calls: the first block of
`T-6730.md`. How each pair's real figure is set, with sources, tests and what was tried: `T-6730-targets.md` (built, in master). The domestic side:
`T-7600-plan.md`. The one update both go out in: `T-7600-joint.md`. Figures are one-way trips by residents of the first country on the average day,
x1.2 included, from what-if runs on the 12-24 rows (`artifacts/trainworld/scratch/t6730-plan/r14/`: nopot11.txt, column "pot"; one10.txt, "x1").

## The rule

rule: trips abroad are what the domestic rule would give if the whole world were one country, times one number for the pair of countries;
exceptions: none in the rule (a closed border is a pair whose number is a tenth of what it would be open).

For place or zone i in country A and j in country B, a weekday, `s` the income factor (income over the US's, at most 1, to the power 0.7):

1. **Nearby** = `g_i` x `near_open_i` x ground(d) x `a_j`. `g_i`, ground and `a_j` are the domestic ones. `near_open_i` is the one correction: domestic
   shares a person's nearby pot over the people around them with foreigners at a reduced weight; for "no border" they count whole. It is
   (that reduced sum) / (the plain sum) at the place's centre, 0.17 to 1, the middle person's 0.93.
2. **Faraway** = people x `fx_i` x fade-in(d) x d^-1.4 x `ta_j` x `tx_B`. `fx_i` = W x s x (i's regional income factor) x F_i / Q_i: domestic's own function
   (`fh`), run with "the country" being the whole world. W is domestic's 5.51 per 1,000 a weekday, before domestic's last factor.
   `tx_B` = B's people x s / the sum of `ta` over B: density moves trips inside a country and never adds any to it (her call), and a country draws by
   its people and income. Income here is the domestic term: `a` and `ta` carry s already; inside one country it cancels.
3. **Times n(A, B)**, the border number, from the table `pipeline/border_fit.py` writes. It may be over 1 (Norway to Spain 14, Norway to Sweden 0.87).
   n = 1.2 x (real + lift x max(0, no border - real)) / no border; lift = 0.07527 x A's income^0.5; "no border" is 1 + 2 above.
- No distance limit of its own: as for domestic trips, nothing faraway between places whose centres are under 250 km apart.
- Domestic's own level L (0.9993) is left out here, since domestic's stored L also carries domestic's last factor.

**Invariant:** changing a pair's number changes that pair's trips and nothing else. A trip a border stops is not made; it doesn't move elsewhere.

**Why `near_open` is needed** (r14/asis12.txt): without it "no border" is up to 6 times too big where most people around are foreign. World 14.5M to 16.4M a day,
Hong Kong to China 408,000 to 618,000 (real 311,000), Nepal to India 10,000 to 63,000 (real 900). **One number a place is enough** (r14/within13.txt,
30 border places, zone by zone): 1-5% of a place's nearby trips abroad would start in another zone, at most 10% (Tijuana, Dammam); the place's
total is put right by the fit. The old plan stored it per zone, which cost a 3 h pass over every place.
**Why pots at all** (r14/nopot11.txt): without them dense borders grow (Netherlands 6.9 to 9.0 trips abroad a person, real 4.7).

## What it gives

| | Today | Real | New |
|---|---|---|---|
| World, a day | 19.40M | 10.59M | 14.49M |
| Per person per year: Netherlands | 12.5 | 4.7 | 6.9 |
| France | 6.5 | 1.8 | 2.7 |
| Britain | 3.0 | 3.4 | 4.2 |
| Norway | 3.5 | 7.3 | 8.9 |
| US | 0.92 | 1.00 | 1.30 |
| Japan | 1.87 | 0.47 | 0.66 |
| China | 0.09 | 0.21 | 0.28 |
| India | 0.03 | 0.04 | 0.07 |
| Egypt | 1.34 | 0.15 | 0.21 |

"Real" is the fit's target; it moves a little with the model where an overnight count is turned into all long trips. Known misses, told to her: India to
Bangladesh about 44,000 a day (real 3,800); Mexico City 7% of Mexico's trips abroad (17% of its people); Tokyo 35% of Japan's (really about 45%).
The multiplier 1.2 is hers and may go up at the very end; about 1.6 would hold today's world total (1.2 x 19.40 / 14.49).

## What is stored

| Number | How many | Where | Written by | Rewritten when |
|---|---|---|---|---|
| `near_open` | 1 a place | zone file, copied to its row by `market_pack` (as `px`) | `market_zones.build` | with `zone_ng`: same field, same inputs |
| `fx`, `tx` | 2 a place | rows | the rows step, beside `fh`, by the same function | every run |
| n(A, B) | 1 a directed pair, 145 x 145 | registry `market.rule.border_table`, from `border_factors.json` | `border_fit.py`, then `assign_places` | a fit; it redoes every row (8 min) |

- The table adds 116 KB to the 3.5 MB registry (39 KB zipped).
- `market_pack` needs `near_open` before it adds up near places zone by zone, so it can't be added to the rows afterwards as `fh` is. That is why it sits in the zone file.
- `near_open` has to be made from the same sum as `zone_ng`. If the visitors step puts visitors into that sum, its pass rewrites `near_open` too.

derived state: `near_open`, `fx`, `tx`, each written by the command that writes what it is made from; nothing refreshed in the game or after an edit.
edit time ok: a table lookup replaces a power, once per pair of countries per composition; no loop, cache or scan added. More or fewer solved pairs: the
joint file's solve-work check with its stop rule.

## Landings

| Landing | Owner | Minutes | When | Moves trips |
|---|---|---|---|---|
| D. Sandbox border values above 1 | trainworld | 60 | any time | no |
| B. `near_open` in the zone files and rows, unread | world data (one builder, pipeline and sim) | 50, then a fill of about 10 min and a rows run | after T-7600 B | no |
| A3. The fit follows the model | world data | 75 | after B and its rows run | no |
| F. The switch | trainworld (sim, app), world data (runs) | 50 + 40 | step 4 of the switch days | yes |
| G. Tools follow, leftovers go | world data | 35 | after F | no |

Gone against the old plan: E (T-7600's landing B does it), C and its 2.5 to 3 h data pass, the four per-zone arrays, everything for "elsewhere".
Minutes are guesses set beside T-7577 (47), T-7609 (33) and the old plan's figures. All Opus: a wrong number here is quiet.

### D. Sandbox border values above 1
One shared limit beside `savedBorders` in `saveFile.ts` (finite, 0 to a top value), read by the clock worker's `border` op, `savedBorders` (so `sharedSave.ts` and both
`clockSaveOpen.ts` calls follow), `stepBorder` and CountryView's typed value, which clamps to it so the worker never refuses a value the page sent (a refused value breaks
undo: `T-6730-read-undo.md`). The cap at 1 and `NO_BORDER` go: a value is the pair's own number. Saved values of 0 to 1 load as they are. The top value: 100. A pair whose own number is
over that keeps its own number until the player changes it, and can always be set back to it. One test's expected result changes: `a_pairs_trips_scale_by_its_ratios` (t4632.rs) asserts that a huge
ratio is held at 1; it then asserts number x ratio, with no cap.

### B. `near_open`, unread
- `pipeline/market_zones.py`: a function `near_open(F, lon, lat, country, inc)` = `Field.normalisers`' ground sum / `Field.trip_terms`' plain ground sum; `build` calls it once, at its zones' people-weighted centre, and writes the number.
- A one-off `--near-open` command, shaped like `parts_only`, adds it to every zone file as it stands and changes nothing else (the field takes about 20 ms a place, 2 min; the rest is reading and writing 4,944 files). The
  orchestrator runs it with the world queue empty, then the rows step, which redoes every row since every file changed. The command is deleted in G.
- Sim: `ZoneRaw`, `ZoneIn`, `Place`, `Row` carry it (`#[serde(default)]`), as `px` is carried. Nothing reads it.
- `checks/market_check.py`: present, over 0 and at most 1 in every file.

### A3. The fit follows the model
- **Unit trips come from the rows, place to place**, as the game will make them: 1 and 2 of the rule with n = 1. The field then supplies only the day-trip multiple (a ratio per cell, as today). This replaces `unit_legs`, `fill_missing_units` if
  nothing else needs it, and the cross-check against `place_legs`. Reason: on the field a destination weighs what its map cells hold, in the game what its place holds; the two differ 1.8 times for Macau.
- `fx`, `tx`: the function the rows step will call in F (`market_zones.py`), called here directly, so fit and game can't differ. If T-7600's `fh` function isn't in master yet, A3 writes the shared one (country or world by a flag) and T-7600 C uses it.
- Near places (under 250 km): a row holds one total for both directions, made with today's border weights. Split it by each direction's own terms at the centres, as `Scenario.legs` does, and take today's weight out. **Where the centres give nothing**
  (both ways 0 because they are under 25 km apart: Macau and Zhuhai, Kinshasa and Brazzaville), distance is the same both ways and cancels, so split by rate x arriving weight alone; today those trips are "unassigned". A closed pair has no near total: use the centres.
- Levels go: `FAR_LEVEL`, `NEAR_LEVEL` (T-7600's landing A put it there), `far_levels`, `near_levels`, `no_border`'s two factors, the open-area read. The "no border" of a pair is its unit trips.
- Unchanged: the ladder of targets, the lift, the multiplier 1.2, closed at a tenth, the hand table.
- A worker runs `--dry` only. The orchestrator's run writes `border_factors.json`, then `gtmdview_plan.py`. Nothing in the game reads either yet.

### F. The switch
Built in the switch days' one tree, after T-7600 C, income by region and visitors. Run 1, sim and app:
- T-7600 B's function (the four numbers of a zone or place for a domestic or an abroad pair) answers for an abroad pair: leaving nearby `g x near_open`, leaving faraway `pop`, arriving nearby `a`, arriving faraway `ta` (or the visitors step's weight for foreign travelers).
- The pair's faraway factor abroad is `fx x tx x` fade-in `x d^-1.4`, the expression T-7600 C wrote for domestic with `fh`. Both kinds then use one curve: `domestic_fall` stays as the one power.
- The border number comes from the table, in Rust and `marketRule.ts`. A closed border's long trips come from the table too; commutes and everyday trips across it stay 0.
- Refused at load: a rule without the table, a row without `near_open`, `fx` or `tx`. No fallback, or a wrong curve would load quietly.
Run 2, pipeline and text: `assign_places` copies the table into the rule; the rows step writes `fx`, `tx`; docs, wiki, changelog, tests.

Then the joint file's step 5. **The border fit's second run there prints the same trips, not the same numbers, if the domestic refit moves W**; compare trips per pair.

### G. Tools follow
`longtrip_fit.py`: `KNOBS`, `Scenario.ratios`, `Market.normalisers`, `Field.with_rule` and the `closed` table go; abroad is table x unit trips. `gtmdview_plan.py` stops reading the income rule. `market_zones.build` stops writing
`zone_nt` and `Field` drops its faraway sums (files that have them stay valid). `purpose_fit.py` (T-6742's trial model, open, P3) reads those sums: it goes, with its test, and T-6742's note says which commit has it. The `--near-open` command goes.

## Deleted

- A3: the levels, field unit legs, the "no border" factors (above).
- D: the cap at 1 (`borders.rs` once, `marketRule.ts` twice) and `NO_BORDER`.
- F, trip side: the income border rule and the open-area floor (`border_factor`, `pair_floor`, `ruleBorder`, `pairFloor`, `long_factor`'s income branch), `border_floors`, "closed means no long trips" (`Borders::of`, `borderX`, `ownFactor`), the poorer-destination term `eps_t`, the
  old faraway curve and rate (`G` 0.703, `D1_km`, `Rt`, `THo`, `u_mean_us`, the `t` of zones, places and rows), `pull_gamma_x` if the visitors step left it. No second model stays.
- Kept in `longhaul.json` and `market_zones.Field` only: `border`, `border_eps`, `open_area`, `open_area_border`, the weights in the domestic nearby share.

## Done when (set before the first run)

- **B**: the rows run after the fill gives master's rows byte for byte but for the new field; `market_check.py` 0 problems.
- **A3**: every pair with a target within 1% of 1.2 x (target + lift) in the fit's own trips; a closed pair at a tenth of its open figure; world total within 4% of 14.49M and targets within 2% of 10.59M (the what-if counted on the field); Macau, Hong Kong, Luxembourg,
  Bahrain, Macau to China and Kinshasa to Brazzaville printed with their unit trips on the field and from the rows; the table under "What it gives" printed again, with nothing in it a player would call obviously wrong.
- **D**: 5 typed in a sandbox holds, survives save and reload, passes the shared-save check; undo then redo returns to it after 3 s.
- **F**, in the tree, new rows against step 3's:
  1. domestic equal to the digit (`cmp_rows.py`'s domestic side, from the T-7600 session);
  2. every pair over 100 a day within 5% of its number x its unit trips from the fit; the world within 2%. The gap is the 0.01-a-day cut on zone pairs and near places' split;
  3. Cairo to Tokyo and Dhaka to China under a tenth of today's;
  4. `t1148` passes (the app's copy), `longtrip_fit.py --check`, `market_check.py`;
  5. tests show: a changed number moves only its pair; a place whose neighbors are all abroad sends number x pot and not its whole pot; domestic trips are bit-equal with and without the table; a closed pair gets a tenth of open; a rule or row lacking a key is refused.
- **Her look**, once, on the whole update: the five countries' top rows she picks in twtrips "Before and after", and her play.

Stop rules: any difference in F 1 stops the switch. A pair off in F 2 is explained, never tuned. After the landing F is only ever reverted with the other three steps.

### Checks for a builder

    venv/Scripts/python.exe trainworld/pipeline/border_fit.py --dry                          A3
    venv/Scripts/python.exe -m pytest trainworld/pipeline/test_border_fit.py                 A3
    venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand                    B, D, F
    venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm                             D, F
    npm run check --prefix trainworld/app                                                    D, F
    node trainworld/checks/t1148-market-rule.mjs                                             D (as on master), F
    venv/Scripts/python.exe trainworld/tools/wiki_build.py                                   F
    node trainworld/checks/gates.mjs --change feature                                        all

One game run each: D, the sandbox case above; F, the country view of Norway or Germany with numbers over 1.

## Tests that change (F)

`tests.rs`: `RULE` and the border and closed-border tests (closed means a tenth, not 0); `t4632.rs`'s closed cases; `t1148`'s `border_floors` case becomes a border table case; `test_crossunit_borders.py`; `test_longtrip_fit.py` in G.

## Production files

- D: `app/src/workers/saveFile.ts#savedBorders`, `app/src/workers/clock.worker.ts` (the `border` op), `app/src/game/borderMults.ts#stepBorder#ratioOf#NO_BORDER`, `app/src/game/marketRule.ts#border#borderLong`, `app/src/ui/inspector/CountryView.tsx#CountryView`,
  `sim/src/demand/intercity/borders.rs#long_b`, `sim/src/demand/intercity/t4632.rs`, `docs/ui-inspectors.md`
- B: `pipeline/market_zones.py#build#_main` and `near_open` (new), `sim/src/demand/intercity.rs#ZoneRaw#ZoneIn#Place#Row`, `sim/src/demand/intercity/build.rs#build_for#world_rows_for`, `checks/market_check.py`
- A3: `pipeline/border_fit.py`, `pipeline/test_border_fit.py`, `pipeline/market_zones.py` (the `fh` function, shared), `pipeline/border_factors.json` and `tools/gtmdview/plan-countries.json` (the orchestrator's run)
- F: `sim/src/demand/intercity.rs#Rule#pair_floor#border_factor#longhaul_defaults#pair_rule`, `intercity/build.rs#build_for`, `intercity/market.rs`, `intercity/borders.rs#Borders::of#long_b#rule_b#near_scale`, `intercity/corridor_file.rs#TripPrep`, `intercity/selection.rs`, `intercity/api.rs#place_trip_bands`,
  `app/src/game/marketRule.ts`, `app/src/game/borderMults.ts#ownFactor`, `pipeline/market_zones.py#assign_places`, `pipeline/borders.py#long_factor#long_pair_floor`, `pipeline/longhaul.json`, `checks/t1148-market-rule.mjs`, `checks/market_check.py`, the tests above, the docs below
- G: `pipeline/longtrip_fit.py`, `pipeline/test_longtrip_fit.py`, `pipeline/market_zones.py#Field`, `pipeline/purpose_fit.py`, `pipeline/test_purpose_fit.py`, `tools/gtmdview_plan.py`

Readers of what F moves were listed on 12-17 and 12-23 (`T-6730-readers.md`); T-7600's landings 0, B and C change those callers first, so F's builder greps again by name.

## Text (drafts; the wiki needs no review)

- Wiki `between-cities.md`, "Crossing a border ...": "Crossing a border changes how many long trips people make. The game first works out the trips there would be if the whole world were one country, with the same rules as inside a country. Each pair of countries then has a number
  that brings those trips close to how many people really travel, with some extra on top. Most are under 1. Some are over 1: far more Norwegians go to Spain than its size and distance would suggest. A closed border keeps a tenth of what it would have if it were open."
- "Each country's view ...": the last clause becomes "and 1 means as many trips as with no border".
- The first paragraph's sentence on the thin tail of far trips goes with the old curve; T-7600 rewrites that paragraph.
- Changelog, area demand: "trips between countries now follow how much people really travel between them. expect fewer trips between far countries like egypt and japan, and more on pairs like the us and mexico".
- In-game strings: none added or changed by F. D changes none unless the builder finds one naming the cap.
- Docs: `regional.md` 5.1, `demand-worldwide.md` "The world market's long trips", `demand-plain.md`, `ui-inspectors.md` "The country view", `code-map.md`, `world-run.md` (what `near_open` needs), `data-register.md`; `DECISIONS.md`: T-4617's line on balancing again is replaced.

## What the player will see

Fewer trips abroad in the world, by about a quarter, very different by country. Open European borders fall most (Germany to the Netherlands 252,000 a day to 130,000); Singapore to Malaysia 337,000 to about 130,000; Hong Kong to China 733,000 to 408,000; far pairs that were inflated nearly vanish
(Cairo to Tokyo, Dhaka to China). Some rise: US to Mexico 108,000 to 423,000, China to Hong Kong 60,000 to 320,000, Germany to Spain 21,000 to 83,000, Norway to Spain. Domestic trips don't change with F. Old saves load as before: they hold no trips, only a sandbox's own border values.
visible: as asked. The sandbox values above 1 are her 12-17 yes.

## Not in this plan

Visitors and holiday places (T-6846, in the T-7600 session; the old rule for them was wrong). Everyday trips over borders (T-7559). The explorer's airport catchments (T-6847).

goals: none further away. Demand 6 (border trips match real counts) is about commutes and everyday trips: untouched. limits: ok, no fixed speed or memory number.

VERDICT: simplest
