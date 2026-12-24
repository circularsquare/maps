# T-7600 plan: DRAFT, PARTLY WITHDRAWN 12-23 20:40

**Do not build from this file.** Her 20:40 message (calls table, notes/T-7600.md): the near kind must not be moved to
"all inside the country". Withdrawn: the near kind's home-only sum, the floor, the world near level, the row fields
`gh`, `th`, landings H2 and H4, and every figure for shorter long trips. Still standing: the rule for a country's
trips over 300 km (14.4 x income factor x far share, soft edge), the far kind taking what the near kind leaves, the
deletes of the fitted far levels. A rewrite follows her answer on what "separate" means.

# T-7600 plan: long trips inside a country from one rule, spent at home

Written 12-23 by the T-7600 planning session. Her calls are the table at the top of notes/T-7600.md; the findings and
every figure below are in that file under "Planning session, 12-23". Scripts and outputs:
artifacts/trainworld/scratch/t7600/ (lev, far, dist, kinds, zones, zones_floor, city; the reviewer's own in check2/;
the code inventory in build/report.md, read on master after 506280699). Everything was worked out at the place
centres or from the zone files' stored sums. No solve, no rows build and no game run was made for this plan.

Unit throughout: one-way trips inside the country, straight line between place centres, all modes, per 1,000 residents
on the average day, the holiday tilt in.

## Decided (her words, 12-23; full rows in notes/T-7600.md)

- The fit should not be shaped by the US and Japan setups: "we should maybe rework some of these things completely".
- The game need not match real travel where people can't travel but would with trains everywhere.
- Home and abroad are separate: "yes lets go separate". Trips at home never depend on what is abroad.
- Crowding must not scale a country's total: "we should make the crowding effect not able to scale the total amt of
  domestic long trips tho within a country".
- A country's trips over 300 km = a world number x income factor x far share, with "a flat 1.2x on all this": "in
  concept this looks great to me".
- The simple version: the near kind is the same everywhere and the far kind takes what is left ("ok.", 20:25, to that
  question). "i dont wanna introduce full extra degrees of freedom if we can avoid it".
- Holiday places (Jeju, Florida, Gold Coast) are a later piece: "lets do jeju type later. its its own thing."
- She does not mind the curve-smoothness limit: "idrc about smoothness".
- Income by region: a lean against (20:05); it is out of this plan.
- Order: "we should do domestic long trips fit and then abroad fit once we are ready to do this, and land it all at
  once in some future update".

Open with her when this was written (asked 12-23, see "Acks due to her"): the floor for places with almost nothing in
reach at home; what the trips abroad fit uses as its "no border" level; Beijing-Shanghai at about 20 thousand a day.

## The fault, checked in code

Today (docs/regional.md 23-52; `sim/src/demand/intercity/market.rs:374` `directed_by`; `pipeline/market_zones.py:319-342`):

    near = kR x g_i x near_curve(d) x a_j            g_i = sum over zones of pop x R x s / zone_ng
    far  = kT x (1 + pull_j) x t_i x far_curve(d) x ta_j x rel      t_i = sum of pop x Rt x s x u^0.503 / 1.2413 / zone_nt

1. `zone_ng` and `zone_nt` are sums over the whole world, foreign places in at a border weight. So how much of a
   resident's budget stays at home depends on what lies across the border: France keeps 12% of its far budget, Japan 40%,
   the US 72% (T-7600.md "The parts of a country's far trips").
2. `[kR, kT]` (`pipeline/longhaul.json:32-44`) then repairs that with four hand-fitted pairs: US [0.910, 2.001], Japan
   [0.802, 1.833], Europe's open area [1.149, 3.899], everyone else the US-Japan average [0.856, 1.917], plus tonight's
   interim cut for eight countries (commit 506280699). A country nobody fitted inherits two countries' geography.
3. The far budget carries the home cell's crowding (u^0.503), so a crowded country makes more far trips in all:
   Japan's far budget is 1.81 times an equal-income country's.
4. Result against real figures (T-7600.md "Helpers' figures", "The second look"): China 10.2 against 5.3, Japan 8.4
   against 4.8, India 5.5 against about 2.2, while Canada 3.7 against 5.0 and Australia 3.4 against 8.2.

## Simplest model and the invariant

Two kinds of long trip stay, with today's curves, weights, income power, crowding powers, tilt and resort factor. What
changes is how many of each a country makes.

**Near kind (25 km up, fading out from 300 to 700 km as today).** Each zone spends its near budget at home only:

    home sum of a zone      H_g = zone_ng x zone_dg          (exact: home terms have weight 1; no zone file is rebuilt)
    near trips, home pair   = L x pop x R x s x near_curve(d) x a_j / max(H_g, floor)

One world level L, set once so that US residents' home trips of 100-300 km equal master's (T-6732's survey fit, 32.0);
about 0.90. One floor, 1% of the US resident's median H_g (about 2.5 in the sum's units), so a zone with almost
nothing in reach spends only H_g / floor of its budget (Singapore, Bahrain, Malta, Macau; 68 zones have H_g = 0).

**Far kind.** No sharing-out per origin at home:

    far trips, home pair    = C_c x m_i x (1 + pull_j) x far_curve(d) x ta_j x rel       m_i = sum of pop x Rt x s x u^0.503 / 1.2413

One number per country, C_c, worked out by the pipeline, never fitted by hand:

    far share F_c  = people-weighted mean, over the country's residents, of the share of fellow residents past the edge
                     (place centres; own place in the denominator; edge soft from 240 to 360 km)
    rule total     = 14.4 x s_c x F_c x people / 1,000 a day            (s_c: the people-weighted income factor)
    C_c            = max(0, rule total - near kind's home trips over 300 km) / (far trips over 300 km at C = 1),  tilt in

**Invariants.** (1) A country's home trips of either kind do not move when anything abroad changes (a border factor, a
foreign place added, another country's level). (2) For every country with C_c > 0, its home trips over 300 km equal
14.4 x s_c x F_c. (3) Crowding, the tilt, the resort factor and the weights move trips between a country's pairs and
never change its total over 300 km.

**The rule a player could follow:** people make long trips inside their own country at a rate set by its income and by
how much of the country lies far from them. Exceptions: (a) where the near kind alone is over the rule the total stays
over (Greece 5.5 against 3.6, Paraguay, Honduras; Belarus barely): keep, a second number to cut them is not worth it.
(b) the floor for places with almost nothing in reach: keep, without it Singapore's home trips are 39 times today's.
(c) the eight interim levels of 0.5.1 and the four blends: drop, in the switch landing.

Why this is the simplest that works (each alternative was run; T-7600.md has the tables):
- New level numbers in today's sharing reach the same totals (the reviewer: a level is a plain multiplier) but need
  far levels from 0.4 to 630, keep the world sums with border weights alive for home trips, and move whenever a border
  weight moves. Rejected.
- Sharing the far kind per origin at home (the same budget for everyone) needs a second floor (`zone_dt` is 0 in every
  zone of 42 countries and tiny in parts of 31 more) and scores a little worse on Japan's 67 and the US's 985 counted
  pairs (weighted miss 0.56 and 1.00 against 0.44 and 0.95). Rejected.
- One number per country on every trip over 300 km of both kinds needs a fitted world far level, a factor on the near
  kind past 300 km in about ten places of code, and a new stored sum per zone for departures. Rejected by her 20:20 lean.
- A distance falloff in the far share: best at a power of 0.25, within noise of none (0.221 against 0.269). Left out.
- A stay-home constant in place of the floor (H / (H + K)): a K big enough for Singapore takes 10-25% off Brazil,
  Russia, Canada, Norway, New Zealand. The hard floor touches under 1% of people in every country over 20M.
- Income by region, crowding dropped at the origin: withdrawn (T-7600.md).

VERDICT: simplest

## What gets re-tuned

| Constant | Now | After | From |
|---|---|---|---|
| near level | 0.856, 0.910 (US), 0.802 (Japan), 1.149 (Europe's open area) | one L, about 0.90, computed so the US's 100-300 km stays | T-6732's US survey fit |
| far level | 1.917, 2.001, 1.833, 3.899; interim 1.3 (seven countries), 1.2 (Japan) | gone; C_c per country from the rule | the rule |
| world number | none | 14.4 per 1,000 a day | 12 fitted on twelve countries with a real figure (far.py; 11.6 at the plain fit), x her 1.2 |
| edge of "far" | none | soft, 240 to 360 km | the reviewer's edge test: Korea swings 0.20 to 0.02 between 270 and 330 km with a hard edge |
| floor | none | 1% of the US resident's median home near sum | zones_floor.py |
| R, Rt, curves, income power 0.7, crowding powers, tilt, resort factor, border factors | | unchanged | |

## What it does (place-level scripts; the after-check holds the real figures)

Trips over 300 km, tilt in. "0.5.1" is before tonight's dampening.

| | real | 0.5.1 | rule | near kind's part | far kind's part |
|---|---|---|---|---|---|
| US | 10.2-14.2 | 15.0 | 13.5 | 6.5 | 7.0 |
| China | 5.3 (4.6-6.3) | 10.2 | 6.1 | 3.6 | 2.5 |
| India | about 2.2 (a guess) | 5.6 | 3.1 | 1.8 | 1.3 |
| Japan | 4.8 | 8.4 | 6.0 | 2.5 | 3.5 |
| France | 7.3-8.6 | 8.7 | 7.7 | 6.1 | 1.6 |
| Germany | 6.5 | 7.9 | 6.4 | 5.4 | 1.0 |
| Britain | 2.4 | 3.9 | 3.1 | 2.5 | 0.6 |
| Korea | 2.2 without Jeju | 1.7 | 1.5 (soft edge) | 1.7 | 0 |
| Turkey | 3.8 | 8.3 | 6.4 | 4.9 | 1.5 |
| Russia | 4.2 | 8.7 | 8.7 | 4.9 | 3.8 |
| Brazil | about 2.6 (a guess) | 6.8 | 5.1 | 2.7 | 2.4 |
| Indonesia | about 1.6 (a guess) | 5.3 | 3.7 | 1.2 | 2.5 |
| Australia | 8.2 | 3.6 | 9.5 | 1.4 | 8.1 |
| Canada | 5.0 | 3.9 | 9.5 | 3.0 | 6.5 |

By distance: China 4.2 at 300-700 km and 1.9 past 700 km (real x 1.2: 3.7 and 2.6); Japan 4.7 and 1.3 (4.2 and 1.6).
Beijing-Shanghai about 20 thousand a day both ways (real about 50, of which 23.6 by air is published; about 37 in
0.5.1 tonight). Tokyo-Osaka about 190 thousand (real 138; 327 in 0.5.1 before the dampening).

Share of the near budget spent at home, zone by zone (zones_floor.txt; today is level x home share): Switzerland 0.70 to
0.90, Austria 0.59 to 0.90, Belgium 0.70 to 0.90, Denmark 0.71 to 0.90, Czechia 0.63 to 0.90, Slovenia 0.41 to 0.90,
Croatia 0.45 to 0.90, Hong Kong 0.10 to 0.73, Luxembourg 0.08 to 0.90, Singapore 0.02 to 0.11, Bahrain 0.02 to 0.38;
Britain 1.08 to 0.90, Italy 1.02 to 0.90, Germany 0.98 to 0.90; the US, China, India, Japan within 13%. Home trips of
100-300 km at the place level (stay.py, US held at 32): Japan 21 (real 17-19), Britain 29 (22-29), Germany 36 (27-29),
France 32 (21-31), Netherlands 19 (23.5-27), Switzerland 18 (19-21.5), Austria 28 (14-19), Denmark 23 (29-34),
Ireland 32 (14-15).

In 64 of 138 countries (241M people) nobody lives 300 km from a fellow resident: the rule gives no trips over 300 km
and there are no such pairs.

## Known weak points

- The rule sits above real in Russia, Turkey, Canada (and the guesses for Indonesia, Brazil); below in Korea. Her
  12-23 reminder covers the first group. Canada's real figure is low partly because Canadians' long trips go to the US.
- All of a country's cut or rise lands on the far kind: China ends 13% over her target at 300-700 km and 27% under
  past 700 km. Trunk pairs between China's biggest cities come out at 30-80% of real.
- "No normaliser" means a resident with more of the country in reach makes more far trips; a remote city (Perth,
  Urumqi) makes fewer than today. On the US's counted pairs this scores slightly better than equal budgets (city.py),
  but no remote city is in those counts.
- Australia and Canada rise about 2.5 times on a rule fitted mostly on other countries.
- Ireland and Austria end above their real 100-300 km figures; the guard that would lower them hurts bigger countries.
- Hong Kong and Macau are their own countries: their home trips exclude mainland China.

## The tie to trips abroad (T-6730)

T-6730's border fit reads `[kR, kT]` as "the origin's level as if there were no border" (`pipeline/border_fit.py:156-164`
`lift_room`, `:223-239`). This plan has no such number for the far kind: the rule is normalised by the country's own
people, and C_c runs from 0.1 (China) to 9 (Australia) in common units. So the border fit keeps its yardstick as its
own two world numbers in its own config (it already holds the four old blends as its own, A1). Its rerun at near 0.899
and far 2.2 gave 15.68M legs a day against her approved 15.89M; at far 1.1, 14.55M. Which far number, and whether trips
abroad should move at all with this plan, is hers (asked 12-23). Code order: T-6730's landing E (one helper for an
origin's home or abroad rates) lands before this plan's sim landing; T-6730's F checks "legs at home equal master's
within 0.1%", so F lands before this plan's switch, both in the same update.

## Landings (each its own task under T-7600; trips change only at H3)

| | Owner | What | After | Builder minutes | Runs |
|---|---|---|---|---|---|
| H1 | world data | `pipeline/home_rule.py` (new): income factor, far share with the soft edge, rule total, near part, C_c and L per country from the rows and zone sums; a preview table for every country; tests. Nothing the game reads changes | any time | 70 | under 5 min, one core |
| H2 | trainworld | sim: a row gains the home near rate `gh` (pop x R x s / max(H_g, floor)) and the home far mass `th`; read, stored, round trip tested; nothing uses them | T-6730's B, E | 55 | Rust demand tests |
| H3 | trainworld and world data, one landing | the switch. Sim and app: home pairs take `gh`, `th` through E's helper; `dep`; the rule holds `home: {level, far_by_country, floor}` in place of `domestic`, `domestic_by_country`. Pipeline: `assign_places` writes the block from `home_rule.py`; `longtrip_fit.directed` follows; the deletes below; docs; rows, corridor file, freeze | H1, H2, T-6730's F | 2 x 60, then about 40 for the after-check | rows twice (7-8 min on 2 cores each), corridor file (10 s), demand WASM, a freeze |
| H4 | world data | follow-up delete: zone files store H_g and the far home sum in place of `zone_ng`, `zone_nt`, `zone_dg`, `zone_dt`; the border weights inside the zone sums go | H3, T-6730's G, a zone pass that is running anyway | 45 | rides a market pass |

All Opus. H1 can start now. One player-facing change (H3), in the same update as T-6730's F.

### H1: the rule in the pipeline (game unchanged)
- New `pipeline/home_rule.py`, one owner of: the world number 14.4, the edge, the floor, L, and per country s_c, F_c,
  rule total, near part over 300 km, C_c. Constants live in `pipeline/longhaul.json` under a new `home` key (read by
  nothing else yet). It reuses `longtrip_fit.Market` for rows, distances, the tilt (`m.tilt`, `m.tour`).
- Until H2 the rows have no `gh`, `th`: H1 computes them itself from the zone files (H_g = zone_ng x zone_dg; the far
  mass from `sites`, `inc` and the cells' crowding as `market_zones.py` does) and H3 switches it to the rows' fields.
- Output: `artifacts/trainworld/review/t7600-home-rule.csv` (every country: people, income factor, far share, rule
  total, today's total, near part, C_c, people under the floor) for her to look at before H3.
- Tests (`pipeline/test_home_rule.py`): far share of a two-place toy country; the soft edge at 240, 300, 360 km; C_c = 0
  when the near part is over the rule; a zone with H_g = 0 gives rate 0, not an error.
- Done when: the table's rule totals match this plan's table within 5% for the fourteen countries above (same
  definitions; the soft edge moves Korea, Britain, Germany, Poland, by 16%, 6%, 2% and under 25%); C_c reproduces
  kinds.py's "A" column x its world number within 10% for the US, China, Japan, India.

### H2: the two row fields (no figure moves)
- `sim/src/demand/intercity/build.rs:322-337` beside `g`, `t`; `intercity.rs:617-730` `Row`, `Place`, `Zone`;
  `build.rs:402-439` read, `:874-921` written; `sim/src/bin/market_pack.rs`. The floor comes from the rule's new
  `home.floor` (default: no floor, rate 0 where H_g = 0).
- Tests: rows round trip with the fields (`intercity/tests.rs:2220-2262` is the pattern); a zone with `zone_dg` = 0.
  Fixture: the existing world-pack test fixture those tests build; if it has no zone with a zero home share, set one
  in the test. If the round trip does not reproduce in 2 runs, stop and report the shape needed.
- Done when: every existing demand test passes unchanged; `checks/t1148-market-rule.mjs` gives its 4 PASS lines
  unchanged; rows rebuilt by the world data orchestrator differ from master only by the two new fields.

### H3: the switch
- Sim: E's helper returns `gh`, `th` for a home pair; `[bg, bt]` at home become `[home.level, home.far_by_country[c]]`
  (default 0 for a country without an entry: no far trips, which is right where F_c = 0). `build.rs:266-269` `dep`:
  near home part = pop x R x s x level x min(1, H_g / floor), far home part = C_c x m x (zone_nt x zone_dt); abroad as
  T-6730's F left it. `intercity/api.rs:198-222` the same split. `intercity/build.rs:193-205`'s refusal of packs
  without the shares stays.
- App: `app/src/game/marketRule.ts:477-482` `domesticOf`, `pairFactors`, `:491-496` `directed`.
- Pipeline: `market_zones.py:131-140` `domestic_rule` and `:795-812` `assign_places` write `home`; rows are built
  once at C = 1 to get the level-free fields, `home_rule.py` solves L and C_c, rows are built again. `longtrip_fit.py`
  `tables`, `directed`, `scenario` follow. `tools/demandview/helper.py:81-181` follows (its "elsewhere" is `dep - known`).
- Deletes: next section.
- Docs in the same change: docs/regional.md 23-52 (the rule and the levels), docs/demand-worldwide.md 1325-1352,
  docs/demand-market.md 10-16 and 33-41, docs/demand-plain.md 50-70, docs/code-map.md 630-632, wiki/between-cities.md
  line 5 and its built copy (player text, hers to review; draft below), DECISIONS.md (a new line; it supersedes
  12-09's "floors for long trips, never ceilings" for trips inside a country and names 506280699's interim levels as
  gone), a changelog item (draft below).

## Deletes (in H3 unless named)

- `longhaul.json` `domestic` (default, US, JP, open_area, the eight interim entries) and the rule's `domestic`,
  `domestic_by_country`; their flattening in `market_zones.domestic_rule`, `intercity.rs:109-124, 158-177`,
  `marketRule.ts:52-59`, and the third copy in `checks/t1148-market-rule.mjs:102-115`.
- `longtrip_fit.py` `fit_level`, `europe_pair`, `fit_levels` (405-531) and their tests (`test_longtrip_fit.py:60-177`);
  `pipeline/longhaul_fit.py` if nothing else reads it (the builder greps; else it is named in the report).
- `test_longtrip_fit.py:180-206` `CurveInvariant`. What it held up: T-6732's promise that the fitted levels keep the
  300-700 km handover smooth on the US's mean row (log slope turning under 0.25). The handover itself stays in the
  curves; with no fitted levels there is nothing for it to guard, and her 12-23 "idrc about smoothness" covers the
  slope limit. Its replacement is invariant (2) as a test.
- `intercity/tests.rs:2940-2990` `domestic_levels_move_only_own_residents_domestic_trips` becomes the test of
  invariant (1): a border factor or a foreign place changed, home trips equal to the bit.
- H4: the border weights inside the zone sums, `zone_ng`, `zone_nt`, `zone_dg`, `zone_dt`.
- `border_fit.py`'s read of `[kR, kT]` from longhaul.json: T-6730's own landing (its yardstick config), before H3.

## What the player will see

- Fewer long trips inside China (about -40% over 300 km against 0.5.1 before the dampening), Japan (-29%), India
  (-45%), Turkey, Germany, Britain, France; more inside Australia and Canada (about 2.5 times); Russia and the US
  about the same. Shorter long trips rise in countries that today lose them across a border (Austria, Slovenia,
  Croatia, Czechia, Belgium, Switzerland, Denmark; Hong Kong and Luxembourg several times) and fall about 15% in
  Britain and Italy.
- Draft for wiki/between-cities.md line 5 (hers to reword): "Long trips inside a country follow one rule everywhere.
  Richer countries make more of them. So do countries where most people live far from each other."
- Draft changelog item: "Long trips inside a country follow one rule in every country. China, India and Japan have
  fewer, Canada and Australia have more."

## Not asked for

Nothing is added to the interface. The preview csv of H1 is a review file, not in the game.

## Edit time and derived state

- Edit time: ok. The rule acts where rows and the corridor file are built and where the market loads; no work is added
  to an edit, a trial or a preview, and the pair formula keeps its shape (two multiplies replaced by two others).
- Derived state: `home.level`, `home.far_by_country` and the rows' `gh`, `th`, `dep`, `near` are worked out from the
  zone files, the registry's places and the constants. They are rewritten by the rows build (`market_zones.py --rows`),
  which already redoes every row when the rule's hash changes; `home_rule.py` runs inside it, so there is no second
  place to refresh. A world run that adds or changes a country reruns it for every country it touched (C_c of one
  country depends only on that country's rows).

## Limits

Removed: `CurveInvariant` (above, with what it held). No stop rule uses a fixed speed or memory number. No track rule,
refusal or penalty is touched.

## Goals

The task is tagged D6 ("Commutes and everyday trips across a border match real counts where they exist"), which this
plan does not touch; no goal in GOALS.md's demand list names long trips inside a country. Goals: none further away
(D2's hover figures move with the trips; D3 and D5 are untouched).

## Done when (set before the first run)

H3, on the rebuilt rows, with master's figure beside each in the same run:
1. For every country with C_c > 0, home trips over 300 km (tilt in) equal 14.4 x s_c x F_c within 1%.
2. Trips abroad: every country's legs abroad equal the figure before H3 within 0.1%.
3. US home trips of 100-300 km equal master's within 1%. The 100-300 km table for Japan, Britain, Germany, France,
   Netherlands, Switzerland, Austria, Denmark, Ireland is within 15% of this plan's (stay.py at place level; a larger
   miss is reported with the cause, not tuned away).
4. No country over 20M has more than 1% of its people under the floor; Singapore spends under 0.15 of its near budget
   at home; no rate is infinite or negative (`Rule::ok`).
5. Japan's 67 MLIT pairs and the US's 985 NextGen pairs of 300 km+, each scaled to its real total: the weighted miss is
   not above master's by more than 0.03 (master 0.50 and 0.98 by dist.py's method).
6. Invariant (1) as a Rust test; invariant (2) as a pipeline test; `checks/t1148-market-rule.mjs` 4 PASS lines (app
   and sim agree); `checks/market_check.py` 0 problems; `checks/smoke.mjs`.
7. The orchestrator's figure diff on the real NYC save at landing (CLAUDE.md's budget row "Trip figures, sim"): total
   and the lines that move most, beside the landing, not blocking it.
8. Before the freeze: her look at `t7600-home-rule.csv` and, in the game, at Singapore, Hong Kong, Luxembourg,
   Beijing-Shanghai and Sydney-Melbourne.

Commands (from C:\Users\anita\projects\maps; the builder checks each with `tools/worker_allowlist.py`):

    venv/Scripts/python.exe -m unittest test_home_rule test_longtrip_fit        (in trainworld/pipeline)
    venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand
    node trainworld/checks/t1148-market-rule.mjs
    venv/Scripts/python.exe trainworld/checks/market_check.py
    venv/Scripts/python.exe trainworld/pipeline/market_zones.py --rows          (world data orchestrator, 2 cores)
    node trainworld/tools/corridor_file.mjs

## Acks due to her

1. The floor (asked 12-23 20:35): without it Singapore and Bahrain are 39 times today's.
2. What the trips abroad fit uses as its "no border" level, and whether trips abroad move with this plan (asked 12-23).
3. Beijing-Shanghai at about 20 thousand a day (asked 12-23 20:07; the simple version she chose gives it).
4. Canada and Australia about 2.5 times today; Hong Kong and Luxembourg several times on shorter long trips.
5. DECISIONS.md: the rule sets a country's total, which replaces 12-09's "floors, never ceilings" for trips at home.
6. The wiki line and the changelog item, as drafts for her to reword.
7. The task's goal tag (D6) does not fit; the orchestrator's to fix.

## Production files

`pipeline/home_rule.py`, `pipeline/test_home_rule.py` (new); `pipeline/longhaul.json`, `pipeline/market_zones.py`,
`pipeline/longtrip_fit.py`, `pipeline/test_longtrip_fit.py`, `pipeline/longhaul_fit.py`, `tools/demandview/helper.py`;
`sim/src/demand/intercity.rs`, `intercity/build.rs`, `intercity/market.rs`, `intercity/corridor_file.rs`,
`intercity/borders.rs`, `intercity/api.rs`, `intercity/selection.rs`, `intercity/tests.rs`, `sim/src/bin/market_pack.rs`;
`app/src/game/marketRule.ts`, `app/src/game/registry.json`, `app/src/game/market-rows.json`;
`checks/t1148-market-rule.mjs`; the docs and wiki files named under H3; `DECISIONS.md`. Shared with T-6730: every sim
file above, `marketRule.ts`, `market_zones.py`, `longtrip_fit.py`, the check and the docs: one writer at a time.

## Estimate and builders

H1 70 min, H2 55, H3 2 x 60 plus about 40 for the after-check, H4 45: about 330 builder minutes, all Opus, plus two
rows builds (7-8 min on 2 cores each), a corridor file, a demand WASM build and a freeze at H3. H1 is the only landing
that does not wait for T-6730.
