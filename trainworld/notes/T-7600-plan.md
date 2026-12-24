# T-7600 plan: a country's domestic trips over 300 km from one rule

Rewritten 12-23 21:00 by the T-7600 planning session, after her 20:40 and 20:55 messages (the calls table at the top
of notes/T-7600.md). The earlier draft, which also moved shorter long trips, is withdrawn and gone from this file.
Findings and every figure: notes/T-7600.md, "Planning session, 12-23". Scripts and outputs:
artifacts/trainworld/scratch/t7600/ (farlevel.py is this plan's table; the reviewer's own runs in check2/; the code
inventory in build/report.md, read on master after 506280699). Everything was worked out at the place centres from
the rows; no solve, no rows build and no game run was made for this plan.

Unit: one-way domestic trips over 300 km, straight line between place centres, all modes, per 1,000 residents on the
average day, the holiday tilt in.

## Decided (her words, 12-23; full rows in notes/T-7600.md)

- The fit should not be shaped by the US and Japan setups: "we should maybe rework some of these things completely".
- The game need not match real travel where people can't travel but would with trains everywhere.
- "yeah i meant a coutnrys domestic total doesn't depend on trips abroad."
- Crowding must not scale a country's total: "we should make the crowding effect not able to scale the total amt of
  domestic long trips tho within a country".
- A country's trips over 300 km = a world number x income factor x far share, with "a flat 1.2x on all this": "in
  concept this looks great to me".
- The far kind takes the whole change, the near kind is left as it is ("ok.", 20:25): "i dont wanna introduce full
  extra degrees of freedom if we can avoid it".
- Shorter long trips are **not** moved wholly inside the country (20:40: "i dont think we want that").
- Holiday places (Jeju, Florida, Gold Coast) are a later piece. Income by region: a lean against; out.
- She does not mind the curve-smoothness limit: "idrc about smoothness".

Not in this plan, by my recommendation to her (21:00, she had asked which way is better): any change to trips of
25-300 km. A form that has the property she described (fewer such trips where less of the country is in reach) is
written up in notes/T-7600.md, "Does the system have her property", as an idea for its own task.

## The fault, checked in code

Today (docs/regional.md 23-52; `sim/src/demand/intercity/market.rs:374`; `pipeline/market_zones.py:319-342`):

    near = kR x g_i x near_curve(d) x a_j
    far  = kT x (1 + pull_j) x t_i x far_curve(d) x ta_j x rel      t_i = sum of pop x Rt x s x u^0.503 / 1.2413 / zone_nt

1. `zone_nt` is a sum over the whole world, foreign places in at a border weight, so the part of a resident's far
   budget that stays in the country depends on what lies abroad: France keeps 12%, Japan 40%, the US 72%.
2. The far budget carries the home cell's crowding (u^0.503): Japan's is 1.81 times an equal-income country's.
3. `kT` (`pipeline/longhaul.json:32-44`) repairs both with hand-fitted numbers: 2.001 (US), 1.833 (Japan), 3.899
   (Europe's open area), 1.917 for everyone else (the US-Japan average), and tonight's interim 1.3 for seven countries
   and 1.2 for Japan (commit 506280699). A country nobody fitted inherits two other countries' geography.
4. Against real figures: China 10.2 against 5.3, Japan 8.4 against 4.8, India 5.6 against about 2.2, while Canada 3.9
   against 5.0 and Australia 3.6 against 8.2.

## Simplest model and the invariant

Nothing in the game's formula changes. The far level `kT` stops being fitted by hand and is worked out for every
country from one rule:

    far share F_c  = people-weighted mean, over the country's residents, of the share of fellow residents past the edge
                     (place centres; own place counted in the denominator; edge soft from 240 to 360 km)
    rule total     = 14.4 x s_c x F_c per 1,000 residents a day      (s_c: the people-weighted income factor)
    kT_c           = max(0, rule total - the near kind's domestic trips over 300 km) / (far kind's at kT = 1)

The near kind keeps today's sharing and today's four near levels (0.856, 0.910 US, 0.802 Japan, 1.149 Europe's open
area). All sums are over pairs of the country's places 300 km or more apart, at the place centres (the game itself
computes pairs over 250 km there), with each pair's tilt.

**Invariants.** (1) For every country with kT_c > 0, its domestic trips over 300 km equal 14.4 x s_c x F_c. So that
total does not depend on trips abroad, on a border weight, or on crowding: a change in any of them changes kT_c at the
next rows build and leaves the total where it was. (2) Trips under 300 km and trips abroad are untouched, to the
last digit, in every country.

**The rule a player could follow:** a country's long trips over 300 km are set by its income and by how much of it
lies far from its people. Exceptions: (a) where the near kind alone is over the rule the total stays over (Greece 5.3
against 3.2; Paraguay, Honduras): keep, cutting them needs a second number. (b) the eight interim levels and the
four fitted far levels: drop, in this landing.

Why this is the simplest that works (each alternative was run; T-7600.md has the tables):
- A home-only far kind with no normaliser, or with its own one: the same country totals and nearly the same pairs
  (0.4% of far trips on a different pair in Poland, 2.7% China, 3.8% US, 5.8% Japan), but new row fields and game code
  in about ten places. A level is a plain multiplier after the sharing (checked on 20 countries), so a computed level
  does the same with no game code. The cost is that kT_c is not a readable number where today's sharing sends far
  trips abroad (Poland 14, Sweden 121, Norway 917); it is derived, written by one script, and never hand-kept.
- One number per country on every trip over 300 km of both kinds: a fitted world far level, a factor on the near kind
  past 300 km in code, a new stored sum per zone. Out by her 20:20 lean.
- A distance falloff in the far share: best at a power of 0.25, within noise of none. Left out.
- Income by region, crowding dropped at the origin, the near kind moved inside the country: withdrawn.

VERDICT: simplest

## What gets re-tuned

| Constant | Now | After | From |
|---|---|---|---|
| far level | 1.917, 2.001 (US), 1.833 (Japan), 3.899 (Europe's open area); interim 1.3 (seven countries), 1.2 (Japan) | none stored by hand; kT_c per country from the rule | the rule |
| world number | none | 14.4 per 1,000 a day | 12 on twelve countries with a real figure (11.6 at the plain fit, far.py), x her 1.2 |
| edge of "far" | none | soft, 240 to 360 km | the reviewer's edge test: Korea's far share is 0.20 at 270 km and 0.02 at 330 with a hard edge |
| near levels, R, Rt, curves, income power 0.7, crowding powers, tilt, resort factor, border factors | | unchanged | |

## What it does (farlevel.py; the after-check holds the real figures)

| | real | 0.5.1 before the dampening | rule | near kind's part (unchanged) | far kind's part | far level (was) |
|---|---|---|---|---|---|---|
| US | 10.2-14.2 | 15.0 | 13.6 | 6.5 | 7.1 | 1.66 (2.001) |
| China | 5.3 (4.6-6.3) | 10.2 | 6.1 | 3.4 | 2.7 | 0.76 (1.917; 1.3 tonight) |
| India | about 2.2, a guess | 5.6 | 3.1 | 1.7 | 1.5 | 0.72 (1.917; 1.3) |
| Japan | 4.8 | 8.4 | 6.1 | 2.2 | 3.8 | 1.15 (1.833; 1.2) |
| Indonesia | about 1.6, a guess | 5.3 | 3.7 | 1.2 | 2.5 | 1.16 (1.917; 1.3) |
| Pakistan | about 1.5, a guess | 3.8 | 1.5 | 0.8 | 0.7 | 0.46 (1.917; 1.3) |
| Brazil | about 2.6, a guess | 6.8 | 5.1 | 2.6 | 2.5 | 1.15 (1.917) |
| Russia | 4.2 | 8.7 | 8.7 | 4.5 | 4.2 | 1.95 (1.917) |
| Mexico | about 3.0, a guess | 7.4 | 4.5 | 2.7 | 1.8 | 0.74 (1.917) |
| Turkey | 3.8 | 8.3 | 6.4 | 4.5 | 1.8 | 0.93 (1.917) |
| Germany | 6.5 | 7.9 | 6.5 | 5.9 | 0.6 | 1.14 (3.899) |
| Britain | 2.4 | 3.9 | 3.3 | 2.9 | 0.4 | 1.63 (3.899) |
| France | 7.3-8.6 | 8.7 | 7.8 | 6.0 | 1.8 | 2.52 (3.899) |
| Spain | 7.0 | 10.7 | 7.9 | 7.6 | 0.3 | 0.34 (3.899) |
| Italy | none | 6.3 | 6.9 | 4.2 | 2.6 | 5.11 (3.899) |
| Korea | 2.2 without Jeju | 1.6 | 1.7 | 1.6 | 0.1 | 2.48 (1.917) |
| Thailand | none | 2.8 | 3.8 | 1.7 | 2.1 | 3.83 (1.917) |
| Canada | 5.0 | 3.9 | 9.5 | 2.5 | 7.0 | 9.58 (1.917) |
| Australia | 8.2 | 3.6 | 9.5 | 1.3 | 8.2 | 6.89 (1.917) |
| Sweden | none | 2.7 | 5.8 | 2.6 | 3.3 | 121 (3.899) |
| Norway | none | 2.2 | 6.7 | 2.1 | 4.6 | 917 (3.899) |
| Greece | none | 5.3 | 3.2, stays 5.3 | 5.3 | 0 | 0 (3.899) |

By distance: China 4.0 at 300-700 km and 2.1 past 700 km (real x 1.2: 3.7 and 2.6); Japan 4.8 and 1.3 (4.2 and 1.6).
Beijing-Shanghai about 21 thousand a day both ways (real about 50, of which 23.6 by air is published; about 37 in
0.5.1 tonight). In 64 of 138 countries (241M people) nobody lives 300 km from a fellow resident: nothing changes there.

## Known weak points

- The rule sits above real in Russia, Turkey, Canada (and the guesses for Indonesia, Brazil, Mexico). Her 12-23
  reminder covers that. Canada's real figure is low partly because Canadians' long trips go to the US.
- All of a country's change lands on the far kind: China ends 8% over her target at 300-700 km and about 20% under
  past 700 km; trunk pairs between China's biggest cities come out at 30-80% of real (hers to accept, asked 20:07).
- Canada, Australia, Sweden, Norway rise 2 to 3 times on a rule fitted mostly on other countries; only Australia and
  Canada have a real figure.
- The far share depends on the edge in mid-size countries (Britain, Korea, Germany, Poland); the soft edge takes the
  worst of it out.
- kT_c moves when a border weight moves (the total does not). After T-6730's switch the border weights inside the
  zone sums have no other job; removing them is that plan's follow-up, and this script then simply reads new sums.

## The tie to trips abroad (T-6730)

`pipeline/border_fit.py:156-164` `lift_room` and `:223-239` read `[kR, kT]` as the origin's level "as if there were no
border". A computed kT_c has the country's size in it and must never reach that fit. The trips abroad session's
answer (12-23 20:50): the fit keeps today's four far numbers as its own stored numbers, which its landing A1 (T-7577)
does anyway; no decision of hers is needed. **So T-7577 lands before this plan's landing**, or this landing adds the
same pin. Nothing else ties the two: no game code here, so no dependence on T-6730's landing E; its landing F checks
domestic trips against the tree just before F.

## Landing (one, its own task under T-7600)

| | Owner | What | After | Builder minutes | Runs |
|---|---|---|---|---|---|
| L1 | world data | `pipeline/far_rule.py` (new) works out kT_c for every country; `market_zones.domestic_rule` takes the far level from it; the four fitted far levels and the eight interim ones go; tests, docs, rows, corridor file, freeze | T-7577 (the border fit's own far numbers) | 90, then about 30 for the after-check | far_rule.py under 5 min on one core; every row 7-8 min on 2 cores; corridor file 10 s; demand WASM; a freeze |

Opus. One player-facing change. It does not wait for the rest of T-6730.

### L1 in detail
- `pipeline/far_rule.py`, the one owner of: the world number, the edge, and per country s_c, F_c, the rule total, the
  near part, kT_c. It uses `longtrip_fit.Market` (rows, distances, `directed`, `m.tilt`, `m.tour`) and needs only the
  rows' level-free columns (`g`, `t`, `a`, `ta`, `inc`, `px`, `pop`), so one rows build is enough: it runs before
  `assign_places` writes the rule. Constants in `pipeline/longhaul.json` under a new `far_rule` key: `{"world": 14.4,
  "edge_km": [240, 360]}`. `domestic` keeps the near levels only.
- `pipeline/market_zones.py:131-140` `domestic_rule` writes `domestic_by_country[c] = [near level of c, kT_c]` for
  every country in the rows, and `domestic` = [0.856, 1.917] stays as the default for a country without rows (it has
  no domestic far pair). `:795-812` `assign_places` unchanged apart from calling it.
- A country whose places are all under 300 km apart keeps the default (no pair reads it; `dep`'s far share
  `zone_dt` is 0 there).
- `pipeline/border_fit.py`: reads its far numbers from its own config (T-7577). If T-7577 is not in when L1 is
  briefed, L1 stops and reports.
- Output for her: `artifacts/trainworld/review/t7600-far-rule.csv`, every country: people, income factor, far share,
  rule total, total on master, near part, far part, kT_c.
- Tests (`pipeline/test_far_rule.py`): the far share of a two-place toy country; the soft edge at 240, 300, 360 km;
  kT_c = 0 when the near part is over the rule; invariant (1) on three countries from the rows; a changed border
  weight in a toy field changes kT_c and leaves the total.
- Docs in the same change: docs/regional.md 23-52 (levels at 39-47), docs/demand-worldwide.md 1325-1352,
  docs/demand-plain.md 50-70, docs/code-map.md 630-632, wiki/between-cities.md line 5 and its built copy (player text,
  hers to review; draft below), DECISIONS.md (a new line: the rule sets a country's domestic total over 300 km,
  superseding 12-09's "floors, never ceilings" for these trips, and 506280699's interim levels are gone), a changelog
  item (draft below).

## Deletes (all in L1)

- `longhaul.json`: the far numbers of `default`, `US`, `JP`, `open_area`, and the eight interim entries (CN, IN, ID,
  PK, BD, EG, PH, JP's 1.2). The near numbers stay with their source (T-6732).
- `pipeline/longtrip_fit.py` `fit_level`, `europe_pair`, `fit_levels` (405-531) and their tests
  (`test_longtrip_fit.py:60-177`): they fit `[kR, kT]` together and nothing fits a far level by hand any more.
  `pipeline/longhaul_fit.py` (T-376's old fit, `--write` into longhaul.json) if the builder's grep finds no other
  reader; else it is named in the report.
- `test_longtrip_fit.py:180-206` `CurveInvariant`. What it held up: T-6732's promise that each fitted level pair keeps
  the 300-700 km handover smooth on the US's mean row (log slope turning under 0.25 per 1% of distance; [0.856, 1.2]
  already failed it at 0.268). With computed far levels from 0 to 917 it cannot hold, and her 12-23 "idrc about
  smoothness" covers the limit. The handover itself stays in the curves. Its place is taken by invariant (1) as a test.
- `checks/t1148-market-rule.mjs:102-115`: its own flattening of longhaul.json (a third copy of `domestic_rule`) reads
  the registry's rule instead.

## What the player will see

- Fewer domestic trips over 300 km in China (-40% against 0.5.1 before the dampening), India (-45%), Japan (-27%),
  Pakistan (-60%), Mexico, Turkey, Spain, Germany, Britain, France; more in Australia and Canada (about 2.5 times),
  Norway (3 times), Sweden (2 times), Thailand; Russia, Vietnam, Korea and the US about the same.
- Nothing else moves: trips under 300 km, trips abroad, local demand.
- Draft for wiki/between-cities.md line 5 (hers to reword): "Long trips inside a country follow one rule everywhere.
  Richer countries make more of them. So do countries where most people live far from each other."
- Draft changelog item: "Long trips over 300 km inside a country follow one rule in every country. China, India and
  Japan have fewer, Canada and Australia have more."

## Not asked for

Nothing is added to the interface. The csv is a review file, not in the game.

## Edit time and derived state

- Edit time: ok. No game code changes; the numbers act where rows and the corridor file are built.
- Derived state: `domestic_by_country`'s far levels, worked out from the rows and the constants by `far_rule.py`
  inside the rows build, which already redoes every row when the rule's hash changes
  (`market_zones.py:709-765` `plan_rows`). There is no second place to refresh. A world run that changes a country
  reruns it; one country's kT_c depends only on that country's rows and the border weights in its zone sums.

## Limits

Removed: `CurveInvariant` (above, with what it held). No stop rule uses a fixed speed or memory number. No track rule,
refusal or penalty is touched.

## Goals

The task is tagged D6 ("Commutes and everyday trips across a border match real counts where they exist"), which this
plan does not touch; no goal in GOALS.md's demand list names domestic long trips. Goals: none further away (D2's hover
figures move with the trips; D3, D5 and D6 are untouched).

## Done when (set before the first run)

On the rebuilt rows, with master's figure beside each in the same run:
1. For every country with kT_c > 0, domestic trips over 300 km (tilt in) equal 14.4 x s_c x F_c within 1%.
2. In every country, domestic trips of 25-100 km and 100-300 km and legs abroad equal master's within 0.1%
   (`longtrip_fit` `rates`).
3. The csv's rule totals match this plan's table within 5% for the twenty-two countries above, and kT_c within 10%
   for the US, China, Japan, India, Germany, France (farlevel.py used the same definitions).
4. `Rule::ok` holds (every level finite and not negative); `pipeline/longtrip_fit.py --check` (registry equals the
   config files).
5. `test_far_rule`, `test_longtrip_fit` (what is left), `test_border_fit`; the demand Rust tests;
   `checks/t1148-market-rule.mjs` with its 4 PASS lines; `checks/market_check.py` 0 problems; `checks/smoke.mjs`.
6. The border fit's table (`border_factors.json`) is unchanged to the byte by this landing.
7. Reported, not a gate: Japan's 67 MLIT pairs and the US's 985 NextGen pairs of 300 km+, weighted miss against
   master's (0.50 and 0.98 by dist.py's method); `purpose_fit.py`'s Japan gate (it read 0.75 on the interim levels).
8. The orchestrator's figure diff on the real NYC save at landing (CLAUDE.md's budget row "Trip figures, sim"),
   beside the landing, not blocking it.
9. Before the freeze: her look at `t7600-far-rule.csv`.

Commands (from C:\Users\anita\projects\maps; the builder checks each with `tools/worker_allowlist.py`):

    venv/Scripts/python.exe -m unittest test_far_rule test_longtrip_fit test_border_fit      (in trainworld/pipeline)
    venv/Scripts/python.exe trainworld/pipeline/longtrip_fit.py --check
    venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand
    node trainworld/checks/t1148-market-rule.mjs
    venv/Scripts/python.exe trainworld/checks/market_check.py
    venv/Scripts/python.exe trainworld/pipeline/market_zones.py --rows          (world data orchestrator, 2 cores)
    node trainworld/tools/corridor_file.mjs

Fixture: the tests use the rows on master and toy fields built in the test; no scene or save is needed. If
invariant (1) does not hold within 1% on the rows in 2 runs, stop and report the country and the three sums.

## Acks due to her

1. Beijing-Shanghai at about 21 thousand a day (asked 12-23 20:07; open).
2. Canada and Australia about 2.5 times today, Norway 3 times, Sweden 2 times: the rule's doing, with a real figure
   only for Australia (8.2) and Canada (5.0).
3. DECISIONS.md: the rule sets a country's domestic total over 300 km, replacing 12-09's "floors, never ceilings" for
   these trips.
4. The wiki line and the changelog item, as drafts for her to reword.
5. Shorter long trips "by reach" as a later task of its own: asked 12-23 20:45; my recommendation 21:00 is to leave
   it out for now.
6. The task's goal tag (D6) does not fit; the orchestrator's to fix.

## Production files

New: `pipeline/far_rule.py`, `pipeline/test_far_rule.py`. Changed: `pipeline/longhaul.json`,
`pipeline/market_zones.py`, `pipeline/longtrip_fit.py`, `pipeline/test_longtrip_fit.py`, `pipeline/longhaul_fit.py`
(deleted if unread), `checks/t1148-market-rule.mjs`, `app/src/game/registry.json`, `app/src/game/market-rows.json`,
the docs and wiki files named above, `DECISIONS.md`. Shared with T-6730's landings A1 and G: `border_fit.py` (read
only here), `longtrip_fit.py`, `market_zones.py`, the docs: one writer at a time.

## Estimate and builder

One landing: 90 builder minutes plus about 30 for the after-check, Opus, world data. Runs: `far_rule.py` under 5
minutes on one core; every row 7-8 minutes on 2 cores (tonight's figure); the corridor file; the demand WASM
(longhaul.json is compiled in); a freeze.
